"""Phase D exact finite chance partition on current device public-write source.

The conservative consumer program is copied unchanged from chance_consumers;
only its explicit source/domain pins are advanced for this producer review.
The old fidelity source and pins remain untouched. Over-cap, unsupported native
correspondence and consumer drift are whole-root refusals, never sampled chance.

A plan partitions physical coordinates, not independently redrawn events.
Every positive successor must pass the full future-state mapper. One refusal
invalidates the WHOLE fixed slot; no prefix, redraw, or renormalization exists.
No sampled transition is used to decide inactivity.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from hashlib import sha256
from pathlib import Path

from . import future_state as mapping
from . import mechanics
from .finite_law import (Axis, COORDINATES, Observation, PSYWAVE_MODULUS, RESIDUAL_TIES_COLUMNS,
                         Plan as FinitePlan)
from .residual_volatiles import FAINT_CLEAR as RESIDUAL_VOLATILE_BITS   # Gen 3 batch W13 (_residual_tie_holders)


# Literal consumer inventory of the reviewed transition source. A coordinate
# can have several uses: retain their JOINT observations on that one axis.
CONSUMERS = {
    **{f"draws.{s}.{c}": (use,) for s in range(2) for c, use in (
        (1, "mechanics.before_move: thaw<20"),
        (2, "mechanics.before_move: paralysis<25"),
        (3, "mechanics.before_move: confusion>=50 (a confusion the foe's Signal Beam or effects.confuse primary confusion set earlier this step included; its self-hit reads draw 5)"),
        (4, "transition/pursuit: critical<1 or<2, or <4 for a Farfetch'd holding Stick (critical.ratio 3); formula_moves: not read by Endeavor or Super Fang (damageCallback), read by Eruption, Water Spout and False Swipe"),
        (5, "transition/pursuit: damage85+draw; confusion damage reuses draw; formula_moves: not read by Endeavor or Super Fang (damageCallback), read by Eruption, Water Spout and False Swipe"),
        (6, "mechanics.accuracy_hit: pinned binary64/Q12 integer-roll predicates; ohko.accuracy: OHKO draw<30+user level-target level, not read on a level failure; formula_moves.endeavor_try: not read when Endeavor fails its Try (user HP >= target HP), declared conservatively"),
        (7, "transition primary sleep; encore.apply duration; secondary.apply_chance_effects Signal Beam confusion 2+draw; transition Wrap duration 3+draw; transition effects.confuse primary confusion 2+draw"),
        (8, "effects.stall_success: draw<8//denominator"))},
    "draws.0.0": ("transition first move ordering",),
    "draws.1.0": ("transition residual SpeedBoost ordering",),
    "draws.0.9": ("transition residual item ordering",),
    "draws.1.9": ("transition residual major-status ordering",),
    "draws.0.10": ("transition residual LeechSeed ordering",),
    "draws.1.10": ("transition replacement runSwitch callback ordering",),
    "draws.0.11": ("transition switch installation ordering",),
    "draws.1.11": ("transition residual Encore ordering",),
    **{f"{name}.{s}": (use,) for s in range(2) for name, use in (
        ("phazing", "phazing.choose_bench modulo bench count OR secondary.apply_contact Static/Poison Point/Flame Body/Cute Charm<20, Effect Spore<6 then its status draw//2 (<2, <4); dispatched Gen3 moves are disjoint, and no contact move is multi-hit"),
        ("secondary", "secondary.apply and secondary.apply_chance_effects: shared draw<chance*SereneGrace (Tri Attack's chance 20 through random_power.secondary_chance)"),
        ("sleep_talk", "sleep_talk.choose: draw modulo callable count before PP test"))},
    "entry_ties.0": ("transition resumed switch installation ordering OR non-resuming second voluntary runSwitch callback ordering (transition.py:1088-1092, chance_hooks.cjs:528-529)",),
    "entry_ties.1": ("transition resumed runSwitch callback ordering (non-resuming drag_entry_tie in chance_hooks.cjs:519-520 is simulator-only; transition.py/phazing.py never reads it)",),
    "initial_tie": ("transition.initialize unresolved initial entry ordering",),
    **{f"shed_skin.{s}": ("transition residual Shed Skin: independent roll<33 of 100",) for s in range(2)},
    # Fidelity R (design 2.1): the appended effect stream's consumers, finite_law.COORDINATES' effect.{s}.{c} axes (§6).
    **{f"effect.{s}.{c}": (use,) for s in range(2) for c, use in (
        (0, "transition Bonemerang second hit: critical<1 or<2, or <4 with Stick (critical.is_critical)"),
        (1, "transition Bonemerang second hit: damage 85+draw"),
        # Fidelity M2: the reserved columns. Column 2 is the drowsy mon's own side; column 3 is a pair tie per row.
        (2, "transition residual Yawn sleep duration 2+draw (the drowsy mon's side); secondary.apply_contact Effect Spore sleep duration 2+draw (the attacker's side; fidelity tier D: a Yawn sleep of that side reads it again in one step only after a Lum Berry cured this sleep at once, which discards the first value)"))},
    **{f"effect.{s}.4": ("mechanics.before_move: infatuation immobilizes before paralysis on draw<1",) for s in range(2)},
    "effect.0.3": ("transition residual partial-trap (Wrap) pair ordering, subOrder 9",),
    "effect.1.3": ("transition residual Perish pair ordering, order 12 (both ends resolve before faintMessages, so no Gen 3 outcome depends on it)",),
    # Gen 3 batch W03b (X10): the appended random_power stream, read on the EXECUTING side's column (random_power_draws[rows,
    # side]) by Psywave's damageCallback, r = 50 + v % 101. Gen 3 batch W15 (M11c): also by Magnitude's and Present's
    # onModifyMove (random_power.resolve_power: v % 100, v % 10) and Tri Attack's status choice after its passed secondary
    # (random_power.secondary_status: v % 3).
    **{f"random_power.{s}": ("transition Psywave damageCallback: r = 50 + draw % 101 (formula_moves.psywave_exact); Magnitude band of draw % 100 and Present band of draw % 10 (random_power.resolve_power, at ModifyMove); Tri Attack status draw % 3 after its 20% secondary passed (random_power.secondary_status in secondary.apply): the executing side's column; read even on a miss or immunity, over-declared there",) for s in range(2)},
    # Gen 3 wave-1 integration (W13 binding): the registered residual_ties columns read by transition.py's order-10 tie
    # concatenation (residual_tie_draws[:,k] ^ side), one pair each; simulator side chance_hooks.cjs (fieldEvent
    # Residual speedSort shuffle, roles ingrain_tie / nightmare_tie / curse_tie).
    "residual_ties.0": ("transition residual Ingrain pair ordering, order 10 subOrder 1 (both actives ROOTED at equal Speed; state-inert: each heal touches only its holder)",),
    "residual_ties.1": ("transition residual Nightmare pair ordering, order 10 subOrder 7 (both actives NIGHTMARE at equal Speed; decides which side faints first)",),
    "residual_ties.2": ("transition residual Curse pair ordering, order 10 subOrder 8 (both actives CURSED at equal Speed; decides which side faints first)",),
}

# Changing any source that supplies the consumer/domain proof requires review.
SOURCE_PINS = {
    'action_history.py': 'a47bdb2712f7eadaed12d91ede70be2ebe9f1c1ae3f70fe56495437997212407',
    'critical.py': '7f8be9394e5a5473df5e6e9e9dcd242947ac0970cf5f46d50e27b27658e58f72',
    'effects.py': 'e1f6e4ec1498e45d1561c4ff1fbe7853007a74ad83de6f17068daaf2ddba3d44',
    'encore.py': '3d5364dc1536a7a87ada62b9607ec184a61e6f97675df767fdd714f46af71af5',
    'entry.py': 'eb6bd5b215bcef5ff3ceea81424675f72b37ae24813b8ccf04a1622bf5fc0098',
    'mechanics.py': 'fa63643594e8e01cae573c324fbd442fd82ddf63e4514bc23c2e3a4c337e3444',
    'phazing.py': '6a8d88029e6a17d0780f4eb5b2cac6393f482904f800485c7aec06a3b039c561',
    'pursuit.py': '34bad2e78caea95bb3b3681f35595a22ebb268ed0cc2bda6d9a79cafce06c394',
    'request_law.py': '9174bc93843dbd0b928d11b676f5039c17951192602b06a5343bd36d1d02ba67',
    'residual_order.py': '32405462b4e4701cf84c45dbd360975c46826453d8260b086cbb38e29b4e3502',
    'residual_volatiles.py': '84b6e38592e08a7ffa9fd6f07433ec8d735555f1be2a26cc3f37ad4274dea46b',
    'secondary.py': '3b3c51991e1393e13e18b2246ad954311e29df3759b29abc4e81f2598b5973ad',
    'sleep_talk.py': '968a78ddde87158b13f68dfcacc2158f07336d82c1be472d2283421e8583c154',
    'state.py': 'abd05c68ed2a4e225ddc11ca535c22d305c0269154837a0e1808d0788953b474',
    'transition.py': '31205f39448b62fcc88d341fab4148ff8324eed71f5d4c53f5cc1542f6ad9a62',
    'weather.py': '3c861027e16d27917fa47fa5cf5d6dc0c68d3a74af282108dfb94369d4db57e5',
}
DOMAIN_MODULES = tuple("absorption action_history baton combat critical damage_moves effects encore entry focus_punch forecast formula_moves infatuation items linked_traps mechanics ohko phazing pressure pursuit random_power request_law residual_order residual_volatiles secondary self_destruct side_conditions sleep_talk solar_beam state sustain transform transition variable_moves weather".split())
DOMAIN_PINS = {
    'absorption.py': '2d684602eb9aa69bc470b215c188533b0e1c4d8495dd5b71ca2508dc38f20623',
    'action_history.py': 'a47bdb2712f7eadaed12d91ede70be2ebe9f1c1ae3f70fe56495437997212407',
    'baton.py': 'eba64dc249ed9d5eed3408312d5d5eafdc949ce5c7426f617d5bf1edad937205',
    'combat.py': '2d3ad693aebf879dc4b26cd992e9357fcc0e7a9fcf22bf1274e33869cd684aa7',
    'critical.py': '7f8be9394e5a5473df5e6e9e9dcd242947ac0970cf5f46d50e27b27658e58f72',
    'damage_moves.py': 'c68299d6bea928ca23341f0fdef50036525c6f755e620a14c0a41fd68455f978',
    'effects.py': 'e1f6e4ec1498e45d1561c4ff1fbe7853007a74ad83de6f17068daaf2ddba3d44',
    'encore.py': '3d5364dc1536a7a87ada62b9607ec184a61e6f97675df767fdd714f46af71af5',
    'entry.py': 'eb6bd5b215bcef5ff3ceea81424675f72b37ae24813b8ccf04a1622bf5fc0098',
    'focus_punch.py': '881bd17a84dc22576aa618256ada2b0f67bee29224dbb50508925b55e119585f',
    'forecast.py': '3c08324c4012ab60b8aa33f1a3d217c820783c4b85e0e0f5b0bdc2feade97bcf',
    'formula_moves.py': '6c2ba8c96e753ad6670cccaa0b3d38ff7d8ca2ec18433a417cf09b73aa778cd3',
    'infatuation.py': 'bef1bdf2adc7e2bdc3f1280871d31d25d8d6092e140ab708db11b1492437d5cd',
    'items.py': '711940424ede297d7a9ec86aaa8e82ac1146ed21630d76943294a39452294b95',
    'linked_traps.py': '743c01ee69509162e7829ae555b85f069f1c20ec9bd19cec0779d066894bade4',
    'mechanics.py': 'fa63643594e8e01cae573c324fbd442fd82ddf63e4514bc23c2e3a4c337e3444',
    'ohko.py': '32b3231a10d2103be0a5c357cec0299933091bf01d03eb0404d8ce7beb6d36aa',
    'phazing.py': '6a8d88029e6a17d0780f4eb5b2cac6393f482904f800485c7aec06a3b039c561',
    'pressure.py': '73eefb16678fedf1885a4e11cbc8954d15706592742caa6b0b673fb4d63d698c',
    'pursuit.py': '34bad2e78caea95bb3b3681f35595a22ebb268ed0cc2bda6d9a79cafce06c394',
    'random_power.py': '19de7a7ae880a2e0a937a415aa166d96fb672d2f26af4d78e4ad292c4db46a6f',
    'request_law.py': '9174bc93843dbd0b928d11b676f5039c17951192602b06a5343bd36d1d02ba67',
    'residual_order.py': '32405462b4e4701cf84c45dbd360975c46826453d8260b086cbb38e29b4e3502',
    'residual_volatiles.py': '84b6e38592e08a7ffa9fd6f07433ec8d735555f1be2a26cc3f37ad4274dea46b',
    'secondary.py': '3b3c51991e1393e13e18b2246ad954311e29df3759b29abc4e81f2598b5973ad',
    'self_destruct.py': 'b3c9df0ea093eca7c0960b4c4ffd4277e289a0ded6f32f914466c0752fa9b739',
    'side_conditions.py': '607a10bdb10c1d92e7354d4df9239b7dbfc103adb741e0a18f248742a65aebfc',
    'sleep_talk.py': '968a78ddde87158b13f68dfcacc2158f07336d82c1be472d2283421e8583c154',
    'solar_beam.py': '5463e103392e24df7cc560003740b7e425aba766a0d1bba90ff4428606849155',
    'state.py': 'abd05c68ed2a4e225ddc11ca535c22d305c0269154837a0e1808d0788953b474',
    'sustain.py': '0b575a55f091312679058e0ab990116b1f2348f163654ae777e293c1e7b51b24',
    'transform.py': '5ff5f4613ec84b6ca7a72efec3ffd6b64dcf28d1f1672c633428a8e5dc45e20b',
    'transition.py': '31205f39448b62fcc88d341fab4148ff8324eed71f5d4c53f5cc1542f6ad9a62',
    'variable_moves.py': '0d3655aac5b547782457be46ebfee0b8b66ece3a360d05d4ec34cebbf801ea6d',
    'weather.py': '3c861027e16d27917fa47fa5cf5d6dc0c68d3a74af282108dfb94369d4db57e5',
}


def _domain_certificate(root):
    """Return the first drifting module and no identity, or the identity of the checked bytes.

    Preserve the aggregate formula (name, NUL, bytes, NUL in module order), using each
    file's one read for both its pin check and the identity carried by the plan.
    """
    if tuple(DOMAIN_PINS) != tuple(name+".py" for name in DOMAIN_MODULES):
        return "DOMAIN_MODULES", None
    domain = sha256()
    for name, expected in DOMAIN_PINS.items():
        data = (root/name).read_bytes()
        if sha256(data).hexdigest() != expected:
            return name, None
        domain.update(name[:-3].encode()+b"\0"+data+b"\0")
    return None, domain.hexdigest()


def _domain_drift(root):
    """The first drifting domain module, or None when every ordered pin matches."""
    return _domain_certificate(root)[0]


def _host(value):
    if hasattr(value, "_asdict"):
        return {name: _host(item) for name, item in value._asdict().items()}
    if isinstance(value, dict):
        return {name: _host(item) for name, item in value.items()}
    if hasattr(value, "tolist"):
        return value.tolist()
    return value


def _at(table, family, field, index, default=0):
    group = table.get(family)
    return default if group is None else group[field][index]


def _opt(table, family, field, index, default=0):
    """Fidelity tier D's appended table fields (SecondaryTable.contact_status, effect_spore; DamageMoveTable.hits):
    an authored host table without the field has no such consumer."""
    group = table.get(family)
    values = None if group is None else group.get(field)
    return default if values is None else values[index]


def _stick(table, data, side, active):
    """Stick (critical.ratio): the side's active is a Farfetch'd that holds Stick, or that a foe active holding Stick may
    Trick it to (a superset); a host table without the fields (pre-Stick) has none."""
    group = table.get("critical") or {}
    stick, farfetchd = group.get("stick"), group.get("farfetchd")
    if stick is None or farfetchd is None or not farfetchd[data["species"][side][active[side]]]:
        return False
    return bool(stick[data["item"][side][active[side]]] or stick[data["item"][1-side][active[1-side]]])


def _counter(data, name, side, slot):
    """A party volatile count (fidelity M2's perish, yawn and partial-trap leaves); 0 for a state without the leaf."""
    return data.get(name, ((0,)*6,)*2)[side][slot]


def _formula_fixed(table, move):
    """Gen 3 batch W03: Endeavor and Super Fang (formula_moves.endeavor / half_hp) are damageCallback rows. getDamage
    returns at sim/battle-actions.ts:1665, before the crit roll (:1682-1701) and the damage roll, and the step clears the
    crit flag and replaces the damage on these rows, so neither draws[s][4] nor draws[s][5] is read for them. The two rows
    are named explicitly: Psywave (formula_moves.psywave) is neither admitted nor dispatched by W03. A host table without
    formula_moves has none."""
    return bool(_opt(table, "formula_moves", "endeavor", move, False) or _opt(table, "formula_moves", "half_hp", move, False))


# Gen 3 batch W03b amendment (X10): the random_power axis is DECLARED, no longer refused. Psywave reads only
# r = 50 + v % PSYWAVE_MODULUS (formula_moves.psywave_percent); 101 divides finite_law.RANDOM_POWER_BOUND (30300), so this
# one observation partitions random_power.{s} into exactly 101 cells of mass 1/101: exact, not a class approximation.
RANDOM_POWER_OBSERVATION = Observation("modulo", PSYWAVE_MODULUS)
# Gen 3 batch W15 (M11c; VERDICT-W03b section 3): the other three readers of the same stream, restated without importing
# JAX (random_power.py:63 MAGNITUDE_MODULUS 100, :69 PRESENT_MODULUS 10, :151 tri_attack_status draw % 3). Each modulus
# divides 30300, so each observation is exact; a seat's declared observations REFINE the axis by every reading reachable
# for that seat (never the Psywave-only partition when another reading is reachable). Over the cap stays a whole-root
# refusal (CHANCE_CARDINALITY_CAP).
MAGNITUDE_OBSERVATION = Observation("modulo", 100)
PRESENT_OBSERVATION = Observation("modulo", 10)
TRI_ATTACK_OBSERVATION = Observation("modulo", 3)
# Tri Attack's secondary chance (random_power.py:75 TRI_ATTACK_CHANCE) and its statuses brn, par, frz
# (random_power.py:76 TRI_ATTACK_STATUSES, as mechanics BRN 2, PAR 1, FRZ 6).
TRI_ATTACK_CHANCE = 20
TRI_ATTACK_STATUSES = (2, 1, 6)
_RANDOM_POWER_READERS = ((("formula_moves", "psywave"), RANDOM_POWER_OBSERVATION),
                         (("random_power", "magnitude"), MAGNITUDE_OBSERVATION),
                         (("random_power", "present"), PRESENT_OBSERVATION),
                         (("random_power", "tri_attack"), TRI_ATTACK_OBSERVATION))


def _random_power_observations(table, selected):
    """Gen 3 batches W03b and W15: per seat, the random_power observations of every reader in that seat's closed
    selected-move set (its chosen move plus every callable slot a Sleep Talk it may execute can select, and an Encore lock):
    Psywave v % 101 (formula_moves.psywave), Magnitude v % 100, Present v % 10 and Tri Attack v % 3 (MoveTable.random_power).
    The step reads the EXECUTING side's column, so a seat's own move declares random_power.{that seat}, never the other one.
    A seat with no live move has none; a host table without a family has none of its rows."""
    return tuple(tuple(observation for (family, field), observation in _RANDOM_POWER_READERS
                       if any(bool(_opt(table, family, field, move, False)) for move in selected[s]))
                 for s in range(2))


def _random_power_seats(table, selected):
    """Gen 3 batch W03b, extended by W15: per seat, whether its closed selected-move set holds any random_power reader
    (Psywave, Magnitude, Present or Tri Attack; _random_power_observations)."""
    return tuple(bool(observations) for observations in _random_power_observations(table, selected))


def _random_power_reachable(table, selected):
    """Whether either seat declares the random_power axis (any of _random_power_seats)."""
    return any(_random_power_seats(table, selected))


# Gen 3 batch W13 (WIRE-RULINGS X12, M09b.R1; g01_multi_hit.md 3.2 row residual_ties), bound at the wave-1 integration
# (VERDICT-CLEARANCE section 1, "Integration brief section 4"): finite_law.RESIDUAL_TIES_COORDINATES registers the eight
# frozen columns, so RESIDUAL_TIES_COORDINATE_UNREGISTERED is RETIRED. The order-10 Ingrain, Nightmare and Curse pairs read
# columns 0, 1 and 2 (transition.py's tie concatenation, residual_tie_draws[:,k] ^ side; RESIDUAL_TIE_COLUMN) and only
# when BOTH actives hold that kind at equal end Speed: a lone holder's partner event is a no-op whatever the bit. So a
# column is REACHABLE (and branches) only when each seat may hold the kind at this step's residual; Speed is not
# checked (both Speed orders are covered by over-declaring). Columns 3-7 have no reader in transition.py (3 Uproar,
# 4 Taunt, 5 Disable, 6 the delayed order-11 pair, 7 spare: later waves) and are inactive with that reason.
# Same program as chance_consumers (the consumer program is copied unchanged between the two planners).
RESIDUAL_TIES_KINDS = (("ingrain", 0), ("nightmare", 1), ("curse", 2))   # (kind, frozen column)
RESIDUAL_TIES_BITS = {"ingrain": RESIDUAL_VOLATILE_BITS & (1 << 3), "nightmare": RESIDUAL_VOLATILE_BITS & (1 << 18),
                      "curse": RESIDUAL_VOLATILE_BITS & (1 << 19)}   # ROOTED, NIGHTMARE, CURSED (residual_volatiles)
# Ways a Curse user can be Ghost-type at use other than its own typing: Color Change (a Ghost-type hit), Trace (copying
# Color Change), Transform (copying a Ghost). Callers (Metronome, Assist, Mimic, Sketch) are unwired (callers.py is
# module-only), so they cannot reach these moves yet; their wire batch must extend this predicate.
RESIDUAL_TIES_GHOST_ABILITIES = frozenset(("colorchange", "trace"))
RESIDUAL_TIES_GHOST_MOVES = frozenset(("transform",))
# Columns whose ORDER can change the successor and that the native consumer cannot reproduce: the version-1 native
# ordinary step and resume wire carry no residual_ties operand (ordinary_law.NATIVE_STEP_CHANCE, conditioned_future.
# CAPSULE_FIELDS; Rust unchanged), and future_state maps neither NIGHTMARE nor CURSED. The Nightmare and Curse pairs decide
# which side faints first (transition.py's battle_continues gate), so a reachable column 1 or 2 keeps a NAMED whole-root
# refusal, never a silent native zero. Column 0 (Ingrain) is state-inert (each heal touches only its holder, nothing at
# subOrder 1 can end the battle): it is DECLARED and branches, and both cells have the same successor state.
RESIDUAL_TIES_NATIVE_ORDER_COLUMNS = frozenset((1, 2))
RESIDUAL_TIES_REFUSAL = "RESIDUAL_TIES_NATIVE_ORDER_UNSUPPORTED"


def _residual_tie_holders(metadata, data, selected, participants, abilities):
    """Gen 3 wave-1 integration: {kind: (seat 0, seat 1)}, whether that seat's active may hold the kind's volatile when
    this step's order-10 residual runs. Over-declared (never under): an existing bit on ANY party member of the seat (a
    Baton Pass recipient inherits ROOTED / CURSED; a benched stale bit only splits a cell); Ingrain in the seat's own
    closed selected set (self target); Nightmare in the OPPOSING seat's closed set; Curse in the opposing seat's closed
    set while that user may be Ghost-type at use (its participants' current types, a Color Change or Trace ability in
    its Trace / Transform-closed abilities, or a Transform it may execute). The closed selected sets already contain the
    effective selected or called move (Sleep Talk callables, an Encore lock). Names come from the vocabulary, the same
    name-keyed rows residual_volatiles.from_metadata builds the kernel table from."""
    names = metadata["vocabulary"]["moves"]
    types = metadata["vocabulary"]["types"]
    vocabulary_abilities = metadata["vocabulary"].get("abilities", ())
    ghost = types.index("ghost") if "ghost" in types else -1
    named = [{names[move] for move in selected[s] if 0 <= move < len(names)} for s in range(2)]
    held = lambda s, kind: any(int(data["volatile"][s][p]) & RESIDUAL_TIES_BITS[kind] for p in range(6))

    def ghost_user(s):
        return ((ghost >= 0 and any(ghost in tuple(data["types"][s][p]) for p in participants[s]))
                or any(0 <= a < len(vocabulary_abilities) and vocabulary_abilities[a] in RESIDUAL_TIES_GHOST_ABILITIES
                       for a in abilities[s])
                or bool(named[s] & RESIDUAL_TIES_GHOST_MOVES))
    return {"ingrain": tuple(held(s, "ingrain") or "ingrain" in named[s] for s in range(2)),
            "nightmare": tuple(held(s, "nightmare") or "nightmare" in named[1-s] for s in range(2)),
            "curse": tuple(held(s, "curse") or ("curse" in named[1-s] and ghost_user(1-s)) for s in range(2))}


def _random_power_damage(table, move):
    """Gen 3 batch W15: Magnitude and Present resolve a positive base power at ModifyMove on every non-heal branch
    (random_power.resolve_power), so getDamage reaches the crit roll and the damage roll although the static power is 0.
    Present's heal branch reads neither; declaring both on that branch only splits a cell (over-declared)."""
    return bool(_opt(table, "random_power", "magnitude", move, False) or _opt(table, "random_power", "present", move, False))


def _tri_attack(table, move):
    """Gen 3 batch W15: Tri Attack's secondary (random_power.secondary_chance 20; its status from secondary_status)."""
    return bool(_opt(table, "random_power", "tri_attack", move, False))


def _formula_random_damage(table, move):
    """Gen 3 batch W03: whether a move reads the crit and damage-roll draws through the ordinary damage path.
    Eruption / Water Spout (formula_moves.hp_scaled) do at every HP: the scaled base power is at least 1
    (sim/battle-actions.ts:1679), so getDamage always reaches the crit roll. False Swipe (basePower 40) does through its
    static power. Endeavor and Super Fang never do (_formula_fixed)."""
    return ((table["power"][move] > 0 or bool(_opt(table, "formula_moves", "hp_scaled", move, False)))
            and not _formula_fixed(table, move))


@dataclass(frozen=True)
class ConsumerPlan:
    law: FinitePlan
    native_input: mapping.NativeInput
    native_actions: mapping.NativeActions
    reachable_moves: tuple[tuple[int, ...], tuple[int, ...]]
    reachable_participants: tuple[tuple[int, ...], tuple[int, ...]]
    source_certificate: tuple[tuple[str, str], ...]
    table_certificate: tuple
    metadata: dict
    cap: int

    @property
    def cardinality(self):
        return self.law.cardinality

    @property
    def axes(self):
        return self.law.axes

    def bounded_cases(self):
        return self.law.bounded_cases(self.cap)

    def canonical_successor(self, state, index):
        """Any returned REFUSED invalidates the whole slot, not only this case."""
        return mapping.canonical_jax_future(state, index, self.metadata,
            certificate=self.native_input.certificate)


def plan_for_state(state, index, actions, table, metadata, *, cap, native_input=None,
                   exact_move_slots=False):
    """Precount an exact conservative source partition; emit no sampled prefix.

    ``cap`` is mandatory and must be prospectively bound by the panel entry.
    Over-cap roots remain unknown fixed slots, never simplified or redrawn.
    Table arrays are the ACTUAL supplied kernel tables, not metadata guesses.
    """
    raw = ()
    original = None

    def refuse(code, detail):
        return mapping.Refused((mapping.Gap("chance_plan", code, detail),), raw,
            raw_actions=original)

    try:
        if type(cap) is not int or cap <= 0:
            return refuse("INVALID_EXPLICIT_CASE_CAP", "A positive explicit per-slot cap is required")
        original = mapping._freeze(actions)
        raw = mapping._freeze(mapping._sample(state, index))
        actual = tuple((name, sha256((Path(__file__).parent/name).read_bytes()).hexdigest())
                       for name in SOURCE_PINS)
        if actual != tuple(SOURCE_PINS.items()):
            return refuse("CONSUMER_SOURCE_DRIFT", repr(actual))
        drift, domain = _domain_certificate(Path(__file__).parent)
        if drift is not None:
            return refuse("CONSUMER_DOMAIN_DRIFT", drift)
        native = (mapping.native_input_from_jax(state, index, metadata)
                  if native_input is None else native_input)
        if isinstance(native, mapping.Refused):
            return native
        if native_input is not None:
            if not isinstance(native,mapping.NativeInput):
                return refuse("PROVIDED_NATIVE_INPUT_REQUIRED", "Explicit complete native correspondence required")
            expected=mapping.canonical_jax_future(state,index,metadata,certificate=native.certificate)
            physical=mapping.canonical_native_future(native.state,native.certificate)
            if isinstance(expected,mapping.Refused):return expected
            if isinstance(physical,mapping.Refused):return physical
            if expected.key!=physical.key:
                return refuse("PROVIDED_NATIVE_INPUT_MISMATCH", "Provided original-static correspondence differs from current physical state")
        bound_actions = mapping.native_actions_from_jax(state, index, actions, native,
            exact_move_slots=exact_move_slots)
        if isinstance(bound_actions, mapping.Refused):
            return bound_actions
        data = mapping._sample(state, index)
        if data["pending_residual"]:
            # A resumed suspended turn replays its saved blocks (residual_draws.., and effect_draws at transition.py:
            # 583-585), never fresh coordinates: conditional_law plans those roots. The input mapper refuses them first.
            return refuse("SUSPENDED_ROOT_SAVED_BLOCKS", "A pending-residual root reads its saved draws and effect blocks")
        t = _host(table._asdict() if hasattr(table, "_asdict") else table)
        if not isinstance(t, dict):
            return refuse("UNRECOGNIZED_KERNEL_TABLE", "MoveTable or an exact host dictionary required")
        moves_count = len(metadata["vocabulary"]["moves"])
        if any(_at(t, 'secondary', 'contact', move) and _at(t, 'phazing', 'move', move)
               for move in range(moves_count)):
            return refuse('CONTACT_PHAZING_OVERLAP',
                'The shared auxiliary stream requires mutually exclusive dispatched moves')
        # Fidelity tier D: the contact abilities read one roll per action; a multi-hit contact move would need one per hit.
        if any(_at(t, 'secondary', 'contact', move) and _opt(t, 'damage_moves', 'hits', move, 1) > 1
               for move in range(moves_count)):
            return refuse('CONTACT_MULTIHIT',
                'One contact-ability roll per action cannot serve a DamagingHit per hit')
        if any(len(t[name]) != moves_count for name in ("power", "accuracy", "always_hit", "priority")):
            return refuse("TABLE_VOCABULARY_SHAPE", "Move table/vocabulary lengths must agree")
        active = data["active"]
        requests = _seat_requests(data)
        forced = [bool(f) for f in requests.forced[0]]
        replacement = bool(requests.replacement[0])
        live_move = [not replacement and original[s] < 4 for s in range(2)]
        selected = [set() for _ in range(2)]
        participants = [{active[s]} for s in range(2)]
        for s in range(2):
            if original[s] >= 4 and (not replacement or forced[s]):
                bench = [p for p in range(6) if p != active[s]]
                participants[s].add(bench[original[s]-4])
            if live_move[s]:
                move = data["charge_move"][s][active[s]] or data["moves"][s][active[s]][original[s]]
                if bound_actions.choices[s] == "struggle":
                    move = t["struggle"]
                selected[s].add(move)

        # Two actions, but either may dispatch a caller/Encore. Monotone closure
        # safely includes all callable slots (zero PP selection still consumes
        # the rank draw) and last-move overrides activated by the earlier foe.
        changed = True
        while changed:
            before = tuple(tuple(sorted(x)) for x in selected)
            for s in range(2):
                p = active[s]
                if any(_at(t, "sleep_talk", "move", move) for move in selected[s]):
                    selected[s].update(move for move in data["moves"][s][p]
                        if _at(t, "sleep_talk", "callable", move))
                if live_move[s] and any(_at(t, "encore", "move", move) for move in selected[1-s]):
                    kind, slot = data['last_action_kind'][s], data['last_action_index'][s]
                    if kind == 2 and 0 <= slot < 4:
                        last = data['moves'][s][p][slot]
                        if (data['pp'][s][p][slot] > 0 and _at(t, 'encore', 'allowed_last', last)):
                            selected[s].add(last)
                if any(_at(t, "phazing", "move", move) for move in selected[1-s]):
                    participants[s].update(p for p in range(6) if data["hp"][s][p] > 0)
            changed = before != tuple(tuple(sorted(x)) for x in selected)
        # Gen 3 batch W03b amendment: computed on the CLOSED set (Sleep Talk callables and Encore included), declared below.
        random_power_seats = _random_power_seats(t, selected)
        # Gen 3 batch W15: every reading of the axis reachable for each seat (Magnitude, Present, Tri Attack join Psywave).
        random_power_observations = _random_power_observations(t, selected)

        # A reachable Trace entrant may gain the opposing current ability.
        # Close both seats together before declaring an existing chance axis
        # inactive. This is a conservative source closure, not a sampled path.
        abilities=[{data["ability"][s][p] for p in participants[s]} for s in range(2)]
        trace_table=(t.get('entry') or {}).get('trace')
        changed=True
        while changed:
            before=tuple(frozenset(values) for values in abilities)
            for s in range(2):
                if trace_table is not None and any(trace_table[ability] for ability in abilities[s]):
                    abilities[s].update(abilities[1-s])
            changed=before!=tuple(frozenset(values) for values in abilities)
        # Transform (gpu_engine/transform.py) draws nothing, but a selected Transform copies the foe active's ability, so a
        # copied Static, Synchronize, Hustle, Compound Eyes, Sand Veil or weather ability can switch on an existing axis
        # this step. Close it with the Trace closure (both copy the opposing current ability) to one fixed point.
        transform_move=(t.get('transform') or {}).get('move')
        transforms=[transform_move is not None and any(transform_move[move] for move in selected[s]) for s in range(2)]
        changed=any(transforms)
        while changed:
            before=tuple(frozenset(values) for values in abilities)
            for s in range(2):
                if transforms[s] or (trace_table is not None and any(trace_table[ability] for ability in abilities[s])):
                    abilities[s].update(abilities[1-s])
            changed=before!=tuple(frozenset(values) for values in abilities)
        statuses = [{data["status"][s][p] for p in participants[s]} for s in range(2)]
        for s in range(2):
            if (any(_at(t, 'secondary', 'contact', move) for move in selected[s])
                    and any(_at(t, 'secondary', 'static', ability)
                            for ability in abilities[1-s])):
                statuses[s].add(1)  # conservative own-contact paralysis closure
            # Fidelity tier D: Poison Point psn, Flame Body brn, Effect Spore slp/par/psn on the contact attacker.
            if any(_at(t, 'secondary', 'contact', move) for move in selected[s]):
                for ability in abilities[1-s]:
                    if _opt(t, 'secondary', 'contact_status', ability):
                        statuses[s].add(_opt(t, 'secondary', 'contact_status', ability))
                    if _opt(t, 'secondary', 'effect_spore', ability, False):
                        statuses[s].update((5, 1, 3))
            for move in selected[1-s]:
                statuses[s].add(_at(t, "effects", "status", move))
                statuses[s].add(_at(t, "secondary", "status", move))
                # Gen 3 batch W15 (X20): a foe's Tri Attack may land brn, par or frz on this seat before its own move and
                # the residual (the thaw and full-paralysis gates, the major-status residual order, Synchronize below).
                if _tri_attack(t, move):
                    statuses[s].update(TRI_ATTACK_STATUSES)
        # Fresh status from either a move or a contact ability may reflect onto
        # the other seat before its queued action or residual ordering. Use the
        # actual table and Trace-closed current abilities, never base ability.
        changed=True
        while changed:
            before=tuple(frozenset(values) for values in statuses)
            for s in range(2):
                if any(_at(t,'secondary','synchronize',a) for a in abilities[s]):
                    statuses[1-s].update(3 if value==4 else value
                        for value in tuple(statuses[s]) if value in (1,2,3,4))
            changed=before!=tuple(frozenset(values) for values in statuses)
        weather = {data["weather"], 0}  # suppression may disappear after a KO
        for s in range(2):
            weather.update(_at(t, "weather", "move_weather", move) for move in selected[s])
            weather.update(_at(t, "entry", "weather_ability", ability) for ability in abilities[s])
        haze = any(_at(t, "effects", "haze", move) for choices in selected for move in choices)
        stages = [[{data["boosts"][s][p][field] for p in participants[s]} for field in (5, 6)] for s in range(2)]
        for s in range(2):
            for position, field in enumerate((5, 6)):
                if haze or len(participants[s]) > 1:
                    stages[s][position].add(0)
                delta = {_at(t, "effects", "self_boosts", move, [0]*7)[field] for move in selected[s]}
                start = tuple(stages[s][position])
                # Include both orderings of Haze then self boost and vice versa.
                stages[s][position].update(max(-6, min(6, value+change))
                    for value in tuple(stages[s][position]) for change in delta)
                # Gen 3 batch W01 amend (R2's S02 rows, mechanics batch 1's Flash): the foe's primary target stage change on this
                # seat's accuracy/evasion (transition.py effects.target_boosts, moveHit's boosts; Sand Attack accuracy -1 at
                # data/moves.ts:15674-15676) lands before this seat's later move reads it. With this seat's own self boost, in
                # either order (clipping makes the order matter), and with Haze already closed in `start`.
                foe_changes = {_opt(t, "effects", "target_boosts", move, [0]*7)[field] for move in selected[1-s]} - {0}
                # Gen 3 batch R1 amend: the foe's SECONDARY target drop on this seat's accuracy/evasion
                # (secondary.apply_chance_effects, SecondaryTable.target_drops: Muddy Water accuracy -1 at
                # data/moves.ts:12417-12422, Octazooka at :12955-12960, Mud-Slap) lands the same way. A seat's one move
                # makes at most one foe change per step, so the union stays one change per path.
                foe_changes |= {_opt(t, "secondary", "target_drops", move, [0]*7)[field] for move in selected[1-s]} - {0}
                for value in start:
                    for own in delta | {0}:
                        for change in foe_changes:
                            stages[s][position].update((max(-6, min(6, max(-6, min(6, value+own))+change)),
                                                        max(-6, min(6, max(-6, min(6, value+change))+own))))
        # Transform copies the foe's accuracy and evasion stages too (its own and the foe's later moves read them).
        for s in range(2):
            if transforms[s]:
                for position in range(2):
                    stages[s][position].update(stages[1-s][position])

        observations = {name: [] for name, _ in COORDINATES}
        reasons = {}

        def use(name, *obs):
            observations[name].extend(obs)

        def inactive(name, reason):
            reasons[name] = reason

        for s in range(2):
            prefix = f"draws.{s}."
            # Earlier opposing status/secondary may activate the later gate.
            if live_move[s] and 6 in statuses[s]:
                use(prefix+"1", Observation("less_than", 20))
            if live_move[s] and 1 in statuses[s]:
                use(prefix+"2", Observation("less_than", 25))
            # Fidelity B: a foe's Signal Beam may confuse this side before its own move this turn. Gen 3 batch W01 amend: so may
            # the foe's primary confusion (effects.confuse: Swagger, Confuse Ray, Flatter, Supersonic, Sweet Kiss, Teeter Dance;
            # data/conditions.ts:165-175 sets it, data/mods/gen4/conditions.ts:65-85 rolls randomChance(1,2) and getDamage for
            # the self-hit). The self-hit's damage roll follows from this axis below (random_damage).
            if live_move[s] and (any(data["confusion_counter"][s][p] for p in participants[s])
                    or any(_at(t, "secondary", "confusion", move) or _opt(t, "effects", "confuse", move, False)
                           for move in selected[1-s])):
                use(prefix+"3", Observation("less_than", 50))
            # Gen 3 batch W03: _formula_random_damage replaces `t["power"][move] > 0` (it equals it on every other row).
            # Gen 3 batch W15: _random_power_damage adds Magnitude and Present (static power 0, drawn power at ModifyMove).
            random_damage = any(_formula_random_damage(t, move) or _at(t, "variable_moves", "hidden_power", move)
                or _at(t, "variable_moves", "returns", move) or _at(t, "variable_moves", "frustration", move)
                or _at(t, "variable_moves", "hp_dependent", move) or _random_power_damage(t, move)
                for move in selected[s])
            random_damage |= bool(observations[prefix+"3"])
            if random_damage:
                use(prefix+"4", Observation("less_than", 1), Observation("less_than", 2))
                # Stick: a Farfetch'd holding it crits below 4 (ratio 3, 1/4). With a high-crit move its ratio is 4 (1/3),
                # which no [0,16) cut represents (critical.CRIT_THRESHOLD): refused; no randbats Farfetch'd has one.
                if live_move[s] and _stick(t, data, s, active):
                    if any(_at(t, "critical", "high", move) for move in selected[s]):
                        return refuse("CRIT_RATIO_UNREPRESENTABLE",
                                      "Stick on a high-crit move is Gen 3 critRatio 4 (1/3), not a [0,16) cut")
                    use(prefix+"4", Observation("less_than", 4))
                use(prefix+"5", Observation("identity"))
            accuracy = set()
            reachable_hustle = any(_at(t, "combat", "hustle", ability) for ability in abilities[s])
            compound=(t.get('combat') or {}).get('compound_eyes')
            sand=(t.get('weather') or {}).get('sand_veil')
            for move in selected[s]:
                if (not t['always_hit'][move]
                        and (type(t['accuracy'][move]) is not int or not 0 <= t['accuracy'][move] <= 100)):
                    return refuse('ACCURACY_DOMAIN',
                        'Actual numeric kernel accuracy must be an integer in0..100 before partitioning')
                # Gen 3 batch W02 (ohko.accuracy at the transition accuracy step): an OHKO move reads draws[s][6] < 30 + (user
                # level - target level) with no stage, ability or weather term, and reads nothing when the user is the lower
                # level (-immune|[ohko] returns before the roll, data/mods/gen3/scripts.ts:368-377,386). Levels never change
                # in a step (Transform keeps them), so every reachable user/target pair gives the whole threshold set.
                if _at(t, "ohko", "ohko", move):
                    accuracy.update(Fraction(30+data["level"][s][p]-data["level"][1-s][q])
                        for p in participants[s] for q in participants[1-s]
                        if data["level"][s][p] >= data["level"][1-s][q])
                    continue
                # Gen 3 batch W03: a failed Endeavor (user HP >= target HP, data/mods/gen4/moves.ts:423-428) returns at Try
                # (data/mods/gen3/scripts.ts:302-304), before this roll. Either HP can change earlier in the same step (the
                # other actor moves first), so Endeavor keeps its ordinary thresholds below for every reachable stage pair:
                # over-declaring a cut the step does not reach only splits a cell.
                for climate in weather:
                    always = t["always_hit"][move]
                    value = t["accuracy"][move]
                    if _at(t, "weather", "thunder", move):
                        always |= climate == 1
                        value = 50 if climate == 2 else value
                    if always:
                        continue
                    for a in stages[s][0]:
                        for e in stages[1-s][1]:
                            types = {None}
                            if reachable_hustle:
                                types = {t["type"][move]}
                                if _at(t, "variable_moves", "hidden_power", move):
                                    types = {data["hidden_power_type"][s][p]
                                        or t["variable_moves"]["dark_type"] for p in participants[s]}
                            # Union only reachable ability/type/climate handlers.
                            # Trace entrants and weather suppression are already
                            # conservatively closed above, without a rollout.
                            for ability in abilities[s]:
                                for target in abilities[1-s]:
                                    for typ in types:
                                        hustle=bool(typ is not None and _at(t,'combat','hustle',ability)
                                            and _at(t,'combat','physical_type',typ))
                                        accuracy.add(Fraction(mechanics.accuracy_count(value,a,e,
                                            hustle=hustle,compound_eyes=bool(compound is not None and compound[ability]),
                                            sand_veil=bool(climate==3 and sand is not None and sand[target]))))
            use(prefix+"6", *(Observation("less_than", value) for value in sorted(accuracy)))
            # Fidelity M2: Wrap's partial-trap duration is 3+draws[s][7] (the attacker's column). Gen 3 batch W01 amend: the
            # primary confusion's duration random(2,6) = 2+draws[s][7] (transition.py effects.confuse; data/conditions.ts:174).
            if any(_at(t, "effects", "status", move) == 5 or _at(t, "encore", "move", move)
                    or _at(t, "secondary", "confusion", move) or _at(t, "effects", "wrap", move)
                    or _opt(t, "effects", "confuse", move, False) for move in selected[s]):
                use(prefix+"7", Observation("identity"))
            if any(_at(t, "effects", "protect", move) or _at(t, "effects", "endure", move) for move in selected[s]):
                # Input mapper admits only denominators0/2/4/8. Haze does not
                # change stall; no within-turn actor can increment it twice.
                denominator = data["protect_counter"][s][active[s]]
                use(prefix+"8", Observation("less_than", 8//max(1, denominator)))
            if any(_at(t, "phazing", "move", move) for move in selected[s]):
                use(f"phazing.{s}", *(Observation("modulo", count) for count in range(1, 6)))
            if (any(_at(t, 'secondary', 'contact', move) for move in selected[s])
                    and any(_at(t, 'secondary', 'static', ability)
                            for ability in abilities[1-s])):
                use(f'phazing.{s}', Observation('less_than', 20))
            # Fidelity tier D (secondary.apply_contact): Poison Point and Flame Body <20 as Static; Effect Spore's chance <6
            # and its slp/par/psn draw//2 (<2, <4); an Effect Spore sleep lasts 2+effect[s][2] (the attacker's side).
            if any(_at(t, 'secondary', 'contact', move) for move in selected[s]):
                if any(_opt(t, 'infatuation', 'cute_charm', ability, False) for ability in abilities[1-s]):
                    use(f'phazing.{s}', Observation('less_than', 20))
                if any(_opt(t, 'secondary', 'contact_status', ability) for ability in abilities[1-s]):
                    use(f'phazing.{s}', Observation('less_than', 20))
                if any(_opt(t, 'secondary', 'effect_spore', ability, False) for ability in abilities[1-s]):
                    use(f'phazing.{s}', Observation('less_than', 2), Observation('less_than', 4), Observation('less_than', 6))
                    use(f'effect.{s}.2', Observation('identity'))
            for move in selected[s]:
                chance = _at(t, "secondary", "chance", move)
                if chance:
                    # A reachable entrant/copy cannot produce a multiplier
                    # other than1 or2 in this bound source; union both safely.
                    use(f"secondary.{s}", Observation("less_than", chance), Observation("less_than", 2*chance))
                # Gen 3 batch W15: Tri Attack's static SecondaryTable chance is 0; secondary.apply reads 20 (doubled by Serene
                # Grace) through random_power.secondary_chance on this same coordinate.
                if _tri_attack(t, move):
                    use(f"secondary.{s}", Observation("less_than", TRI_ATTACK_CHANCE),
                        Observation("less_than", 2*TRI_ATTACK_CHANCE))
            if any(_at(t, "sleep_talk", "move", move) for move in selected[s]):
                for p in participants[s]:
                    count = sum(bool(_at(t, "sleep_talk", "callable", move)) for move in data["moves"][s][p])
                    use(f"sleep_talk.{s}", Observation("modulo", max(1, count)))
            # Gen 3 batch W03b amendment (X10): a Psywave this seat may execute reads its own random_power column. Gen 3 batch
            # W15: so do its Magnitude, Present and Tri Attack; the seat's axis is refined by all of their observations.
            if random_power_seats[s]:
                use(f"random_power.{s}", *random_power_observations[s])

        # Binary physical coins stay binary unless all uses are immaterial by
        # source/domain proof. Do not infer inactivity from one rollout/order.
        if all(live_move):
            use("draws.0.0", Observation("identity"))
        both_switch = all(original[s] >= 4 and (not replacement or forced[s]) for s in range(2))
        any_voluntary_switch = not replacement and any(original[s] >= 4 for s in range(2))
        if both_switch:
            use("draws.0.11", Observation("identity"))
            if replacement and t.get("entry") is not None:
                use("draws.1.10", Observation("identity"))
            elif not replacement and t.get("entry") is not None:
                use("entry_ties.0", Observation("identity"))
        if any_voluntary_switch and t.get("entry") is not None:
            inactive("draws.1.10", "Non-resuming first voluntary runSwitch reads draws.1.10 (selector transition.py:967, ordinary run-switch use transition.py:1088-1092; chance_hooks.cjs:521-527) for one entrant only (ord_entering has one True side); onAnySwitchIn White Herb touches only its own holder and commutes, so the coin cannot change the outcome")
        seed = [any(data["volatile"][s][p] & 4 for p in participants[s]) or
                any(_at(t, "sustain", "seed", move) for move in selected[1-s]) for s in range(2)]
        if not replacement and all(seed):
            use("draws.0.10", Observation("identity"))
        if not replacement and all(statuses[s] & {2, 3, 4} for s in range(2)):
            use("draws.1.9", Observation("identity"))
        # §6: the appended effect stream (fidelity R, design 2.1; M2's residual consumers). transition.py:583-585 reads
        # ChanceInputs.effect; a resumed suspended turn reads the saved block instead (refused above).
        for s in range(2):
            # Attract can land before the slower actor's move in this step.
            # selected includes callable Sleep Talk and Encore closure.
            if live_move[s] and (any(data['volatile'][s][p] & 128 for p in participants[s])
                    or any(_opt(t, 'infatuation', 'attract', move, False) for move in selected[1-s])):
                use(f'effect.{s}.4', Observation('less_than', 1))
            # Bonemerang's second hit (transition.py:1158-1198, run when damage_moves.hits>1 at :1385-1386): its own critical
            # roll effect[s][0] (critical.is_critical: below 2 for a high-crit move, else below 1; below 1 without the
            # table) and damage roll 85+effect[s][1]. Callers and Encore are already in the selected closure.
            critical = (t.get("critical") or {}).get("high")
            second_hit = [move for move in selected[s] if _at(t, "damage_moves", "hits", move) > 1]
            if second_hit:
                use(f"effect.{s}.0", *(Observation("less_than", 2 if critical is not None and critical[move] else 1)
                                       for move in sorted(second_hit)))
                if _stick(t, data, s, active):
                    use(f"effect.{s}.0", Observation("less_than", 4))
                use(f"effect.{s}.1", Observation("identity"))
            # Yawn's residual sleep (transition.py:2643-2653): a holder whose count is 1 when this residual runs sleeps
            # for 2+effect[s][2], s the drowsy mon's own side. A Yawn landing this turn sets 2 (:1803-1811), which ends
            # at the next turn's residual, and only a holder that stays in keeps a count (entry.py, baton.py drop it).
            if not replacement and any(_counter(data, "yawn_counter", s, p) == 1 for p in participants[s]):
                use(f"effect.{s}.2", Observation("identity"))
        # Shed Skin may become statused or be copied by Trace during either action.
        # Preserve the exact 33/100 partition even when the current holder is healthy.
        for s in range(2):
            if not replacement and any(_opt(t,'entry','shed_skin',a,False) for a in abilities[s]):
                use(f'shed_skin.{s}',Observation('less_than',33))
        # The order-10 partial-trap pair (transition.py:2350-2357 with residual_order): effect[0][3] orders the two
        # Wrap holders' events at equal Speed. A seat holds a trap already or gets one from the other's Wrap (:2011-2016).
        trapped = [any(_counter(data, "partial_trap_counter", s, p) > 0 for p in participants[s])
                   or any(_at(t, "effects", "wrap", move) for move in selected[1-s]) for s in range(2)]
        if not replacement and all(trapped):
            use("effect.0.3", Observation("identity"))
        # Perish Song's order-12 pair (transition.py:2688-2709): effect[1][3] orders the two holders at equal Speed.
        # Perish Song gives every active without a count one (:1790-1798), so either seat's use reaches both.
        perish_song = any(_at(t, "effects", "perishsong", move) for choices in selected for move in choices)
        if not replacement and all(perish_song or any(_counter(data, "perish_counter", s, p) > 0 for p in participants[s])
                                   for s in range(2)):
            use("effect.1.3", Observation("identity"))
        # Gen 3 wave-1 integration (W13 binding): the order-10 Ingrain / Nightmare / Curse pairs (transition.py's tie
        # concatenation reads residual_tie_draws[:,0..2]). A column is reachable only when both seats may hold its kind
        # (_residual_tie_holders); a reachable Nightmare or Curse column refuses the whole root by name (the native consumer
        # cannot reproduce that order); a reachable Ingrain column is declared and branches.
        holders = _residual_tie_holders(metadata, data, selected, participants, abilities)
        for kind, column in RESIDUAL_TIES_KINDS:
            name = f"residual_ties.{column}"
            if replacement or not all(holders[kind]):
                inactive(name, f"The {kind} pair reads {name} only when both actives hold {kind} at equal Speed; "
                    + ("a replacement request runs no order-10 residual" if replacement else
                       "not both seats can hold it at this residual (existing bits, own/foe closed selected sets)"))
            elif column in RESIDUAL_TIES_NATIVE_ORDER_COLUMNS:
                return refuse(RESIDUAL_TIES_REFUSAL, f"Both seats may hold {kind} at this residual, so {name} orders a pair "
                    "that can decide which side faints first; the version-1 native consumer has no residual_ties operand "
                    "and cannot reproduce that order (no silent native zero)")
            else:
                use(name, Observation("identity"))
        for column in range(len(RESIDUAL_TIES_KINDS), RESIDUAL_TIES_COLUMNS):
            inactive(f"residual_ties.{column}", "Frozen reserved residual_ties column (3 Uproar, 4 Taunt, 5 Disable, "
                "6 the delayed order-11 pair, 7 spare): transition.py's tie concatenation reads only columns 0-2")
        inactive("draws.1.0","Speed Boost/Shed Skin paired callbacks change only their own holder; neither can KO or alter the frozen residual ordering")
        inactive("draws.0.9", "Selected item callbacks heal or boost only their own live holder; neither can KO, resurrect, or alter the frozen residual ordering or the other's callback")
        inactive("draws.1.11", "Encore residual callbacks change only own counter/lock and cannot KO or alter the other's callback")
        inactive("initial_tie", "Full input mapper refuses unresolved entry_pending; initialize has no eligible initial callback")
        for s in range(2):
            if not random_power_seats[s]:
                inactive(f"random_power.{s}", "No Psywave, Magnitude, Present or Tri Attack in this seat's closed selected set (Sleep Talk callables and Encore lock included); these four are the stream's only readers in transition.py")
        if not observations["entry_ties.0"]:
            inactive("entry_ties.0", "Full input mapper refuses pending_residual; non-resuming second voluntary runSwitch tie (transition.py:1088-1092, chance_hooks.cjs:528-529) is read only on a double voluntary switch with an entry table")
        if any(_at(t, "phazing", "move", move) for choices in selected for move in choices):
            inactive("entry_ties.1", "Full input mapper refuses pending_residual; on a non-resuming drag, chance_hooks.cjs:519-520 couples entry_ties.1 on the simulator side only — transition.py/phazing.py never reads it, at most one entrant enters (clearVolatile zeroes its boosts), and White Herb commutes")
        else:
            inactive("entry_ties.1", "Full input mapper refuses pending_residual; resuming is false and no phazing move is in the reachable closure, so entry_ties.1 is not read")

        axes = []
        for name, _ in COORDINATES:
            obs = tuple(dict.fromkeys(observations[name]))
            if obs:
                axes.append(Axis(name, obs, source_uses=CONSUMERS[name]))
            else:
                reason = reasons.get(name, "Conservative selected/caller/participant closure contains no live consumer for this coordinate; ordinary source gates exclude it")
                axes.append(Axis(name, (), inactive_reason=reason))
        law = FinitePlan(tuple(axes))
        if law.cardinality > cap:
            return refuse("CHANCE_CARDINALITY_CAP", f"required={law.cardinality}; cap={cap}; zero cases emitted")
        return ConsumerPlan(law, native, bound_actions,
            tuple(tuple(sorted(x)) for x in selected), tuple(tuple(sorted(x)) for x in participants),
            (*actual, ("transitive_kernel_domain", domain)), mapping._freeze(t), metadata, cap)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError, OSError) as error:
        return refuse("INVALID_CONSUMER_DOMAIN", str(error))


def _seat_requests(data):
    """gpu_engine.request_law for one sampled host game (lists of the state's fields)."""
    import numpy as np
    from types import SimpleNamespace
    from .request_law import seat_requests
    names = ("hp", "active", "forced_switch", "queued_switch_target")
    return seat_requests(SimpleNamespace(**{n: np.asarray(data[n])[None] for n in names if n in data}), xp=np)
