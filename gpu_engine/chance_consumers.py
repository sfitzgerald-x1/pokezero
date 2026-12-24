"""Source-bound conservative chance consumers; not a fidelity qualification.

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
from . import held_extra
from . import mechanics
from .chance_consumers_pins import DOMAIN_PINS, SOURCE_PINS
from .finite_law import (Axis, COORDINATES, ITEM_PICK_BOUND, ITEM_PICK_CONFUSION_MODULUS, Observation, PSYWAVE_MODULUS,
                         RESIDUAL_TIES_COLUMNS, Plan as FinitePlan)
from .finite_law import CRIT_THIRD_BOUND, CRIT_THIRD_HITS   # Gen 3 batch W18 (G8)
from .residual_volatiles import FAINT_CLEAR as RESIDUAL_VOLATILE_BITS   # Gen 3 batch W13 (_residual_tie_holders)


# Literal consumer inventory of the reviewed transition source. A coordinate
# can have several uses: retain their JOINT observations on that one axis.
CONSUMERS = {
    **{f"draws.{s}.{c}": (use,) for s in range(2) for c, use in (
        (1, "mechanics.before_move: thaw<20"),
        (2, "mechanics.before_move: paralysis<25"),
        (3, "mechanics.before_move: confusion>=50 (a confusion the foe's Signal Beam or effects.confuse primary confusion set earlier this step included; its self-hit reads draw 5)"),
        (4, "transition/pursuit: hit-1 critical at the full ratio (critical.is_critical; Gen 3 batch W18): <1, <2, <4, <8 for ratios 1, 2, 3, 5; not read at ratio 4 (crit_third.s.1); formula_moves: not read by Endeavor or Super Fang (damageCallback), read by Eruption, Water Spout and False Swipe"),
        (5, "transition/pursuit: damage85+draw; confusion damage reuses draw; formula_moves: not read by Endeavor or Super Fang (damageCallback), read by Eruption, Water Spout and False Swipe"),
        (6, "mechanics.accuracy_hit: pinned binary64/Q12 integer-roll predicates; ohko.accuracy: OHKO draw<30+user level-target level, not read on a level failure; formula_moves.endeavor_try: not read when Endeavor fails its Try (user HP >= target HP), declared conservatively"),
        (7, "transition primary sleep and primary confusion 2+draw on the original actor even after Magic Coat (transition.py:3338-3341, chance_hooks.cjs:561-569); encore.apply duration; secondary.apply_chance_effects Signal Beam confusion 2+draw; transition Wrap duration 3+draw; Gen 3 W06 locked_moves.after_hit lockedmove trueDuration 2+(draw&1) and Uproar duration 2+draw on a landed Thrash/Outrage/Petal Dance/Uproar; restrictions.disable_start Disable duration 2+draw (rolled by durationCallback before onStart's lastMove/PP check, so a rolled-but-failed Disable still reads it; a miss, Substitute or existing Disable fails before the draw); restrictions.spite PP loss 2+draw (rolled before the lastMove check)"),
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
        ("phazing", "phazing.choose_bench modulo bench count OR secondary.apply_contact Static/Poison Point/Flame Body/Cute Charm<20, Effect Spore<6 then its status draw//2 (<2, <4); dispatched Gen3 moves are disjoint; a W05 per-hit contact row (Double Kick and the contact multi-hit members) reads it for hit 1 only, its hits 2-5 read the seat's multihit columns 12-15"),
        ("secondary", "secondary.apply and secondary.apply_chance_effects: shared draw<chance*SereneGrace (Tri Attack's chance 20 through random_power.secondary_chance); Gen 3 W12: Fake Out's 100 and Snore's 30 flinch rows (gated_moves.with_flinch_rows, gated_moves.flinch_chance), the executing side's column"),
        ("sleep_talk", "sleep_talk.choose: draw modulo callable count before PP test"))},
    "entry_ties.0": ("transition resumed switch installation ordering OR non-resuming second voluntary runSwitch callback ordering (transition.py:1985-1989, chance_hooks.cjs:718-719)",),
    "entry_ties.1": ("transition resumed runSwitch callback ordering (transition.py:1861, non-resuming drag_entry_tie in chance_hooks.cjs:709-710 is simulator-only; transition.py/phazing.py never reads it)",),
    "initial_tie": ("transition.initialize unresolved initial entry ordering",),
    **{f"shed_skin.{s}": ("transition residual Shed Skin: independent roll<33 of 100",) for s in range(2)},
    # Fidelity R (design 2.1): the appended effect stream's consumers, finite_law.COORDINATES' effect.{s}.{c} axes (§6).
    **{f"effect.{s}.{c}": (use,) for s in range(2) for c, use in (
        (0, "transition Bonemerang second hit: critical at the full ratio (critical.is_critical; Gen 3 batch W18): <1, <2, <4, <8 for ratios 1, 2, 3, 5; not read at ratio 4 (crit_third.s.2); W05 hit loop hit 2 (multihit.hit_rolls) of every multi-hit member and Double Kick"),
        (1, "transition Bonemerang second hit: damage 85+draw; W05 hit loop hit 2 (multihit.hit_rolls) of every multi-hit member and Double Kick"),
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
    # Gen 3 batch W10 (M08): Taunt's end, order 10 subOrder 15 (residual_order 'taunt'; transition.RESIDUAL_TIE_COLUMN).
    "residual_ties.4": ("transition residual Taunt pair ordering, order 10 subOrder 15 (both actives taunted at equal Speed; state-inert: each end touches only its holder's own counter)",),
    # Gen 3 wave 2 (W05 on K; VERDICT-W05-DESIGN Q2): the registered multihit columns, read on the EXECUTING side's row
    # (multihit_draws[rows, side]) by transition.py's W05 hit loop through multihit.py's selectors; simulator side
    # data/mods/gen3/scripts.ts:412-476. Columns 7 and 8 are Beat Up's sixth hit (Gen 3 batch W17); no other row reaches it.
    **{f"multihit.{s}.0": ("transition W05 hit loop: multihit.hit_count HIT_SAMPLE[draw] (2,2,2,3,3,3,4,5) for a [2,5] member, cuts 3, 6, 7 with masses 3/8, 3/8, 1/8, 1/8; fixed-count rows (Twineedle, Triple Kick, Double Kick) ignore it",) for s in range(2)},
    **{f"multihit.{s}.{2 * h - 5}": (f"transition W05 hit {h}: critical at the full ratio (multihit.hit_rolls, critical.is_critical; Gen 3 batch W18): <1, <2, <4, <8 for ratios 1, 2, 3, 5; not read at ratio 4 (crit_third.s.{h}); read only when hit {h} runs (later-hit stopping over-declared)",)
       for s in range(2) for h in (3, 4, 5)},
    **{f"multihit.{s}.{2 * h - 4}": (f"transition W05 hit {h}: damage 85+draw (multihit.hit_rolls); read only when hit {h} runs (later-hit stopping over-declared)",)
       for s in range(2) for h in (3, 4, 5)},
    **{f"multihit.{s}.{c}": (f"transition W05 hit 6, Beat Up only: {use} (multihit.hit_rolls); read only when a sixth eligible hitter's hit runs",)
       for s in range(2) for c, use in ((7, "critical<1 or<2, or <4 with Stick"), (8, "damage 85+draw"))},
    **{f"multihit.{s}.{c}": (f"transition Triple Kick hit {h}: re-rolled accuracy draw<count (multihit.later_hit_accuracy through held_extra.accuracy_hit: stages, Foresight, Hustle, Compound Eyes, Sand Veil, the target's Bright Powder or Lax Incense); not read after an earlier stop, nor for a covered Lock-On pair (over-declared on both)",)
       for s in range(2) for h, c in ((2, 9), (3, 10))},
    **{f"multihit.{s}.11": ("transition Twineedle hit 2: secondary.apply draw<chance*SereneGrace (multihit.secondary_event; drawn on a Substitute hit, not on a direct hit into Shield Dust: over-declared on both)",) for s in range(2)},
    **{f"multihit.{s}.{c}": (f"transition W05 hit {h} DamagingHit: secondary.apply_contact Static/Poison Point/Flame Body/Cute Charm<20, Effect Spore<6 then its status draw//2 (<2, <4) (multihit.contact_event: positive damage, no Substitute hit; over-declared)",)
       for s in range(2) for h, c in ((2, 12), (3, 13), (4, 14), (5, 15))},
    **{f"multihit.{s}.{c}": (f"transition W05 hit {h} DamagingHit: Effect Spore sleep duration 2+draw on the attacker (multihit.contact_rolls; read only on an actual sleep, over-declared)",)
       for s in range(2) for h, c in ((2, 16), (3, 17), (4, 18), (5, 19))},
    # Gen 3 batch W06 (M03.R5, X12): residual_ties column 3 (transition.UPROAR_RESIDUAL_TIE_COLUMN) orders the Uproar pair;
    # lock_fatigue.{s} is the holder side's lockedmove fatigue confusion 2+v (locked_moves.fatigue_confusion).
    "residual_ties.3": ("transition residual Uproar pair ordering, order 10 subOrder 11 (both actives hold uproar at equal Speed; state-inert: each tick touches only its holder's lock)",),
    **{f"lock_fatigue.{s}": ("transition residual tail: lockedmove onEnd with trueDuration<=1 adds confusion 2+draw (locked_moves.fatigue_confusion), the holder side's column; read only where confusion's Start runs (not already confused, no Own Tempo)",) for s in range(2)},
    # Gen 3 batch W19 (wave 6; WIRE-RULINGS "W19: I2" condition 6) + W20 (I3 condition 5): the appended item_pick stream,
    # read on the residual holder's side at residual 10/4 by berries.consume_i2_berry (flavour-berry confusion Start:
    # duration 2 + v % 4) or held_extra.consume_pinch_extra (Starf Berry: stat index v % n over stages < 6 in atk..spe
    # order; one held item per holder, so never both on the same seat). Oran, Sitrus and Lansat read nothing.
    **{f"item_pick.{s}": ("transition residual 10/4 flavour-berry confusion Start (berries.consume_i2_berry, 2 + draw % 4) and Starf Berry stat pick (held_extra.consume_pinch_extra, draw % n over eligible stats 1..5) on the holder's side",) for s in range(2)},
    # Gen 3 batch W21 (WIRE-RULINGS I4.R1-R5, X20): the registered quick_claw roll and held_extra columns, including
    # Beat Up hit 6 (columns 5 and 11, W17), delayed impact (column 12, W08), confusion self-hit (13), kick crash (14, W17).
    "quick_claw": ("transition._speeds through held_extra.action_speed: a Quick Claw holder's action speed is 65535 on draw<1 (move, switch, runSwitch and residual order); one battle-wide roll per turn",),
    **{f"held_extra.{s}.{h - 1}": (f"transition King's Rock hit {h}{' (Beat Up only)' if h == 6 else ''}: held_extra.kings_rock_event draw<10*SereneGrace on a listed move, the item read at ModifyMove (over-declared after an earlier stop, Shield Dust, Inner Focus)",)
       for s in range(2) for h in range(1, 7)},
    **{f"held_extra.{s}.{5 + h}": (f"transition hit {h}{' and pursuit.intercept' if h == 1 else ' (Beat Up only)' if h == 6 else ''}: the target's Focus Band, held_extra.focus_band_event draw<1 (the lethal test over-declared)",)
       for s in range(2) for h in range(1, 7)},
    **{f"held_extra.{s}.12": ("transition residual order 11 delayed impact (Future Sight / Doom Desire): the landing target's Focus Band, held_extra.focus_band_event draw<1 (delayed roots refused whole)",) for s in range(2)},
    **{f"held_extra.{s}.13": ("transition confusion self-hit: the holder's own Focus Band, held_extra.focus_band_event draw<1 (the lethal test over-declared)",) for s in range(2)},
    **{f"held_extra.{s}.14": ("transition Jump Kick / High Jump Kick crash: the crashing user's own Focus Band, held_extra.focus_band_event draw<1 (the lethal test over-declared)",) for s in range(2)},
    # Gen 3 batch W18 (G8 binding text): crit_third[s][h-1], read only when hit h of side s is at crit ratio 4 (crit iff
    # the value is 0): hit 1 at transition's ordinary hit and the Pursuit interception (pursuit.intercept_critical), hit 2
    # at the Bonemerang second hit and the W05 hit loop, hits 3-5 at the W05 hit loop, and hit 6 for Beat Up (W17).
    **{f"crit_third.{s}.{h}": (f"transition/pursuit hit {h} critical at ratio 4: crit_third<1 (critical.chance_event)",)
       for s in range(2) for h in range(1, CRIT_THIRD_HITS + 1)},
    # Gen 3 batch W26 (WIRE-RULINGS M13.R1-R2, X17; P7b): the appended conversion_type stream, read on the EXECUTING side's
    # column (conversion_type_draws[rows,side] in transition._copy_and_change) by Conversion (draw % n over its <= 4 slot
    # candidates) and Conversion 2 (draw % n over the GEN3_TYPE_NAMES candidates resisting the target's lastMoveUsed type).
    # Never caller_pick.
    **{f"conversion_type.{s}": ("transition._copy_and_change: copy_moves.conversion pick draw % n (n <= 4 slot candidates) and copy_moves.conversion2 pick draw % n (n = the resisting/immune types of the target's lastMoveUsed type, GEN3_TYPE_NAMES order); the executing side's column",) for s in range(2)},
    # Gen 3 batch W27 (M15.R6 / G9): the appended bounce_accuracy stream, read on the Magic Coat HOLDER's column
    # (bounce_accuracy_draws[rows, holder]) by the reflected copy's numeric accuracy roll; simulator side chance_hooks.cjs
    # (tryMoveHit with activeMove.hasBounced, role bounce_accuracy).
    **{f"bounce_accuracy.{h}": ("transition Magic Coat TryHit: the reflected copy's accuracy roll < accuracy_count(move accuracy, holder accuracy stage, original user's evasion stage; holder Hustle / Compound Eyes, original user's Sand Veil in sand and Bright Powder / Lax Incense), read only on a numeric roll of a bounced lane (transition.py:3323-3324, chance_hooks.cjs:437-439)",) for h in range(2)},
}

# Gen 3 batch W27: the turn-local setter bits (reflect_steal.SNATCH / MAGIC_COAT), restated without JAX.
W27_SNATCH_BIT, W27_MAGIC_COAT_BIT = 1 << 23, 1 << 24


def _w27_redirected(table, selected):
    """Gen 3 batch W27: per seat h, the moves h may EXECUTE through interception this step: a snatchable move of seat
    1-h's closed set when h's closed set has Snatch (h runs it on itself), and a reflectable move of 1-h's closed set when
    h's has Magic Coat (h runs the reflected copy at 1-h). Over-declared: the turn order and the setter's success are not
    decided here."""
    def sets(seat, bit):
        return any(int(_opt(table, "reflect_steal", "sets_bit", move, 0)) == bit for move in selected[seat])
    out = [set(), set()]
    for h in range(2):
        if sets(h, W27_SNATCH_BIT):
            out[h].update(m for m in selected[1-h] if _opt(table, "reflect_steal", "snatchable", m, False))
        if sets(h, W27_MAGIC_COAT_BIT):
            out[h].update(m for m in selected[1-h] if _opt(table, "reflect_steal", "reflectable", m, False))
    return out


def _w27_bounce_moves(table, selected):
    """Gen 3 batch W27: per holder h, the reflectable moves of seat 1-h's closed set h may bounce (h's closed set has
    Magic Coat)."""
    out = [set(), set()]
    for h in range(2):
        if any(int(_opt(table, "reflect_steal", "sets_bit", move, 0)) == W27_MAGIC_COAT_BIT for move in selected[h]):
            out[h].update(m for m in selected[1-h] if _opt(table, "reflect_steal", "reflectable", m, False))
    return out

# Gen 3 batch W18 (WIRE-RULINGS X20; W18 condition 6), declared: Focus Energy's success creates NO same-turn later draw.
# Its user has one action this turn, and that action is Focus Energy (accuracy true: no accuracy draw; self target: no
# secondary), so the FOCUS_ENERGY bit it sets is read first by that user's NEXT turn's crit. _crit_ratios therefore reads
# only the bits already set at the root; a Baton recipient enters after the passer's action and does not attack this step.
SAME_TURN_DECLARATIONS = {
    "focusenergy": "X20: no same-turn later draw; the bit is first read by the user's next turn's crit (both speed orders)",
}
# Gen 3 batch W18: the retired refusal CRIT_RATIO_UNREPRESENTABLE is REPLACED (not deleted): it now names only a host
# critical table whose high-crit column is missing while a crit coordinate is live, the one case no cut can be derived.
CRIT_RATIO_UNREPRESENTABLE = "CRIT_RATIO_UNREPRESENTABLE"
CRIT_SIXTEEN_THRESHOLD = {1: 1, 2: 2, 3: 4, 5: 8}   # critical.CRIT_THRESHOLD restated; ratio 4 reads crit_third
FOCUS_ENERGY_BIT = 512   # state.FOCUS_ENERGY (volatile bit 9), restated without importing JAX

# Changing any source that supplies the consumer/domain proof requires review: SOURCE_PINS and DOMAIN_PINS (one
# whole-file sha256 per domain module, in DOMAIN_MODULES order) live in chance_consumers_pins.py.
# Gen 3 wave 7 (W10) + W17 + W24 + W26 + W27 + W25: restrictions, party_order, special_damage, item_transfer, copy_moves, reflect_steal, caller_wire, callers enrolled in sorted places.
DOMAIN_MODULES = tuple("absorption action_history baton berries caller_wire callers combat copy_moves critical damage_moves effects encore entry focus_punch forecast formula_moves future_attack gated_moves held_extra infatuation item_transfer items linked_traps locked_moves markers mechanics multihit ohko party_order phazing power_markers pressure pursuit random_power reflect_steal request_law residual_order residual_volatiles restrictions secondary self_destruct side_conditions sleep_talk solar_beam special_damage state stockpile sustain transform transition two_turn variable_moves weather".split())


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


def _crit_ratios(table, data, side, participants, moves):
    """Gen 3 batch W18 (WIRE-RULINGS W18 condition 2; critical.ratio): every crit ratio 1..5 a hit of `side` may reach this
    step with one of `moves`, a conservative superset. It mirrors the kernel's ratio exactly term by term: 1 + high-crit,
    +2 Focus Energy (the FOCUS_ENERGY bit already set on a participant: X20, SAME_TURN_DECLARATIONS), +2 Stick on
    Farfetch'd, +1 Scope Lens, +2 Lucky Punch on Chansey, clamped to 5; a column the actual kernel table lacks is absent in
    the kernel too (critical.ratio). Items: either seat's participants' current items and none (Trick swaps, Knock Off
    removes). Species: either seat's participants' species and any recorded transformed species (Transform makes the
    attacker the foe's species). None: a host critical table without its high-crit column (no cut can be derived)."""
    group = table.get("critical")
    if group is None:
        return {1}   # no critical table: the kernel reads chance<1 (transition.py `critical = chance[:,4] == 0`)
    high = group.get("high")
    if high is None:
        return None
    stick, farfetchd = group.get("stick"), group.get("farfetchd")
    scope, lucky, chansey = group.get("scope_lens"), group.get("lucky_punch"), group.get("chansey")
    if scope is not None and (lucky is None or chansey is None):
        return None   # the kernel's critical.ratio refuses this partial table too (_column)
    items = {0} | {data["item"][q][p] for q in range(2) for p in participants[q]}
    species = {data["species"][q][p] for q in range(2) for p in participants[q]}
    species |= {v for v in data.get("transform_species", (0, 0)) if v}
    energy = {0}
    if any(int(data["volatile"][side][p]) & FOCUS_ENERGY_BIT for p in participants[side]):
        energy.add(2)
    out = set()
    for move in moves:
        base = 1 + (1 if high[move] else 0)
        for item in items:
            for kind in species:
                bonus = 0
                if stick is not None and farfetchd is not None and stick[item] and farfetchd[kind]:
                    bonus += 2
                if scope is not None:
                    bonus += 1 if scope[item] else 0
                    bonus += 2 if (lucky[item] and chansey[kind]) else 0
                for extra in energy:
                    out.add(min(5, base + bonus + extra))
    return out


def _crit_cuts(name_sixteen, name_third, ratios, use):
    """Declare one hit's crit cuts: a [0,16) cut per reachable ratio 1, 2, 3, 5 on `name_sixteen` and, when ratio 4 is
    reachable, the crit_third == 0 cell on `name_third` (W18 condition 3). Returns whether crit_third is live."""
    for ratio in sorted(ratios - {4}):
        use(name_sixteen, Observation("less_than", CRIT_SIXTEEN_THRESHOLD[ratio]))
    if 4 in ratios:
        use(name_third, Observation("less_than", 1))
        return True
    return False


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
# checked (both Speed orders are covered by over-declaring). Column 3 is W06's Uproar pair (UPROAR_RESIDUAL_TIES_COLUMN
# below). Column 4 is W10's Taunt pair (_taunt_holders below). Columns 5 and 7 have no reader in transition.py (5
# Disable, whose Gen 3 residual has no order; 7 spare) and are inactive with that reason. Column 6 orders W08's delayed
# order-11 pair; a root that can reach it is refused whole first (DELAYED_IMPACT_UNPLANNED), so it is inactive on every
# plan.
RESIDUAL_TIES_KINDS = (("ingrain", 0), ("nightmare", 1), ("curse", 2))   # (kind, frozen column)
RESIDUAL_TIES_BITS = {"ingrain": RESIDUAL_VOLATILE_BITS & (1 << 3), "nightmare": RESIDUAL_VOLATILE_BITS & (1 << 18),
                      "curse": RESIDUAL_VOLATILE_BITS & (1 << 19)}   # ROOTED, NIGHTMARE, CURSED (residual_volatiles)
# Ways a Curse user can be Ghost-type at use other than its own typing: Color Change (a Ghost-type hit), Trace (copying
# Color Change), Transform (copying a Ghost). Metronome and Assist (W25) could reach these moves, but their
# holders are refused (CALLER_REFUSAL); narrowing that refusal must extend this predicate. Mimic and Sketch are unwired.
RESIDUAL_TIES_GHOST_ABILITIES = frozenset(("colorchange", "trace"))
# Gen 3 batch W26 extends the predicate as the comment above requires: Conversion and Conversion 2 can make the user
# Ghost-type this step (a Ghost-type slot move; Ghost resists Normal and Fighting). Mimic and Sketch acquire a move only for
# a later step, so they cannot reach a Curse in this step's closed set. Role Play / Skill Swap reach Color Change through
# the ability closure below (COPY_ABILITY_MOVES).
RESIDUAL_TIES_GHOST_MOVES = frozenset(("transform", "conversion", "conversion2"))
# Gen 3 batch W26: moves whose execution copies the foe active's current ability to the user (Role Play) or exchanges the
# two (Skill Swap), closed with Trace and Transform below; and the stage copy (Psych Up, like Transform's).
COPY_ABILITY_MOVES = frozenset(("roleplay", "skillswap"))
SWAP_ABILITY_MOVES = frozenset(("skillswap",))
COPY_STAGE_MOVES = frozenset(("psychup",))
# Gen 3 batch W26: Conversion's candidate count is at most four (one per slot), so these four moduli refine its draw exactly.
CONVERSION_MODULI = (1, 2, 3, 4)


def _conversion_observations(table, selected):
    """Gen 3 batch W26: per seat, the conversion_type observations of the members in that seat's closed selected set.
    Conversion: draw % n, n in 1..4 (over-declared). Conversion 2: draw % n for every positive candidate count of the
    Gen 3 chart's attack rows (CopyTable.conversion2_candidates; the target's lastMoveUsed type can change earlier in the
    step, so every row is over-declared). Each n divides finite_law.CONVERSION_TYPE_BOUND (lcm(1..17)), so each cut is
    exact. A host table without the `copy` family has none."""
    group = table.get("copy")
    if group is None:
        return ((), ())
    rows = group.get("conversion2_candidates") or ()
    counts = tuple(sorted({sum(bool(v) for v in row) for row in rows} - {0}))
    out = []
    for s in range(2):
        moduli = set()
        if any(bool(group["conversion"][move]) for move in selected[s]):
            moduli.update(CONVERSION_MODULI)
        if any(bool(group["conversion2"][move]) for move in selected[s]):
            moduli.update(counts)
        out.append(tuple(Observation("modulo", n) for n in sorted(moduli)))
    return tuple(out)


# Columns whose ORDER can change the successor and that the native consumer cannot reproduce: the version-1 native
# ordinary step and resume wire carry no residual_ties operand (ordinary_law.NATIVE_STEP_CHANCE, conditioned_future.
# CAPSULE_FIELDS; Rust unchanged), and future_state maps neither NIGHTMARE nor CURSED. The Nightmare and Curse pairs decide
# which side faints first (transition.py's battle_continues gate), so a reachable column 1 or 2 keeps a NAMED whole-root
# refusal, never a silent native zero. Column 0 (Ingrain) is state-inert (each heal touches only its holder, nothing at
# subOrder 1 can end the battle): it is DECLARED and branches, and both cells have the same successor state.
RESIDUAL_TIES_NATIVE_ORDER_COLUMNS = frozenset((1, 2))
RESIDUAL_TIES_REFUSAL = "RESIDUAL_TIES_NATIVE_ORDER_UNSUPPORTED"
# Gen 3 batch W06 (M03.R5, X12, X20): residual_ties column 3 is Uproar's (frozen table; kept apart from W13's
# RESIDUAL_TIES_KINDS literal, which is unchanged). The Uproar pair (order 10, subOrder 11) reads it only when BOTH actives
# hold uproar at that residual at equal Speed; each handler ticks only its own holder's lock, so the column is state-inert
# like Ingrain's: DECLARED and branching when reachable, inactive otherwise.
UPROAR_RESIDUAL_TIES_COLUMN = 3
UPROAR_LOCK_SLOT = 3        # locked_moves.SLOT_UPROAR
LOCKEDMOVE_LOCK_SLOT = 0    # locked_moves.SLOT_LOCKEDMOVE
# Gen 3 batch W06 (M03.R8 P4, X17, X20): lock_fatigue.{s} is read only when seat s's lockedmove ENDS at this residual with
# trueDuration <= 1 and confusion's Start runs. The duration is ticked once per residual and a new lock starts at 2
# (locked_moves.LOCKEDMOVE_DURATION), so only a lock already held with counter <= 1 can end here; a lock that starts this
# step cannot. Own Tempo (in every reachable ability of the seat) blocks the Start. A reachable fatigue confusion sets a
# sampled REMAINING duration 2 + v, which the native correspondence cannot represent (future_state's
# LATENT_DURATION_CONVENTION) and the version-1 native ordinary step cannot receive (no lock_fatigue operand): a reachable
# seat refuses the whole root by this name, never a silent native draw.
LOCK_FATIGUE_REFUSAL = "LOCK_FATIGUE_NATIVE_UNSUPPORTED"
# Gen 3 batch W10 (M08): restrictions.py kinds DISABLE (3) and SPITE (5) read draws[s][7]; TAUNT (1) owns residual_ties
# column 4 (frozen). Restated without importing JAX.
RESTRICTION_DRAW_KINDS = frozenset((3, 5))
RESTRICTION_TAUNT_KIND = 1
RESIDUAL_TIES_TAUNT_COLUMN = 4


def _taunt_holders(table, data, selected, participants):
    """Gen 3 batch W10: (seat 0, seat 1), whether that seat's active may be taunted when this step's order-10 residual
    runs. Over-declared: an existing taunt_counter on ANY party member of the seat (Baton Pass copies it), or a Taunt in
    the opposing seat's closed selected set (Sleep Talk callables and an Encore lock included)."""
    return tuple(any(_counter(data, "taunt_counter", s, p) > 0 for p in range(6))
                 or any(_opt(table, "restrictions", "kind", move, 0) == RESTRICTION_TAUNT_KIND for move in selected[1-s])
                 for s in range(2))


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


def _lock_leaf(data, name, side, party, slot, default=0):
    """Gen 3 batch W06: one M03 slot leaf ([2,6,5] per lane) by NAME; `default` for a historical state without it."""
    rows = data.get(name)
    return default if rows is None else rows[side][party][slot]


def _uproar_holders(metadata, data, selected):
    """Gen 3 batch W06: (seat 0, seat 1), whether that seat's active may hold uproar when this step's order-10 residual
    runs. Over-declared: an existing uproar slot on ANY party member of the seat (a Baton recipient inherits non-noCopy
    locks), or Uproar in the seat's own closed selected set (selfDrops on a landed hit; Sleep Talk callables and an
    Encore lock included)."""
    names = metadata["vocabulary"]["moves"]
    named = [{names[move] for move in selected[s] if 0 <= move < len(names)} for s in range(2)]
    return tuple(any(_lock_leaf(data, "locked_move", s, p, UPROAR_LOCK_SLOT) for p in range(6)) or "uproar" in named[s]
                 for s in range(2))


def _lock_fatigue_seats(table, data, abilities):
    """Gen 3 batch W06: (seat 0, seat 1), whether lockedmove's fatigue confusion Start may run on that seat at this
    residual (transition.py's tail: locks.tail_residual's `fatigue`, then locks.fatigue_confusion).

    Reachable only when a party member of the seat already holds the lockedmove slot with counter <= 1 (it ends at this
    tick) and trueDuration (locked_aux) <= 1. Not reachable when every reachable ability of the seat is Own Tempo
    (SecondaryTable.own_tempo; the Trace / Transform closure is already in `abilities`). An existing confusion is NOT
    used to exclude it (it may end or be cured earlier this step): over-declared."""
    seats = []
    for s in range(2):
        ends = any(_lock_leaf(data, "locked_move", s, p, LOCKEDMOVE_LOCK_SLOT)
                   and _lock_leaf(data, "locked_counter", s, p, LOCKEDMOVE_LOCK_SLOT) <= 1
                   and _lock_leaf(data, "locked_aux", s, p, LOCKEDMOVE_LOCK_SLOT) <= 1 for p in range(6))
        immune = bool(abilities[s]) and all(_opt(table, "secondary", "own_tempo", a, False) for a in abilities[s])
        seats.append(bool(ends and not immune))
    return tuple(seats)


# Gen 3 batch W19 (wave 6): the flavour-berry confusion duration's only observation, 2 + v % 4 (finite_law.
# ITEM_PICK_CONFUSION_MODULUS; 4 divides the bound 60, so the cells have equal mass).
ITEM_PICK_CONFUSION_OBSERVATION = Observation("modulo", ITEM_PICK_CONFUSION_MODULUS)
# Gen 3 batch W20 (I3, WIRE-RULINGS condition 5): Starf Berry samples v % n over n in 1..5 stages below +6; each modulus
# 1..5 divides ITEM_PICK_BOUND (60) and refines ITEM_PICK_CONFUSION_OBSERVATION (modulo 4).
ITEM_PICK_STARF_OBSERVATIONS = tuple(Observation("modulo", count) for count in range(1, 6))


def _item_pick_seats(t, data, selected, participants):
    """Gen 3 batch W19: per seat, whether a flavour-berry confusion Start MAY run at this step's residual 10/4 (the W19
    reader of item_pick.{s}). Over-declared, never under: any participant of the seat may hold a flavour berry now,
    or receive one by Trick from the opposing participants when either closed selected set holds Trick; the dislike is
    the holder's recorded nature's minus stat (items.nature_minus), and a nature without a usable record (0 or out of
    range) is treated as possibly disliked. HP, an existing confusion and Own Tempo are not checked (over-declaring).
    Gen 3 batch W24 (reviewer ruling, nature gate): Thief and Covet move an item between the actives like Trick, and when
    either closed selected set holds Recycle a berry present only in an active position's last_item may be restored and
    eaten at this residual, so it counts as held by that seat (and as receivable by the other when an item can move)."""
    items = t.get("items") or {}
    flavour, minus = items.get("i2_flavour"), items.get("nature_minus")
    if flavour is None or minus is None or not any(flavour):
        return (False, False)
    moves = [move for choices in selected for move in choices]
    trick = any(_opt(t, "items", "trick", move, False) or _opt(t, "items", "thief", move, False)
                or _opt(t, "items", "covet", move, False) for move in moves)
    recycle = any(_opt(t, "items", "recycle", move, False) for move in moves)
    last = data["last_item"]   # W24 (review fix 5): indexed directly; a root without the leaf fails loudly
    natures = data.get("nature", ((0,) * 6,) * 2)

    def berry(item):
        return flavour[item] if 0 <= item < len(flavour) else 0

    def disliked(s, p, code):
        nature = natures[s][p]
        return not 0 < nature < len(minus) or minus[nature] == code

    seats = []
    for s in range(2):
        held = [berry(data["item"][s][p]) for p in participants[s]]
        if recycle:
            held.append(berry(last[s]))
        if trick:
            held += [berry(data["item"][1 - s][p]) for p in participants[1 - s]]
            if recycle:
                held.append(berry(last[1 - s]))
        codes = {code for code in held if code > 0}
        seats.append(any(disliked(s, p, code) for p in participants[s] for code in codes))
    return tuple(seats)


def _starf_pick_seats(t, data, selected, participants):
    """Gen 3 batch W20 (I3, WIRE-RULINGS condition 5): per seat, whether a Starf Berry stat selection MAY run at this
    step's residual 10/4 (held_extra.consume_pinch_extra, v % n over eligible stats 1..5). Over-declared, never under:
    any participant may hold Starf Berry, restore it from last_item via Recycle, or receive it via Trick / Thief / Covet."""
    held_extra_t = t.get("held_extra") or {}
    starf = held_extra_t.get("starf")
    if starf is None or not any(starf):
        return (False, False)
    moves = [move for choices in selected for move in choices]
    transfer = any(_opt(t, "items", "trick", move, False) or _opt(t, "items", "thief", move, False)
                   or _opt(t, "items", "covet", move, False) for move in moves)
    recycle = any(_opt(t, "items", "recycle", move, False) for move in moves)
    last = data["last_item"]
    is_starf = lambda item: 0 <= item < len(starf) and bool(starf[item])
    seats = []
    for s in range(2):
        held = [data["item"][s][p] for p in participants[s]]
        if recycle:
            held.append(last[s])
        if transfer:
            held += [data["item"][1 - s][p] for p in participants[1 - s]]
            if recycle:
                held.append(last[1 - s])
        seats.append(any(is_starf(item) for item in held))
    return tuple(seats)


def _random_power_damage(table, move):
    """Gen 3 batch W15: Magnitude and Present resolve a positive base power at ModifyMove on every non-heal branch
    (random_power.resolve_power), so getDamage reaches the crit roll and the damage roll although the static power is 0.
    Present's heal branch reads neither; declaring both on that branch only splits a cell (over-declared)."""
    return bool(_opt(table, "random_power", "magnitude", move, False) or _opt(table, "random_power", "present", move, False))


def _stockpile_damage(table, move):
    """Gen 3 batch W16 (M09d): Spit Up's static power is 0, but its basePowerCallback gives 100 per Stockpile layer
    (stockpile.spit_up_power), so getDamage reaches the crit roll and the damage roll whenever it has layers. At zero
    layers its Try fails before either roll; declaring both there only splits a cell (over-declared). A host table without
    MoveTable.stockpile has no such row."""
    return bool(_opt(table, "stockpile", "spit_up", move, False))


def _tri_attack(table, move):
    """Gen 3 batch W15: Tri Attack's secondary (random_power.secondary_chance 20; its status from secondary_status)."""
    return bool(_opt(table, "random_power", "tri_attack", move, False))


# Gen 3 batch W11 (M09a, X20). markers.FORESIGHT (bit 12), restated without importing JAX. Declarations:
# - Lock-On / Mind Reader: a covered (holder, locked target) pair makes the holder's accuracy draw draws[s][6] UNREAD
#   (markers.sure_hit_pair -> always_hit; an OHKO still level-fails first, ohko.accuracy), and Triple Kick's re-rolls in
#   multihit.{s}.9 / 10 with it (W05's hit loop takes the same pair). The ordinary thresholds stay declared:
#   over-declaring an unread draw only splits a cell. A seat acts once per step, so its own Lock-On success creates no
#   same-turn cut for itself; the lock is read on its NEXT step (from the root leaves).
# - Foresight / Odor Sleuth: a holder's positive evasion reads as 0 in the opposing accuracy (markers.evasion_stage).
#   Set on the foe by this seat's own (single) action, it creates no same-turn cut either; a FORESIGHT bit already on
#   a reachable foe participant at the root adds min(e, 0) for every reachable evasion stage e (_marker_evasions).
#   Its Ghost-immunity removal changes no draw: the damage draws are declared whatever the immunity (over-declared).
# - Minimize: its evasion +1 lands before a slower foe's accuracy (joined to the self-boost delta in plan_for_state).
#   Its x2 into a minimized target (X9 pair, PENDING W07) reads no draw.
MARKER_FORESIGHT_BIT = 1 << 12


def _marker_evasions(table, data, side, participants, evasions):
    """Gen 3 batch W11: the opposing evasion stages this seat's accuracy may read, sorted. Without the markers table
    (or no reachable foresight holder) exactly the planner's stage set."""
    values = set(evasions)
    if table.get("markers") is not None and any(
            int(data["volatile"][1-side][p]) & MARKER_FORESIGHT_BIT for p in participants[1-side]):
        values |= {min(value, 0) for value in tuple(values)}
    return tuple(sorted(values))


def _multihit_count(table, move):
    """Gen 3 batch W05: whether DamageMoveTable.hits gives `move` more than one hit (a fixed count > 1, or
    multihit.RANGE_2_5 = -1 for the [2,5] sample). A host table without the field has none."""
    count = _opt(table, "damage_moves", "hits", move, 1)
    return count > 1 or count < 0


def _multihit_seats(table, selected):
    """Gen 3 batch W05: per seat, the sorted moves of its closed selected set that run the W05 hit loop (transition.py,
    `_w05_move`): a multihit member (multihit.hits != 0), a per-hit contact row (multihit.contact_per_hit, Double Kick) or
    Beat Up (Gen 3 batch W17, special_damage.beat_up). Bonemerang is none of these and keeps its effect.{s}.0/1
    declaration. A host table without `multihit` has none."""
    return tuple(tuple(sorted(move for move in selected[s] if _opt(table, "multihit", "hits", move, 0) != 0
                              or _opt(table, "multihit", "contact_per_hit", move, False) or _beat_up(table, move)))
                 for s in range(2))


def _beat_up(table, move):
    """Gen 3 batch W17: Beat Up's row (special_damage.beat_up); a host table without the family has none."""
    return bool(_opt(table, "special_damage", "beat_up", move, False))


def _species_reader(table, move):
    """Gen 3 batch W17: Low Kick and Beat Up read the generated species rows (special_damage.species_ready)."""
    return _beat_up(table, move) or bool(_opt(table, "special_damage", "low_kick", move, False))


# Gen 3 wave 2 (W05 on K; VERDICT-W05-DESIGN Q2, V05 section 3.1): the appended multihit stream (ChanceInputs.multihit
# [B,2,20] int32, salt 2645751; BattleState.multihit_draws is its saved copy) is REGISTERED, not refused: finite_law
# appends multihit.{seat}.{column} after the eight residual_ties coordinates, seat-major and column-minor, and this
# planner declares every reader the W05 hit loop (transition.py `_w05_move`) can reach on the EXECUTING side's row.
# Restated without importing JAX (multihit.py:124-173): column 0 the [2,5] count index (bound 8); columns 1-6 the
# independent crit / damage rolls of hits 3-5 (bound 16; hit h reads columns 2h-5 and 2h-4); columns 7-8 the same for
# hit 6, which only Beat Up reaches (Gen 3 batch W17), else inactive; columns 9-10 Triple Kick's re-rolled accuracy of hits 2 and 3 (bound 100); column 11
# Twineedle's hit-2 secondary (bound 100); columns 12-15 the contact-ability roll of hits 2-5 (bound 60); columns 16-19
# the Effect Spore sleep length of hits 2-5 (bound 4). Hit 1 keeps draws[s][4..6], secondary[s], phazing[s] and
# effect[s][2]; hit 2 keeps effect[s][0/1] (multihit.hit_rolls, contact_rolls), declared on those axes below.
# Every later-hit reader is declared for every hit the row CAN reach (its count), whatever stops the loop earlier (a KO,
# a newly sleeping user, a missed Triple Kick re-roll): a hit that does not run only leaves a declared cut unread, which
# splits a cell and never under-declares. Twineedle's hit-2 roll is declared whether or not a Shield Dust holder or a
# Substitute takes the hit; the contact columns whether or not the hit deals positive real damage.
MULTIHIT_BOUNDS = (8,) + (16,) * 8 + (100,) * 3 + (60,) * 4 + (4,) * 4
MULTIHIT_COORDINATES = tuple((f"multihit.{s}.{c}", bound) for s in range(2) for c, bound in enumerate(MULTIHIT_BOUNDS))
# Gen 3 batch W08, at the wave-3 integration: the two delayed_accuracy coordinates (bound 100, the landing target's side)
# follow the multihit block. Declared inactive on every plan: DELAYED_IMPACT_UNPLANNED refuses each root that can read them.
DELAYED_ACCURACY_COORDINATES = tuple((f"delayed_accuracy.{s}", 100) for s in range(2))
# Gen 3 batch W06 (M03.R8 P4): the two lock_fatigue coordinates (bound 4, the holder's seat) follow delayed_accuracy.
LOCK_FATIGUE_COORDINATES = tuple((f"lock_fatigue.{s}", 4) for s in range(2))
# Gen 3 batch W19 (wave 6): the two item_pick coordinates (bound 60, the residual holder's seat) follow lock_fatigue.
ITEM_PICK_TAIL = tuple((f"item_pick.{s}", ITEM_PICK_BOUND) for s in range(2))
# Gen 3 batch W18 (wave-9 integration): the twelve crit_third.{seat}.{hit} coordinates, appended after held_extra.*.
CRIT_THIRD_LAYOUT = tuple((f"crit_third.{s}.{h}", CRIT_THIRD_BOUND) for s in range(2) for h in range(1, CRIT_THIRD_HITS + 1))
# Gen 3 batch W26: the frozen tail that follows crit_third.* (finite_law.CONVERSION_TYPE_BOUND, restated).
CONVERSION_TYPE_COORDINATES = tuple((f"conversion_type.{s}", 12252240) for s in range(2))
# Gen 3 batch W27 (G9): the frozen tail that follows conversion_type.*, one per reflecting holder.
BOUNCE_ACCURACY_COORDINATES = tuple((f"bounce_accuracy.{h}", 100) for h in range(2))
# finite_law must register exactly MULTIHIT_COORDINATES right after residual_ties.*, then DELAYED_ACCURACY_COORDINATES,
# then LOCK_FATIGUE_COORDINATES, then ITEM_PICK_TAIL, then HELD_COORDINATES, then CRIT_THIRD_LAYOUT, then
# CONVERSION_TYPE_COORDINATES, then BOUNCE_ACCURACY_COORDINATES, last: else a whole-root refusal.
MULTIHIT_LAYOUT_REFUSAL = "MULTIHIT_COORDINATE_LAYOUT"
MULTIHIT_RANGE_2_5 = -1                     # multihit.RANGE_2_5
MULTIHIT_MAX_HITS = 5                       # multihit.MAX_HITS
MULTIHIT_COUNT_COLUMN = 0                   # multihit.COUNT_COLUMN
# multihit.HIT_SAMPLE (2, 2, 2, 3, 3, 3, 4, 5)[draw]: the cuts 3, 6 and 7 give exactly the four count cells, masses 3/8,
# 3/8, 1/8, 1/8 (an exact partition, not a superset).
MULTIHIT_COUNT_OBSERVATIONS = (Observation("less_than", 3), Observation("less_than", 6), Observation("less_than", 7))
MULTIHIT_BEAT_UP_HITS = 6                   # multihit.MAX_ROLL_HIT: Beat Up's largest count (special_damage.MAX_BEAT_UP_HITS)
# hit -> (crit column, damage column), multihit.hit_rolls. Hit 6 is reachable only for Beat Up (W17).
MULTIHIT_ROLL_COLUMNS = {3: (1, 2), 4: (3, 4), 5: (5, 6), 6: (7, 8)}
MULTIHIT_ACCURACY_COLUMNS = {2: 9, 3: 10}                      # multihit.ACCURACY_COLUMNS
MULTIHIT_SECONDARY_COLUMNS = {2: 11}                           # multihit.SECONDARY_COLUMNS
MULTIHIT_CONTACT_COLUMNS = {2: 12, 3: 13, 4: 14, 5: 15}        # multihit.CONTACT_COLUMNS
MULTIHIT_SLEEP_COLUMNS = {2: 16, 3: 17, 4: 18, 5: 19}          # multihit.SLEEP_COLUMNS
# The contact-ability cuts on a [0,60) roll (secondary.apply_contact; multihit.CONTACT_BOUND): Static, Poison Point, Flame
# Body and Cute Charm <20; Effect Spore <6, then its slp / par / psn roll // 2 (<2, <4).
MULTIHIT_SPORE_CUTS = (2, 4, 6)
MULTIHIT_ABILITY_CUT = 20
MULTIHIT_TWINEEDLE_CHANCE = 20              # multihit.TWINEEDLE_CHANCE, when the host table carries no secondary chance
MULTIHIT_PSN = 3                            # mechanics PSN: Twineedle's per-hit poison
# The target's evasion item codes held_extra.accuracy_count reads (0 none, 1 Bright Powder, 2 Lax Incense): all three are
# declared for every later Triple Kick roll (a superset: the target's current item and a Trick are not tracked here).
MULTIHIT_EVASION_ITEMS = (0, 1, 2)
# Gen 3 batch W21 (WIRE-RULINGS P8, P9): quick_claw (bound 5) then held_extra.{seat}.{column}, the last coordinates of
# finite_law, restated without importing JAX from held_extra.QUICK_CLAW_BOUND / HELD_EXTRA_BOUNDS.
HELD_COORDINATES = (("quick_claw", 5),) + tuple((f"held_extra.{s}.{c}", bound) for s in range(2)
                                                for c, bound in enumerate((100,) * 6 + (10,) * 9))
HELD_KINGS_ROCK_CHANCE = 10                 # held_extra.KINGS_ROCK_CHANCE


def _multihit_layout_problem():
    """Gen 3 waves 2, 3, 5, 6, 8, 9, 11 and 12: None when finite_law.COORDINATES holds exactly MULTIHIT_COORDINATES (names and bounds),
    registers no other multihit/tail coordinate, puts them right after the eight residual_ties coordinates, followed by
    (wave 3) DELAYED_ACCURACY_COORDINATES, (wave 5) LOCK_FATIGUE_COORDINATES, (wave 6) ITEM_PICK_TAIL, (wave 8, W21)
    HELD_COORDINATES, (wave 9, W18) CRIT_THIRD_LAYOUT, (wave 11, W26) CONVERSION_TYPE_COORDINATES, and (wave 12, W27)
    BOUNCE_ACCURACY_COORDINATES at the end; else the problem."""
    width = len(MULTIHIT_COORDINATES)
    delayed_tail, fatigue_tail, item_tail, held_tail, crit_tail, conv_tail, bounce_tail = (
        len(DELAYED_ACCURACY_COORDINATES), len(LOCK_FATIGUE_COORDINATES), len(ITEM_PICK_TAIL), len(HELD_COORDINATES),
        len(CRIT_THIRD_LAYOUT), len(CONVERSION_TYPE_COORDINATES), len(BOUNCE_ACCURACY_COORDINATES))
    if tuple(COORDINATES[-bounce_tail:]) != BOUNCE_ACCURACY_COORDINATES:
        return "finite_law.COORDINATES does not end with the two bounce_accuracy.{holder} coordinates and bounds"
    before_bounce = COORDINATES[:-bounce_tail]
    if any(name.startswith("bounce_accuracy.") for name, _ in before_bounce):
        return "finite_law.COORDINATES registers a bounce_accuracy coordinate outside the tail"
    if tuple(before_bounce[-conv_tail:]) != CONVERSION_TYPE_COORDINATES:
        return "finite_law.COORDINATES does not hold the two conversion_type.{seat} coordinates and bounds before bounce_accuracy.*"
    before_conv = before_bounce[:-conv_tail]
    if any(name.startswith("conversion_type.") for name, _ in before_conv):
        return "finite_law.COORDINATES registers a conversion_type coordinate outside the tail"
    if tuple(before_conv[-crit_tail:]) != CRIT_THIRD_LAYOUT:
        return "finite_law.COORDINATES does not hold the twelve crit_third.{seat}.{hit} coordinates and bounds before conversion_type.*"
    before_crit = before_conv[:-crit_tail]
    if any(name.startswith("crit_third.") for name, _ in before_crit):
        return "finite_law.COORDINATES registers a crit_third coordinate outside the tail"
    if tuple(before_crit[-held_tail:]) != HELD_COORDINATES:
        return "finite_law.COORDINATES does not hold quick_claw and the thirty held_extra.{seat}.{column} coordinates and bounds before crit_third.*"
    before_held = before_crit[:-held_tail]
    if any(name == "quick_claw" or name.startswith("held_extra.") for name, _ in before_held):
        return "finite_law.COORDINATES registers a quick_claw or held_extra coordinate outside the frozen tail"
    if tuple(before_held[-item_tail:]) != ITEM_PICK_TAIL:
        return "finite_law.COORDINATES does not hold the two item_pick.{seat} coordinates and bounds before quick_claw"
    before_item = before_held[:-item_tail]
    if any(name.startswith("item_pick.") for name, _ in before_item):
        return "finite_law.COORDINATES registers an item_pick coordinate outside the frozen tail"
    if tuple(before_item[-fatigue_tail:]) != LOCK_FATIGUE_COORDINATES:
        return "finite_law.COORDINATES does not hold the two lock_fatigue.{seat} coordinates and bounds before item_pick"
    before_fatigue = before_item[:-fatigue_tail]
    if any(name.startswith("lock_fatigue.") for name, _ in before_fatigue):
        return "finite_law.COORDINATES registers a lock_fatigue coordinate outside the frozen tail"
    if tuple(before_fatigue[-delayed_tail:]) != DELAYED_ACCURACY_COORDINATES:
        return "finite_law.COORDINATES does not hold the two delayed_accuracy.{side} coordinates and bounds before lock_fatigue"
    earlier = before_fatigue[:-delayed_tail]
    names = [name for name, _ in earlier]
    if any(name.startswith("delayed_accuracy.") for name in names):
        return "finite_law.COORDINATES registers a delayed_accuracy coordinate outside the frozen tail"
    if tuple(earlier[-width:]) != MULTIHIT_COORDINATES:
        return "the forty multihit.{seat}.{column} coordinates and bounds do not precede the delayed_accuracy coordinates"
    if sum(name.startswith("multihit.") for name in names) != width:
        return "finite_law.COORDINATES registers a multihit coordinate outside the frozen block"
    if names[-width-RESIDUAL_TIES_COLUMNS:-width] != [f"residual_ties.{c}" for c in range(RESIDUAL_TIES_COLUMNS)]:
        return "the multihit coordinates do not follow the eight residual_ties coordinates"
    return None


def _held_items(data, participants):
    """Gen 3 batch W21: every item id either active may hold this step: the participants' current items of BOTH seats (Trick
    can move one across; Knock Off and berries only remove one), a superset."""
    return {data["item"][s][p] for s in range(2) for p in participants[s]}


def _held_reads(table, items, selected, confusable, *, replacement, living=None):
    """Gen 3 batch W21 (X20): {coordinate: observations} of the quick_claw and held_extra readers this step can reach, from
    the reachable items and each seat's CLOSED selected set. Never cut by a stop predicate, a lethal test or an ability
    gate: over-declaring only splits a cell. Focus Band is declared for every selected move (a status move reads none),
    for Beat Up's hit 6 when 6 members are alive (`living`), and for Jump Kick / High Jump Kick crashes (column 14).
    A replacement request reads no fresh roll: it keeps the saved quick_claw_draw (future_state refuses it if live)."""
    has = lambda field: any(_opt(table, "held_extra", field, item, False) for item in items)
    side_living = (MULTIHIT_BEAT_UP_HITS, MULTIHIT_BEAT_UP_HITS) if living is None else living
    reads = {}
    if replacement:
        return reads
    if has("quick_claw"):
        reads["quick_claw"] = (Observation("less_than", 1),)
    for s in range(2):
        for move in sorted(selected[s]):
            for hit in range(1, _multihit_hits(table, move, living=side_living[s]) + 1):
                if has("kings_rock") and _opt(table, "held_extra", "kings_rock_move", move, False):
                    reads[f"held_extra.{s}.{hit - 1}"] = (Observation("less_than", HELD_KINGS_ROCK_CHANCE),
                                                          Observation("less_than", 2*HELD_KINGS_ROCK_CHANCE))
                if has("focus_band"):
                    reads[f"held_extra.{s}.{5 + hit}"] = (Observation("less_than", 1),)
            if has("focus_band") and _opt(table, "special_damage", "crash", move, False):
                reads[f"held_extra.{s}.14"] = (Observation("less_than", 1),)
        if confusable[s] and has("focus_band"):
            reads[f"held_extra.{s}.13"] = (Observation("less_than", 1),)
    return reads


def _multihit_hits(table, move, *, living=MULTIHIT_BEAT_UP_HITS):
    """Gen 3 wave 2: the most hits the W05 hit loop can run for `move` (multihit.hit_count): MAX_HITS for a [2,5] member,
    the fixed count (Twineedle 2, Triple Kick 3), else damage_moves.hits (Double Kick 2; hit_count's `default`). Beat Up
    (W17): at most one hit per member of the user's side that is alive at the root (`living`); a status only lowers it."""
    if _beat_up(table, move):
        return min(living, MULTIHIT_BEAT_UP_HITS)
    kind = _opt(table, "multihit", "hits", move, 0)
    if kind == MULTIHIT_RANGE_2_5:
        return MULTIHIT_MAX_HITS
    if kind > 0:
        return min(kind, MULTIHIT_MAX_HITS)
    return max(1, min(_opt(table, "damage_moves", "hits", move, 1), MULTIHIT_MAX_HITS))


CALLER_REFUSAL = "CALLER_STREAMS_UNREGISTERED"


def _caller_known(table, data):
    """Gen 3 batch W25: whether any party member knows a wired caller (MoveTable.callers.table.kind != 0). A host table
    without the group has none."""
    kind = ((table.get("callers") or {}).get("table") or {}).get("kind")
    return kind is not None and any(kind[move] for side in data["moves"] for mon in side for move in mon)


def _formula_random_damage(table, move):
    """Gen 3 batch W03: whether a move reads the crit and damage-roll draws through the ordinary damage path.
    Eruption / Water Spout (formula_moves.hp_scaled) do at every HP: the scaled base power is at least 1
    (sim/battle-actions.ts:1679), so getDamage always reaches the crit roll. False Swipe (basePower 40) does through its
    static power. Endeavor and Super Fang never do (_formula_fixed). Gen 3 batch W17: Low Kick's static power is 0 and its
    basePowerCallback gives at least 20."""
    return ((table["power"][move] > 0 or bool(_opt(table, "formula_moves", "hp_scaled", move, False))
             or bool(_opt(table, "special_damage", "low_kick", move, False)))
            and not _formula_fixed(table, move))


# Gen 3 batch W08 (M07): Future Sight / Doom Desire. The impact reads the delayed_accuracy stream (bound 100, the landing
# target's side) and the order-11 pair's tie (residual_ties column 6). finite_law registers both coordinates, but no
# observation of either is certified here, and the native correspondence refuses a live slot
# (future_state.FUTURE_SLOT_REASON). So this planner refuses the WHOLE root wherever a delayed impact is reachable: the
# named predicate below, checked before any other gate.
DELAYED_IMPACT_MOVES = ("futuresight", "doomdesire")
DELAYED_IMPACT_REFUSAL = "DELAYED_IMPACT_UNPLANNED"
DELAYED_IMPACT_DETAIL = ("A Future Sight / Doom Desire impact is reachable (a party knows the move or a slot holds one); "
    "the delayed_accuracy and residual_ties.6 observations are not certified, so the whole root is refused")


def _delayed_impact_reachable(data, metadata):
    """The named reachability predicate (W08 condition 6): either party knows futuresight or doomdesire (any member,
    any slot: a bench member can switch in and use it), or either side's future_counter is positive."""
    names = metadata["vocabulary"]["moves"]
    ids = {i for i, name in enumerate(names) if name in DELAYED_IMPACT_MOVES}
    known = any(int(move) in ids for side in data["moves"] for member in side for move in member)
    live = any(int(counter) > 0 for counter in data.get("future_counter", (0, 0)))
    return known or live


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
        if _delayed_impact_reachable(mapping._sample(state, index), metadata):
            return refuse(DELAYED_IMPACT_REFUSAL, DELAYED_IMPACT_DETAIL)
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
            physical=mapping.canonical_native_future(native.state,native.certificate,installations=mapping.no_installation())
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
            # 1556-1562), never fresh coordinates: conditional_law plans those roots. The input mapper refuses them first.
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
        # Gen 3 batch W05 amendment (M01.R2/R4): a multi-hit contact row the W05 hit loop runs per hit (multihit
        # contact_per_hit: the contact members and Double Kick) reads one contact roll per hit (hit 1 phazing[s], hits 2-5
        # multihit cols 12-15); only a contact row with a multi-hit count (a fixed count > 1, or -1 = [2,5]) OUTSIDE that
        # route still makes the table inconsistent. A state that can execute a W05 row is planned below: its multihit
        # columns are registered (wave 2, VERDICT-W05-DESIGN Q2) and declared per seat.
        if any(_at(t, 'secondary', 'contact', move) and _multihit_count(t, move)
               and not _opt(t, 'multihit', 'contact_per_hit', move, False)
               for move in range(moves_count)):
            return refuse('CONTACT_MULTIHIT',
                'One contact-ability roll per action cannot serve a DamagingHit per hit')
        # Gen 3 wave 2 (VERDICT-W05-DESIGN Q2): the forty multihit coordinates must be registered exactly as frozen (after
        # residual_ties.*, seat-major, column-minor, bounds 8 | 16x8 | 100x3 | 60x4 | 4x4); otherwise this planner cannot
        # declare them and refuses the whole root by name rather than mis-declare a column.
        layout = _multihit_layout_problem()
        if layout is not None:
            return refuse(MULTIHIT_LAYOUT_REFUSAL, layout)
        # Gen 3 batch W25 (M12.R7): caller_pick and metronome are not registered coordinates, and a caller's reachable moves
        # are not in the closed selected set below. A party that knows one of the four callers is refused by name.
        if _caller_known(t, data):
            return refuse(CALLER_REFUSAL, "Metronome, Assist, Mirror Move or Nature Power is in a party's moves: its draws "
                "and callees are not declared by this planner")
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
            # Gen 3 batch W27 (M15.R1, R2): a Snatch holder executes the other seat's snatchable move and a Magic Coat
            # holder its reflected copy, so those moves join the holder's closed set (their status, Leech Seed, boosts and
            # draws are then declared for the holder's effective use; over-declared, never under).
            for s, moves in enumerate(_w27_redirected(t, selected)):
                selected[s].update(moves)
            changed = before != tuple(tuple(sorted(x)) for x in selected)
        # Gen 3 batch W03b amendment: computed on the CLOSED set (Sleep Talk callables and Encore included), declared below.
        random_power_seats = _random_power_seats(t, selected)
        # Gen 3 batch W15: every reading of the axis reachable for each seat (Magnitude, Present, Tri Attack join Psywave).
        random_power_observations = _random_power_observations(t, selected)
        # Gen 3 batch W05 (M01.R2, X22, condition 7), registered at the wave-2 integration (VERDICT-W05-DESIGN Q2): a seat
        # whose CLOSED selected set holds a W05 hit-loop row reads the multihit stream (count col 0, crit/damage cols 1-6,
        # Triple Kick accuracy 9/10, Twineedle 11, contact 12-15, sleep 16-19), and its hit 1 / hit 2 read phazing[s],
        # secondary[s], effect[s][0..2]. Declared below (no whole-root refusal; MULTIHIT_COORDINATE_UNDECLARED is retired).
        multihit_seats = _multihit_seats(t, selected)
        # Gen 3 batch W17: the step refuses these rows (transition._w17_refused), so no law exists to plan.
        if (any(_species_reader(t, move) for choices in selected for move in choices)
                and not t["special_damage"].get("species_ready", True)):
            return refuse("SPECIAL_DAMAGE_SPECIES_UNAVAILABLE",
                          "Low Kick or Beat Up is reachable and the kernel table has no simulator species rows")
        # Gen 3 batch W21: the items either active may hold, and their accuracy codes (0 none, 1 Bright Powder, 2 Lax Incense).
        held_items = _held_items(data, participants)
        evasion_items = sorted({0} | {_opt(t, "held_extra", "evasion_item", item, 0) for item in held_items})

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
        # Gen 3 batch W26: Role Play copies the foe's current ability to its user and Skill Swap exchanges them
        # (transition._copy_and_change), so both join this closure; Skill Swap also gives the FOE the user's.
        _w26_names=metadata["vocabulary"]["moves"]
        _w26_named=[{_w26_names[move] for move in selected[s] if 0 <= move < len(_w26_names)} for s in range(2)]
        copies=[bool(_w26_named[s] & COPY_ABILITY_MOVES) for s in range(2)]
        swaps=[bool(_w26_named[1-s] & SWAP_ABILITY_MOVES) for s in range(2)]
        changed=any(transforms) or any(copies) or any(swaps)
        while changed:
            before=tuple(frozenset(values) for values in abilities)
            for s in range(2):
                if (transforms[s] or copies[s] or swaps[s]
                        or (trace_table is not None and any(trace_table[ability] for ability in abilities[s]))):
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
        # Gen 3 wave 2 (W05 on K; VERDICT-W05-DESIGN Q2, status-induced later-action draws): a W05 per-hit contact row
        # (multihit contact_per_hit) runs the target's contact ability on EVERY hit, and a Twineedle may poison on either
        # hit (secondary.EFFECTS' Twineedle row). Close both here as well, so a host table whose SecondaryTable contact flag
        # or Twineedle row is missing still reaches the later gates and the residual order (a superset: it only splits
        # cells). A per-hit cure (Lum Berry at the Update) only removes a status, so the closure stays a superset.
        for s in range(2):
            if any(_opt(t, 'multihit', 'contact_per_hit', move, False) for move in selected[s]):
                for ability in abilities[1-s]:
                    if _at(t, 'secondary', 'static', ability):
                        statuses[s].add(1)
                    if _opt(t, 'secondary', 'contact_status', ability):
                        statuses[s].add(_opt(t, 'secondary', 'contact_status', ability))
                    if _opt(t, 'secondary', 'effect_spore', ability, False):
                        statuses[s].update((5, 1, 3))
            if any(_opt(t, 'multihit', 'per_hit_secondary', move, False) for move in selected[1-s]):
                statuses[s].add(MULTIHIT_PSN)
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
                # Gen 3 batch W11 (M09a, X20): Minimize's own evasion +1 (markers.set_minimize, MarkerTable.self_boosts)
                # lands before a slower foe's accuracy reads this seat's evasion: it joins the self-boost delta, so both
                # orders with Haze and the foe's drops below are closed. A host table without markers has none.
                delta |= {_at(t, "markers", "self_boosts", move, [0]*7)[field] for move in selected[s]}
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
            # Gen 3 batch W26: Psych Up copies all seven of the foe's stages the same way (copy_moves.psych_up).
            if transforms[s] or bool(_w26_named[s] & COPY_STAGE_MOVES):
                for position in range(2):
                    stages[s][position].update(stages[1-s][position])
        # Gen 3 batch W26 (P7b): every conversion_type reading reachable for each seat (Conversion, Conversion 2).
        conversion_observations = _conversion_observations(t, selected)

        observations = {name: [] for name, _ in COORDINATES}
        reasons = {}

        def use(name, *obs):
            observations[name].extend(obs)

        def inactive(name, reason):
            reasons[name] = reason

        # Gen 3 batch W18: which crit_third.{s}.{h} coordinates a reachable ratio-4 hit makes live (hits 1-5 below).
        crit_third_live = [[False] * (CRIT_THIRD_HITS + 1) for _ in range(2)]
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
            # Gen 3 batch W16: _stockpile_damage adds Spit Up (static power 0, 100 per layer at basePowerCallback).
            random_damage = any(_formula_random_damage(t, move) or _at(t, "variable_moves", "hidden_power", move)
                or _at(t, "variable_moves", "returns", move) or _at(t, "variable_moves", "frustration", move)
                or _at(t, "variable_moves", "hp_dependent", move) or _random_power_damage(t, move)
                or _stockpile_damage(t, move)
                for move in selected[s])
            random_damage |= bool(observations[prefix+"3"])
            if random_damage:
                use(prefix+"4", Observation("less_than", 1), Observation("less_than", 2))
                # Gen 3 batch W18 (replaces the CRIT_RATIO_UNREPRESENTABLE refusal): hit 1's crit at the full ratio, a cut
                # for every reachable ratio 1, 2, 3, 5 on draws.s.4 and the crit_third.s.1 == 0 cell at ratio 4. The
                # Pursuit interception is hit 1 of the same seat (pursuit.intercept_critical), already in selected[s].
                if live_move[s]:
                    ratios = _crit_ratios(t, data, s, participants, selected[s])
                    if ratios is None:
                        return refuse(CRIT_RATIO_UNREPRESENTABLE, "The kernel critical table lacks its high-crit column "
                                      "or a W18 holder column, so no crit cut can be derived")
                    crit_third_live[s][1] = _crit_cuts(prefix+"4", f"crit_third.{s}.1", ratios, use)
                use(prefix+"5", Observation("identity"))
            accuracy = set()
            reachable_hustle = any(_at(t, "combat", "hustle", ability) for ability in abilities[s])
            compound=(t.get('combat') or {}).get('compound_eyes')
            sand=(t.get('weather') or {}).get('sand_veil')
            evasions = _marker_evasions(t, data, s, participants, stages[1-s][1])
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
                        for e in evasions:
                            types = {None}
                            if reachable_hustle:
                                types = {t["type"][move]}
                                if _at(t, "variable_moves", "hidden_power", move):
                                    types = {data["hidden_power_type"][s][p]
                                        or t["variable_moves"]["dark_type"] for p in participants[s]}
                                # Gen 3 batch W12 amend: Weather Ball's Gen 3 onModifyMove type (gated_moves.weather_ball,
                                # data/mods/gen3/moves.ts:664-686) is what the step's Hustle accuracy reads (transition.py
                                # hustle_accuracy, after the gated block). Per reachable climate: weather_type[climate], the
                                # static type under none (weather_type[0] is 0). `weather` always holds 0, so a Cloud Nine /
                                # Air Lock suppression (effective weather none: Normal) is in the union too.
                                if _opt(t, "gated_moves", "weather_ball", move, False):
                                    types = {t["gated_moves"]["weather_type"][climate] or t["type"][move]}
                            # Union only reachable ability/type/climate handlers.
                            # Trace entrants and weather suppression are already
                            # conservatively closed above, without a rollout.
                            for ability in abilities[s]:
                                for target in abilities[1-s]:
                                    for typ in types:
                                        hustle=bool(typ is not None and _at(t,'combat','hustle',ability)
                                            and _at(t,'combat','physical_type',typ))
                                        # Gen 3 batch W21: each reachable target evasion item; code 0 is
                                        # mechanics.accuracy_count itself.
                                        accuracy.update(Fraction(held_extra.accuracy_count(value,a,e,evasion_item=item,
                                            hustle=hustle,compound_eyes=bool(compound is not None and compound[ability]),
                                            sand_veil=bool(climate==3 and sand is not None and sand[target])))
                                            for item in evasion_items)
            use(prefix+"6", *(Observation("less_than", value) for value in sorted(accuracy)))
            # Fidelity M2: Wrap's partial-trap duration is 3+draws[s][7] (the attacker's column). Gen 3 batch W01 amend: the
            # primary confusion's duration random(2,6) = 2+draws[s][7] (transition.py effects.confuse; data/conditions.ts:174).
            # Gen 3 batch W06: a landed Thrash / Outrage / Petal Dance (lockedmove kind 1) or Uproar (kind 3) reads the same
            # column (locks.after_hit: trueDuration 2+(v&1), Uproar 2+v).
            # Gen 3 batch W10 (M08.R3/R4, X20): Disable (2+draws[s][7], durationCallback before onStart's lastMove check) and
            # Spite (2+draws[s][7], rolled before the lastMove check) read the USER's column. Declared whenever either is in
            # the closed selected set: a pre-draw failure (miss, Substitute, already disabled) reads nothing and a
            # rolled-but-failed one reads the draw; over-declaring the former only splits a cell. Taunt and Torment read no
            # chance coordinate (Taunt's BeforeMove block only removes reads of the blocked move, so the closure over-declares).
            if any(_at(t, "effects", "status", move) == 5 or _at(t, "encore", "move", move)
                    or _at(t, "secondary", "confusion", move) or _at(t, "effects", "wrap", move)
                    or _opt(t, "effects", "confuse", move, False)
                    or _at(t, "locked_moves", "kind", move) in (1, 3)
                    or _opt(t, "restrictions", "kind", move, 0) in RESTRICTION_DRAW_KINDS for move in selected[s]):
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
                # Gen 3 batch W12 (X20): Fake Out's and Snore's flinch (gated_moves.flinch_chance; the step rolls them through
                # secondary.apply on this seat's secondary column) is declared from the gated row itself as well, so the
                # declaration never depends on the secondary row having been merged. The flinch only removes the foe's later
                # reads (an over-declared foe axis stays exact); Smelling Salts' cure only removes a paralysis read
                # (draws.{s}.2 stays declared from the current status), and Weather Ball neither freezes nor thaws (gen3
                # conditions.ts:45-49 keys the thaw on the catalog type): neither adds a coordinate.
                flinch = _opt(t, "gated_moves", "flinch_chance", move, 0)
                if flinch:
                    use(f"secondary.{s}", Observation("less_than", flinch), Observation("less_than", 2*flinch))
            if any(_at(t, "sleep_talk", "move", move) for move in selected[s]):
                for p in participants[s]:
                    count = sum(bool(_at(t, "sleep_talk", "callable", move)) for move in data["moves"][s][p])
                    use(f"sleep_talk.{s}", Observation("modulo", max(1, count)))
            # Gen 3 batch W03b amendment (X10): a Psywave this seat may execute reads its own random_power column. Gen 3 batch
            # W15: so do its Magnitude, Present and Tri Attack; the seat's axis is refined by all of their observations.
            if random_power_seats[s]:
                use(f"random_power.{s}", *random_power_observations[s])
            # Gen 3 batch W26 (X20): a Conversion / Conversion 2 this seat may execute reads its own conversion_type column.
            # Its type change can alter the OTHER seat's later same-step reads (immunity, STAB, Thunder Wave on Ground);
            # those axes are already declared from move presence regardless of the defender's type (over-declared), so
            # declaring this axis in both Speed orders is enough; ordinary_law then refuses it by name for the native side.
            if conversion_observations[s]:
                use(f"conversion_type.{s}", *conversion_observations[s])

        # Gen 3 batch W27 (M15.R6 / G9): the reflected copy's accuracy roll reads bounce_accuracy[h], h the Magic Coat
        # holder, against the holder's accuracy stage and the ORIGINAL user's (seat 1-h's) evasion stage (Foresight-resolved
        # via _marker_evasions, W11), with the holder's Hustle / Compound Eyes and the original user's Sand Veil and Bright
        # Powder / Lax Incense (evasion_items, W21; transition.py _accuracy_hit(side=holder, foe=original user)). Only a
        # numeric roll reads it: an always-hit reflectable move (Mean Look, Block, Spider Web, Yawn) declares nothing.
        bounce_moves = _w27_bounce_moves(t, selected)
        compound = (t.get('combat') or {}).get('compound_eyes')
        sand = (t.get('weather') or {}).get('sand_veil')
        for h in range(2):
            thresholds = set()
            bounce_evasions = _marker_evasions(t, data, h, participants, stages[1-h][1])
            for move in sorted(bounce_moves[h]):
                if t["always_hit"][move]:
                    continue
                if type(t["accuracy"][move]) is not int or not 0 <= t["accuracy"][move] <= 100:
                    return refuse('ACCURACY_DOMAIN',
                        'Actual numeric kernel accuracy must be an integer in0..100 before partitioning')
                for climate in weather:
                    for a in stages[h][0]:
                        for e in bounce_evasions:
                            for ability in abilities[h]:
                                for target in abilities[1-h]:
                                    hustle = bool(_at(t, 'combat', 'hustle', ability)
                                                  and _at(t, 'combat', 'physical_type', t["type"][move]))
                                    for item in evasion_items:
                                        thresholds.add(Fraction(held_extra.accuracy_count(t["accuracy"][move], a, e,
                                            evasion_item=item, hustle=hustle,
                                            compound_eyes=bool(compound is not None and compound[ability]),
                                            sand_veil=bool(climate == 3 and sand is not None and sand[target]))))
            if thresholds and live_move[h] and live_move[1-h]:
                use(f"bounce_accuracy.{h}", *(Observation("less_than", value) for value in sorted(thresholds)))
            else:
                inactive(f"bounce_accuracy.{h}", "No Magic Coat in this seat's closed selected set facing a reflectable "
                    "numeric-accuracy move in the other seat's closed set (both seats must use a move this step); the "
                    "reflected copy's accuracy roll is the stream's only reader in transition.py")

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
            inactive("draws.1.10", "Non-resuming first voluntary runSwitch reads draws.1.10 (selector transition.py:1861, ordinary run-switch use transition.py:1985-1989; chance_hooks.cjs:711-717) for one entrant only (ord_entering has one True side); onAnySwitchIn White Herb touches only its own holder and commutes, so the coin cannot change the outcome")
        seed = [any(data["volatile"][s][p] & 4 for p in participants[s]) or
                any(_at(t, "sustain", "seed", move) for move in selected[1-s]) for s in range(2)]
        if not replacement and all(seed):
            use("draws.0.10", Observation("identity"))
        if not replacement and all(statuses[s] & {2, 3, 4} for s in range(2)):
            use("draws.1.9", Observation("identity"))
        # §6: the appended effect stream (fidelity R, design 2.1; M2's residual consumers). transition.py:1556-1562 reads
        # ChanceInputs.effect; a resumed suspended turn reads the saved block instead (refused above).
        for s in range(2):
            # Attract can land before the slower actor reads its roll (transition.py:2183-2184).
            # selected includes callable Sleep Talk and Encore closure.
            if live_move[s] and (any(data['volatile'][s][p] & 128 for p in participants[s])
                    or any(_opt(t, 'infatuation', 'attract', move, False) for move in selected[1-s])):
                use(f'effect.{s}.4', Observation('less_than', 1))
            # Bonemerang's second hit (transition.py:3034-3075, run when damage_moves.hits>1 at transition.py:3718-3719): its own critical
            # roll effect[s][0] (critical.is_critical: below 2 for a high-crit move, else below 1; below 1 without the
            # table) and damage roll 85+effect[s][1]. Callers and Encore are already in the selected closure.
            critical = (t.get("critical") or {}).get("high")
            second_hit = [move for move in selected[s] if _at(t, "damage_moves", "hits", move) > 1]
            # Gen 3 wave 2 (W05 on K): hit 2 of every W05 hit-loop row reads effect[s][0/1] exactly as Bonemerang's second
            # hit does (multihit.hit_rolls). damage_moves.hits > 1 already names Double Kick, Twineedle and Triple Kick; the
            # [2,5] members (hits -1) join here. Read only when hit 2 runs: a first-hit stop only leaves the cut unread.
            second_hit = sorted(set(second_hit) | set(multihit_seats[s]))
            if second_hit:
                use(f"effect.{s}.0", *(Observation("less_than", 2 if critical is not None and critical[move] else 1)
                                       for move in sorted(second_hit)))
                # Gen 3 batch W18: hit 2 at the full ratio (replaces the former Stick-only <4 cut): every reachable ratio
                # 1, 2, 3, 5 on effect.s.0 and the crit_third.s.2 == 0 cell at ratio 4.
                ratios = _crit_ratios(t, data, s, participants, second_hit)
                if ratios is None:
                    return refuse(CRIT_RATIO_UNREPRESENTABLE, "The kernel critical table lacks its high-crit column "
                                  "or a W18 holder column, so no hit-2 crit cut can be derived")
                crit_third_live[s][2] = _crit_cuts(f"effect.{s}.0", f"crit_third.{s}.2", ratios, use)
                use(f"effect.{s}.1", Observation("identity"))
            # Yawn's residual sleep (transition.py:5905-5929): a holder whose count is 1 when this residual runs sleeps
            # for 2+effect[s][2], s the drowsy mon's own side. A Yawn landing this turn sets 2 (transition.py:4624-4639), which ends
            # at the next turn's residual, and only a holder that stays in keeps a count (entry.py, baton.py drop it).
            if not replacement and any(_counter(data, "yawn_counter", s, p) == 1 for p in participants[s]):
                use(f"effect.{s}.2", Observation("identity"))
        # Gen 3 wave 2 (W05 on K; VERDICT-W05-DESIGN Q2; V05 section 3.1): the registered multihit stream, per seat, on
        # the CLOSED selected set (the effective selected or called move: Sleep Talk callables and an Encore lock
        # included). A seat with no W05 hit-loop row reads none of its twenty columns. Every reader is declared up to each
        # row's count (_multihit_hits), never cut by a stop predicate (a KO, a newly sleeping user, a missed Triple Kick
        # re-roll; a cure only lets more hits run, all of which are declared): a complete, conservative superset except
        # the count index, which is an exact partition. Over the cap stays a whole-root refusal (CHANCE_CARDINALITY_CAP).
        compound = (t.get('combat') or {}).get('compound_eyes')
        sand = (t.get('weather') or {}).get('sand_veil')
        critical = (t.get("critical") or {}).get("high")
        for s in range(2):
            moves = multihit_seats[s]
            names = [f"multihit.{s}.{column}" for column in range(len(MULTIHIT_BOUNDS))]
            if not moves:
                for name in names:
                    inactive(name, "No W05 hit-loop row (a multi-hit member or Double Kick) in this seat's closed selected "
                        "set (Sleep Talk callables and Encore lock included); only the executing side's hit loop reads its row")
                continue
            hits = {move: _multihit_hits(t, move, living=sum(value > 0 for value in data["hp"][s])) for move in moves}
            # Column 0: multihit.hit_count reads the [2,5] index only for a RANGE_2_5 member (exact count partition).
            if any(_opt(t, "multihit", "hits", move, 0) == MULTIHIT_RANGE_2_5 for move in moves):
                use(names[MULTIHIT_COUNT_COLUMN], *MULTIHIT_COUNT_OBSERVATIONS)
            else:
                inactive(names[MULTIHIT_COUNT_COLUMN], "Only fixed-count rows (Twineedle 2, Triple Kick 3, Double Kick's "
                    "damage_moves.hits, Beat Up's hitters) in this seat's closed selected set: none reads the count index")
            # Columns 1-8: hits 3-6's own crit roll (critical.is_critical, as for hit 2) and damage roll 85+draw.
            for hit, (crit_column, damage_column) in MULTIHIT_ROLL_COLUMNS.items():
                reach = [move for move in moves if hits[move] >= hit]
                if not reach:
                    for column in (crit_column, damage_column):
                        inactive(names[column], f"No W05 row in this seat's closed selected set can reach hit {hit}")
                    continue
                use(names[crit_column], *(Observation("less_than", 2 if critical is not None and critical[move] else 1)
                                          for move in reach))
                # Gen 3 batch W18 x W05: hits 3-5 at the full ratio, over the rows that can reach this hit: every reachable
                # ratio 1, 2, 3, 5 on the hit's own multihit crit column and the crit_third.s.hit == 0 cell at ratio 4.
                ratios = _crit_ratios(t, data, s, participants, reach)
                if ratios is None:
                    return refuse(CRIT_RATIO_UNREPRESENTABLE, "The kernel critical table lacks its high-crit column "
                                  f"or a W18 holder column, so no hit-{hit} crit cut can be derived")
                crit_third_live[s][hit] = _crit_cuts(names[crit_column], f"crit_third.{s}.{hit}", ratios, use)
                use(names[damage_column], Observation("identity"))
            # Columns 9-10: Triple Kick's re-rolled accuracy of hits 2 and 3 (multihit.later_hit_accuracy through
            # held_extra.accuracy_hit): every reachable accuracy / evasion stage pair (a positive evasion read as 0 under
            # Foresight), Hustle on or off, Compound Eyes, Sand Veil in sand, and each target evasion item.
            for hit, column in MULTIHIT_ACCURACY_COLUMNS.items():
                reach = [move for move in moves if _opt(t, "multihit", "multiaccuracy", move, False) and hits[move] >= hit]
                if not reach:
                    inactive(names[column], f"No multiaccuracy row (Triple Kick) in this seat's closed selected set can "
                        f"reach hit {hit}")
                    continue
                thresholds = set()
                for move in reach:
                    for climate in weather:
                        for a in stages[s][0]:
                            for e in stages[1-s][1] | {0}:
                                for ability in abilities[s]:
                                    hustles = {False, bool(_at(t, 'combat', 'hustle', ability))}
                                    for target in abilities[1-s]:
                                        for hustle in hustles:
                                            for item in MULTIHIT_EVASION_ITEMS:
                                                thresholds.add(Fraction(held_extra.accuracy_count(t["accuracy"][move], a, e,
                                                    evasion_item=item, hustle=hustle,
                                                    compound_eyes=bool(compound is not None and compound[ability]),
                                                    sand_veil=bool(climate == 3 and sand is not None and sand[target]))))
                use(names[column], *(Observation("less_than", value) for value in sorted(thresholds)))
            # Column 11: Twineedle's hit-2 poison roll (multihit.secondary_event), both Serene Grace multipliers.
            for hit, column in MULTIHIT_SECONDARY_COLUMNS.items():
                reach = [move for move in moves if _opt(t, "multihit", "per_hit_secondary", move, False) and hits[move] >= hit]
                if not reach:
                    inactive(names[column], f"No per-hit secondary row (Twineedle) in this seat's closed selected set can "
                        f"reach hit {hit}")
                    continue
                for move in reach:
                    chance = _at(t, "secondary", "chance", move) or MULTIHIT_TWINEEDLE_CHANCE
                    use(names[column], Observation("less_than", chance), Observation("less_than", 2*chance))
            # Columns 12-19: the target's contact ability on hits 2-5 of a per-hit contact row (multihit.contact_event),
            # and the Effect Spore sleep length of the same hit. The cuts are the target seat's reachable abilities'.
            contact = [move for move in moves if _opt(t, "multihit", "contact_per_hit", move, False)]
            cuts = set()
            if any(_at(t, 'secondary', 'static', ability) or _opt(t, 'secondary', 'contact_status', ability)
                   or _opt(t, 'infatuation', 'cute_charm', ability, False) for ability in abilities[1-s]):
                cuts.add(MULTIHIT_ABILITY_CUT)
            spore = any(_opt(t, 'secondary', 'effect_spore', ability, False) for ability in abilities[1-s])
            if spore:
                cuts.update(MULTIHIT_SPORE_CUTS)
            for hit, column in MULTIHIT_CONTACT_COLUMNS.items():
                reach = [move for move in contact if hits[move] >= hit]
                if reach and cuts:
                    use(names[column], *(Observation("less_than", cut) for cut in sorted(cuts)))
                else:
                    inactive(names[column], f"No per-hit contact row in this seat's closed selected set can reach hit {hit} "
                        "against a reachable Static, Poison Point, Flame Body, Cute Charm or Effect Spore holder")
                if reach and spore:
                    use(names[MULTIHIT_SLEEP_COLUMNS[hit]], Observation("identity"))
                else:
                    inactive(names[MULTIHIT_SLEEP_COLUMNS[hit]], f"No per-hit contact row in this seat's closed selected set "
                        f"can reach hit {hit} against a reachable Effect Spore holder")
            # Hit 1 of a per-hit contact row reads phazing[s] and effect[s][2] (multihit.contact_rolls), the same draws as the
            # single post-move contact event above; declared here too in case the host table's contact flag misses the row.
            if contact and cuts:
                use(f"phazing.{s}", *(Observation("less_than", cut) for cut in sorted(cuts)))
            if contact and spore:
                use(f"effect.{s}.2", Observation("identity"))
        # Gen 3 batch W21 (X20): the quick_claw roll and the held_extra columns this step can read.
        held_reads = _held_reads(t, held_items, selected, [bool(observations[f"draws.{s}.3"]) for s in range(2)],
                                 replacement=replacement, living=[sum(v > 0 for v in data["hp"][s]) for s in range(2)])
        for name, _ in HELD_COORDINATES:
            if name in held_reads:
                use(name, *held_reads[name])
            else:
                inactive(name, "No reader of this W21 coordinate is reachable: no Quick Claw, King's Rock or Focus Band held by "
                    "a participant, no selected move (Sleep Talk callables and Encore lock included) that reaches its hit or crash, "
                    "a replacement request, or a delayed-impact column (delayed roots are refused whole)")
        # Gen 3 batch W18 (G8): crit_third.{s}.{h} is live only where a ratio-4 hit is reachable (declared above: hit 1,
        # hit 2, and the W05 hit loop's hits 3-6, hit 6 for Beat Up only); every other one is inactive by name.
        for s in range(2):
            for h in range(1, CRIT_THIRD_HITS + 1):
                if crit_third_live[s][h]:
                    continue
                inactive(f"crit_third.{s}.{h}", f"crit_third.{s}.{h} is read only at crit ratio 4 on hit {h}"
                    + (" (Beat Up only)" if h > MULTIHIT_MAX_HITS else "")
                    + "; no reachable ratio-4 hit for this seat (critical.ratio over the closed selected set, "
                    "participants' items and species, existing FOCUS_ENERGY bits; X20: Focus Energy adds no same-turn draw)")
        # Shed Skin may become statused or be copied by Trace during either action.
        # Preserve the exact 33/100 partition even when the current holder is healthy.
        for s in range(2):
            if not replacement and any(_opt(t,'entry','shed_skin',a,False) for a in abilities[s]):
                use(f'shed_skin.{s}',Observation('less_than',33))
        # The order-10 partial-trap pair (transition.py:5520, transition.py:5884-5904 with residual_order): effect[0][3] orders the two
        # Wrap holders' events at equal Speed. A seat holds a trap already or gets one from the other's Wrap (transition.py:4947-4952).
        trapped = [any(_counter(data, "partial_trap_counter", s, p) > 0 for p in participants[s])
                   or any(_at(t, "effects", "wrap", move) for move in selected[1-s]) for s in range(2)]
        if not replacement and all(trapped):
            use("effect.0.3", Observation("identity"))
        # Perish Song's order-12 pair (transition.py:6186-6207): effect[1][3] orders the two holders at equal Speed.
        # Perish Song gives every active without a count one (transition.py:4611-4617), so either seat's use reaches both.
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
        # Gen 3 batch W06 (M03.R5, X12): the Uproar pair on residual_ties column 3, reachable only when both seats may hold
        # uproar at this residual (_uproar_holders); state-inert, so declared and branching (like Ingrain).
        uproar_name = f"residual_ties.{UPROAR_RESIDUAL_TIES_COLUMN}"
        if replacement or not all(_uproar_holders(metadata, data, selected)):
            inactive(uproar_name, f"The Uproar pair reads {uproar_name} only when both actives hold uproar at equal Speed; "
                + ("a replacement request runs no order-10 residual" if replacement else
                   "not both seats can hold it at this residual (existing uproar slots, own closed selected sets)"))
        else:
            use(uproar_name, Observation("identity"))
        # Gen 3 batch W10 (M08): the order-10 subOrder-15 Taunt pair reads residual_ties.4 only when both seats may be
        # taunted at this residual (an existing taunt_counter on any party member, a Baton Pass recipient inherits it; or
        # a Taunt in the OPPOSING seat's closed selected set). Each end touches only its holder's own counter, so the
        # column is state-inert: declared and branching, like Ingrain, never refused.
        taunted = _taunt_holders(t, data, selected, participants)
        if replacement or not all(taunted):
            inactive("residual_ties.4", "The Taunt pair reads residual_ties.4 only when both actives are taunted at equal "
                "Speed; " + ("a replacement request runs no order-10 residual" if replacement else
                "not both seats can be taunted at this residual (existing counters, foe closed selected sets)"))
        else:
            use("residual_ties.4", Observation("identity"))
        # Gen 3 batch W06 (M03.R8 P4, X17): lock_fatigue.{s}, read only where the fatigue confusion Start runs
        # (_lock_fatigue_seats). A reachable seat refuses the whole root by name (LOCK_FATIGUE_REFUSAL).
        fatigue_seats = _lock_fatigue_seats(t, data, abilities)
        for s in range(2):
            if not replacement and fatigue_seats[s]:
                return refuse(LOCK_FATIGUE_REFUSAL, f"Seat {s}'s lockedmove may end at this residual with trueDuration <= 1 "
                    f"and start confusion for 2 + lock_fatigue.{s}; that sampled remaining duration has no native "
                    "representation and the version-1 native step has no lock_fatigue operand (no silent native draw)")
            inactive(f"lock_fatigue.{s}", "No lockedmove of this seat ends at this residual with trueDuration <= 1 and a "
                "confusion Start (a lock started this step lasts past it; Own Tempo blocks the Start)"
                + ("; a replacement request runs no residual" if replacement else ""))
        for column in range(len(RESIDUAL_TIES_KINDS), RESIDUAL_TIES_COLUMNS):
            if column in (UPROAR_RESIDUAL_TIES_COLUMN, RESIDUAL_TIES_TAUNT_COLUMN):
                continue   # Gen 3 batch W06 (Uproar col 3) and W10 (Taunt col 4): declared above
            inactive(f"residual_ties.{column}", "Frozen reserved residual_ties column (5 Disable, "
                "6 the delayed order-11 pair, 7 spare): transition.py's tie concatenation reads only columns 0-4 "
                "(Disable's end has no residual order in Gen 3: it ticks in the unnumbered tail, per holder), and a root "
                "that can reach the order-11 pair was refused (DELAYED_IMPACT_UNPLANNED)")
        for name, _ in DELAYED_ACCURACY_COORDINATES:
            inactive(name, "Only a Future Sight / Doom Desire impact reads the delayed_accuracy stream; a root that can reach "
                "one was refused (DELAYED_IMPACT_UNPLANNED)")
        # Gen 3 batch W19 (condition 6) + W20 (I3 condition 5): item_pick.{s} is live iff a flavour-berry confusion Start
        # (_item_pick_seats) or a Starf Berry stat selection (_starf_pick_seats) may run on seat s at this step's residual
        # 10/4; one held item per holder, so never both on the same seat. The native consumer has no item_pick operand:
        # ordinary_law refuses an active axis by name.
        item_pick_seats = _item_pick_seats(t, data, selected, participants)
        starf_pick_seats = _starf_pick_seats(t, data, selected, participants)
        for s in range(2):
            if not replacement and starf_pick_seats[s]:
                use(f"item_pick.{s}", *ITEM_PICK_STARF_OBSERVATIONS)
            elif not replacement and item_pick_seats[s]:
                use(f"item_pick.{s}", ITEM_PICK_CONFUSION_OBSERVATION)
            else:
                inactive(f"item_pick.{s}", "No flavour-berry confusion Start or Starf Berry pick can run on this seat at this residual "
                    + ("(a replacement request runs no order-10 residual)" if replacement else
                       "(no participant may hold or receive a disliked flavour berry or Starf Berry; Oran, Sitrus and Lansat read nothing)"))
        inactive("draws.1.0","Speed Boost/Shed Skin paired callbacks change only their own holder; neither can KO or alter the frozen residual ordering")
        inactive("draws.0.9", "Selected item callbacks heal or boost only their own live holder; neither can KO, resurrect, or alter the frozen residual ordering or the other's callback")
        inactive("draws.1.11", "Encore residual callbacks change only own counter/lock and cannot KO or alter the other's callback")
        inactive("initial_tie", "Full input mapper refuses unresolved entry_pending; initialize has no eligible initial callback")
        for s in range(2):
            if not random_power_seats[s]:
                inactive(f"random_power.{s}", "No Psywave, Magnitude, Present or Tri Attack in this seat's closed selected set (Sleep Talk callables and Encore lock included); these four are the stream's only readers in transition.py")
            if not conversion_observations[s]:
                inactive(f"conversion_type.{s}", "No Conversion or Conversion 2 in this seat's closed selected set (Sleep Talk callables and Encore lock included); they are the stream's only readers in transition.py (W26)")
        if not observations["entry_ties.0"]:
            inactive("entry_ties.0", "Full input mapper refuses pending_residual; non-resuming second voluntary runSwitch tie (transition.py:1985-1989, chance_hooks.cjs:718-719) is read only on a double voluntary switch with an entry table")
        if any(_at(t, "phazing", "move", move) for choices in selected for move in choices):
            inactive("entry_ties.1", "Full input mapper refuses pending_residual; on a non-resuming drag, chance_hooks.cjs:709-710 couples entry_ties.1 on the simulator side only — transition.py/phazing.py never reads it, at most one entrant enters (clearVolatile zeroes its boosts), and White Herb commutes")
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
