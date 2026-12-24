"""The order-10 residual list's order keys, and the positions each event kind can take there (jax-free).

transition.step_with_chance runs Showdown's order-10 residual handlers (fieldEvent('Residual'), sorted by comparePriority:
Speed, then subOrder; sim/battle.ts:404-411) as a fixed list of EVENTS events, one per side per kind. Event e is side
EVENT_SIDES[e]'s handler of kind EVENT_KIND[e] at subOrder EVENT_SUBORDER[e]. Per lane the step builds every event's key

    event_key(end_speed[EVENT_SIDES[e]], EVENT_SUBORDER[e], tie[e]) = -speed*SPEED_MULTIPLIER + subOrder*SUBORDER_STRIDE + (tie & 1)

where the two events of a pair (TIE_PAIR, one per side, same subOrder) share one tie draw and take complementary bits
((draw ^ side) & 1; the inert Yawn pair's draw is the fixed 0). It argsorts the keys and runs one handler per position.

Two invariants make the kinds a position can hold a static fact (tests/test_gpu_engine_residual_order.py checks both on
transition.py's source):
(a) a position is a rank among all EVENTS keys whether or not its event is active: an inactive event keeps its real key
    (no sentinel key) and the loop visits every position (no compaction);
(b) Speed and the tie are fixed before the loop (end_speed, tie, event_keys and event_order are built once, ahead of it),
    and nothing inside the loop reorders.
Then the event at position p depends only on the two actives' Speed relation and the tie draws. POSITIONS[kind] is every
position a kind's events take, over every Speed gap that can give its own order and every tie draw: an exhaustive
enumeration of the step's own keys (the fixed Yawn draw is enumerated too, which can only widen its set). At any other
position the kind's event mask is all false. To cut the traced step's size, Fidelity M2's R1 emits the Wrap and Yawn
handler blocks only at POSITIONS['wrap'] and POSITIONS['yawn'], and R2 does the same for the five older handlers (Speed
Boost, Leftovers and the pinch berries, Leech Seed, brn/psn/tox, Encore): 20 of their 100 position slots (19 of 70 before
Gen 3 batch W13 added the Ingrain, Nightmare and Curse kinds, whose blocks are emitted only at their own POSITIONS too;
each new kind's group holds at most one handler per side: X12's closure). In lifecycle mode
Encore still runs at every position (its kernel-risk branch counts each visit), and without the entry table so does every
older handler (transition.py's _all_positions).
"""
import itertools
import types

KINDS = ('ability', 'heal', 'seed', 'status', 'wrap', 'encore', 'yawn', 'ingrain', 'nightmare', 'curse', 'uproar', 'taunt')
# Speed Boost and Shed Skin (mutually exclusive ability handlers, subOrder 3), Leftovers and the pinch berries (4), Leech Seed (5), brn/psn/tox (6), partiallytrapped (9),
# Encore (14) and Yawn (19), side 0's event then side 1's. Gen 3 batch W13 (WIRE-RULINGS M09b.R1, X12) appends Ingrain (1),
# Nightmare (7) and Curse (8) (data/mods/gen4/moves.ts:703-704, 991-992, 284-285) as events 14-19, after the existing
# fourteen, so every older event index (and transition.py's tie concatenation for them) is unchanged. Each new kind has
# one event per side and its own tie pair (7, 8, 9), fed by ChanceInputs.residual_ties columns 0, 1, 2.
# Gen 3 batch W06 (WIRE-RULINGS M03.R5; X12; the frozen residual_ties column table) appends Uproar (order 10,
# subOrder 11, data/mods/gen4/moves.ts:1487-1488) as events 20-21, tie pair 10, fed by residual_ties column 3 (no fresh
# stream); every older event index and tie is unchanged.
# Gen 3 batch W10 (WIRE-RULINGS M08.R5, X12) appends Taunt (subOrder 15; data/mods/gen4/moves.ts:1413-1414, inherited by
# Gen 3) as events 22-23, after Uproar, so every older event index and tie is unchanged; its pair (11) is fed by the
# frozen residual_ties column 4. Disable has no order in Gen 3 (gen3 :210-211): it ticks in the unnumbered tail, outside
# this list (transition.py, beside mustrecharge's tick).
EVENT_KIND = ('ability', 'ability', 'heal', 'heal', 'seed', 'seed', 'status', 'status', 'wrap', 'wrap', 'encore', 'encore',
              'yawn', 'yawn', 'ingrain', 'ingrain', 'nightmare', 'nightmare', 'curse', 'curse', 'uproar', 'uproar',
              'taunt', 'taunt')
EVENT_SIDES = (0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1)
EVENT_SUBORDER = (3, 3, 4, 4, 5, 5, 6, 6, 9, 9, 14, 14, 19, 19, 1, 1, 7, 7, 8, 8, 11, 11, 15, 15)
# The tie draw each event reads: pair k's two events take draw_k ^ EVENT_SIDES[e], complementary bits.
TIE_PAIR = (0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11)
SPEED_MULTIPLIER = 64
SUBORDER_STRIDE = 2
EVENTS = len(EVENT_KIND)
if not len(EVENT_SIDES) == len(EVENT_SUBORDER) == len(TIE_PAIR) == EVENTS or not set(EVENT_KIND) <= set(KINDS):
    raise ValueError('residual_order: the event tables disagree')


def event_key(speed, suborder, tie):
    """Speed first (faster first), then subOrder, then the tie's low bit: the identity on a bound-2 draw ^ side, and an explicit
    wider draw (a fixture's 99) still sorts every event inside POSITIONS. Applied to transition's jnp arrays and to ints."""
    return -speed*SPEED_MULTIPLIER + suborder*SUBORDER_STRIDE + (tie & 1)


def kind_events(kind):
    """(first, stop): the contiguous event indices of `kind`."""
    events = [e for e, k in enumerate(EVENT_KIND) if k == kind]
    if not events or events != list(range(events[0], events[-1] + 1)):
        raise ValueError(f'residual_order: the {kind} events {events} are not contiguous')
    return events[0], events[-1] + 1


def is_kind(event, kind):
    """The step's event-kind mask for an event index (an int or an integer array). One-sided at the list's ends, so the
    comparisons are M2's own: event < 2, (event >= 2) & (event < 4), ..., and since W13 (event >= 12) & (event < 14) for
    Yawn; since W06 (event >= 18) & (event < 20) for Curse and (event >= 20) & (event < 22) for Uproar; since W10
    event >= 22 for Taunt, the list's new last kind."""
    first, stop = kind_events(kind)
    if first == 0:return event < stop
    if stop == EVENTS:return event >= first
    return (event >= first) & (event < stop)


def speed_gaps():
    """Every Speed gap (side 0's end_speed minus side 1's, an integer) that can give its own order. A cross-side comparison
    is decided by Speed alone once gap*SPEED_MULTIPLIER exceeds the span of subOrder*SUBORDER_STRIDE + tie, so any larger
    gap repeats the bound's order; same-side comparisons never read Speed."""
    parts = [event_key(0, suborder, tie) for suborder in EVENT_SUBORDER for tie in (0, 1)]
    bound = (max(parts) - min(parts)) // SPEED_MULTIPLIER + 1
    return range(-bound, bound + 1)


def orders():
    """Every order the step can give: (gap, draws, keys, order) for each Speed gap and each tie draw per pair. order is the
    stable argsort of the keys (jnp.argsort's): position p holds event order[p]."""
    for gap in speed_gaps():
        speed = (max(gap, 0), max(-gap, 0))
        for draws in itertools.product((0, 1), repeat=max(TIE_PAIR) + 1):
            keys = [event_key(speed[EVENT_SIDES[e]], EVENT_SUBORDER[e], draws[TIE_PAIR[e]] ^ EVENT_SIDES[e]) for e in range(EVENTS)]
            yield gap, draws, keys, sorted(range(EVENTS), key=lambda e: (keys[e], e))


def reachable_positions():
    """{kind: frozenset of the positions its events take over orders()}."""
    found = {kind: set() for kind in KINDS}
    for *_, order in orders():
        for position, event in enumerate(order):found[EVENT_KIND[event]].add(position)
    return {kind: frozenset(found[kind]) for kind in KINDS}


# The gating sets, derived from the constants above (Gen 3 batch W06 + W10: 24 events, twelve kinds; a kind of subOrder
# rank r among the twelve takes r, 12+r, 2r and 2r+1): ingrain 0, 1, 12; ability 1, 2, 3, 13; heal 2, 4, 5, 14;
# seed 3, 6, 7, 15; status 4, 8, 9, 16; nightmare 5, 10, 11, 17; curse 6, 12, 13, 18; wrap 7, 14, 15, 19;
# uproar 8, 16, 17, 20; encore 9, 18, 19, 21; taunt 10, 20, 21, 22; yawn 11, 22, 23 (46 of the 288 position x kind
# slots; the five older R2 handlers still hold 20). The span of subOrder*SUBORDER_STRIDE + tie is still 39 - 2 = 37 <
# SPEED_MULTIPLIER = 64, so a Speed gap of 1 still decides every cross-side comparison and speed_gaps() stays (-1, 0, 1).
# Read-only (a mapping proxy of frozensets), so nothing can change the gating sets at runtime. POSITIONS is always
# derived from the constants, never from this comment.
POSITIONS = types.MappingProxyType(reachable_positions())


# ---------------------------------------------------------------------------------------------------------------------
# Order 11 (Gen 3 batch W08, M07; WIRE-RULINGS X12): the slot kind. Not an order-10 event: the tables above (KINDS,
# EVENT_*, TIE_PAIR, POSITIONS) and both invariants are unchanged. transition.step_with_chance runs the pass after the
# order-10 list's loop and before Perish Song (order 12), in this order:
# - the only Gen 3 order-11 handler is the futuremove slot condition (data/mods/gen4/conditions.ts:134-137), at most one
#   per side in singles (one active slot per side; a busy slot refuses a second, data/mods/gen4/moves.ts:559), so a tie
#   group at order 11 holds at most two handlers and a single pairwise bit is the whole shuffle (sim/battle.ts:452-472);
# - a slot condition's effectHolder is the slot's Pokemon, so the pair sorts by the occupants' Speed (the end_speed
#   snapshot), faster first; both carry the same order, priority and subOrder (3, a slot condition), so an exact Speed
#   tie is decided by the pair's own coordinate, residual_ties column FUTURE_TIE_COLUMN (frozen by W13: 0 Ingrain, 1
#   Nightmare, 2 Curse, 3 Uproar, 4 Taunt, 5 Disable, 6 the delayed order-11 pair, 7 spare): tie & 1 is the side that
#   runs first. Nothing inside the pass reorders.
SLOT_ORDER = 11
SLOT_KINDS = ('future',)
SLOT_EVENT_SIDES = (0, 1)
SLOT_SUBORDER = 3
RESIDUAL_TIE_COLUMNS = ('ingrain', 'nightmare', 'curse', 'uproar', 'taunt', 'disable', 'future', 'spare')
FUTURE_TIE_COLUMN = RESIDUAL_TIE_COLUMNS.index('future')
if FUTURE_TIE_COLUMN != 6 or SLOT_ORDER - 1 != 10 or len(SLOT_EVENT_SIDES) != 2:
    raise ValueError('residual_order: the order-11 slot tables disagree')


def slot_first(speed0, speed1, tie):
    """The side whose order-11 slot handler runs first (ints): the faster occupant, else tie & 1."""
    if speed0 != speed1:
        return int(speed1 > speed0)
    return tie & 1


def slot_orders():
    """Every order-11 order the step can give: (gap sign, tie, (first, second)) over the three Speed relations and both
    tie bits. Two handlers, so a pair order is complete."""
    for speeds in ((1, 0), (0, 0), (0, 1)):
        for tie in (0, 1):
            first = slot_first(*speeds, tie)
            yield (speeds[0] > speeds[1]) - (speeds[0] < speeds[1]), tie, (first, 1 - first)
