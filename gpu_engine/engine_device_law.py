"""The shared set-posterior law's device fold (workstream P, P3; set_posterior_law = 3).

The device twin of set_posterior_reference.Reference for every public encounter slot of both sides ([B,2,6]: the law
state of side s's mons is what side 1 - s believes about them). It carries only what the law adds to the public
trackers, which keep today's hard facts (belief_mask / the visible basis):
- hard: the law's own hard exclusions as allowed-variant bits: H3b (the original item: the first item shown while the
  holder was unmutated, or the item a Knock Off / Trick took from it) and H5 (a broken choice lock: two different
  freely selected moves in one stay rule Choice Band out, unless the item is shown or mutated);
- evid, loglik: the damage evidence (D7 their hit on our active, exact HP; D8 our hit on theirs from a shown 100%):
  an admitted strike adds LOG_Q[count] on every support variant that fits and clears the evidence bit of every
  support variant that fits none;
- conflict: sticky (an off-model drop, a single-variant clean evaluation fitting 0 rolls, a contradiction restart,
  a never-generated support);
- previous: the last settled hard and valid support, for the growth restart.

settle() is the eager ladder: a growth of hard and valid restarts the evidence, a hard edit that leaves no
evidence-consistent valid variant restarts it and sets the conflict bit. It runs before every strike verdict, at
every public turn and inside readout (a pure view), so a verdict always sees the settled support. engine_device_belief
.project turns the readout fields into the support ladder and the lane weights. Every function here is traced only
when the belief tables carry the law's strike tables (law 3), so the flag-off and law-2 programs are unchanged.
"""
from typing import NamedTuple

import jax.numpy as j
import numpy as np

from . import lane_index as _li

ALL = 0xFFFFFFFF


class Fold(NamedTuple):
    hard: object        # [B,2,6,2] uint32 allowed-variant bits of the law's own hard rules (H3b, H5)
    evid: object        # [B,2,6,2] uint32 evidence bits
    loglik: object      # [B,2,6,64] int32
    conflict: object    # [B,2,6] bool, sticky
    original: object    # [B,2,6] int32 H3b original item (metadata vocabulary id), 0 unknown
    stay_move: object   # [B,2,6] int32 H5: the stay's first freely selected move (engine move id), 0 none
    previous: object    # [B,2,6,2] uint32 the last settled hard and valid support
    fresh_sub: object   # [B,2] bool: side's active's Substitute is its own, fresh and unhit (D7's interval fit)
    # Measurement only (engine self-play with full truth, gate Y2): the true source variant of every team member by
    # PHYSICAL party slot ([B,2,6] int32, -1 unknown) and per-member verdict counters ([B,2,6,6] int32: admitted in / out,
    # true variant fitting 0 rolls in / out (a false exclusion), true variant outside the event-time support in / out).
    # None in every collector and encoder program; set by a measurement harness after initialisation.
    truth: object = None
    stats: object = None


class LawStrike(NamedTuple):
    posterior: object    # device_set_posterior.PosteriorTables (D7)
    out: object          # device_set_posterior_out.OutTables (D8)
    sleep_talk: object   # metadata vocabulary move id of Sleep Talk (0: absent)
    choice_band: object  # metadata vocabulary item id of Choice Band (0: absent)
    # [S,64] bool on the source species axis: the variant holds an item on the law's engine-gap list
    # (set_posterior_law.ENGINE_GAP_ITEMS), and carries an ability on its gap-ability list (_ABILITIES). An incoming
    # multi-variant strike is refused when a support variant's gap item boosts its version of the move type
    # (StrikeResult.boosted) or a support variant carries a gap ability (Reference._guarded).
    gap: object = None
    gap_ability: object = None


def empty(b):
    ones = j.full((b, 2, 6, 2), ALL, j.uint32)
    z = j.zeros((b, 2, 6), j.int32)
    return Fold(ones, ones, j.zeros((b, 2, 6, 64), j.int32), j.zeros((b, 2, 6), bool), z, z, ones, j.zeros((b, 2), bool))


def enabled(trackers, tables):
    """Static: the law-3 fold exists (its strike tables are compiled and the carry holds it)."""
    return (tables is not None and getattr(tables, 'law_strike', None) is not None
            and getattr(trackers, 'law', None) is not None)


def _log_q():
    from pokezero import set_posterior_law as LAW
    return j.asarray((0,) + tuple(LAW.LOG_Q[1:]), j.int32)


def _has(words):
    return j.any(words != 0, axis=-1)


def _bits64(words):
    lanes = j.arange(64)
    return ((words[..., lanes // 32] >> (lanes % 32).astype(j.uint32)) & j.uint32(1)) != 0


def hard_of(trackers):
    """Today's public hard facts, as readout hands them to the encoder (the visible basis when the carry has one)."""
    visible = trackers.visible_belief
    return trackers.belief_mask if visible is None else visible.visible_hard


def _mon(trackers, name, shape):
    facts = trackers.mon_features
    if facts is None or name not in facts:
        return j.zeros(shape, j.int32)
    return facts[name]


def settled(fold, trackers, tables):
    """The fold after the eager ladder over every slot (pure): H3b capture, the growth and contradiction restarts,
    the never-generated conflict and the new previous support."""
    species = trackers.species
    b = species.shape[0]
    safe = j.clip(species, 0, tables.species_initial_mask.shape[0] - 1)
    pool = tables.species_initial_mask[safe]
    known = _has(pool) & (species > 0)
    sid = tables.source_species[safe]
    valid = tables.law_valid[j.clip(sid, 0, tables.law_valid.shape[0] - 1)]
    # H3b: the original item, sticky once known: the ledger's original (Knock Off / Trick), else the shown item while
    # the holder is unmutated.
    shape = species.shape
    ledger = _mon(trackers, 'item_original', shape)
    mutated = _mon(trackers, 'item_mutated', shape) != 0
    shown = j.zeros(shape, j.int32) if trackers.shown_item is None else trackers.shown_item
    candidate = j.where(ledger > 0, ledger, j.where(~mutated & (shown > 0), shown, 0))
    original = j.where(fold.original > 0, fold.original, j.where(known, candidate, 0))
    items = tables.item_mask
    item_bits = items[safe, j.clip(original, 0, items.shape[1] - 1)]
    newly = (fold.original == 0) & (original > 0)
    law_hard = j.where(newly[..., None], fold.hard & item_bits, fold.hard)
    hard = hard_of(trackers) & pool & law_hard
    hv = hard & valid
    grew = known & _has(hv & ~fold.previous)
    ones = j.full_like(fold.evid, ALL)
    evid = j.where(grew[..., None], ones, fold.evid)
    loglik = j.where(grew[..., None], 0, fold.loglik)
    contradiction = known & _has(hv) & ~_has(hv & evid)
    evid = j.where(contradiction[..., None], ones, evid)
    loglik = j.where(contradiction[..., None], 0, loglik)
    never = known & ~_has(hv) & _has(hard)
    conflict = fold.conflict | contradiction | never
    previous = j.where(known[..., None], hv, fold.previous)
    del b
    return fold._replace(hard=law_hard, evid=evid, loglik=loglik, conflict=conflict, original=original, previous=previous)


def settle(trackers, tables):
    return trackers._replace(law=settled(trackers.law, trackers, tables))


def support(fold, trackers, tables, side, slot, hard_mask=None):
    """[B,2] uint32 event-time support of (side, slot) on the settled fold and [B] bool `normal` (first rung).
    hard_mask: [B,2,6,2] today's hard facts to read instead of the carry's (Pursuit: after its tagged declaration)."""
    r = j.arange(trackers.species.shape[0])
    species = _li.take(trackers.species, r, side, slot)
    safe = j.clip(species, 0, tables.species_initial_mask.shape[0] - 1)
    pool = tables.species_initial_mask[safe]
    sid = tables.source_species[safe]
    valid = tables.law_valid[j.clip(sid, 0, tables.law_valid.shape[0] - 1)]
    hard = _li.take(hard_of(trackers) if hard_mask is None else hard_mask, r, side, slot) & pool & _li.take(fold.hard, r, side, slot)
    s = hard & valid & _li.take(fold.evid, r, side, slot)
    return s, _has(s) & (species > 0)


def apply(trackers, side, slot, verdict, support_words, use, direction=0):
    """One law verdict on (side, slot): an admitted strike adds LOG_Q[count] on every support variant that fits and
    clears the evidence bit of every support variant that fits none; a conflict verdict sets the bit. With the
    measurement truth table (Fold.truth) the strike is also counted by direction (0 D7, 1 D8)."""
    from .device_set_posterior import pack, unpack
    fold = trackers.law
    r = j.arange(trackers.species.shape[0])
    use = j.asarray(use, bool)
    admitted = use & verdict.admitted
    counts = verdict.counts
    add = j.where(admitted[:, None] & (counts > 0), _log_q()[j.clip(counts, 0, 16)], 0)
    clear = pack(admitted[:, None] & unpack(support_words) & (counts == 0))
    loglik = _li.update(fold.loglik, r, (side, slot), lambda v, a:v + a, add)
    evid = _li.update(fold.evid, r, (side, slot), lambda v, c:v & ~c, clear)
    conflict = _li.update(fold.conflict, r, (side, slot), lambda v, c:v | c, use & verdict.conflict)
    fold = fold._replace(loglik=loglik, evid=evid, conflict=conflict)
    if fold.truth is not None and fold.stats is not None:
        owners = _li.take(trackers.physical_to_public, r, side)            # [B,6] public slot of each party member
        member = j.argmax(owners == slot[:, None], axis=-1)
        truth = _li.take(fold.truth, r, side, member)
        known = (truth >= 0) & j.any(owners == slot[:, None], axis=-1)
        lane = j.clip(truth, 0, 63)
        inside = known & j.take_along_axis(unpack(support_words), lane[:, None], axis=-1)[:, 0]
        zero = j.take_along_axis(counts, lane[:, None], axis=-1)[:, 0] == 0
        add = j.zeros(counts.shape[:1] + (6,), j.int32)
        add = add.at[:, direction].set(admitted.astype(j.int32))
        add = add.at[:, 2 + direction].set((admitted & inside & zero).astype(j.int32))
        add = add.at[:, 4 + direction].set((admitted & known & ~inside).astype(j.int32))
        fold = fold._replace(stats=_li.update(fold.stats, r, (side, member), lambda v, a:v + a, add))
    return trackers._replace(law=fold)


class Strike(NamedTuple):
    """Both directions' verdicts at one damage reveal (diagnostics; the fold is already updated)."""
    incoming: object   # device_set_posterior.LawVerdict for D7 (the attacker's set, judged by the defender's owner)
    outgoing: object   # for D8 (the defender's set, judged by the attacker's owner)


def strike(trackers, tables, state, side, move, caller_move, critical, hits_sub, endured, dealt, hp_before, hp_after,
           num, den, use, *, sub_before, sub_after, shown_before, pursuit=False, hit_by=None, hard_mask=None, locked=None):
    """One damage reveal of the engine step under law 3: side's active hit the other side's active with `move`.

    D7 (their hit on our active, exact HP): the attacker's law state, observed by the defender's owner; a Sleep Talk
    callee is admitted (the kernel's sleep_talk input) and a hit absorbed by our own fresh Substitute that survives is
    the interval fit (sub_hp), as set_posterior parses them; every other caller refusal is device_set_posterior.in_tree's.
    D8 (our hit on their active from a shown 100%): the defender's law state, observed by the attacker's owner, from the
    shown percent after the hit (device_set_posterior_out.strike_out). The verdict is law_reduce over the settled
    event-time support. Operands are the ones the step already computed; no draw. Returns (trackers, Strike)."""
    from . import device_set_posterior as dsp
    from . import device_set_posterior_out as out
    from . import absorption as absorb
    from . import lane_index as li
    from .engine_device_trackers import _percent
    law = tables.law_strike
    trackers = settle(trackers, tables)
    b = state.hp.shape[0];r = j.arange(b)
    side = j.broadcast_to(j.asarray(side, j.int32), (b,));foe = 1 - side
    use = j.broadcast_to(j.asarray(use, bool), (b,))
    own, target = li.take(state.active, r, side), li.take(state.active, r, foe)
    get = lambda value, seat, physical:li.take(value, r, seat, j.clip(physical, 0, 5))
    slot = j.clip(get(trackers.physical_to_public, side, own), 0, 5)
    target_slot = j.clip(get(trackers.physical_to_public, foe, target), 0, 5)
    mutated = trackers.mon_features.get('item_mutated') if trackers.mon_features is not None else None
    changed = j.zeros(b, bool) if mutated is None else (li.take(mutated, r, side, slot) != 0) | (li.take(mutated, r, foe, target_slot) != 0)
    history = trackers.type_changed
    retyped = j.ones(b, bool) if history is None else j.any(history, axis=-1)
    traced = (get(state.ability, side, own) != get(state.base_ability, side, own)) | (
        get(state.ability, foe, target) != get(state.base_ability, foe, target))
    transformed = j.any(state.transformed, axis=-1)
    # A locked continuation (Solar Beam's release: |move|...|[from] lockedmove) is a call to set_posterior, refused as
    # 'called' in both directions like any other [from] move; only a Sleep Talk callee is admitted (D7).
    called = (move != caller_move) | (j.zeros(b, bool) if locked is None else j.broadcast_to(j.asarray(locked, bool), (b,)))
    sleep_talk = called & (caller_move == law.sleep_talk) & (law.sleep_talk > 0)
    fresh = li.take(trackers.law.fresh_sub, r, foe) & hits_sub & (sub_after > 0) & (sub_before > 0)
    # Gen 3 W04 (ruling T1): Reflect or Light Screen on the defender's side (foe: the side hit, in both directions)
    # refuses D7 and D8 alike, any category, crit or not, read from the actual state (device_set_posterior.defender_screened).
    screened = dsp.defender_screened(state, r, foe)
    # Gen 3 batch W07: a defender (foe: the side hit, both directions) holding a semi-invulnerable charge on the actual
    # state refuses D7 and D8 alike (the host's 'defender-semi-invulnerable'; device_set_posterior.defender_semi_invulnerable).
    semi = dsp.defender_semi_invulnerable(law.posterior, state, r, foe)
    common = (j.where(endured, dsp.bit('endure-or-focusband'), 0) | j.where(transformed, dsp.bit('transform'), 0)
              | j.where(retyped, dsp.bit('type-change'), 0) | j.where(changed, dsp.bit('item-changed'), 0)
              | j.where(traced, dsp.bit('ability-overridden'), 0) | j.where(semi, dsp.bit('defender-semi-invulnerable'), 0)
              | j.where(screened, dsp.bit('unvalidated:screen'), 0)
              | j.where(~hits_sub & (dealt <= 0), dsp.bit('no-hp-drop'), 0))
    # Gen 3 batch W14 (M09c; existing codes): the attacker's Charge and either active's Mud Sport / Water Sport refuse
    # D7 and D8 alike, any move type, read from the actual volatile masks (device_set_posterior.power_marker_refusals).
    common = common | dsp.power_marker_refusals(state, r, side, foe)
    if hit_by is not None:
        revenge = law.posterior.revenge[j.clip(move, 0, law.posterior.revenge.shape[0] - 1)] & hit_by
        common = common | j.where(revenge, dsp.bit('conditional-power'), 0)
    # D7: the attacker (side, slot), judged by the defender's owner.
    pre_in = (common | j.where(called & ~sleep_talk, dsp.bit('called'), 0)
              | j.where(hits_sub & ~fresh, dsp.bit('hit-substitute'), 0))
    species = li.take(trackers.species, r, side, slot)
    source_species = tables.source_species[j.clip(species, 0, tables.source_species.shape[0] - 1)]
    x = dsp.StrikeInputs(species=source_species, move=move, crit=critical, weather=state.weather,
        pursuit=j.broadcast_to(j.asarray(pursuit, bool), (b,)), attacker_status=get(state.status, side, own),
        attacker_boosts=get(state.boosts, side, own), attacker_percent=li.take(trackers.hp_percent, r, side, slot),
        attacker_flash_fire=(get(state.volatile, side, own) & j.uint32(absorb.FLASH_FIRE)) != 0,
        defender_stats=get(state.stats, foe, target), defender_boosts=get(state.boosts, foe, target),
        defender_types=get(state.types, foe, target), defender_ability=get(state.ability, foe, target),
        defender_item=get(state.item, foe, target), defender_species=get(state.species, foe, target),
        defender_status=get(state.status, foe, target), hp_before=hp_before, observed=dealt, ko=hp_after == 0,
        effectiveness=j.where(num > den, 1, j.where(num < den, -1, 0)), precondition=pre_in.astype(j.int32),
        sleep_talk=sleep_talk, sub_hp=j.where(fresh, sub_before, 0))
    defender_species = get(state.species, foe, target)
    known_defender = (defender_species > 0) & (j.sum(li.take(state.species, r, foe) == defender_species[:, None], axis=1) == 1)
    support_in, normal_in = support(trackers.law, trackers, tables, side, slot, hard_mask)
    result_in = dsp.strike(law.posterior, x)
    verdict_in = dsp.law_reduce(result_in, support_in, x.precondition, normal=normal_in)
    unknown = ~known_defender & ((verdict_in.reason == 0) | (verdict_in.reason > dsp.CODE['unknown-defender']))
    verdict_in = _refuse(verdict_in, unknown, dsp.CODE['unknown-defender'])
    verdict_in = _guard(verdict_in, law, source_species, support_in, result_in.boosted)
    trackers = apply(trackers, side, slot, verdict_in, support_in, use & (source_species > 0))
    # Any hit on the defender's Substitute spends its fresh capacity.
    trackers = substitute(trackers, foe, j.zeros(b, bool), use & hits_sub)
    # D8: the defender (foe, target_slot) from a shown 100%, judged by the attacker's owner.
    pre_out = (common | j.where(called, dsp.bit('called'), 0) | j.where(hits_sub, dsp.bit('hit-substitute'), 0))
    target_species = li.take(trackers.species, r, foe, target_slot)
    target_source = tables.source_species[j.clip(target_species, 0, tables.source_species.shape[0] - 1)]
    maximum = get(state.stats, foe, target)[:, 0]
    after_percent = _percent(hp_after, maximum)
    hp_type, hp_power = get(state.hidden_power_type, side, own), get(state.hidden_power_power, side, own)
    attacker = get(state.species, side, own)
    types = tables.species_types[j.clip(attacker, 0, tables.species_types.shape[0] - 1)]
    y = out.StrikeOutInputs(species=target_source, move=move, crit=critical, weather=state.weather,
        pursuit=j.broadcast_to(j.asarray(pursuit, bool), (b,)), attacker_level=get(state.level, side, own),
        attacker_stats=get(state.stats, side, own), attacker_hp=get(state.hp, side, own),
        attacker_boosts=get(state.boosts, side, own), attacker_ability=get(state.ability, side, own),
        attacker_item=get(state.item, side, own), attacker_species=attacker, attacker_types=types,
        attacker_status=get(state.status, side, own),
        attacker_flash_fire=(get(state.volatile, side, own) & j.uint32(absorb.FLASH_FIRE)) != 0,
        attacker_hp_type=hp_type, attacker_hp_power=hp_power, defender_boosts=get(state.boosts, foe, target),
        defender_status=get(state.status, foe, target), after_percent=after_percent,
        effectiveness=j.where(num > den, 1, j.where(num < den, -1, 0)), precondition=pre_out.astype(j.int32))
    known_attacker = (attacker > 0) & (j.sum(li.take(state.species, r, side) == attacker[:, None], axis=1) == 1)
    support_out, normal_out = support(trackers.law, trackers, tables, foe, target_slot)
    verdict_out = dsp.law_reduce(out.strike_out(law.posterior, law.out, y), support_out, y.precondition, normal=normal_out)
    unknown = ~known_attacker & ((verdict_out.reason == 0) | (verdict_out.reason > dsp.CODE['unknown-defender']))
    verdict_out = _refuse(verdict_out, unknown, dsp.CODE['unknown-defender'])
    # D8 is never guarded: the subject defends, so its items never act on our move.
    eligible = use & (target_source > 0) & (shown_before == 100) & ~hits_sub
    trackers = apply(trackers, foe, target_slot, verdict_out, support_out, eligible, direction=1)
    return trackers, Strike(verdict_in, verdict_out)


def _guard(verdict, law, source_species, support, boosted):
    """R6's engine-gap guard on an incoming strike (set_posterior_reference.Reference._guarded): a multi-variant strike
    the core judged cleanly is refused ('engine-unmodeled', no edit, no conflict) when a support variant holds a gap item
    that boosts its version of the move type, or carries a gap ability."""
    if law.gap is None:
        return verdict
    from .device_set_posterior import CODE, unpack
    bits = unpack(support)
    at = j.clip(source_species, 0, law.gap.shape[0] - 1)
    active = (law.gap[at] & boosted) | law.gap_ability[at]
    hit = (verdict.reason == 0) & (j.sum(bits, axis=-1) > 1) & j.any(bits & active, axis=-1)
    return _refuse(verdict, hit, CODE['engine-unmodeled:typeboost'])


def _refuse(verdict, mask, code):
    """A verdict replaced by a refusal where `mask` (no edit, no conflict)."""
    return verdict._replace(reason=j.where(mask, code, verdict.reason), counts=j.where(mask[:, None], 0, verdict.counts),
                            admitted=verdict.admitted & ~mask, conflict=verdict.conflict & ~mask)


def note_move(trackers, tables, side, slot, move, freely, use, choice_band):
    """H5: a freely selected move of (side, slot)'s current stay. The first one is recorded; a different one rules the
    Choice Band variants out unless the item is shown or mutated (belief._note_choice_lock_selection)."""
    fold = trackers.law
    r = j.arange(trackers.species.shape[0])
    use = j.asarray(use, bool) & j.asarray(freely, bool) & (move > 0)
    first = _li.take(fold.stay_move, r, side, slot)
    shape = trackers.species.shape
    shown = (_li.take(trackers.shown_item, r, side, slot) > 0) if trackers.shown_item is not None else j.zeros(shape[0], bool)
    mutated = _li.take(_mon(trackers, 'item_mutated', shape), r, side, slot) != 0
    broke = use & (first > 0) & (first != move) & ~shown & ~mutated
    species = _li.take(trackers.species, r, side, slot)
    items = tables.item_mask
    band = items[j.clip(species, 0, items.shape[0] - 1), j.clip(choice_band, 0, items.shape[1] - 1)]
    band = j.where(choice_band > 0, band, j.uint32(0))
    stay = _li.update(fold.stay_move, r, (side, slot), lambda v, m:j.where(v == 0, m, v), j.where(use, move, 0))
    hard = _li.update(fold.hard, r, (side, slot), lambda v, x:v & ~x, j.where(broke[:, None], band, j.uint32(0)))
    return trackers._replace(law=fold._replace(stay_move=stay, hard=hard))


def arrival(trackers, side, slot, use):
    """A new stay of (side, slot): H5's first move and the side's fresh-Substitute mark reset."""
    fold = trackers.law
    r = j.arange(trackers.species.shape[0])
    use = j.asarray(use, bool)
    stay = _li.update(fold.stay_move, r, (side, slot), lambda v, u:j.where(u, 0, v), use)
    fresh = _li.update(fold.fresh_sub, r, (side,), lambda v, u:v & ~u, use)
    return trackers._replace(law=fold._replace(stay_move=stay, fresh_sub=fresh))


def substitute(trackers, side, started, hit):
    """side's active made its own Substitute (fresh) or its Substitute took a hit (no longer fresh)."""
    fold = trackers.law
    r = j.arange(trackers.species.shape[0])
    fresh = _li.update(fold.fresh_sub, r, (side,), lambda v, s, h:(v | s) & ~h, j.asarray(started, bool), j.asarray(hit, bool))
    return trackers._replace(law=fold._replace(fresh_sub=fresh))


def readout(trackers, observer_sides):
    """The observer's view of the opponent six (the foe side's slots): PublicView's law_* fields. The carry is settled
    at the end of every public step (settle), so this is a pure read."""
    fold = trackers.law
    r = j.arange(trackers.species.shape[0])
    foe = 1 - j.clip(observer_sides, 0, 1)
    take = lambda x:_li.take(x, r, foe)
    return dict(law_hard=take(fold.hard), law_evid=take(fold.evid), law_loglik=take(fold.loglik),
                law_conflict=take(fold.conflict))
