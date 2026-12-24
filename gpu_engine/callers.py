"""Gen 3 move callers: Metronome, Assist, Mirror Move and Nature Power.

Module only (Gen 3 batch M12-mod): the table builder, the `caller_pick` and `metronome` chance-stream samplers, the
pure pick functions, a statically unrolled caller-chain resolver, and the Mirror Move record (`attackedBy`) leaf
updates. Nothing here is called by the step yet; the wire batch (W25) appends the leaves and streams and connects the
functions to gpu_engine/transition.py. Design: docs/gen3/g10_callers_copy.md; leaves: docs/gen3/g07_volatile_bits.md
1.2 (last_attacked_move / last_attacker), plus prev_attacked_move / prev_attacker from the M12 amendment (`AttackRecord`;
NEED REGISTRATION in g07, see g10_callers_copy.md section 2); streams: docs/gen3/g01_multi_hit.md 3.3.

Simulator (Showdown 24c80eef, Gen 3 view = data/mods/gen3 over the inherited mods and data/):
- Metronome: data/moves.ts:11794-11820 (accuracy true :11796, pp 10 :11800, target self :11817); flags
  data/mods/gen4/moves.ts:861 {noassist, failcopycat, nosleeptalk, failmimic} (no `metronome` flag: it cannot call
  itself); onHit data/mods/gen4/moves.ts:862-877: every dex move with (!isNonstandard || 'Unobtainable') and
  flags.metronome; the "user does not know it" filter is only for gens 2 and 4 (:866), so Gen 3 can call a move the
  user knows; gravity and heal block do not exist in Gen 3; sort by num, then sample (:872-873); none -> false.
  ORDER: the candidates are sorted by `num` ascending (:872; Array.prototype.sort is stable, so ties would keep the
  moves.all() data-key order, sim/dex-moves.ts:670-678), and sample(items) = items[random(items.length)]
  (sim/battle.ts:366-367, sim/prng.ts:132-137). The engine's draw d picks the candidate of num-rank d % N: the same
  candidate law (uniform over the same ordered list), and a proof maps the simulator's sampled INDEX to a draw. It is
  not a replay of a raw Showdown PRNG word: random(n) is floor(word * n / 2**32) (sim/prng.ts:91-103), not word % n.
  The table refuses two candidates with the same num instead of guessing that tie order.
- Hidden Power under Metronome: base 'hiddenpower' (data/moves.ts:8634-8650, num 237 :8635, flags.metronome :8643; no
  gen3-gen8 mod changes its flags; data/mods/gen7/moves.ts:376-379 clears isNonstandard) is ONE candidate. The typed
  'hiddenpower<type>' entries (data/moves.ts:8651 on) have flags {protect, mirror} (e.g. :8661, :8736) and
  placeholderFor 'Hidden Power', so the Move constructor gives every one of them the id 'hiddenpower'
  (sim/dex-moves.ts:479): none is a candidate of its own. useMove('hiddenpower', user) then takes the USER's hpType
  (data/mods/gen3/moves.ts:351-354) and hpPower (data/mods/gen5/moves.ts:382-389). hpType is the set's explicit
  hpType when the set gives one, else the type computed from the IVs; hpPower always comes from the IVs
  (sim/pokemon.ts:430-432: `this.hpType = set.hpType || hpData.type`). So the engine's hidden_power_type must
  honour an explicit set hpType (or ingestion must reject a set whose hpType conflicts with its IVs). The engine
  holds a Pokemon's Hidden Power as its typed id and resolves the type/power of every hiddenpower* id from the
  actor's hidden_power_type / hidden_power_power (variable_moves.py:25,40-43), so the module resolves a picked Hidden Power to the calling user's own typed id (`own_hidden_power`).
  Because of the same id collapse, a vocabulary row named 'hiddenpower' can carry a placeholder's data (a loader
  keyed by m.id keeps whichever of the 17 entries comes last): the module therefore takes the Hidden Power candidate
  from HIDDEN_POWER_METRONOME / HIDDEN_POWER_NUM and the presence of any hiddenpower* id, never from that row's flags.
- In a battle every Hidden Power move slot has the id 'hiddenpower' (sim/pokemon.ts:376-381 with dex-moves.ts:479),
  so Assist's candidates (data/mods/gen4/moves.ts:52-61) and Mirror Move's record (gotAttacked stores move.id,
  sim/pokemon.ts:940-944) both see 'hiddenpower', and useMove resolves it with the CALLER's hpType. The module maps a
  picked hiddenpower* id to the caller's own typed id in Assist and Mirror Move too.
- Assist: data/moves.ts:608-642 (accuracy true :610, pp 20 :615, target self :639); flags data/mods/gen3/moves.ts:25
  {metronome, noassist, nosleeptalk}; onHit data/mods/gen4/moves.ts:47-70: every move slot of every OTHER member of
  the user's side (fainted members included, duplicates included) whose move lacks flags.noassist; sample; none ->
  false. The walk is over `side.pokemon`, the CURRENT party order: a switch-in swaps the incoming and outgoing
  members' positions in that array (sim/battle-actions.ts:145-153), so after any switch it differs from the
  engine's physical roster order. `assist_pick` therefore takes the party in that order (`party_order_moves`, with the
  permutation supplied by the caller; M11d owns the shared party-order permutation).
- Mirror Move: data/mods/gen3/moves.ts:428-446: flags {metronome, failencore, nosleeptalk, noassist} (:430), the base
  onTryHit removed (:431), target self (:445), accuracy true (data/moves.ts:12039). onHit (:432-444): lastAttackedBy =
  pokemon.getLastAttackedBy(); fail if there is none, its source has no lastMove, or no move id (:437-439); fail if the
  move is on the Gen 3 noMirror list (:433-435) or the source no longer hasMove it (:440); else useMove(move, user).
  The Gen 3 view never reads flags.mirror.
- Nature Power: data/mods/gen3/moves.ts:447-453: accuracy 95 (:449), onHit useMove('swift', target) (:450-452);
  flags data/mods/gen4/moves.ts:982 {metronome} (no noassist, no nosleeptalk); target self and onTryHit removed by
  data/mods/gen5/moves.ts:597-604 (inherited through the gen4 entry). Status, Normal (data/moves.ts:12612,12634).
  For a target-self move `target` is the user, so the user uses Swift (data/moves.ts:18638-18650: accuracy true,
  60 BP Normal, allAdjacentFoes).
- getLastAttackedBy is the last attackedBy entry (sim/pokemon.ts:951-954); gotAttacked pushes {source, move: move.id}
  (sim/pokemon.ts:938-949); Gen 3 tryMoveHit calls it only when the hit got through Invulnerability, accuracy, TryHit
  and immunity, and only for a target other than the user (data/mods/gen3/scripts.ts:486); field and side moves return
  before it (:306-320). A Future Sight / Doom Desire impact (data/mods/gen4/moves.ts:569-585,
  data/mods/gen3/moves.ts:231-243) lands from the slot condition's onEnd at residual (data/conditions.ts:395-419),
  through the base trySpreadMoveHit (sim/battle-actions.ts:616-643), whose hit loop records gotAttacked with the
  SETTER as source (:1053-1056), whether or not the setter is still active. clearVolatile empties attackedBy and nulls
  lastMove (sim/pokemon.ts:1564,1572), at switch-out (sim/battle-actions.ts:134) and at a faint (sim/battle.ts:2629).
  At each turn start, entries whose source is not active are removed (sim/battle.ts:1737-1744), so an OLDER entry can
  outlive a newer one: the record leaves keep two entries (see `record_attack` / `turn_start_trim`). hasMove folds
  every hiddenpower* id onto 'hiddenpower' (sim/pokemon.ts:1637-1646).
- A called move: Gen 3 useMoveInner (data/mods/gen3/scripts.ts:138-286). It takes the caller's priority (:147-149),
  sets sourceEffect (:155-158), pays no PP; Pressure's extra PP goes to the IMMEDIATE caller's own slot
  (callerMoveForPressure, :198-210; deductPP finds the slot by id and does nothing when the user lacks it,
  sim/pokemon.ts:909-914). A target-self move's Pressure targets are the user itself (sim/pokemon.ts:868-876), so a
  caller never draws Pressure for itself. BeforeMove runs only for the selected move (runMove), not for called moves.

Caller chains (from the flags above; checked again at every table build by `max_call_depth`):
- Metronome can call Assist, Mirror Move and Nature Power (each has flags.metronome in the Gen 3 view);
- Assist can call Nature Power (no noassist in the Gen 3 view), not Metronome, Assist or Mirror Move (noassist);
- Mirror Move can call none of them (all four are on noMirror);
- Nature Power always calls Swift;
- the existing Sleep Talk (gpu_engine/sleep_talk.py) can call Nature Power (no nosleeptalk, no charge flag; Gen 3
  filter data/mods/gen3/moves.ts:565) and none of the other three.
So the longest chain is Metronome -> Assist -> Nature Power -> Swift: three caller levels, not one
(g10_callers_copy.md section 3 item 1 now says so). Each caller appears at most once in a chain (the graph
is acyclic), so each stream (`metronome`, `caller_pick`) and Nature Power's accuracy roll is consumed at most once per
action, and the only accuracy roll in any chain is Nature Power's (the other three callers and Swift are accuracy true).

Nature Power's own accuracy: Gen 3 tryMoveHit has no self-target exemption (data/mods/gen3/scripts.ts:342-388), so the
user rolls 95 against ITSELF: its own accuracy stage, its own evasion stage, its own Sand Veil in sand (the target's
onModifyAccuracy), its own Compound Eyes, and its own Hustle (the Gen 3 Hustle checks the move TYPE, and Normal is a
physical type: data/mods/gen3/abilities.ts:89-96). A miss prints -miss and ends the chain.

Not represented here (the called move's own mechanics belong to the batches that own them): two-turn and locked
callees (charge_move / locked_move for a move the user may not know, g10 section 3 item 2); Focus Punch, Counter and
Mirror Coat as callees, whose own onTry gates decide them: a called Focus Punch fails only when the user already
carries a lost-focus flag (data/mods/gen4/moves.ts:528-533, as gpu_engine/focus_punch.py `failed` reads FOCUS_LOST),
not merely because no Focus Punch preparation was queued; Counter and Mirror Coat fail unless the user has their
prepared volatile with a qualifying slot (data/moves.ts:3006-3009, :12009-12012). Focus Punch is ordinarily
unreachable from these caller pools. Also not here: Snatch and Magic Coat on a called move (M15); Bright Powder and
Lax Incense on Nature Power's roll (I4: the roll is against the user itself, so it reads the USER's own item, not the
foe's); and Foresight's positive-evasion clamp on that roll (M09a).
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from . import mechanics as m


METRONOME = "metronome"         # data/moves.ts:11794; Gen 3 onHit data/mods/gen4/moves.ts:859-878
ASSIST = "assist"               # data/moves.ts:608; Gen 3 flags data/mods/gen3/moves.ts:23-26, onHit gen4 :45-71
MIRROR_MOVE = "mirrormove"      # data/mods/gen3/moves.ts:428-446
NATURE_POWER = "naturepower"    # data/mods/gen3/moves.ts:447-453
SWIFT = "swift"                 # data/moves.ts:18638 (Nature Power's Gen 3 callee, data/mods/gen3/moves.ts:451)
HIDDEN_POWER = "hiddenpower"    # sim/pokemon.ts:1639 hasMove folds every hiddenpower* id onto this id
HIDDEN_POWER_NUM = 237          # data/moves.ts:8635 (each typed placeholder has the same num, e.g. :8652)
HIDDEN_POWER_METRONOME = True   # base Hidden Power has flags.metronome (data/moves.ts:8643); the typed ones do not

# M12.R1, Showdown 24c80eef: Gen 3 Metronome pool sorted by num (gen4/moves.ts:862-873).
GEN3_METRONOME_ORDER = tuple("""
pound karatechop doubleslap cometpunch megapunch payday firepunch icepunch thunderpunch scratch visegrip
guillotine razorwind swordsdance cut gust wingattack whirlwind fly bind slam vinewhip stomp doublekick megakick
jumpkick rollingkick sandattack headbutt hornattack furyattack horndrill tackle bodyslam wrap takedown thrash
doubleedge tailwhip poisonsting twineedle pinmissile leer bite growl roar sing supersonic sonicboom disable acid
ember flamethrower mist watergun hydropump surf icebeam blizzard psybeam bubblebeam aurorabeam hyperbeam peck
drillpeck submission lowkick seismictoss strength absorb megadrain leechseed growth razorleaf solarbeam
poisonpowder stunspore sleeppowder petaldance stringshot dragonrage firespin thundershock thunderbolt
thunderwave thunder rockthrow earthquake fissure dig toxic confusion psychic hypnosis meditate agility
quickattack rage teleport nightshade screech doubleteam recover harden minimize smokescreen confuseray withdraw
defensecurl barrier lightscreen haze reflect focusenergy bide mirrormove selfdestruct eggbomb lick smog sludge
boneclub fireblast waterfall clamp swift skullbash spikecannon constrict amnesia kinesis softboiled highjumpkick
glare dreameater poisongas barrage leechlife lovelykiss skyattack transform bubble dizzypunch spore flash
psywave splash acidarmor crabhammer explosion furyswipes bonemerang rest rockslide hyperfang sharpen conversion
triattack superfang slash substitute triplekick spiderweb mindreader nightmare flamewheel snore curse flail
conversion2 aeroblast cottonspore reversal spite powdersnow machpunch scaryface feintattack sweetkiss bellydrum
sludgebomb mudslap octazooka spikes zapcannon foresight perishsong icywind bonerush lockon outrage sandstorm
gigadrain charm rollout falseswipe swagger milkdrink spark furycutter steelwing meanlook attract healbell return
present frustration safeguard painsplit sacredfire magnitude dynamicpunch megahorn dragonbreath batonpass encore
pursuit rapidspin sweetscent irontail metalclaw vitalthrow morningsun synthesis moonlight hiddenpower crosschop
twister raindance sunnyday crunch psychup extremespeed ancientpower shadowball futuresight rocksmash whirlpool
beatup fakeout uproar stockpile spitup swallow heatwave hail torment flatter willowisp memento facade
smellingsalts naturepower charge taunt roleplay wish assist ingrain superpower magiccoat recycle revenge
brickbreak yawn knockoff endeavor eruption skillswap imprison refresh grudge secretpower dive armthrust
camouflage tailglow lusterpurge mistball featherdance teeterdance blazekick mudsport iceball needlearm slackoff
hypervoice poisonfang crushclaw blastburn hydrocannon meteormash astonish weatherball aromatherapy faketears
aircutter overheat odorsleuth rocktomb silverwind metalsound grasswhistle tickle cosmicpower waterspout
signalbeam shadowpunch extrasensory skyuppercut sandtomb sheercold muddywater bulletseed aerialace iciclespear
irondefense block howl dragonclaw frenzyplant bulkup bounce mudshot poisontail volttackle magicalleaf watersport
calmmind leafblade dragondance rockblast shockwave waterpulse doomdesire psychoboost
""".split())

# Caller kinds in CallerTable.kind (0: not a caller handled here).
KIND_NONE, KIND_METRONOME, KIND_ASSIST, KIND_MIRROR_MOVE, KIND_NATURE_POWER = 0, 1, 2, 3, 4
CALLER_KINDS = {METRONOME: KIND_METRONOME, ASSIST: KIND_ASSIST, MIRROR_MOVE: KIND_MIRROR_MOVE,
                NATURE_POWER: KIND_NATURE_POWER}

NATURE_POWER_ACCURACY = 95      # data/mods/gen3/moves.ts:449
NATURE_POWER_CALLEE = SWIFT     # data/mods/gen3/moves.ts:451

# data/mods/gen3/moves.ts:433-435, in source order (19 ids).
NO_MIRROR = ('assist', 'curse', 'doomdesire', 'focuspunch', 'futuresight', 'magiccoat', 'metronome', 'mimic',
             'mirrormove', 'naturepower', 'psychup', 'roleplay', 'sketch', 'sleeptalk', 'spikes', 'spitup', 'taunt',
             'teeterdance', 'transform')

PARTY_SIZE = 6
MOVE_SLOTS = 4
# Assist samples every slot of the five other members: at most 5 x 4 = 20 candidates (data/mods/gen4/moves.ts:49-62).
ASSIST_MAX_CANDIDATES = (PARTY_SIZE - 1) * MOVE_SLOTS

# docs/gen3/g01_multi_hit.md section 3.3: ChanceInputs.caller_pick, [B,2], bound 232792560 = lcm(1..20), salt
# 3162277. Assist reads draw % n for its n <= 20 candidates; every n divides the bound, so the pick is exactly uniform.
CALLER_PICK_SALT = 3162277
CALLER_PICK_BOUND = 232792560
# docs/gen3/g01_multi_hit.md section 3.3: ChanceInputs.metronome, [B,2], bound = the Gen 3 Metronome candidate count
# (`metronome_bound(table)`, static per table), salt 3316624.
METRONOME_SALT = 3316624

# Longest caller chain the resolver unrolls (Metronome -> Assist -> Nature Power -> Swift). `from_metadata` refuses a
# vocabulary whose flags would allow a longer chain or a cycle.
MAX_CALL_DEPTH = 3


class CallerTable(NamedTuple):
    kind: jax.Array                 # [M] int32 caller kind (KIND_*), 0 for every other move
    metronome_moves: jax.Array      # [max(N,1)] int32 Metronome candidates in the simulator's order, num ascending
                                    # (Hidden Power: its canonical id, resolved per user at pick time; 0 when N == 0)
    metronome_count: jax.Array      # [] int32 N
    metronome_rank: jax.Array       # [M] int32 a candidate's index in metronome_moves (every hiddenpower* id: Hidden
                                    # Power's index), -1 otherwise
    assist_callable: jax.Array      # [M] bool: a real move without flags.noassist
    no_mirror: jax.Array            # [M] bool: on the Gen 3 noMirror list
    family: jax.Array               # [M] int32 hasMove identity: every hiddenpower* id -> the 'hiddenpower' id
    swift: jax.Array                # [] int32 Swift's id (0 when the vocabulary has neither Swift nor Nature Power)
    hidden_power: jax.Array         # [M] bool: a hiddenpower* id (sim/pokemon.ts:1639)
    hidden_power_by_type: jax.Array  # [max(T,1)] int32 the typed Hidden Power id of a user whose hidden_power_type is
                                     # that type index ('_none' -> Dark, data/mods/gen3/moves.ts:352; a type without a
                                     # typed id -> the canonical Hidden Power id)


class Resolution(NamedTuple):
    move: jax.Array             # [B] int32 the move that finally executes (a failing caller when ok is False)
    ok: jax.Array               # [B] bool every caller in the chain handed off (False: the chain stopped at `move`;
                                # not an outer-action success flag: the reached callers were still executed)
    depth: jax.Array            # [B] int32 caller levels that handed off (0: the input move is not a caller here)
    chain: jax.Array            # [B,MAX_CALL_DEPTH+1] int32 every executed move in order, 0 after the last
    failed_kind: jax.Array      # [B] int32 the KIND_* of the caller that failed, 0 if none failed
    metronome_used: jax.Array   # [B] bool Metronome sampled (this action consumed ChanceInputs.metronome)
    caller_pick_used: jax.Array  # [B] bool Assist sampled (this action consumed ChanceInputs.caller_pick)
    nature_power_rolled: jax.Array  # [B] bool Nature Power reached its accuracy roll (the actor's accuracy column)


def _flags(row):
    return {} if row is None else (row.get("flags") or {})


def max_call_depth(names, kinds, metronome, assist, no_mirror, swift_name=SWIFT):
    """Longest chain of caller levels the flags allow, by depth-first search over caller -> callable caller.

    `metronome`/`assist`/`no_mirror` are name sets. Mirror Move can only replay a recorded move, and no caller is ever
    recorded (all four are target self, data/mods/gen3/scripts.ts:486), but the bound is taken over every caller not
    on noMirror so it does not rely on that. Raises ValueError on a cycle.
    """
    callers = [name for name in names if name in kinds]
    def callees(name):
        kind = kinds[name]
        if kind == KIND_METRONOME:
            return [c for c in callers if c in metronome]
        if kind == KIND_ASSIST:
            return [c for c in callers if c in assist]
        if kind == KIND_MIRROR_MOVE:
            return [c for c in callers if c not in no_mirror]
        return [swift_name] if swift_name in kinds else []
    memo, stack = {}, set()
    def depth(name):
        if name not in kinds:
            return 0
        if name in stack:
            raise ValueError(f"CALLER_CYCLE: {name} can call itself through {sorted(stack)}")
        if name not in memo:
            stack.add(name)
            memo[name] = 1 + max((depth(c) for c in callees(name)), default=0)
            stack.discard(name)
        return memo[name]
    return max((depth(name) for name in callers), default=0)


def _metronome_order(names, rows, candidates, canonical, order):
    """The candidates (vocabulary indices) in the simulator's draw order: num ascending (data/mods/gen4/moves.ts:872).

    `order`, when given, is the simulator's own list of move ids in that order (any hiddenpower* id stands for Hidden
    Power); it must name exactly the candidates, once each. Otherwise every candidate row must carry `num` (Hidden
    Power falls back to HIDDEN_POWER_NUM), and no two candidates may share a num.
    """
    if order is not None:
        index = {(HIDDEN_POWER if i == canonical else names[i]): i for i in candidates}
        wanted = [HIDDEN_POWER if str(n).startswith(HIDDEN_POWER) else str(n) for n in order]
        if len(wanted) != len(set(wanted)) or set(wanted) != set(index):
            raise ValueError(f"METRONOME_ORDER: the given order names {sorted(set(wanted) ^ set(index))} "
                             f"differently from the vocabulary's candidates (or names a move twice)")
        return [index[n] for n in wanted]
    nums = []
    for i in candidates:
        num = (rows[i] or {}).get("num")
        if num is None and i == canonical:
            num = HIDDEN_POWER_NUM
        if num is None:
            raise ValueError(f"METRONOME_ORDER: no num for the candidate {names[i]}; the draw order is num order "
                             f"(data/mods/gen4/moves.ts:872): give row nums or metronome_order")
        nums.append(int(num))
    if len(set(nums)) != len(nums):
        raise ValueError("METRONOME_ORDER: two candidates share a num; give metronome_order")
    return [i for _, i in sorted(zip(nums, candidates))]


def _hidden_power_by_type(names, types, canonical, hidden_ids):
    """[max(T,1)] vocabulary id of the typed Hidden Power for each type index (see CallerTable.hidden_power_by_type)."""
    if canonical is None:
        return [0] * max(len(types or ()), 1)
    if types is None:
        if any(i != canonical for i in hidden_ids):
            raise ValueError("HIDDEN_POWER_TYPES: typed Hidden Power ids need vocabulary['types'] to resolve a user's")
        return [canonical]
    position = {name: i for i, name in enumerate(names)}
    dark = position.get(HIDDEN_POWER + "dark", canonical)
    return [dark if str(t).lower() == "_none" else position.get(HIDDEN_POWER + str(t).lower(), canonical)
            for t in types] or [canonical]


def from_metadata(metadata, *, metronome_count=None, metronome_order=None):
    """Caller table from the vocabulary and the emitted Gen 3 flags (generate_teams.cjs:75-82 emits dex.moves flags).

    `metronome_count`: when given (the wire batch pins the simulator's Gen 3 count, 336), the table refuses a
    vocabulary whose flags give a different candidate count. `metronome_order`: the simulator's num-ordered candidate
    ids; without it every candidate row must carry `num`. Both paths must reproduce the exact pinned Gen 3
    order for a full pool. The table also refuses Nature Power without Swift, and a
    flag set whose caller chains are cyclic or deeper than MAX_CALL_DEPTH.

    Hidden Power is one candidate whenever the vocabulary holds any hiddenpower* id (module docstring); typed ids
    are never candidates of their own, whatever their rows' flags say.
    """
    vocab = metadata["vocabulary"]
    names = list(vocab["moves"])
    rows = metadata["moves"]
    if len(rows) != len(names):
        raise ValueError("move metadata/vocabulary mismatch")
    flags = [_flags(row) for row in rows]
    real = [name != "_none" and row is not None for name, row in zip(names, rows)]
    hidden = [name.startswith(HIDDEN_POWER) for name in names]
    hidden_ids = [i for i, (ok, h) in enumerate(zip(real, hidden)) if ok and h]
    canonical = (names.index(HIDDEN_POWER) if HIDDEN_POWER in names and real[names.index(HIDDEN_POWER)]
                 else (hidden_ids[0] if hidden_ids else None))
    metronome = [ok and not h and bool(f.get("metronome")) for ok, h, f in zip(real, hidden, flags)]
    if canonical is not None and HIDDEN_POWER_METRONOME:
        metronome[canonical] = True
    assist = [ok and not f.get("noassist") for ok, f in zip(real, flags)]
    no_mirror = [name in NO_MIRROR for name in names]
    kinds = {name: CALLER_KINDS[name] for name in names if name in CALLER_KINDS}
    if NATURE_POWER in kinds and SWIFT not in names:
        raise ValueError("NATURE_POWER_CALLEE: the vocabulary has Nature Power but not Swift")
    depth = max_call_depth(names, kinds, {n for n, ok in zip(names, metronome) if ok},
                           {n for n, ok in zip(names, assist) if ok}, set(NO_MIRROR))
    if depth > MAX_CALL_DEPTH:
        raise ValueError(f"CALLER_DEPTH: flags allow a chain of {depth} callers, more than {MAX_CALL_DEPTH}")
    candidates = [i for i, ok in enumerate(metronome) if ok]
    if metronome_count is not None and len(candidates) != metronome_count:
        raise ValueError(f"METRONOME_COUNT: the vocabulary gives {len(candidates)} Metronome candidates, "
                         f"the simulator {metronome_count}")
    candidates = _metronome_order(names, rows, candidates, canonical, metronome_order)
    if len(candidates) == len(GEN3_METRONOME_ORDER):
        actual = tuple(HIDDEN_POWER if i == canonical else names[i] for i in candidates)
        if actual != GEN3_METRONOME_ORDER:
            rank = next(i for i, name in enumerate(actual) if name != GEN3_METRONOME_ORDER[i])
            raise ValueError(f"METRONOME_ORDER: rank {rank} expected {GEN3_METRONOME_ORDER[rank]}, got {actual[rank]}")
    rank = [-1] * len(names)
    for r, i in enumerate(candidates):
        rank[i] = r
    if canonical is not None:
        for i, h in enumerate(hidden):
            if h:
                rank[i] = rank[canonical]
    # hasMove folds every hiddenpower* id together (sim/pokemon.ts:1639), also when the base id is not in the vocabulary.
    family = [canonical if h and canonical is not None else i for i, h in enumerate(hidden)]
    by_type = _hidden_power_by_type(names, vocab.get("types"), canonical, hidden_ids)
    return CallerTable(
        jnp.asarray([kinds.get(name, KIND_NONE) for name in names], jnp.int32),
        jnp.asarray(candidates or [0], jnp.int32),
        jnp.asarray(len(candidates), jnp.int32),
        jnp.asarray(rank, jnp.int32),
        jnp.asarray(assist, bool),
        jnp.asarray(no_mirror, bool),
        jnp.asarray(family, jnp.int32),
        jnp.asarray(names.index(SWIFT) if SWIFT in names else 0, jnp.int32),
        jnp.asarray(hidden, bool),
        jnp.asarray(by_type, jnp.int32))


def metronome_bound(table):
    """Static Python int: the `metronome` stream bound, the candidate count (1 when there are none; the pick then
    fails without using the draw)."""
    return int(table.metronome_moves.shape[0])


def caller_pick_chance(keys):
    """ChanceInputs.caller_pick [B,2] int32 in [0, CALLER_PICK_BOUND) from the step's split keys.

    `keys` is split(state.keys, 2)[:, 1], as sample_chance_inputs passes to shed_skin_chance; its own fold_in, so no
    existing field and no key advance reads it (g01_multi_hit.md 3.2 rules 1-2).
    """
    return jax.vmap(lambda key: jax.random.randint(
        jax.random.fold_in(key, CALLER_PICK_SALT), (2,), 0, CALLER_PICK_BOUND))(keys)


def metronome_chance(keys, bound):
    """ChanceInputs.metronome [B,2] int32 in [0, bound); `bound` is metronome_bound(table) (static)."""
    return jax.vmap(lambda key: jax.random.randint(
        jax.random.fold_in(key, METRONOME_SALT), (2,), 0, bound))(keys)


def own_hidden_power(table, move, hp_type):
    """[B] int32: a hiddenpower* `move` replaced by the typed Hidden Power id of a user whose hidden_power_type is
    `hp_type` [B] (useMove('hiddenpower', user) takes the user's hpType, data/mods/gen3/moves.ts:351-354); any other
    move unchanged."""
    move = jnp.asarray(move, jnp.int32)
    last = table.hidden_power_by_type.shape[0] - 1
    typed = table.hidden_power_by_type[jnp.clip(jnp.asarray(hp_type, jnp.int32), 0, last)]
    return jnp.where(table.hidden_power[move], typed, move)


def metronome_pick(table, draw, hp_type):
    """[B] (move, ok): sample(candidates) = candidates[draw % N] (data/mods/gen4/moves.ts:871-875).

    The candidates are in the simulator's num order (from_metadata), so draw d picks the candidate of rank d % N, the
    same uniform law over the same ordered list as the simulator's sample (not a replay of its raw PRNG word; module
    docstring). Hidden Power resolves to the user's own typed id (`hp_type` [B]: the user's hidden_power_type).
    The candidate set ignores the user's own moves in Gen 3 (:866).
    """
    count = table.metronome_count
    index = jnp.asarray(draw, jnp.int32) % jnp.maximum(1, count)
    move = own_hidden_power(table, table.metronome_moves[index], hp_type)
    return move, jnp.broadcast_to(count > 0, index.shape)


def party_order_moves(moves, party_order):
    """[B,6,4] int32: a side's move slots re-indexed into Showdown's CURRENT party order.

    `moves` [B,6,4]: the side's slots in the engine's physical roster order (state.moves[rows, side]).
    `party_order` [B,6] int32: party_order[b, k] = the physical roster index of the member at side.pokemon[k] (a
    permutation of 0..5). Showdown swaps the incoming and outgoing members' positions at every switch-in
    (sim/battle-actions.ts:145-153), so this order is the caller's to track and supply (M11d owns the shared party-order
    permutation); the module does not derive or check it.
    """
    moves = jnp.asarray(moves, jnp.int32)
    order = jnp.asarray(party_order, jnp.int32)
    return jnp.take_along_axis(moves, order[:, :, None], axis=1)


def assist_candidates(table, ordered_party_moves, user_position):
    """[B,6,4] bool, in PARTY-ORDER coordinates: Assist's candidate slots (data/mods/gen4/moves.ts:49-62): every slot of
    every party member other than the user, fainted members included, holding a move without flags.noassist (empty
    slots, id 0, excluded).

    `ordered_party_moves` [B,6,4]: the user's side in Showdown's current party order (`party_order_moves`), NOT the
    physical roster order. `user_position` [B]: the user's index in that same party order (in singles the active member
    sits at side.pokemon[0] after any switch-in, sim/battle-actions.ts:151-152; the caller still supplies it)."""
    party_moves = jnp.asarray(ordered_party_moves, jnp.int32)
    other = jnp.arange(PARTY_SIZE)[None, :] != jnp.asarray(user_position, jnp.int32)[:, None]
    return other[:, :, None] & table.assist_callable[party_moves] & (party_moves > 0)


def assist_pick(table, ordered_party_moves, user_position, draw, hp_type):
    """[B] (move, ok): sample(moves) over the candidate list, duplicates counted (data/mods/gen4/moves.ts:64-68).

    INPUT CONTRACT. `ordered_party_moves` [B,6,4]: the user's side's move slots in Showdown's CURRENT party order
    (side.pokemon, which the simulator walks at :49), built by `party_order_moves(state.moves[rows, side], party_order)`
    with the caller-supplied permutation. The raw physical roster order (state.moves[rows, side]) is wrong after any
    switch (sim/battle-actions.ts:145-153 swaps positions). `user_position` [B]: the Assist user's index in that SAME
    party order, not its physical roster index. The candidate list is members in party order, then slots in slot order
    (:49-62), and draw r picks the (r % count)-th candidate of that list.

    `draw`: the acting side's ChanceInputs.caller_pick. The count is at most 20, which divides CALLER_PICK_BOUND. A
    teammate's Hidden Power is 'hiddenpower' to the simulator (module docstring), so a picked hiddenpower* id resolves to
    the Assist user's own typed id (`hp_type` [B]: the user's hidden_power_type).
    """
    eligible = assist_candidates(table, ordered_party_moves, user_position).reshape((-1, PARTY_SIZE * MOVE_SLOTS))
    flat = jnp.asarray(ordered_party_moves, jnp.int32).reshape((-1, PARTY_SIZE * MOVE_SLOTS))
    count = jnp.sum(eligible, axis=1, dtype=jnp.int32)
    ranks = jnp.cumsum(eligible, axis=1) - 1
    target = jnp.asarray(draw, jnp.int32) % jnp.maximum(1, count)
    slot = jnp.argmax(eligible & (ranks == target[:, None]), axis=1)
    move = jnp.take_along_axis(flat, slot[:, None], axis=1)[:, 0]
    return own_hidden_power(table, move, hp_type), count > 0


def has_move(table, moves, move):
    """[B] bool: sim/pokemon.ts:1637-1646 hasMove over `moves` [B,4], with the hiddenpower* fold."""
    moves = jnp.asarray(moves, jnp.int32)
    want = table.family[jnp.asarray(move, jnp.int32)]
    return jnp.any((table.family[moves] == want[:, None]) & (moves > 0), axis=1)


def mirror_move_pick(table, last_attacked_move, last_attacker, foe_last_move, foe_moves, hp_type):
    """[B] (move, ok) for the Gen 3 Mirror Move (data/mods/gen3/moves.ts:432-444).

    `last_attacked_move` / `last_attacker` [B]: the user's NEWEST attackedBy entry, getLastAttackedBy (AttackRecord
    .move / .source of the acting active, i.e. leaves last_attacked_move / last_attacker; attacker = an opposing party
    index, -1 none). The older entry kept in AttackRecord.prev_* is never read here: it matters only through
    `turn_start_trim`. `foe_last_move` [B,6]: Showdown's lastMove of each
    opposing member (0 = null; the engine leaf that carries it is the wire batch's decision, README "last_move
    semantics"). `foe_moves` [B,6,4]: the opposing members' current move slots. `hp_type` [B]: the Mirror Move user's
    hidden_power_type; a recorded Hidden Power is 'hiddenpower' to the simulator (gotAttacked stores move.id,
    sim/pokemon.ts:940-944), and useMove resolves it with the Mirror Move user's hpType, so the replay is the user's
    own typed id.
    """
    move = jnp.asarray(last_attacked_move, jnp.int32)
    source = jnp.asarray(last_attacker, jnp.int32)
    index = jnp.clip(source, 0, PARTY_SIZE - 1)
    source_last = jnp.take_along_axis(jnp.asarray(foe_last_move, jnp.int32), index[:, None], axis=1)[:, 0]
    source_moves = jnp.take_along_axis(jnp.asarray(foe_moves, jnp.int32), index[:, None, None], axis=1)[:, 0]
    ok = ((source >= 0) & (move > 0) & (source_last != 0) & ~table.no_mirror[move]
          & has_move(table, source_moves, move))
    return own_hidden_power(table, move, hp_type), ok


def nature_power_hit(accuracy_stage, evasion_stage, roll, *, hustle=False, compound_eyes=False, sand_veil=False):
    """[B] bool: Nature Power's 95 accuracy rolled by the user against itself (data/mods/gen3/scripts.ts:342-388).

    `accuracy_stage` / `evasion_stage`: the USER's own stages; `roll` the actor's accuracy column (draws[s][6], the
    column the step already gives the move's accuracy). `hustle`: the user has Hustle (Nature Power is Normal, a Gen 3
    physical type, data/mods/gen3/abilities.ts:91-96); `compound_eyes`: the user has Compound Eyes; `sand_veil`: the
    user has Sand Veil and the effective weather is sand. Same event table as every other move (mechanics.accuracy_hit).
    """
    return m.accuracy_hit(jnp.full(jnp.shape(roll), NATURE_POWER_ACCURACY, jnp.int32), accuracy_stage, evasion_stage,
                          roll, hustle=hustle, compound_eyes=compound_eyes, sand_veil=sand_veil)


def resolve(table, move, *, metronome_draw, caller_pick_draw, ordered_party_moves, user_position, last_attacked_move,
            last_attacker, foe_last_move, foe_moves, nature_power_hit, hp_type):
    """Resolve the caller chain of the move about to execute, unrolled MAX_CALL_DEPTH times.

    `move` [B]: the dispatched move after Sleep Talk's choice (Sleep Talk can call Nature Power).
    `ordered_party_moves` / `user_position`: Assist's inputs in Showdown's current party order (`assist_pick`'s input
    contract). `last_attacked_move` / `last_attacker`: the NEWEST attackedBy entry (`record_attack`'s first pair).
    `nature_power_hit` [B]: `nature_power_hit(...)` for the acting user. `hp_type` [B]: the acting user's
    hidden_power_type (a called Hidden Power becomes the user's own typed id). Each caller's own pick depends only on
    its inputs, which nothing in the chain changes (every caller is target self: no record, no damage), and each caller
    appears at most once per chain, so the picks are computed once and selected per level. Computing a pick is not
    consuming its draw: `metronome_used` / `caller_pick_used` mark the draws a REACHED caller sampled (a singleton
    pool still samples; an empty pool does not).

    The chain this permits (from the flags, `max_call_depth`): up to MAX_CALL_DEPTH = 3 caller levels, e.g.
    Metronome -> Assist -> Nature Power -> Swift, and Metronome -> Mirror Move -> the mirrored move; a Sleep Talk that
    picked Nature Power enters as `move` = Nature Power. `ok` False means a caller in the chain failed to hand off; it
    is NOT a verdict on the outer action: a reached caller was still executed (PP, history) even when its inner call
    fails.
    """
    move = jnp.asarray(move, jnp.int32)
    met_move, met_ok = metronome_pick(table, metronome_draw, hp_type)
    ass_move, ass_ok = assist_pick(table, ordered_party_moves, user_position, caller_pick_draw, hp_type)
    mir_move, mir_ok = mirror_move_pick(table, last_attacked_move, last_attacker, foe_last_move, foe_moves, hp_type)
    np_ok = jnp.asarray(nature_power_hit, bool)
    swift = jnp.broadcast_to(table.swift, move.shape)
    current, ok = move, jnp.ones(move.shape, bool)
    depth = jnp.zeros(move.shape, jnp.int32)
    failed_kind = jnp.zeros(move.shape, jnp.int32)
    used_met = jnp.zeros(move.shape, bool)
    used_pick = jnp.zeros(move.shape, bool)
    rolled = jnp.zeros(move.shape, bool)
    chain = [move]
    for _ in range(MAX_CALL_DEPTH):
        kind = table.kind[current]
        calling = ok & (kind > KIND_NONE)
        nxt = jnp.select([kind == KIND_METRONOME, kind == KIND_ASSIST, kind == KIND_MIRROR_MOVE,
                          kind == KIND_NATURE_POWER], [met_move, ass_move, mir_move, swift], current)
        success = jnp.select([kind == KIND_METRONOME, kind == KIND_ASSIST, kind == KIND_MIRROR_MOVE,
                              kind == KIND_NATURE_POWER], [met_ok, ass_ok, mir_ok, np_ok], True)
        used_met |= calling & (kind == KIND_METRONOME) & met_ok
        used_pick |= calling & (kind == KIND_ASSIST) & ass_ok
        rolled |= calling & (kind == KIND_NATURE_POWER)
        failed = calling & ~success
        failed_kind = jnp.where(failed, kind, failed_kind)
        ok &= ~failed
        advance = calling & success
        current = jnp.where(advance, nxt, current)
        depth += advance.astype(jnp.int32)
        chain.append(jnp.where(advance, nxt, 0))
    return Resolution(current, ok, depth, jnp.stack(chain, axis=1), failed_kind, used_met, used_pick, rolled)


def immediate_caller(resolution):
    """[B] int32: the caller that called the executed move (chain[depth-1]); 0 when depth is 0. Gen 3 Pressure's extra
    PP for a called move goes to this move's slot (data/mods/gen3/scripts.ts:198-210)."""
    index = jnp.maximum(resolution.depth - 1, 0)
    caller = jnp.take_along_axis(resolution.chain, index[:, None], axis=1)[:, 0]
    return jnp.where(resolution.depth > 0, caller, 0)


def pressure_slot(user_moves, caller):
    """[B] int32: the user's first slot holding `caller` (getMoveData, sim/pokemon.ts:909-912), -1 when the user does
    not know it (deductPP then deducts nothing)."""
    user_moves = jnp.asarray(user_moves, jnp.int32)
    caller = jnp.asarray(caller, jnp.int32)
    match = (user_moves == caller[:, None]) & (caller[:, None] > 0)
    return jnp.where(jnp.any(match, axis=1), jnp.argmax(match, axis=1), -1).astype(jnp.int32)


# ---- Mirror Move's attackedBy history (sim/pokemon.ts:938-954, sim/battle.ts:1737-1744)
#
# Showdown keeps a LIST per mon; Mirror Move reads its last entry, and the turn-start pruning removes entries whose
# source is no longer active, so an older entry can become the last again. The counterexample to a single record: A sets
# Future Sight (data/mods/gen4/moves.ts:553-587) or Doom Desire (data/mods/gen3/moves.ts:220-249) and switches to B; on
# the impact turn B hits the Mirror Move user with Tackle; at residual A's delayed attack lands with A as source
# (data/conditions.ts:395-419 -> sim/battle-actions.ts:616-643 -> :1053-1056); at the next turn start the inactive A's
# entry is removed and B's Tackle is the last entry again.
#
# Representation: two entries per mon, exact in singles.
#   (move, source):           the NEWEST entry (getLastAttackedBy; leaves last_attacked_move / last_attacker);
#   (prev_move, prev_source): the newest entry whose source differs from the newest entry's source
#                             (leaves prev_attacked_move / prev_attacker; 0 / -1 when there is none).
# Invariant: prev is empty when the newest is empty, and prev_source != source otherwise.
#
# Why two suffice in singles (INFERRED from the READ lines named):
# 1. After a turn-start pruning every surviving entry has the same source: the one opposing active (sim/battle.ts:
#    1737-1744 keeps `attack.source.isActive`; a mon's only attackers are opponents, sim/battle-actions.ts:1054,
#    data/mods/gen3/scripts.ts:486), so only that source's newest entry matters.
# 2. Between two turn starts, new entries come from (a) the opposing side's one move action of the turn, whose user is
#    the turn-start opposing active X (a switch or Baton Pass is that side's whole action; a mon dragged or sent in
#    mid-turn has no action that turn; the user's own Roar / Whirlwind are priority -6, after the foe's action, and a
#    foe Roar / Whirlwind / Pursuit that hits the user is followed by the user's own departure, which clears its
#    list), and (b) at most one delayed impact, source A (one 'futuremove' slot condition per slot: data/mods/gen4/
#    moves.ts:559 fails on an existing one, data/conditions.ts:389-394), landing at residual after every move action
#    and before the next turn start.
# So between prunings the list holds entries of at most two sources, {X, A}, and the two entries kept are the newest of
# each. The pruning keeps whichever matches the turn-start opposing active Y (X's newest, A's, or none), which is what
# Showdown's last surviving entry is. When A is still active (A == Y), A's Future Sight / Doom Desire entry stays last
# and Mirror Move fails through noMirror (data/mods/gen3/moves.ts:433-435, :440).


class AttackRecord(NamedTuple):
    move: jax.Array         # [B,2,6] int32 newest entry's move id, 0 none (leaf last_attacked_move)
    source: jax.Array       # [B,2,6] int32 newest entry's source, an opposing party index, -1 none (last_attacker)
    prev_move: jax.Array    # [B,2,6] int32 newest entry from a source other than `source`, 0 none (prev_attacked_move)
    prev_source: jax.Array  # [B,2,6] int32 that entry's source, -1 none (prev_attacker)


def empty_record(batch):
    """AttackRecord with no entries (team build): moves 0, sources -1."""
    zeros = jnp.zeros((batch, 2, PARTY_SIZE), jnp.int32)
    none = jnp.full((batch, 2, PARTY_SIZE), -1, jnp.int32)
    return AttackRecord(zeros, none, zeros, none)


def record_attack(record, side, target, move, source, recorded):
    """gotAttacked (sim/pokemon.ts:938-949) into the AttackRecord: the target `target` [B] on `side` (the defending
    side, a Python int or [B]) records the executed move id `move` [B] and the attacker's party index `source` [B]
    where `recorded` [B].

    Two write sites use it: an ordinary hit (data/mods/gen3/scripts.ts:486: the hit got through to moveHit, against a
    target other than the user; the move is the executed (called) move, never its caller), and a Future Sight /
    Doom Desire impact (sim/battle-actions.ts:1053-1056 with source = the SETTER, active or not, move 'futuresight' /
    'doomdesire'). A new entry from the newest entry's own source replaces it; one from another source pushes the
    newest entry down to `prev` (see the comment above AttackRecord)."""
    rows = jnp.arange(record.move.shape[0])
    move = jnp.asarray(move, jnp.int32)
    source = jnp.asarray(source, jnp.int32)
    recorded = jnp.asarray(recorded, bool)
    old_move = record.move[rows, side, target]
    old_source = record.source[rows, side, target]
    old_prev_move = record.prev_move[rows, side, target]
    old_prev_source = record.prev_source[rows, side, target]
    shift = recorded & (source != old_source)
    return AttackRecord(
        record.move.at[rows, side, target].set(jnp.where(recorded, move, old_move)),
        record.source.at[rows, side, target].set(jnp.where(recorded, source, old_source)),
        record.prev_move.at[rows, side, target].set(jnp.where(shift, old_move, old_prev_move)),
        record.prev_source.at[rows, side, target].set(jnp.where(shift, old_source, old_prev_source)))


def clear_record(record, side, index, eligible):
    """clearVolatile's attackedBy = [] (sim/pokemon.ts:1572) for the mon `index` [B] on `side` where `eligible` [B]:
    switch-out (entry.depart, Baton Pass included: attackedBy is not copied) and faint. Both entries -> 0 / -1."""
    rows = jnp.arange(record.move.shape[0])
    eligible = jnp.asarray(eligible, bool)
    def clear(leaf, value):
        return leaf.at[rows, side, index].set(jnp.where(eligible, value, leaf[rows, side, index]))
    return AttackRecord(clear(record.move, 0), clear(record.source, -1), clear(record.prev_move, 0),
                        clear(record.prev_source, -1))


def turn_start_trim(record, active):
    """sim/battle.ts:1737-1744 at each ACTUAL turn start (not a request resume): remove every entry whose source is not
    the opposing active `active` [B,2] (party indices; side s's record is trimmed against side 1-s's active).

    The newest entry survives if its source is that active; else `prev` becomes the newest if ITS source is; else no
    entry survives. Afterwards every surviving entry has one source, so `prev` is always emptied (exact in singles:
    comment above AttackRecord)."""
    foe = jnp.asarray(active, jnp.int32)[:, ::-1][:, :, None]
    keep = (record.source >= 0) & (record.source == foe)
    promote = ~keep & (record.prev_source >= 0) & (record.prev_source == foe)
    move = jnp.where(keep, record.move, jnp.where(promote, record.prev_move, 0))
    source = jnp.where(keep, record.source, jnp.where(promote, record.prev_source, -1))
    return AttackRecord(move, source, jnp.zeros_like(record.prev_move), jnp.full_like(record.prev_source, -1))
