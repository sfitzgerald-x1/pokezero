"""Gen 3 copy and change moves (batch M13-mod, amended): table builder and pure functions, not yet wired.

Members: Mimic, Sketch, Role Play, Skill Swap, Conversion, Conversion 2, Camouflage, Psych Up
(design docs/gen3/g10_callers_copy.md 1.2, 2 and 2.1-2.4; leaves docs/gen3/g07_volatile_bits.md 1.2).

State. The functions take explicit arrays, never BattleState, so the wire batch (W26) can call them on the active's
cells. Leaves they read or write:
- existing: `moves`/`pp` [..,4], `types` [..,2] (a single type is stored as [t, 0], gpu_engine/generate_teams.cjs:112),
  `ability`, `boosts` [..,7], `substitute_hp`, `transformed`, `last_move` (Showdown `lastMove`: written after the PP
  deduction in the step, gpu_engine/transition.py:1225-1228, as runMove's moveUsed after deductPP,
  sim/battle-actions.ts:339-348; zeroed at departure, gpu_engine/entry.py:113-117, as clearVolatile, sim/pokemon.ts:1564);
- proposed, NEEDS ALLOCATION IN g07 (g10_callers_copy.md 2.1): `mimic_restore` [B,2,6,4] int8, -1 none, replacing
  g07 1.2's scalar `mimic_slot`/`mimic_pp` (a second temporary Mimic copy is reachable, g10 2.1). Storage (reviewer
  verdict M13): `mimic_slot` and `mimic_pp` are [B,2,6] int32 each, 12 + 12 int32 = 96 bytes per battle row; the
  int8 [B,2,6,4] leaf is 48 int8 = 48 bytes per battle row; net -48 bytes per battle row, not zero. Every function
  here that writes the leaf (`mimic`, `mimic_revert`) returns it cast to int8: a record is a Mimic slot's PP, at most 16
  (Mimic maxpp 10 * 8 / 5, g10 2.1), inside int8, and the write would otherwise promote to the PP array's dtype;
- proposed, NEEDS ALLOCATION IN g07 (g10 2.2): `pp_ups` [B,2,6,4] int8, the immutable constructor PP Ups per slot;
- proposed, NEEDS ALLOCATION IN g07 (g10 2.3): Showdown's `lastMoveUsed` as `last_used_move` (0 none) and its
  resolved type `last_used_type` (0 means '???').
Randomness: Conversion and Conversion 2 draw from their OWN stream `conversion_type` (g10 2.4, proposed for
g01_multi_hit.md 3.3: [B,2], bound 12252240 = lcm(1..17), salt 4472135), never from `caller_pick`: Assist samples the
called move and then Conversion independently samples the type (data/mods/gen4/moves.ts:65; data/mods/gen3/moves.ts:133,
:157). The pick is draw % n over Showdown's candidate list order.

WIRE CONTRACTS (reviewer verdict M13, binding on W26; stated here as given):
1. Conversion 2 samples over dex.types.names() in the simulator's insertion order (GEN3_TYPE_NAMES below), not sorted.
2. Assist's selection draw and Conversion's type selection are separate samples: pass `conversion_type[s]` to
   `conversion`/`conversion2`, never `caller_pick[s]`; amend G01 and save the independent draw for suspended actors
   (leaf `conversion_type_draws` [B,2], restored on resume like `shed_skin_draws`, transition.py:725-727).
3. Preserve constructor-slot PP Ups: a sketched 5-PP move has max 5, not 8, including after switch and Transform;
   retain immutable constructor PP-Up metadata (`pp_ups`, read through `slot_max_pp`). Newly written slots also clear
   disabled/used state; invalidate stale Encore/history slot interpretation on overwrite.
4. Do not silently overwrite the sole Mimic restore record: every temporarily overwritten slot keeps its own record
   (`mimic_restore` per slot).
5. Approve the missing history leaves before wiring: `last_used_move` and resolved `last_used_type`, distinct from
   `last_move`, including failed calls, failed Sleep Talk selections and overwritten slots; Beat Up becomes typeless,
   Hidden Power resolves, Weather Ball follows weather, and Struggle is explicitly Normal for Conversion 2. Revert
   Transform BEFORE Mimic on departure and faint. Do not Baton-copy these leaves.
6. Ability replacement must run Flash Fire removal and WeatherChange BEFORE installing the new abilities, not after.
   The interface reports those effects (AbilityResult); the wire must sequence them. Preserve Truant's existing clock
   rather than synthesizing SwitchIn. Role Play and Skill Swap must not trigger Intimidate or Trace Start in Gen 3.
   Skill Swap does not publicly announce both abilities.

Simulator (Pokemon Showdown at the pinned commit; the Gen 3 view is the nearest mod entry per field):
- Mimic: data/moves.ts:11848-11885 (accuracy true, pp 10, target normal); flags data/mods/gen3/moves.ts:403-406
  {protect, bypasssub, allyanim, failencore, noassist, failmimic}; onHit data/mods/gen4/moves.ts:884-904: fails if the
  user is transformed, the target has no lastMove or has a Substitute (:885), the lastMove has failmimic or the user
  already knows it (:888); the first 'mimic' slot (:891) becomes the move with pp min(5, move.pp) (:894-902) and maxpp
  calculatePP(move, ppUps[mimicIndex]) (:898), in moveSlots only, so clearVolatile restores baseMoveSlots at
  switch-out (sim/pokemon.ts:1541).
- Sketch: data/moves.ts:16557-16593 (pp 1, noPPBoosts :16564); flags data/mods/gen3/moves.ts:553-556; onHit
  data/mods/gen4/moves.ts:1204-1225: the Mimic gates with nosketch (:1205, :1208); pp = move.pp (:1217), maxpp
  calculatePP(move, ppUps[sketchIndex]) (:1218) where Sketch's own ppUps is 0 (sim/pokemon.ts:382); writes moveSlots
  AND baseMoveSlots (:1222-1223), so it is permanent. Mimic has no nosketch, so Sketch can copy Mimic.
- Role Play: data/moves.ts:15328-15349 (no mod entry; flags {bypasssub, allyanim, metronome}): onTryHit fails on equal
  abilities, a target ability with failroleplay or a user ability with cantsuppress (:15337-15340); onHit setAbility
  (sim/pokemon.ts:1931-1969: cantsuppress on either side fails, :1940; the old ability's End runs, :1946; no Start in
  Gen 3, `gen > 3` at :1964).
- Skill Swap: data/moves.ts:16594-16610 (flags {protect, mirror, bypasssub, allyanim, metronome}) -> battle.skillSwap
  (sim/battle.ts:1335-1369): fails on failskillswap on either side (:1340) or equal abilities in gen <= 5 (:1341);
  both old abilities' End run (:1357-1358); no Start in Gen 3 (:1365).
- Conversion: data/mods/gen3/moves.ts:120-138 (flags {metronome} from data/mods/gen4/moves.ts:189; base target self,
  pp 30, data/moves.ts:2798-2816): candidates are the dex types of the user's move slots, in slot order with
  duplicates, except Curse and types the user has (:123-129); fails with none (:130-132); sample (:133), setType.
- Conversion 2: data/mods/gen3/moves.ts:139-162 (base data/moves.ts:2817-2851: target normal, pp 30, flags
  {bypasssub, metronome}, no noassist): fails without target.lastMoveUsed (:142-144); attack type is Normal for
  Struggle, else lastMoveUsed.type (:147); candidates are dex.types.names() with damageTaken[attack] 2 or 3 (:148-153),
  with NO exclusion of the user's types in Gen 3 (Gen 4 adds it, data/mods/gen4/moves.ts:217); sample (:157),
  source.setType.
- Camouflage: data/mods/gen4/moves.ts:168-174 onHit (nearest; it overrides the Ground one of
  data/mods/gen5/moves.ts:96-102 and the terrain one of data/moves.ts:2167-2181): fails if the user has the Normal
  type, else setType('Normal'). Base data/moves.ts:2157-2186: target self, pp 20, flags {snatch, metronome}.
- Psych Up: onHit data/mods/gen5/moves.ts:641-650 copies the 7 boosts and nothing else (it replaces the crit-volatile
  copy of data/moves.ts:14231-14241); flags data/mods/gen4/moves.ts:1059-1062 {snatch, bypasssub, metronome}.
- setType (sim/pokemon.ts:2132-2152) cannot fail in Gen 3 (its refusals are Stellar, gen >= 5 Arceus/Silvally, Gen 4
  Multitype and Terastallized); it writes one type.
- dex.types.names() (sim/dex-data.ts:319-325) is types.all() without isNonstandard types; all() walks
  `dex.data.TypeChart` in key order (:334-342). A mod's table is its own file's keys first, then every parent key it
  lacks appended in the parent's order (sim/dex.ts:717-731); a mod with no typechart file and no init reuses the
  parent's table object (:720-722), and Gen 3's init (data/mods/gen3/scripts.ts:4) only re-copies it in order.
  See GEN3_TYPE_NAMES for the resulting order and the line that fixes each position.
"""
from typing import NamedTuple

import jax
import jax.numpy as jnp

from .absorption import FLASH_FIRE

MEMBERS = ('mimic', 'sketch', 'roleplay', 'skillswap', 'conversion', 'conversion2', 'camouflage', 'psychup')
MIMIC_PP_CAP = 5                   # data/mods/gen4/moves.ts:897 pp: Math.min(5, move.pp)
# The saved `mimic_restore` leaf's dtype (reviewer verdict M13; g10_callers_copy.md 2.1): int8 [B,2,6,4], 48 bytes per
# battle row, replacing `mimic_slot` + `mimic_pp` (2 x [B,2,6] int32, 96 bytes per battle row): net -48 bytes.
MIMIC_RESTORE_DTYPE = jnp.int8
# Conversion's own type stream (docs/gen3/g10_callers_copy.md 2.4; proposed for g01_multi_hit.md 3.3). Conversion has
# n <= 4 candidates (four slots) and Conversion 2 n <= 17 (len(GEN3_TYPE_NAMES)); lcm(1..17) makes draw % n exact.
CONVERSION_TYPE_BOUND = 12252240   # lcm(1..17) = 2^4 * 3^2 * 5 * 7 * 11 * 13 * 17
CONVERSION_TYPE_SALT = 4472135     # floor(sqrt(20) * 10^6); not in g01 3.3's used or spare list
PP_UPS = 3                         # sim/pokemon.ts:382: every set slot gets 3 PP Ups unless noPPBoosts
# Gen 3 moves with noPPBoosts: Sketch (data/moves.ts:16564) and Struggle (data/moves.ts:18225); the third holder in
# data/moves.ts (:15122) is not a Gen 3 move. Trump Card (sim/pokemon.ts:382) is not a Gen 3 move.
NO_PP_BOOSTS = frozenset({'sketch', 'struggle'})
# Gen 3 dex.types.names(), in order. Load chain gen3 -> gen4 -> gen5 -> gen6 -> gen7 -> gen8 -> base
# (data/mods/gen3/scripts.ts:2, gen4/scripts.ts:2, gen5/scripts.ts:2, gen6/scripts.ts:2, gen7/scripts.ts:2; gen8's
# scripts.ts:1-3 names no parent, so 'base'). Typechart files in that chain: data/typechart.ts (base), gen8, gen6, gen5
# (gen7, gen4 and gen3 have none). Base keys bug, dark, dragon, electric, fairy, fighting, fire, flying, ghost, grass,
# ground, ice, normal, poison, psychic, rock, steel, stellar, water (data/typechart.ts:2,27,52,77,103,126,151,177,202,
# 227,253,279,306,329,356,381,407,435,458). gen8 puts stellar first (gen8/typechart.ts:2) and marks it Future (:4);
# gen6 puts dark first (gen6/typechart.ts:2); gen5 puts electric, grass, steel, fairy first (gen5/typechart.ts:2, 24,
# 46, 71) and marks fairy Future (:73). So the Gen 3 table is electric, grass, steel, fairy, dark, stellar, then base
# order without those six; names() drops fairy and stellar.
GEN3_TYPE_NAMES = (
    'electric',  # gen5/typechart.ts:2
    'grass',     # gen5/typechart.ts:24
    'steel',     # gen5/typechart.ts:46  (gen5 fairy :71 follows, isNonstandard 'Future' :73, dropped)
    'dark',      # gen6/typechart.ts:2   (gen8 stellar gen8/typechart.ts:2 follows, 'Future' :4, dropped)
    'bug',       # data/typechart.ts:2
    'dragon',    # data/typechart.ts:52
    'fighting',  # data/typechart.ts:126
    'fire',      # data/typechart.ts:151
    'flying',    # data/typechart.ts:177
    'ghost',     # data/typechart.ts:202
    'ground',    # data/typechart.ts:253
    'ice',       # data/typechart.ts:279
    'normal',    # data/typechart.ts:306
    'poison',    # data/typechart.ts:329
    'psychic',   # data/typechart.ts:356
    'rock',      # data/typechart.ts:381
    'water',     # data/typechart.ts:458
)
# Gen 3 ability flags (no ability metadata is emitted, so these are named here, each from its Gen 3 view):
# Wonder Guard {failroleplay, noreceiver, failskillswap, breakable} (data/mods/gen8/abilities.ts:1203-1207, over
# data/abilities.ts:5579). Trace and Forecast carry failroleplay in base data (data/abilities.ts:5158, :1500) but the
# Gen 3 mod empties their flags (data/mods/gen3/abilities.ts:242, :87). Every other ability with failroleplay,
# failskillswap or cantsuppress in data/abilities.ts is not a Gen 3 ability. No Gen 3 ability has cantsuppress.
FAIL_ROLE_PLAY = frozenset({'wonderguard'})
FAIL_SKILL_SWAP = frozenset({'wonderguard'})
CANT_SUPPRESS = frozenset()
# Gen 3 abilities whose End handler changes state when the ability is replaced (sim/pokemon.ts:1946, sim/battle.ts:1357):
# Flash Fire's onEnd removes the flashfire volatile (data/abilities.ts:1352-1354, inherited by
# data/mods/gen3/abilities.ts:63-79); Air Lock and Cloud Nine's onEnd run a WeatherChange event
# (data/abilities.ts:100-103, :553-556).
ENDS_FLASH_FIRE = frozenset({'flashfire'})
ENDS_WEATHER_SUPPRESSION = frozenset({'airlock', 'cloudnine'})


class CopyTable(NamedTuple):
    mimic: jax.Array               # [M] bool
    sketch: jax.Array              # [M] bool
    role_play: jax.Array           # [M] bool
    skill_swap: jax.Array          # [M] bool
    conversion: jax.Array          # [M] bool
    conversion2: jax.Array         # [M] bool
    camouflage: jax.Array          # [M] bool
    psych_up: jax.Array            # [M] bool
    fail_mimic: jax.Array          # [M] bool, metadata flags.failmimic
    no_sketch: jax.Array           # [M] bool, metadata flags.nosketch
    base_pp: jax.Array             # [M] int32, metadata pp (the dex move.pp, before PP Ups)
    copy_key: jax.Array            # [M] int32, move identity for "already knows" (Hidden Power aliases share one key)
    conversion_type: jax.Array     # [M] int32, the slot's dex type as Conversion reads it (Hidden Power -> Normal)
    conversion_excluded: jax.Array # [M] bool, Curse and the empty id 0
    fail_role_play: jax.Array      # [A] bool
    fail_skill_swap: jax.Array     # [A] bool
    cant_suppress: jax.Array       # [A] bool
    ends_flash_fire: jax.Array     # [A] bool
    ends_weather: jax.Array        # [A] bool
    conversion2_order: jax.Array   # [17] int32, type ids in Gen 3 dex.types.names() order (GEN3_TYPE_NAMES)
    conversion2_candidates: jax.Array  # [T,17] bool, row = attack type id; row 0 ('???') all False
    normal_type: jax.Array         # () int32
    struggle: jax.Array            # () int32, -1 when absent
    mimic_id: jax.Array            # () int32, -1 when absent
    sketch_id: jax.Array           # () int32, -1 when absent
    no_pp_boosts: jax.Array        # [M] bool, NO_PP_BOOSTS (calculatePP returns move.pp, sim/battle.ts:2408)


def _index(names, name):
    return names.index(name) if name in names else -1


def from_metadata(metadata):
    vocab = metadata['vocabulary']
    names, abilities, types = vocab['moves'], vocab['abilities'], vocab['types']
    rows = metadata['moves']
    if len(rows) != len(names):
        raise ValueError('move metadata/vocabulary mismatch')
    if 'normal' not in types or types[0] != '_none':
        raise ValueError('copy_moves needs the "_none"-first type vocabulary with a normal type')
    if sorted(types[1:]) != sorted(GEN3_TYPE_NAMES):
        raise ValueError('type vocabulary is not the 17 Gen 3 types of GEN3_TYPE_NAMES')
    normal = types.index('normal')
    flags = [{} if row is None else (row.get('flags') or {}) for row in rows]
    hidden = [name.startswith('hiddenpower') for name in names]
    first_hidden = next((i for i, h in enumerate(hidden) if h), -1)
    conversion_type = []
    for i, (name, row) in enumerate(zip(names, rows)):
        if row is None:
            conversion_type.append(0)
        elif hidden[i]:
            # The slot id is 'hiddenpower' (sim/pokemon.ts:378-381), whose dex type is Normal (data/moves.ts:8648).
            conversion_type.append(normal)
        else:
            if row['type'] == 0 and name != 'curse':
                raise ValueError(f'typeless move {name} cannot be a Conversion candidate')
            conversion_type.append(row['type'])
    chart = metadata['type_chart']  # rows attack, columns defend, over types[1:] (generate_teams.cjs:83-86)
    real = types[1:]
    if len(chart) != len(real) or any(len(r) != len(real) for r in chart):
        raise ValueError('type chart does not match the type vocabulary')
    # Showdown's own order, pinned (GEN3_TYPE_NAMES); never sorted (sorting is the defect the M13 review found).
    order = [types.index(name) for name in GEN3_TYPE_NAMES]
    candidates = [[False] * len(order)] + [[chart[a - 1][d - 1] in (0, 0.5) for d in order]
                                           for a in range(1, len(types))]
    flag = lambda names_, members: jnp.asarray([n in members for n in names_])
    return CopyTable(*(jnp.asarray([name == member for name in names]) for member in MEMBERS),
        jnp.asarray([bool(f.get('failmimic')) for f in flags]),
        jnp.asarray([bool(f.get('nosketch')) for f in flags]),
        jnp.asarray([0 if row is None else row['pp'] for row in rows], jnp.int32),
        jnp.asarray([first_hidden if hidden[i] else i for i in range(len(names))], jnp.int32),
        jnp.asarray(conversion_type, jnp.int32),
        jnp.asarray([row is None or name == 'curse' for name, row in zip(names, rows)]),
        flag(abilities, FAIL_ROLE_PLAY), flag(abilities, FAIL_SKILL_SWAP), flag(abilities, CANT_SUPPRESS),
        flag(abilities, ENDS_FLASH_FIRE), flag(abilities, ENDS_WEATHER_SUPPRESSION),
        jnp.asarray(order, jnp.int32), jnp.asarray(candidates),
        jnp.asarray(normal, jnp.int32), jnp.asarray(_index(names, 'struggle'), jnp.int32),
        jnp.asarray(_index(names, 'mimic'), jnp.int32), jnp.asarray(_index(names, 'sketch'), jnp.int32),
        jnp.asarray([name in NO_PP_BOOSTS for name in names]))


def conversion_type_chance(keys):
    """ChanceInputs.conversion_type [B,2] int32 in [0, CONVERSION_TYPE_BOUND) from the step's split keys
    (split(state.keys, 2)[:, 1], as shed_skin_chance and callers.caller_pick_chance take them), with its own fold_in
    salt, so neither `caller_pick` nor any other field reads the same sample (g01_multi_hit.md 3.2 rules 1-2)."""
    return jax.vmap(lambda key: jax.random.randint(
        jax.random.fold_in(key, CONVERSION_TYPE_SALT), (2,), 0, CONVERSION_TYPE_BOUND))(keys)


def pick(mask, draw):
    """sample(list) over the True cells of `mask` in order: the (draw % n)-th one. Returns (index, n > 0).

    Unbiased when the stream bound is divisible by n (CONVERSION_TYPE_BOUND = lcm(1..17), n <= 17).
    """
    mask = jnp.asarray(mask, jnp.bool_)
    n = jnp.sum(mask, axis=-1)
    k = jnp.asarray(draw) % jnp.maximum(n, 1)
    rank = jnp.cumsum(mask, axis=-1) - 1
    return jnp.argmax(mask & (rank == k[..., None]), axis=-1), n > 0


def _single_type(types, new_type, success):
    single = jnp.stack((new_type, jnp.zeros_like(new_type)), axis=-1)
    return jnp.where(success[..., None], single, types)


def _slot_of(moves, move_id):
    hits = (moves == move_id) & (move_id >= 0)
    return jnp.argmax(hits, axis=-1), jnp.any(hits, axis=-1)


# PP-Up provenance (g10_callers_copy.md 2.2) -------------------------------------------------------------------------
def constructor_pp_ups(table, set_moves):
    """The immutable `pp_ups` leaf [..,4] int8 from the team's ORIGINAL set moves, written once at team build:
    ppUps = 0 for a noPPBoosts move (Sketch), else 3 (sim/pokemon.ts:382, :394); an empty slot is 0, as
    `this.ppUps[i] || 0` reads a missing index (sim/pokemon.ts:1341). No move ever writes it: Sketch and Mimic build
    the new slot's maxpp from the OLD slot's ppUps (data/mods/gen4/moves.ts:1218, :898), Transform from the
    transformer's own (sim/pokemon.ts:1341)."""
    set_moves = jnp.asarray(set_moves, jnp.int32)
    return jnp.where((set_moves > 0) & ~table.no_pp_boosts[set_moves], PP_UPS, 0).astype(jnp.int8)


def slot_max_pp(table, moves, pp_ups):
    """Each slot's Showdown maxpp [..,4] int32: calculatePP(current move, pp_ups[slot]) (sim/battle.ts:2407-2412:
    move.pp for noPPBoosts, else move.pp * (5 + ppUps) / 5). This is the value Leppa's cap needs for every slot kind:
    an ordinary slot (pp_ups 3), a sketched slot (0: a sketched 5-PP move has max 5), a Mimic copy (the Mimic slot's
    ppUps, :898) and a transformed slot (sim/pokemon.ts:1341). Gen 3 base PP is a multiple of 5 for every move that
    takes PP Ups (berries.py refuses otherwise), so the integer division is exact. The empty id gives 0."""
    moves = jnp.asarray(moves, jnp.int32)
    ups = jnp.asarray(pp_ups, jnp.int32)
    base = table.base_pp[moves]
    return jnp.where(table.no_pp_boosts[moves], base, base * (5 + ups) // 5)


class CopyResult(NamedTuple):
    moves: jax.Array          # [..,4] the user's move ids after the copy
    pp: jax.Array             # [..,4]
    mimic_restore: jax.Array  # [..,4] the user's mimic_restore after the move: int8 (Sketch passes it through)
    success: jax.Array        # bool; False is the move's "-fail"
    written: jax.Array        # [..,4] bool, the slot this move overwrote (clear disabled/used, contract 3)


def _copy_gate(table, banned, moves, transformed, target_last_move, target_substitute_hp, runs):
    last = jnp.asarray(target_last_move)
    known = jnp.any((moves != 0) & (table.copy_key[moves] == table.copy_key[last][..., None]), axis=-1)
    return (runs & ~jnp.asarray(transformed) & (last > 0) & (jnp.asarray(target_substitute_hp) <= 0)
        & ~banned[last] & ~known)


def mimic(table, move, moves, pp, mimic_restore, transformed, target_last_move, target_substitute_hp, *, eligible):
    """Mimic's onHit (data/mods/gen4/moves.ts:884-904) for a user whose Mimic reached onHit (`eligible`: it executed,
    its PP is paid and Protect did not block it; Mimic has bypasssub, so a Substitute reaches onHit and fails here).

    The FIRST current 'mimic' slot is overwritten (:891), which need not be the slot that was used (a sketched second
    Mimic, g10 2.1). `pp` is after Mimic's own deduction; the overwritten slot's current pp is what baseMoveSlots keeps
    for the revert (the slot object is shared until the overwrite, sim/pokemon.ts:1541, deductPP :909-923), so it is
    saved in `mimic_restore[slot]`. Every slot keeps its own record: a slot that currently holds Mimic never has a
    record (the copy cannot be Mimic, failmimic), so no existing record is overwritten.
    """
    moves, pp = jnp.asarray(moves), jnp.asarray(pp)
    last = jnp.asarray(target_last_move)
    slot, has_slot = _slot_of(moves, table.mimic_id)
    ok = _copy_gate(table, table.fail_mimic, moves, transformed, last, target_substitute_hp,
                    jnp.asarray(eligible) & table.mimic[move]) & has_slot
    at = ok[..., None] & (jnp.arange(moves.shape[-1]) == slot[..., None])
    copied_pp = jnp.minimum(MIMIC_PP_CAP, table.base_pp[last])
    # The record takes the PP array's value, so jnp.where promotes to pp's dtype (int32); the saved leaf is int8.
    return CopyResult(jnp.where(at, last[..., None], moves), jnp.where(at, copied_pp[..., None], pp),
        jnp.where(at, pp, jnp.asarray(mimic_restore)).astype(MIMIC_RESTORE_DTYPE), ok, at)


def sketch(table, move, moves, pp, mimic_restore, transformed, target_last_move, target_substitute_hp, *, eligible):
    """Sketch's onHit (data/mods/gen4/moves.ts:1204-1225): the Mimic gates with nosketch; the first 'sketch' slot
    becomes the move with pp = move.pp (:1217), permanently (moveSlots and baseMoveSlots, :1222-1223), so no restore
    record. Its maxpp keeps the Sketch slot's ppUps 0 (:1218): read it with slot_max_pp(table, moves, pp_ups), never
    from the replacement move. While transformed it fails (:1205), so the Transform saves never hold a Sketch result.
    Mimic has no nosketch, so a user whose Mimic is temporarily overwritten can Sketch a second Mimic (g10 2.1)."""
    moves, pp = jnp.asarray(moves), jnp.asarray(pp)
    last = jnp.asarray(target_last_move)
    slot, has_slot = _slot_of(moves, table.sketch_id)
    ok = _copy_gate(table, table.no_sketch, moves, transformed, last, target_substitute_hp,
                    jnp.asarray(eligible) & table.sketch[move]) & has_slot
    at = ok[..., None] & (jnp.arange(moves.shape[-1]) == slot[..., None])
    return CopyResult(jnp.where(at, last[..., None], moves), jnp.where(at, table.base_pp[last][..., None], pp),
        jnp.asarray(mimic_restore), ok, at)


class MimicRevert(NamedTuple):
    moves: jax.Array
    pp: jax.Array
    mimic_restore: jax.Array


def mimic_revert(table, moves, pp, mimic_restore, *, eligible):
    """clearVolatile's moveSlots = baseMoveSlots (sim/pokemon.ts:1541) for every temporarily overwritten slot: each
    returns to Mimic with the PP its record holds. Call it at departure AFTER transform.revert (which restores the
    pre-Transform moves, the mimicked moves included) and at a faint (sim/battle.ts:2629 clearVolatile). The records
    reset to -1 when `eligible`."""
    moves, pp = jnp.asarray(moves), jnp.asarray(pp)
    eligible, restore = jnp.asarray(eligible), jnp.asarray(mimic_restore)
    at = eligible[..., None] & (restore >= 0) & (table.mimic_id >= 0)
    return MimicRevert(jnp.where(at, table.mimic_id, moves), jnp.where(at, restore, pp),
        jnp.where(eligible[..., None], -1, restore).astype(MIMIC_RESTORE_DTYPE))


class AbilityResult(NamedTuple):
    user_ability: jax.Array
    target_ability: jax.Array
    success: jax.Array
    user_flash_fire_ends: jax.Array    # clear FLASH_FIRE on the user (Flash Fire's onEnd)
    target_flash_fire_ends: jax.Array  # clear FLASH_FIRE on the target
    weather_change: jax.Array          # an Air Lock / Cloud Nine End ran its WeatherChange event


def role_play(table, move, user_ability, target_ability, *, eligible):
    """Role Play (data/moves.ts:15337-15344, sim/pokemon.ts:1931-1969). The new ability gets no Start in Gen 3."""
    user_ability, target_ability = jnp.asarray(user_ability), jnp.asarray(target_ability)
    ok = (jnp.asarray(eligible) & table.role_play[move] & (user_ability != target_ability)
        & ~table.fail_role_play[target_ability] & ~table.cant_suppress[user_ability]
        & ~table.cant_suppress[target_ability])
    return AbilityResult(jnp.where(ok, target_ability, user_ability), target_ability, ok,
        ok & table.ends_flash_fire[user_ability], jnp.zeros_like(ok), ok & table.ends_weather[user_ability])


def skill_swap(table, move, user_ability, target_ability, *, eligible):
    """Skill Swap (data/moves.ts:16603-16605 -> sim/battle.ts:1335-1369). No Start in Gen 3 (:1365)."""
    user_ability, target_ability = jnp.asarray(user_ability), jnp.asarray(target_ability)
    ok = (jnp.asarray(eligible) & table.skill_swap[move] & (user_ability != target_ability)
        & ~table.fail_skill_swap[user_ability] & ~table.fail_skill_swap[target_ability])
    return AbilityResult(jnp.where(ok, target_ability, user_ability), jnp.where(ok, user_ability, target_ability), ok,
        ok & table.ends_flash_fire[user_ability], ok & table.ends_flash_fire[target_ability],
        ok & (table.ends_weather[user_ability] | table.ends_weather[target_ability]))


def clear_flash_fire(volatile, ends):
    """Flash Fire's onEnd removeVolatile('flashfire') (data/abilities.ts:1352-1354) on a uint32 volatile mask."""
    volatile = jnp.asarray(volatile)
    return jnp.where(jnp.asarray(ends), volatile & ~jnp.asarray(FLASH_FIRE, volatile.dtype), volatile)


class TypeResult(NamedTuple):
    types: jax.Array    # [..,2]
    success: jax.Array
    new_type: jax.Array  # the type set, 0 when it failed (the "-start typechange" argument)


def conversion(table, move, moves, types, draw, *, eligible):
    """Gen 3 Conversion (data/mods/gen3/moves.ts:122-137) on the user's current move slots and types.
    `draw` is the actor's ChanceInputs.conversion_type (never caller_pick: an Assist-called Conversion samples
    the type independently of the move, :133 after data/mods/gen4/moves.ts:65)."""
    moves, types = jnp.asarray(moves), jnp.asarray(types)
    slot_type = table.conversion_type[moves]
    has = jnp.any(slot_type[..., :, None] == types[..., None, :], axis=-1)
    index, any_left = pick(~table.conversion_excluded[moves] & ~has, draw)
    chosen = jnp.take_along_axis(slot_type, index[..., None], axis=-1)[..., 0]
    ok = jnp.asarray(eligible) & table.conversion[move] & any_left
    return TypeResult(_single_type(types, chosen, ok), ok, jnp.where(ok, chosen, 0))


def conversion2(table, move, types, target_last_used_move, target_last_used_type, draw, *, eligible):
    """Gen 3 Conversion 2 (data/mods/gen3/moves.ts:141-161): the target's lastMoveUsed (the called move for a caller,
    data/mods/gen3/scripts.ts:145) and its type after ModifyMove (Hidden Power, data/mods/gen3/moves.ts:352; Weather
    Ball, :664-684; Beat Up's '???', :35). Struggle counts as Normal (:147); '???' (type 0) resists nothing.
    Candidates in GEN3_TYPE_NAMES order; `draw` is the actor's ChanceInputs.conversion_type (:157)."""
    types = jnp.asarray(types)
    last = jnp.asarray(target_last_used_move)
    attack = jnp.where(last == table.struggle, table.normal_type, jnp.asarray(target_last_used_type))
    valid = (last > 0) & (attack > 0)
    rows = table.conversion2_candidates[jnp.clip(attack, 0, table.conversion2_candidates.shape[0] - 1)]
    index, any_left = pick(rows & valid[..., None], draw)
    chosen = table.conversion2_order[index]
    ok = jnp.asarray(eligible) & table.conversion2[move] & valid & any_left
    return TypeResult(_single_type(types, chosen, ok), ok, jnp.where(ok, chosen, 0))


def camouflage(table, move, types, *, eligible):
    """Gen 3 Camouflage (data/mods/gen4/moves.ts:170-173): fails if the user has the Normal type, else Normal."""
    types = jnp.asarray(types)
    ok = jnp.asarray(eligible) & table.camouflage[move] & ~jnp.any(types == table.normal_type, axis=-1)
    normal = jnp.broadcast_to(table.normal_type, ok.shape)
    return TypeResult(_single_type(types, normal, ok), ok, jnp.where(ok, normal, 0))


def psych_up(table, move, user_boosts, target_boosts, *, eligible):
    """Gen 3 Psych Up (data/mods/gen5/moves.ts:643-649): the user's 7 stages become the target's. It cannot fail."""
    runs = jnp.asarray(eligible) & table.psych_up[move]
    return jnp.where(runs[..., None], jnp.asarray(target_boosts), jnp.asarray(user_boosts))


def record_last_used(last_used_move, last_used_type, used_move, used_type, *, eligible):
    """useMoveInner's pokemon.lastMoveUsed = move (data/mods/gen3/scripts.ts:145) for every useMove call, the
    caller's and then the called move's (so the callee overwrites it); `used_type` is the type after ModifyMove
    (data/mods/gen3/scripts.ts:163), 0 for '???'. Not written when BeforeMove or the PP check stops runMove before
    useMove (sim/battle-actions.ts:312-344). g10_callers_copy.md 2.3 lists the per-move values."""
    eligible = jnp.asarray(eligible)
    return (jnp.where(eligible, jnp.asarray(used_move), last_used_move),
            jnp.where(eligible, jnp.asarray(used_type), last_used_type))


def clear_last_used(last_used_move, last_used_type, *, eligible):
    """clearVolatile's lastMoveUsed = null (sim/pokemon.ts:1566) at switch-out (Baton Pass included: the leaves are
    not copied) and faint."""
    eligible = jnp.asarray(eligible)
    return jnp.where(eligible, 0, last_used_move), jnp.where(eligible, 0, last_used_type)
