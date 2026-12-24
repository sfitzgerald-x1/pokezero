"""Selected Gen 3 self/target secondaries and contact abilities, not full event coverage.

The caller supplies one fixed [0,100) roll and the original Substitute-hit
flag. Self effects survive Substitute damage and a target KO; target effects
do not. No chance is drawn conditionally here.
"""
from typing import NamedTuple
from . import engine_device_public_hooks as device_public

import jax
import jax.numpy as jnp
import numpy as np

from . import mechanics as m
from . import random_power
from . import side_conditions as side_rules
from .effects import DROP_BLOCK, from_metadata as effects_from_metadata
from .items import consume_lum
from .item_transfer import record_at
from .state import FLINCH,FOCUS_PUNCH
from .weather import SUN


# chance, major status, SpD drop, flinch; pinned Gen 3 overrides matter (Crunch).
EFFECTS = {
    "rockslide": (30, m.NONE, False, True),
    "icebeam": (10, m.FRZ, False, False),
    "icepunch": (10, m.FRZ, False, False),
    "thunderbolt": (10, m.PAR, False, False),
    "thunderpunch": (10, m.PAR, False, False),
    "thunder": (30, m.PAR, False, False),
    "bodyslam": (30, m.PAR, False, False),
    "sludgebomb": (30, m.PSN, False, False),
    "fireblast": (10, m.BRN, False, False),
    "flamethrower": (10, m.BRN, False, False),
    "firepunch": (10, m.BRN, False, False),
    "shadowball": (20, m.NONE, True, False),
    "crunch": (20, m.NONE, True, False),
    "psychic": (10, m.NONE, True, False),
    "sacredfire": (50, m.BRN, False, False),
    # Fidelity patch B: secondary {chance:30, volatileStatus:'flinch'} (data/moves.ts headbutt,
    # needlearm; gen3 changes only Needle Arm's flags). The flinch path below, unchanged.
    "headbutt": (30, m.NONE, False, True),
    "needlearm": (30, m.NONE, False, True),
    # Mechanics batch 1: data/moves.ts blizzard secondary {chance: 10, status: 'frz'} (gen3 drops only the hail
    # accuracy rule, data/mods/gen3/moves.ts).
    "blizzard": (10, m.FRZ, False, False),
    # Gen 3 batch R1: D13 status secondary (Showdown export at the pinned commit; secondary {chance, status} only).
    "blazekick": (10, m.BRN, False, False),       # data/moves.ts:1430 (secondary :1440-1443)
    "dragonbreath": (30, m.PAR, False, False),    # data/moves.ts:4045 (secondary :4054-4057)
    "ember": (10, m.BRN, False, False),           # data/moves.ts:4713 (secondary :4722-4725)
    "flamewheel": (10, m.BRN, False, False),      # data/moves.ts:5631 (secondary :5640-5643)
    "heatwave": (10, m.BRN, False, False),        # data/mods/gen5/moves.ts:374 (secondary data/moves.ts:8531-8534)
    "lick": (30, m.PAR, False, False),            # data/mods/gen5/moves.ts:498 (secondary data/moves.ts:10285-10288)
    "poisonfang": (30, m.TOX, False, False),      # data/mods/gen5/moves.ts:618-624 (secondary {chance: 30, status: 'tox'})
    "poisonsting": (30, m.PSN, False, False),     # data/moves.ts:13532 (secondary :13541-13544)
    "poisontail": (10, m.PSN, False, False),      # data/moves.ts:13549 (secondary :13559-13562)
    "powdersnow": (10, m.FRZ, False, False),      # data/moves.ts:13695 (secondary :13704-13707)
    # Secret Power: data/mods/gen4/moves.ts:1191-1197 sets {chance: 30, status: 'par'}; the inherited onModifyMove
    # (data/moves.ts:15912-15940) returns at once when field.isTerrain('') holds (sim/field.ts:174-180), and Gen 3 has no terrain.
    "secretpower": (30, m.PAR, False, False),
    "sludge": (30, m.PSN, False, False),          # data/moves.ts:16907 (secondary :16916-16919)
    "smog": (40, m.PSN, False, False),            # data/mods/gen5/moves.ts:803 (secondary data/moves.ts:17050-17053)
    "spark": (30, m.PAR, False, False),           # data/moves.ts:17344 (secondary :17353-17356)
    "thundershock": (10, m.PAR, False, False),    # data/moves.ts:19581 (secondary :19590-19593)
    "zapcannon": (100, m.PAR, False, False),      # data/mods/gen3/moves.ts:687 (secondary data/moves.ts:21185-21188)
    # Gen 3 batch R1: D14 flinch (secondary {chance, volatileStatus: 'flinch'}).
    "astonish": (30, m.NONE, False, True),        # data/mods/gen3/moves.ts:27 (secondary data/moves.ts:672-675)
    "bite": (30, m.NONE, False, True),            # data/moves.ts:1351 (secondary :1360-1363)
    "boneclub": (10, m.NONE, False, True),        # data/mods/gen7/moves.ts:51 (secondary data/moves.ts:1653-1656)
    "extrasensory": (10, m.NONE, False, True),    # data/mods/gen3/moves.ts:261 (secondary data/moves.ts:4995-4998)
    "hyperfang": (10, m.NONE, False, True),       # data/mods/gen7/moves.ts:456 (secondary data/moves.ts:9158-9161)
    "rollingkick": (30, m.NONE, False, True),     # data/mods/gen7/moves.ts:801 (secondary data/moves.ts:15360-15363)
    "stomp": (30, m.NONE, False, True),           # data/moves.ts:18039 (secondary :18048-18051)
    "twister": (20, m.NONE, False, True),         # data/moves.ts:20177 (secondary :20186-20189)
    # Gen 3 batch W05 (amendment): Twineedle, secondary {chance: 20, status: 'psn'} (data/moves.ts:20142-20158, secondary
    # :20153-20156), equal to multihit.SECONDARY_ROWS. Read once PER HIT by the W05 hit loop (transition.py); the step's
    # post-move secondaries.apply excludes W05 lanes, so it is never applied a second time.
    "twineedle": (20, m.PSN, False, False),
}

EXTRA_CHANCES = {"silverwind": 10, "ancientpower": 10, "mudshot": 100,
    # Fidelity patch B (apply_chance_effects): data/moves.ts secondary chances, no gen3-8 override.
    "irontail": 30, "steelwing": 10, "meteormash": 20, "signalbeam": 10,
    # Psybeam: data/moves.ts secondary {chance: 10, volatileStatus: 'confusion'}, no gen3-8 override; out of the April
    # pool, dealt by the December generator.
    "psybeam": 10,
    # Mechanics batch 1: data/moves.ts secondary chances, no gen3 override of the secondary.
    "mudslap": 100, "rocksmash": 50, "waterpulse": 20, "dynamicpunch": 100, "icywind": 100, "rocktomb": 100,
    # Gen 3 batch R1: D15 confusion (secondary {chance, volatileStatus: 'confusion'}).
    "confusion": 10,      # data/moves.ts:2746 (secondary :2755-2758)
    "dizzypunch": 20,     # data/mods/gen7/moves.ts:158 (secondary data/moves.ts:3811-3814)
    # Gen 3 batch R1: D16 target drop (secondary {chance, boosts}).
    "acid": 10,           # data/mods/gen3/moves.ts:10-18 (def -1)
    "aurorabeam": 10,     # data/moves.ts:811 (secondary :820-825, atk -1)
    "bubble": 10,         # data/mods/gen5/moves.ts:88 (secondary data/moves.ts:1885-1890, spe -1)
    "bubblebeam": 10,     # data/moves.ts:1895 (secondary :1904-1909, spe -1)
    "constrict": 10,      # data/mods/gen7/moves.ts:105 (secondary data/moves.ts:2773-2778, spe -1)
    "crushclaw": 50,      # data/moves.ts:3228 (secondary :3237-3242, def -1)
    "lusterpurge": 50,    # data/mods/gen8/moves.ts:394 (secondary data/moves.ts:10642-10647, spd -1)
    "mistball": 50,       # data/mods/gen8/moves.ts:516 (secondary data/moves.ts:12132-12137, spa -1)
    "muddywater": 30,     # data/mods/gen5/moves.ts:575 (secondary data/moves.ts:12417-12422, accuracy -1)
    "octazooka": 50,      # data/mods/gen8/moves.ts:541 (secondary data/moves.ts:12955-12960, accuracy -1)
    # Gen 3 batch R1: D17 self boost (secondary {chance, self: {boosts}}).
    "metalclaw": 10,      # data/moves.ts:11695 (secondary :11704-11711, self atk +1)
}

# Fidelity patch B. secondary.boosts on the target (data/moves.ts irontail: def -1), secondary.self.boosts
# on the user (steelwing: def +1; meteormash: atk +1, gen5's 100 BP/85% inherited), and secondary
# volatileStatus confusion (signalbeam; Bug is a Physical type in Gen 3, data/mods/gen3/scripts.ts:5-13; psybeam, the same
# one-entry secondary on a Special Psychic move).
# Stage order: atk def spa spd spe acc eva.
TARGET_DROPS = {"irontail": [0, -1, 0, 0, 0, 0, 0],
    # Mechanics batch 1: mudslap accuracy -1 (100%), rocksmash def -1 (50%).
    "mudslap": [0, 0, 0, 0, 0, -1, 0], "rocksmash": [0, -1, 0, 0, 0, 0, 0],
    # Gen 3 batch R1: D16 target drop, every non-Speed drop (sources at EXTRA_CHANCES above).
    "acid": [0, -1, 0, 0, 0, 0, 0],
    "aurorabeam": [-1, 0, 0, 0, 0, 0, 0],
    "crushclaw": [0, -1, 0, 0, 0, 0, 0],
    "lusterpurge": [0, 0, 0, -1, 0, 0, 0],
    "mistball": [0, 0, -1, 0, 0, 0, 0],
    "muddywater": [0, 0, 0, 0, 0, -1, 0],
    "octazooka": [0, 0, 0, 0, 0, -1, 0],
}
# Mud Shot's target Speed -1 path (apply()); Icy Wind and Rock Tomb carry the same one 100% entry (data/moves.ts).
SPEED_DROP_MOVES = ("mudshot", "icywind", "rocktomb",
    # Gen 3 batch R1: D16 speed-only drops (spe -1; sources at EXTRA_CHANCES above).
    "bubble",
    "bubblebeam",
    "constrict",
)
SELF_BOOSTS = {"steelwing": [0, 1, 0, 0, 0, 0, 0], "meteormash": [1, 0, 0, 0, 0, 0, 0],
    # Gen 3 batch R1: D17 self boost (source at EXTRA_CHANCES above).
    "metalclaw": [1, 0, 0, 0, 0, 0, 0],
}
CONFUSION_MOVES = ("signalbeam", "psybeam", "waterpulse", "dynamicpunch",
    # Gen 3 batch R1: D15 confusion (sources at EXTRA_CHANCES above).
    "confusion",
    "dizzypunch",
)
# Fidelity tier D: the 1/3 contact-status abilities besides Static (data/mods/gen3/abilities.ts poisonpoint 135-144,
# flamebody 21-30, overriding gen4's 3/10).
CONTACT_STATUS = {"poisonpoint": m.PSN, "flamebody": m.BRN}
# Effect Spore's sample(['slp', 'par', 'psn']) order (data/mods/gen3/abilities.ts effectspore 12-20).
EFFECT_SPORE_STATUS = (m.SLP, m.PAR, m.PSN)

# Gen 3 batch W04b: Safeguard and Mist outside the step (gpu_engine/side_conditions.py gates; the four BattleState leaves
# it names in STATE_FIELDS, read BY NAME). Simulator (Showdown 24c80eef):
# - Safeguard onSetStatus data/moves.ts:15598-15609 and onTryAddVolatile :15610-15617 block a major status and
#   confusion when there is an effect and a source and target !== source (no Gen 3 move infiltrates; the Yawn sleep is
#   exempt, :15600). Side handlers run for a Pokemon target (sim/battle.ts:1089,1106-1108). Every caller below has a
#   source Pokemon that is not the target: a move secondary (setStatus/addVolatile with the move as effect,
#   sim/battle-actions.ts:1283,1296), a contact ability (source.trySetStatus(status, holder),
#   data/mods/gen3/abilities.ts:44-62,173-182,222-231) or Synchronize (data/mods/gen4/abilities.ts:510-519: the
#   ability is the event effect, sim/battle.ts:917). Gen 3 inherits the gen4 Safeguard entry, which changes only its
#   residual order (data/mods/gen4/moves.ts:1174-1181).
# - Mist onTryBoost data/moves.ts:12093-12107 deletes every negative entry of a boost whose source is not the target,
#   after getCappedBoost (sim/battle.ts:2066-2068); the target's own ability guards run first at ordinary speed
#   (docs/gen3/WIRE-RULINGS.md M05.R1, M09b.R2). Secondary target drops reach it through sim/battle-actions.ts:1257
#   (boost(moveData.boosts, target, source, move, isSecondary)); self entries have target === source and pass.
# No gate below draws or skips a draw: the secondary roll (sim/battle-actions.ts:1403) and the contact abilities'
# randomChance / sample are drawn before the gate; the engine reads its fixed per-step columns as before.
SIDE_LEAVES = tuple(side_rules.STATE_FIELDS[field] for field in side_rules.SideCounters._fields)


def side_counters(state):
    """The four side counters read BY NAME (side_conditions.from_state), or None for the declared legacy layout.

    The legacy layout is a state carrying NONE of the four W04 leaves (a pre-W04 BattleState, or an authored fixture
    type built without them): it cannot represent a side condition, so nothing is gated. A state carrying some but
    not all four is refused with ValueError; one missing leaf is never read as "no condition"."""
    present = [hasattr(state, leaf) for leaf in SIDE_LEAVES]
    if all(present):
        return side_rules.from_state(state)
    if any(present):
        missing = [leaf for leaf, have in zip(SIDE_LEAVES, present) if not have]
        raise ValueError(f'partial Gen 3 side-condition layout: {missing} absent (all four leaves or none)')
    return None


def safeguard_blocks(state, target_side, effect_kind, *, volatile=False):
    """[B] bool: Safeguard on `target_side` blocks a foe-caused major status (status_gate) or, with volatile=True,
    a foe-caused confusion (volatile_gate). Every caller in this module has a source Pokemon other than the target,
    so other_mon is True on every lane. All False on the legacy layout."""
    lanes = state.hp.shape[0]
    counters = side_counters(state)
    if counters is None:
        return jnp.zeros(lanes, bool)
    gate = side_rules.volatile_gate if volatile else side_rules.status_gate
    return gate(counters, target_side, other_mon=jnp.ones(lanes, bool), effect_kind=effect_kind).blocked


def mist_boosts(state, target_side, requested, stages, effect_kind):
    """[B,K] int32: the target's stage change for a foe-caused boost `requested` (already past the target's ability
    guards), capped by getCappedBoost and with Mist's deleted negative entries set to 0 (side_conditions.mist_gate).
    On the legacy layout the capped boost alone. `stages` are the target's current stages, same columns."""
    counters = side_counters(state)
    if counters is None:
        return side_rules.capped_boost(requested, stages)
    lanes = state.hp.shape[0]
    return side_rules.mist_gate(counters, target_side, requested, target_stages=stages,
                                other_mon=jnp.ones(lanes, bool), effect_kind=effect_kind).boosts


def mist_blocks(state, target_side, stages, column, requested):
    """[B] bool: Mist on `target_side` deletes a foe-caused secondary -1 on stage `column` that `requested` [B] (past the
    ability guard) asks for; False where the stage is already at -6 (capped to 0, no activation)."""
    counters = side_counters(state)
    requested = jnp.asarray(requested, bool)
    if counters is None:
        return jnp.zeros_like(requested)
    delta = jnp.zeros_like(stages).at[:, column].set(jnp.where(requested, -1, 0))
    return side_rules.mist_gate(counters, target_side, delta, target_stages=stages,
                                other_mon=jnp.ones_like(requested), effect_kind=side_rules.EFFECT_MOVE_SECONDARY).activated


class SecondaryTable(NamedTuple):
    chance: jax.Array
    status: jax.Array
    spd_drop: jax.Array
    flinch: jax.Array
    grace: jax.Array
    dust: jax.Array
    clear_body: jax.Array
    inner_focus: jax.Array
    ability_immunity: jax.Array   # [A,7], selected status-admission abilities
    type_immunity: jax.Array
    contact: jax.Array           # [M], pinned catalog flag, not damage category
    static: jax.Array            # [A], Gen3 one-third contact paralysis
    speed_drop: jax.Array        # [M], selected target Speed secondary
    self_omni: jax.Array         # [M], five user stages; not target Dust/Sub gated
    synchronize: jax.Array       # [A], deterministic reflection of fresh status
    rough_skin: jax.Array        # [A], Gen3 deterministic contact HP damage
    color_change: jax.Array      # [A], original Gen3 inherited DamagingHit
    # Fidelity patch B (appended; every field above keeps its position and value).
    target_drops: jax.Array      # [M,7], secondary.boosts on the target (Iron Tail)
    self_boosts: jax.Array       # [M,7], secondary.self.boosts on the user (Steel Wing, Meteor Mash)
    confusion: jax.Array         # [M], secondary volatileStatus confusion (Signal Beam, Psybeam)
    own_tempo: jax.Array         # [A], onTryAddVolatile refuses confusion
    # Fidelity tier D (appended): the other contact-status abilities (data/mods/gen3/abilities.ts).
    contact_status: jax.Array    # [A], Poison Point psn / Flame Body brn at 1/3 (0: none; Static keeps `static`)
    effect_spore: jax.Array      # [A], Effect Spore: 1/10, then slp/par/psn uniformly
    # Mechanics batch 1 (appended, default None): the stages a foe-caused secondary drop loses to the target's ability
    # (effects.DROP_BLOCK: Clear Body and White Smoke every stage, Hyper Cutter Attack, Keen Eye accuracy).
    drop_block: jax.Array | None = None   # [A,7]


def from_metadata(metadata):
    vocab = metadata["vocabulary"]
    rows = [EFFECTS.get(name, (EXTRA_CHANCES.get(name, 0), m.NONE, False, False)) for name in vocab["moves"]]
    flags = lambda names: jnp.asarray([name in names for name in vocab["abilities"]])
    immunity = np.zeros((len(vocab["abilities"]), 7), bool)
    # Insomnia/Vital Spirit onSetStatus refuse slp (data/abilities.ts:2129-2135,
    # 5283-5289; gen3 inherits them): sleep moves fail with -immune [from] ability.
    blocked = {"limber": (m.PAR,), "magmaarmor": (m.FRZ,),
        "waterveil": (m.BRN,), "immunity": (m.PSN, m.TOX),
        "insomnia": (m.SLP,), "vitalspirit": (m.SLP,)}
    for index, name in enumerate(vocab["abilities"]):
        for status in blocked.get(name, ()): immunity[index, status] = True
    move_rows = metadata.get('moves')
    if move_rows is not None and len(move_rows) != len(vocab['moves']):
        raise ValueError('move metadata/vocabulary mismatch')
    contact = [bool(row and row.get('flags', {}).get('contact')) for row in move_rows] \
        if move_rows is not None else [False]*len(vocab['moves'])
    stages = lambda chosen: jnp.asarray([chosen.get(name, [0]*7) for name in vocab['moves']], jnp.int32).reshape(len(vocab['moves']), 7)
    return SecondaryTable(jnp.asarray([row[0] for row in rows], jnp.int32),
        jnp.asarray([row[1] for row in rows], jnp.int32),
        jnp.asarray([row[2] for row in rows]), jnp.asarray([row[3] for row in rows]),
        flags({"serenegrace"}), flags({"shielddust"}), flags({"clearbody", "whitesmoke"}),
        flags({"innerfocus"}), jnp.asarray(immunity), effects_from_metadata(metadata).status_immunity,
        jnp.asarray(contact), flags({'static'}),
        jnp.asarray([name in SPEED_DROP_MOVES for name in vocab['moves']]),
        jnp.asarray([name in {'silverwind', 'ancientpower'} for name in vocab['moves']]),
        flags({'synchronize'}),flags({'roughskin'}),flags({'colorchange'}),
        stages(TARGET_DROPS),stages(SELF_BOOSTS),
        jnp.asarray([name in CONFUSION_MOVES for name in vocab['moves']]),flags({'owntempo'}),
        jnp.asarray([CONTACT_STATUS.get(name, m.NONE) for name in vocab['abilities']], jnp.int32),
        flags({'effectspore'}),
        jnp.asarray([DROP_BLOCK.get(name, [False] * 7) for name in vocab['abilities']], bool).reshape(len(vocab['abilities']), 7))


def apply_color_change(state,side,move_type,table,*,eligible,_status_trace=None,_direct_hit_context=None,move=None,_device_public=None):
    """Original Gen3 DamagingHit, after secondaries and before recoil.

    The caller supplies positive literal target damage and the SAME resolved
    attack type (including Hidden Power). No additional chance is consumed.
    """
    rows=jnp.arange(state.hp.shape[0]);target=1-side;physical=state.active[rows,target]
    old=state.types[rows,target,physical];ability=state.ability[rows,target,physical]
    changes=(eligible & (state.hp[rows,target,physical]>0) & table.color_change[ability]
        & (move_type>0) & ~jnp.any(old==move_type[:,None],axis=1))
    pending=None
    if _status_trace is not None:
        from . import engine_color_change_callbacks as callbacks
        _status_trace,pending=callbacks.begin(_status_trace,state,side,move,move_type,
            _direct_hit_context,table,eligible=changes)
    new=jnp.stack((move_type,jnp.zeros_like(move_type)),axis=1)
    if _device_public is not None:_device_color_before=state
    state=state._replace(types=state.types.at[rows,target,physical].set(jnp.where(changes[:,None],new,old)))
    if _device_public is not None:device_public.color_change(_device_public,_device_color_before,state,target,changes)
    if _status_trace is not None:
        _status_trace=callbacks.finish(_status_trace,pending,state)
        return state,_status_trace
    return state


def synchronize_reflects(state, source, afflicted, status, table, *, applied):
    """(reflected status, [B] mask): after_status_event's Synchronize reflection of a fresh status onto its source.

    For Pursuit's intercept reveal masks (apply_contact's _reveal_masks). These statements are after_status_event's own,
    kept inline there (tests/test_gpu_engine_engine_item_callbacks.py certifies that function's AST against b8092a85);
    tests/test_gpu_engine_fidelity_tier_d.py pins the two copies equal."""
    rows=jnp.arange(state.hp.shape[0])
    own,target=state.active[rows,source],state.active[rows,afflicted]
    reflected=jnp.where(status==m.TOX,m.PSN,status)
    reflects=(jnp.asarray(applied) & (source!=afflicted)
        & table.synchronize[state.ability[rows,afflicted,target]]
        & ((status==m.PAR)|(status==m.BRN)|(status==m.PSN)|(status==m.TOX))
        & (state.hp[rows,source,own]>0) & (state.status[rows,source,own]==m.NONE)
        & status_allowed(table,reflected,state.types[rows,source,own],state.ability[rows,source,own])
        & ~safeguard_blocks(state,source,side_rules.EFFECT_SYNCHRONIZE))
    return reflected,reflects


def after_status_event(state, source, afflicted, status, table, *, applied, item_table=None, _status_trace=None, _device_public=None):
    """Gen3 AfterSetStatus: reflect first, then consume each event's Lum.

    The caller has just installed a fresh status and supplies that exact mask.
    Synchronize uses no new chance and bypasses the source's Substitute. Toxic
    reflects as ordinary poison; sleep/freeze and self-infliction do not reflect.
    Existing type/ability immunity and a living, unstatused source still apply.
    """
    rows=jnp.arange(state.hp.shape[0])
    own,target=state.active[rows,source],state.active[rows,afflicted]
    reflected=jnp.where(status==m.TOX,m.PSN,status)
    reflects=(jnp.asarray(applied) & (source!=afflicted)
        & table.synchronize[state.ability[rows,afflicted,target]]
        & ((status==m.PAR)|(status==m.BRN)|(status==m.PSN)|(status==m.TOX))
        & (state.hp[rows,source,own]>0) & (state.status[rows,source,own]==m.NONE)
        & status_allowed(table,reflected,state.types[rows,source,own],state.ability[rows,source,own])
        & ~safeguard_blocks(state,source,side_rules.EFFECT_SYNCHRONIZE))
    if _status_trace is not None:
        from . import engine_status_callbacks as callbacks
        _status_trace=callbacks.unknown(_status_trace,reflects)
        # W04b: a reflection Safeguard blocks prints -activate|SOURCE|move: Safeguard (data/moves.ts:15604), which no
        # owned event models: fail closed on every applied status whose source side holds Safeguard.
        _status_trace=callbacks.unknown(_status_trace,jnp.asarray(applied) & (source!=afflicted)
            & safeguard_blocks(state,source,side_rules.EFFECT_SYNCHRONIZE))
    updates={}
    for name,value in [('status',reflected),('status_counter',0),('sleep_skipped',0),('rest_origin',False)]:
        old=getattr(state,name)
        updates[name]=old.at[rows,source,own].set(jnp.where(reflects,value,old[rows,source,own]))
    state=state._replace(**updates)
    if _device_public is not None:
        device_public.reveal_ability(_device_public,state,afflicted,reflects)
        device_public.observe(_device_public,state,jnp.asarray(applied)|reflects)
    if item_table is not None:
        # A nested reflection finishes before the original holder's Lum event.
        # Cure now, before a later contact event can inflict/reflect again.
        for side,changed in ((source,reflects),(afflicted,jnp.asarray(applied))):
            active=state.active[rows,side]
            get=lambda a:a[rows,side,active]
            if _device_public is not None:_device_item_before=state
            old_item=get(state.item)
            result=consume_lum(item_table,old_item,get(state.status),get(state.status_counter),
                get(state.confusion_counter),get(state.hp),eligible=changed)
            consumed=result.item!=old_item
            if _status_trace is not None:
                from . import engine_item_callbacks as item_callbacks
                _status_trace=item_callbacks.lum_consumed(_status_trace,side,active,old_item,
                    get(state.status),result.status,
                    (get(state.confusion_counter)>0) & (result.confusion==0),eligible=consumed)
            updates={}
            for name,value in zip(('item','status','status_counter','confusion_counter'),result):
                updates[name]=getattr(state,name).at[rows,side,active].set(value)
            # Gen 3 batch W24 (reviewer ruling, the eighth eat site): this nested Lum eat sets lastItem in the same
            # transition, from THIS iteration's own pre-write item and consumed mask.
            updates['last_item']=record_at(state.last_item,side,old_item,consumed=consumed)
            for name in ('sleep_skipped','rest_origin'):
                old=getattr(state,name)
                updates[name]=old.at[rows,side,active].set(jnp.where(consumed,jnp.zeros_like(get(old)),get(old)))
            state=state._replace(**updates)
            if _device_public is not None:device_public.item_changes(_device_public,_device_item_before,state,changed)
    if _status_trace is not None:return state,_status_trace
    return state


def apply_contact(state, side, move, roll, table, *, eligible, item_table=None, _status_trace=None,
                  _rough_skin_context=None, _rough_skin_capture=None, _device_public=None, sleep_roll=None,
                  _reveal_masks=False, infatuation_table=None):
    """Gen3 contact onDamagingHit abilities (Static, Poison Point, Flame Body, Effect Spore, Rough Skin), before Lum/recoil.

    The existing uniform [0,60) auxiliary draw (the attacker's phazing[s]) gives Static's, Poison Point's and Flame
    Body's randomChance(1, 3) exactly as roll < 20 (data/mods/gen3/abilities.ts static, poisonpoint, flamebody).
    Fidelity tier D: Effect Spore's randomChance(1, 10) is roll < 6 and its following sample(['slp', 'par', 'psn'])
    is that list's [roll // 2]: 2/60 = 1/30 each, the exact joint law of the two calls (the sample runs only after
    the chance passed). The roll is shared with phazing only across mutually exclusive dispatched moves: the pinned
    Gen3 Roar/Whirlwind have no contact flag. A source plan rejects a table claiming both consumers for one move,
    and one claiming a multi-hit contact move (one roll per action cannot serve one DamagingHit per hit; the Gen 3
    pool's only multi-hit move, Bonemerang, is not contact). Saved phazing draws already survive interrupted turns.
    No percentile approximation or extra key draw.

    Each ability calls source.trySetStatus(status, holder): an attacker at 0 HP or already statused is untouched
    (setStatus: a same status returns false, trySetStatus passes the existing one), then runStatusImmunity (Poison and
    Steel against psn, Fire against brn; Gen 3 has no par type immunity) and the SetStatus event (Limber, Immunity,
    Water Veil, Insomnia, Vital Spirit: ability_immunity; Sleep Clause Mod against a foe-made sleep while another
    living member of the attacker's side sleeps from a foe, data/rulesets.ts sleepclausemod). The Effect Spore sleep's
    slp onStart (data/mods/gen3/conditions.ts) rolls random(2, 6): `sleep_roll` is the attacker's effect[s][2]
    (2 + draw), Yawn's residual column. A Yawn sleep of that side reads it again in the same step only if this sleep
    was cured at once (a Lum Berry; the slept mon is that side's only active between its action and the residual, and a
    still-asleep holder's yawn finds it statused): the cure discards the first value, so the step's law stays exact.
    psn/brn/par print -status|ATTACKER|X|[from] ability: NAME|[of] HOLDER (data/conditions.ts), which reveals the
    holder's ability; Gen 3's slp onStart prints a plain -status|ATTACKER|slp (no [from]), which reveals nothing.

    Caller excludes original Substitute damage (even if it broke), misses,
    immunity, Protect and zero damage. A KO of the ability holder still triggers;
    a fainted attacking source cannot receive status. Shield Dust and Serene
    Grace do not affect this ability event; the attacker's own Substitute does not either.

    _reveal_masks (Pursuit's intercept, which runs without device hooks): also return the [B] masks of the public
    ability reveals this event's lines make, (the holder's: a -status [from] ability [of] HOLDER or a Rough Skin -damage
    line; the attacker's: Synchronize reflecting it), for the caller's device pass.
    """
    if sleep_roll is None:
        raise ValueError('sleep_roll required: the attacker\'s effect[s][2] (an Effect Spore sleep\'s 2+draw)')
    from .effects import sleep_clause_blocked
    rows = jnp.arange(state.hp.shape[0]); foe = 1-side
    own, target = state.active[rows, side], state.active[rows, foe]
    ability = state.ability[rows, side, own]
    holder = state.ability[rows, foe, target]
    roll = jnp.asarray(roll)
    attracted=jnp.zeros_like(jnp.asarray(eligible),dtype=jnp.bool_)
    if infatuation_table is not None:
        from . import infatuation
        state,attracted=infatuation.apply(state,side,infatuation_table,
            eligible=jnp.asarray(eligible) & table.contact[move]
                & infatuation_table.cute_charm[holder] & (roll<20))
        if _device_public is not None:device_public.reveal_ability(_device_public,state,foe,attracted)
        if _status_trace is not None:
            from . import engine_status_callbacks as callbacks
            _status_trace=callbacks.unknown(_status_trace,attracted)
    spore = table.effect_spore[holder]
    status = jnp.where(table.static[holder], m.PAR, table.contact_status[holder])
    status = jnp.where(spore, jnp.asarray(EFFECT_SPORE_STATUS, jnp.int32)[jnp.clip(roll // 2, 0, 2)], status)
    rolled = jnp.where(spore, roll < 6, roll < 20) & (status != m.NONE)
    # W04b: Safeguard on the RECEIVING side (the attacker's) blocks the holder's status silently (an ability is neither
    # a move nor Synchronize, data/moves.ts:15604): no write, no -status [from] ability line (so no holder reveal), no
    # Synchronize reflection and no Lum event below. The rolls were already drawn (randomChance / sample first).
    _safeguarded = safeguard_blocks(state, side, side_rules.EFFECT_ABILITY)
    # Gen 3 batch W06 (M03.R4, contract C5): Uproar's onAnySetStatus fails every sleep while either active holds uproar
    # (data/moves.ts:20260-20269), so an Effect Spore sleep is never written here: no status, no sleep counter, and no
    # after-status event (so no Chesto / Lum Berry is consumed by a blocked sleep). The roll was already drawn either way.
    # Every caller is gated: the single-hit contact site, each W05 multi-hit contact event and Pursuit's intercept.
    from . import locked_moves as locks
    from .state import active_lock
    _uproar = (status == m.SLP) & locks.sleep_blocked(locks.holds_uproar(active_lock(state)))
    proc =(jnp.asarray(eligible) & table.contact[move] & rolled
        & (state.hp[rows, side, own] > 0) & (state.status[rows, side, own] == m.NONE)
        & status_allowed(table, status, state.types[rows, side, own], ability)
        & ~((status == m.SLP) & sleep_clause_blocked(state, side))
        & ~_safeguarded & ~_uproar)
    slept = proc & (status == m.SLP)
    if _status_trace is not None:
        from . import engine_status_callbacks as callbacks
        _status_trace=callbacks.unknown(_status_trace,proc)
        # W04b: the blocked attempt has no owned event; fail closed on it.
        _status_trace=callbacks.unknown(_status_trace,jnp.asarray(eligible) & table.contact[move] & rolled & _safeguarded)
        # W06: the Uproar -fail line has no owned event either; fail closed on it.
        _status_trace=callbacks.unknown(_status_trace,jnp.asarray(eligible) & table.contact[move] & rolled & _uproar)
    state=state._replace(
        status=state.status.at[rows, side, own].set(jnp.where(proc, status, state.status[rows, side, own])),
        status_counter=state.status_counter.at[rows, side, own].set(
            jnp.where(proc, jnp.where(slept, 2 + jnp.asarray(sleep_roll, jnp.int32), 0),
                state.status_counter[rows, side, own])),
        sleep_skipped=state.sleep_skipped.at[rows, side, own].set(
            jnp.where(slept, 0, state.sleep_skipped[rows, side, own])),
        rest_origin=state.rest_origin.at[rows, side, own].set(
            state.rest_origin[rows, side, own] & ~slept))
    if _device_public is not None:
        device_public.reveal_ability(_device_public,state,foe,proc & ~slept)
        device_public.observe(_device_public,state,proc)
    if _reveal_masks:
        holder_reveal=(proc & ~slept) | attracted
        _,attacker_reveal=synchronize_reflects(state,foe,side,status,table,applied=proc)
    if _status_trace is not None:
        state,_status_trace=after_status_event(state,foe,side,status,table,
            applied=proc,item_table=item_table,_status_trace=_status_trace,_device_public=_device_public)
    else:
        state=after_status_event(state,foe,side,status,table,
            applied=proc,item_table=item_table,_device_public=_device_public)
    # Original Gen3 roughskin.onDamagingHit: Battle.damage floors and clamps
    # baseMaxhp/16 to at least one, capped by living source HP. No RNG draw.
    rough=(jnp.asarray(eligible)&table.contact[move]
        &table.rough_skin[state.ability[rows,foe,target]]&(state.hp[rows,side,own]>0))
    if _device_public is not None:device_public.reveal_ability(_device_public,state,foe,rough)
    old_hp=state.hp[rows,side,own]
    if _status_trace is not None:
        from . import engine_rough_skin_callbacks as rough_callbacks
        _status_trace,pending=rough_callbacks.begin(_status_trace,_rough_skin_context,
            _rough_skin_capture,state,side,move,table,requested=rough)
    hp=jnp.maximum(0,old_hp-jnp.maximum(1,state.max_hp[rows,side,own]//16))
    state=state._replace(hp=state.hp.at[rows,side,own].set(jnp.where(rough,hp,old_hp)))
    # W05 amendment F2: Rough Skin's |-damage|ATTACKER|...|[from] ability: Rough Skin|[of] HOLDER is an actual
    # action-phase HP line (src/pokezero/belief.py:2677-2680 classifies it as a snapshot update): notify the negative-item
    # updater at this cutpoint (engine_device_negative_items.hp_line), then observe. Every caller with device hooks (the
    # single-hit post-move contact and each W05 hit) goes through here; Pursuit's intercept passes no _device_public
    # (its own no-hook route, _reveal_masks) and keeps its separate public replay.
    if _device_public is not None:
        device_public.hp_line(
            _device_public, state, side, rough,
            source_class=device_public.HP_ACTION,
        )
    if _status_trace is not None:
        _status_trace=rough_callbacks.record(_status_trace,pending,state)
        return state,_status_trace
    if _reveal_masks:
        return state,holder_reveal | rough,attacker_reveal
    return state


def status_allowed(table, status, types, ability, *, effective_weather=0):
    immune = jnp.any(table.type_immunity[status[:, None], types], axis=1)
    immune |= table.ability_immunity[ability, status]
    immune |= (status == m.FRZ) & (jnp.asarray(effective_weather) == SUN)
    return ~immune


def apply(state, side, move, roll, table, *, eligible, effective_weather=0, substitute_hit=False,
          item_table=None, _status_trace=None, _secondary_status_context=None, _device_public=None,
          random_power_table=None, random_power_draw=None):
    """`random_power_table` / `random_power_draw` (Gen 3 batch W15, M11c.R1 / R4): Tri Attack's secondary {chance: 20,
    onHit: sample(['brn', 'par', 'frz']) then target.trySetStatus} (data/moves.ts:19861-19867). Its chance is 20
    (random_power.secondary_chance) on the same [0,100) roll, doubled by Serene Grace here as for every row; its status is
    random_power.secondary_status of the acting side's random_power draw (v % 3), read only for the choice, so the choice
    is never the chance roll. Whether the status lands is this function's existing law, unchanged (Shield Dust,
    Substitute, a fainted target, an existing status, type / ability / sun immunity, Safeguard, Synchronize, Lum). With
    no table (the default) every row keeps its static chance and status, so no other row changes."""
    if (random_power_table is None) != (random_power_draw is None):
        raise ValueError('random_power_table and random_power_draw go together (Tri Attack, gen 3 batch W15)')
    rows = jnp.arange(state.hp.shape[0]); foe = 1 - side
    own, target = state.active[rows, side], state.active[rows, foe]
    get = lambda value: value[rows, foe, target]
    ability = get(state.ability)
    base_chance = table.chance[move]
    status = table.status[move]
    if random_power_table is not None:
        base_chance = random_power.secondary_chance(random_power_table, move, base_chance)
        status = random_power.secondary_status(random_power_table, move, random_power_draw, status)
    chance = base_chance * jnp.where(table.grace[state.ability[rows, side, own]], 2, 1)
    trigger = jnp.asarray(eligible) & (jnp.asarray(roll) < chance)
    proc = (trigger & (get(state.hp) > 0) & ~table.dust[ability]
        & ~jnp.asarray(substitute_hit))
    # W04b: Safeguard on the target's side blocks the secondary status silently (the move has secondaries,
    # data/moves.ts:15604), before the write, the Synchronize reflection and the Lum event (after_status_event below).
    _safeguarded = proc & (status != m.NONE) & safeguard_blocks(state, foe, side_rules.EFFECT_MOVE_SECONDARY)
    changes = (proc & (status != m.NONE) & (get(state.status) == m.NONE)
        & status_allowed(table, status, get(state.types), ability, effective_weather=effective_weather)
        & ~_safeguarded)
    if _status_trace is not None:
        from . import engine_status_callbacks as callbacks
        # W04b: the blocked secondary has no owned event; fail closed on it.
        _status_trace=callbacks.unknown(_status_trace,_safeguarded)
        if random_power_table is not None:
            # W15: the secondary-status observers read the static SecondaryTable status; Tri Attack's drawn status has no
            # owned event there, so fail closed on every Tri Attack whose 20% secondary passed (landed or blocked).
            _status_trace=callbacks.unknown(_status_trace,proc & random_power_table.tri_attack[move])
        if _secondary_status_context is not None:
            from . import engine_secondary_status_callbacks as secondary_status
            _secondary_write=secondary_status.Write(jnp.asarray(eligible),trigger,proc,changes,get(state.hp)>0,
                jnp.broadcast_to(jnp.asarray(substitute_hit),(state.hp.shape[0],)),table.dust[ability],
                get(state.status),get(state.status),get(state.status_counter),get(state.status_counter),
                state.ability[rows,side,own],ability,get(state.item))
            _status_trace,_secondary_ticket=secondary_status.begin(_status_trace,
                _secondary_status_context,table,side,own,target,move,_secondary_write)
        else:
            _status_trace=callbacks.unknown(_status_trace,changes)
        from . import engine_kernel_frame_risk as kernel_risks
    boosts = get(state.boosts)
    drops = proc & table.spd_drop[move] & ~table.clear_body[ability]
    if _status_trace is not None:
        _status_trace=kernel_risks.branch_on_tape(_status_trace,kernel_risks.Branch.SECONDARY_STATS,
            proc & table.spd_drop[move],active=jnp.asarray(eligible))
    # W04b: Mist on the target's side deletes the capped SpD -1 left by Clear Body / White Smoke (silent: secondaries).
    drops = drops & ~mist_blocks(state, foe, boosts, 3, drops)
    boosts = boosts.at[:, 3].set(jnp.where(drops, jnp.maximum(-6, boosts[:, 3] - 1), boosts[:, 3]))
    speed = proc & table.speed_drop[move] & ~table.clear_body[ability]
    if _status_trace is not None:
        _status_trace=kernel_risks.branch_on_tape(_status_trace,kernel_risks.Branch.SECONDARY_STATS,
            proc & table.speed_drop[move],active=jnp.asarray(eligible))
    # W04b: the same for the Speed -1 (Mud Shot, Icy Wind, Rock Tomb, Bubble, Bubble Beam, Constrict).
    speed = speed & ~mist_blocks(state, foe, boosts, 4, speed)
    boosts = boosts.at[:, 4].set(jnp.where(speed, jnp.maximum(-6, boosts[:, 4] - 1), boosts[:, 4]))
    self_proc = trigger & table.self_omni[move] & (state.hp[rows, side, own] > 0)
    if _status_trace is not None:
        _status_trace=kernel_risks.branch_on_tape(_status_trace,kernel_risks.Branch.SECONDARY_STATS,
            self_proc,active=jnp.asarray(eligible))
    own_boosts = state.boosts[rows, side, own]
    own_boosts = own_boosts.at[:, :5].set(jnp.where(self_proc[:, None],
        jnp.clip(own_boosts[:, :5] + 1, -6, 6), own_boosts[:, :5]))
    flinch = (proc & table.flinch[move] & ~table.inner_focus[ability]
        & ((get(state.volatile) & FOCUS_PUNCH)==0))
    if _status_trace is not None:
        _status_trace=kernel_risks.branch_on_tape(_status_trace,kernel_risks.Branch.SECONDARY_FLINCH,
            proc & table.flinch[move],active=jnp.asarray(eligible))
    state=state._replace(
        status=state.status.at[rows, foe, target].set(jnp.where(changes, status, get(state.status))),
        status_counter=state.status_counter.at[rows, foe, target].set(
            jnp.where(changes, 0, get(state.status_counter))),
        boosts=state.boosts.at[rows, foe, target].set(boosts).at[rows, side, own].set(own_boosts),
        volatile=state.volatile.at[rows, foe, target].set(
            get(state.volatile) | jnp.where(flinch, jnp.uint32(FLINCH), jnp.uint32(0))))
    if _device_public is not None:device_public.observe(_device_public,state,jnp.asarray(eligible))
    if _status_trace is not None:
        if _secondary_status_context is not None:
            _secondary_write=_secondary_write._replace(new_status=state.status[rows,foe,target],
                new_counter=state.status_counter[rows,foe,target])
            _status_trace=secondary_status.finish(_status_trace,_secondary_ticket,side,own,target,move,
                _secondary_write,_secondary_status_context,table)
        return after_status_event(state,side,foe,status,table,applied=changes,item_table=item_table,_status_trace=_status_trace,_device_public=_device_public)
    return after_status_event(state,side,foe,status,table,applied=changes,item_table=item_table,_device_public=_device_public)


def apply_chance_effects(state, side, move, roll, duration_roll, table, *, eligible, substitute_hit=False,
                         _device_public=None):
    """Fidelity patch B: Iron Tail, Steel Wing, Meteor Mash and Signal Beam's chance secondaries (and Psybeam's, the same
    10% confusion entry as Signal Beam's; every rule below that names Signal Beam applies to it unchanged).

    Called right after apply() (whose AST-pinned call is unchanged) with the same eligibility (a hit
    that was not missed, protected or type-immune) and the same side's [0,100) roll: each of these
    moves has ONE secondary entry, and secondaries() (sim/battle-actions.ts:1357-1373) rolls
    random(100) once per entry, so the shared draw maps one to one. Serene Grace doubles the chance
    (gen4 abilities.ts onModifyMove, inherited by Gen 3). No chance is drawn here: the confusion
    duration reads the caller's duration roll, the attacker's draws[s][7] (2+d), which Signal Beam
    never shares with a primary sleep or Encore. Headbutt and Needle Arm flinch through apply().

    Target entries (Iron Tail's Def -1, Signal Beam's confusion) need a living target that is not
    behind the Substitute this hit met (spreadMoveHit nulls that target before secondaries) and has
    no Shield Dust (onModifySecondaries keeps only self entries). Iron Tail's drop goes through
    boost(): capped at -6 (a no-op), Clear Body and White Smoke delete it with no line because the
    effect carries secondaries (data/abilities.ts:513-531, 5434-5452); Hyper Cutter and Keen Eye
    guard stats no row here lowers. Signal Beam's addVolatile('confusion') fails silently on an
    already confused target (no onRestart) and on Own Tempo (onTryAddVolatile returns null; its onHit
    -immune line needs a primary volatileStatus); otherwise it starts at random(2,6), 2..5
    (data/conditions.ts:165-174).

    Self entries (Steel Wing's Def +1, Meteor Mash's Atk +1) survive Shield Dust, the Substitute and a
    target KO (selfDrops moves the user itself) and need only a living user; +6 is a no-op, and the
    user's own Clear Body never blocks its own boost (source === target).

    Returns the state and the [B] mask of attempted writes (for the lifecycle trace's refusal).
    """
    rows = jnp.arange(state.hp.shape[0]); foe = 1 - side
    own, target = state.active[rows, side], state.active[rows, foe]
    get = lambda value: value[rows, foe, target]
    ability = get(state.ability)
    chance = table.chance[move] * jnp.where(table.grace[state.ability[rows, side, own]], 2, 1)
    trigger = jnp.asarray(eligible) & (jnp.asarray(roll) < chance)
    proc = (trigger & (get(state.hp) > 0) & ~table.dust[ability]
        & ~jnp.asarray(substitute_hit))
    drop = table.target_drops[move]
    dropped = proc & jnp.any(drop != 0, axis=1)
    old = get(state.boosts)
    blocked = table.clear_body[ability][:, None] if table.drop_block is None else table.drop_block[ability]
    # W04b: what the ability guard leaves goes through getCappedBoost then Mist on the target's side (silent:
    # secondaries); without Mist this is the former clip(old + requested, -6, 6) on every lane.
    lowered = old + mist_boosts(state, foe, jnp.where(blocked & (drop < 0), 0, drop), old,
                                side_rules.EFFECT_MOVE_SECONDARY)
    raise_ = table.self_boosts[move]
    raised = trigger & jnp.any(raise_ != 0, axis=1) & (state.hp[rows, side, own] > 0)
    own_old = state.boosts[rows, side, own]
    confusing = proc & table.confusion[move]
    # W04b: Safeguard on the target's side blocks the secondary confusion silently (onTryAddVolatile,
    # data/moves.ts:15610-15617), so the confusion condition's onStart never draws random(2, 6) (data/conditions.ts:174):
    # the same skipped duration as Own Tempo or an already confused target.
    confused = (confusing & ~table.own_tempo[ability] & (get(state.confusion_counter) == 0)
        & ~safeguard_blocks(state, foe, side_rules.EFFECT_MOVE_SECONDARY, volatile=True))
    state = state._replace(
        boosts=state.boosts.at[rows, foe, target].set(jnp.where(dropped[:, None], lowered, old))
            .at[rows, side, own].set(jnp.where(raised[:, None], jnp.clip(own_old + raise_, -6, 6), own_old)),
        confusion_counter=state.confusion_counter.at[rows, foe, target].set(
            jnp.where(confused, 2 + jnp.asarray(duration_roll, jnp.int32), get(state.confusion_counter))))
    attempted = dropped | raised | confusing
    # Publish the stages (the confusion bag is public_move_state's, at the end of the move).
    if _device_public is not None:device_public.observe(_device_public, state, attempted)
    return state, attempted
