"""Gen 3 damage-calculator input layer (V2 next-run recipe item 3, feature set v1).

The layer is a pure function of the V2 public observation tensors (``categorical_ids`` [B,29,41] and
``numeric_features`` [B,29,132]) plus static tables built once from the category vocabulary and the gen3
dex. It returns per-token features [B,29,K] that a model adds to each token embedding through a
``Linear(K -> width)`` (``calc_projection``).

One implementation, three array backends: ``NumpyOps`` (host smoke tests), ``TorchOps`` (the learner)
and ``JaxOps`` (actor, collector, archive and search). The integer damage chain is exact int32
arithmetic in every backend; probabilities and fractions are float32. ``reference_*`` below is an
independent scalar path (Python decode + ``gen3_damage.gen3_damage_rolls`` + a brute-force outcome
enumeration) used by the parity gates.

Reachability (every input is checked against data/random-battles/gen3/sets.json and teams.ts):
screens, hail, Safeguard/Mist, 2-5 hit moves and OHKO moves have 0 carriers and are not modelled.
Bonemerang is the pool's only multi-hit move (2 hits). See ``REACHABILITY`` for the per-item record.
"""
from __future__ import annotations

import hashlib
import json
import math
import sys

import numpy as np

VERSION = 'pokezero.damage_calc.v1'

# ----------------------------------------------------------------------------------------------------------------------
# Static vocabularies (indices are table codes)

TYPE_NAMES = ('normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
              'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel')
TY = {name: i for i, name in enumerate(TYPE_NAMES)}
STATUS_NAMES = ('none', 'par', 'brn', 'psn', 'tox', 'slp', 'frz')
ST = {name: i for i, name in enumerate(STATUS_NAMES)}
# Hail has no gen3 randbats source (no carrier of the move, no ability) and is not modelled.
WEATHER_NAMES = ('', 'raindance', 'sunnyday', 'sandstorm')
WX = {name: i for i, name in enumerate(WEATHER_NAMES)}
ABILITIES = ('', 'guts', 'hustle', 'hugepower', 'purepower', 'plus', 'minus', 'overgrow', 'blaze', 'torrent', 'swarm',
             'thickfat', 'marvelscale', 'cloudnine', 'airlock', 'levitate', 'flashfire', 'voltabsorb', 'waterabsorb',
             'wonderguard', 'swiftswim', 'chlorophyll', 'battlearmor', 'shellarmor', 'compoundeyes', 'sandveil',
             'stickyhold')
AB = {name: i for i, name in enumerate(ABILITIES)}
ITEMS = ('', 'choiceband', 'thickclub', 'lightball', 'souldew', 'typeboost', 'pinchberry', 'leftovers', 'stick')
IT = {name: i for i, name in enumerate(ITEMS)}
PINCH_TYPES = {'overgrow': 'grass', 'blaze': 'fire', 'torrent': 'water', 'swarm': 'bug'}
IMMUNE_ABILITY_TYPE = {'levitate': 'ground', 'flashfire': 'fire', 'voltabsorb': 'electric', 'waterabsorb': 'water'}
DEF_MOD_ABILITIES = frozenset({'levitate', 'flashfire', 'voltabsorb', 'waterabsorb', 'wonderguard', 'thickfat',
                               'marvelscale'})
OFF_MOD_ABILITIES = frozenset({'hugepower', 'purepower', 'guts', 'hustle', 'overgrow', 'blaze', 'torrent', 'swarm'})
OFF_MOD_ITEMS = frozenset({'choiceband', 'thickclub', 'lightball', 'souldew', 'silkscarf', 'twistedspoon'})
# gen3 1.1x type-boost items reachable in randbats (teams.ts getItem): Linoone Silk Scarf, Unown Twisted Spoon.
TYPE_BOOST_ITEMS = {'silkscarf': 'normal', 'twistedspoon': 'psychic', 'blackbelt': 'fighting', 'sharpbeak': 'flying',
                    'poisonbarb': 'poison', 'softsand': 'ground', 'hardstone': 'rock', 'silverpowder': 'bug',
                    'spelltag': 'ghost', 'metalcoat': 'steel', 'charcoal': 'fire', 'mysticwater': 'water',
                    'miracleseed': 'grass', 'magnet': 'electric', 'nevermeltice': 'ice', 'dragonfang': 'dragon',
                    'blackglasses': 'dark'}
PINCH_BERRIES = frozenset({'salacberry', 'petayaberry', 'liechiberry'})
TWO_HIT = frozenset({'bonemerang', 'doublekick', 'twineedle'})
NOT_COMPUTED = frozenset({
    'counter', 'mirrorcoat', 'seismictoss', 'nightshade', 'dragonrage', 'sonicboom', 'superfang', 'psywave',
    'endeavor', 'bide', 'fissure', 'horndrill', 'guillotine', 'sheercold', 'eruption', 'waterspout', 'magnitude',
    'present', 'lowkick', 'triplekick', 'spitup', 'beatup', 'weatherball', 'rollout', 'iceball', 'furycutter',
    'revenge', 'smellingsalts', 'frustration', 'futuresight', 'doomdesire', 'struggle', 'recharge', 'falseswipe',
    # 2-5 hit moves (unreachable in gen3 randbats; never a wrong number if the pool drifts)
    'doubleslap', 'cometpunch', 'furyattack', 'furyswipes', 'pinmissile', 'spikecannon', 'barrage', 'bonerush',
    'armthrust', 'bulletseed', 'iciclespear', 'rockblast'})
# KO within 2/3 uses is not defined for these: the user faints (Explosion/Self-Destruct), the use is two hits
# (Bonemerang), or the move adds its own partial-trap residual (Wrap).
KO_N_EXCLUDED = frozenset({'explosion', 'selfdestruct', 'bonemerang', 'wrap'})
SPECIAL_MOVES = {'return': 1, 'flail': 2, 'reversal': 2, 'solarbeam': 3, 'facade': 4, 'explosion': 5,
                 'selfdestruct': 5, 'hyperbeam': 6, 'knockoff': 7, 'thunder': 8}
RETURN_BASE_POWER = 102
# Accuracy-true damaging moves (the dex payload maps true to 100); the reachable ones are aerialace and magicalleaf.
ALWAYS_HIT = frozenset({'aerialace', 'magicalleaf', 'swift', 'shockwave', 'faintattack', 'shadowpunch', 'vitalthrow'})
# The twelve Gen 3 critRatio 2 moves (gpu_engine/critical.py HIGH_CRIT). Gen 3 batch W18 (PROVISIONAL): Razor Wind
# (data/moves.ts:14806, critRatio 2) was omitted here; it is now included, so a computed Razor Wind row reads stage 2.
HIGH_CRIT = frozenset({'crosschop', 'leafblade', 'razorleaf', 'slash', 'karatechop', 'crabhammer', 'aeroblast',
                       'skyattack', 'blazekick', 'poisontail', 'aircutter', 'razorwind'})
# Self-drops that change the next use's damage: (stat 1=atk 2=spa, stages per use).
SELF_DROP = {'overheat': (2, 2), 'psychoboost': (2, 2), 'superpower': (1, 1)}
SPECIES_SPECIAL = {'marowak': 1, 'cubone': 1, 'pikachu': 2, 'latias': 3, 'latios': 3, 'farfetchd': 4}
HP_IVS_ORDER = ('hp', 'atk', 'def', 'spa', 'spd', 'spe')

# Fixed-point factors (Battle.chainModify: trunc(factor * 4096)).
Q_HALF, Q_1_5, Q_2, Q_1_1 = 2048, 6144, 8192, 4505
Q_HUSTLE_ACC = 3277        # mods/gen3/abilities.ts hustle: chainModify([3277, 4096])
Q_COMPOUND_EYES = 5324     # mods/gen4 (inherited): chainModify(1.3)
Q_SAND_VEIL = 3276         # mods/gen4 (inherited): chainModify(0.8)
CRIT_PROBABILITY = (0.0, 1 / 16, 1 / 8, 1 / 4, 1 / 3, 1 / 2)
CRIT_PROBABILITY_F32 = tuple(float(np.float32(p)) for p in CRIT_PROBABILITY)   # the float32 values the backends use

# ----------------------------------------------------------------------------------------------------------------------
# Observation layout (v4/v5 public layout; verified against pokezero.showdown by check_layout)

LAYOUT = dict(HP_FRACTION=0, ACTIVE=1, PRESENT=3, LEVEL=4, BOOST=(12, 13, 14, 15, 16), TOXIC_STAGE=17,
              ACTUAL=(18, 19, 20, 21, 22, 23), REVEALED_ABILITY=48, REVEALED_ITEM=49, PP_VALID=79,
              CAT_STATUS=1, CAT_TYPE=(4, 5), CAT_ABILITY=9, CAT_ITEM=11, CAT_MOVE=17, VOLATILE=(33, 34, 35, 36, 37, 38),
              FIELD_WEATHER=1)


def check_layout():
    """Raise unless LAYOUT equals the encoder's own v4 column constants."""
    from pokezero import showdown as s
    v4 = s.v4_numeric_index
    expected = dict(
        HP_FRACTION=v4(s.NUMERIC_HP_FRACTION), ACTIVE=v4(s.NUMERIC_ACTIVE), PRESENT=v4(s.NUMERIC_PRESENT),
        LEVEL=v4(s.NUMERIC_LEVEL),
        BOOST=tuple(v4(getattr(s, 'NUMERIC_BOOST_' + k)) for k in ('ATK', 'DEF', 'SPA', 'SPD', 'SPE')),
        TOXIC_STAGE=v4(s.NUMERIC_TOXIC_STAGE),
        ACTUAL=tuple(v4(getattr(s, 'NUMERIC_ACTUAL_' + k)) for k in ('HP', 'ATK', 'DEF', 'SPA', 'SPD', 'SPE')),
        REVEALED_ABILITY=v4(s.NUMERIC_REVEALED_ABILITY), REVEALED_ITEM=v4(s.NUMERIC_REVEALED_ITEM),
        PP_VALID=v4(s.NUMERIC_OPP_MOVE_PP_VALID_OFFSET), CAT_STATUS=s.CATEGORY_SECONDARY,
        CAT_TYPE=(s.CATEGORY_TYPE_1, s.CATEGORY_TYPE_2), CAT_ABILITY=s.CATEGORY_BELIEF_ABILITY_OFFSET,
        CAT_ITEM=s.CATEGORY_BELIEF_ITEM_OFFSET, CAT_MOVE=s.CATEGORY_BELIEF_MOVE_OFFSET,
        VOLATILE=tuple(range(s.CATEGORY_VOLATILE_OFFSET, s.CATEGORY_VOLATILE_OFFSET + 6)),
        FIELD_WEATHER=s.CATEGORY_SECONDARY)
    if any(v4(s.NUMERIC_OPP_MOVE_PP_VALID_OFFSET + k) != expected['PP_VALID'] + k for k in range(16)):
        raise ValueError('PP-valid columns are not contiguous in the v4 layout')
    if expected != LAYOUT:
        raise ValueError(f'damage-calc LAYOUT differs from the encoder: {expected} != {LAYOUT}')
    return expected


# ----------------------------------------------------------------------------------------------------------------------
# Feature columns (K = 67), one contiguous block per group. Group A on the move tokens 13-16 (my move vs the
# opponent active), B on the switch tokens 17-21 (that switch-in vs the opponent active), C on both active tokens,
# D on the present opponent bench tokens. Tokens outside a group carry zeros in its block.

A_COLUMNS = (
    'A_computed', 'A_log2_eff', 'A_immune', 'A_stab', 'A_min_frac', 'A_max_frac', 'A_guaranteed_ko', 'A_possible_ko',
    'A_hits_to_ko', 'A_def_mod_possible', 'A_accuracy', 'A_crit_chance', 'A_ko1', 'A_ko_n_computed', 'A_ko2', 'A_ko3',
    'A_expected_frac', 'A_crit_min_frac', 'A_crit_max_frac', 'A_worst_max_frac', 'A_worst_ko1',
    'A_leftovers_possible')
B_COLUMNS = (
    'B_in_computed', 'B_in_max_frac', 'B_opp_types_eff', 'B_own_types_eff', 'B_speed_sign', 'B_speed_log',
    'B_off_item_possible', 'B_off_ability_possible', 'B_in_ko1', 'B_in_ko_n_computed', 'B_in_ko2', 'B_in_ko3',
    'B_in_worst_max_frac', 'B_in_worst_ko1', 'B_own_computed', 'B_own_max_frac', 'B_own_ko1', 'B_own_expected_frac')
C_COLUMNS = (
    'C_speed_sign', 'C_speed_log', 'C_opp_computed', 'C_opp_max_frac', 'C_opp_guaranteed_ko', 'C_opp_possible_ko',
    'C_opp_ko1', 'C_opp_ko_n_computed', 'C_opp_ko2', 'C_opp_ko3', 'C_opp_worst_max_frac', 'C_opp_worst_ko1',
    'C_my_computed', 'C_my_max_frac', 'C_my_guaranteed_ko', 'C_my_possible_ko', 'C_my_ko1', 'C_my_ko_n_computed',
    'C_my_ko2', 'C_my_ko3', 'C_my_expected_frac')
D_COLUMNS = ('D_their_computed', 'D_their_max_frac', 'D_their_ko1', 'D_my_computed', 'D_my_max_frac', 'D_my_ko1')
COLUMNS = A_COLUMNS + B_COLUMNS + C_COLUMNS + D_COLUMNS
K = len(COLUMNS)
COL = {name: i for i, name in enumerate(COLUMNS)}
assert K == 67 and len(set(COLUMNS)) == K

# Normalization (fixed, recorded in PREREG.md and in every archive's calculator spec). A continuous column is
# standardized, z = (x - mu) / sd, where its validity holds, and is 0 elsewhere. Fixed constants carried over from an
# earlier feature set (rounded to 4 decimals) are reused for the columns it shared; the new fraction columns share one
# fixed scale (mu 0.8, sd 0.9, typical of the earlier fraction columns). Probabilities, flags and signs pass unchanged.
FRACTION_NORM = (0.8, 0.9)
NORM = {
    'A_log2_eff': (-0.2275, 0.9401), 'A_min_frac': (0.6795, 0.8352), 'A_max_frac': (0.7811, 0.9011),
    'A_hits_to_ko': (0.4456, 0.2942), 'B_in_max_frac': (0.8252, 0.8419), 'B_opp_types_eff': (0.0638, 0.7948),
    'B_own_types_eff': (0.0138, 0.7899), 'B_speed_log': (0.0550, 0.5559), 'C_speed_log': (0.0095, 0.6126),
    'C_opp_max_frac': (0.8785, 0.9596), 'C_my_max_frac': (1.0404, 1.0102), 'D_their_max_frac': (0.8410, 0.9042),
    'D_my_max_frac': (1.1427, 1.0286),
    'A_expected_frac': FRACTION_NORM, 'A_crit_min_frac': FRACTION_NORM, 'A_crit_max_frac': FRACTION_NORM,
    'A_worst_max_frac': FRACTION_NORM, 'B_in_worst_max_frac': FRACTION_NORM, 'B_own_max_frac': FRACTION_NORM,
    'B_own_expected_frac': FRACTION_NORM, 'C_opp_worst_max_frac': FRACTION_NORM, 'C_my_expected_frac': FRACTION_NORM}
# Validity of each normalized column: (channel, computed-flag column or None). Channels of G: 0 A (move valid),
# 1 B (switch valid), 2 B speed, 3 C (both actives), 4 C speed, 5 D (bench valid).
VALIDITY = {
    'A_log2_eff': (0, 'A_computed'), 'A_min_frac': (0, 'A_computed'), 'A_max_frac': (0, 'A_computed'),
    'A_hits_to_ko': (0, 'A_computed'), 'A_expected_frac': (0, 'A_computed'), 'A_crit_min_frac': (0, 'A_computed'),
    'A_crit_max_frac': (0, 'A_computed'), 'A_worst_max_frac': (0, 'A_computed'),
    'B_in_max_frac': (1, 'B_in_computed'), 'B_opp_types_eff': (1, None), 'B_own_types_eff': (1, None),
    'B_speed_log': (2, None), 'B_in_worst_max_frac': (1, 'B_in_computed'), 'B_own_max_frac': (1, 'B_own_computed'),
    'B_own_expected_frac': (1, 'B_own_computed'),
    'C_speed_log': (4, None), 'C_opp_max_frac': (3, 'C_opp_computed'), 'C_my_max_frac': (3, 'C_my_computed'),
    'C_opp_worst_max_frac': (3, 'C_opp_computed'), 'C_my_expected_frac': (3, 'C_my_computed'),
    'D_their_max_frac': (5, 'D_their_computed'), 'D_my_max_frac': (5, 'D_my_computed')}
assert set(NORM) == set(VALIDITY) <= set(COLUMNS)


def spec_document():
    """The versioned calculator contract recorded in checkpoints and archives."""
    return dict(version=VERSION, K=K, columns=list(COLUMNS),
                layout={k: list(v) if isinstance(v, tuple) else v for k, v in LAYOUT.items()},
                norm={k: list(v) for k, v in sorted(NORM.items())},
                validity={k: [c, f] for k, (c, f) in sorted(VALIDITY.items())},
                vocab=dict(types=list(TYPE_NAMES), statuses=list(STATUS_NAMES), weathers=list(WEATHER_NAMES),
                           abilities=list(ABILITIES), items=list(ITEMS)))


def spec_sha256():
    return hashlib.sha256(json.dumps(spec_document(), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def normalize_id(value):
    return ''.join(ch for ch in str(value or '').lower() if ch.isalnum())


# ----------------------------------------------------------------------------------------------------------------------
# Static tables

TABLE_DTYPES = {
    'sp_valid': np.bool_, 'sp_base': np.int32, 'sp_special': np.int32,
    'mv_valid': np.bool_, 'mv_computed': np.bool_, 'mv_bp': np.int32, 'mv_type': np.int32, 'mv_phys': np.bool_,
    'mv_special': np.int32, 'mv_hits': np.int32, 'mv_acc': np.int32, 'mv_high_crit': np.bool_, 'mv_ko_n': np.bool_,
    'mv_drop_stat': np.int32, 'mv_drop': np.int32, 'mv_generic_hp': np.bool_, 'mv_hp_type': np.int32,
    'mv_substitute': np.bool_, 'mv_flailrev': np.bool_, 'mv_endeavor': np.bool_, 'mv_bellydrum': np.bool_,
    'mv_transform': np.bool_, 'mv_phys_attack': np.bool_,
    'ab': np.int32, 'ab_def_mod': np.bool_, 'ab_off_mod': np.bool_,
    'it': np.int32, 'it_type': np.int32, 'it_off_mod': np.bool_, 'it_leftovers': np.bool_, 'it_pinch': np.bool_,
    'ty': np.int32, 'st': np.int32, 'wx': np.int32, 'vol_flashfire': np.bool_, 'vol_transform': np.bool_,
    'eff_e': np.int32, 'eff_zero': np.bool_, 'hp_bp': np.int32, 'hp_ok': np.bool_, 'hp_ivs': np.int32}


def computable(move_id, dex):
    """Damage is computed for this move id (shared by the tables and the scalar reference)."""
    if not move_id or move_id in NOT_COMPUTED:
        return False
    info = dex.move_info(move_id)
    if info is None or info.gen3_category not in ('Physical', 'Special'):
        return False
    if SPECIAL_MOVES.get(move_id) not in (1, 2) and info.base_power <= 0:
        return False
    return normalize_id(info.type) in TY


def move_record(move_id, dex):
    """The per-move table entry (None if the move is not computed)."""
    if not computable(move_id, dex):
        return None
    info = dex.move_info(move_id)
    special = SPECIAL_MOVES.get(move_id, 0)
    drop = SELF_DROP.get(move_id, (0, 0))
    return dict(bp=RETURN_BASE_POWER if special == 1 else int(info.base_power), type=TY[normalize_id(info.type)],
                phys=info.gen3_category == 'Physical', special=special, hits=2 if move_id in TWO_HIT else 1,
                acc=101 if move_id in ALWAYS_HIT else int(round(info.accuracy)), high_crit=move_id in HIGH_CRIT,
                ko_n=move_id not in KO_N_EXCLUDED, drop_stat=drop[0], drop=drop[1])


def build_tables(tokens, dex, *, rows=None):
    """Per-category-row lookups from the checkpoint vocabulary (row 0 = padding) and the gen3 dex.

    ``rows`` sizes the tables (at least the model's category vocabulary size). Returns (tables, meta).
    """
    from pokezero import gen3_damage, tier2
    V = max(len(tokens) + 1, int(rows or 0))
    T = {name: np.zeros((V,), dtype=dtype) for name, dtype in TABLE_DTYPES.items()}
    T['sp_base'] = np.zeros((V, 6), np.int32)
    for name in ('mv_type', 'mv_hp_type', 'it_type', 'ty', 'st', 'wx'):
        T[name][:] = -1
    T['mv_hits'][:] = 1
    text = [''] * V

    def move_attrs(row, move_id):
        T['mv_valid'][row] = True
        canonical = tier2.canonical_move_id(move_id)
        if move_id.startswith('hiddenpower') and move_id[11:] in TY:
            T['mv_hp_type'][row] = TY[move_id[11:]]
        T['mv_substitute'][row] = canonical == 'substitute'
        T['mv_flailrev'][row] = canonical in ('flail', 'reversal')
        T['mv_endeavor'][row] = canonical == 'endeavor'
        T['mv_bellydrum'][row] = canonical == 'bellydrum'
        T['mv_transform'][row] = canonical == 'transform'
        T['mv_phys_attack'][row] = tier2.variant_has_physical_attack((move_id,), dex)
        record = move_record(move_id, dex)
        if record is None:
            return
        T['mv_computed'][row] = True
        for name, value in record.items():
            T['mv_' + name][row] = value

    for row, token in enumerate(tokens, start=1):
        t = str(token).strip().lower()
        text[row] = t
        kind, _, name = t.partition(':')
        if kind == 'species':
            key = normalize_id(name)
            info = dex.species_info(key)
            if info is not None and info.base_stats:
                T['sp_valid'][row] = True
                T['sp_base'][row] = [int(info.base_stats.get(s, 0)) for s in HP_IVS_ORDER]
                T['sp_special'][row] = SPECIES_SPECIAL.get(key, 0)
        elif kind == 'move':
            key = normalize_id(name)
            if key == 'hiddenpower':
                T['mv_valid'][row] = True
                T['mv_generic_hp'][row] = True
            else:
                move_attrs(row, key)
        elif t.startswith('belief:possible_move:'):
            move_attrs(row, normalize_id(t[len('belief:possible_move:'):]))
        elif t.startswith('belief:possible_ability:'):
            key = normalize_id(t[len('belief:possible_ability:'):])
            T['ab'][row] = AB.get(key, 0)
            T['ab_def_mod'][row] = key in DEF_MOD_ABILITIES
            T['ab_off_mod'][row] = key in OFF_MOD_ABILITIES
        elif t.startswith('belief:possible_item:'):
            key = normalize_id(t[len('belief:possible_item:'):])
            if key in ('choiceband', 'thickclub', 'lightball', 'souldew', 'leftovers', 'stick'):
                T['it'][row] = IT[key]
            elif key in TYPE_BOOST_ITEMS:
                T['it'][row] = IT['typeboost']
                T['it_type'][row] = TY[TYPE_BOOST_ITEMS[key]]
            elif key in PINCH_BERRIES:
                T['it'][row] = IT['pinchberry']
            T['it_off_mod'][row] = key in OFF_MOD_ITEMS
            T['it_leftovers'][row] = key == 'leftovers'
            T['it_pinch'][row] = key in PINCH_BERRIES
        elif kind == 'type':
            T['ty'][row] = TY.get(normalize_id(name), -1)
        elif kind == 'status':
            T['st'][row] = ST.get(name, -1)
        elif kind == 'weather':
            T['wx'][row] = WX.get(normalize_id(name), -1)
        elif kind == 'volatile':
            key = normalize_id(name)
            T['vol_flashfire'][row] = key == 'flashfire'
            T['vol_transform'][row] = key == 'transform'
    # Type chart as base-2 exponents (flattened [17*17]): eff = 2 ** eff_e, or immune where eff_zero.
    eff_e = np.zeros((17, 17), np.int32)
    eff_zero = np.zeros((17, 17), np.bool_)
    for a, an in enumerate(TYPE_NAMES):
        for d, dn in enumerate(TYPE_NAMES):
            e = dex.effectiveness(an.capitalize(), (dn.capitalize(),))
            if e == 0:
                eff_zero[a, d] = True
            else:
                eff_e[a, d] = int(round(math.log2(e)))
    T['eff_e'] = eff_e.reshape(-1)
    T['eff_zero'] = eff_zero.reshape(-1)
    T['hp_bp'] = np.zeros(17, np.int32)
    T['hp_ok'] = np.zeros(17, np.bool_)
    for i, name in enumerate(TYPE_NAMES):
        record = move_record('hiddenpower' + name, dex)
        if record is not None:
            T['hp_bp'][i] = record['bp']
            T['hp_ok'][i] = True
    T['hp_ivs'] = np.full((18, 6), 31, np.int32)
    for i, name in enumerate(TYPE_NAMES):
        for stat, value in gen3_damage.HIDDEN_POWER_IVS.get(name, {}).items():
            T['hp_ivs'][i, HP_IVS_ORDER.index(stat)] = value
    T = {name: np.ascontiguousarray(value, dtype=TABLE_DTYPES[name]) for name, value in T.items()}
    meta = dict(V=V, tokens=len(tokens), species=int(T['sp_valid'].sum()), move_rows=int(T['mv_valid'].sum()),
                computed_move_rows=int(T['mv_computed'].sum()), flashfire_volatile=bool(T['vol_flashfire'].any()),
                transform_volatile=bool(T['vol_transform'].any()),
                weathers=sorted({WEATHER_NAMES[int(c)] for c in T['wx'] if c >= 0}))
    return T, dict(meta, text=text)


def tables_sha256(tables):
    h = hashlib.sha256()
    for name in sorted(tables):
        a = np.ascontiguousarray(tables[name])
        h.update(name.encode() + b'\0' + str(a.dtype).encode() + b'\0' + str(a.shape).encode() + b'\0' + a.tobytes())
    return h.hexdigest()


def check_tables(tables):
    if set(tables) != set(TABLE_DTYPES):
        raise ValueError('damage-calc table names differ from the v1 contract')
    for name, value in tables.items():
        if np.dtype(value.dtype) != np.dtype(TABLE_DTYPES[name]):
            raise ValueError(f'damage-calc table {name} has dtype {value.dtype}')


# ----------------------------------------------------------------------------------------------------------------------
# Array backends: the calculator below is written once against this small interface.

class NumpyOps:
    name = 'numpy'

    def __init__(self):
        self.xp = np

    def asarray(self, a):
        return np.asarray(a)

    def constant(self, key, make):
        """A static array built in numpy by ``make()`` (``key`` names it; Torch caches it on its device)."""
        return self.asarray(make())

    def i32(self, x):
        return np.asarray(x).astype(np.int32)

    def f32(self, x):
        return np.asarray(x).astype(np.float32)

    def where(self, c, a, b):
        return np.where(c, a, b)

    def take(self, table, idx):
        return table[np.asarray(idx).astype(np.int64)]

    def take_last(self, x, idx):
        shape = np.broadcast_shapes(x.shape[:-1], idx.shape[:-1])
        return np.take_along_axis(np.broadcast_to(x, (*shape, x.shape[-1])),
                                  np.broadcast_to(np.asarray(idx).astype(np.int64), (*shape, idx.shape[-1])), -1)

    def any(self, x, axis):
        return np.any(x, axis=axis)

    def amax(self, x, axis):
        return np.max(x, axis=axis)

    def sum(self, x, axis):
        return np.sum(x, axis=axis, dtype=x.dtype)

    def argmax(self, x, axis):
        return np.argmax(np.asarray(x).astype(np.int32), axis=axis).astype(np.int32)

    def cumsum(self, x, axis):
        return np.cumsum(np.asarray(x).astype(np.int32), axis=axis, dtype=np.int32)

    def clip(self, x, lo, hi):
        return np.clip(x, lo, hi)

    def maximum(self, a, b):
        return np.maximum(a, b)

    def minimum(self, a, b):
        return np.minimum(a, b)

    def floor(self, x):
        return np.floor(x)

    def log(self, x):
        return np.log(x)

    def sign(self, x):
        return np.sign(x)

    def stack(self, xs, axis):
        return np.stack(xs, axis=axis)

    def concat(self, xs, axis):
        return np.concatenate(xs, axis=axis)

    def zeros(self, shape, kind):
        return np.zeros(shape, dtype={'f': np.float32, 'b': np.bool_, 'i': np.int32}[kind])

    def broadcast_to(self, x, shape):
        return np.broadcast_to(x, tuple(shape))

    def arange(self, n):
        return np.arange(n, dtype=np.int32)

    def moveaxis(self, x, a, b):
        return np.moveaxis(x, a, b)

    def reshape(self, x, shape):
        return np.reshape(x, tuple(shape))


class TorchOps(NumpyOps):
    name = 'torch'

    def __init__(self, device=None):
        import torch
        self.torch = torch
        self.device = device
        self.constants = {}

    def constant(self, key, make):
        # Cached device tensors: an eager call fills the cache, so a torch.compile trace of the calculator reads device
        # constants instead of tracing numpy (which Dynamo would place on the CPU).
        key = (key, str(self.device))
        if key not in self.constants:
            self.constants[key] = self.asarray(make())
        return self.constants[key]

    def _scalar_like(self, c, v):
        t = self.torch
        dtype = t.bool if isinstance(v, bool) else t.int32 if isinstance(v, int) else t.float32
        return t.full(c.shape, v, dtype=dtype, device=c.device)

    def asarray(self, a):
        t = self.torch
        if t.is_tensor(a):
            return a
        a = np.asarray(a)
        dtype = {np.dtype(np.bool_): t.bool, np.dtype(np.int32): t.int32, np.dtype(np.float32): t.float32,
                 np.dtype(np.int64): t.int64}[a.dtype]
        return t.as_tensor(a, dtype=dtype, device=self.device)

    def i32(self, x):
        return x.to(self.torch.int32)

    def f32(self, x):
        return x.to(self.torch.float32)

    def where(self, c, a, b):
        t = self.torch
        if not t.is_tensor(a) and not t.is_tensor(b):
            a = self._scalar_like(c, a)
        return t.where(c, a, b)

    def take(self, table, idx):
        return table[idx.long()]

    def take_last(self, x, idx):
        t = self.torch
        shape = t.broadcast_shapes(x.shape[:-1], idx.shape[:-1])
        return t.gather(x.expand(*shape, x.shape[-1]), -1, idx.long().expand(*shape, idx.shape[-1]))

    def any(self, x, axis):
        return x.any(axis)

    def amax(self, x, axis):
        return self.torch.amax(x, axis)

    def sum(self, x, axis):
        return x.sum(axis, dtype=x.dtype)

    def argmax(self, x, axis):
        return self.torch.argmax(x.to(self.torch.int32), axis).to(self.torch.int32)

    def cumsum(self, x, axis):
        return self.torch.cumsum(x.to(self.torch.int32), axis).to(self.torch.int32)

    def clip(self, x, lo, hi):
        return self.torch.clamp(x, lo, hi)

    def maximum(self, a, b):
        t = self.torch
        return t.maximum(a, b) if t.is_tensor(b) else t.clamp(a, min=b)

    def minimum(self, a, b):
        t = self.torch
        return t.minimum(a, b) if t.is_tensor(b) else t.clamp(a, max=b)

    def floor(self, x):
        return self.torch.floor(x)

    def log(self, x):
        return self.torch.log(x)

    def sign(self, x):
        return self.torch.sign(x)

    def stack(self, xs, axis):
        return self.torch.stack(xs, axis)

    def concat(self, xs, axis):
        return self.torch.cat(xs, axis)

    def zeros(self, shape, kind):
        t = self.torch
        return t.zeros(tuple(shape), dtype={'f': t.float32, 'b': t.bool, 'i': t.int32}[kind], device=self.device)

    def broadcast_to(self, x, shape):
        return x.expand(*shape)

    def arange(self, n):
        return self.torch.arange(n, dtype=self.torch.int32, device=self.device)

    def moveaxis(self, x, a, b):
        return x.movedim(a, b)

    def reshape(self, x, shape):
        return x.reshape(tuple(shape))


class JaxOps(NumpyOps):
    name = 'jax'

    def __init__(self):
        import jax.numpy as jnp
        self.xp = jnp

    def asarray(self, a):
        return self.xp.asarray(a)

    def i32(self, x):
        return x.astype(self.xp.int32)

    def f32(self, x):
        return x.astype(self.xp.float32)

    def where(self, c, a, b):
        return self.xp.where(c, a, b)

    def take(self, table, idx):
        return table[idx]

    def take_last(self, x, idx):
        shape = np.broadcast_shapes(x.shape[:-1], idx.shape[:-1])
        return self.xp.take_along_axis(self.xp.broadcast_to(x, (*shape, x.shape[-1])),
                                       self.xp.broadcast_to(idx, (*shape, idx.shape[-1])), axis=-1)

    def any(self, x, axis):
        return self.xp.any(x, axis=axis)

    def amax(self, x, axis):
        return self.xp.max(x, axis=axis)

    def sum(self, x, axis):
        return self.xp.sum(x, axis=axis, dtype=x.dtype)

    def argmax(self, x, axis):
        return self.xp.argmax(x.astype(self.xp.int32), axis=axis).astype(self.xp.int32)

    def cumsum(self, x, axis):
        return self.xp.cumsum(x.astype(self.xp.int32), axis=axis, dtype=self.xp.int32)

    def clip(self, x, lo, hi):
        return self.xp.clip(x, lo, hi)

    def maximum(self, a, b):
        return self.xp.maximum(a, b)

    def minimum(self, a, b):
        return self.xp.minimum(a, b)

    def floor(self, x):
        return self.xp.floor(x)

    def log(self, x):
        return self.xp.log(x)

    def sign(self, x):
        return self.xp.sign(x)

    def stack(self, xs, axis):
        return self.xp.stack(xs, axis=axis)

    def concat(self, xs, axis):
        return self.xp.concatenate(xs, axis=axis)

    def zeros(self, shape, kind):
        jnp = self.xp
        return jnp.zeros(tuple(shape), dtype={'f': jnp.float32, 'b': jnp.bool_, 'i': jnp.int32}[kind])

    def broadcast_to(self, x, shape):
        return self.xp.broadcast_to(x, tuple(shape))

    def arange(self, n):
        return self.xp.arange(n, dtype=self.xp.int32)

    def moveaxis(self, x, a, b):
        return self.xp.moveaxis(x, a, b)

    def reshape(self, x, shape):
        return self.xp.reshape(x, tuple(shape))


def device_tables(tables, ops):
    """Tables as backend arrays (TorchOps places them on ops.device)."""
    return {name: ops.asarray(np.asarray(value)) for name, value in tables.items()}


# ----------------------------------------------------------------------------------------------------------------------
# Vectorized calculator (int32 damage chain; float32 probabilities)

def _integer(x):
    """x is a Python int or an integer array (numpy, Torch or JAX); never a float or bool."""
    if type(x) is int:
        return True
    dtype = getattr(x, 'dtype', None)
    if dtype is None:
        return False
    if hasattr(dtype, 'is_floating_point'):            # torch.dtype
        return not dtype.is_floating_point and not dtype.is_complex and str(dtype) != 'torch.bool'
    return np.issubdtype(np.dtype(dtype), np.integer)


def _fdiv(a, b):
    """Floor division of int32 values by a positive divisor (identical in every backend).

    Integer operands only take the short forms (anything else is ``a // b`` as before): a power-of-two constant
    divisor is an arithmetic right shift, floor division for either sign in numpy, Torch and JAX alike (one operation
    instead of JAX's floor_divide, a jitted helper of a dozen); under JAX any other divisor is truncation less one where
    the remainder is negative (the divisor is positive), exactly floor_divide in five operations."""
    if not (_integer(a) and _integer(b)):
        return a // b
    if type(b) is int and b > 0 and not b & (b - 1):
        return a >> (b.bit_length() - 1)
    jax = sys.modules.get('jax')
    if jax is not None and (isinstance(a, jax.Array) or isinstance(b, jax.Array)):
        jnp, lax = jax.numpy, jax.lax
        a = jnp.asarray(a)
        b = jnp.asarray(b, a.dtype)
        shape = jnp.broadcast_shapes(a.shape, b.shape)
        a, b = jnp.broadcast_to(a, shape), jnp.broadcast_to(b, shape)
        return lax.div(a, b) - (lax.rem(a, b) < 0).astype(a.dtype)
    return a // b


def _chain(o, m, cond, q):
    """One Battle.chainModify step on the 4096-scaled modifier m, where cond."""
    return o.where(cond, _fdiv(m * q + 2048, 4096), m)


def _modify(v, m):
    """Battle.modify(value, m / 4096) for nonnegative integers."""
    return _fdiv(v * m + 2047, 4096)


def _boosted(o, stat, boost):
    """Pokemon.calculateStat's gen3 stage table, as exact integer arithmetic."""
    b = o.clip(boost, -6, 6)
    up = _fdiv(stat * (2 + o.maximum(b, 0)), 2)
    down = _fdiv(stat * 2, 2 + o.maximum(-b, 0))
    return o.where(b >= 0, up, down)


def _is(x, values):
    out = x == values[0]
    for v in values[1:]:
        out = out | (x == v)
    return out


SUPPRESSORS = (AB['cloudnine'], AB['airlock'])
ATT_KEYS = ('level', 'atk', 'spa', 'b_atk', 'b_spa', 'ability', 'item', 'it_type', 'sp_special', 'status', 'hp',
            'max_hp', 'flashfire', 't1', 't2')
DEF_KEYS = ('def', 'spd', 'b_def', 'b_spd', 'ability', 'item', 'sp_special', 'status', 'd1', 'd2')
MOVE_KEYS = ('computed', 'bp', 'type', 'phys', 'special', 'hits', 'acc', 'high_crit', 'ko_n', 'drop_stat', 'drop')


def damage(o, T, att, mv, dfn, weather, *, crit, drop_steps=0):
    """Broadcasting gen3 per-hit damage before the 85-100 roll (``gen3_damage_rolls`` semantics).

    Returns dict(base (int32, 0 when immune), immune, eff_e (summed log2 effectiveness), stab, computed).
    ``drop_steps`` applies the move's own self-drop that many times (the boost a repeated use sees). ``crit`` and
    ``drop_steps`` are Python values or arrays broadcasting with the pair shape (variants on a trailing axis).
    """
    static_crit = isinstance(crit, bool)
    phys = mv['phys']; mtype = mv['type']; special = mv['special']
    hp = att['hp']; max_hp = o.maximum(att['max_hp'], 1)
    ratio = o.maximum(_fdiv(48 * hp, max_hp), 1)
    flail_bp = o.where(ratio < 2, 200, o.where(ratio < 5, 150, o.where(ratio < 10, 100, o.where(
        ratio < 17, 80, o.where(ratio < 33, 40, 20 + 0 * ratio)))))
    bp = o.where(special == 2, flail_bp, mv['bp'])
    computed = mv['computed'] & (bp > 0)
    a_ab = att['ability']; d_ab = dfn['ability']
    suppressed = _is(a_ab, SUPPRESSORS) | _is(d_ab, SUPPRESSORS)
    a_status = att['status']
    # BasePower event (gen4 handlers inherited by gen3): Solar Beam weather, Facade, pinch abilities, Thick Fat
    m = 0 * bp + 4096
    m = _chain(o, m, (special == 3) & _is(weather, (WX['raindance'], WX['sandstorm'])) & ~suppressed, Q_HALF)
    m = _chain(o, m, (special == 4) & _is(a_status, (ST['par'], ST['brn'], ST['psn'], ST['tox'])), Q_2)
    pinch_type = 0 * a_ab - 1
    for name, tname in PINCH_TYPES.items():
        pinch_type = o.where(a_ab == AB[name], TY[tname], pinch_type)
    m = _chain(o, m, (pinch_type >= 0) & (mtype == pinch_type) & (3 * hp <= max_hp), Q_1_5)
    m = _chain(o, m, (d_ab == AB['thickfat']) & _is(mtype, (TY['fire'], TY['ice'])), Q_HALF)
    bp = o.maximum(_modify(bp, m), 1)
    # attack and defense stats
    a_stat = o.where(phys, att['atk'], att['spa'])
    d_stat = o.where(phys, dfn['def'], dfn['spd'])
    a_boost = o.where(phys, att['b_atk'], att['b_spa'])
    if not (isinstance(drop_steps, int) and drop_steps == 0):
        own_stat = o.where(phys, mv['drop_stat'] == 1, mv['drop_stat'] == 2)
        a_boost = o.where(own_stat, o.maximum(a_boost - drop_steps * mv['drop'], -6), a_boost)
    d_boost = o.where(phys, dfn['b_def'], dfn['b_spd'])
    if static_crit and crit:
        a_boost = o.maximum(a_boost, 0)
        d_boost = o.minimum(d_boost, 0)
    elif not static_crit:
        a_boost = o.where(crit, o.maximum(a_boost, 0), a_boost)
        d_boost = o.where(crit, o.minimum(d_boost, 0), d_boost)
    attack = _boosted(o, a_stat, a_boost)
    attack = o.where((a_ab == AB['hustle']) & phys, _modify(attack, Q_1_5), attack)
    m = 0 * attack + 4096
    m = _chain(o, m, (a_ab == AB['guts']) & (a_status >= 1) & phys, Q_1_5)
    m = _chain(o, m, _is(a_ab, (AB['hugepower'], AB['purepower'])) & phys, Q_2)
    plusminus = ((a_ab == AB['plus']) & (d_ab == AB['minus'])) | ((a_ab == AB['minus']) & (d_ab == AB['plus']))
    m = _chain(o, m, plusminus & ~phys, Q_1_5)
    item = att['item']
    m = _chain(o, m, (item == IT['thickclub']) & phys & (att['sp_special'] == 1), Q_2)
    m = _chain(o, m, (item == IT['lightball']) & ~phys & (att['sp_special'] == 2), Q_2)
    m = _chain(o, m, (item == IT['souldew']) & ~phys & (att['sp_special'] == 3), Q_1_5)
    m = _chain(o, m, (item == IT['typeboost']) & (att['it_type'] == mtype), Q_1_1)
    m = _chain(o, m, (item == IT['choiceband']) & phys, Q_1_5)
    attack = _modify(attack, m)
    defense = _boosted(o, d_stat, d_boost)
    m = 0 * defense + 4096
    m = _chain(o, m, (d_ab == AB['marvelscale']) & (dfn['status'] >= 1) & phys, Q_1_5)
    m = _chain(o, m, (dfn['item'] == IT['souldew']) & ~phys & (dfn['sp_special'] == 3), Q_1_5)
    defense = _modify(defense, m)
    defense = o.where((special == 5) & phys, o.maximum(_fdiv(defense, 2), 1), defense)
    defense = o.maximum(defense, 1)
    base = _fdiv(_fdiv((_fdiv(2 * att['level'], 5) + 2) * bp * attack, defense), 50)
    # data/mods/gen3/scripts.ts modifyDamage, in order
    base = o.where(phys & (a_status == ST['brn']) & (a_ab != AB['guts']), _modify(base, Q_HALF), base)
    base = o.where(att['flashfire'] & (mtype == TY['fire']), _modify(base, Q_1_5), base)
    sun = (weather == WX['sunnyday']) & ~suppressed
    rain = (weather == WX['raindance']) & ~suppressed
    up = (sun & (mtype == TY['fire'])) | (rain & (mtype == TY['water']))
    down = (sun & (mtype == TY['water'])) | (rain & (mtype == TY['fire']))
    base = o.where(up, _modify(base, Q_1_5), o.where(down, _modify(base, Q_HALF), base))
    base = o.where(phys & (base == 0), 1, base)
    base = base + 2
    if static_crit and crit:
        base = _modify(base, Q_2)
    elif not static_crit:
        base = o.where(crit, _modify(base, Q_2), base)
    stab = (mtype == att['t1']) | (mtype == att['t2'])
    base = o.where(stab, _modify(base, Q_1_5), base)
    safe_t = o.clip(mtype, 0, 16)
    d1, d2 = dfn['d1'], dfn['d2']
    i1 = safe_t * 17 + o.clip(d1, 0, 16)
    i2 = safe_t * 17 + o.clip(d2, 0, 16)
    e = o.where(d1 >= 0, o.take(T['eff_e'], i1), 0) + o.where(d2 >= 0, o.take(T['eff_e'], i2), 0)
    zero = ((d1 >= 0) & o.take(T['eff_zero'], i1)) | ((d2 >= 0) & o.take(T['eff_zero'], i2))
    imm_type = 0 * d_ab - 1
    for name, tname in IMMUNE_ABILITY_TYPE.items():
        imm_type = o.where(d_ab == AB[name], TY[tname], imm_type)
    ability_immune = (imm_type == mtype) | ((d_ab == AB['wonderguard']) & (e < 1))
    immune = zero | ability_immune
    base = o.where(e >= 2, base * 4, o.where(e == 1, base * 2, base))
    base = o.where(e <= -2, _fdiv(_fdiv(base, 2), 2), o.where(e == -1, _fdiv(base, 2), base))
    # a hit that lands deals at least 1 (data/mods/gen3/scripts.ts modifyDamage, after the roll: `if
    # (!Math.floor(baseDamage)) return 1`), so a base resisted down to 0 rolls as 1; 0 marks only an immune or
    # uncomputed hit
    base = o.where(immune | ~computed, 0, o.maximum(base, 1))
    return dict(base=base, immune=immune & computed, eff_e=e, zero=zero, ability_immune=ability_immune, stab=stab,
                computed=computed)


def roll(o, base, k):
    """Roll numerator k (85..100) of a pre-roll base: max(1, base*k//100); 0 when base is 0 (no damage)."""
    return o.where(base > 0, o.maximum(_fdiv(base * k, 100), 1), 0)


def count_at_least(o, base, x):
    """How many of the 16 rolls deal >= x (x integer); 16 when x <= 1; 0 when base is 0."""
    safe = o.maximum(base, 1)
    kmin = _fdiv(100 * o.maximum(x, 1) + safe - 1, safe)
    n = o.clip(101 - o.maximum(kmin, 85), 0, 16)
    n = o.where(x <= 1, 16, n)
    return o.where(base > 0, n, 0)


ROLL_NUMERATORS = np.arange(85, 101, dtype=np.int32)


def rolls16(o, base):
    """The 16 rolls of a pre-roll base on a new trailing axis (0 when base is 0)."""
    b = base[..., None]
    return o.where(b > 0, o.maximum(_fdiv(b * o.constant('rolls', lambda: ROLL_NUMERATORS), 100), 1), 0)


def mean_roll(o, base):
    return o.f32(o.sum(rolls16(o, base), -1)) / 16.0


def hit_chance(o, mv, att, dfn, weather, suppressed):
    """Gen3 hit probability: accuracy modified through one chainModify chain, then randomChance(acc, 100)."""
    acc = mv['acc']
    thunder = mv['special'] == 8
    rain = (weather == WX['raindance']) & ~suppressed
    sun = (weather == WX['sunnyday']) & ~suppressed
    always = (acc > 100) | (thunder & rain)
    acc = o.where(thunder & sun, 50, acc)
    m = 0 * acc + 4096
    m = _chain(o, m, att['ability'] == AB['compoundeyes'], Q_COMPOUND_EYES)
    m = _chain(o, m, (dfn['ability'] == AB['sandveil']) & (weather == WX['sandstorm']) & ~suppressed, Q_SAND_VEIL)
    m = _chain(o, m, (att['ability'] == AB['hustle']) & mv['phys'], Q_HUSTLE_ACC)
    final = o.minimum(_modify(acc, m), 100)
    return o.where(always, 1.0, o.f32(final) / 100.0)


def crit_chance(o, mv, att, dfn):
    """1 / critMult[stage]; stage 1 + high-crit move + 2 for Farfetch'd's Stick; 0 against Battle/Shell Armor."""
    stage = 1 + o.where(mv['high_crit'], 1, 0) + 2 * o.where((att['sp_special'] == 4) & (att['item'] == IT['stick']),
                                                           1, 0)
    stage = o.minimum(stage, 5)
    p = 0.0 * o.f32(stage)
    for r in range(1, 6):
        p = o.where(stage == r, CRIT_PROBABILITY_F32[r], p)
    return o.where(_is(dfn['ability'], (AB['battlearmor'], AB['shellarmor'])), 0.0, p)


def _residual(o, h, dead, t, tgt, lefties):
    """End-of-turn phase t (1-based) on the target, gen3 order: sand, Leftovers, then poison/toxic/burn."""
    h = o.where(dead, h, h - tgt['sand'])
    dead = dead | (h <= 0)
    h = o.where(dead | ~lefties, h, o.minimum(h + tgt['heal'], tgt['max_hp']))
    status = o.where(tgt['tox_unit'] > 0, tgt['tox_unit'] * o.minimum(tgt['tox_stage'] + t, 15), tgt['status_dmg'])
    h = o.where(dead, h, h - status)
    return h, dead | (h <= 0)


def _phase_block(o, h, dead, tgt, lefties, two):
    """One residual phase, or two where ``two`` (Hyper Beam's recharge turn, Solar Beam's charge turn)."""
    h1, d1 = _residual(o, h, dead, 1, tgt, lefties)
    h2, d2 = _residual(o, h1, d1, 2, tgt, lefties)
    return o.where(two, h2, h1), o.where(two, d2, d1)


def _hit_prob(o, step, acc, pc, x):
    """P(one use of a single-hit move does >= x); x may carry extra trailing axes beyond the pair shape."""
    nc, c = step
    extra = len(x.shape) - len(nc.shape)
    shape = tuple(nc.shape) + (1,) * extra
    r = lambda v: o.reshape(v, shape)
    cnt = o.f32(count_at_least(o, r(nc), x)) * (1.0 - r(pc)) + o.f32(count_at_least(o, r(c), x)) * r(pc)
    return r(acc) * cnt / 16.0


def _outcomes(o, step):
    nc, c = step
    return o.concat([rolls16(o, nc), rolls16(o, c), 0 * nc[..., None]], -1)


def ko_probabilities(o, steps, acc, pc, tgt, *, knockoff, sticky, phases):
    """Exact P(KO within 1, 2, 3 uses) of a single-hit move over 16 rolls x crit x hit/miss per use.

    steps: [(base_nc, base_c)] for uses 1..3 (self-drops change later uses); tgt: the target's residual
    parameters with its current HP; between uses the target takes ``phases`` end-of-turn phases (sand,
    Leftovers, poison/toxic/burn). Knock Off removes Leftovers once it lands (not through Sticky Hold).
    """
    w_nc = acc * (1.0 - pc) / 16.0
    w_c = acc * pc / 16.0
    w = o.stack([w_nc] * 16 + [w_c] * 16 + [1.0 - acc], -1)
    landed = o.arange(33) < 32
    h0 = tgt['hp']
    ko1 = _hit_prob(o, steps[0], acc, pc, h0)
    v1 = _outcomes(o, steps[0])
    h1 = h0[..., None] - v1
    dead1 = h1 <= 0
    knock = knockoff & ~sticky
    lef1 = tgt['lefties'][..., None] & ~(knock[..., None] & landed)
    tg1 = {k: v[..., None] for k, v in tgt.items()}
    h1, dead1 = _phase_block(o, h1, dead1, tg1, lef1, (phases >= 2)[..., None])
    ko2 = o.sum(w * o.where(dead1, 1.0, _hit_prob(o, steps[1], acc, pc, o.maximum(h1, 1))), -1)
    v2 = _outcomes(o, steps[1])
    h2 = h1[..., :, None] - v2[..., None, :]
    dead2 = dead1[..., :, None] | (h2 <= 0)
    lef2 = lef1[..., :, None] & ~(knock[..., None, None] & landed)
    tg2 = {k: v[..., None, None] for k, v in tgt.items()}
    tg2['tox_stage'] = tg2['tox_stage'] + phases[..., None, None]
    h2, dead2 = _phase_block(o, h2, dead2, tg2, lef2, (phases >= 2)[..., None, None])
    p3 = _hit_prob(o, steps[2], acc, pc, o.maximum(h2, 1))
    ko3 = o.sum(o.sum(w[..., :, None] * w[..., None, :] * o.where(dead2, 1.0, p3), -1), -1)
    return ko1, ko2, ko3


def two_hit_ko1(o, nc, c, acc, pc, hp):
    """P(one use of a 2-hit move (independent roll and crit per hit, one accuracy check) does >= hp)."""
    hp = o.maximum(hp, 1)
    first = o.concat([rolls16(o, nc), rolls16(o, c)], -1)                       # [..., 32] first-hit outcomes
    weight = o.where(o.arange(32) < 16, ((1.0 - pc) / 16.0)[..., None], (pc / 16.0)[..., None])
    rest = hp[..., None] - first
    p = (o.f32(count_at_least(o, nc[..., None], rest)) * (1.0 - pc)[..., None]
         + o.f32(count_at_least(o, c[..., None], rest)) * pc[..., None]) / 16.0
    total = o.sum(weight * o.where(rest <= 0, 1.0, p), -1)
    return o.where(nc > 0, acc * total, 0.0)


def single_ko1(o, nc, c, acc, pc, hp, hits):
    one = acc * (o.f32(count_at_least(o, nc, hp)) * (1.0 - pc) + o.f32(count_at_least(o, c, hp)) * pc) / 16.0
    return o.where(hits == 2, two_hit_ko1(o, nc, c, acc, pc, hp), one)


def _compact4(o, valid):
    """Bucket indices and presence of the first four True buckets along the last axis (bucket order)."""
    rank = o.cumsum(valid, -1) - 1
    idx, has = [], []
    for k in range(4):
        sel = valid & (rank == k)
        idx.append(o.argmax(sel, -1))
        has.append(o.any(sel, -1))
    return o.stack(idx, -1), o.stack(has, -1)


def _gather1(o, v, idx):
    """v[b, idx[b], ...] for a per-row index idx [B]."""
    if len(v.shape) == 2:
        return o.take_last(v, idx[:, None])[:, 0]
    moved = o.moveaxis(v, 1, -1)
    index = o.reshape(idx, (idx.shape[0],) + (1,) * (len(moved.shape) - 1))
    return o.take_last(moved, index)[..., 0]


_PHYS_TYPES = ('normal', 'fighting', 'poison', 'ground', 'flying', 'bug', 'rock', 'ghost', 'steel')


def _decode(o, cats, nums, T):
    L = LAYOUT
    own_c, own_n = cats[:, 1:7], nums[:, 1:7]
    opp_c, opp_n = cats[:, 7:13], nums[:, 7:13]

    def common(tc, tn):
        species = tc[..., 0]
        d = dict(species=species, sp_valid=o.take(T['sp_valid'], species), sp_special=o.take(T['sp_special'], species),
                 level=o.i32(o.floor(tn[..., L['LEVEL']] * 100.0 + 0.5)),
                 status=o.maximum(o.take(T['st'], tc[..., L['CAT_STATUS']]), 0),
                 d1=o.take(T['ty'], tc[..., L['CAT_TYPE'][0]]), d2=o.take(T['ty'], tc[..., L['CAT_TYPE'][1]]),
                 present=tn[..., L['PRESENT']] > 0.5, active=tn[..., L['ACTIVE']] > 0.5,
                 frac=tn[..., L['HP_FRACTION']])
        d['t1'], d['t2'] = d['d1'], d['d2']
        for name, col in zip(('b_atk', 'b_def', 'b_spa', 'b_spd', 'b_spe'), L['BOOST']):
            d[name] = o.i32(o.floor(tn[..., col] * 6.0 + 0.5))
        d['tox_stage'] = o.i32(o.floor(tn[..., L['TOXIC_STAGE']] * 15.0 + 0.5))
        ff = tr = None
        for col in L['VOLATILE']:
            f, t = o.take(T['vol_flashfire'], tc[..., col]), o.take(T['vol_transform'], tc[..., col])
            ff = f if ff is None else ff | f
            tr = t if tr is None else tr | t
        d['flashfire'] = ff & d['active']
        d['transformed'] = tr & d['active']
        return d

    own = common(own_c, own_n)
    for name, col in zip(HP_IVS_ORDER, L['ACTUAL']):
        own[name] = o.i32(o.floor(own_n[..., col] * 714.0 + 0.5))
    own['max_hp'] = own['hp']
    own['hp'] = o.i32(o.floor(own['frac'] * o.f32(own['max_hp']) + 0.5))
    own['ability'] = o.take(T['ab'], own_c[..., L['CAT_ABILITY']])
    own['ab_known'] = own['present'] | ~own['present']
    own['item'] = o.take(T['it'], own_c[..., L['CAT_ITEM']])
    own['it_type'] = o.take(T['it_type'], own_c[..., L['CAT_ITEM']])
    own['leftovers'] = o.take(T['it_leftovers'], own_c[..., L['CAT_ITEM']])
    own['ok'] = own['present'] & own['sp_valid'] & (own['max_hp'] > 0) & (own['hp'] > 0) & ~own['transformed']
    own['moves'] = own_c[..., L['CAT_MOVE']:L['CAT_MOVE'] + 16]
    own['move_ok'] = o.take(T['mv_valid'], own['moves']) & (own['moves'] > 0)

    opp = common(opp_c, opp_n)
    ab_b = opp_c[..., L['CAT_ABILITY']:L['CAT_ABILITY'] + 2]
    it_b = opp_c[..., L['CAT_ITEM']:L['CAT_ITEM'] + 6]
    rev_ab = opp_n[..., L['REVEALED_ABILITY']] > 0.5
    rev_it = opp_n[..., L['REVEALED_ITEM']] > 0.5
    # an unrevealed ability with exactly one possible value is known
    ab_known = rev_ab | (o.sum(o.i32(ab_b > 0), -1) == 1)
    ab_row = o.where(ab_b[..., 0] > 0, ab_b[..., 0], ab_b[..., 1])
    opp['ab_known'] = ab_known
    opp['ability'] = o.where(ab_known, o.take(T['ab'], ab_row), 0)
    opp['item'] = o.where(rev_it, o.take(T['it'], it_b[..., 0]), 0)
    opp['it_type'] = o.where(rev_it, o.take(T['it_type'], it_b[..., 0]), -1)
    opp['leftovers'] = rev_it & o.take(T['it_leftovers'], it_b[..., 0])
    opp['rev_it'] = rev_it
    opp['ab_buckets'] = ab_b
    opp['it_buckets'] = it_b
    opp['def_mod_possible'] = ~ab_known & o.any(o.take(T['ab_def_mod'], ab_b), -1)
    opp['off_ab_possible'] = ~ab_known & o.any(o.take(T['ab_off_mod'], ab_b), -1)
    opp['off_it_possible'] = ~rev_it & o.any(o.take(T['it_off_mod'], it_b), -1)
    opp['leftovers_possible'] = ~rev_it & o.any(o.take(T['it_leftovers'], it_b), -1)
    moves = opp_c[..., L['CAT_MOVE']:L['CAT_MOVE'] + 16]
    valid = o.stack([opp_n[..., L['PP_VALID'] + k] > 0.5 for k in range(16)], -1)
    revealed = valid & o.take(T['mv_valid'], moves)
    opp['moves'], opp['revealed'] = moves, revealed
    # spread stats: randbats_spread_details over the revealed moves (bucket order) and the set item (revealed,
    # or the single possible item: the generator's own item, which the bucket keeps after removal)
    set_pinch = (rev_it | (o.sum(o.i32(it_b > 0), -1) == 1)) & o.take(T['it_pinch'], it_b[..., 0])
    hp_type_b = o.where(revealed, o.take(T['mv_hp_type'], moves), -1)
    last = o.amax(o.where(hp_type_b >= 0, o.arange(16), -1), -1)
    hp_type = o.where(last >= 0, o.take_last(hp_type_b, o.maximum(last, 0)[..., None])[..., 0], -1)
    ivs = o.take(T['hp_ivs'], o.where(hp_type >= 0, hp_type, 17))
    base = o.take(T['sp_base'], opp['species'])
    level = opp['level']
    has = lambda name: o.any(revealed & o.take(T[name], moves), -1)
    sub, flailrev, endeavor = has('mv_substitute'), has('mv_flailrev'), has('mv_endeavor')
    belly, transform, phys_attack = has('mv_bellydrum'), has('mv_transform'), has('mv_phys_attack')

    def hp_value(ev):
        return _fdiv((2 * base[..., 0] + ivs[..., 0] + _fdiv(ev, 4) + 100) * level, 100) + 10

    def leading(conds):
        """How many leading True values along the last axis (the trim loop's step count)."""
        return o.sum(o.i32(o.cumsum(~conds, -1) == 0), -1)

    trims = o.constant('trims', lambda: (4 * np.arange(22)).astype(np.int32))
    case1 = sub & flailrev
    case2 = sub & set_pinch & ~case1
    case3 = belly & ~case1 & ~case2
    evs_ = 85 - trims + 0 * level[..., None]
    hps_ = _fdiv((2 * base[..., :1] + ivs[..., :1] + _fdiv(evs_, 4) + 100) * level[..., None], 100) + 10
    keep_going = (evs_ > 1) & ((case1[..., None] & (hps_ % 4 == 0)) | (case2[..., None] & (hps_ % 4 != 0))
                               | (case3[..., None] & (hps_ % 2 == 0)))
    ev_hp = 85 - 4 * leading(keep_going)
    zero_atk = ~phys_attack & ~transform
    ev_atk = o.where(zero_atk, 0, 0 * level + 85)
    iv_atk = o.where(zero_atk, o.where(hp_type >= 0, ivs[..., 1] - 28, 0), ivs[..., 1])
    hpv = hp_value(ev_hp)
    second1 = sub & (endeavor | flailrev)
    ev_hp = o.where(second1 & (hpv % 4 == 0), ev_hp - 4, ev_hp)
    second2 = sub & set_pinch & ~second1
    evs_ = ev_hp[..., None] - trims
    hps_ = _fdiv((2 * base[..., :1] + ivs[..., :1] + _fdiv(evs_, 4) + 100) * level[..., None], 100) + 10
    ev_hp = ev_hp - 4 * leading(second2[..., None] & (hps_ % 4 > 0))
    evs = (ev_hp, ev_atk) + (0 * level + 85,) * 4
    ivl = (ivs[..., 0], iv_atk, ivs[..., 2], ivs[..., 3], ivs[..., 4], ivs[..., 5])
    for i, key in enumerate(HP_IVS_ORDER):
        if key == 'hp':
            opp['max_hp'] = o.where(base[..., 0] == 1, 1, hp_value(ev_hp))
        else:
            opp[key] = _fdiv((2 * base[..., i] + ivl[i] + _fdiv(evs[i], 4)) * level, 100) + 5
    est = o.i32(o.floor(opp['frac'] * o.f32(opp['max_hp']) + 0.5))
    opp['hp'] = o.where(opp['frac'] > 0, o.minimum(o.maximum(est, 1), o.maximum(opp['max_hp'], 1)), 0)
    opp['ok'] = opp['present'] & opp['sp_valid'] & (opp['frac'] > 0) & (opp['max_hp'] > 0) & ~opp['transformed']
    # my active's moves: action tokens 13-16 (a generic Hidden Power token takes its type from type slot 1)
    mt_c, mt_n = cats[:, 13:17], nums[:, 13:17]
    prim = mt_c[..., 0]
    generic = o.take(T['mv_generic_hp'], prim)
    tok_type = o.take(T['ty'], mt_c[..., L['CAT_TYPE'][0]])
    safe_type = o.clip(tok_type, 0, 16)
    phys_type = tok_type == TY[_PHYS_TYPES[0]]
    for name in _PHYS_TYPES[1:]:
        phys_type = phys_type | (tok_type == TY[name])
    present = mt_n[..., L['PRESENT']] > 0.5
    my = dict(present=present,
              computed=o.where(generic, (tok_type >= 0) & o.take(T['hp_ok'], safe_type), o.take(T['mv_computed'], prim))
              & present,
              bp=o.where(generic, o.take(T['hp_bp'], safe_type), o.take(T['mv_bp'], prim)),
              type=o.where(generic, tok_type, o.take(T['mv_type'], prim)),
              phys=o.where(generic, phys_type, o.take(T['mv_phys'], prim)),
              special=o.where(generic, 0, o.take(T['mv_special'], prim)),
              hits=o.where(generic, 1, o.take(T['mv_hits'], prim)),
              acc=o.where(generic, 100, o.take(T['mv_acc'], prim)),
              high_crit=~generic & o.take(T['mv_high_crit'], prim),
              ko_n=generic | o.take(T['mv_ko_n'], prim),
              drop_stat=o.where(generic, 0, o.take(T['mv_drop_stat'], prim)),
              drop=o.where(generic, 0, o.take(T['mv_drop'], prim)))
    weather = o.maximum(o.take(T['wx'], cats[:, 0, L['FIELD_WEATHER']]), 0)
    sw_c, sw_n = cats[:, 17:22], nums[:, 17:22]
    match = ((sw_c[..., 0][:, :, None] == own_c[..., 0][:, None, :]) & own['present'][:, None, :]
             & ~own['active'][:, None, :])
    sw_own = o.where(o.any(match, -1), o.argmax(match, -1), -1)
    sw_ok = (sw_n[..., L['PRESENT']] > 0.5) & (sw_own >= 0)
    return own, opp, my, weather, sw_ok, sw_own


def _move_view(o, T, move_cats):
    return {name: o.take(T['mv_' + name], move_cats) for name in MOVE_KEYS}


def _speed(o, d, weather, known, suppressed):
    spe = _boosted(o, d['spe'], d['b_spe'])
    doubled = known & ~suppressed & (((d['ability'] == AB['swiftswim']) & (weather == WX['raindance']))
                                    | ((d['ability'] == AB['chlorophyll']) & (weather == WX['sunnyday'])))
    spe = o.where(doubled, spe * 2, spe)
    return o.where(d['status'] == ST['par'], _fdiv(spe, 4), spe)


def _target(o, d, weather, suppressed):
    """Residual parameters of a defender dict (fields broadcast to the pair shape)."""
    mh = o.maximum(d['max_hp'], 1)
    sixteenth = o.maximum(_fdiv(mh, 16), 1)
    sand_immune = (_is(d['d1'], (TY['rock'], TY['ground'], TY['steel']))
                   | _is(d['d2'], (TY['rock'], TY['ground'], TY['steel'])) | (d['ability'] == AB['sandveil']))
    sand = o.where((weather == WX['sandstorm']) & ~suppressed & ~sand_immune, sixteenth, 0)
    status = d['status']
    return dict(hp=d['hp'], max_hp=mh, sand=sand, heal=sixteenth, lefties=d['leftovers'],
                status_dmg=o.where(_is(status, (ST['psn'], ST['brn'])), o.maximum(_fdiv(mh, 8), 1), 0),
                tox_unit=o.where(status == ST['tox'], sixteenth, 0), tox_stage=d['tox_stage'])


def _phases(o, mv, weather, suppressed):
    """Residual phases between repeated uses: 2 for Hyper Beam (recharge) and Solar Beam outside sun."""
    sun = (weather == WX['sunnyday']) & ~suppressed
    two = (mv['special'] == 6) | ((mv['special'] == 3) & ~sun)
    return o.where(two, 2, 0 * mv['special'] + 1)


def variants(o, T, att, mv, dfn, weather, *, steps=1):
    """One damage() call for (non-crit, crit) x repeated uses 0..steps-1 on a trailing axis.

    Returns (flags of the plain hit, [(base_nc, base_c) per use]); flags are damage()'s immune/eff_e/stab/computed.
    """
    n = 2 * steps
    crit = o.constant(('crit', n), lambda: np.arange(n) % 2 == 1)
    drop = o.constant(('drop', n), lambda: (np.arange(n) // 2).astype(np.int32))
    last = lambda d: {k: v[..., None] for k, v in d.items()}
    out = damage(o, T, last(att), last(mv), last(dfn), weather[..., None], crit=crit, drop_steps=drop)
    base = out['base']
    pairs = [(base[..., 2 * s], base[..., 2 * s + 1]) for s in range(steps)]
    flags = {k: v[..., 0] for k, v in out.items() if k != 'base'}
    return flags, pairs


def _bc(o, d, shape, keys=None):
    return {k: o.broadcast_to(v, shape) for k, v in d.items() if keys is None or k in keys}


def compute(cats, nums, T, ops, *, want_raw=False):
    """Raw features [B,29,K] float32 and validity channels G [B,29,6] bool, before normalization.

    cats: [B,29,41] or [B,1,29,41] integers; nums: matching float32; T: device_tables(tables, ops).
    """
    o = ops
    if len(cats.shape) == 4:
        cats, nums = cats[:, 0], nums[:, 0]
    if o.name == 'torch' and o.device != cats.device:
        o.device = cats.device
    cats, nums = o.i32(cats), o.f32(nums)
    own, opp, my, W, sw_ok, sw_own = _decode(o, cats, nums, T)
    B = cats.shape[0]
    own_act = own['active'] & own['present']
    has_my, my_idx = o.any(own_act, -1), o.argmax(own_act, -1)
    opp_act = opp['active'] & opp['present']
    has_opp, opp_idx = o.any(opp_act, -1), o.argmax(opp_act, -1)
    me = {k: _gather1(o, v, my_idx) for k, v in own.items()}
    them = {k: _gather1(o, v, opp_idx) for k, v in opp.items()}
    neg = -1.0
    best_over = lambda x, valid, axis: o.maximum(o.amax(o.where(valid, x, neg), axis), 0.0)

    # (1) my four moves vs every opponent token [B,4,6]
    att1 = {k: me[k][:, None, None] for k in ATT_KEYS}
    dfn1 = {k: opp[k][:, None, :] for k in DEF_KEYS}
    mv1 = {k: v[:, :, None] for k, v in my.items()}
    W1 = W[:, None, None]
    sup1 = _is(att1['ability'], SUPPRESSORS) | _is(dfn1['ability'], SUPPRESSORS)
    flags1, ((nc1, c1),) = variants(o, T, att1, mv1, dfn1, W1)
    mine = dict(flags1, base=nc1)
    mine_c = dict(base=c1)
    shape1 = tuple(mine['base'].shape)
    mine_valid = (my['present'][:, :, None] & has_my[:, None, None] & me['ok'][:, None, None]
                  & opp['ok'][:, None, :] & mine['computed'])
    acc1 = o.broadcast_to(hit_chance(o, mv1, att1, dfn1, W1, sup1), shape1)
    pc1 = o.broadcast_to(crit_chance(o, mv1, att1, dfn1), shape1)
    hits1 = o.broadcast_to(mv1['hits'], shape1)
    hp_opp = opp['hp'][:, None, :]
    ko1_1 = single_ko1(o, mine['base'], mine_c['base'], acc1, pc1, hp_opp, hits1)

    # (2) each opponent token's first four revealed moves vs every own token [B,6,4,6]
    m_idx, m_has = _compact4(o, opp['revealed'])
    opp_moves4 = o.take_last(opp['moves'], m_idx)
    mv2 = {k: v[:, :, :, None] for k, v in _move_view(o, T, opp_moves4).items()}
    att2 = {k: opp[k][:, :, None, None] for k in ATT_KEYS}
    dfn2 = {k: own[k][:, None, None, :] for k in DEF_KEYS}
    W2 = W[:, None, None, None]
    sup2 = _is(att2['ability'], SUPPRESSORS) | _is(dfn2['ability'], SUPPRESSORS)
    flags2, ((nc2, c2),) = variants(o, T, att2, mv2, dfn2, W2)
    theirs = dict(flags2, base=nc2)
    theirs_c = dict(base=c2)
    shape2 = tuple(theirs['base'].shape)
    theirs_valid = (m_has[:, :, :, None] & opp['ok'][:, :, None, None] & own['ok'][:, None, None, :]
                    & theirs['computed'])
    acc2 = o.broadcast_to(hit_chance(o, mv2, att2, dfn2, W2, sup2), shape2)
    pc2 = o.broadcast_to(crit_chance(o, mv2, att2, dfn2), shape2)
    hits2 = o.broadcast_to(mv2['hits'], shape2)
    hp_own = own['hp'][:, None, None, :]
    ko1_2 = single_ko1(o, theirs['base'], theirs_c['base'], acc2, pc2, hp_own, hits2)

    # ---- Group A: my moves vs the opponent active [B,4]
    sel_a = lambda x: _gather1(o, o.moveaxis(o.broadcast_to(x, shape1), 2, 1), opp_idx)
    a_valid = sel_a(mine_valid) & has_opp[:, None]
    shape_a = tuple(a_valid.shape)
    nc_a, c_a = sel_a(mine['base']), sel_a(mine_c['base'])
    hits_a, acc_a, pc_a = sel_a(hits1), sel_a(acc1), sel_a(pc1)
    hp_t = them['hp'][:, None]
    cur = o.f32(o.maximum(hp_t, 1))
    a_min, a_max = roll(o, nc_a, 85) * hits_a, roll(o, nc_a, 100) * hits_a
    a_cmin, a_cmax = roll(o, c_a, 85) * hits_a, roll(o, c_a, 100) * hits_a
    a_imm = sel_a(mine['immune'])
    mid = (o.f32(a_min) + o.f32(a_max)) / 2.0
    safe_mid = o.where(mid > 0, mid, 1.0)
    hits_to_ko = o.where(mid > 0, o.minimum(-o.floor(-(cur / safe_mid)), 8.0), 8.0)
    sup_a = sel_a(sup1)
    att_a = {k: o.broadcast_to(me[k][:, None], shape_a) for k in ATT_KEYS}
    dfn_a = {k: o.broadcast_to(them[k][:, None], shape_a) for k in DEF_KEYS}
    mv_a = _bc(o, my, shape_a)
    tgt_a = _target(o, {k: o.broadcast_to(them[k][:, None], shape_a) for k in
                        ('hp', 'max_hp', 'd1', 'd2', 'ability', 'status', 'tox_stage', 'leftovers')}, W[:, None], sup_a)
    ko1_a, ko2_a, ko3_a = ko_probabilities(
        o, variants(o, T, att_a, mv_a, dfn_a, W[:, None], steps=3)[1], acc_a, pc_a, tgt_a, knockoff=mv_a['special'] == 7,
        sticky=dfn_a['ability'] == AB['stickyhold'], phases=_phases(o, mv_a, W[:, None], sup_a))
    ko1_a = sel_a(ko1_1)
    kon_a = mv_a['ko_n'] & a_valid
    exp_a = ((1.0 - pc_a) * mean_roll(o, nc_a) + pc_a * mean_roll(o, c_a)) * o.f32(hits_a)
    # worst case for my attack: each possible (unknown) ability of the opponent active, with Soul Dew if possible
    ab_b_t, it_b_t = them['ab_buckets'], them['it_buckets']
    souldew_possible = ~them['rev_it'] & o.any(o.take(T['it'], it_b_t) == IT['souldew'], -1)
    w_nc, w_c = nc_a, c_a
    for bucket in range(2):
        alt = o.where(them['ab_known'] | (ab_b_t[:, bucket] == 0), them['ability'], o.take(T['ab'], ab_b_t[:, bucket]))
        dfn_w = dict(dfn_a, ability=o.broadcast_to(alt[:, None], shape_a),
                     item=o.where(o.broadcast_to(souldew_possible[:, None], shape_a), IT['souldew'], dfn_a['item']))
        _, ((n_, c_),) = variants(o, T, att_a, mv_a, dfn_w, W[:, None])
        lower = n_ < w_nc
        w_nc, w_c = o.where(lower, n_, w_nc), o.where(lower, c_, w_c)
    a_wmax = roll(o, w_nc, 100) * hits_a
    a_wko1 = single_ko1(o, w_nc, w_c, acc_a, pc_a, hp_t, hits_a)
    frac = lambda x, den: o.clip(o.f32(x) / den, 0.0, 4.0)
    va = o.f32(a_valid)
    A = dict(
        A_computed=va, A_log2_eff=o.where(a_imm, -3.0, o.f32(sel_a(mine['eff_e']))), A_immune=o.f32(a_imm),
        A_stab=o.f32(sel_a(mine['stab'])), A_min_frac=frac(a_min, cur), A_max_frac=frac(a_max, cur),
        A_guaranteed_ko=o.f32(a_min >= hp_t), A_possible_ko=o.f32(a_max >= hp_t), A_hits_to_ko=hits_to_ko / 8.0,
        A_def_mod_possible=o.f32(o.broadcast_to(them['def_mod_possible'][:, None], shape_a)), A_accuracy=acc_a,
        A_crit_chance=pc_a, A_ko1=ko1_a, A_ko_n_computed=o.f32(kon_a), A_ko2=o.where(kon_a, ko2_a, 0.0),
        A_ko3=o.where(kon_a, ko3_a, 0.0), A_expected_frac=o.clip(exp_a / cur, 0.0, 4.0),
        A_crit_min_frac=frac(a_cmin, cur), A_crit_max_frac=frac(a_cmax, cur), A_worst_max_frac=frac(a_wmax, cur),
        A_worst_ko1=a_wko1,
        A_leftovers_possible=o.f32(o.broadcast_to(them['leftovers_possible'][:, None], shape_a)))
    block_a = o.stack([A[n] for n in A_COLUMNS], -1) * va[..., None]

    # ---- incoming: the opponent active's moves vs each own token [B,4,6]
    sel_t = lambda x: _gather1(o, o.broadcast_to(x, shape2), opp_idx)
    t_valid = sel_t(theirs_valid) & has_opp[:, None, None]
    shape_t = tuple(t_valid.shape)
    nc_t, c_t = sel_t(theirs['base']), sel_t(theirs_c['base'])
    hits_t, acc_t, pc_t = sel_t(hits2), sel_t(acc2), sel_t(pc2)
    hp_mine = own['hp'][:, None, :]
    cur_mine = o.f32(o.maximum(hp_mine, 1))
    t_min, t_max = roll(o, nc_t, 85) * hits_t, roll(o, nc_t, 100) * hits_t
    att_t = {k: o.broadcast_to(them[k][:, None, None], shape_t) for k in ATT_KEYS}
    dfn_t = {k: o.broadcast_to(own[k][:, None, :], shape_t) for k in DEF_KEYS}
    mv_t = {k: o.broadcast_to(sel_t(v), shape_t) for k, v in mv2.items()}
    sup_t = sel_t(sup2)
    tgt_t = _target(o, {k: o.broadcast_to(own[k][:, None, :], shape_t) for k in
                        ('hp', 'max_hp', 'd1', 'd2', 'ability', 'status', 'tox_stage', 'leftovers')},
                    W[:, None, None], sup_t)
    # a switch-in's toxic counter restarts at 0 (tox onSwitchIn)
    tgt_t['tox_stage'] = o.where(o.broadcast_to(own['active'][:, None, :], shape_t), tgt_t['tox_stage'], 0)
    _, ko2_t, ko3_t = ko_probabilities(
        o, variants(o, T, att_t, mv_t, dfn_t, W[:, None, None], steps=3)[1], acc_t, pc_t, tgt_t,
        knockoff=mv_t['special'] == 7,
        sticky=dfn_t['ability'] == AB['stickyhold'], phases=_phases(o, mv_t, W[:, None, None], sup_t))
    ko1_t = sel_t(ko1_2)
    kon_t = t_valid & mv_t['ko_n']
    # worst case for the opponent's attack: its best possible item for the move, each possible ability
    best_item, best_type = _best_item(o, T, them, mv_t, shape_t)
    w_nc, w_c = nc_t, c_t
    for bucket in range(2):
        alt = o.where(them['ab_known'] | (ab_b_t[:, bucket] == 0), them['ability'], o.take(T['ab'], ab_b_t[:, bucket]))
        att_w = dict(att_t, ability=o.broadcast_to(alt[:, None, None], shape_t), item=best_item, it_type=best_type)
        _, ((n_, c_),) = variants(o, T, att_w, mv_t, dfn_t, W[:, None, None])
        higher = n_ > w_nc
        w_nc, w_c = o.where(higher, n_, w_nc), o.where(higher, c_, w_c)
    t_wmax = roll(o, w_nc, 100) * hits_t
    t_wko1 = single_ko1(o, w_nc, w_c, acc_t, pc_t, hp_mine, hits_t)
    in_any, in_kon = o.any(t_valid, 1), o.any(kon_t, 1)
    in_max = best_over(frac(t_max, cur_mine), t_valid, 1)
    in_g, in_p = o.any(t_valid & (t_min >= hp_mine), 1), o.any(t_valid & (t_max >= hp_mine), 1)
    in_ko1, in_ko2, in_ko3 = best_over(ko1_t, t_valid, 1), best_over(ko2_t, kon_t, 1), best_over(ko3_t, kon_t, 1)
    in_wmax, in_wko1 = best_over(frac(t_wmax, cur_mine), t_valid, 1), best_over(t_wko1, t_valid, 1)

    # ---- type proxies and speed
    def best_eff(a1, a2, d1, d2):
        def one(a):
            s = o.clip(a, 0, 16)
            e = (o.where(d1 >= 0, o.take(T['eff_e'], s * 17 + o.clip(d1, 0, 16)), 0)
                 + o.where(d2 >= 0, o.take(T['eff_e'], s * 17 + o.clip(d2, 0, 16)), 0))
            z = (((d1 >= 0) & o.take(T['eff_zero'], s * 17 + o.clip(d1, 0, 16)))
                 | ((d2 >= 0) & o.take(T['eff_zero'], s * 17 + o.clip(d2, 0, 16))))
            return o.where(a < 0, -9.0, o.where(z, -3.0, o.f32(e)))
        b = o.maximum(one(a1), one(a2))
        return o.where(b < -5.0, 0.0, b)

    opp_vs_own = best_eff(them['d1'][:, None], them['d2'][:, None], own['d1'], own['d2'])
    own_vs_opp = best_eff(own['d1'], own['d2'], them['d1'][:, None], them['d2'][:, None])
    sup_field = (_is(me['ability'], SUPPRESSORS) | _is(them['ability'], SUPPRESSORS))[:, None]
    own_spe = _speed(o, own, W[:, None], own['ab_known'], sup_field)
    opp_spe = _speed(o, opp, W[:, None], opp['ab_known'], sup_field)
    them_spe = _gather1(o, opp_spe, opp_idx)[:, None]
    spd_ok = own['ok'] & has_opp[:, None] & them['ok'][:, None] & (them_spe > 0) & (own_spe > 0)
    spd_sign = o.f32(o.sign(own_spe - them_spe))
    spd_log = o.clip(o.log(o.f32(o.maximum(own_spe, 1)) / o.f32(o.maximum(them_spe, 1))), -3.0, 3.0)

    # ---- own bench moves vs the opponent active (self_moves observation) [B,6,4]
    s_idx, s_has = _compact4(o, own['move_ok'])
    mv3 = _move_view(o, T, o.take_last(own['moves'], s_idx))
    shape_s = tuple(s_has.shape)
    att3 = {k: o.broadcast_to(own[k][:, :, None], shape_s) for k in ATT_KEYS}
    dfn3 = {k: o.broadcast_to(them[k][:, None, None], shape_s) for k in DEF_KEYS}
    sup3 = _is(att3['ability'], SUPPRESSORS) | _is(dfn3['ability'], SUPPRESSORS)
    flags3, ((nc3, c3),) = variants(o, T, att3, mv3, dfn3, W[:, None, None])
    s_dmg = dict(flags3, base=nc3)
    s_dmg_c = dict(base=c3)
    s_valid = s_has & own['ok'][:, :, None] & has_opp[:, None, None] & them['ok'][:, None, None] & s_dmg['computed']
    acc_s = hit_chance(o, mv3, att3, dfn3, W[:, None, None], sup3)
    pc_s = crit_chance(o, mv3, att3, dfn3)
    hp_ts = them['hp'][:, None, None]
    cur_ts = o.f32(o.maximum(hp_ts, 1))
    s_ko1 = single_ko1(o, s_dmg['base'], s_dmg_c['base'], acc_s, pc_s, hp_ts, mv3['hits'])
    s_exp = ((1.0 - pc_s) * mean_roll(o, s_dmg['base']) + pc_s * mean_roll(o, s_dmg_c['base'])) * o.f32(mv3['hits'])
    own_any = o.any(s_valid, -1)
    own_maxf = best_over(frac(roll(o, s_dmg['base'], 100) * mv3['hits'], cur_ts), s_valid, -1)
    own_ko1, own_exp = best_over(s_ko1, s_valid, -1), best_over(o.clip(s_exp / cur_ts, 0.0, 4.0), s_valid, -1)

    # ---- Group B on the switch tokens [B,5]
    gsw = lambda x: o.take_last(x, o.maximum(sw_own, 0))
    sw_valid = sw_ok & gsw(own['ok']) & has_opp[:, None]
    in_okf, kon_okf, own_okf, spd_f = (o.f32(gsw(in_any)), o.f32(gsw(in_kon)), o.f32(gsw(own_any)),
                                       o.f32(gsw(spd_ok)))
    shape_b = tuple(sw_valid.shape)
    Bv = dict(
        B_in_computed=in_okf, B_in_max_frac=gsw(in_max) * in_okf, B_opp_types_eff=gsw(opp_vs_own),
        B_own_types_eff=gsw(own_vs_opp), B_speed_sign=gsw(spd_sign) * spd_f, B_speed_log=gsw(spd_log) * spd_f,
        B_off_item_possible=o.f32(o.broadcast_to(them['off_it_possible'][:, None], shape_b)),
        B_off_ability_possible=o.f32(o.broadcast_to(them['off_ab_possible'][:, None], shape_b)),
        B_in_ko1=gsw(in_ko1) * in_okf, B_in_ko_n_computed=kon_okf, B_in_ko2=gsw(in_ko2) * kon_okf,
        B_in_ko3=gsw(in_ko3) * kon_okf, B_in_worst_max_frac=gsw(in_wmax) * in_okf,
        B_in_worst_ko1=gsw(in_wko1) * in_okf, B_own_computed=own_okf, B_own_max_frac=gsw(own_maxf) * own_okf,
        B_own_ko1=gsw(own_ko1) * own_okf, B_own_expected_frac=gsw(own_exp) * own_okf)
    block_b = o.stack([Bv[n] for n in B_COLUMNS], -1) * o.f32(sw_valid)[..., None]

    # ---- Group C on both active tokens [B]
    gme = lambda x: _gather1(o, x, my_idx)
    c_ok = has_my & has_opp
    opp_okf, opp_konf = o.f32(gme(in_any)), o.f32(gme(in_kon))
    my_okf, my_konf = o.f32(o.any(a_valid, 1)), o.f32(o.any(kon_a, 1))
    c_spd = gme(spd_ok)
    c_spdf = o.f32(c_spd)
    Cv = dict(
        C_speed_sign=gme(spd_sign) * c_spdf, C_speed_log=gme(spd_log) * c_spdf, C_opp_computed=opp_okf,
        C_opp_max_frac=gme(in_max) * opp_okf, C_opp_guaranteed_ko=o.f32(gme(in_g)) * opp_okf,
        C_opp_possible_ko=o.f32(gme(in_p)) * opp_okf, C_opp_ko1=gme(in_ko1) * opp_okf, C_opp_ko_n_computed=opp_konf,
        C_opp_ko2=gme(in_ko2) * opp_konf, C_opp_ko3=gme(in_ko3) * opp_konf,
        C_opp_worst_max_frac=gme(in_wmax) * opp_okf, C_opp_worst_ko1=gme(in_wko1) * opp_okf,
        C_my_computed=my_okf, C_my_max_frac=best_over(frac(a_max, cur), a_valid, 1) * my_okf,
        C_my_guaranteed_ko=o.f32(o.any(a_valid & (a_min >= hp_t), 1)) * my_okf,
        C_my_possible_ko=o.f32(o.any(a_valid & (a_max >= hp_t), 1)) * my_okf,
        C_my_ko1=best_over(ko1_a, a_valid, 1) * my_okf, C_my_ko_n_computed=my_konf,
        C_my_ko2=best_over(ko2_a, kon_a, 1) * my_konf, C_my_ko3=best_over(ko3_a, kon_a, 1) * my_konf,
        C_my_expected_frac=best_over(o.clip(exp_a / cur, 0.0, 4.0), a_valid, 1) * my_okf)
    block_c = o.stack([Cv[n] for n in C_COLUMNS], -1) * o.f32(c_ok)[:, None]

    # ---- Group D on the present opponent bench tokens [B,6]
    sel_me = lambda x: _gather1(o, o.moveaxis(o.broadcast_to(x, shape2), 3, 1), my_idx)       # [B,6,4]
    d_valid = sel_me(theirs_valid) & has_my[:, None, None]
    my_cur = o.f32(o.maximum(me['hp'], 1))[:, None, None]
    their_ok = o.any(d_valid, -1)
    Dv = dict(D_their_computed=o.f32(their_ok),
              D_their_max_frac=best_over(frac(roll(o, sel_me(theirs['base']), 100) * sel_me(hits2), my_cur),
                                         d_valid, -1),
              D_their_ko1=best_over(sel_me(ko1_2), d_valid, -1))
    my_on_ok = o.any(mine_valid, 1)
    opp_cur = o.f32(o.maximum(opp['hp'], 1))[:, None, :]
    Dv.update(D_my_computed=o.f32(my_on_ok),
              D_my_max_frac=best_over(frac(roll(o, mine['base'], 100) * hits1, opp_cur), mine_valid, 1),
              D_my_ko1=best_over(ko1_1, mine_valid, 1))
    bench = opp['present'] & ~opp['active'] & opp['ok']
    block_d = o.stack([Dv[n] for n in D_COLUMNS], -1) * o.f32(bench)[..., None]

    # ---- assemble [B,29,K] by concatenation (no scatters)
    nA, nB, nC, nD = len(A_COLUMNS), len(B_COLUMNS), len(C_COLUMNS), len(D_COLUMNS)
    z = lambda n, width: o.zeros((B, n, width), 'f')
    onehot_my = o.f32(o.arange(6)[None, :] == my_idx[:, None]) * o.f32(has_my)[:, None]
    onehot_opp = o.f32(o.arange(6)[None, :] == opp_idx[:, None]) * o.f32(has_opp)[:, None]
    own_tok = o.concat([z(6, nA + nB), onehot_my[..., None] * block_c[:, None, :], z(6, nD)], -1)
    opp_tok = o.concat([z(6, nA + nB), onehot_opp[..., None] * block_c[:, None, :], block_d], -1)
    move_tok = o.concat([block_a, z(4, nB + nC + nD)], -1)
    sw_tok = o.concat([z(5, nA), block_b, z(5, nC + nD)], -1)
    F = o.concat([z(1, K), own_tok, opp_tok, move_tok, sw_tok, z(7, K)], 1)
    zb = lambda n: o.zeros((B, n), 'b')
    my_tok = (o.arange(6)[None, :] == my_idx[:, None]) & has_my[:, None]
    op_tok = (o.arange(6)[None, :] == opp_idx[:, None]) & has_opp[:, None]
    ch = [zb(29)] * 6
    ch[0] = o.concat([zb(13), a_valid, zb(12)], 1)
    ch[1] = o.concat([zb(17), sw_valid, zb(7)], 1)
    ch[2] = o.concat([zb(17), sw_valid & gsw(spd_ok), zb(7)], 1)
    ch[3] = o.concat([zb(1), my_tok & c_ok[:, None], op_tok & c_ok[:, None], zb(16)], 1)
    ch[4] = o.concat([zb(1), my_tok & (c_ok & c_spd)[:, None], op_tok & (c_ok & c_spd)[:, None], zb(16)], 1)
    ch[5] = o.concat([zb(7), bench, zb(16)], 1)
    G = o.stack(ch, -1)
    raw = None
    if want_raw:
        raw = dict(mine=mine, mine_c=mine_c, mine_valid=mine_valid, acc1=acc1, pc1=pc1, theirs=theirs,
                   theirs_c=theirs_c, theirs_valid=theirs_valid, acc2=acc2, pc2=pc2, opp_moves4=opp_moves4,
                   s_dmg=s_dmg, s_dmg_c=s_dmg_c, s_valid=s_valid, acc_s=acc_s, pc_s=pc_s, own_idx4=s_idx,
                   ko_a=(ko1_a, ko2_a, ko3_a, kon_a, a_valid), ko_t=(ko1_t, ko2_t, ko3_t, kon_t, t_valid),
                   my_idx=my_idx, opp_idx=opp_idx, has_my=has_my, has_opp=has_opp, weather=W, sw_own=sw_own,
                   sw_valid=sw_valid, opp_hp=opp['hp'], opp_max_hp=opp['max_hp'])
    return F, G, raw


def _best_item(o, T, them, mv, shape):
    """The opponent active's possible item with the largest attack factor for each move (its item if revealed)."""
    phys, mtype = mv['phys'], mv['type']
    sp = o.broadcast_to(them['sp_special'][:, None, None], shape)

    def factor(code, ctype):
        return o.where((code == IT['choiceband']) & phys, 1500,
               o.where((code == IT['thickclub']) & phys & (sp == 1), 2000,
               o.where((code == IT['lightball']) & ~phys & (sp == 2), 2000,
               o.where((code == IT['souldew']) & ~phys & (sp == 3), 1500,
               o.where((code == IT['typeboost']) & (ctype == mtype), 1100, 0 * code + 1000)))))

    revealed = o.broadcast_to(them['rev_it'][:, None, None], shape)
    item = o.broadcast_to(them['item'][:, None, None], shape)
    itype = o.broadcast_to(them['it_type'][:, None, None], shape)
    best, btype = o.where(revealed, item, 0 * item), o.where(revealed, itype, 0 * itype - 1)
    score = o.where(revealed, factor(item, itype), 0 * item + 1000)
    for k in range(6):
        row = them['it_buckets'][:, k]
        code = o.broadcast_to(o.take(T['it'], row)[:, None, None], shape)
        ctype = o.broadcast_to(o.take(T['it_type'], row)[:, None, None], shape)
        f = factor(code, ctype)
        take = ~revealed & (f > score)
        best, btype, score = o.where(take, code, best), o.where(take, ctype, btype), o.where(take, f, score)
    return best, btype


def normalize(F, G, ops):
    """Fixed standardization of the continuous columns on their valid entries; 0 elsewhere."""
    o = ops
    cols = []
    for j, name in enumerate(COLUMNS):
        x = F[..., j]
        if name in NORM:
            mu, sd = NORM[name]
            channel, flag = VALIDITY[name]
            mask = G[..., channel]
            if flag is not None:
                mask = mask & (F[..., COL[flag]] > 0.5)
            x = o.where(mask, (x - mu) / sd, 0.0)
        cols.append(x)
    return o.stack(cols, -1)


def features(cats, nums, T, ops):
    """Normalized calculator features [B,29,K] float32 (the model input)."""
    F, G, _ = compute(cats, nums, T, ops)
    return normalize(F, G, ops)
