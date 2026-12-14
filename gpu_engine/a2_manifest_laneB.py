"""Structural writer inventory rows for the A2 observation-parity manifest: opponent tokens 7-12 and the posterior
tail 23-28, for the device (D), wire (W) and Python (P) readers under the recipe combinations off / sm / sm_law3.

Every citation below is hand-read at the baseline commit. This script only expands the hand-authored inventory to one
row per (recipe, role, kind, column, reader), collapses runs of identical zero / unreachable rows into explicit column
ranges, checks the result (complete, no overlap, exactly one evidence kind per row) and writes the JSON. It needs the
standard library and the pokezero.showdown column constants only.

usage: python -B gpu_engine/a2_manifest_laneB.py --out OUT.json [--summary OUT.tsv] [--source-width N --source-identity ID --source-width-evidence RUN]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys

from pokezero import showdown as S

BASELINE = '7b8b6c4095e8677175b0e975bf10c0082e228800'
SCHEMA = 'pokezero.a2.manifest.v1'
RECIPES = ('off', 'sm', 'sm_law3')
READERS = ('D', 'W', 'P')
ROLES = {'opponent': (7, 13), 'tail': (23, 29)}
NUMERIC, CATEGORICAL = 132, 41
EVIDENCE_KINDS = ('witness', 'unreachable', 'zero', 'delegated', 'outstanding')

# ---------------------------------------------------------------- source files (paths at the baseline)
D_ENC = 'gpu_engine/engine_device_observation.py'
D_BEL = 'gpu_engine/engine_device_belief.py'
D_TR = 'gpu_engine/engine_device_trackers.py'
D_HK = 'gpu_engine/engine_device_public_hooks.py'
D_FT = 'gpu_engine/engine_device_features.py'
W_ENC = 'gpu_engine/v4_encoder.py'
W_ASM = 'gpu_engine/v4_assembly.py'
W_TEAM = 'gpu_engine/public_team.py'
W_MON = 'gpu_engine/public_mon_state.py'
W_BF = 'gpu_engine/public_belief_features.py'
W_PB = 'gpu_engine/public_belief.py'
W_EXP = 'gpu_engine/public_expected_stats.py'
W_EX = 'gpu_engine/public_exact.py'
W_SUB = 'gpu_engine/public_substitute.py'
W_TEN = 'gpu_engine/public_tendency.py'
W_TYP = 'gpu_engine/public_types.py'
W_V5 = 'gpu_engine/v5_observation.py'
W_SPF = 'gpu_engine/set_posterior_features.py'
W_DSP = 'gpu_engine/device_set_posterior.py'
P_SD = 'src/pokezero/showdown.py'
P_BEL = 'src/pokezero/belief.py'
P_LAW = 'src/pokezero/set_posterior_law_fold.py'


def c(path, lines):
    return f'{path}:{lines}'


# Placement of every opponent cell (token 7-12) by reader.
D_OPP = [c(D_ENC, '349-350'), c(D_ENC, '359'), c(D_ENC, '547')]
W_OPP = [c(W_ASM, '64-77'), c(W_ENC, '663-666')]
P_OPP = [c(P_SD, '4658-4707'), c(P_SD, '5933-5945')]
# Law (set_posterior_law 3) replacement of the belief support, by reader.
D_LAW = [c(D_BEL, '177-342'), c(D_BEL, '355')]
W_LAW = [c(W_ENC, '562-570'), c(W_ENC, '578'), c(W_SPF, '173-195')]
P_LAW_W = [c(P_SD, '4199-4206'), c(P_LAW, '114-144')]
# Set-source reads (structural), by reader.
SRC_D_BELIEF = [c(D_BEL, '120-146'), c(D_BEL, '152-153'), c(D_BEL, '349-351')]
SRC_W_BELIEF = [c(W_ENC, '537'), c(W_ENC, '555'), c(W_BF, '159'), c(W_BF, '172-182')]
SRC_P_BELIEF = [c(P_BEL, '2063-2096')]
SRC_D_LAW = [c(D_BEL, '184-189'), c(D_BEL, '219-241')]
SRC_W_LAW = [c(W_SPF, '188')]
SRC_P_LAW = [c(P_LAW, '128-143')]

# ---------------------------------------------------------------- directed witnesses (scenario/case_id/step)
SECOND = 'scott/parity-secondderiv'
WIT = 'scott/a2-witnesses'
REFS = {
    'pin_n1_spikes_df_second_ko_queued_runswitch/base/4': (SECOND, 0, 'hp_percent of side 1 = 88 after Spikes'),
    'attract_source_baton/base/3': (SECOND, 1, 'active_slot of side 0 moves to 1 (Baton Pass)'),
    'pin_n12_pursuit_dbond_no_bench/pursuit_roll=0/12': (SECOND, 0, 'side 1 active fainted'),
    'pin_n14_df_faster_intimidate_vs_slower_spikes_ko/base/7': (SECOND, None,
        'obs 0: side 1 entrant present false->true; obs 1: side 0 original_ability "" -> intimidate'),
    'pin_whiteherb_intimidate_lead/dmg=0/0': (SECOND, 0, 'first view of the side 1 lead (level 75; species, base stats, role, types)'),
    'attract_move/cant=0/0': ('scenario at baseline (gpu_engine/effect_probes/attract_move.json)', None,
        'declared genders: obs 0 sees Clefable (F), obs 1 sees Alakazam (M)'),
    'attract_move/cant=0/1': (SECOND, 0, 'sub_present of side 1 true'),
    'transform_boosts/base/2': (SECOND, 0, 'side 1 boosts atk +2, def +2, spe -2'),
    'transform_basic/base/1': (SECOND, 1, 'side 0 transformed, transform_species snorlax (donor species, base stats, types)'),
    'pin_n28_weatherchange_eqspeed_forecast_vs_other/initial_tie=0/1': (SECOND, 0, 'side 1 Castform types Normal -> Water, species castform -> castformrainy'),
    'pin_n12_pursuit_dbond_lastmon_no_spikes/pursuit_roll=0/12': (SECOND, 0, 'side 1 entrant Tyranitar (Rock/Dark): second type slot'),
    'a2_slp_early_bird/dur=2/8': (WIT, 1, 'status of side 0 "" -> slp'),
    'pin_knockoff_trick_hypno/dmg=0/2': (WIT, 0, 'side 1 item.revealed leftovers, item.possession true'),
    'pin_knockoff_trick_hypno/dmg=0/4': (WIT, 0, 'side 1 item.removed true, item.possession false (Knock Off)'),
    'a2_pp_pressure_clamp/base/1': (WIT, 1, 'side 0 Kangaskhan declares Encore: first revealed move; lexical rank 0 of its single literal variant {encore, protect, seismictoss, splash}'),
    'a2_pp_pressure_clamp/base/3': (WIT, 1, 'side 0 Kangaskhan declares Splash: lexical rank 3 of its single literal variant'),
    'a2_rb_pp_pressure_sleeptalk/base/0': (WIT + ' @ a0433f69 (randbat-legal)', None,
        'real bound source, first view: obs 1 sees Snorlax (6 variants: abilities immunity/thickfat, items '
        'choiceband/leftovers, 7 moves); obs 0 sees Suicune (4 variants, 7 moves)'),
    'a2_rb_pp_pressure_sleeptalk/base/1': (WIT + ' @ a0433f69 (randbat-legal)', None,
        'obs 1: Snorlax reveals Curse (5 variants left, one item, Curse at bucket 1); obs 0: Suicune reveals Surf '
        '(bucket 6 of its 7-move union under the hard support)'),
    'a2_rb_pp_pressure_sleeptalk/base/2': (WIT + ' @ a0433f69 (randbat-legal)', None,
        'obs 1: Snorlax reveals Rest (3 variants, 5-move union); obs 0: opponent Suicune at +1 SpA and +1 SpD after its first '
        'Calm Mind (+1 more at each of steps 3-5)'),
    'a2_rb_pp_pressure_sleeptalk/base/3': (WIT + ' @ a0433f69 (randbat-legal)', 1,
        'Snorlax reveals Sleep Talk: 1 variant {bodyslam, curse, rest, sleeptalk}; Rest at bucket 2, Sleep Talk at 3'),
    'a2_rb_item_knockoff_trick/base/1': (WIT + ' @ a0433f69 (randbat-legal)', 1,
        'Sableye reveals Knock Off: 1 variant left, Knock Off at bucket 0'),
    'a2_rb_item_knockoff_trick/base/2': (WIT + ' @ a0433f69 (randbat-legal)', None,
        'obs 1: Sableye reveals Recover (bucket 1, 1 variant); obs 0: Kecleon reveals Trick (bucket 4 of its 5-move union, 3 variants)'),
    'a2_rb_coverage_opponent/base/2': (WIT + ' @ 61e81f2e (randbat-legal)', 0,
        'Swalot (44 variants, the source width) in and seen; Wobbuffet (Shadow Tag, certain) benched and alive steps 2-7'),
    'a2_rb_coverage_opponent/base/3': (WIT + ' @ 61e81f2e (randbat-legal)', 0,
        'Girafarig (19 variants) seen: its 13-move union fills move buckets 0-12'),
    'a2_rb_coverage_opponent/base/4': (WIT + ' @ 61e81f2e (randbat-legal)', 0,
        'Girafarig reveals Wish: 8 consistent variants, 8-move union, Wish at bucket 7 (hard support)'),
    'a2_rb_coverage_opponent/base/7': (WIT + ' @ 61e81f2e (randbat-legal)', 0,
        'Charizard seen: 5 possible items (choiceband, leftovers, lumberry, petayaberry, salacberry) fill item buckets 0-4'),
    'a2_rb_coverage_girafarig_mirror/base/1': (WIT + ' @ 2d3dd9e4 (randbat-legal)', 1,
        'side 0 Girafarig reveals Thunder Wave: 4 consistent variants, 7-move union, Thunder Wave at bucket 5 (hard support; '
        'the full-union rank 10 is not the bucket position)'),
    'a2_rb_coverage_opponent_2/base/1': (WIT + ' (after 8db67de8; pending EXACT and legality)', 0,
        'Arcanine\'s first reveal is Toxic: the union of the variants containing Toxic puts Toxic at bucket 8, the '
        'largest reveal position in sets-24c80eef'),
    'a2_trapper_alive/base/2': (WIT + ' @ d3d06a53', 0, 'side 1 Wobbuffet (Shadow Tag, its only Gen 3 ability: publicly certain) benched and alive; active at steps 0-1 and 3-4'),
    'pin_n1_speed_tie_ordinary_switch/run_switch_tie=0/1': (SECOND, None,
        'switched_before_attack side 0 = 1, stayed_and_attacked side 1 = 1, turns_active_total, matchup cells'),
    'a2_belief_strike/base/0': (SECOND, 0, 'literal belief universe: opponent Vaporeon lead, 3 variants (lanes 0-2), 6-move union, items {leftovers, mysticwater}'),
    'a2_belief_strike/base/1': (SECOND, 0, 'Surf strike at the maximum roll: law 3 excludes the Mystic Water lane; Surf reveal (PP bucket 5 of the 6-move union)'),
    'a2_belief_strike/base/2': (SECOND, 0, 'Rest reveal: hard support -> lane 2; union {icebeam, rest, sleeptalk, surf}: buckets 0-5 change, PP buckets 1 (rest) and 3 (surf)'),
    'a2_belief_hard_only/base/1': (SECOND, 0, 'Sleep Talk reveal: hard support -> lane 2; PP bucket 2 (sleeptalk)'),
    'a2_belief_hard_only/base/2': (SECOND, 0, 'Arbok switch-in: reason 1/3 -> 0, prior lanes 64-65, prior count, expected stats, possible-ability count'),
}
REF_PATTERN = re.compile(r'^[^/\s]+/[^/\s]+/\d+$')


def witness(*refs, default='0', note=None):
    for ref in refs:
        if ref not in REFS:
            raise SystemExit('unregistered witness ref: ' + ref)
    out = {'witness': list(refs), 'default': default}
    if note:
        out['note'] = note
    return out


SOURCE_HASH = 'c77b19b6990ed2e5'   # the recipe's bound source; source-bound zeros bind only on runs over it


def zero(text, cites=(), source_hash=None):
    out = {'zero': text, 'cite': list(cites)}
    if source_hash:
        out['source_hash'] = source_hash
    return out


def unreachable(text, cites=()):
    return {'unreachable': text, 'cite': list(cites)}


def outstanding(text):
    return {'outstanding': text}


def delegated(family):
    return {'delegated': family}


P_REAL_SOURCE = ('P reads the bound set source in this cell; on custom-set witnesses P skips it, so its activation needs '
                 'a real-source run: a randbat-legal directed witness (expect file carrying randbat_variants; the three at '
                 'scott/a2-witnesses a0433f69 do not reach this cell) or registered_run: the 40-pair calibration slice / the 20-game '
                 'real-wire leg (run, case, step to be cited)')
P_SCOPE = 'boundary kind: reader scope - P has no tokens 23-28 (A2.3; extension 1 item 3 gates P on tokens 0-22)'
LAW_OFF = 'boundary kind: recipe switch set_posterior_law off (absent from the resolved masks)'
STRUCT_NA = ('boundary kind: structural not-applicable - the column is in no opponent-token writer\'s column set '
             '(D writes only the named opponent columns; W\'s opponent patches carry written masks and assembly '
             'refuses a nonzero unwritten cell; P\'s opponent role writes only the named columns)')
STRUCT_NA_CITES = [c(D_ENC, '333-341'), c(D_ENC, '458-472'), c(D_ENC, '513-521'), c(W_ASM, '64-77'), c(W_ASM, '96-100'),
                   c(P_SD, '6551-6918')]
ACTION_ONLY_CATS = [c(D_ENC, '433-435'), c(W_ASM, '81-85'), c(P_SD, '7799-7864')]
LANE_WIDTH = ('posterior/prior lane at or beyond the bound source\'s variant width W_src is padding and can never be '
              'written (boundary kind: lane index >= W_src; W_src = source.device.variant_valid.shape[-1] of the '
              'recipe\'s bound source, identified by its lineage source_rows_sha256; ' + c(W_V5, '73-79') + ', ' +
              c(W_V5, '82-86') + ', ' + c(D_ENC, '155-165') + ', ' + c(D_BEL, '391-392') + '). W_src for the '
              'December lineage is not yet derived, so lanes below it are listed OUTSTANDING here and the evaluator '
              'moves lanes >= W_src to zero once it is bound.')


# ---------------------------------------------------------------- column naming
def numeric_names():
    names = {}
    for name, value in vars(S).items():
        if not name.startswith('NUMERIC_') or type(value) is not int:
            continue
        if name.endswith('_OFFSET'):
            continue
        try:
            names.setdefault(S.v4_numeric_index(value), []).append(name[8:])
        except ValueError:
            pass
    for base, label, count in ((S.NUMERIC_OPP_MOVE_PP_OFFSET, 'OPP_MOVE_PP', S.BELIEF_MOVE_BUCKET_COUNT),
                               (S.NUMERIC_OPP_MOVE_PP_VALID_OFFSET, 'OPP_MOVE_PP_VALID', S.BELIEF_MOVE_BUCKET_COUNT),
                               (S.NUMERIC_STAT_WEATHER_REVEAL_OFFSET, 'STAT_WEATHER_REVEAL', 8)):
        for i in range(count):
            try:
                names.setdefault(S.v4_numeric_index(base + i), []).append(f'{label}+{i}')
            except ValueError:
                pass
    if len(S.V4_NUMERIC_LEGACY_INDEX_BY_NEW_INDEX) != NUMERIC:
        raise SystemExit('v4 numeric width changed')
    for column in range(NUMERIC):
        names.setdefault(column, [f'legacy_{S.V4_NUMERIC_LEGACY_INDEX_BY_NEW_INDEX[column]}'])
    return {k: sorted(v) for k, v in names.items()}


def categorical_names():
    names = {S.CATEGORY_PRIMARY: 'PRIMARY', S.CATEGORY_SECONDARY: 'SECONDARY', S.CATEGORY_ROLE: 'ROLE',
             S.CATEGORY_SLOT: 'SLOT', S.CATEGORY_TYPE_1: 'TYPE_1', S.CATEGORY_TYPE_2: 'TYPE_2',
             S.CATEGORY_MOVE_CATEGORY: 'MOVE_CATEGORY', S.CATEGORY_MOVE_EFFECT: 'MOVE_EFFECT',
             S.CATEGORY_MOVE_PRIORITY: 'MOVE_PRIORITY', S.CATEGORY_LAST_USED_MOVE: 'LAST_USED_MOVE',
             S.CATEGORY_TRACED_ABILITY: 'TRACED_ABILITY'}
    for base, label, count in ((S.CATEGORY_BELIEF_ABILITY_OFFSET, 'BELIEF_ABILITY', S.BELIEF_ABILITY_BUCKET_COUNT),
                               (S.CATEGORY_BELIEF_ITEM_OFFSET, 'BELIEF_ITEM', S.BELIEF_ITEM_BUCKET_COUNT),
                               (S.CATEGORY_BELIEF_MOVE_OFFSET, 'BELIEF_MOVE', S.BELIEF_MOVE_BUCKET_COUNT),
                               (S.CATEGORY_VOLATILE_OFFSET, 'VOLATILE', 6)):
        for i in range(count):
            names[base + i] = f'{label}+{i}'
    if sorted(names) != list(range(CATEGORICAL)):
        raise SystemExit('v4 categorical layout changed: ' + repr(sorted(names)))
    return {k: [v] for k, v in names.items()}


NUM_NAMES = numeric_names()
CAT_NAMES = categorical_names()


def tail_numeric_names(column):
    if column < 64:
        return [f'posterior_weight_{column}']
    if column < 128:
        return [f'prior_weight_{column - 64}']
    return [('prior_count/64', 'posterior_count/64', 'reason/3', 'pin_conflict')[column - 128]]


# ---------------------------------------------------------------- the inventory: opponent tokens 7-12
def same(writers):
    return {r: list(writers.get(r, ())) for r in READERS}


def spec(family, writers, evidence, set_source=None, note=None):
    """writers: reader -> list of cites; evidence: callable(recipe, reader) -> evidence dict;
    set_source: reader -> list of cites (structural set-source reads)."""
    return dict(family=family, writers=writers, evidence=evidence, set_source=set_source or {}, note=note)


def const_ev(ev):
    return lambda recipe, reader: ev


def per_reader(d_w, p):
    return lambda recipe, reader: p if reader == 'P' else d_w


IDENTITY = {
    'HP_FRACTION': ({'D': [c(D_ENC, '334-336'), c(D_TR, '196-199'), c(D_TR, '393-394')],
                     'W': [c(W_TEAM, '152-154'), c(W_TEAM, '160')], 'P': [c(P_SD, '6604'), c(P_SD, '6805')]},
                    'pin_n1_spikes_df_second_ko_queued_runswitch/base/4'),
    'ACTIVE': ({'D': [c(D_ENC, '334-335'), c(D_TR, '308')], 'W': [c(W_TEAM, '151'), c(W_TEAM, '154'), c(W_TEAM, '160')],
                'P': [c(P_SD, '6806')]}, 'attract_source_baton/base/3'),
    'LEGAL': ({'D': [c(D_ENC, '334-335'), c(D_TR, '198')], 'W': [c(W_TEAM, '154'), c(W_TEAM, '160')],
               'P': [c(P_SD, '6807')]}, 'pin_n12_pursuit_dbond_no_bench/pursuit_roll=0/12'),
    'PRESENT': ({'D': [c(D_ENC, '334-335'), c(D_TR, '220')], 'W': [c(W_TEAM, '126'), c(W_TEAM, '154'), c(W_TEAM, '160')],
                 'P': [c(P_SD, '6808')]}, 'pin_n14_df_faster_intimidate_vs_slower_spikes_ko/base/7'),
    'LEVEL': ({'D': [c(D_ENC, '334-336'), c(D_TR, '217-219')], 'W': [c(W_TEAM, '154'), c(W_TEAM, '160')],
               'P': [c(P_SD, '6696'), c(P_SD, '6431-6438')]}, 'pin_whiteherb_intimidate_lead/dmg=0/0'),
    'GENDER_MALE': ({'D': [c(D_ENC, '334-336'), c(D_TR, '217-219')], 'W': [c(W_TEAM, '158'), c(W_TEAM, '160')],
                     'P': [c(P_SD, '6708-6711')]}, 'attract_move/cant=0/0'),
    'GENDER_FEMALE': ({'D': [c(D_ENC, '334-336'), c(D_TR, '217-219')], 'W': [c(W_TEAM, '158'), c(W_TEAM, '160')],
                       'P': [c(P_SD, '6708-6709'), c(P_SD, '6712-6713')]}, 'attract_move/cant=0/0'),
}

BASE_WRITERS = {'D': [c(D_ENC, '337-338'), c(D_ENC, '308-317'), c(D_ENC, '351-357'), c(D_HK, '573-611')],
                'W': [c(W_TEAM, '123-125'), c(W_TEAM, '147-150'), c(W_TEAM, '155'), c(W_TEAM, '160')],
                'P': [c(P_SD, '6659-6680'), c(P_SD, '6696'), c(P_SD, '6431-6447'), c(P_SD, '6697-6701')]}
BOOST_WRITERS = {'D': [c(D_ENC, '339-340'), c(D_TR, '212-216'), c(D_HK, '456'), c(D_HK, '780'), c(D_HK, '1108'), c(D_HK, '1313')],
                 'W': [c(W_TEAM, '156-157'), c(W_TEAM, '160'), c(W_MON, '111-112'), c(W_MON, '184-194')],
                 'P': [c(P_SD, '6714-6715'), c(P_SD, '6241-6264'), c(P_SD, '5596-5650')]}

REVEALED = {
    'REVEALED_MOVE_COUNT': ({'D': [c(D_ENC, '458-459'), c(D_BEL, '364-372'), c(D_BEL, '384-389'), c(D_HK, '616-747')],
                             'W': [c(W_ENC, '579-581'), c(W_BF, '185'), c(W_BF, '195'), c(W_BF, '210-212'), c(W_BF, '218')],
                             'P': [c(P_SD, '6605'), c(P_SD, '6809')]}, 'a2_pp_pressure_clamp/base/1'),
    'REVEALED_ABILITY': ({'D': [c(D_ENC, '341'), c(D_ENC, '458-459'), c(D_BEL, '362'), c(D_BEL, '384-389'), c(D_HK, '384-399')],
                          'W': [c(W_ENC, '579-581'), c(W_BF, '183'), c(W_BF, '210-212'), c(W_BF, '218')],
                          'P': [c(P_SD, '6606'), c(P_SD, '6815')]}, 'pin_n14_df_faster_intimidate_vs_slower_spikes_ko/base/7'),
    'REVEALED_ITEM': ({'D': [c(D_ENC, '341'), c(D_ENC, '458-459'), c(D_BEL, '363'), c(D_BEL, '383-389'), c(D_HK, '408-419'),
                             c(D_HK, '752'), c(D_HK, '776'), c(D_HK, '795-796'), c(D_HK, '844-845')],
                       'W': [c(W_ENC, '579-581'), c(W_BF, '184'), c(W_BF, '210-212'), c(W_BF, '218')],
                       'P': [c(P_SD, '6607-6615'), c(P_SD, '6816')]}, 'pin_knockoff_trick_hypno/dmg=0/2'),
}

SET_CORE_WRITERS = {
    'D': [c(D_ENC, '458-459'), c(D_BEL, '149-176'), c(D_BEL, '343-348'), c(D_BEL, '356-369'), c(D_BEL, '384-389')],
    'W': [c(W_ENC, '537-556'), c(W_ENC, '579-581'), c(W_BF, '158-195'), c(W_BF, '210-212'), c(W_BF, '218')],
    'P': [c(P_SD, '6616-6618'), c(P_SD, '6649-6658'), c(P_SD, '6810-6814'), c(P_BEL, '2059-2104')]}
SET_CORE = {
    'CANDIDATE_SET_COUNT': {'off': 'a2_belief_strike/base/2', 'sm': 'a2_belief_strike/base/2', 'sm_law3': 'a2_belief_strike/base/1'},
    'UNCERTAINTY': {'off': 'a2_belief_strike/base/2', 'sm': 'a2_belief_strike/base/2', 'sm_law3': 'a2_belief_strike/base/1'},
    'POSSIBLE_ABILITY_COUNT': {r: 'a2_belief_strike/base/0' for r in RECIPES},
    'POSSIBLE_ITEM_COUNT': {'off': 'a2_belief_strike/base/2', 'sm': 'a2_belief_strike/base/2', 'sm_law3': 'a2_belief_strike/base/1'},
    'POSSIBLE_MOVE_COUNT': {r: 'a2_belief_strike/base/2' for r in RECIPES},
}
# P (real bound source): observer 1's opponent Snorlax, 6 variants (2 abilities, 2 items, 7 moves) at step 0; Curse
# leaves 5 variants and one item at step 1; Curse + Rest leave 3 variants and 5 moves at step 2.
SET_CORE_P = {
    'CANDIDATE_SET_COUNT': ('a2_rb_pp_pressure_sleeptalk/base/0', 'a2_rb_pp_pressure_sleeptalk/base/1'),
    'UNCERTAINTY': ('a2_rb_pp_pressure_sleeptalk/base/0', 'a2_rb_pp_pressure_sleeptalk/base/1'),
    'POSSIBLE_ABILITY_COUNT': ('a2_rb_pp_pressure_sleeptalk/base/0',),
    'POSSIBLE_ITEM_COUNT': ('a2_rb_pp_pressure_sleeptalk/base/0', 'a2_rb_pp_pressure_sleeptalk/base/1'),
    'POSSIBLE_MOVE_COUNT': ('a2_rb_pp_pressure_sleeptalk/base/0', 'a2_rb_pp_pressure_sleeptalk/base/2'),
}

PP_WRITERS = {'D': [c(D_ENC, '458-459'), c(D_BEL, '364-382'), c(D_BEL, '386-389'), c(D_HK, '616-747')],
              'W': [c(W_ENC, '579-581'), c(W_BF, '196-207'), c(W_BF, '213-214'), c(W_BF, '218')],
              'P': [c(P_SD, '6800-6803'), c(P_SD, '6844-6851'), c(P_SD, '7040-7083')]}
PP_SOURCE = {'D': SRC_D_BELIEF + [c(D_BEL, '358-359'), c(D_BEL, '374-376')],
             'W': SRC_W_BELIEF + [c(W_BF, '199-201')], 'P': SRC_P_BELIEF + [c(P_SD, '6800-6803')]}
# Bucket index -> witness that reveals a move at that lexical bucket position (D/W, literal witness source).
PP_INDEX = {0: 'a2_pp_pressure_clamp/base/1', 1: 'a2_belief_strike/base/2', 2: 'a2_belief_hard_only/base/1',
            3: 'a2_pp_pressure_clamp/base/3', 5: 'a2_belief_strike/base/1'}
# Real-source (randbat-legal) witnesses: bucket positions derived from the bound source (run a2b/20261214T161054Z).
# Robust in every recipe: the reveal leaves one consistent variant, so any support (hard or the law's, a nonempty
# subset of hard) gives the same buckets.
PP_INDEX_REAL = {0: 'a2_rb_item_knockoff_trick/base/1', 1: 'a2_rb_item_knockoff_trick/base/2',
                 2: 'a2_rb_pp_pressure_sleeptalk/base/3', 3: 'a2_rb_pp_pressure_sleeptalk/base/3'}
# Positions derived under the hard support (several consistent variants): off and sm only; the law's support may
# drop candidates and move the reveal to a lower position.
PP_INDEX_REAL_HARD = {4: 'a2_rb_item_knockoff_trick/base/2', 6: 'a2_rb_pp_pressure_sleeptalk/base/1',
                      5: 'a2_rb_coverage_girafarig_mirror/base/1', 7: 'a2_rb_coverage_opponent/base/4',
                      8: 'a2_rb_coverage_opponent_2/base/1'}
LAW_CONFLICT_WITNESS = dict(case='pending: literal-universe law-3 conflict case (branch scott/parity-law3-conflict, due 19:30Z)',
                            step=None, seat=None, status='planned',
                            expected='1 where every variant of the struck species omits the true set and the strike fits none; '
                                     '0 on its control that adds the true set back')
PLANNED = {'a2_rb_coverage_opponent_2/base/1': dict(case='effect_probes/a2_rb_coverage_opponent_2/base', step=1, seat=0,
                                                   status='pending: scenario EXACT and randbat legality not yet confirmed')}
PP_REACH = 8   # largest bucket position any reveal can take in sets-24c80eef (a2_source_buckets, run a2b/20261214T165656Z)
SOURCE_REACH = ('bound source sets-24c80eef (source_hash c77b19b6990ed2e5, source_rows_sha256 b0149a82118d14cefd5f0d66'
                '35b7bf994302efd82773a7f7f10347793c68781c): per-species unions are at most 2 abilities, 5 items '
                '(charizard) and 13 moves (girafarig); read by gpu_engine/a2_source_buckets.py, held run '
                'a2b/20261214T161054Z')


def BUCKET_ZERO(kind, bound, i):
    return (f'boundary kind: bucket index >= max union of possible {kind}s per species = {bound}, sets-24c80eef - index '
            f'{i} is never filled under the recipe\'s bound source (' + SOURCE_REACH + '; independently N68\'s '
            'verified-root bounds, runs/held/n68/20261214T161552Z/out/bounds.json; ruled structural by the A2 planner)')


BUCKET_ZERO_CITES = [c(D_BEL, '356-376'), c(W_BF, '177-202'), c(P_SD, '6795-6804'), c(P_SD, '8077-8143')]

EXPECTED_WRITERS = {'D': [c(D_ENC, '461-464'), c(D_BEL, '417-452')],
                    'W': [c(W_ENC, '582-584'), c(W_EXP, '158-249')],
                    'P': [c(P_SD, '6852-6871'), c(P_SD, '7208-7395'), c(P_SD, '7396-7434')]}
EXPECTED_SOURCE = {'D': [c(D_BEL, '419-429')], 'W': [c(W_EXP, '180'), c(W_EXP, '188-207')],
                   'P': SRC_P_BELIEF + [c(P_SD, '7270')]}

TENDENCY_WRITERS = {'D': [c(D_ENC, '518-521'), c(D_FT, '77-93'), c(D_TR, '313-318'), c(D_HK, '207-225'), c(D_HK, '726'), c(D_HK, '175')],
                    'W': [c(W_ENC, '557-558'), c(W_TEN, '323-358'), c(W_TEN, '360-394'), c(W_ASM, '96-100')],
                    'P': [c(P_SD, '4658-4666'), c(P_SD, '6872-6899'), c(P_SD, '7453-7472')]}

F5 = ('SLEEP_TURNS', 'REST_SLEEP', 'WAKE_KNOWN', 'TOXIC_STAGE', 'TURNS_ACTIVE', 'CONFUSION_TURNS', 'ENCORE_TURNS',
      'WRAP_TRAP_TURNS', 'STALL_COUNTER', 'MEANLOOK_TRAP', 'CHOICE_LOCKED', 'ITEM_SWAPPED', 'TRUANT_LOAF',
      'LAST_DAMAGE_DEALT', 'LAST_DAMAGE_TAKEN')
WAKE_ADDENDUM = {'D': [c(D_ENC, '526-532')], 'W': [c(W_EX, '139-153'), c(W_EX, '163-167')],
                 'P': [c(P_SD, '6943-6944'), c(P_SD, '6980-6991')]}
WAKE_SOURCE = {'D': [c(D_ENC, '528-530')] + SRC_D_BELIEF, 'W': [c(W_EX, '142-147')], 'P': SRC_P_BELIEF}


def opponent_numeric(column, recipe, reader):
    names = set(NUM_NAMES[column])
    for name, (writers, ref) in IDENTITY.items():
        if name in names:
            return dict(family='opp_identity', writers=writers[reader] + {'D': D_OPP, 'W': W_OPP, 'P': P_OPP}[reader],
                        evidence=witness(ref), set_source=[])
    if names & {'BASE_' + s for s in ('HP', 'ATK', 'DEF', 'SPA', 'SPD', 'SPE')}:
        return dict(family='opp_base_and_transform', writers=BASE_WRITERS[reader] + {'D': D_OPP, 'W': W_OPP, 'P': P_OPP}[reader],
                    evidence=witness('pin_whiteherb_intimidate_lead/dmg=0/0', 'transform_basic/base/1'), set_source=[])
    if names & {'BOOST_' + s for s in ('ATK', 'DEF', 'SPA', 'SPD', 'SPE')}:
        stat = next(iter(names))[6:]
        ev = witness('transform_boosts/base/2') if stat in ('ATK', 'DEF', 'SPE') else witness('a2_rb_pp_pressure_sleeptalk/base/2')
        return dict(family='opp_boost', writers=BOOST_WRITERS[reader] + {'D': D_OPP, 'W': W_OPP, 'P': P_OPP}[reader],
                    evidence=ev, set_source=[])
    if names & {'ACTUAL_' + s for s in ('HP', 'ATK', 'DEF', 'SPA', 'SPD', 'SPE')}:
        cites = {'D': [c(D_ENC, '283-285'), c(D_ENC, '333-341')], 'W': [c(W_TEAM, '30'), c(W_TEAM, '154-160')],
                 'P': [c(P_SD, '1383-1385'), c(P_SD, '6702'), c(P_SD, '6449-6456')]}[reader]
        return dict(family='opp_actual_stats', writers=[], evidence=zero(
            'boundary kind: named unobservable - the opponent\'s actual stats are hidden (no reader has them: D '
            'writes ACTUAL_* on own tokens only; W\'s opponent team patch has no ACTUAL_* column; P\'s opponent rows '
            'carry stats=None, so _encode_actual_stats writes nothing)', cites), set_source=[])
    for name, (writers, ref) in REVEALED.items():
        if name in names:
            return dict(family='opp_belief_revealed', writers=writers[reader] + {'D': D_OPP, 'W': W_OPP, 'P': P_OPP}[reader],
                        evidence=witness(ref), set_source=[])
    for name, refs in SET_CORE.items():
        if name in names:
            writers = SET_CORE_WRITERS[reader] + {'D': D_OPP, 'W': W_OPP, 'P': P_OPP}[reader]
            src = {'D': SRC_D_BELIEF, 'W': SRC_W_BELIEF, 'P': SRC_P_BELIEF}[reader]
            if recipe == 'sm_law3':
                writers = writers + {'D': D_LAW, 'W': W_LAW, 'P': P_LAW_W}[reader]
                src = src + {'D': SRC_D_LAW, 'W': SRC_W_LAW, 'P': SRC_P_LAW}[reader]
            ev = witness(*SET_CORE_P[name]) if reader == 'P' else witness(refs[recipe])
            return dict(family='opp_belief_set_source', writers=writers, evidence=ev, set_source=src)
    for label in ('OPP_MOVE_PP_VALID', 'OPP_MOVE_PP'):
        hit = [n for n in names if n.startswith(label + '+')]
        if hit:
            i = int(hit[0].split('+')[1])
            writers = PP_WRITERS[reader] + {'D': D_OPP, 'W': W_OPP, 'P': P_OPP}[reader]
            src = PP_SOURCE[reader]
            if recipe == 'sm_law3':
                writers = writers + {'D': D_LAW, 'W': W_LAW, 'P': P_LAW_W}[reader]
                src = src + {'D': SRC_D_LAW, 'W': SRC_W_LAW, 'P': SRC_P_LAW}[reader]
            table = dict(PP_INDEX_REAL) if reader == 'P' else {**PP_INDEX_REAL, **PP_INDEX}
            table.update({k: v for k, v in PP_INDEX_REAL_HARD.items() if k not in table})
            if i in table:
                ev = witness(table[i])
                if table[i] in PLANNED:
                    ev['planned_witness'] = PLANNED[table[i]]
                if recipe == 'sm_law3' and i in PP_INDEX_REAL_HARD and table[i] == PP_INDEX_REAL_HARD[i]:
                    ev['provisional'] = ('position derived under the hard support; law 3 accepted provisionally for '
                                         'planning; final coverage cites the observed write (run, case, step, reader)')
            elif i >= 13:
                return dict(family='opp_pp', writers=[], evidence=zero(BUCKET_ZERO('move', 13, i), BUCKET_ZERO_CITES, SOURCE_HASH), set_source=[])
            elif i > PP_REACH:
                return dict(family='opp_pp', writers=[], evidence=zero(
                    f'boundary kind: PP bucket index > max reveal position {PP_REACH} in sets-24c80eef - a PP or PP-valid '
                    f'cell is written only at a revealed move\'s bucket, and a revealed move m sits at its lexical rank in '
                    'the move union of the variants consistent with the reveals; that union is at most the union of the '
                    'species\' variants containing m (later reveals and the law\'s support only shrink it), and the '
                    f'largest such rank over the bound source is {PP_REACH} (gpu_engine/a2_source_buckets.py at 6cece103, '
                    'held run a2b/20261214T165656Z; e.g. arcanine toxic, poliwrath substitute). As for index >= 13, a '
                    'reveal outside the species\' variants (Transform copies, called moves) is excluded by the same ruling',
                    BUCKET_ZERO_CITES, SOURCE_HASH), set_source=[])
            else:
                ev = outstanding(f'{"P" if reader == "P" else "D/W"}: no directed witness reveals an opponent move at '
                                 f'bucket position {i} under this recipe (the position is the move\'s lexical rank in the '
                                 'bucketed union of the surviving variants)' + ('; ' + P_REAL_SOURCE if reader == 'P' else ''))
            return dict(family='opp_pp', writers=writers, evidence=ev, set_source=src,
                        note='exact_state gate: W (public_belief_features.py:213-214) and P (exact ledger) write only '
                             'under exact_state, D is ungated; exact_state is true in all three recipes')
    expected = [n for n in names if n.startswith('EXPECTED_')]
    if expected:
        ev = witness('a2_rb_pp_pressure_sleeptalk/base/0') if reader == 'P' else witness('a2_belief_strike/base/0', 'a2_belief_hard_only/base/2')
        return dict(family='opp_expected_stats', writers=EXPECTED_WRITERS[reader] + {'D': D_OPP, 'W': W_OPP, 'P': P_OPP}[reader],
                    evidence=ev, set_source=EXPECTED_SOURCE[reader])
    if 'TRAPPER_ALIVE' in names:
        writers = {'D': [c(D_ENC, '465-467'), c(D_BEL, '411-412')],
                   'W': [c(W_ENC, '617-624'), c(W_EX, '139-158'), c(W_EX, '163-167')],
                   'P': [c(P_SD, '6820-6829'), c(P_SD, '6947-6958'), c(P_SD, '6961-6977')]}[reader]
        src = {'D': SRC_D_BELIEF + [c(D_BEL, '356'), c(D_BEL, '361')], 'W': [c(W_EX, '142-147')], 'P': SRC_P_BELIEF}[reader]
        ev = witness('a2_rb_coverage_opponent/base/2') if reader == 'P' else witness('a2_trapper_alive/base/2', 'a2_rb_coverage_opponent/base/2')
        return dict(family='opp_trapper', writers=writers + {'D': D_OPP, 'W': W_OPP, 'P': P_OPP}[reader], evidence=ev,
                    set_source=src, note='certain-ability rule differs by reader: W and P subtract the ruled-out '
                    'ledger (public_exact.py:139-149, showdown.py:6961-6977); D takes the effective set\'s possible '
                    'abilities (engine_device_belief.py:411-412) - watch for a D/W asymmetry')
    if names & {'MON_SWITCHED_BEFORE_ATTACK', 'MON_STAYED_AND_ATTACKED', 'MON_TURNS_ACTIVE_TOTAL',
                'MON_SWITCHED_VS_ACTIVE', 'MON_STAYED_VS_ACTIVE'}:
        return dict(family='opp_tendency', writers=TENDENCY_WRITERS[reader] + {'D': D_OPP, 'W': W_OPP, 'P': P_OPP}[reader],
                    evidence=witness('pin_n1_speed_tie_ordinary_switch/run_switch_tie=0/1'), set_source=[],
                    note='stats_block gate (D engine_device_features.py:87, W v4_encoder.py:557-558, P showdown.py:6872): true in all three recipes')
    if 'SUB_HP_FRACTION' in names:
        writers = {'D': [c(D_ENC, '512'), c(D_FT, '94-95'), c(D_HK, '1120-1132')],
                   'W': [c(W_ENC, '613-616'), c(W_SUB, '78-87')],
                   'P': [c(P_SD, '6830-6835'), c(P_SD, '7091-7102'), c(P_SD, '1383-1385')]}[reader]
        return dict(family='opp_substitute', writers=writers + {'D': D_OPP, 'W': W_OPP, 'P': P_OPP}[reader],
                    evidence=witness('attract_move/cant=0/1'), set_source=[],
                    note='opponent value is the 0.25 baseline on the active with a public Substitute, never hidden remaining HP')
    if 'ITEM_HELD' in names:
        if recipe != 'sm_law3':
            cites = {'D': [c(D_ENC, '468'), c(D_BEL, '168-171')], 'W': [c(W_ENC, '658')], 'P': [c(P_SD, '6817')]}[reader]
            return dict(family='opp_item_held', writers=[], evidence=zero(LAW_OFF + '; the column\'s only opponent '
                        'writer is the law\'s HELD bit (field OPP_ITEMS_REMOVED_CREDIT shares the index on the field token only)', cites),
                        set_source=[])
        writers = {'D': [c(D_ENC, '468-472'), c(D_HK, '752'), c(D_HK, '776'), c(D_HK, '796'), c(D_HK, '845')],
                   'W': [c(W_ENC, '658-662')], 'P': [c(P_SD, '6615'), c(P_SD, '6817-6818')]}[reader]
        return dict(family='opp_item_held', writers=writers + {'D': D_OPP, 'W': W_OPP, 'P': P_OPP}[reader],
                    evidence=witness('pin_knockoff_trick_hypno/dmg=0/2', 'pin_knockoff_trick_hypno/dmg=0/4',
                                     default='0 (absent token); 1 while held'),
                    set_source=[], note='written slots differ by reader: D all six as present&~removed, W attention&~removed, P revealed tokens only')
    f5 = [n for n in names if n in F5]
    if f5:
        out = dict(family='N68-F5', writers=[{'family': 'N68-F5'}], evidence=delegated('N68-F5'), set_source=[])
        if 'WAKE_KNOWN' in f5:
            out['writers'] = out['writers'] + WAKE_ADDENDUM[reader]
            out['set_source'] = WAKE_SOURCE[reader]
            out['note'] = ('opponent addendum: the candidate-ability rule (Early Bird among the surviving candidates) reads the set '
                           'source; under sets-24c80eef the Intimidate ruled-out ledger cannot change opponent WAKE_KNOWN, so a '
                           'remaining D/W rule difference there is an extension-3 classification')
        return out
    return dict(family='structural_na', writers=[], evidence=zero(STRUCT_NA, STRUCT_NA_CITES), set_source=[])


CAT_WRITERS = {
    'PRIMARY': ({'D': [c(D_ENC, '343'), c(D_ENC, '351-358'), c(D_TR, '217-219')],
                 'W': [c(W_TEAM, '123-125'), c(W_TEAM, '147'), c(W_TEAM, '161-163')],
                 'P': [c(P_SD, '6672-6681')]},
                ('pin_whiteherb_intimidate_lead/dmg=0/0', 'transform_basic/base/1',
                 'pin_n28_weatherchange_eqspeed_forecast_vs_other/initial_tie=0/1')),
    'SECONDARY': ({'D': [c(D_ENC, '343'), c(D_TR, '196-199')], 'W': [c(W_TEAM, '128-138'), c(W_TEAM, '161-163')],
                   'P': [c(P_SD, '6786-6787')]}, ('a2_slp_early_bird/dur=2/8',)),
    'ROLE': ({'D': [c(D_ENC, '344')], 'W': [c(W_TEAM, '162-163')], 'P': [c(P_SD, '6788')]},
             ('pin_whiteherb_intimidate_lead/dmg=0/0',)),
    'TYPE_1': ({'D': [c(D_ENC, '348'), c(D_HK, '271'), c(D_HK, '538'), c(D_HK, '561'), c(D_HK, '611'), c(D_HK, '1083'), c(D_HK, '1338')],
                'W': [c(W_TEAM, '161-163'), c(W_ENC, '609-612'), c(W_TYP, '192')],
                'P': [c(P_SD, '6682-6695'), c(P_SD, '6376-6388')]},
               ('pin_whiteherb_intimidate_lead/dmg=0/0', 'pin_n28_weatherchange_eqspeed_forecast_vs_other/initial_tie=0/1')),
    'TYPE_2': ({'D': [c(D_ENC, '348'), c(D_HK, '271'), c(D_HK, '538'), c(D_HK, '561'), c(D_HK, '611'), c(D_HK, '1083'), c(D_HK, '1338')],
                'W': [c(W_TEAM, '161-163'), c(W_ENC, '609-612'), c(W_TYP, '192')],
                'P': [c(P_SD, '6682-6695'), c(P_SD, '6376-6388')]},
               ('pin_n12_pursuit_dbond_lastmon_no_spikes/pursuit_roll=0/12',)),
}
CAT_BELIEF_WRITERS = {
    'BELIEF_ABILITY': {'D': [c(D_ENC, '345'), c(D_ENC, '460'), c(D_BEL, '356'), c(D_BEL, '361-362'), c(D_BEL, '368'), c(D_BEL, '377'), c(D_BEL, '387-390')],
                       'W': [c(W_ENC, '579-581'), c(W_BF, '177'), c(W_BF, '182-183'), c(W_BF, '189-190'), c(W_BF, '202'), c(W_BF, '215-219')],
                       'P': [c(P_SD, '6649'), c(P_SD, '6793'), c(P_SD, '8105-8117')]},
    'BELIEF_ITEM': {'D': [c(D_ENC, '346'), c(D_ENC, '460'), c(D_BEL, '357'), c(D_BEL, '361'), c(D_BEL, '363'), c(D_BEL, '369'), c(D_BEL, '377'), c(D_BEL, '387-390')],
                    'W': [c(W_ENC, '579-581'), c(W_BF, '178'), c(W_BF, '182'), c(W_BF, '184'), c(W_BF, '191-192'), c(W_BF, '202'), c(W_BF, '215-219')],
                    'P': [c(P_SD, '6650'), c(P_SD, '6794'), c(P_SD, '8105-8117')]},
    'BELIEF_MOVE': {'D': [c(D_ENC, '460'), c(D_BEL, '355-360'), c(D_BEL, '370-376'), c(D_BEL, '387-390')],
                    'W': [c(W_ENC, '579-581'), c(W_BF, '169-181'), c(W_BF, '193-201'), c(W_BF, '215-219')],
                    'P': [c(P_SD, '6795-6804'), c(P_SD, '8083-8104'), c(P_SD, '8105-8117')]},
}
CAT_BELIEF_WITNESS = {
    ('BELIEF_ABILITY', 0): 'a2_belief_strike/base/0',
    ('BELIEF_ITEM', 0): 'a2_belief_strike/base/0',
    ('BELIEF_ITEM', 1): 'a2_belief_strike/base/0',
    **{('BELIEF_MOVE', i): 'a2_belief_strike/base/0' for i in range(6)},
}
# Real bound source, observer 1's opponent Snorlax at step 0: abilities {immunity, thickfat}, items {choiceband,
# leftovers}, 7 moves (a2_source_buckets, run a2b/20261214T161054Z).
CAT_BELIEF_REAL = {
    **{('BELIEF_ABILITY', i): 'a2_rb_pp_pressure_sleeptalk/base/0' for i in range(2)},
    **{('BELIEF_ITEM', i): 'a2_rb_pp_pressure_sleeptalk/base/0' for i in range(2)},
    **{('BELIEF_MOVE', i): 'a2_rb_pp_pressure_sleeptalk/base/0' for i in range(7)},
    **{('BELIEF_MOVE', i): 'a2_rb_coverage_opponent/base/3' for i in range(7, 13)},
    **{('BELIEF_ITEM', i): 'a2_rb_coverage_opponent/base/7' for i in range(2, 5)},
}


def opponent_categorical(column, recipe, reader):
    name = CAT_NAMES[column][0]
    place = {'D': D_OPP, 'W': W_OPP, 'P': P_OPP}[reader]
    if name in CAT_WRITERS:
        writers, refs = CAT_WRITERS[name]
        return dict(family='opp_identity_category', writers=writers[reader] + place, evidence=witness(*refs), set_source=[],
                    note=('status source differs by reader: W prefers the retained belief status (public_team.py:130-138), '
                          'P prefers belief.status (showdown.py:6786), D reads the carry status (engine_device_trackers.py:196-199)')
                    if name == 'SECONDARY' else None)
    if name == 'SLOT':
        return dict(family='structural_na', writers=[], evidence=zero(
            'boundary kind: structural not-applicable - SLOT is written on action tokens only; no reader writes it on '
            'opponent tokens (showdown.py:6789-6792 states it is intentionally not encoded there)',
            STRUCT_NA_CITES + [c(P_SD, '6789-6792')]), set_source=[])
    if name in ('MOVE_CATEGORY', 'MOVE_EFFECT', 'MOVE_PRIORITY'):
        return dict(family='structural_na', writers=[], evidence=zero(
            'boundary kind: structural not-applicable - action-lane categories, written on tokens 13-21 only',
            ACTION_ONLY_CATS + STRUCT_NA_CITES), set_source=[])
    kind = name.split('+')[0]
    if kind in CAT_BELIEF_WRITERS:
        i = int(name.split('+')[1])
        writers = CAT_BELIEF_WRITERS[kind][reader] + place
        src = {'D': SRC_D_BELIEF, 'W': SRC_W_BELIEF, 'P': SRC_P_BELIEF}[reader]
        if recipe == 'sm_law3':
            writers = writers + {'D': D_LAW, 'W': W_LAW, 'P': P_LAW_W}[reader]
            src = src + {'D': SRC_D_LAW, 'W': SRC_W_LAW, 'P': SRC_P_LAW}[reader]
        fact = kind.split('_')[1].lower()
        bound = {'ABILITY': 2, 'ITEM': 5, 'MOVE': 13}[kind.split('_')[1]]
        real = (kind, i) in CAT_BELIEF_REAL
        if i >= bound:
            return dict(family='opp_belief_categories', writers=[], evidence=zero(BUCKET_ZERO(fact, bound, i), BUCKET_ZERO_CITES, SOURCE_HASH),
                        set_source=[])
        if reader == 'P':
            ev = witness(CAT_BELIEF_REAL[(kind, i)]) if real else outstanding(
                f'P: no real-source witness shows a visible opponent with more than {i} possible {fact}s; ' + P_REAL_SOURCE)
        elif (kind, i) in CAT_BELIEF_WITNESS or real:
            ev = witness(*([CAT_BELIEF_WITNESS[(kind, i)]] if (kind, i) in CAT_BELIEF_WITNESS else [])
                         + ([CAT_BELIEF_REAL[(kind, i)]] if real else []))
        else:
            ev = outstanding(f'D/W: no directed witness gives a visible opponent more than {i} possible {fact}s at a '
                             'compared boundary (largest so far: 2 abilities, 2 items, 7 moves)')
        return dict(family='opp_belief_categories', writers=writers, evidence=ev, set_source=src)
    if kind == 'VOLATILE' or name in ('LAST_USED_MOVE', 'TRACED_ABILITY'):
        return dict(family='N68-F6', writers=[{'family': 'N68-F6'}], evidence=delegated('N68-F6'), set_source=[])
    raise SystemExit('unclassified opponent categorical column ' + repr(name))


# ---------------------------------------------------------------- the inventory: posterior tail 23-28
TAIL_PLACE = {'D': [c(D_ENC, '500-503'), c(D_ENC, '548')], 'W': [c(W_V5, '268-273')]}
TAIL_SOURCE = {'D': SRC_D_BELIEF + [c(D_BEL, '343-345')], 'W': [c(W_V5, '219'), c(W_V5, '236-237'), c(W_ENC, '537'), c(W_ENC, '555')]}


SOURCE_WIDTH = {}   # filled from --source-width: value, identity, evidence
SWALOT_LANES = ('real bound source: the opponent Swalot (44 variants, the width of sets-24c80eef) seen at step 2 has '
                'every variant in its first-view support (lanes 0-43 posterior, 64-107 prior); under law 3 the support '
                'is the variants with K1 P1 > 0')
REAL_LANES = ('real bound source: observer 1\'s opponent Snorlax has 6 variants, all in the support at its first view '
              '(lanes 0-5 posterior, 64-69 prior); under law 3 the support is the variants with K1 P1 > 0')


def beyond_width(lane, writers):
    """Lanes at or beyond the bound source's variant width W_src: structural zero (padding), once W_src is bound."""
    if not SOURCE_WIDTH or lane < SOURCE_WIDTH['value']:
        return None
    return zero(f'boundary kind: lane index >= W_src - lane {lane} is at or beyond the variant width W_src = '
                f'{SOURCE_WIDTH["value"]} of the recipe\'s bound source ({SOURCE_WIDTH["identity"]}); every reader pads '
                f'lanes past the width with 0 and no species row can reach them. Width read: {SOURCE_WIDTH["evidence"]}',
                [c(W_V5, '73-79'), c(W_V5, '82-86'), c(D_ENC, '155-165'), c(D_BEL, '391-392')] + writers, SOURCE_HASH)


def tail_numeric(column, recipe, reader):
    if reader == 'P':
        return dict(family='tail', writers=[], evidence=unreachable(P_SCOPE, [c(P_SD, '8419-8428'), c(P_SD, '8431-8458')]), set_source=[])
    law = recipe == 'sm_law3'
    if column < 64:
        writers = {'D': [c(D_ENC, '486'), c(D_ENC, '490-493'), c(D_BEL, '391-392'), c(D_BEL, '413')]
                   + ([c(D_BEL, '393-398')] + D_LAW if law else [c(D_BEL, '401-410')]),
                   'W': [c(W_V5, '266'), c(W_ENC, '640-641'), c(W_ENC, '667-668'), c(W_BF, '222-224')]
                   + ([c(W_ENC, '642-650'), c(W_V5, '220-226'), c(W_V5, '237')] if law else [])}[reader]
        src = TAIL_SOURCE[reader] + ({'D': SRC_D_LAW, 'W': SRC_W_LAW}[reader] if law else [])
        padded = beyond_width(column, writers + TAIL_PLACE[reader])
        if padded:
            return dict(family='tail_posterior', writers=[], evidence=padded, set_source=[])
        if column < 3:
            ref = 'a2_belief_strike/base/1' if law else 'a2_belief_strike/base/2'
            ev = witness('a2_belief_strike/base/0', ref)
        elif column < 6:
            ev = witness('a2_rb_pp_pressure_sleeptalk/base/0', 'a2_rb_coverage_opponent/base/2', note=REAL_LANES)
        elif column < 44:
            ev = witness('a2_rb_coverage_opponent/base/2', note=SWALOT_LANES)
        else:
            ev = outstanding(f'D/W: no directed witness gives a visible opponent species more than {column} variants '
                             '(largest so far: 6, Snorlax and Blissey in the randbat-legal witnesses)')
        return dict(family='tail_posterior', writers=writers + TAIL_PLACE[reader], evidence=ev, set_source=src)
    if column < 128:
        lane = column - 64
        writers = {'D': [c(D_ENC, '448-451')] + ([c(D_ENC, '495-500'), c(D_BEL, '399')] if law else []),
                   'W': [c(W_V5, '260-261'), c(W_V5, '84-86')] + ([c(W_V5, '262-263'), c(W_V5, '103-120')] if law else [c(W_V5, '264-265')])}[reader]
        src = {'D': [c(D_ENC, '155-165'), c(D_ENC, '448')] + ([c(D_BEL, '399'), c(D_BEL, '219-241')] if law else []),
               'W': [c(W_V5, '84-85'), c(W_V5, '261')] + ([c(W_V5, '93'), c(W_V5, '111-119'), c(W_V5, '263')] if law else [])}[reader]
        padded = beyond_width(lane, writers + TAIL_PLACE[reader])
        if padded:
            return dict(family='tail_prior', writers=[], evidence=padded, set_source=[])
        if lane < 2:
            ev = witness('a2_belief_strike/base/0', 'a2_belief_hard_only/base/2')
        elif lane < 3:
            ev = witness('a2_belief_strike/base/0')
        elif lane < 6:
            ev = witness('a2_rb_pp_pressure_sleeptalk/base/0', 'a2_rb_coverage_opponent/base/2', note=REAL_LANES)
        elif lane < 44:
            ev = witness('a2_rb_coverage_opponent/base/2', note=SWALOT_LANES)
        else:
            ev = outstanding(f'D/W: no directed witness gives a visible opponent species more than {lane} variants '
                             '(largest so far: 6, Snorlax and Blissey in the randbat-legal witnesses)')
        return dict(family='tail_prior', writers=writers + TAIL_PLACE[reader], evidence=ev, set_source=src,
                    note='W writes the prior only where the species is known (present & ~unknown, v5_observation.py:251,260); '
                         'D writes the species row wherever present (engine_device_observation.py:448), and under the law where '
                         'known (engine_device_belief.py:399) - equal only while unknown species have empty rows; control: a2_witnesses/a2_belief_unknown_species/base steps 0-1, observer 0 (Lapras with no variants: prior lanes 0, prior count 0, reason 1)')
    if column == 128:
        writers = {'D': [c(D_ENC, '494'), c(D_ENC, '501')] + ([c(D_ENC, '499'), c(D_BEL, '400')] if law else []),
                   'W': [c(W_V5, '267-268')]}[reader]
        src = {'D': [c(D_ENC, '155-165'), c(D_ENC, '494')] + ([c(D_BEL, '400')] if law else []), 'W': [c(W_V5, '71'), c(W_V5, '267')]}[reader]
        return dict(family='tail_summary', writers=writers + TAIL_PLACE[reader],
                    evidence=witness('a2_belief_strike/base/0', 'a2_belief_hard_only/base/2'), set_source=src)
    if column == 129:
        writers = {'D': [c(D_ENC, '503'), c(D_BEL, '345')] + (D_LAW if law else []),
                   'W': [c(W_V5, '241'), c(W_V5, '268-269')] + ([c(W_V5, '220-226')] if law else [])}[reader]
        return dict(family='tail_summary', writers=writers + TAIL_PLACE[reader],
                    evidence=witness('a2_belief_strike/base/0', 'a2_belief_strike/base/1' if law else 'a2_belief_strike/base/2'),
                    set_source=TAIL_SOURCE[reader] + ({'D': SRC_D_LAW, 'W': SRC_W_LAW}[reader] if law else []))
    if column == 130:
        writers = {'D': [c(D_ENC, '503'), c(D_BEL, '348')] + (D_LAW if law else []),
                   'W': [c(W_V5, '239'), c(W_V5, '269')] + ([c(W_V5, '220-226')] if law else [])}[reader]
        return dict(family='tail_summary', writers=writers + TAIL_PLACE[reader],
                    evidence=witness('a2_belief_hard_only/base/2', default='0 (an absent slot reads 1/3, UNKNOWN; the entrant moves it to 0)'),
                    set_source=TAIL_SOURCE[reader] + ({'D': SRC_D_LAW, 'W': SRC_W_LAW}[reader] if law else []))
    # 131: the pin / law conflict bit
    if not law:
        cites = {'D': [c(D_BEL, '119'), c(D_BEL, '157'), c(D_BEL, '166-176')],
                 'W': [c(W_ENC, '76-77'), c(W_PB, '188-216'), c(W_DSP, '514')]}[reader]
        return dict(family='tail_summary', writers=[], evidence=zero(
            'boundary kind: recipe switches set_posterior_narrowing off, investment_belief_narrowing off (refused '
            'true) and set_posterior_law off - no standing-pin producer runs (narrow_pin\'s fold caller is the '
            'narrowing producer only) and D masks pin activity with standing_pins_enabled = set_posterior_narrowing',
            cites), set_source=[])
    writers = {'D': [c(D_ENC, '503'), c(D_BEL, '335-342')], 'W': [c(W_V5, '242'), c(W_V5, '270'), c(W_SPF, '194')]}[reader]
    ev = zero('boundary kind: law conflict requires an admitted strike fitting no support variant; on the bound source '
              'the true variant is in the source and fits by construction (source-bound: binds only on runs over '
              'sets-24c80eef)', [c(D_BEL, '335-342'), c(W_SPF, '173-195')], SOURCE_HASH)
    ev['literal_universe_witness'] = LAW_CONFLICT_WITNESS
    return dict(family='tail_summary', writers=writers + TAIL_PLACE[reader], evidence=ev, set_source=TAIL_SOURCE[reader] + {'D': SRC_D_LAW, 'W': SRC_W_LAW}[reader])


def tail_categorical(column, recipe, reader):
    if reader == 'P':
        return dict(family='tail', writers=[], evidence=unreachable(P_SCOPE, [c(P_SD, '8419-8428')]), set_source=[])
    base = opponent_categorical(column, recipe, reader)
    copy = {'D': [c(D_ENC, '548')], 'W': [c(W_V5, '274')]}[reader]
    out = dict(base)
    out['family'] = 'tail_copy_of_' + base['family']
    if base['writers']:
        out['writers'] = list(base['writers']) + copy
    out['note'] = 'categorical ids copied from tokens 7-12 (same column, same step)' + (('; ' + base['note']) if base.get('note') else '')
    return out


STRUCTURE = {
    ('opponent', 'token_type'): {'D': [c(D_ENC, '22'), c(D_ENC, '563')], 'W': [c(W_ASM, '18'), c(W_ASM, '111')], 'P': [c(P_SD, '8424')]},
    ('opponent', 'attention'): {'D': [c(D_ENC, '549')], 'W': [c(W_ASM, '110'), c(W_ENC, '665')], 'P': [c(P_SD, '8440')]},
    ('tail', 'token_type'): {'D': [c(D_ENC, '22'), c(D_ENC, '563')], 'W': [c(W_V5, '275')]},
    ('tail', 'attention'): {'D': [c(D_ENC, '549')], 'W': [c(W_V5, '276')]},
}


def structure(role, kind, recipe, reader):
    if role == 'tail' and reader == 'P':
        return dict(family='tail', writers=[], evidence=unreachable(P_SCOPE, [c(P_SD, '8419-8428'), c(P_SD, '8431-8458')]), set_source=[])
    writers = STRUCTURE[(role, kind)][reader]
    if kind == 'attention' and role == 'opponent':
        ev = witness('pin_n14_df_faster_intimidate_vs_slower_spikes_ko/base/7', default='0 (absent token)')
    elif kind == 'token_type':
        ev = witness('pin_whiteherb_intimidate_lead/dmg=0/0', default='constant writer (%d on every row)' % (2 if role == 'opponent' else 7))
    else:
        ev = witness('pin_whiteherb_intimidate_lead/dmg=0/0', default='constant writer (1 on every row)')
    return dict(family='structure', writers=writers, evidence=ev, set_source=[])


# ---------------------------------------------------------------- expansion, ranges, checks
def cells():
    for recipe in RECIPES:
        for reader in READERS:
            for column in range(NUMERIC):
                yield recipe, 'opponent', 'numeric', column, reader, NUM_NAMES[column], opponent_numeric(column, recipe, reader)
            for column in range(CATEGORICAL):
                yield recipe, 'opponent', 'categorical', column, reader, CAT_NAMES[column], opponent_categorical(column, recipe, reader)
            for column in range(NUMERIC):
                yield recipe, 'tail', 'numeric', column, reader, tail_numeric_names(column), tail_numeric(column, recipe, reader)
            for column in range(CATEGORICAL):
                yield recipe, 'tail', 'categorical', column, reader, CAT_NAMES[column], tail_categorical(column, recipe, reader)
            for role in ROLES:
                for kind in ('token_type', 'attention'):
                    yield recipe, role, kind, None, reader, [], structure(role, kind, recipe, reader)


def evidence_kind(evidence):
    keys = [k for k in EVIDENCE_KINDS if k in evidence]
    if len(keys) != 1:
        raise SystemExit('evidence must carry exactly one kind: ' + json.dumps(evidence))
    return keys[0]


def build():
    rows = []
    for recipe, role, kind, column, reader, names, s in cells():
        ev = s['evidence']
        k = evidence_kind(ev)
        if k == 'witness':
            if not ev['witness'] or not all(REF_PATTERN.match(r) for r in ev['witness']):
                raise SystemExit('bad witness ref ' + repr(ev['witness']))
        elif k in ('zero', 'unreachable') and s['writers'] and not ev.get('literal_universe_witness'):
            raise SystemExit(f'{k} row with live writers: {recipe} {role} {kind} {column} {reader}')
        elif k != 'delegated' and k != 'zero' and k != 'unreachable' and not s['writers']:
            raise SystemExit(f'{k} row without writers: {recipe} {role} {kind} {column} {reader}')
        row = dict(recipe=recipe, role=role, kind=kind, column=column, names=names, reader=reader, family=s['family'],
                   writers=s['writers'], evidence=ev, set_source_read=list(s.get('set_source') or []), baseline_sha=BASELINE)
        if s.get('note'):
            row['note'] = s['note']
        rows.append(row)
    # Collapse runs of identical zero / unreachable rows into explicit column ranges.
    out = []
    for row in rows:
        k = evidence_kind(row['evidence'])
        prev = out[-1] if out else None
        if (k in ('zero', 'unreachable') and row['column'] is not None and prev is not None
                and evidence_kind(prev['evidence']) == k and prev['evidence'] == row['evidence']
                and (prev['recipe'], prev['role'], prev['kind'], prev['reader'], prev['family']) ==
                    (row['recipe'], row['role'], row['kind'], row['reader'], row['family'])
                and prev['writers'] == row['writers'] and prev['set_source_read'] == row['set_source_read']
                and prev.get('note') == row.get('note')):
            start, stop = prev['columns'] if 'columns' in prev else (prev['column'], prev['column'])
            if stop + 1 == row['column']:
                prev.pop('column', None)
                prev['columns'] = [start, row['column']]
                prev['names'] = 'see column map'
                continue
        out.append(dict(row))
    return rows, out


def check(expanded, collapsed):
    seen = set()
    for r in collapsed:
        cols = range(r['columns'][0], r['columns'][1] + 1) if 'columns' in r else [r['column']]
        for col in cols:
            key = (r['recipe'], r['role'], r['kind'], col, r['reader'])
            if key in seen:
                raise SystemExit('overlap ' + repr(key))
            seen.add(key)
    want = set()
    for recipe in RECIPES:
        for reader in READERS:
            for role in ROLES:
                for kind, width in (('numeric', NUMERIC), ('categorical', CATEGORICAL)):
                    want |= {(recipe, role, kind, col, reader) for col in range(width)}
                for kind in ('token_type', 'attention'):
                    want.add((recipe, role, kind, None, reader))
    if seen != want:
        raise SystemExit(f'coverage mismatch: missing {len(want - seen)}, extra {len(seen - want)}')
    if len(expanded) != len(want):
        raise SystemExit('expanded row count mismatch')
    return len(want)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    parser.add_argument('--summary', help='optional plain-text per-cell summary (December recipe) for review')
    parser.add_argument('--rows-out', help='optional inventory rows in the sibling inventory\'s shape (pokezero.a2.inventory_rows.v1)')
    parser.add_argument('--setsource-out', help='optional tokens 7-12 fragment of the P/W set-source cell list (December recipe)')
    parser.add_argument('--source-width', type=int, help='W_src: the bound source\'s largest per-species variant count')
    parser.add_argument('--source-identity', default='', help='identity of the source W_src was read from (lineage, hashes)')
    parser.add_argument('--source-width-evidence', default='', help='where W_src was read (run receipt)')
    args = parser.parse_args()
    if args.source_width is not None:
        if not 1 <= args.source_width <= 64 or not args.source_identity or not args.source_width_evidence:
            raise SystemExit('--source-width needs 1..64, --source-identity and --source-width-evidence')
        SOURCE_WIDTH.update(value=args.source_width, identity=args.source_identity, evidence=args.source_width_evidence)
    expanded, collapsed = build()
    cell_count = check(expanded, collapsed)
    counts = {}
    for r in collapsed:
        key = f"{r['role']} {ROLES[r['role']][0]}-{ROLES[r['role']][1] - 1}"
        counts.setdefault(key, {'rows': 0, 'cells': 0})
        counts[key]['rows'] += 1
        counts[key]['cells'] += (r['columns'][1] - r['columns'][0] + 1) if 'columns' in r else 1
    by_kind = {}
    for r in expanded:
        k = evidence_kind(r['evidence'])
        by_kind.setdefault(r['reader'], {}).setdefault(k, 0)
        by_kind[r['reader']][k] += 1
    pending = [dict(recipe=r['recipe'], role=r['role'], kind=r['kind'], column=r['column'], names=r['names'],
                    reader=r['reader'], family=r['family'], reason=r['evidence']['outstanding'])
               for r in expanded if evidence_kind(r['evidence']) == 'outstanding']
    short = BASELINE[:8]

    def cite(w):
        return f'{w["family"]} (delegated)' if isinstance(w, dict) else f'{w}@{short}'

    inventory, structure_rows = [], []
    for r in collapsed:
        cols = r['columns'] if 'columns' in r else [r['column'], r['column']]
        row = dict(recipe=r['recipe'], role=r['role'], kind=r['kind'], columns=list(cols), reader=r['reader'],
                   writers=[cite(w) for w in r['writers']], set_source_reads=list(r['set_source_read']),
                   evidence=r['evidence'], family=r['family'], names=r['names'])
        if r.get('note'):
            row['note'] = r['note']
        if r['evidence'].get('source_hash'):
            row['source_hash'] = r['evidence']['source_hash']
        if r['kind'] in ('numeric', 'categorical'):
            inventory.append(row)
        else:
            row.pop('columns')
            structure_rows.append(row)
    # Per recipe: may each reader write a non-zero value in this half's cells (delegated cells are the sibling's).
    registered = {}
    for r in expanded:
        if r['kind'] not in ('numeric', 'categorical'):
            continue
        k = evidence_kind(r['evidence'])
        if k == 'delegated':
            continue
        cell = registered.setdefault(r['recipe'], {'registered_writers': {}})['registered_writers'].setdefault(
            f"{r['role']}|{r['kind']}|{r['column']}", {})
        cell[r['reader']] = None if (r['role'] == 'tail' and r['reader'] == 'P') else k in ('witness', 'outstanding')
    document = dict(
        schema=SCHEMA, part='registered_writers: opponent tokens 7-12 and posterior tail 23-28', baseline_sha=BASELINE,
        generated_by='gpu_engine/a2_manifest_laneB.py',
        conventions=dict(
            recipes={'off': 'champion feature masks, self_moves off, no law', 'sm': 'self_moves on', 'sm_law3': 'self_moves on + set_posterior_law 3 (the December recipe)'},
            readers={'D': 'engine_device_observation.encode over engine_device_trackers.readout (law and posterior tables)',
                     'W': 'v4_encoder.encode + v5_observation._append_device', 'P': 'pokezero.showdown with pokezero.belief (tokens 0-22 only)'},
            reader_constructors={
                'W': 'declared_tables(...).world.source via load_factory (gpu_engine/v5_evaluation.py:642, :652)',
                'HostFold': 'load_factory (src/pokezero/recorded_encoder_runner.py:195)',
                'P': 'LocalShowdownEnv + DeclaredSourceConfig (split PR on #2110)',
                'recite': 'writer citations are at the baseline; at the integrated head only the reader-construction files changed by the split and #2110 are re-cited'},
            row='inventory: one row per (recipe, role, kind, columns:[start, end] inclusive, reader) in the merged manifest\'s row shape; writers are path:line@sha; set_source_reads cite the reads of the bound set source (empty: none); only zero/unreachable runs are collapsed. structure_rows: token type and attention of the role. recipes: registered_writers per recipe for this half (delegated F5/F6 cells left to the sibling inventory)',
            evidence='exactly one of witness (scenario/case_id/step list, with the default compared against), unreachable, zero, '
                     'delegated (opponent F5/F6 rows owned by the sibling inventory) or outstanding',
            change='a cell is exercised when it moves off its writer default (numeric != default, categorical id != 0), including the step-0 first view',
            witness_source='D/W: every directed witness runs with a literal source built from its own sets; P set-source cells need real-source runs',
            activation='witness refs name the planned activation; final coverage cites the observed write (run, case, step, reader) where the cell is non-default, checked by the evaluator. Rows marked provisional rest on a hard-support derivation',
            source_bound_zero='zero rows carrying source_hash bind only on runs whose bound source has that hash (real-source runs); literal-universe witnesses use their own limits or are exempt',
            set_source_reads='structural reads of the bound set source by this reader in this cell (path:line); [] = none'),
        source_width=dict(SOURCE_WIDTH) or None,
        witness_refs={ref: dict(where=v[0], observer=v[1], fact=v[2]) for ref, v in REFS.items()},
        cell_count=cell_count, row_counts=counts, evidence_counts_by_reader=by_kind,
        recipes=registered, inventory=inventory, structure_rows=structure_rows, outstanding=pending)
    # P/W structural asymmetries in this half: a cell where exactly one of W and P has a registered (possibly
    # non-zero) writer. Delegated cells belong to the sibling inventory.
    asymmetries = []
    for recipe, entry in registered.items():
        for key, cell in entry['registered_writers'].items():
            if not key.startswith('opponent|'):
                continue
            if bool(cell.get('W')) != bool(cell.get('P')):
                asymmetries.append(dict(recipe=recipe, cell=key, W=cell.get('W'), P=cell.get('P')))
    document['pw_structural_asymmetries'] = asymmetries
    if args.rows_out:
        discovery = {'witness': 'witness', 'zero': 'zero', 'unreachable': 'zero', 'outstanding': 'UNCOVERED'}
        rows_doc = dict(schema='pokezero.a2.inventory_rows.v1', baseline=short,
                        families={'lane B': 'opponent tokens 7-12 (except the delegated F5/F6 cells) and the posterior tail 23-28'},
                        rows=[])
        for row in inventory:
            k = evidence_kind(row['evidence'])
            if k == 'delegated':
                continue
            out = dict(recipe=row['recipe'], role=row['role'], kind=row['kind'], columns=row['columns'], reader=row['reader'],
                       family=row['family'], writers=row['writers'], default=0, discovery=discovery[k], evidence=row['evidence'])
            if row['set_source_reads']:
                out['set_source_reads'] = [f'{r}@{short}' for r in row['set_source_reads']]
            if row.get('source_hash'):
                out['source_hash'] = row['source_hash']
            rows_doc['rows'].append(out)
        with open(args.rows_out, 'w') as handle:
            handle.write(json.dumps(rows_doc, indent=1) + '\n')
    if args.setsource_out:
        cells = {}
        for row in inventory:
            if row['recipe'] != 'sm_law3' or row['role'] != 'opponent' or row['reader'] not in ('P', 'W') or not row['set_source_reads']:
                continue
            key = (row['kind'], tuple(row['columns']))
            cells.setdefault(key, dict(role='opponent', kind=row['kind'], columns=list(row['columns']), reads=[],
                                       note=row['family']))
            for r in row['set_source_reads']:
                cite_r = f'{r}@{short}'
                if cite_r not in cells[key]['reads']:
                    cells[key]['reads'].append(cite_r)
        fragment = dict(schema='pokezero.a2.p_setsource_cells.v1', recipe='sm_law3', baseline_sha=short, manifest_sha256=None,
                        status='FRAGMENT (tokens 7-12, lane B); merged and frozen with the manifest',
                        cells=[cells[k] for k in sorted(cells, key=lambda k: (k[0], k[1]))])
        with open(args.setsource_out, 'w') as handle:
            handle.write(json.dumps(fragment, indent=1) + '\n')
    text = json.dumps(document, indent=1, sort_keys=False) + '\n'
    with open(args.out, 'w') as handle:
        handle.write(text)
    if args.summary:
        lines = []
        index = {}
        for r in expanded:
            if r['recipe'] == 'sm_law3':
                index.setdefault((r['role'], r['kind'], r['column']), {})[r['reader']] = r
        for (role, kind, column), by in sorted(index.items(), key=lambda x: (x[0][0], x[0][1], -1 if x[0][2] is None else x[0][2])):
            d = by['D']
            ev = ' '.join(f"{k}:{evidence_kind(by[k]['evidence'])}" for k in READERS)
            refs = ','.join(d['evidence'].get('witness') or [])
            lines.append(f"{role}\t{kind}\t{column}\t{','.join(d['names'])}\t{d['family']}\t{ev}\t{refs}")
        with open(args.summary, 'w') as handle:
            handle.write('\n'.join(lines) + '\n')
    print(json.dumps(dict(out=args.out, sha256=hashlib.sha256(text.encode()).hexdigest(), cells=cell_count,
                          rows=len(collapsed), row_counts=counts, evidence=by_kind, outstanding=len(pending),
                          pw_structural_asymmetries=asymmetries)))
    return 0


if __name__ == '__main__':
    sys.exit(main())
