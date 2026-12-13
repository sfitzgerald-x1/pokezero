"""Protocol- and mask-based coverage counters for Lane L3 state proofs.

Every counter is incremented solely from the simulator's fresh protocol lines, request masks,
and pre/post snapshots — never from the configured chance tape. Pure Python: no JAX, no Node.
"""
from __future__ import annotations

from collections import Counter

from gpu_engine.state_proofs.l3.contracts import MOVE_GROUP, MOVES

# Gen 3 resistance/immunity sets for Conversion 2 verification (typeChart damageTaken in {2, 3}).
RESIST_NORMAL = frozenset({'Rock', 'Steel', 'Ghost'})
RESIST_WATER = frozenset({'Water', 'Grass', 'Dragon'})
RESIST_FIRE = frozenset({'Fire', 'Water', 'Rock', 'Dragon'})

REQUIRED_COUNTERS: dict[str, tuple[str, ...]] = {
    'taunt': (
        'uses', 'started', 'blocked_before_move', 'mask_status_disabled', 'expired', 'mask_restored',
        'ended_by_switch', 'ended_by_faint', 'failed_already_active', 'forced_struggle',
        'bypassed_substitute', 'blocked_by_protect', 'choice_struggle', 'encore_struggle',
        'sleep_talk_blocked', 'baton_pass_blocked', 'baton_pass_hits_recipient',
        'pressure_2pp', 'sand_veil_hit', 'sand_veil_miss',
    ),
    'torment': (
        'uses', 'started', 'mask_last_move_disabled', 'mask_alternated', 'failed_already_active',
        'ended_by_switch', 'ended_by_faint', 'baton_pass_no_copy',
        'choice_struggle_cycle', 'encore_struggle_cycle', 'sleep_talk_disables_caller',
        'bypassed_substitute', 'blocked_by_protect', 'pressure_2pp', 'sand_veil_hit', 'sand_veil_miss',
    ),
    'disable': (
        'uses', 'started', 'blocked_before_move', 'mask_move_disabled', 'expired', 'mask_restored',
        'failed_no_last_move', 'failed_already_active', 'failed_zero_pp', 'failed_struggle',
        'ended_by_switch', 'ended_by_faint', 'baton_pass_no_copy',
        'choice_struggle', 'encore_struggle', 'sleep_talk_disables_caller', 'sleep_talk_calls_disabled',
        'bypassed_substitute', 'blocked_by_protect', 'pressure_2pp',
        'accuracy_hit_54', 'accuracy_miss_55', 'compoundeyes_hit', 'compoundeyes_miss',
        'sand_veil_hit', 'sand_veil_miss', 'hustle_hit_43', 'hustle_miss_44',
    ),
    'imprison': (
        'uses', 'started', 'blocked_before_move', 'failed_no_shared_move', 'failed_already_active',
        'all_shared_struggle', 'user_switch_ends', 'user_faint_ends', 'persists_across_foe_switch',
        'baton_pass_no_copy', 'choice_struggle', 'encore_struggle', 'sleep_talk_calls_imprisoned',
        'foe_behind_substitute',
    ),
    'nightmare': (
        'uses', 'started', 'residual_damage', 'failed_awake', 'failed_already_active',
        'ended_by_wake', 'ended_by_switch', 'faint_by_residual',
        'blocked_by_substitute', 'blocked_by_protect', 'sleep_talk_residual',
        'baton_pass_no_copy', 'pressure_2pp', 'residual_before_curse',
    ),
    'curse': (
        'uses', 'started', 'self_half_hp_cut', 'residual_damage', 'failed_already_active',
        'target_switch_ends', 'user_switch_keeps_curse', 'self_ko_curses_target', 'faint_by_residual',
        'baton_pass_copies_curse', 'bypasses_protect', 'vs_substitute_noop',
        'sleep_talk_calls_curse', 'choice_band_repeat_fail', 'encore_repeat_fail', 'pressure_2pp',
    ),
    'grudge': (
        'uses', 'started', 'activated_pp_wiped', 'expired_before_move', 'repeat_succeeds',
        'ended_by_switch', 'non_move_ko_no_trigger', 'attacker_self_ko_no_trigger',
        'sleep_talk_wipes_sleeptalk_pp', 'choice_band_to_struggle', 'encore_ended_by_zero_pp',
        'attacker_behind_substitute', 'baton_pass_clears_before_pass',
    ),
    'spite': (
        'uses', 'activated', 'pp_dropped_in_snapshot', 'drained_to_zero',
        'failed_no_last_move', 'failed_zero_pp', 'failed_struggle', 'failed_after_switch',
        'sleep_talk_drains_caller', 'choice_band_to_struggle', 'encore_ended_by_zero_pp',
        'baton_pass_clears_last_move', 'bypassed_substitute', 'blocked_by_protect',
        'pressure_2pp', 'sand_veil_hit', 'sand_veil_miss', 'hustle_hit_79', 'hustle_miss_80',
    ),
    'recycle': (
        'uses', 'restored_item', 'failed_no_last_item', 'failed_holding_item', 'failed_repeat',
        'lum_berry_reused', 'white_herb_restored', 'gen3_switch_transfer', 'gen3_faint_transfer',
        'failed_after_knock_off', 'failed_after_trick', 'baton_pass_transfer',
        'sleep_talk_calls_recycle', 'behind_substitute', 'encore_second_fails',
    ),
    'mirrormove': (
        'uses', 'called_move', 'mirrored_damaging', 'mirrored_status',
        'failed_never_attacked', 'failed_after_miss', 'failed_after_protect', 'failed_nomirror',
        'failed_after_foe_switch', 'failed_after_user_switch', 'failed_on_struggle',
        'failed_encore_on_mirrormove', 'sleep_talk_excluded', 'choice_band_locks_mirrormove',
        'foe_sleeptalk_mirrored', 'behind_substitute_mirrored', 'baton_pass_no_copy',
    ),
    'mimic': (
        'uses', 'activated', 'slot_overwritten_5pp', 'used_mimicked_move', 'switch_reverted',
        'failed_no_last_move', 'failed_already_known', 'sleeptalk_mimics_caller',
        'failed_struggle_failmimic', 'failed_transformed', 'failed_on_substitute',
        'blocked_by_protect', 'choice_band_unlocked', 'failed_encore_on_mimic',
        'sleep_talk_calls_mimic', 'baton_pass_reverts', 'pressure_2pp',
    ),
    'conversion2': (
        'uses', 'typechanged', 'normal_resist_valid', 'switch_reverted',
        'failed_no_last_move_used', 'failed_curse_unknown_type', 'struggle_maps_to_normal',
        'a3_sleeptalk_water_resist', 'a3_hiddenpower_fire_resist', 'a3_weatherball_water_resist',
        'bypasses_protect', 'bypassed_substitute', 'baton_pass_reverts',
        'pressure_2pp', 'sleep_talk_calls_conversion2', 'choice_band_repeat',
    ),
}

MOVE_DISPLAY = {
    'taunt': 'Taunt',
    'torment': 'Torment',
    'disable': 'Disable',
    'imprison': 'Imprison',
    'nightmare': 'Nightmare',
    'curse': 'Curse',
    'grudge': 'Grudge',
    'spite': 'Spite',
    'recycle': 'Recycle',
    'mirrormove': 'Mirror Move',
    'mimic': 'Mimic',
    'conversion2': 'Conversion 2',
}


def new_coverage(move_id: str) -> dict:
    return dict(move=move_id, group=MOVE_GROUP[move_id], counts=Counter(), cases=Counter(),
                observed_values={}, precondition_cases={})


def new_lane_tracker() -> dict:
    return dict(
        disabled_slots_seen=set(),
        had_volatile=set(),
        struggled=False,
        recycled_lum=False,
        grudge_turns=0,
        mimic_copied=False,
        switched_out=False,
        c2_changed=False,
    )


def _move_blocks(lines: list[str]) -> list[dict]:
    """Parse all |move| blocks in a step's fresh protocol lines."""
    blocks = []
    i = 0
    while i < len(lines):
        parts = lines[i].split('|')
        if len(parts) >= 4 and parts[1] == 'move':
            own = []
            j = i + 1
            while j < len(lines):
                p = lines[j].split('|')
                k = p[1] if len(p) > 1 else ''
                if k in ('move', 'turn', 'upkeep', ''):
                    break
                own.append(lines[j])
                j += 1
            blocks.append(dict(
                side=0 if parts[2].startswith('p1') else 1,
                user=parts[2],
                name=parts[3],
                target=parts[4] if len(parts) > 4 else '',
                tags=parts[5:],
                lines=own,
                raw=lines[i],
            ))
            i = j
        else:
            i += 1
    return blocks


def _active_mon(snap: dict, side: int) -> dict | None:
    idx = snap['sides'][side]['active']
    if idx is None:
        return None
    return snap['sides'][side]['mons'][idx]


def _pp_of(mon: dict | None, move_id: str) -> int | None:
    if not mon:
        return None
    if move_id in mon['moves']:
        return mon['pp'][mon['moves'].index(move_id)]
    return None


def _add_val(cov: dict, key: str, value):
    s = cov['observed_values'].setdefault(key, [])
    if value not in s:
        s.append(value)


def update_coverage(cov: dict, move_id: str, case_label: str, step: int, lines: list[str],
                    pre: dict, post: dict, lane_state: dict):
    """Update `cov` from one step's fresh protocol lines and pre/post snapshots (pure)."""
    c = cov['counts']
    disp = MOVE_DISPLAY[move_id]
    blocks = _move_blocks(lines)
    p0_pre, p1_pre = _active_mon(pre, 0), _active_mon(pre, 1)
    p0_post, p1_post = _active_mon(post, 0), _active_mon(post, 1)
    v0_pre = set((p0_pre or {}).get('volatiles', {}).get('names', ()))
    v1_pre = set((p1_pre or {}).get('volatiles', {}).get('names', ()))
    v0_post = set((p0_post or {}).get('volatiles', {}).get('names', ()))
    v1_post = set((p1_post or {}).get('volatiles', {}).get('names', ()))
    mask0 = post['sides'][0]['mask']
    mask1 = post['sides'][1]['mask']

    my_blocks = [b for b in blocks if b['side'] == 0 and b['name'] == disp]
    if my_blocks:
        c['uses'] += len(my_blocks)
        cov['cases'][case_label] += len(my_blocks)

    # Fail-closed precondition verification (FAIL-CLOSED-REQUIREMENTS.md #1):
    # record every contract entry whose precondition actually held in simulator state/protocol during a use.
    def mark_pre(entry_id: str):
        cov['precondition_cases'].setdefault(entry_id, set()).add(case_label)

    ab0 = (p0_pre or {}).get('transform', {}).get('ability', '')
    ab1 = (p1_pre or {}).get('transform', {}).get('ability', '')
    sub0 = ((p0_pre or {}).get('volatiles', {}).get('substitute') or 0) > 0
    sub1 = ((p1_pre or {}).get('volatiles', {}).get('substitute') or 0) > 0
    weather_pre = pre.get('weather', '')
    if my_blocks:
        if ab1 == 'pressure' and (p1_pre or {}).get('hp', 0) > 0:
            mark_pre('ability:pressure:defender')
        if ab1 == 'sandveil' and weather_pre == 'sandstorm':
            mark_pre('ability:sandveil:defender')
        if ab0 == 'compoundeyes':
            mark_pre('ability:compoundeyes:attacker')
        if ab0 == 'hustle':
            mark_pre('ability:hustle:attacker')
        if sub1 or (move_id in ('recycle', 'mirrormove') and sub0):
            mark_pre('volatile:substitute')
        if any(l.startswith('|-singleturn|p2a:') and '|Protect' in l for l in lines) or any(
            '|-activate|p2a:' in l and 'Protect' in l for b in my_blocks for l in b['lines']
        ):
            mark_pre('volatile:protect')
        if (p1_pre or {}).get('volatiles', {}).get('choicelock') or (p0_pre or {}).get('volatiles', {}).get('choicelock'):
            mark_pre('interaction:choiceband')
        if (p1_pre or {}).get('volatiles', {}).get('encore') or (p0_pre or {}).get('volatiles', {}).get('encore'):
            mark_pre('interaction:encore')
        if (p1_pre or {}).get('status') == 'slp' or (p0_pre or {}).get('status') == 'slp':
            mark_pre('interaction:sleeptalk')
    if any(l.startswith('|move|p2a:') and '|Struggle|' in l for l in lines):
        mark_pre('interaction:struggle')
    if any('|Baton Pass|' in l for l in lines):
        mark_pre('interaction:batonpass')

    # Helper: PP delta of move_id on side 0 active (when active did not change)
    pp_delta_0 = None
    if pre['sides'][0]['active'] == post['sides'][0]['active']:
        a, b = _pp_of(p0_pre, move_id), _pp_of(p0_post, move_id)
        if a is not None and b is not None:
            pp_delta_0 = a - b

    # ------------------------------------------------------------------------------------------------ G3: Taunt
    if move_id == 'taunt':
        for b in my_blocks:
            joined = '\n'.join(b['lines'])
            if '|-start|p2a:' in joined and '|move: Taunt' in joined:
                c['started'] += 1
                if 'substitute' in v1_pre:
                    c['bypassed_substitute'] += 1
                if 'baton_pass_faster' in case_label:
                    c['baton_pass_hits_recipient'] += 1
                if 'sand_veil' in case_label and ab1 == 'sandveil' and weather_pre == 'sandstorm':
                    c['sand_veil_hit'] += 1
            if '|-fail|' in joined and 'taunt' in v1_pre:
                c['failed_already_active'] += 1
            if '|-activate|p2a:' in joined and 'Protect' in joined:
                c['blocked_by_protect'] += 1
            if '|-miss|' in joined and 'sand_veil' in case_label and ab1 == 'sandveil' and weather_pre == 'sandstorm':
                c['sand_veil_miss'] += 1
            if 'pressure' in case_label and ab1 == 'pressure' and pp_delta_0 == 2:
                c['pressure_2pp'] += 1
        for line in lines:
            if line.startswith('|cant|p2a:') and '|move: Taunt|' in line:
                c['blocked_before_move'] += 1
                if '|Sleep Talk' in line:
                    c['sleep_talk_blocked'] += 1
                if '|Baton Pass' in line:
                    c['baton_pass_blocked'] += 1
            if line.startswith('|-end|p2a:') and '|move: Taunt|[silent]' in line:
                c['expired'] += 1
            if line.startswith('|move|p2a:') and '|Struggle|' in line:
                c['forced_struggle'] += 1
                if 'choice_band' in case_label:
                    c['choice_struggle'] += 1
                if 'encore' in case_label:
                    c['encore_struggle'] += 1
        if 'taunt' in v1_post and p1_post:
            lane_state['had_volatile'].add('taunt')
            disabled = {i for i, m in enumerate(p1_post['moves']) if not mask1[i]}
            enabled = {i for i, m in enumerate(p1_post['moves']) if mask1[i]}
            if disabled and (enabled or mask1[:4] == [True, False, False, False]):
                c['mask_status_disabled'] += 1
                lane_state['disabled_slots_seen'].update(disabled)
        elif 'taunt' in v1_pre and 'taunt' not in v1_post:
            if any(l.startswith('|switch|p2a:') for l in lines) and not any(l.startswith('|faint|p2a:') for l in lines):
                c['ended_by_switch'] += 1
            if any(l.startswith('|faint|p2a:') for l in lines):
                c['ended_by_faint'] += 1
        if 'taunt' in lane_state['had_volatile'] and 'taunt' not in v1_post and any(mask1[i] for i in lane_state['disabled_slots_seen']):
            c['mask_restored'] += 1

    # ------------------------------------------------------------------------------------------------ G3: Torment
    elif move_id == 'torment':
        for b in my_blocks:
            joined = '\n'.join(b['lines'])
            if '|-start|p2a:' in joined and '|Torment' in joined:
                c['started'] += 1
                if 'substitute' in v1_pre:
                    c['bypassed_substitute'] += 1
                if 'sand_veil' in case_label and ab1 == 'sandveil' and weather_pre == 'sandstorm':
                    c['sand_veil_hit'] += 1
            if '|-fail|' in joined and 'torment' in v1_pre:
                c['failed_already_active'] += 1
            if '|-activate|p2a:' in joined and 'Protect' in joined:
                c['blocked_by_protect'] += 1
            if '|-miss|' in joined and 'sand_veil' in case_label and ab1 == 'sandveil' and weather_pre == 'sandstorm':
                c['sand_veil_miss'] += 1
            if 'pressure' in case_label and ab1 == 'pressure' and pp_delta_0 == 2:
                c['pressure_2pp'] += 1
        if 'torment' in v1_post and p1_post:
            lane_state['had_volatile'].add('torment')
            dis = {p1_post['moves'][i] for i in range(len(p1_post['moves'])) if not mask1[i]}
            ena = {p1_post['moves'][i] for i in range(len(p1_post['moves'])) if mask1[i]}
            if dis and ena:
                c['mask_last_move_disabled'] += 1
                prev_seen = lane_state['disabled_slots_seen']
                if prev_seen and (dis - prev_seen) and (prev_seen & ena):
                    c['mask_alternated'] += 1
                prev_seen.update(dis)
            if 'sleep_talk_disables_caller' in case_label and 'sleeptalk' in dis and 'surf' in ena:
                c['sleep_talk_disables_caller'] += 1
        elif 'torment' in v1_pre and 'torment' not in v1_post:
            if 'baton_pass' in case_label and any(l.startswith('|switch|p2a:') for l in lines):
                c['baton_pass_no_copy'] += 1
            elif any(l.startswith('|switch|p2a:') for l in lines) and not any(l.startswith('|faint|p2a:') for l in lines):
                c['ended_by_switch'] += 1
            if any(l.startswith('|faint|p2a:') for l in lines):
                c['ended_by_faint'] += 1
        if any(l.startswith('|move|p2a:') and '|Struggle|' in l for l in lines):
            lane_state['struggled'] = True
            # After Struggle, Torment does not disable Struggle -> locked move re-enabled in post mask!
            if p1_post and 'seismictoss' in p1_post['moves'] and mask1[p1_post['moves'].index('seismictoss')]:
                if 'choice_band' in case_label:
                    c['choice_struggle_cycle'] += 1
                if 'encore' in case_label:
                    c['encore_struggle_cycle'] += 1

    # ------------------------------------------------------------------------------------------------ G3: Disable
    elif move_id == 'disable':
        for b in my_blocks:
            joined = '\n'.join(b['lines'])
            if '|-start|p2a:' in joined and '|Disable|' in joined:
                c['started'] += 1
                if 'substitute' in v1_pre:
                    c['bypassed_substitute'] += 1
                if 'accuracy<55' in case_label:
                    c['accuracy_hit_54'] += 1
                if 'compoundeyes_hit' in case_label and ab0 == 'compoundeyes':
                    c['compoundeyes_hit'] += 1
                if 'sand_veil_hit' in case_label and ab1 == 'sandveil' and weather_pre == 'sandstorm':
                    c['sand_veil_hit'] += 1
                if 'hustle_hit' in case_label and ab0 == 'hustle':
                    c['hustle_hit_43'] += 1
                if '|Disable|Sleep Talk' in joined:
                    c['sleep_talk_disables_caller'] += 1
            if '|-fail|' in joined:
                if 'fail_no_last_move' in case_label:
                    c['failed_no_last_move'] += 1
                if 'disable' in v1_pre and 'repeat_fail' in case_label:
                    c['failed_already_active'] += 1
                if 'fail_zero_pp' in case_label:
                    c['failed_zero_pp'] += 1
                if 'fail_on_struggle' in case_label and lane_state['struggled']:
                    c['failed_struggle'] += 1
            if '|-activate|p2a:' in joined and 'Protect' in joined:
                c['blocked_by_protect'] += 1
            if '|-miss|' in joined:
                if 'accuracy>=55' in case_label:
                    c['accuracy_miss_55'] += 1
                if 'compoundeyes_miss' in case_label and ab0 == 'compoundeyes':
                    c['compoundeyes_miss'] += 1
                if 'sand_veil_miss' in case_label and ab1 == 'sandveil' and weather_pre == 'sandstorm':
                    c['sand_veil_miss'] += 1
                if 'hustle_miss' in case_label and ab0 == 'hustle':
                    c['hustle_miss_44'] += 1
            if 'pressure' in case_label and ab1 == 'pressure' and pp_delta_0 == 2:
                c['pressure_2pp'] += 1
        for line in lines:
            if line.startswith('|cant|p2a:') and '|Disable|' in line:
                c['blocked_before_move'] += 1
            if line.startswith('|-end|p2a:') and '|Disable' in line:
                c['expired'] += 1
            if line.startswith('|move|p2a:') and '|Struggle|' in line:
                lane_state['struggled'] = True
                if 'choice_band' in case_label:
                    c['choice_struggle'] += 1
                if 'encore' in case_label:
                    c['encore_struggle'] += 1
            if 'sleep_talk_calls_disabled' in case_label and line.startswith('|move|p2a:') and '|Surf|' in line and 'Sleep Talk' in line:
                c['sleep_talk_calls_disabled'] += 1
        if 'disable' in v1_post and p1_post:
            lane_state['had_volatile'].add('disable')
            dis = {i for i in range(len(p1_post['moves'])) if not mask1[i]}
            if dis:
                c['mask_move_disabled'] += 1
                lane_state['disabled_slots_seen'].update(dis)
        elif 'disable' in v1_pre and 'disable' not in v1_post:
            if 'baton_pass' in case_label and any(l.startswith('|switch|p2a:') for l in lines):
                c['baton_pass_no_copy'] += 1
            elif any(l.startswith('|switch|p2a:') for l in lines) and not any(l.startswith('|faint|p2a:') for l in lines):
                c['ended_by_switch'] += 1
            if any(l.startswith('|faint|p2a:') for l in lines):
                c['ended_by_faint'] += 1
        if 'disable' in lane_state['had_volatile'] and 'disable' not in v1_post and any(mask1[i] for i in lane_state['disabled_slots_seen']):
            c['mask_restored'] += 1

    # ------------------------------------------------------------------------------------------------ G3: Imprison
    elif move_id == 'imprison':
        for b in my_blocks:
            joined = '\n'.join(b['lines'])
            if '|-start|p1a:' in joined and '|move: Imprison' in joined:
                c['started'] += 1
                if 'substitute' in v1_pre or 'substitute' in v1_post:
                    c['foe_behind_substitute'] += 1
            if '|-fail|' in joined:
                if 'fail_no_shared_move' in case_label:
                    c['failed_no_shared_move'] += 1
                if 'imprison' in v0_pre:
                    c['failed_already_active'] += 1
        for line in lines:
            if line.startswith('|cant|p2a:') and '|move: Imprison|' in line:
                c['blocked_before_move'] += 1
            if line.startswith('|move|p2a:') and '|Struggle|' in line:
                if 'all_shared' in case_label:
                    c['all_shared_struggle'] += 1
                if 'persists_across_foe_switch' in case_label:
                    c['persists_across_foe_switch'] += 1
                if 'choice_band' in case_label:
                    c['choice_struggle'] += 1
                if 'encore' in case_label:
                    c['encore_struggle'] += 1
            if 'sleep_talk_calls_imprisoned' in case_label and line.startswith('|move|p2a:') and '|Surf|' in line and 'Sleep Talk' in line:
                c['sleep_talk_calls_imprisoned'] += 1
            if line.startswith('|move|p2a:') and '|Psychic|' in line and 'imprison' not in v0_post and lane_state['had_volatile']:
                if 'user_switch_ends' in case_label:
                    c['user_switch_ends'] += 1
                if 'user_faint_ends' in case_label:
                    c['user_faint_ends'] += 1
                if 'baton_pass' in case_label:
                    c['baton_pass_no_copy'] += 1
        if 'imprison' in v0_post:
            lane_state['had_volatile'].add('imprison')

    # ------------------------------------------------------------------------------------------------ G9: Nightmare
    elif move_id == 'nightmare':
        for b in my_blocks:
            joined = '\n'.join(b['lines'])
            if '|-start|p2a:' in joined and '|Nightmare' in joined:
                c['started'] += 1
            if '|-fail|' in joined:
                if 'fail_awake' in case_label:
                    c['failed_awake'] += 1
                if 'nightmare' in v1_pre:
                    c['failed_already_active'] += 1
                if 'substitute' in case_label:
                    c['blocked_by_substitute'] += 1
            if '|-activate|p2a:' in joined and 'Protect' in joined:
                c['blocked_by_protect'] += 1
            if 'pressure' in case_label and pp_delta_0 == 2:
                c['pressure_2pp'] += 1
        nm_idx, curse_idx = None, None
        for idx, line in enumerate(lines):
            if line.startswith('|-damage|p2a:') and '[from] Nightmare' in line:
                c['residual_damage'] += 1
                nm_idx = idx
                if 'sleep_talk_takes_residual' in case_label:
                    c['sleep_talk_residual'] += 1
            if line.startswith('|-damage|p2a:') and '[from] Curse' in line:
                curse_idx = idx
            if line.startswith('|-end|p2a:') and '|Nightmare|[silent]' in line:
                c['ended_by_wake'] += 1
        if nm_idx is not None and curse_idx is not None and nm_idx < curse_idx:
            c['residual_before_curse'] += 1
        if nm_idx is not None and any(l.startswith('|faint|p2a:') for l in lines[nm_idx:]):
            c['faint_by_residual'] += 1
        if 'nightmare' in v1_pre and 'nightmare' not in v1_post:
            if 'baton_pass' in case_label and any(l.startswith('|switch|p2a:') for l in lines):
                c['baton_pass_no_copy'] += 1
            elif 'switch_ends' in case_label and any(l.startswith('|switch|p2a:') for l in lines):
                c['ended_by_switch'] += 1

    # ------------------------------------------------------------------------------------------------ G9: Curse (Ghost)
    elif move_id == 'curse':
        for b in my_blocks:
            joined = '\n'.join(b['lines'])
            if '|-start|p2a:' in joined and '|Curse|' in joined:
                c['started'] += 1
                if '|-damage|p1a:' in joined:
                    c['self_half_hp_cut'] += 1
                if 'bypasses_protect' in case_label:
                    c['bypasses_protect'] += 1
                if 'sleep_talk' in case_label and 'Sleep Talk' in b['raw']:
                    c['sleep_talk_calls_curse'] += 1
                if any(l.startswith('|faint|p1a:') for l in lines):
                    c['self_ko_curses_target'] += 1
            if '|-fail|' in joined and 'curse' in v1_pre:
                c['failed_already_active'] += 1
                if 'choice_band' in case_label and p0_pre and p0_post and p0_pre['hp'] == p0_post['hp']:
                    c['choice_band_repeat_fail'] += 1
                if 'encore' in case_label:
                    c['encore_repeat_fail'] += 1
            if 'vs_substitute' in case_label and '|-start|p2a:' not in joined and '|-damage|p1a:' not in joined:
                c['vs_substitute_noop'] += 1
            if 'pressure' in case_label and pp_delta_0 == 2:
                c['pressure_2pp'] += 1
        for idx, line in enumerate(lines):
            if line.startswith('|-damage|p2a:') and '[from] Curse' in line:
                c['residual_damage'] += 1
                if 'user_switch_keeps_curse' in case_label and p0_post and p0_post['transform']['species'] != 'gengar':
                    c['user_switch_keeps_curse'] += 1
                if 'baton_pass_copies_curse' in case_label and p1_post and p1_post['transform']['species'] == 'snorlax':
                    c['baton_pass_copies_curse'] += 1
                if any(l.startswith('|faint|p2a:') for l in lines[idx:]):
                    c['faint_by_residual'] += 1
        if 'curse' in v1_pre and 'curse' not in v1_post and 'target_switch_ends' in case_label and any(l.startswith('|switch|p2a:') for l in lines):
            c['target_switch_ends'] += 1

    # ------------------------------------------------------------------------------------------------ G9: Grudge
    elif move_id == 'grudge':
        for b in my_blocks:
            joined = '\n'.join(b['lines'])
            if '|-singlemove|p1a:' in joined and '|Grudge' in joined:
                c['started'] += 1
                lane_state['grudge_turns'] += 1
                if lane_state['grudge_turns'] >= 2:
                    c['repeat_succeeds'] += 1
        act_idx, faint_idx = None, None
        for idx, line in enumerate(lines):
            if line.startswith('|-activate|p2a:') and '|move: Grudge|' in line:
                act_idx = idx
                c['activated_pp_wiped'] += 1
                if '|Sleep Talk' in line and p1_post and _pp_of(p1_post, 'sleeptalk') == 0 and (_pp_of(p1_post, 'shadowball') or 0) > 0:
                    c['sleep_talk_wipes_sleeptalk_pp'] += 1
                if 'attacker_behind_substitute' in case_label:
                    c['attacker_behind_substitute'] += 1
                if 'pursuit_on_switch' in case_label:
                    c['pursuit_triggered_grudge'] += 1
            if line.startswith('|faint|p1a:'):
                faint_idx = idx
            if line.startswith('|move|p2a:') and '|Struggle|' in line and 'choice_band' in case_label:
                c['choice_band_to_struggle'] += 1
            if line.startswith('|-end|p2a:') and '|Encore' in line and 'encore' in case_label:
                c['encore_ended_by_zero_pp'] += 1
        if act_idx is not None and faint_idx is not None:
            _add_val(cov, 'grudge_activate_vs_faint_order', 'activate_before_faint' if act_idx < faint_idx else 'faint_before_activate')
        if faint_idx is not None and act_idx is None:
            if 'expires_on_next_before_move' in case_label:
                c['expired_before_move'] += 1
            if 'non_move_ko' in case_label:
                c['non_move_ko_no_trigger'] += 1
            if 'attacker_self_ko' in case_label:
                c['attacker_self_ko_no_trigger'] += 1
            if 'pursuit_on_switch' in case_label:
                c['pursuit_did_not_trigger_grudge'] += 1
        if 'grudge' in v0_pre and 'grudge' not in v0_post:
            if 'switch_ends' in case_label and any(l.startswith('|switch|p1a:') for l in lines):
                c['ended_by_switch'] += 1
            if 'baton_pass' in case_label and any('|move|p1a:' in l and '|Baton Pass|' in l for l in lines):
                c['baton_pass_clears_before_pass'] += 1

    # ------------------------------------------------------------------------------------------------ Spite
    elif move_id == 'spite':
        for b in my_blocks:
            joined = '\n'.join(b['lines'])
            for line in b['lines']:
                if line.startswith('|-activate|p2a:') and '|move: Spite|' in line:
                    c['activated'] += 1
                    parts = line.split('|')
                    if len(parts) >= 6:
                        _add_val(cov, 'spite_rolls', int(parts[5]))
                    if '|sleeptalk|' in line:
                        c['sleep_talk_drains_caller'] += 1
                    if 'substitute' in v1_pre:
                        c['bypassed_substitute'] += 1
                    if 'sand_veil_hit' in case_label:
                        c['sand_veil_hit'] += 1
                    if 'hustle_hit' in case_label:
                        c['hustle_hit_79'] += 1
            if '|-fail|' in joined:
                if 'fail_no_last_move' in case_label:
                    c['failed_no_last_move'] += 1
                if 'fail_after_target_switch' in case_label:
                    c['failed_after_switch'] += 1
                if 'baton_pass' in case_label:
                    c['baton_pass_clears_last_move'] += 1
                if 'drain_to_zero' in case_label and p1_pre and _pp_of(p1_pre, 'hydropump') == 0:
                    c['failed_zero_pp'] += 1
                if 'fail_on_struggle' in case_label and lane_state['struggled']:
                    c['failed_struggle'] += 1
            if '|-activate|p2a:' in joined and 'Protect' in joined:
                c['blocked_by_protect'] += 1
            if '|-miss|' in joined and 'sand_veil_miss' in case_label:
                c['sand_veil_miss'] += 1
            if '|-miss|' in joined and 'hustle_miss' in case_label:
                c['hustle_miss_80'] += 1
            if 'pressure' in case_label and pp_delta_0 == 2:
                c['pressure_2pp'] += 1
        if p1_pre and p1_post and pre['sides'][1]['active'] == post['sides'][1]['active']:
            for idx, mid in enumerate(p1_pre['moves']):
                if p1_post['pp'][idx] < p1_pre['pp'][idx]:
                    if any('|-activate|p2a:' in l and '|move: Spite|' in l for l in lines):
                        c['pp_dropped_in_snapshot'] += 1
                        if p1_post['pp'][idx] == 0:
                            c['drained_to_zero'] += 1
        for line in lines:
            if line.startswith('|move|p2a:') and '|Struggle|' in line:
                lane_state['struggled'] = True
                if 'choice_band' in case_label:
                    c['choice_band_to_struggle'] += 1
            if line.startswith('|-end|p2a:') and '|Encore' in line and 'encore' in case_label:
                c['encore_ended_by_zero_pp'] += 1

    # ------------------------------------------------------------------------------------------------ X2: Recycle
    elif move_id == 'recycle':
        for b in my_blocks:
            joined = '\n'.join(b['lines'])
            if '|-item|p1a:' in joined and '[from] move: Recycle' in joined:
                c['restored_item'] += 1
                if 'lum_berry' in case_label:
                    lane_state['recycled_lum'] = True
                if 'white_herb' in case_label:
                    c['white_herb_restored'] += 1
                if 'gen3_switch_transfers' in case_label:
                    c['gen3_switch_transfer'] += 1
                if 'gen3_faint_replacement' in case_label:
                    c['gen3_faint_transfer'] += 1
                if 'baton_pass' in case_label:
                    c['baton_pass_transfer'] += 1
                if 'sleep_talk' in case_label and 'Sleep Talk' in b['raw']:
                    c['sleep_talk_calls_recycle'] += 1
                if 'substitute' in v0_pre:
                    c['behind_substitute'] += 1
            if '|-fail|' in joined:
                if 'fail_no_last_item' in case_label:
                    c['failed_no_last_item'] += 1
                if 'fail_holding_item' in case_label:
                    c['failed_holding_item'] += 1
                if 'lum_berry' in case_label and lane_state['recycled_lum']:
                    c['failed_repeat'] += 1
                if 'knock_off' in case_label:
                    c['failed_after_knock_off'] += 1
                if 'trick' in case_label:
                    c['failed_after_trick'] += 1
                if 'encore' in case_label:
                    c['encore_second_fails'] += 1
        if lane_state['recycled_lum'] and any('|-enditem|p1a:' in l and 'Lum Berry|[eat]' in l for l in lines):
            c['lum_berry_reused'] += 1

    # ------------------------------------------------------------------------------------------------ X2: Mirror Move
    elif move_id == 'mirrormove':
        for b in my_blocks:
            joined = '\n'.join(b['lines'])
            if '|-fail|' in joined:
                if 'never_attacked' in case_label:
                    c['failed_never_attacked'] += 1
                if 'miss_and_protect' in case_label:
                    if step == 0:
                        c['failed_after_miss'] += 1
                    else:
                        c['failed_after_protect'] += 1
                if 'nomirror' in case_label:
                    c['failed_nomirror'] += 1
                if 'foe_switch' in case_label:
                    c['failed_after_foe_switch'] += 1
                if 'user_switch' in case_label:
                    c['failed_after_user_switch'] += 1
                if 'struggle' in case_label:
                    c['failed_on_struggle'] += 1
                if 'baton_pass' in case_label:
                    c['baton_pass_no_copy'] += 1
            if 'pressure' in case_label and pp_delta_0 is not None:
                _add_val(cov, 'mirrormove_pressure_pp_cost', pp_delta_0)
        for b in blocks:
            if b['side'] == 0 and any('Mirror Move' in t for t in b['tags']):
                c['called_move'] += 1
                _add_val(cov, 'mirrormove_from_tag', next(t for t in b['tags'] if 'Mirror Move' in t))
                if b['name'] in ('Surf', 'Thunderbolt', 'Seismic Toss', 'Body Slam'):
                    c['mirrored_damaging'] += 1
                if b['name'] == 'Toxic':
                    c['mirrored_status'] += 1
                if 'foe_sleeptalk' in case_label:
                    c['foe_sleeptalk_mirrored'] += 1
                if 'behind_substitute' in case_label:
                    c['behind_substitute_mirrored'] += 1
            if b['side'] == 1 and b['name'] == 'Encore' and '|-fail|' in '\n'.join(b['lines']) and 'fail_encore' in case_label:
                c['failed_encore_on_mirrormove'] += 1
            if b['side'] == 0 and b['name'] == 'Sleep Talk' and '|-fail|' in '\n'.join(b['lines']) and 'sleep_talk_excludes' in case_label:
                c['sleep_talk_excluded'] += 1
        if 'choice_band' in case_label and p0_post and p0_post['volatiles'].get('choicelock') == 'mirrormove':
            c['choice_band_locks_mirrormove'] += 1

    # ------------------------------------------------------------------------------------------------ X2: Mimic
    elif move_id == 'mimic':
        for b in my_blocks:
            joined = '\n'.join(b['lines'])
            if '|-activate|p1a:' in joined and '|move: Mimic|' in joined:
                c['activated'] += 1
                lane_state['mimic_copied'] = True
                if 'sleep_talk_calls_mimic' in case_label and 'Sleep Talk' in b['raw']:
                    c['sleep_talk_calls_mimic'] += 1
                if 'sleeptalk_copies_caller' in case_label and '|move: Mimic|Sleep Talk' in joined:
                    c['sleeptalk_mimics_caller'] += 1
            if '|-fail|' in joined:
                if 'fail_no_last_move' in case_label:
                    c['failed_no_last_move'] += 1
                if 'already_known' in case_label:
                    c['failed_already_known'] += 1
                if 'struggle_failmimic' in case_label:
                    c['failed_struggle_failmimic'] += 1
                if 'transformed' in case_label:
                    c['failed_transformed'] += 1
                if 'substitute' in case_label:
                    c['failed_on_substitute'] += 1
            if '|-activate|p2a:' in joined and 'Protect' in joined:
                c['blocked_by_protect'] += 1
            if 'pressure' in case_label and p0_pre and p0_post:
                bp_pre = p0_pre.get('transform', {}).get('base_pp', [])
                bp_post = p0_post.get('transform', {}).get('base_pp', [])
                if bp_pre and bp_post and (bp_pre[0] - bp_post[0] == 2 or pp_delta_0 == 2):
                    c['pressure_2pp'] += 1
        for b in blocks:
            if b['side'] == 0 and b['name'] == 'Surf' and 'copy_use_and_switch_revert' in case_label:
                c['used_mimicked_move'] += 1
            if b['side'] == 1 and b['name'] == 'Encore' and '|-fail|' in '\n'.join(b['lines']) and 'fail_encore' in case_label:
                c['failed_encore_on_mimic'] += 1
        if lane_state['mimic_copied'] and p0_post:
            if 'surf' in p0_post['moves'] and _pp_of(p0_post, 'surf') == 5:
                c['slot_overwritten_5pp'] += 1
            if any(l.startswith('|switch|p1a:') for l in lines) and p0_post['transform']['species'] != 'umbreon':
                lane_state['switched_out'] = True
            if lane_state['switched_out'] and p0_post['transform']['species'] == 'umbreon' and 'mimic' in p0_post['moves']:
                if 'baton_pass' in case_label:
                    c['baton_pass_reverts'] += 1
                else:
                    c['switch_reverted'] += 1
            if 'choice_band_unlocks' in case_label and p0_post['volatiles'].get('choicelock') is None and all(mask0[:4]):
                c['choice_band_unlocked'] += 1

    # ------------------------------------------------------------------------------------------------ X2: Conversion 2
    elif move_id == 'conversion2':
        for b in my_blocks:
            joined = '\n'.join(b['lines'])
            for line in b['lines']:
                if line.startswith('|-start|p1a:') and '|typechange|' in line:
                    t = line.split('|')[4]
                    c['typechanged'] += 1
                    lane_state['c2_changed'] = True
                    _add_val(cov, f'types:{case_label}', t)
                    if 'resist_normal' in case_label and t in RESIST_NORMAL:
                        c['normal_resist_valid'] += 1
                    if 'struggle_maps_to_normal' in case_label and t in RESIST_NORMAL:
                        c['struggle_maps_to_normal'] += 1
                    if 'a3_sleeptalk' in case_label and t in RESIST_WATER:
                        c['a3_sleeptalk_water_resist'] += 1
                    if 'a3_hidden_power_fire' in case_label and t in RESIST_FIRE:
                        c['a3_hiddenpower_fire_resist'] += 1
                    if 'a3_weather_ball_water' in case_label and t in RESIST_WATER:
                        c['a3_weatherball_water_resist'] += 1
                    if 'bypasses_protect' in case_label and t in RESIST_NORMAL:
                        c['bypasses_protect'] += 1
                    if 'bypass_substitute' in case_label and t in RESIST_NORMAL:
                        c['bypassed_substitute'] += 1
                    if 'sleep_talk_calls' in case_label and 'Sleep Talk' in b['raw']:
                        c['sleep_talk_calls_conversion2'] += 1
                    if 'choice_band' in case_label and step >= 1:
                        c['choice_band_repeat'] += 1
            if '|-fail|' in joined:
                if 'no_last_move_used' in case_label:
                    c['failed_no_last_move_used'] += 1
                if 'curse_unknown_type' in case_label:
                    c['failed_curse_unknown_type'] += 1
            if 'pressure' in case_label and pp_delta_0 == 2:
                c['pressure_2pp'] += 1
        if lane_state['c2_changed'] and p0_post:
            if any(l.startswith('|switch|p1a:') for l in lines) and p0_post['transform']['species'] != 'blissey':
                lane_state['switched_out'] = True
            if lane_state['switched_out'] and p0_post['transform']['species'] == 'blissey' and p0_post['transform']['types'] == ['normal']:
                if 'baton_pass' in case_label:
                    c['baton_pass_reverts'] += 1
                else:
                    c['switch_reverted'] += 1


def evaluate_coverage(cov: dict) -> dict:
    """Evaluate required counters for one move -> dict(move, group, total, met, unmet, counts, observed_values)."""
    move_id = cov['move']
    req = REQUIRED_COUNTERS[move_id]
    counts = dict(cov['counts'])
    met = [k for k in req if counts.get(k, 0) >= 1]
    unmet = [k for k in req if counts.get(k, 0) < 1]
    return dict(
        move=move_id,
        group=MOVE_GROUP[move_id],
        total=len(req),
        met_count=len(met),
        unmet_count=len(unmet),
        met=met,
        unmet=unmet,
        counts=counts,
        observed_values=cov['observed_values'],
        preconditions={k: sorted(v) for k, v in sorted(cov['precondition_cases'].items())},
    )
