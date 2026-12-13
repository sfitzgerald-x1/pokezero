"""Pure protocol-line + snapshot coverage counters for Lane L2 state-proof scenarios.

Counts mechanics exclusively from what the simulator actually emitted in its protocol lines
and pre/post snapshots (never from the configured chance tape).
"""
from __future__ import annotations

from collections import Counter


def _id(text: str) -> str:
    return ''.join(ch for ch in text.lower() if ch.isalnum())


def _side(ident: str):
    if ident.startswith('p1'):
        return 0
    if ident.startswith('p2'):
        return 1
    return None


def _active_mon(snap, side):
    a = snap['sides'][side]['active']
    if a is None:
        return None
    return snap['sides'][side]['mons'][a]


def _pp_of(mon, move_id):
    if not mon:
        return None
    for mid, pp in zip(mon['moves'], mon['pp']):
        if mid == move_id:
            return pp
    return None


def _parse_blocks(lines):
    """Split one step's fresh protocol lines into move blocks and residual/other blocks."""
    blocks = []
    cur = dict(kind='pre', user=None, move=None, target=None, from_tag='', lines=[])
    for line in lines:
        p = line.split('|')
        kind = p[1] if len(p) > 1 else ''
        if kind in ('turn', 'upkeep') or line == '|':
            if cur['lines'] or cur['kind'] != 'pre':
                blocks.append(cur)
            cur = dict(kind='residual', user=None, move=None, target=None, from_tag='', lines=[])
            continue
        if kind == 'move' and len(p) >= 4:
            if cur['lines'] or cur['kind'] != 'pre':
                blocks.append(cur)
            from_tag = next((x for x in p[5:] if x.startswith('[from]')), '')
            cur = dict(
                kind='move',
                user=_side(p[2]),
                user_ident=p[2],
                move=_id(p[3]),
                move_name=p[3],
                target=_side(p[4]) if len(p) > 4 and p[4] else None,
                target_ident=p[4] if len(p) > 4 else '',
                from_tag=from_tag,
                raw=line,
                lines=[line],
            )
            continue
        cur['lines'].append(line)
    if cur['lines'] or cur['kind'] != 'pre':
        blocks.append(cur)
    return blocks


REQUIRED_COUNTERS = {
    # G2: Side guards
    'safeguard': (
        'sidestart_safeguard',
        'sideend_safeguard',
        'expiry_turn_5',
        'reuse_fail',
        'block_primary_status',
        'block_secondary_status',
        'block_confusion_volatile',
        'swagger_boost_kept_confusion_blocked',
        'block_yawn_volatile',
        'allow_yawn_delayed_sleep',
        'allow_self_rest',
        'block_synchronize',
        'block_contact_status',
        'persist_on_switch',
        'persist_on_faint',
        'not_removed_by_brickbreak',
        'status_lands_after_expiry',
        'snatched_by_foe',
    ),
    'mist': (
        'sidestart_mist',
        'sideend_mist',
        'expiry_turn_5',
        'reuse_fail',
        'block_primary_drop',
        'block_secondary_drop',
        'block_intimidate',
        'allow_self_drop',
        'allow_foe_positive_boost',
        'bypassed_by_haze',
        'persist_on_switch',
        'persist_on_faint',
        'not_removed_by_brickbreak',
        'drop_lands_after_expiry',
        'snatched_by_foe',
    ),
    # G8: Flags
    'focusenergy': (
        'start_focusenergy',
        'volatile_present',
        'reuse_fail',
        'crit_at_roll_3',
        'no_crit_at_roll_4',
        'blocked_by_armor',
        'cleared_on_switch',
        'copied_by_batonpass',
        'cleared_on_faint',
        'snatched_by_foe',
    ),
    'minimize': (
        'boost_evasion_1',
        'volatile_present',
        'reuse_raises_again',
        'fail_at_plus6',
        'double_damage_stomp',
        'double_damage_astonish',
        'double_damage_extrasensory',
        'double_damage_needlearm',
        'non_minimize_unchanged',
        'stomp_can_miss_gen3',
        'not_copied_by_batonpass',
        'cleared_on_switch',
        'cleared_on_faint',
        'snatched_by_foe',
    ),
    'charge': (
        'start_charge',
        'volatile_present',
        'no_spd_boost_gen3',
        'electric_2x_damage',
        'consumed_after_electric',
        'cleared_by_non_electric',
        'reuse_stays_active',
        'cleared_on_move_aborted',
        'cleared_on_switch',
        'cleared_on_protect',
        'cleared_on_immune',
        'snatched_by_foe',
    ),
    'mudsport': (
        'start_mudsport',
        'volatile_present',
        'reuse_fail',
        'halves_foe_electric',
        'halves_own_electric',
        'non_electric_unchanged',
        'ended_on_switch',
        'copied_by_batonpass',
        'ended_on_faint',
        'works_vs_substitute',
        'not_snatched',
    ),
    'watersport': (
        'start_watersport',
        'volatile_present',
        'reuse_fail',
        'halves_foe_fire',
        'halves_own_fire',
        'non_fire_unchanged',
        'ended_on_switch',
        'copied_by_batonpass',
        'ended_on_faint',
        'works_vs_substitute',
        'not_snatched',
    ),
    'foresight': (
        'start_foresight',
        'volatile_present',
        'reuse_fail',
        'ghost_immune_before',
        'ghost_hit_by_normal',
        'ghost_hit_by_fighting',
        'positive_evasion_ignored',
        'negative_evasion_preserved',
        'bypasses_substitute',
        'blocked_by_protect',
        'hustle_miss',
        'sandveil_miss',
        'pressure_2pp',
        'cleared_on_switch',
        'not_copied_by_batonpass',
        'cleared_on_faint',
        'not_bounced_by_magiccoat',
    ),
    'odorsleuth': (
        'start_foresight_via_odorsleuth',
        'volatile_present',
        'reuse_fail',
        'cross_reuse_with_foresight_fail',
        'ghost_immune_before',
        'ghost_hit_by_normal',
        'ghost_hit_by_fighting',
        'positive_evasion_ignored',
        'bypasses_substitute',
        'blocked_by_protect',
        'hustle_miss',
        'sandveil_miss',
        'pressure_2pp',
        'cleared_on_switch',
        'not_copied_by_batonpass',
        'cleared_on_faint',
        'not_bounced_by_magiccoat',
    ),
    'lockon': (
        'activate_lockon',
        'volatile_present',
        'guaranteed_hit_at_roll_99',
        'expired_miss_turn_after',
        'hit_through_fly',
        'ohko_guaranteed_hit',
        'reuse_fail',
        'invalidated_by_target_switch',
        'blocked_by_substitute',
        'blocked_by_protect',
        'hustle_miss',
        'sandveil_miss',
        'pressure_2pp',
        'cleared_on_switch',
        'batonpass_copy_observed',
    ),
    'mindreader': (
        'activate_mindreader',
        'volatile_present',
        'guaranteed_hit_at_roll_99',
        'expired_miss_turn_after',
        'hit_through_dig',
        'ohko_guaranteed_hit',
        'reuse_fail',
        'cross_reuse_with_lockon_fail',
        'invalidated_by_target_switch',
        'blocked_by_substitute',
        'blocked_by_protect',
        'hustle_miss',
        'sandveil_miss',
        'pressure_2pp',
        'cleared_on_switch',
    ),
    # G10: One-turn intercepts
    'magiccoat': (
        'singleturn_magiccoat',
        'bounce_status',
        'bounce_confusion',
        'bounce_stat_drop',
        'bounce_leechseed',
        'bounce_respects_immunity',
        'bounce_respects_substitute',
        'bounce_can_miss',
        'non_reflectable_spikes_passes',
        'non_reflectable_taunt_passes',
        'non_reflectable_damage_passes',
        'expires_after_one_turn',
        'midturn_request_flag_up',
    ),
    'snatch': (
        'singleturn_snatch',
        'steal_boost',
        'steal_heal',
        'steal_substitute',
        'steal_side_condition',
        'steal_through_substitute',
        'non_snatchable_damage_passes',
        'non_snatchable_wish_passes',
        'non_snatchable_protect_passes',
        'pressure_deducts_2pp',
        'non_pressure_deducts_1pp',
        'expires_after_one_turn',
        'midturn_request_flag_up',
    ),
    # G11: Doubles-only
    'helpinghand': (
        'used_helpinghand',
        'notarget_in_singles',
        'zero_volatile_created',
        'pp_deducted',
        'pressure_still_1pp',
    ),
    'followme': (
        'used_followme',
        'fail_in_singles',
        'zero_singleturn_created',
        'pp_deducted',
    ),
    # X1: Delayed attacks
    'futuresight': (
        'start_futuresight',
        'end_futuresight',
        'lands_after_2_turns',
        'reuse_fail',
        'cross_reuse_with_doomdesire_fail',
        'damage_landed',
        'hits_dark_type',
        'hits_wonder_guard',
        'no_color_change',
        'bypasses_protect',
        'bypasses_endure',
        'hits_substitute',
        'hits_switched_in_target',
        'no_hit_on_fainted_target',
        'lightscreen_halves_damage',
        'use_time_modifiers_applied',
        'pressure_2pp',
    ),
    'doomdesire': (
        'start_doomdesire',
        'end_doomdesire',
        'lands_after_2_turns',
        'reuse_fail',
        'cross_reuse_with_futuresight_fail',
        'damage_landed',
        'hits_wonder_guard',
        'no_color_change',
        'bypasses_protect',
        'bypasses_endure',
        'hits_substitute',
        'hits_switched_in_target',
        'no_hit_on_fainted_target',
        'reflect_halves_damage',
        'burn_halves_damage',
        'use_time_modifiers_applied',
        'pressure_2pp',
    ),
}


class CoverageTracker:
    """Tracks protocol + snapshot counters across scenarios for one move."""

    def __init__(self, move_id: str):
        self.move_id = move_id
        self.counts = Counter()
        self.observations = {}

    @staticmethod
    def new_lane_state():
        return dict(
            side_start_turn={0: {}, 1: {}},
            side_active={0: set(), 1: set()},
            side_expired={0: set(), 1: set()},
            switched={0: False, 1: False},
            fainted={0: False, 1: False},
            damage_samples={},
            future_start_turn={},
            future_damage={},
            ghost_immune_seen=False,
            volatile_seen=False,
            sub_before_move=False,
            magiccoat_seen_turn=None,
            snatch_seen_turn=None,
            midturn_volatiles=[],
            bounced_or_snatched=False,
            helpinghand_violated=False,
            followme_violated=False,
            yawn_before_sg=False,
        )

    def step(self, case_label: str, step_idx: int, lines: list[str], pre: dict, post: dict, st: dict):
        """Process one step's fresh lines + pre/post snapshots and update counters."""
        mid = self.move_id
        blocks = _parse_blocks(lines)
        c = self.counts

        # Track switches and faints in this step
        for line in lines:
            p = line.split('|')
            k = p[1] if len(p) > 1 else ''
            if k == 'switch' and len(p) >= 3:
                s = _side(p[2])
                if s is not None:
                    st['switched'][s] = True
            elif k == 'faint' and len(p) >= 3:
                s = _side(p[2])
                if s is not None:
                    st['fainted'][s] = True

        # Dispatch per move
        fn = getattr(self, f'_step_{mid}', None)
        if fn is not None:
            fn(case_label, step_idx, lines, blocks, pre, post, st, c)

    # ------------------------------------------------------------------ G2
    def _step_safeguard(self, label, step, lines, blocks, pre, post, st, c):
        # Track sidestart / sideend
        for line in lines:
            p = line.split('|')
            if len(p) >= 4 and p[1] == '-sidestart' and 'safeguard' in _id(p[3]):
                s = _side(p[2])
                st['side_start_turn'][s]['safeguard'] = pre['turn']
                st['side_active'][s].add('safeguard')
                c['sidestart_safeguard'] += 1
                if s == 1 and 'snatch' in label:
                    c['snatched_by_foe'] += 1
            elif len(p) >= 4 and p[1] == '-sideend' and 'safeguard' in _id(p[3]):
                s = _side(p[2])
                st['side_active'][s].discard('safeguard')
                st['side_expired'][s].add('safeguard')
                c['sideend_safeguard'] += 1
                start_t = st['side_start_turn'][s].get('safeguard')
                # Started on turn T (e.g. turn 1), expires at residual of turn T+4 (post['turn'] == T+5 or pre['turn'] == T+4)
                if start_t is not None and (pre['turn'] - start_t == 4):
                    c['expiry_turn_5'] += 1

        # Track yawn landing before safeguard
        if any(l.startswith('|-start|p1a:') and 'Yawn' in l for l in lines) and 'safeguard' not in st['side_active'][0]:
            st['yawn_before_sg'] = True
        # Delayed sleep from yawn while safeguard is active
        if st['yawn_before_sg'] and 'safeguard' in st['side_active'][0]:
            if any(l.startswith('|-status|p1a:') and '|slp' in l for l in lines):
                c['allow_yawn_delayed_sleep'] += 1

        for b in blocks:
            if b['kind'] != 'move':
                continue
            m, u, bl = b['move'], b['user'], b['lines']
            if m == 'safeguard' and u == 0:
                if any(l.startswith('|-fail|') for l in bl):
                    c['reuse_fail'] += 1
            if m == 'rest' and u == 0 and 'safeguard' in st['side_active'][0]:
                if any(l.startswith('|-status|p1a:') and '|slp' in l for l in bl):
                    c['allow_self_rest'] += 1
            if u == 1 and 'safeguard' in st['side_active'][0]:
                has_act = any('|-activate|p1a:' in l and 'move: Safeguard' in l for l in bl)
                has_status = any(l.startswith('|-status|p1a:') for l in bl)
                has_conf = any(l.startswith('|-start|p1a:') and 'confusion' in l for l in bl)
                if m in ('toxic', 'thunderwave', 'willowisp', 'spore') and has_act and not has_status:
                    c['block_primary_status'] += 1
                    if st['switched'][0]:
                        c['persist_on_switch'] += 1
                    if st['fainted'][0]:
                        c['persist_on_faint'] += 1
                if m in ('bodyslam', 'thunderbolt', 'icebeam') and not has_status and any(l.startswith('|-damage|p1a:') for l in bl):
                    c['block_secondary_status'] += 1
                if m == 'confuseray' and has_act and not has_conf:
                    c['block_confusion_volatile'] += 1
                if m == 'swagger' and has_act and not has_conf and any(l.startswith('|-boost|p1a:') and '|atk|2' in l for l in bl):
                    c['swagger_boost_kept_confusion_blocked'] += 1
                if m == 'yawn' and has_act and not any('|-start|p1a:' in l and 'Yawn' in l for l in bl):
                    c['block_yawn_volatile'] += 1
                if m == 'brickbreak' and not any(l.startswith('|-sideend|p1:') and 'Safeguard' in l for l in bl):
                    if any(l.startswith('|-damage|p1a:') or ('|-activate|p1a:' in l and 'Substitute' in l) or ('|-end|p1a:' in l and 'Substitute' in l) for l in bl):
                        c['not_removed_by_brickbreak'] += 1
            if u == 1 and 'safeguard' in st['side_expired'][0] and 'safeguard' not in st['side_active'][0]:
                if m in ('toxic', 'thunderwave', 'willowisp', 'spore') and any(l.startswith('|-status|p1a:') for l in bl):
                    c['status_lands_after_expiry'] += 1
            if u == 0 and 'safeguard' in st['side_active'][0]:
                # Synchronize bounce back blocked by Safeguard
                if m in ('thunderwave', 'toxic', 'willowisp') and any('|-activate|p1a:' in l and 'move: Safeguard' in l for l in bl):
                    c['block_synchronize'] += 1
                # Contact ability (Static / Effect Spore) blocked by Safeguard
                if m == 'tackle' and 'contact' in label and any(l.startswith('|-damage|p2a:') for l in bl):
                    if not any(l.startswith('|-status|p1a:') for l in bl):
                        c['block_contact_status'] += 1

    def _step_mist(self, label, step, lines, blocks, pre, post, st, c):
        for line in lines:
            p = line.split('|')
            if len(p) >= 4 and p[1] == '-sidestart' and _id(p[3]) == 'mist':
                s = _side(p[2])
                st['side_start_turn'][s]['mist'] = pre['turn']
                st['side_active'][s].add('mist')
                c['sidestart_mist'] += 1
                if s == 1 and 'snatch' in label:
                    c['snatched_by_foe'] += 1
            elif len(p) >= 4 and p[1] == '-sideend' and _id(p[3]) == 'mist':
                s = _side(p[2])
                st['side_active'][s].discard('mist')
                st['side_expired'][s].add('mist')
                c['sideend_mist'] += 1
                start_t = st['side_start_turn'][s].get('mist')
                if start_t is not None and (pre['turn'] - start_t == 4):
                    c['expiry_turn_5'] += 1

        # Intimidate blocked by Mist on switch-in (may appear outside a move block!)
        if 'mist' in st['side_active'][0]:
            if any('|-ability|p2a:' in l and 'Intimidate' in l for l in lines) and any(
                '|-activate|p1a:' in l and 'move: Mist' in l for l in lines
            ) and not any(l.startswith('|-unboost|p1a:') for l in lines):
                c['block_intimidate'] += 1

        for b in blocks:
            if b['kind'] != 'move':
                continue
            m, u, bl = b['move'], b['user'], b['lines']
            if m == 'mist' and u == 0:
                if any(l.startswith('|-fail|') for l in bl):
                    c['reuse_fail'] += 1
            if u == 0 and 'mist' in st['side_active'][0]:
                if m in ('overheat', 'superpower') and any(l.startswith('|-unboost|p1a:') for l in bl):
                    c['allow_self_drop'] += 1
            if u == 1 and 'mist' in st['side_active'][0]:
                has_act = any('|-activate|p1a:' in l and 'move: Mist' in l for l in bl)
                has_unboost = any(l.startswith('|-unboost|p1a:') for l in bl)
                if m in ('leer', 'charm', 'flash', 'tickle', 'growl', 'screech') and has_act and not has_unboost:
                    c['block_primary_drop'] += 1
                    if st['switched'][0]:
                        c['persist_on_switch'] += 1
                    if st['fainted'][0]:
                        c['persist_on_faint'] += 1
                if m in ('icywind', 'rocksmash', 'mudslap') and not has_unboost and any(l.startswith('|-damage|p1a:') for l in bl):
                    c['block_secondary_drop'] += 1
                if m == 'swagger' and any(l.startswith('|-boost|p1a:') and '|atk|2' in l for l in bl):
                    c['allow_foe_positive_boost'] += 1
                if m == 'haze' and any(l.startswith('|-clearallboost') for l in bl):
                    c['bypassed_by_haze'] += 1
                if m == 'brickbreak' and not any(l.startswith('|-sideend|p1:') and 'Mist' in l for l in bl):
                    if any(l.startswith('|-damage|p1a:') or ('|-activate|p1a:' in l and 'Substitute' in l) or ('|-end|p1a:' in l and 'Substitute' in l) for l in bl):
                        c['not_removed_by_brickbreak'] += 1
            if u == 1 and 'mist' in st['side_expired'][0] and 'mist' not in st['side_active'][0]:
                if m in ('leer', 'charm', 'growl') and any(l.startswith('|-unboost|p1a:') for l in bl):
                    c['drop_lands_after_expiry'] += 1

    # ------------------------------------------------------------------ G8
    def _step_focusenergy(self, label, step, lines, blocks, pre, post, st, c):
        pre0 = _active_mon(pre, 0)
        post0 = _active_mon(post, 0)
        post1 = _active_mon(post, 1)
        has_pre = pre0 is not None and 'focusenergy' in pre0['volatiles']['names']
        has_post = post0 is not None and 'focusenergy' in post0['volatiles']['names']
        if has_post:
            c['volatile_present'] += 1
            st['volatile_seen'] = True
        if post1 is not None and 'focusenergy' in post1['volatiles']['names'] and 'snatch' in label:
            c['snatched_by_foe'] += 1
        if st['volatile_seen'] and st['switched'][0] and not has_post and 'switch_clears' in label:
            c['cleared_on_switch'] += 1
        for b in blocks:
            if b['kind'] != 'move':
                continue
            m, u, bl = b['move'], b['user'], b['lines']
            if m == 'focusenergy':
                if any('|-start|' in l and 'Focus Energy' in l for l in bl):
                    c['start_focusenergy'] += 1
                    if u == 0:
                        st['volatile_seen'] = True
                if u == 0 and any(l.startswith('|-fail|') for l in bl):
                    c['reuse_fail'] += 1
            if u == 0 and m in ('tackle', 'surf', 'seismictoss', 'return', 'brickbreak') and has_pre:
                crit = any(l.startswith('|-crit|p2a:') for l in bl)
                dmg = any(l.startswith('|-damage|p2a:') for l in bl)
                if 'roll3' in label and crit:
                    c['crit_at_roll_3'] += 1
                if 'roll4' in label and dmg and not crit:
                    c['no_crit_at_roll_4'] += 1
                if 'armor' in label and dmg and not crit:
                    c['blocked_by_armor'] += 1
                if 'batonpass' in label and st['switched'][0] and crit:
                    c['copied_by_batonpass'] += 1
        if st['volatile_seen'] and st['fainted'][0] and not has_post and 'faint' in label:
            c['cleared_on_faint'] += 1

    def _step_minimize(self, label, step, lines, blocks, pre, post, st, c):
        pre0 = _active_mon(pre, 0)
        post0 = _active_mon(post, 0)
        post1 = _active_mon(post, 1)
        has_pre = pre0 is not None and 'minimize' in pre0['volatiles']['names']
        has_post = post0 is not None and 'minimize' in post0['volatiles']['names']
        if has_post:
            c['volatile_present'] += 1
            st['volatile_seen'] = True
        if post1 is not None and 'minimize' in post1['volatiles']['names'] and 'snatch' in label:
            c['snatched_by_foe'] += 1
        if st['volatile_seen'] and st['switched'][0] and not has_post:
            if 'batonpass' in label and post0 and post0['boosts'][6] > 0:
                c['not_copied_by_batonpass'] += 1
            elif 'switch_clears' in label:
                c['cleared_on_switch'] += 1

        for b in blocks:
            if b['kind'] != 'move':
                continue
            m, u, bl = b['move'], b['user'], b['lines']
            if m == 'minimize' and u == 0:
                if any(l.startswith('|-boost|p1a:') and '|evasion|1' in l for l in bl):
                    c['boost_evasion_1'] += 1
                    st['volatile_seen'] = True
                    if has_pre:
                        c['reuse_raises_again'] += 1
                elif pre0 and pre0['boosts'][6] == 6 and (
                    any(l.startswith('|-fail|') for l in bl)
                    or any(l.startswith('|-boost|p1a:') and '|evasion|0' in l for l in bl)
                    or not any(l.startswith('|-boost|') for l in bl)
                ):
                    c['fail_at_plus6'] += 1
            if u == 1 and m in ('stomp', 'astonish', 'extrasensory', 'needlearm', 'tackle'):
                if m == 'stomp' and (has_pre or has_post) and any(l.startswith('|-miss|') for l in bl):
                    c['stomp_can_miss_gen3'] += 1
                if pre0 and post0 and any(l.startswith('|-damage|p1a:') for l in bl) and not any(l.startswith('|-crit|') for l in bl):
                    dmg = pre0['hp'] - post0['hp']
                    if dmg > 0:
                        if not has_pre:
                            st['damage_samples'][f'base:{m}'] = dmg
                        else:
                            base = st['damage_samples'].get(f'base:{m}')
                            if base:
                                ratio = dmg / base
                                if m == 'tackle' and 0.85 <= ratio <= 1.15:
                                    c['non_minimize_unchanged'] += 1
                                elif m in ('stomp', 'astonish', 'extrasensory', 'needlearm') and ratio >= 1.75:
                                    c[f'double_damage_{m}'] += 1
        if st['volatile_seen'] and st['fainted'][0] and not has_post and 'faint' in label:
            c['cleared_on_faint'] += 1

    def _step_charge(self, label, step, lines, blocks, pre, post, st, c):
        pre0 = _active_mon(pre, 0)
        post0 = _active_mon(post, 0)
        pre1 = _active_mon(pre, 1)
        post1 = _active_mon(post, 1)
        has_pre = pre0 is not None and 'charge' in pre0['volatiles']['names']
        has_post = post0 is not None and 'charge' in post0['volatiles']['names']
        if has_post:
            c['volatile_present'] += 1
            st['volatile_seen'] = True
        if post1 is not None and 'charge' in post1['volatiles']['names'] and 'snatch' in label:
            c['snatched_by_foe'] += 1
        if has_pre and not has_post and st['switched'][0] and 'switch_clears' in label:
            c['cleared_on_switch'] += 1
        if has_pre and not has_post and any(l.startswith('|cant|p1a:') for l in lines):
            c['cleared_on_move_aborted'] += 1

        for b in blocks:
            if b['kind'] != 'move':
                continue
            m, u, bl = b['move'], b['user'], b['lines']
            if m == 'charge' and u == 0:
                if any('|-start|p1a:' in l and 'Charge' in l for l in bl):
                    c['start_charge'] += 1
                    if not any(l.startswith('|-boost|p1a:') and '|spd|' in l for l in bl):
                        c['no_spd_boost_gen3'] += 1
                    if has_pre and has_post:
                        c['reuse_stays_active'] += 1
            if u == 0 and m == 'thunderbolt':
                if has_pre and not has_post:
                    if any('|-activate|p2a:' in l and 'Protect' in l for l in bl):
                        c['cleared_on_protect'] += 1
                    elif any(l.startswith('|-immune|p2a:') for l in bl):
                        c['cleared_on_immune'] += 1
                    else:
                        c['consumed_after_electric'] += 1
                if pre1 and post1 and any(l.startswith('|-damage|p2a:') for l in bl):
                    dmg = pre1['hp'] - post1['hp']
                    if dmg > 0:
                        if not has_pre:
                            st['damage_samples']['base:tbolt'] = dmg
                        else:
                            base = st['damage_samples'].get('base:tbolt')
                            if base and dmg / base >= 1.75:
                                c['electric_2x_damage'] += 1
            if u == 0 and m == 'tackle' and has_pre and not has_post:
                c['cleared_by_non_electric'] += 1

    def _step_sport(self, sport_id, move_type_move, non_type_move, label, step, lines, blocks, pre, post, st, c):
        pre0, post0 = _active_mon(pre, 0), _active_mon(post, 0)
        pre1, post1 = _active_mon(pre, 1), _active_mon(post, 1)
        has_pre = pre0 is not None and sport_id in pre0['volatiles']['names']
        has_post = post0 is not None and sport_id in post0['volatiles']['names']
        if has_post:
            c['volatile_present'] += 1
            st['volatile_seen'] = True
        if st['volatile_seen'] and st['switched'][0]:
            if 'batonpass' in label and has_post:
                c['copied_by_batonpass'] += 1
            elif 'switch_ends' in label and not has_post:
                c['ended_on_switch'] += 1

        kind_word = 'electric' if sport_id == 'mudsport' else 'fire'
        for b in blocks:
            if b['kind'] != 'move':
                continue
            m, u, bl = b['move'], b['user'], b['lines']
            if m == sport_id and u == 0:
                if any('|-start|p1a:' in l and sport_id in _id(l) for l in bl):
                    c[f'start_{sport_id}'] += 1
                    st['volatile_seen'] = True
                    if pre1 and 'substitute' in pre1['volatiles']['names']:
                        c['works_vs_substitute'] += 1
                    if 'snatch' in label and not any('|-activate|p2a:' in l and 'Snatch' in l for l in lines):
                        c['not_snatched'] += 1
                if any(l.startswith('|-fail|') for l in bl):
                    c['reuse_fail'] += 1
            if u == 1 and m == move_type_move and pre0 and post0 and any(l.startswith('|-damage|p1a:') for l in bl):
                dmg = pre0['hp'] - post0['hp']
                if dmg > 0:
                    if not has_pre and not has_post:
                        st['damage_samples'][f'base:foe:{m}'] = dmg
                    elif has_pre:
                        base = st['damage_samples'].get(f'base:foe:{m}')
                        if base and dmg / base <= 0.60:
                            c[f'halves_foe_{kind_word}'] += 1
            if u == 0 and m == move_type_move and pre1 and post1 and any(l.startswith('|-damage|p2a:') for l in bl):
                dmg = pre1['hp'] - post1['hp']
                if dmg > 0:
                    if not has_pre:
                        st['damage_samples'][f'base:own:{m}'] = dmg
                    else:
                        base = st['damage_samples'].get(f'base:own:{m}')
                        if base and dmg / base <= 0.60:
                            c[f'halves_own_{kind_word}'] += 1
            if u == 1 and m == non_type_move and pre0 and post0 and any(l.startswith('|-damage|p1a:') for l in bl):
                dmg = pre0['hp'] - post0['hp']
                if dmg > 0:
                    if not has_pre:
                        st['damage_samples'][f'base:non:{m}'] = dmg
                    else:
                        base = st['damage_samples'].get(f'base:non:{m}')
                        if base and 0.85 <= dmg / base <= 1.15:
                            c[f'non_{kind_word}_unchanged'] += 1
        if st['volatile_seen'] and st['fainted'][0] and not has_post and 'faint' in label:
            c['ended_on_faint'] += 1

    def _step_mudsport(self, label, step, lines, blocks, pre, post, st, c):
        self._step_sport('mudsport', 'thunderbolt', 'surf', label, step, lines, blocks, pre, post, st, c)

    def _step_watersport(self, label, step, lines, blocks, pre, post, st, c):
        self._step_sport('watersport', 'flamethrower', 'surf', label, step, lines, blocks, pre, post, st, c)

    def _step_identify(self, move_id, start_counter, label, step, lines, blocks, pre, post, st, c):
        pre0, post0 = _active_mon(pre, 0), _active_mon(post, 0)
        pre1, post1 = _active_mon(pre, 1), _active_mon(post, 1)
        has_pre = pre1 is not None and 'foresight' in pre1['volatiles']['names']
        has_post = post1 is not None and 'foresight' in post1['volatiles']['names']
        if has_post:
            c['volatile_present'] += 1
            st['volatile_seen'] = True
        if st['volatile_seen'] and st['switched'][1] and not has_post:
            if 'batonpass' in label:
                c['not_copied_by_batonpass'] += 1
            elif 'switch' in label:
                c['cleared_on_switch'] += 1
        if st['volatile_seen'] and st['fainted'][1] and not has_post and 'faint' in label:
            c['cleared_on_faint'] += 1

        for b in blocks:
            if b['kind'] != 'move':
                continue
            m, u, bl = b['move'], b['user'], b['lines']
            if m == move_id and u == 0:
                if any('|-start|p2a:' in l and 'Foresight' in l for l in bl):
                    c[start_counter] += 1
                    if pre1 and 'substitute' in pre1['volatiles']['names']:
                        c['bypasses_substitute'] += 1
                    if pre1 and 'magiccoat' in label and not any('[from] Magic Coat' in l for l in lines):
                        c['not_bounced_by_magiccoat'] += 1
                if any(l.startswith('|-fail|') for l in bl):
                    if 'cross_reuse' in label:
                        c['cross_reuse_with_foresight_fail'] += 1
                    else:
                        c['reuse_fail'] += 1
                if any('|-activate|p2a:' in l and 'Protect' in l for l in bl):
                    c['blocked_by_protect'] += 1
                if any(l.startswith('|-miss|') for l in bl):
                    if pre0 and pre0['transform']['ability'] == 'hustle':
                        c['hustle_miss'] += 1
                    if pre1 and pre1['transform']['ability'] == 'sandveil':
                        c['sandveil_miss'] += 1
                p0, p1 = _pp_of(pre0, move_id), _pp_of(post0, move_id)
                if p0 is not None and p1 is not None and p0 - p1 == 2 and pre1 and pre1['transform']['ability'] == 'pressure':
                    c['pressure_2pp'] += 1
            if u == 0 and m in ('tackle', 'return', 'brickbreak', 'seismictoss'):
                if not has_pre and any(l.startswith('|-immune|p2a:') for l in bl):
                    c['ghost_immune_before'] += 1
                    st['ghost_immune_seen'] = True
                if has_pre and any(l.startswith('|-damage|p2a:') for l in bl):
                    if m == 'tackle' and 'ghost' in label:
                        c['ghost_hit_by_normal'] += 1
                    elif m in ('brickbreak', 'seismictoss') and 'ghost' in label:
                        c['ghost_hit_by_fighting'] += 1
                    elif m in ('tackle', 'return') and 'pos_evasion' in label and pre1 and pre1['boosts'][6] > 0:
                        c['positive_evasion_ignored'] += 1
            if u == 0 and m == 'irontail' and has_pre and 'neg_evasion' in label and pre1 and pre1['boosts'][6] < 0:
                if any(l.startswith('|-damage|p2a:') for l in bl):
                    c['negative_evasion_preserved'] += 1

    def _step_foresight(self, label, step, lines, blocks, pre, post, st, c):
        self._step_identify('foresight', 'start_foresight', label, step, lines, blocks, pre, post, st, c)

    def _step_odorsleuth(self, label, step, lines, blocks, pre, post, st, c):
        self._step_identify('odorsleuth', 'start_foresight_via_odorsleuth', label, step, lines, blocks, pre, post, st, c)

    def _step_aim(self, move_id, act_counter, semi_counter, label, step, lines, blocks, pre, post, st, c):
        pre0, post0 = _active_mon(pre, 0), _active_mon(post, 0)
        pre1, post1 = _active_mon(pre, 1), _active_mon(post, 1)
        has_pre = pre0 is not None and 'lockon' in pre0['volatiles']['names']
        has_post = post0 is not None and 'lockon' in post0['volatiles']['names']
        if has_post:
            c['volatile_present'] += 1
            st['volatile_seen'] = True
        if st['volatile_seen'] and st['switched'][0]:
            if 'batonpass' in label and has_post:
                c['batonpass_copy_observed'] += 1
            elif 'switch_clears' in label and not has_post:
                c['cleared_on_switch'] += 1

        move_label = 'Lock-On' if move_id == 'lockon' else 'Mind Reader'
        for b in blocks:
            if b['kind'] != 'move':
                continue
            m, u, bl = b['move'], b['user'], b['lines']
            if m == move_id and u == 0:
                if any('|-activate|p1a:' in l and f'move: {move_label}' in l for l in bl):
                    c[act_counter] += 1
                if any(l.startswith('|-fail|') for l in bl):
                    if pre1 and 'substitute' in pre1['volatiles']['names']:
                        c['blocked_by_substitute'] += 1
                    elif 'cross_reuse' in label:
                        c['cross_reuse_with_lockon_fail'] += 1
                    elif has_pre:
                        c['reuse_fail'] += 1
                if any('|-activate|p2a:' in l and 'Protect' in l for l in bl):
                    c['blocked_by_protect'] += 1
                if any(l.startswith('|-miss|') for l in bl):
                    if pre0 and pre0['transform']['ability'] == 'hustle':
                        c['hustle_miss'] += 1
                    if pre1 and pre1['transform']['ability'] == 'sandveil':
                        c['sandveil_miss'] += 1
                p0, p1 = _pp_of(pre0, move_id), _pp_of(post0, move_id)
                if p0 is not None and p1 is not None and p0 - p1 == 2 and pre1 and pre1['transform']['ability'] == 'pressure':
                    c['pressure_2pp'] += 1
            if u == 0 and m == 'zapcannon':
                if has_pre and any(l.startswith('|-damage|p2a:') for l in bl):
                    if 'fly' in label or 'dig' in label:
                        c[semi_counter] += 1
                    else:
                        c['guaranteed_hit_at_roll_99'] += 1
                if any(l.startswith('|-miss|') for l in bl):
                    if 'target_switch' in label and st['switched'][1]:
                        c['invalidated_by_target_switch'] += 1
                    elif not has_pre and st['volatile_seen']:
                        c['expired_miss_turn_after'] += 1
            if u == 0 and m == 'sheercold' and has_pre and any(l.startswith('|-ohko') for l in bl):
                c['ohko_guaranteed_hit'] += 1

    def _step_lockon(self, label, step, lines, blocks, pre, post, st, c):
        self._step_aim('lockon', 'activate_lockon', 'hit_through_fly', label, step, lines, blocks, pre, post, st, c)

    def _step_mindreader(self, label, step, lines, blocks, pre, post, st, c):
        self._step_aim('mindreader', 'activate_mindreader', 'hit_through_dig', label, step, lines, blocks, pre, post, st, c)

    # ------------------------------------------------------------------ G10
    def _step_magiccoat(self, label, step, lines, blocks, pre, post, st, c):
        post0 = _active_mon(post, 0)
        if post.get('residual_pending') and post0 and 'magiccoat' in post0['volatiles']['names']:
            c['midturn_request_flag_up'] += 1
            st['midturn_volatiles'].append((label, step, list(post0['volatiles']['names'])))
        for b in blocks:
            if b['kind'] != 'move':
                continue
            m, u, bl = b['move'], b['user'], b['lines']
            if m == 'magiccoat' and u == 0:
                if any('|-singleturn|p1a:' in l and 'Magic Coat' in l for l in bl):
                    c['singleturn_magiccoat'] += 1
                    st['magiccoat_seen_turn'] = pre['turn']
            if u == 0 and 'Magic Coat' in b['from_tag']:
                if m in ('toxic', 'thunderwave', 'spore', 'willowisp') and any(l.startswith('|-status|p2a:') for l in bl):
                    c['bounce_status'] += 1
                if m == 'confuseray' and any(l.startswith('|-start|p2a:') and 'confusion' in l for l in bl):
                    c['bounce_confusion'] += 1
                if m in ('leer', 'charm', 'growl') and any(l.startswith('|-unboost|p2a:') for l in bl):
                    c['bounce_stat_drop'] += 1
                if m == 'leechseed' and any(l.startswith('|-start|p2a:') and 'Leech Seed' in l for l in bl):
                    c['bounce_leechseed'] += 1
                if any(l.startswith('|-immune|p2a:') for l in bl):
                    c['bounce_respects_immunity'] += 1
                if any(l.startswith('|-fail|') for l in bl) and _active_mon(pre, 1) and 'substitute' in _active_mon(pre, 1)['volatiles']['names']:
                    c['bounce_respects_substitute'] += 1
                if any(l.startswith('|-miss|') for l in bl):
                    c['bounce_can_miss'] += 1
            if u == 1 and not b['from_tag']:
                if m == 'spikes' and any(l.startswith('|-sidestart|p1:') and 'Spikes' in l for l in bl):
                    c['non_reflectable_spikes_passes'] += 1
                if m == 'taunt' and any(l.startswith('|-start|p1a:') and 'Taunt' in l for l in bl):
                    c['non_reflectable_taunt_passes'] += 1
                if m == 'tackle' and any(l.startswith('|-damage|p1a:') for l in bl):
                    c['non_reflectable_damage_passes'] += 1
                if m == 'toxic' and st['magiccoat_seen_turn'] is not None and pre['turn'] > st['magiccoat_seen_turn']:
                    if any(l.startswith('|-status|p1a:') for l in bl):
                        c['expires_after_one_turn'] += 1

    def _step_snatch(self, label, step, lines, blocks, pre, post, st, c):
        pre0, post0 = _active_mon(pre, 0), _active_mon(post, 0)
        pre1 = _active_mon(pre, 1)
        if post.get('residual_pending') and post0 and 'snatch' in post0['volatiles']['names']:
            c['midturn_request_flag_up'] += 1
            st['midturn_volatiles'].append((label, step, list(post0['volatiles']['names'])))
        steal_activated = any('|-activate|p1a:' in l and 'move: Snatch' in l for l in lines)
        if steal_activated:
            p0, p1 = _pp_of(pre0, 'snatch'), _pp_of(post0, 'snatch')
            if p0 is not None and p1 is not None:
                if pre1 and pre1['transform']['ability'] == 'pressure' and p0 - p1 == 2:
                    c['pressure_deducts_2pp'] += 1
                elif pre1 and pre1['transform']['ability'] != 'pressure' and p0 - p1 == 1:
                    c['non_pressure_deducts_1pp'] += 1
            if pre1 and 'substitute' in pre1['volatiles']['names']:
                c['steal_through_substitute'] += 1
        for b in blocks:
            if b['kind'] != 'move':
                continue
            m, u, bl = b['move'], b['user'], b['lines']
            if m == 'snatch' and u == 0:
                if any('|-singleturn|p1a:' in l and 'Snatch' in l for l in bl):
                    c['singleturn_snatch'] += 1
                    st['snatch_seen_turn'] = pre['turn']
            if u == 0 and 'Snatch' in b['from_tag']:
                if m == 'calmmind' and any(l.startswith('|-boost|p1a:') for l in bl):
                    c['steal_boost'] += 1
                if m in ('softboiled', 'recover') and any(l.startswith('|-heal|p1a:') for l in bl):
                    c['steal_heal'] += 1
                if m == 'substitute' and any(l.startswith('|-start|p1a:') and 'Substitute' in l for l in bl):
                    c['steal_substitute'] += 1
                if m in ('reflect', 'lightscreen', 'safeguard', 'mist') and any(l.startswith('|-sidestart|p1:') for l in bl):
                    c['steal_side_condition'] += 1
            if u == 1 and not b['from_tag']:
                if m == 'tackle' and any(l.startswith('|-damage|p1a:') for l in bl):
                    c['non_snatchable_damage_passes'] += 1
                if m == 'wish' and not steal_activated and any(l.startswith('|move|p2a:') and 'Wish' in l for l in bl):
                    if not any('|-fail|' in l for l in bl):
                        c['non_snatchable_wish_passes'] += 1
                if m == 'protect' and any('|-singleturn|p2a:' in l and 'Protect' in l for l in bl):
                    c['non_snatchable_protect_passes'] += 1
                if m == 'calmmind' and st['snatch_seen_turn'] is not None and pre['turn'] > st['snatch_seen_turn']:
                    if any(l.startswith('|-boost|p2a:') for l in bl):
                        c['expires_after_one_turn'] += 1

    # ------------------------------------------------------------------ G11
    def _step_helpinghand(self, label, step, lines, blocks, pre, post, st, c):
        pre0, post0 = _active_mon(pre, 0), _active_mon(post, 0)
        pre1 = _active_mon(pre, 1)
        for s in range(2):
            for mon in post['sides'][s]['mons']:
                if 'helpinghand' in mon['volatiles']['names']:
                    st['helpinghand_violated'] = True
        if any('|-singleturn|' in l and 'Helping Hand' in l for l in lines):
            st['helpinghand_violated'] = True
        for b in blocks:
            if b['kind'] != 'move':
                continue
            if b['move'] == 'helpinghand' and b['user'] == 0:
                c['used_helpinghand'] += 1
                if any(l.startswith('|-notarget|') for l in b['lines']):
                    c['notarget_in_singles'] += 1
                if not st['helpinghand_violated']:
                    c['zero_volatile_created'] += 1
                p0, p1 = _pp_of(pre0, 'helpinghand'), _pp_of(post0, 'helpinghand')
                if p0 is not None and p1 is not None and p0 - p1 >= 1:
                    c['pp_deducted'] += 1
                    if pre1 and pre1['transform']['ability'] == 'pressure' and p0 - p1 == 1:
                        c['pressure_still_1pp'] += 1

    def _step_followme(self, label, step, lines, blocks, pre, post, st, c):
        pre0, post0 = _active_mon(pre, 0), _active_mon(post, 0)
        for s in range(2):
            for mon in post['sides'][s]['mons']:
                if 'followme' in mon['volatiles']['names']:
                    st['followme_violated'] = True
        if any('|-singleturn|' in l and 'Follow Me' in l for l in lines):
            st['followme_violated'] = True
        for b in blocks:
            if b['kind'] != 'move':
                continue
            if b['move'] == 'followme' and b['user'] == 0:
                c['used_followme'] += 1
                # Gen 3 tryMoveHit returns false silently when onTry returns false (no -fail and no -singleturn)
                if not any('|-singleturn|' in l for l in b['lines']) and not st['followme_violated']:
                    c['fail_in_singles'] += 1
                    c['zero_singleturn_created'] += 1
                p0, p1 = _pp_of(pre0, 'followme'), _pp_of(post0, 'followme')
                if p0 is not None and p1 is not None and p0 - p1 >= 1:
                    c['pp_deducted'] += 1

    # ------------------------------------------------------------------ X1
    def _step_future(self, move_id, move_title, other_id, label, step, lines, blocks, pre, post, st, c):
        pre0, post0 = _active_mon(pre, 0), _active_mon(post, 0)
        pre1, post1 = _active_mon(pre, 1), _active_mon(post, 1)

        # Use-time block (in Gen 3 tryMoveHit, onTry returning false fails silently with no -start and no -fail)
        for b in blocks:
            if b['kind'] != 'move':
                continue
            m, u, bl = b['move'], b['user'], b['lines']
            if m == move_id and u == 0:
                started = any(l.startswith('|-start|p1a:') and move_title in l for l in bl)
                if started:
                    c[f'start_{move_id}'] += 1
                    st['future_start_turn'][1] = pre['turn']
                    p0, p1 = _pp_of(pre0, move_id), _pp_of(post0, move_id)
                    if p0 is not None and p1 is not None and p0 - p1 == 2 and pre1 and pre1['transform']['ability'] == 'pressure':
                        c['pressure_2pp'] += 1
                elif st['future_start_turn'].get(1) is not None or any(l.startswith('|-fail|') for l in bl):
                    c['reuse_fail'] += 1
            elif m == other_id and u == 0 and 'cross_reuse' in label:
                other_title = 'Doom Desire' if other_id == 'doomdesire' else 'Future Sight'
                if st['future_start_turn'].get(1) is not None and not any(l.startswith('|-start|p1a:') and other_title in l for l in bl):
                    c[f'cross_reuse_with_{other_id}_fail'] += 1

        # Landing-time check (runs during residual)
        if any(f'|-hint|{move_title} did not hit because the target is fainted' in l for l in lines):
            c['no_hit_on_fainted_target'] += 1

        end_idx = next((i for i, l in enumerate(lines) if l.startswith('|-end|p2a:') and f'move: {move_title}' in l), None)
        if end_idx is not None:
            c[f'end_{move_id}'] += 1
            start_t = st['future_start_turn'].get(1)
            if start_t is not None and pre['turn'] - start_t == 2:
                c['lands_after_2_turns'] += 1
            tail = lines[end_idx:]
            dmg_hit = any(l.startswith('|-damage|p2a:') for l in tail)
            sub_hit = any(('|-activate|p2a:' in l and 'Substitute' in l and '[damage]' in l) or ('|-end|p2a:' in l and 'Substitute' in l) for l in tail)
            if dmg_hit:
                c['damage_landed'] += 1
                if pre1 and post1:
                    dmg = pre1['hp'] - post1['hp']
                    if dmg > 0:
                        self.observations.setdefault(label, []).append(dmg)
                        # Record baseline vs modified damage for cross-case checks
                        st['future_damage'][label] = dmg
                if 'dark' in label and move_id == 'futuresight':
                    c['hits_dark_type'] += 1
                if 'wonderguard' in label:
                    c['hits_wonder_guard'] += 1
                if 'colorchange' in label and not any('typechange' in l for l in tail):
                    c['no_color_change'] += 1
                if 'protect' in label:
                    c['bypasses_protect'] += 1
                if 'endure' in label and any(l.startswith('|faint|p2a:') for l in tail):
                    c['bypasses_endure'] += 1
                if 'target_switch' in label and st['switched'][1]:
                    c['hits_switched_in_target'] += 1
            if sub_hit:
                c['hits_substitute'] += 1

    def _step_futuresight(self, label, step, lines, blocks, pre, post, st, c):
        self._step_future('futuresight', 'Future Sight', 'doomdesire', label, step, lines, blocks, pre, post, st, c)

    def _step_doomdesire(self, label, step, lines, blocks, pre, post, st, c):
        self._step_future('doomdesire', 'Doom Desire', 'futuresight', label, step, lines, blocks, pre, post, st, c)

    def finalize_cross_case(self):
        """Evaluate cross-case numeric damage comparisons (matched same-species controls for X1)."""
        obs = self.observations
        c = self.counts
        if self.move_id == 'futuresight':
            base = obs.get('fs_baseline')
            ls = obs.get('fs_lightscreen')
            if base and ls and ls[0] / base[0] <= 0.60:
                c['lightscreen_halves_damage'] += 1
            mod_hit = 0
            pairs_up = (
                ('fs_baseline', 'fs_calmmind'),
                ('fs_souldew_atk_base', 'fs_souldew_atk'),
                ('fs_lightball_base', 'fs_lightball'),
            )
            for bkey, mkey in pairs_up:
                if obs.get(bkey) and obs.get(mkey) and obs[mkey][0] > obs[bkey][0] * 1.15:
                    mod_hit += 1
            if obs.get('fs_souldew_def_base') and obs.get('fs_souldew_def'):
                if obs['fs_souldew_def'][0] < obs['fs_souldew_def_base'][0] * 0.85:
                    mod_hit += 1
            if mod_hit >= 2:
                c['use_time_modifiers_applied'] += mod_hit
        elif self.move_id == 'doomdesire':
            base = obs.get('dd_baseline')
            ref = obs.get('dd_reflect')
            brn = obs.get('dd_burn')
            if base and ref and ref[0] / base[0] <= 0.60:
                c['reflect_halves_damage'] += 1
            if base and brn and brn[0] / base[0] <= 0.60:
                c['burn_halves_damage'] += 1
            mod_hit = 0
            pairs_up = (
                ('dd_baseline', 'dd_choiceband'),
                ('dd_baseline', 'dd_swordsdance'),
                ('dd_thickclub_base', 'dd_thickclub'),
            )
            for bkey, mkey in pairs_up:
                if obs.get(bkey) and obs.get(mkey) and obs[mkey][0] > obs[bkey][0] * 1.15:
                    mod_hit += 1
            if obs.get('dd_marvelscale_base') and obs.get('dd_marvelscale'):
                if obs['dd_marvelscale'][0] < obs['dd_marvelscale_base'][0] * 0.85:
                    mod_hit += 1
            if mod_hit >= 2:
                c['use_time_modifiers_applied'] += mod_hit


def evaluate_coverage(move_id: str, counts: Counter) -> dict:
    """Return met/unmet summary for one move against ``REQUIRED_COUNTERS``."""
    req = REQUIRED_COUNTERS[move_id]
    met = {k: int(counts.get(k, 0)) for k in req if counts.get(k, 0) >= 1}
    unmet = [k for k in req if counts.get(k, 0) < 1]
    return dict(
        move=move_id,
        required=len(req),
        met_count=len(met),
        unmet_count=len(unmet),
        met=met,
        unmet=unmet,
        all_counts=dict(counts),
    )
