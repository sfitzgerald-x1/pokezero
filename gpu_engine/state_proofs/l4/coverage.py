"""Protocol-line and request-mask coverage counters for L4 state moves (G4, G5, G6, G7).

Every counter is credited strictly from the simulator's own protocol lines, pre/post snapshots,
and legal-action request masks — never from configured tapes or scenario labels.
Pure Python: no JAX, no Node.
"""
from __future__ import annotations

from collections import Counter

from gpu_engine import move_proof_contract as mc
from gpu_engine.state_proofs.l4.contracts import MOVE_GROUP, MOVES


def _id(text: str) -> str:
    return ''.join(c for c in text.lower() if c.isalnum())


def _side(ident: str) -> int | None:
    s = ident.strip()
    if s.startswith('p1'):
        return 0
    if s.startswith('p2'):
        return 1
    return None


def _is_hard_locked(mask: list[bool], slot: int | None) -> bool:
    """True iff the request mask locks side 0 to exactly `slot` and disables all switches."""
    if slot is None or not (0 <= slot < 4):
        return False
    return bool(mask[slot]) and sum(bool(x) for x in mask[:4]) == 1 and not any(mask[4:])


def _is_unlocked(mask: list[bool]) -> bool:
    """True iff side 0 has a free choice (>1 legal move or at least one legal switch)."""
    return any(mask) and (sum(bool(x) for x in mask[:4]) > 1 or any(mask[4:]))


def _move_slot(snap_side: dict, move_id: str) -> int | None:
    act = snap_side.get('active')
    if act is None:
        return None
    moves = snap_side['mons'][act]['moves']
    return moves.index(move_id) if move_id in moves else None


def _split_blocks(lines: list[str]) -> list[dict]:
    """Partition a step's fresh protocol lines into move blocks and residual lines."""
    blocks = []
    cur = None
    for line in lines:
        parts = line.split('|')
        kind = parts[1] if len(parts) > 1 else ''
        if kind in ('turn', 'upkeep') or line == '|':
            cur = None
            continue
        if kind == 'move' and len(parts) >= 4:
            move_id = _id(parts[3])
            from_tag = next((p[7:] for p in parts[5:] if p.startswith('[from] ')), '')
            cur = dict(
                user=_side(parts[2]),
                user_ident=parts[2],
                move=move_id,
                move_name=parts[3],
                target=_side(parts[4]) if len(parts) > 4 and parts[4] else None,
                from_tag=from_tag,
                lines=[],
            )
            blocks.append(cur)
        elif cur is not None:
            cur['lines'].append(line)
    return blocks


def _parse_hp(token: str) -> tuple[int, int] | None:
    tok = token.split()[0]
    if tok == '0':
        return (0, 0)
    if '/' in tok:
        a, b = tok.split('/', 1)
        try:
            return (int(a), int(b))
        except ValueError:
            return None
    return None


# Required state rules per move (all must have count >= 1 on the target simulator to be MET).
REQUIRED_RULES: dict[str, tuple[str, ...]] = {
    'thrash': (
        'lock_started', 'lock_continuation_no_pp', 'lock_duration_2', 'lock_duration_3',
        'fatigue_confusion', 'request_mask_locked', 'request_mask_unlocked_after_end',
        'protect_keeps_lock', 'miss_breaks_lock_no_confusion', 'substitute_keeps_lock',
        'sleep_clears_lock_no_confusion', 'sleeptalk_no_lock', 'encore_encountered',
        'foe_faint_continues_lock', 'user_faint_clears_lock', 'immune_no_lock', 'owntempo_blocks_fatigue',
    ),
    'outrage': (
        'lock_started', 'lock_continuation_no_pp', 'lock_duration_2', 'lock_duration_3',
        'fatigue_confusion', 'request_mask_locked', 'request_mask_unlocked_after_end',
        'protect_keeps_lock', 'miss_breaks_lock_no_confusion', 'substitute_keeps_lock',
        'sleep_clears_lock_no_confusion', 'sleeptalk_no_lock', 'encore_encountered',
        'foe_faint_continues_lock', 'user_faint_clears_lock', 'immune_no_lock', 'owntempo_blocks_fatigue',
    ),
    'petaldance': (
        'lock_started', 'lock_continuation_no_pp', 'lock_duration_2', 'lock_duration_3',
        'fatigue_confusion', 'request_mask_locked', 'request_mask_unlocked_after_end',
        'protect_keeps_lock', 'miss_breaks_lock_no_confusion', 'substitute_keeps_lock',
        'sleep_clears_lock_no_confusion', 'sleeptalk_no_lock', 'encore_encountered',
        'foe_faint_continues_lock', 'user_faint_clears_lock', 'immune_no_lock', 'owntempo_blocks_fatigue',
    ),
    'uproar': (
        'uproar_started', 'uproar_upkeep', 'uproar_ended',
        'uproar_duration_2', 'uproar_duration_3', 'uproar_duration_4', 'uproar_duration_5',
        'uproar_no_fatigue_confusion', 'request_mask_locked', 'request_mask_unlocked_after_end',
        'uproar_wakes_sleeping_foe', 'uproar_blocks_foe_sleep', 'uproar_blocks_self_sleep',
        'uproar_soundproof_immune', 'uproar_ghost_immune', 'uproar_protect_blocked',
        'uproar_substitute_hit_and_locks', 'uproar_miss_no_start', 'uproar_sleeptalk_excluded',
        'encore_encountered', 'foe_faint_continues_lock', 'user_faint_ends_sleep_block',
    ),
    'bide': (
        'bide_started', 'bide_storing_turn', 'bide_released_hit', 'bide_exact_double_damage',
        'bide_zero_damage_fails', 'bide_ignores_residual', 'bide_ignores_substitute_damage',
        'bide_release_blocked_by_protect', 'bide_release_ghost_immune', 'bide_release_missed',
        'bide_release_hits_substitute', 'bide_release_after_foe_switch',
        'bide_aborted_by_sleep_or_par', 'bide_sleeptalk_excluded', 'encore_encountered',
        'user_faint_clears_lock', 'request_mask_locked', 'request_mask_unlocked_after_end',
    ),
    'rage': (
        'rage_started', 'rage_boost_on_hit', 'rage_multi_hit_boost', 'rage_stage_cap_6',
        'rage_no_boost_on_status', 'rage_no_boost_behind_substitute', 'rage_starts_on_foe_substitute',
        'rage_cleared_on_other_move', 'rage_cleared_before_cant', 'rage_no_start_on_protect',
        'rage_no_start_on_miss', 'rage_no_start_on_immune', 'rage_cleared_on_switch',
        'rage_sleeptalk_usable', 'encore_encountered', 'rage_user_faint', 'request_mask_never_locked',
    ),
    'defensecurl': (
        'defensecurl_boost', 'defensecurl_repeat_boost', 'defensecurl_stage_cap_6',
        'defensecurl_doubles_rollout', 'defensecurl_doubles_iceball',
        'defensecurl_not_baton_passed', 'defensecurl_cleared_on_switch',
        'defensecurl_sleeptalk_usable', 'encore_encountered', 'defensecurl_user_faint',
        'request_mask_never_locked',
    ),
    'rollout': (
        'chain_hit_1', 'chain_hit_2', 'chain_hit_3', 'chain_hit_4', 'chain_hit_5',
        'chain_power_doubles', 'chain_with_defensecurl', 'chain_ends_after_hit_5',
        'chain_broken_by_miss', 'chain_broken_by_protect', 'chain_continues_on_substitute',
        'chain_broken_by_abort', 'chain_sleeptalk_no_lock', 'encore_encountered',
        'foe_faint_continues_lock', 'user_faint_clears_lock',
        'request_mask_locked', 'request_mask_unlocked_after_end',
    ),
    'iceball': (
        'chain_hit_1', 'chain_hit_2', 'chain_hit_3', 'chain_hit_4', 'chain_hit_5',
        'chain_power_doubles', 'chain_with_defensecurl', 'chain_ends_after_hit_5',
        'chain_broken_by_miss', 'chain_broken_by_protect', 'chain_broken_by_immune',
        'chain_continues_on_substitute', 'chain_broken_by_abort', 'chain_sleeptalk_no_lock',
        'encore_encountered', 'foe_faint_continues_lock', 'user_faint_clears_lock',
        'request_mask_locked', 'request_mask_unlocked_after_end',
    ),
    'furycutter': (
        'fc_hit_1', 'fc_hit_2', 'fc_hit_3', 'fc_hit_4', 'fc_hit_5', 'fc_hit_6_capped',
        'fc_power_doubles_to_cap', 'fc_reset_by_miss', 'fc_reset_by_protect',
        'fc_reset_by_other_move', 'fc_reset_by_switch', 'fc_reset_by_immune',
        'fc_substitute_observed', 'fc_sleeptalk_usable', 'encore_encountered',
        'fc_user_faint', 'request_mask_never_locked',
    ),
    'stockpile': (
        'stockpile_layer_1', 'stockpile_layer_2', 'stockpile_layer_3',
        'stockpile_no_boosts_gen3', 'stockpile_fails_at_3',
        'stockpile_cleared_on_switch', 'stockpile_not_baton_passed',
        'stockpile_sleeptalk_usable', 'encore_encountered', 'stockpile_user_faint',
        'request_mask_never_locked',
    ),
    'spitup': (
        'spitup_fails_at_0', 'spitup_hit_layer_1', 'spitup_hit_layer_2', 'spitup_hit_layer_3',
        'spitup_power_scales', 'spitup_clears_on_protect', 'spitup_clears_on_immune',
        'spitup_clears_on_miss', 'spitup_hits_substitute_and_clears',
        'spitup_switch_clears_before_use', 'spitup_sleeptalk_usable', 'encore_encountered',
        'request_mask_never_locked',
    ),
    'swallow': (
        'swallow_fails_at_0', 'swallow_heal_layer_1', 'swallow_heal_layer_2', 'swallow_heal_layer_3',
        'swallow_full_hp_fails_and_clears', 'swallow_switch_clears_before_use',
        'swallow_sleeptalk_usable', 'encore_encountered', 'swallow_user_faint',
        'request_mask_never_locked',
    ),
}

assert set(REQUIRED_RULES) == set(MOVES)


def required_rules(move_id: str) -> tuple[str, ...]:
    return REQUIRED_RULES[move_id]


class StateCoverage:
    """Protocol + request-mask coverage accumulator for one L4 move."""

    def __init__(self, move_id: str):
        self.move_id = move_id
        self.group = MOVE_GROUP[move_id]
        self.counts: Counter = Counter()
        self.observations: dict = dict(
            locked_durations=Counter(),
            uproar_durations=Counter(),
            chain_damages=[],
            chain_dc_damages=[],
            fc_damages=[],
            spitup_damages={},      # layer -> list of observed dmg
            swallow_heals={},       # layer -> list of observed heal delta
            dc_rollout_dmg={'without': [], 'with': [], 'batonpass': [], 'after_switch': []},
            dc_iceball_dmg={'without': [], 'with': []},
            bide_releases=[],       # (stored, dealt)
            unmapped_volatiles=Counter(),
        )

    @staticmethod
    def new_lane() -> dict:
        return dict(
            locked_turns=0,
            was_locked=False,
            uproar_active=False,
            uproar_turns=0,
            uproar_fainted_while_active=False,
            bide_active=False,
            bide_stored=0,
            bide_took_residual=False,
            bide_took_sub_only=False,
            bide_foe_switched=False,
            rage_active=False,
            rage_cleared_by_other=False,
            rage_cleared_by_cant=False,
            dc_active=False,
            dc_baton_passed=False,
            dc_switched_out=False,
            chain_hits=0,
            chain_dmg=[],
            chain_had_dc=False,
            fc_hits=0,
            fc_dmg=[],
            fc_broken_by=None,
            stockpile_layers=0,
            stockpile_switched_out=False,
            stockpile_baton_passed=False,
            last_was_encored=False,
            sleeptalk_steps=0,
        )

    def step(self, lines: list[str], pre: dict, post: dict, lane: dict) -> Counter:
        """Observe one completed step on side 0's move `self.move_id`."""
        added: Counter = Counter()
        mid = self.move_id
        pre_s0, post_s0 = pre['sides'][0], post['sides'][0]
        pre_s1, post_s1 = pre['sides'][1], post['sides'][1]
        pre_act0, post_act0 = pre_s0['active'], post_s0['active']
        pre_act1, post_act1 = pre_s1['active'], post_s1['active']
        pre_mask0, post_mask0 = pre_s0['mask'], post_s0['mask']
        slot0 = _move_slot(post_s0, mid)
        pre_slot0 = _move_slot(pre_s0, mid)

        # Record unmapped volatiles from snapshot
        for side in range(2):
            for m in post['sides'][side]['mons']:
                for n in m['volatiles']['names']:
                    if n not in mc.MAPPED_VOLATILES and n not in mc.TURN_LOCAL:
                        self.observations['unmapped_volatiles'][n] += 1

        # Detect switches, faints, Encore, Sleep Talk from raw lines
        blocks = _split_blocks(lines)
        s0_blocks = [b for b in blocks if b['user'] == 0]
        s1_blocks = [b for b in blocks if b['user'] == 1]
        s0_mid_blocks = [b for b in s0_blocks if b['move'] == mid]
        s0_fainted = any(l.startswith('|faint|p1') for l in lines)
        s1_fainted = any(l.startswith('|faint|p2') for l in lines)
        s0_switched = any(l.startswith('|switch|p1') for l in lines)
        s1_switched = any(l.startswith('|switch|p2') for l in lines)
        s0_encored = any(l.startswith('|-start|p1') and '|Encore' in l for l in lines)
        s0_cant_slp = any(l.startswith('|cant|p1') and '|slp' in l for l in lines)
        s0_cant_par = any(l.startswith('|cant|p1') and '|par' in l for l in lines)
        s0_used_sleeptalk = any(b['move'] == 'sleeptalk' for b in s0_blocks)
        if s0_encored:
            lane['last_was_encored'] = True
            added['encore_encountered'] += 1

        # Direct move damage dealt to side 1 active during a side-0 block
        def block_s1_damage(blk: dict) -> int:
            has_direct = any(l.startswith('|-damage|p2') and '[from]' not in l for l in blk['lines'])
            if not has_direct:
                return 0
            slot1 = post_act1 if post_act1 is not None else pre_act1
            if slot1 is None:
                return 0
            pre_hp = pre_s1['mons'][slot1]['hp']
            for l in blk['lines']:
                if l.startswith('|-damage|p2') and '[from]' not in l:
                    hp_pair = _parse_hp(l.split('|')[3])
                    if hp_pair is not None:
                        return max(0, pre_hp - hp_pair[0])
            if post_act1 is not None:
                return max(0, pre_hp - post_s1['mons'][post_act1]['hp'])
            return 0

        def _silent_try_fail(blk: dict) -> bool:
            """Gen 3 tryMoveHit returns false silently without |-fail| when onTry returns false."""
            if any(l.startswith('|-fail|p1') for l in blk['lines']):
                return True
            effect_prefixes = ('|-start|', '|-damage|', '|-heal|', '|-miss|', '|-immune|', '|-activate|', '|-end|')
            return not any(l.startswith(effect_prefixes) for l in blk['lines'])

        def block_flags(blk: dict) -> dict:
            ls = blk['lines']
            return dict(
                missed=any(l.startswith('|-miss|p1') for l in ls),
                protected=any(l.startswith('|-activate|p2') and 'Protect' in l for l in ls),
                immune=any(l.startswith('|-immune|p2') for l in ls),
                soundproof=any(l.startswith('|-immune|p2') and 'Soundproof' in l for l in ls),
                sub=any((l.startswith('|-activate|p2') and 'Substitute' in l)
                        or (l.startswith('|-end|p2') and 'Substitute' in l) for l in ls),
                failed=any(l.startswith('|-fail|p1') for l in ls),
                damage=block_s1_damage(blk),
            )

        # ---- Generic request-mask tracking for non-locking moves
        if mid in ('rage', 'defensecurl', 'furycutter', 'stockpile', 'spitup', 'swallow'):
            if any(post_mask0) and not _is_hard_locked(post_mask0, slot0) and not lane['last_was_encored']:
                if _is_unlocked(post_mask0):
                    added['request_mask_never_locked'] += 1

        # ---- Group G4: Thrash / Outrage / Petal Dance (lockedmove)
        if mid in ('thrash', 'outrage', 'petaldance'):
            now_locked = _is_hard_locked(post_mask0, slot0)
            fatigue = any(l.startswith('|-start|p1') and '|confusion|[fatigue]' in l for l in lines)
            ot_immune = any(l.startswith('|-immune|p1') and 'Own Tempo' in l for l in lines)
            if fatigue:
                added['fatigue_confusion'] += 1
            if ot_immune:
                added['owntempo_blocks_fatigue'] += 1

            for blk in s0_mid_blocks:
                fl = block_flags(blk)
                from_st = 'Sleep Talk' in blk['from_tag'] or s0_used_sleeptalk
                if from_st:
                    if not now_locked and not fatigue:
                        added['sleeptalk_no_lock'] += 1
                    continue
                if fl['immune'] and not now_locked and not fatigue:
                    added['immune_no_lock'] += 1
                if fl['protected'] and now_locked:
                    added['protect_keeps_lock'] += 1
                if fl['sub'] and now_locked:
                    added['substitute_keeps_lock'] += 1
                if fl['missed'] and lane['was_locked'] and not now_locked and not fatigue:
                    added['miss_breaks_lock_no_confusion'] += 1

                # PP check on continuation turn
                if lane['was_locked'] and pre_act0 is not None and post_act0 == pre_act0 and pre_slot0 is not None:
                    pre_pp = pre_s0['mons'][pre_act0]['pp'][pre_slot0]
                    post_pp = post_s0['mons'][post_act0]['pp'][pre_slot0]
                    if post_pp == pre_pp:
                        added['lock_continuation_no_pp'] += 1

                if not lane['was_locked'] and now_locked:
                    added['lock_started'] += 1
                    lane['locked_turns'] = 1
                elif lane['was_locked']:
                    lane['locked_turns'] += 1

            # Foe fainted mid-lock and user stayed locked (check across replacement step too)
            if s1_fainted and (lane['locked_turns'] >= 1 or bool(s0_mid_blocks)):
                lane['foe_fainted_mid_lock'] = True
            if lane.get('foe_fainted_mid_lock') and now_locked and not s1_fainted:
                added['foe_faint_continues_lock'] += 1
                lane['foe_fainted_mid_lock'] = False

            if s0_fainted and lane['was_locked']:
                added['user_faint_clears_lock'] += 1
                lane['was_locked'] = False
                lane['locked_turns'] = 0

            # Sleep put on user mid-lock -> lock cleared without confusion
            s0_slept = any(l.startswith('|-status|p1') and '|slp' in l for l in lines)
            if s0_slept and (lane['was_locked'] or lane['locked_turns'] >= 1 or bool(s0_mid_blocks)) and not now_locked and not fatigue:
                added['sleep_clears_lock_no_confusion'] += 1
                lane['locked_turns'] = 0

            if now_locked:
                added['request_mask_locked'] += 1
            elif lane['was_locked'] and not s0_fainted and any(post_mask0):
                if _is_unlocked(post_mask0) or not now_locked:
                    added['request_mask_unlocked_after_end'] += 1
                ot_silent = (
                    not fatigue and lane['locked_turns'] >= 2 and not s0_slept
                    and post_act0 is not None
                    and post_s0['mons'][post_act0]['transform']['ability'] == 'owntempo'
                    and post_s0['mons'][post_act0]['volatiles']['confusion'] is None
                )
                if ot_silent:
                    added['owntempo_blocks_fatigue'] += 1
                if fatigue or ot_immune or ot_silent:
                    dur = lane['locked_turns']
                    if dur in (2, 3):
                        added[f'lock_duration_{dur}'] += 1
                        self.observations['locked_durations'][dur] += 1
                lane['locked_turns'] = 0

            if any(post_mask0):
                lane['was_locked'] = now_locked

        # ---- Group G4: Uproar
        elif mid == 'uproar':
            now_locked = _is_hard_locked(post_mask0, slot0)
            started = any(l.startswith('|-start|p1') and '|Uproar' in l and '[upkeep]' not in l for l in lines)
            upkeep = any(l.startswith('|-start|p1') and '|Uproar|[upkeep]' in l for l in lines)
            ended = any(l.startswith('|-end|p1') and '|Uproar' in l for l in lines)
            if upkeep:
                added['uproar_upkeep'] += 1
            if started:
                added['uproar_started'] += 1
                lane['uproar_active'] = True
                lane['uproar_turns'] = 1
            elif upkeep and lane['uproar_active']:
                lane['uproar_turns'] += 1
            if ended and lane['uproar_active']:
                added['uproar_ended'] += 1
                dur = lane['uproar_turns'] + (0 if started else 1)
                if 2 <= dur <= 5:
                    added[f'uproar_duration_{dur}'] += 1
                    self.observations['uproar_durations'][dur] += 1
                if not any('confusion|[fatigue]' in l for l in lines):
                    added['uproar_no_fatigue_confusion'] += 1
                lane['uproar_active'] = False
                lane['uproar_turns'] = 0

            for blk in s0_mid_blocks:
                fl = block_flags(blk)
                if fl['soundproof']:
                    added['uproar_soundproof_immune'] += 1
                elif fl['immune']:
                    added['uproar_ghost_immune'] += 1
                if fl['protected']:
                    added['uproar_protect_blocked'] += 1
                if fl['sub'] and now_locked:
                    added['uproar_substitute_hit_and_locks'] += 1
                if fl['missed'] and not lane['was_locked'] and not now_locked:
                    added['uproar_miss_no_start'] += 1
                if any(l.startswith('|-curestatus|p2') and '|slp' in l for l in blk['lines']):
                    added['uproar_wakes_sleeping_foe'] += 1

            # Sleep blocks
            for l in lines:
                if l.startswith('|-fail|p2') and '|slp|[from] Uproar' in l:
                    added['uproar_blocks_foe_sleep'] += 1
                if l.startswith('|-fail|p1') and '|slp|[from] Uproar' in l:
                    added['uproar_blocks_self_sleep'] += 1

            # Sleep Talk excluded
            for blk in s0_blocks:
                if blk['move'] == 'sleeptalk' and any(l.startswith('|-fail|p1') for l in blk['lines']):
                    added['uproar_sleeptalk_excluded'] += 1

            if s1_fainted and lane['uproar_active']:
                lane['foe_fainted_mid_lock'] = True
            if lane.get('foe_fainted_mid_lock') and now_locked and not s1_fainted:
                added['foe_faint_continues_lock'] += 1
                lane['foe_fainted_mid_lock'] = False

            if s0_fainted and lane['uproar_active']:
                lane['uproar_active'] = False
                lane['uproar_fainted_while_active'] = True
            if lane.get('uproar_fainted_while_active') and any(l.startswith('|-status|p1') and '|slp' in l for l in lines):
                added['user_faint_ends_sleep_block'] += 1
                lane['uproar_fainted_while_active'] = False

            if now_locked:
                added['request_mask_locked'] += 1
            elif lane['was_locked'] and not s0_fainted and any(post_mask0):
                added['request_mask_unlocked_after_end'] += 1
            if any(post_mask0):
                lane['was_locked'] = now_locked

        # ---- Group G5: Bide
        elif mid == 'bide':
            now_locked = _is_hard_locked(post_mask0, slot0)
            bide_start = any(l.startswith('|-start|p1') and 'move: Bide' in l for l in lines)
            bide_act = any(l.startswith('|-activate|p1') and 'move: Bide' in l for l in lines)
            bide_end_loud = any(l.startswith('|-end|p1') and 'move: Bide' in l and '[silent]' not in l for l in lines)
            bide_end_silent = any(l.startswith('|-end|p1') and 'move: Bide' in l and '[silent]' in l for l in lines)

            if bide_start:
                added['bide_started'] += 1
                lane['bide_active'] = True
                lane['bide_stored'] = 0
                lane['bide_took_residual'] = False
                lane['bide_took_sub_only'] = False
                lane['bide_foe_switched'] = False

            if bide_act:
                added['bide_storing_turn'] += 1

            # Track Move damage taken by side 0 while Bide is active (from side 1's move blocks)
            if lane['bide_active']:
                if s1_switched:
                    lane['bide_foe_switched'] = True
                for blk in s1_blocks:
                    # Direct Move damage to p1 active (not Substitute, not [from])
                    for l in blk['lines']:
                        if l.startswith('|-activate|p1') and 'Substitute' in l:
                            lane['bide_took_sub_only'] = True
                        if l.startswith('|-damage|p1') and '[from]' not in l:
                            hp_pair = _parse_hp(l.split('|')[3])
                            if hp_pair is not None and pre_act0 is not None:
                                prev_hp = lane.get('bide_track_hp', pre_s0['mons'][pre_act0]['hp'])
                                delta = max(0, prev_hp - hp_pair[0])
                                lane['bide_stored'] += delta
                                lane['bide_track_hp'] = hp_pair[0]
                if any(l.startswith('|-damage|p1') and '[from]' in l for l in lines):
                    lane['bide_took_residual'] = True
                if post_act0 is not None:
                    lane['bide_track_hp'] = post_s0['mons'][post_act0]['hp']

            # Bide release turn (loud -end p1a move: Bide)
            if bide_end_loud:
                # Inspect lines after |-end|p1...|move: Bide up to turn boundary
                idx = next(i for i, l in enumerate(lines) if l.startswith('|-end|p1') and 'move: Bide' in l and '[silent]' not in l)
                rel = lines[idx + 1:]
                # Stop at next |move| or |upkeep| or |turn|
                rel_own = []
                for l in rel:
                    p = l.split('|')
                    if len(p) > 1 and p[1] in ('move', 'turn', 'upkeep'):
                        break
                    rel_own.append(l)
                if any(l.startswith('|-fail|p1') for l in rel_own):
                    added['bide_zero_damage_fails'] += 1
                    if lane['bide_took_residual'] and lane['bide_stored'] == 0:
                        added['bide_ignores_residual'] += 1
                    if lane['bide_took_sub_only'] and lane['bide_stored'] == 0:
                        added['bide_ignores_substitute_damage'] += 1
                elif any(l.startswith('|-activate|p2') and 'Protect' in l for l in rel_own):
                    added['bide_release_blocked_by_protect'] += 1
                elif any(l.startswith('|-immune|p2') for l in rel_own):
                    added['bide_release_ghost_immune'] += 1
                elif any(l.startswith('|-miss|p1') for l in rel_own):
                    added['bide_release_missed'] += 1
                elif any((l.startswith('|-activate|p2') and 'Substitute' in l)
                         or (l.startswith('|-end|p2') and 'Substitute' in l) for l in rel_own):
                    added['bide_release_hits_substitute'] += 1
                elif any(l.startswith('|-damage|p2') and '[from]' not in l for l in rel_own):
                    added['bide_released_hit'] += 1
                    if lane['bide_foe_switched']:
                        added['bide_release_after_foe_switch'] += 1
                    if pre_act1 is not None and post_act1 == pre_act1:
                        pre_hp1 = pre_s1['mons'][pre_act1]['hp']
                        dmg_line = next(l for l in rel_own if l.startswith('|-damage|p2') and '[from]' not in l)
                        hp_pair = _parse_hp(dmg_line.split('|')[3])
                        if hp_pair is not None:
                            dealt = max(0, pre_hp1 - hp_pair[0])
                            expected = min(pre_hp1, 2 * lane['bide_stored'])
                            self.observations['bide_releases'].append((lane['bide_stored'], dealt))
                            if lane['bide_stored'] > 0 and dealt == expected:
                                added['bide_exact_double_damage'] += 1
                lane['bide_active'] = False
                lane['bide_stored'] = 0

            # Silent abort by sleep / paralysis / faint
            if (bide_end_silent or (lane['bide_active'] and not now_locked)) and (s0_cant_slp or s0_cant_par):
                added['bide_aborted_by_sleep_or_par'] += 1
                lane['bide_active'] = False

            if s0_fainted and lane['was_locked']:
                added['user_faint_clears_lock'] += 1
                lane['bide_active'] = False

            for blk in s0_blocks:
                if blk['move'] == 'sleeptalk' and any(l.startswith('|-fail|p1') for l in blk['lines']):
                    added['bide_sleeptalk_excluded'] += 1

            if now_locked:
                added['request_mask_locked'] += 1
            elif lane['was_locked'] and not s0_fainted and any(post_mask0):
                added['request_mask_unlocked_after_end'] += 1
            if any(post_mask0):
                lane['was_locked'] = now_locked

        # ---- Group G5: Rage
        elif mid == 'rage':
            if s0_switched and lane['rage_active']:
                added['rage_cleared_on_switch'] += 1
                lane['rage_active'] = False
            if s0_fainted and lane['rage_active']:
                added['rage_user_faint'] += 1
                lane['rage_active'] = False

            # Track clearing by other move or cant before s1 hits
            if lane['rage_active'] and any(b['move'] not in ('rage', 'sleeptalk') for b in s0_blocks):
                lane['rage_cleared_by_other'] = True
                lane['rage_active'] = False
            if lane['rage_active'] and (s0_cant_slp or s0_cant_par):
                lane['rage_cleared_by_cant'] = True
                lane['rage_active'] = False

            for blk in s0_mid_blocks:
                fl = block_flags(blk)
                rage_line = any(l.startswith('|-singlemove|p1') and '|Rage' in l for l in blk['lines'])
                from_st = 'Sleep Talk' in blk['from_tag'] or s0_used_sleeptalk
                if rage_line:
                    added['rage_started'] += 1
                    lane['rage_active'] = True
                    lane['rage_cleared_by_other'] = False
                    lane['rage_cleared_by_cant'] = False
                    if fl['sub']:
                        added['rage_starts_on_foe_substitute'] += 1
                    if from_st:
                        added['rage_sleeptalk_usable'] += 1
                else:
                    if fl['protected']:
                        added['rage_no_start_on_protect'] += 1
                    elif fl['missed']:
                        added['rage_no_start_on_miss'] += 1
                    elif fl['immune']:
                        added['rage_no_start_on_immune'] += 1

            # Check side 1's moves against side 0
            for blk in s1_blocks:
                boosts = [l for l in blk['lines'] if l.startswith('|-boost|p1') and '|atk|1' in l]
                hit_sub = any((l.startswith('|-activate|p1') and 'Substitute' in l)
                              or (l.startswith('|-end|p1') and 'Substitute' in l) for l in blk['lines'])
                hit_dmg = any(l.startswith('|-damage|p1') and '[from]' not in l for l in blk['lines'])
                if boosts:
                    added['rage_boost_on_hit'] += len(boosts)
                    if len(boosts) >= 2:
                        added['rage_multi_hit_boost'] += 1
                if lane['rage_active']:
                    if hit_dmg and not boosts and pre_act0 is not None and pre_s0['mons'][pre_act0]['boosts'][0] >= 6:
                        added['rage_stage_cap_6'] += 1
                    if hit_sub and not boosts:
                        added['rage_no_boost_behind_substitute'] += 1
                    if not hit_dmg and not hit_sub and not boosts and blk['move'] in ('smokescreen', 'splash', 'growl'):
                        added['rage_no_boost_on_status'] += 1
                if lane['rage_cleared_by_other'] and hit_dmg and not boosts:
                    added['rage_cleared_on_other_move'] += 1
                    lane['rage_cleared_by_other'] = False
                if lane['rage_cleared_by_cant'] and hit_dmg and not boosts:
                    added['rage_cleared_before_cant'] += 1
                    lane['rage_cleared_by_cant'] = False

        # ---- Group G6: Defense Curl
        elif mid == 'defensecurl':
            if s0_switched:
                if lane.get('used_batonpass'):
                    lane['dc_baton_passed'] = True
                    lane['used_batonpass'] = False
                elif lane['dc_active']:
                    lane['dc_switched_out'] = True
                lane['dc_active'] = False
            if s0_fainted and lane['dc_active']:
                added['defensecurl_user_faint'] += 1
                lane['dc_active'] = False

            for blk in s0_blocks:
                if blk['move'] == 'batonpass' and lane['dc_active']:
                    lane['used_batonpass'] = True
                elif blk['move'] == 'defensecurl':
                    boosted = any(l.startswith('|-boost|p1') and '|def|1' in l for l in blk['lines'])
                    from_st = 'Sleep Talk' in blk['from_tag'] or s0_used_sleeptalk
                    if boosted:
                        added['defensecurl_boost'] += 1
                        if lane['dc_active']:
                            added['defensecurl_repeat_boost'] += 1
                    elif pre_act0 is not None and pre_s0['mons'][pre_act0]['boosts'][1] >= 6:
                        added['defensecurl_stage_cap_6'] += 1
                    if from_st:
                        added['defensecurl_sleeptalk_usable'] += 1
                    lane['dc_active'] = True
                elif blk['move'] in ('rollout', 'iceball'):
                    dmg = block_s1_damage(blk)
                    if dmg > 0 and lane.get('dc_first_chain_hit') is None:
                        bucket = (
                            'batonpass' if lane['dc_baton_passed']
                            else 'after_switch' if lane['dc_switched_out']
                            else 'with' if lane['dc_active']
                            else 'without'
                        )
                        tbl = self.observations['dc_rollout_dmg' if blk['move'] == 'rollout' else 'dc_iceball_dmg']
                        if bucket in tbl:
                            tbl[bucket].append(dmg)
                        lane['dc_first_chain_hit'] = dmg

            # Cross-case doubling checks from observed damages
            ro = self.observations['dc_rollout_dmg']
            if ro['with'] and ro['without'] and min(ro['with']) > max(ro['without']):
                added['defensecurl_doubles_rollout'] += 1
            if ro['batonpass'] and ro['without'] and max(ro['batonpass']) <= max(ro['without']):
                added['defensecurl_not_baton_passed'] += 1
            if ro['after_switch'] and ro['without'] and max(ro['after_switch']) <= max(ro['without']):
                added['defensecurl_cleared_on_switch'] += 1
            ib = self.observations['dc_iceball_dmg']
            if ib['with'] and ib['without'] and min(ib['with']) > max(ib['without']):
                added['defensecurl_doubles_iceball'] += 1

        # ---- Group G6: Rollout & Ice Ball
        elif mid in ('rollout', 'iceball'):
            now_locked = _is_hard_locked(post_mask0, slot0)
            for blk in s0_blocks:
                if blk['move'] == 'defensecurl':
                    lane['chain_had_dc'] = True
            for blk in s0_mid_blocks:
                fl = block_flags(blk)
                from_st = 'Sleep Talk' in blk['from_tag'] or s0_used_sleeptalk
                if from_st:
                    if not now_locked:
                        added['chain_sleeptalk_no_lock'] += 1
                    continue
                if fl['missed']:
                    if not now_locked:
                        added['chain_broken_by_miss'] += 1
                    lane['chain_hits'] = 0
                    lane['chain_dmg'] = []
                elif fl['protected']:
                    if not now_locked:
                        added['chain_broken_by_protect'] += 1
                    lane['chain_hits'] = 0
                    lane['chain_dmg'] = []
                elif fl['immune']:
                    if not now_locked:
                        added['chain_broken_by_immune'] += 1
                    lane['chain_hits'] = 0
                    lane['chain_dmg'] = []
                elif fl['sub'] or fl['damage'] > 0:
                    lane['chain_hits'] += 1
                    h = lane['chain_hits']
                    if 1 <= h <= 5:
                        added[f'chain_hit_{h}'] += 1
                    if fl['sub'] and now_locked:
                        added['chain_continues_on_substitute'] += 1
                    if fl['damage'] > 0:
                        lane['chain_dmg'].append(fl['damage'])
                    if h == 5 and not now_locked:
                        added['chain_ends_after_hit_5'] += 1
                        if len(lane['chain_dmg']) == 5 and all(
                            lane['chain_dmg'][i] < lane['chain_dmg'][i + 1] for i in range(4)
                        ):
                            added['chain_power_doubles'] += 1
                            if lane['chain_had_dc']:
                                added['chain_with_defensecurl'] += 1
                                self.observations['chain_dc_damages'].append(list(lane['chain_dmg']))
                            else:
                                self.observations['chain_damages'].append(list(lane['chain_dmg']))
                        lane['chain_hits'] = 0
                        lane['chain_dmg'] = []

            if (s0_cant_slp or s0_cant_par) and lane['was_locked'] and not now_locked:
                added['chain_broken_by_abort'] += 1
                lane['chain_hits'] = 0
                lane['chain_dmg'] = []

            if s1_fainted and lane['chain_hits'] >= 1:
                lane['foe_fainted_mid_lock'] = True
            if lane.get('foe_fainted_mid_lock') and now_locked and not s1_fainted:
                added['foe_faint_continues_lock'] += 1
                lane['foe_fainted_mid_lock'] = False

            if s0_fainted and lane['was_locked']:
                added['user_faint_clears_lock'] += 1
                lane['chain_hits'] = 0

            if now_locked:
                added['request_mask_locked'] += 1
            elif lane['was_locked'] and not s0_fainted and any(post_mask0):
                added['request_mask_unlocked_after_end'] += 1
            if any(post_mask0):
                lane['was_locked'] = now_locked

        # ---- Group G6: Fury Cutter
        elif mid == 'furycutter':
            if s0_switched and lane['fc_hits'] >= 1:
                lane['fc_broken_by'] = 'switch'
                lane['fc_hits'] = 0
            if s0_fainted and lane['fc_hits'] >= 1:
                added['fc_user_faint'] += 1
                lane['fc_hits'] = 0
            if lane['fc_hits'] >= 1 and any(b['move'] not in ('furycutter', 'sleeptalk') for b in s0_blocks):
                lane['fc_broken_by'] = 'other_move'
                lane['fc_hits'] = 0

            for blk in s0_mid_blocks:
                fl = block_flags(blk)
                from_st = 'Sleep Talk' in blk['from_tag'] or s0_used_sleeptalk
                if fl['missed']:
                    lane['fc_broken_by'] = 'miss'
                    lane['fc_hits'] = 0
                elif fl['protected']:
                    lane['fc_broken_by'] = 'protect'
                    lane['fc_hits'] = 0
                elif fl['immune']:
                    lane['fc_broken_by'] = 'immune'
                    lane['fc_hits'] = 0
                elif fl['sub']:
                    added['fc_substitute_observed'] += 1
                    # Do not assume whether Sub advances or resets; record damage trace
                elif fl['damage'] > 0:
                    if lane['fc_broken_by'] and lane['fc_dmg'] and fl['damage'] <= lane['fc_dmg'][0]:
                        added[f'fc_reset_by_{lane["fc_broken_by"]}'] += 1
                        lane['fc_broken_by'] = None
                    lane['fc_hits'] += 1
                    lane['fc_dmg'].append(fl['damage'])
                    if from_st:
                        added['fc_sleeptalk_usable'] += 1
                    h = lane['fc_hits']
                    if 1 <= h <= 5:
                        added[f'fc_hit_{h}'] += 1
                    elif h == 6:
                        if fl['damage'] == lane['fc_dmg'][-2]:
                            added['fc_hit_6_capped'] += 1
                        if len(lane['fc_dmg']) >= 6 and all(
                            lane['fc_dmg'][i] < lane['fc_dmg'][i + 1] for i in range(4)
                        ) and lane['fc_dmg'][4] == lane['fc_dmg'][5]:
                            added['fc_power_doubles_to_cap'] += 1
                            self.observations['fc_damages'].append(list(lane['fc_dmg'][:6]))

        # ---- Group G7: Stockpile
        elif mid == 'stockpile':
            if s0_switched:
                if lane.get('used_batonpass'):
                    lane['stockpile_baton_passed'] = True
                    lane['used_batonpass'] = False
                elif lane['stockpile_layers'] > 0:
                    lane['stockpile_switched_out'] = True
                lane['stockpile_layers'] = 0
            if s0_fainted and lane['stockpile_layers'] > 0:
                added['stockpile_user_faint'] += 1
                lane['stockpile_layers'] = 0

            for blk in s0_blocks:
                if blk['move'] == 'batonpass' and lane['stockpile_layers'] > 0:
                    lane['used_batonpass'] = True
                elif blk['move'] == 'spitup' and lane['stockpile_baton_passed']:
                    if _silent_try_fail(blk):
                        added['stockpile_not_baton_passed'] += 1
                        lane['stockpile_baton_passed'] = False
                elif blk['move'] == 'stockpile':
                    from_st = 'Sleep Talk' in blk['from_tag'] or s0_used_sleeptalk
                    st_line = next((l for l in blk['lines'] if l.startswith('|-start|p1') and 'stockpile' in l), None)
                    if st_line:
                        n = int(st_line.split('stockpile')[-1][0])
                        added[f'stockpile_layer_{n}'] += 1
                        if lane['stockpile_switched_out'] and n == 1:
                            added['stockpile_cleared_on_switch'] += 1
                            lane['stockpile_switched_out'] = False
                        lane['stockpile_layers'] = n
                        if not any(l.startswith('|-boost|p1') for l in blk['lines']):
                            added['stockpile_no_boosts_gen3'] += 1
                        if from_st:
                            added['stockpile_sleeptalk_usable'] += 1
                    elif _silent_try_fail(blk) and lane['stockpile_layers'] >= 3:
                        added['stockpile_fails_at_3'] += 1

        # ---- Group G7: Spit Up
        elif mid == 'spitup':
            if s0_switched and lane['stockpile_layers'] > 0:
                lane['stockpile_switched_out'] = True
                lane['stockpile_layers'] = 0
            for blk in s0_blocks:
                if blk['move'] == 'stockpile':
                    st_line = next((l for l in blk['lines'] if l.startswith('|-start|p1') and 'stockpile' in l), None)
                    if st_line:
                        lane['stockpile_layers'] = int(st_line.split('stockpile')[-1][0])
                elif blk['move'] == 'spitup':
                    fl = block_flags(blk)
                    from_st = 'Sleep Talk' in blk['from_tag'] or s0_used_sleeptalk
                    ended_sp = any(l.startswith('|-end|p1') and '|Stockpile' in l for l in blk['lines'])
                    # Note: onAfterMove emits |-end|p1...|Stockpile after the move block! Check whole step lines too.
                    ended_sp = ended_sp or any(l.startswith('|-end|p1') and '|Stockpile' in l for l in lines)
                    if _silent_try_fail(blk) and lane['stockpile_layers'] == 0:
                        added['spitup_fails_at_0'] += 1
                        if lane['stockpile_switched_out']:
                            added['spitup_switch_clears_before_use'] += 1
                            lane['stockpile_switched_out'] = False
                    elif lane['stockpile_layers'] > 0:
                        k = lane['stockpile_layers']
                        if fl['protected'] and ended_sp:
                            added['spitup_clears_on_protect'] += 1
                        elif fl['immune'] and ended_sp:
                            added['spitup_clears_on_immune'] += 1
                        elif fl['missed'] and ended_sp:
                            added['spitup_clears_on_miss'] += 1
                        elif fl['sub'] and ended_sp:
                            added['spitup_hits_substitute_and_clears'] += 1
                        elif fl['damage'] > 0 and ended_sp:
                            added[f'spitup_hit_layer_{k}'] += 1
                            self.observations['spitup_damages'].setdefault(k, []).append(fl['damage'])
                            if from_st:
                                added['spitup_sleeptalk_usable'] += 1
                        if ended_sp:
                            lane['stockpile_layers'] = 0

            sd = self.observations['spitup_damages']
            if all(k in sd and sd[k] for k in (1, 2, 3)):
                if min(sd[3]) > max(sd[2]) and min(sd[2]) > max(sd[1]):
                    added['spitup_power_scales'] += 1

        # ---- Group G7: Swallow
        elif mid == 'swallow':
            if s0_switched and lane['stockpile_layers'] > 0:
                lane['stockpile_switched_out'] = True
                lane['stockpile_layers'] = 0
            if s0_fainted and lane['stockpile_layers'] > 0:
                added['swallow_user_faint'] += 1
                lane['stockpile_layers'] = 0

            for blk in s0_blocks:
                if blk['move'] == 'stockpile':
                    st_line = next((l for l in blk['lines'] if l.startswith('|-start|p1') and 'stockpile' in l), None)
                    if st_line:
                        lane['stockpile_layers'] = int(st_line.split('stockpile')[-1][0])
                elif blk['move'] == 'swallow':
                    from_st = 'Sleep Talk' in blk['from_tag'] or s0_used_sleeptalk
                    ended_sp = any(l.startswith('|-end|p1') and '|Stockpile' in l for l in blk['lines'])
                    healed = any(l.startswith('|-heal|p1') for l in blk['lines'])
                    fail_heal = any(l.startswith('|-fail|p1') and '|heal' in l for l in blk['lines'])
                    if not fail_heal and _silent_try_fail(blk) and lane['stockpile_layers'] == 0:
                        added['swallow_fails_at_0'] += 1
                        if lane['stockpile_switched_out']:
                            added['swallow_switch_clears_before_use'] += 1
                            lane['stockpile_switched_out'] = False
                    elif lane['stockpile_layers'] > 0:
                        k = lane['stockpile_layers']
                        if fail_heal and ended_sp:
                            added['swallow_full_hp_fails_and_clears'] += 1
                        elif healed and ended_sp:
                            added[f'swallow_heal_layer_{k}'] += 1
                            if from_st:
                                added['swallow_sleeptalk_usable'] += 1
                            if pre_act0 is not None and post_act0 == pre_act0:
                                delta = post_s0['mons'][post_act0]['hp'] - pre_s0['mons'][pre_act0]['hp']
                                self.observations['swallow_heals'].setdefault(k, []).append(delta)
                        if ended_sp:
                            lane['stockpile_layers'] = 0

        self.counts.update(added)
        return added

    def summary(self) -> dict:
        reqs = required_rules(self.move_id)
        met = [r for r in reqs if self.counts.get(r, 0) >= 1]
        unmet = [r for r in reqs if self.counts.get(r, 0) < 1]
        return dict(
            move=self.move_id,
            group=self.group,
            required=len(reqs),
            met_count=len(met),
            unmet_count=len(unmet),
            met=met,
            unmet=unmet,
            counts=dict(sorted(self.counts.items())),
            observations=dict(
                locked_durations=dict(self.observations['locked_durations']),
                uproar_durations=dict(self.observations['uproar_durations']),
                chain_damages=self.observations['chain_damages'][:3],
                chain_dc_damages=self.observations['chain_dc_damages'][:3],
                fc_damages=self.observations['fc_damages'][:3],
                spitup_damages={str(k): v[:4] for k, v in self.observations['spitup_damages'].items()},
                swallow_heals={str(k): v[:4] for k, v in self.observations['swallow_heals'].items()},
                dc_rollout_dmg={k: v[:4] for k, v in self.observations['dc_rollout_dmg'].items()},
                dc_iceball_dmg={k: v[:4] for k, v in self.observations['dc_iceball_dmg'].items()},
                bide_releases=self.observations['bide_releases'][:4],
                unmapped_volatiles=dict(self.observations['unmapped_volatiles']),
            ),
        )


def evaluate_move(move_id: str, state_cov: StateCoverage, mp_cov: dict, scenario_uses: dict,
                  move_facts: dict, contract: list[dict], cases: list[dict]) -> dict:
    """Combine state-rule coverage with standard ``move_proof_contract.requirements``."""
    mp_reqs = mc.requirements(move_facts, contract, mp_cov, scenario_uses, cases=cases, mutations=[])
    mp_met = [n for n, ok, _ in mp_reqs if ok]
    mp_unmet = [(n, d) for n, ok, d in mp_reqs if not ok]
    st = state_cov.summary()
    return dict(
        move=move_id,
        group=MOVE_GROUP[move_id],
        state_coverage=st,
        move_proof_coverage=dict(
            uses=mp_cov['uses'],
            hits=mp_cov['hits'],
            misses=mp_cov['misses'],
            crits=mp_cov['crits'],
            required=len(mp_reqs),
            met_count=len(mp_met),
            unmet_count=len(mp_unmet),
            unmet=mp_unmet,
        ),
    )
