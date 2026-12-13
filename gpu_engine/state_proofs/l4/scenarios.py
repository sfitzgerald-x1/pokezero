"""Authored state-proof scenarios for Gen 3 groups G4, G5, G6, and G7.

Every scenario matches the dictionary shape returned by ``gpu_engine.move_proof.build_scenarios``,
plus a ``group`` label (``'G4'``, ``'G5'``, ``'G6'``, or ``'G7'``) and optional per-step forced
tape coordinates (``step_force``) on ``lane_cases`` for mid-chain breaks.

Pure Python: no JAX, no Node.
"""
from __future__ import annotations

import random

from gpu_engine import move_proof as mp
from gpu_engine.state_proofs.l4.contracts import MOVE_GROUP, MOVES

# Fixed rolls for deterministic damage/accuracy/status probing on Side 0 (attacker):
FIXED_HIT = {'draws.0.6': 0, 'draws.0.4': 15, 'draws.0.5': 0}
FIXED_BOTH = {
    'draws.0.6': 0, 'draws.0.4': 15, 'draws.0.5': 0,
    'draws.1.6': 0, 'draws.1.4': 15, 'draws.1.5': 0,
}
LONG_SLEEP_S0 = {'draws.0.7': 3, 'draws.1.7': 3}   # slp time = 2 + 3 = 5 turns


def _mon(facts: dict, sid: str, moves: list[str], ability: str, *, level: int, item: str = '') -> dict:
    return mp.member(facts, sid, moves, ability, item=item, level=level)


def _bench_fill(facts: dict, exclude_sids: set[str], level: int = 60) -> list[dict]:
    """Neutral bench fillers with distinct base species and non-interfering abilities."""
    candidates = [
        ('donphan', ['splash', 'earthquake', 'protect', 'substitute'], 'Sturdy'),
        ('forretress', ['splash', 'tackle', 'protect', 'substitute'], 'Sturdy'),
        ('swampert', ['splash', 'tackle', 'protect', 'substitute'], 'Torrent'),
        ('vaporeon', ['splash', 'tackle', 'protect', 'substitute'], 'Water Absorb'),
        ('steelix', ['splash', 'tackle', 'protect', 'substitute'], 'Rock Head'),
        ('aggron', ['splash', 'tackle', 'protect', 'substitute'], 'Rock Head'),
        ('regirock', ['splash', 'tackle', 'protect', 'substitute'], 'Clear Body'),
        ('registeel', ['splash', 'tackle', 'protect', 'substitute'], 'Clear Body'),
    ]
    out = []
    seen = set(exclude_sids)
    for sid, moves, ab in candidates:
        if sid in seen or sid not in facts['species']:
            continue
        seen.add(sid)
        out.append(_mon(facts, sid, moves, ab, level=level))
        if len(out) == 5:
            break
    return out


def _team(facts: dict, lead: dict, extras: list[dict] | None = None, *, bench_level: int = 60) -> list[dict]:
    extras = extras or []
    members = [lead] + list(extras)
    used = {mp._sid(facts, m) for m in members}
    fill = _bench_fill(facts, used, level=bench_level)
    return (members + fill)[:6]


def _case(label: str, teams: list[list[dict]], script: dict[int, list[str]], *,
          force: dict | None = None, step_force: dict[int, dict] | None = None,
          entries: list[str] | None = None) -> dict:
    out = dict(
        label=label,
        entries=list(entries or []),
        teams=teams,
        force=dict(FIXED_BOTH if force is None else force),
        script={int(k): list(v) for k, v in script.items()},
    )
    if step_force:
        out['step_force'] = {int(k): dict(v) for k, v in step_force.items()}
    return out


def _seq_script(s0: list[str], s1: list[str]) -> dict[int, list[str]]:
    n = max(len(s0), len(s1))
    return {
        i: [s0[i] if i < len(s0) else 'move:splash', s1[i] if i < len(s1) else 'move:splash']
        for i in range(n)
    }


def _pack_scenario(name: str, move_id: str, cases: list[dict], *, steps: int, repeats: int = 2) -> dict:
    return dict(
        name=name,
        move=move_id,
        group=MOVE_GROUP[move_id],
        lane_cases=cases,
        steps=steps,
        lanes=len(cases) * repeats,
        policy=dict(prefer=[move_id, None], p_move=[1.0, 0.0], p_switch=[0.0, 0.0]),
    )


# ---------------------------------------------------------------------------- G4: Locked moves

def _g4_locked_scenarios(move_id: str, facts: dict, repeats: int) -> list[dict]:
    # Fast neutral attacker: Aerodactyl L55 (Rock Head, Spe 176) vs Snorlax L100 (Immunity, HP 482, Spe 117).
    # For Thrash (Normal), Ghost is Gengar (Levitate); for Outrage/Petal Dance, Shedinja (Wonder Guard).
    atk = lambda moves, lvl=55, sid='aerodactyl', ab='Rock Head': _mon(facts, sid, moves, ab, level=lvl)
    snor = lambda moves, lvl=100: _mon(facts, 'snorlax', moves, 'Immunity', level=lvl)
    fast_foe = lambda moves, lvl=85: _mon(facts, 'jolteon', moves, 'Volt Absorb', level=lvl)
    imm_foe = (
        _mon(facts, 'gengar', ['splash', 'protect', 'substitute', 'tackle'], 'Levitate', level=100)
        if move_id == 'thrash'
        else _mon(facts, 'shedinja', ['splash', 'protect', 'tackle', 'toxic'], 'Wonder Guard', level=100)
    )

    # 1. Core duration distribution (2 and 3 turns) + fatigue confusion + request mask: 12 lanes.
    dur_cases = [
        _case(
            f'{move_id}:full_lock_chain_{k}',
            [_team(facts, atk([move_id, 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script([f'move:{move_id}'] * 4 + ['move:splash'] * 3, ['move:splash'] * 7),
            force=dict(FIXED_BOTH, **{'draws.0.3': 99}),   # avoid confusion self-hit variance after fatigue
        )
        for k in range(max(6, repeats * 3))
    ]
    sc_dur = dict(
        name='l4_locked_duration',
        move=move_id,
        group='G4',
        lane_cases=dur_cases,
        steps=7,
        lanes=len(dur_cases) * 2,
        policy=dict(prefer=[move_id, None], p_move=[1.0, 0.0], p_switch=[0.0, 0.0]),
    )

    # 2. Interactions: Protect, miss, Substitute, sleep, Sleep Talk, Encore, faint, immunity, Own Tempo.
    cases = [
        # Protect on turn 1 does NOT cancel lockedmove in Gen 3/4.
        _case(
            f'{move_id}:protect_turn1_keeps_lock',
            [_team(facts, atk([move_id, 'splash', 'tackle', 'protect'])),
             _team(facts, snor(['protect', 'splash', 'recover', 'tackle']))],
            _seq_script([f'move:{move_id}'] * 4 + ['move:splash'] * 2,
                        ['move:protect', 'move:splash', 'move:splash', 'move:splash', 'move:splash', 'move:splash']),
        ),
        # Protect on turn 2 while locked (3 cases x repeats = >=6 lanes so trueDuration=3 holds across Protect).
        *[_case(
            f'{move_id}:protect_turn2_keeps_lock_{k}',
            [_team(facts, atk([move_id, 'splash', 'tackle', 'protect'])),
             _team(facts, snor(['protect', 'splash', 'recover', 'tackle']))],
            _seq_script([f'move:{move_id}'] * 4 + ['move:splash'] * 2,
                        ['move:splash', 'move:protect', 'move:splash', 'move:splash', 'move:splash', 'move:splash']),
        ) for k in range(3)],
        # Miss on turn 2 breaks lock without fatigue confusion (when trueDuration > 1).
        _case(
            f'{move_id}:miss_turn2_breaks_lock',
            [_team(facts, atk([move_id, 'splash', 'tackle', 'protect'])),
             _team(facts, fast_foe(['smokescreen', 'splash', 'recover', 'tackle']))],
            _seq_script([f'move:{move_id}'] * 4 + ['move:splash'] * 2,
                        ['move:smokescreen'] + ['move:splash'] * 5),
            step_force={0: {'draws.0.6': 0}, 1: {'draws.0.6': 80}},
        ),
        # Miss on turn 1 prevents lock starting.
        _case(
            f'{move_id}:miss_turn1_no_lock',
            [_team(facts, atk([move_id, 'splash', 'tackle', 'protect'])),
             _team(facts, fast_foe(['smokescreen', 'splash', 'recover', 'tackle']))],
            _seq_script([f'move:{move_id}', 'move:splash', 'move:splash'],
                        ['move:smokescreen', 'move:splash', 'move:splash']),
            step_force={0: {'draws.0.6': 80}},
        ),
        # Hitting a Substitute still starts and maintains lockedmove.
        _case(
            f'{move_id}:substitute_keeps_lock',
            [_team(facts, atk([move_id, 'splash', 'tackle', 'protect'], lvl=45)),
             _team(facts, fast_foe(['substitute', 'splash', 'recover', 'tackle'], lvl=90))],
            _seq_script([f'move:{move_id}'] * 4 + ['move:splash'] * 2,
                        ['move:substitute', 'move:splash', 'move:substitute', 'move:splash', 'move:splash', 'move:splash']),
        ),
        # Put to sleep mid-lock (turn 1 while already locked): lockedmove.onResidual deletes volatile without confusion.
        _case(
            f'{move_id}:sleep_mid_lock_no_confusion',
            [_team(facts, atk([move_id, 'splash', 'tackle', 'protect'])),
             _team(facts, snor(['spore', 'splash', 'recover', 'tackle']))],
            _seq_script([f'move:{move_id}'] * 4 + ['move:splash'] * 2,
                        ['move:splash', 'move:spore'] + ['move:splash'] * 4),
            force=dict(FIXED_BOTH, **LONG_SLEEP_S0),
        ),
        # Sleep Talk calls the locked move while asleep -> no lock, no confusion; then switch out tests slp skippedTime.
        _case(
            f'{move_id}:sleeptalk_no_lock_and_switch',
            [_team(facts, atk(['sleeptalk', move_id])),
             _team(facts, fast_foe(['spore', 'splash', 'recover', 'tackle']))],
            _seq_script(['move:sleeptalk', 'move:sleeptalk', 'move:sleeptalk', 'switch:2', 'move:splash'],
                        ['move:spore', 'move:splash', 'move:splash', 'move:splash', 'move:splash']),
            force=dict(FIXED_BOTH, **LONG_SLEEP_S0, **{'sleep_talk.0': 0}),
        ),
        # Encore while locked -> hard LockMove holds until expiry, then Encore applies.
        _case(
            f'{move_id}:encore_while_locked',
            [_team(facts, atk([move_id, 'splash', 'tackle', 'protect'])),
             _team(facts, snor(['encore', 'splash', 'recover', 'tackle']))],
            _seq_script([f'move:{move_id}'] * 4 + ['move:splash'] * 2,
                        ['move:encore'] + ['move:splash'] * 5),
        ),
        # Opponent faints on turn 1 -> replacement enters, user stays locked on turn 2.
        _case(
            f'{move_id}:foe_faint_continues_lock',
            [_team(facts, atk([move_id, 'splash', 'tackle', 'protect'], lvl=65)),
             _team(facts, snor(['splash', 'tackle'], lvl=10), [snor(['splash', 'recover'], lvl=100)])],
            _seq_script([f'move:{move_id}'] * 5 + ['move:splash'],
                        ['move:splash', 'switch:2', 'move:splash', 'move:splash', 'move:splash', 'move:splash']),
        ),
        # User faints mid-lock -> replacement enters unlocked.
        _case(
            f'{move_id}:user_faint_clears_lock',
            [_team(facts, atk([move_id, 'splash', 'tackle', 'protect'], lvl=12)),
             _team(facts, snor(['splash', 'seismictoss', 'recover', 'tackle'], lvl=100))],
            _seq_script([f'move:{move_id}', f'move:{move_id}', 'switch:2', 'move:splash'],
                        ['move:splash', 'move:seismictoss', 'move:splash', 'move:splash']),
        ),
        # Type / Wonder Guard immunity prevents lock and confusion.
        _case(
            f'{move_id}:immune_no_lock',
            [_team(facts, atk([move_id, 'splash', 'tackle', 'protect'])),
             _team(facts, imm_foe)],
            _seq_script([f'move:{move_id}', 'move:splash', 'move:splash'],
                        ['move:splash', 'move:splash', 'move:splash']),
        ),
        # Own Tempo blocks fatigue confusion at end of lock.
        _case(
            f'{move_id}:owntempo_blocks_fatigue',
            [_team(facts, _mon(facts, 'smeargle', [move_id, 'splash', 'tackle', 'protect'], 'Own Tempo', level=55)),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script([f'move:{move_id}'] * 4 + ['move:splash'] * 2, ['move:splash'] * 6),
        ),
    ]
    return [sc_dur, _pack_scenario('l4_locked_interactions', move_id, cases, steps=7, repeats=max(2, repeats))]


def _g4_uproar_scenarios(facts: dict, repeats: int) -> list[dict]:
    atk = lambda moves, lvl=55, sid='aerodactyl', ab='Rock Head': _mon(facts, sid, moves, ab, level=lvl)
    snor = lambda moves, lvl=100: _mon(facts, 'snorlax', moves, 'Immunity', level=lvl)
    fast_foe = lambda moves, lvl=85: _mon(facts, 'jolteon', moves, 'Volt Absorb', level=lvl)
    sp_foe = _mon(facts, 'exploud', ['rest', 'splash', 'protect', 'tackle'], 'Soundproof', level=100)
    ghost = _mon(facts, 'gengar', ['splash', 'protect', 'substitute', 'tackle'], 'Levitate', level=100)

    # 1. Duration spread (2, 3, 4, 5 turns from random(2, 6)): 24 lanes -> >99.7% chance all 4 hit.
    dur_cases = [
        _case(
            f'uproar:duration_spread_{k}',
            [_team(facts, atk(['uproar', 'splash', 'tackle', 'protect'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script(['move:uproar'] * 6 + ['move:splash'] * 2, ['move:splash'] * 8),
        )
        for k in range(max(12, repeats * 3))
    ]
    sc_dur = dict(
        name='l4_uproar_duration',
        move='uproar',
        group='G4',
        lane_cases=dur_cases,
        steps=8,
        lanes=len(dur_cases) * 2,
        policy=dict(prefer=['uproar', None], p_move=[1.0, 0.0], p_switch=[0.0, 0.0]),
    )

    # 2. Sleep wake, sleep block (self & foe, Spore/Rest/Yawn), Soundproof, Ghost, Protect, Sub, miss, Sleep Talk, Encore, faint.
    cases = [
        # Wake sleeping foe via onTryHit, then block foe's Rest during Uproar.
        _case(
            'uproar:wakes_foe_and_blocks_rest',
            [_team(facts, atk(['seismictoss', 'uproar', 'splash', 'protect'])),
             _team(facts, snor(['rest', 'splash', 'recover', 'tackle']))],
            _seq_script(['move:seismictoss', 'move:uproar', 'move:uproar', 'move:uproar', 'move:splash', 'move:splash'],
                        ['move:rest', 'move:splash', 'move:rest', 'move:rest', 'move:splash', 'move:splash']),
        ),
        # Block Spore and Yawn residual sleep on the Uproar user itself ([from] Uproar [msg]).
        _case(
            'uproar:blocks_self_spore_and_yawn',
            [_team(facts, atk(['uproar', 'splash', 'tackle', 'protect'])),
             _team(facts, snor(['spore', 'yawn', 'splash', 'recover']))],
            _seq_script(['move:uproar'] * 6 + ['move:splash'],
                        ['move:spore', 'move:yawn', 'move:spore', 'move:splash', 'move:splash', 'move:splash', 'move:splash']),
        ),
        # Block Yawn residual sleep on the foe during Uproar ([from] Uproar).
        _case(
            'uproar:blocks_foe_yawn_sleep',
            [_team(facts, atk(['yawn', 'uproar', 'splash', 'protect'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script(['move:yawn', 'move:uproar', 'move:uproar', 'move:uproar', 'move:splash'],
                        ['move:splash'] * 5),
        ),
        # Soundproof blocks Uproar -> does NOT wake sleeping Exploud and does NOT start lock.
        _case(
            'uproar:soundproof_immune_no_wake_no_lock',
            [_team(facts, atk(['seismictoss', 'uproar', 'splash', 'protect'])),
             _team(facts, sp_foe)],
            _seq_script(['move:seismictoss', 'move:uproar', 'move:splash', 'move:splash'],
                        ['move:rest', 'move:splash', 'move:splash', 'move:splash']),
        ),
        # Ghost immunity prevents Uproar lock on turn 1.
        _case(
            'uproar:ghost_immune_no_lock',
            [_team(facts, atk(['uproar', 'splash', 'tackle', 'protect'])),
             _team(facts, ghost)],
            _seq_script(['move:uproar', 'move:splash', 'move:splash'],
                        ['move:splash', 'move:splash', 'move:splash']),
        ),
        # Protect on turn 1 prevents Uproar lock.
        _case(
            'uproar:protect_turn1_no_lock',
            [_team(facts, atk(['uproar', 'splash', 'tackle', 'protect'])),
             _team(facts, snor(['protect', 'splash', 'recover', 'tackle']))],
            _seq_script(['move:uproar', 'move:splash', 'move:splash'],
                        ['move:protect', 'move:splash', 'move:splash']),
        ),
        # Protect on turn 2 while already in Uproar: hit blocked, volatile keeps ticking.
        _case(
            'uproar:protect_mid_uproar',
            [_team(facts, atk(['uproar', 'splash', 'tackle', 'protect'])),
             _team(facts, snor(['protect', 'splash', 'recover', 'tackle']))],
            _seq_script(['move:uproar'] * 5 + ['move:splash'],
                        ['move:splash', 'move:protect', 'move:splash', 'move:splash', 'move:splash', 'move:splash']),
        ),
        # Gen 3 Substitute: Uproar does NOT bypass Substitute, still starts lock!
        _case(
            'uproar:substitute_gen3_hits_sub_and_locks',
            [_team(facts, atk(['uproar', 'splash', 'tackle', 'protect'], lvl=45)),
             _team(facts, fast_foe(['substitute', 'splash', 'recover', 'tackle'], lvl=90))],
            _seq_script(['move:uproar'] * 5 + ['move:splash'],
                        ['move:substitute', 'move:splash', 'move:splash', 'move:splash', 'move:splash', 'move:splash']),
        ),
        # Miss on turn 1 prevents lock; miss on turn 2 while locked does not remove volatile early.
        _case(
            'uproar:miss_turn1_no_lock',
            [_team(facts, atk(['uproar', 'splash', 'tackle', 'protect'])),
             _team(facts, fast_foe(['smokescreen', 'splash', 'recover', 'tackle']))],
            _seq_script(['move:uproar', 'move:splash', 'move:splash'],
                        ['move:smokescreen', 'move:splash', 'move:splash']),
            step_force={0: {'draws.0.6': 80}},
        ),
        _case(
            'uproar:miss_mid_uproar',
            [_team(facts, atk(['uproar', 'splash', 'tackle', 'protect'])),
             _team(facts, fast_foe(['smokescreen', 'splash', 'recover', 'tackle']))],
            _seq_script(['move:uproar'] * 5 + ['move:splash'],
                        ['move:smokescreen'] + ['move:splash'] * 5),
            step_force={0: {'draws.0.6': 0}, 1: {'draws.0.6': 80}},
        ),
        # Sleep Talk excludes Uproar (nosleeptalk: 1) -> fails when Uproar is the only other move.
        _case(
            'uproar:sleeptalk_excluded',
            [_team(facts, atk(['sleeptalk', 'uproar'])),
             _team(facts, fast_foe(['spore', 'splash', 'recover', 'tackle']))],
            _seq_script(['move:sleeptalk', 'move:sleeptalk', 'move:sleeptalk'],
                        ['move:spore', 'move:splash', 'move:splash']),
            force=dict(FIXED_BOTH, **LONG_SLEEP_S0),
        ),
        # Encore while in Uproar.
        _case(
            'uproar:encore_interaction',
            [_team(facts, atk(['uproar', 'splash', 'tackle', 'protect'])),
             _team(facts, snor(['encore', 'splash', 'recover', 'tackle']))],
            _seq_script(['move:uproar'] * 6 + ['move:splash'],
                        ['move:encore'] + ['move:splash'] * 6),
        ),
        # Foe faints mid-Uproar -> user stays locked onto replacement.
        _case(
            'uproar:foe_faint_continues_lock',
            [_team(facts, atk(['uproar', 'splash', 'tackle', 'protect'], lvl=65)),
             _team(facts, snor(['splash', 'tackle'], lvl=10), [snor(['splash', 'recover'], lvl=100)])],
            _seq_script(['move:uproar'] * 6 + ['move:splash'],
                        ['move:splash', 'switch:2', 'move:splash', 'move:splash', 'move:splash', 'move:splash', 'move:splash']),
        ),
        # User faints mid-Uproar -> sleep block immediately ends on next turn.
        _case(
            'uproar:user_faint_ends_sleep_block',
            [_team(facts, atk(['uproar', 'splash', 'tackle', 'protect'], lvl=12)),
             _team(facts, snor(['splash', 'seismictoss', 'spore', 'tackle'], lvl=100))],
            _seq_script(['move:uproar', 'move:uproar', 'switch:2', 'move:splash', 'move:splash'],
                        ['move:splash', 'move:seismictoss', 'move:splash', 'move:spore', 'move:splash']),
        ),
    ]
    return [sc_dur, _pack_scenario('l4_uproar_interactions', 'uproar', cases, steps=8, repeats=max(2, repeats))]


# ---------------------------------------------------------------------------- G5: Bide & Rage

def _g5_bide_scenarios(facts: dict, repeats: int) -> list[dict]:
    # Bulky Bide user: Vaporeon L95 (HP ~401, Spe 177, Water Absorb) faster than L55-65 foes so Bide starts BEFORE turn-0 hits!
    user = lambda moves, lvl=95, sid='vaporeon', ab='Water Absorb': _mon(facts, sid, moves, ab, level=lvl)
    foe = lambda moves, lvl=65: _mon(facts, 'donphan', moves, 'Sturdy', level=lvl)           # L65 Spe 102 (< 177)
    fast_foe = lambda moves, lvl=85: _mon(facts, 'jolteon', moves, 'Volt Absorb', level=lvl) # L85 Spe 270 (> 177)
    ghost = _mon(facts, 'misdreavus', ['seismictoss', 'splash', 'protect', 'tackle'], 'Levitate', level=55)  # Spe 127 (< 177)

    cases = [
        # Store 2 fixed hits (65 + 65 = 130) -> release 260 exact damage; mask locked steps 1..2, unlocked step 3.
        _case(
            'bide:store_two_hits_exact_double',
            [_team(facts, user(['bide', 'splash', 'protect', 'tackle'])),
             _team(facts, _mon(facts, 'blissey', ['seismictoss', 'splash', 'softboiled', 'protect'], 'Natural Cure', level=65))],
            _seq_script(['move:bide', 'move:bide', 'move:bide', 'move:splash'],
                        ['move:seismictoss', 'move:seismictoss', 'move:splash', 'move:splash']),
        ),
        # Store 0 damage -> fails on turn 3 release.
        _case(
            'bide:zero_damage_fails',
            [_team(facts, user(['bide', 'splash', 'protect', 'tackle'])),
             _team(facts, foe(['splash', 'seismictoss', 'protect', 'tackle']))],
            _seq_script(['move:bide', 'move:bide', 'move:bide', 'move:splash'],
                        ['move:splash', 'move:splash', 'move:splash', 'move:splash']),
        ),
        # Residual poison damage only -> NOT stored by onDamage (effectType !== 'Move') -> fails on release.
        _case(
            'bide:ignores_residual_damage',
            [_team(facts, user(['bide', 'splash', 'protect', 'tackle'])),
             _team(facts, foe(['toxic', 'splash', 'protect', 'tackle']))],
            _seq_script(['move:bide', 'move:bide', 'move:bide', 'move:splash'],
                        ['move:toxic', 'move:splash', 'move:splash', 'move:splash']),
        ),
        # User behind Substitute: damage to Substitute does NOT trigger onDamage -> 0 stored -> fails.
        # (bide in slot 0 so hard-locked request maps to move 1!)
        _case(
            'bide:ignores_substitute_damage',
            [_team(facts, user(['bide', 'substitute', 'splash', 'protect'], lvl=100)),
             _team(facts, foe(['pound', 'splash', 'protect', 'tackle'], lvl=30))],
            _seq_script(['move:substitute', 'move:bide', 'move:bide', 'move:bide', 'move:splash'],
                        ['move:splash', 'move:pound', 'move:pound', 'move:splash', 'move:splash']),
        ),
        # Release blocked by Protect -> 0 damage, bide volatile removed.
        _case(
            'bide:release_blocked_by_protect',
            [_team(facts, user(['bide', 'splash', 'protect', 'tackle'])),
             _team(facts, foe(['seismictoss', 'splash', 'protect', 'tackle'], lvl=65))],
            _seq_script(['move:bide', 'move:bide', 'move:bide', 'move:splash'],
                        ['move:seismictoss', 'move:splash', 'move:protect', 'move:splash']),
        ),
        # Gen 3: Ghost target IS IMMUNE to Normal-type Bide release (no ignoreImmunity on release moveData).
        _case(
            'bide:release_ghost_immune_gen3',
            [_team(facts, user(['bide', 'splash', 'protect', 'tackle'])),
             _team(facts, ghost)],
            _seq_script(['move:bide', 'move:bide', 'move:bide', 'move:splash'],
                        ['move:seismictoss', 'move:splash', 'move:splash', 'move:splash']),
        ),
        # Gen 3: Bide release has accuracy 100 (NOT true) -> Smokescreen + forced roll 80 makes release MISS!
        _case(
            'bide:release_can_miss_gen3',
            [_team(facts, user(['bide', 'splash', 'protect', 'tackle'])),
             _team(facts, foe(['seismictoss', 'smokescreen', 'splash', 'tackle'], lvl=65))],
            _seq_script(['move:bide', 'move:bide', 'move:bide', 'move:splash'],
                        ['move:seismictoss', 'move:smokescreen', 'move:splash', 'move:splash']),
            step_force={2: {'draws.0.6': 80}},
        ),
        # Release hits opponent's Substitute.
        _case(
            'bide:release_hits_substitute',
            [_team(facts, user(['bide', 'splash', 'protect', 'tackle'])),
             _team(facts, _mon(facts, 'blissey', ['seismictoss', 'substitute', 'splash', 'softboiled'], 'Natural Cure', level=90))],
            _seq_script(['move:bide', 'move:bide', 'move:bide', 'move:splash'],
                        ['move:seismictoss', 'move:substitute', 'move:splash', 'move:splash']),
        ),
        # Original attacker switches out before release -> redirects to new active foe via getRandomTarget.
        _case(
            'bide:release_redirects_on_foe_switch',
            [_team(facts, user(['bide', 'splash', 'protect', 'tackle'])),
             _team(facts, foe(['seismictoss', 'splash', 'protect', 'tackle'], lvl=65),
                   [_mon(facts, 'blissey', ['splash', 'softboiled'], 'Natural Cure', level=100)])],
            _seq_script(['move:bide', 'move:bide', 'move:bide', 'move:splash'],
                        ['move:seismictoss', 'switch:2', 'move:splash', 'move:splash']),
        ),
        # Sleep inflicted on turn 0 after Bide starts: Gen 3 clears onAfterSetStatus, so onMoveAborted removes bide on turn 1!
        _case(
            'bide:aborted_by_sleep',
            [_team(facts, user(['bide', 'splash', 'protect', 'tackle'])),
             _team(facts, foe(['spore', 'seismictoss', 'splash', 'tackle'], lvl=65))],
            _seq_script(['move:bide', 'move:bide', 'move:splash', 'move:splash'],
                        ['move:spore', 'move:splash', 'move:splash', 'move:splash']),
            force=dict(FIXED_BOTH, **LONG_SLEEP_S0),
        ),
        # Full paralysis on turn 1 aborts Bide via onMoveAborted and unlocks mask!
        _case(
            'bide:aborted_by_paralysis',
            [_team(facts, user(['bide', 'splash', 'protect', 'tackle'])),
             _team(facts, foe(['thunderwave', 'seismictoss', 'splash', 'tackle'], lvl=65))],
            _seq_script(['move:bide', 'move:bide', 'move:splash', 'move:splash'],
                        ['move:thunderwave', 'move:seismictoss', 'move:splash', 'move:splash']),
            step_force={0: {'draws.0.2': 99}, 1: {'draws.0.2': 0}, 2: {'draws.0.2': 99}},
        ),
        # Sleep Talk excludes Bide (nosleeptalk: 1; bide in slot 0 so any post-wake use never hits locked-slot bug).
        _case(
            'bide:sleeptalk_excluded',
            [_team(facts, user(['bide', 'sleeptalk'])),
             _team(facts, fast_foe(['spore', 'splash', 'protect', 'tackle']))],
            _seq_script(['move:sleeptalk', 'move:sleeptalk', 'move:sleeptalk'],
                        ['move:spore', 'move:splash', 'move:splash']),
            force=dict(FIXED_BOTH, **LONG_SLEEP_S0),
        ),
        # Encore interaction with Bide.
        _case(
            'bide:encore_interaction',
            [_team(facts, user(['bide', 'splash', 'protect', 'tackle'])),
             _team(facts, foe(['encore', 'seismictoss', 'splash', 'tackle']))],
            _seq_script(['move:bide', 'move:bide', 'move:bide', 'move:bide', 'move:bide', 'move:bide'],
                        ['move:encore', 'move:seismictoss', 'move:splash', 'move:splash', 'move:splash', 'move:splash']),
        ),
        # User faints while storing -> replacement enters unlocked.
        _case(
            'bide:user_faint_clears',
            [_team(facts, user(['bide', 'splash', 'protect', 'tackle'], lvl=12)),
             _team(facts, foe(['splash', 'seismictoss', 'protect', 'tackle'], lvl=80))],
            _seq_script(['move:bide', 'move:bide', 'switch:2', 'move:splash'],
                        ['move:splash', 'move:seismictoss', 'move:splash', 'move:splash']),
        ),
    ]
    return [_pack_scenario('l4_bide_state', 'bide', cases, steps=7, repeats=max(2, repeats))]


def _g5_rage_scenarios(facts: dict, repeats: int) -> list[dict]:
    # Fast attacker Aerodactyl L55 (Spe 176) vs slow Snorlax L100 (Spe 117), plus slow Snorlax vs fast Jolteon.
    atk = lambda moves, lvl=55, sid='aerodactyl', ab='Rock Head': _mon(facts, sid, moves, ab, level=lvl)
    snor = lambda moves, lvl=100: _mon(facts, 'snorlax', moves, 'Immunity', level=lvl)
    fast_foe = lambda moves, lvl=85: _mon(facts, 'jolteon', moves, 'Volt Absorb', level=lvl)
    ghost = _mon(facts, 'gengar', ['pound', 'splash', 'protect', 'tackle'], 'Levitate', level=100)

    cases = [
        # Consecutive Rage hits + foe Double Kick (+2 Atk/turn -> +6 by step 2, capped on step 3+); never locks mask.
        _case(
            'rage:boost_and_cap_at_6',
            [_team(facts, atk(['rage', 'splash', 'protect', 'tackle'], lvl=40)),
             _team(facts, snor(['doublekick', 'pound', 'recover', 'splash'], lvl=100))],
            _seq_script(['move:rage'] * 6 + ['move:splash'],
                        ['move:doublekick', 'move:doublekick', 'move:doublekick', 'move:pound', 'move:pound', 'move:splash', 'move:splash']),
        ),
        # Multi-hit move (Double Kick, 2 hits, coupled) grants +1 Atk TWICE in one turn.
        _case(
            'rage:multi_hit_double_boost',
            [_team(facts, atk(['rage', 'splash', 'protect', 'tackle'], lvl=55)),
             _team(facts, snor(['doublekick', 'splash', 'recover', 'protect'], lvl=100))],
            _seq_script(['move:rage', 'move:splash'], ['move:doublekick', 'move:splash']),
        ),
        # Status move from foe does NOT trigger Rage Attack boost.
        _case(
            'rage:status_move_no_boost',
            [_team(facts, atk(['rage', 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['smokescreen', 'splash', 'recover', 'protect']))],
            _seq_script(['move:rage', 'move:splash'], ['move:smokescreen', 'move:splash']),
        ),
        # Raging user behind its own Substitute: Sub hit does NOT trigger rage.onHit (no Atk boost).
        _case(
            'rage:behind_substitute_no_boost',
            [_team(facts, atk(['substitute', 'rage', 'splash', 'protect'], lvl=80)),
             _team(facts, snor(['pound', 'splash', 'recover', 'protect'], lvl=30))],
            _seq_script(['move:substitute', 'move:rage', 'move:splash'],
                        ['move:splash', 'move:pound', 'move:splash']),
        ),
        # Rage hitting foe's Substitute STILL starts Rage volatile (selfDrops runs on HIT_SUBSTITUTE).
        _case(
            'rage:hits_foe_substitute_still_starts',
            [_team(facts, _mon(facts, 'snorlax', ['rage', 'splash', 'protect', 'tackle'], 'Immunity', level=55)),
             _team(facts, fast_foe(['substitute', 'pound', 'splash', 'recover'], lvl=65))],
            _seq_script(['move:rage', 'move:rage', 'move:splash'],
                        ['move:substitute', 'move:pound', 'move:splash']),
        ),
        # Choosing another move next turn clears Rage at onBeforeMovePriority 100 before being hit.
        _case(
            'rage:cleared_by_other_move',
            [_team(facts, atk(['rage', 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['pound', 'splash', 'recover', 'protect']))],
            _seq_script(['move:rage', 'move:splash', 'move:splash'],
                        ['move:pound', 'move:pound', 'move:splash']),
        ),
        # Full paralysis on turn 2: onBeforeMovePriority 100 clears Rage BEFORE paralysis cant check!
        _case(
            'rage:cleared_before_paralysis_cant',
            [_team(facts, atk(['rage', 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['thunderwave', 'pound', 'splash', 'recover']))],
            _seq_script(['move:rage', 'move:rage', 'move:splash'],
                        ['move:thunderwave', 'move:pound', 'move:splash']),
            step_force={0: {'draws.0.2': 99}, 1: {'draws.0.2': 0}},
        ),
        # Protect blocks Rage -> no -singlemove Rage, no boost.
        _case(
            'rage:protect_no_start',
            [_team(facts, atk(['rage', 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['protect', 'pound', 'splash', 'recover']))],
            _seq_script(['move:rage', 'move:splash'], ['move:protect', 'move:pound']),
        ),
        # Miss prevents Rage start.
        _case(
            'rage:miss_no_start',
            [_team(facts, _mon(facts, 'snorlax', ['rage', 'splash', 'protect', 'tackle'], 'Immunity', level=55)),
             _team(facts, fast_foe(['smokescreen', 'pound', 'splash', 'recover'], lvl=65))],
            _seq_script(['move:rage', 'move:splash'], ['move:smokescreen', 'move:pound']),
            step_force={0: {'draws.0.6': 80}},
        ),
        # Ghost immunity prevents Rage start.
        _case(
            'rage:ghost_immune_no_start',
            [_team(facts, atk(['rage', 'splash', 'protect', 'tackle'])),
             _team(facts, ghost)],
            _seq_script(['move:rage', 'move:splash'], ['move:pound', 'move:splash']),
        ),
        # Switching out clears Rage and Atk boosts.
        _case(
            'rage:switch_clears',
            [_team(facts, atk(['rage', 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['pound', 'splash', 'recover', 'protect']))],
            _seq_script(['move:rage', 'switch:2', 'move:splash'],
                        ['move:pound', 'move:pound', 'move:splash']),
        ),
        # Sleep Talk calls Rage -> sets volatile (Jolteon L65 Spe 207 > Aerodactyl L55 Spe 176: no speed tie!).
        _case(
            'rage:sleeptalk_usable',
            [_team(facts, atk(['sleeptalk', 'rage'])),
             _team(facts, fast_foe(['spore', 'pound', 'splash', 'recover'], lvl=65))],
            _seq_script(['move:sleeptalk', 'move:sleeptalk', 'move:sleeptalk'],
                        ['move:spore', 'move:splash', 'move:pound']),
            force=dict(FIXED_BOTH, **LONG_SLEEP_S0, **{'sleep_talk.0': 0}),
        ),
        # Encore forces Rage each turn -> continuous boosts.
        _case(
            'rage:encore_interaction',
            [_team(facts, atk(['rage', 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['encore', 'pound', 'splash', 'recover']))],
            _seq_script(['move:rage', 'move:rage', 'move:rage', 'move:rage'],
                        ['move:encore', 'move:pound', 'move:pound', 'move:pound']),
        ),
        # User faints after starting Rage -> replacement clean.
        _case(
            'rage:user_faint_clears',
            [_team(facts, atk(['rage', 'splash', 'protect', 'tackle'], lvl=12)),
             _team(facts, snor(['seismictoss', 'splash', 'recover', 'protect'], lvl=100))],
            _seq_script(['move:rage', 'switch:2', 'move:splash'],
                        ['move:seismictoss', 'move:splash', 'move:splash']),
        ),
    ]
    return [_pack_scenario('l4_rage_state', 'rage', cases, steps=9, repeats=max(2, repeats))]


# ---------------------------------------------------------------------------- G6: Defense Curl, Rollout, Ice Ball, Fury Cutter

def _g6_defensecurl_scenarios(facts: dict, repeats: int) -> list[dict]:
    atk = lambda moves, lvl=45, sid='starmie', ab='Natural Cure': _mon(facts, sid, moves, ab, level=lvl)
    snor = lambda moves, lvl=100: _mon(facts, 'snorlax', moves, 'Immunity', level=lvl)
    fast_foe = lambda moves, lvl=85: _mon(facts, 'jolteon', moves, 'Volt Absorb', level=lvl)

    cases = [
        # Repeat Defense Curl up to +6 Def cap; never locks mask.
        _case(
            'defensecurl:boost_repeat_and_cap',
            [_team(facts, atk(['defensecurl', 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['splash', 'protect', 'substitute', 'tackle']))],
            _seq_script(['move:defensecurl'] * 7 + ['move:splash'],
                        ['move:protect', 'move:substitute'] + ['move:splash'] * 6),
        ),
        # Control: Rollout WITHOUT Defense Curl (30 BP hit 1; rollout in slot 0 for hard lock!).
        _case(
            'defensecurl:rollout_without_dc',
            [_team(facts, atk(['rollout', 'defensecurl', 'splash', 'protect'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script(['move:splash', 'move:rollout', 'move:rollout'], ['move:splash'] * 3),
        ),
        # Linked: Defense Curl THEN Rollout (60 BP hit 1, 120 BP hit 2).
        _case(
            'defensecurl:rollout_with_dc',
            [_team(facts, atk(['rollout', 'defensecurl', 'splash', 'protect'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script(['move:defensecurl', 'move:rollout', 'move:rollout'], ['move:splash'] * 3),
        ),
        # Control: Ice Ball WITHOUT Defense Curl (30 BP hit 1; iceball in slot 0 for hard lock!).
        _case(
            'defensecurl:iceball_without_dc',
            [_team(facts, atk(['iceball', 'defensecurl', 'splash', 'protect'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script(['move:splash', 'move:iceball', 'move:iceball'], ['move:splash'] * 3),
        ),
        # Linked: Defense Curl THEN Ice Ball (60 BP hit 1, 120 BP hit 2).
        _case(
            'defensecurl:iceball_with_dc',
            [_team(facts, atk(['iceball', 'defensecurl', 'splash', 'protect'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script(['move:defensecurl', 'move:iceball', 'move:iceball'], ['move:splash'] * 3),
        ),
        # Baton Pass passes +1 Def but NOT defensecurl volatile (noCopy: true).
        _case(
            'defensecurl:not_baton_passed',
            [_team(facts, _mon(facts, 'aerodactyl', ['defensecurl', 'batonpass', 'splash', 'protect'], 'Rock Head', level=45),
                   [atk(['rollout', 'splash', 'protect', 'tackle'], lvl=45)]),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script(['move:defensecurl', 'move:batonpass', 'switch:2', 'move:rollout'],
                        ['move:splash'] * 4),
        ),
        # Switching out and back clears defensecurl volatile -> Rollout back to 30 BP.
        _case(
            'defensecurl:cleared_on_switch',
            [_team(facts, atk(['rollout', 'defensecurl', 'splash', 'protect'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script(['move:defensecurl', 'switch:2', 'switch:1', 'move:rollout'],
                        ['move:splash'] * 4),
        ),
        # Sleep Talk calls Defense Curl -> boosts Def & sets volatile.
        _case(
            'defensecurl:sleeptalk_usable',
            [_team(facts, _mon(facts, 'aerodactyl', ['sleeptalk', 'defensecurl'], 'Rock Head', level=45)),
             _team(facts, fast_foe(['spore', 'splash', 'recover', 'tackle']))],
            _seq_script(['move:sleeptalk', 'move:sleeptalk', 'move:sleeptalk'],
                        ['move:spore', 'move:splash', 'move:splash']),
            force=dict(FIXED_BOTH, **LONG_SLEEP_S0, **{'sleep_talk.0': 0}),
        ),
        # Encore into Defense Curl.
        _case(
            'defensecurl:encore_interaction',
            [_team(facts, atk(['defensecurl', 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['encore', 'splash', 'recover', 'tackle']))],
            _seq_script(['move:defensecurl', 'move:defensecurl', 'move:defensecurl', 'move:defensecurl'],
                        ['move:encore', 'move:splash', 'move:splash', 'move:splash']),
        ),
        # User faints after Defense Curl -> replacement clean (foe uses splash step 0, seismictoss step 1!).
        _case(
            'defensecurl:user_faint_clears',
            [_team(facts, atk(['defensecurl', 'splash', 'protect', 'tackle'], lvl=12)),
             _team(facts, snor(['splash', 'seismictoss', 'recover', 'tackle'], lvl=100))],
            _seq_script(['move:defensecurl', 'move:splash', 'switch:2', 'move:splash'],
                        ['move:splash', 'move:seismictoss', 'move:splash', 'move:splash']),
        ),
    ]
    return [_pack_scenario('l4_defensecurl_state', 'defensecurl', cases, steps=8, repeats=max(2, repeats))]


def _g6_rollout_iceball_scenarios(move_id: str, facts: dict, repeats: int) -> list[dict]:
    # Starmie L45 (Spe 131, Atk 90, SpA 118) vs Snorlax L100 (Spe 117, HP 482, Immunity): survives all 5 DC hits!
    atk = lambda moves, lvl=45, sid='starmie', ab='Natural Cure': _mon(facts, sid, moves, ab, level=lvl)
    atk_nc = lambda moves, lvl=45: _mon(facts, 'aerodactyl', moves, 'Rock Head', level=lvl)  # no Natural Cure for sleep
    snor = lambda moves, lvl=100: _mon(facts, 'snorlax', moves, 'Immunity', level=lvl)
    fast_foe = lambda moves, lvl=85: _mon(facts, 'jolteon', moves, 'Volt Absorb', level=lvl)

    cases = [
        # Full 5-turn doubling chain (30 -> 60 -> 120 -> 240 -> 480) then unlocked on step 5.
        _case(
            f'{move_id}:full_5_turn_chain',
            [_team(facts, atk([move_id, 'splash', 'defensecurl', 'protect'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script([f'move:{move_id}'] * 5 + ['move:splash', f'move:{move_id}'],
                        ['move:splash'] * 7),
        ),
        # Full 5-turn doubling chain WITH Defense Curl (60 -> 120 -> 240 -> 480 -> 960; locking move in slot 0!).
        _case(
            f'{move_id}:full_5_turn_chain_with_dc',
            [_team(facts, atk([move_id, 'defensecurl', 'splash', 'protect'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script(['move:defensecurl'] + [f'move:{move_id}'] * 5 + ['move:splash'],
                        ['move:splash'] * 7),
        ),
        # Miss on turn 1 prevents lock.
        _case(
            f'{move_id}:miss_turn1_breaks',
            [_team(facts, atk([move_id, 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script([f'move:{move_id}', 'move:splash', f'move:{move_id}'],
                        ['move:splash'] * 3),
            step_force={0: {'draws.0.6': 95}},
        ),
        # Miss mid-chain (step 2) breaks lock and resets BP to hit 1 on step 3.
        _case(
            f'{move_id}:miss_mid_chain_breaks_and_resets',
            [_team(facts, atk([move_id, 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script([f'move:{move_id}'] * 5 + ['move:splash'],
                        ['move:splash'] * 6),
            step_force={0: {'draws.0.6': 0}, 1: {'draws.0.6': 0}, 2: {'draws.0.6': 95}, 3: {'draws.0.6': 0}},
        ),
        # Protect on turn 1 breaks chain (no lock on step 1).
        _case(
            f'{move_id}:protect_turn1_breaks',
            [_team(facts, atk([move_id, 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['protect', 'splash', 'recover', 'tackle']))],
            _seq_script([f'move:{move_id}', 'move:splash', f'move:{move_id}'],
                        ['move:protect', 'move:splash', 'move:splash']),
        ),
        # Protect mid-chain (step 2) breaks lock and resets BP on step 3.
        _case(
            f'{move_id}:protect_mid_chain_breaks_and_resets',
            [_team(facts, atk([move_id, 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['protect', 'splash', 'recover', 'tackle']))],
            _seq_script([f'move:{move_id}'] * 5 + ['move:splash'],
                        ['move:splash', 'move:splash', 'move:protect', 'move:splash', 'move:splash', 'move:splash']),
        ),
        # Hitting Substitute STILL runs basePowerCallback -> increments hitCount and keeps lock!
        _case(
            f'{move_id}:substitute_continues_chain',
            [_team(facts, atk([move_id, 'splash', 'protect', 'tackle'])),
             _team(facts, fast_foe(['substitute', 'splash', 'recover', 'tackle'], lvl=90))],
            _seq_script([f'move:{move_id}'] * 5 + ['move:splash'],
                        ['move:substitute', 'move:splash', 'move:splash', 'move:splash', 'move:splash', 'move:splash']),
        ),
        # Full paralysis mid-chain breaks lock and resets chain!
        _case(
            f'{move_id}:paralysis_abort_breaks_chain',
            [_team(facts, atk_nc([move_id, 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['thunderwave', 'splash', 'recover', 'tackle']))],
            _seq_script([f'move:{move_id}', f'move:{move_id}', 'move:splash', f'move:{move_id}'],
                        ['move:thunderwave', 'move:splash', 'move:splash', 'move:splash']),
            step_force={0: {'draws.0.2': 99}, 1: {'draws.0.2': 0}, 2: {'draws.0.2': 99}, 3: {'draws.0.2': 99}},
        ),
        # Sleep Talk while asleep calls Rollout/Ice Ball WITHOUT locking or chaining (status !== 'slp').
        _case(
            f'{move_id}:sleeptalk_no_lock',
            [_team(facts, atk_nc(['sleeptalk', move_id])),
             _team(facts, fast_foe(['spore', 'splash', 'recover', 'tackle']))],
            _seq_script(['move:sleeptalk', 'move:sleeptalk', 'move:sleeptalk', 'switch:2'],
                        ['move:spore', 'move:splash', 'move:splash', 'move:splash']),
            force=dict(FIXED_BOTH, **LONG_SLEEP_S0, **{'sleep_talk.0': 0}),
        ),
        # Encore while locked -> hard lock holds through hit 5, then Encore applies.
        _case(
            f'{move_id}:encore_interaction',
            [_team(facts, atk([move_id, 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['encore', 'splash', 'recover', 'tackle']))],
            _seq_script([f'move:{move_id}'] * 7,
                        ['move:encore'] + ['move:splash'] * 6),
        ),
        # Foe faints on turn 1 -> stays locked onto replacement at 60 BP!
        _case(
            f'{move_id}:foe_faint_continues_chain',
            [_team(facts, atk([move_id, 'splash', 'protect', 'tackle'], lvl=65)),
             _team(facts, snor(['splash', 'tackle'], lvl=10), [snor(['splash', 'recover'], lvl=100)])],
            _seq_script([f'move:{move_id}'] * 5 + ['move:splash'],
                        ['move:splash', 'switch:2', 'move:splash', 'move:splash', 'move:splash', 'move:splash']),
        ),
        # User faints mid-chain -> replacement enters unlocked.
        _case(
            f'{move_id}:user_faint_clears_chain',
            [_team(facts, atk([move_id, 'splash', 'protect', 'tackle'], lvl=12)),
             _team(facts, snor(['splash', 'seismictoss', 'recover', 'tackle'], lvl=100))],
            _seq_script([f'move:{move_id}', f'move:{move_id}', 'switch:2', 'move:splash'],
                        ['move:splash', 'move:seismictoss', 'move:splash', 'move:splash']),
        ),
    ]
    if move_id == 'iceball':
        # Wonder Guard (Shedinja) is immune to Ice Ball -> breaks chain & lock!
        cases.append(_case(
            'iceball:wonderguard_breaks_chain',
            [_team(facts, atk(['iceball', 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']),
                   [_mon(facts, 'shedinja', ['splash', 'protect'], 'Wonder Guard', level=100)])],
            _seq_script(['move:iceball', 'move:iceball', 'move:splash', 'move:iceball'],
                        ['move:splash', 'switch:2', 'switch:1', 'move:splash']),
        ))
    return [_pack_scenario(f'l4_{move_id}_state', move_id, cases, steps=8, repeats=max(2, repeats))]


def _g6_furycutter_scenarios(facts: dict, repeats: int) -> list[dict]:
    atk = lambda moves, lvl=45, sid='starmie', ab='Natural Cure': _mon(facts, sid, moves, ab, level=lvl)
    atk_nc = lambda moves, lvl=45: _mon(facts, 'aerodactyl', moves, 'Rock Head', level=lvl)
    snor = lambda moves, lvl=100: _mon(facts, 'snorlax', moves, 'Immunity', level=lvl)
    fast_foe = lambda moves, lvl=85: _mon(facts, 'jolteon', moves, 'Volt Absorb', level=lvl)

    cases = [
        # Full 6-hit chain: 10 -> 20 -> 40 -> 80 -> 160 -> 160 (cap at multiplier 16); mask never locked.
        _case(
            'furycutter:full_chain_to_cap',
            [_team(facts, atk(['furycutter', 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script(['move:furycutter'] * 6 + ['move:splash'], ['move:splash'] * 7),
        ),
        # Reset by miss mid-chain (step 2 misses -> step 3 back to hit 1).
        _case(
            'furycutter:reset_by_miss',
            [_team(facts, atk(['furycutter', 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script(['move:furycutter'] * 5, ['move:splash'] * 5),
            step_force={0: {'draws.0.6': 0}, 1: {'draws.0.6': 0}, 2: {'draws.0.6': 96}, 3: {'draws.0.6': 0}},
        ),
        # Reset by Protect mid-chain.
        _case(
            'furycutter:reset_by_protect',
            [_team(facts, atk(['furycutter', 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['protect', 'splash', 'recover', 'tackle']))],
            _seq_script(['move:furycutter'] * 5,
                        ['move:splash', 'move:splash', 'move:protect', 'move:splash', 'move:splash']),
        ),
        # Reset by using another move (duration 2 expires at Residual of the other-move turn).
        _case(
            'furycutter:reset_by_other_move',
            [_team(facts, atk(['furycutter', 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script(['move:furycutter', 'move:furycutter', 'move:splash', 'move:furycutter', 'move:furycutter'],
                        ['move:splash'] * 5),
        ),
        # Reset by switching out and back in.
        _case(
            'furycutter:reset_by_switch',
            [_team(facts, atk(['furycutter', 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script(['move:furycutter', 'move:furycutter', 'switch:2', 'switch:1', 'move:furycutter'],
                        ['move:splash'] * 5),
        ),
        # Reset by Wonder Guard immunity (Shedinja).
        _case(
            'furycutter:reset_by_wonderguard',
            [_team(facts, atk(['furycutter', 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']),
                   [_mon(facts, 'shedinja', ['splash', 'protect'], 'Wonder Guard', level=100)])],
            _seq_script(['move:furycutter', 'move:furycutter', 'move:furycutter', 'move:furycutter'],
                        ['move:splash', 'move:splash', 'switch:2', 'switch:1']),
        ),
        # Substitute interaction: hitting Sub calls basePowerCallback, skips onHit!
        _case(
            'furycutter:substitute_interaction',
            [_team(facts, atk(['furycutter', 'splash', 'protect', 'tackle'])),
             _team(facts, fast_foe(['substitute', 'splash', 'recover', 'tackle'], lvl=90))],
            _seq_script(['move:furycutter'] * 5,
                        ['move:splash', 'move:splash', 'move:substitute', 'move:splash', 'move:splash']),
        ),
        # Sleep Talk calls Fury Cutter and advances chain.
        _case(
            'furycutter:sleeptalk_usable',
            [_team(facts, atk_nc(['sleeptalk', 'furycutter'])),
             _team(facts, fast_foe(['spore', 'splash', 'recover', 'tackle']))],
            _seq_script(['move:sleeptalk', 'move:sleeptalk', 'move:sleeptalk', 'move:sleeptalk'],
                        ['move:spore', 'move:splash', 'move:splash', 'move:splash']),
            force=dict(FIXED_BOTH, **LONG_SLEEP_S0, **{'sleep_talk.0': 0}),
        ),
        # Encore forces consecutive Fury Cutter hits.
        _case(
            'furycutter:encore_interaction',
            [_team(facts, atk(['furycutter', 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['encore', 'splash', 'recover', 'tackle']))],
            _seq_script(['move:furycutter'] * 6, ['move:encore'] + ['move:splash'] * 5),
        ),
        # User faints mid-chain -> clean.
        _case(
            'furycutter:user_faint_clears',
            [_team(facts, atk(['furycutter', 'splash', 'protect', 'tackle'], lvl=12)),
             _team(facts, snor(['splash', 'seismictoss', 'recover', 'tackle'], lvl=100))],
            _seq_script(['move:furycutter', 'move:furycutter', 'switch:2', 'move:splash'],
                        ['move:splash', 'move:seismictoss', 'move:splash', 'move:splash']),
        ),
    ]
    return [_pack_scenario('l4_furycutter_state', 'furycutter', cases, steps=7, repeats=max(2, repeats))]


# ---------------------------------------------------------------------------- G7: Stockpile, Spit Up, Swallow

def _g7_stockpile_scenarios(facts: dict, repeats: int) -> list[dict]:
    atk = lambda moves, lvl=55, sid='aerodactyl', ab='Rock Head': _mon(facts, sid, moves, ab, level=lvl)
    snor = lambda moves, lvl=100: _mon(facts, 'snorlax', moves, 'Immunity', level=lvl)
    fast_foe = lambda moves, lvl=85: _mon(facts, 'jolteon', moves, 'Volt Absorb', level=lvl)

    cases = [
        # Layers 1 -> 2 -> 3 -> 4th fails; ZERO Def/SpD boosts in Gen 3; never locks mask.
        _case(
            'stockpile:layers_1_2_3_and_fail_at_4',
            [_team(facts, atk(['stockpile', 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['protect', 'substitute', 'splash', 'tackle']))],
            _seq_script(['move:stockpile', 'move:stockpile', 'move:stockpile', 'move:stockpile', 'move:splash'],
                        ['move:protect', 'move:substitute', 'move:splash', 'move:splash', 'move:splash']),
        ),
        # Switch out clears stockpile -> re-entry starts at stockpile1.
        _case(
            'stockpile:cleared_on_switch',
            [_team(facts, atk(['stockpile', 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script(['move:stockpile', 'move:stockpile', 'switch:2', 'switch:1', 'move:stockpile'],
                        ['move:splash'] * 5),
        ),
        # Baton Pass does NOT copy stockpile (noCopy: true) -> receiver's Spit Up fails!
        _case(
            'stockpile:not_baton_passed',
            [_team(facts, atk(['stockpile', 'batonpass', 'splash', 'protect']),
                   [_mon(facts, 'starmie', ['spitup', 'splash', 'protect', 'tackle'], 'Natural Cure', level=55)]),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script(['move:stockpile', 'move:batonpass', 'switch:2', 'move:spitup'],
                        ['move:splash'] * 4),
        ),
        # Sleep Talk calls Stockpile -> increments layers.
        _case(
            'stockpile:sleeptalk_usable',
            [_team(facts, atk(['sleeptalk', 'stockpile'])),
             _team(facts, fast_foe(['spore', 'splash', 'recover', 'tackle']))],
            _seq_script(['move:sleeptalk', 'move:sleeptalk', 'move:sleeptalk', 'move:sleeptalk'],
                        ['move:spore', 'move:splash', 'move:splash', 'move:splash']),
            force=dict(FIXED_BOTH, **LONG_SLEEP_S0, **{'sleep_talk.0': 0}),
        ),
        # Encore forces Stockpile -> builds to 3 then fails.
        _case(
            'stockpile:encore_interaction',
            [_team(facts, atk(['stockpile', 'splash', 'protect', 'tackle'])),
             _team(facts, snor(['encore', 'splash', 'recover', 'tackle']))],
            _seq_script(['move:stockpile'] * 5, ['move:encore'] + ['move:splash'] * 4),
        ),
        # User faints with Stockpile -> replacement clean (foe splash step 0, seismictoss step 1!).
        _case(
            'stockpile:user_faint_clears',
            [_team(facts, atk(['stockpile', 'splash', 'protect', 'tackle'], lvl=12)),
             _team(facts, snor(['splash', 'seismictoss', 'recover', 'tackle'], lvl=100))],
            _seq_script(['move:stockpile', 'move:splash', 'switch:2', 'move:splash'],
                        ['move:splash', 'move:seismictoss', 'move:splash', 'move:splash']),
        ),
    ]
    return [_pack_scenario('l4_stockpile_state', 'stockpile', cases, steps=6, repeats=max(2, repeats))]


def _g7_spitup_scenarios(facts: dict, repeats: int) -> list[dict]:
    atk = lambda moves, lvl=55, sid='aerodactyl', ab='Rock Head': _mon(facts, sid, moves, ab, level=lvl)
    snor = lambda moves, lvl=100: _mon(facts, 'snorlax', moves, 'Immunity', level=lvl)
    fast_foe = lambda moves, lvl=85: _mon(facts, 'jolteon', moves, 'Volt Absorb', level=lvl)
    ghost = _mon(facts, 'gengar', ['splash', 'protect', 'substitute', 'tackle'], 'Levitate', level=100)

    cases = [
        # 0 Stockpile -> fails in onTry.
        _case(
            'spitup:fails_at_0',
            [_team(facts, atk(['spitup', 'stockpile', 'splash', 'protect'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script(['move:spitup', 'move:splash'], ['move:splash', 'move:splash']),
        ),
        # 1 layer -> 100 BP hit, clears Stockpile, second Spit Up fails.
        _case(
            'spitup:layer_1_hit_and_clear',
            [_team(facts, atk(['stockpile', 'spitup', 'splash', 'protect'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script(['move:stockpile', 'move:spitup', 'move:spitup'], ['move:splash'] * 3),
        ),
        # 2 layers -> 200 BP hit, clears Stockpile.
        _case(
            'spitup:layer_2_hit_and_clear',
            [_team(facts, atk(['stockpile', 'spitup', 'splash', 'protect'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script(['move:stockpile', 'move:stockpile', 'move:spitup', 'move:spitup'], ['move:splash'] * 4),
        ),
        # 3 layers -> 300 BP hit, clears Stockpile.
        _case(
            'spitup:layer_3_hit_and_clear',
            [_team(facts, atk(['stockpile', 'spitup', 'splash', 'protect'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script(['move:stockpile', 'move:stockpile', 'move:stockpile', 'move:spitup', 'move:spitup'],
                        ['move:splash'] * 5),
        ),
        # Protect blocks Spit Up, onAfterMove STILL removes Stockpile!
        _case(
            'spitup:protect_still_clears',
            [_team(facts, atk(['stockpile', 'spitup', 'splash', 'protect'])),
             _team(facts, snor(['protect', 'splash', 'recover', 'tackle']))],
            _seq_script(['move:stockpile', 'move:spitup', 'move:spitup'],
                        ['move:splash', 'move:protect', 'move:splash']),
        ),
        # Ghost immunity blocks Spit Up, onAfterMove STILL removes Stockpile!
        _case(
            'spitup:ghost_immune_still_clears',
            [_team(facts, atk(['stockpile', 'spitup', 'splash', 'protect'])),
             _team(facts, ghost)],
            _seq_script(['move:stockpile', 'move:spitup', 'move:spitup'], ['move:splash'] * 3),
        ),
        # Miss still clears Stockpile via onAfterMove!
        _case(
            'spitup:miss_still_clears',
            [_team(facts, atk(['stockpile', 'spitup', 'splash', 'protect'])),
             _team(facts, fast_foe(['smokescreen', 'splash', 'recover', 'tackle']))],
            _seq_script(['move:stockpile', 'move:spitup', 'move:spitup'],
                        ['move:smokescreen', 'move:splash', 'move:splash']),
            step_force={1: {'draws.0.6': 80}},
        ),
        # Hits Substitute and clears Stockpile.
        _case(
            'spitup:substitute_hit_and_clears',
            [_team(facts, atk(['stockpile', 'spitup', 'splash', 'protect'])),
             _team(facts, fast_foe(['substitute', 'splash', 'recover', 'tackle'], lvl=90))],
            _seq_script(['move:stockpile', 'move:spitup', 'move:spitup'],
                        ['move:substitute', 'move:splash', 'move:splash']),
        ),
        # Switching out clears Stockpile so Spit Up fails on re-entry.
        _case(
            'spitup:switch_clears_before_use',
            [_team(facts, atk(['stockpile', 'spitup', 'splash', 'protect'])),
             _team(facts, snor(['splash', 'recover', 'protect', 'tackle']))],
            _seq_script(['move:stockpile', 'switch:2', 'switch:1', 'move:spitup'],
                        ['move:splash'] * 4),
        ),
        # Sleep Talk picks Spit Up (moves: ['stockpile', 'sleeptalk', 'spitup'] -> pickable ['stockpile', 'spitup'], idx 1 = spitup).
        _case(
            'spitup:sleeptalk_usable',
            [_team(facts, atk(['stockpile', 'sleeptalk', 'spitup'])),
             _team(facts, snor(['spore', 'splash', 'recover', 'tackle']))],
            _seq_script(['move:stockpile', 'move:sleeptalk', 'move:sleeptalk'],
                        ['move:spore', 'move:splash', 'move:splash']),
            force=dict(FIXED_BOTH, **LONG_SLEEP_S0, **{'sleep_talk.0': 1}),
        ),
        # Encore into Spit Up: hits once & clears Stockpile, next encored turn fails!
        _case(
            'spitup:encore_interaction',
            [_team(facts, atk(['stockpile', 'spitup', 'splash', 'protect'])),
             _team(facts, snor(['encore', 'splash', 'recover', 'tackle']))],
            _seq_script(['move:stockpile', 'move:spitup', 'move:spitup', 'move:spitup'],
                        ['move:splash', 'move:encore', 'move:splash', 'move:splash']),
        ),
    ]
    return [_pack_scenario('l4_spitup_state', 'spitup', cases, steps=6, repeats=max(2, repeats))]


def _g7_swallow_scenarios(facts: dict, repeats: int) -> list[dict]:
    # High-HP attacker: Snorlax L100 (HP 482, Spe 117) vs faster Jolteon L85 with Seismic Toss (85 dmg/hit).
    # 1 hit -> 397/482 (missing 85; 25% = 120 -> heals to full; use 2 hits -> 312/482, missing 170 -> 25% heals 120!).
    # 3 hits -> 227/482 (missing 255 -> 50% heals 241!).
    # 4 hits -> 142/482 (missing 340 -> 100% heals 340 to full!).
    user = lambda moves, lvl=100: _mon(facts, 'snorlax', moves, 'Immunity', level=lvl)
    fast_foe = lambda moves, lvl=85: _mon(facts, 'jolteon', moves, 'Volt Absorb', level=lvl)
    slow_foe = lambda moves, lvl=80: _mon(facts, 'forretress', moves, 'Sturdy', level=lvl)  # L80 Spe 101 < 117

    cases = [
        # 0 Stockpile -> fails in onTry.
        _case(
            'swallow:fails_at_0',
            [_team(facts, user(['swallow', 'stockpile', 'splash', 'protect'])),
             _team(facts, fast_foe(['seismictoss', 'splash', 'protect', 'substitute']))],
            _seq_script(['move:swallow', 'move:splash'], ['move:seismictoss', 'move:splash']),
        ),
        # Layer 1 -> heals 25% maxhp (floor(482*0.25) = 120) and clears Stockpile.
        _case(
            'swallow:heal_layer_1',
            [_team(facts, user(['stockpile', 'swallow', 'splash', 'protect'])),
             _team(facts, fast_foe(['seismictoss', 'splash', 'protect', 'substitute']))],
            _seq_script(['move:stockpile', 'move:splash', 'move:swallow', 'move:swallow'],
                        ['move:seismictoss', 'move:seismictoss', 'move:splash', 'move:splash']),
        ),
        # Layer 2 -> heals 50% maxhp (241) and clears Stockpile.
        _case(
            'swallow:heal_layer_2',
            [_team(facts, user(['stockpile', 'swallow', 'splash', 'protect'])),
             _team(facts, fast_foe(['seismictoss', 'splash', 'protect', 'substitute']))],
            _seq_script(['move:stockpile', 'move:stockpile', 'move:splash', 'move:swallow', 'move:swallow'],
                        ['move:seismictoss', 'move:seismictoss', 'move:seismictoss', 'move:splash', 'move:splash']),
        ),
        # Layer 3 -> heals 100% maxhp (to full 482) and clears Stockpile.
        _case(
            'swallow:heal_layer_3',
            [_team(facts, user(['stockpile', 'swallow', 'splash', 'protect'])),
             _team(facts, fast_foe(['seismictoss', 'splash', 'protect', 'substitute']))],
            _seq_script(['move:stockpile', 'move:stockpile', 'move:stockpile', 'move:splash', 'move:swallow', 'move:swallow'],
                        ['move:seismictoss', 'move:seismictoss', 'move:seismictoss', 'move:seismictoss', 'move:splash', 'move:splash']),
        ),
        # Full HP with Stockpile -> emits -fail ... heal AND STILL clears Stockpile!
        _case(
            'swallow:full_hp_fails_and_clears',
            [_team(facts, user(['stockpile', 'swallow', 'splash', 'protect'])),
             _team(facts, fast_foe(['protect', 'substitute', 'splash', 'tackle']))],
            _seq_script(['move:stockpile', 'move:swallow', 'move:swallow'],
                        ['move:protect', 'move:substitute', 'move:splash']),
        ),
        # Switching out clears Stockpile so Swallow fails on re-entry.
        _case(
            'swallow:switch_clears_before_use',
            [_team(facts, user(['stockpile', 'swallow', 'splash', 'protect'])),
             _team(facts, fast_foe(['seismictoss', 'splash', 'protect', 'substitute']))],
            _seq_script(['move:stockpile', 'switch:2', 'switch:1', 'move:swallow'],
                        ['move:seismictoss', 'move:splash', 'move:splash', 'move:splash']),
        ),
        # Sleep Talk calls Swallow while asleep with Stockpile -> heals and clears!
        _case(
            'swallow:sleeptalk_usable',
            [_team(facts, user(['stockpile', 'sleeptalk', 'swallow'])),
             _team(facts, fast_foe(['seismictoss', 'spore', 'splash', 'tackle']))],
            _seq_script(['move:stockpile', 'move:splash', 'move:sleeptalk', 'move:sleeptalk'],
                        ['move:seismictoss', 'move:spore', 'move:splash', 'move:splash']),
            force=dict(FIXED_BOTH, **LONG_SLEEP_S0, **{'sleep_talk.0': 1}),
        ),
        # Encore into Swallow: heals once and clears Stockpile, next encored turn fails!
        _case(
            'swallow:encore_interaction',
            [_team(facts, user(['stockpile', 'swallow', 'splash', 'protect'])),
             _team(facts, slow_foe(['seismictoss', 'encore', 'splash', 'tackle']))],
            _seq_script(['move:stockpile', 'move:swallow', 'move:swallow', 'move:swallow'],
                        ['move:seismictoss', 'move:encore', 'move:splash', 'move:splash']),
        ),
        # User faints before Swallow -> clean (foe splash step 0, seismictoss step 1!).
        _case(
            'swallow:user_faint_clears',
            [_team(facts, user(['stockpile', 'swallow', 'splash', 'protect'], lvl=12)),
             _team(facts, fast_foe(['splash', 'seismictoss', 'protect', 'substitute']))],
            _seq_script(['move:stockpile', 'move:splash', 'switch:2', 'move:splash'],
                        ['move:splash', 'move:seismictoss', 'move:splash', 'move:splash']),
        ),
    ]
    return [_pack_scenario('l4_swallow_state', 'swallow', cases, steps=7, repeats=max(2, repeats))]


# ---------------------------------------------------------------------------- public builders & runtime helpers

def build_state_scenarios(move_id: str, facts: dict, contract: list[dict] | None = None, *,
                          repeats: int = 2) -> list[dict]:
    """Authored state-mechanic scenarios for `move_id`, labeled with its group id."""
    if move_id in ('thrash', 'outrage', 'petaldance'):
        return _g4_locked_scenarios(move_id, facts, repeats)
    if move_id == 'uproar':
        return _g4_uproar_scenarios(facts, repeats)
    if move_id == 'bide':
        return _g5_bide_scenarios(facts, repeats)
    if move_id == 'rage':
        return _g5_rage_scenarios(facts, repeats)
    if move_id == 'defensecurl':
        return _g6_defensecurl_scenarios(facts, repeats)
    if move_id in ('rollout', 'iceball'):
        return _g6_rollout_iceball_scenarios(move_id, facts, repeats)
    if move_id == 'furycutter':
        return _g6_furycutter_scenarios(facts, repeats)
    if move_id == 'stockpile':
        return _g7_stockpile_scenarios(facts, repeats)
    if move_id == 'spitup':
        return _g7_spitup_scenarios(facts, repeats)
    if move_id == 'swallow':
        return _g7_swallow_scenarios(facts, repeats)
    raise KeyError(f'move not in L4 pack (G4..G7): {move_id}')


def build_scenarios(move_id: str, facts: dict, contract: list[dict], *,
                    include_standard: bool = True, lanes: int = 32, steps: int = 12,
                    state_repeats: int = 2) -> list[dict]:
    """Full scenario pack for `move_id` in ``move_proof.build_scenarios`` shape, labeled with ``group``."""
    from gpu_engine.state_proofs.l4.fail_closed import build_fail_closed_contract_scenario
    out = build_state_scenarios(move_id, facts, contract, repeats=state_repeats)
    out.extend(build_fail_closed_contract_scenario(move_id, facts, contract, repeats=state_repeats))
    if include_standard:
        std = mp.build_scenarios(move_id, facts, contract, lanes=lanes, steps=steps)
        gid = MOVE_GROUP[move_id]
        for sc in std:
            sc['group'] = gid
        out.extend(std)
    return out


def build_all_scenarios(facts: dict, contracts_by_move: dict[str, list[dict]], *,
                        include_standard: bool = True, lanes: int = 32, steps: int = 12,
                        state_repeats: int = 2) -> dict[str, list[dict]]:
    """Build scenarios for all 13 L4 moves (G4, G5, G6, G7)."""
    return {
        mid: build_scenarios(
            mid, facts, contracts_by_move[mid],
            include_standard=include_standard, lanes=lanes, steps=steps, state_repeats=state_repeats,
        )
        for mid in MOVES
    }


def random_tape(ep, scenario: dict, lane: int, step: int):
    """Like ``move_proof.random_tape``, also applying optional per-step ``step_force`` overrides."""
    body, aux = mp.random_tape(ep, scenario, lane, step)
    case = mp.lane_case(scenario, lane)
    if case and case.get('step_force') and step in case['step_force']:
        for field, value in case['step_force'][step].items():
            ep._set(body if ep._parse_field(field)[0] in body else aux, field, value)
    return body, aux


def policy_choice(scenario: dict, lane: int, step: int, side: int, snap_side: dict, moves: list[str]) -> str:
    """Like ``move_proof.policy_choice``, additionally honoring scripted ``switch:<slot>`` / ``switch:<Species>``."""
    mask = snap_side['mask']
    if not any(mask):
        return ''
    active = snap_side['active']
    bench = [k for k in range(6) if k != active]
    legal_switches = [bench[i] for i in range(5) if mask[4 + i]]
    case = mp.lane_case(scenario, lane)
    scripted = None
    if case and step in case['script']:
        scripted = case['script'][step][side]
    if scripted and scripted.startswith('switch:'):
        target_tok = scripted.split(':', 1)[1]
        if target_tok.isdigit():
            slot = int(target_tok) - 1
            if slot in legal_switches:
                return f'switch {slot + 1}'
        else:
            team = mp.lane_teams(scenario, lane)[side]
            slot = next((i for i, m in enumerate(team) if m['species'] == target_tok), None)
            if slot is not None and slot in legal_switches:
                return f'switch {slot + 1}'
    # Also support 'switch K' directly if legal
    if scripted and scripted.startswith('switch '):
        slot = int(scripted.split()[1]) - 1
        if slot in legal_switches:
            return f'switch {slot + 1}'
    return mp.policy_choice(scenario, lane, step, side, snap_side, moves)
