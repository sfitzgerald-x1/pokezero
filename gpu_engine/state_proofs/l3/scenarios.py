"""Authored state-proof scenarios for Lane L3 (G3, G9, Spite, X2) in move_proof.build_scenarios shape.

Every scenario returns dicts matching ``gpu_engine.move_proof.build_scenarios`` (``name``, ``move``, ``group``,
``lane_cases``, ``steps``, ``lanes``, ``policy``), with every lane_case carrying its ``group`` id, ``label``,
``entries``, ``teams`` (6-mon teams via ``move_proof.member`` with explicit gender and pinned level), ``force``,
``script``, and per-ask ``queue`` (``[q0, q1]`` of ``'move:<id>'`` / ``'switch:<Species>'`` / ``'move:struggle'`` / ``''``).

Pure Python: no JAX, no Node.
"""
from __future__ import annotations

from gpu_engine import move_proof as mp
from gpu_engine.state_proofs.l3.contracts import GROUPS, MOVE_GROUP, MOVES

HIT0 = {'draws.0.6': 0}
HIT1 = {'draws.1.6': 0}
NO_CRIT0 = {'draws.0.4': 15}
NO_CRIT1 = {'draws.1.4': 15}
NO_SEC0 = {'secondary.0': 99}
NO_SEC1 = {'secondary.1': 99}
BASE_FORCE = {**HIT0, **HIT1, **NO_CRIT0, **NO_CRIT1, **NO_SEC0, **NO_SEC1}
# Sleep duration = 2 + draws[s][7] (3 -> 5 turns asleep, 2 -> 4 turns asleep).
SLEEP_LONG0 = {**BASE_FORCE, 'draws.0.7': 3}
SLEEP_MED0 = {**BASE_FORCE, 'draws.0.7': 2}
SLEEP_LONG1 = {**BASE_FORCE, 'draws.1.7': 3}


def _mon(facts, sid, moves, ability=None, item='', level=None, **extra):
    s = facts['species'][sid]
    lvl = s['level'] if level is None else level
    return mp.member(facts, sid, list(moves), ability=ability, item=item, level=lvl, **extra)


def _bench_pool(facts):
    return [
        _mon(facts, 'swampert', ['surf', 'earthquake', 'protect', 'splash'], 'Torrent'),
        _mon(facts, 'skarmory', ['drillpeck', 'protect', 'splash', 'toxic'], 'Keen Eye'),
        _mon(facts, 'metagross', ['meteormash', 'earthquake', 'protect', 'splash'], 'Clear Body'),
        _mon(facts, 'starmie', ['surf', 'recover', 'protect', 'splash'], 'Natural Cure'),
        _mon(facts, 'snorlax', ['bodyslam', 'protect', 'splash', 'rest'], 'Thick Fat'),
        _mon(facts, 'blissey', ['seismictoss', 'softboiled', 'protect', 'splash'], 'Natural Cure'),
        _mon(facts, 'jolteon', ['thunderbolt', 'protect', 'splash', 'substitute'], 'Volt Absorb'),
        _mon(facts, 'claydol', ['earthquake', 'protect', 'splash', 'toxic'], 'Levitate'),
    ]


def _team(facts, lead, bench=()):
    pool = _bench_pool(facts)
    out = [lead]
    bases = {lead['species'].split('-')[0]}
    for m in list(bench) + pool:
        if len(out) == 6:
            break
        base = m['species'].split('-')[0]
        if base in bases:
            continue
        bases.add(base)
        out.append(m)
    return out[:6]


def _case(group, label, teams, q0, q1, *, entries=(), force=None, threshold=None):
    # Mirror non-switch prefix tokens into script for direct move_proof.policy_choice readability,
    # while keeping full per-ask queue for forced-switch / replacement steps.
    script = {}
    for step, (a, b) in enumerate(zip(q0, q1)):
        if (a and a.startswith('switch:')) or (b and b.startswith('switch:')):
            break
        script[step] = [a if a.startswith('move:') and a != 'move:struggle' else '',
                        b if b.startswith('move:') and b != 'move:struggle' else '']
    out = dict(
        label=label,
        group=group,
        entries=list(entries),
        teams=teams,
        force=dict(BASE_FORCE if force is None else force),
        script=script,
        queue=[list(q0), list(q1)],
    )
    if threshold is not None:
        out['threshold'] = threshold
    return out


def _scen(name, move_id, group, cases, *, steps, repeats=4):
    return dict(
        name=name,
        move=move_id,
        group=group,
        lane_cases=cases,
        steps=steps,
        lanes=len(cases) * repeats,
        policy=dict(prefer=[move_id, None], p_move=[0.0, 0.0], p_switch=[0.0, 0.0]),
    )


def choose(scenario, lane, step, side, snap_side, live_moves, ask_state):
    """Per-ask choice resolver for L3 scenarios (pure).

    Reads live_moves from the current snapshot (so Mimic/Transform slot changes are reflected),
    handles ``move:<id>``, ``move:struggle``, ``switch:<Species>``, and falls back to ``move_proof.policy_choice``.
    """
    mask = snap_side['mask']
    if not any(mask):
        return ''
    case = mp.lane_case(scenario, lane)
    q = case.get('queue') if case else None
    if not q:
        return mp.policy_choice(scenario, lane, step, side, snap_side, live_moves)
    key = (scenario['name'], lane, side)
    idx = ask_state.get(key, 0)
    ask_state[key] = idx + 1
    seq = q[side]
    if idx >= len(seq) or not seq[idx]:
        return mp.policy_choice(scenario, lane, step, side, snap_side, live_moves)
    tok = seq[idx]
    active = snap_side['active']
    bench = [k for k in range(6) if k != active]
    if tok == 'move:struggle':
        if mask[0]:
            return 'move 1'
        for i in range(4):
            if mask[i]:
                return f'move {i + 1}'
    elif tok.startswith('move:'):
        mid = tok[5:]
        if mid in live_moves:
            slot = live_moves.index(mid)
            if mask[slot]:
                return f'move {slot + 1}'
        # If the active was forced into Struggle (only slot 0 legal) or cannot pick the disabled move,
        # let callers record a deviation if they wrap choose(); fall back to first legal move/switch.
    elif tok.startswith('switch:'):
        sp = tok[7:]
        team = mp.lane_teams(scenario, lane)[side]
        slot = next((i for i, m in enumerate(team) if m['species'] == sp), None)
        if slot is not None and slot in bench and mask[4 + bench.index(slot)]:
            return f'switch {slot + 1}'
    return mp.policy_choice(scenario, lane, step, side, snap_side, live_moves)


# ---------------------------------------------------------------------------------------------------- G3: Taunt

def _taunt_scenarios(facts, repeats=4):
    g = 'G3'
    fast = lambda extra=(): _mon(facts, 'aerodactyl', ['taunt', 'splash', 'protect'] + list(extra) + (['rockslide'] if not extra else []), 'Rock Head')
    slow_user = _mon(facts, 'umbreon', ['taunt', 'splash', 'protect', 'moonlight'], 'Synchronize')
    bliss = lambda moves=('toxic', 'seismictoss', 'softboiled', 'protect'), item='': _mon(facts, 'blissey', moves, 'Natural Cure', item)
    starmie = _mon(facts, 'starmie', ['recover', 'surf', 'toxic', 'splash'], 'Natural Cure')
    snor = _mon(facts, 'snorlax', ['bodyslam', 'protect', 'splash', 'rest'], 'Thick Fat')
    low_bliss = _mon(facts, 'blissey', ['toxic', 'seismictoss', 'softboiled', 'protect'], 'Natural Cure', level=15)

    core = [
        _case(g, 'taunt:faster_blocks_status_repeat_fail_and_expires',
              [_team(facts, fast()), _team(facts, bliss())],
              ['move:taunt', 'move:taunt', 'move:splash', 'move:splash'],
              ['move:toxic', 'move:seismictoss', 'move:toxic', 'move:splash'],
              entries=['volatile:taunt', 'state:has-volatile:taunt']),
        _case(g, 'taunt:slower_duration_and_expiry',
              [_team(facts, slow_user), _team(facts, starmie)],
              ['move:taunt', 'move:splash', 'move:splash'],
              ['move:recover', 'move:surf', 'move:recover'],
              entries=['volatile:taunt']),
        _case(g, 'taunt:switch_ends',
              [_team(facts, fast()), _team(facts, bliss(), [snor])],
              ['move:taunt', 'move:splash', 'move:splash', 'move:splash'],
              ['move:toxic', 'switch:Snorlax', 'switch:Blissey', 'move:toxic'],
              entries=['volatile:taunt']),
        _case(g, 'taunt:faint_ends',
              [_team(facts, _mon(facts, 'aerodactyl', ['taunt', 'earthquake', 'splash', 'protect'], 'Rock Head')),
               _team(facts, low_bliss, [snor])],
              ['move:taunt', 'move:earthquake', 'move:splash'],
              ['move:toxic', 'move:seismictoss', 'switch:Snorlax', 'move:splash'],
              entries=['volatile:taunt']),
    ]

    inter = [
        _case(g, 'taunt:all_status_forces_struggle',
              [_team(facts, fast()), _team(facts, bliss(('toxic', 'softboiled', 'protect', 'splash')))],
              ['move:taunt', 'move:splash', 'move:splash'],
              ['move:toxic', 'move:struggle', 'move:toxic'],
              entries=['volatile:taunt', 'interaction:struggle']),
        _case(g, 'taunt:bypass_substitute',
              [_team(facts, slow_user), _team(facts, _mon(facts, 'jolteon', ['substitute', 'thunderbolt', 'toxic', 'splash'], 'Volt Absorb'))],
              ['move:splash', 'move:taunt', 'move:splash'],
              ['move:substitute', 'move:thunderbolt', 'move:thunderbolt'],
              entries=['volatile:substitute']),
        _case(g, 'taunt:blocked_by_protect',
              [_team(facts, fast()), _team(facts, bliss())],
              ['move:taunt', 'move:splash'],
              ['move:protect', 'move:toxic'],
              entries=['volatile:protect']),
        _case(g, 'taunt:choice_band_status_to_struggle',
              [_team(facts, fast()), _team(facts, bliss(('toxic', 'seismictoss', 'softboiled', 'splash'), item='Choice Band'))],
              ['move:splash', 'move:taunt', 'move:splash'],
              ['move:toxic', 'move:toxic', 'move:struggle'],
              entries=['interaction:choiceband', 'interaction:struggle']),
        _case(g, 'taunt:encore_status_to_struggle',
              [_team(facts, _mon(facts, 'alakazam', ['taunt', 'encore', 'splash', 'protect'], 'Synchronize')),
               _team(facts, bliss())],
              ['move:splash', 'move:encore', 'move:taunt', 'move:splash'],
              ['move:toxic', 'move:seismictoss', 'move:toxic', 'move:struggle'],
              entries=['interaction:encore', 'interaction:struggle']),
        _case(g, 'taunt:sleep_talk_blocked',
              [_team(facts, _mon(facts, 'crobat', ['taunt', 'spore', 'splash', 'protect'], 'Inner Focus')),
               _team(facts, _mon(facts, 'snorlax', ['sleeptalk', 'bodyslam', 'splash', 'protect'], 'Thick Fat'))],
              ['move:spore', 'move:taunt', 'move:splash'],
              ['move:splash', 'move:sleeptalk', 'move:bodyslam'],
              force=SLEEP_LONG0, entries=['interaction:sleeptalk']),
        _case(g, 'taunt:baton_pass_blocked_when_faster',
              [_team(facts, _mon(facts, 'ninjask', ['taunt', 'splash', 'protect', 'aerialace'], 'Speed Boost')),
               _team(facts, _mon(facts, 'jolteon', ['batonpass', 'thunderbolt', 'splash', 'protect'], 'Volt Absorb'), [snor])],
              ['move:taunt', 'move:splash'],
              ['move:batonpass', 'move:thunderbolt'],
              entries=['interaction:batonpass']),
        _case(g, 'taunt:baton_pass_faster_taunts_recipient',
              [_team(facts, slow_user),
               _team(facts, _mon(facts, 'jolteon', ['batonpass', 'thunderbolt', 'splash', 'protect'], 'Volt Absorb'), [bliss()])],
              ['move:taunt', 'move:splash'],
              ['move:batonpass', 'switch:Blissey', 'move:seismictoss'],
              entries=['interaction:batonpass']),
        _case(g, 'taunt:pressure_2pp',
              [_team(facts, fast()), _team(facts, _mon(facts, 'zapdos', ['thunderbolt', 'toxic', 'protect', 'splash'], 'Pressure'))],
              ['move:taunt', 'move:splash'],
              ['move:toxic', 'move:thunderbolt'],
              entries=['ability:pressure:defender']),
        _case(g, 'taunt:sand_veil_hit',
              [_team(facts, _mon(facts, 'tyranitar', ['taunt', 'splash', 'protect', 'rockslide'], 'Sand Stream')),
               _team(facts, _mon(facts, 'sandslash', ['earthquake', 'toxic', 'protect', 'splash'], 'Sand Veil'))],
              ['move:taunt', 'move:splash'],
              ['move:toxic', 'move:earthquake'],
              force={**BASE_FORCE, 'draws.0.6': 79}, entries=['ability:sandveil:defender']),
        _case(g, 'taunt:sand_veil_miss',
              [_team(facts, _mon(facts, 'tyranitar', ['taunt', 'splash', 'protect', 'rockslide'], 'Sand Stream')),
               _team(facts, _mon(facts, 'sandslash', ['earthquake', 'toxic', 'protect', 'splash'], 'Sand Veil'))],
              ['move:taunt', 'move:splash'],
              ['move:toxic', 'move:toxic'],
              force={**BASE_FORCE, 'draws.0.6': 80}, entries=['ability:sandveil:defender']),
    ]
    return [
        _scen('g3_taunt_core', 'taunt', g, core, steps=6, repeats=repeats),
        _scen('g3_taunt_interactions', 'taunt', g, inter, steps=6, repeats=repeats),
    ]


# ---------------------------------------------------------------------------------------------------- G3: Torment

def _torment_scenarios(facts, repeats=4):
    g = 'G3'
    fast = _mon(facts, 'aerodactyl', ['torment', 'splash', 'protect', 'earthquake'], 'Rock Head')
    slow_user = _mon(facts, 'umbreon', ['torment', 'splash', 'protect', 'moonlight'], 'Synchronize')
    bliss = lambda moves=('seismictoss', 'toxic', 'softboiled', 'splash'), item='': _mon(facts, 'blissey', moves, 'Natural Cure', item)
    snor = _mon(facts, 'snorlax', ['bodyslam', 'protect', 'splash', 'rest'], 'Thick Fat')
    low_bliss = _mon(facts, 'blissey', ['seismictoss', 'toxic', 'softboiled', 'splash'], 'Natural Cure', level=15)

    core = [
        _case(g, 'torment:alternating_mask_and_repeat_fail',
              [_team(facts, fast), _team(facts, bliss())],
              ['move:torment', 'move:torment', 'move:splash', 'move:splash'],
              ['move:seismictoss', 'move:toxic', 'move:seismictoss', 'move:toxic'],
              entries=['volatile:torment', 'state:has-volatile:torment']),
        _case(g, 'torment:switch_ends',
              [_team(facts, fast), _team(facts, bliss(), [snor])],
              ['move:torment', 'move:splash', 'move:splash', 'move:splash'],
              ['move:seismictoss', 'switch:Snorlax', 'switch:Blissey', 'move:seismictoss'],
              entries=['volatile:torment']),
        _case(g, 'torment:faint_ends',
              [_team(facts, fast), _team(facts, low_bliss, [snor])],
              ['move:torment', 'move:earthquake', 'move:splash'],
              ['move:seismictoss', 'move:toxic', 'switch:Snorlax', 'move:splash'],
              entries=['volatile:torment']),
        _case(g, 'torment:baton_pass_no_copy',
              [_team(facts, _mon(facts, 'ninjask', ['torment', 'splash', 'protect', 'aerialace'], 'Speed Boost')),
               _team(facts, _mon(facts, 'jolteon', ['batonpass', 'thunderbolt', 'splash', 'protect'], 'Volt Absorb'), [bliss()])],
              ['move:torment', 'move:splash', 'move:splash'],
              ['move:batonpass', 'switch:Blissey', 'move:seismictoss', 'move:seismictoss'],
              entries=['interaction:batonpass']),
    ]

    inter = [
        _case(g, 'torment:choice_band_struggle_cycle',
              [_team(facts, fast), _team(facts, bliss(('seismictoss', 'toxic', 'softboiled', 'splash'), item='Choice Band'))],
              ['move:torment', 'move:splash', 'move:splash', 'move:splash'],
              ['move:seismictoss', 'move:struggle', 'move:seismictoss', 'move:struggle'],
              entries=['interaction:choiceband', 'interaction:struggle']),
        _case(g, 'torment:encore_struggle_cycle',
              [_team(facts, _mon(facts, 'alakazam', ['torment', 'encore', 'splash', 'protect'], 'Synchronize')),
               _team(facts, bliss())],
              ['move:torment', 'move:encore', 'move:splash', 'move:splash'],
              ['move:seismictoss', 'move:toxic', 'move:struggle', 'move:seismictoss'],
              entries=['interaction:encore', 'interaction:struggle']),
        _case(g, 'torment:sleep_talk_disables_caller_not_called',
              [_team(facts, _mon(facts, 'crobat', ['torment', 'spore', 'splash', 'protect'], 'Inner Focus')),
               _team(facts, _mon(facts, 'snorlax', ['sleeptalk', 'surf', 'splash', 'protect'], 'Thick Fat'))],
              ['move:spore', 'move:torment', 'move:splash'],
              ['move:splash', 'move:sleeptalk', 'move:surf'],
              force=SLEEP_LONG0, entries=['interaction:sleeptalk', 'a3:last_move']),
        _case(g, 'torment:bypass_substitute',
              [_team(facts, slow_user), _team(facts, _mon(facts, 'jolteon', ['substitute', 'thunderbolt', 'splash', 'protect'], 'Volt Absorb'))],
              ['move:splash', 'move:torment', 'move:splash'],
              ['move:substitute', 'move:thunderbolt', 'move:splash'],
              entries=['volatile:substitute']),
        _case(g, 'torment:blocked_by_protect',
              [_team(facts, fast), _team(facts, bliss())],
              ['move:torment', 'move:splash'],
              ['move:protect', 'move:seismictoss'],
              entries=['volatile:protect']),
        _case(g, 'torment:pressure_2pp',
              [_team(facts, fast), _team(facts, _mon(facts, 'zapdos', ['thunderbolt', 'toxic', 'protect', 'splash'], 'Pressure'))],
              ['move:torment', 'move:splash'],
              ['move:thunderbolt', 'move:toxic'],
              entries=['ability:pressure:defender']),
        _case(g, 'torment:sand_veil_hit',
              [_team(facts, _mon(facts, 'tyranitar', ['torment', 'splash', 'protect', 'rockslide'], 'Sand Stream')),
               _team(facts, _mon(facts, 'sandslash', ['earthquake', 'toxic', 'protect', 'splash'], 'Sand Veil'))],
              ['move:torment', 'move:splash'],
              ['move:earthquake', 'move:toxic'],
              force={**BASE_FORCE, 'draws.0.6': 79}, entries=['ability:sandveil:defender']),
        _case(g, 'torment:sand_veil_miss',
              [_team(facts, _mon(facts, 'tyranitar', ['torment', 'splash', 'protect', 'rockslide'], 'Sand Stream')),
               _team(facts, _mon(facts, 'sandslash', ['earthquake', 'toxic', 'protect', 'splash'], 'Sand Veil'))],
              ['move:torment', 'move:splash'],
              ['move:earthquake', 'move:earthquake'],
              force={**BASE_FORCE, 'draws.0.6': 80}, entries=['ability:sandveil:defender']),
    ]
    return [
        _scen('g3_torment_core', 'torment', g, core, steps=6, repeats=repeats),
        _scen('g3_torment_interactions', 'torment', g, inter, steps=6, repeats=repeats),
    ]


# ---------------------------------------------------------------------------------------------------- G3: Disable

def _disable_scenarios(facts, repeats=6):
    g = 'G3'
    fast = _mon(facts, 'alakazam', ['disable', 'splash', 'protect', 'recover'], 'Synchronize')
    slow_user = _mon(facts, 'umbreon', ['disable', 'splash', 'protect', 'moonlight'], 'Synchronize')
    bliss = lambda moves=('seismictoss', 'toxic', 'softboiled', 'splash'), item='': _mon(facts, 'blissey', moves, 'Natural Cure', item)
    starmie = _mon(facts, 'starmie', ['surf', 'recover', 'toxic', 'splash'], 'Natural Cure')
    snor = _mon(facts, 'snorlax', ['bodyslam', 'protect', 'splash', 'rest'], 'Thick Fat')
    low_bliss = _mon(facts, 'blissey', ['seismictoss', 'toxic', 'softboiled', 'splash'], 'Natural Cure', level=15)

    core = [
        _case(g, 'disable:fail_no_last_move',
              [_team(facts, fast), _team(facts, bliss())],
              ['move:disable', 'move:splash'],
              ['move:seismictoss', 'move:splash'],
              entries=['fail:no_last_move']),
        _case(g, 'disable:faster_blocks_before_move_repeat_fail_and_expires',
              [_team(facts, fast), _team(facts, bliss())],
              ['move:splash', 'move:disable', 'move:disable', 'move:splash', 'move:splash', 'move:splash', 'move:splash', 'move:splash', 'move:splash'],
              ['move:seismictoss', 'move:seismictoss', 'move:toxic', 'move:splash', 'move:splash', 'move:splash', 'move:splash', 'move:splash', 'move:seismictoss'],
              entries=['volatile:disable', 'state:has-volatile:disable']),
        _case(g, 'disable:slower_plus1_duration_and_expires',
              [_team(facts, slow_user), _team(facts, starmie)],
              ['move:disable', 'move:splash', 'move:splash', 'move:splash', 'move:splash', 'move:splash', 'move:splash', 'move:splash'],
              ['move:toxic', 'move:splash', 'move:splash', 'move:splash', 'move:splash', 'move:splash', 'move:splash', 'move:toxic'],
              entries=['volatile:disable']),
        _case(g, 'disable:switch_ends',
              [_team(facts, fast), _team(facts, bliss(), [snor])],
              ['move:splash', 'move:disable', 'move:splash', 'move:splash', 'move:splash'],
              ['move:seismictoss', 'move:toxic', 'switch:Snorlax', 'switch:Blissey', 'move:seismictoss'],
              entries=['volatile:disable']),
        _case(g, 'disable:faint_ends',
              [_team(facts, _mon(facts, 'aerodactyl', ['disable', 'earthquake', 'splash', 'protect'], 'Rock Head')),
               _team(facts, low_bliss, [snor])],
              ['move:splash', 'move:disable', 'move:earthquake', 'move:splash'],
              ['move:seismictoss', 'move:toxic', 'move:splash', 'switch:Snorlax', 'move:splash'],
              entries=['volatile:disable']),
        _case(g, 'disable:baton_pass_no_copy',
              [_team(facts, _mon(facts, 'ninjask', ['disable', 'splash', 'protect', 'aerialace'], 'Speed Boost')),
               _team(facts, _mon(facts, 'jolteon', ['thunderbolt', 'batonpass', 'splash', 'protect'], 'Volt Absorb'), [bliss()])],
              ['move:splash', 'move:disable', 'move:splash', 'move:splash'],
              ['move:thunderbolt', 'move:splash', 'move:batonpass', 'switch:Blissey', 'move:seismictoss'],
              entries=['interaction:batonpass']),
        _case(g, 'disable:fail_zero_pp',
              [_team(facts, _mon(facts, 'suicune', ['disable', 'recover', 'splash', 'protect'], 'Pressure')),
               _team(facts, _mon(facts, 'blissey', ['hydropump', 'splash', 'softboiled', 'protect'], 'Natural Cure', level=40))],
              ['move:splash', 'move:splash', 'move:splash', 'move:splash', 'move:disable'],
              ['move:hydropump', 'move:hydropump', 'move:hydropump', 'move:hydropump', 'move:splash'],
              entries=['fail:zero_pp']),
    ]

    inter = [
        _case(g, 'disable:choice_band_to_struggle_and_fail_on_struggle',
              [_team(facts, _mon(facts, 'umbreon', ['disable', 'splash', 'protect', 'moonlight'], 'Synchronize')),
               _team(facts, _mon(facts, 'starmie', ['surf', 'recover', 'toxic', 'splash'], 'Natural Cure', item='Choice Band'))],
              ['move:disable', 'move:splash', 'move:disable'],
              ['move:surf', 'move:struggle', 'move:struggle'],
              entries=['interaction:choiceband', 'interaction:struggle', 'fail:struggle']),
        _case(g, 'disable:encore_to_struggle',
              [_team(facts, _mon(facts, 'alakazam', ['disable', 'encore', 'splash', 'protect'], 'Synchronize')),
               _team(facts, bliss())],
              ['move:splash', 'move:encore', 'move:disable', 'move:splash'],
              ['move:seismictoss', 'move:toxic', 'move:seismictoss', 'move:struggle'],
              entries=['interaction:encore', 'interaction:struggle']),
        _case(g, 'disable:sleep_talk_disables_caller_not_called',
              [_team(facts, _mon(facts, 'crobat', ['disable', 'spore', 'splash', 'protect'], 'Inner Focus')),
               _team(facts, _mon(facts, 'snorlax', ['sleeptalk', 'surf', 'splash', 'protect'], 'Thick Fat'))],
              ['move:spore', 'move:splash', 'move:disable', 'move:splash'],
              ['move:splash', 'move:sleeptalk', 'move:sleeptalk', 'move:surf'],
              force=SLEEP_LONG0, entries=['interaction:sleeptalk', 'a3:last_move']),
        _case(g, 'disable:sleep_talk_calls_disabled_move',
              [_team(facts, _mon(facts, 'crobat', ['disable', 'spore', 'splash', 'protect'], 'Inner Focus')),
               _team(facts, _mon(facts, 'snorlax', ['sleeptalk', 'surf'], 'Thick Fat'))],
              ['move:splash', 'move:disable', 'move:spore', 'move:splash'],
              ['move:surf', 'move:surf', 'move:sleeptalk', 'move:sleeptalk'],
              force=SLEEP_LONG0, entries=['interaction:sleeptalk']),
        _case(g, 'disable:bypass_substitute',
              [_team(facts, slow_user), _team(facts, _mon(facts, 'jolteon', ['substitute', 'thunderbolt', 'splash', 'protect'], 'Volt Absorb'))],
              ['move:splash', 'move:disable', 'move:splash'],
              ['move:substitute', 'move:thunderbolt', 'move:thunderbolt'],
              entries=['volatile:substitute']),
        _case(g, 'disable:blocked_by_protect',
              [_team(facts, fast), _team(facts, bliss())],
              ['move:splash', 'move:disable'],
              ['move:seismictoss', 'move:protect'],
              entries=['volatile:protect']),
        _case(g, 'disable:pressure_2pp',
              [_team(facts, fast), _team(facts, _mon(facts, 'zapdos', ['thunderbolt', 'toxic', 'protect', 'splash'], 'Pressure'))],
              ['move:splash', 'move:disable'],
              ['move:toxic', 'move:splash'],
              entries=['ability:pressure:defender']),
        _case(g, 'disable:accuracy<55',
              [_team(facts, fast), _team(facts, bliss())],
              ['move:splash', 'move:disable'],
              ['move:seismictoss', 'move:splash'],
              force={**BASE_FORCE, 'draws.0.6': 54},
              threshold=dict(label='accuracy<55', field='draws.0.6', value=54, expect='hit')),
        _case(g, 'disable:accuracy>=55',
              [_team(facts, fast), _team(facts, bliss())],
              ['move:splash', 'move:disable'],
              ['move:seismictoss', 'move:splash'],
              force={**BASE_FORCE, 'draws.0.6': 55},
              threshold=dict(label='accuracy>=55', field='draws.0.6', value=55, expect='miss')),
        _case(g, 'disable:compoundeyes_hit_70',
              [_team(facts, _mon(facts, 'butterfree', ['disable', 'splash', 'protect', 'stunspore'], 'Compound Eyes')),
               _team(facts, bliss())],
              ['move:splash', 'move:disable'],
              ['move:seismictoss', 'move:splash'],
              force={**BASE_FORCE, 'draws.0.6': 70}, entries=['ability:compoundeyes:attacker']),
        _case(g, 'disable:compoundeyes_miss_71',
              [_team(facts, _mon(facts, 'butterfree', ['disable', 'splash', 'protect', 'stunspore'], 'Compound Eyes')),
               _team(facts, bliss())],
              ['move:splash', 'move:disable'],
              ['move:seismictoss', 'move:splash'],
              force={**BASE_FORCE, 'draws.0.6': 71}, entries=['ability:compoundeyes:attacker']),
        _case(g, 'disable:hustle_hit_43',
              [_team(facts, _mon(facts, 'delibird', ['disable', 'splash', 'protect', 'icebeam'], 'Hustle')),
               _team(facts, bliss())],
              ['move:splash', 'move:disable'],
              ['move:seismictoss', 'move:splash'],
              force={**BASE_FORCE, 'draws.0.6': 43}, entries=['ability:hustle:attacker']),
        _case(g, 'disable:hustle_miss_44',
              [_team(facts, _mon(facts, 'delibird', ['disable', 'splash', 'protect', 'icebeam'], 'Hustle')),
               _team(facts, bliss())],
              ['move:splash', 'move:disable'],
              ['move:seismictoss', 'move:splash'],
              force={**BASE_FORCE, 'draws.0.6': 44}, entries=['ability:hustle:attacker']),
        _case(g, 'disable:sand_veil_hit_43',
              [_team(facts, _mon(facts, 'tyranitar', ['disable', 'splash', 'protect', 'rockslide'], 'Sand Stream')),
               _team(facts, _mon(facts, 'sandslash', ['earthquake', 'toxic', 'protect', 'splash'], 'Sand Veil'))],
              ['move:disable', 'move:splash'],
              ['move:toxic', 'move:splash'],
              force={**BASE_FORCE, 'draws.0.6': 43}, entries=['ability:sandveil:defender']),
        _case(g, 'disable:sand_veil_miss_44',
              [_team(facts, _mon(facts, 'tyranitar', ['disable', 'splash', 'protect', 'rockslide'], 'Sand Stream')),
               _team(facts, _mon(facts, 'sandslash', ['earthquake', 'toxic', 'protect', 'splash'], 'Sand Veil'))],
              ['move:disable', 'move:splash'],
              ['move:toxic', 'move:splash'],
              force={**BASE_FORCE, 'draws.0.6': 44}, entries=['ability:sandveil:defender']),
    ]
    return [
        _scen('g3_disable_core', 'disable', g, core, steps=9, repeats=repeats),
        _scen('g3_disable_interactions', 'disable', g, inter, steps=6, repeats=repeats),
    ]


# ---------------------------------------------------------------------------------------------------- G3: Imprison

def _imprison_scenarios(facts, repeats=4):
    g = 'G3'
    ala = lambda moves=('imprison', 'psychic', 'recover', 'splash'): _mon(facts, 'alakazam', moves, 'Synchronize')
    garde = lambda moves=('psychic', 'recover', 'thunderbolt', 'splash'), item='': _mon(facts, 'claydol', moves, 'Levitate', item)
    snor = _mon(facts, 'snorlax', ['bodyslam', 'protect', 'rest', 'earthquake'], 'Thick Fat')
    espeon = _mon(facts, 'espeon', ['psychic', 'recover', 'calmmind', 'protect'], 'Synchronize')

    core = [
        _case(g, 'imprison:fail_no_shared_move',
              [_team(facts, ala(('imprison', 'psychic', 'recover', 'calmmind'))),
               _team(facts, snor)],
              ['move:imprison', 'move:splash'],
              ['move:rest', 'move:bodyslam'],
              entries=['fail:no_shared_move']),
        _case(g, 'imprison:faster_blocks_shared_repeat_fail_and_unshared_works',
              [_team(facts, ala(('imprison', 'psychic', 'recover', 'calmmind'))),
               _team(facts, garde(('psychic', 'recover', 'thunderbolt', 'protect')))],
              ['move:imprison', 'move:imprison', 'move:calmmind', 'move:calmmind', 'move:calmmind', 'move:calmmind'],
              ['move:psychic', 'move:thunderbolt', 'move:thunderbolt', 'move:protect', 'move:thunderbolt', 'move:thunderbolt'],
              entries=['volatile:imprison', 'state:has-volatile:imprison']),
        _case(g, 'imprison:all_shared_forces_struggle',
              [_team(facts, ala(('imprison', 'psychic', 'recover', 'calmmind'))),
               _team(facts, garde(('imprison', 'psychic', 'recover', 'calmmind')))],
              ['move:imprison', 'move:calmmind', 'move:calmmind', 'move:calmmind', 'move:calmmind', 'move:calmmind'],
              ['move:psychic', 'move:psychic', 'move:psychic', 'move:psychic', 'move:psychic', 'move:psychic'],
              entries=['volatile:imprison', 'interaction:struggle']),
        _case(g, 'imprison:user_switch_ends',
              [_team(facts, ala(('imprison', 'psychic', 'recover', 'calmmind')), [snor]),
               _team(facts, garde(('psychic', 'recover', 'thunderbolt', 'protect')))],
              ['move:imprison', 'switch:Snorlax', 'move:protect', 'move:rest', 'move:bodyslam', 'move:bodyslam'],
              ['move:psychic', 'move:thunderbolt', 'move:psychic', 'move:psychic', 'move:psychic', 'move:psychic'],
              entries=['volatile:imprison']),
        _case(g, 'imprison:user_faint_ends',
              [_team(facts, _mon(facts, 'alakazam', ['imprison', 'psychic', 'recover', 'calmmind'], 'Synchronize', level=15), [snor]),
               _team(facts, garde(('psychic', 'recover', 'thunderbolt', 'protect')))],
              ['move:imprison', 'move:calmmind', 'switch:Snorlax', 'move:protect', 'move:bodyslam', 'move:bodyslam'],
              ['move:thunderbolt', 'move:thunderbolt', 'move:psychic', 'move:psychic', 'move:psychic', 'move:psychic'],
              entries=['volatile:imprison']),
        _case(g, 'imprison:persists_across_foe_switch',
              [_team(facts, ala(('imprison', 'psychic', 'recover', 'calmmind'))),
               _team(facts, garde(('psychic', 'recover', 'thunderbolt', 'protect')),
                     [_mon(facts, 'blissey', ['imprison', 'psychic', 'recover', 'calmmind'], 'Natural Cure')])],
              ['move:imprison', 'move:calmmind', 'move:calmmind'],
              ['move:thunderbolt', 'switch:Blissey', 'move:psychic'],
              entries=['volatile:imprison', 'interaction:struggle']),
    ]

    inter = [
        _case(g, 'imprison:baton_pass_no_copy',
              [_team(facts, ala(('imprison', 'psychic', 'batonpass', 'calmmind')), [snor]),
               _team(facts, garde(('psychic', 'recover', 'thunderbolt', 'protect')))],
              ['move:imprison', 'move:batonpass', 'switch:Snorlax', 'move:protect'],
              ['move:psychic', 'move:thunderbolt', 'move:psychic'],
              entries=['interaction:batonpass']),
        _case(g, 'imprison:choice_band_shared_to_struggle',
              [_team(facts, _mon(facts, 'umbreon', ['imprison', 'psychic', 'recover', 'splash'], 'Synchronize')),
               _team(facts, _mon(facts, 'starmie', ['psychic', 'recover', 'thunderbolt', 'protect'], 'Natural Cure', item='Choice Band'))],
              ['move:imprison', 'move:splash', 'move:splash', 'move:splash', 'move:splash', 'move:splash'],
              ['move:psychic', 'move:psychic', 'move:psychic', 'move:psychic', 'move:psychic', 'move:psychic'],
              entries=['interaction:choiceband', 'interaction:struggle']),
        _case(g, 'imprison:encore_shared_to_struggle',
              [_team(facts, _mon(facts, 'alakazam', ['imprison', 'encore', 'psychic', 'splash'], 'Synchronize')),
               _team(facts, garde(('psychic', 'recover', 'thunderbolt', 'protect')))],
              ['move:splash', 'move:encore', 'move:imprison', 'move:splash', 'move:splash', 'move:splash'],
              ['move:psychic', 'move:thunderbolt', 'move:psychic', 'move:psychic', 'move:thunderbolt', 'move:thunderbolt'],
              entries=['interaction:encore', 'interaction:struggle']),
        _case(g, 'imprison:sleep_talk_calls_imprisoned_move',
              [_team(facts, _mon(facts, 'crobat', ['imprison', 'spore', 'surf', 'splash'], 'Inner Focus')),
               _team(facts, _mon(facts, 'snorlax', ['sleeptalk', 'surf'], 'Thick Fat'))],
              ['move:spore', 'move:imprison', 'move:splash', 'move:splash', 'move:splash', 'move:splash'],
              ['move:splash', 'move:sleeptalk', 'move:sleeptalk', 'move:sleeptalk', 'move:sleeptalk', 'move:sleeptalk'],
              force=SLEEP_LONG0, entries=['interaction:sleeptalk']),
        _case(g, 'imprison:foe_behind_substitute',
              [_team(facts, _mon(facts, 'umbreon', ['imprison', 'thunderbolt', 'splash', 'moonlight'], 'Synchronize')),
               _team(facts, _mon(facts, 'jolteon', ['substitute', 'thunderbolt', 'protect', 'splash'], 'Volt Absorb'))],
              ['move:splash', 'move:imprison', 'move:splash', 'move:splash', 'move:splash', 'move:splash'],
              ['move:substitute', 'move:protect', 'move:substitute', 'move:protect', 'move:substitute', 'move:protect'],
              entries=['volatile:substitute']),
    ]
    return [
        _scen('g3_imprison_core', 'imprison', g, core, steps=6, repeats=repeats),
        _scen('g3_imprison_interactions', 'imprison', g, inter, steps=6, repeats=repeats),
    ]


# ---------------------------------------------------------------------------------------------------- G9: Nightmare

def _nightmare_scenarios(facts, repeats=4):
    g = 'G9'
    geng = _mon(facts, 'gengar', ['spore', 'nightmare', 'splash', 'protect'], 'Levitate')
    snor = _mon(facts, 'snorlax', ['splash', 'bodyslam', 'protect', 'rest'], 'Thick Fat')
    bliss = _mon(facts, 'blissey', ['splash', 'seismictoss', 'protect', 'softboiled'], 'Natural Cure')

    core = [
        _case(g, 'nightmare:fail_awake',
              [_team(facts, geng), _team(facts, snor)],
              ['move:nightmare', 'move:splash'],
              ['move:splash', 'move:splash'],
              entries=['fail:awake']),
        _case(g, 'nightmare:apply_residual_repeat_fail_and_wake_ends',
              [_team(facts, geng), _team(facts, snor)],
              ['move:spore', 'move:nightmare', 'move:nightmare', 'move:splash', 'move:splash'],
              ['move:splash', 'move:splash', 'move:splash', 'move:splash', 'move:splash'],
              force=SLEEP_MED0, entries=['volatile:nightmare', 'state:has-volatile:nightmare']),
        _case(g, 'nightmare:switch_ends',
              [_team(facts, geng), _team(facts, snor, [bliss])],
              ['move:spore', 'move:nightmare', 'move:splash', 'move:splash', 'move:splash'],
              ['move:splash', 'move:splash', 'switch:Blissey', 'switch:Snorlax', 'move:splash'],
              force=SLEEP_LONG0, entries=['volatile:nightmare']),
        _case(g, 'nightmare:faint_by_residual',
              [_team(facts, _mon(facts, 'gengar', ['spore', 'nightmare', 'seismictoss', 'splash'], 'Levitate')),
               _team(facts, _mon(facts, 'snorlax', ['splash', 'bodyslam', 'protect', 'rest'], 'Thick Fat', level=35), [bliss])],
              ['move:spore', 'move:nightmare', 'move:seismictoss', 'move:splash', 'move:splash', 'move:splash'],
              ['move:splash', 'move:splash', 'move:splash', 'move:splash', 'switch:Blissey', 'move:splash'],
              force=SLEEP_LONG0, entries=['volatile:nightmare']),
    ]

    inter = [
        _case(g, 'nightmare:blocked_by_substitute',
              [_team(facts, _mon(facts, 'umbreon', ['nightmare', 'splash', 'protect', 'moonlight'], 'Synchronize')),
               _team(facts, _mon(facts, 'jolteon', ['substitute', 'rest', 'splash', 'protect'], 'Volt Absorb'))],
              ['move:splash', 'move:splash', 'move:nightmare'],
              ['move:substitute', 'move:rest', 'move:splash'],
              entries=['volatile:substitute']),
        _case(g, 'nightmare:blocked_by_protect',
              [_team(facts, geng), _team(facts, snor)],
              ['move:nightmare', 'move:splash'],
              ['move:protect', 'move:splash'],
              entries=['volatile:protect']),
        _case(g, 'nightmare:sleep_talk_takes_residual',
              [_team(facts, geng),
               _team(facts, _mon(facts, 'snorlax', ['sleeptalk', 'splash'], 'Thick Fat'))],
              ['move:spore', 'move:nightmare', 'move:splash', 'move:splash'],
              ['move:splash', 'move:sleeptalk', 'move:sleeptalk', 'move:sleeptalk'],
              force=SLEEP_LONG0, entries=['interaction:sleeptalk']),
        _case(g, 'nightmare:baton_pass_via_sleeptalk_no_copy',
              [_team(facts, geng),
               _team(facts, _mon(facts, 'snorlax', ['sleeptalk', 'batonpass'], 'Thick Fat'), [bliss])],
              ['move:spore', 'move:nightmare', 'move:splash', 'move:splash'],
              ['move:splash', 'move:splash', 'move:sleeptalk', 'switch:Blissey', 'move:splash'],
              force=SLEEP_LONG0, entries=['interaction:batonpass', 'interaction:sleeptalk']),
        _case(g, 'nightmare:pressure_2pp',
              [_team(facts, geng),
               _team(facts, _mon(facts, 'zapdos', ['splash', 'thunderbolt', 'protect', 'toxic'], 'Pressure'))],
              ['move:spore', 'move:nightmare'],
              ['move:splash', 'move:splash'],
              force=SLEEP_LONG0, entries=['ability:pressure:defender']),
        _case(g, 'nightmare:residual_order_before_curse',
              [_team(facts, _mon(facts, 'gengar', ['spore', 'nightmare', 'curse', 'splash'], 'Levitate')),
               _team(facts, snor)],
              ['move:spore', 'move:nightmare', 'move:curse', 'move:splash'],
              ['move:splash', 'move:splash', 'move:splash', 'move:splash'],
              force=SLEEP_LONG0, entries=['volatile:nightmare', 'volatile:curse']),
    ]
    return [
        _scen('g9_nightmare_core', 'nightmare', g, core, steps=7, repeats=repeats),
        _scen('g9_nightmare_interactions', 'nightmare', g, inter, steps=6, repeats=repeats),
    ]


# ---------------------------------------------------------------------------------------------------- G9: Curse (Ghost form)

def _curse_scenarios(facts, repeats=4):
    g = 'G9'
    geng = lambda item='': _mon(facts, 'gengar', ['curse', 'splash', 'protect', 'recover'], 'Levitate', item)
    bliss = _mon(facts, 'blissey', ['splash', 'seismictoss', 'protect', 'softboiled'], 'Natural Cure')
    snor = _mon(facts, 'snorlax', ['splash', 'bodyslam', 'protect', 'rest'], 'Thick Fat')

    core = [
        _case(g, 'curse:ghost_apply_half_hp_residual_and_repeat_fail',
              [_team(facts, geng()), _team(facts, bliss)],
              ['move:curse', 'move:curse', 'move:splash', 'move:splash'],
              ['move:splash', 'move:splash', 'move:splash', 'move:splash'],
              entries=['volatile:curse', 'state:has-volatile:curse']),
        _case(g, 'curse:ghost_target_switch_ends',
              [_team(facts, geng()), _team(facts, bliss, [snor])],
              ['move:curse', 'move:splash', 'move:splash', 'move:splash'],
              ['move:splash', 'switch:Snorlax', 'switch:Blissey', 'move:splash'],
              entries=['volatile:curse']),
        _case(g, 'curse:ghost_user_switch_keeps_curse',
              [_team(facts, geng(), [snor]), _team(facts, bliss)],
              ['move:curse', 'switch:Snorlax', 'move:splash'],
              ['move:splash', 'move:splash', 'move:splash'],
              entries=['volatile:curse']),
        _case(g, 'curse:ghost_self_ko_still_curses_target',
              [_team(facts, _mon(facts, 'gengar', ['curse', 'substitute', 'splash', 'protect'], 'Levitate'), [snor]),
               _team(facts, bliss, [_mon(facts, 'metagross', ['splash', 'protect', 'earthquake', 'meteormash'], 'Clear Body')])],
              ['move:substitute', 'move:curse', 'move:curse', 'switch:Snorlax', 'move:splash'],
              ['move:splash', 'move:splash', 'switch:Metagross', 'move:splash', 'move:splash'],
              entries=['volatile:curse']),
        _case(g, 'curse:ghost_residual_ko',
              [_team(facts, geng()), _team(facts, snor, [bliss])],
              ['move:curse', 'move:splash', 'move:splash', 'move:splash', 'move:splash', 'move:splash'],
              ['move:splash', 'move:splash', 'move:splash', 'move:splash', 'move:splash', 'switch:Blissey'],
              entries=['volatile:curse']),
    ]

    inter = [
        _case(g, 'curse:ghost_baton_pass_copies_curse',
              [_team(facts, geng()),
               _team(facts, _mon(facts, 'jolteon', ['splash', 'batonpass', 'protect', 'thunderbolt'], 'Volt Absorb'), [snor])],
              ['move:curse', 'move:splash', 'move:splash'],
              ['move:splash', 'move:batonpass', 'switch:Snorlax', 'move:splash'],
              entries=['interaction:batonpass']),
        _case(g, 'curse:ghost_bypasses_protect',
              [_team(facts, geng()), _team(facts, bliss)],
              ['move:curse', 'move:splash'],
              ['move:protect', 'move:splash'],
              entries=['volatile:protect']),
        _case(g, 'curse:ghost_vs_substitute_gen3_noop',
              [_team(facts, _mon(facts, 'dusclops', ['curse', 'splash', 'protect', 'rest'], 'Pressure')),
               _team(facts, _mon(facts, 'jolteon', ['substitute', 'splash', 'protect', 'thunderbolt'], 'Volt Absorb'))],
              ['move:splash', 'move:curse', 'move:splash'],
              ['move:substitute', 'move:splash', 'move:splash'],
              entries=['volatile:substitute']),
        _case(g, 'curse:ghost_sleep_talk_calls_curse',
              [_team(facts, _mon(facts, 'gengar', ['sleeptalk', 'curse'], 'Levitate')),
               _team(facts, _mon(facts, 'breloom', ['spore', 'splash', 'protect', 'leechseed'], 'Effect Spore'))],
              ['move:sleeptalk', 'move:sleeptalk', 'move:sleeptalk'],
              ['move:spore', 'move:splash', 'move:splash'],
              force=SLEEP_LONG1, entries=['interaction:sleeptalk']),
        _case(g, 'curse:ghost_choice_band_second_fails_no_hp_loss',
              [_team(facts, geng(item='Choice Band')), _team(facts, bliss)],
              ['move:curse', 'move:curse'],
              ['move:splash', 'move:splash'],
              entries=['interaction:choiceband']),
        _case(g, 'curse:ghost_encore_second_fails',
              [_team(facts, geng()),
               _team(facts, _mon(facts, 'smeargle', ['encore', 'splash', 'protect', 'recover'], 'Own Tempo'))],
              ['move:curse', 'move:curse', 'move:curse'],
              ['move:encore', 'move:splash', 'move:splash'],
              entries=['interaction:encore']),
        _case(g, 'curse:ghost_pressure_2pp',
              [_team(facts, geng()),
               _team(facts, _mon(facts, 'zapdos', ['splash', 'thunderbolt', 'protect', 'toxic'], 'Pressure'))],
              ['move:curse', 'move:splash'],
              ['move:splash', 'move:splash'],
              entries=['ability:pressure:defender']),
    ]
    return [
        _scen('g9_curse_ghost_core', 'curse', g, core, steps=7, repeats=repeats),
        _scen('g9_curse_ghost_interactions', 'curse', g, inter, steps=5, repeats=repeats),
    ]


# ---------------------------------------------------------------------------------------------------- G9: Grudge

def _grudge_scenarios(facts, repeats=4):
    g = 'G9'
    shed = lambda moves=('grudge', 'splash', 'protect', 'batonpass'): _mon(facts, 'shedinja', moves, 'Wonder Guard')
    snor = lambda moves=('shadowball', 'splash', 'protect', 'bodyslam'), item='': _mon(facts, 'snorlax', moves, 'Thick Fat', item)
    bliss = _mon(facts, 'blissey', ['seismictoss', 'splash', 'protect', 'softboiled'], 'Natural Cure')

    core = [
        _case(g, 'grudge:ko_wipes_attacker_pp',
              [_team(facts, shed(), [bliss]), _team(facts, snor())],
              ['move:grudge', 'switch:Blissey', 'move:splash'],
              ['move:shadowball', 'move:splash'],
              entries=['volatile:grudge']),
        _case(g, 'grudge:expires_on_next_before_move',
              [_team(facts, shed(), [bliss]), _team(facts, snor())],
              ['move:grudge', 'move:splash', 'switch:Blissey', 'move:splash'],
              ['move:splash', 'move:shadowball', 'move:splash'],
              entries=['volatile:grudge']),
        _case(g, 'grudge:repeat_succeeds_next_turn',
              [_team(facts, shed(), [bliss]), _team(facts, snor())],
              ['move:grudge', 'move:grudge', 'switch:Blissey', 'move:splash'],
              ['move:splash', 'move:shadowball', 'move:splash'],
              entries=['volatile:grudge']),
        _case(g, 'grudge:switch_ends',
              [_team(facts, shed(), [bliss]), _team(facts, snor())],
              ['move:grudge', 'switch:Blissey', 'move:splash'],
              ['move:splash', 'move:shadowball', 'move:splash'],
              entries=['volatile:grudge']),
        _case(g, 'grudge:non_move_ko_no_trigger',
              [_team(facts, shed(), [bliss]),
               _team(facts, _mon(facts, 'tyranitar', ['splash', 'crunch', 'protect', 'rockslide'], 'Sand Stream'))],
              ['move:grudge', 'switch:Blissey', 'move:splash'],
              ['move:splash', 'move:splash'],
              entries=['volatile:grudge']),
        _case(g, 'grudge:attacker_self_ko_no_trigger',
              [_team(facts, _mon(facts, 'ninjask', ['grudge', 'splash', 'protect', 'aerialace'], 'Speed Boost', level=40), [bliss]),
               _team(facts, _mon(facts, 'metagross', ['explosion', 'splash', 'protect', 'earthquake'], 'Clear Body'), [snor()])],
              ['move:grudge', 'switch:Blissey', 'move:splash'],
              ['move:explosion', 'switch:Snorlax', 'move:splash'],
              entries=['volatile:grudge']),
    ]

    inter = [
        _case(g, 'grudge:sleep_talk_ko_wipes_sleeptalk_pp_not_called',
              [_team(facts, shed(('spore', 'grudge', 'splash', 'protect')), [bliss]),
               _team(facts, _mon(facts, 'snorlax', ['sleeptalk', 'shadowball'], 'Thick Fat'))],
              ['move:spore', 'move:grudge', 'switch:Blissey', 'move:splash'],
              ['move:splash', 'move:sleeptalk', 'move:sleeptalk'],
              force=SLEEP_LONG0, entries=['interaction:sleeptalk', 'a3:last_move']),
        _case(g, 'grudge:choice_band_ko_to_struggle',
              [_team(facts, shed(), [bliss]), _team(facts, snor(item='Choice Band'))],
              ['move:grudge', 'switch:Blissey', 'move:splash'],
              ['move:shadowball', 'move:struggle'],
              entries=['interaction:choiceband', 'interaction:struggle']),
        _case(g, 'grudge:encore_ko_ends_encore',
              [_team(facts, _mon(facts, 'alakazam', ['grudge', 'encore', 'protect', 'splash'], 'Synchronize', level=50), [bliss]),
               _team(facts, _mon(facts, 'blissey', ['seismictoss', 'splash', 'protect', 'softboiled'], 'Natural Cure'))],
              ['move:protect', 'move:encore', 'move:grudge', 'switch:Blissey', 'move:splash'],
              ['move:seismictoss', 'move:seismictoss', 'move:seismictoss', 'move:splash'],
              entries=['interaction:encore']),
        _case(g, 'grudge:attacker_behind_substitute',
              [_team(facts, shed(), [bliss]),
               _team(facts, _mon(facts, 'snorlax', ['substitute', 'shadowball', 'splash', 'protect'], 'Thick Fat'))],
              ['move:splash', 'move:grudge', 'switch:Blissey', 'move:splash'],
              ['move:substitute', 'move:shadowball', 'move:splash'],
              entries=['volatile:substitute']),
        _case(g, 'grudge:pursuit_on_switch_ko',
              [_team(facts, shed(), [bliss]),
               _team(facts, _mon(facts, 'houndoom', ['pursuit', 'splash', 'protect', 'flamethrower'], 'Flash Fire'))],
              ['move:grudge', 'switch:Blissey', 'move:splash'],
              ['move:splash', 'move:pursuit', 'move:splash'],
              entries=['volatile:grudge', 'interaction:pursuit']),
        _case(g, 'grudge:baton_pass_clears_before_pass',
              [_team(facts, shed(), [bliss]), _team(facts, snor())],
              ['move:grudge', 'move:batonpass', 'switch:Blissey', 'move:splash'],
              ['move:splash', 'move:splash', 'move:splash'],
              entries=['interaction:batonpass']),
    ]
    return [
        _scen('g9_grudge_core', 'grudge', g, core, steps=6, repeats=repeats),
        _scen('g9_grudge_interactions', 'grudge', g, inter, steps=6, repeats=repeats),
    ]


# ---------------------------------------------------------------------------------------------------- Spite

def _spite_scenarios(facts, repeats=6):
    g = 'Spite'
    fast = _mon(facts, 'gengar', ['spite', 'splash', 'protect', 'recover'], 'Levitate')
    slow_user = _mon(facts, 'dusclops', ['spite', 'splash', 'protect', 'recover'], 'Pressure')
    bliss = lambda moves=('fireblast', 'seismictoss', 'softboiled', 'protect'), item='': _mon(facts, 'blissey', moves, 'Natural Cure', item)
    snor = _mon(facts, 'snorlax', ['bodyslam', 'protect', 'splash', 'rest'], 'Thick Fat')

    core = [
        _case(g, 'spite:fail_no_last_move',
              [_team(facts, fast), _team(facts, bliss())],
              ['move:spite', 'move:splash'],
              ['move:seismictoss', 'move:splash'],
              entries=['fail:no_last_move']),
        _case(g, 'spite:deduct_pp_drain_to_zero_and_fail',
              [_team(facts, _mon(facts, 'dusclops', ['spite', 'spore', 'splash', 'protect'], 'Pressure')),
               _team(facts, _mon(facts, 'blissey', ['hydropump', 'splash', 'softboiled', 'protect'], 'Natural Cure', level=40))],
              ['move:spore', 'move:spite', 'move:spite', 'move:spite', 'move:spite', 'move:spite'],
              ['move:hydropump', 'move:splash', 'move:splash', 'move:splash', 'move:splash', 'move:splash'],
              force=SLEEP_LONG0, entries=['pp:deduct', 'fail:zero_pp']),
        _case(g, 'spite:fail_after_target_switch',
              [_team(facts, slow_user), _team(facts, bliss(), [snor])],
              ['move:splash', 'move:spite'],
              ['move:seismictoss', 'switch:Snorlax'],
              entries=['fail:no_last_move']),
    ]

    inter = [
        _case(g, 'spite:sleep_talk_drains_caller_not_called',
              [_team(facts, _mon(facts, 'crobat', ['spite', 'spore', 'splash', 'protect'], 'Inner Focus')),
               _team(facts, _mon(facts, 'snorlax', ['sleeptalk', 'surf'], 'Thick Fat'))],
              ['move:spore', 'move:splash', 'move:spite'],
              ['move:splash', 'move:sleeptalk', 'move:sleeptalk'],
              force=SLEEP_LONG0, entries=['interaction:sleeptalk', 'a3:last_move']),
        _case(g, 'spite:choice_band_drain_to_struggle_and_fail_on_struggle',
              [_team(facts, _mon(facts, 'dusclops', ['spite', 'splash', 'protect', 'recover'], 'Pressure')),
               _team(facts, _mon(facts, 'blissey', ['hydropump', 'splash', 'softboiled', 'protect'], 'Natural Cure', item='Choice Band', level=40))],
              ['move:spite', 'move:spite', 'move:spite', 'move:spite', 'move:spite'],
              ['move:hydropump', 'move:hydropump', 'move:hydropump', 'move:struggle', 'move:struggle'],
              entries=['interaction:choiceband', 'interaction:struggle', 'fail:struggle']),
        _case(g, 'spite:encore_drain_ends_encore',
              [_team(facts, _mon(facts, 'zapdos', ['spite', 'encore', 'splash', 'protect'], 'Pressure')),
               _team(facts, _mon(facts, 'blissey', ['hydropump', 'splash', 'softboiled', 'protect'], 'Natural Cure', level=40))],
              ['move:splash', 'move:encore', 'move:spite', 'move:spite', 'move:spite', 'move:spite'],
              ['move:hydropump', 'move:splash', 'move:hydropump', 'move:hydropump', 'move:hydropump', 'move:splash'],
              entries=['interaction:encore']),
        _case(g, 'spite:baton_pass_clears_last_move',
              [_team(facts, slow_user),
               _team(facts, _mon(facts, 'jolteon', ['batonpass', 'thunderbolt', 'splash', 'protect'], 'Volt Absorb'), [bliss()])],
              ['move:spite', 'move:splash'],
              ['move:batonpass', 'switch:Blissey', 'move:splash'],
              entries=['interaction:batonpass']),
        _case(g, 'spite:bypass_substitute',
              [_team(facts, slow_user),
               _team(facts, _mon(facts, 'jolteon', ['substitute', 'thunderbolt', 'splash', 'protect'], 'Volt Absorb'))],
              ['move:splash', 'move:spite', 'move:splash'],
              ['move:substitute', 'move:splash', 'move:splash'],
              entries=['volatile:substitute']),
        _case(g, 'spite:blocked_by_protect',
              [_team(facts, fast), _team(facts, bliss())],
              ['move:splash', 'move:spite'],
              ['move:seismictoss', 'move:protect'],
              entries=['volatile:protect']),
        _case(g, 'spite:pressure_2pp',
              [_team(facts, fast),
               _team(facts, _mon(facts, 'zapdos', ['thunderbolt', 'toxic', 'protect', 'splash'], 'Pressure'))],
              ['move:splash', 'move:spite'],
              ['move:toxic', 'move:splash'],
              entries=['ability:pressure:defender']),
        _case(g, 'spite:sand_veil_hit',
              [_team(facts, _mon(facts, 'tyranitar', ['spite', 'splash', 'protect', 'rockslide'], 'Sand Stream')),
               _team(facts, _mon(facts, 'sandslash', ['earthquake', 'toxic', 'protect', 'splash'], 'Sand Veil'))],
              ['move:spite', 'move:splash'],
              ['move:toxic', 'move:splash'],
              force={**BASE_FORCE, 'draws.0.6': 79}, entries=['ability:sandveil:defender']),
        _case(g, 'spite:sand_veil_miss',
              [_team(facts, _mon(facts, 'tyranitar', ['spite', 'splash', 'protect', 'rockslide'], 'Sand Stream')),
               _team(facts, _mon(facts, 'sandslash', ['earthquake', 'toxic', 'protect', 'splash'], 'Sand Veil'))],
              ['move:spite', 'move:splash'],
              ['move:toxic', 'move:splash'],
              force={**BASE_FORCE, 'draws.0.6': 80}, entries=['ability:sandveil:defender']),
        _case(g, 'spite:hustle_hit_79',
              [_team(facts, _mon(facts, 'delibird', ['spite', 'splash', 'protect', 'icebeam'], 'Hustle')),
               _team(facts, bliss())],
              ['move:splash', 'move:spite'],
              ['move:seismictoss', 'move:splash'],
              force={**BASE_FORCE, 'draws.0.6': 79}, entries=['ability:hustle:attacker']),
        _case(g, 'spite:hustle_miss_80',
              [_team(facts, _mon(facts, 'delibird', ['spite', 'splash', 'protect', 'icebeam'], 'Hustle')),
               _team(facts, bliss())],
              ['move:splash', 'move:spite'],
              ['move:seismictoss', 'move:splash'],
              force={**BASE_FORCE, 'draws.0.6': 80}, entries=['ability:hustle:attacker']),
    ]
    return [
        _scen('spite_core', 'spite', g, core, steps=6, repeats=repeats),
        _scen('spite_interactions', 'spite', g, inter, steps=7, repeats=repeats),
    ]


# ---------------------------------------------------------------------------------------------------- X2: Recycle

def _recycle_scenarios(facts, repeats=4):
    g = 'X2'
    p2 = lambda item='', moves=('recycle', 'splash', 'protect', 'softboiled'): _mon(facts, 'blissey', moves, 'Natural Cure', item)
    bliss = _mon(facts, 'umbreon', ['toxic', 'splash', 'protect', 'moonlight'], 'Synchronize')
    gyara = _mon(facts, 'gyarados', ['splash', 'protect', 'dragondance', 'earthquake'], 'Intimidate')
    snor_lum = _mon(facts, 'snorlax', ['splash', 'batonpass', 'protect', 'rest'], 'Thick Fat', item='Lum Berry')

    core = [
        _case(g, 'recycle:fail_no_last_item',
              [_team(facts, p2('')), _team(facts, bliss)],
              ['move:recycle', 'move:splash'],
              ['move:splash', 'move:splash'],
              entries=['fail:no_last_item']),
        _case(g, 'recycle:fail_holding_item',
              [_team(facts, p2('Leftovers')), _team(facts, bliss)],
              ['move:recycle', 'move:splash'],
              ['move:splash', 'move:splash'],
              entries=['fail:holding_item']),
        _case(g, 'recycle:lum_berry_eat_recycle_repeat_fail_and_reuse',
              [_team(facts, p2('Lum Berry')), _team(facts, bliss)],
              ['move:splash', 'move:recycle', 'move:recycle', 'move:splash'],
              ['move:toxic', 'move:splash', 'move:splash', 'move:toxic'],
              entries=['memory:last_item', 'item:lumberry']),
        _case(g, 'recycle:white_herb_use_and_recycle',
              [_team(facts, p2('White Herb')), _team(facts, gyara)],
              ['move:recycle', 'move:splash'],
              ['move:splash', 'move:splash'],
              entries=['memory:last_item', 'item:whiteherb']),
        _case(g, 'recycle:gen3_switch_transfers_last_item',
              [_team(facts, snor_lum, [p2('')]), _team(facts, bliss)],
              ['move:splash', 'switch:Blissey', 'move:recycle', 'move:splash'],
              ['move:toxic', 'move:splash', 'move:splash', 'move:toxic'],
              entries=['memory:last_item', 'gen3:switch_transfer']),
        _case(g, 'recycle:gen3_faint_replacement_transfers_last_item',
              [_team(facts, _mon(facts, 'snorlax', ['splash', 'protect', 'rest', 'bodyslam'], 'Thick Fat', item='Lum Berry', level=15), [p2('')]),
               _team(facts, _mon(facts, 'blissey', ['toxic', 'seismictoss', 'protect', 'splash'], 'Natural Cure'))],
              ['move:splash', 'move:splash', 'switch:Blissey', 'move:recycle'],
              ['move:toxic', 'move:seismictoss', 'move:splash'],
              entries=['memory:last_item', 'gen3:switch_transfer']),
    ]

    inter = [
        _case(g, 'recycle:fail_after_knock_off',
              [_team(facts, p2('Leftovers')),
               _team(facts, _mon(facts, 'cacturne', ['knockoff', 'splash', 'protect', 'leechseed'], 'Sand Veil'))],
              ['move:splash', 'move:recycle'],
              ['move:knockoff', 'move:splash'],
              entries=['fail:knockoff_no_last_item']),
        _case(g, 'recycle:fail_after_trick',
              [_team(facts, p2('Leftovers')),
               _team(facts, _mon(facts, 'alakazam', ['trick', 'splash', 'protect', 'recover'], 'Synchronize'))],
              ['move:splash', 'move:recycle'],
              ['move:trick', 'move:splash'],
              entries=['fail:trick_no_last_item']),
        _case(g, 'recycle:baton_pass_transfers_last_item',
              [_team(facts, snor_lum, [p2('')]), _team(facts, bliss)],
              ['move:splash', 'move:batonpass', 'switch:Blissey', 'move:recycle'],
              ['move:toxic', 'move:splash', 'move:splash'],
              entries=['interaction:batonpass', 'gen3:switch_transfer']),
        _case(g, 'recycle:sleep_talk_calls_recycle',
              [_team(facts, _mon(facts, 'blissey', ['sleeptalk', 'recycle'], 'Natural Cure', item='White Herb')),
               _team(facts, _mon(facts, 'gyarados', ['spore', 'splash', 'protect', 'dragondance'], 'Intimidate'))],
              ['move:sleeptalk', 'move:sleeptalk'],
              ['move:spore', 'move:splash'],
              force=SLEEP_LONG1, entries=['interaction:sleeptalk']),
        _case(g, 'recycle:behind_substitute',
              [_team(facts, p2('White Herb', ('recycle', 'substitute', 'splash', 'softboiled'))), _team(facts, gyara)],
              ['move:substitute', 'move:recycle'],
              ['move:splash', 'move:splash'],
              entries=['volatile:substitute']),
        _case(g, 'recycle:encore_second_fails',
              [_team(facts, p2('White Herb')),
               _team(facts, _mon(facts, 'smeargle', ['encore', 'splash', 'protect', 'recover'], 'Own Tempo'), [gyara])],
              ['move:splash', 'move:recycle', 'move:splash'],
              ['switch:Gyarados', 'switch:Smeargle', 'move:encore'],
              entries=['interaction:encore']),
    ]
    return [
        _scen('x2_recycle_core', 'recycle', g, core, steps=6, repeats=repeats),
        _scen('x2_recycle_interactions', 'recycle', g, inter, steps=5, repeats=repeats),
    ]


# ---------------------------------------------------------------------------------------------------- X2: Mirror Move

def _mirrormove_scenarios(facts, repeats=4):
    g = 'X2'
    pidge = lambda item='', moves=('mirrormove', 'splash', 'protect', 'substitute'): _mon(facts, 'pidgeot', moves, 'Keen Eye', item)
    slow_mm = _mon(facts, 'umbreon', ['mirrormove', 'splash', 'protect', 'moonlight'], 'Synchronize')
    starmie = _mon(facts, 'starmie', ['surf', 'toxic', 'recover', 'splash'], 'Natural Cure')
    snor = _mon(facts, 'snorlax', ['bodyslam', 'focuspunch', 'protect', 'splash'], 'Thick Fat')
    bliss = _mon(facts, 'blissey', ['seismictoss', 'toxic', 'softboiled', 'protect'], 'Natural Cure')

    core = [
        _case(g, 'mirrormove:fail_never_attacked',
              [_team(facts, pidge()), _team(facts, bliss)],
              ['move:mirrormove', 'move:splash'],
              ['move:splash', 'move:splash'],
              entries=['fail:never_attacked']),
        _case(g, 'mirrormove:mirror_damaging_and_status',
              [_team(facts, slow_mm), _team(facts, starmie)],
              ['move:mirrormove', 'move:mirrormove'],
              ['move:surf', 'move:toxic'],
              entries=['memory:attacked_by']),
        _case(g, 'mirrormove:fail_after_foe_miss_and_protect',
              [_team(facts, slow_mm), _team(facts, _mon(facts, 'starmie', ['hydropump', 'surf', 'recover', 'splash'], 'Natural Cure'))],
              ['move:mirrormove', 'move:protect', 'move:mirrormove'],
              ['move:hydropump', 'move:surf', 'move:recover'],
              force={**BASE_FORCE, 'draws.1.6': 99}, entries=['fail:not_hit', 'volatile:protect']),
        _case(g, 'mirrormove:fail_nomirror_focuspunch',
              [_team(facts, pidge()), _team(facts, snor)],
              ['move:splash', 'move:mirrormove'],
              ['move:focuspunch', 'move:splash'],
              entries=['fail:no_mirror']),
        _case(g, 'mirrormove:fail_after_foe_switch',
              [_team(facts, slow_mm), _team(facts, starmie, [bliss])],
              ['move:splash', 'move:mirrormove'],
              ['move:surf', 'switch:Blissey'],
              entries=['fail:foe_switched']),
        _case(g, 'mirrormove:fail_after_user_switch',
              [_team(facts, slow_mm, [bliss]), _team(facts, starmie)],
              ['move:splash', 'switch:Blissey', 'switch:Umbreon', 'move:mirrormove'],
              ['move:surf', 'move:splash', 'move:splash', 'move:splash'],
              entries=['fail:user_switched']),
    ]

    inter = [
        _case(g, 'mirrormove:pressure_april_vs_dec_diff',
              [_team(facts, slow_mm),
               _team(facts, _mon(facts, 'zapdos', ['thunderbolt', 'toxic', 'protect', 'splash'], 'Pressure'))],
              ['move:mirrormove', 'move:splash'],
              ['move:thunderbolt', 'move:splash'],
              entries=['ability:pressure:defender', 'drift:april_vs_dec']),
        _case(g, 'mirrormove:fail_encore',
              [_team(facts, _mon(facts, 'aerodactyl', ['mirrormove', 'splash', 'protect', 'rockslide'], 'Rock Head')),
               _team(facts, _mon(facts, 'blissey', ['seismictoss', 'encore', 'softboiled', 'splash'], 'Natural Cure'))],
              ['move:splash', 'move:mirrormove'],
              ['move:seismictoss', 'move:encore'],
              entries=['interaction:encore']),
        _case(g, 'mirrormove:sleep_talk_excludes_mirrormove',
              [_team(facts, _mon(facts, 'blissey', ['sleeptalk', 'mirrormove'], 'Natural Cure')),
               _team(facts, _mon(facts, 'breloom', ['spore', 'splash', 'protect', 'leechseed'], 'Effect Spore'))],
              ['move:sleeptalk', 'move:sleeptalk'],
              ['move:spore', 'move:splash'],
              force=SLEEP_LONG1, entries=['interaction:sleeptalk']),
        _case(g, 'mirrormove:choice_band_locks_mirrormove',
              [_team(facts, _mon(facts, 'umbreon', ['mirrormove', 'splash', 'protect', 'moonlight'], 'Synchronize', item='Choice Band')),
               _team(facts, starmie)],
              ['move:mirrormove', 'move:mirrormove'],
              ['move:surf', 'move:toxic'],
              entries=['interaction:choiceband']),
        _case(g, 'mirrormove:foe_sleeptalk_hit_mirrored',
              [_team(facts, _mon(facts, 'crobat', ['spore', 'mirrormove', 'splash', 'protect'], 'Inner Focus')),
               _team(facts, _mon(facts, 'snorlax', ['sleeptalk', 'bodyslam'], 'Thick Fat'))],
              ['move:spore', 'move:splash', 'move:mirrormove'],
              ['move:splash', 'move:sleeptalk', 'move:splash'],
              force=SLEEP_LONG0, entries=['interaction:sleeptalk']),
        _case(g, 'mirrormove:behind_substitute_mirrors_sub_hit',
              [_team(facts, _mon(facts, 'aerodactyl', ['substitute', 'mirrormove', 'splash', 'protect'], 'Rock Head')),
               _team(facts, bliss)],
              ['move:substitute', 'move:mirrormove'],
              ['move:seismictoss', 'move:splash'],
              entries=['volatile:substitute']),
        _case(g, 'mirrormove:fail_on_struggle',
              [_team(facts, _mon(facts, 'umbreon', ['torment', 'mirrormove', 'splash', 'moonlight'], 'Synchronize')),
               _team(facts, _mon(facts, 'starmie', ['surf', 'recover', 'toxic', 'splash'], 'Natural Cure', item='Choice Band'))],
              ['move:torment', 'move:mirrormove'],
              ['move:surf', 'move:struggle'],
              entries=['interaction:struggle']),
        _case(g, 'mirrormove:baton_pass_no_copy',
              [_team(facts, _mon(facts, 'jolteon', ['batonpass', 'splash', 'protect', 'thunderbolt'], 'Volt Absorb'), [slow_mm]),
               _team(facts, bliss)],
              ['move:splash', 'move:batonpass', 'switch:Umbreon', 'move:mirrormove'],
              ['move:seismictoss', 'move:splash', 'move:splash'],
              entries=['interaction:batonpass']),
    ]
    return [
        _scen('x2_mirrormove_core', 'mirrormove', g, core, steps=6, repeats=repeats),
        _scen('x2_mirrormove_interactions', 'mirrormove', g, inter, steps=5, repeats=repeats),
    ]


# ---------------------------------------------------------------------------------------------------- X2: Mimic

def _mimic_scenarios(facts, repeats=4):
    g = 'X2'
    fast = lambda item='', moves=('mimic', 'splash', 'protect', 'recover'): _mon(facts, 'alakazam', moves, 'Synchronize', item)
    slow_m = lambda item='', moves=('mimic', 'splash', 'protect', 'moonlight'): _mon(facts, 'umbreon', moves, 'Synchronize', item)
    starmie = _mon(facts, 'starmie', ['surf', 'recover', 'toxic', 'splash'], 'Natural Cure')
    bliss = _mon(facts, 'blissey', ['seismictoss', 'toxic', 'softboiled', 'protect'], 'Natural Cure')
    snor = _mon(facts, 'snorlax', ['bodyslam', 'protect', 'splash', 'rest'], 'Thick Fat')

    core = [
        _case(g, 'mimic:fail_no_last_move',
              [_team(facts, fast()), _team(facts, bliss)],
              ['move:mimic', 'move:splash'],
              ['move:seismictoss', 'move:splash'],
              entries=['fail:no_last_move']),
        _case(g, 'mimic:copy_use_and_switch_revert',
              [_team(facts, slow_m(), [snor]), _team(facts, starmie)],
              ['move:mimic', 'move:surf', 'switch:Snorlax', 'switch:Umbreon', 'move:mimic'],
              ['move:surf', 'move:recover', 'move:recover', 'move:toxic', 'move:splash'],
              entries=['slot:override', 'slot:revert']),
        _case(g, 'mimic:fail_already_known',
              [_team(facts, slow_m(moves=('mimic', 'surf', 'protect', 'moonlight'))), _team(facts, starmie)],
              ['move:mimic', 'move:splash'],
              ['move:surf', 'move:splash'],
              entries=['fail:already_known']),
        _case(g, 'mimic:sleeptalk_copies_caller_not_called',
              [_team(facts, _mon(facts, 'crobat', ['spore', 'mimic', 'splash', 'protect'], 'Inner Focus')),
               _team(facts, _mon(facts, 'snorlax', ['sleeptalk', 'surf'], 'Thick Fat'))],
              ['move:spore', 'move:splash', 'move:mimic'],
              ['move:splash', 'move:sleeptalk', 'move:sleeptalk'],
              force=SLEEP_LONG0, entries=['interaction:sleeptalk', 'a3:last_move']),
        _case(g, 'mimic:fail_on_struggle_failmimic',
              [_team(facts, _mon(facts, 'umbreon', ['torment', 'mimic', 'splash', 'moonlight'], 'Synchronize')),
               _team(facts, _mon(facts, 'starmie', ['surf', 'recover', 'toxic', 'splash'], 'Natural Cure', item='Choice Band'))],
              ['move:torment', 'move:mimic'],
              ['move:surf', 'move:struggle'],
              entries=['interaction:struggle', 'fail:failmimic']),
        _case(g, 'mimic:fail_when_transformed',
              [_team(facts, _mon(facts, 'umbreon', ['transform', 'splash', 'protect', 'moonlight'], 'Synchronize')),
               _team(facts, _mon(facts, 'starmie', ['surf', 'mimic', 'recover', 'splash'], 'Natural Cure'))],
              ['move:transform', 'move:mimic'],
              ['move:surf', 'move:surf'],
              entries=['fail:transformed']),
    ]

    inter = [
        _case(g, 'mimic:fail_on_substitute',
              [_team(facts, slow_m()),
               _team(facts, _mon(facts, 'jolteon', ['substitute', 'thunderbolt', 'splash', 'protect'], 'Volt Absorb'))],
              ['move:splash', 'move:mimic', 'move:splash'],
              ['move:substitute', 'move:thunderbolt', 'move:thunderbolt'],
              entries=['volatile:substitute']),
        _case(g, 'mimic:blocked_by_protect',
              [_team(facts, fast()), _team(facts, bliss)],
              ['move:splash', 'move:mimic'],
              ['move:seismictoss', 'move:protect'],
              entries=['volatile:protect']),
        _case(g, 'mimic:choice_band_unlocks_after_mimic',
              [_team(facts, slow_m(item='Choice Band')), _team(facts, starmie)],
              ['move:mimic', 'move:moonlight', 'move:splash'],
              ['move:surf', 'move:recover', 'move:recover'],
              entries=['interaction:choiceband']),
        _case(g, 'mimic:fail_encore_on_mimic',
              [_team(facts, _mon(facts, 'aerodactyl', ['mimic', 'splash', 'protect', 'rockslide'], 'Rock Head')),
               _team(facts, _mon(facts, 'blissey', ['seismictoss', 'encore', 'softboiled', 'splash'], 'Natural Cure'))],
              ['move:splash', 'move:mimic'],
              ['move:seismictoss', 'move:encore'],
              entries=['interaction:encore']),
        _case(g, 'mimic:sleep_talk_calls_mimic',
              [_team(facts, _mon(facts, 'blissey', ['sleeptalk', 'mimic'], 'Natural Cure')),
               _team(facts, _mon(facts, 'breloom', ['spore', 'surf', 'protect', 'splash'], 'Effect Spore'))],
              ['move:sleeptalk', 'move:sleeptalk'],
              ['move:spore', 'move:surf'],
              force=SLEEP_LONG1, entries=['interaction:sleeptalk']),
        _case(g, 'mimic:baton_pass_reverts_mimic',
              [_team(facts, slow_m(moves=('mimic', 'batonpass', 'splash', 'moonlight')), [snor]), _team(facts, starmie)],
              ['move:mimic', 'move:batonpass', 'switch:Snorlax', 'switch:Umbreon', 'move:mimic'],
              ['move:surf', 'move:recover', 'move:recover', 'move:toxic'],
              entries=['interaction:batonpass', 'slot:revert']),
        _case(g, 'mimic:pressure_2pp',
              [_team(facts, fast()),
               _team(facts, _mon(facts, 'zapdos', ['thunderbolt', 'toxic', 'protect', 'splash'], 'Pressure'))],
              ['move:splash', 'move:mimic'],
              ['move:toxic', 'move:splash'],
              entries=['ability:pressure:defender']),
    ]
    return [
        _scen('x2_mimic_core', 'mimic', g, core, steps=6, repeats=repeats),
        _scen('x2_mimic_interactions', 'mimic', g, inter, steps=6, repeats=repeats),
    ]


# ---------------------------------------------------------------------------------------------------- X2: Conversion 2

def _conversion2_scenarios(facts, repeats=8):
    g = 'X2'
    fast = _mon(facts, 'alakazam', ['conversion2', 'splash', 'protect', 'recover'], 'Synchronize')
    p2 = lambda item='', moves=('conversion2', 'splash', 'protect', 'softboiled'): _mon(facts, 'blissey', moves, 'Natural Cure', item)
    bliss = _mon(facts, 'snorlax', ['bodyslam', 'seismictoss', 'rest', 'protect'], 'Thick Fat')
    snor = _mon(facts, 'snorlax', ['curse', 'bodyslam', 'protect', 'rest'], 'Thick Fat')
    starmie = _mon(facts, 'starmie', ['surf', 'recover', 'toxic', 'splash'], 'Natural Cure')

    core = [
        _case(g, 'conversion2:fail_no_last_move_used',
              [_team(facts, fast), _team(facts, bliss)],
              ['move:conversion2', 'move:splash'],
              ['move:bodyslam', 'move:splash'],
              entries=['fail:no_last_move_used']),
        _case(g, 'conversion2:resist_normal_and_switch_revert',
              [_team(facts, p2(), [snor]), _team(facts, _mon(facts, 'starmie', ['bodyslam', 'recover', 'splash', 'protect'], 'Natural Cure'))],
              ['move:conversion2', 'switch:Snorlax', 'switch:Blissey'],
              ['move:bodyslam', 'move:recover', 'move:recover'],
              entries=['typechange:normal_resist', 'typechange:revert']),
        _case(g, 'conversion2:fail_on_curse_unknown_type',
              [_team(facts, p2()), _team(facts, _mon(facts, 'starmie', ['curse', 'recover', 'splash', 'protect'], 'Natural Cure'))],
              ['move:conversion2', 'move:splash'],
              ['move:curse', 'move:splash'],
              entries=['fail:unknown_type']),
        _case(g, 'conversion2:struggle_maps_to_normal',
              [_team(facts, _mon(facts, 'blissey', ['torment', 'conversion2', 'splash', 'softboiled'], 'Natural Cure')),
               _team(facts, _mon(facts, 'starmie', ['surf', 'recover', 'toxic', 'splash'], 'Natural Cure', item='Choice Band'))],
              ['move:torment', 'move:conversion2'],
              ['move:surf', 'move:struggle'],
              entries=['interaction:struggle', 'typechange:normal_resist']),
    ]

    inter = [
        _case(g, 'conversion2:a3_sleeptalk_reads_called_water_not_normal',
              [_team(facts, _mon(facts, 'crobat', ['spore', 'conversion2', 'splash', 'protect'], 'Inner Focus')),
               _team(facts, _mon(facts, 'snorlax', ['sleeptalk', 'surf'], 'Thick Fat'))],
              ['move:spore', 'move:splash', 'move:conversion2'],
              ['move:splash', 'move:sleeptalk', 'move:sleeptalk'],
              force=SLEEP_LONG0, entries=['interaction:sleeptalk', 'a3:last_move_used']),
        _case(g, 'conversion2:a3_hidden_power_fire_reads_resolved_type',
              [_team(facts, p2()),
               _team(facts, _mon(facts, 'starmie', ['hiddenpower', 'recover', 'splash', 'protect'], 'Natural Cure',
                                 ivs={'hp': 31, 'atk': 30, 'def': 31, 'spa': 30, 'spd': 31, 'spe': 30}))],
              ['move:conversion2', 'move:splash'],
              ['move:hiddenpower', 'move:recover'],
              entries=['a3:last_move_used', 'typechange:fire_resist']),
        _case(g, 'conversion2:a3_weather_ball_water_reads_resolved_type',
              [_team(facts, p2()),
               _team(facts, _mon(facts, 'kyogre', ['weatherball', 'splash', 'protect', 'rest'], 'Drizzle'))],
              ['move:conversion2', 'move:splash'],
              ['move:weatherball', 'move:splash'],
              entries=['a3:last_move_used', 'typechange:water_resist']),
        _case(g, 'conversion2:bypasses_protect',
              [_team(facts, p2()), _team(facts, starmie)],
              ['move:conversion2', 'move:splash'],
              ['move:protect', 'move:splash'],
              entries=['volatile:protect', 'typechange:normal_resist']),
        _case(g, 'conversion2:bypass_substitute',
              [_team(facts, p2()),
               _team(facts, _mon(facts, 'jolteon', ['substitute', 'thunderbolt', 'splash', 'protect'], 'Volt Absorb'))],
              ['move:splash', 'move:conversion2', 'move:splash'],
              ['move:substitute', 'move:splash', 'move:splash'],
              entries=['volatile:substitute', 'typechange:normal_resist']),
        _case(g, 'conversion2:baton_pass_reverts_type',
              [_team(facts, p2(moves=('conversion2', 'batonpass', 'splash', 'softboiled')), [snor]), _team(facts, starmie)],
              ['move:conversion2', 'move:batonpass', 'switch:Snorlax', 'switch:Blissey'],
              ['move:surf', 'move:recover', 'move:recover', 'move:recover'],
              entries=['interaction:batonpass', 'typechange:revert']),
        _case(g, 'conversion2:pressure_2pp',
              [_team(facts, p2()),
               _team(facts, _mon(facts, 'zapdos', ['thunderbolt', 'toxic', 'protect', 'splash'], 'Pressure'))],
              ['move:conversion2', 'move:splash'],
              ['move:thunderbolt', 'move:splash'],
              entries=['ability:pressure:defender']),
        _case(g, 'conversion2:sleep_talk_calls_conversion2',
              [_team(facts, _mon(facts, 'blissey', ['sleeptalk', 'conversion2'], 'Natural Cure')),
               _team(facts, _mon(facts, 'breloom', ['spore', 'surf', 'protect', 'splash'], 'Effect Spore'))],
              ['move:sleeptalk', 'move:sleeptalk'],
              ['move:spore', 'move:surf'],
              force=SLEEP_LONG1, entries=['interaction:sleeptalk']),
        _case(g, 'conversion2:choice_band_and_encore_repeat',
              [_team(facts, p2(item='Choice Band')), _team(facts, starmie)],
              ['move:conversion2', 'move:conversion2'],
              ['move:surf', 'move:surf'],
              entries=['interaction:choiceband']),
    ]
    return [
        _scen('x2_conversion2_core', 'conversion2', g, core, steps=5, repeats=repeats),
        _scen('x2_conversion2_a3_and_interactions', 'conversion2', g, inter, steps=5, repeats=repeats),
    ]


BUILDERS = {
    'taunt': _taunt_scenarios,
    'torment': _torment_scenarios,
    'disable': _disable_scenarios,
    'imprison': _imprison_scenarios,
    'nightmare': _nightmare_scenarios,
    'curse': _curse_scenarios,
    'grudge': _grudge_scenarios,
    'spite': _spite_scenarios,
    'recycle': _recycle_scenarios,
    'mirrormove': _mirrormove_scenarios,
    'mimic': _mimic_scenarios,
    'conversion2': _conversion2_scenarios,
}


def build_scenarios(move_id: str, facts: dict, contract=None, *, repeats: int | None = None) -> list[dict]:
    """Build authored L3 scenarios for `move_id` in ``move_proof.build_scenarios`` shape."""
    if move_id not in BUILDERS:
        raise KeyError(f'move not in L3 pack: {move_id}')
    if repeats is None:
        return BUILDERS[move_id](facts)
    return BUILDERS[move_id](facts, repeats=repeats)


def build_all_scenarios(facts: dict, *, moves=MOVES, repeats: int | None = None) -> dict[str, list[dict]]:
    """Build all authored L3 scenarios keyed by move_id."""
    return {m: build_scenarios(m, facts, repeats=repeats) for m in moves}
