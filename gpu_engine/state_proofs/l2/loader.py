"""Loader for Lane L2 state-proof contracts and scenarios (pure Python, no JAX or Node).

Scenario dicts returned by ``load_scenarios`` follow ``gpu_engine.move_proof.build_scenarios``'s exact shape
(``group``, ``move``, ``name``, ``lanes``, ``steps``, ``policy``, ``lane_cases`` with ``label``, ``entries``,
``teams``, ``force``, and ``script`` keyed by integer step).

``policy_choice`` extends ``move_proof.policy_choice`` with scripted switch tokens (``switch:<Species>`` and
``switch <1-based authored slot>``) while keeping ``move:<id>`` resolution and fallback random-legal policy
identical to ``move_proof``.
"""
from __future__ import annotations

import copy
import json
from pathlib import Path

from gpu_engine import move_proof as mp

HERE = Path(__file__).resolve().parent
SCENARIOS_DIR = HERE / 'scenarios'

GROUPS = {
    'G2': ('safeguard', 'mist'),
    'G8': (
        'focusenergy',
        'minimize',
        'charge',
        'mudsport',
        'watersport',
        'foresight',
        'odorsleuth',
        'lockon',
        'mindreader',
    ),
    'G10': ('magiccoat', 'snatch'),
    'G11': ('helpinghand', 'followme'),
    'X1': ('futuresight', 'doomdesire'),
}
MOVES = tuple(m for ms in GROUPS.values() for m in ms)
MOVE_TO_GROUP = {m: g for g, ms in GROUPS.items() for m in ms}

SCENARIO_FILES = (
    ('G2', 'g2_side_guards.json'),
    ('G8', 'g8_flags.json'),
    ('G10', 'g10_intercepts.json'),
    ('G11', 'g11_doubles_only.json'),
    ('X1', 'x1_delayed_attacks.json'),
)


def load_contracts(moves=None, groups=None):
    """Load the L2 Gen 3 target interaction contracts from ``contracts.json``."""
    raw = json.loads((HERE / 'contracts.json').read_text())
    wanted = _filter_moves(moves, groups)
    if wanted is None:
        return raw
    out = dict(raw)
    out['moves'] = {m: raw['moves'][m] for m in MOVES if m in wanted and m in raw['moves']}
    return out


def _normalize_scenario(raw):
    sc = copy.deepcopy(raw)
    for case in sc.get('lane_cases', ()):
        script = case.get('script') or {}
        case['script'] = {int(k): list(v) for k, v in script.items()}
        case.setdefault('entries', [])
        case.setdefault('force', {})
    return sc


def load_scenarios(moves=None, groups=None):
    """Load L2 scenarios in ``move_proof.build_scenarios`` shape, optionally filtered by move or group."""
    wanted = _filter_moves(moves, groups)
    out = []
    for group_id, filename in SCENARIO_FILES:
        if groups is not None and group_id not in set(groups):
            continue
        path = SCENARIOS_DIR / filename
        data = json.loads(path.read_text())
        for raw in data['scenarios']:
            sc = _normalize_scenario(raw)
            if sc.get('group') != group_id:
                raise ValueError(f"{filename}: scenario {sc.get('name')} has group {sc.get('group')!r} != {group_id!r}")
            if wanted is not None and sc['move'] not in wanted:
                continue
            out.append(sc)
    return out


def _filter_moves(moves, groups):
    if moves is None and groups is None:
        return None
    allowed = set(MOVES)
    if groups is not None:
        unknown = set(groups) - set(GROUPS)
        if unknown:
            raise ValueError(f'unknown L2 group(s): {sorted(unknown)}')
        allowed &= {m for g in groups for m in GROUPS[g]}
    if moves is not None:
        unknown = set(moves) - set(MOVES)
        if unknown:
            raise ValueError(f'unknown L2 move(s): {sorted(unknown)}')
        allowed &= set(moves)
    return allowed


def _resolve_switch(token, team, active, mask):
    bench = [k for k in range(6) if k != active]
    if token.startswith('switch:'):
        species = token.split(':', 1)[1]
        slot = next((i for i, m in enumerate(team) if m['species'] == species), None)
    elif token.startswith('switch '):
        try:
            slot = int(token.split()[1]) - 1
        except (IndexError, ValueError):
            slot = None
    else:
        return None
    if slot is not None and slot in bench and mask[4 + bench.index(slot)]:
        return f'switch {slot + 1}'
    return None


def policy_choice(scenario, lane, step, side, snap_side, moves):
    """Like ``move_proof.policy_choice``, plus scripted ``switch:<Species>`` / ``switch K`` tokens."""
    mask = snap_side['mask']
    if not any(mask):
        return ''
    case = mp.lane_case(scenario, lane)
    scripted = None
    if case and step in case['script']:
        scripted = case['script'][step][side]
    elif step < len(scenario.get('opening', [])):
        scripted = scenario['opening'][step][side]
    if scripted and (scripted.startswith('switch:') or scripted.startswith('switch ')):
        team = mp.lane_teams(scenario, lane)[side]
        resolved = _resolve_switch(scripted, team, snap_side['active'], mask)
        if resolved:
            return resolved
    return mp.policy_choice(scenario, lane, step, side, snap_side, moves)
