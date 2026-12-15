"""Sprint acceptance gate: exact-match random play + directed scenarios + Grudge census at target.

Measures the fifteen April -> December (24c80eef) class (i) mechanics causes (covering all
fourteen documented entries; phazing raw-reset-Speed tie is counted as a sub-count of
equal_speed_switch_in, not as a separate cause that can mismatch) from Showdown's own protocol,
serialized battle state, and chance audit — never from engine code:
  1. pressure_sleep_talk                  Pressure extra PP from calling move (Sleep Talk)
  2. white_herb_intimidate                White Herb cures Intimidate drop during switch-in
  3. encore_slower_after_moved            Encore drops +1 duration when no move is queued
  4. simultaneous_weather_switch_in       Turn > 0 simultaneous weather setters (last survives)
  5. forecast_vs_air_lock_double_faint    Forecast vs Air Lock / Cloud Nine on double faint
  6. spikes_ko_simultaneous_replacement   Spikes KO during simultaneous replacement
  7. faster_entrant_ability_on_replacement Faster entrant Intimidate/Trace hits Spikes-KO replacement
  8. knock_off_then_trick                 Knock Off then Trick (and switch-in item strip)
  9. equal_speed_switch_in                Equal-Speed tied-sort timing (with phazing_drag_ties sub-count)
 10. grudge_recoil_ko                     Grudge on zero source HP at Faint (census-exempt: 0 December sets)
 11. sleep_skipped_time_switch_out        Gen 3 sleep skippedTime refund on switch-out
 12. pursuit_destiny_bond_win_check       Pursuit + Destiny Bond KO of Pursuer last Pokemon
 13. truant_two_state                     Truant volatile check diverging from truantTurn

Pre-existing defect fixes (preexisting_trace_truant, preexisting_truant_departure) and other
non-cause checks (soundproof_dealt_sound_moves, n16_inert_tie_proofs) run under
additional_directed_checks and are never counted as April -> December changes.

Closed receipt schema: pokezero.pin_gate_receipt.v3. Any cause with fewer than 20 total triggers is
marked NOT CHECKED. Neither the closed receipt nor the detail report is a gate verdict: both carry a
NON-QUALIFYING form check (gpu_engine/pin_gate_receipt.py), because a qualifying result needs per-pair
rows and observed directed firings, which these aggregates do not hold.

The gate's one verdict comes from pin_gate_witness.verify_witnessed_run over the per-pair rows and the
directed case records, written by write_gate_verdict (pin_gate_witnessed_verdict.json and .md). Exit status
of the gate command is that verdict's:
  0  the witnessed verdict passed.
  1  the witnessed verdict failed or was refused (no rows, a refused receipt, identities that do not match).
With --census-only, 0 means only that the Grudge census concluded NO_SET_CARRIES_GRUDGE (1 otherwise); it is
not a gate result.

Input identities, checked before anything runs: the Showdown checkout's commit is read from its git metadata and
must be ENGINE_MECHANICS_REVISION (--showdown-commit is only a cross-check and is refused when it differs); the team
pool's sha256 must equal the required --expected-pool-sha; an existing --grudge-census must have been taken at that
revision; declarations and directed scenarios are read only from the committed files. The run's source identity is
the source-file hashes recomputed in-process (source_sha256). The source commit is read from the repository
checkout when there is one (a differing V2_SOURCE_COMMIT is refused); without a checkout, V2_SOURCE_COMMIT is
recorded as claimed, not verified (source_commit_verified=false), and no check reads it.
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import io
import json
import multiprocessing as mp
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
from types import MappingProxyType

import numpy as np

from gpu_engine import pin_gate_receipt as pgr

ROOT = Path(__file__).resolve().parents[1]
RECEIPT_SCHEMA = pgr.SCHEMA
CENSUS_SCHEMA = 'pokezero.grudge_census.v1'
CENSUS_RECEIPT_SCHEMA = 'pokezero.grudge_census_receipt.v1'
MIN_TRIGGERS = pgr.MIN_TRIGGERS
DEFAULT_SCENARIO_DIR = ROOT / 'gpu_engine/pin_gate_scenarios'
DEFAULT_GRUDGE_CENSUS = DEFAULT_SCENARIO_DIR / 'grudge_census_24c80eef.json'
DEFAULT_UNREACHABLE_FILE = ROOT / 'gpu_engine/pin_gate_unreachable.json'
DEFAULT_DECLARED_MISMATCHES_FILE = ROOT / 'gpu_engine/pin_gate_declared_mismatches.json'
REGISTERED_CONSTRUCTOR_RANGE = pgr.REGISTERED_CONSTRUCTOR_RANGE
SLEEP_CLAUSE_FORMAT = 'gen3customgame@@@sleepclausemod'

CAUSES = pgr.CAUSES
CAUSE_IDS = pgr.CAUSE_IDS
CAUSE_LABELS = pgr.CAUSE_LABELS
EXEMPT_BY_CENSUS = frozenset({'grudge_recoil_ko'})
# The random-play protocol a closed receipt may record as completed: full-state comparison, with the ordinary
# turn cap at least this large (None runs to battle end).
PROTOCOL_TURN_CAP = 200

WEATHER_ABILITIES = frozenset({'drizzle', 'drought', 'sandstream'})
SUPPRESSOR_ABILITIES = frozenset({'airlock', 'cloudnine'})
ACTIVE_FORECAST_WEATHERS = frozenset({'raindance', 'sunnyday', 'hail'})
EQUAL_SPEED_STEP_ROLES = frozenset({'entry_tie', 'run_switch_tie', 'switch_tie', 'drag_entry_tie'})
EQUAL_SPEED_ALL_ROLES = frozenset({'initial_tie', 'entry_tie', 'run_switch_tie', 'switch_tie', 'drag_entry_tie'})

HARNESS_ERROR_STATUSES = frozenset({
    'HARNESS_ERROR',
    'NO_REFERENCE_REQUEST',
    'GPU_INVALID_ACTION',
})
DIRECTED_NO_CASES = 'DIRECTED_NO_CASES'
DIRECTED_MISSING_CASE = 'DIRECTED_MISSING_CASE'
DIRECTED_UNEXPECTED_CASE = 'DIRECTED_UNEXPECTED_CASE'
DIRECTED_HARNESS_ERROR_STATUSES = frozenset({
    'SHOWDOWN_ERROR',
    'SHOWDOWN_LINES_MISSING',
    'SCRIPT_INVALID_FOR_ENGINE',
    'ENGINE_INVALID_ACTION',
    'MISSING_ENGINE_FIELDS',
    'UNRESOLVED_INITIAL_CHANCE',
    'UNRESOLVED',
    'DIRECTED_TRIGGER_NOT_OBSERVED',
    DIRECTED_NO_CASES,
    DIRECTED_MISSING_CASE,
    DIRECTED_UNEXPECTED_CASE,
})
# A directed case of a pin cause whose cause the simulator-side detector never reported during the case.
DIRECTED_TRIGGER_NOT_OBSERVED = 'DIRECTED_TRIGGER_NOT_OBSERVED'
# Directed checks the detector has no cause for: their cases are counted as run, not as observed triggers.
DETECTOR_BLIND_CHECKS = ('additional directed check groups (check_group)',)
DIRECTED_MISMATCH_STATUSES = frozenset({'MISMATCH', 'INITIAL_MISMATCH'})

# Per-pair random-play row (written by _worker_run_slice, one JSON line per pair). The first six keys are the earlier
# row; the rest let a verdict, its trigger floors and a later re-execution be derived from the rows alone.
RANDOM_ROW_KEYS = (
    'game_id', 'status', 'ordinary_turns', 'request_steps', 'attributed_cause', 'first_divergence',
    'mismatch_step', 'triggers', 'order_counts', 'unresolved_roles', 'comparison_digest', 'digest_steps', 'firings',
)
FIRING_KEYS = ('cause', 'step', 'count', 'observed', 'fields')
COMPARISON_DIGEST_SCHEMA = 'pokezero.pin_gate_comparison_digest.v1'
# Where each cause's consequence lands among the fields gpu_engine.fidelity.compare checks (the field name after its
# last ':'). A firing is OBSERVED when the comparator checked one of these at the firing step. Truant's two-state
# volatile is not a compared field, so its firings are never observed here: a directed witness covers it.
CONSEQUENTIAL_FIELDS = MappingProxyType({
    'pressure_sleep_talk': ('pp',),
    'white_herb_intimidate': ('boosts', 'item'),
    'encore_slower_after_moved': ('encore_counter', 'encore_move'),
    'simultaneous_weather_switch_in': ('initial_weather', 'weather'),
    'forecast_vs_air_lock_double_faint': ('types', 'weather'),
    'spikes_ko_simultaneous_replacement': ('active_party_indices', 'fainted', 'hp'),
    'faster_entrant_ability_on_replacement': ('ability', 'boosts'),
    'knock_off_then_trick': ('item', 'item_knocked'),
    'equal_speed_switch_in': ('active_party_indices',),
    'grudge_recoil_ko': ('pp',),
    'sleep_skipped_time_switch_out': ('status_counter',),
    'pursuit_destiny_bond_win_check': ('active_party_indices', 'fainted', 'hp'),
    'truant_two_state': (),
    'attract_survives_entry_hazard_ko': ('attract', 'attract_source'),
    'attract_hazard_ko_source_returns': ('attract', 'attract_source'),
})


def state_digest(state) -> str:
    """sha256 over every leaf of a one-game tensor state: field name, dtype, shape and bytes, in field order."""
    h = hashlib.sha256()
    for name in state._fields:
        value = getattr(state, name)
        if value is None:
            h.update(f'{name}\0none\n'.encode())
            continue
        arr = np.ascontiguousarray(np.asarray(value))
        h.update(f'{name}\0{arr.dtype.str}\0{arr.shape}\n'.encode())
        h.update(arr.tobytes())
    return h.hexdigest()


def legal_map_digest(maps) -> str:
    """sha256 of the comparator's legal-action identity map before a step (per player, sorted [reference action,
    engine action] pairs; the comparator has already required its engine side to equal the engine's legal mask)."""
    body = None if maps is None else {
        str(player): sorted([int(a), int(b)] for a, b in mapping.items()) for player, mapping in sorted(maps.items())}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def chance_roles(events) -> list:
    """The chance roles one request consumed, in audit order: [kind, role, side, raw] per audit event."""
    out = []
    for e in events or ():
        raw = e.get('raw')
        out.append([str(e.get('kind')), e.get('role'), e.get('side'),
                    raw if raw is None or type(raw) in (int, str, bool) else str(raw)])
    return out


def toid(name: str) -> str:
    return ''.join(ch for ch in str(name).lower() if ch.isalnum())


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def source_file_hashes() -> dict[str, str]:
    """Exact bound source file map matching gpu_engine/fidelity.py plus committed directed scenarios."""
    paths = (
        sorted((ROOT / 'gpu_engine').glob('*'))
        + sorted(DEFAULT_SCENARIO_DIR.rglob('*'))
        + sorted((ROOT / 'scripts').glob('battle_bridge*.mjs'))
        + sorted((ROOT / 'src').rglob('*.py'))
    )
    return {
        str(p.relative_to(ROOT)): sha256_file(p)
        for p in paths
        if p.is_file() and '__pycache__' not in p.parts and not p.name.startswith('.')
    }


def combine_source_hashes(file_hashes: dict[str, str]) -> str:
    return pgr.combine_source_hashes(file_hashes)


def is_matched_status(status: str | None) -> bool:
    return pgr.is_matched_status(status)


def _parse_side(ident: str | None) -> int | None:
    if not ident:
        return None
    if ident.startswith('p1'):
        return 0
    if ident.startswith('p2'):
        return 1
    return None


def _active_mon(battle: dict, side: int) -> dict | None:
    sides = battle.get('sides') or ()
    if side < 0 or side >= len(sides):
        return None
    mons = sides[side].get('pokemon') or ()
    return mons[0] if mons else None


def _has_volatile(battle: dict, side: int, name: str) -> bool:
    mon = _active_mon(battle, side)
    return bool(mon) and name in (mon.get('volatiles') or {})


def _find_mon_by_species(battle: dict, side: int, species_id: str) -> dict | None:
    sides = battle.get('sides') or ()
    if side < 0 or side >= len(sides):
        return None
    for mon in sides[side].get('pokemon') or ():
        spec = toid((mon.get('set') or {}).get('species', ''))
        if spec == species_id:
            return mon
    return None


def _living_count(battle: dict, side: int) -> int:
    sides = battle.get('sides') or ()
    if side < 0 or side >= len(sides):
        return 0
    return sum(
        1 for mon in (sides[side].get('pokemon') or ())
        if not bool(mon.get('fainted')) and int(mon.get('hp', 0)) > 0
    )


def _living_bench_count(battle: dict, side: int) -> int:
    sides = battle.get('sides') or ()
    if side < 0 or side >= len(sides):
        return 0
    mons = sides[side].get('pokemon') or ()
    return sum(
        1 for mon in mons[1:]
        if not bool(mon.get('fainted')) and int(mon.get('hp', 0)) > 0
    )


def _switch_species_id(parts: list[str]) -> str:
    """Extract canonical species id from |switch|p1a: Nick|Species, L75, ...|hp."""
    if len(parts) < 4:
        return ''
    details = parts[3].split(',')[0].strip()
    return toid(details)


def _move_slot_pp(mon: dict | None, move_id: str) -> int | None:
    if not mon:
        return None
    for slot in mon.get('moveSlots') or ():
        if toid(slot.get('id', '')) == move_id:
            return int(slot['pp'])
    return None


def _both_forced_replacement(pre_battle: dict, pre_requests: dict | None) -> bool:
    if isinstance(pre_requests, dict):
        p1_req = pre_requests.get('p1') or {}
        p2_req = pre_requests.get('p2') or {}
        f1 = bool(p1_req.get('forceSwitch') and p1_req['forceSwitch'][0])
        f2 = bool(p2_req.get('forceSwitch') and p2_req['forceSwitch'][0])
        if f1 and f2:
            return True
    m0 = _active_mon(pre_battle, 0)
    m1 = _active_mon(pre_battle, 1)
    if m0 and m1:
        d0 = bool(m0.get('fainted')) or int(m0.get('hp', 1)) <= 0
        d1 = bool(m1.get('fainted')) or int(m1.get('hp', 1)) <= 0
        if d0 and d1:
            return True
    return False


def _both_chose_switch(showdown_actions: dict | None) -> bool:
    if not isinstance(showdown_actions, dict):
        return False
    if 'p1' not in showdown_actions or 'p2' not in showdown_actions:
        return False
    a1, a2 = showdown_actions['p1'], showdown_actions['p2']
    # Exact types only: a bool is not an action index, and a str subclass is not an action string.
    if type(a1) is int and type(a2) is int:
        return a1 >= 4 and a2 >= 4
    if type(a1) is str and type(a2) is str:
        return a1.startswith('switch') and a2.startswith('switch')
    return False


# ---------------------------------------------------------------------------
# Simulator-side trigger detection (pure: Showdown log + serialized state + audit).

def empty_trigger_counts() -> dict[str, int]:
    return {cid: 0 for cid in CAUSE_IDS}


def empty_order_counts() -> dict[str, int]:
    return {'p1_first': 0, 'p2_first': 0, 'phazing_drag_ties': 0}


_POKEMON_REF_RE = re.compile(r'^\[Pokemon:p([12])([a-f])\]$')


def _side_current_to_original(battle: dict, side: int, label: str) -> list[int]:
    """Map current slot index -> original party index from side['team'] (State.serializeBattle permutation)."""
    side_obj = battle['sides'][side]
    mons = side_obj['pokemon']
    n = len(mons)
    team = side_obj.get('team')
    if type(team) is not str or not team:
        raise pgr.Refused(f"{label}: side {side} missing permutation string 'team'")
    tokens = team.split(',') if ',' in team else list(team)
    if len(tokens) != n or any(not tok.isdigit() for tok in tokens):
        raise pgr.Refused(f"{label}: side {side} malformed 'team' permutation {team!r} for {n} pokemon")
    positions = [int(tok) - 1 for tok in tokens]
    if sorted(positions) != list(range(n)):
        raise pgr.Refused(f"{label}: side {side} non-permutation 'team' {team!r} for {n} pokemon")
    inv = [-1] * n
    for orig, cur in enumerate(positions):
        inv[cur] = orig
    return inv


def _active_original_slot(battle: dict, side: int, label: str) -> int:
    return _side_current_to_original(battle, side, label)[0]


def _resolve_attract_source(battle: dict, holder_side: int, label: str) -> tuple[int, int] | None:
    """Resolve the active mon's volatiles['attract']['source'] to (source_side, source_original_slot), or None if absent.
    Refuses by name if 'attract' is present without a valid [Pokemon:pNx] source reference."""
    mon = _active_mon(battle, holder_side)
    if not mon:
        return None
    vols = mon['volatiles']
    if 'attract' not in vols:
        return None
    rel = vols['attract']
    if not isinstance(rel, dict) or 'source' not in rel or type(rel['source']) is not str:
        raise pgr.Refused(f"{label}: side {holder_side} active 'attract' volatile missing string 'source'")
    m = _POKEMON_REF_RE.fullmatch(rel['source'])
    if m is None:
        raise pgr.Refused(f"{label}: side {holder_side} active 'attract' volatile has malformed source {rel['source']!r}")
    src_side = int(m.group(1)) - 1
    src_cur = ord(m.group(2)) - ord('a')
    inv = _side_current_to_original(battle, src_side, label)
    if src_cur < 0 or src_cur >= len(inv):
        raise pgr.Refused(
            f"{label}: side {holder_side} active 'attract' source {rel['source']!r} out of range for side {src_side}"
        )
    return src_side, inv[src_cur]


def _validate_detector_mon(mon: dict, label: str) -> None:
    if not isinstance(mon, dict):
        raise pgr.Refused(f'{label}: pokemon entry must be an object')
    mon_set = mon.get('set')
    if not isinstance(mon_set, dict) or 'species' not in mon_set or type(mon_set['species']) is not str or not mon_set['species']:
        raise pgr.Refused(f"{label}: pokemon missing non-empty string 'set.species'")
    for key in ('ability', 'item', 'status'):
        if key not in mon or type(mon[key]) is not str:
            raise pgr.Refused(f'{label}: pokemon missing string {key!r}')
    for key in ('itemKnockedOff', 'fainted', 'truantTurn'):
        if key not in mon or type(mon[key]) is not bool:
            raise pgr.Refused(f'{label}: pokemon missing boolean {key!r}')
    if 'hp' not in mon or type(mon['hp']) is not int:
        raise pgr.Refused(f"{label}: pokemon missing integer 'hp'")
    ss = mon.get('statusState')
    if 'statusState' not in mon or not isinstance(ss, dict):
        raise pgr.Refused(f"{label}: pokemon missing object 'statusState'")
    if mon['status'] == 'slp':
        if 'time' not in ss or type(ss['time']) is not int:
            raise pgr.Refused(f"{label}: sleeping pokemon missing integer 'statusState.time'")
        if 'skippedTime' in ss and ss['skippedTime'] is not None and type(ss['skippedTime']) is not int:
            raise pgr.Refused(f"{label}: sleeping pokemon has non-integer 'statusState.skippedTime'")
    slots = mon.get('moveSlots')
    if 'moveSlots' not in mon or not isinstance(slots, list):
        raise pgr.Refused(f"{label}: pokemon missing list 'moveSlots'")
    for idx, slot in enumerate(slots):
        if not isinstance(slot, dict) or 'id' not in slot or type(slot['id']) is not str:
            raise pgr.Refused(f"{label}: moveSlots[{idx}] missing string 'id'")
        if 'pp' not in slot or type(slot['pp']) is not int:
            raise pgr.Refused(f"{label}: moveSlots[{idx}] missing integer 'pp'")
    vols = mon.get('volatiles')
    if 'volatiles' not in mon or not isinstance(vols, dict):
        raise pgr.Refused(f"{label}: pokemon missing object 'volatiles'")


def _validate_detector_battle(battle: dict, *, label: str, require_log: bool = False) -> None:
    if not isinstance(battle, dict):
        raise pgr.Refused(f'{label}: battle must be an object')
    if require_log:
        if 'log' not in battle or not isinstance(battle['log'], list) or not all(type(x) is str for x in battle['log']):
            raise pgr.Refused(f"{label}: battle missing string list 'log'")
    field = battle.get('field')
    if 'field' not in battle or not isinstance(field, dict) or 'weather' not in field or type(field['weather']) is not str:
        raise pgr.Refused(f"{label}: battle missing string 'field.weather'")
    sides = battle.get('sides')
    if 'sides' not in battle or not isinstance(sides, list) or len(sides) != 2:
        raise pgr.Refused(f"{label}: battle missing 2-element list 'sides'")
    for s, side_obj in enumerate(sides):
        if not isinstance(side_obj, dict):
            raise pgr.Refused(f'{label}: sides[{s}] must be an object')
        mons = side_obj.get('pokemon')
        if 'pokemon' not in side_obj or not isinstance(mons, list) or not mons:
            raise pgr.Refused(f"{label}: sides[{s}] missing non-empty list 'pokemon'")
        _side_current_to_original(battle, s, label)
        for idx, mon in enumerate(mons):
            _validate_detector_mon(mon, f'{label}.sides[{s}].pokemon[{idx}]')
    for s, side_obj in enumerate(sides):
        for idx, mon in enumerate(side_obj['pokemon']):
            if 'attract' in mon['volatiles']:
                rel = mon['volatiles']['attract']
                mlabel = f'{label}.sides[{s}].pokemon[{idx}]'
                if not isinstance(rel, dict) or 'source' not in rel or type(rel['source']) is not str:
                    raise pgr.Refused(f"{mlabel}: 'attract' volatile missing string 'source'")
                m = _POKEMON_REF_RE.fullmatch(rel['source'])
                if m is None:
                    raise pgr.Refused(f"{mlabel}: 'attract' volatile has malformed source {rel['source']!r}")
                src_side = int(m.group(1)) - 1
                src_cur = ord(m.group(2)) - ord('a')
                if src_cur < 0 or src_cur >= len(sides[src_side]['pokemon']):
                    raise pgr.Refused(f"{mlabel}: 'attract' source {rel['source']!r} out of range for side {src_side}")


def _validate_detector_requests(pre_requests: dict, *, label: str) -> None:
    if not isinstance(pre_requests, dict) or 'p1' not in pre_requests or 'p2' not in pre_requests:
        raise pgr.Refused(f"{label}: requests must be an object containing 'p1' and 'p2'")
    for seat in ('p1', 'p2'):
        req = pre_requests[seat]
        if req is not None and not isinstance(req, dict):
            raise pgr.Refused(f'{label}: requests[{seat!r}] must be an object or None')


def detect_initial_triggers(initial_battle: dict, initial_events: list[dict]) -> dict:
    """Detect Turn-0 triggers from Showdown's initial battle log and chance audit."""
    _validate_detector_battle(initial_battle, label='initial_battle', require_log=True)
    triggers = empty_trigger_counts()
    order_counts = empty_order_counts()
    role_counts: dict[str, int] = {}

    log = initial_battle['log']
    intimidate_targets: set[int] = set()
    for line in log:
        parts = line.split('|')
        if len(parts) < 2:
            continue
        tag = parts[1]
        if tag == 'move':
            intimidate_targets.clear()
        elif tag == '-ability' and len(parts) >= 4 and toid(parts[3]) == 'intimidate':
            actor = _parse_side(parts[2])
            if actor is not None:
                intimidate_targets.add(1 - actor)
        elif tag == '-enditem' and len(parts) >= 4 and toid(parts[3]) == 'whiteherb':
            holder = _parse_side(parts[2])
            if holder is not None and holder in intimidate_targets:
                triggers['white_herb_intimidate'] += 1
                intimidate_targets.discard(holder)

    # Turn-0 equal-Speed switch-in tie (deduplicated across insertChoice + runSwitch).
    seen_initial_tie = False
    for event in initial_events or ():
        if event.get('kind') == 'COUPLED_INITIAL' and event.get('role') == 'initial_tie':
            role_counts['initial_tie'] = role_counts.get('initial_tie', 0) + 1
            if not seen_initial_tie:
                seen_initial_tie = True
                raw = event.get('raw')
                if raw in (0, 1):
                    triggers['equal_speed_switch_in'] += 1
                    order_counts['p1_first' if raw == 0 else 'p2_first'] += 1

    return dict(triggers=triggers, order_counts=order_counts, role_counts=role_counts)


def new_game_tracker_state() -> dict:
    return dict(
        active_slower_encore={0: False, 1: False},
        encore_ended_this_step={0: False, 1: False},
        forecast_after_suppressor={0: False, 1: False},
        grudge_active={0: False, 1: False},
        pending_spikes_ko_runswitch=False,
        pending_spikes_ko_ability_sides=set(),
        faster_ability_followup_sides=set(),
        truant_desync_this_step=False,
        truant_desync_followup=False,
        last_step_phazing_drag_ties=0,
        attract_hazard_ko=None,
        attract_hazard_ko_followup=False,
    )


def detect_step_triggers(
    pre_battle: dict,
    post_battle: dict,
    step_log: list[str],
    showdown_actions: dict | None,
    chance_audit: list[dict],
    game_state: dict,
    *,
    pre_requests: dict | None = None,
) -> dict:
    """Detect all fifteen causes on one Turn > 0 request step strictly from Showdown outputs."""
    _validate_detector_battle(pre_battle, label='pre_battle')
    _validate_detector_battle(post_battle, label='post_battle')
    if pre_requests is not None:
        _validate_detector_requests(pre_requests, label='pre_requests')
    triggers = empty_trigger_counts()
    order_counts = empty_order_counts()
    role_counts: dict[str, int] = {}

    game_state['encore_ended_this_step'] = {0: False, 1: False}
    had_pending_spikes_ko = bool(game_state.get('pending_spikes_ko_runswitch', False))
    game_state['pending_spikes_ko_runswitch'] = False
    game_state['spikes_ko_followup_step'] = had_pending_spikes_ko
    had_pending_ability_sides = set(game_state.get('pending_spikes_ko_ability_sides') or ())
    game_state['pending_spikes_ko_ability_sides'] = set()
    game_state['faster_ability_followup_sides'] = set(had_pending_ability_sides)
    had_truant_desync_prev = bool(game_state.get('truant_desync_this_step', False))
    game_state['truant_desync_followup'] = had_truant_desync_prev
    game_state['truant_desync_this_step'] = False
    game_state['last_step_phazing_drag_ties'] = 0
    # Infatuation through an entrant's Spikes KO: the previous step's KO, awaiting this step's replacement.
    pending_attract_ko = game_state.get('attract_hazard_ko')
    game_state['attract_hazard_ko'] = None
    game_state['attract_hazard_ko_followup'] = pending_attract_ko is not None
    attract_ko_counted = False
    last_drag_side: int | None = None
    replaced_sides: set[int] = set()

    # Sync pre-step active species, grudge volatiles, and Truant two-state desync from Showdown's pre_battle state.
    current_species: dict[int, str] = {}
    pre_active_species: dict[int, str] = {}
    pre_truant_desync: dict[int, bool] = {0: False, 1: False}
    pre_has_truant_vol: dict[int, bool] = {0: False, 1: False}
    for side in (0, 1):
        mon = _active_mon(pre_battle, side)
        spec = toid((mon.get('set') or {}).get('species', '')) if mon else ''
        current_species[side] = spec
        pre_active_species[side] = spec
        vols = (mon.get('volatiles') or {}) if mon else {}
        if mon and 'grudge' in vols:
            game_state['grudge_active'][side] = True
        has_truant_vol = 'truant' in vols
        pre_has_truant_vol[side] = has_truant_vol
        if mon and toid(mon['ability']) == 'truant':
            if mon['truantTurn'] != has_truant_vol:
                pre_truant_desync[side] = True

    both_forced = _both_forced_replacement(pre_battle, pre_requests)
    both_switch = both_forced or _both_chose_switch(showdown_actions)
    pre_weather = pre_battle['field']['weather']

    # Track sequential protocol windows within this step.
    intimidate_unboosted: set[int] = set()
    intimidate_ability_actor: int | None = None
    acted_this_turn: set[int] = set()
    pending_encore: tuple[int, int, bool] | None = None  # (actor, target, target_already_acted)
    pending_trick: tuple[int, int, bool] | None = None   # (actor, target, either_knocked_off)
    last_move_actor: int | None = None
    ko_grudge_defender: set[int] = set()
    recoil_faint_actor: set[int] = set()
    pursuit_switching_side: int | None = None
    pursuit_dbond_activated = False
    counted_faster_ability_sides: set[int] = set()
    counted_truant_desync_sides: set[int] = set()
    baton_pass_sides: set[int] = set()

    # Simultaneous switch-in window (switches before any |move| line).
    pre_move_switches: list[tuple[int, str]] = []
    seen_move = False
    spikes_ko_sides: set[int] = set()
    last_switch_side: int | None = None
    counted_spikes_ko_this_step = False
    counted_trick_knockoff_this_step = False

    for line in step_log:
        parts = line.split('|')
        if len(parts) < 2:
            continue
        tag = parts[1]

        if tag == 'turn':
            acted_this_turn.clear()
            pending_encore = None
            pending_trick = None
            intimidate_unboosted.clear()
            intimidate_ability_actor = None
            last_switch_side = None
            pursuit_switching_side = None
            pursuit_dbond_activated = False
            continue

        if tag in ('switch', 'drag') and len(parts) >= 4:
            side = _parse_side(parts[2])
            spec = _switch_species_id(parts)
            if side is not None:
                game_state['active_slower_encore'][side] = False
                game_state['forecast_after_suppressor'][side] = False
                game_state['grudge_active'][side] = False
                pre_truant_desync[side] = False
                last_switch_side = side
                if tag == 'drag':
                    last_drag_side = side
                elif tag == 'switch':
                    replaced_sides.add(side)
                if tag == 'switch' and not seen_move:
                    pre_move_switches.append((side, spec))
                # Cause 7B: switch-in item strip of a knocked-off Pokemon holding an item.
                prev_spec = current_species.get(side, '')
                if prev_spec != spec:
                    pre_mon = _find_mon_by_species(pre_battle, side, spec)
                    post_mon = _find_mon_by_species(post_battle, side, spec)
                    if (pre_mon and post_mon and pre_mon.get('itemKnockedOff')
                            and pre_mon.get('item') and not post_mon.get('item')):
                        triggers['knock_off_then_trick'] += 1
                    # Cause 10: Gen 3 sleep skippedTime refund on switch-out (data/mods/gen3/conditions.ts:20-23).
                    if prev_spec:
                        pre_out = _find_mon_by_species(pre_battle, side, prev_spec)
                        post_out = _find_mon_by_species(post_battle, side, prev_spec)
                        if pre_out and post_out and pre_out.get('status') == 'slp' and post_out.get('status') == 'slp':
                            pre_ss = pre_out.get('statusState') or {}
                            post_ss = post_out.get('statusState') or {}
                            if int(pre_ss.get('skippedTime') or 0) > 0 or (
                                post_ss.get('time') is not None and pre_ss.get('time') is not None
                                and int(post_ss['time']) > int(pre_ss['time'])
                            ):
                                triggers['sleep_skipped_time_switch_out'] += 1
                current_species[side] = spec
            pending_encore = None
            pending_trick = None
            continue

        if tag == '-hint' and len(parts) >= 3 and 'knocked off' in parts[2].lower():
            # Already counted by pre/post item comparison when visible; avoid double-counting.
            continue

        if tag == '-damage' and len(parts) >= 4:
            target = _parse_side(parts[2])
            rest = '|'.join(parts[3:])
            if target is not None and '0 fnt' in parts[3] and 'spikes' in rest.lower():
                spikes_ko_sides.add(target)
                # Cause 6 fires whenever either entrant of a simultaneous replacement / double switch
                # faints to Spikes before moves execute (note |split| emits two |switch| lines per side).
                if both_switch and not seen_move and not counted_spikes_ko_this_step:
                    triggers['spikes_ko_simultaneous_replacement'] += 1
                    counted_spikes_ko_this_step = True
                    game_state['pending_spikes_ko_runswitch'] = True
            # Infatuation surviving an entrant's Spikes KO (24c80eef sim/battle-actions.ts:195-208,226; sim/battle.ts
            # 2895-2939): the KO is inside switchIn, so no Update runs before the replacement request or the battle's end,
            # and the opposing active's attract stays although its source has left. Counted when it is still there after
            # the step (an |-end| would have removed it); record the source's original slot identity so a chained KO
            # keeps it pending and only the actual source's surviving return is credited as source return.
            if (target is not None and '0 fnt' in parts[3] and 'spikes' in rest.lower() and not attract_ko_counted
                    and _has_volatile(post_battle, 1 - target, 'attract')):
                holder = 1 - target
                src = _resolve_attract_source(post_battle, holder, 'post_battle')
                if src is not None and src[0] == target:
                    triggers['attract_survives_entry_hazard_ko'] += 1
                    attract_ko_counted = True
                    game_state['attract_hazard_ko'] = dict(
                        holder=holder,
                        holder_slot=_active_original_slot(post_battle, holder, 'post_battle'),
                        side=target,
                        source_slot=src[1],
                    )
                    if last_drag_side == target:
                        role_counts['attract_hazard_ko_drag'] = role_counts.get('attract_hazard_ko_drag', 0) + 1
            if target is not None and '0 fnt' in parts[3] and 'recoil' in rest.lower():
                if last_move_actor == target:
                    recoil_faint_actor.add(target)
            continue

        if tag == 'faint' and len(parts) >= 3:
            side = _parse_side(parts[2])
            if side is not None:
                if (pursuit_dbond_activated and pursuit_switching_side is not None
                        and side == 1 - pursuit_switching_side):
                    if ((_living_count(pre_battle, side) == 1 or _living_count(post_battle, side) == 0)
                            and _living_bench_count(pre_battle, pursuit_switching_side) >= 1):
                        triggers['pursuit_destiny_bond_win_check'] += 1
                    pursuit_switching_side = None
                    pursuit_dbond_activated = False
                if game_state['grudge_active'].get(side) and last_move_actor == 1 - side:
                    ko_grudge_defender.add(side)
                game_state['active_slower_encore'][side] = False
                game_state['forecast_after_suppressor'][side] = False
                game_state['grudge_active'][side] = False
                pre_truant_desync[side] = False
            continue

        if tag == '-ability' and len(parts) >= 4:
            actor = _parse_side(parts[2])
            ability_id = toid(parts[3])
            rest_lower = '|'.join(parts[4:]).lower() if len(parts) >= 5 else ''
            if ability_id == 'intimidate' and actor is not None:
                intimidate_ability_actor = actor
                if actor in had_pending_ability_sides and actor not in counted_faster_ability_sides:
                    triggers['faster_entrant_ability_on_replacement'] += 1
                    counted_faster_ability_sides.add(actor)
            elif ('[from] ability: trace' in rest_lower and actor is not None
                    and actor in had_pending_ability_sides and actor not in counted_faster_ability_sides):
                triggers['faster_entrant_ability_on_replacement'] += 1
                counted_faster_ability_sides.add(actor)
            continue

        if tag == '-unboost' and len(parts) >= 5 and toid(parts[3]) == 'atk':
            target = _parse_side(parts[2])
            if target is not None and intimidate_ability_actor == 1 - target:
                intimidate_unboosted.add(target)
                intimidate_ability_actor = None
            continue

        if tag == '-enditem' and len(parts) >= 4 and toid(parts[3]) == 'whiteherb':
            holder = _parse_side(parts[2])
            if holder is not None and holder in intimidate_unboosted:
                triggers['white_herb_intimidate'] += 1
                intimidate_unboosted.discard(holder)
            continue

        if tag == 'cant' and len(parts) >= 3:
            actor = _parse_side(parts[2])
            cant_rest = '|'.join(parts[3:]).lower() if len(parts) >= 4 else ''
            if actor is not None:
                acted_this_turn.add(actor)
                if 'truant' in cant_rest and pre_truant_desync.get(actor) and actor not in counted_truant_desync_sides:
                    triggers['truant_two_state'] += 1
                    counted_truant_desync_sides.add(actor)
                    game_state['truant_desync_this_step'] = True
            intimidate_unboosted.clear()
            intimidate_ability_actor = None
            pending_encore = None
            pending_trick = None
            continue

        if tag == 'move' and len(parts) >= 4:
            # Flush any prior move's Grudge recoil KO check before starting the next move.
            if ko_grudge_defender and recoil_faint_actor:
                for d in list(ko_grudge_defender):
                    if (1 - d) in recoil_faint_actor:
                        triggers['grudge_recoil_ko'] += 1
            ko_grudge_defender.clear()
            recoil_faint_actor.clear()

            seen_move = True
            intimidate_unboosted.clear()
            intimidate_ability_actor = None
            pending_encore = None
            pending_trick = None

            actor = _parse_side(parts[2])
            move_id = toid(parts[3])
            target_ident = parts[4] if len(parts) >= 5 else ''
            target = _parse_side(target_ident)
            extra = '|'.join(parts[5:]).lower() if len(parts) >= 6 else ''
            last_move_actor = actor

            if move_id != 'pursuit':
                pursuit_switching_side = None
                pursuit_dbond_activated = False

            if actor is not None:
                game_state['grudge_active'][actor] = False

                # Truant two-state check: active Truant holder acts while truantTurn != ('truant' in volatiles).
                if pre_truant_desync.get(actor) and actor not in counted_truant_desync_sides:
                    triggers['truant_two_state'] += 1
                    counted_truant_desync_sides.add(actor)
                    game_state['truant_desync_this_step'] = True

                if move_id == 'batonpass':
                    baton_pass_sides.add(actor)

                # Cause 1: Sleep Talk calling a move into Pressure.
                if '[from]' in extra and 'sleep talk' in extra:
                    foe = 1 - actor
                    foe_mon = _find_mon_by_species(post_battle, foe, current_species.get(foe, '')) or _active_mon(post_battle, foe)
                    pre_foe_mon = _find_mon_by_species(pre_battle, foe, current_species.get(foe, '')) or _active_mon(pre_battle, foe)
                    foe_pressure = (
                        toid((foe_mon or {}).get('ability', '')) == 'pressure'
                        or toid((pre_foe_mon or {}).get('ability', '')) == 'pressure'
                    )
                    if foe_pressure:
                        pre_actor = _find_mon_by_species(pre_battle, actor, current_species.get(actor, '')) or _active_mon(pre_battle, actor)
                        post_actor = _find_mon_by_species(post_battle, actor, current_species.get(actor, '')) or _active_mon(post_battle, actor)
                        pre_pp = _move_slot_pp(pre_actor, 'sleeptalk')
                        post_pp = _move_slot_pp(post_actor, 'sleeptalk')
                        if pre_pp is not None and post_pp is not None:
                            if (pre_pp - post_pp) >= 2:
                                triggers['pressure_sleep_talk'] += 1
                            elif pre_pp == 1 and post_pp == 0 and target == foe:
                                triggers['pressure_sleep_talk'] += 1

                # Cause 3: Slower Encore onto a target that already moved this turn.
                if move_id == 'encore':
                    enc_target = target if target is not None else (1 - actor)
                    pending_encore = (actor, enc_target, enc_target in acted_this_turn)

                # Cause 7A: Knock Off then Trick (user or target had itemKnockedOff in pre_battle).
                if move_id == 'trick':
                    trick_target = target if target is not None else (1 - actor)
                    u_mon = _find_mon_by_species(pre_battle, actor, current_species.get(actor, '')) or _active_mon(pre_battle, actor)
                    t_mon = _find_mon_by_species(pre_battle, trick_target, current_species.get(trick_target, '')) or _active_mon(pre_battle, trick_target)
                    either_knocked = bool((u_mon or {}).get('itemKnockedOff') or (t_mon or {}).get('itemKnockedOff'))
                    pending_trick = (actor, trick_target, either_knocked)
                    counted_trick_knockoff_this_step = False

                acted_this_turn.add(actor)
            continue

        if tag == '-singlemove' and len(parts) >= 4 and toid(parts[3]) == 'grudge':
            side = _parse_side(parts[2])
            if side is not None:
                game_state['grudge_active'][side] = True
            continue

        if tag == '-start' and len(parts) >= 4 and toid(parts[3]) == 'encore':
            t = _parse_side(parts[2])
            if pending_encore is not None and t == pending_encore[1] and pending_encore[2]:
                triggers['encore_slower_after_moved'] += 1
                game_state['active_slower_encore'][t] = True
            pending_encore = None
            continue

        if tag == '-end' and len(parts) >= 4 and toid(parts[3]) == 'encore':
            t = _parse_side(parts[2])
            if t is not None and game_state['active_slower_encore'].get(t):
                game_state['encore_ended_this_step'][t] = True
                game_state['active_slower_encore'][t] = False
            continue

        if tag == '-activate' and len(parts) >= 4:
            act_side = _parse_side(parts[2])
            act_rest = '|'.join(parts[3:]).lower()
            if 'move: pursuit' in act_rest and act_side is not None:
                pursuit_switching_side = act_side
                pursuit_dbond_activated = False
            elif 'move: destiny bond' in act_rest and act_side is not None and act_side == pursuit_switching_side:
                pursuit_dbond_activated = True
            elif pending_trick is not None and pending_trick[2] and not counted_trick_knockoff_this_step:
                if 'trick' in '|'.join(parts[2:]).lower():
                    triggers['knock_off_then_trick'] += 1
                    counted_trick_knockoff_this_step = True
            continue

        if tag == '-item' and pending_trick is not None and pending_trick[2] and not counted_trick_knockoff_this_step:
            rest = '|'.join(parts[2:]).lower()
            if 'trick' in rest:
                triggers['knock_off_then_trick'] += 1
                counted_trick_knockoff_this_step = True
            continue

    # Flush final move's Grudge recoil KO check.
    if ko_grudge_defender and recoil_faint_actor:
        for d in list(ko_grudge_defender):
            if (1 - d) in recoil_faint_actor:
                triggers['grudge_recoil_ko'] += 1

    # Truant two-state: Baton Pass copying volatiles['truant'] to a recipient.
    for side in baton_pass_sides:
        if pre_has_truant_vol.get(side) and side not in counted_truant_desync_sides:
            post_mon = _active_mon(post_battle, side)
            post_spec = toid((post_mon.get('set') or {}).get('species', '')) if post_mon else ''
            if post_mon and post_spec != pre_active_species.get(side, '') and 'truant' in (post_mon.get('volatiles') or {}):
                triggers['truant_two_state'] += 1
                counted_truant_desync_sides.add(side)
                game_state['truant_desync_this_step'] = True

    # Carry forward suspended faster-entrant Intimidate/Trace runSwitch across Spikes-KO replacement steps.
    if counted_spikes_ko_this_step:
        switched_sides = {s for s, _ in pre_move_switches}
        for surv_side in switched_sides - spikes_ko_sides:
            surv_mon = _active_mon(post_battle, surv_side)
            if surv_mon and toid(surv_mon.get('ability', '')) in ('intimidate', 'trace'):
                game_state['pending_spikes_ko_ability_sides'].add(surv_side)
    elif had_pending_ability_sides and spikes_ko_sides and not seen_move:
        # Chain Spikes KO on replacement: keep suspended faster side(s) pending for next replacement.
        for surv_side in had_pending_ability_sides - spikes_ko_sides - counted_faster_ability_sides:
            game_state['pending_spikes_ko_ability_sides'].add(surv_side)

    # Causes 4 & 5: Simultaneous Turn > 0 double-faint replacements (weather setters; Forecast vs suppressor).
    if both_forced and len(pre_move_switches) >= 2:
        # Take the first switch per side in this replacement window.
        first_by_side: dict[int, str] = {}
        for side, spec in pre_move_switches:
            if side not in first_by_side:
                first_by_side[side] = spec
        if 0 in first_by_side and 1 in first_by_side and not spikes_ko_sides:
            m0 = _find_mon_by_species(post_battle, 0, first_by_side[0]) or _find_mon_by_species(pre_battle, 0, first_by_side[0])
            m1 = _find_mon_by_species(post_battle, 1, first_by_side[1]) or _find_mon_by_species(pre_battle, 1, first_by_side[1])
            a0 = toid((m0 or {}).get('ability', ''))
            a1 = toid((m1 or {}).get('ability', ''))
            if a0 in WEATHER_ABILITIES and a1 in WEATHER_ABILITIES:
                triggers['simultaneous_weather_switch_in'] += 1
            if pre_weather in ACTIVE_FORECAST_WEATHERS:
                if a0 == 'forecast' and a1 in SUPPRESSOR_ABILITIES:
                    triggers['forecast_vs_air_lock_double_faint'] += 1
                    game_state['forecast_after_suppressor'][0] = True
                elif a1 == 'forecast' and a0 in SUPPRESSOR_ABILITIES:
                    triggers['forecast_vs_air_lock_double_faint'] += 1
                    game_state['forecast_after_suppressor'][1] = True

    # Cause 8: Equal-Speed switch-ins from Showdown's chance audit.
    # Deduplicate (entry_tie, run_switch_tie) when both audit the same step's entry coin.
    seen_entry_raw: int | None = None
    for event in chance_audit or ():
        if event.get('kind') != 'COUPLED':
            continue
        role = event.get('role')
        if role not in EQUAL_SPEED_STEP_ROLES:
            continue
        role_counts[role] = role_counts.get(role, 0) + 1
        raw = event.get('raw')
        if raw not in (0, 1):
            continue
        if role == 'run_switch_tie' and seen_entry_raw == raw:
            continue
        if role == 'entry_tie':
            seen_entry_raw = raw
        triggers['equal_speed_switch_in'] += 1
        order_counts['p1_first' if raw == 0 else 'p2_first'] += 1
        if role == 'drag_entry_tie':
            order_counts['phazing_drag_ties'] += 1

    game_state['last_step_phazing_drag_ties'] = order_counts['phazing_drag_ties']
    # The kept infatuation's recorded source came back as the replacement and survived entry: the holder is the same
    # Pokemon and still infatuated by that recorded source after this step's Update (December keeps it when the source
    # is active again; a second hazard KO keeps the pending relation across the chain without crediting a return, and a
    # third-party replacement ends it and earns no credit).
    if pending_attract_ko is not None:
        p_holder = pending_attract_ko['holder']
        p_holder_slot = pending_attract_ko['holder_slot']
        p_side = pending_attract_ko['side']
        p_source_slot = pending_attract_ko['source_slot']
        pre_src = _resolve_attract_source(pre_battle, p_holder, 'pre_battle')
        post_src = _resolve_attract_source(post_battle, p_holder, 'post_battle')
        same_relation = (
            pre_src == (p_side, p_source_slot)
            and post_src == (p_side, p_source_slot)
            and _active_original_slot(pre_battle, p_holder, 'pre_battle') == p_holder_slot
            and _active_original_slot(post_battle, p_holder, 'post_battle') == p_holder_slot
        )
        post_side_active = _active_mon(post_battle, p_side)
        post_side_slot = _active_original_slot(post_battle, p_side, 'post_battle')
        post_side_alive = bool(post_side_active) and not post_side_active['fainted'] and post_side_active['hp'] > 0
        if same_relation and p_side in replaced_sides and post_side_slot == p_source_slot and post_side_alive:
            triggers['attract_hazard_ko_source_returns'] += 1
        elif same_relation and game_state['attract_hazard_ko'] is None and not post_side_alive:
            game_state['attract_hazard_ko'] = dict(pending_attract_ko)
    return dict(triggers=triggers, order_counts=order_counts, role_counts=role_counts)


# ---------------------------------------------------------------------------
# First-divergence mismatch attribution.

def _diff_field_kinds(first_divergence) -> set[str]:
    if not isinstance(first_divergence, list):
        return set()
    return {str(d.get('field', '')).rsplit(':', 1)[-1] for d in first_divergence if isinstance(d, dict)}


_SWITCH_TIE_CHOICES = frozenset({'switch', 'instaswitch', 'runSwitch'})
_UNAMBIGUOUS_SWITCH_TIE_ROLES = frozenset({'entry_tie', 'run_switch_tie'})
_REPEATED_ROLE_KEY_RE = re.compile(r'([a-z_]+):(0|[1-9][0-9]*)\Z')


def _has_independent_switch_tie_provenance(last_audit: list[dict], *, side: int) -> bool:
    """Return True only when last_audit records a genuine coupled switch_tie without preparation aliasing."""
    saw_switch_tie = False
    for e in last_audit:
        if not isinstance(e, dict) or e.get('kind') != 'COUPLED':
            continue
        role = e.get('role')
        if role == 'before_turn_move_tie':
            return False
        if role == 'switch_tie' and type(e.get('side')) is int and e['side'] == side:
            saw_switch_tie = True
    return saw_switch_tie


def _unresolved_switch_in_evidence(last_audit: list[dict] | None) -> bool:
    """Return True only when an UNRESOLVED audit row independently evidences a switch-in tie."""
    events = [e for e in (last_audit or ()) if isinstance(e, dict)]
    for e in events:
        if e.get('kind') != 'UNRESOLVED':
            continue
        role = e.get('role')
        detail = e.get('detail')
        if role == 'TIE_ORDER':
            if (
                type(detail) is list
                and len(detail) >= 2
                and all(type(item) is str and item in _SWITCH_TIE_CHOICES for item in detail)
            ):
                return True
        elif role == 'ENTRY_TIE_OVERFLOW':
            if type(detail) is dict and type(detail.get('runSwitchIdx')) is int and detail['runSwitchIdx'] >= 0:
                return True
        elif role == 'REPEATED_ROLE':
            if type(detail) is not str:
                continue
            match = _REPEATED_ROLE_KEY_RE.fullmatch(detail)
            if match is None:
                continue
            key_role, key_side = match.group(1), int(match.group(2))
            if key_role in _UNAMBIGUOUS_SWITCH_TIE_ROLES:
                return True
            if key_role == 'switch_tie' and _has_independent_switch_tie_provenance(events, side=key_side):
                return True
    return False


def attribute_mismatch(row: dict, last_step_triggers: dict[str, int], game_state: dict,
                       *, last_audit: list[dict] | None = None) -> str | None:
    """Attribute a non-matched game's first divergence to one of the fixed causes, or None."""
    status = row.get('status')
    if is_matched_status(status) or status in HARNESS_ERROR_STATUSES or status == 'REQUEST_CAP':
        return None
    if status == 'UNRESOLVED_INITIAL_CHANCE':
        return None
    if status == 'UNRESOLVED_CHANCE_ROLE':
        return 'equal_speed_switch_in' if _unresolved_switch_in_evidence(last_audit) else None
    fields = _diff_field_kinds(row.get('first_divergence'))

    if (last_step_triggers.get('attract_survives_entry_hazard_ko', 0) > 0
            or last_step_triggers.get('attract_hazard_ko_source_returns', 0) > 0) and (
        fields & {'attract', 'volatile', 'hp', 'pp'} or not fields
    ):
        return ('attract_hazard_ko_source_returns' if last_step_triggers.get('attract_hazard_ko_source_returns', 0) > 0
                else 'attract_survives_entry_hazard_ko')
    if game_state.get('attract_hazard_ko_followup') and (fields & {'attract', 'volatile', 'hp', 'pp'}):
        return 'attract_survives_entry_hazard_ko'
    if last_step_triggers.get('pursuit_destiny_bond_win_check', 0) > 0 and (
        fields & {'active', 'active_party_indices', 'hp', 'fainted', 'winner', 'done', 'weather', 'boosts'} or not fields
    ):
        return 'pursuit_destiny_bond_win_check'
    if last_step_triggers.get('faster_entrant_ability_on_replacement', 0) > 0:
        return 'faster_entrant_ability_on_replacement'
    if game_state.get('faster_ability_followup_sides') and (fields & {'boosts', 'ability', 'hp', 'item'}):
        return 'faster_entrant_ability_on_replacement'
    if last_step_triggers.get('spikes_ko_simultaneous_replacement', 0) > 0:
        return 'spikes_ko_simultaneous_replacement'
    if game_state.get('spikes_ko_followup_step') and (fields & {'boosts', 'hp', 'weather', 'item', 'active_party_indices'}):
        return 'spikes_ko_simultaneous_replacement'
    if last_step_triggers.get('truant_two_state', 0) > 0 and (
        fields & {'hp', 'pp', 'truant_loaf', 'volatile', 'status', 'boosts'} or not fields
    ):
        return 'truant_two_state'
    if game_state.get('truant_desync_followup') and (fields & {'hp', 'pp', 'truant_loaf', 'volatile'}):
        return 'truant_two_state'
    if last_step_triggers.get('forecast_vs_air_lock_double_faint', 0) > 0:
        return 'forecast_vs_air_lock_double_faint'
    if any(game_state.get('forecast_after_suppressor', {}).values()) and (fields & {'types', 'hp'}):
        return 'forecast_vs_air_lock_double_faint'
    if last_step_triggers.get('simultaneous_weather_switch_in', 0) > 0 and (fields & {'weather', 'hp'} or not fields):
        return 'simultaneous_weather_switch_in'
    if last_step_triggers.get('white_herb_intimidate', 0) > 0 and (fields & {'item', 'boosts', 'hp'} or not fields):
        return 'white_herb_intimidate'
    if last_step_triggers.get('knock_off_then_trick', 0) > 0 and (fields & {'item', 'item_knocked', 'choice_move', 'legal_actions'} or not fields):
        return 'knock_off_then_trick'
    if last_step_triggers.get('encore_slower_after_moved', 0) > 0 and (fields & {'encore_counter', 'encore_move', 'legal_actions'} or not fields):
        return 'encore_slower_after_moved'
    if (any(game_state.get('encore_ended_this_step', {}).values()) or any(game_state.get('active_slower_encore', {}).values())) and (
        fields & {'encore_counter', 'encore_move', 'legal_actions'}
    ):
        return 'encore_slower_after_moved'
    if last_step_triggers.get('pressure_sleep_talk', 0) > 0 and (fields & {'pp', 'legal_actions'} or not fields):
        return 'pressure_sleep_talk'
    if last_step_triggers.get('sleep_skipped_time_switch_out', 0) > 0 and (fields & {'status_counter', 'status'} or not fields):
        return 'sleep_skipped_time_switch_out'
    if last_step_triggers.get('grudge_recoil_ko', 0) > 0 and (fields & {'pp', 'legal_actions'} or not fields):
        return 'grudge_recoil_ko'
    # Phazing drag_entry_tie is simulator-side only and never a mismatch cause on its own.
    if last_step_triggers.get('equal_speed_switch_in', 0) > int(game_state.get('last_step_phazing_drag_ties', 0)):
        return 'equal_speed_switch_in'
    return None


class GameStepObserver:
    """Step observer plugged into gpu_engine.fidelity.run_one_game for one worker."""

    def __init__(self):
        self.triggers = empty_trigger_counts()
        self.order_counts = empty_order_counts()
        self.role_counts: Counter = Counter()
        self._game_state: dict = new_game_tracker_state()
        self._last_triggers: dict[str, int] = empty_trigger_counts()
        self._last_audit: list[dict] = []

        self.begin_game()

    def reset_game(self):
        self._game_state = new_game_tracker_state()
        self._last_triggers = empty_trigger_counts()
        self._last_audit = []

    def begin_game(self):
        """Start one pair's own record (its triggers, orders, firings and comparison digest). The worker calls it
        before each game, so a game that fails before its initial snapshot never inherits the previous record."""
        self._pair_triggers = empty_trigger_counts()
        self._pair_orders = dict(empty_order_counts(), drag_p1_first=0, drag_p2_first=0)
        self._pending: dict[str, int] = {}
        self._pending_step = None
        self._firings: list[dict] = []
        self._digest = hashlib.sha256(COMPARISON_DIGEST_SCHEMA.encode() + b'\n')
        self._digest_steps = 0

    def _merge(self, found: dict, step: int | None = None):
        self._last_triggers = found['triggers']
        for k, v in found['triggers'].items():
            self.triggers[k] += v
            self._pair_triggers[k] += v
        for k, v in found['order_counts'].items():
            self.order_counts[k] += v
            self._pair_orders[k] = self._pair_orders.get(k, 0) + v
        for k, v in found['role_counts'].items():
            self.role_counts[k] += v
        self._flush_pending()
        self._pending = {k: v for k, v in found['triggers'].items() if v}
        self._pending_step = step

    def _count_drag_orders(self, events):
        # Drag (phazing) entry ties by order, read from the same audit events the detector reads.
        for e in events or ():
            if e.get('kind') == 'COUPLED' and e.get('role') == 'drag_entry_tie' and e.get('raw') in (0, 1):
                self._pair_orders['drag_p1_first' if e['raw'] == 0 else 'drag_p2_first'] += 1

    def _flush_pending(self, checked=None):
        kinds = None if checked is None else {str(f).rsplit(':', 1)[-1] for f in checked}
        for cause, count in sorted(self._pending.items()):
            fields = [] if kinds is None else sorted(kinds & set(CONSEQUENTIAL_FIELDS.get(cause, ())))
            self._firings.append(dict(cause=cause, step=self._pending_step, count=count,
                                      observed=bool(fields), fields=fields))
        self._pending = {}

    def on_compared(self, game, index, state, maps, events, checked):
        """Called by fidelity.run_one_game after each comparison (index -1: the initial one): extends the pair's
        comparison digest with (state digest, legal-map digest, chance roles consumed) and settles the step's
        firings as observed or not by the fields the comparator checked."""
        if self._pending_step == index:
            self._flush_pending(checked)
        record = [index, state_digest(state), legal_map_digest(maps), chance_roles(events)]
        self._digest.update(json.dumps(record, sort_keys=True, separators=(',', ':')).encode() + b'\n')
        self._digest_steps += 1

    def game_record(self, row: dict) -> dict:
        """The pair's row fields beyond the earlier six (RANDOM_ROW_KEYS). Firings whose step never reached a
        comparison are kept as not observed."""
        self._flush_pending()
        unresolved = [e.get('role') for e in (row.get('last_step') or {}).get('chance_audit', ())
                      if e.get('kind') == 'UNRESOLVED']
        unresolved += [e.get('role') for e in row.get('initial_chance_audit') or () if e.get('kind') == 'INITIAL_RANDOM']
        step = row.get('mismatch_step')
        return dict(
            mismatch_step=step if type(step) is int else None,
            triggers=dict(self._pair_triggers),
            order_counts=dict(self._pair_orders),
            unresolved_roles=[str(r) for r in unresolved],
            comparison_digest=self._digest.hexdigest(),
            digest_steps=self._digest_steps,
            firings=list(self._firings),
        )

    def on_initial(self, game, snapshot, initial_events, original, vocab):
        self.reset_game()
        self._last_audit = list(initial_events or ())
        battle = snapshot.bridge_snapshot['battle']
        self._merge(detect_initial_triggers(battle, initial_events), step=-1)

    def on_step(self, game, index, pre_snapshot, post_snapshot, step_log, native, events, original, vocab):
        self._last_audit = list(events or ())
        pre_battle = pre_snapshot.bridge_snapshot['battle']
        post_battle = post_snapshot.bridge_snapshot['battle']
        pre_requests = pre_snapshot.bridge_snapshot.get('boundaryRequests')
        found = detect_step_triggers(
            pre_battle, post_battle, step_log, native, events, self._game_state, pre_requests=pre_requests
        )
        self._merge(found, step=index)
        self._count_drag_orders(events)

    def on_step_error(self, game, index, pre_snapshot, native, events, failure, original, vocab):
        self._last_audit = list(events or ())
        self._last_triggers = empty_trigger_counts()
        # Still record any equal-Speed coupled events audited before the error.
        for event in events or ():
            if event.get('kind') == 'COUPLED' and event.get('role') in EQUAL_SPEED_STEP_ROLES:
                role = event['role']
                self.role_counts[role] += 1

    def attribute(self, row: dict) -> str | None:
        return attribute_mismatch(row, self._last_triggers, self._game_state, last_audit=self._last_audit)


# ---------------------------------------------------------------------------
# Grudge census (December generator sets: all species, all roles).

class SourceCommitMismatch(pgr.Refused):
    """V2_SOURCE_COMMIT names a commit other than the one the repository checkout has checked out."""


def _checkout_source_commit() -> str | None:
    """The repository commit read from its git metadata by code, or None when the source is not a checkout."""
    from pokezero.local_showdown import checkout_simulator_revision
    return checkout_simulator_revision(ROOT)


def source_commit_identity() -> tuple[str, bool]:
    """(commit, verified). The run's independent identity is the source-file hashes recomputed in-process from the
    files actually loaded (source_file_hashes, combined into source_sha256); the commit is a label beside it.

    Where the repository is a git checkout, the commit is read from it by code (verified=True), and a V2_SOURCE_COMMIT
    that names another commit is refused (SourceCommitMismatch). Without a checkout (a source archive), the
    V2_SOURCE_COMMIT string, or 'unknown', is recorded as claimed, not verified (verified=False); no check reads it."""
    claimed = os.environ.get('V2_SOURCE_COMMIT') or None
    actual = _checkout_source_commit()
    if actual is not None:
        if claimed is not None and claimed != actual:
            raise SourceCommitMismatch(f'V2_SOURCE_COMMIT={claimed!r} differs from the checkout commit {actual!r}')
        return actual, True
    return claimed or 'unknown', False


def _resolve_source_commit() -> str:
    return source_commit_identity()[0]


class ShowdownRevisionMismatch(pgr.Refused):
    """An explicit simulator revision that is not the commit the Showdown checkout has checked out."""

    def __init__(self, explicit, actual):
        super().__init__(f'simulator revision {explicit!r} was given, but the checkout has '
                         f'{actual if actual is not None else "no readable commit"} checked out')


def _checkout_commit(showdown_root: Path) -> str | None:
    """The commit a Showdown checkout has checked out, read from its git metadata by code, or None."""
    from pokezero.local_showdown import checkout_simulator_revision
    return checkout_simulator_revision(showdown_root)


def _resolve_showdown_commit(showdown_root: Path, explicit: str | None = None) -> str:
    """The Showdown checkout's own commit, read from its git metadata. An explicit revision is only a cross-check,
    never the source: it is refused (ShowdownRevisionMismatch) unless it equals the commit read from the checkout."""
    actual = _checkout_commit(showdown_root)
    if explicit:
        if actual is None or explicit != actual:
            raise ShowdownRevisionMismatch(explicit, actual)
        return actual
    return actual if actual is not None else 'unknown'


def _require_engine_revision(showdown_root: Path, explicit: str | None) -> str:
    """The gate runs at the engine's pinned simulator revision: the checkout's commit, read by code, must be
    ENGINE_MECHANICS_REVISION (ShowdownRevisionMismatch otherwise), and an explicit revision must equal it."""
    from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
    commit = _resolve_showdown_commit(showdown_root, explicit)
    if commit != ENGINE_MECHANICS_REVISION:
        raise ShowdownRevisionMismatch(ENGINE_MECHANICS_REVISION, None if commit == 'unknown' else commit)
    return commit


class CompiledTreeMismatch(pgr.Refused):
    """A Showdown checkout whose compiled tree (dist) is not the one the engine's rule set pins."""

    def __init__(self, expected, actual):
        super().__init__(f"the checkout's compiled tree (dist) measures {actual}, but the engine's rule set pins "
                         f'{expected}: git metadata names a commit, it does not show the files the simulator runs')


def _measure_compiled_tree(showdown_root: Path) -> str:
    """sha256 of the checkout's compiled tree, measured from the files: every .js and .json file under dist, in sorted
    path order, each as its '/'-joined relative path, a NUL byte and the sha256 digest of its bytes. The same
    measure as gpu_engine/gender_policy.cjs compiledTree, which the declared route runs."""
    dist = Path(showdown_root) / 'dist'
    if not dist.is_dir():
        raise CompiledTreeMismatch(_engine_compiled_tree_pin(), 'nothing (no dist directory)')
    files = sorted(str(p) for p in dist.rglob('*') if p.is_file() and not p.is_symlink() and p.suffix in ('.js', '.json'))
    digest = hashlib.sha256()
    for name in files:
        path = Path(name)
        digest.update(path.relative_to(dist).as_posix().encode() + b'\0')
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def _engine_compiled_tree_pin() -> str:
    """The compiled tree the rule-set registry pins for the engine's mechanics revision (exactly one record)."""
    from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
    from pokezero import rulesets
    pins = {record.simulator_compiled_tree_sha256 for record in rulesets.RULESETS.values()
            if record.mechanics_revision == ENGINE_MECHANICS_REVISION}
    if len(pins) != 1:
        raise pgr.Refused(f'no single rule-set compiled-tree pin for the engine revision {ENGINE_MECHANICS_REVISION}')
    return next(iter(pins))


def _require_engine_compiled_tree(showdown_root: Path) -> str:
    """The checkout's measured compiled tree must be the engine's pinned one (CompiledTreeMismatch otherwise)."""
    expected, actual = _engine_compiled_tree_pin(), _measure_compiled_tree(showdown_root)
    if actual != expected:
        raise CompiledTreeMismatch(expected, actual)
    return actual


def _require_committed_path(path: Path, committed: Path, flag: str) -> Path:
    """The gate reads its declarations and directed scenarios only from the committed files, which source_sha256
    covers; any other path is refused."""
    if Path(path).resolve() != Path(committed).resolve():
        raise pgr.Refused(f'{flag}: only the committed {committed.relative_to(ROOT)} is admitted, not {path}')
    return committed


def run_grudge_census(
    showdown_root: Path,
    *,
    out_census: Path | None = None,
    out_receipt: Path | None = None,
    job_name: str | None = None,
    showdown_commit: str | None = None,
) -> dict:
    """Exhaustive census of December (24c80eef) generator sets proving 0 sets carry Grudge."""
    showdown_root = Path(showdown_root)
    showdown_commit = _resolve_showdown_commit(showdown_root, showdown_commit)
    sets_path = showdown_root / 'data/random-battles/gen3/sets.json'
    teams_ts_path = showdown_root / 'data/random-battles/gen3/teams.ts'
    teams_js_path = showdown_root / 'dist/data/random-battles/gen3/teams.js'

    sets_data = json.loads(sets_path.read_text(encoding='utf-8'))
    sets_sha = sha256_file(sets_path)
    teams_ts_text = teams_ts_path.read_text(encoding='utf-8')
    teams_ts_sha = sha256_file(teams_ts_path)
    teams_js_text = teams_js_path.read_text(encoding='utf-8')
    teams_js_sha = sha256_file(teams_js_path)

    species_count = 0
    roles_count = 0
    movepool_slots_count = 0
    unique_moves: set[str] = set()
    grudge_hits: list[dict] = []

    for species, entry in sorted(sets_data.items()):
        species_count += 1
        for role_idx, role in enumerate(entry.get('sets') or ()):
            roles_count += 1
            role_name = role.get('role', f'role_{role_idx}')
            movepool = role.get('movepool') or ()
            for move in movepool:
                movepool_slots_count += 1
                mid = toid(move)
                unique_moves.add(mid)
                if mid == 'grudge':
                    grudge_hits.append(dict(species=species, role=role_name, move=move))
        # Also check any top-level moves key if present.
        for move in entry.get('moves') or ():
            movepool_slots_count += 1
            mid = toid(move)
            unique_moves.add(mid)
            if mid == 'grudge':
                grudge_hits.append(dict(species=species, role='_top_level', move=move))

    grudge_in_teams_ts = len(re.findall(r'\bgrudge\b', teams_ts_text, flags=re.IGNORECASE))
    grudge_in_teams_js = len(re.findall(r'\bgrudge\b', teams_js_text, flags=re.IGNORECASE))

    # Cross-check through pokezero.search_tables.load_source('sets-24c80eef', showdown_root).
    sys.path.insert(0, str(ROOT / 'src'))
    variant_check: dict = dict(checked=False)
    try:
        from pokezero import search_tables
        src = search_tables.load_source('sets-24c80eef', showdown_root)
        total_variants = 0
        grudge_variants: list[dict] = []
        for sp, universe in src.universes.items():
            for v in universe.variants:
                total_variants += 1
                if any(toid(m) == 'grudge' for m in v.moves):
                    grudge_variants.append(dict(species=sp, variant_id=v.variant_id, moves=list(v.moves)))
        variant_check = dict(
            checked=True,
            pin='sets-24c80eef',
            source_hash=src.metadata.source_hash,
            species_count=len(src.universes),
            total_variants=total_variants,
            grudge_variants=len(grudge_variants),
            grudge_variant_hits=grudge_variants,
        )
    except Exception as exc:
        variant_check = dict(checked=False, error=str(exc))

    census = dict(
        schema=CENSUS_SCHEMA,
        showdown_commit=showdown_commit,
        generator_files=dict(
            sets_json=dict(path='data/random-battles/gen3/sets.json', sha256=sets_sha),
            teams_ts=dict(path='data/random-battles/gen3/teams.ts', sha256=teams_ts_sha),
            teams_js=dict(path='dist/data/random-battles/gen3/teams.js', sha256=teams_js_sha),
        ),
        species_count=species_count,
        roles_count=roles_count,
        movepool_slots_count=movepool_slots_count,
        unique_moves_count=len(unique_moves),
        grudge_sets=len(grudge_hits),
        grudge_hits=grudge_hits,
        grudge_mentions_in_teams_ts=grudge_in_teams_ts,
        grudge_mentions_in_teams_js=grudge_in_teams_js,
        variant_port_check=variant_check,
        unique_moves=sorted(unique_moves),
        conclusion='NO_SET_CARRIES_GRUDGE' if (
            len(grudge_hits) == 0 and grudge_in_teams_ts == 0 and grudge_in_teams_js == 0
            and variant_check.get('grudge_variants', 0) == 0
        ) else 'GRUDGE_FOUND',
    )

    if out_census is not None:
        out_census = Path(out_census)
        out_census.parent.mkdir(parents=True, exist_ok=True)
        out_census.write_text(json.dumps(census, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        census_sha = sha256_file(out_census)
        if out_receipt is not None:
            out_receipt = Path(out_receipt)
            source_commit = _resolve_source_commit()
            receipt = dict(
                schema=CENSUS_RECEIPT_SCHEMA,
                generated_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                source_commit=source_commit,
                showdown_commit=showdown_commit,
                job_name=job_name,
                census_file=str(out_census.relative_to(ROOT)) if out_census.is_relative_to(ROOT) else str(out_census),
                census_sha256=census_sha,
                sets_json_sha256=sets_sha,
                teams_ts_sha256=teams_ts_sha,
                teams_js_sha256=teams_js_sha,
                species_count=species_count,
                roles_count=roles_count,
                grudge_sets=len(grudge_hits),
                conclusion=census['conclusion'],
            )
            out_receipt.write_text(json.dumps(receipt, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    return census


# ---------------------------------------------------------------------------
# Parallel N-pair random-play runner (scales gpu_engine/fidelity.py).

def _worker_run_slice(args: dict) -> dict:
    """Run one contiguous slice of games in its own process with a warm LocalShowdownEnv."""
    sys.path.insert(0, str(ROOT / 'src'))
    import jax
    import jax.numpy as j
    from gpu_engine import fidelity as F, transition
    from pokezero.local_showdown import LocalShowdownConfig, LocalShowdownEnv
    from pokezero.observation import ObservationFeatureMasks

    t0 = time.monotonic()
    pool_path = Path(args['pool_path'])
    showdown = Path(args['showdown'])
    node = args['node']
    format_id = args['format_id']
    lo_offset = args['lo_offset']
    hi_offset = args['hi_offset']
    first_game = args['first_game']
    turn_cap = args['turn_cap']
    request_cap = args['request_cap']
    full_state = args['full_state']
    packed_slice = args['packed_slice']
    jsonl_path = Path(args['jsonl_path'])

    with np.load(pool_path, allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata_utf8'].tobytes())
        pool = {k: archive[k] for k in archive.files if k != 'metadata_utf8'}

    n = hi_offset - lo_offset
    lo_game = first_game + lo_offset
    hi_game = first_game + hi_offset

    table = transition.tables_from_metadata(metadata)
    F.reference_actions.table = table
    base = transition.state_from_pool(pool, np.arange(2 * lo_game, 2 * hi_game).reshape(n, 2), seed=719)
    base = base._replace(keys=jax.vmap(lambda g: jax.random.fold_in(jax.random.PRNGKey(719), g))(j.arange(lo_game, hi_game)))
    base = F.initialize_comparison_genders(base, metadata, showdown, node, np.arange(lo_game, hi_game))
    base = jax.block_until_ready(transition.initialize(base, table))
    advance = jax.jit(lambda s, a: transition.step(s, a, table))

    observer = GameStepObserver()
    status_counts: Counter = Counter()
    mismatches_by_cause = empty_trigger_counts()
    first_divergences: list[dict] = []
    unattributed_samples: list[dict] = []
    unattributed_count = 0
    harness_errors = 0
    skips = 0

    def open_warm(folder: Path):
        bridge = folder / 'bridge.mjs'
        bridge.write_text('await import(' + json.dumps((ROOT / 'gpu_engine/fidelity_bridge.mjs').as_uri()) + ');\n')
        control = folder / 'chance.json'
        audit = folder / 'chance-audit.jsonl'
        initializing = folder / 'initializing.json'
        env = LocalShowdownEnv(LocalShowdownConfig(
            showdown_root=showdown,
            node_binary=node,
            bridge_path=bridge,
            feature_masks=ObservationFeatureMasks(transition_token_budget=0),
        ))
        return (folder, control, audit, initializing, env)

    with tempfile.TemporaryDirectory(prefix=f'pokezero-pingate-w{args["worker_id"]}-') as tmp, jsonl_path.open('w') as stream:
        folder = Path(tmp)
        warm = open_warm(folder)
        try:
            for local_idx in range(n):
                offset = lo_offset + local_idx
                game = first_game + offset
                state = jax.tree.map(lambda x: x[local_idx:local_idx + 1], base)
                observer.begin_game()
                row, needs_reset = F.run_one_game(
                    state,
                    packed_slice[2 * local_idx]['packed'],
                    packed_slice[2 * local_idx + 1]['packed'],
                    metadata,
                    showdown,
                    node,
                    format_id,
                    advance,
                    game=game,
                    seed_offset=offset,
                    turn_cap=turn_cap,
                    request_cap=request_cap,
                    full_state=full_state,
                    compact=True,
                    step_observer=observer,
                    warm=warm,
                )
                status = row['status']
                status_counts[status] += 1
                if status in HARNESS_ERROR_STATUSES:
                    harness_errors += 1
                elif not is_matched_status(status):
                    step_num = int(row.get('mismatch_step', 0) or 0)
                    cause = observer.attribute(row) if status != 'REQUEST_CAP' else None
                    row['attributed_cause'] = cause
                    raw_diffs = row.get('first_divergence')
                    seen_fields: set[str] = set()
                    if isinstance(raw_diffs, list):
                        for d in raw_diffs:
                            if isinstance(d, dict) and d.get('field'):
                                fld = str(d['field']).strip().replace('*', '').replace('?', '')
                                if fld and fld not in seen_fields:
                                    seen_fields.add(fld)
                                    first_divergences.append(dict(pair=int(game), step=step_num, field=fld, cause=cause))
                    if not seen_fields:
                        first_divergences.append(dict(pair=int(game), step=step_num, field=str(status), cause=cause))
                    if cause is not None:
                        mismatches_by_cause[cause] += 1
                    else:
                        unattributed_count += 1
                        if len(unattributed_samples) < 50:
                            unattributed_samples.append(dict(
                                game_id=game,
                                status=status,
                                turn=row.get('gpu_ordinary_turns'),
                                mismatch_step=step_num,
                                first_divergence=row.get('first_divergence'),
                                unresolved=[e for e in (row.get('last_step') or {}).get('chance_audit', []) if e.get('kind') == 'UNRESOLVED'],
                                log_tail=(row.get('native_log_tail') or [])[-25:],
                            ))
                stream.write(json.dumps(dict(
                    game_id=game,
                    status=status,
                    ordinary_turns=row.get('gpu_ordinary_turns'),
                    request_steps=row.get('request_steps'),
                    attributed_cause=row.get('attributed_cause'),
                    first_divergence=row.get('first_divergence'),
                    **observer.game_record(row),
                )) + '\n')
                if (local_idx + 1) % 50 == 0 or local_idx + 1 == n:
                    stream.flush()
                if needs_reset:
                    try:
                        warm[4].close()
                    except Exception:
                        pass
                    warm = open_warm(folder)
        finally:
            try:
                warm[4].close()
            except Exception:
                pass

    return dict(
        worker_id=args['worker_id'],
        games=n,
        wall_seconds=round(time.monotonic() - t0, 3),
        status_counts=dict(status_counts),
        triggers=observer.triggers,
        order_counts=observer.order_counts,
        role_counts=dict(observer.role_counts),
        mismatches_by_cause=mismatches_by_cause,
        first_divergences=first_divergences,
        unattributed_mismatches=unattributed_count,
        unattributed_samples=unattributed_samples,
        harness_errors=harness_errors,
        skips=skips,
        jsonl_path=str(jsonl_path),
    )


def _warmup_compile_cache(pool_path: Path, first_game: int, cache_dir: Path) -> float:
    """Compile transition.step / action_mask once in parent so spawned workers hit local cache cleanly."""
    import jax
    import jax.numpy as j
    from gpu_engine import transition

    t0 = time.monotonic()
    cache_dir.mkdir(parents=True, exist_ok=True)
    os.environ['JAX_ENABLE_COMPILATION_CACHE'] = 'true'
    os.environ['JAX_COMPILATION_CACHE_DIR'] = str(cache_dir)
    os.environ['JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS'] = '5'
    jax.config.update('jax_compilation_cache_dir', str(cache_dir))

    with np.load(pool_path, allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata_utf8'].tobytes())
        pool = {k: archive[k] for k in archive.files if k != 'metadata_utf8'}
    table = transition.tables_from_metadata(metadata)
    base = transition.state_from_pool(pool, np.array([[2 * first_game, 2 * first_game + 1]], dtype=np.int32), seed=719)
    base = jax.block_until_ready(transition.initialize(base, table))
    _ = jax.block_until_ready(transition.action_mask(base, table))
    advance = jax.jit(lambda s, a: transition.step(s, a, table))
    _ = jax.block_until_ready(advance(base, j.zeros((1, 2), j.int32)))
    return round(time.monotonic() - t0, 3)


def run_random_play(
    pool_path: Path,
    showdown_root: Path,
    node: str,
    out_dir: Path,
    *,
    expected_pool_sha: str | None = None,
    first_game: int = 0,
    games: int = 200,
    turn_cap: int | None = 200,
    request_cap: int = 1000,
    format_id: str = SLEEP_CLAUSE_FORMAT,
    workers: int = 1,
    full_state: bool = True,
) -> dict:
    """Run N-pair exact-match random play on December teams with per-cause trigger counters."""
    from gpu_engine import fidelity as F

    t0 = time.monotonic()
    pool_path = Path(pool_path)
    showdown_root = Path(showdown_root)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    blob = pool_path.read_bytes()
    pool_sha = hashlib.sha256(blob).hexdigest()
    if expected_pool_sha is not None and pool_sha != expected_pool_sha:
        raise ValueError(f'team pool sha {pool_sha} differs from expected {expected_pool_sha}')
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata_utf8'].tobytes())
        pool = {k: archive[k] for k in archive.files if k != 'metadata_utf8'}

    pool_seeds = pool['seeds']
    constructor_range = [int(pool_seeds[0]), int(pool_seeds[-1]) + 1]
    t_recon = time.monotonic()
    packed, roster = F.reconstruct(pool, metadata, showdown_root, node, first_game=first_game, games=games)
    recon_seconds = round(time.monotonic() - t_recon, 3)

    actual_workers = max(1, min(workers, games))
    warmup_seconds = 0.0
    local_cache_dir = out_dir / '.jax-cache'
    if actual_workers > 1:
        warmup_seconds = _warmup_compile_cache(pool_path, first_game, local_cache_dir)
    per = -(-games // actual_workers)
    tasks = []
    for w in range(actual_workers):
        lo = w * per
        hi = min(games, lo + per)
        if lo >= hi:
            continue
        tasks.append(dict(
            worker_id=w,
            pool_path=str(pool_path),
            showdown=str(showdown_root),
            node=node,
            format_id=format_id,
            lo_offset=lo,
            hi_offset=hi,
            first_game=first_game,
            turn_cap=turn_cap,
            request_cap=request_cap,
            full_state=full_state,
            packed_slice=packed[2 * lo:2 * hi],
            jsonl_path=str(out_dir / f'random_play.worker{w}.jsonl'),
        ))

    if len(tasks) == 1:
        worker_results = [_worker_run_slice(tasks[0])]
    else:
        ctx = mp.get_context('spawn')
        with ctx.Pool(processes=len(tasks)) as pool_exec:
            worker_results = pool_exec.map(_worker_run_slice, tasks)

    # Merge worker JSONLs in deterministic game_id order.
    merged_jsonl = out_dir / 'random_play.jsonl'
    with merged_jsonl.open('w', encoding='utf-8') as out_stream:
        for res in sorted(worker_results, key=lambda r: r['worker_id']):
            wp = Path(res['jsonl_path'])
            out_stream.write(wp.read_text(encoding='utf-8'))
            wp.unlink()

    status_counts: Counter = Counter()
    triggers = empty_trigger_counts()
    order_counts = empty_order_counts()
    role_counts: Counter = Counter()
    mismatches_by_cause = empty_trigger_counts()
    first_divergences: list[dict] = []
    unattributed_samples: list[dict] = []
    unattributed_count = 0
    harness_errors = 0
    skips = 0

    for res in sorted(worker_results, key=lambda r: r['worker_id']):
        status_counts.update(res['status_counts'])
        for k, v in res['triggers'].items():
            triggers[k] += v
        for k, v in res['order_counts'].items():
            order_counts[k] += v
        role_counts.update(res['role_counts'])
        for k, v in res['mismatches_by_cause'].items():
            mismatches_by_cause[k] += v
        first_divergences.extend(res['first_divergences'])
        unattributed_count += res['unattributed_mismatches']
        if len(unattributed_samples) < 50:
            unattributed_samples.extend(res['unattributed_samples'][:50 - len(unattributed_samples)])
        harness_errors += res['harness_errors']
        skips += res['skips']

    matched = sum(v for k, v in status_counts.items() if is_matched_status(k))
    wall_seconds = round(time.monotonic() - t0, 3)

    return dict(
        pool_sha256=pool_sha,
        roster=roster,
        constructor_range=constructor_range,
        first_game=first_game,
        games=games,
        seed_range=roster['original_seed_range'],
        turn_cap=turn_cap,
        request_cap=request_cap,
        full_state=full_state,
        workers=len(tasks),
        reconstruct_seconds=recon_seconds,
        warmup_seconds=warmup_seconds,
        wall_seconds=wall_seconds,
        status_counts=dict(status_counts),
        matched=matched,
        nonmatched=games - matched,
        harness_errors=harness_errors,
        skips=skips,
        triggers=triggers,
        order_counts=order_counts,
        role_counts=dict(role_counts),
        mismatches_by_cause=mismatches_by_cause,
        first_divergences=first_divergences,
        unattributed_mismatches=unattributed_count,
        unattributed_samples=unattributed_samples,
        jsonl_path=str(merged_jsonl),
    )


# ---------------------------------------------------------------------------
# Directed scenario runner (through gpu_engine/effect_probe.py at target).

def discover_directed_scenarios(scenario_dir: Path) -> list[tuple[Path, dict]]:
    """Load every effect_probe scenario JSON in scenario_dir (ignoring census/receipt files).

    Each scenario must declare either `pin_cause` (one of the fixed CAUSE_IDS) OR `check_group`
    (an additional directed check counted under its own heading, e.g. pre-existing defect fixes
    or Soundproof dealt sound moves).
    """
    from gpu_engine import effect_probe as probe

    found: list[tuple[Path, dict]] = []
    for path in sorted(Path(scenario_dir).glob('*.json')):
        raw = json.loads(path.read_text(encoding='utf-8'))
        if raw.get('schema') != probe.SCENARIO_SCHEMA:
            continue
        scenario = probe.load_scenario(path)
        cause = scenario.get('pin_cause')
        group = scenario.get('check_group')
        if cause is not None and group is not None:
            raise ValueError(f'{path}: set either pin_cause or check_group, not both')
        if cause is not None:
            if cause not in CAUSE_LABELS:
                raise ValueError(f'{path}: pin_cause must be one of {CAUSE_IDS}, got {cause!r}')
        elif not (isinstance(group, str) and group.strip()):
            raise ValueError(f'{path}: scenario must set pin_cause (in CAUSE_IDS) or non-empty check_group')
        found.append((path, scenario))
    return found


def detect_directed_case_triggers(record: dict) -> dict[str, int]:
    """Run random play's simulator-side detector over one directed case: detect_initial_triggers on the initial
    battle and log, then detect_step_triggers on every step's pre- and post-step battle, the step's own protocol
    lines, the requests standing before it and the choices made. Equal-Speed ties are counted from Showdown's chance
    audit by the caller, so the audit is not passed here. A step without detector evidence refuses."""
    found = empty_trigger_counts()
    initial = record.get('initial_detector')
    if not isinstance(initial, dict) or not isinstance(initial.get('battle'), dict) or not isinstance(initial.get('log'), list):
        raise pgr.Refused(f"case {record.get('case_id')!r}: no initial detector evidence")
    for cid, n in detect_initial_triggers(dict(initial['battle'], log=initial['log']), [])['triggers'].items():
        if cid != 'equal_speed_switch_in':
            found[cid] += n
    game_state = new_game_tracker_state()
    for step in record.get('steps') or ():
        d = step.get('detector')
        if not isinstance(d, dict) or set(d) != {'pre', 'post', 'log', 'requests', 'actions'}:
            raise pgr.Refused(f"case {record.get('case_id')!r} step {step.get('step')}: no detector evidence")
        if not isinstance(d['log'], list) or not all(type(x) is str for x in d['log']):
            raise pgr.Refused(f"case {record.get('case_id')!r} step {step.get('step')}: detector log must be string list")
        if (not isinstance(d['actions'], dict) or set(d['actions']) != {'p1', 'p2'}
                or not all(type(d['actions'][s]) is str for s in ('p1', 'p2'))):
            raise pgr.Refused(f"case {record.get('case_id')!r} step {step.get('step')}: detector actions must map p1/p2 to strings")
        result = detect_step_triggers(d['pre'], d['post'], d['log'], d['actions'], [], game_state,
                                      pre_requests=d['requests'])
        for cid, n in result['triggers'].items():
            if cid != 'equal_speed_switch_in':
                found[cid] += n
    return found


def directed_case_divergences(*, scenario: str, check: str, seed, record: dict) -> list[dict]:
    """The first-divergence records of ONE diverging directed case: its scenario, case and seed, the cause or check
    group it is counted under, the first diverging step and each diverging field (once per field within this case).
    Records of different cases or seeds are never merged, even when they share a step and field."""
    if not isinstance(seed, (list, tuple)) or len(seed) != pgr.SEED_LENGTH or not all(type(x) is int for x in seed):
        raise ValueError(f'{scenario}: seed must be {pgr.SEED_LENGTH} integers, got {seed!r}')
    status = record.get('status')
    if status == 'INITIAL_MISMATCH':
        step_num = 0
        diffs_src = record.get('initial_diffs') or []
    else:
        first_step = next((s for s in (record.get('steps') or ()) if s.get('diffs')), None)
        step_num = int(first_step['step']) if first_step is not None else 0
        diffs_src = (first_step.get('diffs') or []) if first_step is not None else []
    identity = dict(scenario=scenario, case=str(record['case_id']), seed=list(seed), check=check, step=step_num)
    out: list[dict] = []
    seen_fields: set[str] = set()
    for d in diffs_src:
        if isinstance(d, dict) and d.get('field'):
            fld = str(d['field']).strip().replace('*', '').replace('?', '')
            if fld and fld not in seen_fields:
                seen_fields.add(fld)
                out.append(dict(identity, field=fld))
    if not out:
        out.append(dict(identity, field=str(status)))
    return out


def reconcile_directed_counts(records: list[dict], mismatches_by_cause: dict, additional_checks: dict) -> None:
    """Every directed mismatch count equals the number of individual diverging cases (scenario, case, seed) recorded
    under that cause or check group, and every recorded case is counted; refuse otherwise."""
    observed: Counter = Counter()
    seen_units: set = set()
    for rec in records:
        unit = (rec['scenario'], rec['case'], tuple(rec['seed']))
        if unit not in seen_units:
            seen_units.add(unit)
            observed[rec['check']] += 1
    counted = {cid: int(n) for cid, n in mismatches_by_cause.items() if int(n)}
    counted.update({g: int(v['mismatches']) for g, v in additional_checks.items() if int(v['mismatches'])})
    if dict(observed) != counted:
        raise ValueError(f'directed mismatch counts {counted} disagree with recorded diverging cases {dict(observed)}')


def _expected_case_ids(scenario: dict, enumerated: list) -> list[str]:
    """Validate and extract the ordered expected case_id roster for one directed scenario."""
    if not isinstance(enumerated, list) or not enumerated:
        raise pgr.Refused(f"{scenario.get('move')!r}: expected at least one directed case")
    ids: list[str] = []
    seen: set[str] = set()
    for idx, item in enumerate(enumerated):
        cid = item.get('case_id') if isinstance(item, dict) else None
        if type(cid) is not str or not cid.strip():
            raise pgr.Refused(f"{scenario.get('move')!r}: expected case {idx} missing non-empty string 'case_id'")
        if cid in seen:
            raise pgr.Refused(f"{scenario.get('move')!r}: duplicate expected case_id {cid!r}")
        seen.add(cid)
        ids.append(cid)
    return ids


def run_directed_scenarios(
    scenario_dir: Path,
    pool_path: Path,
    showdown_root: Path,
    node: str,
    out_dir: Path,
    *,
    expected_pool_sha: str | None = None,
    lanes: int = 16,
) -> dict:
    """Run all directed scenarios through gpu_engine/effect_probe.py against target Showdown.

    A case of a pin cause counts as a trigger only when random play's detector (detect_initial_triggers and
    detect_step_triggers) reports that cause during the case, read from the probe's per-step detector evidence;
    otherwise its status is DIRECTED_TRIGGER_NOT_OBSERVED, a harness error. Equal-Speed ties are counted from
    Showdown's chance audit, as random play counts them. Each diverging case is recorded individually (scenario,
    case, seed) and every mismatch count is reconciled with those records. Every case also leaves one case record
    (scenario, case, seed, cause or check group, final status, the detector's triggers and its equal-Speed orders,
    drag entry ties split by order):
    the witnessed verdict counts a directed hit only from these records. A scenario returning no cases, missing
    expected cases, or executing unexpected cases is charged as a named harness error.
    """
    from gpu_engine import effect_probe as probe

    t0 = time.monotonic()
    scenario_dir = Path(scenario_dir)
    out_dir = Path(out_dir)
    probe_out = out_dir / 'directed_probes'
    probe_out.mkdir(parents=True, exist_ok=True)

    metadata, pool_sha = probe.load_pool(pool_path, expected_pool_sha)
    scenarios = discover_directed_scenarios(scenario_dir)
    if not scenarios:
        raise ValueError(f'no directed scenarios found in {scenario_dir}')

    expected_by_scenario = [
        _expected_case_ids(s, probe.enumerate_cases(s)) for _, s in scenarios
    ]
    max_cases = max(len(ids) for ids in expected_by_scenario)
    effective_lanes = max(lanes, max_cases)
    engine = probe.Engine(metadata, effective_lanes)
    showdown = probe.Showdown(node, showdown_root)

    triggers = empty_trigger_counts()
    mismatches_by_cause = empty_trigger_counts()
    additional_checks: dict[str, dict[str, int]] = {}
    order_counts = empty_order_counts()
    role_counts: Counter = Counter()
    status_counts: Counter = Counter()
    directed_first_divergences: list[dict] = []
    case_records: list[dict] = []
    harness_errors = 0
    skips = 0
    total_cases = 0
    per_scenario: dict[str, dict] = {}
    empty_orders = dict(empty_order_counts(), drag_p1_first=0, drag_p2_first=0)

    try:
        for (path, scenario), expected_ids in zip(scenarios, expected_by_scenario):
            cause = scenario.get('pin_cause')
            group = scenario.get('check_group')
            result = probe.run_scenario(scenario, engine, showdown, metadata)
            (probe_out / f"{scenario['move']}.json").write_text(
                json.dumps(result, indent=2, sort_keys=True) + '\n', encoding='utf-8'
            )
            cases = result.get('results') or []
            expected_set = set(expected_ids)
            sc_triggers = 0
            sc_mismatches = 0
            sc_errors = 0
            sc_cases_recorded = 0

            if not cases:
                no_case_status = (
                    'MISSING_ENGINE_FIELDS'
                    if (result.get('missing_engine_fields')
                        or 'MISSING_ENGINE_FIELDS' in (result.get('status_counts') or {}))
                    else DIRECTED_NO_CASES
                )
                for cid in expected_ids:
                    total_cases += 1
                    sc_cases_recorded += 1
                    status_counts[no_case_status] += 1
                    harness_errors += 1
                    sc_errors += 1
                    case_records.append(dict(
                        scenario=str(scenario['move']).strip(), case=cid, seed=list(scenario['seed']),
                        cause=cause, check=group, status=no_case_status, detected=empty_trigger_counts(),
                        orders=dict(empty_orders),
                    ))
                if group is not None:
                    g = additional_checks.setdefault(group, dict(scenarios=0, cases=0, triggers=0, mismatches=0))
                    g['scenarios'] += 1
                    g['cases'] += sc_cases_recorded
                per_scenario[scenario['move']] = dict(
                    file=path.name,
                    pin_cause=cause,
                    check_group=group,
                    cases=sc_cases_recorded,
                    expected_cases=list(expected_ids),
                    executed_cases=[],
                    missing_cases=list(expected_ids),
                    unexpected_cases=[],
                    triggers=0,
                    mismatches=0,
                    harness_errors=sc_errors,
                    status_counts={no_case_status: sc_cases_recorded},
                    diff_fields=[],
                    detected_triggers=[],
                )
                continue

            executed_ids: list[str] = []
            seen_executed: set[str] = set()
            for rec in cases:
                cid = rec.get('case_id')
                if type(cid) is not str or not cid.strip():
                    raise pgr.Refused(f"{scenario['move']}: executed case missing non-empty string 'case_id'")
                if cid in seen_executed:
                    raise pgr.Refused(f"{scenario['move']}: duplicate executed case_id {cid!r}")
                seen_executed.add(cid)
                executed_ids.append(cid)
            missing_ids = [cid for cid in expected_ids if cid not in seen_executed]
            unexpected_ids = [cid for cid in executed_ids if cid not in expected_set]

            # Count equal_speed_switch_in triggers & order_counts from the exact same Showdown tie-audit events
            # so p1_first + p2_first == directed_triggers['equal_speed_switch_in'] is an exact identity.
            eq_ties_in_scenario = 0
            initial_by_case = [None] * len(cases)
            init_ties = [
                ev for ev in (cases[0].get('initial_audit') or ())
                if ev.get('kind') == 'COUPLED_INITIAL' and ev.get('role') == 'initial_tie'
            ]
            if init_ties:
                role_counts['initial_tie'] += len(init_ties)
                if (len(init_ties) == 2 * len(cases)
                        and all(init_ties[2 * i].get('raw') == init_ties[2 * i + 1].get('raw')
                                for i in range(len(cases)))):
                    init_ties = [init_ties[2 * i] for i in range(len(cases))]
                if len(init_ties) == len(cases):
                    initial_by_case = [ev.get('raw') for ev in init_ties]

            detected_cases: list[dict] = []
            for index, rec in enumerate(cases):
                total_cases += 1
                sc_cases_recorded += 1
                case_orders = dict(empty_orders)
                st = rec.get('status')
                rec['authored_status'] = st
                if rec['case_id'] not in expected_set:
                    st = rec['status'] = DIRECTED_UNEXPECTED_CASE
                    status_counts[st] += 1
                    detected_cases.append(empty_trigger_counts())
                    rec['detected_triggers'] = {}
                    harness_errors += 1
                    sc_errors += 1
                    case_records.append(dict(
                        scenario=str(scenario['move']).strip(), case=str(rec['case_id']), seed=list(scenario['seed']),
                        cause=cause, check=group, status=str(st), detected=dict(detected_cases[-1]),
                        orders=case_orders,
                    ))
                    continue

                if initial_by_case[index] in (0, 1):
                    side_key = 'p1_first' if initial_by_case[index] == 0 else 'p2_first'
                    case_orders[side_key] += 1
                    order_counts[side_key] += 1
                    triggers['equal_speed_switch_in'] += 1
                    eq_ties_in_scenario += 1
                status_counts[st] += 1
                detected_cases.append(
                    empty_trigger_counts() if st in DIRECTED_HARNESS_ERROR_STATUSES
                    else detect_directed_case_triggers(rec)
                )
                rec['detected_triggers'] = {k: v for k, v in detected_cases[-1].items() if v}
                if st in DIRECTED_HARNESS_ERROR_STATUSES:
                    harness_errors += 1
                    sc_errors += 1
                elif cause is not None and cause != 'equal_speed_switch_in' and not detected_cases[-1][cause]:
                    # The authored cause never fired in Showdown during this case: not a trigger, and refused.
                    st = rec['status'] = DIRECTED_TRIGGER_NOT_OBSERVED
                    status_counts[rec.get('authored_status')] -= 1
                    status_counts[st] += 1
                    harness_errors += 1
                    sc_errors += 1
                else:
                    if cause is not None and cause != 'equal_speed_switch_in':
                        triggers[cause] += 1
                        sc_triggers += 1
                    elif group is not None:
                        sc_triggers += 1
                    if st in DIRECTED_MISMATCH_STATUSES:
                        if cause is not None:
                            mismatches_by_cause[cause] += 1
                        sc_mismatches += 1
                        directed_first_divergences.extend(directed_case_divergences(
                            scenario=str(scenario['move']).strip(),
                            check=cause if cause is not None else group,
                            seed=scenario['seed'],
                            record=rec,
                        ))

                # Count Turn > 0 equal-Speed switch-in orders directly from Showdown's audit.
                for step in rec.get('steps') or ():
                    seen_entry_raw = None
                    for role, _side, raw in step.get('coupled') or ():
                        if role not in EQUAL_SPEED_STEP_ROLES:
                            continue
                        role_counts[role] += 1
                        if raw not in (0, 1):
                            continue
                        if role == 'run_switch_tie' and seen_entry_raw == raw:
                            continue
                        if role == 'entry_tie':
                            seen_entry_raw = raw
                        order_counts['p1_first' if raw == 0 else 'p2_first'] += 1
                        if role == 'drag_entry_tie':
                            order_counts['phazing_drag_ties'] += 1
                        case_orders['p1_first' if raw == 0 else 'p2_first'] += 1
                        if role == 'drag_entry_tie':
                            case_orders['phazing_drag_ties'] += 1
                            case_orders['drag_p1_first' if raw == 0 else 'drag_p2_first'] += 1
                        triggers['equal_speed_switch_in'] += 1
                        eq_ties_in_scenario += 1
                case_records.append(dict(
                    scenario=str(scenario['move']).strip(), case=str(rec['case_id']), seed=list(scenario['seed']),
                    cause=cause, check=group, status=str(rec.get('status')), detected=dict(detected_cases[-1]),
                    orders=case_orders,
                ))

            for cid in missing_ids:
                total_cases += 1
                sc_cases_recorded += 1
                status_counts[DIRECTED_MISSING_CASE] += 1
                harness_errors += 1
                sc_errors += 1
                case_records.append(dict(
                    scenario=str(scenario['move']).strip(), case=cid, seed=list(scenario['seed']),
                    cause=cause, check=group, status=DIRECTED_MISSING_CASE, detected=empty_trigger_counts(),
                    orders=dict(empty_orders),
                ))

            if cause == 'equal_speed_switch_in':
                sc_triggers = eq_ties_in_scenario
            if group is not None:
                g = additional_checks.setdefault(group, dict(scenarios=0, cases=0, triggers=0, mismatches=0))
                g['scenarios'] += 1
                g['cases'] += sc_cases_recorded
                g['triggers'] += sc_triggers
                g['mismatches'] += sc_mismatches

            sc_status_counts = Counter(rec.get('status') for rec in cases)
            if missing_ids:
                sc_status_counts[DIRECTED_MISSING_CASE] += len(missing_ids)
            per_scenario[scenario['move']] = dict(
                file=path.name,
                pin_cause=cause,
                check_group=group,
                cases=sc_cases_recorded,
                expected_cases=list(expected_ids),
                executed_cases=list(executed_ids),
                missing_cases=list(missing_ids),
                unexpected_cases=list(unexpected_ids),
                triggers=sc_triggers,
                mismatches=sc_mismatches,
                harness_errors=sc_errors,
                status_counts=dict(sc_status_counts),
                diff_fields=sorted({f for rec in cases for f in rec.get('diff_fields', [])}),
                detected_triggers=[dict(case=rec.get('case_id'), status=rec.get('status'),
                                        triggers=rec.get('detected_triggers', {})) for rec in cases],
            )
    finally:
        showdown.close()

    reconcile_directed_counts(directed_first_divergences, mismatches_by_cause, additional_checks)
    return dict(
        scenario_dir=str(scenario_dir),
        pool_sha256=pool_sha,
        scenario_count=len(scenarios),
        total_cases=total_cases,
        lanes=effective_lanes,
        wall_seconds=round(time.monotonic() - t0, 3),
        status_counts=dict(status_counts),
        harness_errors=harness_errors,
        skips=skips,
        triggers=triggers,
        mismatches_by_cause=mismatches_by_cause,
        additional_directed_checks=additional_checks,
        directed_first_divergences=directed_first_divergences,
        case_records=case_records,
        order_counts=order_counts,
        role_counts=dict(role_counts),
        per_scenario=per_scenario,
    )


# ---------------------------------------------------------------------------
# Receipt builder & Markdown renderer (pure).

_MATCHED_THROUGH_RE = re.compile(r'^MATCHED_THROUGH_TURN([1-9][0-9]*)$')


def _require_full_protocol(random_play: dict) -> None:
    if type(random_play) is not dict:
        raise pgr.Refused('random_play: must be a JSON object')
    if random_play.get('full_state') is not True:
        raise pgr.Refused('random_play: full_state must be exact true; a summary comparison is diagnostic only')
    if 'turn_cap' not in random_play:
        raise pgr.Refused('random_play: turn_cap must be recorded')
    turn_cap = random_play['turn_cap']
    if turn_cap is not None and not (type(turn_cap) is int and turn_cap >= PROTOCOL_TURN_CAP):
        raise pgr.Refused(f'random_play: turn_cap={turn_cap!r} is shorter than the protocol cap of '
                          f'{PROTOCOL_TURN_CAP} turns; a capped run is diagnostic only')
    for status in (random_play.get('status_counts') or {}):
        match = _MATCHED_THROUGH_RE.fullmatch(str(status))
        if match and (turn_cap is None or int(match.group(1)) != turn_cap):
            raise pgr.Refused(f'random_play: status {status!r} does not match the turn cap {turn_cap!r}; '
                              'the protocol did not complete')


def build_closed_receipt(
    *,
    source_commit: str,
    source_commit_verified: bool = False,
    source_sha256: str,
    showdown_commit: str,
    pool_sha256: str,
    format_id: str,
    random_play: dict,
    directed_scenarios: dict | None,
    unreachable_causes: list[dict] = (),
    declared_mismatches: dict | None = None,
    registered_range: list[int] | tuple[int, int] | None = None,
) -> dict:
    """Build the closed receipt via pin_gate_receipt.make_receipt from the workers' totals, which derives its
    non-qualifying form check. It is evidence for the witnessed verdict to check against the rows, never itself a
    qualifying verdict.

    The receipt records protocol_completed=true and truncated=false, so it is refused unless random play ran the
    full protocol: full-state comparison, the ordinary turn cap of at least PROTOCOL_TURN_CAP turns (or none), and
    no game recorded as matched through any turn but that cap. A shorter or summary run is diagnostic only."""
    _require_full_protocol(random_play)
    rand_tr = random_play.get('triggers') or empty_trigger_counts()
    dir_tr = (directed_scenarios or {}).get('triggers') or empty_trigger_counts()
    rand_mm = random_play.get('mismatches_by_cause') or empty_trigger_counts()
    dir_mm = (directed_scenarios or {}).get('mismatches_by_cause') or empty_trigger_counts()

    rand_ord = random_play.get('order_counts') or empty_order_counts()
    dir_ord = (directed_scenarios or {}).get('order_counts') or empty_order_counts()
    order_counts = dict(
        p1_first=int(rand_ord.get('p1_first', 0)) + int(dir_ord.get('p1_first', 0)),
        p2_first=int(rand_ord.get('p2_first', 0)) + int(dir_ord.get('p2_first', 0)),
        phazing_drag_ties=int(rand_ord.get('phazing_drag_ties', 0)) + int(dir_ord.get('phazing_drag_ties', 0)),
    )

    causes = {}
    for cid in CAUSE_IDS:
        r_tr = int(rand_tr.get(cid, 0))
        d_tr = int(dir_tr.get(cid, 0))
        mm = int(rand_mm.get(cid, 0)) + int(dir_mm.get(cid, 0))
        causes[cid] = dict(
            random_triggers=r_tr,
            directed_triggers=d_tr,
            mismatches=mm,
            checked=(r_tr + d_tr) >= MIN_TRIGGERS,
        )

    status_counts = {str(k): int(v) for k, v in (random_play.get('status_counts') or {}).items()}
    first_game = int(random_play['first_game'])
    games = int(random_play['games'])
    constructor_range = list(random_play['constructor_range'])
    first_divergences = list(random_play.get('first_divergences') or [])
    directed_first_divergences = list((directed_scenarios or {}).get('directed_first_divergences') or [])

    return pgr.make_receipt(
        source_commit=source_commit,
        source_commit_verified=source_commit_verified,
        source_sha256=source_sha256,
        showdown_commit=showdown_commit,
        pool_sha256=pool_sha256,
        format_id=format_id,
        first_game=first_game,
        games=games,
        constructor_range=constructor_range,
        status_counts=status_counts,
        causes=causes,
        equal_speed_order_counts=order_counts,
        first_divergences=first_divergences,
        directed_first_divergences=directed_first_divergences,
        unreachable_causes=list(unreachable_causes),
        additional_directed_checks=(directed_scenarios or {}).get('additional_directed_checks') or {},
        declared_mismatches=declared_mismatches,
        registered_range=registered_range,
    )


def build_receipt(
    *,
    source_commit: str,
    showdown_root: str,
    showdown_commit: str,
    team_pool: str,
    team_pool_sha256: str,
    format_id: str,
    random_play: dict | None,
    directed_scenarios: dict | None,
    grudge_census: dict | None,
    grudge_census_path: str | None = None,
    grudge_census_sha256: str | None = None,
    min_triggers: int = MIN_TRIGGERS,
    source_commit_verified: bool = False,
) -> dict:
    """Assemble the detailed gate report (not the closed receipt). It reports counts and a non-qualifying form
    check only (summary.qualifying is always false); it issues no gate verdict, which comes only from
    pin_gate_witness.verify_witnessed_run over the per-pair rows and directed case records."""
    rand_tr = (random_play or {}).get('triggers') or empty_trigger_counts()
    dir_tr = (directed_scenarios or {}).get('triggers') or empty_trigger_counts()
    rand_mm = (random_play or {}).get('mismatches_by_cause') or empty_trigger_counts()
    dir_mm = (directed_scenarios or {}).get('mismatches_by_cause') or empty_trigger_counts()

    rand_ord = (random_play or {}).get('order_counts') or empty_order_counts()
    dir_ord = (directed_scenarios or {}).get('order_counts') or empty_order_counts()
    total_ord = dict(
        p1_first=int(rand_ord.get('p1_first', 0)) + int(dir_ord.get('p1_first', 0)),
        p2_first=int(rand_ord.get('p2_first', 0)) + int(dir_ord.get('p2_first', 0)),
        phazing_drag_ties=int(rand_ord.get('phazing_drag_ties', 0)) + int(dir_ord.get('phazing_drag_ties', 0)),
    )

    causes_table: dict[str, dict] = {}
    causes_checked = 0
    causes_not_checked: list[str] = []
    causes_with_mismatches: list[str] = []

    for cid, label in CAUSES:
        tr_r = int(rand_tr.get(cid, 0))
        tr_d = int(dir_tr.get(cid, 0))
        tr_t = tr_r + tr_d
        mm_r = int(rand_mm.get(cid, 0))
        mm_d = int(dir_mm.get(cid, 0))
        mm_t = mm_r + mm_d
        checked = tr_t >= min_triggers
        if not checked:
            status = 'NOT CHECKED'
            causes_not_checked.append(cid)
        elif mm_t == 0:
            status = 'NO_MISMATCH_COUNTED'
            causes_checked += 1
        else:
            status = 'MISMATCH'
            causes_checked += 1
            causes_with_mismatches.append(cid)

        entry = dict(
            label=label,
            triggers_random=tr_r,
            triggers_directed=tr_d,
            triggers_total=tr_t,
            mismatches_random=mm_r,
            mismatches_directed=mm_d,
            mismatches_total=mm_t,
            checked=checked,
            status=status,
        )
        if cid == 'equal_speed_switch_in':
            entry['order_counts_random'] = dict(rand_ord)
            entry['order_counts_directed'] = dict(dir_ord)
            entry['order_counts_total'] = total_ord
            entry['role_counts_random'] = dict((random_play or {}).get('role_counts') or {})
            entry['role_counts_directed'] = dict((directed_scenarios or {}).get('role_counts') or {})
        if cid in EXEMPT_BY_CENSUS:
            entry['exemption'] = (
                'Not implemented; 0 sets carry Grudge in the December generator census'
            )
        causes_table[cid] = entry

    harness_errors = int((random_play or {}).get('harness_errors', 0)) + int((directed_scenarios or {}).get('harness_errors', 0))
    skips = int((random_play or {}).get('skips', 0)) + int((directed_scenarios or {}).get('skips', 0))
    unattributed = int((random_play or {}).get('unattributed_mismatches', 0))
    total_mm_random = sum(int(v) for v in rand_mm.values()) + unattributed
    total_mm_directed = sum(int(v) for v in dir_mm.values())
    add_checks = (directed_scenarios or {}).get('additional_directed_checks') or {}
    total_mm_additional_directed = sum(int(g.get('mismatches', 0)) for g in add_checks.values())

    census_summary = None
    if grudge_census is not None:
        census_summary = dict(
            path=grudge_census_path,
            sha256=grudge_census_sha256,
            showdown_commit=grudge_census.get('showdown_commit'),
            species_count=grudge_census.get('species_count'),
            roles_count=grudge_census.get('roles_count'),
            grudge_sets=grudge_census.get('grudge_sets'),
            conclusion=grudge_census.get('conclusion'),
        )

    return dict(
        schema=RECEIPT_SCHEMA,
        generated_at=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
        source_commit=source_commit,
        source_commit_verified=source_commit_verified is True,
        showdown_root=str(showdown_root),
        showdown_commit=showdown_commit,
        team_pool=str(team_pool),
        team_pool_sha256=team_pool_sha256,
        format_id=format_id,
        min_triggers_required=min_triggers,
        random_play=random_play,
        directed_scenarios=directed_scenarios,
        grudge_census=census_summary,
        causes=causes_table,
        summary=dict(
            causes_checked=causes_checked,
            causes_not_checked=causes_not_checked,
            causes_with_mismatches=causes_with_mismatches,
            total_mismatches_random=total_mm_random,
            total_mismatches_directed=total_mm_directed,
            total_mismatches_additional_directed=total_mm_additional_directed,
            unattributed_mismatches=unattributed,
            harness_errors=harness_errors,
            skips=skips,
            qualifying=False,
            reason=pgr.NONQUALIFYING_REASON,
        ),
    )


def render_receipt_markdown(receipt: dict) -> str:
    """Render a compact Markdown table for reports and logs."""
    lines = [
        f"# Pin-Move Acceptance Gate Receipt (`{receipt['schema']}`)",
        '',
        f"- Source commit: `{receipt['source_commit']}`"
        + ('' if receipt.get('source_commit_verified') is True else ' (claimed, not verified; identity is the source hashes)'),
        f"- Showdown target: `{receipt['showdown_commit']}` (`{receipt['showdown_root']}`)",
        f"- Team pool sha256: `{receipt['team_pool_sha256']}`",
        f"- Result: **non-qualifying form check** ({receipt['summary']['reason']}; "
        f"harness errors: {receipt['summary']['harness_errors']}, skips: {receipt['summary']['skips']}, "
        f"unattributed mismatches: {receipt['summary']['unattributed_mismatches']})",
        "- Verdict: see the witnessed verdict (pin_gate_witnessed_verdict.md); this report is not a verdict",
        '',
        '| Cause | Random triggers | Directed triggers | Total triggers | Random mismatches | Directed mismatches | Status |',
        '|---|---:|---:|---:|---:|---:|---|',
    ]
    for cid, _ in CAUSES:
        c = receipt['causes'][cid]
        extra = ''
        if cid == 'equal_speed_switch_in':
            oc = c['order_counts_total']
            extra = (
                f" (p1_first={oc['p1_first']}, p2_first={oc['p2_first']}, "
                f"phazing_drag_ties={oc.get('phazing_drag_ties', 0)})"
            )
        lines.append(
            f"| `{cid}`{extra} | {c['triggers_random']} | {c['triggers_directed']} | "
            f"{c['triggers_total']} | {c['mismatches_random']} | {c['mismatches_directed']} | **{c['status']}** |"
        )
    if receipt.get('random_play'):
        rp = receipt['random_play']
        lines += [
            '',
            f"## Random play ({rp['games']} pairs, {rp['workers']} workers, {rp['wall_seconds']}s)",
            f"- Status counts: `{json.dumps(rp['status_counts'], sort_keys=True)}`",
        ]
    if receipt.get('directed_scenarios'):
        ds = receipt['directed_scenarios']
        lines += [
            '',
            f"## Directed scenarios ({ds['scenario_count']} scenarios, {ds['total_cases']} cases, {ds['wall_seconds']}s)",
            f"- Status counts: `{json.dumps(ds['status_counts'], sort_keys=True)}`",
        ]
        add_checks = ds.get('additional_directed_checks') or {}
        if add_checks:
            lines += [
                '',
                '## Additional directed checks (non-April-to-December groups)',
                '| Group | Scenarios | Cases | Triggers | Mismatches |',
                '|---|---:|---:|---:|---:|',
            ]
            for gname, gval in sorted(add_checks.items()):
                lines.append(
                    f"| `{gname}` | {gval['scenarios']} | {gval['cases']} | {gval['triggers']} | {gval['mismatches']} |"
                )
    return '\n'.join(lines) + '\n'


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--team-pool', type=Path, help='December team pool .npz')
    parser.add_argument('--expected-pool-sha', default=None, help='sha256 of --team-pool (required with --team-pool)')
    parser.add_argument('--showdown-root', required=True, type=Path)
    parser.add_argument('--node', default='node')
    parser.add_argument('--out', required=True, type=Path, help='output directory')
    parser.add_argument('--format', default=SLEEP_CLAUSE_FORMAT)
    parser.add_argument('--games', type=int, default=pgr.REGISTERED_GAMES)
    parser.add_argument('--first-game', type=int, default=pgr.REGISTERED_FIRST_GAME)
    parser.add_argument('--turn-cap', type=int, default=200, help='ordinary turn cap; 0 runs to battle end')
    parser.add_argument('--request-cap', type=int, default=1000)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--no-full-state', action='store_true')
    parser.add_argument('--scenario-dir', type=Path, default=DEFAULT_SCENARIO_DIR)
    parser.add_argument('--lanes', type=int, default=16)
    parser.add_argument('--grudge-census', type=Path, default=None, help='existing census JSON (else generated from showdown-root)')
    parser.add_argument('--unreachable-file', type=Path, default=DEFAULT_UNREACHABLE_FILE,
                        help='committed unreachable-causes JSON (default: gpu_engine/pin_gate_unreachable.json)')
    parser.add_argument('--declared-mismatches', type=Path, default=DEFAULT_DECLARED_MISMATCHES_FILE,
                        help='committed named-mismatches JSON (default: gpu_engine/pin_gate_declared_mismatches.json)')
    parser.add_argument('--registered-range', type=int, nargs=2, metavar=('LO', 'HI'), default=REGISTERED_CONSTRUCTOR_RANGE,
                        help='registered half-open constructor seed range [LO, HI)')
    parser.add_argument('--diagnostic', action='store_true',
                        help='also write a non-qualifying mechanics diagnostic over the run roster (never exits 0)')
    parser.add_argument('--skip-random', action='store_true')
    parser.add_argument('--skip-directed', action='store_true')
    parser.add_argument('--census-only', action='store_true')
    parser.add_argument('--showdown-commit', default=None)
    parser.add_argument('--source-archive', type=Path, default=None,
                        help='git archive this tree was extracted from, when it is not a checkout (its commit is read '
                             'from the archive and its files checked against the tree)')
    parser.add_argument('--job-name', default=None)
    args = parser.parse_args(argv)

    # Identity of the inputs, checked before anything runs.
    showdown_commit = _require_engine_revision(args.showdown_root, args.showdown_commit)
    _require_engine_compiled_tree(args.showdown_root)   # the files, not only the commit git names
    if not args.census_only:
        if args.team_pool is None:
            parser.error('--team-pool is required unless --census-only is given')
        if not args.expected_pool_sha:
            parser.error('--expected-pool-sha is required with --team-pool')
        _require_committed_path(args.unreachable_file, DEFAULT_UNREACHABLE_FILE, '--unreachable-file')
        _require_committed_path(args.declared_mismatches, DEFAULT_DECLARED_MISMATCHES_FILE, '--declared-mismatches')
        _require_committed_path(args.scenario_dir, DEFAULT_SCENARIO_DIR, '--scenario-dir')

    args.out.mkdir(parents=True, exist_ok=True)
    if args.census_only:
        census_out = args.out / 'grudge_census_24c80eef.json'
        receipt_out = args.out / 'grudge_census_24c80eef.receipt.json'
        census = run_grudge_census(
            args.showdown_root, out_census=census_out, out_receipt=receipt_out,
            job_name=args.job_name, showdown_commit=showdown_commit,
        )
        print(json.dumps(dict(
            species_count=census['species_count'],
            roles_count=census['roles_count'],
            grudge_sets=census['grudge_sets'],
            conclusion=census['conclusion'],
        )))
        raise SystemExit(0 if census['conclusion'] == 'NO_SET_CARRIES_GRUDGE' else 1)

    source_commit, source_commit_verified = source_commit_identity()
    pool_sha = sha256_file(args.team_pool)
    if pool_sha != args.expected_pool_sha:
        raise pgr.Refused(f'--team-pool sha256 {pool_sha} differs from --expected-pool-sha {args.expected_pool_sha}')

    # 1. Grudge census
    if args.grudge_census is not None:
        if not args.grudge_census.is_file():
            raise pgr.Refused(f'--grudge-census: {args.grudge_census} is not a file')
        census = json.loads(args.grudge_census.read_text(encoding='utf-8'))
        if type(census) is not dict or census.get('showdown_commit') != showdown_commit:
            raise pgr.Refused(f'--grudge-census: the census was not taken at this run\'s simulator revision '
                              f'{showdown_commit}')
        census_path = str(args.grudge_census)
        census_sha = sha256_file(args.grudge_census)
    else:
        census_file = args.out / 'grudge_census_24c80eef.json'
        census_receipt = args.out / 'grudge_census_24c80eef.receipt.json'
        census = run_grudge_census(
            args.showdown_root, out_census=census_file, out_receipt=census_receipt,
            job_name=args.job_name, showdown_commit=showdown_commit,
        )
        census_path = str(census_file)
        census_sha = sha256_file(census_file)

    # 2. Directed scenarios
    directed = None
    if not args.skip_directed:
        directed = run_directed_scenarios(
            args.scenario_dir, args.team_pool, args.showdown_root, args.node, args.out,
            expected_pool_sha=args.expected_pool_sha, lanes=args.lanes,
        )

    # 3. Random play
    random_play = None
    if not args.skip_random:
        random_play = run_random_play(
            args.team_pool, args.showdown_root, args.node, args.out,
            expected_pool_sha=args.expected_pool_sha,
            first_game=args.first_game,
            games=args.games,
            turn_cap=(None if args.turn_cap <= 0 else args.turn_cap),
            request_cap=args.request_cap,
            format_id=args.format,
            workers=args.workers,
            full_state=not args.no_full_state,
        )

    unreachable_decls = pgr.load_unreachable_declarations(args.unreachable_file)
    declared_mismatches = pgr.load_declared_mismatches(args.declared_mismatches)

    detail = build_receipt(
        source_commit=source_commit,
        showdown_root=str(args.showdown_root),
        showdown_commit=showdown_commit,
        team_pool=str(args.team_pool),
        team_pool_sha256=pool_sha,
        format_id=args.format,
        random_play=random_play,
        directed_scenarios=directed,
        grudge_census=census,
        grudge_census_path=census_path,
        grudge_census_sha256=census_sha,
        source_commit_verified=source_commit_verified,
    )
    (args.out / 'pin_gate_detail.json').write_text(json.dumps(detail, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    (args.out / 'pin_gate_receipt.md').write_text(render_receipt_markdown(detail), encoding='utf-8')
    closed = None
    if random_play is not None:
        try:
            closed = build_closed_receipt(
                source_commit=source_commit,
                source_commit_verified=source_commit_verified,
                source_sha256=combine_source_hashes(source_file_hashes()),
                showdown_commit=showdown_commit,
                pool_sha256=pool_sha,
                format_id=args.format,
                random_play=random_play,
                directed_scenarios=directed,
                unreachable_causes=unreachable_decls,
                declared_mismatches=declared_mismatches,
                registered_range=args.registered_range,
            )
            (args.out / 'pin_gate_receipt.json').write_text(json.dumps(closed, indent=2, sort_keys=True) + '\n', encoding='utf-8')
        except pgr.Refused as error:
            print(f'closed receipt refused: {error}', flush=True)
    if closed is None:
        # No closed receipt was admitted: the JSON receipt is the detail report's non-qualifying form check.
        (args.out / 'pin_gate_receipt.json').write_text(json.dumps(detail, indent=2, sort_keys=True) + '\n', encoding='utf-8')
    status = write_gate_verdict(
        args.out, random_play=random_play, directed=directed, closed_receipt=closed, pool_path=args.team_pool,
        showdown_root=args.showdown_root, registered_range=args.registered_range,
        declared_mismatches_file=args.declared_mismatches, format_id=args.format, source_archive=args.source_archive,
        diagnostic=args.diagnostic,
    )
    print(render_receipt_markdown(detail), flush=True)
    print((args.out / 'pin_gate_witnessed_verdict.md').read_text(encoding='utf-8'), flush=True)
    raise SystemExit(status)


def write_gate_verdict(out_dir: Path, *, random_play: dict | None, directed: dict | None, closed_receipt: dict | None,
                       pool_path: Path, showdown_root: Path, registered_range, declared_mismatches_file: Path,
                       format_id: str, source_archive: Path | None = None, diagnostic: bool = False) -> int:
    """The gate's receipt writer for its verdict: verify the run from its per-pair rows and directed case records
    (pin_gate_witness.verify_witnessed_run over the independently registered 40,000-pair acceptance roster, with the
    workers' summary and the closed receipt as stored aggregates to check) and write the one verdict's JSON and
    Markdown. Returns the exit status that verdict gives. A run without rows or outside the registered roster is
    refused, never passed. With diagnostic=True, also writes a separately named non-qualifying mechanics diagnostic
    (pin_gate_mechanics_diagnostic.{json,md}) and always exits 1."""
    from gpu_engine import pin_gate_witness as witness

    try:
        if random_play is None:
            raise witness.WitnessRefused('no random play: a verdict needs the per-pair rows')
        common = dict(
            rows_path=Path(random_play['jsonl_path']),
            pool_path=Path(pool_path),
            showdown_root=Path(showdown_root),
            first_game=random_play['first_game'],
            games=random_play['games'],
            registered_range=list(registered_range),
            directed=directed,
            settings=dict(format_id=format_id, full_state=random_play['full_state'],
                          turn_cap=random_play['turn_cap'], request_cap=random_play['request_cap']),
            stored=dict(random_play=random_play, receipt=closed_receipt),
            declared_mismatches_file=Path(declared_mismatches_file),
            source_archive=source_archive,
        )
        if diagnostic:
            try:
                diag_doc = witness.verify_mechanics_diagnostic(**common)
                witness.write_diagnostic_outputs(out_dir, diag_doc)
            except pgr.Refused:
                pass
        document = witness.verify_witnessed_run(**common)
    except pgr.Refused as error:
        document = witness.refusal_document(error)
    except (KeyError, TypeError) as error:
        # A random-play summary without the rows file or its settings is refused, never passed.
        document = witness.refusal_document(witness.WitnessRefused(f'random play summary lacks {error}'))
    status = witness.write_witness_outputs(out_dir, document)
    return 1 if diagnostic else status


if __name__ == '__main__':
    main()
