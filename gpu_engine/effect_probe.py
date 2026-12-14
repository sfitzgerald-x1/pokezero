"""Per-move two-engine probe: one authored scenario through JAX and Showdown, same chance tape.

A scenario (JSON, schema SCENARIO_SCHEMA) names two authored teams, a per-request
action script and the outcome axes of one effect. The probe takes the Cartesian
product of the axes; each case is one lane of the JAX engine and one Showdown
f76228a1 battle (gpu_engine/effect_probe.cjs). Every request step sends the
same semantic chance tape (pokezero.gpu_chance_tape.v3) to both engines, then
compares the post-step states on the fields of the fidelity-patch design 5.1.
Fields whose engine leaf does not exist yet (perish_counter and so on) are
always compared, against the engine's neutral value (0, -1 or False), so a
scenario reports MISMATCH until the PR that adds the state; a scenario's
`require_fields` names engine fields that must exist. Unresolved chance roles,
and any unaudited start-of-battle randomness (lead speed ties, gender, Quick
Claw), count as failures. A scenario's optional `showdown_lines` ({step: [line, ...]}) pins the
reference's observation order: those protocol lines must appear, in order and adjacent, in Showdown's
log for that step (its snapshot's log tail), else the case is SHOWDOWN_LINES_MISSING. Output:
OUT/<move>.json per scenario with a per-case diff list, and OUT/summary.json.

--device adds the device-mode comparison (gpu_engine/effect_probe_device.py): every case also runs through
transition.step_with_public with a fresh public tracker on the same actions and chance tape (its engine state must equal
the state run's bitwise on every step), and after every request step the device's public carry is compared field by
field with B2's fold of that case's Showdown protocol lines. The state comparison and its output are unchanged; each case
gains a `device` record and each scenario a `device` verdict (all cases EXACT, explained mismatches allowlisted).

Pool rows come from gpu_engine/team_rows.cjs (generate_teams.cjs's row builder)
and the engine tables from the real pool metadata, so vocabulary ids match.
All paths are command-line arguments.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import io
import itertools
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SCENARIO_SCHEMA = 'pokezero.effect_probe.scenario.v1'
RESULT_SCHEMA = 'pokezero.effect_probe.result.v1'
TAPE_SCHEMA = 'pokezero.gpu_chance_tape.v6'
SLEEP_CLAUSE_FORMAT = 'gen3customgame@@@sleepclausemod'
STATUS = ['', 'par', 'brn', 'psn', 'tox', 'slp', 'frz']
DRAW_BOUNDS = (2, 100, 100, 100, 16, 16, 100, 4, 8, 2, 2, 2)
EFFECT_BOUNDS = (16, 16, 4, 2, 2)
# Neutral tape: no thaw, no full paralysis, hits, no crit, the minimum (85%)
# damage roll (draws[5]=0 -> random(16)=15), no secondary, protect succeeds,
# side 0 wins ties. Scenarios override fields.
DEFAULT_ROW = [0, 99, 99, 0, 15, 0, 0, 0, 0, 0, 0, 0]
# Fidelity tier D: tape v3 carries phazing (the attacker's [0,60) auxiliary roll, the contact abilities' Showdown role
# and the drag's bench pick); its default 0 is the value the engine-only auxiliary input had before, so every scenario's
# engine inputs are unchanged. 0 procs a contact ability (0 < 20, < 6: Effect Spore's slp), so a scenario that makes
# contact with such a holder sets phazing explicitly.
DEFAULT_TAPE = dict(draws=[list(DEFAULT_ROW), list(DEFAULT_ROW)], secondary=[99, 99], sleep_talk=[0, 0],
                    effect=[[15, 0, 0, 0, 1], [15, 0, 0, 0, 1]], phazing=[0, 0], shed_skin=[99, 99])
# Entry coordinates are authored separately, then shared with the v6 Showdown tape.
# The initial coin is shared by both initializers; resuming is derived from engine state.
DEFAULT_AUX = dict(entry_ties=[0, 0], initial_tie=0)
BOUNDS = dict(draws=DRAW_BOUNDS, effect=EFFECT_BOUNDS, secondary=100, sleep_talk=60, phazing=60, entry_ties=2, initial_tie=2,shed_skin=100)
# Device mode's optional low-optimization compile of step_with_public (XLA's own options for that one executable, as the
# CI's low-optimization cases set them): the public step's CPU compile at the default level peaks far above the light tier.
LOW_OPTIMIZATION = {'xla_backend_optimization_level': 0, 'xla_llvm_disable_expensive_passes': True}
DESTINY_BOND_NAME = 'DESTINY_BOND'
# Design 5.1 fields an engine may not have yet: Showdown accessor and the engine's
# neutral value used while the leaf is absent.
OPTIONAL = {
    'perish_counter': (lambda v: v['perishsong'] or 0, 0),
    'yawn_counter': (lambda v: v['yawn'] or 0, 0),
    'partial_trap_counter': (lambda v: (v['partiallytrapped'] or {}).get('duration') or 0, 0),
    'partial_trap_source': (lambda v: -1 if v['partiallytrapped'] is None else v['partiallytrapped']['source'], -1),
    'recharge_counter': (lambda v: v['mustrecharge'] or 0, 0),
}
# require_fields names: the OPTIONAL leaves, item_knocked, destiny_bond (state.DESTINY_BOND),
# effect (ChanceInputs.effect) and transform (the Transform leaves: compare_lane's transform fields).
REQUIRABLE = tuple(OPTIONAL) + ('item_knocked', 'destiny_bond', 'effect', 'transform')
# Transform's state leaves (gpu_engine/state.py); a scenario requiring 'transform' needs them all.
TRANSFORM_LEAVES = ('transformed', 'transform_species', 'transform_stats', 'transform_moves', 'transform_pp',
                    'transform_hidden_power')


# ---------------------------------------------------------------------------
# Scenario, cases and tapes (pure).

def load_scenario(path):
    scenario = json.loads(Path(path).read_text())
    if scenario.get('schema') != SCENARIO_SCHEMA:raise ValueError(f'{path}: schema {SCENARIO_SCHEMA} required')
    for key in ('move', 'teams', 'script'):
        if key not in scenario:raise ValueError(f'{path}: missing {key}')
    if len(scenario['teams']) != 2 or not all(len(t) == 6 for t in scenario['teams']):
        raise ValueError(f'{path}: two six-member teams required (the engine state is [B,2,6])')
    if not scenario['script'] or any(len(step) != 2 for step in scenario['script']):
        raise ValueError(f'{path}: script steps are [p1 choice, p2 choice]')
    names = [axis['name'] for axis in scenario.get('axes', [])]
    if len(set(names)) != len(names):raise ValueError(f'{path}: duplicate axis names')
    for axis in scenario.get('axes', []):
        if not axis.get('values') or not axis.get('field'):raise ValueError(f'{path}: axis {axis.get("name")} needs field and values')
        for value in axis['values']:_check_value(axis['field'], value)
    for field, value in scenario.get('tape', {}).items():_check_value(field, value)
    for step, fields in scenario.get('tape_steps', {}).items():
        int(step)
        for field, value in fields.items():_check_value(field, value)
    for step, lines in scenario.get('showdown_lines', {}).items():
        if not 0 <= int(step) < len(scenario['script']):raise ValueError(f'{path}: showdown_lines step {step} outside the script')
        if not lines or not all(isinstance(x, str) and x.startswith('|') for x in lines):
            raise ValueError(f'{path}: showdown_lines[{step}] must be protocol lines starting with |')
    unknown = sorted(set(scenario.get('require_fields', ())) - set(REQUIRABLE))
    if unknown:raise ValueError(f'{path}: unknown require_fields {unknown}; choose from {REQUIRABLE}')
    for step, edits in scenario.get('before', {}).items():
        if not 0 <= int(step) < len(scenario['script']):raise ValueError(f'{path}: before step {step} outside the script')
        if not isinstance(edits, list) or not edits:raise ValueError(f'{path}: before[{step}] must be a non-empty list of edits')
        for edit in edits:check_guard_edit(edit, scenario['teams'], f'{path}: before[{step}]')
    scenario.setdefault('format', SLEEP_CLAUSE_FORMAT)
    scenario.setdefault('seed', [1, 2, 3, 4])
    scenario.setdefault('axes', [])
    scenario.setdefault('expect', dict(exact=True))
    return scenario


def _parse_field(field):
    parts = field.split('.')
    if parts[0] not in BOUNDS:raise ValueError(f'unknown tape field {field}')
    return parts[0], [int(x) for x in parts[1:]]


def _check_value(field, value):
    name, index = _parse_field(field)
    bound = BOUNDS[name]
    expected = {'draws': 2, 'effect': 2, 'initial_tie': 0}.get(name, 1)
    if len(index) != expected:raise ValueError(f'{field}: {expected} indices required')
    if name in ('draws', 'effect'):
        if index[0] not in (0, 1) or not 0 <= index[1] < len(bound):raise ValueError(f'{field}: out of range')
        bound = bound[index[1]]
    elif index and index[0] not in (0, 1):raise ValueError(f'{field}: side must be 0 or 1')
    if type(value) is not int or not 0 <= value < bound:raise ValueError(f'{field}={value}: outside [0,{bound})')


# ---------------------------------------------------------------------------
# Guard-witness state edits (D-only mode).
#
# A scenario's "before" maps a script row to edits applied at that row's decision boundary, before its choices, to the
# simulator battle AND the engine state alike: "side" and either "physical" (the stable team index) or "active": true
# (the side's active at that boundary) name the member, and any of "hp" (1..max HP), "status" (one of STATUS;
# "status_counter" sets a sleep's remaining turns or a toxic stage), "stats" ({stat: value} for atk/def/spa/spd/spe),
# "pp" ({move id or "*": remaining PP}) and "volatiles" ({"confusion": remaining turns} and/or {"attract": true}, the
# source being the opposing active; the member must be its side's active). Right after the edits the two states are
# compared exactly and the case is refused on any difference. An edit writes state with no protocol line, so the public
# readers see unexplained state: a run with edits is labelled guard_d_only, and its device-public comparisons stop at
# the first edit (they are never counted as passes).

GUARD_MODE = 'guard_d_only'
GUARD_EDIT_KEYS = frozenset({'side', 'physical', 'active', 'hp', 'status', 'status_counter', 'stats', 'pp', 'volatiles'})
GUARD_STATS = ('atk', 'def', 'spa', 'spd', 'spe')


def check_guard_edit(edit, teams, where):
    """Refuse a malformed edit (what can be checked before the battle exists)."""
    if not isinstance(edit, dict) or not set(edit) <= GUARD_EDIT_KEYS or not set(edit) - {'side', 'physical', 'active'}:
        raise ValueError(f'{where}: an edit names side, the member and at least one of hp, status, stats, pp, volatiles')
    side, physical = edit.get('side'), edit.get('physical')
    if side not in (0, 1) or ('physical' in edit) == ('active' in edit):
        raise ValueError(f'{where}: side 0..1 and exactly one of physical, active required')
    if 'active' in edit and edit['active'] is not True:raise ValueError(f'{where}: active must be true')
    if 'physical' in edit and (not isinstance(physical, int) or not 0 <= physical < 6):
        raise ValueError(f'{where}: physical 0..5 required')
    if 'volatiles' in edit:
        v = edit['volatiles']
        if (not isinstance(v, dict) or not v or not set(v) <= {'confusion', 'attract'}
                or ('confusion' in v and (not isinstance(v['confusion'], int) or v['confusion'] < 1))
                or ('attract' in v and v['attract'] is not True)):
            raise ValueError(f'{where}: volatiles is {{"confusion": turns >= 1, "attract": true}}')
    if 'hp' in edit and (not isinstance(edit['hp'], int) or edit['hp'] < 1):
        raise ValueError(f'{where}: hp must be a positive integer (a faint is never written directly)')
    if 'status' in edit and edit['status'] not in STATUS:raise ValueError(f'{where}: status must be one of {STATUS}')
    if 'status_counter' in edit and (edit.get('status') not in ('slp', 'tox') or not isinstance(edit['status_counter'], int)
                                     or edit['status_counter'] < 1):
        raise ValueError(f'{where}: status_counter goes with status slp or tox and is a positive integer')
    if edit.get('status') in ('slp', 'tox') and 'status_counter' not in edit:
        raise ValueError(f'{where}: status {edit["status"]} needs status_counter')
    if 'stats' in edit and (not isinstance(edit['stats'], dict) or not edit['stats'] or not set(edit['stats']) <= set(GUARD_STATS)
                            or not all(isinstance(v, int) and v >= 1 for v in edit['stats'].values())):
        raise ValueError(f'{where}: stats is a non-empty {{stat: positive int}} over {GUARD_STATS}')
    if 'pp' in edit:
        members = [teams[side][physical]] if 'physical' in edit else teams[side]
        known = {'*'}
        for member in members:
            moves = [re.sub(r'[^a-z0-9]', '', m.lower()) for m in member.get('moves', [])]
            known |= {'hiddenpower' if m.startswith('hiddenpower') else m for m in moves}
        if (not isinstance(edit['pp'], dict) or not edit['pp'] or not set(edit['pp']) <= known
                or not all(isinstance(v, int) and v >= 0 for v in edit['pp'].values())):
            raise ValueError(f'{where}: pp is a non-empty {{move id of that member: remaining PP >= 0}}')


def apply_engine_edits(state, edits, lanes, vocab):
    """The engine state after `edits` on lanes `lanes` (a list of lane indices); the mirror of effect_probe.cjs edit."""
    names = {name: i for i, name in enumerate(vocab['moves'])}
    leaves = {}
    get = lambda name: leaves.get(name, getattr(state, name))
    active = np.asarray(state.active)
    for lane in lanes:
        for edit in edits:
            s = edit['side']
            p = int(active[lane, s]) if edit.get('active') else edit['physical']
            if 'hp' in edit:
                leaves['hp'] = get('hp').at[lane, s, p].set(edit['hp'])
            if 'status' in edit:
                leaves['status'] = get('status').at[lane, s, p].set(STATUS.index(edit['status']))
                leaves['status_counter'] = get('status_counter').at[lane, s, p].set(edit.get('status_counter', 0))
                leaves['sleep_skipped'] = get('sleep_skipped').at[lane, s, p].set(0)
                leaves['rest_origin'] = get('rest_origin').at[lane, s, p].set(False)
            for stat, value in edit.get('stats', {}).items():
                leaves['stats'] = get('stats').at[lane, s, p, 1 + GUARD_STATS.index(stat)].set(value)
            for move, value in edit.get('pp', {}).items():
                slots = np.asarray(get('moves'))[lane, s, p]
                hits = ([k for k, m in enumerate(slots) if int(m)] if move == '*'
                        else [k for k, m in enumerate(slots) if int(m) == names.get(move, -1)])
                if not hits or (move != '*' and len(hits) != 1):
                    raise ValueError(f'guard edit: move {move} is not a slot of side {s} member {p}')
                for k in hits:leaves['pp'] = get('pp').at[lane, s, p, k].set(value)
            volatiles = edit.get('volatiles', {})
            if volatiles and p != int(active[lane, s]):raise ValueError('guard edit: volatiles go on the active')
            if 'confusion' in volatiles:
                leaves['confusion_counter'] = get('confusion_counter').at[lane, s, p].set(volatiles['confusion'])
            if volatiles.get('attract'):
                leaves['volatile'] = get('volatile').at[lane, s, p].set(get('volatile')[lane, s, p] | 128)
                if 'attract_source' in state._fields:
                    leaves['attract_source'] = get('attract_source').at[lane, s, p].set(int(active[lane, 1 - s]))
    return state._replace(**leaves)


def guard_edit_diffs(view, snapshot, vocab, mask, edits, *, destiny_bond=None, transform=False):
    """The exact comparison right after an edit: every compared field, plus the edited members' stats."""
    diffs = compare_lane(view, snapshot, vocab, mask=mask, destiny_bond=destiny_bond, transform=transform)
    for edit in edits:
        if 'stats' not in edit:continue
        s = edit['side']
        p = int(view['active'][s]) if edit.get('active') else edit['physical']
        want = snapshot['sides'][s]['mons'][p]['transform']['stats']
        got = [int(x) for x in view['stats'][s, p, 1:]]
        if want != got:diffs.append(dict(field=f'{s}:{p}:stats', showdown=want, engine=got))
    return diffs


def _new_log_lines(previous, tail):
    """The lines of `tail` after its longest overlap with the end of `previous` (a snapshot's log_tail is its last
    40 lines)."""
    if not previous:return list(tail)
    for k in range(min(len(previous), len(tail)), 0, -1):
        if previous[-k:] == tail[:k]:return list(tail[k:])
    return list(tail)


def guard_branch_check(scenario, record):
    """The registered guard_d_only judgement, from the SIMULATOR's own record only:
    - firing: the scenario's required protocol lines (its recording's, in order) appear in the simulator log, and the
      last of them lands in the turn that ends at a2_guard.firing_step;
    - consequence: at firing_step, the affected member's (side, physical) PP for every real slot, its change since the
      previous boundary (a payment, or an expected non-deduction of 0), the slot's validity in the simulator's request
      mask while that member is active, and the engine's PP for the same slot, which must equal the simulator's."""
    guard = scenario['a2_guard']
    required = (scenario.get('guard_source') or {}).get('require') or scenario.get('a2_guard_require') or []
    problems, observed = [], None
    log = [(b, l) for b, l in record.get('sim_log', []) if not l.startswith('|split')]
    position = -1
    for pattern in required:
        if r'\|request\|' in pattern:continue      # requests are not battle-log lines
        regex = re.compile(pattern)
        hit = next((i for i in range(position + 1, len(log)) if regex.search(log[i][1])), None)
        if hit is None:
            problems.append(dict(kind='NOT_FIRED', pattern=pattern));break
        position, observed = hit, log[hit][0]
    step = guard['firing_step']
    if required and observed is not None and not problems and observed != step:
        problems.append(dict(kind='FIRED_ELSEWHERE', observed=observed, expected=step))
    consequence = None
    snaps, engine = record.get('snapshots', {}), record.get('engine_pp', {})
    if guard.get('side') is not None and guard.get('physical') is not None and step in snaps:
        side, physical = guard['side'], guard['physical']
        mon = snaps[step]['sides'][side]['mons'][physical]
        before = snaps[step - 1]['sides'][side]['mons'][physical] if step - 1 in snaps else None
        active = snaps[step]['sides'][side]['active'] == physical
        slots = []
        for k, (move, pp) in enumerate(zip(mon['moves'], mon['pp'])):
            prev = before['pp'][k] if before else None
            got = engine[step][side][physical][k] if step in engine else None
            slots.append(dict(slot=k, move=move, pp=pp, delta=None if prev is None else pp - prev,
                              valid=bool(snaps[step]['sides'][side]['mask'][k]) if active else None, engine_pp=got))
            if got != pp:problems.append(dict(kind='CONSEQUENCE_MISMATCH', slot=k, move=move, simulator=pp, engine=got))
        consequence = dict(side=side, physical=physical, active=active, fainted=mon['fainted'], slots=slots)
    elif guard.get('side') is not None:
        problems.append(dict(kind='NO_CONSEQUENCE_BOUNDARY', step=step))
    return dict(required=len(required), observed_step=observed, expected_step=step, consequence=consequence,
                problems=problems)


def enumerate_cases(scenario):
    """Cartesian product of the axes, in axis order; one case when there are none."""
    axes = scenario.get('axes', [])
    cases = []
    for values in itertools.product(*(axis['values'] for axis in axes)):
        assignment = {axis['name']: value for axis, value in zip(axes, values)}
        label = ','.join(f'{k}={v}' for k, v in assignment.items()) or 'base'
        cases.append(dict(case_id=label, assignment=assignment))
    return cases


def _set(tape, field, value):
    name, index = _parse_field(field)
    if not index:tape[name] = value
    elif len(index) == 1:tape[name][index[0]] = value
    else:tape[name][index[0]][index[1]] = value


def step_inputs(scenario, case, step):
    """(Showdown tape body, engine auxiliary inputs) for one ordinary step of one case."""
    tape = copy.deepcopy(DEFAULT_TAPE);aux = copy.deepcopy(DEFAULT_AUX)
    for field, value in scenario.get('tape', {}).items():_set(tape if _parse_field(field)[0] in tape else aux, field, value)
    for field, value in scenario.get('tape_steps', {}).get(str(step), {}).items():
        _set(tape if _parse_field(field)[0] in tape else aux, field, value)
    for axis in scenario.get('axes', []):
        steps = axis.get('steps')
        if steps is None or step in steps:
            _set(tape if _parse_field(axis['field'])[0] in tape else aux, axis['field'], case['assignment'][axis['name']])
    return tape, aux


def engine_action(text, engine_active):
    """Script choice -> engine action. `switch K` names the authored 1-based party position."""
    if not text:return 0
    kind, value = text.split(None, 1)
    if kind == 'move':
        slot = int(value) - 1
        if not 0 <= slot < 4:raise ValueError(f'bad move choice {text}')
        return slot
    if kind == 'switch':
        target = int(value) - 1
        if not 0 <= target < 6 or target == engine_active:return -1   # invalid for the engine
        return 4 + target - (1 if target > engine_active else 0)
    raise ValueError(f'unsupported choice {text}')


# ---------------------------------------------------------------------------
# Comparison (pure: numpy lane views against Showdown snapshots).

def _name(vocab, kind, index):
    index = int(index)
    return '' if index == 0 else vocab[kind][index]


def requested_seats(state):
    hp = np.take_along_axis(np.asarray(state['hp']), np.asarray(state['active'])[..., None], axis=2)[..., 0]
    queued = np.asarray(state['queued_switch_target']) >= 0 if 'queued_switch_target' in state else np.zeros_like(hp, dtype=bool)
    forced = (np.asarray(state['forced_switch']) | (hp <= 0)) & ~queued
    return (~forced.any(axis=1)[:, None] | forced) & ~np.asarray(state['done'])[:, None]


def compare_lane(view, snapshot, vocab, *, mask, destiny_bond=None, transform=False):
    """Differences between one engine lane (numpy dict) and one Showdown snapshot.

    Every design 5.1 field is compared; an engine leaf that does not exist yet is
    read as its neutral value (OPTIONAL, item_knocked False, Destiny Bond False).
    `transform` (a scenario's require_fields 'transform') adds every mon's transform fields (transform_fields)."""
    diffs = []
    def check(field, showdown, engine):
        if showdown != engine:diffs.append(dict(field=field, showdown=showdown, engine=engine))
    if transform:
        for side in range(2):
            for slot, mon in enumerate(snapshot['sides'][side]['mons']):
                for name, (want, got) in transform_fields(view, mon, vocab, side, slot).items():
                    check(f'{side}:{slot}:{name}', want, got)
    for side in range(2):
        sd = snapshot['sides'][side];active = int(view['active'][side])
        check(f'{side}:active', sd['active'], active)
        for slot, mon in enumerate(sd['mons']):
            p = f'{side}:{slot}:'
            hp = int(view['hp'][side, slot])
            check(p + 'hp', mon['hp'], hp)
            check(p + 'fainted', mon['fainted'], hp <= 0)
            if int(view['gender'][side, slot]) >= 0 and 'gender' in mon:
                check(p + 'gender', mon['gender'], int(view['gender'][side, slot]))
            alive = mon['hp'] > 0 or hp > 0
            if alive:check(p + 'status', mon['status'], STATUS[int(view['status'][side, slot])])
            if alive and mon['status'] == 'slp':
                check(p + 'status_counter', mon['status_time'], int(view['status_counter'][side, slot]))
            check(p + 'item', mon['item'], _name(vocab, 'items', view['item'][side, slot]))
            check(p + 'item_knocked', mon['item_knocked'], bool(view['item_knocked'][side, slot]) if 'item_knocked' in view else False)
            check(p + 'pp', mon['pp'], [int(x) for x in view['pp'][side, slot, :len(mon['pp'])]])
        if sd['active'] != active or sd['active'] is None:continue
        # Active-only fields: Showdown clears volatiles and stages on switch-out.
        mon = sd['mons'][active];v = mon['volatiles'];p = f'{side}:{active}:'
        if mon['hp'] > 0 and mon['status'] == 'tox':
            check(p + 'status_counter', mon['tox_stage'], int(view['status_counter'][side, active]))
        check(p + 'boosts', mon['boosts'], [int(x) for x in view['boosts'][side, active]])
        check(p + 'confusion_counter', v['confusion'] or 0, int(view['confusion_counter'][side, active]))
        check(p + 'choice_move', v['choicelock'] or '', _name(vocab, 'moves', view['choice_move'][side, active]))
        check(p + 'encore_counter', (v['encore'] or {}).get('duration') or 0, int(view['encore_counter'][side, active]))
        check(p + 'encore_move', (v['encore'] or {}).get('move') or '', _name(vocab, 'moves', view['encore_move'][side, active]))
        check(p + 'substitute_hp', v['substitute'] or 0, int(view['substitute_hp'][side, active]))
        for name, (read, neutral) in OPTIONAL.items():
            check(p + name, read(v), int(view[name][side, active]) if name in view else neutral)
        check(p + 'destiny_bond', v['destinybond'],
              bool(int(view['volatile'][side, active]) & destiny_bond) if destiny_bond is not None else False)
        check(p + 'attract', v.get('attract', False), bool(int(view['volatile'][side, active]) & 128))
        if 'attract_source' in view:
            # The recorded source, mapped independently from the simulator's identity (its original party index).
            source = v.get('attract_source')
            check(p + 'attract_source', -1 if source is None else source, int(view['attract_source'][side, active]))
    if 'attract_source' in view:
        # The engine's own source-bit relation, independent of any digest: a recorded source exactly where ATTRACT is
        # set (a legacy relation may still read -1), and never a source without the bit.
        for side in range(2):
            for slot in range(6):
                held = bool(int(view['volatile'][side, slot]) & 128); source = int(view['attract_source'][side, slot])
                if not -1 <= source < 6 or (not held and source != -1):
                    check(f'{side}:{slot}:attract_source_relation', 'consistent', f'bit={held} source={source}')
    for side in range(2):
        check(f'{side}:mask', snapshot['sides'][side]['mask'], [bool(x) for x in mask[side]])
    done = bool(view['done'])
    check('winner', snapshot['winner'] if snapshot['ended'] else None, int(view['winner']) if done else None)
    return diffs


def transform_fields(view, mon, vocab, side, slot):
    """{field: (Showdown, engine)} for one mon (require_fields 'transform'). The engine keeps the original species and
    writes the copy in place; Showdown's species, stats, types, ability and Hidden Power are the current (copied) ones and
    baseMoveSlots the revert's moves and PP. A transformed engine mon is its side's active; its base slots are the saves."""
    active = int(view['active'][side]) == slot
    copied = bool(view['transformed'][side]) and active
    species = int(view['transform_species'][side]) if copied else int(view['species'][side, slot])
    moves = view['transform_moves'][side] if copied else view['moves'][side, slot]
    pp = view['transform_pp'][side] if copied else view['pp'][side, slot]
    n = len(mon['transform']['base_moves'])
    out = dict(transformed=(mon['transform']['transformed'], copied),
        species=(mon['transform']['species'], _name(vocab, 'species', species)),
        stats=(mon['transform']['stats'], [int(x) for x in view['stats'][side, slot, 1:]]),
        types=(mon['transform']['types'], [_name(vocab, 'types', x) for x in view['types'][side, slot] if int(x)]),
        ability=(mon['transform']['ability'], _name(vocab, 'abilities', view['ability'][side, slot])),
        base_moves=(mon['transform']['base_moves'], [_name(vocab, 'moves', x) for x in moves[:n]]),
        base_pp=(mon['transform']['base_pp'], [int(x) for x in pp[:n]]))
    if 'hiddenpower' in mon['moves']:   # Hidden Power's type and power matter only to a mon that has it
        out['hidden_power'] = ([mon['transform']['hp_type'], mon['transform']['hp_power']],
            [_name(vocab, 'types', view['hidden_power_type'][side, slot]), int(view['hidden_power_power'][side, slot])])
    return out


def lines_in_order(log, expected):
    """Whether `expected` appears in `log` as one adjacent run, in order (exact protocol lines)."""
    log, expected = list(log), list(expected)
    return any(log[i:i + len(expected)] == expected for i in range(len(log) - len(expected) + 1))


def field_kind(field):
    return field.rsplit(':', 1)[-1]


def judge(scenario, cases):
    """Did the run meet the scenario's stated expectation?"""
    expect = scenario.get('expect', dict(exact=True))
    if expect.get('exact'):
        return all(c['status'] == 'EXACT' for c in cases), 'every case exact'
    allowed = set(expect.get('mismatch_fields', ()))
    exact_when = expect.get('exact_cases', [])
    reasons = []
    for c in cases:
        must_exact = any(all(c['assignment'].get(k) == v for k, v in rule.items()) for rule in exact_when)
        if must_exact and c['status'] != 'EXACT':reasons.append(f"{c['case_id']}: expected EXACT, got {c['status']}")
        if not must_exact:
            if c['status'] != 'MISMATCH':reasons.append(f"{c['case_id']}: expected MISMATCH, got {c['status']}")
            stray = sorted({field_kind(d['field']) for s in c['steps'] for d in s['diffs']} - allowed)
            if stray:reasons.append(f"{c['case_id']}: unexpected fields {stray}")
    return not reasons, '; '.join(reasons) or 'expected mismatches only'


# ---------------------------------------------------------------------------
# Engines.

class Showdown:
    def __init__(self, node, showdown_root):
        self.process = subprocess.Popen([node, str(ROOT / 'gpu_engine/effect_probe.cjs'), str(showdown_root)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def ask(self, **command):
        self.process.stdin.write(json.dumps(command) + '\n');self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:raise RuntimeError('effect_probe.cjs exited')
        reply = json.loads(line)
        if not reply.pop('ok'):raise RuntimeError(reply['error'])
        return reply

    def close(self):
        self.process.stdin.close();self.process.wait(timeout=30)


def load_pool(path, expected_sha):
    blob = Path(path).read_bytes();sha = hashlib.sha256(blob).hexdigest()
    if expected_sha and sha != expected_sha:raise ValueError(f'pool sha {sha} differs from {expected_sha}')
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata_utf8'].tobytes())
    return metadata, sha


class Engine:
    def __init__(self, metadata, lanes):
        import jax
        from gpu_engine import transition, state as state_module
        self.jax, self.transition = jax, transition
        self.table = transition.tables_from_metadata(metadata);self.lanes = lanes
        self.step = jax.jit(lambda s, a, c: transition.step_with_chance(s, a, self.table, c))
        self.mask = jax.jit(lambda s: transition.action_mask(s, self.table))
        self.destiny_bond = getattr(state_module, DESTINY_BOND_NAME, None)
        self.optional = tuple(n for n in OPTIONAL if n in state_module.BattleState._fields)
        self.fields = set(self.optional) | ({'item_knocked'} if 'item_knocked' in state_module.BattleState._fields else set())
        self.fields |= ({'destiny_bond'} if self.destiny_bond is not None else set())
        self.fields |= ({'effect'} if 'effect' in transition.ChanceInputs._fields else set())
        self.fields |= ({'transform'} if set(TRANSFORM_LEAVES) <= set(state_module.BattleState._fields) else set())
        self.has_effect = 'effect' in transition.ChanceInputs._fields
        self.pstep = None

    def enable_device(self, belief_tables, compiler_options=None, *, eager=False):
        """Device mode: the public path, initialize_with_public / step_with_public with a fresh tracker and the given
        belief tables (Device.belief_tables). compiler_options (e.g. LOW_OPTIMIZATION) compile that one executable ahead
        of its first call with those XLA options; eager runs it op by op under jax.disable_jit (the same program, no
        step compile: the light tier's mode)."""
        transition, table = self.transition, self.table
        # The belief tables are an argument, not a closure constant: as constants they multiply the step's CPU compile
        # memory (every gather from them carries its own copy).
        public = lambda s, a, tk, c, bt: transition.step_with_public(s, a, table, tk, belief_tables=bt, chance_inputs=c)
        self.pjit = public if eager else self.jax.jit(public)
        self.pstep, self.compiler_options, self.eager, self.belief_tables = None, compiler_options, eager, belief_tables

    def _raw(self, rows):
        from gpu_engine.team_pool import FIELDS
        pool = {}
        for name in FIELDS:
            teams = []
            for team in rows:
                if len(team) != 6:raise ValueError('the engine needs six-member teams')
                teams.append([m[name] for m in team])
            pool[name] = np.asarray(teams)
        state=self.transition.state_from_pool(pool, np.tile([[0, 1]], (self.lanes, 1)), seed=0)
        genders=getattr(self,'explicit_genders',None)
        if genders is not None:
            import jax.numpy as j
            state=state._replace(gender=j.broadcast_to(j.asarray(genders,j.int32),state.gender.shape))
        return state

    def _initial_coin(self, initial_ties):
        if initial_ties is None:return None
        values=np.asarray(initial_ties)
        if values.shape!=(self.lanes,) or values.dtype.kind not in 'iu' or not np.isin(values,[0,1]).all():
            raise ValueError('one initial tie bit per engine lane required')
        import jax.numpy as j
        return j.asarray(values,j.int32)

    def start(self, rows, initial_ties=None):
        return self.jax.block_until_ready(self.transition.initialize(self._raw(rows), self.table,
            tie_coin=self._initial_coin(initial_ties)))

    def start_public(self, rows, initial_ties=None):
        """(state, trackers): the same lanes and initial coins through initialize_with_public."""
        init = self.transition.initialize_with_public(self._raw(rows), self.table, belief_tables=self.belief_tables,
            tie_coin=self._initial_coin(initial_ties))
        return self.jax.block_until_ready((init.state, init.trackers))

    def chance(self, tapes, auxes):
        import jax.numpy as j
        stack = lambda key, dtype=j.int32: j.asarray(np.asarray([t[key] for t in tapes]), dtype)
        fields = dict(draws=stack('draws'), secondary=stack('secondary'), sleep_talk=stack('sleep_talk'),
            phazing=stack('phazing'),
            entry_ties=j.asarray(np.asarray([a['entry_ties'] for a in auxes]), j.int32),
            initial_tie=j.asarray(np.asarray([a['initial_tie'] for a in auxes]), j.int32))
        if self.has_effect:
            # Harness-only backports can test an older engine as the negative
            # control. Its declared effect columns are unchanged; Showdown
            # still consumes the new column and exposes missing behavior.
            fields['effect'] = stack('effect')[..., :len(self.transition.EFFECT_BOUNDS)]
        if 'shed_skin' in self.transition.ChanceInputs._fields:fields['shed_skin']=stack('shed_skin')
        return self.transition.ChanceInputs(**fields)

    def advance(self, state, actions, tapes, auxes):
        import jax.numpy as j
        result = self.step(state, j.asarray(np.asarray(actions), j.int32), self.chance(tapes, auxes))
        return self.jax.block_until_ready(result)

    def advance_public(self, state, trackers, actions, tapes, auxes):
        import jax.numpy as j
        args = (state, j.asarray(np.asarray(actions), j.int32), trackers, self.chance(tapes, auxes), self.belief_tables)
        if self.eager:
            with self.jax.disable_jit():
                return self.jax.block_until_ready(self.pjit(*args))
        if self.pstep is None:
            self.pstep = (self.pjit if self.compiler_options is None
                          else self.pjit.lower(*args).compile(compiler_options=self.compiler_options))
        return self.jax.block_until_ready(self.pstep(*args))

    def views(self, state):
        arrays = {name: np.asarray(getattr(state, name)) for name in state._fields if name != 'keys'}
        mask = np.asarray(self.mask(state)) & requested_seats(arrays)[..., None]
        return arrays, mask


def lane_view(arrays, lane):
    return {name: value[lane] for name, value in arrays.items()}


# ---------------------------------------------------------------------------

class Device:
    """Device mode's run-wide pieces: the B2 catalog and batched folds (effect_probe_device), the device's belief tables
    compiled from the same catalog (engine_device_observation.compile_tables, as the production collector builds them),
    and the allowlist."""
    def __init__(self, catalog, metadata, lanes, allowlist=None, pins=None, narrowing=None):
        from gpu_engine import effect_probe_device as dev
        self.allowlist = dev.ALLOWLIST if allowlist is None else allowlist
        if pins is None and self.allowlist and not dev.PINS_PATH.exists():
            # an absent pins file would leave every allowlisted diff open; to record pins from scratch, commit an
            # empty one (its schema and "pins": []) and run scripts/record_effect_probe_device_pins.py on the run
            raise FileNotFoundError(f'{dev.PINS_PATH.name} is missing: every ALLOWLIST entry is pinned to its values')
        self.pins = dev.PINS if pins is None else pins
        self.used = set()
        from gpu_engine import engine_device_observation
        self.dev, self.catalog = dev, catalog
        self.belief_tables = engine_device_observation.compile_tables(metadata, catalog=catalog).belief
        # --set-posterior (narrowing A): the producer's tables on, and the pin fields checked against set_posterior
        # (gpu_engine/effect_probe_set_posterior.py) instead of B2, which carries no set_posterior pin here.
        self.narrowing = narrowing
        if narrowing is not None:self.belief_tables = narrowing.tables(self.belief_tables)
        self.b2 = dev.B2Batch(catalog, 2 * lanes)

    def reset(self, owners):
        self.b2.reset(owners)
        if self.narrowing is not None:self.narrowing.reset()

    def feed(self, deltas):
        if self.narrowing is None:return self.b2.feed(deltas)
        return self.narrowing.feed_b2(self.b2, deltas)

    @classmethod
    def for_scenarios(cls, scenarios, showdown, showdown_root, metadata, lanes, allowlist=None, set_posterior=False):
        """B2's catalog, and the device belief tables compiled from it, over the authored sets of EVERY scenario file in
        gpu_engine/effect_probes (the directory's contents, tracked or not) plus the run's own: one fixed universe, so a
        belief field never depends on which scenarios share a run or a shard (a per-run catalog let a variant exclusion
        show or hide with the shard layout). A belief mask pin is a bit word over this catalog, so adding or changing a
        set of a pinned species means recording the pins again."""
        from gpu_engine import effect_probe_device as dev
        committed = [load_scenario(p) for p in sorted((ROOT / 'gpu_engine/effect_probes').glob('*.json'))]
        teams = {json.dumps(s['teams'], sort_keys=True): s['teams'] for s in committed + list(scenarios)}
        sets = [showdown.ask(cmd='prepare', teams=t)['sets'] for _, t in sorted(teams.items())]
        catalog = dev.compile_b2(sets, showdown_root)
        narrowing = None
        if set_posterior:
            from pokezero.dex import load_showdown_dex_cached
            from gpu_engine import effect_probe_set_posterior
            dex = load_showdown_dex_cached(showdown_root)
            narrowing = effect_probe_set_posterior.Narrowing(catalog, dev.literal_source(sets, dex), dex, metadata)
        return cls(catalog, metadata, lanes, allowlist, narrowing=narrowing)

    def compare(self, scenario, record, step, trackers, b2, lane, vocab, channels=None, state=None):
        """One case's device-vs-B2 comparison after `step` ('initial' before the first request); a step with open diffs
        keeps that step's two player channels."""
        dev = self.dev;device = record['device'];narrowing = getattr(self, 'narrowing', None)
        if narrowing is not None and channels is not None:narrowing.feed(lane, step, channels, state)
        refused = [self.b2.refused[q] for q in (2 * lane, 2 * lane + 1)]
        if any(refused):
            # B2 stops at this step; an allowlisted refusal (field 'b2_refusal') is a known B2 limit, explained.
            key = (scenario['move'], record['case_id'], step, 'b2_refusal')
            refusals = [dict(r, step=step) for r in refused if r]
            refusal = refusals[0]
            if len(refusals) > 1:refusal['other_streams'] = refusals[1:]
            if key in self.allowlist:
                # explained only if every refusing stream (either owner) is the pinned refusal (kind and error code);
                # any other refusal stays B2_REFUSED
                self.used.add(key)
                pin = self.pins.get(key)
                if all(dev.refusal_matches(r, pin) for r in refusals):refusal['reason'] = self.allowlist[key]
                else:refusal.update(unpinned_reason=self.allowlist[key], pin=pin)
            device.update(status='B2_LIMIT' if 'reason' in refusal else 'B2_REFUSED', refusal=refusal);return
        numeric = []
        b2_view = dev.b2_view(b2, lane, self.catalog)
        diffs = dev.compare_views(dev.device_view(trackers, lane, vocab), b2_view, numeric)
        if narrowing is not None:
            from gpu_engine.effect_probe_set_posterior import PIN_FIELDS
            diffs = [d for d in diffs if dev.field_kind(d['field']) not in PIN_FIELDS] + narrowing.diffs(trackers, b2_view, lane)
            device.setdefault('narrowing', []).extend(dict(step=step, **row) for row in narrowing.last_rows)
        open_, allowed = dev.apply_allowlist(scenario['move'], record['case_id'], step, diffs, self.used, self.allowlist,
                                             self.pins)
        device['steps_compared'] += 1;device['numeric'] += len(numeric)
        if open_ or allowed or numeric:
            device['steps'].append(dict(step=step, diffs=open_, allowlisted=allowed, numeric=numeric))
            if open_ and channels is not None:device['steps'][-1]['channels'] = channels


def judge_device(records):
    """Device mode's verdict: every case EXACT (allowlisted mismatches only) or B2_LIMIT (exact until an allowlisted B2
    refusal), with equal public and chance states."""
    reasons = [f"{r['case_id']}: device {r['device']['status']}" for r in records
               if r['device']['status'] not in ('EXACT', 'B2_LIMIT') or not r['device']['state_equal']
               or any(st['diffs'] for st in r['device']['steps'])]
    return not reasons, '; '.join(reasons) or 'every case exact on the device public path'


def run_scenario(scenario, engine, showdown, metadata, device=None, *, guard_apply=('engine', 'showdown'),
                 engine_edit=None):
    """One scenario on both engines. `guard_apply` and `engine_edit` exist for the guard-edit refusal tests: a guard
    edit applied to one side only, or written wrongly on the engine side, must refuse the case."""
    engine_edit = engine_edit or apply_engine_edits
    missing = sorted(set(scenario.get('require_fields', ())) - engine.fields)
    if missing:
        return dict(schema=RESULT_SCHEMA, move=scenario['move'], format=scenario['format'], cases=0,
            status_counts={'MISSING_ENGINE_FIELDS': 1}, missing_engine_fields=missing, expectation=scenario.get('expect'),
            expectation_met=False, expectation_detail=f'engine lacks required fields {missing}', results=[])
    prepared = showdown.ask(cmd='prepare', teams=scenario['teams'])
    engine.explicit_genders=prepared.get('genders')
    if prepared['vocabulary'] != metadata['vocabulary']:raise ValueError('probe vocabulary differs from the pool metadata')
    transform = 'transform' in scenario.get('require_fields', ())
    cases = enumerate_cases(scenario)
    if len(cases) > engine.lanes:raise ValueError(f"{scenario['move']}: {len(cases)} cases exceed {engine.lanes} lanes")
    vocab = metadata['vocabulary']
    initial_ties=[step_inputs(scenario,case,0)[1]['initial_tie'] for case in cases]
    start = dict(cmd='start', format=scenario['format'], seed=scenario['seed'], cases=len(cases),
        sets=prepared['sets'], initial_ties=initial_ties)
    if device is not None:start['device'] = True
    started = showdown.ask(**start)
    lane_initial_ties=initial_ties+[initial_ties[0]]*(engine.lanes-len(cases))
    state = engine.start(prepared['rows'], initial_ties=lane_initial_ties)
    arrays, mask = engine.views(state)
    if device is not None:
        dev = device.dev
        pstate, trackers = engine.start_public(prepared['rows'], initial_ties=lane_initial_ties)
        initial_equal = dev.trees_equal(state, pstate)
        device.reset([0, 1] * engine.lanes)
        device.feed([lines for i in range(len(cases)) for lines in started['channels'][i]] + [None] * (2 * (engine.lanes - len(cases))))
        host_trackers, host_b2 = engine.jax.device_get(trackers), device.b2.host()
        host_state = engine.jax.device_get(pstate)
    records = []
    # Start-of-battle randomness runs on the seeded PRNG but is audited: anything
    # beyond the shared initial tie, inert gender and the no-Quick-Claw roll
    # (a real Quick Claw or an uncoupled gender that matters) stays unresolved.
    initial_random = [e for e in started['audit'] if e['kind'] in ('INITIAL_RANDOM', 'UNRESOLVED')]
    for i, case in enumerate(cases):
        diffs = compare_lane(lane_view(arrays, i), started['snapshots'][i], vocab, mask=mask[i],
            destiny_bond=engine.destiny_bond, transform=transform)
        records.append(dict(case_id=case['case_id'], assignment=case['assignment'], status=None, initial_diffs=diffs,
            initial_audit=started['audit'], initial_detector=(started.get('detectors') or [None] * len(cases))[i], steps=[], last_tape=None,
            last_aux=None, live=True, last_snapshot=started['snapshots'][i],
            sim_log=[(0, line) for line in started['snapshots'][i]['log_tail']], snapshots={0: started['snapshots'][i]}))
        if initial_random:records[-1].update(status='UNRESOLVED_INITIAL_CHANCE', live=False)
        elif diffs:records[-1].update(status='INITIAL_MISMATCH', live=False)
        if device is not None:
            records[-1]['device'] = dict(status=None, state_equal=initial_equal, steps_compared=0, steps=[], refusal=None, numeric=0)
            if records[-1]['live']:
                device.compare(scenario, records[-1], 'initial', host_trackers, host_b2, i, vocab, started['channels'][i],
                               state=host_state)
    guard_used = False
    for step, script in enumerate(scenario['script']):
        if not any(r['live'] for r in records):break
        edits = scenario.get('before', {}).get(str(step))
        if edits:
            guard_used = True
            # the state must be exact BEFORE the edit as well as after it (registered guard_d_only rule)
            for i, record in enumerate(records):
                if not record['live']:continue
                pre = compare_lane(lane_view(arrays, i), record['last_snapshot'], vocab, mask=mask[i],
                                   destiny_bond=engine.destiny_bond, transform=transform)
                record.setdefault('guard_pre_edit', []).append(dict(step=step, diffs=pre))
                if pre:record.update(status='GUARD_PRE_EDIT_MISMATCH', live=False)
            if not any(r['live'] for r in records):break
            every_lane = list(range(engine.lanes))
            if 'engine' in guard_apply:
                state = engine_edit(state, edits, every_lane, vocab)
                if device is not None:pstate = engine_edit(pstate, edits, every_lane, vocab)
            edited = showdown.ask(cmd='edit', edits=edits if 'showdown' in guard_apply else [],
                                  live=[r['live'] for r in records])
            arrays, mask = engine.views(state)
            if device is not None:edit_equal = dev.trees_equal(state, pstate)
            for i, record in enumerate(records):
                if not record['live']:continue
                sd = edited['results'][i]
                entry = dict(step=step, edits=edits, error=sd['error'], diffs=[])
                record.setdefault('guard_edits', []).append(entry)
                if sd['error']:
                    record.update(status='GUARD_EDIT_REFUSED', live=False);continue
                entry['diffs'] = guard_edit_diffs(lane_view(arrays, i), sd['snapshot'], vocab, mask[i], edits,
                                                  destiny_bond=engine.destiny_bond, transform=transform)
                record['last_snapshot'] = sd['snapshot']
                if entry['diffs']:record.update(status='GUARD_EDIT_MISMATCH', live=False);continue
                if device is not None:
                    record['device']['state_equal'] &= edit_equal
                    # the public readers saw no line for the edit: their comparison stops here and never counts
                    if record['device']['status'] is None:record['device']['status'] = 'GUARD_D_ONLY'
        pending = np.asarray(state.pending_residual)
        tapes, auxes, actions, choices = [], [], [], []
        active = np.asarray(state.active)
        for i, record in enumerate(records):
            body, aux = step_inputs(scenario, cases[i], step)
            if pending[i] and record['last_tape'] is not None:
                # Reuse the saved turn block, but replacement entries consume the
                # current request's authored entry coordinates, never the saved ones.
                body, aux = record['last_tape'], dict(record['last_aux'],entry_ties=aux['entry_ties'])
            else:
                record['last_tape'], record['last_aux'] = body, aux
            tapes.append(dict(schema=TAPE_SCHEMA, nonce=f"{scenario['move']}:{i}:{step}", **body,
                entry_ties=list(aux['entry_ties']),resuming=bool(pending[i])));auxes.append(aux)
            actions.append([engine_action(script[s], int(active[i, s])) for s in range(2)])
            choices.append(list(script))
        for lane in range(len(cases), engine.lanes):
            tapes.append(tapes[0]);auxes.append(auxes[0]);actions.append(actions[0])
        if any(a < 0 for row in actions[:len(cases)] for a in row):
            for i, row in enumerate(actions[:len(cases)]):
                if records[i]['live'] and min(row) < 0:records[i].update(status='SCRIPT_INVALID_FOR_ENGINE', live=False)
            actions = [[max(0, a) for a in row] for row in actions]
        live = [r['live'] for r in records]
        reply = showdown.ask(cmd='step', tapes=tapes[:len(cases)], choices=choices[:len(cases)], live=live)
        result = engine.advance(state, actions, tapes, auxes);state = result.state
        arrays, mask = engine.views(state);invalid = np.asarray(result.invalid_actions)
        compared = []
        if device is not None:
            public = engine.advance_public(pstate, trackers, actions, tapes, auxes)
            pstate, trackers = public.step.state, public.trackers
            step_equal = (dev.trees_equal(result.state, pstate) and dev.trees_equal(result.invalid_actions, public.step.invalid_actions)
                          and dev.trees_equal(result.placeholder_moves, public.step.placeholder_moves))
            device.feed([lines for i in range(len(cases)) for lines in (reply['results'][i]['channels'] if live[i] else [None, None])]
                           + [None] * (2 * (engine.lanes - len(cases))))
            host_trackers, host_b2 = engine.jax.device_get(trackers), device.b2.host()
        for i, record in enumerate(records):
            if not live[i]:continue
            sd = reply['results'][i]
            unresolved = [e for e in sd['audit'] if e['kind'] == 'UNRESOLVED']
            entry = dict(step=step, choices=choices[i], engine_actions=actions[i], tape=tapes[i],
                coupled=[(e['role'], e['side'], e['raw']) for e in sd['audit'] if e['kind'] == 'COUPLED'],
                inert=[e['kind'] for e in sd['audit'] if e['kind'].startswith('INERT')], diffs=[],
                detector=sd.get('detector'))
            record['steps'].append(entry)
            if unresolved:
                entry['unresolved'] = unresolved;record.update(status='UNRESOLVED', live=False);continue
            if sd['ignored']:entry['ignored_choices'] = sd['ignored']
            if sd['error']:
                entry['showdown_error'] = sd['error'];record.update(status='SHOWDOWN_ERROR', live=False);continue
            if invalid[i]:
                record.update(status='ENGINE_INVALID_ACTION', live=False);continue
            entry['diffs'] = compare_lane(lane_view(arrays, i), sd['snapshot'], vocab, mask=mask[i],
                destiny_bond=engine.destiny_bond, transform=transform)
            if scenario.get('a2_guard') is not None:
                tail = sd['snapshot']['log_tail']
                record['sim_log'] += [(step + 1, line) for line in _new_log_lines([l for _, l in record['sim_log']], tail)]
                record['snapshots'][step + 1] = sd['snapshot']
                record.setdefault('engine_pp', {})[step + 1] = [[[int(x) for x in arrays['pp'][i][s_, p_]] for p_ in range(6)]
                                                                for s_ in range(2)]
            record['last_snapshot'] = sd['snapshot']
            compared.append(i)
            if entry['diffs']:entry['showdown_log_tail'] = sd['snapshot']['log_tail']
            expected_lines = scenario.get('showdown_lines', {}).get(str(step))
            if expected_lines and not lines_in_order(sd['snapshot']['log_tail'], expected_lines):
                entry.update(showdown_lines_missing=expected_lines, showdown_log_tail=sd['snapshot']['log_tail'])
                record.update(status='SHOWDOWN_LINES_MISSING', live=False);continue
            if sd['snapshot']['ended'] or bool(arrays['done'][i]):record['live'] = False
        if device is not None:
            for i, record in enumerate(records):
                if not live[i]:continue
                record['device']['state_equal'] &= step_equal
                if i in compared and record['device']['status'] is None:
                    device.compare(scenario, record, step, host_trackers, host_b2, i, vocab, reply['results'][i]['channels'])
    if scenario.get('a2_guard') is not None:
        for record in records:
            record['guard_check'] = guard_branch_check(scenario, record)
            if record['status'] is None and record['guard_check']['problems']:
                record['status'] = 'GUARD_BRANCH_' + record['guard_check']['problems'][0]['kind']
    for record in records:
        for key in ('last_snapshot', 'sim_log', 'snapshots', 'engine_pp'):record.pop(key, None)
        if record['status'] is None:
            record['status'] = 'MISMATCH' if any(s['diffs'] for s in record['steps']) else 'EXACT'
        mismatched = [s['step'] for s in record['steps'] if s['diffs']]
        record['first_mismatch_step'] = mismatched[0] if mismatched else None
        record['diff_fields'] = sorted({field_kind(d['field']) for s in record['steps'] for d in s['diffs']})
        for key in ('live', 'last_tape', 'last_aux'):record.pop(key)
        if device is not None:
            d = record['device']
            if not d['state_equal']:d['status'] = 'STATE_DIVERGED'
            elif d['status'] is None:
                d['status'] = ('NOT_COMPARED' if not d['steps_compared']
                    else 'MISMATCH' if any(x['diffs'] for x in d['steps']) else 'EXACT')
            elif d['status'] == 'B2_LIMIT' and any(x['diffs'] for x in d['steps']):d['status'] = 'MISMATCH'
            d['diff_fields'] = sorted({device.dev.field_kind(x['field']) for st in d['steps'] for x in st['diffs']})
            d['allowlisted_fields'] = sorted({device.dev.field_kind(x['field']) for st in d['steps'] for x in st['allowlisted']})
    met, reason = judge(scenario, records)
    counts = {}
    for record in records:counts[record['status']] = counts.get(record['status'], 0) + 1
    out = dict(schema=RESULT_SCHEMA, move=scenario['move'], format=scenario['format'], cases=len(records),
        mode=GUARD_MODE if guard_used else 'ordinary',
        status_counts=counts, expectation=scenario.get('expect'), expectation_met=met, expectation_detail=reason,
        engine_fields=sorted(engine.fields), neutral_engine_fields=sorted(set(REQUIRABLE) - engine.fields - {'effect'}),
        require_fields=scenario.get('require_fields', []),
        effect_stream_in_engine=engine.has_effect, sets=prepared['sets'], script=scenario['script'],
        axes=scenario.get('axes', []), results=records)
    if device is not None:
        device_counts = {}
        for record in records:device_counts[record['device']['status']] = device_counts.get(record['device']['status'], 0) + 1
        device_met, device_reason = judge_device(records)
        out['device'] = dict(status_counts=device_counts, met=device_met, detail=device_reason,
            steps_compared=sum(r['device']['steps_compared'] for r in records),
            steps_exact=sum(r['device']['steps_compared'] - len(r['device']['steps']) for r in records),
            steps_numeric_only=sum(1 for r in records for st in r['device']['steps'] if st['numeric'] and not st['diffs'] and not st['allowlisted']),
            steps_allowlisted=sum(1 for r in records for st in r['device']['steps'] if st['allowlisted'] and not st['diffs']),
            steps_open=sum(1 for r in records for st in r['device']['steps'] if st['diffs']),
            state_equal=all(r['device']['state_equal'] for r in records), numeric=sum(r['device']['numeric'] for r in records),
            allowlisted=[dict(case_id=r['case_id'], step=st['step'], **x) for r in records for st in r['device']['steps'] for x in st['allowlisted']])
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('scenarios', nargs='+', help='scenario JSON files')
    parser.add_argument('--team-pool', required=True, help='pool .npz whose metadata defines the vocabulary and tables')
    parser.add_argument('--expected-pool-sha', required=True, help='sha256 of --team-pool; the pool is refused when it differs')
    parser.add_argument('--showdown-root', required=True)
    parser.add_argument('--node', default='node')
    parser.add_argument('--out', required=True, help='output directory (must not exist)')
    parser.add_argument('--lanes', type=int, default=16, help='engine batch (one lane per case; padded)')
    parser.add_argument('--device', action='store_true', help='also compare the device public path (step_with_public) '
                        'with B2\'s fold of the Showdown lines (gpu_engine/effect_probe_device.py)')
    parser.add_argument('--device-low-optimization', action='store_true',
                        help='compile step_with_public with LOW_OPTIMIZATION')
    parser.add_argument('--device-eager', action='store_true',
                        help='run step_with_public op by op (jax.disable_jit): no step compile, slow steps')
    parser.add_argument('--set-posterior', action='store_true',
                        help='device mode with set_posterior_narrowing\'s producer on: the pins against set_posterior '
                        '(gpu_engine/effect_probe_set_posterior.py)')
    parser.add_argument('--set-posterior-law', type=int, choices=(2, 3), default=None,
                        help='device mode with the shared set-posterior law declared on the belief tables '
                        '(engine_device_belief.enable_law): the law\'s device fixes are traced')
    args = parser.parse_args(argv)
    if args.set_posterior and not args.device:parser.error('--set-posterior is a device mode')
    if args.set_posterior_law and not args.device:parser.error('--set-posterior-law is a device mode')
    out = Path(args.out)
    if out.exists():raise FileExistsError(f'{out} exists')
    scenarios = [load_scenario(p) for p in args.scenarios]
    moves = [s['move'] for s in scenarios]
    if len(set(moves)) != len(moves):raise ValueError('one scenario per move')
    metadata, pool_sha = load_pool(args.team_pool, args.expected_pool_sha)
    engine = Engine(metadata, args.lanes);showdown = Showdown(args.node, args.showdown_root)
    device = None
    if args.device:
        device = Device.for_scenarios(scenarios, showdown, args.showdown_root, metadata, args.lanes,
                                      set_posterior=args.set_posterior)
        if args.set_posterior_law:
            from gpu_engine import engine_device_belief
            device.belief_tables = engine_device_belief.enable_law(device.belief_tables, args.set_posterior_law)
        engine.enable_device(device.belief_tables, LOW_OPTIMIZATION if args.device_low_optimization else None,
                             eager=args.device_eager)
    out.mkdir(parents=True)
    source = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    dirty = subprocess.run(['git', '-C', str(ROOT), 'status', '--porcelain', '--', 'gpu_engine', 'src'], capture_output=True, text=True).stdout
    summary = dict(schema=RESULT_SCHEMA + '.summary', source_commit=source, source_dirty=bool(dirty.strip()), pool_sha256=pool_sha,
        showdown_root=str(args.showdown_root), scenarios={}, **({'set_posterior': True} if args.set_posterior else {}),
        **({'set_posterior_law': args.set_posterior_law} if args.set_posterior_law else {}))
    try:
        for path, scenario in zip(args.scenarios, scenarios):
            result = run_scenario(scenario, engine, showdown, metadata, device=device)
            result.update(scenario_path=str(path), source_commit=source, pool_sha256=pool_sha)
            (out / f"{scenario['move']}.json").write_text(json.dumps(result, indent=1, default=str) + '\n')
            summary['scenarios'][scenario['move']] = dict(cases=result['cases'], status_counts=result['status_counts'],
                expectation_met=result['expectation_met'], detail=result['expectation_detail'],
                diff_fields=sorted({f for r in result['results'] for f in r['diff_fields']}))
            if device is not None:
                d = result['device']
                summary['scenarios'][scenario['move']]['device'] = dict(status_counts=d['status_counts'], met=d['met'],
                    steps_compared=d['steps_compared'], steps_exact=d['steps_exact'], steps_numeric_only=d['steps_numeric_only'],
                    steps_allowlisted=d['steps_allowlisted'], steps_open=d['steps_open'], state_equal=d['state_equal'], numeric=d['numeric'],
                    allowlisted=len(d['allowlisted']), diff_fields=sorted({f for r in result['results'] for f in r['device']['diff_fields']}))
            print(json.dumps(dict(move=scenario['move'], **summary['scenarios'][scenario['move']])), flush=True)
    finally:
        showdown.close()
    ok = all(s['expectation_met'] for s in summary['scenarios'].values())
    if device is not None:
        rows = summary['scenarios'].values()
        summary['device'] = dict(scenarios=len(rows), cases=sum(s['cases'] for s in rows),
            cases_exact=sum(s['device']['status_counts'].get('EXACT', 0) for s in rows),
            cases_b2_limit=sum(s['device']['status_counts'].get('B2_LIMIT', 0) for s in rows),
            **{k: sum(s['device'][k] for s in rows) for k in ('steps_compared', 'steps_exact', 'steps_numeric_only',
                                                              'steps_allowlisted', 'steps_open')},
            state_equal=all(s['device']['state_equal'] for s in rows), met=all(s['device']['met'] for s in rows),
            numeric=sum(s['device']['numeric'] for s in rows), numeric_note=device.dev.NUMERIC_NOTE,
            allowlisted=sum(s['device']['allowlisted'] for s in rows),
            stale_allowlist=[list(k) for k in sorted(set(device.allowlist) - device.used, key=str)
                             if k[0] in summary['scenarios']],
            compared_fields=[f[0] for f in device.dev.FIELDS], left_out=device.dev.LEFT_OUT)
        ok = ok and summary['device']['met'] and not summary['device']['stale_allowlist']
    (out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
