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
# Gen 3 batch W03b (X10): random_power [2] in [0, 30300), the engine's ChanceInputs.random_power. Showdown's Psywave
# random(50, 151) is answered with 50 + v % 101 by chance_hooks.cjs (role 'random_power'), the value the engine reads
# (formula_moves.psywave_percent). Default 0 gives r = 50 on both sides; no other move reads it.
# Gen 3 batch W13 (wave-1 integration): residual_ties [8], each column in [0, 2), the engine's ChanceInputs.residual_ties
# (one row, not per side: field residual_ties.<column>). chance_hooks.cjs orders a two-handler Ingrain / Nightmare /
# Curse Residual group from column 0 / 1 / 2 (role 'residual_tie:<column>'; value 0 runs side 0 first), the engine's
# residual tie concat (transition.py) reads the same columns. Default all zero; columns 4-7 are frozen and unread.
RESIDUAL_TIES_COLUMNS = 8
# Gen 3 batch W06 (M03.R8 P4): lock_fatigue [2], one per side, in [0, 4), the engine's ChanceInputs.lock_fatigue
# (transition.LOCK_FATIGUE_BOUND; this module stays JAX-free, so the bound is restated here and move_proof refuses a
# mismatch with the loaded engine's declaration by name). chance_hooks.cjs answers the lockedmove fatigue confusion's
# random(2, 6) with 2 + v (role 'lock_fatigue'). Default 0: a fatigue confusion lasts 2. Column 3 of residual_ties
# orders a two-handler Uproar Residual group (role 'residual_tie:3').
LOCK_FATIGUE_BOUND = 4
# Gen 3 batch W19 (wave 6): item_pick [2] in [0, 60), the engine's ChanceInputs.item_pick (per side: field
# item_pick.<side>). chance_hooks.cjs answers a flavour-berry confusion Start's duration random(2, 6) with 2 + v % 4
# (role 'item_pick_confusion'), the value the engine's residual 10/4 handler reads (berries.consume_i2_berry). Default 0.
ITEM_PICK_BOUND = 60
# Gen 3 batch W18 (F-CRIT, G8): crit_third [2][6], each value in [0, 3), the engine's ChanceInputs.crit_third (field
# crit_third.<side>.<hit-1>). A ratio-4 critical on hit h of side s is crit_third[s][h-1] == 0 (chance_hooks.cjs role
# 'critical_third'). Default 1 everywhere: no ratio-4 critical, the neutral tape's "no crit".
CRIT_THIRD_HITS, CRIT_THIRD_BOUND = 6, 3
# Gen 3 batch W26 (M13), PROVISIONAL: conversion_type [2] in [0, 12252240), the engine's ChanceInputs.conversion_type.
# chance_hooks.cjs answers Conversion's / Conversion 2's sample(possibleTypes) with items[v % n] (role 'conversion_type'),
# the engine reads the same (copy_moves.pick). Default 0 picks the first candidate on both sides; no other move reads it.
CONVERSION_TYPE_BOUND = 12252240
DEFAULT_TAPE = dict(draws=[list(DEFAULT_ROW), list(DEFAULT_ROW)], secondary=[99, 99], sleep_talk=[0, 0],
                    effect=[[15, 0, 0, 0, 1], [15, 0, 0, 0, 1]], phazing=[0, 0], shed_skin=[99, 99], random_power=[0, 0],
                    residual_ties=[0] * RESIDUAL_TIES_COLUMNS, lock_fatigue=[0, 0], item_pick=[0, 0],
                    crit_third=[[1] * CRIT_THIRD_HITS, [1] * CRIT_THIRD_HITS], conversion_type=[0, 0])
# Entry coordinates are authored separately, then shared with the v6 Showdown tape.
# The initial coin is shared by both initializers; resuming is derived from engine state.
DEFAULT_AUX = dict(entry_ties=[0, 0], initial_tie=0)
# Gen 3 batch W05 (design ruling Q6; frozen layout Q1-Q2): multihit [2][20], the engine's ChanceInputs.multihit
# (gpu_engine/multihit.py MULTIHIT_BOUNDS, salt 2645751; field multihit.<side>.<column>), an OPTIONAL appended bank of
# tape v6. It is not in DEFAULT_TAPE: a scenario's tapes carry it only when the scenario requires it ('multihit' in
# require_fields) or names one of its fields (tape, tape_steps or an axis), so every other scenario sends the tape it sent
# before (carries_multihit). chance_hooks.cjs reads it for Gen 3's multi-hit loop (column 0 the [2,5] count index, 1-6
# critical / damage of hits 3-5, 7-8 critical / damage of Beat Up's sixth hit only (Gen 3 batch W17), 9-10 Triple Kick's later accuracy, 11 Twineedle's second secondary, 12-15
# the contact roll of hits 2-5, 16-19 an Effect Spore sleep of hits 2-5) and refuses a reader of it on a tape without it
# (MULTIHIT_STREAM_ABSENT). Neutral row: two hits (index 0), no critical hit (15), the minimum damage roll (0), later
# accuracy hits (0), no second poison (99), no contact proc (59), the shortest Effect Spore sleep (0).
MULTIHIT_BOUNDS = (8,) + (16,) * 8 + (100,) * 3 + (60,) * 4 + (4,) * 4
MULTIHIT_ROW = [0] + [15, 0] * 4 + [0, 0, 99] + [59] * 4 + [0] * 4
# Gen 3 batch W27: bounce_accuracy [2] in [0, 100), the engine's ChanceInputs.bounce_accuracy, indexed by the Magic Coat
# holder, is an optional appended bank on the same terms (carries_bank), so a tape recorded before it still steps as
# recorded. chance_hooks.cjs answers the reflected copy's tryMoveHit roll from bounce_accuracy[holder] (role
# 'bounce_accuracy') and refuses a reader of it on a tape without it (BOUNCE_ACCURACY_STREAM_ABSENT). Neutral value 0
# hits (0 < any positive threshold), like the neutral accuracy draw.
# Gen 3 batch W25 (M12.R7): caller_pick [2] and metronome [2], the engine's ChanceInputs of those names, OPTIONAL banks of
# tape v6 under multihit's rule: a scenario's tapes carry a bank only when it requires the field or names it (fields
# caller_pick.<side>, metronome.<side>). chance_hooks.cjs answers Assist's sample with the candidate at caller_pick % n and
# Metronome's with the one at `metronome`; on a tape without the bank that draw stays UNRESOLVED. Neutral value 0.
OPTIONAL_TAPE = dict(multihit=[list(MULTIHIT_ROW), list(MULTIHIT_ROW)], bounce_accuracy=[0, 0],
                     caller_pick=[0, 0], metronome=[0, 0])
MULTIHIT_HIT_SAMPLE = (2, 2, 2, 3, 3, 3, 4, 5)    # data/mods/gen3/scripts.ts:420 (multihit.HIT_SAMPLE)
MULTIHIT_MAX_HITS = 5                             # multihit.MAX_HITS
MULTIHIT_BEAT_UP_HITS = 6                         # Gen 3 batch W17: Beat Up's sixth hit has a critical and a damage roll only
# Gen 3 batch W21 (WIRE-RULINGS I4.R5): the held-item streams, a second OPTIONAL group of tape v6 carried together
# (carries_held_extra): quick_claw, one battle-wide value in [0, 5) (0 active; the engine's ChanceInputs.quick_claw), and
# held_extra [2][15] (gpu_engine/held_extra.py HELD_EXTRA_BOUNDS, salt 4242640): columns 0-5 King's Rock hits 1-6 and 6-11
# Focus Band hits 1-6 on the ATTACKER's row, 12 a delayed impact, 13 the confused holder's own self-hit, 14 a kick crash.
# Neutral: no Quick Claw (4), no flinch (99), no survival (9).
QUICK_CLAW_BOUND = 5
HELD_EXTRA_BOUNDS = (100,) * 6 + (10,) * 9
HELD_EXTRA_ROW = [99] * 6 + [9] * 9
HELD_TAPE = dict(quick_claw=QUICK_CLAW_BOUND - 1, held_extra=[list(HELD_EXTRA_ROW), list(HELD_EXTRA_ROW)])
RANDOM_POWER_BOUND = 30300
BOUNDS = dict(draws=DRAW_BOUNDS, effect=EFFECT_BOUNDS, secondary=100, sleep_talk=60, phazing=60, entry_ties=2, initial_tie=2,shed_skin=100,
              random_power=RANDOM_POWER_BOUND, residual_ties=2, multihit=MULTIHIT_BOUNDS,
              lock_fatigue=LOCK_FATIGUE_BOUND, item_pick=ITEM_PICK_BOUND,
              quick_claw=QUICK_CLAW_BOUND, held_extra=HELD_EXTRA_BOUNDS,
              crit_third=CRIT_THIRD_BOUND, conversion_type=CONVERSION_TYPE_BOUND, bounce_accuracy=100,
              caller_pick=232792560, metronome=336)


def psywave_percent(draw):
    """The simulator value r = random(50, 151) the adapter returns for an engine draw v: 50 + v % 101 (the engine's
    formula_moves.psywave_percent). Inverse: a simulator r in [50, 150] is the engine class {r - 50 + 101 k : k = 0..299};
    psywave_draw(r) = r - 50 is its least member (the finite-law cell representative)."""
    if type(draw) is not int or not 0 <= draw < RANDOM_POWER_BOUND:raise ValueError(f'random_power draw {draw!r} outside [0,{RANDOM_POWER_BOUND})')
    return 50 + draw % 101


def psywave_draw(percent):
    """Least engine draw v whose class gives the simulator value `percent` (inverse of psywave_percent)."""
    if type(percent) is not int or not 50 <= percent <= 150:raise ValueError(f'Psywave percent {percent!r} outside [50,150]')
    return percent - 50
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
# effect (ChanceInputs.effect), transform (the Transform leaves: compare_lane's transform fields), multihit
# (ChanceInputs.multihit), held_extra (ChanceInputs.quick_claw and held_extra), bounce_accuracy, caller_pick and
# metronome; a scenario requiring an optional bank also carries its streams on its tapes.
REQUIRABLE = tuple(OPTIONAL) + ('item_knocked', 'destiny_bond', 'effect', 'transform', 'multihit', 'held_extra',
                                'bounce_accuracy', 'caller_pick', 'metronome')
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
    expected = {'draws': 2, 'effect': 2, 'multihit': 2, 'held_extra': 2, 'crit_third': 2, 'initial_tie': 0, 'quick_claw': 0}.get(name, 1)
    if len(index) != expected:raise ValueError(f'{field}: {expected} indices required')
    if name == 'crit_third':
        # Gen 3 batch W18: side, then hit-1 (0..5).
        if index[0] not in (0, 1) or not 0 <= index[1] < CRIT_THIRD_HITS:raise ValueError(f'{field}: out of range')
    elif name in ('draws', 'effect', 'multihit', 'held_extra'):
        if index[0] not in (0, 1) or not 0 <= index[1] < len(bound):raise ValueError(f'{field}: out of range')
        bound = bound[index[1]]
    elif name == 'residual_ties':
        # One row of eight columns, not a per-side pair: the index is the column.
        if not 0 <= index[0] < RESIDUAL_TIES_COLUMNS:raise ValueError(f'{field}: column must be in [0,{RESIDUAL_TIES_COLUMNS})')
    elif index and index[0] not in (0, 1):raise ValueError(f'{field}: side must be 0 or 1')
    if type(value) is not int or not 0 <= value < bound:raise ValueError(f'{field}={value}: outside [0,{bound})')


def carries_bank(scenario, name):
    """Whether this scenario's tapes carry the optional bank `name` (OPTIONAL_TAPE): it requires the field, or its
    tape, tape_steps or axes name one of the bank's fields. Each bank is decided on its own."""
    return _names_stream(scenario, (name,))


carries = carries_bank


def carries_multihit(scenario):
    """Whether this scenario's tapes carry the optional multihit bank (OPTIONAL_TAPE): it requires the field, or its
    tape, tape_steps or axes name one of the bank's fields."""
    return carries_bank(scenario, 'multihit')


def carries_held_extra(scenario):
    """Whether this scenario's tapes carry the W21 held-item streams (HELD_TAPE, both together): it requires 'held_extra',
    or its tape, tape_steps or axes name a quick_claw or held_extra field."""
    return _names_stream(scenario, ('quick_claw', 'held_extra'))


def _names_stream(scenario, streams):
    named = [*scenario.get('tape', {}), *(f for fields in scenario.get('tape_steps', {}).values() for f in fields),
             *(axis['field'] for axis in scenario.get('axes', []))]
    return any(x in scenario.get('require_fields', ()) for x in streams) or any(_parse_field(f)[0] in streams for f in named)


def kept_quick_claw(body, state, lane):
    """The tape body a non-ordinary request sends (pure): a resumed or forced-switch request rolls no Quick Claw, so the
    tape repeats the engine's kept draw (state.quick_claw_draw), which chance_hooks.cjs checks against the simulator's
    standing battle.quickClawRoll. Every other request, and a tape without the stream, is returned unchanged."""
    if 'quick_claw' not in body:return body
    if not (np.asarray(state.pending_residual)[lane] or np.asarray(state.forced_switch)[lane].any()):return body
    return dict(body, quick_claw=int(np.asarray(state.quick_claw_draw)[lane]))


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
    tape.update({name: copy.deepcopy(bank) for name, bank in OPTIONAL_TAPE.items() if carries_bank(scenario, name)})
    if carries_held_extra(scenario):tape.update(copy.deepcopy(HELD_TAPE))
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
    from types import SimpleNamespace
    from .request_law import seat_requests
    names = ('hp', 'active', 'forced_switch', 'done', 'queued_switch_target')
    host = SimpleNamespace(**{name: np.asarray(state[name]) for name in names if name in state})
    return seat_requests(host, done=host.done, xp=np).requested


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
            # Gen 3 batch W24 (WIRE-RULINGS M10.R1): lastItem belongs to the active POSITION (the engine's last_item[side]); a
            # Gen 3 switch-in moves it to the incoming active and clears the old one (sim/battle-actions.ts:147-150), so a
            # mon outside the active slot holds none. A snapshot without the key (an older probe) and an engine without
            # the leaf read as none.
            if 'last_item' in mon:
                held_last = (_name(vocab, 'items', view['last_item'][side]) if 'last_item' in view else '') \
                    if slot == active else ''
                check(p + 'last_item', mon['last_item'], held_last)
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
        if 'names' in v:   # Rage: the raw volatile name against power_markers.RAGE (bit 17); absent from older snapshots
            check(p + 'rage', 'rage' in v['names'], bool(int(view['volatile'][side, active]) & (1 << 17)))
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


# Gen 3 batch W05 (design ruling Q6): per-hit attribution of the simulator's multi-hit draws. When the tape carries the
# multihit bank, chance_hooks.cjs writes `hit` (1-based), `move`, the bank `column` and, on critical / damage /
# secondary / contact rows, `substitute` on every COUPLED row of a multi-hit move use; multihit_attribution summarises and
# checks those rows per (nonce, seat, move). Rows without `hit` (every earlier tape, every other move) are ignored. Pure.
# Gen 3 batch W18: 'critical_third' is the same critical roll of a hit at ratio 4 (read from crit_third, every hit alike).
_HIT_SUFFIX = re.compile(r'_hit[0-9]+$')
_HIT_ROLE_KINDS = {'accuracy': 'accuracy', 'critical': 'critical', 'critical_third': 'critical', 'damage': 'damage', 'secondary': 'secondary',
                   'multihit_count': 'count', 'effect_spore_status': 'spore_status',
                   'effect_spore_sleep_duration': 'spore_sleep', 'static': 'contact',
                   'focus_band': 'focus_band', 'kings_rock': 'kings_rock'}   # batch W21: one roll of each per hit


def _hit_role_kind(role):
    base = _HIT_SUFFIX.sub('', str(role))
    return _HIT_ROLE_KINDS.get(base, 'contact' if base.startswith('contact_') else None)


def _ident_side(ident):
    """'p1a: Name' -> 0, 'p2a: Name' -> 1, else None."""
    return {'p1': 0, 'p2': 1}.get(str(ident)[:2])


def _protocol_moves(lines):
    """[{side, move, hitcount, miss}] per |move| line of `lines`, in order: the -hitcount value that follows it and whether
    a -miss line whose source is the user follows it, before the next |move|, |turn| or |upkeep| line."""
    blocks, current = [], None
    for line in lines or ():
        parts = str(line).split('|')
        if len(parts) < 3:continue
        tag = parts[1]
        if tag == 'move' and len(parts) >= 4:
            current = dict(side=_ident_side(parts[2]), move=re.sub(r'[^a-z0-9]', '', parts[3].lower()), hitcount=None,
                           miss=False)
            blocks.append(current)
        elif tag in ('turn', 'upkeep'):current = None
        elif current is not None and tag == '-hitcount' and len(parts) >= 4:
            current['hitcount'] = int(parts[3]) if parts[3].isdigit() else parts[3]
        elif current is not None and tag == '-miss' and _ident_side(parts[2]) == current['side']:current['miss'] = True
    return blocks


def multihit_attribution(audit, lines=None):
    """(uses, problems) from one step's chance_hooks.cjs audit (and, optionally, that step's protocol lines).

    uses: one dict per (nonce, seat, move) with hit-tagged rows: `sampled` (the [2,5] count the simulator drew, None for a
    fixed count), `executed` (the hits that actually ran: the highest hit with a damage roll, NEVER the sampled count),
    `later_stop` (the hit whose re-rolled Triple Kick accuracy failed, else None), `substitute_hits` (hits a Substitute
    absorbed), `secondary` (the per-hit secondary rolls with `reaches_target`: False on a Substitute hit), `rows`
    ([hit, role, raw] in draw order) and, with `lines`, `public_hitcount` (the -hitcount of the one matching |move| block,
    None when absent or ambiguous). problems: named strings, [] when the attribution holds:
    - MULTIHIT_ROW_UNKNOWN: a tagged row whose hit or role this harness does not know;
    - MULTIHIT_HIT_ORDER: a row of an earlier hit after a row of a later hit (a first-hit draw attributed to the second
      hit or the reverse);
    - MULTIHIT_DUPLICATE_ROLE: one role twice for one hit;
    - MULTIHIT_MISSING_ROLL: an executed hit without its critical or damage roll;
    - MULTIHIT_ROLL_AFTER_STOP: a roll of a hit beyond the executed count (a roll after the loop stopped), except the
      failed re-rolled accuracy of the stopping hit and hit 1's accuracy / count on a first-roll miss;
    - MULTIHIT_EXECUTED_EXCEEDS_COUNT: more executed hits than the sampled count;
    - MULTIHIT_CONTACT_BEHIND_SUBSTITUTE: a contact roll on a hit a Substitute absorbed;
    - MULTIHIT_HITCOUNT_DIFFERS (with lines): the public -hitcount differs from the executed count;
    - MULTIHIT_LATER_STOP_PUBLIC_MISS (with lines): a later Triple Kick termination printed -miss (it is not a public miss).
    """
    uses, order, problems = {}, [], []
    for e in audit:
        if e.get('kind') != 'COUPLED' or 'hit' not in e:continue
        key = (e.get('nonce'), e.get('side'), e.get('move'))
        if key not in uses:
            uses[key] = dict(last=0, rolls={}, sampled=None, rows=[])
            order.append(key)
        use, hit, kind = uses[key], e['hit'], _hit_role_kind(e.get('role'))
        where = f"{key[2]} seat {key[1]} hit {hit} {e.get('role')}"
        sixth = hit == MULTIHIT_BEAT_UP_HITS and key[2] == 'beatup' and kind in ('critical', 'damage')
        if type(hit) is not int or not (1 <= hit <= MULTIHIT_MAX_HITS or sixth) or kind is None:
            problems.append(f'MULTIHIT_ROW_UNKNOWN: {where}');continue
        if hit < use['last']:problems.append(f"MULTIHIT_HIT_ORDER: {where} after hit {use['last']}")
        use['last'] = max(use['last'], hit)
        if (hit, kind) in use['rolls']:problems.append(f'MULTIHIT_DUPLICATE_ROLE: {where}')
        use['rolls'][(hit, kind)] = e
        use['rows'].append([hit, e.get('role'), e.get('raw')])
        if kind == 'count':use['sampled'] = e.get('count')
    blocks = _protocol_moves(lines) if lines is not None else None
    out = []
    for key in order:
        use = uses[key];rolls = use['rolls'];nonce, side, move = key
        executed = max([h for h, k in rolls if k == 'damage'], default=0)
        failed = sorted(h for (h, k), e in rolls.items() if k == 'accuracy' and h > 1
                        and e.get('threshold') is not None and not e['raw'] < e['threshold'])
        stop = failed[0] if failed else None
        where = f'{move} seat {side}'
        for h in range(1, executed + 1):
            missing = [k for k in ('critical', 'damage') if (h, k) not in rolls]
            if missing:problems.append(f'MULTIHIT_MISSING_ROLL: {where} hit {h} lacks {missing}')
        for (h, k) in sorted(rolls):
            if h <= executed:continue
            if k == 'accuracy' and h == executed + 1 and h == stop:continue
            if executed == 0 and h == 1 and k in ('accuracy', 'count'):continue
            problems.append(f'MULTIHIT_ROLL_AFTER_STOP: {where} hit {h} {k} after {executed} executed hits')
        if stop is not None and executed != stop - 1:
            problems.append(f'MULTIHIT_ROLL_AFTER_STOP: {where} executed {executed} hits past the failed accuracy of hit {stop}')
        if use['sampled'] is not None and executed > use['sampled']:
            problems.append(f"MULTIHIT_EXECUTED_EXCEEDS_COUNT: {where} executed {executed} of {use['sampled']}")
        sub = {h: bool(e.get('substitute')) for (h, k), e in rolls.items() if k == 'damage'}
        for (h, k), e in sorted(rolls.items()):
            if k == 'contact' and (e.get('substitute') or sub.get(h)):
                problems.append(f"MULTIHIT_CONTACT_BEHIND_SUBSTITUTE: {where} hit {h} {e.get('role')}")
        summary = dict(nonce=nonce, side=side, move=move, sampled=use['sampled'], executed=executed, later_stop=stop,
                       substitute_hits=sorted(h for h, v in sub.items() if v),
                       secondary=[dict(hit=h, raw=e.get('raw'), threshold=e.get('threshold'),
                                       reaches_target=not (e.get('substitute') or sub.get(h)))
                                  for (h, k), e in sorted(rolls.items()) if k == 'secondary'],
                       rows=use['rows'])
        if blocks is not None:
            matches = [b for b in blocks if b['side'] == side and b['move'] == move]
            summary['public_hitcount'] = matches[0]['hitcount'] if len(matches) == 1 else None
            if len(matches) == 1:
                if executed and matches[0]['hitcount'] is not None and matches[0]['hitcount'] != executed:
                    problems.append(f"MULTIHIT_HITCOUNT_DIFFERS: {where} -hitcount {matches[0]['hitcount']}, executed {executed}")
                if stop is not None and matches[0]['miss']:
                    problems.append(f'MULTIHIT_LATER_STOP_PUBLIC_MISS: {where} hit {stop} printed -miss')
        out.append(summary)
    return out, problems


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
        self.fields |= {name for name in OPTIONAL_TAPE if name in transition.ChanceInputs._fields}
        self.fields |= ({'held_extra'} if {'quick_claw', 'held_extra'} <= set(transition.ChanceInputs._fields) else set())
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
        # Gen 3 batch W03b: the same random_power value the Showdown tape carries (never key-derived here).
        if 'random_power' in self.transition.ChanceInputs._fields:fields['random_power']=stack('random_power')
        # Gen 3 batch W13: the same explicit residual_ties row the Showdown tape carries (never key-derived here).
        if 'residual_ties' in self.transition.ChanceInputs._fields:fields['residual_ties']=stack('residual_ties')
        # Gen 3 batch W19 (wave 6): the same explicit item_pick pair the Showdown tape carries (never key-derived here).
        if 'item_pick' in self.transition.ChanceInputs._fields:fields['item_pick']=stack('item_pick')
        # Gen 3 batch W26: the same explicit conversion_type pair the Showdown tape carries. Every authored tape carries it
        # (DEFAULT_TAPE). A tape recorded before W26 does not: as for multihit below, a step whose tapes carry none leaves
        # the field to the engine's key-derived stream, chance_hooks.cjs refuses every simulator reader of it
        # (CONVERSION_TYPE_STREAM_ABSENT), and a step that mixes the two is refused by name.
        if 'conversion_type' in self.transition.ChanceInputs._fields:
            carried = ['conversion_type' in t for t in tapes]
            if any(carried) and not all(carried):
                raise ValueError('CONVERSION_TYPE_MIXED: every tape of one step carries conversion_type, or none does')
            if all(carried):fields['conversion_type']=stack('conversion_type')
        # Gen 3 batch W05 (ruling Q6): the optional multihit bank, exactly the [2][20] rows the Showdown tape carries, when
        # every tape of the step carries it. A step whose tapes carry none leaves ChanceInputs.multihit to the engine's
        # key-derived stream; chance_hooks.cjs then refuses every simulator reader of it (MULTIHIT_STREAM_ABSENT), so no
        # lane is compared on an uncoupled multi-hit draw. A step that mixes the two is refused by name.
        if 'multihit' in self.transition.ChanceInputs._fields:
            carried = ['multihit' in t for t in tapes]
            if any(carried) and not all(carried):
                raise ValueError('MULTIHIT_BANK_MIXED: every tape of one step carries the multihit bank, or none does')
            if all(carried):fields['multihit']=stack('multihit')
        # Gen 3 batch W27: the optional bounce_accuracy pair on the same terms (absent: the engine's key-derived stream,
        # and chance_hooks.cjs refuses every simulator reader of it, BOUNCE_ACCURACY_STREAM_ABSENT).
        if 'bounce_accuracy' in self.transition.ChanceInputs._fields:
            carried = ['bounce_accuracy' in t for t in tapes]
            if any(carried) and not all(carried):
                raise ValueError('BOUNCE_ACCURACY_BANK_MIXED: every tape of one step carries bounce_accuracy, or none does')
            if all(carried):fields['bounce_accuracy']=stack('bounce_accuracy')
        for bank in ('caller_pick', 'metronome'):   # Gen 3 batch W25: the same rule
            if bank not in self.transition.ChanceInputs._fields:continue
            carried = [bank in t for t in tapes]
            if any(carried) and not all(carried):
                raise ValueError(f'CALLER_BANK_MIXED: every tape of one step carries {bank}, or none does')
            if all(carried):fields[bank]=stack(bank)
        # Gen 3 batch W06: the same explicit lock_fatigue pair the Showdown tape carries (never key-derived here).
        if 'lock_fatigue' in self.transition.ChanceInputs._fields:fields['lock_fatigue']=stack('lock_fatigue')
        # Gen 3 batch W21: the two held-item streams, by the same rule (every tape of the step carries both, or none does).
        if {'quick_claw', 'held_extra'} <= set(self.transition.ChanceInputs._fields):
            carried = [name in t for t in tapes for name in ('quick_claw', 'held_extra')]
            if any(carried) and not all(carried):
                raise ValueError('HELD_EXTRA_STREAMS_MIXED: every tape of one step carries quick_claw and held_extra, or none does')
            if all(carried):fields.update(quick_claw=stack('quick_claw'), held_extra=stack('held_extra'))
        # Gen 3 batch W18: the same explicit crit_third block the Showdown tape carries (never key-derived here).
        if 'crit_third' in self.transition.ChanceInputs._fields:fields['crit_third']=stack('crit_third')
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


def run_scenario(scenario, engine, showdown, metadata, device=None):
    missing = sorted(set(scenario.get('require_fields', ())) - engine.fields)
    if missing:
        cases = enumerate_cases(scenario)
        records = [dict(case_id=c['case_id'], assignment=c['assignment'], status='MISSING_ENGINE_FIELDS',
                        initial_diffs=[], initial_audit=[], steps=[], first_mismatch_step=None, diff_fields=[],
                        missing_engine_fields=missing) for c in cases]
        return dict(schema=RESULT_SCHEMA, move=scenario['move'], format=scenario['format'], cases=len(records),
            status_counts={'MISSING_ENGINE_FIELDS': len(records)}, missing_engine_fields=missing,
            expectation=scenario.get('expect'), expectation_met=False,
            expectation_detail=f'engine lacks required fields {missing}', results=records)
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
    if carries_held_extra(scenario):start['quick_claw_deferred'] = True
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
            last_aux=None, live=True))
        if initial_random:records[-1].update(status='UNRESOLVED_INITIAL_CHANCE', live=False)
        elif diffs:records[-1].update(status='INITIAL_MISMATCH', live=False)
        if device is not None:
            records[-1]['device'] = dict(status=None, state_equal=initial_equal, steps_compared=0, steps=[], refusal=None, numeric=0)
            if records[-1]['live']:
                device.compare(scenario, records[-1], 'initial', host_trackers, host_b2, i, vocab, started['channels'][i],
                               state=host_state)
    for step, script in enumerate(scenario['script']):
        if not any(r['live'] for r in records):break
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
            body = kept_quick_claw(body, state, i)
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
            # Gen 3 batch W05 (ruling Q6): the per-hit attribution of a multi-hit use's simulator draws (rows chance_hooks.cjs
            # tags only on a tape carrying the multihit bank); a broken attribution stops the case, never compared.
            attribution, attribution_problems = multihit_attribution(sd['audit'])
            if attribution:entry['multihit'] = attribution
            if attribution_problems:
                entry['multihit_problems'] = attribution_problems;record.update(status='MULTIHIT_ATTRIBUTION', live=False);continue
            if sd['ignored']:entry['ignored_choices'] = sd['ignored']
            if sd['error']:
                entry['showdown_error'] = sd['error'];record.update(status='SHOWDOWN_ERROR', live=False);continue
            if invalid[i]:
                record.update(status='ENGINE_INVALID_ACTION', live=False);continue
            entry['diffs'] = compare_lane(lane_view(arrays, i), sd['snapshot'], vocab, mask=mask[i],
                destiny_bond=engine.destiny_bond, transform=transform)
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
    for record in records:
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
        status_counts=counts, expectation=scenario.get('expect'), expectation_met=met, expectation_detail=reason,
        engine_fields=sorted(engine.fields), neutral_engine_fields=sorted(set(REQUIRABLE) - engine.fields - {'effect', 'held_extra', *OPTIONAL_TAPE}),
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
