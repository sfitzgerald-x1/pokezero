#!/usr/bin/env python3
"""Check the hand-authored December witness expectations and write the registry coverage table (stdlib only).

Inputs are the authored expectation files `<scenario>[.<case_id>].a2_expect.json` (schema pokezero.a2.expect.v1) that
live under gpu_engine/a2_expect/<dir>/ for the scenarios of gpu_engine/<dir>/ (effect_probes, pin_gate_scenarios,
a2_witnesses); no expectation may sit in a scenario directory (effect_probe.py loads every JSON file in
gpu_engine/effect_probes as a scenario, and the runners refuse one found there). Each fact is one
expected public value at one request boundary:

    {step, seat_observer, side, physical, family, field, value, citation}

- step: the index of the request decided at the boundary (0 = initial boundary, k+1 = after request k; the terminal
  boundary is the scenario's request count);
- seat_observer: the seat (0 = p1, 1 = p2) whose view the value belongs to;
- side, physical: the side and the STABLE authored team index (0..5) the value describes; both null for battle-scoped
  fields, physical null for side-scoped fields;
- field: an `effect_probe_device.FIELDS` name (the replayed public registry) or a model column name (NUMERIC_* /
  CATEGORY_*); values are semantic (VALUE_CONVENTIONS below) and the evaluator maps them to columns;
- citation: one or more `path:line[-line]` references into the December simulator source (24c80eef), separated by
  "; ". With --source (a 24c80eef checkout) every reference is resolved and its lines must exist.

This module reads the FIELDS table by parsing its source (names and scopes only); it imports no fold, hook, encoder,
engine or simulator module.

Checks, in order (any failure exits 1):
1. schema, keys, types, scenario binding (the scenario file exists, the case id is one of its axis cases, steps lie in
   0..request count), field names, value conventions, citation syntax (and resolution with --source);
2. consistency: no two facts at the same coordinate disagree; a `species` fact names the authored team member at that
   physical index (the identity map is pinned by the authored teams, not by any reader);
3. controls (CONTROLS): for one representative case per family, a deliberately corrupted anchor extraction and two
   corrupted identity mappings (two physical slots swapped on one side; the two seats swapped) are applied to the
   authored facts standing in for the anchor stream; each must be DETECTED by `compare` as a value disagreement in the
   named field family, not merely as a missing key;
4. coverage: every replayed registry field (FIELDS) must have an independent expectation: an authored fact in some
   witness case, or a registered simulator anchor (ANCHOR_SOURCES). The table is written to --out
   (a2_registry_coverage.json) with each field's witness cases and steps, its sources, and the gaps by reason.

`corrupt(facts, control)` and `compare(expected, observed)` are importable so the evaluator can apply the same
corruptions to the real anchor rows.
"""
from __future__ import annotations

import argparse
import ast
import copy
import itertools
import json
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'pokezero.a2.expect.v1'
COVERAGE_SCHEMA = 'pokezero.a2.registry_coverage.v1'
SIMULATOR = '24c80eef'
SCENARIO_SCHEMA = 'pokezero.effect_probe.scenario.v1'
EXPECT_DIRS = ('gpu_engine/a2_expect/effect_probes', 'gpu_engine/a2_expect/pin_gate_scenarios',
               'gpu_engine/a2_expect/a2_witnesses')
# Expectations for the scenarios of a directory effect_probe.py scans as scenarios live under gpu_engine/a2_expect/<dir>.
EXPECT_HOME = 'gpu_engine/a2_expect'
FORBIDDEN_EXPECT_DIRS = ('gpu_engine/effect_probes', 'gpu_engine/pin_gate_scenarios', 'gpu_engine/a2_witnesses')
FIELDS_SOURCE = 'gpu_engine/effect_probe_device.py'
KEYS = ('schema', 'scenario', 'case_id', 'simulator', 'facts', 'authored_by')
FACT_KEYS = ('step', 'seat_observer', 'side', 'physical', 'family', 'field', 'value', 'citation')
FAMILIES = (
    # the four pre-start families
    'pp', 'item', 'sleep', 'seat',
    # the remaining directed families
    'encore', 'weather', 'forecast', 'spikes', 'order', 'pursuit', 'truant', 'attract', 'transform', 'herb',
    'field', 'tendency', 'belief',
)
# Authored fields outside the FIELDS registry: the effective belief set and the law-3 posterior-tail token of an
# opponent slot (both mon-scoped, read from the reader records' belief facts).
EXTRA_FIELDS = {'belief_effective': 'mon', 'law_posterior': 'mon', 'belief_candidates_python': 'mon'}
COLUMN_NAME = re.compile(r'^(NUMERIC|CATEGORY)_[A-Z0-9_]+$')
CITATION_REF = re.compile(r'^(?P<path>(sim|data)/[A-Za-z0-9_./-]+\.ts):(?P<start>[1-9][0-9]*)(-(?P<end>[1-9][0-9]*))?$')
BOOST_KEYS = ('atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion')
WEATHERS = ('', 'raindance', 'sunnyday', 'sandstorm', 'hail')
STATUSES = ('', 'slp', 'par', 'brn', 'frz', 'psn', 'tox')

# Semantic value conventions of the authored facts. A field not listed takes any JSON value (only its presence is
# checked). Every convention is a property of the simulator's public behaviour, not of any reader.
VALUE_CONVENTIONS = {
    'present': ('bool', 'the Pokemon has appeared publicly (switch, drag or lead line)'),
    'fainted': ('bool', 'a faint line has been sent for it'),
    'item_removed': ('bool', 'its item is publicly gone (consumed, knocked off or given away)'),
    'item_mutated': ('bool', 'its item publicly changed hands (Trick, Thief, Covet)'),
    'item_swapped': ('bool', 'the active Pokemon took part in an item swap'),
    'transformed': ('bool', 'a -transform line is in force for it'),
    'sub_present': ('bool', 'a Substitute is up'),
    'meanlook_trap': ('bool', 'the active Pokemon is trapped by Mean Look'),
    'choice_public': ('bool', 'a Choice item is publicly known'),
    'choice_locked': ('bool', 'the active Pokemon is publicly Choice-locked'),
    'rest_sleep': ('bool', 'the current sleep came from Rest'),
    'weather_permanent': ('bool', 'the weather came from an ability (no duration in Gen 3)'),
    'truant_known': ('bool', "the side's active Truant is publicly known (traced or seen loafing)"),
    'truant_loaf': ('bool', "the side's active Truant holder's loaf phase for the current turn: it flips at each "
                            "|turn| line, so at a mid-turn boundary it is the phase of the turn under way"),
    'traced_truant': ('bool', "the side's active Truant came from Trace"),
    'truant_skip_flip': ('bool', 'a native Truant arrived after |upkeep| and before the next |turn| (cleared at |turn|)'),
    'belief_hard': ('lanes', 'exact surviving catalog lanes (source variant order) under every reveal and registered '
                             'exclusion; the whole pool when reveals are inconsistent'),
    'visible_hard': ('lanes', 'the visible copy of belief_hard; equal to it at a request boundary (refresh cutpoint)'),
    'belief_effective': ('lanes', 'belief_hard intersected with the active pin, else belief_hard'),
    'belief_pin': ('pin', '{"active": bool, "lanes": lanes or null}: the standing damage-evidence set'),
    'visible_pin': ('pin', 'the visible copy of belief_pin; equal to it at a request boundary'),
    'belief_conflicts': ('int', 'disjoint incoming pins plus materialisation conflicts'),
    'belief_candidates_python': ('strlist', 'the Python ledger\'s surviving source-bound variant identities '
                                            '(probe-<species>-<lane>) for the same hard mask'),
    'law_posterior': ('law', '{"token", "support", "weights": {lane: w}, "prior": {64+lane: p}, "prior_valid_count", '
                             '"support_count", "reason", "conflict"}; unlisted lanes are 0'),
    'post_upkeep': ('bool', "the boundary lies between the turn's |upkeep| line and the next |turn| line"),
    'level': ('int', 'the level in the details line'),
    'hp_percent': ('int', 'ceil(100 * public HP fraction), 99 when below full (HP Percentage Mod)'),
    'turns_active': ('int', 'the active Pokemon\'s activeTurns: 0 at arrival, +1 at each |turn| line'),
    'sleep_turns': ('int', None), 'sleep_skipped_turns': ('int', None), 'sleep_cant_pending': ('int', None),
    'stall_counter': ('int', 'consecutive successful stalling moves (Protect, Detect, Endure)'),
    'toxic_stage': ('int', 'Toxic residual ticks since the poisoning'),
    'confusion_turns': ('int', 'public elapsed count: |turn| lines since the -start, 0 after the -end'),
    'encore_turns': ('int', 'public elapsed count: |turn| lines since -start Encore, 0 after -end Encore; never the '
                            'private remaining duration'),
    'wrap_trap_turns': ('int', 'public elapsed count: |turn| lines since the trap started, 0 after it ends'),
    'turn': ('int', 'N of the last |turn|N line'),
    'spikes': ('intpair', '[Spikes layers on side 0, Spikes layers on side 1]'),
    'weather_upkeeps': ('int', 'weather [upkeep] lines since the current weather started'),
    'switched_before_attack': ('int', 'stays of this Pokemon that ended in a voluntary switch before its first move'),
    'stayed_and_attacked': ('int', 'stays of this Pokemon in which it made a first move (called or locked included)'),
    'turns_active_total': ('int', '|turn| lines while it was its side\'s active occupant'),
    'matchup': ('matchup', '{"<own physical>:<facing physical>": [switched before attack, first move]}, nonzero '
                           'cells only, split by the opposing active at that moment'),
    'last_damage_taken': ('num', 'previous round: max-HP fractions lost on every -damage line of the side\'s active, '
                                 'in the opponent-owned fold\'s shared HP'),
    'last_damage_dealt': ('num', 'previous round: max-HP fractions the side\'s move windows took from the foe '
                                 '(untagged -damage), in the side\'s own fold'),
    'damage_exact_taken': ('num', 'as last_damage_taken, in the side\'s own fold (exact HP)'),
    'damage_exact_dealt': ('num', 'as last_damage_dealt, in the foe-owned fold (exact HP)'),
    'hazard_shown': ('num', 'cumulative max-HP fractions lost to Spikes by the side, foe-owned fold'),
    'hazard_exact': ('num', 'cumulative max-HP fractions lost to Spikes by the side, own fold (exact HP)'),
    'moved': ('bool', 'the side\'s current occupant has produced a |move| line since it arrived'),
    'switches': ('int', 'voluntary switches by the side (no lead, faint replacement, Baton Pass arrival or drag)'),
    'opportunities': ('int', 'distinct turns with a counted decision (voluntary switch, own non-called non-locked '
                             'move, or a cant that is not a no-choice reason)'),
    'opportunity_turn': ('int', 'turn of the last counted decision, -1 before any'),
    'blocked': ('int', 'the side\'s move windows answered by the target\'s Protect or Detect -activate'),
    'pursuit': ('int', 'the side\'s Pursuits that followed the target side\'s switch-intercept -activate'),
    'weather_reveals': ('bits6', '[rain set by this side, rain by ability, sun ..., sun ..., sand ..., sand ...]'), 'items_removed_credit': ('int', "the side's items removed by the other side's Knock Off"), 'wish_set_turn': ('int', None),
    'species': ('str', 'the encounter species id of the details line (a Transform copy keeps it)'),
    'status': ('status', None),
    'shown_item': ('str', 'the historically revealed item id, "" if never revealed'),
    'item_original': ('str', 'the item the Pokemon is publicly known to have started with'),
    'original_ability': ('str', 'the Pokemon\'s own ability id once public, "" while unrevealed'),
    'borrowed_ability': ('str', 'an ability copied by Trace, "" otherwise'),
    'shown_ability': ('str', 'the ability currently shown: borrowed, else original'),
    'transform_species': ('str', 'the species copied by Transform, "" otherwise'),
    'last_move': ('str', 'the id of the last move the active Pokemon publicly used'),
    'weather': ('weather', None),
    'types': ('strlist', 'current public types, Showdown names, in order'),
    'volatiles': ('strlist', 'sorted public volatile ids on the active Pokemon (Showdown condition ids)'),
    'boosts': ('boosts', 'all seven stages'),
    'active_slot': ('slot', 'the physical index of the side\'s active Pokemon'),
    'moves': ('moves', '[[move id, charged uses], ...] in reveal order'),
}

# Simulator anchors registered as independent expectations of a registry field (read from simulator internals and
# requests only). An authored fact is the second, separate derivation.
ANCHOR_SOURCES = {
    'moves': ('S-PP.raw', 'S-PP.effective'),
    'shown_item': ('S-ITEM.revealed',),
    'item_removed': ('S-ITEM.knocked',),
    'sleep_turns': ('S-SLEEP.raw', 'S-SLEEP.normalized'),
    'sleep_skipped_turns': ('S-SLEEP.raw',),
    'sleep_cant_pending': ('S-SLEEP.raw',),
    'rest_sleep': ('S-SLEEP.normalized',),
    'encore_turns': ('S-ENCORE.elapsed',),
    'types': ('S-FORECAST.types',),
    'species': ('S-FORECAST.forme',),
}

# Why a registry field still has no independent expectation (reported, never a pass: the check fails while any
# field is listed here and uncovered).
GAP_REASONS = {
    'sleep_clause_holder': 'sleep family (pre-start set): expected from its authored sleep-clause facts',
    'sleep_clause_victims': 'sleep family (pre-start set): expected from its authored sleep-clause facts',
}

# Controls: one representative case per family. `anchor` is a deliberately corrupted extraction, as a field and an
# operation on its value; `physical` swaps two physical slots on one side; `seat` swaps the two seats (side and
# observer). Each must be detected as a value disagreement in the family's facts.
CONTROLS = (
    dict(family='herb', case='gpu_engine/a2_expect/effect_probes/pin_n1_wh_drag_intimidate.a2_expect.json',
         anchor=dict(field='boosts', op='add', key='atk', by=-1, why='White Herb restore dropped (drag-in)'),
         physical=dict(side=1, a=0, b=1), seat=True),
    dict(family='encore', case='gpu_engine/a2_expect/effect_probes/pin_n2_encore_slower_moved.encore_roll=3.a2_expect.json',
         anchor=dict(field='encore_turns', op='add', by=1, why='off-by-one elapsed count'),
         physical=dict(side=1, a=0, b=1), seat=True),
    dict(family='weather', case='gpu_engine/a2_expect/effect_probes/pin_n1_weather_df_second_wins.a2_expect.json',
         anchor=dict(field='weather', op='map', table={'sunnyday': 'raindance'}, why='first entrant\'s weather kept'),
         physical=dict(side=0, a=0, b=1), seat=True),
    dict(family='forecast',
         case='gpu_engine/a2_expect/effect_probes/pin_n28_weatherchange_eqspeed_forecast_vs_other.initial_tie=0,move_tie=0.a2_expect.json',
         anchor=dict(field='CATEGORY_PRIMARY', op='map', table={'castformrainy': 'castform'},
                     why='forme read from the base species'),
         physical=dict(side=1, a=0, b=1), seat=True),
    dict(family='spikes', case='gpu_engine/a2_expect/effect_probes/pin_n14_df_faster_intimidate_vs_slower_spikes_ko.a2_expect.json',
         anchor=dict(field='spikes', op='add', key=1, by=-1, why='layer count off by one'),
         physical=dict(side=1, a=0, b=2), seat=True),
    dict(family='order', case='gpu_engine/a2_expect/effect_probes/pin_n1_speed_tie_ordinary_switch.run_switch_tie=0.a2_expect.json',
         anchor=dict(field='turns_active', op='add', by=1, why='arrival counted as an active turn'),
         physical=dict(side=0, a=0, b=2), seat=True),
    dict(family='pursuit',
         case='gpu_engine/a2_expect/effect_probes/pin_n12_pursuit_dbond_lastmon_no_spikes.pursuit_roll=0.a2_expect.json',
         anchor=dict(field='active_slot', op='map', table={5: 4}, why='chosen switch dropped after the Pursuit KO'),
         physical=dict(side=0, a=4, b=5), seat=True),
    dict(family='truant', case='gpu_engine/a2_expect/effect_probes/pin_n11_truant_repeat_voluntary.a2_expect.json',
         anchor=dict(field='truant_loaf', op='not', why='Truant phase inverted'),
         physical=dict(side=0, a=0, b=1), seat=True),
    dict(family='attract', case='gpu_engine/a2_expect/effect_probes/attract_source_baton.a2_expect.json',
         anchor=dict(field='volatiles', op='map', table={(): ('attract',)}, why='relation kept after the source left'),
         physical=dict(side=1, a=0, b=1), seat=True),
    dict(family='belief', case='gpu_engine/a2_expect/a2_witnesses/a2_belief_strike.a2_expect.json',
         anchor=dict(field='law_posterior', op='prior_shared', why='common-mode literal prior corruption (D and W)'),
         physical=dict(side=1, a=0, b=1), seat=True),
    dict(family='truant', case='gpu_engine/a2_expect/a2_witnesses/a2_truant_after_upkeep.a2_expect.json',
         anchor=dict(field='truant_loaf', op='not', why='the after-upkeep flip not suppressed'),
         physical=dict(side=0, a=0, b=1), seat=True),
    dict(family='transform', case='gpu_engine/a2_expect/effect_probes/transform_switch.a2_expect.json',
         anchor=dict(field='transformed', op='not', why='copy kept across the switch-out'),
         physical=dict(side=0, a=0, b=1), seat=True),
)


class CheckError(Exception):
    pass


# ---------------------------------------------------------------------------
# Registry and scenarios.

def registry_fields(root=ROOT):
    """((name, scope), ...) from the FIELDS literal in effect_probe_device.py (parsed, never imported)."""
    tree = ast.parse((root / FIELDS_SOURCE).read_text())
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'FIELDS' for t in node.targets):
            table = ast.literal_eval(node.value)
            return tuple((row[0], row[1]) for row in table)
    raise CheckError(f'{FIELDS_SOURCE}: no FIELDS table')


def scenario_cases(scenario):
    """Case ids of a scenario: the Cartesian product of its axes in axis order, 'base' when it has none."""
    axes = scenario.get('axes', [])
    out = []
    for values in itertools.product(*(axis['values'] for axis in axes)):
        out.append(','.join(f"{axis['name']}={v}" for axis, v in zip(axes, values)) or 'base')
    return out


def toid(name):
    return re.sub(r'[^a-z0-9]', '', name.lower())


def scenario_dir(path):
    """The directory holding the scenario of an expectation file: gpu_engine/<dir> for gpu_engine/a2_expect/<dir>/,
    else the file's own directory."""
    home = ROOT / EXPECT_HOME
    if path.parent.parent == home:
        return ROOT / 'gpu_engine' / path.parent.name
    return path.parent


def load_scenario_for(path, doc):
    sc_path = scenario_dir(path) / f"{doc['scenario']}.json"
    if not sc_path.exists():
        raise CheckError(f'{path.name}: scenario file {sc_path.name} not found in {sc_path.parent.name}')
    scenario = json.loads(sc_path.read_text())
    if scenario.get('schema') != SCENARIO_SCHEMA or scenario.get('move') != doc['scenario']:
        raise CheckError(f'{path.name}: {sc_path.name} is not the scenario {doc["scenario"]!r}')
    return scenario


# ---------------------------------------------------------------------------
# Validation.

def check_value(field, value):
    conv = VALUE_CONVENTIONS.get(field)
    if conv is None:
        return
    kind = conv[0]
    ok = {
        'bool': lambda v: isinstance(v, bool),
        'int': lambda v: isinstance(v, int) and not isinstance(v, bool),
        'str': lambda v: isinstance(v, str),
        'status': lambda v: v in STATUSES,
        'weather': lambda v: v in WEATHERS,
        'strlist': lambda v: isinstance(v, list) and all(isinstance(x, str) for x in v),
        'boosts': lambda v: isinstance(v, dict) and tuple(sorted(v)) == tuple(sorted(BOOST_KEYS))
        and all(isinstance(x, int) and -6 <= x <= 6 for x in v.values()),
        'num': lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0,
        'bits6': lambda v: isinstance(v, list) and len(v) == 6 and all(x in (0, 1) for x in v),
        'matchup': lambda v: isinstance(v, dict) and all(re.match(r'^[0-5]:[0-5]$', k) and isinstance(x, list)
                                                          and len(x) == 2 and all(isinstance(y, int) for y in x)
                                                          for k, x in v.items()),
        'lanes': lambda v: isinstance(v, list) and v == sorted(set(v)) and all(isinstance(x, int) and 0 <= x < 64
                                                                              for x in v),
        'pin': lambda v: isinstance(v, dict) and set(v) == {'active', 'lanes'} and isinstance(v['active'], bool)
        and (v['lanes'] is None if not v['active'] else (isinstance(v['lanes'], list) and len(v['lanes']) > 0)),
        'law': lambda v: isinstance(v, dict) and {'token', 'support', 'weights', 'prior', 'prior_valid_count',
                                                  'support_count', 'reason', 'conflict'} <= set(v)
        and 23 <= v['token'] <= 28 and (abs(sum(v['weights'].values()) - 1) < 1e-9 or (v['reason'] == 1 and not v['weights']))
        and sorted(int(k) for k in v['weights']) == v['support'] and v['support_count'] == len(v['support']),
        'intpair': lambda v: isinstance(v, list) and len(v) == 2 and all(isinstance(x, int) and 0 <= x <= 3 for x in v),
        'slot': lambda v: v is None or (isinstance(v, int) and not isinstance(v, bool) and 0 <= v < 6),
        'moves': lambda v: isinstance(v, list) and all(isinstance(m, list) and len(m) == 2 and isinstance(m[0], str)
                                                       and isinstance(m[1], int) for m in v),
    }[kind](value)
    if not ok:
        raise CheckError(f'value {value!r} breaks the {kind} convention of {field}')
    if field == 'hp_percent' and not 0 <= value <= 100:
        raise CheckError(f'hp_percent {value} outside 0..100')
    if field == 'volatiles' and value != sorted(value):
        raise CheckError('volatiles must be sorted')


def check_citation(citation, source=None, cache=None):
    if not isinstance(citation, str) or not citation.strip():
        raise CheckError('empty citation')
    refs = [r.strip() for r in citation.split(';')]
    for ref in refs:
        m = CITATION_REF.match(ref)
        if not m:
            raise CheckError(f'citation reference {ref!r} is not path:line[-line] under sim/ or data/')
        start = int(m['start'])
        end = int(m['end'] or start)
        if end < start:
            raise CheckError(f'citation {ref!r}: reversed range')
        if source is not None:
            path = source / m['path']
            if path not in cache:
                if not path.exists():
                    raise CheckError(f'citation {ref!r}: {m["path"]} not in the simulator source')
                cache[path] = len(path.read_text().splitlines())
            if end > cache[path]:
                raise CheckError(f'citation {ref!r}: {m["path"]} has {cache[path]} lines')
    return len(refs)


def validate_file(path, scopes, source=None, cache=None):
    """The parsed document, after every per-file check; raises CheckError with the file name."""
    try:
        doc = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise CheckError(f'{path.name}: not JSON ({exc})') from None
    try:
        if tuple(sorted(doc)) != tuple(sorted(KEYS)):
            raise CheckError(f'keys {sorted(doc)} != {sorted(KEYS)}')
        if doc['schema'] != SCHEMA:
            raise CheckError(f'schema {doc["schema"]!r}')
        if doc['simulator'] != SIMULATOR:
            raise CheckError(f'simulator {doc["simulator"]!r} (expected {SIMULATOR})')
        if not isinstance(doc['authored_by'], str) or not doc['authored_by'].strip():
            raise CheckError('authored_by must name how the values were authored')
        scenario = load_scenario_for(path, doc)
        cases = scenario_cases(scenario)
        if doc['case_id'] not in cases:
            raise CheckError(f'case {doc["case_id"]!r} is not a case of {doc["scenario"]} ({cases[:4]}...)')
        expected_name = f"{doc['scenario']}.a2_expect.json" if not scenario.get('axes') else \
            f"{doc['scenario']}.{doc['case_id']}.a2_expect.json"
        if path.name != expected_name:
            raise CheckError(f'file name should be {expected_name}')
        steps = len(scenario['script'])
        if not isinstance(doc['facts'], list) or not doc['facts']:
            raise CheckError('facts must be a non-empty list')
        seen = {}
        for i, fact in enumerate(doc['facts']):
            where = f'fact {i}'
            if tuple(sorted(fact)) != tuple(sorted(FACT_KEYS)):
                raise CheckError(f'{where}: keys {sorted(fact)}')
            step, obs, side, phys, fam, field = (fact[k] for k in FACT_KEYS[:6])
            if not isinstance(step, int) or isinstance(step, bool) or not 0 <= step <= steps:
                raise CheckError(f'{where}: step {step!r} outside 0..{steps}')
            if obs not in (0, 1):
                raise CheckError(f'{where}: seat_observer {obs!r}')
            if fam not in FAMILIES:
                raise CheckError(f'{where}: family {fam!r} not in {FAMILIES}')
            if field in scopes:
                scope = scopes[field]
            elif field in EXTRA_FIELDS:
                scope = EXTRA_FIELDS[field]
            elif COLUMN_NAME.match(field or ''):
                scope = 'mon'
            else:
                raise CheckError(f'{where}: field {field!r} is neither a FIELDS name nor a column name')
            if scope == 'field':
                if side is not None or phys is not None:
                    raise CheckError(f'{where}: battle-scoped {field} takes side and physical null')
            elif scope == 'side':
                if side not in (0, 1) or phys is not None:
                    raise CheckError(f'{where}: side-scoped {field} takes a side and physical null')
            else:
                if side not in (0, 1) or not isinstance(phys, int) or isinstance(phys, bool) or not 0 <= phys < 6:
                    raise CheckError(f'{where}: {field} needs a side and a physical index 0..5')
            check_value(field, fact['value'])
            check_citation(fact['citation'], source, cache)
            if field == 'species':
                authored = toid(scenario['teams'][side][phys]['species'])
                if fact['value'] != authored:
                    raise CheckError(f'{where}: species {fact["value"]!r} but the authored team has {authored!r} at '
                                     f'side {side} physical {phys}')
            key = (step, obs, side, phys, field)
            if key in seen and seen[key] != fact['value']:
                raise CheckError(f'{where}: conflicting values at {key}: {seen[key]!r} and {fact["value"]!r}')
            seen[key] = fact['value']
        # the visible copies refresh at the observation boundary: at every boundary with a raw belief fact the visible
        # copy must be authored and EQUAL to it (the timing check, extension 4 items 4 and 5)
        for (step, obs, side, phys, field), value in list(seen.items()):
            twin = {'belief_hard': 'visible_hard', 'belief_pin': 'visible_pin'}.get(field)
            if twin and seen.get((step, obs, side, phys, twin), object()) != value:
                raise CheckError(f'step {step} observer {obs} side {side} physical {phys}: {twin} must be authored and '
                                 f'equal {field} at every boundary')
    except CheckError as exc:
        raise CheckError(f'{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}: {exc}') from None
    return doc


# ---------------------------------------------------------------------------
# Comparison and controls.

def fact_key(fact):
    return (fact['step'], fact['seat_observer'], fact['side'], fact['physical'], fact['field'])


def _freeze(value):
    if isinstance(value, list):
        return tuple(_freeze(v) for v in value)
    if isinstance(value, dict):
        return tuple(sorted((k, _freeze(v)) for k, v in value.items()))
    return value


def compare(expected, observed):
    """Per expected fact: ('MATCH'|'DIFF'|'MISSING', fact, observed value). Observed facts are keyed like expected."""
    index = {fact_key(f): f['value'] for f in observed}
    out = []
    for fact in expected:
        key = fact_key(fact)
        if key not in index:
            out.append(('MISSING', fact, None))
        elif _freeze(index[key]) != _freeze(fact['value']):
            out.append(('DIFF', fact, index[key]))
        else:
            out.append(('MATCH', fact, index[key]))
    return out


def corrupt(facts, control):
    """A corrupted copy of an anchor-like fact stream (same keys as the authored facts).

    control: {'kind': 'anchor', 'field', 'op': 'add'|'not'|'map', ...} | {'kind': 'physical', 'side', 'a', 'b'} |
    {'kind': 'seat'}."""
    out = copy.deepcopy(list(facts))
    kind = control['kind']
    for f in out:
        if kind == 'anchor' and f['field'] == control['field']:
            v = f['value']
            if control['op'] == 'add':
                if isinstance(v, dict):
                    v = dict(v, **{control['key']: v[control['key']] + control['by']})
                elif isinstance(v, list):
                    v = [x + control['by'] if i == control['key'] else x for i, x in enumerate(v)]
                else:
                    v = v + control['by']
            elif control['op'] == 'prior_shared':
                # the common-mode literal-prior corruption: first positive weight x2, last x1/2, renormalised
                w = dict(v['weights'])
                lanes = sorted((l for l in w if w[l] > 0), key=int)
                w[lanes[0]] *= 2
                w[lanes[-1]] *= 0.5
                z = sum(w.values())
                v = dict(v, weights={l: x / z for l, x in w.items()})
            elif control['op'] == 'not':
                v = not v
            elif control['op'] == 'map':
                table = {_freeze(k): val for k, val in control['table'].items()}
                fv = _freeze(v)
                if fv in table:
                    v = list(table[fv]) if isinstance(table[fv], tuple) else table[fv]
            f['value'] = v
        elif kind == 'physical' and f['side'] == control['side'] and f['physical'] in (control['a'], control['b']):
            f['physical'] = control['b'] if f['physical'] == control['a'] else control['a']
        elif kind == 'physical' and f['side'] == control['side'] and f['field'] == 'active_slot' \
                and f['value'] in (control['a'], control['b']):
            f['value'] = control['b'] if f['value'] == control['a'] else control['a']
        elif kind == 'seat':
            f['seat_observer'] = 1 - f['seat_observer']
            if f['side'] is not None:
                f['side'] = 1 - f['side']
    return out


def run_controls(docs_by_path):
    """[(family, control kind, detected, detail)]; detected means at least one DIFF in the family's facts."""
    results = []
    for spec in CONTROLS:
        doc = docs_by_path.get(spec['case'])
        if doc is None:
            results.append((spec['family'], 'missing case', False, spec['case']))
            continue
        variants = [('anchor_extraction', dict(kind='anchor', **{k: v for k, v in spec['anchor'].items() if k != 'why'})),
                    ('identity_physical_swap', dict(kind='physical', **spec['physical'])),
                    ('identity_seat_swap', dict(kind='seat'))]
        for name, control in variants:
            observed = corrupt(doc['facts'], control)
            verdicts = compare(doc['facts'], observed)
            diffs = [v for v in verdicts if v[0] == 'DIFF']
            if control['kind'] == 'anchor':
                diffs = [v for v in diffs if v[1]['field'] == control['field']]
            detail = (f'{len(diffs)} value disagreement(s), first at step {diffs[0][1]["step"]} '
                      f'{diffs[0][1]["field"]}' if diffs else 'not detected')
            results.append((spec['family'], name, bool(diffs), detail))
    return results


# ---------------------------------------------------------------------------
# Coverage.

def coverage(docs, fields):
    table = {}
    for name, scope in fields:
        authored = []
        for rel, doc in docs:
            steps = sorted({f['step'] for f in doc['facts'] if f['field'] == name})
            if steps:
                families = sorted({f['family'] for f in doc['facts'] if f['field'] == name})
                authored.append(dict(case=f"{doc['scenario']}/{doc['case_id']}", file=rel, steps=steps,
                                     families=families))
        anchors = list(ANCHOR_SOURCES.get(name, ()))
        sources = (['authored fact'] if authored else []) + [f'anchor {a}' for a in anchors]
        table[name] = dict(scope=scope, authored=authored, anchors=anchors, sources=sources,
                           independent=bool(sources))
    for name, row in table.items():
        if not row['independent']:
            row['gap_reason'] = GAP_REASONS.get(name, 'no authored fact and no registered anchor')
    gaps = {
        'no_independent_expectation': sorted(n for n, r in table.items() if not r['independent']),
        'reasons': {n: r['gap_reason'] for n, r in sorted(table.items()) if not r['independent']},
        'anchor_only_no_authored_fact': sorted(n for n, r in table.items() if r['anchors'] and not r['authored']),
    }
    return table, gaps


def f32_ulp(x):
    x = abs(float(x))
    if x == 0:
        return 2.0 ** -149
    return 2.0 ** (math.floor(math.log2(x)) - 23)


def check_controls_files(root=ROOT):
    """Each <scenario>.<name>.a2_control.json is an isolated negative control: every fact's coordinate must have a
    clean expectation, and the control must differ from it (a wrong-weight control by at least 2^10 float32 ulps on
    some support lane; a disjoint-pin control only in belief_conflicts, by +1). Returns (rows, errors)."""
    rows, errors = [], []
    for d in EXPECT_DIRS:
        for path in sorted((root / d).glob('*.a2_control.json')):
            doc = json.loads(path.read_text())
            name = path.name[:-len('.a2_control.json')]
            scenario, kind = name.split('.', 1)[0], name.split('.')[-1]
            clean_path = path.with_name(f'{scenario}.a2_expect.json')
            if not clean_path.exists():
                errors.append(f'{path.name}: no clean expectation {clean_path.name}')
                continue
            clean = {fact_key(f): f['value'] for f in json.loads(clean_path.read_text())['facts']}
            diffs = []
            for f in doc['facts']:
                k = fact_key(f)
                if k not in clean:
                    errors.append(f'{path.name}: {k} has no clean expectation')
                    continue
                if _freeze(clean[k]) != _freeze(f['value']):
                    diffs.append(f['field'])
                if f['field'] == 'law_posterior':
                    cw, bw = clean[k]['weights'], f['value']['weights']
                    gap = max(abs(cw[l] - bw.get(l, 0.0)) / f32_ulp(cw[l]) for l in cw)
                    rows.append(dict(control=path.name, max_ulps=gap))
                    if kind == 'wrong_weight' and gap < 2 ** 10:
                        errors.append(f'{path.name}: differs by only {gap:.1f} float32 ulps')
            if kind == 'pin_disjoint' and diffs != ['belief_conflicts']:
                errors.append(f'{path.name}: must differ only in belief_conflicts, differs in {diffs}')
            if not diffs:
                errors.append(f'{path.name}: identical to the clean expectation')
            rows.append(dict(control=path.name, differing_fields=diffs))
    return rows, errors


def discover(root=ROOT):
    files = []
    for d in EXPECT_DIRS:
        files += sorted((root / d).glob('*.a2_expect.json'))
    return files


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', type=Path, default=Path('a2_registry_coverage.json'), help='coverage table to write')
    ap.add_argument('--source', type=Path, default=None, help='a 24c80eef simulator checkout to resolve citations')
    ap.add_argument('files', nargs='*', type=Path, help='expectation files (default: every one in the witness dirs)')
    args = ap.parse_args(argv)
    fields = registry_fields()
    scopes = dict(fields)
    files = [p.resolve() for p in args.files] or discover()
    cache = {}
    errors, docs = [], []
    for d in FORBIDDEN_EXPECT_DIRS:                   # effect_probe.py loads every JSON file there as a scenario
        for stray in sorted((ROOT / d).glob('*.a2_expect.json')) + sorted((ROOT / d).glob('*.a2_control.json')):
            errors.append(f'{d}/{stray.name}: expectation files must not sit in {d}; move it under {EXPECT_HOME}')
    for path in files:
        try:
            doc = validate_file(path, scopes, args.source, cache)
            rel = str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)
            docs.append((rel, doc))
        except CheckError as exc:
            errors.append(str(exc))
    docs_by_path = dict(docs)
    control_files, control_errors = check_controls_files()
    errors += control_errors
    controls = run_controls(docs_by_path)
    table, gaps = coverage(docs, fields)
    undetected = [c for c in controls if not c[2]]
    verdict = 'PASS' if not errors and not undetected and not gaps['no_independent_expectation'] else 'FAIL'
    families = {}
    for rel, doc in docs:
        for fam in sorted({f['family'] for f in doc['facts']}):
            families.setdefault(fam, set()).add(f"{doc['scenario']}/{doc['case_id']}")
    out = dict(
        schema=COVERAGE_SCHEMA, simulator=SIMULATOR, registry=f'{FIELDS_SOURCE} FIELDS', verdict=verdict,
        summary=dict(files=len(files), valid_files=len(docs), facts=sum(len(d['facts']) for _, d in docs),
                     registry_fields=len(fields),
                     independent=sum(1 for r in table.values() if r['independent']),
                     with_authored_fact=sum(1 for r in table.values() if r['authored']),
                     controls=len(controls), controls_detected=len(controls) - len(undetected),
                     citations_resolved=args.source is not None),
        gaps=gaps,
        controls=[dict(family=f, control=k, detected=d, detail=x) for f, k, d, x in controls],
        control_files=control_files,
        cases_by_family={k: sorted(v) for k, v in sorted(families.items())},
        fields=table, errors=errors)
    args.out.write_text(json.dumps(out, indent=1, sort_keys=False) + '\n')
    for e in errors:
        print('ERROR', e, file=sys.stderr)
    for f, k, d, x in undetected:
        print('CONTROL NOT DETECTED', f, k, x, file=sys.stderr)
    if gaps['no_independent_expectation']:
        print('NO INDEPENDENT EXPECTATION:', ', '.join(gaps['no_independent_expectation']), file=sys.stderr)
    print(f"{verdict}: {out['summary']}")
    return 0 if verdict == 'PASS' else 1


if __name__ == '__main__':
    sys.exit(main())
