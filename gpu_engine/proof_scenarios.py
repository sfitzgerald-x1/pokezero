"""Scenario converter of the Gen 3 proof lane (GAPS G1): an authored scenario file -> run inputs.

The authored file (``pokezero.proof_scenarios.authored.v1``, AUTHORING-GUIDE section 2) is keyed family id -> lane
name -> lane. For one family, :func:`expand` turns every runnable lane into BOTH

(a) the capture-side scenario dict that ``gpu_engine/move_proof.py`` plays (``_run_scenario``; ``{name, move, lanes,
    steps, policy, lane_cases: [{label, entries, teams, force, script}]}``), and
(b) the builder's lane declaration for ``gpu_engine/mechanic_proof.py`` (``check_run_input``: ``{lane, mechanic,
    branch, user_order, user_side, subject, lane_kind, teams_sha256, driver_sha256, force, execution_witness,
    chance_plan}``), with ``required_events`` (plan rows with an int threshold) and a ``case_plan`` of the lane's
    PREDECLARED targeted T1 cases only (review round 2, F.G8),

from ONE internal lane record, so the join keys (scenario, teams_sha256, driver_sha256, canonical_sha256(force), move,
lane_kind; mechanic_proof.join_identities) cannot drift: the declaration's digests are computed FROM the capture dict.

Driver identity (review round 2, B). ``driver_sha256`` and the seed / format constants live in the shared,
dependency-light ``gpu_engine/proof_driver.py``; this module re-exports them and never defines its own. The static
chance-plan rules are ``proof_driver.chance_plan_findings`` (a public API); the verifier's private parsers are no longer
reached by ``getattr``.

Hashing. ``proof_driver.canonical_sha256`` is byte-identical to ``mechanic_proof.canonical_sha256`` (json.dumps with
sorted keys, ``,``/``:`` separators, ensure_ascii=True); ``proof_capture`` hashes teams with the same bytes.

Scenarios (review round 2, E). A family may declare ``family_meta.<fid>.scenarios``: ONE typed, host-bound declaration
per scenario, ``{host_move, steps, lane_kind, status[, blocked][, pad]}``. Every lane's ``sc`` must resolve to exactly
one declaration; conflicting moves, lengths, kinds and status, unknown references, unreferenced declarations and a
co-existing ``host_move`` / ``host_moves`` are schema errors. The holder mechanic (``meta.mechanic``) stays distinct from
the host move. A family that declares no scenarios keeps the old rules: a move family's member is its move, a holder
family needs the typed ``meta.host_move`` or every lane is refused ``NO_HOST_MOVE``. There is no first-token heuristic,
no host taken from the first scripted move, the file name or a default.

Never emitted as runnable: ``impossible`` entries, ``blocked`` lanes, ``proposed`` lanes, and any lane refused by a
static rule (the chance-plan rules; the family's lane branches and recorded-unreachable cells; scripted switches, GAPS
G2; scripted moves outside the lead's set; scenario, padding and case rules; annotation-only evidence). They are
returned in the report with their reason, by lane name.

Pool and filler filters (move_proof FILLER_EXCLUDED) are never applied (GAPS G22).

Annotations and lane parameters (gen3-PV9, amended by review round 2, C). A key is either an ANNOTATION (free text,
derivations, bookkeeping: accepted, carried for review, never read for any capture field and never part of any digest)
or a PARAMETER (it changes what a lane's battle is: it must reach the capture scenario and the teams / force / driver
digests, or the lane is refused).

* Annotations: the top-level ``note``, the lane ``note`` (copied into the run input part's ``lane_notes`` only), every
  family-meta key in META_ANNOTATION_KEYS, and a ``note`` in a ``mixed_order`` entry. Annotations earn NO credit. The
  evidence-bearing annotations (EVIDENCE_ANNOTATION_KEYS: numerical_controls, member_checks, boundaries, happiness,
  order_design, representative_witnesses) are scanned for exact lane names: a lane they name whose role has no typed
  source (its branch cell ``<member>.<br>...``, its member numerical lane ``<member>.NUM...``, or a typed
  ``controls`` / ``mixed_order`` group) is refused ``ANNOTATION_ONLY_EVIDENCE``; a typed lane they name is emitted and
  listed in ``annotation_not_credited`` (the annotation's claim about it earns nothing).
* Lane notes and digests: the SEMANTIC input digest (:func:`semantic_input_sha256`) excludes the notes; the RAW-FILE
  digests of the written files (:func:`write_outputs`, ``report.json`` ``raw_file_sha256``) include them. A note change
  moves the raw digest and never the semantic one.
* Parameters: ``g1`` / ``g2`` (the lead's gender M / F / N) become the lead set's ``gender``. ``hap1`` / ``hap2``
  (happiness 0..255) are validated, but happiness cannot reach the simulator today: such a lane is refused
  ``LANE_PARAMETER_UNSUPPORTED`` (never faked).
* Family-meta keys in META_KEYS_UNSUPPORTED refuse by name (``META_KEY_UNSUPPORTED``) instead of being dropped.
* Parameterised lead aliases: besides ``J:<ids>`` and ``Z:<ids>``, a lead_library key ``NAME:<moves>`` whose value is a
  str that starts with ``['Species', 'Ability', 'Item', [<moves>(, 'move')*]]`` defines ``NAME:<ids>``.

Initial tie (review round 2, F.G6). A chance-plan row at the normalised step 0 is allowed only as the initial tie
(``[0, initial_tie, initial_tie, initial_tie, 0|1, 2, null, null]``), and a ``mixed_order`` group at step 0 is emitted
only when every lane holds that row and the group's draws cover both tie outcomes. No other turn roll may use step 0.

Targeted cases (review round 2, F.G8). No default case is generated. ``family_meta.<fid>.parity_cases`` declares each
targeted T1 case ``{lane_kind, keys, facts, oracle_groups}``; a lane names its case addresses in ``cases``
(``[{case, observer, step}]``). Each becomes a case-plan entry with its actual keys and groups and ``whole_view``
False; the run also carries the reference ParityCase definitions (``parity_cases``) for registration. A lane without
cases has no case-plan entry (listed in ``no_case_plan``); no tensor is demanded at a WAIT or TERMINAL step.

Standard library only at import time (plus mechanic_proof_verify, which is stdlib only, and proof_driver); no JAX.

    python -m gpu_engine.proof_scenarios FILE --check [--family F]
    python -m gpu_engine.proof_scenarios FILE --family F --out DIR
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import sys

from . import mechanic_proof_verify as mpv
from . import proof_driver as pd

# ---- Constants -----------------------------------------------------------------------------------------------------

AUTHORED_SCHEMA = 'pokezero.proof_scenarios.authored.v1'
EXPANSION_SCHEMA = 'pokezero.proof_scenarios.expansion.v1'
CAPTURE_FILE_SCHEMA = 'pokezero.proof_scenarios.capture_scenario.v1'
RUN_INPUT_PART_SCHEMA = 'pokezero.proof_scenarios.run_input_part.v1'
REPORT_SCHEMA = 'pokezero.proof_scenarios.report.v1'
SEMANTIC_INPUT_SCHEMA = 'pokezero.proof_scenarios.semantic_input.v1'

# Shared with move_proof / proof_capture / the verifier through gpu_engine/proof_driver.py (review round 2, B).
MOVE_PROOF_SEED = pd.MOVE_PROOF_SEED
MOVE_PROOF_FORMAT = pd.MOVE_PROOF_FORMAT
DRIVER_SCHEMA = pd.DRIVER_SCHEMA
driver_sha256 = pd.driver_sha256

# The B07 reducer case of each lane kind (mechanic_proof.B07_CASES). Never emitted by this converter any more (F.G8):
# kept so a declared targeted case id can be refused when it names a B07 whole-view case.
B07_CASE_BY_KIND = {'recorded': 'v5.recorded_stream', 'scripted': 'v5.scripted_lane',
                    'random_order': 'v5.random_order_lane'}
B07_CASE_IDS = frozenset(B07_CASE_BY_KIND.values())
AUTHORED_LANE_KINDS = ('scripted', 'random_order')   # an authored lane has a script, so it is never 'recorded'
# The covered oracle cell groups (gpu_engine/proof_oracle.py GROUPS, T1_GROUPS); the tests check the source text.
T1_ORACLE_GROUPS = ('token_roles', 'attention', 'legal_actions', 'field_core', 'own_core', 'opponent_core',
                    'substitute')

PLAN_KEYS = pd.PLAN_KEYS

# Authored lanes are fully scripted: the seeded policy only answers a request the script cannot (a recharge turn, a
# forced replacement). move_proof.policy_choice reads prefer / p_move / p_switch per side.
AUTHORED_POLICY = {'prefer': [None, None], 'p_move': [0.0, 0.0], 'p_switch': [0.0, 0.0]}

# Lead aliases (AUTHORING-GUIDE section 2, rule 1): J:<a,b> -> Jolteon, Z:<a,b> -> Snorlax, plus splash, deduplicated.
ALIASES = {'J': ('Jolteon', 'Volt Absorb', ''), 'Z': ('Snorlax', 'Immunity', '')}
ALIAS_DOC_KEYS = {'J:<moves>': ('Jolteon', 'Volt Absorb'), 'Z:<moves>': ('Snorlax', 'Immunity')}
LEAD_LIBRARY_NOTE_KEYS = frozenset({'speeds_note'})

MACRO_NAMES = ('HIT<s>@<k>:<A>', 'MISS<s>@<k>:<A>', 'NOCRIT<s>@<k>', 'DMG<s>@<k>', 'STRIKE<s>@<k>:<A>', 'SWIFT<s>@<k>',
               'SECON<s>@<k>:<C>', 'SECOFF<s>@<k>:<C>', 'TIE@<k>:<v>')
_MACRO_RX = (
    ('HIT', re.compile(r'HIT([01])@([0-9]+):([0-9]+)')),
    ('MISS', re.compile(r'MISS([01])@([0-9]+):([0-9]+)')),
    ('NOCRIT', re.compile(r'NOCRIT([01])@([0-9]+)')),
    ('DMG', re.compile(r'DMG([01])@([0-9]+)')),
    ('STRIKE', re.compile(r'STRIKE([01])@([0-9]+):([0-9]+)')),
    ('SWIFT', re.compile(r'SWIFT([01])@([0-9]+)')),
    ('SECON', re.compile(r'SECON([01])@([0-9]+):([0-9]+)')),
    ('SECOFF', re.compile(r'SECOFF([01])@([0-9]+):([0-9]+)')),
    ('TIE', re.compile(r'TIE@([0-9]+):([0-9]+)')),
)

TOP_KEYS = frozenset({'schema', 'note', 'simulator_commit', 'format', 'defaults', 'macros', 'team_library',
                      'lead_library', 'shapes', 'family_meta', 'families'})
TOP_REQUIRED = ('schema', 'defaults', 'macros', 'team_library', 'lead_library', 'shapes', 'family_meta', 'families')
SECTIONS = ('defaults', 'macros', 'team_library', 'lead_library', 'shapes', 'family_meta', 'families')
DEFAULT_KEYS = frozenset({'level', 'user_side', 'lane_kind', 'bench', 'subject', 'pad'})
SHAPE_KEYS = frozenset({'witness', 'sim'})
LANE_KEYS = frozenset({'sc', 'kind', 'br', 'ord', 'subj', 'p1', 'p2', 'lv1', 'lv2', 'iv1', 'iv2', 'b1', 'b2', 's', 'f',
                       'plan', 'sh', 'sim', 'req', 'risk', 'blocked', 'proposed', 'note', 'g1', 'g2', 'hap1', 'hap2',
                       'cases'})
LANE_REQUIRED = ('sc', 'br', 'ord', 'p1', 'p2', 's', 'f', 'plan', 'sh')
# Lane keys that never reach a capture field or a digest (review text). 'note' goes to the run input part only.
LANE_ANNOTATION_KEYS = frozenset({'note', 'sim', 'req', 'risk'})
# The lead's gender (g1 / g2): effect_probe.cjs fill copies set.gender; prepare maps N/M/F to the engine gender row.
GENDERS = ('M', 'F', 'N')
# Lane parameters the capture side cannot carry today. Validated, never faked: the lane is refused by name.
UNSUPPORTED_LANE_PARAMETERS = {
    'hap1': 'happiness of the p1 lead: effect_probe.cjs fill builds the set from species, level, moves, item, ability, '
            'evs, ivs, nature and gender only, so set.happiness never reaches Showdown (it keeps its default); the '
            'capture side needs fill to copy happiness (and the engine row to carry it) first',
    'hap2': 'happiness of the p2 lead: as hap1',
}
IMPOSSIBLE_KEYS = frozenset({'impossible', 'reason'})
META_KEYS = frozenset({
    'shape', 'spec', 'subject', 'full_set', 'cited', 'lane_branches', 'pairs_per_member', 'cells', 'impossible',
    'cross_family', 'accuracy', 'accuracy_source', 'controls', 'mixed_order', 'deferred', 'witness_map', 'lane_count',
    'impossible_entries', 'lane_count_method', 'branch_meaning', 'order_note', 'member_checks_source',
    'secondary_chance', 'confusion_rows', 'scenario_rule', 'duration_source', 'spec_gap', 'blocked', 'proposed_extra',
    'mechanic', 'host_move', 'holder', 'obligations', 'witness_rule', 'order_gap', 'runnable_today', 'scenarios',
    'parity_cases', 'member_lane_rule', 'not_authored', 'hp_arithmetic'})
# Family-meta ANNOTATIONS used by the group files (gen3-PV9): free text, derivations, obligation-to-lane maps and
# bookkeeping. The converter reads only mechanic, host_move, scenarios, parity_cases, lane_branches, impossible,
# controls and mixed_order for battles; it scans EVIDENCE_ANNOTATION_KEYS for lane names only to refuse credit.
META_ANNOTATION_KEYS = frozenset({
    'order_design', 'proposed_not_counted', 'how_struggle_is_reached', 'boundaries', 'recoil', 'boundary_map',
    'member_check_map', 'proposed', 'draws_note', 'member_check_impossible', 'data_read', 'crit_rule', 'hp_notes',
    'member_checks', 'gender_rule', 'hp_note', 'runnable_today_after_G1', 'sim', 'slow_user_note', 'damage_arithmetic',
    'blocked_count', 'gen3_definition', 'users', 'cross_family_status', 'gen3_handler', 'ro_note', 'type_route',
    'I_route', 'pinch_arithmetic', 'happiness', 'band_design', 'bp_arithmetic', 'dropped', 'teams', 'arithmetic',
    'gen3_semantics', 'branch_reading', 'order_route', 'order_rule_read', 'downstream_blocker', 'threshold_arithmetic',
    'gen3_note', 'hp_method', 'speeds', 'H', 'unresolved_note', 'numerical_controls', 'trigger_read', 'gender_note',
    'representative_witnesses', 'crit_arithmetic'})
# Annotations that read like evidence (review round 2, C). They earn no credit; a lane whose only source is one of them
# is refused ANNOTATION_ONLY_EVIDENCE.
EVIDENCE_ANNOTATION_KEYS = ('boundaries', 'happiness', 'member_checks', 'numerical_controls', 'order_design',
                            'representative_witnesses')
# Family-meta keys that carry battle-defining data the converter does not read. Accepting them as annotations would
# silently override the authors, so they refuse by name.
META_KEYS_UNSUPPORTED = {
    'host_moves': 'member -> free-text host description: its first token is not a host identity (review round 2, E); '
                  'declare each scenario\'s host_move in family_meta.<fid>.scenarios',
}
CONTROL_KEYS = frozenset({'observer', 'lanes', 'step', 'note'})
MIXED_KEYS = frozenset({'step', 'lanes', 'blocked', 'note'})
# The typed scenario declaration (review round 2, E).
SCENARIO_DECL_REQUIRED = ('host_move', 'steps', 'lane_kind', 'status')
SCENARIO_DECL_KEYS = frozenset(SCENARIO_DECL_REQUIRED) | {'blocked', 'pad'}
SCENARIO_STATUSES = ('runnable', 'proposed', 'blocked')
# The targeted T1 case declaration and a lane's case address (review round 2, F.G8).
PARITY_CASE_KEYS = frozenset({'lane_kind', 'keys', 'facts', 'oracle_groups'})
LANE_CASE_KEYS = frozenset({'case', 'observer', 'step'})
# Step options are scripted replacements (GAPS G2): accepted by the schema, never emitted (NEEDS_SCRIPTED_SWITCH).
SCRIPT_OPTION_KEYS = frozenset({'p1_replacements', 'p2_replacements'})
SENTINEL_KEYS = frozenset({'_end_meta', '_end_families'})
STATS = frozenset({'hp', 'atk', 'def', 'spa', 'spd', 'spe'})

# Run-input fields this converter does not produce (mechanic_proof.check_run_input needs them).
RUN_INPUT_NOT_PRODUCED = ('feature_masks', 'readers', 'declaration', 'v5_base', 'table_selection',
                          'item_mapping_sha256', 'contract_version', 'live_python', 'obligations')
# Run-input part keys outside the semantic input digest (review round 2, C): review text, and the digest itself.
NONSEMANTIC_PART_KEYS = frozenset({'lane_notes', 'semantic_input_sha256'})

_FAMILY_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_\-]*')
_LANE_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9_\-]*(\.[A-Za-z0-9_\-]+)*')
_SCENARIO_NAME = re.compile(r'[a-z0-9][a-z0-9_\-]*(\.[a-z0-9_\-]+)*')
_CASE_ID = re.compile(r'[a-z0-9][a-z0-9_\-]*(\.[a-z0-9_\-]+)*')
_MOVE_ID = re.compile(r'[a-z0-9]+')
_SWITCH = re.compile(r'switch:[A-Za-z0-9 .\'\-]+')
_ALIAS = re.compile(r'([A-Z][A-Z0-9_]*):([a-z0-9]+(?:,[a-z0-9]+)*)')
_ALIAS_DEF_KEY = re.compile(r'([A-Z][A-Z0-9_]*):<moves>')
_ALIAS_TEMPLATE = re.compile(r"\['([^'\[\]]+)', '([^'\[\]]+)', '([^'\[\]]*)', \[<moves>((?:, '[a-z0-9]+')*)\]\]")
_QUOTED_MOVE = re.compile(r"'([a-z0-9]+)'")
_GAP = re.compile(r'\bG([0-9]+)\b')


class ScenarioSchemaError(ValueError):
    """The authored file is malformed. ``errors`` lists every finding as ``CODE: where: detail``."""

    def __init__(self, errors):
        self.errors = list(errors)
        super().__init__('; '.join(self.errors))


class _LaneRefused(Exception):
    def __init__(self, refusals):
        self.refusals = list(refusals)
        super().__init__(repr(self.refusals))


# ---- Loading and the schema -----------------------------------------------------------------------------------------

def _no_duplicates(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise ScenarioSchemaError([f'JSON_DUPLICATE_KEY: {key!r} appears twice in one object'])
        out[key] = value
    return out


def _no_constant(name):
    raise ScenarioSchemaError([f'JSON_NON_FINITE: {name} is not JSON'])


def loads(text: str) -> dict:
    """Strict JSON (no duplicate key, no NaN / Infinity), then :func:`validate`."""
    doc = json.loads(text, object_pairs_hook=_no_duplicates, parse_constant=_no_constant)
    validate(doc)
    return doc


def load(path) -> dict:
    return loads(Path(path).read_text(encoding='utf-8'))


def _is_int(value) -> bool:
    return type(value) is int


def _str_list(value) -> bool:
    return type(value) is list and all(type(x) is str for x in value)


def _pad_malformed(pad) -> bool:
    return (not _str_list(pad) or len(pad) != 2
            or any(not p.startswith('move:') or _MOVE_ID.fullmatch(p[5:]) is None for p in pad))


def _set_errors(value, where, *, bench=False) -> list:
    """A set row: [species, ability, item, moves] (a bench row may add a level)."""
    lengths = (4, 5) if bench else (4,)
    if type(value) is not list or len(value) not in lengths:
        return [f'SET_MALFORMED: {where}: must be [species, ability, item, moves]' + (' [, level]' if bench else '')]
    errs = []
    if any(type(x) is not str for x in value[:3]) or not value[0] or not value[1]:
        errs.append(f'SET_MALFORMED: {where}: species, ability and item are str (species and ability non-empty)')
    if not _str_list(value[3]) or not value[3] or any(_MOVE_ID.fullmatch(m) is None for m in value[3]):
        errs.append(f'SET_MALFORMED: {where}: moves must be a non-empty list of move ids')
    if len(value) == 5 and (not _is_int(value[4]) or not 1 <= value[4] <= 100):
        errs.append(f'SET_MALFORMED: {where}: level must be an int 1..100')
    return errs


def is_alias_definition_key(key) -> bool:
    """A lead_library key that names a parameterised alias: ``NAME:<moves>`` (J:<moves> and Z:<moves> included)."""
    return type(key) is str and _ALIAS_DEF_KEY.fullmatch(key) is not None


def alias_definition(doc, name):
    """(species, ability, item, extra moves) of the alias NAME, or None. J and Z are built in (their lead_library text
    is documentation, checked by ALIAS_DRIFT); any other NAME is defined by the lead_library key ``NAME:<moves>``, whose
    str value starts with ``['Species', 'Ability', 'Item', [<moves>(, 'move')*]]``."""
    if name in ALIASES:
        species, ability, item = ALIASES[name]
        return species, ability, item, ('splash',)
    lib = doc.get('lead_library') if type(doc) is dict and type(doc.get('lead_library')) is dict else {}
    text = lib.get(f'{name}:<moves>')
    m = _ALIAS_TEMPLATE.match(text) if type(text) is str else None
    if m is None:
        return None
    return m.group(1), m.group(2), m.group(3), tuple(_QUOTED_MOVE.findall(m.group(4)))


def _lead_spec_errors(doc, spec, where) -> list:
    if type(spec) is str:
        m = _ALIAS.fullmatch(spec)
        if m:
            if alias_definition(doc, m.group(1)) is not None:
                return []
            return [f'LEAD_UNKNOWN: {where}: {spec!r}: alias {m.group(1)}:<moves> is neither built in (J, Z) nor '
                    'defined by a lead_library template']
        lib = doc.get('lead_library') if type(doc.get('lead_library')) is dict else {}
        if spec in lib and type(lib[spec]) is list:
            return []
        return [f'LEAD_UNKNOWN: {where}: {spec!r} is neither a lead-library set nor an alias NAME:<ids>']
    return _set_errors(spec, where)


def _plan_item_errors(item, where) -> list:
    if type(item) is str:
        try:
            expand_macro(item)
        except ScenarioSchemaError as exc:
            return [f'{e.split(":", 1)[0]}: {where}: {e.split(":", 1)[1].strip()}' for e in exc.errors]
        return []
    if type(item) is list and len(item) == len(PLAN_KEYS):
        return []
    return [f'PLAN_ROW_MALFORMED: {where}: a plan item is a macro or [{", ".join(PLAN_KEYS)}]']


def _script_errors(script, where) -> list:
    if type(script) is not list or not script:
        return [f'SCRIPT_MALFORMED: {where}: a non-empty list of [p1, p2] steps']
    errs = []
    for k, step in enumerate(script):
        at = f'{where}[{k}]'
        if type(step) is not list or len(step) not in (2, 3):
            errs.append(f'SCRIPT_MALFORMED: {at}: [p1, p2] or [p1, p2, options]')
            continue
        for text in step[:2]:
            if type(text) is not str or (_MOVE_ID.fullmatch(text) is None and _SWITCH.fullmatch(text) is None):
                errs.append(f'SCRIPT_COMMAND_MALFORMED: {at}: {text!r} is neither a move id nor switch:<Species>')
        if len(step) == 3:
            if type(step[2]) is not dict:
                errs.append(f'SCRIPT_OPTION_MALFORMED: {at}: step options must be an object')
            else:
                for key in sorted(set(step[2]) - SCRIPT_OPTION_KEYS):
                    errs.append(f'SCRIPT_OPTION_UNKNOWN: {at}: {key!r}')
    return errs


def _lane_cases_errors(cases, where) -> list:
    """A lane's targeted case addresses: [{case, observer, step}], one per (observer, step)."""
    if type(cases) is not list:
        return [f'LANE_CASES_MALFORMED: {where}: a list of {{case, observer, step}}']
    errs, seen = [], set()
    for i, c in enumerate(cases):
        at = f'{where}[{i}]'
        if (type(c) is not dict or set(c) != LANE_CASE_KEYS or type(c['case']) is not str
                or c['observer'] not in mpv.OBSERVERS or not _is_int(c['step']) or c['step'] < 0):
            errs.append(f'LANE_CASES_MALFORMED: {at}: exactly {{case: str, observer: {mpv.OBSERVERS}, step: int >= 0}}')
            continue
        if (c['observer'], c['step']) in seen:
            errs.append(f'CASE_ADDRESS_REPEATS: {at}: {c["observer"]} step {c["step"]} has one case address')
        seen.add((c['observer'], c['step']))
    return errs


def _sections(doc) -> dict:
    """Each object-valued top-level section, or None when it is absent or not an object (reported elsewhere)."""
    return {k: (doc[k] if type(doc.get(k)) is dict else None) for k in SECTIONS}


def _lane_errors(doc, family, name, lane, sections=None) -> list:
    """Every independent finding on one lane in one pass: an unknown or missing key does not stop the other checks;
    a check that needs a missing key (or a missing section) is skipped, because its absence is already reported."""
    sections = sections if sections is not None else _sections(doc)
    where = f'families.{family}.{name}'
    errs = []
    if type(name) is not str or _LANE_NAME.fullmatch(name) is None:
        errs.append(f'LANE_NAME_MALFORMED: {where}')
    if type(lane) is not dict:
        return errs + [f'LANE_MALFORMED: {where}: must be an object']
    if 'impossible' in lane:
        errs += [f'LANE_KEY_UNKNOWN: {where}: {k!r} (an impossible entry holds only impossible and reason)'
                 for k in sorted(set(lane) - IMPOSSIBLE_KEYS)]
        for k in ('impossible', 'reason'):
            if type(lane.get(k)) is not str or not lane.get(k):
                errs.append(f'IMPOSSIBLE_MALFORMED: {where}: {k} must be a non-empty str')
        return errs
    errs += [f'LANE_KEY_UNKNOWN: {where}: {k!r}' for k in sorted(set(lane) - LANE_KEYS)]
    errs += [f'LANE_KEY_MISSING: {where}: {k!r}' for k in LANE_REQUIRED if k not in lane]
    if 'sc' in lane and (type(lane['sc']) is not str or _SCENARIO_NAME.fullmatch(lane['sc']) is None):
        errs.append(f'SCENARIO_NAME_MALFORMED: {where}: {lane["sc"]!r}')
    kind = lane.get('kind', 'scripted')
    if kind == 'recorded':
        errs.append(f'LANE_KIND_RECORDED: {where}: an authored lane has a script; only a recorded stream is recorded')
    elif kind not in AUTHORED_LANE_KINDS:
        errs.append(f'LANE_KIND_UNKNOWN: {where}: {kind!r}')
    if 'br' in lane and lane['br'] not in mpv.LANE_BRANCHES:
        errs.append(f'BRANCH_UNKNOWN: {where}: {lane["br"]!r} is not one of {mpv.LANE_BRANCHES}')
    if 'ord' in lane and lane['ord'] not in mpv.USER_ORDERS:
        errs.append(f'ORDER_UNKNOWN: {where}: {lane["ord"]!r}')
    if 'subj' in lane and lane['subj'] is not None:
        s = lane['subj']
        if (type(s) is not dict or set(s) != {'kind', 'key', 'role'} or s['kind'] not in mpv.HOLDER_KINDS
                or type(s['key']) is not str or not s['key'] or s['role'] not in mpv.SUBJECT_ROLES):
            errs.append(f'SUBJECT_MALFORMED: {where}: {{kind: {mpv.HOLDER_KINDS}, key, role: {mpv.SUBJECT_ROLES}}}')
    team_library = sections['team_library']
    for side in ('1', '2'):
        if f'p{side}' in lane:
            errs += _lead_spec_errors(doc, lane[f'p{side}'], f'{where}.p{side}')
        lv = lane.get(f'lv{side}')
        if lv is not None and (not _is_int(lv) or not 1 <= lv <= 100):
            errs.append(f'LEVEL_MALFORMED: {where}.lv{side}: an int 1..100')
        iv = lane.get(f'iv{side}')
        if iv is not None and (type(iv) is not dict or not iv or not set(iv) <= STATS
                               or any(not _is_int(v) or not 0 <= v <= 31 for v in iv.values())):
            errs.append(f'IV_MALFORMED: {where}.iv{side}: {{stat: 0..31}} over {sorted(STATS)}')
        b = lane.get(f'b{side}')
        if b is not None and team_library is not None and (type(b) is not str or b not in team_library):
            errs.append(f'BENCH_UNKNOWN: {where}.b{side}: {b!r}')
        if f'g{side}' in lane and (type(lane[f'g{side}']) is not str or lane[f'g{side}'] not in GENDERS):
            errs.append(f'GENDER_MALFORMED: {where}.g{side}: one of {GENDERS} (the p{side} lead set gender)')
        hap = lane.get(f'hap{side}')
        if f'hap{side}' in lane and (not _is_int(hap) or not 0 <= hap <= 255):
            errs.append(f'HAPPINESS_MALFORMED: {where}.hap{side}: an int 0..255')
    if 's' in lane:
        errs += _script_errors(lane['s'], f'{where}.s')
    if 'f' in lane:
        f = lane['f']
        if type(f) is not dict or any(type(k) is not str or not _is_int(v) for k, v in f.items()):
            errs.append(f'FORCE_MALFORMED: {where}.f: {{coordinate: int}}')
    if 'plan' in lane:
        if type(lane['plan']) is not list:
            errs.append(f'PLAN_MALFORMED: {where}.plan: a list')
        else:
            for i, item in enumerate(lane['plan']):
                errs += _plan_item_errors(item, f'{where}.plan[{i}]')
    if 'sh' in lane and sections['shapes'] is not None and (type(lane['sh']) is not str
                                                             or lane['sh'] not in sections['shapes']):
        errs.append(f'SHAPE_UNKNOWN: {where}.sh: {lane["sh"]!r}')
    if 'note' in lane and type(lane['note']) is not str:
        errs.append(f'LANE_NOTE_MALFORMED: {where}.note: a str (review text, never part of any identity)')
    if 'sim' in lane and not _str_list(lane['sim']):
        errs.append(f'SIM_MALFORMED: {where}.sim: a list of str')
    if 'req' in lane and type(lane['req']) is not str and not _str_list(lane['req']):
        errs.append(f'REQ_MALFORMED: {where}.req: a str or a list of str')
    if 'risk' in lane and type(lane['risk']) is not str:
        errs.append(f'RISK_MALFORMED: {where}.risk: a str')
    if 'blocked' in lane and (type(lane['blocked']) is not str or not lane['blocked']):
        errs.append(f'BLOCKED_MALFORMED: {where}.blocked: a non-empty str naming the gap')
    if 'proposed' in lane and lane['proposed'] is not True:
        errs.append(f'PROPOSED_NOT_TRUE: {where}.proposed: only true is meaningful')
    if 'blocked' in lane and 'proposed' in lane:
        errs.append(f'LANE_STATUS_AMBIGUOUS: {where}: blocked and proposed together')
    if 'cases' in lane:
        errs += _lane_cases_errors(lane['cases'], f'{where}.cases')
    return errs


def _scenarios_errors(fid, meta) -> list:
    """The typed scenario declarations of one family (review round 2, E)."""
    where = f'family_meta.{fid}.scenarios'
    decls = meta['scenarios']
    if type(decls) is not dict or not decls:
        return [f'SCENARIOS_MALFORMED: {where}: a non-empty object scenario name -> declaration']
    errs = [f'META_HOST_MOVE_DISCARDED: family_meta.{fid}.{k}: a family that declares scenarios binds each host move '
            f'in its scenario declaration; {k} would be discarded' for k in ('host_move', 'host_moves') if k in meta]
    for name, d in decls.items():
        at = f'{where}.{name}'
        if _SCENARIO_NAME.fullmatch(name) is None:
            errs.append(f'SCENARIO_NAME_MALFORMED: {at}')
        if type(d) is not dict:
            errs.append(f'SCENARIO_DECL_MALFORMED: {at}: an object {{{", ".join(SCENARIO_DECL_REQUIRED)}}}')
            continue
        errs += [f'SCENARIO_DECL_KEY_UNKNOWN: {at}: {k!r}' for k in sorted(set(d) - SCENARIO_DECL_KEYS)]
        errs += [f'SCENARIO_DECL_KEY_MISSING: {at}: {k!r}' for k in SCENARIO_DECL_REQUIRED if k not in d]
        if 'host_move' in d and (type(d['host_move']) is not str or _MOVE_ID.fullmatch(d['host_move']) is None):
            errs.append(f'SCENARIO_HOST_MOVE_MALFORMED: {at}.host_move: a move id')
        if 'steps' in d and (not _is_int(d['steps']) or d['steps'] < 1):
            errs.append(f'SCENARIO_STEPS_MALFORMED: {at}.steps: an int >= 1')
        if 'lane_kind' in d and (type(d['lane_kind']) is not str or d['lane_kind'] not in AUTHORED_LANE_KINDS):
            errs.append(f'SCENARIO_KIND_MALFORMED: {at}.lane_kind: one of {AUTHORED_LANE_KINDS}')
        if 'status' in d and (type(d['status']) is not str or d['status'] not in SCENARIO_STATUSES):
            errs.append(f'SCENARIO_STATUS_MALFORMED: {at}.status: one of {SCENARIO_STATUSES}')
        if (d.get('status') == 'blocked') != ('blocked' in d):
            errs.append(f'SCENARIO_STATUS_MALFORMED: {at}: a blocked reason is given exactly when status is blocked')
        if 'blocked' in d and (type(d['blocked']) is not str or not d['blocked']):
            errs.append(f'SCENARIO_STATUS_MALFORMED: {at}.blocked: a non-empty str naming the gap')
        if 'pad' in d and _pad_malformed(d['pad']):
            errs.append(f'SCENARIO_PAD_MALFORMED: {at}.pad: [move:<id>, move:<id>]')
    return errs


def _lane_status(lane) -> str:
    return 'blocked' if 'blocked' in lane else 'proposed' if lane.get('proposed') is True else 'runnable'


def _scenario_lane_errors(fid, meta, lanes) -> list:
    """Each lane's ``sc`` resolves to exactly one declaration with the same move, kind, status and room for its
    script; every declaration is referenced."""
    decls = meta['scenarios']
    if type(decls) is not dict:
        return []
    errs, used, holder = [], set(), meta.get('mechanic') is not None
    for name, lane in lanes.items():
        if type(lane) is not dict or 'impossible' in lane or type(lane.get('sc')) is not str:
            continue
        at = f'families.{fid}.{name}'
        d = decls.get(lane['sc'])
        if type(d) is not dict:
            errs.append(f'SCENARIO_UNKNOWN: {at}: sc {lane["sc"]!r} is not declared in family_meta.{fid}.scenarios')
            continue
        used.add(lane['sc'])
        kind = lane.get('kind', 'scripted')
        if 'lane_kind' in d and d['lane_kind'] != kind:
            errs.append(f'SCENARIO_KIND_CONFLICT: {at}: the lane is {kind!r}, scenario {lane["sc"]!r} is '
                        f'{d["lane_kind"]!r}')
        member = name.split('.')[0] if type(name) is str else None
        if not holder and 'host_move' in d and d['host_move'] != member:
            errs.append(f'SCENARIO_MOVE_CONFLICT: {at}: a move family\'s scenario move is the lane member {member!r}; '
                        f'scenario {lane["sc"]!r} declares {d["host_move"]!r}')
        if type(lane.get('s')) is list and _is_int(d.get('steps')) and len(lane['s']) > d['steps']:
            errs.append(f'SCENARIO_STEPS_CONFLICT: {at}: {len(lane["s"])} authored steps, scenario {lane["sc"]!r} '
                        f'declares {d["steps"]}')
        if d.get('status') in ('proposed', 'blocked') and _lane_status(lane) != d['status']:
            errs.append(f'SCENARIO_STATUS_CONFLICT: {at}: scenario {lane["sc"]!r} is {d["status"]}, the lane is '
                        f'{_lane_status(lane)}')
    errs += [f'SCENARIO_UNREFERENCED: family_meta.{fid}.scenarios.{sc}: no lane names it (discarded metadata)'
             for sc in decls if sc not in used]
    return errs


def _parity_cases_errors(fid, meta) -> list:
    """The family's targeted T1 case declarations (review round 2, F.G8)."""
    where = f'family_meta.{fid}.parity_cases'
    decls = meta['parity_cases']
    if type(decls) is not dict or not decls:
        return [f'PARITY_CASES_MALFORMED: {where}: a non-empty object case id -> {{{", ".join(sorted(PARITY_CASE_KEYS))}}}']
    errs = []
    for cid, d in decls.items():
        at = f'{where}.{cid}'
        if _CASE_ID.fullmatch(cid) is None:
            errs.append(f'CASE_ID_MALFORMED: {at}')
        if cid in B07_CASE_IDS:
            errs.append(f'TARGETED_CASE_IS_B07: {at}: a targeted case is never a B07 whole-view case')
        if type(d) is not dict or set(d) != PARITY_CASE_KEYS:
            errs.append(f'PARITY_CASE_MALFORMED: {at}: exactly {sorted(PARITY_CASE_KEYS)}')
            continue
        if type(d['lane_kind']) is not str or d['lane_kind'] not in AUTHORED_LANE_KINDS:
            errs.append(f'PARITY_CASE_MALFORMED: {at}.lane_kind: one of {AUTHORED_LANE_KINDS}')
        keys = d['keys']
        if (type(keys) is not list or not keys
                or any(type(k) is not dict or set(k) != {'kind', 'key'} or k['kind'] not in mpv.KINDS
                       or type(k['key']) is not str or not k['key'] for k in keys)
                or len({(k['kind'], k['key']) for k in keys}) != len(keys)):
            errs.append(f'PARITY_CASE_KEYS_MALFORMED: {at}.keys: a non-empty list of distinct {{kind: {mpv.KINDS}, key}}')
        groups = d['oracle_groups']
        if (not _str_list(groups) or not groups or len(set(groups)) != len(groups)
                or not set(groups) <= set(T1_ORACLE_GROUPS)):
            errs.append(f'PARITY_CASE_GROUPS_MALFORMED: {at}.oracle_groups: distinct names from {T1_ORACLE_GROUPS}')
            groups = []
        facts = d['facts']
        if not _str_list(facts) or not facts or len(set(facts)) != len(facts):
            errs.append(f'PARITY_CASE_FACTS_MALFORMED: {at}.facts: a non-empty list of distinct fact names')
        else:
            stray = [f for f in facts if not f.startswith('oracle.') or f[len('oracle.'):] not in groups]
            if stray:
                errs.append(f'CASE_FACT_NOT_IN_GROUPS: {at}.facts: {stray} are not oracle.<group> of its oracle_groups')
    return errs


def _case_lane_errors(fid, meta, lanes) -> list:
    """Every case a lane names is declared in the family's parity_cases."""
    decls = meta.get('parity_cases')
    errs = []
    for name, lane in lanes.items():
        if type(lane) is not dict or type(lane.get('cases')) is not list:
            continue
        for i, c in enumerate(lane['cases']):
            if type(c) is dict and type(c.get('case')) is str and (type(decls) is not dict or c['case'] not in decls):
                errs.append(f'CASE_UNKNOWN: families.{fid}.{name}.cases[{i}]: {c["case"]!r} is not declared in '
                            f'family_meta.{fid}.parity_cases')
    return errs


def _meta_errors(fid, meta) -> list:
    where = f'family_meta.{fid}'
    if type(meta) is not dict:
        return [f'META_MALFORMED: {where}: must be an object']
    errs = [f'META_KEY_UNKNOWN: {where}: {k!r}'
            for k in sorted(set(meta) - META_KEYS - META_ANNOTATION_KEYS - set(META_KEYS_UNSUPPORTED))]
    errs += [f'META_KEY_UNSUPPORTED: {where}: {k!r}: {META_KEYS_UNSUPPORTED[k]}'
             for k in sorted(set(meta) & set(META_KEYS_UNSUPPORTED))]
    m = meta.get('mechanic')
    if m is not None and (type(m) is not dict or set(m) != {'kind', 'key'} or m['kind'] not in mpv.KINDS
                          or type(m['key']) is not str or not m['key']):
        errs.append(f'META_MECHANIC_MALFORMED: {where}.mechanic: {{kind: {mpv.KINDS}, key}}')
    if 'host_move' in meta and (type(meta['host_move']) is not str or _MOVE_ID.fullmatch(meta['host_move']) is None):
        errs.append(f'META_HOST_MOVE_MALFORMED: {where}.host_move: a move id')
    if 'scenarios' in meta:
        errs += _scenarios_errors(fid, meta)
    if 'parity_cases' in meta:
        errs += _parity_cases_errors(fid, meta)
    if 'lane_branches' in meta and not _str_list(meta['lane_branches']):
        errs.append(f'META_MALFORMED: {where}.lane_branches: a list of str')
    if 'impossible' in meta and (type(meta['impossible']) is not list
                                 or any(type(x) is not dict for x in meta['impossible'])):
        errs.append(f'META_MALFORMED: {where}.impossible: a list of objects')
    for i, c in enumerate(meta.get('controls', []) if type(meta.get('controls', [])) is list else [None]):
        at = f'{where}.controls[{i}]'
        if type(c) is not dict:
            errs.append(f'META_CONTROL_MALFORMED: {at}')
            continue
        errs += [f'META_CONTROL_KEY_UNKNOWN: {at}: {k!r}' for k in sorted(set(c) - CONTROL_KEYS)]
        if (c.get('observer') not in mpv.OBSERVERS or not _str_list(c.get('lanes')) or len(c['lanes']) != 2
                or not _is_int(c.get('step'))):
            errs.append(f'META_CONTROL_MALFORMED: {at}: {{observer p1|p2, lanes [a, b], step}}')
    for i, g in enumerate(meta.get('mixed_order', []) if type(meta.get('mixed_order', [])) is list else [None]):
        at = f'{where}.mixed_order[{i}]'
        if type(g) is not dict:
            errs.append(f'META_MIXED_ORDER_MALFORMED: {at}')
            continue
        errs += [f'META_MIXED_ORDER_KEY_UNKNOWN: {at}: {k!r}' for k in sorted(set(g) - MIXED_KEYS)]
        if not _str_list(g.get('lanes')) or not g['lanes'] or not _is_int(g.get('step')):
            errs.append(f'META_MIXED_ORDER_MALFORMED: {at}: {{step, lanes}}')
    return errs


def schema_errors(doc) -> list:
    """Every schema finding of an authored document (empty when valid), in ONE pass (gen3-PV9): an unknown or missing
    top-level key, a malformed section or a missing default does not hide the findings of the other sections. A check
    that needs an absent or malformed section is skipped, because that absence is already reported. A document with
    any finding is still refused as a whole (validate raises)."""
    if type(doc) is not dict:
        return ['DOC_MALFORMED: the authored file must be a JSON object']
    errs = [f'TOP_KEY_UNKNOWN: {k!r}' for k in sorted(set(doc) - TOP_KEYS)]
    errs += [f'TOP_KEY_MISSING: {k!r}' for k in TOP_REQUIRED if k not in doc]
    if 'schema' in doc and doc['schema'] != AUTHORED_SCHEMA:
        errs.append(f'SCHEMA_MISMATCH: schema must be {AUTHORED_SCHEMA!r}, got {doc["schema"]!r}')
    if 'format' in doc and doc['format'] != MOVE_PROOF_FORMAT:
        errs.append(f'FORMAT_MISMATCH: move_proof plays {MOVE_PROOF_FORMAT!r}, the file names {doc["format"]!r}')
    # The top-level note is review text: a str or an object, never inspected further and never part of any identity.
    if 'note' in doc and type(doc['note']) not in (str, dict):
        errs.append('NOTE_MALFORMED: note: a str or an object (review text, never part of any identity)')
    errs += [f'SECTION_MALFORMED: {k} must be an object' for k in SECTIONS if k in doc and type(doc[k]) is not dict]
    sec = _sections(doc)
    d = sec['defaults']
    if d is not None:
        errs += [f'DEFAULT_KEY_UNKNOWN: {k!r}' for k in sorted(set(d) - DEFAULT_KEYS)]
        errs += [f'DEFAULT_KEY_MISSING: {k!r}' for k in sorted(DEFAULT_KEYS - set(d))]
        if 'level' in d and (not _is_int(d['level']) or not 1 <= d['level'] <= 100):
            errs.append('DEFAULT_MALFORMED: level must be an int 1..100')
        if 'user_side' in d and (d['user_side'] not in (0, 1) or not _is_int(d['user_side'])):
            errs.append('DEFAULT_MALFORMED: user_side must be 0 or 1')
        if 'lane_kind' in d and d['lane_kind'] != 'scripted':
            errs.append('DEFAULT_MALFORMED: lane_kind must be scripted (random_order lanes say so)')
        if 'bench' in d and (not _str_list(d['bench']) or len(d['bench']) != 2
                             or (sec['team_library'] is not None
                                 and any(b not in sec['team_library'] for b in d['bench']))):
            errs.append('DEFAULT_MALFORMED: bench must name two team_library keys (p1, p2)')
        if 'subject' in d and d['subject'] is not None:
            errs.append('DEFAULT_MALFORMED: subject must be null')
        if 'pad' in d and _pad_malformed(d['pad']):
            errs.append('DEFAULT_MALFORMED: pad must be [move:<id>, move:<id>]')
    if sec['macros'] is not None:
        errs += [f'MACRO_UNKNOWN: macros.{k!r}' for k in sorted(set(sec['macros']) - set(MACRO_NAMES))]
        errs += [f'MACRO_MISSING: macros.{k!r}' for k in MACRO_NAMES if k not in sec['macros']]
    for key, rows in (sec['team_library'] or {}).items():
        if type(rows) is not list or len(rows) != 5:
            errs.append(f'BENCH_MALFORMED: team_library.{key}: five bench sets (teams are six, GAPS G21)')
            continue
        for i, row in enumerate(rows):
            errs += _set_errors(row, f'team_library.{key}[{i}]', bench=True)
    for key, value in (sec['lead_library'] or {}).items():
        if key in ALIAS_DOC_KEYS:
            if type(value) is not str or not all(w in value for w in ALIAS_DOC_KEYS[key]):
                errs.append(f'ALIAS_DRIFT: lead_library.{key}: the converter expands it as {ALIASES[key[0]]}')
        elif key in LEAD_LIBRARY_NOTE_KEYS:
            if type(value) is not str:
                errs.append(f'LEAD_MALFORMED: lead_library.{key}: a note is a str')
        elif is_alias_definition_key(key):
            if type(value) is not str or _ALIAS_TEMPLATE.match(value) is None:
                errs.append(f"ALIAS_MALFORMED: lead_library.{key}: a parameterised alias is a str starting "
                            f"['Species', 'Ability', 'Item', [<moves>(, 'move')*]]")
        elif ':' in key:
            errs.append(f'LEAD_MALFORMED: lead_library.{key}: alias syntax is reserved (define NAME:<moves>)')
        else:
            errs += _set_errors(value, f'lead_library.{key}')
    for key, shape in (sec['shapes'] or {}).items():
        if type(shape) is not dict:
            errs.append(f'SHAPE_MALFORMED: shapes.{key}')
        else:
            errs += [f'SHAPE_KEY_UNKNOWN: shapes.{key}: {k!r}' for k in sorted(set(shape) - SHAPE_KEYS)]
    for fid, meta in (sec['family_meta'] or {}).items():
        if fid in SENTINEL_KEYS:
            if meta is not None:
                errs.append(f'SENTINEL_MALFORMED: family_meta.{fid} must be null')
            continue
        if _FAMILY_ID.fullmatch(fid) is None:
            errs.append(f'FAMILY_ID_MALFORMED: family_meta.{fid!r}')
        errs += _meta_errors(fid, meta)
    for fid, lanes in (sec['families'] or {}).items():
        if fid in SENTINEL_KEYS:
            if lanes is not None:
                errs.append(f'SENTINEL_MALFORMED: families.{fid} must be null')
            continue
        if _FAMILY_ID.fullmatch(fid) is None:
            errs.append(f'FAMILY_ID_MALFORMED: families.{fid!r}')
            continue
        meta = (sec['family_meta'] or {}).get(fid)
        if sec['family_meta'] is not None and type(meta) is not dict:
            errs.append(f'META_MISSING: families.{fid} has no family_meta entry')
        if type(lanes) is not dict:
            errs.append(f'FAMILY_MALFORMED: families.{fid} must be an object of lanes')
            continue
        for name, lane in lanes.items():
            errs += _lane_errors(doc, fid, name, lane, sec)
        if type(meta) is dict:
            if 'scenarios' in meta:
                errs += _scenario_lane_errors(fid, meta, lanes)
            errs += _case_lane_errors(fid, meta, lanes)
    return errs


def validate(doc) -> None:
    """Raise :class:`ScenarioSchemaError` naming every finding; return None when the document is valid."""
    errs = schema_errors(doc)
    if errs:
        raise ScenarioSchemaError(errs)


# ---- Macros and plan rows -------------------------------------------------------------------------------------------

def expand_macro(text: str) -> list:
    """One macro -> its plan rows (lists in PLAN_KEYS order). Unknown text raises MACRO_UNKNOWN."""
    for name, rx in _MACRO_RX:
        m = rx.fullmatch(text) if type(text) is str else None
        if m:
            break
    else:
        raise ScenarioSchemaError([f'MACRO_UNKNOWN: {text!r} is not one of {MACRO_NAMES}'])
    g = [int(x) for x in m.groups()]
    if name == 'TIE':
        k, v = g
        return [[k, 'move_tie', 'move_tie', 'draws.0.0', v, 2, None, None]]
    s, k = g[0], g[1]
    a = g[2] if len(g) > 2 else None

    def hit(draw, outcome):
        return [k, 'accuracy', 'accuracy', f'draws.{s}.6', draw, 100, a, outcome]

    nocrit = [k, 'critical', 'critical', f'draws.{s}.4', 15, 16, 1, 'failure']
    dmg = [k, 'damage', 'damage', f'draws.{s}.5', 0, 16, None, None]
    if name == 'HIT':
        return [hit(0, 'success')]
    if name == 'MISS':
        return [hit(99, 'failure')]
    if name == 'NOCRIT':
        return [nocrit]
    if name == 'DMG':
        return [dmg]
    if name == 'STRIKE':
        return [hit(0, 'success'), nocrit, dmg]
    if name == 'SWIFT':
        return [nocrit, dmg]
    if name == 'SECON':
        return [[k, 'secondary', 'secondary', f'secondary.{s}', 0, 100, a, 'success']]
    return [[k, 'secondary', 'secondary', f'secondary.{s}', 99, 100, a, 'failure']]       # SECOFF


def expand_plan(items: list) -> list:
    """Authored plan items (macros or rows) -> plan-row dicts in authored order."""
    rows = []
    for item in items:
        for row in (expand_macro(item) if type(item) is str else [item]):
            rows.append(dict(zip(PLAN_KEYS, row)))
    return rows


def static_plan_refusals(force: dict, plan: list) -> list:
    """The static chance-plan rules: ``proof_driver.chance_plan_findings`` (the public API shared with the verifier;
    the initial tie alone may use step 0, GAPS G6). [(code, detail)], empty when the lane passes."""
    return pd.chance_plan_findings(force, plan)


# ---- Teams and scripts ----------------------------------------------------------------------------------------------

def lead_set(doc: dict, spec) -> tuple:
    """A lead spec (library key, J:/Z: alias, or explicit set) -> (species, ability, item, moves)."""
    if type(spec) is str:
        m = _ALIAS.fullmatch(spec)
        if m:
            species, ability, item, extras = alias_definition(doc, m.group(1))
            return species, ability, item, m.group(2).split(',') + list(extras)
        spec = doc['lead_library'][spec]
    species, ability, item, moves = spec
    return species, ability, item, list(moves)


def team_member(species, ability, item, moves, level, ivs=None, gender=None) -> dict:
    """An authored set as effect_probe.cjs fill reads it (READ :55-67). The level is always explicit: fill's default is
    the species' random-battle level, not 100. EVs are fill's. Gender only when authored (g1 / g2)."""
    moves = list(dict.fromkeys(moves))                          # G26: J:splash would repeat splash
    if not 1 <= len(moves) <= 4:
        raise _LaneRefused([('TEAM_MOVES', f'{species}: {len(moves)} distinct moves (1..4)')])
    out = {'species': species, 'moves': moves, 'ability': ability, 'item': item, 'level': level}
    if ivs:
        out['ivs'] = dict(ivs)
    if gender is not None:
        out['gender'] = gender
    return out


def build_teams(doc: dict, lane: dict) -> list:
    """[side-0 team, side-1 team], each the lead plus its five bench sets (six: move_proof assumes six, GAPS G21)."""
    d = doc['defaults']
    teams = []
    for side in (0, 1):
        n = str(side + 1)
        species, ability, item, moves = lead_set(doc, lane[f'p{n}'])
        team = [team_member(species, ability, item, moves, lane.get(f'lv{n}', d['level']), lane.get(f'iv{n}'),
                            lane.get(f'g{n}'))]
        for row in doc['team_library'][lane.get(f'b{n}', d['bench'][side])]:
            team.append(team_member(row[0], row[1], row[2], row[3], row[4] if len(row) == 5 else d['level']))
        if len(team) != 6:
            raise _LaneRefused([('TEAM_SIZE', f'side {side}: {len(team)} sets, six required')])
        teams.append(team)
    return teams


def _script_commands(script: list) -> list:
    """Authored steps -> [[p1 command, p2 command]] (move:<id>). A switch or a step option is GAPS G2."""
    if any(len(step) == 3 or any(t.startswith('switch:') for t in step[:2]) for step in script):
        raise _LaneRefused([('NEEDS_SCRIPTED_SWITCH', 'move_proof.policy_choice honours only scripted moves '
                                                      '(GAPS G2); mark the lane blocked')])
    return [['move:' + step[0], 'move:' + step[1]] for step in script]


def _moves_outside_lead(commands: list, teams: list, first_step: int = 0) -> list:
    out = []
    for k, step in enumerate(commands[first_step:], start=first_step):
        for side in (0, 1):
            mid = step[side][len('move:'):]
            if mid not in teams[side][0]['moves']:
                out.append(('SCRIPT_MOVE_NOT_IN_LEAD_SET', f'step {k + 1} side {side}: {mid} is not in '
                                                           f'{teams[side][0]["species"]}\'s set; move_proof._resolve '
                                                           'would fall back to the seeded policy'))
    return out


# ---- Annotations that earn no credit (review round 2, C) ----------------------------------------------------------------

def _strings(value):
    if type(value) is str:
        yield value
    elif type(value) is dict:
        for k, v in value.items():
            if type(k) is str:
                yield k
            yield from _strings(v)
    elif type(value) is list:
        for v in value:
            yield from _strings(v)


def annotation_mentions(meta: dict, lane_names) -> dict:
    """lane name -> the EVIDENCE_ANNOTATION_KEYS of ``meta`` whose text names it exactly (token-delimited; a longer
    lane name that extends it does not count)."""
    texts = {key: list(_strings(meta[key])) for key in EVIDENCE_ANNOTATION_KEYS if key in meta}
    out = {}
    for name in lane_names:
        rx = re.compile(r'(?<![A-Za-z0-9_.\-])' + re.escape(name) + r'(?![A-Za-z0-9_\-]|\.[A-Za-z0-9_\-])')
        keys = [key for key, ts in texts.items() if any(rx.search(t) for t in ts)]
        if keys:
            out[name] = keys
    return out


def _typed_source(meta: dict, name: str, lane: dict) -> bool:
    """The lane's role has a typed source of its own: its branch cell (``<member>.<br>[...]`` with ``<br>`` its typed
    ``br``: the cell is the typed branch and order), its member numerical lane (``<member>.NUM[...]``: typed by the
    declaration's mechanic, which is the member), or a typed control / mixed-order group that names it. A control,
    boundary or witness lane (``.ctl``, ``.bnd``, ``.wit``, ...) named only by an annotation has none."""
    parts = name.split('.')
    if len(parts) >= 2 and parts[1] in (lane.get('br'), 'NUM'):
        return True
    groups = [c for c in meta.get('controls', []) if type(c) is dict] + \
             [g for g in meta.get('mixed_order', []) if type(g) is dict and 'blocked' not in g]
    return any(name in (g.get('lanes') or []) for g in groups)


# ---- One lane --------------------------------------------------------------------------------------------------------

def _mechanic_and_host(meta: dict, member: str, lane: dict) -> tuple:
    """(mechanic, host move, scenario declaration or None). A family with ``scenarios`` takes the host move from the
    lane's declaration (schema-checked). Otherwise a move family's member is its move, and a holder family needs the
    typed ``meta.host_move``; none is ``NO_HOST_MOVE``. The holder mechanic is never the host move."""
    m = meta.get('mechanic')
    mechanic = {'kind': 'move', 'key': member} if m is None else \
        {'kind': m['kind'], 'key': member if m['key'] == '<member>' else m['key']}
    if 'scenarios' in meta:
        decl = meta['scenarios'][lane['sc']]
        return mechanic, decl['host_move'], decl
    if m is None:
        return mechanic, member, None
    if 'host_move' in meta:
        return mechanic, meta['host_move'], None
    raise _LaneRefused([('NO_HOST_MOVE', f'holder family member {member!r} has no declared host move: declare '
                                         'family_meta.<fid>.scenarios (one host-bound scenario per sc, review round '
                                         '2 E); nothing is inferred')])


def _convert_lane(doc: dict, meta: dict, name: str, lane: dict, mentions: dict | None = None) -> dict:
    """An authored lane -> the internal record both outputs are built from, or _LaneRefused naming every finding."""
    refusals = [('LANE_PARAMETER_UNSUPPORTED', f'{key}: {UNSUPPORTED_LANE_PARAMETERS[key]}')
                for key in sorted(UNSUPPORTED_LANE_PARAMETERS) if key in lane]
    member = name.split('.')[0]
    kind = lane.get('kind', doc['defaults']['lane_kind'])
    branch, order = lane['br'], lane['ord']
    if 'lane_branches' in meta and branch not in meta['lane_branches']:
        refusals.append(('BRANCH_NOT_IN_FAMILY', f'{branch!r} is not in {meta["lane_branches"]}'))
    for imp in meta.get('impossible', []):
        if imp.get('branch') == branch and imp.get('order') == order:
            refusals.append(('ORDER_RECORDED_UNREACHABLE', f'({branch}, {order}) is recorded impossible: '
                                                           f'{imp.get("rule")}'))
    keys = (mentions or {}).get(name)
    if keys and not _typed_source(meta, name, lane):
        refusals.append(('ANNOTATION_ONLY_EVIDENCE', f'{name} is named only by the annotation(s) {keys}, which earn '
                                                     'no credit; promote the claim to a typed field or drop the lane'))
    mechanic = move = decl = None
    try:
        mechanic, move, decl = _mechanic_and_host(meta, member, lane)
        if mechanic['key'] != member:
            refusals.append(('MECHANIC_NOT_LANE_MEMBER', f'mechanic {mechanic["key"]!r}, lane member {member!r}'))
    except _LaneRefused as exc:
        refusals += exc.refusals
    subject = copy.deepcopy(lane.get('subj', doc['defaults']['subject']))
    if subject is not None and subject['key'] != member:
        refusals.append(('SUBJECT_NOT_LANE_MEMBER', f'subject {subject["key"]!r}, lane member {member!r}'))
    teams = commands = None
    try:
        teams = build_teams(doc, lane)
    except _LaneRefused as exc:
        refusals += exc.refusals
    try:
        commands = _script_commands(lane['s'])
    except _LaneRefused as exc:
        refusals += exc.refusals
    if teams is not None and commands is not None:
        refusals += _moves_outside_lead(commands, teams)
    force = dict(lane['f'])
    plan = expand_plan(lane['plan'])
    refusals += static_plan_refusals(force, plan)
    if decl is not None:
        if commands is not None and 'move:' + move not in {c for step in commands for c in step}:
            refusals.append(('HOST_MOVE_NOT_SCRIPTED', f'scenario {lane["sc"]!r} binds host {move!r}, which no '
                                                       'authored step of the lane uses'))
        late = sorted({p['step'] for p in plan if _is_int(p['step']) and p['step'] > len(lane['s'])})
        if late:
            refusals.append(('PLAN_STEP_BEYOND_SCRIPT', f'rolls at steps {late} fall after the {len(lane["s"])} '
                                                        'authored steps: a padded step cannot carry evidence'))
    parity = meta.get('parity_cases') or {}
    cases = copy.deepcopy(lane.get('cases', []))
    for c in cases:
        pc = parity[c['case']]
        if pc['lane_kind'] != kind:
            refusals.append(('CASE_LANE_KIND_MISMATCH', f'case {c["case"]!r} is a {pc["lane_kind"]} case; the lane '
                                                        f'is {kind}'))
        if mechanic is not None and mechanic not in pc['keys']:
            refusals.append(('CASE_KEYS_MISS_LANE_MECHANIC', f'case {c["case"]!r} keys {pc["keys"]} do not name the '
                                                             f'lane mechanic {mechanic}'))
    if refusals:
        raise _LaneRefused(refusals)
    return {'name': name, 'sc': lane['sc'], 'kind': kind, 'member': member, 'move': move, 'mechanic': mechanic,
            'decl': decl, 'branch': branch, 'user_order': order, 'user_side': doc['defaults']['user_side'],
            'subject': subject, 'teams': teams, 'commands': commands, 'force': force, 'plan': plan, 'sh': lane['sh'],
            'cases': cases, 'note': lane.get('note')}


def _findings(doc, meta, name, lane, mentions=None) -> list:
    """Static findings on a lane that is not emitted anyway (blocked / proposed): informational."""
    try:
        _convert_lane(doc, meta, name, lane, mentions)
    except _LaneRefused as exc:
        return [{'code': c, 'detail': d} for c, d in exc.refusals]
    return []


# ---- Digests ---------------------------------------------------------------------------------------------------------

def capture_join_key(capture_scenario: dict, lane: int, lane_kind: str) -> tuple:
    """The capture side of mechanic_proof.join_identities: (scenario, teams_sha256, driver_sha256, force_sha256, move,
    lane_kind), computed from the capture dict exactly as proof_capture._open hashes teams (READ pc:840-842). The
    logical lane indexes lane_cases exactly (proof_driver refuses modulo aliasing)."""
    driver = pd.driver_sha256(capture_scenario, lane)
    case = capture_scenario['lane_cases'][lane]
    return (capture_scenario['name'], pd.canonical_sha256(case['teams']), driver,
            pd.canonical_sha256(case['force']), capture_scenario['move'], lane_kind)


def declaration_join_key(scenario_identity: dict, lane: int) -> tuple:
    """The builder side of mechanic_proof.join_identities (READ mp:981-984)."""
    d = scenario_identity['lanes'][lane]
    return (scenario_identity['scenario'], d['teams_sha256'], d['driver_sha256'], pd.canonical_sha256(d['force']),
            scenario_identity['move'], d['lane_kind'])


def capture_file(run: dict) -> dict:
    """The object written to ``<scenario>.capture.json``."""
    return {'schema': CAPTURE_FILE_SCHEMA, 'scenario': run['capture'], 'lane_kinds': run['lane_kinds'],
            'case_ids': run['case_ids']}


def run_input_part(run: dict) -> dict:
    """The object written to ``<scenario>.run_input.json`` (notes and the semantic digest included)."""
    part = dict(run['run_input'], schema=RUN_INPUT_PART_SCHEMA, run_input_not_produced=run['run_input_not_produced'],
                scenario_declaration=run['scenario_declaration'], parity_case_definitions=run['parity_cases'],
                lane_notes=run.get('lane_notes', {}))
    if 'semantic_input_sha256' in run:
        part['semantic_input_sha256'] = run['semantic_input_sha256']
    return part


def semantic_input_sha256(run: dict) -> str:
    """The SEMANTIC input digest of one run (review round 2, C): the capture file and the run-input part WITHOUT
    NONSEMANTIC_PART_KEYS (lane notes). Script keys are canonicalised (proof_driver.canonical_script), so the digest
    survives a JSON round trip. A note change never moves it; the raw-file digests (:func:`write_outputs`) do move."""
    capture = copy.deepcopy(capture_file(run))
    for case in capture['scenario']['lane_cases']:
        case['script'] = pd.canonical_script(case['script'])
    part = {k: v for k, v in run_input_part(run).items() if k not in NONSEMANTIC_PART_KEYS}
    return pd.canonical_sha256({'schema': SEMANTIC_INPUT_SCHEMA, 'capture': capture, 'run_input': part})


def raw_file_sha256(path) -> str:
    """The immutable RAW-FILE digest: SHA-256 of the file's bytes as written (notes included)."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# ---- One scenario and one family --------------------------------------------------------------------------------------

def _build_run(family: str, scenario: str, steps: int, records: list, declaration: dict, parity: dict) -> dict:
    move, kind = records[0]['move'], records[0]['kind']
    capture = {'name': scenario, 'move': move, 'lanes': len(records), 'steps': steps,
               'policy': copy.deepcopy(AUTHORED_POLICY), 'lane_cases': []}
    for r in records:
        capture['lane_cases'].append({'label': r['name'], 'entries': [], 'teams': copy.deepcopy(r['teams']),
                                      'force': dict(r['force']),
                                      'script': {k: list(c) for k, c in enumerate(r['commands'])}})
    lanes, required, case_plan, used = [], [], [], []
    for i, r in enumerate(records):
        case = capture['lane_cases'][i]
        lanes.append({'lane': i, 'mechanic': dict(r['mechanic']), 'branch': r['branch'], 'user_order': r['user_order'],
                      'user_side': r['user_side'], 'subject': copy.deepcopy(r['subject']), 'lane_kind': kind,
                      'teams_sha256': pd.canonical_sha256(case['teams']),
                      'driver_sha256': pd.driver_sha256(capture, i), 'force': dict(case['force']),
                      'execution_witness': {'move': move, 'outcome': r['sh']},
                      'chance_plan': copy.deepcopy(r['plan'])})
        for p in r['plan']:
            if _is_int(p['threshold']):
                required.append({'lane': i, 'step': p['step'], 'event': p['event'], 'role': p['role'],
                                 'coordinate': p['coordinate'],
                                 'outcome': 'below' if p['outcome'] == 'success' else 'at_or_above'})
        # F.G8: only the lane's predeclared targeted cases; never a default B07 case, never whole_view.
        for c in r['cases']:
            pc = parity[c['case']]
            case_plan.append({'reducer_case_id': c['case'], 'lane': i, 'observer': c['observer'], 'step': c['step'],
                              'keys': copy.deepcopy(pc['keys']), 'oracle_groups': list(pc['oracle_groups']),
                              'whole_view': False})
            if c['case'] not in used:
                used.append(c['case'])
    identity = {'family': family, 'scenario': scenario, 'move': move, 'seed': MOVE_PROOF_SEED, 'steps': steps,
                'lanes': lanes}
    definitions = [{'case_id': cid, 'lane_kind': parity[cid]['lane_kind'], 'keys': copy.deepcopy(parity[cid]['keys']),
                    'facts': list(parity[cid]['facts']), 'oracle_groups': list(parity[cid]['oracle_groups']),
                    'blocks': [], 'whole_view': False} for cid in sorted(used)]
    run = {'scenario': scenario, 'lane_names': [r['name'] for r in records], 'lane_kind': kind,
           'capture': capture, 'lane_kinds': {scenario: kind}, 'case_ids': {scenario: sorted(used)},
           'run_input': {'scenario_identity': identity, 'required_events': required, 'case_plan': case_plan,
                         'controls': [], 'mixed_order': []},
           'scenario_declaration': declaration, 'parity_cases': definitions,
           'run_input_not_produced': list(RUN_INPUT_NOT_PRODUCED),
           # Review text only: outside 'capture' and 'run_input' and outside the semantic digest.
           'lane_notes': {r['name']: r['note'] for r in records if r.get('note') is not None}}
    run['semantic_input_sha256'] = semantic_input_sha256(run)
    return run


def _refused(report, name, refusals):
    report['refused'].append({'lane': name, 'refusals': [{'code': c, 'detail': d} for c, d in refusals]})


def _initial_tie_draw(record):
    rows = [p for p in record['plan'] if pd.is_initial_tie_row(p) and p['step'] == 0]
    return rows[0]['draw'] if len(rows) == 1 else None


def _mixed_order_reason(g, locs, runs, records):
    """None when the mixed-order group is emitted; else why not. Step 0 is only for a genuine initial-tie group whose
    lanes cover both tie outcomes (GAPS G6)."""
    if 'blocked' in g:
        return f'blocked: {g["blocked"]}'
    if None in locs:
        return 'a lane is not runnable'
    if len({x[0] for x in locs}) != 1:
        return 'the lanes are in different scenarios'
    if g['step'] < 0:
        return 'step < 0'
    if g['step'] > runs[locs[0][0]]['capture']['steps']:
        return 'step beyond the scenario steps'
    if g['step'] == 0:
        draws = [_initial_tie_draw(records[n]) for n in g['lanes']]
        if None in draws:
            return 'step 0 is only for an initial_tie group: every lane needs its step-0 initial_tie row'
        if set(draws) != {0, 1}:
            return f'an initial_tie group exercises both tie outcomes; the draws are {draws}'
    return None


def expand(doc: dict, family: str) -> dict:
    """One family -> {schema, family, runs: [one per scenario], report}. See the module docstring."""
    validate(doc)
    if family in SENTINEL_KEYS or family not in doc['families']:
        raise ScenarioSchemaError([f'FAMILY_UNKNOWN: {family!r}'])
    meta = doc['family_meta'][family]
    lanes_in = doc['families'][family]
    mentions = annotation_mentions(meta, [n for n, lane in lanes_in.items() if 'impossible' not in lane])
    report = {'runnable': [], 'blocked': [], 'impossible': [], 'proposed': [], 'refused': [], 'groups_not_emitted': [],
              'annotation_not_credited': [], 'no_case_plan': []}
    candidates = []
    for name, lane in lanes_in.items():
        if 'impossible' in lane:
            report['impossible'].append({'lane': name, 'rule': lane['impossible'], 'reason': lane['reason']})
        elif lane.get('proposed') is True:
            req = lane.get('req', [])
            report['proposed'].append({'lane': name, 'reason': req if type(req) is str else '; '.join(req),
                                       'static_findings': _findings(doc, meta, name, lane, mentions)})
        elif 'blocked' in lane:
            report['blocked'].append({'lane': name, 'gaps': ['G' + g for g in _GAP.findall(lane['blocked'])],
                                      'reason': lane['blocked'],
                                      'static_findings': _findings(doc, meta, name, lane, mentions)})
        else:
            try:
                candidates.append(_convert_lane(doc, meta, name, lane, mentions))
            except _LaneRefused as exc:
                _refused(report, name, exc.refusals)
    by_scenario = {}
    for r in candidates:
        by_scenario.setdefault(r['sc'], []).append(r)
    parity = meta.get('parity_cases') or {}
    runs, where, records_by_name = [], {}, {}
    for scenario, records in by_scenario.items():
        kinds = sorted({r['kind'] for r in records})
        moves = sorted({r['move'] for r in records})
        if len(kinds) > 1 or len(moves) > 1:
            for r in records:
                _refused(report, r['name'], [('SCENARIO_INCONSISTENT', f'scenario {scenario!r} mixes lane kinds '
                                                                       f'{kinds} or moves {moves} (GAPS G4, G15)')])
            continue
        decl = records[0]['decl']
        if decl is not None:                     # E: the declaration fixes the length and the padding, nothing else
            steps, pad = decl['steps'], (list(decl['pad']) if 'pad' in decl else None)
        else:
            steps, pad = max(len(r['commands']) for r in records), list(doc['defaults']['pad'])
        kept = []
        for r in records:
            authored = len(r['commands'])
            if authored < steps and pad is None:
                _refused(report, r['name'], [('PAD_NOT_DECLARED', f'{authored} authored steps, scenario {scenario!r} '
                                                                  f'declares {steps} and no pad')])
                continue
            commands = [list(c) for c in r['commands']] + [list(pad) for _ in range(steps - authored)]
            bad = _moves_outside_lead(commands, r['teams'], first_step=authored)
            late = [c for c in r['cases'] if c['step'] > steps]
            if bad or late:
                _refused(report, r['name'], [('PAD_MOVE_NOT_IN_LEAD_SET', d) for _, d in bad]
                         + [('CASE_STEP_BEYOND_STEPS', f'case {c["case"]!r} at step {c["step"]}; the scenario has '
                                                       f'{steps}') for c in late])
                continue
            kept.append(dict(r, commands=commands))
        groups = {tuple(parity[c['case']]['oracle_groups']) for r in kept for c in r['cases']}
        if len(groups) > 1:                      # one oracle plan per run (mechanic_proof CASE_GROUPS_DIFFER_FROM_PLAN)
            for r in [r for r in kept if r['cases']]:
                _refused(report, r['name'], [('CASE_GROUPS_INCONSISTENT', f'scenario {scenario!r} declares oracle '
                                                                          f'groups {sorted(groups)}; one plan per run')])
            kept = [r for r in kept if not r['cases']]
        if not kept:
            continue
        declaration = {'scenario': scenario, 'declared': decl is not None, 'host_move': kept[0]['move'],
                       'mechanic': dict(kept[0]['mechanic']), 'steps': steps, 'lane_kind': kept[0]['kind'],
                       'status': decl['status'] if decl is not None else None, 'pad': pad}
        run = _build_run(family, scenario, steps, kept, declaration, parity)
        for i, r in enumerate(kept):
            where[r['name']] = (len(runs), i)
            records_by_name[r['name']] = r
            if not r['cases']:
                report['no_case_plan'].append(r['name'])
            if r['name'] in mentions:
                report['annotation_not_credited'].append({'lane': r['name'], 'keys': list(mentions[r['name']])})
        runs.append(run)
        report['runnable'] += run['lane_names']
    for c in meta.get('controls', []):
        locs = [where.get(n) for n in c['lanes']]
        if None in locs or locs[0][0] != locs[1][0]:
            report['groups_not_emitted'].append({'kind': 'control', 'lanes': list(c['lanes']),
                                                 'reason': 'a lane is not runnable' if None in locs
                                                 else 'the lanes are in different scenarios'})
            continue
        runs[locs[0][0]]['run_input']['controls'].append({'observer': c['observer'],
                                                          'lanes': [locs[0][1], locs[1][1]], 'step': c['step']})
    for g in meta.get('mixed_order', []):
        locs = [where.get(n) for n in g['lanes']]
        reason = _mixed_order_reason(g, locs, runs, records_by_name)
        if reason is not None:
            report['groups_not_emitted'].append({'kind': 'mixed_order', 'lanes': list(g['lanes']), 'reason': reason})
            continue
        runs[locs[0][0]]['run_input']['mixed_order'].append({'step': g['step'], 'lanes': [x[1] for x in locs]})
    for run in runs:                             # controls / mixed_order are semantic: refresh the digest
        run['semantic_input_sha256'] = semantic_input_sha256(run)
    return {'schema': EXPANSION_SCHEMA, 'family': family, 'runs': runs, 'report': report}


def counts(report: dict) -> dict:
    by_gap = {}
    for b in report['blocked']:
        for g in (b['gaps'] or ['unnamed']):
            by_gap[g] = by_gap.get(g, 0) + 1
    return {'runnable': len(report['runnable']), 'blocked': len(report['blocked']), 'blocked_by_gap': by_gap,
            'impossible': len(report['impossible']), 'proposed': len(report['proposed']),
            'refused': len(report['refused'])}


# ---- Files -----------------------------------------------------------------------------------------------------------

def _dump(obj) -> str:
    return json.dumps(obj, indent=1, sort_keys=True, ensure_ascii=True, allow_nan=False) + '\n'


def write_outputs(expansion: dict, out_dir) -> list:
    """Write <out>/<family>/<scenario>.capture.json, <scenario>.run_input.json and report.json. Refuses to overwrite:
    every target is checked before anything is written. ``report.json`` records, per written file, its RAW-FILE digest
    (``raw_file_sha256``: SHA-256 of the exact bytes, notes included) and, per scenario, the SEMANTIC input digest
    (``semantic_input_sha256``: notes excluded). Returns the paths written."""
    base = Path(out_dir) / expansion['family']
    texts = {}
    for run in expansion['runs']:
        texts[base / f'{run["scenario"]}.capture.json'] = _dump(capture_file(run))
        texts[base / f'{run["scenario"]}.run_input.json'] = _dump(run_input_part(run))
    raw = {p.name: hashlib.sha256(t.encode('utf-8')).hexdigest() for p, t in texts.items()}
    texts[base / 'report.json'] = _dump({'schema': REPORT_SCHEMA, 'family': expansion['family'],
                                         'counts': counts(expansion['report']), **expansion['report'],
                                         'raw_file_sha256': raw,
                                         'semantic_input_sha256': {run['scenario']: run['semantic_input_sha256']
                                                                   for run in expansion['runs']}})
    existing = [str(p) for p in texts if p.exists()]
    if existing:
        raise FileExistsError(f'refusing to overwrite {existing}')
    base.mkdir(parents=True, exist_ok=True)
    for path, text in texts.items():
        path.write_text(text, encoding='utf-8')
    return list(texts)


def load_capture(path) -> dict:
    """A written capture file -> its scenario dict with int script keys. JSON object keys are strings, and
    move_proof.policy_choice looks a step up as an int (``step in case['script']``, READ mvp:793): a scenario read
    back without this conversion silently drops every scripted choice. The keys go through
    ``proof_driver.int_script`` (canonical decimals only; aliases collapsing to one step are refused)."""
    doc = json.loads(Path(path).read_text(encoding='utf-8'))
    if doc.get('schema') != CAPTURE_FILE_SCHEMA:
        raise ValueError(f'not a {CAPTURE_FILE_SCHEMA} file')
    scenario = doc['scenario']
    for case in scenario['lane_cases']:
        if any(type(k) is not str for k in case['script']):
            raise ValueError('script keys must be decimal steps')
        case['script'] = pd.int_script(case['script'])
    return scenario


# ---- CLI -------------------------------------------------------------------------------------------------------------

def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('file')
    parser.add_argument('--family')
    parser.add_argument('--out')
    parser.add_argument('--check', action='store_true', help='validate and print per-family counts; write nothing')
    args = parser.parse_args(argv)
    try:
        doc = load(args.file)
    except ScenarioSchemaError as exc:
        for e in exc.errors:
            print(e, file=sys.stderr)
        return 1
    families = [args.family] if args.family else [f for f in doc['families'] if f not in SENTINEL_KEYS]
    try:
        if args.check:
            for fid in families:
                c = counts(expand(doc, fid)['report'])
                gaps = ', '.join(f'{g} {n}' for g, n in sorted(c['blocked_by_gap'].items()))
                print(f'{fid}: runnable {c["runnable"]}, blocked {c["blocked"]}' + (f' ({gaps})' if gaps else '')
                      + f', impossible {c["impossible"]}, proposed {c["proposed"]}, refused {c["refused"]}')
            return 0
        if not args.family or not args.out:
            parser.error('--family and --out are required unless --check')
        for path in write_outputs(expand(doc, args.family), args.out):
            print(path)
        return 0
    except ScenarioSchemaError as exc:
        for e in exc.errors:
            print(e, file=sys.stderr)
        return 1


if __name__ == '__main__':
    sys.exit(main())
