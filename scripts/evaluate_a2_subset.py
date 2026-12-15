#!/usr/bin/env python3
"""Re-derive the December observation parity pre-start verdict from its row files (stdlib only; imports no reader).

usage: evaluate_a2_subset.py --run DIR [--run DIR ...] --bridge-rows ROWS.jsonl --slice-pairs P,P,...
           --expect-dir gpu_engine/a2_expect [--collector collector.json]
           [--applicability a2_applicability.py --capabilities reader_capabilities.json]
           [--out verdict.json] [--recheck verdict.json]

Each --run DIR holds one run of the runner on one tree, with one fault or none:
  run.json        {"schema": RUN_SCHEMA, "name": str, "kind": "clean"|"fault"|"overlay"|"nseat"|"companion"|"counterpart"|"before_fix"|"after_fix",
                   "fault": null|name, "family": null|"pp"|"item"|"sleep"|"seat", "witnesses": [case, ...],
                   "source_tree": sha, "prior": "k1"|"literal"}  (literal only on witness-only runs)
  rows.jsonl      pokezero.observation_parity_row.v1, one per (source, case, step, seat)
  pairs.jsonl     pokezero.a2.pair.v1, one per bridge pair in the run
  anchors.jsonl   pokezero.a2.anchor.v1, one per anchored, excluded or classified cell
  facts.jsonl     pokezero.a2.boundary_facts.v1, one per (source, case, step): {"facts": {reader: [obs0, obs1]}}, each
                  observer entry the JSON form of a2_records.PublicFacts
  boundaries.jsonl (only with --applicability) the JSON form of a2_records.Boundary, one per boundary, streamed
Any of these .jsonl files may instead be gzip-compressed as .jsonl.gz; boundaries are streamed, never held in memory.

Checks, applied to the PRE-START surface (the witness families, the controls and the 40-pair slice):
  1 accounting   every case has both seats at every step 0..request_steps exactly once; the slice's pairs are exactly
                 --slice-pairs, each once; each pair's per-class counts equal the recount of its rows
  2 identity     game_identity ok; the recomputed digest equals the bridge digest AND the bound bridge row's digest;
                 request_steps equal the bound row's
  3 divergence   POST_DIVERGENCE begins exactly at the bound bridge row's first divergence step (never derived
                 from the runner), and no other row is POST_DIVERGENCE
  4 refusals     zero W_REFUSED, P_REFUSED, D_ERROR, GAME_IDENTITY_REFUSED; zero OWNERSHIP_DIFF in a clean run
  5 parity       every COMPARED row's 29-token parity summary is empty (full D-against-W parity is a gate)
  6 anchors      zero anchor fail; every exclusion has a registered reason; the only S-PP exclusion is a copied slot
  7 authored     every hand-authored expected fact equals every reader (D, W, P) that holds the field, and the seat
                 facts equal Stage 1 and the collector output; a fact on a field with no mapping REFUSES
  8 classified   the UNANCHORED_SIMULATOR cells (candidate-dependent WAKE_KNOWN only) and NOT_REPRESENTED cells (the
                 knocked-off mark of a reader that keeps none, only) reported equal EXACTLY the set the frozen
                 applicability predicates enumerate over the boundaries and the capability manifest; counts and
                 denominators by reader, role and classification; either status on any other key fails
  10 skipped P/W cells: on a custom-set witness run, run.json pw_skipped_cells == the expanded frozen
                 a2_p_setsource_cells.json == a2_manifest.p_setsource_cells(manifest), exactly; on any run with slice or
                 bridge rows, pw_skipped_cells is empty and no row has pw_skip_applied
  11 W refusals  refusal EVENTS (one per refusing owner stream: case, owner seat, first W_REFUSED step, reason) on
                 witness runs equal EXACTLY the frozen a2_expected_dup_species.json events (each stream's FIRST refusal,
                 at any step, with its reason); every later W_REFUSED row of the stream is contiguous to the end of the case
                 (a terminal boundary may close it) with the same reason; each event's admitted positive case appears
                 in some run with no W refusal. Any other refusal, anywhere, fails; bridge and slice rows stay at zero
                 W_REFUSED; P_REFUSED is never exempt
  9 controls     a fault run: all three readers agree on its family and an anchor in its family fails on a declared
                 witness; the overlay run: S-PP fails independently in D, in W and in P on a PP witness, and its
                 companion passes; the seat control: an ownership diff on the suspended-seat case
Exit 0 = pass, 1 = fail, 2 = refuse (missing, malformed or unmapped input). --recheck compares the recomputed verdict
with a stored one, byte for byte in canonical JSON.
"""
import argparse
import ast
import gzip
import hashlib
import importlib.util
import json
import re
from pathlib import Path
import sys

RUN_SCHEMA = 'pokezero.a2.run.v1'
ROW_SCHEMA = 'pokezero.observation_parity_row.v1'
PAIR_SCHEMA = 'pokezero.a2.pair.v1'
ANCHOR_SCHEMA = 'pokezero.a2.anchor.v1'
FACTS_SCHEMA = 'pokezero.a2.boundary_facts.v1'
BOUNDARY_SCHEMA = 'pokezero.a2.boundary.v1'
EXPECT_SCHEMA = 'pokezero.a2.expect.v1'
VERDICT_SCHEMA = 'pokezero.a2.subset_verdict.v1'
READERS = ('D', 'W', 'P')
CLASSES = ('COMPARED', 'OWNERSHIP_DIFF', 'W_REFUSED', 'P_REFUSED', 'D_ERROR',
           'POST_DIVERGENCE', 'GAME_IDENTITY_REFUSED', 'NOT_REQUESTED_BOTH', 'TERMINAL_BOUNDARY')
REFUSAL_CLASSES = ('W_REFUSED', 'P_REFUSED', 'D_ERROR', 'GAME_IDENTITY_REFUSED')
# The frozen duplicate-species expectation (gpu_engine/a2_registration/a2_expected_dup_species.json); any other refuses.
REGISTERED_DUP_SPECIES_SHA256 = '45da60d76d955aeb0532e446e1cff1a0630ea8a0bca062d04be27dc6c9dc6ba6'   # v2, plan 128860cc (20:36Z)
DUP_SPECIES_SCHEMA = 'pokezero.a2.expected_dup_species.v2'
# Row refusal reasons carry the fold's prefix ('feed: ValueError: <reason>'); events name the bare reason.
REFUSAL_REASON_PREFIXES = ('feed: ValueError: ',)


def bare_reason(reason):
    for p in REFUSAL_REASON_PREFIXES:
        if isinstance(reason, str) and reason.startswith(p):return reason[len(p):]
    return reason
CELL_ROLES = ('field', 'own', 'opponent', 'actions', 'stats')
CELL_KINDS = ('numeric', 'categorical')
KINDS = ('clean', 'fault', 'overlay', 'nseat', 'companion', 'before_fix', 'after_fix', 'counterpart', 'guard_d_only', 'a2_bridge')
# guard_d_only (the lead, 18:07Z): the source guard's directed witnesses, D only; the effect probe applies identical state
# edits to the engine and the simulator and checks the states exactly after each edit (run.json state_edit_checks >= 1,
# state_edit_failures == 0, else refused). W and P cells and the P/W parity are neither compared nor counted, and the
# run is never evidence for a W or P cell (first activation, manifest coverage). Stage 1 and D still apply.
D_ONLY_KINDS = ('guard_d_only',)
# A counterpart: the clean tree's witness-only run bound as a historical control's clean counterpart (identical
# inputs and configuration). It is held to every clean check except the slice accounting.
# a2_bridge: an A2 observation-parity bridge shard run covering pairs of the separate chosen A2 bridge roster (4,000 or
# 1,600, A2-BRIDGE-AMENDMENT-v2.md); held to every clean check and counted toward the A2 bridge floors (excluding the
# 40-pair calibration slice and mutants).
CLEAN_KINDS = ('clean', 'companion', 'counterpart', 'a2_bridge')
FAMILIES = ('pp', 'item', 'sleep', 'seat')
ANCHOR_FAMILY = {'S-PP': 'pp', 'S-ITEM': 'item', 'S-SLEEP': 'sleep', 'S-STATUS': 'status'}
CLASSIFIED = ('UNANCHORED_SIMULATOR', 'NOT_REPRESENTED')
# 'omitted' (reason 'terminal' only): own S-PP.effective and S-SLEEP.normalized cells at the terminal boundary; counted
# by boundary kind, never as passed, and enumerated like the classified cells.
ANCHOR_STATUS = ('ok', 'fail', 'excluded', 'omitted') + CLASSIFIED
# The one (anchor, key) each classification may apply to.

# Registered exclusion reasons (extension 1 item 5): copied PP slots, and undetermined item possession from the
# simulator-truth comparison only.
EXCLUSION_REASONS = {'S-PP': ('copied_slot',), 'S-ITEM': ('undetermined_possession',), 'S-SLEEP': (), 'S-STATUS': ()}
SEAT_CASE = 'pin_n28_spikes_ko_suspended_request'
# A witness case key is '<dir>/<scenario>/<case_id>' (scenario names collide across directories).
CASE_DIRS = ('effect_probes', 'pin_gate_scenarios', 'a2_witnesses', 'a2_witnesses/guard')


def scenario_of(case):
    """The scenario name of a witness case key '<dir>/<scenario>/<case_id>'."""
    parts = case.split('/')
    if len(parts) == 4 and '/'.join(parts[:2]) in CASE_DIRS:return parts[2]   # a2_witnesses/guard/<scenario>/<case_id>
    if len(parts) != 3 or parts[0] not in CASE_DIRS:raise Refuse(f'witness case key {case!r} is not <dir>/<scenario>/<case_id>')
    return parts[1]
# Knock Off -> Trick and White Herb + Trick witnesses: possession is never excluded there (marked-but-holding and both
# transfer directions included); a reader that disagrees with the truth fails.
ITEM_TRANSFER_PREFIXES = ('pin_n4_knockoff_trick', 'wh_trick', 'trick_knocked', 'a2_item_')
# The literal prior is accepted on witness-only runs; a run with bridge (slice) rows must use the K1 prior.
PRIORS = ('k1', 'literal')

ROW_FIELDS = ('schema', 'source', 'case', 'step', 'seat', 'class', 'sim_requested', 'sim_wait', 'sim_force_switch',
              'sim_kind', 'sim_legal', 'dev_row', 'dev_kind', 'dev_legal', 'parity')
PAIR_FIELDS = ('schema', 'pair', 'comparison_digest', 'bridge_comparison_digest', 'request_steps', 'game_identity',
               'counts')
ANCHOR_FIELDS = ('schema', 'source', 'case', 'step', 'observer', 'side', 'physical', 'anchor', 'key', 'expected',
                 'D', 'W', 'P', 'status', 'reason')
# The bound bridge row (the registered 40,000-pair comparison's per-pair row): its identity fields.
BRIDGE_FIELDS = ('pair', 'comparison_digest', 'request_steps', 'status', 'mismatch_step')
# Bound row status -> the first boundary after the divergence, derived here from the bound row alone (the runner's own
# figure is only cross-checked): None for a matched or capped game; m+1 for a state or terminal mismatch at request m
# (request m was decided at an agreeing boundary); m for a mismatch found at request m itself; 0 at the initial state.
DIVERGENCE_AFTER = ('STATE_MISMATCH', 'TERMINAL_MISMATCH')
DIVERGENCE_AT = ('LEGAL_ACTION_MISMATCH', 'UNRESOLVED_CHANCE_ROLE', 'HARNESS_ERROR', 'GPU_INVALID_ACTION',
                 'NO_REFERENCE_REQUEST')


def first_divergence(bound):
    status, m = bound['status'], bound['mismatch_step']
    if not isinstance(status, str):raise Refuse(f'bound pair {bound["pair"]}: status {status!r}')
    if status.startswith('MATCHED_') or status == 'REQUEST_CAP':return None
    if status.startswith('INITIAL_'):return 0
    if status in DIVERGENCE_AFTER + DIVERGENCE_AT:
        if type(m) is not int or m < 0:raise Refuse(f'bound pair {bound["pair"]}: {status} without a mismatch step')
        return m + 1 if status in DIVERGENCE_AFTER else m
    raise Refuse(f'bound pair {bound["pair"]}: status {status!r} has no registered divergence rule')

# Authored fact field -> how a reader's PublicFacts entry holds it (MonFacts attribute and index) ...
MON_FIELD = {
    'status': ('status', None), 'sleep_raw.sleep_turns': ('sleep_raw', 0), 'sleep_raw.rest': ('sleep_raw', 2),
    'wake_known': ('sleep_cols', 2), 'sleep_turns_col': ('sleep_cols', 0), 'rest_sleep_col': ('sleep_cols', 1),
    # Three separate item facts, never substituted for one another: item_removed is not the knocked-off mark.
    'item.revealed': ('shown_item', None), 'item.removed': ('item_removed', None), 'item.knocked': ('knocked_mark', None),
}
# Per-Pokemon move facts, each value {move_id: int}: the raw charge ledger, and the semantic remaining PP (with pp.max)
# mapped to its model column by pp_column and cross-checked against the S-PP anchor's expected. `copied` is the sorted
# list of copied (Transform/Mimic) slots: it must equal each reader's copied_slots, and only those slots are left out
# of the PP comparison.
MOVE_FIELD = ('moves.charged', 'pp.remaining', 'copied')
# Side-scoped facts (physical null) held in every reader's PublicFacts.sleep_clause[side] = (holder, victims), where
# holder is the stable physical index of the side's Sleep Clause holder or -1, and victims is six bools indexed by
# stable physical index (a2_records v1.2); authored victims may be either six flags or a sorted index list.
SIDE_FIELD = {'sleep_clause_holder': 0, 'sleep_clause_victims': 1}
# Belief facts of one opponent Pokemon, each compared with the MonFacts attribute of the same name in every reader that
# records it (a2_records must carry it; a reader whose record lacks it fails). Exact, except law_posterior's float
# weights and prior lanes against the authored value (AUTHORED_LAW_ULPS, once registered); D and W agree exactly.
BELIEF_FIELD = ('belief_hard', 'visible_hard', 'belief_pin', 'visible_pin', 'belief_conflicts', 'belief_effective',
                'law_posterior')
# Two separate conflict quantities, never compared with each other: belief_conflicts is the belief engine's PIN conflict
# count; law_posterior.conflict is the LAW's own sticky conflict bit, the set-posterior tail's column 131 (a2_facts reads
# it from that column). An authored law_posterior.conflict is compared only with that bit, so a law conflict with no pin
# conflict (the law-3 conflict witness) is a pass, and only belief_conflicts can trip the clean-run no-conflict check.
# The authored-against-reader tolerance on law_posterior's WEIGHT lanes 0..63 only (registered in extension 5): the
# evaluator refuses to judge an authored law_posterior fact unless --plan hashes to REGISTERED_PLAN_SHA256. Prior lanes
# 64..127, support, zero lanes and the discrete outputs are exact, and D against W is always exact.
AUTHORED_LAW_ULPS = 4
# The belief readers: the device and wire records carry the belief fields (a2_records v1.3, opponent Pokemon only).
BELIEF_READERS = ('D', 'W')
# The archived frozen plan copies (registration/ACCEPTANCE-PLAN.<sha8>.md) that register the tolerance.
REGISTERED_PLAN_SHA256 = ('9ea43d66d78053e400db8580f8d0bd4dee7deae71c763dbad8b2de8a7a2d51e3',
                          '3a69a71f4ceb9ec7bca4ce98bb649e5bb1a07f12e1b1a6a82dd86fbda6e6945c',
                          '070d3483ab4bf44f8d75e4a3ecbcf2f90834c03078b30342e0043af775e5ba14',
                          '509b2da192494113d2533990d4b6599ceaed8355d43b5293dcb939245d047b78',
                          'ee4e77bac73387e872ba318475a6538f04169113d8e3d8f74d16326dce6cb682',
                          'd93ac270507833e8ff1c8adc1926a7a5c60125bc11eee12c055540cce21ffc35',
                          '8a3e0dd242ba1093fa26f8ba692aef4bd77a3a74410789eeb917a4bb226b7ea5',
                          '9d48990504b4d10abc53915e99b4ecbfe2e5efc511fc54ae4f2e8774ae0b481c',
                          '070a9b27fb1ff8d7d5ec01871290e05d0f3cb940e85a52cf5b11283377fe611a',
                          '04f04bc763d3b33a4a529a6fc4f1e9e058f5806d2cb86391e62f48cfc550024b',
                          '1a3197e83fad93f26638f13cb20169e4d37626e15ae266809b4c20d99b9c4cb8',
                          '128860cc730fb535785a91794e1e52c033c651e31102ecd8813579fab322d411',
                          '2fc7ed4787afab93c6ccdba1148d5070753eccf5b601407535fb16d03329caea',
                          '131fad90393a2db4774adf757a38d5b038093de30336790dbb41f53b6fbe4012',
                          'df25e45a0530b0b7c063586cf1199d2d9faf3c033f7eecc21ef3759099e4b5bd',
                          '58b96dd7d17aa7a81d818fc3035d6835b03c9aaa44becba3c0d5ded75c2c92cf')
# The frozen removal list per run kind (extension 5(c)): witness runs may remove the whole |debug| kind plus exactly two
# whole lines, counted under '-nothing' ('|-nothing') and 'bigerror_ev_limit' (the 510-EV-limit warning); slice and
# bridge pairs only |debug|; the real-wire leg nothing at all.
REMOVABLE = {'witness': ('debug', '-nothing', 'bigerror_ev_limit'), 'slice': ('debug',), 'real_wire': ()}
# Every registered section this evaluator relies on, by header prefix; --plan refuses unless its copy has all of them.
REQUIRED_PLAN_SECTIONS = ('Addendum A2 (', 'Addendum A2, extension 1 (', 'Addendum A2, extension 2 (', 'A2 extension 3 (',
                          'A2 extension 4 (', 'A2 extension 5 (', 'A2 extension 5, preregistration note (',
                          'A2 extension 5, note on |debug| lines (', 'A2 extension 5(c), note on the frozen removal list (',
                          'A2 extension 5(d–e), registration note (', 'A2 note: the reviewer\'s ruling on own PP and P activation (',
                          'A2 registration note (2026-12-14 17:03Z',
                          'A2 registration note (2026-12-14 17:57Z', 'A2 registration note (2026-12-14 18:48Z',
                          'A2 registration note (2026-12-14 19:14Z', 'A2 registration note (2026-12-14 19:30Z',
                          'A2 registration note (2026-12-14 19:41Z', 'Runtime registration (2026-12-14 19:48Z',
                          'A2 registration note (2026-12-14 20:33Z', 'A2 registration note (2026-12-14 20:36Z',
                          'Registered acceptance roster (2026-12-14 20:37Z',
                          '40,000-pair placement: launcher and decision rule (2026-12-14 20:41Z',
                          'Freeze condition (2026-12-14 20:43Z',
                          'Freeze condition amended (2026-12-14 20:49Z',
                          'Freeze condition (2026-12-14 21:26Z',
                          '23:43Z note: Python-reader law-dependent cell list registered (law 3 only)',
                          '03:15Z note: A2 bridge count rule and budget (',
                          '03:17Z note: correction to the 03:15Z note (')
# Historical controls (the reviewer's compiled-reader ruling, item 4): a hash-only binding refuses. Each control run's
# run.json carries control = {tree, patch_sha256 (allowlisted for its kind in --control-allowlist), inputs_sha256,
# config_sha256, clean_counterpart (a run name), fires_at [{case, step}]} and, like every run, d_execution and an
# independently derived lowering_id; the counterpart's run.json carries control = {tree, inputs_sha256, config_sha256}. Every row of both runs
# carries engine_state_sha256, the engine state digest at its boundary.
HISTORICAL_KINDS = ('overlay', 'nseat', 'before_fix')
# The device reader's execution (ruling item 4): every run records d_execution and its lowering_id. compiled_gpu on every
# run, controls and counterparts included; eager_cpu only on the named eager cross-check, paired with a compiled_gpu
# run on identical inputs (its control.clean_counterpart and inputs_sha256).
D_EXECUTION = ('compiled_gpu', 'eager_cpu')
EAGER_CROSSCHECK = 'control-eager-crosscheck'
CONTROL_ALLOWLIST_SCHEMA = 'pokezero.a2.control_allowlist.v1'
# A1 source facts. 'attract' (bool) against each reader's PublicFacts.active[side].volatiles containing 'attract' (the
# holder must be that side's active) and the A1 rows' sim bit; 'attract_source' (stable physical index, -1 none)
# against the A1 hook's rows (a1_source.jsonl: engine_source and sim_source), joined on (case, step, side, physical).
A1_SCHEMA = 'pokezero.a2.a1_source.v1'
A1_FIELD = ('attract', 'attract_source')
# Forecast facts (family 'forme'; the Castform convention, R3): the v5 vocabulary has no forme rows, so every reader's
# active species token must be the BASE species, and the forme is checked through 'types' (each reader's active TYPE_1/
# TYPE_2, unwritten '' dropped, against the simulator's current types). 'forme' is the simulator's forme id; a reader
# emitting that forme token (or any species but the base) fails. Gen 3's in-battle forme changes are Castform's only.
FORME_FIELD = ('forme', 'types')
FORME_BASE = {'castform': 'castform', 'castformsunny': 'castform', 'castformrainy': 'castform', 'castformsnowy': 'castform'}
# Encore facts (family 'encore'; ENCORE_NONPP): 'encore_turns' (non-negative int, elapsed Encore turns from the
# channel) is checked against every reader's ActiveFacts.encore_elapsed (plus encore_col == min(1, turns/6) when
# written, and volatile 'encore' when turns > 0); 'encore_state' (None or {move, duration}) is simulator truth checked
# against Boundary.battle sides[side].pokemon[physical].volatiles.encore from boundaries.jsonl.
ENCORE_FIELD = ('encore_turns', 'encore_state')
# ... or Stage 1's row, or the collector output, or a simulator-side quantity checked against the anchor's expected.
SEAT_FIELD = {'requested': 'sim_requested', 'wait': 'sim_wait', 'force_switch': 'sim_force_switch', 'kind': 'sim_kind',
              'legal': 'sim_legal'}
COLLECTOR_FIELD = ('trainable', 'aux_targets', 'policy_valid', 'opponent_mask', 'hidden_mask')
SIM_FIELD = {'sleep.timer': 'S-SLEEP.raw', 'sleep.attempts': 'S-SLEEP.raw', 'sleep.units': 'S-SLEEP.raw',
             'item.possession': 'S-ITEM.possession'}
# Classified cells: the status, the anchor it may sit on, and its one registered reason.
CLASSIFIED_RULE = {'UNANCHORED_SIMULATOR': ('S-SLEEP.', 'wake_known_candidate_set'),
                   'NOT_REPRESENTED': ('S-ITEM.knocked', 'reader_keeps_no_mark')}
# pp.max is authored beside pp.remaining for the same move; it is used only by pp_column.
AUX_FIELD = ('pp.max',)
# Expectation-only, not compared: author-side documentation on LITERAL-universe witnesses, where P is bound to the real
# set source, so its candidate list is not comparable to the declared universe. On any other run (randbat-legal,
# real-source) the field refuses until a mapping is registered.
EXPECTATION_ONLY_FIELD = ('belief_candidates_python',)


def f32_ulps(got, want):
    """|got - want| in float32 ulps of want (the spacing at want's binade; the smallest subnormal at 0)."""
    import math
    if not isinstance(got, (int, float)) or not isinstance(want, (int, float)):return math.inf
    ulp = math.ldexp(1.0, math.frexp(want)[1] - 24) if want else math.ldexp(1.0, -149)
    return abs(got - want) / ulp


def posterior_ulps(got, want):
    """{lane: ulps} over weights (lanes 0..63) and prior (64..127), or None when a structural field differs."""
    if not isinstance(got, dict) or not isinstance(want, dict):return None
    for k in ('token', 'support', 'prior_valid_count', 'support_count', 'conflict'):
        if got.get(k) != want.get(k):return None
    out = {}
    for k, offset in (('weights', 0), ('prior', 64)):
        g, w = _lanes(got.get(k), offset), _lanes(want.get(k), offset)
        if g is None or w is None:return None
        for lane in set(g) | set(w):
            gv, wv = g.get(lane, 0.0), w.get(lane, 0.0)
            out[int(lane)] = (0.0 if gv == 0.0 else float('inf')) if wv == 0.0 else f32_ulps(gv, wv)
    return out


def _lanes(value, offset):
    """A 64-lane list (the reader record) or a {lane: value} dict (the authored form) as {str(offset + lane): float}."""
    if isinstance(value, list):return {str(offset + i): float(x) for i, x in enumerate(value)}
    if isinstance(value, dict):return {str(k): v for k, v in value.items()}
    return None


def same_posterior(got, want):
    """law_posterior against an authored value: token, support, counts and conflict exact; weight lanes 0..63 within
    AUTHORED_LAW_ULPS float32 ulps (unlisted lanes exactly 0); prior lanes 64..127 exact."""
    ulps = posterior_ulps(got, want)
    return ulps is not None and all(u <= (AUTHORED_LAW_ULPS if lane < 64 else 0) for lane, u in ulps.items())


def victim_indices(value):
    """Sleep Clause victims as a sorted list of stable physical indices, from either encoding: six flags indexed by
    physical index (the reader records) or a sorted index list. Anything else is None (and never equal)."""
    if isinstance(value, list) and len(value) == 6 and all(type(x) is bool for x in value):
        return [i for i, x in enumerate(value) if x]
    if isinstance(value, list) and all(type(x) is int and 0 <= x < 6 for x in value) and value == sorted(set(value)):
        return value
    return None


def pp_column(remaining, max_pp):
    """The model-visible OPP_MOVE_PP_OFFSET+i value of a revealed move: remaining / max PP, remaining clamped at 0, and
    unwritten (None) when max PP is not positive. Column definition: src/pokezero/showdown.py
    _encode_opponent_move_pp_fractions (NUMERIC_OPP_MOVE_PP_OFFSET + index <- max(0, max_pp - uses) / max_pp); the device
    writer engine_device_observation writes the same fraction to the same column."""
    if max_pp is None or max_pp <= 0:return None
    return max(0, remaining) / float(max_pp)


class Refuse(Exception):
    pass


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False)


def jsonl_path(directory, stem):
    """<stem>.jsonl or <stem>.jsonl.gz in directory, exactly one of them."""
    plain, packed = Path(directory) / f'{stem}.jsonl', Path(directory) / f'{stem}.jsonl.gz'
    if plain.is_file() and packed.is_file():raise Refuse(f'both {plain} and {packed}')
    return packed if packed.is_file() else plain


def iter_jsonl(path, schema, fields):
    path = Path(path)
    if not path.is_file():raise Refuse(f'missing {path}')
    opener = (lambda: gzip.open(path, 'rt')) if path.suffix == '.gz' else (lambda: open(path))
    try:
        with opener() as handle:
            for n, line in enumerate(handle, 1):
                if not line.strip():continue
                try:row = json.loads(line)
                except json.JSONDecodeError as exc:raise Refuse(f'{path}:{n}: not JSON ({exc})')
                if not isinstance(row, dict):raise Refuse(f'{path}:{n}: not an object')
                if schema is not None and row.get('schema') != schema:raise Refuse(f'{path}:{n}: schema {row.get("schema")!r}')
                missing = [f for f in fields if f not in row]
                if missing:raise Refuse(f'{path}:{n}: missing {missing}')
                yield row
    except (OSError, EOFError) as exc:raise Refuse(f'{path}: unreadable ({exc})')


def read_jsonl(path, schema, fields):
    return list(iter_jsonl(path, schema, fields))


def read_json(path, schema=None):
    path = Path(path)
    if not path.is_file():raise Refuse(f'missing {path}')
    try:value = json.loads(path.read_text())
    except json.JSONDecodeError as exc:raise Refuse(f'{path}: not JSON ({exc})')
    if schema is not None and (not isinstance(value, dict) or value.get('schema') != schema):
        raise Refuse(f'{path}: schema is not {schema}')
    return value


class Run:
    def __init__(self, directory, with_boundaries):
        d = Path(directory);self.dir = d
        self.meta = read_json(d / 'run.json', RUN_SCHEMA)
        for f in ('name', 'kind', 'fault', 'family', 'witnesses', 'source_tree', 'prior'):
            if f not in self.meta:raise Refuse(f'{d}/run.json: missing {f}')
        if self.meta['kind'] not in KINDS:raise Refuse(f'{d}/run.json: kind {self.meta["kind"]!r}')
        if self.meta['family'] is not None and self.meta['family'] not in FAMILIES:
            raise Refuse(f'{d}/run.json: family {self.meta["family"]!r}')
        if self.meta['kind'] in ('before_fix', 'after_fix'):
            commits = self.meta.get('extraction_commits')
            if not isinstance(commits, list) or not commits or not all(isinstance(c, str) and c for c in commits):
                raise Refuse(f'{d}/run.json: a before/after control names its extraction_commits')
        if self.meta['kind'] in ('fault', 'overlay', 'nseat', 'before_fix', 'after_fix') and not self.meta['witnesses']:
            raise Refuse(f'{d}/run.json: a control declares its witnesses')
        if self.meta['prior'] not in PRIORS:raise Refuse(f'{d}/run.json: prior {self.meta["prior"]!r}')
        self.name = self.meta['name']
        self.rows = read_jsonl(jsonl_path(d, 'rows'), ROW_SCHEMA, ROW_FIELDS)
        self.pairs = read_jsonl(jsonl_path(d, 'pairs'), PAIR_SCHEMA, PAIR_FIELDS)
        self.anchors = read_jsonl(jsonl_path(d, 'anchors'), ANCHOR_SCHEMA, ANCHOR_FIELDS)
        self.facts = read_jsonl(jsonl_path(d, 'facts'), FACTS_SCHEMA, ('source', 'case', 'step', 'facts'))
        self.boundaries_path = jsonl_path(d, 'boundaries')
        a1 = jsonl_path(d, 'a1_source');self.a1 = None
        if a1.is_file():
            self.a1 = {}
            for r in read_jsonl(a1, A1_SCHEMA, ('case', 'step', 'side', 'physical', 'engine_source', 'sim_source', 'bit')):
                k = (r['case'], r['step'], r['side'], r['physical'])
                if k in self.a1:raise Refuse(f'{self.name if hasattr(self, "name") else d}: duplicate A1 row {k}')
                self.a1[k] = r
        if with_boundaries and not self.boundaries_path.is_file():raise Refuse(f'missing {self.boundaries_path}')
        if self.meta['prior'] != 'k1' and any(r['source'] == 'bridge' for r in self.rows):
            raise Refuse(f'{self.name}: a run with slice or bridge pairs must use the K1 prior, not {self.meta["prior"]!r}')
        for r in self.rows:
            if r['source'] == 'witness':scenario_of(r['case'])
            if r['class'] not in CLASSES:raise Refuse(f'{self.name}: unknown class {r["class"]!r}')
            if r['seat'] not in (0, 1) or type(r['step']) is not int or r['step'] < 0:
                raise Refuse(f'{self.name}: bad seat or step in {r["case"]}')
        for a in self.anchors:
            if a['status'] not in ANCHOR_STATUS:raise Refuse(f'{self.name}: anchor status {a["status"]!r}')
            if a['anchor'].split('.')[0] not in ANCHOR_FAMILY:raise Refuse(f'{self.name}: anchor {a["anchor"]!r}')
        self.by_key = {}
        for r in self.rows:
            k = (r['source'], r['case'], r['step'], r['seat'])
            if k in self.by_key:raise Refuse(f'{self.name}: duplicate row {k}')
            self.by_key[k] = r
        self.fact_at = {}
        for f in self.facts:
            k = (f['source'], f['case'], f['step'])
            if k in self.fact_at:raise Refuse(f'{self.name}: duplicate facts {k}')
            for reader in READERS:
                obs = f['facts'].get(reader)
                if not isinstance(obs, list) or len(obs) != 2:raise Refuse(f'{self.name}: facts {k} lack reader {reader}')
            self.fact_at[k] = f['facts']


class Verdict:
    def __init__(self):self.failures, self.counts = [], {}

    def fail(self, run, check, detail):self.failures.append(dict(run=run, check=check, detail=detail))

    def count(self, key, n=1):self.counts[key] = self.counts.get(key, 0) + n


def check_accounting(run, slice_pairs, bridge, v):
    cases = {}
    for (source, case, step, seat) in run.by_key:cases.setdefault((source, case), set()).add((step, seat))
    pair_rows = {}
    for p in run.pairs:
        if p['pair'] in pair_rows:v.fail(run.name, 'accounting', f'pair {p["pair"]} twice')
        pair_rows[p['pair']] = p
    bridge_cases = {c for (s, c) in cases if s == 'bridge'}
    want = {f'pair:{p}' for p in slice_pairs}
    if run.meta['kind'] in ('clean', 'companion'):
        if bridge_cases != want:v.fail(run.name, 'accounting', f'bridge cases differ from the slice: missing '
                                       f'{sorted(want - bridge_cases)[:5]}, extra {sorted(bridge_cases - want)[:5]}')
        if set(pair_rows) != set(slice_pairs):v.fail(run.name, 'accounting', 'pairs.jsonl differs from the slice')
    elif run.meta['kind'] == 'a2_bridge':
        if not bridge_cases:v.fail(run.name, 'accounting', 'a2_bridge run has no bridge cases')
        if bridge_cases != {f'pair:{p}' for p in pair_rows}:
            v.fail(run.name, 'accounting', 'a2_bridge rows and pairs.jsonl cover different pairs')
    elif not bridge_cases <= want:v.fail(run.name, 'accounting', f'bridge cases outside the slice {sorted(bridge_cases - want)[:5]}')
    for (source, case), seen in sorted(cases.items()):
        if source == 'bridge':
            pair = int(case.split(':', 1)[1]);bound = bridge.get(pair)
            if bound is None:v.fail(run.name, 'accounting', f'{case}: no bound bridge row');continue
            last = bound['request_steps']
        else:
            last = max(s for s, _ in seen)
            if any(run.by_key[(source, case, last, seat)]['class'] != 'TERMINAL_BOUNDARY' for seat in (0, 1)
                   if (last, seat) in seen):v.fail(run.name, 'accounting', f'{case}: last step {last} is not terminal')
        want_steps = {(s, seat) for s in range(last + 1) for seat in (0, 1)}
        if seen != want_steps:v.fail(run.name, 'accounting', f'{case}: steps/seats missing {sorted(want_steps - seen)[:4]}'
                                     f' extra {sorted(seen - want_steps)[:4]}')
        v.count(f'rows.{source}', len(seen))
    for pair, p in pair_rows.items():
        recount = {}
        for (source, case, step, seat), r in run.by_key.items():
            if source == 'bridge' and case == f'pair:{pair}':recount[r['class']] = recount.get(r['class'], 0) + 1
        if {k: n for k, n in p['counts'].items() if n} != recount:
            v.fail(run.name, 'accounting', f'pair {pair}: counts {p["counts"]} differ from the rows {recount}')


def check_identity_and_divergence(run, bridge, v):
    for p in run.pairs:
        bound = bridge.get(p['pair'])
        if bound is None:v.fail(run.name, 'identity', f'pair {p["pair"]}: no bound row');continue
        if p['game_identity'] != 'ok':v.fail(run.name, 'identity', f'pair {p["pair"]}: game identity {p["game_identity"]}')
        if not (p['comparison_digest'] == p['bridge_comparison_digest'] == bound['comparison_digest']):
            v.fail(run.name, 'identity', f'pair {p["pair"]}: digests differ')
        if p['request_steps'] != bound['request_steps']:v.fail(run.name, 'identity', f'pair {p["pair"]}: request_steps')
        first = first_divergence(bound)
        if 'first_divergence_step' in p and p['first_divergence_step'] != first:
            v.fail(run.name, 'divergence', f'pair {p["pair"]}: the runner says {p["first_divergence_step"]}, the bound row {first}')
        last = bound['request_steps']
        for step in range(last + 1):
            for seat in (0, 1):
                r = run.by_key.get(('bridge', f'pair:{p["pair"]}', step, seat))
                if r is None:continue
                post = first is not None and step >= first
                if post != (r['class'] == 'POST_DIVERGENCE'):
                    v.fail(run.name, 'divergence', f'pair {p["pair"]} step {step} seat {seat}: class {r["class"]}, '
                                                    f'bound first divergence {first}')
                elif not post and (step == last) != (r['class'] == 'TERMINAL_BOUNDARY'):
                    v.fail(run.name, 'divergence', f'pair {p["pair"]} step {step} seat {seat}: class {r["class"]}, '
                                                    f'terminal step {last}')
    for (source, case, step, seat), r in run.by_key.items():
        if source != 'bridge' and r['class'] == 'POST_DIVERGENCE':
            v.fail(run.name, 'divergence', f'{case} step {step}: a witness never diverges from its own simulator')


def check_refusals_and_parity(run, v, expected_w=None):
    d_only = run.meta['kind'] in D_ONLY_KINDS
    clean = run.meta['kind'] in CLEAN_KINDS + D_ONLY_KINDS
    for k, r in sorted(run.by_key.items()):
        if d_only and r['class'] in ('W_REFUSED', 'P_REFUSED'):
            v.count('d_only.uncompared_rows');continue                     # W and P do not run on a D-only witness
        if r['class'] in REFUSAL_CLASSES and not (r['class'] == 'W_REFUSED' and k[0] == 'witness' and expected_w is not None):
            v.fail(run.name, 'refusals', f'{k}: {r["class"]}')
        if clean and r['class'] == 'OWNERSHIP_DIFF':v.fail(run.name, 'ownership', f'{k}: {r.get("diffs")}')
        if r['class'] == 'COMPARED':
            uw = r.get('unregistered_writers')
            if uw is None:
                if run.meta['kind'] != 'nseat':v.fail(run.name, 'unregistered_writers', f'{k}: unregistered_writers missing')
            elif not isinstance(uw, dict) or not all(isinstance(x, list) for x in uw.values()):
                raise Refuse(f'{run.name}: {k}: unregistered_writers must be {{reader: [[token, kind, column], ...]}}')
            else:
                for reader, cells in sorted(uw.items()):
                    if d_only and reader != 'D':continue
                    if cells:v.fail(run.name, 'unregistered_writers', f'{k}: reader {reader}: {canonical(cells)[:300]}')
            if d_only:
                v.count('class.COMPARED.d_only');continue                  # no P/W parity on a D-only witness
            parity = r['parity']
            if not isinstance(parity, dict):raise Refuse(f'{run.name}: {k}: parity is not an object')
            bad = {fam: d for fam, d in parity.items() if d is not None}
            if bad:v.fail(run.name, 'parity', f'{k}: {canonical(bad)[:300]}')
        v.count(f'class.{r["class"]}')


def check_anchors(run, v):
    clean = run.meta['kind'] in CLEAN_KINDS
    d_only = run.meta['kind'] in D_ONLY_KINDS
    for a in run.anchors:
        where = f'{a["case"]} step {a["step"]} {a["anchor"]} {a["key"]}'
        if a['status'] == 'fail' and clean:v.fail(run.name, 'anchors', where)
        if d_only and a['status'] in ('ok', 'fail'):
            # Judged on D alone and counted apart: W and P cells are never passes here.
            ok = a.get('D') is not None and a['D'] == a['expected']
            if not ok:v.fail(run.name, 'anchors', f'{where}: D={a.get("D")!r}, expected {a["expected"]!r}')
            v.count(f'anchor_d_only.{a["anchor"]}.{"ok" if ok else "fail"}');continue
        if (a['status'] == 'excluded' and a['anchor'] == 'S-ITEM.possession'
                and a['source'] == 'witness' and scenario_of(a['case']).startswith(ITEM_TRANSFER_PREFIXES)):
            v.fail(run.name, 'anchors', f'{where}: possession may not be excluded on an item-transfer witness')
        if a['status'] == 'excluded':
            allowed = EXCLUSION_REASONS[a['anchor'].split('.')[0]]
            if a['reason'] not in allowed:v.fail(run.name, 'anchors', f'{where}: exclusion reason {a["reason"]!r}')
        if a['status'] == 'omitted':
            # The registered predicates (19:41Z): own S-PP.effective, and S-SLEEP.normalized and the S-STATUS.token for
            # either role, are omitted at the terminal boundary.
            if a['reason'] != 'terminal' or a['anchor'] not in ('S-PP.effective', 'S-SLEEP.normalized', 'S-STATUS.token') \
                    or (a['anchor'] == 'S-PP.effective' and a['observer'] != a['side']):
                v.fail(run.name, 'classified', f'{where}: omitted only for terminal own S-PP.effective, S-SLEEP.normalized '
                       'or S-STATUS.token')
            v.count(f'omitted.terminal.{a["anchor"]}')
        if a['status'] in CLASSIFIED:
            prefix, reason = CLASSIFIED_RULE[a['status']]
            if not a['anchor'].startswith(prefix) or a['reason'] != reason:
                v.fail(run.name, 'classified', f'{where}: {a["status"]} ({a["reason"]}) on a cell it may not classify')
        v.count(f'anchor.{a["anchor"]}.{a["status"]}')


def _mon(obs, side, physical):
    group = obs.get('own') if obs.get('observer') == side else obs.get('opponent')
    if not isinstance(group, list) or not 0 <= physical < len(group):return None
    return group[physical]


def keeps_mark(capabilities, reader):
    """Whether the frozen capability manifest says the reader keeps a knocked-off mark (None: no manifest given)."""
    if capabilities is None:return None
    try:value = capabilities['readers'][reader]['knocked_mark']
    except (KeyError, TypeError):raise Refuse(f'capabilities: no readers.{reader}.knocked_mark')
    if type(value) is not bool:raise Refuse(f'capabilities: readers.{reader}.knocked_mark is not a bool')
    return value


def _same(got, want):
    if isinstance(got, float) or isinstance(want, float):
        return got is not None and want is not None and abs(got - want) <= 1e-6
    return got == want


def check_authored(run, expects, collector, capabilities, v, universe=None, plan_sha256=None):
    """Every authored fact against every reader that holds it; a field with no mapping refuses."""
    cases = {(s, c) for (s, c, _, _) in run.by_key}
    for exp in expects:
        case = f"{exp['dir']}/{exp['scenario']}/{exp['case_id']}"
        if ('witness', case) not in cases:continue
        for fact in exp['facts']:
            field, step, obs_seat = fact['field'], fact['step'], fact['seat_observer']
            where = f'{case} step {step} obs {obs_seat} side {fact["side"]} phys {fact["physical"]} {field}'
            cell = lambda f: (f['step'], f['seat_observer'], f['side'], f['physical'])
            if field in MON_FIELD or field in MOVE_FIELD:
                readers = run.fact_at.get(('witness', case, step))
                if readers is None:v.fail(run.name, 'authored', f'{where}: no reader facts at this boundary');continue
                if field == 'pp.remaining':
                    maxes = [f for f in exp['facts'] if f['field'] == 'pp.max' and cell(f) == cell(fact)]
                    if len(maxes) != 1 or not isinstance(maxes[0]['value'], dict):
                        raise Refuse(f'{where}: pp.remaining needs exactly one pp.max dict at the same cell')
                copied = [f['value'] for f in exp['facts'] if f['field'] == 'copied' and cell(f) == cell(fact)]
                copied = set(copied[0]) if copied else set()
                if field in MOVE_FIELD and field != 'copied' and not isinstance(fact['value'], dict):
                    raise Refuse(f'{where}: a move fact value is {{move_id: int}}')
                for reader in READERS:
                    mon = _mon(readers[reader][obs_seat], fact['side'], fact['physical'])
                    if field in MON_FIELD:
                        attr, index = MON_FIELD[field]
                        if attr == 'knocked_mark':
                            keeps = keeps_mark(capabilities, reader)
                            if keeps is None:raise Refuse(f'{where}: an item.knocked fact needs --capabilities')
                            if not keeps:continue   # NOT_REPRESENTED for this reader: checked as a classified cell
                        got = None if mon is None else mon.get(attr)
                        if index is not None and got is not None:got = got[index]
                        if field == 'wake_known' and got is not None:got = bool(got)
                        if not _same(got, fact['value']):
                            v.fail(run.name, 'authored', f'{where}: {reader}={got!r}, expected {fact["value"]!r}')
                        continue
                    moves = [m[0] for m in mon['moves']] if mon else []
                    if field == 'copied':
                        got = sorted(mon['copied_slots']) if mon else None
                        if got != sorted(fact['value']):v.fail(run.name, 'authored', f'{where}: {reader}={got!r}, expected {sorted(fact["value"])!r}')
                        continue
                    for move, value in sorted(fact['value'].items()):
                        if field == 'pp.remaining' and move in copied:continue   # the one registered PP exclusion
                        if move not in moves:v.fail(run.name, 'authored', f'{where}: {reader} has not revealed {move}');continue
                        i = moves.index(move)
                        if field == 'moves.charged':got, want = mon['moves'][i][1], value
                        else:
                            got = mon['pp_cols'][i] if i < len(mon['pp_cols']) else None
                            want = pp_column(value, maxes[0]['value'].get(move))
                        if not _same(got, want):v.fail(run.name, 'authored', f'{where} {move}: {reader}={got!r}, expected {want!r}')
                if field == 'pp.remaining':
                    for move, value in sorted(fact['value'].items()):
                        if move in copied:continue
                        hits = [a for a in run.anchors if a['case'] == case and a['step'] == step and a['side'] == fact['side']
                                and a['physical'] == fact['physical'] and a['anchor'] == 'S-PP.effective'
                                and a['key'] == f'move:{move}' and isinstance(a['expected'], dict)]
                        if not hits:v.fail(run.name, 'authored', f'{where} {move}: no S-PP.effective anchor');continue
                        for a in hits:
                            if a['expected'].get('pp.remaining') != value:
                                v.fail(run.name, 'authored', f'{where} {move}: anchor expected {a["expected"].get("pp.remaining")!r}, authored {value!r}')
            elif field in BELIEF_FIELD:
                # Each declared-universe witness runs in its OWN run, which names its universe file by sha256
                # (run.json belief_universe_sha256); the run's witnesses must be exactly that file's bound scenarios.
                declared = run.meta.get('belief_universe_sha256')
                # A legal witness on the production declared source (no declared literal universe) is judged against the
                # bound catalog itself; a literal-universe witness runs in its own run naming its universe file.
                legal = declared is None and not is_custom(run) and run.meta.get('source_binding') == 'DECLARED'
                if not legal and not universe:raise Refuse(f'{where}: belief facts need --belief-universe')
                if not legal and declared not in universe:
                    v.fail(run.name, 'authored', f'{where}: the run declares no given belief universe ({declared!r})');continue
                scenarios = {scenario_of(c) for (src, c) in cases if src == 'witness'}
                if not legal and scenarios != universe[declared]:
                    v.fail(run.name, 'authored', f'{where}: the run\'s witnesses {sorted(scenarios)} are not exactly its belief '
                           f'universe {sorted(universe[declared])}')
                    continue
                if field == 'law_posterior' and plan_sha256 not in REGISTERED_PLAN_SHA256:
                    raise Refuse(f'{where}: the authored law_posterior tolerance (AUTHORED_LAW_ULPS) is not registered')
                readers = run.fact_at.get(('witness', case, step))
                if readers is None:v.fail(run.name, 'authored', f'{where}: no reader facts at this boundary');continue
                if field == 'law_posterior':
                    d, w = (_mon(readers[r][obs_seat], fact['side'], fact['physical']) for r in ('D', 'W'))
                    if d is None or w is None or d.get(field) != w.get(field):
                        v.fail(run.name, 'authored', f'{where}: D and W law_posterior differ (they must agree exactly)')
                control = fact.get('control')
                if control not in (None, 'wrong_weight') or (control and field != 'law_posterior'):
                    raise Refuse(f'{where}: control {control!r} is not registered for {field}')
                for reader in BELIEF_READERS:
                    mon = _mon(readers[reader][obs_seat], fact['side'], fact['physical'])
                    if mon is None or mon.get(field) is None:
                        v.fail(run.name, 'authored', f'{where}: {reader} records no {field}');continue
                    got = mon[field]
                    if isinstance(got, tuple):got = list(got)
                    if field == 'law_posterior':
                        ulps = posterior_ulps(got, fact['value'])
                        worst = max(ulps.values()) if ulps else float('inf')
                        if control == 'wrong_weight':
                            # A deliberately wrong authored value: the comparison must reject it; report the margin.
                            v.counts[f'law_wrong_weight.{case}.{step}.{reader}.margin_ulps'] = worst if worst != float('inf') else 'structural'
                            if same_posterior(got, fact['value']):v.fail(run.name, 'controls', f'{where}: the wrong-weight control passed {reader}')
                            continue
                        for lane, u in (ulps or {}).items():
                            key = f'law_ulps.{reader}.{lane}'
                            if u != float('inf'):v.counts[key] = max(v.counts.get(key, 0.0), u)
                        ok = same_posterior(got, fact['value'])
                    else:ok = got == fact['value']
                    if not ok:v.fail(run.name, 'authored', f'{where}: {reader}={canonical(got)[:200]}, expected {canonical(fact["value"])[:200]}')
            elif field in A1_FIELD:
                if run.a1 is None:raise Refuse(f'{where}: A1 source facts need a1_source.jsonl in the run')
                row = run.a1.get((case, step, fact['side'], fact['physical']))
                if row is None:v.fail(run.name, 'authored', f'{where}: no A1 row at this boundary');continue
                if field == 'attract_source':
                    for name in ('engine_source', 'sim_source'):
                        if row[name] != fact['value']:v.fail(run.name, 'authored', f'{where}: {name}={row[name]!r}, expected {fact["value"]!r}')
                else:
                    if row['bit'] != fact['value']:v.fail(run.name, 'authored', f'{where}: A1 bit={row["bit"]!r}, expected {fact["value"]!r}')
                    readers = run.fact_at.get(('witness', case, step))
                    if readers is None:v.fail(run.name, 'authored', f'{where}: no reader facts at this boundary');continue
                    for reader in READERS:
                        active = (readers[reader][obs_seat].get('active') or [None, None])[fact['side']]
                        got = None if not isinstance(active, dict) else 'attract' in (active.get('volatiles') or [])
                        if got != fact['value']:v.fail(run.name, 'authored', f'{where}: {reader} attract={got!r}, expected {fact["value"]!r}')
            elif field in FORME_FIELD:
                readers = run.fact_at.get(('witness', case, step))
                if readers is None:v.fail(run.name, 'authored', f'{where}: no reader facts at this boundary');continue
                if field == 'forme' and fact['value'] not in FORME_BASE:
                    raise Refuse(f'{where}: forme {fact["value"]!r} has no registered base species')
                for reader in READERS:
                    active = (readers[reader][obs_seat].get('active') or [None, None])[fact['side']]
                    if not isinstance(active, dict):v.fail(run.name, 'authored', f'{where}: {reader} has no active facts');continue
                    if field == 'types':
                        got = [t for t in (active.get('types') or ()) if t]
                        if got != list(fact['value']):v.fail(run.name, 'authored', f'{where}: {reader} types {got}, expected {fact["value"]}')
                    else:
                        base = FORME_BASE[fact['value']]
                        if active.get('species_forme') != base:
                            v.fail(run.name, 'authored', f'{where}: {reader} species token {active.get("species_forme")!r}, '
                                   f'expected the base {base!r} (simulator forme {fact["value"]!r})')
            elif field in ENCORE_FIELD:
                if field == 'encore_turns':
                    want = fact['value']
                    if type(want) is not int or want < 0:
                        raise Refuse(f'{where}: encore_turns expects a non-negative int, got {want!r}')
                    readers = run.fact_at.get(('witness', case, step))
                    if readers is None:v.fail(run.name, 'authored', f'{where}: no reader facts at this boundary');continue
                    for reader in READERS:
                        active = (readers[reader][obs_seat].get('active') or [None, None])[fact['side']]
                        if not isinstance(active, dict):v.fail(run.name, 'authored', f'{where}: {reader} has no active facts');continue
                        got = active.get('encore_elapsed')
                        if got != want:
                            v.fail(run.name, 'authored', f'{where}: {reader} encore_elapsed={got!r}, expected {want!r}')
                        col = active.get('encore_col')
                        if col is not None and abs(float(col) - min(1.0, want / 6.0)) > 1e-6:
                            v.fail(run.name, 'authored', f'{where}: {reader} encore_col={col!r}, expected {min(1.0, want / 6.0)!r}')
                        if want > 0 and 'encore' not in (active.get('volatiles') or ()):
                            v.fail(run.name, 'authored', f'{where}: {reader} has encore_elapsed={want} without volatile encore')
                else:
                    want = fact['value']
                    if want is not None and not (isinstance(want, dict) and isinstance(want.get('move'), str)
                                                 and type(want.get('duration')) is int and want['duration'] >= 0):
                        raise Refuse(f'{where}: encore_state expects None or {{move: str, duration: int}}, got {want!r}')
                    entry = case_battles(run, case).get(step)
                    if entry is None:v.fail(run.name, 'authored', f'{where}: no persisted boundary at step {step}');continue
                    mon = battle_mon(entry[0], entry[1], fact['side'], fact['physical'])
                    if mon is None:v.fail(run.name, 'authored', f'{where}: no simulator mon at side {fact["side"]} physical {fact["physical"]}');continue
                    raw = (mon.get('volatiles') or {}).get('encore')
                    if want is None:
                        if raw is not None:v.fail(run.name, 'authored', f'{where}: simulator volatiles.encore={raw!r}, expected None')
                    else:
                        got = None if not isinstance(raw, dict) else {'move': raw.get('move'), 'duration': raw.get('duration')}
                        if got != {'move': want['move'], 'duration': want['duration']}:
                            v.fail(run.name, 'authored', f'{where}: simulator volatiles.encore={got!r}, expected {want!r}')
            elif field in SIDE_FIELD:
                readers = run.fact_at.get(('witness', case, step))
                if readers is None:v.fail(run.name, 'authored', f'{where}: no reader facts at this boundary');continue
                for reader in READERS:
                    clause = readers[reader][obs_seat].get('sleep_clause')
                    try:got = clause[fact['side']][SIDE_FIELD[field]]
                    except (TypeError, IndexError, KeyError):got = None
                    want = fact['value']
                    if field == 'sleep_clause_victims':got, want = victim_indices(got), victim_indices(want)
                    if got != want:v.fail(run.name, 'authored', f'{where}: {reader}={got!r}, expected {fact["value"]!r}')
            elif field in AUX_FIELD:
                pass
            elif field in EXPECTATION_ONLY_FIELD:
                if not universe or run.meta.get('belief_universe_sha256') not in universe:
                    raise Refuse(f'{where}: {field} is expectation-only on literal-universe witnesses; on this run it needs '
                                 'a registered mapping')
                v.count('authored.expectation_only')
                continue
            elif field in SEAT_FIELD:
                r = run.by_key.get(('witness', case, step, obs_seat))
                if r is None:v.fail(run.name, 'authored', f'{where}: no row');continue
                got = r[SEAT_FIELD[field]]
                if field == 'legal':got = sorted(got)
                want = sorted(fact['value']) if field == 'legal' else fact['value']
                if got != want:v.fail(run.name, 'authored', f'{where}: Stage 1 {got!r}, expected {want!r}')
            elif field in COLLECTOR_FIELD:
                if collector is None:raise Refuse(f'{where}: a collector fact needs --collector')
                got = collector.get(case, {}).get(str(step), {}).get(str(obs_seat), {}).get(field)
                if got != fact['value']:v.fail(run.name, 'authored', f'{where}: collector {got!r}, expected {fact["value"]!r}')
            elif field in SIM_FIELD:
                hits = [a for a in run.anchors if a['case'] == case and a['step'] == step and a['side'] == fact['side']
                        and a['physical'] == fact['physical'] and a['anchor'] == SIM_FIELD[field]
                        and isinstance(a['expected'], dict) and field in a['expected']]
                if not hits:v.fail(run.name, 'authored', f'{where}: no anchor carries this simulator quantity');continue
                for a in hits:
                    if a['expected'][field] != fact['value']:
                        v.fail(run.name, 'authored', f'{where}: anchor expected {a["expected"][field]!r}, authored {fact["value"]!r}')
            else:
                raise Refuse(f'{where}: authored field {field!r} has no registered mapping')
            v.count('authored.facts')


def expand_cells(doc):
    """The frozen a2_p_setsource_cells.json as a set of '<role>:<kind>:<column>' keys (inclusive column ranges)."""
    if not isinstance(doc, dict) or doc.get('schema') != 'pokezero.a2.p_setsource_cells.v1' or not isinstance(doc.get('cells'), list):
        raise Refuse('p_setsource_cells: schema pokezero.a2.p_setsource_cells.v1 with a cells list required')
    keys = set()
    for c in doc['cells']:
        cols = c.get('columns') if isinstance(c, dict) else None
        if (not isinstance(c, dict) or c.get('role') not in CELL_ROLES or c.get('kind') not in CELL_KINDS
                or not isinstance(cols, list) or len(cols) != 2 or not all(type(x) is int for x in cols) or cols[0] > cols[1]):
            raise Refuse(f'p_setsource_cells: malformed cell {c!r}')
        keys |= {f'{c["role"]}:{c["kind"]}:{i}' for i in range(cols[0], cols[1] + 1)}
    return keys


# The registered 51-cell Python-reader law-dependent exclusion list (law 3 ONLY; plan df25e45a, 23:43Z):
# registration/A2-P-LAWDEP-CELLS.7a830c8f.json. Law-off runs stay fully gated with no exclusion; WAKE_KNOWN (opponent
# numeric 26) and ITEM_HELD (opponent numeric 120) stay gated.
REGISTERED_P_LAWDEP_CELLS_SHA256 = '7a830c8f5c9e2433ca5a5d3c681829f49baccbe381041774554cc655feb4afd2'
P_LAWDEP_CELLS_SCHEMA = 'pokezero.a2.p_lawdependent_cells.v1'
P_LAWDEP_EXPECTED_COUNT = 51
P_LAWDEP_KEPT_GATED = ('opponent:numeric:26', 'opponent:numeric:120')


def expand_lawdep_cells(doc):
    """The registered 51-cell Python-reader law-dependent list as '<role>:<kind>:<column>' keys (law 3 only)."""
    if (not isinstance(doc, dict) or doc.get('schema') != P_LAWDEP_CELLS_SCHEMA
            or doc.get('recipe') != 'sm_law3' or not isinstance(doc.get('cells'), list)):
        raise Refuse(f'p_lawdependent_cells: schema {P_LAWDEP_CELLS_SCHEMA} (recipe sm_law3) with a cells list required')
    keys = set()
    for c in doc['cells']:
        cols = c.get('columns') if isinstance(c, dict) else None
        if (not isinstance(c, dict) or c.get('role') not in CELL_ROLES or c.get('kind') not in CELL_KINDS
                or not isinstance(cols, list) or len(cols) != 2 or not all(type(x) is int for x in cols) or cols[0] > cols[1]):
            raise Refuse(f'p_lawdependent_cells: malformed cell {c!r}')
        keys |= {f'{c["role"]}:{c["kind"]}:{i}' for i in range(cols[0], cols[1] + 1)}
    if doc.get('count') != P_LAWDEP_EXPECTED_COUNT or len(keys) != P_LAWDEP_EXPECTED_COUNT:
        raise Refuse(f'p_lawdependent_cells: expected {P_LAWDEP_EXPECTED_COUNT} cells, got {len(keys)} (count={doc.get("count")!r})')
    bad = [k for k in P_LAWDEP_KEPT_GATED if k in keys]
    if bad:raise Refuse(f'p_lawdependent_cells: kept-gated cell(s) excluded: {bad}')
    return keys


def check_lawdep_cells(run, lawdep_cells, v):
    """Law-3-only Python-reader law-dependent cell exclusions: non-law-3 runs stay fully gated (no exclusion); on a
    law-3 run, any excluded list must equal the registered 51-cell list, never excluding WAKE_KNOWN (26) or ITEM_HELD."""
    reported = run.meta.get('pw_law_skipped_cells')
    any_row = any(r.get('pw_law_skip_applied') for r in run.rows)
    law = run.meta.get('set_posterior_law')
    if law != 3:
        if reported or any_row:
            v.fail(run.name, 'lawdep_cells', 'a non-law-3 run excluded Python law-dependent cells (law-off stays fully gated)')
        return
    if not reported and not any_row:return
    if lawdep_cells is None:raise Refuse(f'{run.name}: pw_law_skipped_cells needs --p-lawdependent-cells')
    if not isinstance(reported, list) or reported != sorted(set(reported)):
        raise Refuse(f'{run.name}: pw_law_skipped_cells is not a sorted unique list')
    bad_gated = [k for k in P_LAWDEP_KEPT_GATED if k in reported]
    if bad_gated:v.fail(run.name, 'lawdep_cells', f'kept-gated cell(s) excluded on law-3 run: {bad_gated}')
    if set(reported) != lawdep_cells:
        v.fail(run.name, 'lawdep_cells', f'excluded {sorted(set(reported) - lawdep_cells)[:5]} not registered; '
               f'registered {sorted(lawdep_cells - set(reported))[:5]} not excluded')
    v.counts[f'lawdep_cells.{run.name}'] = len(reported)


def check_skipped_cells(run, frozen, recomputed, v):
    reported = run.meta.get('pw_skipped_cells')
    bridge = any(k[0] == 'bridge' for k in run.by_key)
    if bridge:
        if reported:v.fail(run.name, 'skipped_cells', 'a run with slice or bridge rows skipped P/W cells')
        if any(r.get('pw_skip_applied') for r in run.rows):v.fail(run.name, 'skipped_cells', 'pw_skip_applied on a slice or bridge run')
        return
    if reported is None:return   # not a custom-set witness run
    if frozen is None:raise Refuse(f'{run.name}: pw_skipped_cells needs --p-setsource-cells and the manifest')
    if not isinstance(reported, list) or reported != sorted(set(reported)):raise Refuse(f'{run.name}: pw_skipped_cells is not a sorted list')
    if set(reported) != frozen:
        v.fail(run.name, 'skipped_cells', f'skipped {sorted(set(reported) - frozen)[:5]} not frozen; frozen {sorted(frozen - set(reported))[:5]} not skipped')
    v.counts[f'skipped_cells.{run.name}'] = len(reported)


def refusal_events(run):
    """{(case, owner seat): (first step, reason, contiguous)} of the run's witness W refusals."""
    out = {}
    cases = {}
    for (source, case, step, seat) in run.by_key:
        if source == 'witness':cases[case] = max(cases.get(case, 0), step)
    for (source, case, step, seat), r in sorted(run.by_key.items()):
        if source != 'witness' or r['class'] != 'W_REFUSED' or (case, seat) in out:continue
        info = r.get('w_refusal')
        if not isinstance(info, dict) or 'reason' not in info:raise Refuse(f'{run.name}: {case} step {step}: W_REFUSED without w_refusal.reason')
        tail = [run.by_key.get(('witness', case, s, seat)) for s in range(step, cases[case] + 1)]
        contiguous = all(t is not None and ((t['class'] == 'W_REFUSED' and (t.get('w_refusal') or {}).get('reason') == info['reason'])
                                            or (s == cases[case] and t['class'] == 'TERMINAL_BOUNDARY'))
                         for s, t in zip(range(step, cases[case] + 1), tail))
        out[(case, seat)] = (step, info['reason'], contiguous)
    return out


def check_w_refusals(run, expected, v):
    """Witness refusal events against the frozen expected duplicate-species events, exactly."""
    events = refusal_events(run)
    cases = {c for (s, c, _, _) in run.by_key if s == 'witness'}
    observed = {(c, seat, step, bare_reason(reason)) for (c, seat), (step, reason, _) in events.items()}
    want = {(e['case'], e['owner'], e['first_step'], e['reason']) for e in expected['events'] if e['case'] in cases}
    for e in sorted(observed - want, key=str):v.fail(run.name, 'w_refusals', f'unexpected refusal event {e}')
    for e in sorted(want - observed, key=str):v.fail(run.name, 'w_refusals', f'expected refusal event missing {e}')
    for (c, seat), (step, reason, contiguous) in sorted(events.items()):
        if not contiguous:v.fail(run.name, 'w_refusals', f'{c} owner {seat}: refusal from step {step} is not contiguous with one reason')


def check_admitted_positives(runs, expected, v):
    for e in expected['events']:
        positive = e['admitted_positive']
        clean = [r for r in runs if any(k[1] == positive for k in r.by_key)
                 and not any(k[1] == positive and row['class'] in REFUSAL_CLASSES for k, row in r.by_key.items())]
        if not clean:v.fail('-', 'w_refusals', f'{e["case"]}: admitted positive {positive!r} is not run without refusal')


def check_removed_lines(run, v):
    """The frozen removal list per run kind: per pair (slice and bridge: |debug| only), and per run (a real-wire run
    removes nothing; a witness-only run the witness list; a run with slice pairs |debug| only)."""
    def check(where, kinds, allowed):
        if not isinstance(kinds, dict) or not all(isinstance(n, int) and n >= 0 for n in kinds.values()):
            raise Refuse(f'{run.name}: {where}: removed_line_kinds must be {{kind: count}}')
        for k, n in sorted(kinds.items()):
            if n and k not in allowed:v.fail(run.name, 'removed_lines', f'{where}: {n} removed {k!r} line(s)')
    if 'removed_line_kinds' not in run.meta:raise Refuse(f'{run.name}: run.json lacks removed_line_kinds')
    real_wire = run.meta.get('real_wire', False)
    if type(real_wire) is not bool:raise Refuse(f'{run.name}: run.json real_wire must be a bool')
    bridge = any(k[0] == 'bridge' for k in run.by_key)
    leg = 'real_wire' if real_wire else 'slice' if bridge else 'witness'
    check(f'run ({leg})', run.meta['removed_line_kinds'], REMOVABLE[leg])
    for p in run.pairs:
        if 'removed_line_kinds' not in p:raise Refuse(f'{run.name}: pair {p["pair"]} lacks removed_line_kinds')
        check(f'pair {p["pair"]}', p['removed_line_kinds'], REMOVABLE['real_wire' if real_wire else 'slice'])
        v.count('removed_lines.debug', p['removed_line_kinds'].get('debug', 0))


def check_request_law(run, v):
    """request_law_refused_boundaries is zero per run (run.json) and per pair (pairs.jsonl). On integrated-head runs a
    missing key fails; the pre-fix seat control (kind nseat) has none. No nonzero value has a registered explanation."""
    key = 'request_law_refused_boundaries'
    if run.meta['kind'] == 'nseat' and key not in run.meta:return
    if key not in run.meta:v.fail(run.name, 'request_law', f'run.json lacks {key}');return
    if run.meta[key] != 0:v.fail(run.name, 'request_law', f'{key} = {run.meta[key]!r} for the run')
    for p in run.pairs:
        if key not in p:v.fail(run.name, 'request_law', f'pair {p["pair"]} lacks {key}')
        elif p[key] != 0:v.fail(run.name, 'request_law', f'pair {p["pair"]}: {key} = {p[key]!r}')


def check_witness_coverage(runs, manifest_doc, v):
    """Every witness citation of the frozen manifest (inventory rows' evidence.witness: case, step, reader, token,
    column) must find its row in a run, with cited_cells[reader]['<token>:<kind>:<column>'] at a value other than the
    row's default. Citations of a surface absent from every run given (no bridge rows, no real-wire run) are counted
    as outside this surface, never as covered."""
    present = {'witness': any(k[0] == 'witness' for r in runs for k in r.by_key),
               'bridge': any(k[0] == 'bridge' for r in runs for k in r.by_key),
               'realwire': any(r.meta.get('real_wire') for r in runs)}
    by_case = {}
    for r in runs:
        if r.meta['kind'] not in CLEAN_KINDS:continue
        for (source, case, step, seat), row in r.by_key.items():by_case.setdefault((case, step), []).append(row)
    counts = {}
    for inv in manifest_doc.get('inventory', ()):
        cites = ((inv.get('evidence') or {}).get('witness')) or []
        if not cites:continue
        kind, default = inv.get('kind'), inv.get('default', 0)
        role, recipe = inv.get('role', '?'), inv.get('recipe', '?')
        for c in cites:
            case = c.get('case', '');surface = 'bridge' if case.startswith('pair:') else 'realwire' if case.startswith('realwire:') else 'witness'
            key = f'coverage.{recipe}.{c.get("reader")}.{role}'
            if not present[surface]:
                counts[key + '.outside_surface'] = counts.get(key + '.outside_surface', 0) + 1;continue
            cell = f'{c.get("token")}:{kind}:{c.get("column")}'
            values = [row.get('cited_cells', {}).get(c.get('reader'), {}).get(cell) for row in by_case.get((case, c.get('step')), [])]
            values = [x for x in values if x is not None]
            if not values:
                v.fail('-', 'coverage', f'citation {case} step {c.get("step")} {c.get("reader")} {cell}: no row carries it')
            elif all(x == default for x in values):
                v.fail('-', 'coverage', f'citation {case} step {c.get("step")} {c.get("reader")} {cell}: at its default {default!r}')
            else:counts[key + '.covered'] = counts.get(key + '.covered', 0) + 1
    v.counts.update({k: counts[k] for k in sorted(counts)})


# Frozen inputs of the activation ledger; None until the lead registers each, and until then the verdict cannot pass.
REGISTERED_ROSTER_SHA256 = None
REGISTERED_MANIFEST_SHA256 = None
# The source guard's verdict (guard.json) and its branch table (a2_source_guard_branches.table_document() as JSON).
REGISTERED_GUARD_SHA256 = None
# Node identity (the lead, 18:19Z): every run records node_path (absolute), node_sha256, node_version and arch; the
# version is NODE_VERSION and the binary is the registered one for its architecture; else REFUSE_NODE_IDENTITY.
# The registered Node binaries and the dex root come from ONE registered file (the lead, 18:45Z): the consumed-check
# runtime registration (--consumed-registration, schema pokezero.a2.consumed_registration.v1), bound by
# REGISTERED_REGISTRATION_SHA256, the same value as the consumed check's own constant. No second copy is kept here.
NODE_VERSION = 'v22.22.2'
NODE_ARCHES = ('x86-64', 'arm64')
# Registered by the lead at 19:48Z (plan 04f04bc7, note "Runtime registration"): registration/A2-CONSUMED-REGISTRATION.
# 371eb125.json, the consumed check's own constant. The dex roots and the Node shas are read from that file only.
REGISTERED_REGISTRATION_SHA256 = '371eb125d5f44cdb2839d31f348b527e9a3865e0f1e0bb434bc6894249034210'
REGISTRATION_SCHEMA = 'pokezero.a2.consumed_registration.v1'
# The dex root the Python reader consumed (the lead, 18:28Z): run.json dex_root (the consumption-time record, from P's
# actual dex-cache lookup) = {path, head, compiled_tree_sha256, node_path, node_sha256} must match the registered
# December checkout record and the run's own registered Node, and equal dex_root_configured (the runner's setting) on
# path, head and digest; else REFUSE_DEX_ROOT (hard on qualifying runs, a TRIAL deviation otherwise). The registration
# gives the head, the compiled-tree digest and the per-site checkout paths (so no path is written here): head and digest
# must match exactly and the path must be one of the registered ones.
DEX_ROOT_HEAD = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
# The constructed vocabularies: w_constructed and p_constructed each carry vocabulary_verified: true, vocabulary_sha256
# (rows) and vocabulary_aliases_sha256, equal to each other and to the registered set-source lineage values (rows: the
# lineage's category_vocabulary_sha256; aliases: registered at the freeze), and vocabulary_binding = {verdict: 'ok',
# binding_sha256 == lineage_binding_sha256} (else REFUSE_VOCABULARY_BINDING). Anything else refuses.
# Registered values: ACCEPTANCE-PLAN.md 8a3e0dd2 (note 19:14Z).
REGISTERED_VOCABULARY_SHA256 = '0c91474a53d5e5dfa8c2fcd9591ec920ca9b4390cf9c7729a457fa23b604c1f3'
# Offline W/P replay (the carry-forward ruling, replay contract section 3): a run whose W/P outputs come from offline
# replay (run.json w_p_source: offline_replay, replay: {online_run, receipt_sha256}) is accepted only with the
# registered replay-equality receipt (--replay-receipt, schema REPLAY_SCHEMA) passing for its leg, AND the evaluator's
# own re-derivation from raw evidence against the online run: (a) the coordinate set, (b) W and P observation digests,
# (c) classes, refusals (kind, reason, first step), stickiness and terminal rows, (d) facts records, (e) the owner
# projection (receipt) and each row's transcript check, (f) the stored D row digests. Otherwise REFUSE_REPLAY_EQUALITY.
REGISTERED_REPLAY_RECEIPT_SHA256 = None
REPLAY_SCHEMA = 'pokezero.a2.replay_equality.v1'
REPLAY_CONDITIONS = ('a', 'b', 'c', 'd', 'e', 'f')
TRANSCRIPT_CHECK = ('pass', 'not_applicable')
REGISTERED_VOCABULARY_ALIASES_SHA256 = 'f60a8e74e91ea56c29433164b6e400bc9db5ffc18f765b4883eac8206b6c24a0'
# The lineage's category_vocabulary_binding digest: vocabulary_binding.binding_sha256 must equal it once registered.
REGISTERED_VOCABULARY_BINDING_SHA256 = 'd3eac3f21516f4ad6b860a0bff341e0eab3009c60a292bb40bfd65ab1cebcf91'
REGISTERED_GUARD_BRANCHES_SHA256 = None
GUARD_DIR = 'a2_witnesses/guard'
GUARD_STATUS = ('absent', 'supported')
GUARD_CONTEXT_SUFFIX = {'pressure': '_PRESSURE', 'plain': '_PLAIN', '-': ''}


# Legality receipts (19:12Z): every scenario counted as a legal tag or a legal witness points (a2_status.legality) to a
# receipt (schema LEGALITY_SCHEMA) from the one registered checker (scripts/check_a2_legality.py), in
# --legality-receipts. The checker sha must be the registered one; the scenario's entry (matched by scenario_digest:
# sha256 of the canonical JSON without the top-level a2_status key, which the receipt pointer itself lives in)
# must have every member exact and no problem; its Node must be a registered Node (version and an arch sha from the
# runtime registration) and its set_root a registered dex root. Otherwise REFUSE_LEGALITY_RECEIPT.
# Registered by the lead (note 19:30Z): scripts/check_a2_legality.py at 745b00df. Every other checker sha refuses.
REGISTERED_LEGALITY_CHECKER_SHA256 = 'f8076ba173019d4d01755f06855467851b017b8ce23206ea54d6fb682ad46fee'
# Superseded legality checkers (any length move-set matching replaced them): receipts from these always refuse.
REFUSED_LEGALITY_CHECKER_PREFIXES = ('4b454b5f', '5a63aec4', '6008677a')
LEGALITY_SCHEMA = 'pokezero.a2.legality_receipt.v1'


class Legality:
    def __init__(self, receipts_dir, record, node_shas, v):
        self.record, self.node_shas, self.v, self.done = record, node_shas, v, {}
        self.receipts = {}
        if receipts_dir is not None:
            for f in sorted(Path(receipts_dir).glob('*.json')):self.receipts[f.name] = read_json(f, LEGALITY_SCHEMA)
        if receipts_dir is not None and not self.receipts:raise Refuse(f'--legality-receipts {receipts_dir}: no receipts')
        self.unregistered = []
        if REGISTERED_LEGALITY_CHECKER_SHA256 is None:self.unregistered.append('the legality checker sha256')
        if record is None:self.unregistered.append('the runtime registration (Node and dex roots)')
        for what in self.unregistered:v.fail('-', 'frozen_inputs', f'{what} is not registered yet (legality receipts)')

    def require(self, scenario_path):
        """Refuses REFUSE_LEGALITY_RECEIPT unless the scenario has a passing receipt from the registered checker."""
        path = Path(scenario_path)
        if path in self.done:return
        def refuse(detail):raise Refuse(f'REFUSE_LEGALITY_RECEIPT {path.name}: {detail}')
        scenario = read_json(path)
        ptr = (scenario.get('a2_status') or {}).get('legality')
        m = re.search(r'checker ([0-9a-f]{8})', ptr) if isinstance(ptr, str) else None
        if m is None:refuse('a2_status.legality does not name a checker (\'... checker <sha8>\')')
        # Receipts are found by the scenario's digest, never by a path (a2_status names none).
        sha = scenario_digest(scenario)
        hits = [(rec, e) for rec in self.receipts.values() for e in rec.get('scenarios') or () if e.get('scenario_digest') == sha]
        if len(hits) != 1:refuse(f'{len(hits)} receipt entries match this scenario\'s digest (exactly one is required)')
        rec, e = hits[0]
        if not str(rec.get('checker_sha256') or '').startswith(m.group(1)):
            refuse(f'a2_status names checker {m.group(1)}, the receipt is from {str(rec.get("checker_sha256"))[:8]}')
        if str(rec.get('checker_sha256') or '').startswith(REFUSED_LEGALITY_CHECKER_PREFIXES):
            refuse(f'the receipt is from a superseded checker {rec["checker_sha256"][:8]}')
        if not self.unregistered:
            if rec.get('checker_sha256') != REGISTERED_LEGALITY_CHECKER_SHA256:refuse('the receipt is not from the registered checker')
            if rec.get('node_version') != NODE_VERSION or rec.get('node_sha256') not in set(self.node_shas.values()):
                refuse('the receipt\'s Node is not a registered Node')
            if rec.get('set_root') not in set(self.record['roots'].values()):refuse('the receipt\'s set_root is not a registered dex root')
        if e.get('problems') or not e.get('members') or any(not m.get('matches') or m.get('claimed') not in m['matches'] for m in e['members']):
            refuse(f'not every member is exact ({(e.get("problems") or ["unclaimed member"])[:2]})')
        self.done[path] = True
        self.v.count('legality.receipts')


def scenario_digest(scenario):
    """The legality receipts' scenario binding: sha256 of the canonical JSON without the top-level a2_status key."""
    body = {k: v for k, v in scenario.items() if k != 'a2_status'}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(',', ':'), ensure_ascii=False).encode('utf-8')).hexdigest()


def scenario_file(root, case):
    """The scenario JSON of a witness case key, under the legal scenario root."""
    return Path(root) / case.split('/')[0] / f'{scenario_of(case)}.json'


def legal_guard_tags(root):
    """{(branch, context): [tag + {scenario prefix}]} from the legal owner-stream scenarios' a2_guard_keys."""
    tags = {}
    for d in ('effect_probes', 'pin_gate_scenarios', 'a2_witnesses'):
        for f in sorted((Path(root) / d).glob('*.json')):
            keys = read_json(f).get('a2_guard_keys')
            if keys is None:continue
            for t in keys if isinstance(keys, list) else [None]:
                if not isinstance(t, dict) or any(k not in t for k in ('branch', 'context', 'firing_step', 'side', 'physical', 'move')) \
                        or type(t['firing_step']) is not int or t['side'] not in (0, 1, None) \
                        or not (t['physical'] is None or t['physical'] in range(6)):
                    raise Refuse(f'{f}: a2_guard_keys entries need branch, context, firing_step, side, physical, move')
                case_id = t.get('case_id')
                if case_id is not None and (not isinstance(case_id, str) or not case_id or '/' in case_id):
                    raise Refuse(f'{f}: a2_guard_keys case_id {case_id!r}')
                tags.setdefault((t['branch'], t['context']), []).append(
                    dict(t, prefix=f'{d}/{f.stem}/', case=None if case_id is None else f'{d}/{f.stem}/{case_id}', file=str(f)))
    return tags


def production_anchors(runs, tag, own):
    """Every S-PP anchor at the tag's coordinate in a clean non-custom run with a complete consumed check, compared
    in D, W and P and equal to the simulator in all three, as (run, anchor)."""
    for r in runs:
        cc = r.meta.get('consumed_check')
        if r.meta['kind'] not in CLEAN_KINDS or is_custom(r) or not isinstance(cc, dict) or cc.get('complete') is not True:continue
        for a in r.anchors:
            if ((a['case'] == tag['case'] if tag['case'] else a['case'].startswith(tag['prefix']))
                    and a['anchor'].startswith('S-PP.') and a['status'] == 'ok'
                    and a['step'] >= tag['firing_step'] and (a['observer'] == a['side']) == own
                    and tag['side'] in (None, a['side']) and tag['physical'] in (None, a['physical'])
                    and (tag['move'] is None or a['key'] == f'move:{tag["move"]}')
                    and all(a.get(x) is not None and a[x] == a['expected'] for x in READERS)):
                yield r, a


def _toid(text):
    return ''.join(ch for ch in str(text).split(',')[0].lower() if ch.isalnum())


def case_requests(run, case):
    """{step: (requests, physical_species)} of one case, from the run's persisted boundaries (cached per run)."""
    cache = run.__dict__.setdefault('_requests', {})
    if case not in cache:
        if not run.boundaries_path.is_file():raise Refuse(f'{run.name}: a tagged legal case needs boundaries.jsonl (the shape test)')
        got = {}
        for b in iter_jsonl(run.boundaries_path, BOUNDARY_SCHEMA, ('source', 'case', 'step')):
            if b['case'] == case:got[b['step']] = (b.get('requests'), b.get('physical_species'))
        cache[case] = got
    return cache[case]


def case_battles(run, case):
    """{step: (battle, physical_species)} of one case, from the run's persisted boundaries (cached per run)."""
    cache = run.__dict__.setdefault('_battles', {})
    if case not in cache:
        if not run.boundaries_path.is_file():raise Refuse(f'{run.name}: simulator facts need boundaries.jsonl')
        got = {}
        for b in iter_jsonl(run.boundaries_path, BOUNDARY_SCHEMA, ('source', 'case', 'step')):
            if b['case'] == case:got[b['step']] = (b.get('battle'), b.get('physical_species'))
        cache[case] = got
    return cache[case]


def battle_mon(battle, physical_species, side, physical):
    """The serialized simulator Pokemon dict at (side, stable physical index), or None if absent or ambiguous."""
    sides = (battle or {}).get('sides') if isinstance(battle, dict) else None
    if not isinstance(sides, list) or not (0 <= side < len(sides)):return None
    rows = (sides[side] or {}).get('pokemon') or []
    if not isinstance(physical_species, (list, tuple)) or side >= len(physical_species) or not (0 <= physical < len(physical_species[side])):
        return None
    names = [_toid(x) for x in physical_species[side]]
    want_species = names[physical]
    hits = []
    for raw in rows:
        if not isinstance(raw, dict):continue
        sp = _toid((raw.get('set') or {}).get('species') or raw.get('species') or raw.get('details', ''))
        if raw.get('pzIndex') is not None:
            if int(raw['pzIndex']) == physical and sp == want_species:hits.append(raw)
        elif sp == want_species and names.count(want_species) == 1:
            hits.append(raw)
    return hits[0] if len(hits) == 1 else None


def recording_shaped(run, anchor, firing_step):
    """The ruling's shape test: from firing_step (the first boundary where the PP consequence is visible, inclusive)
    to the anchor's boundary (inclusive), the paying
    member (the anchor's side and physical) is never the requested ACTIVE member of its own side at an ordinary own
    request (not wait, not forceSwitch), so the readers' PP there is their estimate, never a request's. Returns
    (shaped, reason); a species repeated on the side makes the mapping ambiguous and counts as not shaped."""
    side, physical = anchor['side'], anchor['physical']
    reqs = case_requests(run, anchor['case'])
    for step in range(firing_step, anchor['step'] + 1):
        if step not in reqs:return False, f'no persisted boundary at step {step}'
        requests, species = reqs[step]
        req = (requests or [None, None])[side]
        if not isinstance(req, dict) or req.get('wait') or (req.get('forceSwitch') and any(req['forceSwitch'])):continue
        actives = [m for m in ((req.get('side') or {}).get('pokemon') or []) if m.get('active')]
        own = [list(species[side]).index(_toid(m.get('details', ''))) for m in actives if list(species[side]).count(_toid(m.get('details', ''))) == 1]
        if len(own) != len(actives):return False, f'step {step}: an active species is ambiguous on side {side}'
        if physical in own:return False, f'step {step}: the paying member is the requested active member'
    return True, None


def check_guard_coverage(runs, guard, table, scenario_dir, v, legal_root=None, legality=None):
    """REFUSE_ANCHOR_GAP: every SUPPORTED branch x context of the source guard's verdict must have at least one
    D-compared S-PP anchor cell (status ok or fail, a D value present) in its directed witness case at or after the
    scenario's recorded firing step, on the scenario's member and, where the scenario names one, its move. Absent
    combinations need none; any other status refuses the guard itself."""
    branches = {b['name']: b for b in table.get('branches') or ()}
    if not branches:raise Refuse('--guard-branches: no branches')
    legal_tags = legal_guard_tags(legal_root) if legal_root is not None else {}
    stray = sorted(k for k in legal_tags if k[0] not in branches or k[1] not in branches[k[0]].get('contexts', ()))
    if stray:raise Refuse(f'a2_guard_keys name (branch, context) pairs not in the table: {stray[:5]}')
    gaps = []
    listed = sorted((c.get('branch'), c.get('context')) for c in guard.get('combinations') or ())
    table_pairs = sorted((n, c) for n, b in branches.items() for c in b.get('contexts', ()))
    if listed != table_pairs:
        raise Refuse(f'guard: the verdict\'s combinations are not exactly the table\'s (branch, context) pairs: missing '
                     f'{sorted(set(table_pairs) - set(listed))[:5]}, extra {sorted(set(listed) - set(table_pairs))[:5]}')
    for combo in guard.get('combinations') or ():
        name, ctx, status = combo.get('branch'), combo.get('context'), combo.get('status')
        if status not in GUARD_STATUS:raise Refuse(f'guard: {name}/{ctx} has status {status!r}')
        b = branches.get(name)
        if b is None or ctx not in b.get('contexts', ()):raise Refuse(f'guard: {name}/{ctx} is not in the branch table')
        v.count(f'guard.{status}')
        if status == 'absent':continue
        template = b['templates'][b['contexts'].index(ctx)]
        path = Path(scenario_dir) / f'{template}.json'
        if not path.exists():raise Refuse(f'guard: {name}/{ctx}: no directed witness {path}')
        g = read_json(path).get('a2_guard')
        if not isinstance(g, dict):raise Refuse(f'{path}: no a2_guard object')
        # pressure / plain require the _PRESSURE / _PLAIN suffix on the table's template; every other context ('-' or a
        # sub-branch context such as 'burn') adds none, so its file is the table's template as named.
        if g.get('branch') != name or g.get('context') != ctx or not template.endswith(GUARD_CONTEXT_SUFFIX.get(ctx, '')):
            raise Refuse(f'{path}: a2_guard {g.get("branch")}/{g.get("context")} does not name {name}/{ctx} with its suffix')
        missing = [k for k in ('firing_step', 'side', 'physical', 'move') if k not in g]
        if missing or type(g['firing_step']) is not int or g['side'] not in (0, 1, None) or \
                not (g['physical'] is None or g['physical'] in range(6)) or not (g['move'] is None or isinstance(g['move'], str)):
            raise Refuse(f'{path}: a2_guard needs firing_step, side, physical and move (each null where not named)')
        member = dict(side=g['side'], physical=g['physical']);g = dict(g, fires_at_step=g['firing_step'])
        # The branch's consequence: whose PP it charges (OURS: the observer's own member) and, when fixed, which move.
        cons = b.get('consequence')
        if not isinstance(cons, dict) or cons.get('role') not in ('OURS', 'FOE'):
            raise Refuse(f'--guard-branches: {name} has no consequence {{role: OURS|FOE, move}}')
        if cons.get('move') is not None and g['move'] != cons['move']:
            raise Refuse(f'{path}: a2_guard move {g["move"]!r} is not the branch consequence move {cons["move"]!r}')
        own = cons['role'] == 'OURS'
        if legal_root is not None:
            # R1-reduced (plan 3f1a12be): the recorded fixture above, plus a legal owner-stream coordinate tagged with
            # this (branch, context) where D, W and P own PP are all compared and equal the simulator in a clean
            # non-custom production run. Every tag is verified; an unverified tag fails.
            found = []
            for tag in legal_tags.get((name, ctx), ()):
                legality.require(tag['file'])
                if tag['case'] and not any(k[1] == tag['case'] for r in runs for k in r.by_key):
                    raise Refuse(f'{tag["file"]}: a2_guard_keys case_id names {tag["case"]}, which no run holds')
                hits = list(production_anchors(runs, tag, own))
                if not hits:
                    v.fail('-', 'guard_tags', f'{tag["file"]}: tag {name}/{ctx} at step >= {tag["firing_step"]} has no D/W/P PP comparison equal to the simulator')
                    continue
                shapes = [recording_shaped(r, a, tag['firing_step']) for r, a in hits]
                if any(ok for ok, _ in shapes):found.append(tag);v.count('guard.tags.shaped')
                else:
                    v.count('guard.tags.non_shaped')   # reported, never counted, not a failure on its own
                    v.counts.setdefault('guard.non_shaped', []).append(f'{Path(tag["file"]).name} {name}/{ctx}: {shapes[0][1]}')
            if found:v.count('guard.covered')
            else:gaps.append(f'{name}/{ctx}')
            continue
        prefix = f'{GUARD_DIR}/{template}/'
        hit = any(a['case'].startswith(prefix) and a['anchor'].startswith('S-PP.') and a['status'] in ('ok', 'fail')
                  and a.get('D') is not None and a['step'] >= g['fires_at_step']
                  and (a['observer'] == a['side']) == own and member['side'] in (None, a['side']) and member['physical'] in (None, a['physical'])
                  and (g['move'] is None or a['key'] == f'move:{g["move"]}')
                  for r in runs if r.meta['kind'] in CLEAN_KINDS + D_ONLY_KINDS for a in r.anchors)
        if hit:v.count('guard.covered')
        else:gaps.append(f'{name}/{ctx}')
    if gaps:raise Refuse('REFUSE_ANCHOR_GAP ' + ', '.join(gaps))
TOKENS, WIDTH = 29, {'numeric': 132, 'categorical': 41}


def check_frozen(label, got, v):
    """A frozen input against its registered sha256: unregistered fails the verdict, a different file refuses."""
    want = {'roster': REGISTERED_ROSTER_SHA256, 'manifest': REGISTERED_MANIFEST_SHA256, 'guard': REGISTERED_GUARD_SHA256,
            'guard_branches': REGISTERED_GUARD_BRANCHES_SHA256}[label]
    if want is None:v.fail('-', 'frozen_inputs', f'the {label} sha256 is not registered yet')
    elif got != want:raise Refuse(f'--{label} sha256 {got[:8]} is not the registered {want[:8]}')


def activation_ledger(runs, roster, manifest_mod, manifest_path, v, out_path=None):
    """Merge the runs' first_activation ledgers in roster order into each registered cell's first (run, case, step,
    reader); write coverage.json; fail any registered cell neither activated nor justified, and any witness citation
    earlier in roster order than its cell's first activation."""
    names = [r['name'] for r in roster['runs']]
    by_name = {r.name: r for r in runs}
    if set(names) != set(by_name):raise Refuse(f'the roster names {sorted(names)} but the runs given are {sorted(by_name)}')
    first = {}
    for order, name in enumerate(names):
        ledger = by_name[name].meta.get('first_activation')
        if not isinstance(ledger, dict):raise Refuse(f'{name}: run.json lacks first_activation')
        d_only = by_name[name].meta['kind'] in D_ONLY_KINDS
        for cell, at in ledger.items():
            if d_only and not cell.startswith('D|'):continue              # never evidence for a W or P cell
            if is_custom(by_name[name]) and cell.startswith('W|'):continue  # lower construction: never production W
            if cell not in first:first[cell] = dict(run=name, order=order, case=at[0], step=at[1])
    manifest = manifest_mod.load(manifest_path)
    justify = getattr(manifest, 'justification', None)
    blocked, counts = [], {}
    for reader in READERS:
        for token in range(TOKENS):
            for kind, width in WIDTH.items():
                for column in range(width):
                    if not manifest.writes_token(token, kind, column, reader):continue
                    cell = f'{reader}|{token}:{kind}:{column}'
                    if cell in first:state = 'activated'
                    elif justify is not None and justify(token, kind, column, reader):state = 'justified'
                    else:state = 'blocked';blocked.append(cell)
                    counts[f'activation.{reader}.{state}'] = counts.get(f'activation.{reader}.{state}', 0) + 1
    for cell in blocked[:50]:v.fail('-', 'activation', f'{cell}: neither activated nor justified')
    if len(blocked) > 50:v.fail('-', 'activation', f'{len(blocked) - 50} more blocked cells')
    v.counts.update(dict(sorted(counts.items())))
    coverage = dict(schema='pokezero.a2.coverage.v1', roster=names, first=first, blocked=blocked)
    if out_path:Path(out_path).write_text(canonical(coverage) + '\n')
    # The manifest's own post-run check: every planned-witness cell shows an observed first activation.
    observed = getattr(manifest_mod, 'check_observed_coverage', None)
    if observed is not None:
        activations = []
        for cell, at in sorted(first.items()):
            reader, rest = cell.split('|', 1);token, kind, column = rest.split(':')
            activations.append(dict(case=at['case'], step=at['step'], reader=reader, token=int(token), kind=kind,
                                    column=int(column)))
        try:elsewhere = observed(manifest, activations)
        except ValueError as exc:v.fail('-', 'activation', f'a2_manifest.check_observed_coverage: {exc}')
        else:v.counts['activation.planned_witness_not_at_own_boundary'] = len(elsewhere or [])
    return first


def check_state_edits(run, v):
    """A D-only guard run: the engine-against-simulator state check after each edit ran and passed, else refuse."""
    n, bad = run.meta.get('state_edit_checks'), run.meta.get('state_edit_failures')
    if type(n) is not int or n < 1 or bad != 0:
        raise Refuse(f'{run.name}: a guard_d_only run needs state_edit_checks >= 1 and state_edit_failures == 0 '
                     f'(got {n!r}, {bad!r})')
    v.count(f'state_edit_checks.{run.name}', n)


def check_pp_validity(run, manifest, v, readers=None):
    """A missing PP validity fails wherever the manifest writes OPP_MOVE_PP_VALID_OFFSET for that role and reader."""
    for (source, case, step), facts in sorted(run.fact_at.items()):
        for reader in readers or READERS:
            for obs in facts[reader]:
                for role, group in (('own', obs.get('own')), ('opponent', obs.get('opponent'))):
                    if not manifest.writes(role, 'numeric', 'OPP_MOVE_PP_VALID_OFFSET', reader):continue
                    for mon in group or []:
                        if not isinstance(mon, dict):continue
                        valid = mon.get('pp_valid_cols') or []
                        if len(valid) < len(mon.get('moves') or []) or any(x is None for x in valid):
                            v.fail(run.name, 'pp_validity', f'{case} step {step}: {reader} {role} physical {mon.get("physical")} lacks PP validity')


def check_no_conflicts(run, v):
    """A clean run shows no pin conflict in any reader on any witness: the disjoint-pin injection runs only in its own
    control run."""
    for (source, case, step), readers in sorted(run.fact_at.items()):
        for reader in READERS:
            for obs in readers[reader]:
                for mon in (obs.get('opponent') or []) + (obs.get('own') or []):
                    if isinstance(mon, dict) and mon.get('belief_conflicts'):
                        v.fail(run.name, 'conflicts', f'{case} step {step}: {reader} shows {mon["belief_conflicts"]} pin conflict(s)')


def load_applicability(path, entry='enumerate_cells'):
    """A frozen helper module (the applicability predicates, the manifest helper), loaded by path; refused unless it
    imports only the stdlib and a2_records, and exposes `entry`."""
    path = Path(path)
    if not path.is_file():raise Refuse(f'missing {path}')
    tree = ast.parse(path.read_text(), str(path))
    allowed = set(sys.stdlib_module_names) | {'gpu_engine', 'gpu_engine.a2_records', '__future__'}
    for node in ast.walk(tree):
        names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
            [node.module or ''] if isinstance(node, ast.ImportFrom) else []
        for n in names:
            if n not in allowed and n.split('.')[0] not in sys.stdlib_module_names:
                raise Refuse(f'{path}: imports {n!r}; the predicates must not import a reader')
    spec = importlib.util.spec_from_file_location(f'a2_frozen_{path.stem}', path)
    module = importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    if not callable(getattr(module, entry, None)):raise Refuse(f'{path}: no {entry}()')
    return module, hashlib.sha256(path.read_bytes()).hexdigest()


# The registered applicability predicates (gpu_engine/a2_applicability.py at 79d1619d, registered 19:41Z): any other
# file refuses. Called as enumerate_cells(boundary, capabilities, own_pp_readers_from(manifest)).
REGISTERED_APPLICABILITY_SHA256_PREFIX = '0364a3f83cf44b15525a247708a38b00f1ea10806fe52b8c45a6af4e220b9036'   # lead note 19:41Z (79d1619d)
CELL_KEY = ('source', 'case', 'step', 'observer', 'side', 'physical', 'anchor', 'key', 'reader', 'status', 'reason')
SET_EQUAL = ('excluded', 'omitted') + CLASSIFIED


def check_unanchored(run, module, capabilities, v, own_pp_readers=()):
    enumerated, denominators = set(), {}
    for b in iter_jsonl(run.boundaries_path, BOUNDARY_SCHEMA, ('source', 'case', 'step')):
        for cell in module.enumerate_cells(b, capabilities, own_pp_readers):
            missing = [f for f in CELL_KEY if f not in cell and f not in ('source', 'case', 'step')]
            if missing:raise Refuse(f'enumerate_cells returned a cell without {missing}')
            if cell['status'] not in SET_EQUAL:raise Refuse(f'enumerate_cells: status {cell["status"]!r}')
            enumerated.add(tuple({**cell, 'source': b['source'], 'case': b['case'], 'step': b['step']}[f] for f in CELL_KEY))
    reported = set()
    for a in run.anchors:
        role = 'own' if a['observer'] == a['side'] else 'opponent'
        for reader in READERS:
            denominators[(reader, role)] = denominators.get((reader, role), 0) + 1
        if a['status'] not in SET_EQUAL:continue
        readers = a.get('readers') or list(READERS)
        for reader in readers:reported.add(tuple({**a, 'reader': reader}[f] for f in CELL_KEY))
    for cell in sorted(reported - enumerated):v.fail(run.name, 'classified', f'reported but not enumerated: {cell}')
    for cell in sorted(enumerated - reported):v.fail(run.name, 'classified', f'enumerated but not reported: {cell}')
    by = {}
    for cell in enumerated:
        reader, role, reason = cell[8], ('own' if cell[3] == cell[4] else 'opponent'), f'{cell[9]}.{cell[10]}'
        by[(reader, role, reason)] = by.get((reader, role, reason), 0) + 1
    for (reader, role, reason), n in sorted(by.items()):
        v.counts[f'classified.{reader}.{role}.{reason}'] = f'{n}/{denominators.get((reader, role), 0)}'


def _family_values(run, family):
    """Per boundary cell, the three readers' values for the family's anchors (to show they agree)."""
    agree, disagree = 0, []
    for a in run.anchors:
        if ANCHOR_FAMILY[a['anchor'].split('.')[0]] != family or a['status'] == 'excluded':continue
        if a['D'] == a['W'] == a['P']:agree += 1
        else:disagree.append(f'{a["case"]} step {a["step"]} {a["anchor"]} {a["key"]}')
    return agree, disagree


def stage1_diffs(row):
    """The Stage 1 differing field names of a row, as a sorted set (row['stage1']['diffs'], emission order ignored)."""
    stage1 = row.get('stage1')
    diffs = stage1.get('diffs') if isinstance(stage1, dict) else row.get('diffs')
    return sorted(set(diffs or []))


def _hex64(x):
    return isinstance(x, str) and len(x) == 64 and all(c in '0123456789abcdef' for c in x)


def _fires(run, case, step, kind, expects, collector, capabilities, universe, plan_sha256):
    """The steps of `case` at which the control's registered fault is detected: an S-PP anchor fail (overlay), an
    OWNERSHIP_DIFF row (seat control), an authored-fact failure (before-fix extraction)."""
    if kind == 'overlay':
        return {a['step'] for a in run.anchors if a['case'] == case and a['anchor'].startswith('S-PP.') and a['status'] == 'fail'}
    if kind == 'nseat':
        return {k[2] for k, r in run.by_key.items() if k[0] == 'witness' and k[1] == case and r['class'] == 'OWNERSHIP_DIFF'}
    probe = Verdict()
    check_authored(run, [e for e in expects if f"{e['dir']}/{e['scenario']}/{e['case_id']}" == case], collector,
                   capabilities, probe, universe, plan_sha256)
    return {int(f['detail'].split(' step ', 1)[1].split(' ', 1)[0]) for f in probe.failures
            if f['check'] == 'authored' and f['detail'].startswith(f'{case} step ')}


def registration_values(doc):
    """(dex record, {arch: node sha256}) from the runtime registration (the consumed check's schema): dex {roots {cluster:
    path}, head, compiled_tree_sha256, content_sha256}; node {version, paths {cluster: path}, arch {arch: {sha256,
    build_sha256, build}}}. The consumed root must be exactly one of dex.roots, which names the cluster; that cluster's
    node path is then every reader's Node, and the run's arch gives its sha256."""
    dex, node = doc.get('dex') or {}, doc.get('node') or {}
    roots, paths, arch = dex.get('roots'), node.get('paths'), node.get('arch')
    if dex.get('head') != DEX_ROOT_HEAD or not _hex64(dex.get('compiled_tree_sha256')) or not isinstance(roots, dict) or not roots \
            or not all(isinstance(x, str) and x.startswith('/') for x in roots.values()) or len(set(roots.values())) != len(roots):
        raise Refuse('--consumed-registration: dex {roots {cluster: absolute path}, head, compiled_tree_sha256} required')
    if node.get('version') != NODE_VERSION or not isinstance(paths, dict) or not isinstance(arch, dict) \
            or not all(isinstance(x, str) and x.startswith('/') for x in paths.values()) \
            or not all(a in NODE_ARCHES and isinstance(n, dict) and _hex64(n.get('sha256')) for a, n in arch.items()):
        raise Refuse(f'--consumed-registration: node {{version {NODE_VERSION}, paths {{cluster: path}}, arch {{arch: {{sha256}}}}}} required')
    record = dict(head=dex['head'], compiled_tree_sha256=dex['compiled_tree_sha256'], roots=dict(roots), node_paths=dict(paths))
    return record, {a: n['sha256'] for a, n in arch.items()}


def check_node_identity(runs, v, node_shas=None):
    """On a run marked qualifying (run.json qualifying: true) any node identity problem refuses. On a TRIAL run it is a
    labelled deviation (check trial_deviation), so the other checks still report."""
    for run in runs:
        m = run.meta;arch = m.get('arch');qualifying = m.get('qualifying') is True
        def problem(detail, unregistered=False):
            if qualifying and not unregistered:raise Refuse(f'REFUSE_NODE_IDENTITY {run.name}: {detail}')
            v.fail(run.name, 'frozen_inputs' if qualifying else 'trial_deviation', f'REFUSE_NODE_IDENTITY: {detail}')
        if not (isinstance(m.get('node_path'), str) and m['node_path'].startswith('/')) or not _hex64(m.get('node_sha256')) \
                or m.get('node_version') != NODE_VERSION or arch not in NODE_ARCHES:
            problem(f'needs node_path (absolute), node_sha256, node_version {NODE_VERSION} and arch in {list(NODE_ARCHES)}');continue
        want = None if node_shas is None else node_shas.get(arch)
        if node_shas is None:problem('the runtime registration is not given or not registered yet', unregistered=True)
        elif want is None:problem(f'the registration has no {arch} Node')
        elif m['node_sha256'] != want:problem(f'node {m["node_sha256"][:12]} is not the registered {arch} {want[:12]}')
        v.count(f'node.{arch}')


def check_dex_root(runs, v, record=None):
    for run in runs:
        m = run.meta;qualifying = m.get('qualifying') is True
        seen = []
        for reader in ('w_constructed', 'p_constructed'):
            c = m.get(reader)
            if not isinstance(c, dict) or c.get('vocabulary_verified') is not True:
                raise Refuse(f'{run.name}: {reader}.vocabulary_verified must be true against the lineage\'s registered digest')
            pair = (c.get('vocabulary_sha256'), c.get('vocabulary_aliases_sha256'))
            if not all(_hex64(x) for x in pair):raise Refuse(f'{run.name}: {reader} needs vocabulary_sha256 and vocabulary_aliases_sha256')
            for got, want, what in ((pair[0], REGISTERED_VOCABULARY_SHA256, 'vocabulary_sha256'),
                                    (pair[1], REGISTERED_VOCABULARY_ALIASES_SHA256, 'vocabulary_aliases_sha256')):
                if want is None:v.fail(run.name, 'frozen_inputs' if qualifying else 'trial_deviation', f'the {what} is not registered yet')
                elif got != want:raise Refuse(f'{run.name}: {reader}.{what} {got[:12]} is not the registered {want[:12]}')
            vb = c.get('vocabulary_binding')
            if not isinstance(vb, dict) or vb.get('verdict') != 'ok' or not _hex64(vb.get('binding_sha256')) \
                    or vb.get('binding_sha256') != vb.get('lineage_binding_sha256'):
                raise Refuse(f'REFUSE_VOCABULARY_BINDING {run.name}: {reader}.vocabulary_binding must be verdict ok with '
                             f'binding_sha256 == lineage_binding_sha256 (got {canonical(vb)[:200]})')
            if REGISTERED_VOCABULARY_BINDING_SHA256 is None:
                v.fail(run.name, 'frozen_inputs' if qualifying else 'trial_deviation', 'the vocabulary binding sha256 is not registered yet')
            elif vb['binding_sha256'] != REGISTERED_VOCABULARY_BINDING_SHA256:
                raise Refuse(f'REFUSE_VOCABULARY_BINDING {run.name}: {reader} binding is not the registered lineage binding')
            seen.append(pair + (vb['binding_sha256'],))
        if seen[0] != seen[1]:raise Refuse(f'{run.name}: w_constructed and p_constructed vocabularies differ')
        def problem(detail, unregistered=False):
            if qualifying and not unregistered:raise Refuse(f'REFUSE_DEX_ROOT {run.name}: {detail}')
            v.fail(run.name, 'frozen_inputs' if qualifying else 'trial_deviation', f'REFUSE_DEX_ROOT: {detail}')
        d = m.get('dex_root')
        keys = ('path', 'head', 'compiled_tree_sha256', 'node_path', 'node_sha256')
        if not isinstance(d, dict) or any(not isinstance(d.get(k), str) or not d[k] for k in keys) \
                or not d['path'].startswith('/') or d['head'] != DEX_ROOT_HEAD \
                or not _hex64(d['compiled_tree_sha256']) or not _hex64(d['node_sha256']):
            problem(f'dex_root needs {list(keys)} (absolute path, head {DEX_ROOT_HEAD[:8]}, 64-hex digests)');continue
        if (d['node_path'], d['node_sha256']) != (m.get('node_path'), m.get('node_sha256')):
            problem('the dex root\'s Node is not the run\'s registered Node')
        conf = m.get('dex_root_configured')
        if not isinstance(conf, dict) or any(conf.get(k) != d[k] for k in ('path', 'head', 'compiled_tree_sha256')):
            problem('the consumed dex root differs from dex_root_configured (path, head, digest)')
        if record is None:problem('the runtime registration is not given or not registered yet', unregistered=True)
        else:
            off = [k for k in ('head', 'compiled_tree_sha256') if d[k] != record[k]]
            clusters = [c for c, path in record['roots'].items() if path == d['path']]
            if len(clusters) != 1:off.append('path (not exactly one registered root)')
            elif record['node_paths'].get(clusters[0]) != d['node_path']:
                problem(f'the Node at {d["node_path"]} is not the registered {clusters[0]} Node');continue
            if off:problem(f'dex_root {off} differ from the registered December checkout')
            else:v.count(f'dex_root.cluster.{clusters[0]}')
        v.count('dex_root.checked')


def _file_sha(directory, stem):
    return hashlib.sha256(jsonl_path(directory, stem).read_bytes()).hexdigest()


def _sticky(rows, field):
    """{(source, case, seat): (first refusing step, reason)} for a refusal field, refusing unless it runs to the end."""
    out, by = {}, {}
    for (src, case, step, seat), r in rows.items():by.setdefault((src, case, seat), []).append((step, r))
    for k, seq in by.items():
        seq.sort(key=lambda x: x[0])
        first = next((i for i, (_, r) in enumerate(seq) if r.get(field)), None)
        if first is None:continue
        tail = seq[first:]
        if not all(r.get(field) or r['class'] == 'TERMINAL_BOUNDARY' for _, r in tail):out[k] = 'not sticky'
        else:out[k] = (tail[0][0], canonical(tail[0][1].get(field)))
    return out


def check_replay_equality(runs, receipt, receipt_sha, v):
    by_name = {r.name: r for r in runs}
    legs = {} if receipt is None else {leg.get('run'): leg for leg in receipt.get('legs') or ()}
    for run in runs:
        src = run.meta.get('w_p_source', 'online')
        if src == 'online':continue
        def refuse(cond, detail):raise Refuse(f'REFUSE_REPLAY_EQUALITY {run.name}: ({cond}) {detail}')
        if src != 'offline_replay':raise Refuse(f'{run.name}: w_p_source {src!r}')
        rp = run.meta.get('replay')
        if not isinstance(rp, dict):refuse('-', 'no replay binding')
        if receipt is None:refuse('-', 'no registered replay-equality receipt')
        if rp.get('receipt_sha256') != receipt_sha:refuse('-', 'the run names another receipt')
        online = by_name.get(rp.get('online_run'))
        if online is None or online.meta.get('w_p_source', 'online') != 'online':refuse('-', 'no online counterpart run')
        leg = legs.get(run.name)
        if leg is None:refuse('-', 'the receipt has no leg for this run')
        if leg.get('replay_tool_sha256', receipt.get('replay_tool_sha256')) != receipt.get('replay_tool_sha256'):
            refuse('-', 'the leg\'s replay tool is not the receipt\'s')
        used = leg.get('d_row_digests_used_online')
        if not isinstance(used, list) or set(used) != {r.get('d_row_sha256') for r in online.by_key.values()}:
            refuse('f', 'd_row_digests_used_online is not the online run\'s d_row_sha256 set')
        conds = leg.get('conditions') or {}
        bad = [c for c in REPLAY_CONDITIONS if conds.get(c) != 'pass']
        if bad:refuse(','.join(bad), 'the receipt does not pass')
        for side, r in (('online', online), ('offline', run)):
            for stem in ('rows', 'facts'):
                if leg.get(f'{side}_{stem}_sha256') != _file_sha(r.dir, stem):
                    refuse('-', f'the receipt\'s {side} {stem} sha is not the file given')
        # (a) the coordinate set
        if set(run.by_key) != set(online.by_key):
            refuse('a', f'coordinates differ: {len(set(run.by_key) ^ set(online.by_key))} not in both')
        if leg.get('coordinates_online') != len(online.by_key) or leg.get('coordinates_offline') != len(run.by_key):
            refuse('a', 'the receipt\'s coordinate counts are not the rows given')
        for k in sorted(run.by_key):
            mine, theirs = run.by_key[k], online.by_key[k]
            # (b) observations, byte for byte (digests over all 29 tokens, masks and tail)
            for f in ('w_obs_sha256', 'p_obs_sha256'):
                if mine.get(f) != theirs.get(f) or (mine['class'] == 'COMPARED' and not _hex64(mine.get(f))):
                    refuse('b', f'{k}: {f} differs or is missing')
            # (c) class and refusals
            for f in ('class', 'w_refusal', 'p_refusal'):
                if mine.get(f) != theirs.get(f):refuse('c', f'{k}: {f} differs')
            # (e) the transcript check, mandatory wherever applicable
            if mine.get('transcript_check') not in TRANSCRIPT_CHECK:refuse('e', f'{k}: transcript_check {mine.get("transcript_check")!r}')
            # (f) the stored D rows
            if not _hex64(mine.get('d_row_sha256')) or mine.get('d_row_sha256') != theirs.get('d_row_sha256'):
                refuse('f', f'{k}: d_row_sha256 differs or is missing')
        for field in ('w_refusal', 'p_refusal'):
            if _sticky(run.by_key, field) != _sticky(online.by_key, field):refuse('c', f'{field} stickiness differs')
        # (d) facts
        if run.fact_at != online.fact_at:refuse('d', 'facts records differ')
        # (e) the owner projection, re-derived from the raw simulator log by the replay tool
        proj = leg.get('projection') or {}
        if proj.get('log_vs_online') is not True or proj.get('log_vs_streams') is not True or proj.get('steps') != len(run.by_key):
            refuse('e', 'the owner projection check does not cover every coordinate')
        v.count(f'replay_equality.{run.name}', len(run.by_key))


# The law-3 prior (Captain ruling, 18:42Z): a December law-3 result is valid only from a tree containing the commit
# that redirects k1_prior to the lineage prior; the runner records the ancestry check as run.json contains_aea3a15f3.
LAW3_PRIOR_COMMIT = 'aea3a15f3'
# Superseded trees (force-updated away): a run whose source_tree is one of these is non-current and refuses.
SUPERSEDED_TREES = ('8a494383',)
# Custom-set witnesses (the witness-constructor ruling, 18:48Z). A custom-set witness run (run.json pw_skipped_cells
# present) qualifies only with: the registered two-construction W equivalence receipt passing (--w-equivalence-receipt,
# schema W_EQUIVALENCE_SCHEMA, verdict PASS); a witness-mode consumed check; and a process-isolation record
# (run.json process_isolation = {isolated: true, shared: []}: no registry or cache shared with declared runs). Its W
# cells are lower-construction evidence, never production admission, so its first activations count for D and P only.
REGISTERED_W_EQUIVALENCE_SHA256 = None
W_EQUIVALENCE_SCHEMA = 'pokezero.a2.w_equivalence.v1'
# Its scope: legs [{case | pair, boundaries_compared, verdict}] covering every randbat-legal witness case the runs
# hold and all 40 slice pairs, each PASS with boundaries compared.
# Branch legal coverage (the lead, 18:50Z: the custom-only list is EMPTY): a registered file
# (--branch-legal-coverage, schema BRANCH_COVERAGE_SCHEMA: {census_sha256, branches [{branch, status legal|absent,
# cases, census_ref}]}); every branch is absent with a census_ref, or has a legal case that ran clean in the runs.
REGISTERED_BRANCH_COVERAGE_SHA256 = None
BRANCH_COVERAGE_SCHEMA = 'pokezero.a2.branch_legal_coverage.v1'


def is_custom(run):
    return run.meta.get('pw_skipped_cells') is not None
# Defence in depth: run.json law_prior_consumed_sha256 (the prior W's fold and D's law tables actually read, from the
# consumed-object check) must equal the registered lineage K1 prior on law-3 runs. Unregistered fails (or is a TRIAL
# deviation); a different value refuses.
REGISTERED_LAW_PRIOR_SHA256 = '50831535aea4028b7323da4fe8c2de1e3d4b795f30b9a434e70ac3763a05183a'   # plan 8a3e0dd2
LAW_PRIOR_SHA256_PREFIX = '50831535'
# The independent consumed-object check (carry-forward ruling, answer 3): run.json consumed_check = {segments:
# {bridge|witness: {expected_items, expected_count, checked_count, missing, p_owners_expected, p_owners_checked,
# sealed, rechecks, refusal}}, complete, development_only?}. A qualifying run needs complete: true and, for every segment
# its rows use, checked == the stated list, every P owner checked and no refusal; otherwise REFUSE_CONSUMED_INCOMPLETE. A
# development_only check is never qualifying. On a TRIAL run any shortfall is a labelled trial_deviation.


def check_consumed(runs, v):
    for run in runs:
        m = run.meta;qualifying = m.get('qualifying') is True;c = m.get('consumed_check')
        problems = []
        if c == 'NOT_RUN' or (isinstance(c, dict) and c.get('status') == 'NOT_RUN'):
            problems.append('NOT_RUN (--no-consumed-check) is development only')
        elif not isinstance(c, dict):problems.append('no consumed_check')
        else:
            if c.get('development_only') and not problems:problems.append('development_only (--no-consumed-check) is never qualifying')
            if c.get('complete') is not True:problems.append('complete is not true')
            if c.get('mode') == 'mixed':problems.append('mode mixed: declared and witness objects in one process fail isolation')
            segs = c.get('segments') if isinstance(c.get('segments'), dict) else {}
            used = {'bridge' if r['source'] == 'bridge' else 'witness' for r in run.rows}
            for seg in sorted(used):
                g = segs.get(seg)
                if not isinstance(g, dict):problems.append(f'no {seg} segment');continue
                items = g.get('expected_items')
                if not isinstance(items, list) or g.get('expected_count') != len(items) or g.get('checked_count') != len(items):
                    problems.append(f'{seg}: checked {g.get("checked_count")!r} of the stated {g.get("expected_count")!r}')
                if g.get('missing'):problems.append(f'{seg}: missing {g["missing"][:5]}')
                if type(g.get('p_owners_expected')) is not int or g.get('p_owners_checked') != g.get('p_owners_expected'):
                    problems.append(f'{seg}: P owners checked {g.get("p_owners_checked")!r} of {g.get("p_owners_expected")!r}')
                if g.get('refusal'):problems.append(f'{seg}: refusal {canonical(g["refusal"])[:120]}')
        for p in problems:
            if qualifying:raise Refuse(f'REFUSE_CONSUMED_INCOMPLETE {run.name}: {p}')
            v.fail(run.name, 'trial_deviation', f'REFUSE_CONSUMED_INCOMPLETE: {p}')
        if not problems:v.count('consumed_check.complete')


def legal_witness_cases(runs):
    return {k[1] for r in runs if not is_custom(r) and r.meta['kind'] not in D_ONLY_KINDS for k in r.by_key if k[0] == 'witness'}


def w_equivalence_scope(doc, runs, slice_pairs):
    """The receipt's legs against the required scope; a list of problems (empty when it covers everything, all PASS)."""
    legs = doc.get('legs')
    if not isinstance(legs, list):return ['no legs']
    done, problems = set(), []
    for leg in legs:
        key = leg.get('case') if leg.get('case') is not None else f'pair:{leg.get("pair")}'
        if leg.get('verdict') != 'PASS' or not (type(leg.get('boundaries_compared')) is int and leg['boundaries_compared'] > 0):
            problems.append(f'leg {key} is not PASS with boundaries compared')
        done.add(key)
    need = legal_witness_cases(runs) | {f'pair:{p}' for p in slice_pairs}
    if need - done:problems.append(f'legs do not cover {sorted(need - done)[:5]} ({len(need - done)} missing)')
    cov = doc.get('coverage') if isinstance(doc.get('coverage'), dict) else {}
    if cov.get('missing') != [] or cov.get('extra') != []:problems.append(f'coverage missing/extra not empty ({canonical(cov)[:160]})')
    if doc.get('differing_coordinates') != 0:problems.append(f'differing_coordinates {doc.get("differing_coordinates")!r}')
    for leg in legs:
        if leg.get('differing_coordinates', 0) != 0:problems.append(f'leg {leg.get("case") or leg.get("pair")}: differing coordinates')
    sb = doc.get('source_binding')
    if sb != 'DECLARED':problems.append(f'source_binding is not declared ({canonical(sb)[:80]})')
    return problems


def check_branch_legal_coverage(runs, doc, v, legal_root=None, legality=None):
    clean_cases = set()
    for r in runs:
        if r.meta['kind'] not in CLEAN_KINDS or is_custom(r):continue
        by_case = {}
        for k, row in r.by_key.items():
            if k[0] == 'witness':by_case.setdefault(k[1], []).append(row)
        clean_cases |= {c for c, rows in by_case.items()
                        if not any(x['class'] in REFUSAL_CLASSES or x['class'] == 'OWNERSHIP_DIFF' for x in rows)}
    branches = doc.get('branches')
    if not _hex64(doc.get('census_sha256')) or not isinstance(branches, list) or not branches:
        raise Refuse('--branch-legal-coverage: census_sha256 and branches required')
    for b in branches:
        name, status = b.get('branch'), b.get('status')
        if status == 'absent':
            if not b.get('census_ref'):v.fail('-', 'branch_coverage', f'{name}: absent without a census_ref')
            v.count('branch_coverage.absent')
        elif status == 'legal':
            cases = b.get('cases') or []
            for c in cases:legality.require(scenario_file(legal_root, c))
            if not any(c in clean_cases for c in cases):v.fail('-', 'branch_coverage', f'{name}: no legal case ran clean ({cases[:3]})')
            else:v.count('branch_coverage.legal')
        else:raise Refuse(f'--branch-legal-coverage: {name} status {status!r} (legal | absent; the custom-only list is empty)')


def check_custom_witnesses(runs, v, w_equivalence_ok):
    for run in runs:
        if not is_custom(run):continue
        qualifying = run.meta.get('qualifying') is True;problems = []
        if not w_equivalence_ok:problems.append('no passing registered W equivalence receipt')
        cc = run.meta.get('consumed_check')
        segs = cc.get('segments') if isinstance(cc, dict) and isinstance(cc.get('segments'), dict) else {}
        if not isinstance(cc, dict) or cc.get('mode') != 'witness' or (segs.get('witness') or {}).get('mode') != 'witness':
            problems.append('the consumed check is not in witness mode (top level and witness segment)')
        iso = run.meta.get('process_isolation')
        if not isinstance(iso, dict) or iso.get('isolated') is not True or iso.get('shared'):
            problems.append(f'no process isolation from declared runs ({canonical(iso)[:120]})')
        for p in problems:
            if qualifying:raise Refuse(f'REFUSE_CUSTOM_WITNESS {run.name}: {p}')
            v.fail(run.name, 'trial_deviation', f'REFUSE_CUSTOM_WITNESS: {p}')
        v.count('custom_witness.runs')


def check_law3_prior(runs, v):
    for run in runs:
        tree = str(run.meta.get('source_tree') or '')
        if any(tree.startswith(x) for x in SUPERSEDED_TREES):
            raise Refuse(f'{run.name}: source tree {tree[:12]} is superseded (non-current)')
        law = run.meta.get('set_posterior_law')
        if law not in (None, 1, 2, 3):raise Refuse(f'{run.name}: set_posterior_law {law!r}')
        if law == 3 and run.meta.get(f'contains_{LAW3_PRIOR_COMMIT}') is not True:
            raise Refuse(f'{run.name}: a law-3 run whose source tree does not contain {LAW3_PRIOR_COMMIT} (the lineage prior)')
        if law == 3:
            got = run.meta.get('law_prior_consumed_sha256')
            cc = run.meta.get('consumed_check') if isinstance(run.meta.get('consumed_check'), dict) else {}
            fold = (((cc.get('segments') or {}).get('bridge') or {}).get('items') or {}).get('prior.w_fold')
            copies = [cc.get('law_prior_consumed_sha256')] + ([fold.get('sha256')] if isinstance(fold, dict) else [])
            if any(x is not None and x != got for x in copies):
                raise Refuse(f'{run.name}: law_prior_consumed_sha256 differs from the consumed check\'s own record of it')
            if not _hex64(got) or not got.startswith(LAW_PRIOR_SHA256_PREFIX):
                raise Refuse(f'{run.name}: law_prior_consumed_sha256 {got!r} is not the lineage K1 prior {LAW_PRIOR_SHA256_PREFIX}...')
            if REGISTERED_LAW_PRIOR_SHA256 is None:
                v.fail(run.name, 'frozen_inputs' if run.meta.get('qualifying') is True else 'trial_deviation',
                       'the lineage K1 prior sha256 is not registered yet')
            elif got != REGISTERED_LAW_PRIOR_SHA256:raise Refuse(f'{run.name}: law_prior_consumed_sha256 is not the registered K1 prior')
            v.count('law3.prior_tree_ok')


# Hazard exposure (the reviewer's 20:31Z verdict, item 2): numeric 117-118 are compared exactly D against W on every
# counted decision (the parity check), and their ACTIVATION is reported: run.json hazard_activation = {reader:
# {compared, nonzero_117, nonzero_118}} for D, W and P, where compared equals the run's COMPARED rows for D and W.
HAZARD_READERS = ('D', 'W', 'P')


def check_revealed_move_pp(run, v):
    """The semantic anchor kept for the P law-dependent positions (opponent PP 63-71, PP_VALID 79-87, move buckets),
    for every reader: on each opponent Pokemon, the moves at buckets with PP_VALID = 1 are unique identities equal
    EXACTLY to the simulator's revealed moves for that Pokemon (the S-PP.effective anchor keys at that boundary and
    observer; each anchor separately checks the fraction). A duplicate, a revealed move with no valid bucket, or a
    valid bucket for an unrevealed move fails the decision."""
    revealed = {}
    for a in run.anchors:
        if a['anchor'] == 'S-PP.effective' and a['observer'] != a['side'] and str(a['key']).startswith('move:'):
            revealed.setdefault((a['source'], a['case'], a['step'], a['observer'], a['side'], a['physical']), set()).add(a['key'][5:])
    readers = ('D',) if run.meta['kind'] in D_ONLY_KINDS else READERS
    for (src, case, step), facts in sorted(run.fact_at.items()):
        for reader in readers:
            for o, obs in enumerate(facts[reader]):
                for mon in (obs.get('opponent') or []) if isinstance(obs, dict) else []:
                    if not isinstance(mon, dict) or mon.get('moves') is None:continue
                    moves, valid = list(mon['moves']), list(mon.get('pp_valid_cols') or [])
                    ids = [(m[0] if isinstance(m, (list, tuple)) else m) for i, m in enumerate(moves) if i < len(valid) and valid[i]]
                    where = f'{case} step {step} obs {o} {reader} physical {mon.get("physical")}'
                    if len(ids) != len(set(ids)):v.fail(run.name, 'revealed_pp', f'{where}: duplicate valid move identities {ids}');continue
                    want = revealed.get((src, case, step, o, 1 - o, mon.get('physical')), set())
                    if set(ids) != want:
                        v.fail(run.name, 'revealed_pp', f'{where}: valid buckets {sorted(ids)} are not the simulator\'s revealed moves {sorted(want)}')
                    else:v.count('revealed_pp.mons')


def check_hazard_activation(runs, v):
    """Activation counts per run and reader, and the Levitate requirement (reviewer item 2): hazard_activation.
    discriminating = {decisions, dw_differences}, the counted decisions with Spikes > 0 on the counted side and a seen,
    live, non-Flying member with TRUE, publicly unrevealed Levitate. Reported per run and in total; every run's D-vs-W
    differences there must be 0; the qualifying witness runs need at least one such decision in total."""
    total, qualifying_total, qualifying_witness = 0, 0, False
    for run in runs:
        compared = sum(1 for r in run.rows if r['class'] == 'COMPARED')
        if not compared or run.meta['kind'] in HISTORICAL_KINDS:continue
        h = run.meta.get('hazard_activation')
        if not isinstance(h, dict):v.fail(run.name, 'hazard_activation', 'no hazard_activation record');continue
        for reader in HAZARD_READERS:
            x = h.get(reader)
            if not isinstance(x, dict) or not all(type(x.get(k)) is int and x[k] >= 0 for k in ('compared', 'nonzero_117', 'nonzero_118')):
                v.fail(run.name, 'hazard_activation', f'{reader}: needs compared, nonzero_117, nonzero_118');continue
            if reader in ('D', 'W') and x['compared'] != compared:
                v.fail(run.name, 'hazard_activation', f'{reader}: compared {x["compared"]} of {compared} counted decisions')
            if x['nonzero_117'] > x['compared'] or x['nonzero_118'] > x['compared']:
                v.fail(run.name, 'hazard_activation', f'{reader}: more non-zero than compared')
            for k in ('compared', 'nonzero_117', 'nonzero_118'):v.counts[f'hazard.{run.name}.{reader}.{k}'] = x[k]
        disc = h.get('discriminating')
        if not isinstance(disc, dict) or not all(type(disc.get(k)) is int and disc[k] >= 0 for k in ('decisions', 'dw_differences')):
            v.fail(run.name, 'hazard_activation', 'no discriminating {decisions, dw_differences} block');continue
        v.counts[f'hazard.{run.name}.discriminating_decisions'] = disc['decisions']
        v.counts[f'hazard.{run.name}.discriminating_dw_differences'] = disc['dw_differences']
        if disc['dw_differences']:v.fail(run.name, 'hazard_activation', f'{disc["dw_differences"]} D-vs-W difference(s) on discriminating decisions')
        total += disc['decisions']
        if run.meta.get('qualifying') is True and any(k[0] == 'witness' for k in run.by_key):
            qualifying_witness = True;qualifying_total += disc['decisions']
    v.counts['hazard.discriminating_decisions_total'] = total
    if qualifying_witness and qualifying_total < 1:
        v.fail('-', 'hazard_activation', 'no hazard-discriminating decision across the qualifying witness runs (directed source a2_rb_coverage_opponent_2)')


# The witnessed verdict binds to an EXTERNALLY registered roster (first_game 0, 40,000 games, the exact band and unique
# addresses), --witnessed-roster, bound by its sha256; a qualifying run without it refuses.
REGISTERED_WITNESSED_ROSTER_SHA256 = '484d29c69a35a8b9e1d8d360d49a532171f82dffd803ed3bda0c907541facf14'   # plan 2fc7ed47 (20:37Z)
WITNESSED_ROSTER_SCHEMA = 'pokezero.acceptance_registered_roster.v1'


def canonical_bytes(obj):
    """The roster's canonical JSON (sorted keys, compact, ASCII)."""
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode()


def check_witnessed_roster(runs, path, v, inputs, bridge=None):
    qualifying = [r.name for r in runs if r.meta.get('qualifying') is True]
    if path is None:
        if qualifying:raise Refuse(f'the qualifying runs {qualifying[:3]} need the externally registered --witnessed-roster')
        return
    got = hashlib.sha256(Path(path).read_bytes()).hexdigest();inputs['witnessed_roster_sha256'] = got
    doc = read_json(path, WITNESSED_ROSTER_SCHEMA)
    addresses = doc.get('addresses')
    if doc.get('first_game') != 0 or doc.get('games') != 40000 or (isinstance(addresses, list) and len(set(addresses)) != len(addresses)):
        raise Refuse('--witnessed-roster: first_game 0, games 40000 and unique addresses required')
    if REGISTERED_WITNESSED_ROSTER_SHA256 is None:v.fail('-', 'frozen_inputs', 'the witnessed roster sha256 is not registered yet')
    elif got != REGISTERED_WITNESSED_ROSTER_SHA256:raise Refuse('--witnessed-roster is not the registered roster')
    # A qualifying evaluation replays EXACTLY the roster's bridge subset: the bound bridge rows' recorded addresses
    # (each row's address {team_ids, constructor_seeds, simulator_seed, action_rng, engine_key}) must be every pair of
    # the subset and no other, and hash (canonical [{pair, **address}] in pair order) to the roster's bridge sha.
    qualifying = [r.name for r in runs if r.meta.get('qualifying') is True]
    if qualifying and bridge is not None:
        sub = doc.get('bridge') or {}
        want = {p for p in range(doc['games']) if p % 10 == 3}
        if set(bridge) != want or sub.get('pairs') != len(want):
            raise Refuse(f'REFUSE_ROSTER_ADDRESSES: the bridge rows hold {len(bridge)} pairs, not exactly the roster subset ({len(want)})')
        if any(not isinstance(bridge[p].get('address'), dict) for p in bridge):
            raise Refuse('REFUSE_ROSTER_ADDRESSES: a bridge row records no address')
        recorded = hashlib.sha256(canonical_bytes([dict(pair=p, **bridge[p]['address']) for p in sorted(bridge)])).hexdigest()
        if recorded != sub.get('addresses_sha256'):
            raise Refuse(f'REFUSE_ROSTER_ADDRESSES: the bridge addresses hash to {recorded[:8]}, not the roster subset {str(sub.get("addresses_sha256"))[:8]}')
        v.count('roster.bridge_pairs', len(bridge))


# Conditional A2 bridge amendment (A2-BRIDGE-AMENDMENT-v2.md, plan notes 03:15Z and 03:17Z, plan 58b96dd7):
# the independent state/rebase bridge leg stays untouched at 4,000 (p % 10 == 3, dddf9365... above). The A2
# observation-parity bridge leg binds to its own SEPARATE A2 bridge roster (--a2-bridge-roster) selected once before
# submission by a registered choice record (--a2-bridge-choice): either 4,000 (p % 10 == 3, dddf9365...) or 1,600
# (p % 50 in {3, 23}, 78f23f40...). Floors apply strictly to the A2 bridge rows, excluding the 40-pair slice and mutants.
REGISTERED_A2_BRIDGE_AMENDMENT_SHA256 = '69517dee3fe9e7558d3b845aa4967cc1f8a707b5105299845cea8a6bd176c1aa'
A2_BRIDGE_ROSTER_SCHEMA = 'pokezero.a2.bridge_roster.v1'
A2_BRIDGE_CHOICE_SCHEMA = 'pokezero.a2.bridge_choice.v1'
REGISTERED_A2_BRIDGE_CHOICE_SHA256 = None   # bound once the single pre-submission choice record is registered
A2_BRIDGE_BRANCHES = {
    4000: ('p % 10 == 3', 'dddf936596c285d19c2c59204126c4f297e5dc0efdfb7cfaaf7aacb5f3cac142'),
    1600: ('p % 50 in {3, 23}', '78f23f401b89bd044d8f5b241ef023879c2ab97f000571c4b7c5a0a63fd1bfcb'),
}
A2_BRIDGE_FLOOR_VIEWS = 250000
A2_BRIDGE_FLOOR_TURN10 = 20000
A2_BRIDGE_FLOOR_SEAT_SHARE = 0.45


def a2_bridge_expected_pairs(pairs, games=40000):
    if pairs == 4000:return {p for p in range(games) if p % 10 == 3}
    if pairs == 1600:return {p for p in range(games) if p % 50 in (3, 23)}
    raise Refuse(f'REFUSE_A2_BRIDGE_CHOICE: unsupported A2 bridge pair count {pairs!r} (only 4000 or 1600)')


def check_a2_bridge(runs, slice_pairs, bridge, roster_path, choice_path, v, inputs):
    """Separate A2 bridge roster, registered choice record, exact address set equality, and strict coverage floors
    excluding the 40-pair calibration slice and mutants (A2-BRIDGE-AMENDMENT-v2.md)."""
    bridge_runs = [r for r in runs if r.meta['kind'] == 'a2_bridge']
    if not bridge_runs and not roster_path and not choice_path:return
    if choice_path is None:
        raise Refuse('REFUSE_A2_BRIDGE_CHOICE: A2 bridge evaluation requires a registered --a2-bridge-choice record')
    if roster_path is None:
        raise Refuse('REFUSE_A2_BRIDGE_ROSTER: A2 bridge evaluation requires a separate --a2-bridge-roster file')
    if not bridge_runs:
        raise Refuse('REFUSE_A2_BRIDGE_ROSTER: --a2-bridge-roster/--a2-bridge-choice given with no a2_bridge run')
    choice_p, roster_p = Path(choice_path), Path(roster_path)
    if not choice_p.is_file():raise Refuse(f'REFUSE_A2_BRIDGE_CHOICE: missing {choice_p}')
    if not roster_p.is_file():raise Refuse(f'REFUSE_A2_BRIDGE_ROSTER: missing {roster_p}')
    choice_sha = hashlib.sha256(choice_p.read_bytes()).hexdigest()
    roster_sha = hashlib.sha256(roster_p.read_bytes()).hexdigest()
    inputs['a2_bridge_choice_sha256'] = choice_sha
    inputs['a2_bridge_roster_sha256'] = roster_sha
    if REGISTERED_A2_BRIDGE_CHOICE_SHA256 is not None and choice_sha != REGISTERED_A2_BRIDGE_CHOICE_SHA256:
        raise Refuse(f'REFUSE_A2_BRIDGE_CHOICE: choice record sha256 {choice_sha[:8]} is not the registered '
                     f'{REGISTERED_A2_BRIDGE_CHOICE_SHA256[:8]}')
    choice = read_json(choice_p, A2_BRIDGE_CHOICE_SCHEMA)
    a2_roster = read_json(roster_p, A2_BRIDGE_ROSTER_SCHEMA)
    if choice.get('amendment_sha256') != REGISTERED_A2_BRIDGE_AMENDMENT_SHA256:
        raise Refuse('REFUSE_A2_BRIDGE_CHOICE: choice record does not bind the registered amendment sha256')
    pairs = choice.get('pairs')
    if pairs not in A2_BRIDGE_BRANCHES:
        raise Refuse(f'REFUSE_A2_BRIDGE_CHOICE: pairs {pairs!r} is not one of {sorted(A2_BRIDGE_BRANCHES)}')
    want_rule, want_addr_sha = A2_BRIDGE_BRANCHES[pairs]
    if choice.get('rule') != want_rule or choice.get('addresses_sha256') != want_addr_sha:
        raise Refuse(f'REFUSE_A2_BRIDGE_CHOICE: rule/addresses_sha256 do not match the {pairs}-pair branch ({want_rule})')
    if choice.get('a2_roster_sha256') != roster_sha:
        raise Refuse('REFUSE_A2_BRIDGE_CHOICE: a2_roster_sha256 does not equal --a2-bridge-roster')
    if not _hex64(choice.get('rate_receipt_sha256')) or not choice.get('capacity_read') or choice.get('recorded_before_submission') is not True:
        raise Refuse('REFUSE_A2_BRIDGE_CHOICE: rate_receipt_sha256, capacity_read and recorded_before_submission=true required')
    if a2_roster.get('amendment_sha256') != REGISTERED_A2_BRIDGE_AMENDMENT_SHA256:
        raise Refuse('REFUSE_A2_BRIDGE_ROSTER: A2 roster does not bind the registered amendment sha256')
    if REGISTERED_WITNESSED_ROSTER_SHA256 and a2_roster.get('parent_roster_sha256') != REGISTERED_WITNESSED_ROSTER_SHA256:
        raise Refuse('REFUSE_A2_BRIDGE_ROSTER: parent_roster_sha256 is not the registered 40,000-pair roster')
    if (a2_roster.get('pairs') != pairs or a2_roster.get('rule') != want_rule
            or a2_roster.get('addresses_sha256') != want_addr_sha):
        raise Refuse('REFUSE_A2_BRIDGE_ROSTER: A2 bridge roster disagrees with the registered choice record')
    seen_pairs = {}
    for run in bridge_runs:
        if run.meta.get('include_slice_in_floors') or run.meta.get('slice_rows_counted'):
            raise Refuse(f'REFUSE_A2_BRIDGE_SLICE_IN_FLOORS: {run.name} declares slice rows counted toward bridge floors')
        for p in run.pairs:
            pid = p['pair']
            if pid in seen_pairs:raise Refuse(f'REFUSE_A2_BRIDGE_ROSTER: duplicate A2 bridge pair {pid}')
            bound = bridge.get(pid)
            if bound is None or not isinstance(bound.get('address'), dict):
                raise Refuse(f'REFUSE_A2_BRIDGE_ROSTER: pair {pid} has no bound bridge address')
            addr = p.get('address', bound['address'])
            if addr != bound['address']:
                raise Refuse(f'REFUSE_A2_BRIDGE_ROSTER: pair {pid} address differs from the bound 40,000-pair roster')
            seen_pairs[pid] = addr
    want_pairs = a2_bridge_expected_pairs(pairs)
    if set(seen_pairs) != want_pairs:
        raise Refuse(f'REFUSE_A2_BRIDGE_ROSTER: A2 bridge runs cover {len(seen_pairs)} pairs, not exactly the chosen '
                     f'{len(want_pairs)}-pair set ({want_rule})')
    recorded = hashlib.sha256(canonical_bytes([dict(pair=p, **seen_pairs[p]) for p in sorted(seen_pairs)])).hexdigest()
    if recorded != want_addr_sha:
        raise Refuse(f'REFUSE_A2_BRIDGE_ROSTER: A2 bridge addresses hash to {recorded[:8]}, not the chosen {want_addr_sha[:8]}')
    v.counts['a2_bridge.chosen_pairs'] = pairs
    if pairs == 1600:v.counts['a2_bridge.rare_event_disclosure'] = '1600_less_than_4000'
    # Strict floors on A2 bridge COMPARED rows ONLY, excluding the 40-pair slice and all mutant/control runs.
    slice_set = set(slice_pairs)
    views = turn10 = excluded_slice = 0
    seats = [0, 0]
    for run in bridge_runs:
        for r in run.rows:
            if r['source'] != 'bridge' or r['class'] != 'COMPARED':continue
            pid = int(r['case'].split(':', 1)[1])
            if pid in slice_set:
                excluded_slice += 1
                continue
            turn = r.get('turn')
            if type(turn) is not int or turn < 0:
                raise Refuse(f'REFUSE_A2_BRIDGE_FLOOR: {run.name} {r["case"]} step {r["step"]} seat {r["seat"]}: '
                             'COMPARED bridge row lacks integer turn')
            views += 1
            if turn >= 10:turn10 += 1
            seats[r['seat']] += 1
    v.counts['a2_bridge.compared_views'] = views
    v.counts['a2_bridge.turn_ge_10_views'] = turn10
    v.counts['a2_bridge.seat_0_views'] = seats[0]
    v.counts['a2_bridge.seat_1_views'] = seats[1]
    v.counts['a2_bridge.excluded_slice_views'] = excluded_slice
    shortfalls = []
    if views < A2_BRIDGE_FLOOR_VIEWS:shortfalls.append(f'compared views {views} < {A2_BRIDGE_FLOOR_VIEWS}')
    if turn10 < A2_BRIDGE_FLOOR_TURN10:shortfalls.append(f'turn>=10 views {turn10} < {A2_BRIDGE_FLOOR_TURN10}')
    s0 = seats[0] / views if views else 0.0
    s1 = seats[1] / views if views else 0.0
    if s0 < A2_BRIDGE_FLOOR_SEAT_SHARE:shortfalls.append(f'seat 0 share {s0:.4f} < {A2_BRIDGE_FLOOR_SEAT_SHARE:.2f}')
    if s1 < A2_BRIDGE_FLOOR_SEAT_SHARE:shortfalls.append(f'seat 1 share {s1:.4f} < {A2_BRIDGE_FLOOR_SEAT_SHARE:.2f}')
    if shortfalls:
        raise Refuse('REFUSE_A2_BRIDGE_FLOOR: ' + '; '.join(shortfalls)
                     + ' (no enlargement or substitution; 40-pair slice and mutants excluded)')


def check_execution(runs, v):
    """d_execution and lowering_id on every run; eager CPU only on the named cross-check, against a compiled GPU run on
    identical inputs."""
    by_name = {r.name: r for r in runs}
    for run in runs:
        mode, lowering = run.meta.get('d_execution'), run.meta.get('lowering_id')
        if mode not in D_EXECUTION:v.fail(run.name, 'execution', f'd_execution {mode!r} is not one of {D_EXECUTION}');continue
        if not isinstance(lowering, str) or not lowering:v.fail(run.name, 'execution', 'no lowering_id')
        if mode == 'compiled_gpu':continue
        if run.name != EAGER_CROSSCHECK:
            v.fail(run.name, 'execution', f'eager_cpu is allowed only on {EAGER_CROSSCHECK}');continue
        c = run.meta.get('control') or {}
        partner = by_name.get(c.get('clean_counterpart'))
        if partner is None or partner.meta.get('d_execution') != 'compiled_gpu' or not _hex64(c.get('inputs_sha256')) \
                or (partner.meta.get('control') or {}).get('inputs_sha256') != c.get('inputs_sha256'):
            v.fail(run.name, 'execution', 'the eager cross-check has no compiled GPU partner on identical inputs')


def check_control_bindings(runs, v, allowlist, expects=(), collector=None, capabilities=None, universe=None, plan_sha256=None):
    """Item 4 of the compiled-reader ruling: each historical control is bound to its tree, its allowlisted patch, an
    independent lowering and the clean counterpart's identical inputs and configuration; its fault fires at the declared
    boundary and nowhere earlier, and the engine state digests equal the counterpart's up to and including it."""
    by_name = {r.name: r for r in runs}
    for run in runs:
        kind = run.meta['kind']
        if kind not in HISTORICAL_KINDS:continue
        c = run.meta.get('control')
        if not isinstance(c, dict):v.fail(run.name, 'control_binding', 'no control binding (a hash-only control is refused)');continue
        if allowlist is None:raise Refuse(f'{run.name}: a historical control needs --control-allowlist')
        missing = [k for k in ('tree', 'patch_sha256', 'inputs_sha256', 'config_sha256', 'clean_counterpart',
                               'fires_at') if not c.get(k)]
        if missing:v.fail(run.name, 'control_binding', f'control binding lacks {missing}');continue
        if not (isinstance(c['tree'], str) and len(c['tree']) == 40) or not all(_hex64(c[k]) for k in
                ('patch_sha256', 'inputs_sha256', 'config_sha256')):
            v.fail(run.name, 'control_binding', 'control binding: tree is a 40-hex commit, the digests 64-hex');continue
        if c['patch_sha256'] not in allowlist.get(kind, ()):
            v.fail(run.name, 'control_binding', f'patch {c["patch_sha256"][:12]} is not allowlisted for {kind}')
        clean = by_name.get(c['clean_counterpart'])
        cc = clean.meta.get('control') if clean is not None else None
        if clean is None or clean.meta['kind'] in HISTORICAL_KINDS or not isinstance(cc, dict):
            v.fail(run.name, 'control_binding', f'no bound clean counterpart {c["clean_counterpart"]!r}');continue
        for k in ('inputs_sha256', 'config_sha256'):
            if cc.get(k) != c[k]:v.fail(run.name, 'control_binding', f'{k} differs from the clean counterpart\'s')
        if clean.meta.get('d_execution') != 'compiled_gpu':
            v.fail(run.name, 'control_binding', 'the clean counterpart is not a compiled GPU run')
        for at in c['fires_at']:
            case, step = at.get('case'), at.get('step')
            where = f'{case} step {step}'
            if not isinstance(case, str) or type(step) is not int:raise Refuse(f'{run.name}: malformed fires_at {at!r}')
            got = _fires(run, case, step, kind, expects, collector, capabilities, universe, plan_sha256)
            if step not in got:v.fail(run.name, 'control_binding', f'{where}: the fault does not fire at its boundary')
            early = sorted(s for s in got if s < step)
            if early:v.fail(run.name, 'control_binding', f'{where}: the fault fires earlier, at steps {early}')
            if _fires(clean, case, step, kind, expects, collector, capabilities, universe, plan_sha256) & {step}:
                v.fail(run.name, 'control_binding', f'{where}: the clean counterpart detects it too')
            keys = sorted(k for k in run.by_key if k[1] == case and k[2] <= step)
            if not keys:v.fail(run.name, 'control_binding', f'{where}: no rows up to the boundary');continue
            for k in keys:
                mine, theirs = run.by_key[k].get('engine_state_sha256'), (clean.by_key.get(k) or {}).get('engine_state_sha256')
                if not _hex64(mine) or mine != theirs:
                    v.fail(run.name, 'control_binding', f'{case} step {k[2]} seat {k[3]}: engine state digest '
                           f'{"missing" if not _hex64(mine) else "differs from the clean counterpart"} before the fault')
                    break
        v.count(f'control_binding.{run.name}')


def check_controls(runs, v, nseat=None, expects=(), collector=None, capabilities=None, universe=None, plan_sha256=None):
    by_kind = {}
    for r in runs:by_kind.setdefault(r.meta['kind'], []).append(r)
    for run in by_kind.get('fault', []):
        fam = run.meta['family']
        if fam not in ANCHOR_FAMILY.values():raise Refuse(f'{run.name}: a fault run declares an anchor family')
        _, disagree = _family_values(run, fam)
        for d in disagree:v.fail(run.name, 'controls', f'readers disagree under a shared fault: {d}')
        fails = [a for a in run.anchors if a['status'] == 'fail' and a['case'] in run.meta['witnesses']
                 and ANCHOR_FAMILY[a['anchor'].split('.')[0]] == fam]
        if not fails:v.fail(run.name, 'controls', f'no {fam} anchor fails on the declared witnesses')
        v.count(f'control.{run.name}.fails', len(fails))
    for run in by_kind.get('overlay', []):
        for reader in READERS:
            fails = [a for a in run.anchors if a['anchor'].startswith('S-PP.') and a['case'] in run.meta['witnesses']
                     and a['status'] == 'fail' and a[reader] != a['expected']]
            if not fails:v.fail(run.name, 'controls', f'S-PP does not catch the omission in reader {reader}')
            v.count(f'control.{run.name}.{reader}', len(fails))
        if not by_kind.get('companion'):v.fail(run.name, 'controls', 'the overlay has no clean companion run')
    # Before/after extraction controls: the authored facts must catch the pre-fix extraction (DETECTED) and pass after
    # the fixes (CLEAN), on the same declared witnesses.
    befores, afters = by_kind.get('before_fix', []), by_kind.get('after_fix', [])
    for b in befores:
        if not any(sorted(a.meta['witnesses']) == sorted(b.meta['witnesses']) for a in afters):
            v.fail(b.name, 'controls', 'a before-fix control has no after-fix partner on the same witnesses')
    for run in befores + afters:
        probe = Verdict()
        check_authored(run, [e for e in expects if f"{e['dir']}/{e['scenario']}/{e['case_id']}" in run.meta['witnesses']],
                       collector, capabilities, probe, universe, plan_sha256)
        caught = [f for f in probe.failures if f['check'] == 'authored']
        outcome = 'DETECTED' if caught else 'CLEAN'
        v.counts[f'control.{run.name}'] = f'{outcome} ({", ".join(run.meta["extraction_commits"])})'
        want = 'DETECTED' if run.meta['kind'] == 'before_fix' else 'CLEAN'
        if outcome != want:v.fail(run.name, 'controls', f'{run.meta["kind"]}: {outcome}, expected {want}'
                                  + (f'; first: {caught[0]["detail"]}' if caught else ''))
    for run in by_kind.get('nseat', []):
        # The historical negative (the pre-fix tree): DETECTED means exactly the frozen differing Stage 1 fields.
        if nseat is None:raise Refuse(f'{run.name}: the seat control needs --nseat-expected')
        got = sorted([k[2], k[3], stage1_diffs(r)] for k, r in run.by_key.items()
                     if k[0] == 'witness' and scenario_of(k[1]) == SEAT_CASE and r['class'] == 'OWNERSHIP_DIFF')
        want = sorted([e['step'], e['seat'], sorted(set(e['diffs']))] for e in nseat['rows'])
        if got != want:v.fail(run.name, 'controls', f'seat control: ownership diffs {got}, expected exactly {want}')
        else:v.counts['control.nseat'] = 'DETECTED'
    if not by_kind.get('clean'):raise Refuse('no clean run')


def evaluate(args):
    with_boundaries = bool(args.applicability)
    if with_boundaries != bool(args.capabilities):raise Refuse('--applicability and --capabilities go together')
    runs = [Run(d, with_boundaries) for d in args.run]
    if len({r.name for r in runs}) != len(runs):raise Refuse('two runs share a name')
    bridge = {}
    for row in read_jsonl(args.bridge_rows, None, BRIDGE_FIELDS):
        if row['pair'] in bridge:raise Refuse(f'bound bridge rows: pair {row["pair"]} twice')
        bridge[row['pair']] = row
    try:slice_pairs = [int(p) for p in args.slice_pairs.split(',') if p]
    except ValueError:raise Refuse('--slice-pairs: integers')
    if len(slice_pairs) != 40 or len(set(slice_pairs)) != 40 or any(p % 10 != 3 for p in slice_pairs):
        raise Refuse('--slice-pairs: exactly 40 distinct bridge addresses (p % 10 == 3)')
    expects = []
    root = Path(args.expect_dir)
    if root.name != 'a2_expect' or not root.is_dir():raise Refuse(f'--expect-dir {root}: the gpu_engine/a2_expect directory')
    # Expect files never sit in a scenario directory: the probe loads every *.json there.
    stray = sorted(str(f) for d in CASE_DIRS for f in (root.parent / d).rglob('*.a2_expect.json'))
    if stray:raise Refuse(f'expect files inside scenario directories: {stray[:5]}')
    unknown = sorted(str(p) for p in root.iterdir() if p.is_dir() and p.name not in CASE_DIRS)
    unknown += sorted(str(p) for p in (root / 'a2_witnesses').glob('*') if p.is_dir() and f'a2_witnesses/{p.name}' not in CASE_DIRS)
    if unknown:raise Refuse(f'{root}: unknown case directories {unknown}')
    for sub in CASE_DIRS:
        for f in sorted((root / sub).glob('*.a2_expect.json')):
            e = read_json(f, EXPECT_SCHEMA)
            for k in ('scenario', 'case_id', 'facts', 'authored_by'):
                if k not in e:raise Refuse(f'{f}: missing {k}')
            if e['authored_by'] != 'hand-authored from simulator source':raise Refuse(f'{f}: authored_by')
            for fact in e['facts']:
                for k in ('step', 'seat_observer', 'side', 'physical', 'family', 'field', 'value', 'citation'):
                    if k not in fact:raise Refuse(f'{f}: a fact lacks {k}')
                if not fact['citation']:raise Refuse(f'{f}: a fact has no citation')
                if 'possession_public' in fact:
                    raise Refuse(f'{f}: possession_public is withdrawn; possession is compared against the truth')
            if e.get('dir', sub) != sub:raise Refuse(f'{f}: dir {e.get("dir")!r} but it sits under {sub}/')
            e['dir'] = sub
            expects.append(e)
    if not expects:raise Refuse('no expect files')
    collector = read_json(args.collector) if args.collector else None
    expected_w = None
    if args.expected_dup_species:
        got = hashlib.sha256(Path(args.expected_dup_species).read_bytes()).hexdigest()
        if REGISTERED_DUP_SPECIES_SHA256 and got != REGISTERED_DUP_SPECIES_SHA256:
            raise Refuse(f'--expected-dup-species sha256 {got[:8]} is not the frozen {REGISTERED_DUP_SPECIES_SHA256[:8]}')
        expected_w = read_json(args.expected_dup_species, DUP_SPECIES_SCHEMA)
        events = expected_w.get('events') if isinstance(expected_w, dict) else None
        if not isinstance(events, list):raise Refuse('expected duplicate-species refusals: an events list required')
        for e in events:
            if (not isinstance(e, dict) or not isinstance(e.get('case'), str) or e.get('owner') not in (0, 1)
                    or type(e.get('first_step')) is not int or not isinstance(e.get('reason'), str)
                    or not isinstance(e.get('admitted_positive'), str)):
                raise Refuse(f'expected duplicate-species refusals: malformed event {e!r}')
    frozen_cells = None
    manifest_doc = read_json(args.manifest) if args.manifest else None
    if args.p_setsource_cells:
        if not (args.manifest_module and args.manifest):
            raise Refuse('--p-setsource-cells, --manifest-module and --manifest go together')
        frozen_doc = read_json(args.p_setsource_cells)
        frozen_cells = expand_cells(frozen_doc)
        mod, _ = load_applicability(args.manifest_module, 'p_setsource_cells')
        manifest_doc = read_json(args.manifest)
        recomputed = mod.p_setsource_cells(manifest_doc, frozen_doc.get('recipe'))
        if set(recomputed) != frozen_cells:
            raise Refuse('the frozen p_setsource_cells differs from a2_manifest.p_setsource_cells(manifest)')
        if callable(getattr(mod, 'check_setsource_cells', None)):
            try:checked = mod.check_setsource_cells(frozen_doc, manifest_doc)
            except ValueError as exc:raise Refuse(f'a2_manifest.check_setsource_cells: {exc}')
            if set(checked) != frozen_cells:raise Refuse('check_setsource_cells disagrees with the expanded frozen cells')
    lawdep_cells = None
    lawdep_sha = None
    if args.p_lawdependent_cells:
        lawdep_path = Path(args.p_lawdependent_cells)
        if not lawdep_path.is_file():raise Refuse(f'missing {lawdep_path}')
        lawdep_sha = hashlib.sha256(lawdep_path.read_bytes()).hexdigest()
        if REGISTERED_P_LAWDEP_CELLS_SHA256 and lawdep_sha != REGISTERED_P_LAWDEP_CELLS_SHA256:
            raise Refuse(f'--p-lawdependent-cells sha256 {lawdep_sha[:8]} is not the registered {REGISTERED_P_LAWDEP_CELLS_SHA256[:8]}')
        lawdep_cells = expand_lawdep_cells(read_json(lawdep_path))
    nseat = None
    if args.nseat_expected:
        nseat = read_json(args.nseat_expected, 'pokezero.a2.nseat_expected.v1')
        rows = nseat.get('rows')
        if (not isinstance(rows, list) or not rows or not all(isinstance(e, dict) and type(e.get('step')) is int
                and e.get('seat') in (0, 1) and isinstance(e.get('diffs'), list) and e['diffs'] for e in rows)):
            raise Refuse('--nseat-expected: rows of {step, seat, diffs} required')
    plan = Path(args.plan)
    if not plan.is_file():raise Refuse(f'missing {plan}')
    headers = [line.lstrip('#').strip() for line in plan.read_text().splitlines() if line.startswith('#')]
    absent = [h for h in REQUIRED_PLAN_SECTIONS if not any(x.startswith(h) for x in headers)]
    if absent:raise Refuse(f'--plan lacks registered sections {absent}')
    plan_sha256 = hashlib.sha256(plan.read_bytes()).hexdigest()
    universe = {}   # {sha256 of the universe file: its bound scenarios}
    for path in args.belief_universe or ():
        doc = read_json(path)
        if not isinstance(doc, dict) or not isinstance(doc.get('scenarios'), list):raise Refuse(f'--belief-universe {path}: no scenarios list')
        universe[hashlib.sha256(Path(path).read_bytes()).hexdigest()] = set(doc['scenarios'])
    module = capabilities = manifest_obj = None;own_pp_readers = ();inputs = {}
    if lawdep_sha is not None:inputs['p_lawdependent_cells_sha256'] = lawdep_sha
    if args.manifest and args.manifest_module:
        manifest_obj = load_applicability(args.manifest_module, 'load')[0].load(args.manifest)
    if with_boundaries:
        module, inputs['applicability_sha256'] = load_applicability(args.applicability)
        if not inputs['applicability_sha256'].startswith(REGISTERED_APPLICABILITY_SHA256_PREFIX):
            raise Refuse(f'--applicability sha256 {inputs["applicability_sha256"][:8]} is not the registered '
                         f'{REGISTERED_APPLICABILITY_SHA256_PREFIX}')
        capabilities = read_json(args.capabilities)
        if manifest_obj is None:raise Refuse('--applicability needs --manifest and --manifest-module (own_pp_readers)')
        own_pp_readers = module.own_pp_readers_from(manifest_obj)
        inputs['capabilities_sha256'] = hashlib.sha256(Path(args.capabilities).read_bytes()).hexdigest()
    v = Verdict()
    for run in runs:
        check_accounting(run, slice_pairs, bridge, v)
        check_identity_and_divergence(run, bridge, v)
        check_refusals_and_parity(run, v, expected_w)
        if expected_w is not None:check_w_refusals(run, expected_w, v)
        check_skipped_cells(run, frozen_cells, None, v)
        check_lawdep_cells(run, lawdep_cells, v)
        check_anchors(run, v)
        check_removed_lines(run, v)
        check_request_law(run, v)
        if run.meta['kind'] in CLEAN_KINDS:
            check_authored(run, expects, collector, capabilities, v, universe, plan_sha256)
            check_no_conflicts(run, v)
        elif run.meta['kind'] == 'fault' and run.meta['fault'] == 'prior_shared':
            # The common-mode prior control: the authored posterior tail must catch it.
            probe = Verdict();check_authored(run, [e for e in expects if any(f['field'] == 'law_posterior' for f in e['facts'])],
                                             collector, capabilities, probe, universe, plan_sha256)
            if not any(f['check'] == 'authored' for f in probe.failures):
                v.fail(run.name, 'controls', 'the authored posterior-tail expectation does not catch the prior corruption')
        if run.meta['kind'] in CLEAN_KINDS + D_ONLY_KINDS:check_revealed_move_pp(run, v)
        if run.meta['kind'] in D_ONLY_KINDS:
            check_state_edits(run, v)
            if manifest_obj is not None:check_pp_validity(run, manifest_obj, v, readers=('D',))
            continue
        if module is not None:check_unanchored(run, module, capabilities, v, own_pp_readers)
        if manifest_obj is not None:check_pp_validity(run, manifest_obj, v)
    check_controls(runs, v, nseat, expects, collector, capabilities, universe, plan_sha256)
    allowlist = None
    if args.control_allowlist:
        doc = read_json(args.control_allowlist, CONTROL_ALLOWLIST_SCHEMA)
        if not isinstance(doc.get('patches'), dict) or set(doc['patches']) - set(HISTORICAL_KINDS):
            raise Refuse('--control-allowlist: patches {kind: [sha256, ...]} over the historical control kinds')
        allowlist = {k: tuple(x) for k, x in doc['patches'].items()}
    check_control_bindings(runs, v, allowlist, expects, collector, capabilities, universe, plan_sha256)
    check_execution(runs, v)
    check_hazard_activation(runs, v)
    check_law3_prior(runs, v)
    w_equivalence_ok = False
    if args.w_equivalence_receipt:
        got = hashlib.sha256(Path(args.w_equivalence_receipt).read_bytes()).hexdigest()
        doc = read_json(args.w_equivalence_receipt, W_EQUIVALENCE_SCHEMA)
        if REGISTERED_W_EQUIVALENCE_SHA256 is None:v.fail('-', 'frozen_inputs', 'the W equivalence receipt is not registered yet')
        elif got != REGISTERED_W_EQUIVALENCE_SHA256:raise Refuse('--w-equivalence-receipt is not the registered receipt')
        else:
            scope = w_equivalence_scope(doc, runs, slice_pairs)
            for p in scope:v.fail('-', 'w_equivalence', p)
            w_equivalence_ok = doc.get('verdict') == 'PASS' and not scope
        inputs['w_equivalence_sha256'] = got
    check_custom_witnesses(runs, v, w_equivalence_ok)
    check_consumed(runs, v)
    record = node_shas = None
    if args.consumed_registration:
        got = hashlib.sha256(Path(args.consumed_registration).read_bytes()).hexdigest()
        doc = read_json(args.consumed_registration, REGISTRATION_SCHEMA)
        values = registration_values(doc)
        if REGISTERED_REGISTRATION_SHA256 is None:v.fail('-', 'frozen_inputs', 'the runtime registration sha256 is not registered yet')
        elif got != REGISTERED_REGISTRATION_SHA256:raise Refuse(f'--consumed-registration sha256 {got[:8]} is not the registered one')
        else:record, node_shas = values
        inputs['consumed_registration_sha256'] = got
    check_node_identity(runs, v, node_shas)
    check_dex_root(runs, v, record)
    legality = Legality(args.legality_receipts, record, node_shas, v) if args.legal_scenarios else None
    if args.legal_scenarios and not args.legality_receipts:raise Refuse('--legal-scenarios needs --legality-receipts')
    if args.branch_legal_coverage:
        got = hashlib.sha256(Path(args.branch_legal_coverage).read_bytes()).hexdigest()
        doc = read_json(args.branch_legal_coverage, BRANCH_COVERAGE_SCHEMA)
        if REGISTERED_BRANCH_COVERAGE_SHA256 is None:v.fail('-', 'frozen_inputs', 'the branch legal coverage file is not registered yet')
        elif got != REGISTERED_BRANCH_COVERAGE_SHA256:raise Refuse('--branch-legal-coverage is not the registered file')
        if not args.legal_scenarios:raise Refuse('--branch-legal-coverage needs --legal-scenarios and --legality-receipts')
        check_branch_legal_coverage(runs, doc, v, args.legal_scenarios, legality)
        inputs['branch_legal_coverage_sha256'] = got
    receipt = receipt_sha = None
    if args.replay_receipt:
        receipt_sha = hashlib.sha256(Path(args.replay_receipt).read_bytes()).hexdigest()
        doc = read_json(args.replay_receipt, REPLAY_SCHEMA)
        if REGISTERED_REPLAY_RECEIPT_SHA256 is None:v.fail('-', 'frozen_inputs', 'the replay-equality receipt is not registered yet')
        elif receipt_sha != REGISTERED_REPLAY_RECEIPT_SHA256:raise Refuse('--replay-receipt is not the registered receipt')
        elif doc.get('verdict') != 'PASS':raise Refuse('REFUSE_REPLAY_EQUALITY: the registered receipt\'s verdict is not PASS')
        else:receipt = doc
        inputs['replay_receipt_sha256'] = receipt_sha
    check_replay_equality(runs, receipt, receipt_sha, v)
    if manifest_doc is not None:check_witness_coverage(runs, manifest_doc, v)
    if args.guard or args.guard_branches or args.guard_scenarios:
        if not (args.guard and args.guard_branches and args.guard_scenarios):
            raise Refuse('--guard, --guard-branches and --guard-scenarios go together')
        for label, path in (('guard', args.guard), ('guard_branches', args.guard_branches)):
            inputs[f'{label}_sha256'] = got = hashlib.sha256(Path(path).read_bytes()).hexdigest()
            check_frozen(label, got, v)
        if not args.legal_scenarios:raise Refuse('--guard needs --legal-scenarios (the R1-reduced coverage, plan 3f1a12be)')
        check_guard_coverage(runs, read_json(args.guard), read_json(args.guard_branches), args.guard_scenarios, v,
                             legal_root=args.legal_scenarios, legality=legality)
    check_witnessed_roster(runs, args.witnessed_roster, v, inputs, bridge)
    check_a2_bridge(runs, slice_pairs, bridge, args.a2_bridge_roster, args.a2_bridge_choice, v, inputs)
    if args.roster:
        roster_bytes = Path(args.roster).read_bytes();roster = read_json(args.roster, 'pokezero.a2.run_roster.v1')
        if not isinstance(roster.get('runs'), list):raise Refuse('--roster: a runs list required')
        if not args.manifest or not args.manifest_module:raise Refuse('--roster needs --manifest and --manifest-module')
        inputs['roster_sha256'] = hashlib.sha256(roster_bytes).hexdigest()
        inputs['manifest_sha256'] = hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
        for label, got in (('roster', inputs['roster_sha256']), ('manifest', inputs['manifest_sha256'])):
            check_frozen(label, got, v)
        mod, _ = load_applicability(args.manifest_module, 'load')
        activation_ledger(runs, roster, mod, args.manifest, v, args.coverage_out)
    else:v.fail('-', 'activation', 'the writer-activation ledger was not checked (--roster)')
    if expected_w is not None:check_admitted_positives(runs, expected_w, v)
    if module is None:v.fail('-', 'classified', 'the classified-cell enumeration was not run (--applicability)')
    digest = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    inputs.update(plan_sha256=plan_sha256, bridge_rows_sha256=digest(args.bridge_rows), slice_pairs=slice_pairs,
                  runs={r.name: dict(kind=r.meta['kind'], fault=r.meta['fault'], source_tree=r.meta['source_tree'],
                                     files={p.name: digest(p) for p in [r.dir / 'run.json'] + [jsonl_path(r.dir, f) for f in
                                            ('rows', 'pairs', 'anchors', 'facts')]}) for r in runs},
                  expect_sha256={f'{e["dir"]}/{e["scenario"]}/{e["case_id"]}': hashlib.sha256(canonical(e).encode()).hexdigest()
                                 for e in expects})
    return dict(schema=VERDICT_SCHEMA, verdict='pass' if not v.failures else 'fail', failures=v.failures,
                counts=dict(sorted(v.counts.items())), inputs=inputs)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--run', action='append', default=[], required=True)
    ap.add_argument('--bridge-rows', required=True)
    ap.add_argument('--slice-pairs', required=True)
    ap.add_argument('--expect-dir', required=True, help='gpu_engine/a2_expect (subdirectories per case directory)')
    ap.add_argument('--collector')
    ap.add_argument('--expected-dup-species', help='a2_expected_dup_species.json: the only permitted W refusal events (witnesses)')
    ap.add_argument('--p-setsource-cells', help='a2_p_setsource_cells.json, the frozen P/W skipped cells')
    ap.add_argument('--p-lawdependent-cells', help='A2-P-LAWDEP-CELLS.7a830c8f.json, the registered 51-cell Python-reader law-3 exclusion list')
    ap.add_argument('--manifest-module', help='gpu_engine/a2_manifest.py, loaded by path')
    ap.add_argument('--manifest', help='a2_manifest.json')
    ap.add_argument('--roster', help='gpu_engine/a2_registration/a2_run_roster.json: the frozen run roster (order = roster order)')
    ap.add_argument('--coverage-out', help='write the merged first-activation ledger (coverage.json) here')
    ap.add_argument('--guard', help="the source guard's verdict (guard.json)")
    ap.add_argument('--guard-branches', help="the guard's branch table (a2_source_guard_branches.table_document() as JSON)")
    ap.add_argument('--legality-receipts', help='the legality receipts (one registered checker) the legal scenarios point to')
    ap.add_argument('--legal-scenarios', help='gpu_engine: the legal owner-stream scenarios carrying a2_guard_keys')
    ap.add_argument('--guard-scenarios', help='gpu_engine/a2_witnesses/guard: the directed witnesses with their a2_guard')
    ap.add_argument('--witnessed-roster', help='the externally registered 40,000-game roster the qualifying verdict binds to')
    ap.add_argument('--a2-bridge-roster', help='the separate A2 bridge roster (4,000 or 1,600 pairs, A2-BRIDGE-AMENDMENT-v2)')
    ap.add_argument('--a2-bridge-choice', help='the registered pre-submission choice record selecting 4,000 or 1,600 for A2')
    ap.add_argument('--branch-legal-coverage', help='the registered per-branch legal coverage (absent | legal cases)')
    ap.add_argument('--w-equivalence-receipt', help='the registered two-construction W equivalence receipt')
    ap.add_argument('--replay-receipt', help='the registered online-vs-offline replay-equality receipt')
    ap.add_argument('--consumed-registration', help='the registered runtime registration: dex root (head, compiled tree, '
                                                    'per-site paths) and the Node binaries')
    ap.add_argument('--control-allowlist', help='the registered patch/shim allowlist of the historical controls')
    ap.add_argument('--nseat-expected', help='the seat control\'s frozen expected ownership differences on the pre-fix tree')
    ap.add_argument('--plan', required=True, help='an archived frozen copy of the acceptance plan (registration/); it must hold '
                    'every section the evaluator relies on, and its sha256 gates the authored law_posterior tolerance')
    ap.add_argument('--belief-universe', action='append',
                    help='a2_belief_universe*.json (repeatable): a declared witness universe of belief facts; each run with '
                         'belief facts names its file by sha256 in run.json belief_universe_sha256')
    ap.add_argument('--applicability')
    ap.add_argument('--capabilities')
    ap.add_argument('--out')
    ap.add_argument('--recheck')
    args = ap.parse_args(argv)
    try:
        result = evaluate(args)
        text = canonical(result) + '\n'
        if args.recheck:
            stored = Path(args.recheck)
            if not stored.is_file():raise Refuse(f'missing {stored}')
            if stored.read_text() != text:
                print('recheck: the stored verdict differs from the recomputed one', file=sys.stderr);return 1
        if args.out:Path(args.out).write_text(text)
        print(json.dumps(dict(verdict=result['verdict'], failures=len(result['failures']))))
        return 0 if result['verdict'] == 'pass' else 1
    except Refuse as exc:
        print(f'refused: {exc}', file=sys.stderr);return 2


if __name__ == '__main__':
    raise SystemExit(main())
