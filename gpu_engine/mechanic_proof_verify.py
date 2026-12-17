"""Verifier core of the Gen 3 proof lane: the registered receipt verifier for harness ``mechanic_proof.v1``.

A *mechanic proof record* (schema :data:`RECORD_SCHEMA`) is written once per proof family to
``gpu_engine/mechanic_proofs/<family>.json`` by the builder and pinned by family in
``gpu_engine/mechanic_proof_manifest.json``. That manifest is pinned in turn by the literal manifest pin of this module.

What this module trusts, and what it does not
=============================================
It trusts five things only:

1. this module's reviewed logic;
2. the reviewed family specification ``gpu_engine/proof_families.json`` (PV2), whose exact bytes must hash to the
   literal :data:`FAMILY_TABLE_SHA256` and to the record's ``family_table_sha256``;
3. the reviewed source-closure list (:data:`SOURCE_CLOSURE_FILES` and :data:`SOURCE_CLOSURE_PATTERNS`), expanded
   against the current tree;
4. the literal manifest pin;
5. the literal current-v5-base pin :data:`V5_BASE_CONTRACT_DESCRIPTOR_SHA256` (the v5 contract-descriptor digest a
   v6 declaration extends), which a stdlib verifier cannot recompute without importing the heavyweight contract.

Both new literal pins are None until a named, reviewed refresh sets them; while either is None every record refuses
(fail closed, like the empty manifest).

It trusts nothing a record says about itself:

* **Expected coverage comes from the specification, not from the record** (:func:`expected_coverage`).
* **A digest of a PASS is not a re-derived PASS.** Every verdict is recomputed from the normalized evidence
  certificate (:func:`derive_state_verdict`, :func:`derive_public_verdict`, :func:`derive_three_reader_verdict`). The
  stored ``verdict`` is compared with the derived verdict, never used.
* **Final means compiled GPU execution** (code review V1). The public backend is a closed identity
  (:data:`PUBLIC_BACKENDS`); a final record needs ``public.mode == "compiled"``, ``public.backend == "gpu"`` and an
  execution certificate (platform ``gpu``, at least one compiled step function, no eager step call) whose digest is
  the bound ``artifacts.public_execution``. A compiled-CPU run, or an eager run labelled compiled, refuses.
* **No unresolved deferred obligation in a final record** (V2). A cross-family obligation aimed at a family that is
  not ``TODAY``, and a conditional re-proof whose wire batch is still pending (some ``WAIT`` family names it), are
  deferred: a provisional record names every one of them in ``numerical.deferred``; a final record refuses while any
  exists. A conditional whose wire batch has retired becomes a mandatory requirement ``reproof:<batch>:<obligation>``
  whose ``admission`` links the admission fragment (a ``gpu_engine/ported/*.json`` closure file, by digest).
* **A whole view is every compared cell of all five fields and every declared block** (V3, author ruling 9
  OVERTURNED). The seven oracle groups are not a whole view. A whole-view case carries the actual oracle mask as five
  bitmaps that must all be full, names every declared block, and names the reviewed B07 case of its lane kind; the
  three B07 case definitions and the cohort result are bound by name from the reducer report.
* **Reader input keys are recomputed** (V4): the comparison key of a case's step is derived here from the step's five
  fields (contract version, observer, own request, owning prefix, table selection; the reducer's ``comparison_key``)
  and every reader's ``inputs`` must equal it.
* **Cases and controls are joined to captured steps** (V5, ruling 12). Every case has a unique
  ``(capture, scenario, lane, normalized step, observer)`` address, its actual expected mask and real reducer case
  ids; controls name the compared steps and carry digests that must equal the recomputed keys, the views' hidden-state
  digests and the cases' full views; mixed-order groups use the actual first movers captured at one step.
* **Execution witnesses** (V6): an integration, reveal or downstream case links the step at which the member was
  observed executing; the case must sit at that step or at the first actionable request after it.
* **Chance evidence is structured** (V7): every scenario lane carries its pinned chance contract; required rolls,
  draw/no-draw, bounds and threshold outcomes are derived against it, so an omitted required roll or an inconsistent
  threshold refuses even when ``witnessed`` is true.
* **The specification chooses mutation or non-table witness** (V8, author ruling 7 AMENDED): an ability or item
  member's class in the reviewed table's ``spec.member_checks`` (``table`` with its leaves, or ``non_table`` with its
  witness), not the record, chooses; the record must match it, and an unclassified member is never PROVEN. A move
  member classified ``move_row`` needs a detected own-row mutation.
* **Artifacts and sources are joined** (V9, author rulings 8 and 10 AMENDED): the harness policy and contract digests
  equal their closure entries; the reducer's source bindings name closure files by digest, distinct per reader, with
  the live reader the reviewed adapter; scenarios, the table-row artifact, captures, report, declaration and
  admissions are bound to one execution; ``gpu_engine/effect_probes/*.json`` is in the closure.
* **Table equality is re-derived** (V10): each move member carries the resolved simulator and compiled-engine row
  projections (:data:`MOVE_ROW_PROJECTION`) and its handler coverage; equality is computed here and the rows are bound
  by ``artifacts.table_rows``. A record-supplied ``rows_equal`` is refused as malformed.
* **The declaration digest is re-derived in stdlib** (ruling 10): the record carries the declaration payload (v5 base
  and block payloads); its digest is recomputed (``V6Declaration.v6_digest``'s canonical payload), the base must be
  the pinned current v5 base, and ``public.declaration_sha256`` and ``three_reader.bindings.declaration_sha256`` must
  both equal it, while the reducer report carries null for an empty declaration and the digest otherwise.
* **One normalized step domain** (ruling 12): the initial boundary is step 0 and capture step ``k`` is step ``k+1``;
  every view preserves the original capture step id and raw capture index.
* **Source closure is the reviewed fixed list** (ruling 13): every named file must exist, including the live adapter
  ``src/pokezero/v6_live_python_view.py``. There is no omission of absent files and no synthetic digest.
* **B2_LIMIT never earns PROVEN**; a refused or missing required view never passes.

What it cannot check. It cannot open the artifacts it binds by digest (captures, the raw reducer report, the execution
log): it checks that every join the record states is consistent with the digests and with the evidence it re-derives.
It cannot prove that a cited equivalence is true, that a reader executed the code its source binding names, or that a
named witness string means what it says; it checks presence, shape, specification identity and the joins.

There is no digest cycle. Records bind this module's *logic digest* (:func:`verifier_logic_sha256`): the sha256 of
this file with the one manifest-pin assignment line normalized to 64 zeros.

The module never relabels a diagnostic record.

Dependency-light: stdlib only, plus the stdlib-only ``gpu_engine.mechanics_pin``; ``gpu_engine.ported`` is imported
lazily, only to cross-check the ``#noeffect`` bridge.

PUBLIC INTERFACE
================
Registry (PV6): ``RECEIPT_VERIFIERS = {HARNESS_NAME: mechanic_proof_verify.verify_receipt}``.

``verify_receipt(kind, key, receipt) -> True`` or a named :class:`MechanicProofRefused`.

Builder (PV5): ``check_record(record_bytes, *, root=None, family_table_pin=<literal>, v5_base_pin=<literal>)``,
``dump_record``, ``evidence_of``, the three ``derive_*`` functions, ``expected_coverage``, ``required_pairs``,
``branch_requirements``, ``source_closure``, ``source_digest``, ``verifier_logic_sha256``, ``case_declaration_sha256``,
and the derivation helpers the builder must reproduce exactly: ``comparison_key``, ``lane_identity_sha256``,
``scenario_set_sha256``, ``table_rows_sha256``, ``declaration_sha256``, ``mask_hex``, ``full_mask_hex``,
``oracle_mask_sha256``, ``report_sha256``, ``chance_outcome``.

THE FAMILY SPECIFICATION FORMAT (``pokezero.mechanic_proof.families.v1``)
=========================================================================
Strict ASCII JSON, no duplicate key. Objects hold exactly the keys shown (``?`` optional)::

    {schema, note, spec: {simulator_commit, universe, status_values, branch_codes, branch_codes_ext, basis_values,
                          lane_values, obligation_codes, order_rule, authoring, wire_batches, noeffect, exceptions,
                          OPTIONAL...},
     families: {id: {status, wire_batch, members, representatives, branches, riders: [], notes?,
                     spec: {census, members: {key: MEMBER},
                            branches_ext?, order_unreachable?: [{branch, order, reason}],
                            witnesses?, cross_family?: [{family, obligation}],
                            conditional_reproofs?: [{wire_batch, obligation}],
                            candidate_equivalence?, varying?, decision?, candidate_wire_batch?}}}}
    MEMBER = {basis, lane: "NUM+P1+P2", obligations? (ability/item), equivalence?, engine?, sim?, witness?,
              row_read?, type?, iv?}

OPTIONAL top-level ``spec`` keys (the order-feasibility, boundary and numerical-classification additions of the table
amendment; each strictly validated when present)::

    order_subjects?:            {action, holder, entry_handler, residual_event: str}          # exactly these four
    order_witnesses?:           {[a-z][a-z0-9_]*: str}
    order_infeasibility_rules?: {[a-z][a-z0-9_]*: {reason: str, sim: str with a path:line citation}}
    numerical_classes?:         {move_row, table, non_table, await_wire: str}                 # exactly these four
    boundary_rule?:             str
    order_models?:              {family: {subject: order_subjects key, witness: order_witnesses key,
                                          infeasible?: [{branch: lane branch, order, rule: rule id}],
                                          dropped?: [{branch: a lane code the family no longer lists, rule}],
                                          branches?: {lane branch: {subject, witness}}, note?: str}}
                                # needs order_subjects, order_witnesses and order_infeasibility_rules; the infeasible
                                # cells must equal the family's order_unreachable cells, each with its rule's reason
    member_checks?:             {family: {member key: {numerical: NUMERICAL,
                                                       boundaries?: [{case: str, sim: path:line citation}]}}}
                                # needs numerical_classes; members of that family only (a subset is allowed)
    NUMERICAL = {class: "move_row"}                         # move members only
              | {class: "table", leaves: [path, ...]}       # ability/item: record mutation_leaf "<path>[<index>]"
              | {class: "non_table", witness: str}          # ability/item: the record names exactly this witness
              | {class: "await_wire", wire_batch: Wnn}      # ability/item: a TODAY family with one is not provable
    # A wire batch id (a key of spec.wire_batches) is Wnn or Wnn + one lowercase letter (W03b); its full name is the id
    # itself or the id + '-' + more.

Each boundary case ``i`` (0-based, in table order) of member ``key`` derives the requirement ``boundary:<key>:<i>``
(kind ``boundary``). The order models are parsed and cross-checked only: deriving each cell's order from the captured
event-order witness is not implemented here.

THE RECORD (``pokezero.mechanic_proof.record.v1``; every object holds exactly the keys shown)
=============================================================================================
::

    schema, mode: provisional|final, family, family_table_sha256
    keys             [{kind, key, bridge, integration_lane: [scenario, lane],
                       table_comparison: null | {projection: MOVE_ROW_PROJECTION,                # move members only
                                                 simulator: {MOVE_ROW_FIELDS}, engine: {MOVE_ROW_FIELDS},
                                                 handlers: [{scope: move|condition|self, name, coverage}]},
                       obligations: null | {control: {holder, control}, numerical: {lane, mutation_leaf, witness},
                                            reveal: {lane, step}, downstream: {lane, step}}}]   # ability/item only
    representatives  [{kind, key}]
    simulator        {showdown_commit, compiled_tree, checks: {...}, certified}
    engine           {source_commit, source_clean: true, ported_digest, pool_sha256, move_table_sha256}
    harness          {name, version, policy_sha256 (== sources[HARNESS_POLICY_PATH]),
                      contract_sha256 (== sources[HARNESS_CONTRACT_PATH])}
    sources          {path: sha256}            # exactly source_closure(root)
    artifacts        {ARTIFACTS: sha256 each}
    execution        {numerical_run_id, public_run_id (distinct), scenario_set_sha256 (== scenario_set_sha256(scenarios)),
                      admissions: [{fragment: gpu_engine/ported/*.json, sha256 (== sources[fragment])}]}
    declaration      {base: {observation_schema, training_schema, contract_descriptor_sha256},
                      blocks: [block payload with exactly DECLARATION_BLOCK_KEYS]}
    scenarios        [{name, seed, steps, legs, lanes: [{lane, mechanic, branch, user_order, subject, lane_kind,
                       teams_sha256, driver_sha256, force: {coord: int},
                       chance_plan: [{step >= 1, event, role, coordinate, draw: int|null, bound >= 1,
                                      threshold: int|null, outcome: success|failure|null}]}]}]
    numerical        {lanes: [{scenario, lane, run_id, identity_sha256, terminal, executed, branch_witnesses,
                               effect_witnesses: [str], requests, comparisons: [{step, equal}],
                               chance: [{step, event, role, coordinate, draw, threshold, witnessed}],
                               unmapped_state, flags}],
                      requirements: [{name, kind, met, detail, witnesses: [{scenario, lane, step}],
                                      admission: null | {fragment, sha256}}],
                      deferred: [name], mutations: [{leaf, key, detected, errored}]}
    public           {mode: eager|compiled, backend: cpu|gpu, contract_version,
                      execution: {platform: cpu|gpu, compiled, device_kind, compiled_functions, eager_step_calls,
                                  execution_sha256},
                      table_selection_sha256, declaration_sha256,
                      lanes: [{scenario, lane, run_id, identity_sha256, observers: {p1: [VIEW], p2: [VIEW]}}],
                      controls: [{observer, lanes: [[s, l], [s, l]], steps: [a, b], public_input_sha256: [a, b],
                                  hidden_state_sha256: [a, b], view_sha256: [a, b]}],
                      mixed_order: [{scenario, step, lanes: [lane, ...]}]}
    VIEW = {step, capture_step: null|int, capture_step_id, raw_index, boundary, request_sha256, owning_prefix_sha256,
            hidden_state_sha256, first_mover: null|0|1, observed_branch, execution_witnesses: [{kind, key}],
            status, state_equal, compared, differences, refusal}
    three_reader     {capture_version, reducer_version, report_sha256 (== report_sha256(report)),
                      report: {schema, passed, failures, capture_sha256, declaration_sha256: null|sha256,
                               declared_blocks, source_bindings: {READER or "oracle": "<closure path>@<sha256>"},
                               cases: [{case_id, added_by, lane_kind, blocks, facts: [{name, field, rows, columns}],
                                        attempted, compared, joint_match}]},
                      bindings: {declaration_sha256, vocabularies_sha256, item_mapping_sha256, feature_masks_sha256,
                                 table_selection_sha256},
                      cases: [{case_id, declaration: {family, keys, capture_sha256, scenario, lane, observer, step,
                                                      execution_step: null|int, oracle_groups, whole_view,
                                                      reducer_case_ids},
                               declaration_sha256, mask: {COMPARED_FIELDS: bitmap hex}, oracle_blocks: [block key],
                               oracle_mask_sha256 (== oracle_mask_sha256(mask, oracle_blocks)),
                               oracle_plan_sha256, oracle_consumed_sha256, inputs, full, masked: {READERS},
                               oracle_sha256, oracle_refusal, differences}]}
    verdict          {state, public, three_reader}

Bitmaps: field cells in row-major order; cell ``i`` is bit ``0x80 >> (i % 8)`` of byte ``i // 8``; padding bits zero;
lowercase hex (``mask_hex``).

The record carries digests only: any string that looks like an absolute path is refused.
"""
from __future__ import annotations

import hashlib
import importlib
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Iterable, Mapping, NamedTuple

from .mechanics_pin import ENGINE_MECHANICS_REVISION

# ---- Constants ----------------------------------------------------------------------------------------------------

RECORD_SCHEMA = 'pokezero.mechanic_proof.record.v1'
HISTORICAL_RECORD_SCHEMA = 'pokezero.move_proof.record.v2'               # move_proof.RECORD_SCHEMA
DIAGNOSTIC_RECORD_SCHEMAS = ('pokezero.move_proof.diagnostic_record.v2',)  # move_proof.DIAGNOSTIC_RECORD_SCHEMA
HARNESS_NAME = 'mechanic_proof.v1'
HARNESS_VERSION = 1
REDUCER_SCHEMA = 'pokezero.v6-reader-parity.v2'                          # v6_reader_parity.SCHEMA
READERS = ('training_device', 'wire_fold', 'live_python')                # == proof_capture.READERS
ORACLE_BINDING = 'oracle'
SOURCE_BINDING_NAMES = READERS + (ORACLE_BINDING,)                       # v6_reader_parity.READERS + (ORACLE,)
OBSERVERS = ('p1', 'p2')
OBSERVER_SIDE = MappingProxyType({'p1': 0, 'p2': 1})
PROVISIONAL = 'provisional'
FINAL = 'final'
RECORD_MODES = (PROVISIONAL, FINAL)
PUBLIC_MODES = ('eager', 'compiled')
COMPILED = 'compiled'
# The closed public backend identity (V1). A final record needs GPU.
PUBLIC_BACKENDS = ('cpu', 'gpu')
GPU = 'gpu'
# The independent oracle's covered cell groups (gpu_engine/proof_oracle.py GROUPS). They name the oracle's plan; they
# are NOT a whole view (proof_oracle.py refuses whole-view claims while cells are uncovered).
ORACLE_GROUPS = ('token_roles', 'attention', 'legal_actions', 'field_core', 'own_core', 'opponent_core', 'substitute')
# The capture's named refusal of a random-order lane's boundary with no first mover (proof_capture.py).
RANDOM_ORDER_NO_MOVER = 'RANDOM_ORDER_BOUNDARY_WITHOUT_MOVER'

# The five compared fields and their shapes (v6_reader_parity.FIELDS: V5_TOKENS = 29, CATEGORICAL_FEATURES = 41,
# NUMERIC_FEATURES = 132 from v5_contract; ACTION_COUNT = 9 from actions).
FIELD_SHAPES = MappingProxyType({'categorical_ids': (29, 41), 'numeric_features': (29, 132), 'token_type_ids': (29,),
                                 'attention_mask': (29,), 'legal_action_mask': (9,)})
COMPARED_FIELDS = tuple(FIELD_SHAPES)
# The comparison key's fields (v6_reader_parity.COMPARISON_KEY_FIELDS).
COMPARISON_KEY_FIELDS = ('contract_version', 'observer_side', 'own_request_sha256', 'owning_prefix_sha256',
                         'table_selection_sha256')
# The three reviewed B07 whole-view cases (v6_reader_parity.CASES), by name, with their lane kinds.
B07_BATCH = 'B07'
B07_CASES = (('v5.recorded_stream', 'recorded'), ('v5.scripted_lane', 'scripted'),
             ('v5.random_order_lane', 'random_order'))
B07_CASE_OF_LANE_KIND = MappingProxyType({kind: case_id for case_id, kind in B07_CASES})

# The v6 declaration payload (v6_contract._declaration_payload, _descriptor_payload) and the v5 base it extends.
V6_DECLARATION_SCHEMA = 'pokezero.v6.block_declaration.v1'
OBSERVATION_SCHEMA_VERSION_V6 = 'pokezero.observation.v6'
TRAINING_CONTRACT_SCHEMA_V6 = 'pokezero.training_contract.v6'
V5_OBSERVATION_SCHEMA = 'pokezero.observation.v5'
V5_TRAINING_SCHEMA = 'pokezero.training_contract.v5'
V5_BASE_KEYS = ('observation_schema', 'training_schema', 'contract_descriptor_sha256')
DECLARATION_BLOCK_KEYS = ('name', 'version', 'kind', 'carrier', 'entry', 'tokens', 'shape', 'columns', 'divisors',
                          'rank', 'rules', 'engine_facts', 'status', 'initial_weight', 'open')
# The literal pin of the current v5 base: the sha256 of the current v5 contract descriptor (v5_contract._sha of
# contract_descriptor()), written by a named, reviewed refresh. None: no declaration verifies (fail closed).
V5_BASE_CONTRACT_DESCRIPTOR_SHA256: str | None = None

# The agreed move-row projection (V10): the resolved simulator fields move_proof's facts script reads
# (gpu_engine/move_proof.py FACTS_SCRIPT), less the display name and the handler-name list (handlers are compared
# separately, as coverage).
MOVE_ROW_PROJECTION = 'pokezero.mechanic_proof.move_row.v1'
MOVE_ROW_FIELDS = ('id', 'type', 'category', 'basePower', 'accuracy', 'priority', 'pp', 'target', 'flags', 'status',
                   'volatileStatus', 'boosts', 'self', 'secondaries', 'critRatio', 'multihit', 'recoil', 'drain',
                   'ohko', 'damage', 'weather', 'sideCondition', 'slotCondition', 'pseudoWeather', 'ignoreImmunity',
                   'selfSwitch', 'forceSwitch', 'heal')
HANDLER_SCOPES = ('move', 'condition', 'self')
HANDLER_COVERAGE = ('HANDLED', 'POLICY_EXEMPT')

PROVEN_ORACLE_PATH = 'gpu_engine/proof_oracle.py'
LIVE_ADAPTER_PATH = 'src/pokezero/v6_live_python_view.py'
HARNESS_POLICY_PATH = 'gpu_engine/move_proof_policy.json'
HARNESS_CONTRACT_PATH = 'gpu_engine/move_proof_contract.py'

REPO_ROOT = Path(__file__).resolve().parents[1]
RECORDS_DIR = 'gpu_engine/mechanic_proofs'
VERIFIER_PATH = 'gpu_engine/mechanic_proof_verify.py'
MANIFEST_REL_PATH = 'gpu_engine/mechanic_proof_manifest.json'
MANIFEST_PATH = Path(__file__).resolve().with_name('mechanic_proof_manifest.json')
FAMILY_TABLE_PATH = 'gpu_engine/proof_families.json'
FAMILY_TABLE_SCHEMA = 'pokezero.mechanic_proof.families.v1'

# The literal pin of the reviewed family specification. While it is None every record refuses with
# FamilyTableNotPinned (fail closed, like the empty manifest).
FAMILY_TABLE_SHA256: str | None = None

# The manifest-pin holder: the next assignment is the only line verifier_logic_sha256 normalizes. It is the sha256 of
# the committed manifest's exact bytes; the empty manifest is the two bytes "{}".
MANIFEST_SHA256 = '44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a'

# The reviewed source closure (design verdict section 1; code review V9 and ruling 13). Named files must exist.
# Patterns are expanded against the current tree, one directory level each. The record's ``sources`` must equal the
# expansion.
SOURCE_CLOSURE_FILES = (
    # the reviewed verifier (bound by its logic digest) and the builder
    VERIFIER_PATH, 'gpu_engine/mechanic_proof.py',
    # the numerical harness, its policy and contracts
    'gpu_engine/move_proof.py', HARNESS_CONTRACT_PATH, HARNESS_POLICY_PATH,
    'gpu_engine/effect_probe.py', 'gpu_engine/effect_probe_device.py', 'gpu_engine/effect_probe_device_pins.json',
    # the JS simulator bridges, the owning-request capture and the chance adapter
    'gpu_engine/effect_probe.cjs', 'gpu_engine/proof_capture.py', 'gpu_engine/proof_capture_bridge.cjs',
    'gpu_engine/chance_hooks.cjs', 'gpu_engine/chance_consumers.py',
    # mechanics, public producers and the table compiler inputs
    'gpu_engine/transition.py', 'gpu_engine/mechanics.py', 'gpu_engine/mechanics_pin.py', 'gpu_engine/state.py',
    'gpu_engine/engine_device_public_hooks.py', 'gpu_engine/ported.py', 'gpu_engine/team_rows.cjs',
    'gpu_engine/generate_teams.cjs',
    # the independent oracle
    PROVEN_ORACLE_PATH,
    # training reader
    'gpu_engine/engine_device_trackers.py', 'gpu_engine/engine_device_observation.py', 'gpu_engine/v4_encoder.py',
    'gpu_engine/v6_observation.py',
    # wire reader
    'gpu_engine/public_wire.py', 'gpu_engine/public_field.py', 'gpu_engine/public_active.py',
    # live-play reader and its reviewed v5/v6 completion adapter (ruling 13: a REQUIRED closure file)
    'src/pokezero/showdown.py', 'src/pokezero/live_protocol_actor.py', LIVE_ADAPTER_PATH,
    # contracts, the reducer and its CLI
    'src/pokezero/v5_contract.py', 'src/pokezero/v6_contract.py', 'src/pokezero/v6_reader_parity.py',
    'scripts/v6_reader_parity.py',
)
SOURCE_CLOSURE_PATTERNS = (
    'gpu_engine/*.py',             # every engine module: mechanics, callbacks, public catalogs, readers, compiler
    'gpu_engine/*.cjs',            # simulator bridges, chance hooks, team generation
    'gpu_engine/*.mjs',
    'gpu_engine/ported/*.json',    # generation inputs: the ported fragments (the admission fragments)
    'gpu_engine/effect_probes/*.json',  # the scenario catalog effect_probe.Device.for_scenarios reads (V9)
    'src/pokezero/*.py',           # live reader, contracts, vocabularies, reducer
    'src/pokezero/data/*.json',    # data files (move mechanics, vocabulary declarations, property columns)
)
# Never in the closure: the manifest is the pin holder (a cycle otherwise); the family table is bound by its own pin.
SOURCE_CLOSURE_EXCLUDED = (MANIFEST_REL_PATH, FAMILY_TABLE_PATH)

ARTIFACTS = ('numerical_capture', 'public_capture', 'public_execution', 'reader_capture', 'reducer_input',
             'reducer_report', 'oracle_output', 'table_rows')
THREE_READER_BINDINGS = ('declaration_sha256', 'vocabularies_sha256', 'item_mapping_sha256', 'feature_masks_sha256',
                         'table_selection_sha256')

KINDS = ('move', 'ability', 'item')
HOLDER_KINDS = ('ability', 'item')
UNUSED_BRANCH = 'R'
BASE_BRANCH_CODES = ('S', 'F', 'M', 'P', 'U', 'I', 'O', 'H')
BRANCH_CODES = BASE_BRANCH_CODES + (UNUSED_BRANCH,)
EXT_BRANCH_CODES = ('D', 'Y', 'T', 'E', 'W', 'X', 'Z', 'K', 'L')
ORDER_BRANCH = 'O'
HIDDEN_BRANCH = 'H'
LANE_BRANCHES = ('S', 'F', 'M', 'P', 'U', 'I') + EXT_BRANCH_CODES
USER_ORDERS = ('first', 'second')
ORDER_SUBJECTS = ('action', 'holder', 'entry_handler', 'residual_event')
SUBJECT_ROLES = ('holder', 'control')
LANE_KINDS = ('recorded', 'scripted', 'random_order')  # == proof_capture.LANE_KINDS
RANDOM_ORDER = 'random_order'
SCRIPTED = 'scripted'
LEGS = ('numerical', 'public')
TODAY = 'TODAY'
WAIT = 'WAIT'
WAIT_OWNER_DECISION = 'WAIT_OWNER_DECISION'
FAMILY_STATUSES = (TODAY, WAIT, WAIT_OWNER_DECISION)
REPRESENTATIVE = 'REPRESENTATIVE'
UNRESOLVED = 'UNRESOLVED'
CITED_BASES = ('DEFINITION_IDENTITY', 'REVIEWED_EQUIVALENCE')
BASES = (REPRESENTATIVE,) + CITED_BASES + (UNRESOLVED,)
CITATION_FIELDS = ('equivalence', 'engine', 'sim')
LANE_OBLIGATION = 'NUM+P1+P2'
LANE_VALUES = (LANE_OBLIGATION,)
OBLIGATIONS = ('control', 'numerical', 'reveal', 'downstream')
# The machine-readable numerical classification of spec.member_checks (spec.numerical_classes in the table).
MOVE_ROW_CLASS = 'move_row'
TABLE_CLASS = 'table'
NON_TABLE_CLASS = 'non_table'
AWAIT_WIRE_CLASS = 'await_wire'
NUMERICAL_CLASSES = (MOVE_ROW_CLASS, TABLE_CLASS, NON_TABLE_CLASS, AWAIT_WIRE_CLASS)
MOVE_ROW_LEAF_PREFIX = 'row '          # move_proof's own-row mutation leaves ('row <path>')
_TOP_SPEC_OPTIONAL = ('order_subjects', 'order_witnesses', 'order_infeasibility_rules', 'numerical_classes',
                      'boundary_rule', 'order_models', 'member_checks')
EXCEPTION_STATUSES = ('EXCEPTION_DOUBLES_ONLY',)
DOUBLES_ONLY_MOVES = ('followme', 'helpinghand')
DEVICE_STATUSES = ('EXACT', 'B2_LIMIT', 'B2_REFUSED', 'MISMATCH', 'STATE_DIVERGED', 'NOT_COMPARED')
DEVICE_FAILED_STATUSES = ('B2_REFUSED', 'MISMATCH', 'STATE_DIVERGED')
DEVICE_UNPROVEN_STATUSES = ('B2_LIMIT', 'NOT_COMPARED')
VIEW_BOUNDARIES = ('initial', 'request', 'wait', 'terminal')
COMPARED_BOUNDARIES = ('initial', 'request')
EXACT = 'EXACT'
STATE_FAILED_STATUSES = ('MISMATCH', 'INITIAL_MISMATCH', 'ENGINE_INVALID_ACTION')
NUMERICAL_FLAGS = ('deferred', 'truncated', 'placeholder', 'patched')
REQUIREMENT_KINDS = ('boundary', 'interaction', 'coverage')
WITNESS_REQUIREMENT = 'witness:'
CROSS_FAMILY_REQUIREMENT = 'cross_family:'
REPROOF_REQUIREMENT = 'reproof:'
BOUNDARY_REQUIREMENT = 'boundary:'
DEFERRED_REPROOF = 'conditional_reproof:'
CHANCE_OUTCOMES = ('success', 'failure')

PROVEN = 'PROVEN'
THIN = 'THIN'
HARNESS_GAP = 'HARNESS_GAP'
FAILED = 'FAILED'
PASS = 'PASS'
FAIL = 'FAIL'
VERDICT_KEYS = ('state', 'public', 'three_reader')
REQUIRED_VERDICT = MappingProxyType({'state': PROVEN, 'public': PROVEN, 'three_reader': PASS})
RECEIPT_FIELDS = ('harness', 'record', 'record_sha256', 'showdown_commit', 'verdict')
RECEIPT_VERDICT = 'PROVEN'

# ---- Keys and the bridge ------------------------------------------------------------------------------------------

SHARED_ITEM_KEY = '#noeffect'
NOEFFECT_NAMES = frozenset((
    'belueberry blukberry clawfossil cornnberry diveball domefossil dragonscale durinberry enigmaberry fastball '
    'firestone friendball greatball grepaberry heavyball helixfossil hondewberry kelpsyberry leafstone levelball '
    'loveball lureball luxuryball magostberry masterball moonball moonstone nanabberry nestball netball nomelberry '
    'oldamber pamtreberry pinapberry pokeball pomegberry premierball qualotberry rabutaberry razzberry repeatball '
    'rootfossil safariball spelonberry sportball sunstone tamatoberry thunderstone timerball ultraball upgrade '
    'waterstone watmelberry wepearberry'
).split())
BATTLE_ITEMS = frozenset((
    'aguavberry apicotberry aspearberry blackbelt blackglasses brightpowder charcoal cheriberry chestoberry '
    'choiceband deepseascale deepseatooth dragonfang figyberry focusband ganlonberry hardstone iapapaberry kingsrock '
    'lansatberry laxincense leftovers leppaberry liechiberry lightball luckypunch lumberry machobrace magnet '
    'magoberry mentalherb metalcoat metalpowder miracleseed mysticwater nevermeltice oranberry pechaberry '
    'persimberry petayaberry poisonbarb quickclaw rawstberry salacberry scopelens seaincense sharpbeak shellbell '
    'silkscarf silverpowder sitrusberry softsand souldew spelltag starfberry stick thickclub twistedspoon whiteherb '
    'wikiberry mail'
).split())
ITEM_KEYS = (SHARED_ITEM_KEY,) + tuple(sorted(BATTLE_ITEMS))
HIDDEN_POWER = 'hiddenpower'
HIDDEN_POWER_TYPES = ('Bug', 'Dark', 'Dragon', 'Electric', 'Fighting', 'Fire', 'Flying', 'Ghost', 'Grass', 'Ground',
                      'Ice', 'Poison', 'Psychic', 'Rock', 'Steel', 'Water')
_HP_TYPE_OF_SUFFIX = MappingProxyType({t.lower(): t for t in HIDDEN_POWER_TYPES})
_HP_IV_BITS = (('hp', 1), ('atk', 2), ('def', 4), ('spe', 8), ('spa', 16), ('spd', 32))
_HP_TYPE_ORDER = ('Fighting', 'Flying', 'Poison', 'Ground', 'Rock', 'Bug', 'Ghost', 'Steel', 'Fire', 'Water', 'Grass',
                  'Electric', 'Psychic', 'Ice', 'Dragon', 'Dark')

_ID = re.compile(r'[a-z0-9]+')
_HEX64 = re.compile(r'[0-9a-f]{64}')
_HEX40 = re.compile(r'[0-9a-f]{40}')
_HEX_PREFIX = re.compile(r'[0-9a-f]{7,40}')
_HEX_ANY = re.compile(r'[0-9a-f]*')
_FAMILY_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_\-]*')
# A wire batch id is W + two digits, optionally followed by ONE lowercase letter for a sub-batch (W03b, W04b).
_SHORT_WIRE_BATCH = re.compile(r'W[0-9]{2}[a-z]?')
_WIRE_BATCH_NAME = re.compile(r'W[0-9]{2}[a-z]?(-[A-Za-z0-9]+)*')
_CITATION = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_./\-]*\.[A-Za-z0-9]+:[0-9]+')
_NAMED_CODE = re.compile(r'[A-Z][A-Z0-9_]*(:.*)?', re.S)
_REL_PATH = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.\-]*(/[A-Za-z0-9_][A-Za-z0-9_.\-]*)*')
_COORDINATE = re.compile(r'[a-z_][a-z0-9_]*(\.[0-9]+)*')
_CODE_ID = re.compile(r'[a-z][a-z0-9_]*')
_TABLE_LEAF = re.compile(r'(?P<path>[^\s\[\]]+)\[(?P<index>[0-9]+)\]')
_ADMISSION_FRAGMENT = re.compile(r'gpu_engine/ported/[A-Za-z0-9_\-]+\.json')
_SOURCE_BINDING = re.compile(r'(?P<path>[A-Za-z0-9_][A-Za-z0-9_./\-]*)@(?P<sha>[0-9a-f]{64})')
_RECORD_RECEIPT_PATH = re.compile(re.escape(RECORDS_DIR) + r'/([A-Za-z0-9][A-Za-z0-9_\-]*)\.json')
_ABSOLUTE = re.compile(r'(/|\\|~|[A-Za-z]:[\\/])')
_PIN_LINE = re.compile(rb"^MANIFEST_SHA256 = '[0-9a-f]{64}'$", re.M)
_PIN_LINE_NORMALIZED = b"MANIFEST_SHA256 = '" + b'0' * 64 + b"'"

_RECORD_KEYS = frozenset({'schema', 'mode', 'family', 'family_table_sha256', 'keys', 'representatives', 'simulator',
                          'engine', 'harness', 'sources', 'artifacts', 'execution', 'declaration', 'scenarios',
                          'numerical', 'public', 'three_reader', 'verdict'})
_FORBIDDEN_RECORD_KEYS = ('diagnostic', 'promotable', 'registry_eligible')


# ---- Refusals -----------------------------------------------------------------------------------------------------


class MechanicProofRefused(ValueError):
    """Every refusal of this module. The registry turns any of them into a refused receipt."""


class MalformedRecord(MechanicProofRefused):
    """The record (or a part of it) is not a well-formed record: a missing, extra, duplicate, unexpected or empty
    entry included."""


class ChanceContractRefused(MalformedRecord):
    """A scenario lane's pinned chance contract is inconsistent: a draw outside its bound, a threshold outcome that
    contradicts the draw, a no-draw entry with a threshold, or a force plan that disagrees with the contract."""


class StepDomainRefused(MalformedRecord):
    """A view outside the one normalized step domain (initial is 0, capture step k is k+1), or a repeated original
    capture step id or raw capture index."""


class DiagnosticRecordRefused(MechanicProofRefused):
    """A record carrying ``diagnostic``, ``promotable`` or ``registry_eligible``, or a diagnostic schema."""


class HistoricalRecordRefused(MechanicProofRefused):
    """A historical ``pokezero.move_proof.record.v2`` record."""


class ReceiptRefused(MechanicProofRefused):
    """The receipt itself is malformed, names another harness or verdict, or names a record no manifest pins."""


class RecordHashMismatch(MechanicProofRefused):
    """The record bytes, the receipt and the manifest do not agree on the record's sha256."""


class ManifestRefused(MechanicProofRefused):
    """The mechanic-proof manifest is malformed."""


class ManifestDigestMismatch(ManifestRefused):
    """The manifest bytes do not hash to the literal manifest pin."""


class SimulatorPinMismatch(MechanicProofRefused):
    """The record or receipt is not at the engine's pinned simulator commit, or an identity check is not true."""


class KeyRefused(MechanicProofRefused):
    """A kind or key that is not a registry key of its kind."""


class BridgeRefused(KeyRefused):
    """An engine key without a valid bridge to the simulator names."""


class KeyNotCovered(MechanicProofRefused):
    """The queried key is not one of the record's keys."""


class FamilyTableRefused(MechanicProofRefused):
    """The family specification is absent or malformed, or the record's family is not in it."""


class FamilyTableNotPinned(FamilyTableRefused):
    """No reviewed family specification is pinned (:data:`FAMILY_TABLE_SHA256` is None): no record verifies."""


class FamilyTablePinMismatch(FamilyTableRefused):
    """The family-table bytes, the literal pin and the record's ``family_table_sha256`` do not agree."""


class FamilyNotProvable(FamilyTableRefused):
    """The family is waiting (``WAIT`` or ``WAIT_OWNER_DECISION``) or is an exception that is never proven."""


class FamilyMismatch(FamilyTableRefused):
    """The record's keys or representatives differ from its family in the specification."""


class RidingArgumentRefused(MechanicProofRefused):
    """A move member whose re-derived compiled-engine row projection differs from the resolved simulator row
    projection, or a simulator handler without coverage."""


class ObligationEvidenceRefused(MechanicProofRefused):
    """Member evidence of the wrong shape or classification: an ability or item member without its four obligations,
    a move member carrying obligations, an obligation or integration lane in the wrong role or leg, or a numerical
    obligation that does not use the mutation or non-table witness the reviewed specification chose."""


class SourceClosureRefused(MechanicProofRefused):
    """The record's ``sources`` is not exactly the reviewed closure in the current tree, or a named closure file is
    missing."""


class SourceDigestMismatch(MechanicProofRefused):
    """A file the record binds changed, or the verifier has no single manifest-pin line."""


class DirtyTreeRefused(MechanicProofRefused):
    """The record was produced from a tree with uncommitted changes."""


class CaptureDigestMismatch(MechanicProofRefused):
    """A bound artifact digest differs from the digest the record's own evidence derives or names."""


class EvidenceBindingRefused(MechanicProofRefused):
    """A case, control, binding or join is not about this family, these keys, these captured steps, this declaration,
    these sources or this execution."""


class DeclarationBindingRefused(EvidenceBindingRefused):
    """The declaration payload is malformed, is not over the pinned current v5 base (or none is pinned), or its
    re-derived digest differs from a digest the record binds."""


class EligibilityRefused(MechanicProofRefused):
    """A final record without compiled GPU public evidence, an inconsistent execution certificate, or a mode that is
    not provisional or final."""


class DeferredObligationRefused(EligibilityRefused):
    """A deferred obligation not named exactly, or any unresolved deferred obligation in a final record."""


class ProvisionalRecordRefused(EligibilityRefused):
    """A provisional record can never be registered, whatever its evidence."""


class NotProven(MechanicProofRefused):
    """The verdict derived from the stored evidence is not ``{PROVEN, PROVEN, PASS}``; ``reasons`` names why."""

    def __init__(self, derived, reasons):
        self.derived = dict(derived)
        self.reasons = tuple(reasons)
        super().__init__(f'derived verdict {self.derived} is not {dict(REQUIRED_VERDICT)}: ' + '; '.join(self.reasons))


class VerdictMismatch(MechanicProofRefused):
    """The record's stored ``verdict`` differs from the verdict derived from its own evidence."""


# ---- Small checks -------------------------------------------------------------------------------------------------


def _fail(cls, where: str, message: str):
    raise cls(f'{where}: {message}')


def _dict(value: Any, keys: Iterable[str], where: str, cls=MalformedRecord) -> dict:
    keys = frozenset(keys)
    if type(value) is not dict or set(value) != keys:
        got = sorted(value) if type(value) is dict else type(value).__name__
        _fail(cls, where, f'must be an object holding exactly {sorted(keys)}, got {got}')
    return value


def _str(value: Any, where: str, cls=MalformedRecord) -> str:
    if type(value) is not str or not value.strip():
        _fail(cls, where, f'must be a non-empty str, got {value!r}')
    return value


def _int(value: Any, where: str, minimum: int = 0, cls=MalformedRecord) -> int:
    if type(value) is not int or value < minimum:
        _fail(cls, where, f'must be an int >= {minimum}, got {value!r}')
    return value


def _int_or_none(value: Any, where: str, minimum: int = 0, cls=MalformedRecord) -> int | None:
    return None if value is None else _int(value, where, minimum, cls)


def _bool(value: Any, where: str, cls=MalformedRecord) -> bool:
    if type(value) is not bool:
        _fail(cls, where, f'must be a bool, got {value!r}')
    return value


def _hex64(value: Any, where: str, cls=MalformedRecord) -> str:
    if type(value) is not str or _HEX64.fullmatch(value) is None:
        _fail(cls, where, f'must be 64 lowercase hex digits, got {value!r}')
    return value


def _hex64_or_none(value: Any, where: str, cls=MalformedRecord) -> str | None:
    return None if value is None else _hex64(value, where, cls)


def _list(value: Any, where: str, cls=MalformedRecord, *, nonempty: bool = True) -> list:
    if type(value) is not list or (nonempty and not value):
        _fail(cls, where, 'must be a ' + ('non-empty ' if nonempty else '') + 'list')
    return value


def _choice(value: Any, choices: tuple, where: str, cls=MalformedRecord) -> str:
    if type(value) is not str or value not in choices:
        _fail(cls, where, f'must be one of {choices}, got {value!r}')
    return value


def _strs(value: Any, where: str, cls=MalformedRecord, *, nonempty: bool = False) -> list:
    items = _list(value, where, cls, nonempty=nonempty)
    for i, item in enumerate(items):
        _str(item, f'{where}[{i}]', cls)
    return items


def _distinct_strs(value: Any, where: str, cls=MalformedRecord, *, nonempty: bool = False) -> tuple:
    items = _strs(value, where, cls, nonempty=nonempty)
    if len(set(items)) != len(items):
        _fail(cls, where, f'repeats an entry: {items!r}')
    return tuple(items)


def _named_code(value: Any, where: str, cls=MalformedRecord) -> str:
    if type(value) is not str or _NAMED_CODE.fullmatch(value) is None:
        _fail(cls, where, f'must be a named refusal code (CODE or CODE:detail), got {value!r}')
    return value


def _rel_path(value: Any, where: str, cls=MalformedRecord) -> str:
    if (type(value) is not str or _REL_PATH.fullmatch(value) is None
            or any(part in ('.', '..') for part in value.split('/'))):
        _fail(cls, where, f'must be a repository-relative path, got {value!r}')
    return value


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    """sha256 of a file's exact bytes."""
    return _sha256(Path(path).read_bytes())


class _DuplicateKey(ValueError):
    pass


def _pairs(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            raise _DuplicateKey(f'key {key!r} appears twice in one object')
        out[key] = value
    return out


def _no_constant(name):
    raise ValueError(f'non-finite number {name} is not allowed')


def _loads(raw: Any, where: str, cls) -> Any:
    """Decode one byte buffer as strict ASCII JSON: no duplicate key, no NaN or Infinity."""
    if type(raw) is not bytes:
        _fail(cls, where, f'must be bytes, got {type(raw).__name__}')
    try:
        text = raw.decode('ascii')
    except UnicodeDecodeError:
        _fail(cls, where, 'is not ASCII JSON')
    try:
        return json.loads(text, object_pairs_hook=_pairs, parse_constant=_no_constant)
    except ValueError as exc:
        raise cls(f'{where}: not valid JSON ({exc})') from None


def dump_record(record: Mapping) -> bytes:
    """The canonical bytes of a record (sorted keys, one-space indent, ASCII, no trailing newline)."""
    return json.dumps(record, sort_keys=True, indent=1, ensure_ascii=True, allow_nan=False).encode('ascii')


def dump_manifest(entries: Mapping[str, str]) -> bytes:
    """The canonical bytes of a manifest of ``{family: record sha256}``; the empty manifest is ``b'{}'``."""
    return json.dumps(dict(sorted(entries.items())), sort_keys=True, indent=1, ensure_ascii=True,
                      allow_nan=False).encode('ascii')


def _canonical(value: Any) -> bytes:
    """Compact canonical JSON bytes (sorted keys, separators ``,`` and ``:``, ASCII, finite): the same bytes as
    v6_contract._canonical."""
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('ascii')


def _canonical_digest(value: Any) -> str:
    return _sha256(_canonical(value))


def case_declaration_sha256(declaration: Mapping) -> str:
    """The digest that binds a three-reader case to its exact declaration (compact canonical JSON)."""
    return _canonical_digest(declaration)


def comparison_key(contract_version: str, observer_side: int, own_request_sha256: str, owning_prefix_sha256: str,
                   table_selection_sha256: str) -> str:
    """The reducer's comparison / no-leak key (v6_reader_parity.comparison_key): SHA-256 of the UTF-8 bytes of
    ``json.dumps({...}, sort_keys=True, separators=(',', ':'))`` over exactly :data:`COMPARISON_KEY_FIELDS`."""
    payload = {'contract_version': contract_version, 'observer_side': observer_side,
               'own_request_sha256': own_request_sha256, 'owning_prefix_sha256': owning_prefix_sha256,
               'table_selection_sha256': table_selection_sha256}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def lane_identity_sha256(scenario: str, seed: str, lane: Mapping) -> str:
    """The reviewed identity of one scenario lane (team, driver, force plan, chance contract and declaration): the
    canonical digest of ``{scenario, seed, lane}`` where ``lane`` is the record's lane declaration exactly. The
    numerical and the public run of a lane must both name it."""
    return _canonical_digest({'scenario': scenario, 'seed': seed, 'lane': lane})


def scenario_set_sha256(scenarios: Any) -> str:
    """The canonical digest of the record's ``scenarios`` list (the scenario declarations bound to the execution)."""
    return _canonical_digest(scenarios)


def table_rows_sha256(keys: Any) -> str:
    """The digest ``artifacts.table_rows`` binds: the canonical digest of the list of
    ``{kind, key, table_comparison}`` for every key entry with a table comparison, sorted by (kind, key)."""
    rows = sorted(({'kind': e['kind'], 'key': e['key'], 'table_comparison': e['table_comparison']}
                   for e in keys if e.get('table_comparison') is not None), key=lambda r: (r['kind'], r['key']))
    return _canonical_digest(rows)


def declaration_payload(base: Mapping, blocks: Any) -> dict:
    """The canonical declaration payload (v6_contract._declaration_payload) of a v5 base and block payloads."""
    return {'schema': V6_DECLARATION_SCHEMA, 'observation_schema': OBSERVATION_SCHEMA_VERSION_V6,
            'training_schema': TRAINING_CONTRACT_SCHEMA_V6, 'base': dict(base), 'blocks': list(blocks)}


def declaration_sha256(base: Mapping, blocks: Any) -> str:
    """``V6Declaration(blocks, base).v6_digest`` re-derived in stdlib: sha256 of the canonical declaration payload.
    With ``blocks == []`` this is the empty declaration's digest over ``base``."""
    return _canonical_digest(declaration_payload(base, blocks))


def report_sha256(report: Mapping) -> str:
    """The digest of the bound reducer-report projection (``three_reader.report``): its canonical digest."""
    return _canonical_digest(report)


def chance_outcome(draw: int, threshold: int | None) -> str | None:
    """The outcome of a threshold roll (sim/prng.ts ``randomChance(n, d)`` is ``random(d) < n``): ``success`` when
    the draw is below the threshold, ``failure`` otherwise, None for a roll without a threshold."""
    if threshold is None:
        return None
    return 'success' if draw < threshold else 'failure'


def _field_cells(field: str) -> int:
    n = 1
    for d in FIELD_SHAPES[field]:
        n *= d
    return n


def mask_hex(bits: Iterable[Any]) -> str:
    """The bitmap hex of a row-major sequence of cell flags (cell ``i`` is bit ``0x80 >> (i % 8)`` of byte
    ``i // 8``; padding bits zero)."""
    flags = [bool(b) for b in bits]
    out = bytearray((len(flags) + 7) // 8)
    for i, flag in enumerate(flags):
        if flag:
            out[i // 8] |= 0x80 >> (i % 8)
    return out.hex()


def full_mask_hex(field: str) -> str:
    """The bitmap of every cell of a compared field."""
    return mask_hex([True] * _field_cells(field))


def oracle_mask_sha256(mask: Mapping, blocks: Any) -> str:
    """The digest that binds a case's oracle mask: the canonical digest of ``{fields: mask, blocks: blocks}``."""
    return _canonical_digest({'fields': {f: mask[f] for f in COMPARED_FIELDS}, 'blocks': list(blocks)})


def _mask_cells(value: Any, field: str, where: str) -> frozenset:
    n = _field_cells(field)
    size = (n + 7) // 8
    if type(value) is not str or len(value) != 2 * size or _HEX_ANY.fullmatch(value) is None:
        _fail(MalformedRecord, where, f'must be {2 * size} lowercase hex digits (a bitmap of {n} cells)')
    data = bytes.fromhex(value)
    for i in range(n, 8 * size):
        if data[i // 8] & (0x80 >> (i % 8)):
            _fail(MalformedRecord, where, 'sets a padding bit beyond the field\'s cells')
    return frozenset(i for i in range(n) if data[i // 8] & (0x80 >> (i % 8)))


def _fact_cells(field: str, rows: tuple | None, columns: tuple | None) -> frozenset:
    shape = FIELD_SHAPES[field]
    rr = range(shape[0]) if rows is None else rows
    if len(shape) == 1:
        return frozenset(rr)
    cc = range(shape[1]) if columns is None else columns
    return frozenset(r * shape[1] + c for r in rr for c in cc)


def _tree_file(root: Path, rel: str, where: str) -> Path:
    rel = _rel_path(rel, where)
    base = Path(root).resolve()
    path = (base / rel).resolve()
    try:
        path.relative_to(base)
    except ValueError:
        _fail(MalformedRecord, where, f'{rel!r} resolves outside the tree')
    return path


def _refuse_absolute(value: Any, where: str) -> None:
    """Records carry digests only (the repository is public): refuse any string that looks like an absolute path."""
    if type(value) is str:
        if _ABSOLUTE.match(value):
            _fail(MalformedRecord, where, f'carries an absolute path {value!r}; records carry digests only')
    elif type(value) is dict:
        for k, v in value.items():
            _refuse_absolute(k, f'{where} key')
            _refuse_absolute(v, f'{where}.{k}')
    elif type(value) is list:
        for i, v in enumerate(value):
            _refuse_absolute(v, f'{where}[{i}]')


# ---- Keys and the bridge ------------------------------------------------------------------------------------------


class Bridge(NamedTuple):
    """The simulator names an engine key stands for."""
    simulator_ids: tuple
    hidden_power_type: str | None

    def as_json(self) -> dict:
        return {'simulator_ids': list(self.simulator_ids), 'hidden_power_type': self.hidden_power_type}


def _check_kind(kind: Any) -> str:
    if type(kind) is not str or kind not in KINDS:
        raise KeyRefused(f'kind must be one of {KINDS}, got {kind!r}')
    return kind


def check_key(kind: str, key: str) -> str:
    """The key itself if it is a registry key of its kind; otherwise :class:`KeyRefused` (or :class:`BridgeRefused`)."""
    kind = _check_kind(kind)
    if kind == 'item':
        if type(key) is str and key in ITEM_KEYS:
            return key
        if type(key) is str and key in NOEFFECT_NAMES:
            raise BridgeRefused(f'item key {key!r} is a no-effect name; the 54 share one engine id and are keyed '
                                f'{SHARED_ITEM_KEY!r}')
        raise KeyRefused(f'item key {key!r} is not {SHARED_ITEM_KEY!r} or one of the 61 battle items')
    if type(key) is not str or _ID.fullmatch(key) is None:
        raise KeyRefused(f'{kind} key {key!r} is not a Showdown id ([a-z0-9]+)')
    if kind == 'move' and key.startswith(HIDDEN_POWER) and key != HIDDEN_POWER \
            and key[len(HIDDEN_POWER):] not in _HP_TYPE_OF_SUFFIX:
        raise BridgeRefused(f'move key {key!r} is not a Gen 3 typed Hidden Power (types {HIDDEN_POWER_TYPES})')
    return key


def bridge_key(kind: str, key: str) -> Bridge:
    """The bridge from an engine key to the simulator names its proof covers."""
    key = check_key(kind, key)
    if kind == 'move' and key.startswith(HIDDEN_POWER) and key != HIDDEN_POWER:
        return Bridge((HIDDEN_POWER,), _HP_TYPE_OF_SUFFIX[key[len(HIDDEN_POWER):]])
    if kind == 'item' and key == SHARED_ITEM_KEY:
        return Bridge(tuple(sorted(NOEFFECT_NAMES)), None)
    return Bridge((key,), None)


def key_of_simulator(kind: str, simulator_id: str, hidden_power_type: str | None = None) -> str:
    """The reverse bridge: the engine key of a simulator name."""
    kind = _check_kind(kind)
    if type(simulator_id) is not str or _ID.fullmatch(simulator_id) is None:
        raise KeyRefused(f'simulator {kind} id {simulator_id!r} is not a Showdown id ([a-z0-9]+)')
    if hidden_power_type is not None and (kind != 'move' or simulator_id != HIDDEN_POWER):
        raise BridgeRefused(f'a Hidden Power type is given only with the move {HIDDEN_POWER!r}, not {kind} '
                            f'{simulator_id!r}')
    if kind == 'move':
        if simulator_id == HIDDEN_POWER:
            if hidden_power_type is None:
                return HIDDEN_POWER
            if hidden_power_type not in HIDDEN_POWER_TYPES:
                raise BridgeRefused(f'Hidden Power type {hidden_power_type!r} is not a Gen 3 Hidden Power type')
            return HIDDEN_POWER + hidden_power_type.lower()
        if simulator_id.startswith(HIDDEN_POWER):
            raise BridgeRefused(f'{simulator_id!r} is a typed placeholder; the simulator plays it as {HIDDEN_POWER!r} '
                                'with a type, so bridge it from (hiddenpower, type)')
        return simulator_id
    if kind == 'item':
        if simulator_id in NOEFFECT_NAMES:
            return SHARED_ITEM_KEY
        if simulator_id in BATTLE_ITEMS:
            return simulator_id
        raise KeyRefused(f'item {simulator_id!r} is not a Gen 3 no-effect or battle item')
    return simulator_id


def hidden_power_type_of_ivs(iv: Mapping) -> str:
    """The Gen 3 Hidden Power type of an IV spread ``{hp, atk, def, spa, spd, spe}`` (sim/dex.ts:324-358)."""
    return _HP_TYPE_ORDER[sum(bit * (iv[stat] % 2) for stat, bit in _HP_IV_BITS) * 15 // 63]


_PORTED_MODULE = (__package__ or 'gpu_engine') + '.ported'


def _check_noeffect_against_ported() -> None:
    try:
        module = importlib.import_module(_PORTED_MODULE)
    except Exception as exc:  # noqa: BLE001 - an unloadable ported list bridges nothing
        raise BridgeRefused(f'{SHARED_ITEM_KEY!r} cannot be bridged: {_PORTED_MODULE} does not load '
                            f'({type(exc).__name__}: {exc})') from None
    names = getattr(module, 'GEN3_NOEFFECT_ITEMS', None)
    shared = getattr(module, 'SHARED_NOEFFECT_ITEM', None)
    if type(names) is not frozenset or names != NOEFFECT_NAMES or shared != SHARED_ITEM_KEY:
        raise BridgeRefused(f'{SHARED_ITEM_KEY!r} cannot be bridged: the 54 names differ from '
                            f'{_PORTED_MODULE}.GEN3_NOEFFECT_ITEMS (or its shared key is not {SHARED_ITEM_KEY!r})')


def _ref(value: Any, where: str, cls=MalformedRecord) -> tuple:
    entry = _dict(value, ('kind', 'key'), where, cls)
    kind = entry['kind']
    if type(kind) is not str or kind not in KINDS:
        _fail(cls, where, f'kind must be one of {KINDS}, got {kind!r}')
    return kind, check_key(kind, entry['key'])


def _refs(value: Any, where: str, cls=MalformedRecord, *, nonempty: bool = True) -> tuple:
    items = _list(value, where, cls, nonempty=nonempty)
    refs = tuple(_ref(v, f'{where}[{i}]', cls) for i, v in enumerate(items))
    if len(set(refs)) != len(refs):
        _fail(cls, where, 'repeats a key')
    return refs


# ---- The family specification -------------------------------------------------------------------------------------


class MemberSpec(NamedTuple):
    """One member's entry of ``spec.members``."""
    ref: tuple
    basis: str
    lane: str
    obligations: Mapping | None
    citations: Mapping | None


class MemberCheck(NamedTuple):
    """One member's entry of the optional ``spec.member_checks``."""
    numerical: tuple                  # (class, value): ('move_row', None) | ('table', leaves) |
                                      # ('non_table', witness) | ('await_wire', wire batch)
    boundaries: tuple                 # ((case, sim), ...)


class OrderModel(NamedTuple):
    """One family's entry of the optional ``spec.order_models`` (parsed and cross-checked; not yet a cell witness)."""
    subject: str
    witness: str
    infeasible: Mapping               # (branch, order) -> rule id
    dropped: Mapping                  # branch -> rule id
    branches: Mapping                 # lane branch -> (subject, witness)


class FamilyEntry(NamedTuple):
    family: str
    kind: str
    census: str
    status: str
    wire_batch: str | None
    candidate_wire_batch: str | None
    decision: str | None
    members: tuple
    representatives: tuple
    branches: tuple
    branches_ext: tuple
    order_unreachable: Mapping
    member_specs: Mapping
    full_set: tuple
    witnesses: tuple
    cross_family: tuple
    conditional_reproofs: tuple       # ((wire batch, obligation), ...)
    candidate_equivalence: str | None
    varying: tuple
    notes: str | None


class ExceptionEntry(NamedTuple):
    exception: str
    kind: str
    status: str
    members: tuple
    singles_behaviour: Mapping


class FamilyTable(NamedTuple):
    families: Mapping
    assignments: Mapping
    exceptions: Mapping
    wire_batches: Mapping
    digest: str | None
    order_models: Mapping             # family -> OrderModel (only families the optional order_models lists)
    member_checks: Mapping            # family -> {member ref: MemberCheck} (only listed families and members)

    def family_of(self, kind: str, key: str) -> str:
        found = self.assignments.get((kind, key))
        if found is None:
            raise FamilyTableRefused(f'{kind} {key!r} is assigned to no family')
        return found


_TOP_KEYS = frozenset({'schema', 'note', 'spec', 'families'})
_TOP_SPEC_KEYS = frozenset({'simulator_commit', 'universe', 'status_values', 'branch_codes', 'branch_codes_ext',
                            'basis_values', 'lane_values', 'obligation_codes', 'order_rule', 'authoring',
                            'wire_batches', 'noeffect', 'exceptions'})
_UNIVERSE_KEYS = ('moves', 'hiddenpower_typed', 'move_keys', 'abilities', 'items', 'item_keys', 'shared_noeffect_key')
_NOEFFECT_KEYS = ('key', 'names_source', 'names_count', 'rule')
_FAMILY_KEYS = frozenset({'status', 'wire_batch', 'members', 'representatives', 'branches', 'riders', 'spec'})
_FAMILY_OPTIONAL = frozenset({'notes'})
_FAMILY_SPEC_REQUIRED = frozenset({'census', 'members'})
_FAMILY_SPEC_OPTIONAL = frozenset({'branches_ext', 'order_unreachable', 'witnesses', 'cross_family',
                                   'conditional_reproofs', 'candidate_equivalence', 'varying'})
_FAMILY_SPEC_OWNER_DECISION = frozenset({'decision', 'candidate_wire_batch'})
_MEMBER_REQUIRED = frozenset({'basis', 'lane'})
_MEMBER_OPTIONAL = frozenset({'obligations', 'witness', 'row_read', 'type', 'iv'}) | frozenset(CITATION_FIELDS)
_EXCEPTION_KEYS = ('id', 'kind', 'status', 'proven', 'members', 'basis')


def _table_ref(value: Any, where: str) -> tuple:
    try:
        return _ref(value, where, FamilyTableRefused)
    except KeyRefused as exc:
        raise FamilyTableRefused(f'{where}: {exc}') from None


def _table_refs(value: Any, where: str) -> tuple:
    items = _list(value, where, FamilyTableRefused)
    refs = tuple(_table_ref(v, f'{where}[{i}]') for i, v in enumerate(items))
    if len(set(refs)) != len(refs):
        _fail(FamilyTableRefused, where, 'repeats a key')
    return refs


def _code_block(value: Any, codes: tuple, where: str) -> None:
    if (type(value) is not dict or set(value) != set(codes)
            or any(type(v) is not str or not v.strip() for v in value.values())):
        _fail(FamilyTableRefused, where, f'must be an object of exactly {list(codes)} -> non-empty str')


def _parse_top_spec(value: Any, where: str) -> tuple:
    if (type(value) is not dict or not _TOP_SPEC_KEYS <= set(value)
            or not set(value) <= _TOP_SPEC_KEYS | set(_TOP_SPEC_OPTIONAL)):
        got = sorted(value) if type(value) is dict else type(value).__name__
        _fail(FamilyTableRefused, where, f'must hold {sorted(_TOP_SPEC_KEYS)} and optionally '
                                         f'{sorted(_TOP_SPEC_OPTIONAL)}, got {got}')
    spec = value
    commit = spec['simulator_commit']
    if type(commit) is not str or _HEX_PREFIX.fullmatch(commit) is None \
            or not ENGINE_MECHANICS_REVISION.startswith(commit):
        raise FamilyTableRefused(f'{where}.simulator_commit: {commit!r} is not a prefix of the engine pin '
                                 f'{ENGINE_MECHANICS_REVISION}')
    universe = _dict(spec['universe'], _UNIVERSE_KEYS, f'{where}.universe', FamilyTableRefused)
    counts = [universe[k] for k in _UNIVERSE_KEYS if k != 'shared_noeffect_key']
    if (any(type(n) is not int or n < 1 for n in counts) or universe['shared_noeffect_key'] != SHARED_ITEM_KEY
            or universe['hiddenpower_typed'] != len(HIDDEN_POWER_TYPES)
            or universe['move_keys'] != universe['moves'] + universe['hiddenpower_typed']
            or universe['items'] != len(BATTLE_ITEMS) or universe['item_keys'] != len(ITEM_KEYS)):
        _fail(FamilyTableRefused, f'{where}.universe', f'does not state the registry universe ({len(BATTLE_ITEMS)} '
                                                      f'battle items, {len(ITEM_KEYS)} item keys, '
                                                      f'{len(HIDDEN_POWER_TYPES)} typed Hidden Power keys, '
                                                      f'{SHARED_ITEM_KEY!r}): {universe!r}')
    for name, codes in (('status_values', FAMILY_STATUSES), ('branch_codes', BRANCH_CODES),
                        ('branch_codes_ext', EXT_BRANCH_CODES), ('basis_values', BASES),
                        ('lane_values', LANE_VALUES), ('obligation_codes', OBLIGATIONS)):
        _code_block(spec[name], codes, f'{where}.{name}')
    for name in ('order_rule', 'authoring'):
        _str(spec[name], f'{where}.{name}', FamilyTableRefused)
    batches = spec['wire_batches']
    if type(batches) is not dict or not batches:
        _fail(FamilyTableRefused, f'{where}.wire_batches', 'must be a non-empty object of wire batch -> full name')
    for short, full in batches.items():
        if (_SHORT_WIRE_BATCH.fullmatch(short) is None or type(full) is not str
                or _WIRE_BATCH_NAME.fullmatch(full) is None or not (full == short or full.startswith(short + '-'))):
            _fail(FamilyTableRefused, f'{where}.wire_batches',
                  f'{short!r} -> {full!r} is not a W + two digits (+ optional lowercase letter) id with its full name')
    noeffect = _dict(spec['noeffect'], _NOEFFECT_KEYS, f'{where}.noeffect', FamilyTableRefused)
    if noeffect['key'] != SHARED_ITEM_KEY or type(noeffect['names_count']) is not int \
            or noeffect['names_count'] != len(NOEFFECT_NAMES):
        _fail(FamilyTableRefused, f'{where}.noeffect', f'must state the one key {SHARED_ITEM_KEY!r} for the '
                                                      f'{len(NOEFFECT_NAMES)} no-effect names, got {noeffect!r}')
    for name in ('names_source', 'rule'):
        _str(noeffect[name], f'{where}.noeffect.{name}', FamilyTableRefused)
    exceptions = _list(spec['exceptions'], f'{where}.exceptions', FamilyTableRefused)
    return MappingProxyType(dict(batches)), exceptions


def _code_texts(value: Any, where: str, codes: tuple | None = None) -> Mapping:
    """An object of code -> non-empty description: exactly ``codes`` when given, else ``[a-z][a-z0-9_]*`` ids."""
    if codes is not None:
        _code_block(value, codes, where)
        return MappingProxyType(dict(value))
    if type(value) is not dict or not value:
        _fail(FamilyTableRefused, where, 'must be a non-empty object of id -> description')
    for k, v in value.items():
        if _CODE_ID.fullmatch(k) is None:
            _fail(FamilyTableRefused, where, f'id {k!r} is not [a-z][a-z0-9_]*')
        _str(v, f'{where}[{k!r}]', FamilyTableRefused)
    return MappingProxyType(dict(value))


def _parse_infeasibility_rules(value: Any, where: str) -> Mapping:
    if type(value) is not dict or not value:
        _fail(FamilyTableRefused, where, 'must be a non-empty object of rule id -> {reason, sim}')
    out = {}
    for rule, raw in value.items():
        at = f'{where}[{rule!r}]'
        if _CODE_ID.fullmatch(rule) is None:
            _fail(FamilyTableRefused, at, f'rule id {rule!r} is not [a-z][a-z0-9_]*')
        r = _dict(raw, ('reason', 'sim'), at, FamilyTableRefused)
        reason = _str(r['reason'], f'{at}.reason', FamilyTableRefused)
        if _CITATION.search(_str(r['sim'], f'{at}.sim', FamilyTableRefused)) is None:
            _fail(FamilyTableRefused, f'{at}.sim', f'{r["sim"]!r} carries no path:line citation')
        out[rule] = reason
    return MappingProxyType(out)


def _parse_order_models(value: Any, families: Mapping, subjects: Mapping, witnesses: Mapping, rules: Mapping,
                        where: str) -> Mapping:
    """``spec.order_models``: per listed family its order subject and witness, its infeasible cells (by reviewed rule),
    its dropped branches and per-branch overrides. ``order_unreachable`` must mirror the infeasible cells exactly, each
    with its rule's reason (the table's order_rule)."""
    if type(value) is not dict:
        _fail(FamilyTableRefused, where, 'must be an object of family id -> order model')
    out = {}
    for fid, raw in value.items():
        at = f'{where}[{fid!r}]'
        entry = families.get(fid)
        if entry is None:
            _fail(FamilyTableRefused, at, f'names unknown family {fid!r}')
        keys = {'subject', 'witness'}
        if type(raw) is not dict or not keys <= set(raw) \
                or not set(raw) <= keys | {'infeasible', 'dropped', 'branches', 'note'}:
            got = sorted(raw) if type(raw) is dict else type(raw).__name__
            _fail(FamilyTableRefused, at, f'must hold subject and witness and optionally infeasible, dropped, branches, '
                                          f'note, got {got}')
        subject = _choice(raw['subject'], tuple(subjects), f'{at}.subject', FamilyTableRefused)
        witness = _choice(raw['witness'], tuple(witnesses), f'{at}.witness', FamilyTableRefused)
        if 'note' in raw:
            _str(raw['note'], f'{at}.note', FamilyTableRefused)
        lane_branches = _lane_branches(entry)
        infeasible = {}
        for i, e in enumerate(_list(raw.get('infeasible', []), f'{at}.infeasible', FamilyTableRefused,
                                    nonempty=False)):
            eat = f'{at}.infeasible[{i}]'
            e = _dict(e, ('branch', 'order', 'rule'), eat, FamilyTableRefused)
            if e['branch'] not in lane_branches:
                _fail(FamilyTableRefused, eat, f'branch {e["branch"]!r} is not a lane branch {lane_branches}')
            order = _choice(e['order'], USER_ORDERS, f'{eat}.order', FamilyTableRefused)
            rule = _choice(e['rule'], tuple(rules), f'{eat}.rule', FamilyTableRefused)
            if (e['branch'], order) in infeasible:
                _fail(FamilyTableRefused, eat, f'({e["branch"]}, {order}) is listed twice')
            infeasible[(e['branch'], order)] = rule
        if set(infeasible) != set(entry.order_unreachable):
            _fail(FamilyTableRefused, at, f'infeasible cells {sorted(infeasible)} do not mirror the family\'s '
                                          f'order_unreachable {sorted(entry.order_unreachable)}')
        for cell, rule in infeasible.items():
            if entry.order_unreachable[cell] != rules[rule]:
                _fail(FamilyTableRefused, at, f'order_unreachable {cell} does not carry the reason of rule {rule!r}')
        dropped = {}
        for i, e in enumerate(_list(raw.get('dropped', []), f'{at}.dropped', FamilyTableRefused, nonempty=False)):
            eat = f'{at}.dropped[{i}]'
            e = _dict(e, ('branch', 'rule'), eat, FamilyTableRefused)
            if type(e['branch']) is not str or e['branch'] not in LANE_BRANCHES or e['branch'] in lane_branches \
                    or e['branch'] in dropped:
                _fail(FamilyTableRefused, eat, f'dropped branch {e["branch"]!r} must be a lane branch code the family no '
                                               'longer lists, named once')
            dropped[e['branch']] = _choice(e['rule'], tuple(rules), f'{eat}.rule', FamilyTableRefused)
        overrides = {}
        raw_branches = raw.get('branches', {})
        if type(raw_branches) is not dict:
            _fail(FamilyTableRefused, f'{at}.branches', 'must be an object of lane branch -> {subject, witness}')
        for code, o in raw_branches.items():
            oat = f'{at}.branches[{code!r}]'
            if code not in lane_branches:
                _fail(FamilyTableRefused, oat, f'{code!r} is not a lane branch {lane_branches}')
            o = _dict(o, ('subject', 'witness'), oat, FamilyTableRefused)
            overrides[code] = (_choice(o['subject'], tuple(subjects), f'{oat}.subject', FamilyTableRefused),
                               _choice(o['witness'], tuple(witnesses), f'{oat}.witness', FamilyTableRefused))
        out[fid] = OrderModel(subject, witness, MappingProxyType(infeasible), MappingProxyType(dropped),
                              MappingProxyType(overrides))
    return MappingProxyType(out)


def _parse_numerical_check(raw: Any, kind: str, batches: Mapping, where: str) -> tuple:
    if type(raw) is not dict or 'class' not in raw:
        _fail(FamilyTableRefused, where, f'must be {{class, ...}} with class one of {NUMERICAL_CLASSES}')
    cls = _choice(raw['class'], NUMERICAL_CLASSES, f'{where}.class', FamilyTableRefused)
    if (cls == MOVE_ROW_CLASS) != (kind == 'move'):
        _fail(FamilyTableRefused, where, f'class {cls} is not a class of a {kind} member (move_row is the move '
                                         'members\' class; table, non_table and await_wire are ability and item '
                                         'classes)')
    if cls == MOVE_ROW_CLASS:
        _dict(raw, ('class',), where, FamilyTableRefused)
        return cls, None
    if cls == TABLE_CLASS:
        _dict(raw, ('class', 'leaves'), where, FamilyTableRefused)
        leaves = _distinct_strs(raw['leaves'], f'{where}.leaves', FamilyTableRefused, nonempty=True)
        if any(re.fullmatch(r'[^\s\[\]]+', leaf) is None for leaf in leaves):
            _fail(FamilyTableRefused, f'{where}.leaves', f'leaves are table paths without spaces or brackets, got '
                                                         f'{list(leaves)}')
        return cls, leaves
    if cls == NON_TABLE_CLASS:
        _dict(raw, ('class', 'witness'), where, FamilyTableRefused)
        return cls, _str(raw['witness'], f'{where}.witness', FamilyTableRefused)
    _dict(raw, ('class', 'wire_batch'), where, FamilyTableRefused)
    if raw['wire_batch'] not in batches:
        _fail(FamilyTableRefused, f'{where}.wire_batch', f'{raw["wire_batch"]!r} is not a key of spec.wire_batches')
    return cls, raw['wire_batch']


def _parse_member_checks(value: Any, families: Mapping, batches: Mapping, where: str) -> Mapping:
    """``spec.member_checks``: per listed family and member, the numerical class and the formula boundary cases."""
    if type(value) is not dict:
        _fail(FamilyTableRefused, where, 'must be an object of family id -> {member key -> check}')
    out = {}
    for fid, raw in value.items():
        at = f'{where}[{fid!r}]'
        entry = families.get(fid)
        if entry is None:
            _fail(FamilyTableRefused, at, f'names unknown family {fid!r}')
        if type(raw) is not dict or not raw:
            _fail(FamilyTableRefused, at, 'must be a non-empty object of member key -> check')
        checks = {}
        for key, check in raw.items():
            mat = f'{at}[{key!r}]'
            ref = (entry.kind, key)
            if ref not in entry.members:
                _fail(FamilyTableRefused, mat, f'{key!r} is not a member of {fid!r}')
            if type(check) is not dict or 'numerical' not in check or not set(check) <= {'numerical', 'boundaries'}:
                got = sorted(check) if type(check) is dict else type(check).__name__
                _fail(FamilyTableRefused, mat, f'must hold numerical and optionally boundaries, got {got}')
            numerical = _parse_numerical_check(check['numerical'], entry.kind, batches, f'{mat}.numerical')
            boundaries = []
            if 'boundaries' in check:
                for i, b in enumerate(_list(check['boundaries'], f'{mat}.boundaries', FamilyTableRefused)):
                    bat = f'{mat}.boundaries[{i}]'
                    b = _dict(b, ('case', 'sim'), bat, FamilyTableRefused)
                    case = _str(b['case'], f'{bat}.case', FamilyTableRefused)
                    if _CITATION.search(_str(b['sim'], f'{bat}.sim', FamilyTableRefused)) is None:
                        _fail(FamilyTableRefused, f'{bat}.sim', f'{b["sim"]!r} carries no path:line citation')
                    if any(case == c for c, _ in boundaries):
                        _fail(FamilyTableRefused, bat, 'repeats a boundary case')
                    boundaries.append((case, b['sim']))
            checks[ref] = MemberCheck(numerical, tuple(boundaries))
        out[fid] = MappingProxyType(checks)
    return MappingProxyType(out)


def _parse_member_spec(ref: tuple, raw: Any, is_rep: bool, where: str) -> MemberSpec:
    kind, key = ref
    if type(raw) is not dict or not _MEMBER_REQUIRED <= set(raw) or not set(raw) <= _MEMBER_REQUIRED | _MEMBER_OPTIONAL:
        got = sorted(raw) if type(raw) is dict else type(raw).__name__
        _fail(FamilyTableRefused, where, f'must hold {sorted(_MEMBER_REQUIRED)} and optionally '
                                         f'{sorted(_MEMBER_OPTIONAL)}, got {got}')
    basis = _choice(raw['basis'], BASES, f'{where}.basis', FamilyTableRefused)
    if raw['lane'] != LANE_OBLIGATION:
        _fail(FamilyTableRefused, f'{where}.lane', f'must be {LANE_OBLIGATION!r} (one executed simulator-coupled lane '
                                                   f'with its numerical result and both observer views, for every '
                                                   f'member), got {raw["lane"]!r}')
    if (basis == REPRESENTATIVE) != is_rep:
        _fail(FamilyTableRefused, f'{where}.basis', f'{basis} disagrees with the representatives: the basis is '
                                                    f'{REPRESENTATIVE} exactly for a representative')
    citations = None
    present = sorted(f for f in CITATION_FIELDS if f in raw)
    if basis in CITED_BASES:
        for f in CITATION_FIELDS:
            if f not in raw:
                _fail(FamilyTableRefused, where, f'basis {basis} needs its {f!r} citation')
            _str(raw[f], f'{where}.{f}', FamilyTableRefused)
        for f in ('engine', 'sim'):
            if _CITATION.search(raw[f]) is None:
                _fail(FamilyTableRefused, f'{where}.{f}', f'{raw[f]!r} is not a path:line citation')
        citations = MappingProxyType({f: raw[f] for f in CITATION_FIELDS})
    elif present:
        _fail(FamilyTableRefused, where, f'citations {present} belong only to a {" or ".join(CITED_BASES)} basis, '
                                         f'not {basis}')
    obligations = None
    if kind in HOLDER_KINDS:
        if 'obligations' not in raw:
            _fail(FamilyTableRefused, where, f'an {kind} member carries its four obligations {list(OBLIGATIONS)}')
        ob = _dict(raw['obligations'], OBLIGATIONS, f'{where}.obligations', FamilyTableRefused)
        for name in OBLIGATIONS:
            _str(ob[name], f'{where}.obligations.{name}', FamilyTableRefused)
        obligations = MappingProxyType(dict(ob))
    elif 'obligations' in raw:
        _fail(FamilyTableRefused, where, 'a move member carries no ability or item obligations')
    for name in ('witness', 'row_read'):
        if name in raw:
            _str(raw[name], f'{where}.{name}', FamilyTableRefused)
    if kind == 'move' and key.startswith(HIDDEN_POWER):
        if 'type' not in raw or 'iv' not in raw:
            _fail(FamilyTableRefused, where, 'a Hidden Power key states its type and its IV spread')
        iv = raw['iv']
        if (type(iv) is not dict or set(iv) != {s for s, _ in _HP_IV_BITS}
                or any(type(v) is not int or not 0 <= v <= 31 for v in iv.values())):
            _fail(FamilyTableRefused, f'{where}.iv', f'must be {{hp, atk, def, spa, spd, spe}} -> 0..31, got {iv!r}')
        derived = hidden_power_type_of_ivs(iv)
        if raw['type'] != derived:
            _fail(FamilyTableRefused, f'{where}.type', f'states {raw["type"]!r}, the IVs derive {derived!r}')
        if key != HIDDEN_POWER and derived != _HP_TYPE_OF_SUFFIX[key[len(HIDDEN_POWER):]]:
            _fail(FamilyTableRefused, f'{where}.iv', f'the IVs derive {derived!r}, not the key\'s own type')
    elif 'type' in raw or 'iv' in raw:
        _fail(FamilyTableRefused, where, 'type and iv belong only to Hidden Power keys')
    return MemberSpec(ref, basis, raw['lane'], obligations, citations)


def _parse_family(fid: Any, raw: Any, batches: Mapping, where: str) -> FamilyEntry:
    if type(fid) is not str or _FAMILY_ID.fullmatch(fid) is None:
        _fail(FamilyTableRefused, where, f'malformed family id {fid!r}')
    where = f'{where}[{fid!r}]'
    if type(raw) is not dict or not _FAMILY_KEYS <= set(raw) or not set(raw) <= _FAMILY_KEYS | _FAMILY_OPTIONAL:
        got = sorted(raw) if type(raw) is dict else type(raw).__name__
        _fail(FamilyTableRefused, where, f'must hold {sorted(_FAMILY_KEYS)} and optionally {sorted(_FAMILY_OPTIONAL)}, '
                                         f'got {got}')
    status = _choice(raw['status'], FAMILY_STATUSES, f'{where}.status', FamilyTableRefused)
    wire = raw['wire_batch']
    if status == WAIT:
        if type(wire) is not str or wire not in batches:
            _fail(FamilyTableRefused, where, f'a WAIT family names its wire batch (a key of spec.wire_batches, W + two '
                                             f'digits, optionally + one lowercase letter), got {wire!r}')
    elif wire is not None:
        _fail(FamilyTableRefused, where, f'a {status} family has wire_batch null, got {wire!r}')
    members = _table_refs(raw['members'], f'{where}.members')
    kinds = sorted({k for k, _ in members})
    if len(kinds) != 1:
        _fail(FamilyTableRefused, where, f'mixes kinds {kinds}: each family owns keys of one kind')
    kind = kinds[0]
    reps = _table_refs(raw['representatives'], f'{where}.representatives')
    if not set(reps) <= set(members):
        _fail(FamilyTableRefused, where, f'representatives {sorted(set(reps) - set(members))} are not members')
    branches = _list(raw['branches'], f'{where}.branches', FamilyTableRefused)
    if UNUSED_BRANCH in branches:
        _fail(FamilyTableRefused, f'{where}.branches', f'branch {UNUSED_BRANCH!r} is unused: every ability and item '
                                                       'is a member of its own family (no riders)')
    if (any(type(b) is not str or b not in BASE_BRANCH_CODES for b in branches)
            or len(set(branches)) != len(branches) or not {'S', ORDER_BRANCH} <= set(branches)):
        _fail(FamilyTableRefused, where, f'branches must be distinct codes from {BASE_BRANCH_CODES} including "S" and '
                                         f'"O", got {branches!r}')
    if raw['riders'] != []:
        _fail(FamilyTableRefused, f'{where}.riders', 'must be []: every ability and item is a member of its own owner '
                                                     'family (design verdict decision 6); there is no rider evidence')
    notes = raw.get('notes')
    if 'notes' in raw and type(notes) is not str:
        _fail(FamilyTableRefused, f'{where}.notes', 'must be a str')
    spec = raw['spec']
    allowed = _FAMILY_SPEC_REQUIRED | _FAMILY_SPEC_OPTIONAL
    required = set(_FAMILY_SPEC_REQUIRED)
    if status == WAIT_OWNER_DECISION:
        allowed |= _FAMILY_SPEC_OWNER_DECISION
        required |= _FAMILY_SPEC_OWNER_DECISION
    if type(spec) is not dict or not required <= set(spec) or not set(spec) <= allowed:
        got = sorted(spec) if type(spec) is dict else type(spec).__name__
        _fail(FamilyTableRefused, f'{where}.spec', f'must hold {sorted(required)} and optionally '
                                                   f'{sorted(allowed - required)}, got {got}')
    sat = f'{where}.spec'
    census = _str(spec['census'], f'{sat}.census', FamilyTableRefused)
    ext = _list(spec.get('branches_ext', []), f'{sat}.branches_ext', FamilyTableRefused, nonempty=False)
    if any(type(c) is not str or c not in EXT_BRANCH_CODES for c in ext) or len(set(ext)) != len(ext):
        _fail(FamilyTableRefused, f'{sat}.branches_ext', f'must be distinct codes from {EXT_BRANCH_CODES}, got {ext!r}')
    lane_branches = [b for b in branches if b not in (ORDER_BRANCH, HIDDEN_BRANCH)] + list(ext)
    unreachable = {}
    for i, e in enumerate(_list(spec.get('order_unreachable', []), f'{sat}.order_unreachable', FamilyTableRefused,
                                nonempty=False)):
        at = f'{sat}.order_unreachable[{i}]'
        e = _dict(e, ('branch', 'order', 'reason'), at, FamilyTableRefused)
        if e['branch'] not in lane_branches:
            _fail(FamilyTableRefused, at, f'branch {e["branch"]!r} is not a required lane branch {lane_branches}')
        _choice(e['order'], USER_ORDERS, f'{at}.order', FamilyTableRefused)
        if type(e['reason']) is not str or not e['reason'].strip():
            _fail(FamilyTableRefused, at, f'({e["branch"]}, {e["order"]}) carries no reason: an infeasible order needs '
                                          'its reviewed reason')
        pair = (e['branch'], e['order'])
        if pair in unreachable:
            _fail(FamilyTableRefused, at, f'{pair} is listed twice')
        unreachable[pair] = e['reason']
    both = sorted(b for b in lane_branches if all((b, o) in unreachable for o in USER_ORDERS))
    if both:
        _fail(FamilyTableRefused, f'{sat}.order_unreachable', f'branches {both} are unreachable in both orders: drop '
                                                              'the branch instead')
    witnesses = tuple(_strs(spec.get('witnesses', []), f'{sat}.witnesses', FamilyTableRefused))
    cross = []
    for i, e in enumerate(_list(spec.get('cross_family', []), f'{sat}.cross_family', FamilyTableRefused,
                                nonempty=False)):
        at = f'{sat}.cross_family[{i}]'
        e = _dict(e, ('family', 'obligation'), at, FamilyTableRefused)
        if type(e['family']) is not str or e['family'] == fid:
            _fail(FamilyTableRefused, at, f'must name another family, got {e["family"]!r}')
        cross.append((e['family'], _str(e['obligation'], f'{at}.obligation', FamilyTableRefused)))
    reproofs = []
    for i, e in enumerate(_list(spec.get('conditional_reproofs', []), f'{sat}.conditional_reproofs',
                                FamilyTableRefused, nonempty=False)):
        at = f'{sat}.conditional_reproofs[{i}]'
        e = _dict(e, ('wire_batch', 'obligation'), at, FamilyTableRefused)
        if e['wire_batch'] not in batches:
            _fail(FamilyTableRefused, at, f'wire batch {e["wire_batch"]!r} is not a key of spec.wire_batches')
        reproofs.append((e['wire_batch'], _str(e['obligation'], f'{at}.obligation', FamilyTableRefused)))
    candidate_equivalence = None
    if 'candidate_equivalence' in spec:
        candidate_equivalence = _str(spec['candidate_equivalence'], f'{sat}.candidate_equivalence', FamilyTableRefused)
    varying = tuple(_strs(spec['varying'], f'{sat}.varying', FamilyTableRefused, nonempty=True)) \
        if 'varying' in spec else ()
    candidate = decision = None
    if status == WAIT_OWNER_DECISION:
        decision = _str(spec['decision'], f'{sat}.decision', FamilyTableRefused)
        candidate = spec['candidate_wire_batch']
        if candidate is not None and candidate not in batches:
            _fail(FamilyTableRefused, f'{sat}.candidate_wire_batch', f'is null or a key of spec.wire_batches, got '
                                                                     f'{candidate!r}')
    raw_specs = spec['members']
    keys = [k for _, k in members]
    if type(raw_specs) is not dict or set(raw_specs) != set(keys):
        got = sorted(raw_specs) if type(raw_specs) is dict else type(raw_specs).__name__
        _fail(FamilyTableRefused, f'{sat}.members', f'must name exactly the members {sorted(keys)}, got {got}')
    member_specs = {ref: _parse_member_spec(ref, raw_specs[ref[1]], ref in reps, f'{sat}.members[{ref[1]!r}]')
                    for ref in members}
    if set(members) - set(reps) and not (candidate_equivalence and varying):
        _fail(FamilyTableRefused, sat, 'has non-representatives but no candidate_equivalence and varying parameters')
    full_set = tuple(m for m in members if member_specs[m].basis in (REPRESENTATIVE, UNRESOLVED))
    return FamilyEntry(fid, kind, census, status, wire, candidate, decision, members, reps, tuple(branches),
                       tuple(ext), MappingProxyType(unreachable), MappingProxyType(member_specs), full_set, witnesses,
                       tuple(cross), tuple(reproofs), candidate_equivalence, varying, notes)


def _parse_table(document: Any, digest: str | None) -> FamilyTable:
    where = 'family table'
    if type(document) is not dict or set(document) != _TOP_KEYS:
        got = sorted(document) if type(document) is dict else type(document).__name__
        _fail(FamilyTableRefused, where, f'must hold exactly {sorted(_TOP_KEYS)}, got {got}')
    if document['schema'] != FAMILY_TABLE_SCHEMA:
        _fail(FamilyTableRefused, where, f'schema {document["schema"]!r}, expected {FAMILY_TABLE_SCHEMA!r}')
    _str(document['note'], f'{where}.note', FamilyTableRefused)
    batches, raw_exceptions = _parse_top_spec(document['spec'], f'{where}.spec')
    raw_families = document['families']
    if type(raw_families) is not dict or not raw_families:
        _fail(FamilyTableRefused, f'{where}.families', 'must be a non-empty object of family id -> family')
    families, assignments = {}, {}

    def assign(ref, owner, at):
        if ref in assignments:
            _fail(FamilyTableRefused, at, f'{ref[0]} {ref[1]!r} is already assigned to {assignments[ref]!r}')
        assignments[ref] = owner

    for fid, raw in raw_families.items():
        entry = _parse_family(fid, raw, batches, f'{where}.families')
        families[fid] = entry
        for ref in entry.members:
            assign(ref, fid, f'{where}.families[{fid!r}]')
    for fid, entry in families.items():
        for target, _ in entry.cross_family:
            if target not in families:
                _fail(FamilyTableRefused, f'{where}.families[{fid!r}].spec.cross_family',
                      f'names unknown family {target!r}')
    exceptions = {}
    excepted = []
    for i, raw in enumerate(raw_exceptions):
        at = f'{where}.spec.exceptions[{i}]'
        exc = _dict(raw, _EXCEPTION_KEYS, at, FamilyTableRefused)
        eid = exc['id']
        if type(eid) is not str or _FAMILY_ID.fullmatch(eid) is None or eid in families or eid in exceptions:
            _fail(FamilyTableRefused, at, f'exception id {eid!r} is malformed or not unique')
        if exc['kind'] != 'move':
            _fail(FamilyTableRefused, f'{at}.kind', f'the doubles-only exception holds moves, got {exc["kind"]!r}')
        status = _choice(exc['status'], EXCEPTION_STATUSES, f'{at}.status', FamilyTableRefused)
        if exc['proven'] is not False:
            _fail(FamilyTableRefused, at, 'an exception is never proven (proven: false)')
        _str(exc['basis'], f'{at}.basis', FamilyTableRefused)
        raw_members = exc['members']
        if type(raw_members) is not dict or not raw_members:
            _fail(FamilyTableRefused, f'{at}.members', 'must be a non-empty object of key -> {singles_behaviour}')
        behaviour = {}
        for key, record in raw_members.items():
            ref = _table_ref({'kind': 'move', 'key': key}, f'{at}.members[{key!r}]')
            record = _dict(record, ('singles_behaviour',), f'{at}.members[{key!r}]', FamilyTableRefused)
            behaviour[key] = _str(record['singles_behaviour'], f'{at}.members[{key!r}].singles_behaviour',
                                  FamilyTableRefused)
            assign(ref, eid, at)
            excepted.append(key)
        exceptions[eid] = ExceptionEntry(eid, 'move', status, tuple(('move', k) for k in raw_members),
                                         MappingProxyType(behaviour))
    if sorted(excepted) != sorted(DOUBLES_ONLY_MOVES):
        _fail(FamilyTableRefused, f'{where}.spec.exceptions', f'must hold exactly the owner\'s doubles-only moves '
                                                              f'{list(DOUBLES_ONLY_MOVES)}, got {sorted(excepted)}')
    owner = assignments.get(('item', SHARED_ITEM_KEY))
    if owner is not None and families[owner].members != (('item', SHARED_ITEM_KEY),):
        _fail(FamilyTableRefused, f'{where}.families[{owner!r}]',
              f'{SHARED_ITEM_KEY!r} must be the only member of its family: one representative proves the shared id, '
              'and every other item (Mail included) is its own family')
    order_models, member_checks = _parse_optional_spec(document['spec'], families, batches, f'{where}.spec')
    return FamilyTable(MappingProxyType(families), MappingProxyType(assignments), MappingProxyType(exceptions),
                       batches, digest, order_models, member_checks)


def _parse_optional_spec(spec: Mapping, families: Mapping, batches: Mapping, where: str) -> tuple:
    """The optional format additions (listed at the top of the module docstring). Each is strictly validated when
    present; a referring section needs the vocabulary it refers to."""
    subjects = witnesses = rules = None
    if 'order_subjects' in spec:
        subjects = _code_texts(spec['order_subjects'], f'{where}.order_subjects', ORDER_SUBJECTS)
    if 'order_witnesses' in spec:
        witnesses = _code_texts(spec['order_witnesses'], f'{where}.order_witnesses')
    if 'order_infeasibility_rules' in spec:
        rules = _parse_infeasibility_rules(spec['order_infeasibility_rules'], f'{where}.order_infeasibility_rules')
    if 'numerical_classes' in spec:
        _code_texts(spec['numerical_classes'], f'{where}.numerical_classes', NUMERICAL_CLASSES)
    if 'boundary_rule' in spec:
        _str(spec['boundary_rule'], f'{where}.boundary_rule', FamilyTableRefused)
    order_models = MappingProxyType({})
    if 'order_models' in spec:
        if subjects is None or witnesses is None or rules is None:
            _fail(FamilyTableRefused, f'{where}.order_models', 'needs order_subjects, order_witnesses and '
                                                               'order_infeasibility_rules')
        order_models = _parse_order_models(spec['order_models'], families, subjects, witnesses, rules,
                                           f'{where}.order_models')
    member_checks = MappingProxyType({})
    if 'member_checks' in spec:
        if 'numerical_classes' not in spec:
            _fail(FamilyTableRefused, f'{where}.member_checks', 'needs numerical_classes')
        member_checks = _parse_member_checks(spec['member_checks'], families, batches, f'{where}.member_checks')
    return order_models, member_checks


def parse_family_table(document: Any) -> FamilyTable:
    """The family table of a parsed document, with ``digest=None`` (it can verify no record)."""
    return _parse_table(document, None)


def parse_family_table_bytes(raw: bytes) -> FamilyTable:
    """The family table of exact bytes (strict JSON, no duplicate key); ``digest`` is their sha256."""
    if type(raw) is not bytes:
        raise FamilyTableRefused('family table bytes must be bytes')
    return _parse_table(_loads(raw, 'family table', FamilyTableRefused), _sha256(raw))


def parse_family_table_text(text: str) -> FamilyTable:
    """:func:`parse_family_table_bytes` over the UTF-8 encoding of ``text``."""
    if type(text) is not str:
        raise FamilyTableRefused('family table text must be a str')
    return parse_family_table_bytes(text.encode('utf-8'))


def load_family_table(path: str | Path | None = None) -> FamilyTable:
    """The family table of a file (default ``gpu_engine/proof_families.json`` in this tree)."""
    path = REPO_ROOT / FAMILY_TABLE_PATH if path is None else Path(path)
    try:
        raw = path.read_bytes()
    except OSError as exc:
        raise FamilyTableRefused(f'family table {path.name} is unreadable ({type(exc).__name__}); no record can be '
                                 'verified without it') from None
    return parse_family_table_bytes(raw)


def _entry(table: Any, family: str) -> FamilyEntry:
    if type(table) is not FamilyTable:
        raise FamilyTableRefused(f'a FamilyTable is required, got {type(table).__name__}')
    if family in table.exceptions:
        raise FamilyNotProvable(f'{family!r} is an exception ({table.exceptions[family].status}); it is never proven')
    entry = table.families.get(family)
    if entry is None:
        raise FamilyTableRefused(f'family {family!r} is not in the family table')
    return entry


def branch_requirements(table: FamilyTable, family: str) -> tuple:
    """The family's base branch codes exactly as the table lists them."""
    return _entry(table, family).branches


def _lane_branches(entry: FamilyEntry) -> tuple:
    return tuple(b for b in entry.branches if b not in (ORDER_BRANCH, HIDDEN_BRANCH)) + entry.branches_ext


def required_pairs(table: FamilyTable, family: str) -> tuple:
    """The required ``(branch, order)`` pairs: every lane branch in both user orders, minus each unreachable pair."""
    entry = _entry(table, family)
    orders = USER_ORDERS if ORDER_BRANCH in entry.branches else (None,)
    return tuple((b, o) for b in _lane_branches(entry) for o in orders if (b, o) not in entry.order_unreachable)


def pending_wire_batches(table: FamilyTable) -> frozenset:
    """Wire batches still pending: those some ``WAIT`` family names."""
    return frozenset(f.wire_batch for f in table.families.values() if f.status == WAIT)


class Expected(NamedTuple):
    """The coverage a family's record must show, derived from the pinned specification alone."""
    family: str
    kind: str
    keys: frozenset
    members: tuple
    representatives: tuple
    full_set: tuple
    cited: tuple
    lane_branches: tuple
    required_pairs: tuple
    unreachable: frozenset
    ordered_cells: tuple
    holder_family: bool
    subjects: tuple
    hidden_per_member: bool
    allowed_subjects: frozenset
    mixed_order_required: bool
    requirements: tuple          # ((name, kind), ...): witnesses, TODAY cross-family, retired re-proofs, boundaries
    deferred: tuple              # names of unresolved deferred obligations (a final record refuses while any exists)
    reproofs: frozenset          # retired re-proof requirement names (each links an admission of the execution)
    numerical_class: Mapping     # member ref -> spec.member_checks class (class, value), or None when unclassified


def expected_coverage(table: FamilyTable, family: str) -> Expected:
    """The expected coverage of ``family`` (rules in the module docstring)."""
    entry = _entry(table, family)
    if entry.status != TODAY:
        raise FamilyNotProvable(f'family {family!r} is {entry.status} (wire batch {entry.wire_batch}); it cannot be '
                                'proven on this tree')
    pairs = required_pairs(table, family)
    cells = tuple((m, b, o) for m in entry.full_set for b, o in pairs)
    holder = entry.kind in HOLDER_KINDS
    both = any((b, 'first') in pairs and (b, 'second') in pairs for b in _lane_branches(entry))
    pending = pending_wire_batches(table)
    requirements = tuple((WITNESS_REQUIREMENT + w, 'coverage') for w in entry.witnesses)
    requirements += tuple((f'{CROSS_FAMILY_REQUIREMENT}{t}:{o}', 'interaction') for t, o in entry.cross_family
                          if table.families[t].status == TODAY)
    deferred = tuple(f'{CROSS_FAMILY_REQUIREMENT}{t}:{o}' for t, o in entry.cross_family
                     if table.families[t].status != TODAY)
    reproofs = set()
    for wire, obligation in entry.conditional_reproofs:
        if wire in pending:
            deferred += (f'{DEFERRED_REPROOF}{wire}:{obligation}',)
        else:
            name = f'{REPROOF_REQUIREMENT}{wire}:{obligation}'
            requirements += ((name, 'interaction'),)
            reproofs.add(name)
    checks = table.member_checks.get(family, {})
    waiting = sorted(m[1] for m, c in checks.items() if c.numerical[0] == AWAIT_WIRE_CLASS)
    if waiting:
        raise FamilyNotProvable(f'family {family!r}: members {waiting} are classified await_wire: their engine '
                                'representation lands with a wire batch, and a record for them is refused until a '
                                'reviewed amendment classifies them table or non_table')
    for m in entry.members:
        if m in checks:
            for i, _ in enumerate(checks[m].boundaries):
                requirements += ((f'{BOUNDARY_REQUIREMENT}{m[1]}:{i}', 'boundary'),)
    cited = tuple(m for m in entry.members if m not in entry.full_set)
    numerical_class = {m: (checks[m].numerical if m in checks else None) for m in entry.members}
    return Expected(family, entry.kind, frozenset(entry.members), entry.members, entry.representatives,
                    entry.full_set, cited, _lane_branches(entry), pairs, frozenset(entry.order_unreachable), cells,
                    holder, entry.members if holder else (), HIDDEN_BRANCH in entry.branches,
                    frozenset(entry.members if holder else ()), both, requirements, deferred,
                    frozenset(reproofs), MappingProxyType(numerical_class))


# ---- The source closure -------------------------------------------------------------------------------------------


def verifier_logic_sha256(data: bytes) -> str:
    """sha256 of the verifier's bytes with the one manifest-pin assignment line normalized to 64 zeros."""
    if type(data) is not bytes:
        raise SourceDigestMismatch('verifier bytes must be bytes')
    found = _PIN_LINE.findall(data)
    if len(found) != 1:
        raise SourceDigestMismatch(f'{VERIFIER_PATH} must hold exactly one manifest-pin line, found {len(found)}')
    return _sha256(_PIN_LINE.sub(_PIN_LINE_NORMALIZED, data))


def source_closure(root: str | Path | None = None) -> tuple:
    """The reviewed closure expanded against a tree: every named file (each must exist; a missing one refuses, it is
    never omitted) and every file matching a pattern, less :data:`SOURCE_CLOSURE_EXCLUDED`, sorted."""
    base = Path(REPO_ROOT if root is None else root).resolve()
    paths = set()
    for rel in SOURCE_CLOSURE_FILES:
        if not (base / rel).is_file():
            raise SourceClosureRefused(f'reviewed closure file {rel} is missing from the tree')
        paths.add(rel)
    for pattern in SOURCE_CLOSURE_PATTERNS:
        for path in base.glob(pattern):
            if path.is_file():
                paths.add(path.relative_to(base).as_posix())
    return tuple(sorted(paths - set(SOURCE_CLOSURE_EXCLUDED)))


def source_digest(root: str | Path | None, rel: str) -> str:
    """The digest a record binds for one closure file: its sha256, or the logic digest for the verifier."""
    path = _tree_file(Path(REPO_ROOT if root is None else root), rel, 'sources')
    if not path.is_file():
        raise SourceDigestMismatch(f'{rel} is missing from the current tree')
    data = path.read_bytes()
    return verifier_logic_sha256(data) if rel == VERIFIER_PATH else _sha256(data)


def _check_sources(value: Any, root: Path) -> None:
    if type(value) is not dict or not value:
        _fail(MalformedRecord, 'sources', 'must be a non-empty object of path -> sha256')
    for path, digest in value.items():
        _rel_path(path, 'sources key')
        _hex64(digest, f'sources[{path!r}]')
    expected = set(source_closure(root))
    got = set(value)
    if got != expected:
        raise SourceClosureRefused(f'sources is not the reviewed closure: missing {sorted(expected - got)}, '
                                   f'unexpected {sorted(got - expected)}')
    for path in sorted(value):
        actual = source_digest(root, path)
        if actual != value[path]:
            raise SourceDigestMismatch(f'sources[{path!r}]: the current tree gives {actual}, the record binds '
                                       f'{value[path]}')


# ---- The manifest -------------------------------------------------------------------------------------------------


def _load_manifest_at(path: Path, expected_sha256: str) -> Mapping:
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise ManifestRefused(f'mechanic-proof manifest {Path(path).name} is unreadable ({type(exc).__name__})') from None
    actual = _sha256(raw)
    if actual != expected_sha256:
        raise ManifestDigestMismatch(f'mechanic-proof manifest sha256 {actual}, pinned {expected_sha256}')
    document = _loads(raw, 'mechanic-proof manifest', ManifestRefused)
    if type(document) is not dict:
        raise ManifestRefused('mechanic-proof manifest must be an object of family -> record sha256')
    for family, digest in document.items():
        if _FAMILY_ID.fullmatch(family) is None:
            raise ManifestRefused(f'mechanic-proof manifest: malformed family id {family!r}')
        _hex64(digest, f'mechanic-proof manifest[{family!r}]', ManifestRefused)
    if raw != dump_manifest(document):
        raise ManifestRefused('mechanic-proof manifest bytes are not canonical (dump_manifest)')
    return MappingProxyType(dict(document))


def load_manifest() -> Mapping:
    """``{family: record sha256}`` from the committed manifest, checked against the literal pin before decoding."""
    return _load_manifest_at(MANIFEST_PATH, MANIFEST_SHA256)


# ---- The evidence certificate -------------------------------------------------------------------------------------


class Derived(NamedTuple):
    verdict: str
    reasons: tuple


class Evidence(NamedTuple):
    """The validated, normalized certificate of one record, indexed for the ``derive_*`` functions."""
    expected: Expected
    scenarios: Mapping           # name -> {'seed', 'steps', 'legs', 'lanes': {index: lane declaration}}
    numerical: Mapping           # (scenario, lane) -> numerical lane
    requirements: tuple          # ({'name', 'kind', 'met', 'detail', 'witnesses', 'admission'}, ...)
    deferred: tuple              # names the record defers
    mutations: tuple
    public: Mapping              # (scenario, lane) -> {observer: (view, ...)}
    views: Mapping               # ((scenario, lane), observer, step) -> view
    controls: tuple
    mixed_order: tuple
    public_meta: Mapping
    cases: tuple
    case_at: Mapping             # ((scenario, lane), observer, step) -> case
    reader_meta: Mapping
    members: Mapping
    declared_blocks: tuple       # the declaration's block keys, in order
    artifacts: Mapping


def _subject(value: Any, where: str) -> tuple | None:
    if value is None:
        return None
    s = _dict(value, ('kind', 'key', 'role'), where)
    kind = _choice(s['kind'], HOLDER_KINDS, f'{where}.kind')
    return (kind, check_key(kind, s['key'])), _choice(s['role'], SUBJECT_ROLES, f'{where}.role')


def _forced(value: Any, where: str) -> dict:
    if type(value) is not dict:
        _fail(MalformedRecord, where, 'must be an object of coordinate -> int')
    for coordinate, draw in value.items():
        if _COORDINATE.fullmatch(coordinate) is None:
            _fail(MalformedRecord, where, f'coordinate {coordinate!r} is malformed')
        _int(draw, f'{where}[{coordinate!r}]', 0)
    return value


_PLAN_KEYS = ('step', 'event', 'role', 'coordinate', 'draw', 'bound', 'threshold', 'outcome')


def _parse_chance_plan(value: Any, force: dict, where: str) -> Mapping:
    """A lane's pinned chance contract: ``(step, coordinate) -> entry``, checked for internal consistency and
    against the lane's force plan."""
    plan = {}
    for i, raw in enumerate(_list(value, where, nonempty=False)):
        at = f'{where}[{i}]'
        e = _dict(raw, _PLAN_KEYS, at)
        step = _int(e['step'], f'{at}.step', 1)
        _str(e['event'], f'{at}.event')
        _str(e['role'], f'{at}.role')
        coordinate = e['coordinate']
        if type(coordinate) is not str or _COORDINATE.fullmatch(coordinate) is None:
            _fail(MalformedRecord, at, f'coordinate {coordinate!r} is malformed')
        bound = _int(e['bound'], f'{at}.bound', 1)
        draw = _int_or_none(e['draw'], f'{at}.draw')
        threshold = _int_or_none(e['threshold'], f'{at}.threshold')
        outcome = e['outcome']
        if outcome is not None:
            _choice(outcome, CHANCE_OUTCOMES, f'{at}.outcome')
        if threshold is not None and threshold > bound:
            _fail(ChanceContractRefused, at, f'threshold {threshold} exceeds the bound {bound}')
        if draw is None:
            if threshold is not None or outcome is not None:
                _fail(ChanceContractRefused, at, 'a no-draw entry names no threshold and no outcome')
        else:
            if draw >= bound:
                _fail(ChanceContractRefused, at, f'draw {draw} is outside 0..{bound - 1}')
            derived = chance_outcome(draw, threshold)
            if outcome != derived:
                _fail(ChanceContractRefused, at, f'inconsistent threshold: draw {draw} against threshold {threshold} '
                                                 f'gives {derived}, the contract states {outcome}')
        key = (step, coordinate)
        if key in plan:
            _fail(ChanceContractRefused, at, f'roll {key} is listed twice')
        plan[key] = MappingProxyType({'event': e['event'], 'role': e['role'], 'draw': draw, 'bound': bound,
                                      'threshold': threshold, 'outcome': outcome})
    drawn = {}
    for (step, coordinate), p in plan.items():
        if p['draw'] is None:
            continue
        if force.get(coordinate) != p['draw']:
            _fail(ChanceContractRefused, where, f'roll {coordinate} at step {step} draws {p["draw"]}; the force plan '
                                                f'forces {force.get(coordinate)!r}')
        drawn[coordinate] = p['draw']
    stray = sorted(set(force) - set(drawn))
    if stray:
        _fail(ChanceContractRefused, where, f'the force plan forces {stray}, which the chance contract does not draw')
    return MappingProxyType(plan)


_LANE_DECL_KEYS = ('lane', 'mechanic', 'branch', 'user_order', 'subject', 'lane_kind', 'teams_sha256', 'driver_sha256',
                   'force', 'chance_plan')


def _parse_scenarios(value: Any, expected: Expected) -> dict:
    out = {}
    for i, raw in enumerate(_list(value, 'scenarios')):
        at = f'scenarios[{i}]'
        s = _dict(raw, ('name', 'seed', 'steps', 'legs', 'lanes'), at)
        name = _str(s['name'], f'{at}.name')
        if name in out:
            _fail(MalformedRecord, 'scenarios', f'scenario {name!r} appears twice')
        seed = _str(s['seed'], f'{at}.seed')
        steps = _int(s['steps'], f'{at}.steps', 1)
        legs = _list(s['legs'], f'{at}.legs')
        if any(type(leg) is not str or leg not in LEGS for leg in legs) or len(set(legs)) != len(legs):
            _fail(MalformedRecord, f'{at}.legs', f'must be distinct values from {LEGS}, got {legs!r}')
        lanes = {}
        for j, raw_lane in enumerate(_list(s['lanes'], f'{at}.lanes')):
            lat = f'{at}.lanes[{j}]'
            lane = _dict(raw_lane, _LANE_DECL_KEYS, lat)
            if type(lane['lane']) is not int or lane['lane'] != j:
                _fail(MalformedRecord, lat, f'lane must be {j} (lanes in order)')
            mechanic = _ref(lane['mechanic'], f'{lat}.mechanic')
            if mechanic not in expected.members:
                _fail(MalformedRecord, lat, f'mechanic {mechanic} is not a member of family {expected.family!r}')
            branch = _choice(lane['branch'], LANE_BRANCHES, f'{lat}.branch')
            if branch not in expected.lane_branches:
                _fail(MalformedRecord, lat, f'branch {branch!r} is not a lane branch of family {expected.family!r} '
                                            f'{expected.lane_branches}')
            order = _choice(lane['user_order'], USER_ORDERS, f'{lat}.user_order')
            if (branch, order) in expected.unreachable:
                _fail(MalformedRecord, lat, f'({branch}, {order}) is recorded as unreachable in the specification; no '
                                            'lane may synthesise it')
            subject = _subject(lane['subject'], f'{lat}.subject')
            if subject is not None and subject[0] not in expected.allowed_subjects:
                _fail(MalformedRecord, lat, f'subject {subject[0]} is not a subject of family {expected.family!r}')
            teams = _hex64(lane['teams_sha256'], f'{lat}.teams_sha256')
            _hex64(lane['driver_sha256'], f'{lat}.driver_sha256')
            force = _forced(lane['force'], f'{lat}.force')
            plan = _parse_chance_plan(lane['chance_plan'], force, f'{lat}.chance_plan')
            lanes[j] = {'mechanic': mechanic, 'branch': branch, 'user_order': order, 'subject': subject,
                        'lane_kind': _choice(lane['lane_kind'], LANE_KINDS, f'{lat}.lane_kind'),
                        'teams_sha256': teams, 'chance_plan': plan,
                        'identity': lane_identity_sha256(name, seed, raw_lane)}
        out[name] = {'seed': seed, 'steps': steps, 'legs': frozenset(legs), 'lanes': lanes}
    for leg in LEGS:
        if not any(leg in s['legs'] for s in out.values()):
            _fail(MalformedRecord, 'scenarios', f'no scenario runs the {leg} leg')
    return out


def _leg_lanes(scenarios: Mapping, leg: str) -> set:
    return {(name, j) for name, s in scenarios.items() if leg in s['legs'] for j in s['lanes']}


def _lane_pointer(value: Any, where: str) -> tuple:
    if type(value) is not list or len(value) != 2 or type(value[0]) is not str or type(value[1]) is not int:
        _fail(MalformedRecord, where, 'must be [scenario, lane]')
    return value[0], value[1]


def _check_lane_identity(pointer: tuple, run_id: str, identity: str, expected_run: str, scenarios: Mapping,
                         where: str) -> None:
    decl = scenarios[pointer[0]]['lanes'][pointer[1]]
    if identity != decl['identity']:
        raise EvidenceBindingRefused(f'{where}: identity_sha256 is not the reviewed identity of lane {list(pointer)} '
                                     '(team, driver, force plan, chance contract and declaration)')
    if run_id != expected_run:
        raise EvidenceBindingRefused(f'{where}: run_id {run_id} is not the bound execution\'s run {expected_run}')


_NUMERICAL_LANE_KEYS = ('scenario', 'lane', 'run_id', 'identity_sha256', 'terminal', 'executed', 'branch_witnesses',
                        'effect_witnesses', 'requests', 'comparisons', 'chance', 'unmapped_state', 'flags')
_CHANCE_KEYS = ('step', 'event', 'role', 'coordinate', 'draw', 'threshold', 'witnessed')
_REQUIREMENT_KEYS = ('name', 'kind', 'met', 'detail', 'witnesses', 'admission')


def _parse_numerical(value: Any, scenarios: Mapping, run_id: str) -> tuple:
    n = _dict(value, ('lanes', 'requirements', 'deferred', 'mutations'), 'numerical')
    lanes = {}
    for i, raw in enumerate(_list(n['lanes'], 'numerical.lanes')):
        at = f'numerical.lanes[{i}]'
        lane = _dict(raw, _NUMERICAL_LANE_KEYS, at)
        pointer = (_str(lane['scenario'], f'{at}.scenario'), _int(lane['lane'], f'{at}.lane'))
        if pointer in lanes:
            _fail(MalformedRecord, at, f'lane {list(pointer)} appears twice')
        if pointer[0] not in scenarios or pointer[1] not in scenarios[pointer[0]]['lanes'] \
                or 'numerical' not in scenarios[pointer[0]]['legs']:
            _fail(MalformedRecord, at, f'lane {list(pointer)} is not a numerical-leg lane')
        _check_lane_identity(pointer, _hex64(lane['run_id'], f'{at}.run_id'),
                             _hex64(lane['identity_sha256'], f'{at}.identity_sha256'), run_id, scenarios, at)
        _str(lane['terminal'], f'{at}.terminal')
        executed = _refs(lane['executed'], f'{at}.executed')
        witnesses = _list(lane['branch_witnesses'], f'{at}.branch_witnesses', nonempty=False)
        for w in witnesses:
            _choice(w, LANE_BRANCHES, f'{at}.branch_witnesses')
        effects = _distinct_strs(lane['effect_witnesses'], f'{at}.effect_witnesses')
        _int(lane['requests'], f'{at}.requests')
        comparisons = []
        for j, c in enumerate(_list(lane['comparisons'], f'{at}.comparisons', nonempty=False)):
            c = _dict(c, ('step', 'equal'), f'{at}.comparisons[{j}]')
            comparisons.append((_int(c['step'], f'{at}.comparisons[{j}].step'),
                                _bool(c['equal'], f'{at}.comparisons[{j}].equal')))
        chance = []
        for j, c in enumerate(_list(lane['chance'], f'{at}.chance', nonempty=False)):
            cat = f'{at}.chance[{j}]'
            c = _dict(c, _CHANCE_KEYS, cat)
            if type(c['coordinate']) is not str or _COORDINATE.fullmatch(c['coordinate']) is None:
                _fail(MalformedRecord, cat, f'coordinate {c["coordinate"]!r} is malformed')
            chance.append(MappingProxyType({'step': _int(c['step'], f'{cat}.step', 1),
                                            'event': _str(c['event'], f'{cat}.event'),
                                            'role': _str(c['role'], f'{cat}.role'),
                                            'coordinate': c['coordinate'], 'draw': _int(c['draw'], f'{cat}.draw'),
                                            'threshold': _int_or_none(c['threshold'], f'{cat}.threshold'),
                                            'witnessed': _bool(c['witnessed'], f'{cat}.witnessed')}))
        unmapped = _strs(lane['unmapped_state'], f'{at}.unmapped_state')
        flags = _dict(lane['flags'], NUMERICAL_FLAGS, f'{at}.flags')
        for k in NUMERICAL_FLAGS:
            _bool(flags[k], f'{at}.flags.{k}')
        lanes[pointer] = {'terminal': lane['terminal'], 'executed': frozenset(executed),
                          'witnesses': frozenset(witnesses), 'effects': frozenset(effects),
                          'requests': lane['requests'], 'comparisons': tuple(comparisons), 'chance': tuple(chance),
                          'unmapped': tuple(unmapped), 'flags': tuple(k for k in NUMERICAL_FLAGS if flags[k])}
    expected = _leg_lanes(scenarios, 'numerical')
    if set(lanes) != expected:
        _fail(MalformedRecord, 'numerical.lanes', f'must be exactly the numerical-leg lanes: missing '
                                                  f'{sorted(expected - set(lanes))}, unexpected '
                                                  f'{sorted(set(lanes) - expected)}')
    requirements, names = [], set()
    for i, r in enumerate(_list(n['requirements'], 'numerical.requirements', nonempty=False)):
        at = f'numerical.requirements[{i}]'
        r = _dict(r, _REQUIREMENT_KEYS, at)
        name = _str(r['name'], f'{at}.name')
        if name in names:
            _fail(MalformedRecord, at, f'requirement {name!r} appears twice')
        names.add(name)
        _choice(r['kind'], REQUIREMENT_KINDS, f'{at}.kind')
        _bool(r['met'], f'{at}.met')
        if type(r['detail']) is not str:
            _fail(MalformedRecord, f'{at}.detail', 'must be a str')
        bound = []
        for j, w in enumerate(_list(r['witnesses'], f'{at}.witnesses', nonempty=False)):
            w = _dict(w, ('scenario', 'lane', 'step'), f'{at}.witnesses[{j}]')
            bound.append(((_str(w['scenario'], f'{at}.witnesses[{j}].scenario'),
                           _int(w['lane'], f'{at}.witnesses[{j}].lane')),
                          _int(w['step'], f'{at}.witnesses[{j}].step')))
        admission = None
        if r['admission'] is not None:
            a = _dict(r['admission'], ('fragment', 'sha256'), f'{at}.admission')
            if type(a['fragment']) is not str or _ADMISSION_FRAGMENT.fullmatch(a['fragment']) is None:
                _fail(MalformedRecord, f'{at}.admission.fragment', 'must be gpu_engine/ported/<name>.json')
            admission = (a['fragment'], _hex64(a['sha256'], f'{at}.admission.sha256'))
        requirements.append(MappingProxyType({'name': name, 'kind': r['kind'], 'met': r['met'], 'detail': r['detail'],
                                              'witnesses': tuple(bound), 'admission': admission}))
    deferred = _distinct_strs(n['deferred'], 'numerical.deferred')
    mutations = []
    for i, m in enumerate(_list(n['mutations'], 'numerical.mutations', nonempty=False)):
        m = _dict(m, ('leaf', 'key', 'detected', 'errored'), f'numerical.mutations[{i}]')
        mutations.append((_str(m['leaf'], f'numerical.mutations[{i}].leaf'),
                          _ref(m['key'], f'numerical.mutations[{i}].key'),
                          _bool(m['detected'], f'numerical.mutations[{i}].detected'),
                          _bool(m['errored'], f'numerical.mutations[{i}].errored')))
    return lanes, tuple(requirements), deferred, tuple(mutations)


_VIEW_KEYS = ('step', 'capture_step', 'capture_step_id', 'raw_index', 'boundary', 'request_sha256',
              'owning_prefix_sha256', 'hidden_state_sha256', 'first_mover', 'observed_branch', 'execution_witnesses',
              'status', 'state_equal', 'compared', 'differences', 'refusal')


def _parse_view(value: Any, where: str) -> dict:
    v = _dict(value, _VIEW_KEYS, where)
    step = _int(v['step'], f'{where}.step')
    boundary = _choice(v['boundary'], VIEW_BOUNDARIES, f'{where}.boundary')
    capture_step = _int_or_none(v['capture_step'], f'{where}.capture_step')
    # Ruling 12: one normalized step domain. Initial is 0 (and only initial); capture step k is k + 1.
    if (boundary == 'initial') != (step == 0):
        _fail(StepDomainRefused, where, f'step 0 is the initial boundary only, got step {step} at {boundary}')
    if boundary == 'initial':
        if capture_step is not None:
            _fail(StepDomainRefused, where, 'the initial boundary has no capture step')
    elif capture_step is None or step != capture_step + 1:
        _fail(StepDomainRefused, where, f'normalized step {step} is not capture step {capture_step!r} + 1')
    _str(v['capture_step_id'], f'{where}.capture_step_id')
    _int(v['raw_index'], f'{where}.raw_index')
    _hex64_or_none(v['request_sha256'], f'{where}.request_sha256')
    _hex64(v['owning_prefix_sha256'], f'{where}.owning_prefix_sha256')
    _hex64(v['hidden_state_sha256'], f'{where}.hidden_state_sha256')
    if v['first_mover'] is not None and (type(v['first_mover']) is not int or v['first_mover'] not in (0, 1)):
        _fail(MalformedRecord, f'{where}.first_mover', f'must be 0, 1 or null, got {v["first_mover"]!r}')
    if v['observed_branch'] is not None:
        _choice(v['observed_branch'], LANE_BRANCHES, f'{where}.observed_branch')
    executions = frozenset(_refs(v['execution_witnesses'], f'{where}.execution_witnesses', nonempty=False))
    _choice(v['status'], DEVICE_STATUSES, f'{where}.status')
    _bool(v['state_equal'], f'{where}.state_equal')
    _bool(v['compared'], f'{where}.compared')
    _strs(v['differences'], f'{where}.differences')
    if v['refusal'] is not None:
        r = _dict(v['refusal'], ('kind', 'error'), f'{where}.refusal')
        _named_code(r['kind'], f'{where}.refusal.kind')
        if type(r['error']) not in (str, int):
            _fail(MalformedRecord, f'{where}.refusal.error', 'must be a str or int')
    out = dict(v)
    out['execution_witnesses'] = executions
    return out


_PUBLIC_KEYS = ('mode', 'backend', 'contract_version', 'execution', 'table_selection_sha256', 'declaration_sha256',
                'lanes', 'controls', 'mixed_order')
_EXECUTION_CERT_KEYS = ('platform', 'compiled', 'device_kind', 'compiled_functions', 'eager_step_calls',
                        'execution_sha256')
_CONTROL_KEYS = ('observer', 'lanes', 'steps', 'public_input_sha256', 'hidden_state_sha256', 'view_sha256')


def _pair(value: Any, where: str, item) -> tuple:
    items = _list(value, where)
    if len(items) != 2:
        _fail(MalformedRecord, where, 'must be two entries')
    return tuple(item(x, f'{where}[{j}]') for j, x in enumerate(items))


def _parse_public(value: Any, scenarios: Mapping, run_id: str) -> tuple:
    p = _dict(value, _PUBLIC_KEYS, 'public')
    ex = _dict(p['execution'], _EXECUTION_CERT_KEYS, 'public.execution')
    execution = MappingProxyType({
        'platform': _choice(ex['platform'], PUBLIC_BACKENDS, 'public.execution.platform'),
        'compiled': _bool(ex['compiled'], 'public.execution.compiled'),
        'device_kind': _str(ex['device_kind'], 'public.execution.device_kind'),
        'compiled_functions': _int(ex['compiled_functions'], 'public.execution.compiled_functions'),
        'eager_step_calls': _int(ex['eager_step_calls'], 'public.execution.eager_step_calls'),
        'execution_sha256': _hex64(ex['execution_sha256'], 'public.execution.execution_sha256')})
    meta = {'mode': _choice(p['mode'], PUBLIC_MODES, 'public.mode'),
            'backend': _choice(p['backend'], PUBLIC_BACKENDS, 'public.backend'),
            'contract_version': _str(p['contract_version'], 'public.contract_version'),
            'execution': execution,
            'table_selection_sha256': _hex64(p['table_selection_sha256'], 'public.table_selection_sha256'),
            'declaration_sha256': _hex64(p['declaration_sha256'], 'public.declaration_sha256')}
    lanes, views, step_ids, raw_indices = {}, {}, set(), set()
    for i, raw in enumerate(_list(p['lanes'], 'public.lanes')):
        at = f'public.lanes[{i}]'
        lane = _dict(raw, ('scenario', 'lane', 'run_id', 'identity_sha256', 'observers'), at)
        pointer = (_str(lane['scenario'], f'{at}.scenario'), _int(lane['lane'], f'{at}.lane'))
        if pointer in lanes:
            _fail(MalformedRecord, at, f'lane {list(pointer)} appears twice')
        if pointer[0] not in scenarios or pointer[1] not in scenarios[pointer[0]]['lanes'] \
                or 'public' not in scenarios[pointer[0]]['legs']:
            _fail(MalformedRecord, at, f'lane {list(pointer)} is not a public-leg lane')
        _check_lane_identity(pointer, _hex64(lane['run_id'], f'{at}.run_id'),
                             _hex64(lane['identity_sha256'], f'{at}.identity_sha256'), run_id, scenarios, at)
        observers = _dict(lane['observers'], OBSERVERS, f'{at}.observers')
        lanes[pointer] = {}
        for o in OBSERVERS:
            parsed = []
            for j, v in enumerate(_list(observers[o], f'{at}.observers.{o}')):
                view = _parse_view(v, f'{at}.observers.{o}[{j}]')
                if view['capture_step_id'] in step_ids:
                    _fail(StepDomainRefused, f'{at}.observers.{o}[{j}]',
                          f'original capture step id {view["capture_step_id"]!r} appears twice')
                if view['raw_index'] in raw_indices:
                    _fail(StepDomainRefused, f'{at}.observers.{o}[{j}]',
                          f'raw capture index {view["raw_index"]} appears twice')
                step_ids.add(view['capture_step_id'])
                raw_indices.add(view['raw_index'])
                views.setdefault((pointer, o, view['step']), view)
                parsed.append(view)
            lanes[pointer][o] = tuple(parsed)
    expected = _leg_lanes(scenarios, 'public')
    if set(lanes) != expected:
        _fail(MalformedRecord, 'public.lanes', f'must be exactly the public-leg lanes: missing '
                                               f'{sorted(expected - set(lanes))}, unexpected '
                                               f'{sorted(set(lanes) - expected)}')
    controls = []
    for i, raw in enumerate(_list(p['controls'], 'public.controls', nonempty=False)):
        at = f'public.controls[{i}]'
        c = _dict(raw, _CONTROL_KEYS, at)
        observer = _choice(c['observer'], OBSERVERS, f'{at}.observer')
        pair = _pair(c['lanes'], f'{at}.lanes', _lane_pointer)
        if pair[0] == pair[1] or any(x not in lanes for x in pair):
            _fail(MalformedRecord, f'{at}.lanes', f'must be two distinct public lanes, got {pair}')
        steps = _pair(c['steps'], f'{at}.steps', lambda x, w: _int(x, w))
        digests = {k: _pair(c[k], f'{at}.{k}', _hex64)
                   for k in ('public_input_sha256', 'hidden_state_sha256', 'view_sha256')}
        controls.append({'observer': observer, 'lanes': pair, 'steps': steps, **digests})
    mixed = []
    for i, raw in enumerate(_list(p['mixed_order'], 'public.mixed_order', nonempty=False)):
        at = f'public.mixed_order[{i}]'
        g = _dict(raw, ('scenario', 'step', 'lanes'), at)
        name = _str(g['scenario'], f'{at}.scenario')
        if name not in scenarios or 'public' not in scenarios[name]['legs']:
            _fail(MalformedRecord, at, f'{name!r} is not a public-leg scenario')
        step = _int(g['step'], f'{at}.step', 1)
        group = _list(g['lanes'], f'{at}.lanes')
        if any(type(x) is not int or x not in scenarios[name]['lanes'] for x in group) or len(set(group)) != len(group):
            _fail(MalformedRecord, f'{at}.lanes', f'must be distinct lanes of {name!r}')
        mixed.append({'scenario': name, 'step': step, 'lanes': tuple(group)})
    return lanes, MappingProxyType(views), tuple(controls), tuple(mixed), MappingProxyType(meta)


def _excused(view: dict, decl: dict) -> bool:
    """The one refused view that does not count against a lane: a random-order lane's initial boundary, refused by
    the capture because no first mover exists yet. Author ruling 2 (ACCEPT narrowly): state, request and B2 are still
    checked, and the same initial decision must be covered by a scripted control (:func:`derive_public_verdict`)."""
    refusal = view['refusal']
    return (refusal is not None and view['boundary'] == 'initial' and decl['lane_kind'] == RANDOM_ORDER
            and refusal['kind'] == RANDOM_ORDER_NO_MOVER)


def _is_compared(view: dict) -> bool:
    return view['boundary'] in COMPARED_BOUNDARIES and view['compared'] is True and view['refusal'] is None


def _compared_steps(views: tuple, decl: dict | None = None) -> set:
    """The steps of the reader comparisons of one observer: compared, unrefused initial and request views."""
    return {v['step'] for v in views if _is_compared(v)}


_THREE_READER_KEYS = ('capture_version', 'reducer_version', 'report_sha256', 'report', 'bindings', 'cases')
_REPORT_KEYS = ('schema', 'passed', 'failures', 'capture_sha256', 'declaration_sha256', 'declared_blocks',
                'source_bindings', 'cases')
_REPORT_CASE_KEYS = ('case_id', 'added_by', 'lane_kind', 'blocks', 'facts', 'attempted', 'compared', 'joint_match')
_FACT_KEYS = ('name', 'field', 'rows', 'columns')
_CASE_KEYS = ('case_id', 'declaration', 'declaration_sha256', 'mask', 'oracle_blocks', 'oracle_mask_sha256',
              'oracle_plan_sha256', 'oracle_consumed_sha256', 'inputs', 'full', 'masked', 'oracle_sha256',
              'oracle_refusal', 'differences')
_DECLARATION_KEYS = ('family', 'keys', 'capture_sha256', 'scenario', 'lane', 'observer', 'step', 'execution_step',
                     'oracle_groups', 'whole_view', 'reducer_case_ids')


def _reader_map(value: Any, where: str) -> dict:
    m = _dict(value, READERS, where)
    return {r: _hex64_or_none(m[r], f'{where}.{r}') for r in READERS}


def _index_tuple(value: Any, size: int, where: str) -> tuple | None:
    if value is None:
        return None
    items = _list(value, where)
    if len(set(items)) != len(items) or any(type(i) is not int or not 0 <= i < size for i in items):
        _fail(MalformedRecord, where, f'must be null or distinct ints in 0..{size - 1}')
    return tuple(items)


def _parse_report(value: Any) -> MappingProxyType:
    r = _dict(value, _REPORT_KEYS, 'three_reader.report')
    _str(r['schema'], 'three_reader.report.schema')
    _bool(r['passed'], 'three_reader.report.passed')
    _strs(r['failures'], 'three_reader.report.failures')
    _hex64(r['capture_sha256'], 'three_reader.report.capture_sha256')
    _hex64_or_none(r['declaration_sha256'], 'three_reader.report.declaration_sha256')
    _distinct_strs(r['declared_blocks'], 'three_reader.report.declared_blocks')
    sb = _dict(r['source_bindings'], SOURCE_BINDING_NAMES, 'three_reader.report.source_bindings')
    bindings = {}
    for name in SOURCE_BINDING_NAMES:
        m = _SOURCE_BINDING.fullmatch(sb[name]) if type(sb[name]) is str else None
        if m is None:
            _fail(MalformedRecord, f'three_reader.report.source_bindings.{name}', 'must be "<closure path>@<sha256>"')
        bindings[name] = (_rel_path(m.group('path'), f'three_reader.report.source_bindings.{name}'), m.group('sha'))
    cases = {}
    for i, raw in enumerate(_list(r['cases'], 'three_reader.report.cases')):
        at = f'three_reader.report.cases[{i}]'
        c = _dict(raw, _REPORT_CASE_KEYS, at)
        case_id = _str(c['case_id'], f'{at}.case_id')
        if case_id in cases:
            _fail(MalformedRecord, at, f'case {case_id!r} appears twice')
        facts = []
        for j, f in enumerate(_list(c['facts'], f'{at}.facts', nonempty=False)):
            fat = f'{at}.facts[{j}]'
            f = _dict(f, _FACT_KEYS, fat)
            _str(f['name'], f'{fat}.name')
            field = _choice(f['field'], COMPARED_FIELDS, f'{fat}.field')
            shape = FIELD_SHAPES[field]
            rows = _index_tuple(f['rows'], shape[0], f'{fat}.rows')
            if len(shape) == 1:
                if f['columns'] is not None:
                    _fail(MalformedRecord, fat, f'{field} has no columns')
                columns = None
            else:
                columns = _index_tuple(f['columns'], shape[1], f'{fat}.columns')
            facts.append((f['name'], field, rows, columns))
        counts = {k: _int(c[k], f'{at}.{k}') for k in ('attempted', 'compared', 'joint_match')}
        if not counts['attempted'] >= counts['compared'] >= counts['joint_match']:
            _fail(MalformedRecord, at, f'counts must satisfy attempted >= compared >= joint_match, got {counts}')
        cases[case_id] = MappingProxyType({
            'added_by': _str(c['added_by'], f'{at}.added_by'),
            'lane_kind': _choice(c['lane_kind'], LANE_KINDS, f'{at}.lane_kind'),
            'blocks': _distinct_strs(c['blocks'], f'{at}.blocks'), 'facts': tuple(facts), **counts})
    return MappingProxyType({'schema': r['schema'], 'passed': r['passed'], 'failures': tuple(r['failures']),
                             'capture_sha256': r['capture_sha256'], 'declaration_sha256': r['declaration_sha256'],
                             'declared_blocks': tuple(r['declared_blocks']),
                             'source_bindings': MappingProxyType(bindings), 'cases': MappingProxyType(cases)})


def _is_b07_definition(case_id: str, entry: Mapping) -> bool:
    kind = dict(B07_CASES).get(case_id)
    return (kind is not None and entry['added_by'] == B07_BATCH and entry['lane_kind'] == kind
            and entry['blocks'] == () and entry['facts'] == tuple((f, f, None, None) for f in COMPARED_FIELDS))


def _parse_three_reader(value: Any, expected: Expected, public: Mapping, views: Mapping, scenarios: Mapping,
                        artifacts: Mapping, declared_blocks: tuple) -> tuple:
    t = _dict(value, _THREE_READER_KEYS, 'three_reader')
    bindings = _dict(t['bindings'], THREE_READER_BINDINGS, 'three_reader.bindings')
    for k in THREE_READER_BINDINGS:
        _hex64(bindings[k], f'three_reader.bindings.{k}')
    report = _parse_report(t['report'])
    meta = {'capture_version': _str(t['capture_version'], 'three_reader.capture_version'),
            'reducer_version': _str(t['reducer_version'], 'three_reader.reducer_version'),
            'report_sha256': _hex64(t['report_sha256'], 'three_reader.report_sha256'),
            'report_derived_sha256': report_sha256(t['report']),
            'report': report, 'bindings': MappingProxyType(dict(bindings))}
    cases, ids, case_at = [], set(), {}
    for i, raw in enumerate(_list(t['cases'], 'three_reader.cases')):
        at = f'three_reader.cases[{i}]'
        c = _dict(raw, _CASE_KEYS, at)
        case_id = _str(c['case_id'], f'{at}.case_id')
        if case_id in ids:
            _fail(MalformedRecord, at, f'case id {case_id!r} repeats')
        ids.add(case_id)
        d = _dict(c['declaration'], _DECLARATION_KEYS, f'{at}.declaration')
        if d['family'] != expected.family:
            raise EvidenceBindingRefused(f'{at}: declared for family {d["family"]!r}, not {expected.family!r}')
        keys = _refs(d['keys'], f'{at}.declaration.keys')
        stray = sorted(set(keys) - expected.keys)
        if stray:
            raise EvidenceBindingRefused(f'{at}: declares keys {stray} that are not keys of {expected.family!r}')
        if _hex64(d['capture_sha256'], f'{at}.declaration.capture_sha256') != artifacts['public_capture']:
            raise EvidenceBindingRefused(f'{at}: its address names capture {d["capture_sha256"]}, not the bound public '
                                         f'capture {artifacts["public_capture"]}')
        pointer = (_str(d['scenario'], f'{at}.declaration.scenario'), _int(d['lane'], f'{at}.declaration.lane'))
        if pointer not in public:
            raise EvidenceBindingRefused(f'{at}: lane {list(pointer)} is not a public lane of this record')
        observer = _choice(d['observer'], OBSERVERS, f'{at}.declaration.observer')
        step = _int(d['step'], f'{at}.declaration.step')
        decl = scenarios[pointer[0]]['lanes'][pointer[1]]
        if step not in _compared_steps(public[pointer][observer]):
            raise EvidenceBindingRefused(f'{at}: step {step} is not a compared, unrefused reader step of lane '
                                         f'{list(pointer)} for {observer}')
        address = (pointer, observer, step)
        if address in case_at:
            raise EvidenceBindingRefused(f'{at}: address (capture, {pointer[0]}, {pointer[1]}, step {step}, {observer}) '
                                         f'is already the address of case {case_at[address]["case_id"]!r}')
        execution_step = _int_or_none(d['execution_step'], f'{at}.declaration.execution_step')
        if execution_step is not None and (execution_step > step or (pointer, observer, execution_step) not in views):
            raise EvidenceBindingRefused(f'{at}: execution_step {execution_step} is not a view step of lane '
                                         f'{list(pointer)} at or before step {step}')
        groups = _strs(d['oracle_groups'], f'{at}.declaration.oracle_groups', nonempty=True)
        if len(set(groups)) != len(groups) or any(g not in ORACLE_GROUPS for g in groups):
            _fail(MalformedRecord, f'{at}.declaration.oracle_groups', f'must be distinct names of {ORACLE_GROUPS}, '
                                                                      f'got {groups!r}')
        whole = _bool(d['whole_view'], f'{at}.declaration.whole_view')
        reducer_ids = _distinct_strs(d['reducer_case_ids'], f'{at}.declaration.reducer_case_ids', nonempty=True)
        for rid in reducer_ids:
            entry = report['cases'].get(rid)
            if entry is None:
                raise EvidenceBindingRefused(f'{at}: reducer case {rid!r} is not a case of the bound reducer report')
            if entry['lane_kind'] != decl['lane_kind']:
                raise EvidenceBindingRefused(f'{at}: reducer case {rid!r} is a {entry["lane_kind"]} case; lane '
                                             f'{list(pointer)} is {decl["lane_kind"]}')
        if _hex64(c['declaration_sha256'], f'{at}.declaration_sha256') != case_declaration_sha256(d):
            raise EvidenceBindingRefused(f'{at}: declaration_sha256 is not the digest of its exact declaration')
        # The actual expected mask: five bitmaps and the oracle's blocks, bound by digest.
        mask_raw = _dict(c['mask'], COMPARED_FIELDS, f'{at}.mask')
        mask = {f: _mask_cells(mask_raw[f], f, f'{at}.mask.{f}') for f in COMPARED_FIELDS}
        oracle_blocks = _distinct_strs(c['oracle_blocks'], f'{at}.oracle_blocks')
        unknown = sorted(set(oracle_blocks) - set(declared_blocks))
        if unknown:
            raise EvidenceBindingRefused(f'{at}: oracle blocks {unknown} are not declared blocks {list(declared_blocks)}')
        if _hex64(c['oracle_mask_sha256'], f'{at}.oracle_mask_sha256') != oracle_mask_sha256(mask_raw, oracle_blocks):
            raise EvidenceBindingRefused(f'{at}: oracle_mask_sha256 is not the digest of its mask and blocks')
        # Every reducer case the step names must be fully covered by the mask (the reducer's coverage rule).
        for rid in reducer_ids:
            entry = report['cases'][rid]
            for fname, field, rows, columns in entry['facts']:
                missing = _fact_cells(field, rows, columns) - mask[field]
                if missing:
                    raise EvidenceBindingRefused(f'{at}: the mask leaves {len(missing)} cell(s) of {field} required by '
                                                 f'reducer case {rid!r} fact {fname!r} unasserted')
            missing_blocks = sorted(set(entry['blocks']) - set(oracle_blocks))
            if missing_blocks:
                raise EvidenceBindingRefused(f'{at}: reducer case {rid!r} needs oracle blocks {missing_blocks}')
        if whole:
            # V3: whole means every compared cell of all five fields and every declared block, and the reviewed B07
            # case of this lane kind. The seven oracle groups are not a whole view.
            short = [f'{f} ({len(mask[f])} of {_field_cells(f)} cells)' for f in COMPARED_FIELDS
                     if len(mask[f]) != _field_cells(f)]
            if short:
                raise EvidenceBindingRefused(f'{at}: a whole-view case asserts every compared cell; short: {short}')
            if tuple(oracle_blocks) != tuple(declared_blocks):
                raise EvidenceBindingRefused(f'{at}: a whole-view case names every declared block '
                                             f'{list(declared_blocks)}, got {list(oracle_blocks)}')
            b07 = B07_CASE_OF_LANE_KIND[decl['lane_kind']]
            if b07 not in reducer_ids or not _is_b07_definition(b07, report['cases'][b07]):
                raise EvidenceBindingRefused(f'{at}: a whole-view case names the reviewed B07 case {b07!r} of its lane '
                                             'kind, with its reviewed definition')
        oracle = _hex64_or_none(c['oracle_sha256'], f'{at}.oracle_sha256')
        oracle_refusal = None if c['oracle_refusal'] is None else _named_code(c['oracle_refusal'],
                                                                              f'{at}.oracle_refusal')
        if (oracle is None) == (oracle_refusal is None):
            _fail(MalformedRecord, at, 'exactly one of oracle_sha256 and oracle_refusal is null')
        plan = _hex64_or_none(c['oracle_plan_sha256'], f'{at}.oracle_plan_sha256')
        consumed = _hex64_or_none(c['oracle_consumed_sha256'], f'{at}.oracle_consumed_sha256')
        if oracle is not None and (plan is None or consumed is None):
            _fail(MalformedRecord, at, 'an oracle answer binds its plan and its consumed observer input')
        case = {'case_id': case_id, 'keys': frozenset(keys), 'pointer': pointer, 'observer': observer, 'step': step,
                'execution_step': execution_step, 'whole_view': whole, 'reducer_case_ids': reducer_ids,
                'asserted': sum(len(mask[f]) for f in COMPARED_FIELDS) + len(oracle_blocks),
                'inputs': _reader_map(c['inputs'], f'{at}.inputs'),
                'full': _reader_map(c['full'], f'{at}.full'),
                'masked': _reader_map(c['masked'], f'{at}.masked'),
                'oracle': oracle, 'oracle_refusal': oracle_refusal,
                'differences': tuple(_strs(c['differences'], f'{at}.differences'))}
        case_at[address] = case
        cases.append(case)
    return tuple(cases), MappingProxyType(case_at), MappingProxyType(meta)


_KEY_ENTRY_KEYS = ('kind', 'key', 'bridge', 'table_comparison', 'obligations', 'integration_lane')


def _member_lane(value: Any, where: str, scenarios: Mapping, legs: tuple) -> tuple:
    pointer = _lane_pointer(value, where)
    scenario = scenarios.get(pointer[0])
    if scenario is None or pointer[1] not in scenario['lanes'] or not set(legs) <= scenario['legs']:
        _fail(ObligationEvidenceRefused, where, f'{list(pointer)} is not a lane of a scenario running the '
                                                f'{" and ".join(legs)} leg(s)')
    return pointer


def _parse_member_evidence(value: Any, expected: Expected, scenarios: Mapping) -> Mapping:
    """Per member: its NUM+P1+P2 integration lane and, for ability and item members, the four obligations; the
    numerical obligation must use the mutation or witness the reviewed specification chose (V8)."""
    out = {}

    def decl(pointer):
        return scenarios[pointer[0]]['lanes'][pointer[1]]

    for i, raw in enumerate(_list(value, 'keys')):
        at = f'keys[{i}]'
        entry = _dict(raw, _KEY_ENTRY_KEYS, at)
        ref = _ref({'kind': entry['kind'], 'key': entry['key']}, at)
        if ref in out:
            _fail(MalformedRecord, at, f'{ref[0]} {ref[1]!r} appears twice')
        if ref not in expected.keys:
            raise FamilyMismatch(f'{at}: {ref} is not a member of family {expected.family!r}')
        own = (ref, 'holder') if expected.holder_family else None
        integration = _member_lane(entry['integration_lane'], f'{at}.integration_lane', scenarios, LEGS)
        d = decl(integration)
        if d['mechanic'] != ref or d['subject'] != own:
            _fail(ObligationEvidenceRefused, f'{at}.integration_lane',
                  f'lane {list(integration)} does not execute {ref} as its declared mechanic'
                  + (' and holder' if own else ''))
        obligations = None
        if expected.holder_family:
            if entry['table_comparison'] is not None:
                _fail(ObligationEvidenceRefused, at, 'an ability or item member carries its four obligations, not a '
                                                     'table comparison')
            ob = _dict(entry['obligations'], OBLIGATIONS, f'{at}.obligations', ObligationEvidenceRefused)
            c = _dict(ob['control'], ('holder', 'control'), f'{at}.obligations.control', ObligationEvidenceRefused)
            holder = _member_lane(c['holder'], f'{at}.obligations.control.holder', scenarios, LEGS)
            control = _member_lane(c['control'], f'{at}.obligations.control.control', scenarios, LEGS)
            dh, dc = decl(holder), decl(control)
            if dh['subject'] != (ref, 'holder') or dc['subject'] != (ref, 'control'):
                _fail(ObligationEvidenceRefused, f'{at}.obligations.control',
                      f'the holder lane must declare {ref} as holder and the control lane as control')
            if (dh['mechanic'], dh['branch'], dh['user_order']) != (dc['mechanic'], dc['branch'], dc['user_order']):
                _fail(ObligationEvidenceRefused, f'{at}.obligations.control',
                      'the holder and control lanes must declare the same mechanic, branch and order')
            n = _dict(ob['numerical'], ('lane', 'mutation_leaf', 'witness'), f'{at}.obligations.numerical',
                      ObligationEvidenceRefused)
            nlane = _member_lane(n['lane'], f'{at}.obligations.numerical.lane', scenarios, ('numerical',))
            if decl(nlane)['subject'] != (ref, 'holder'):
                _fail(ObligationEvidenceRefused, f'{at}.obligations.numerical', f'lane {list(nlane)} is not a holder '
                                                                                f'lane of {ref}')
            leaf, witness = n['mutation_leaf'], n['witness']
            if (leaf is None) == (witness is None):
                _fail(ObligationEvidenceRefused, f'{at}.obligations.numerical',
                      'names exactly one of mutation_leaf (a table effect) and witness (no table effect)')
            for name, v in (('mutation_leaf', leaf), ('witness', witness)):
                if v is not None:
                    _str(v, f'{at}.obligations.numerical.{name}', ObligationEvidenceRefused)
            chosen = expected.numerical_class.get(ref)
            if chosen is not None:
                cls, value = chosen
                if cls == TABLE_CLASS:
                    m = _TABLE_LEAF.fullmatch(leaf) if leaf is not None else None
                    if m is None or m.group('path') not in value:
                        _fail(ObligationEvidenceRefused, f'{at}.obligations.numerical',
                              f'the reviewed specification chooses table: mutation_leaf is one of {list(value)} at '
                              f'the member\'s vocabulary index ("<leaf>[<index>]"), got leaf {leaf!r} and witness '
                              f'{witness!r}')
                elif witness != value:
                    _fail(ObligationEvidenceRefused, f'{at}.obligations.numerical',
                          f'the reviewed specification chooses non_table witness {value!r}; the record names leaf '
                          f'{leaf!r} and witness {witness!r}')
            public_obligations = {}
            for name, minimum in (('reveal', 0), ('downstream', 1)):
                r = _dict(ob[name], ('lane', 'step'), f'{at}.obligations.{name}', ObligationEvidenceRefused)
                rlane = _member_lane(r['lane'], f'{at}.obligations.{name}.lane', scenarios, ('public',))
                if decl(rlane)['subject'] != (ref, 'holder'):
                    _fail(ObligationEvidenceRefused, f'{at}.obligations.{name}', f'lane {list(rlane)} is not a holder '
                                                                                 f'lane of {ref}')
                public_obligations[name] = (rlane, _int(r['step'], f'{at}.obligations.{name}.step', minimum,
                                                        ObligationEvidenceRefused))
            obligations = {'control': (holder, control), 'numerical': (nlane, leaf, witness), **public_obligations}
        elif entry['obligations'] is not None:
            _fail(ObligationEvidenceRefused, at, 'a move member carries no ability or item obligations')
        out[ref] = {'integration': integration, 'obligations': obligations}
    missing = sorted(expected.keys - set(out))
    if missing:
        raise FamilyMismatch(f'keys: members {missing} of {expected.family!r} carry no evidence')
    return MappingProxyType(out)


def _parse_declaration(value: Any) -> tuple:
    """The declaration payload: ``(base, blocks, block keys)``."""
    d = _dict(value, ('base', 'blocks'), 'declaration', DeclarationBindingRefused)
    base = _dict(d['base'], V5_BASE_KEYS, 'declaration.base', DeclarationBindingRefused)
    if base['observation_schema'] != V5_OBSERVATION_SCHEMA or base['training_schema'] != V5_TRAINING_SCHEMA:
        raise DeclarationBindingRefused(f'declaration.base: must extend {V5_OBSERVATION_SCHEMA} / {V5_TRAINING_SCHEMA}, '
                                        f'got {base["observation_schema"]!r} / {base["training_schema"]!r}')
    _hex64(base['contract_descriptor_sha256'], 'declaration.base.contract_descriptor_sha256', DeclarationBindingRefused)
    blocks = _list(d['blocks'], 'declaration.blocks', DeclarationBindingRefused, nonempty=False)
    keys, names = [], set()
    for i, b in enumerate(blocks):
        at = f'declaration.blocks[{i}]'
        b = _dict(b, DECLARATION_BLOCK_KEYS, at, DeclarationBindingRefused)
        name = _str(b['name'], f'{at}.name', DeclarationBindingRefused)
        version = _int(b['version'], f'{at}.version', 1, DeclarationBindingRefused)
        if name in names:
            raise DeclarationBindingRefused(f'{at}: block name {name!r} appears twice')
        names.add(name)
        keys.append(f'{name}.v{version}')
    return dict(base), list(blocks), tuple(keys)


def _check_artifacts(value: Any) -> dict:
    a = _dict(value, ARTIFACTS, 'artifacts')
    for k in ARTIFACTS:
        _hex64(a[k], f'artifacts.{k}')
    return a


_EXECUTION_KEYS = ('numerical_run_id', 'public_run_id', 'scenario_set_sha256', 'admissions')


def _execution_runs(value: Any) -> tuple:
    e = _dict(value, _EXECUTION_KEYS, 'execution')
    numerical = _hex64(e['numerical_run_id'], 'execution.numerical_run_id')
    public = _hex64(e['public_run_id'], 'execution.public_run_id')
    if numerical == public:
        raise EvidenceBindingRefused('execution: the numerical and public runs are separately authenticated runs; their '
                                     'run ids are equal')
    return numerical, public


def evidence_of(record: Mapping, expected: Expected) -> Evidence:
    """Validate a decoded record's certificate against the expected coverage and index it."""
    if type(expected) is not Expected:
        raise FamilyTableRefused(f'an Expected is required, got {type(expected).__name__}')
    artifacts = _check_artifacts(record['artifacts'])
    numerical_run, public_run = _execution_runs(record['execution'])
    _, _, declared_blocks = _parse_declaration(record['declaration'])
    scenarios = _parse_scenarios(record['scenarios'], expected)
    numerical, requirements, deferred, mutations = _parse_numerical(record['numerical'], scenarios, numerical_run)
    public, views, controls, mixed, public_meta = _parse_public(record['public'], scenarios, public_run)
    cases, case_at, reader_meta = _parse_three_reader(record['three_reader'], expected, public, views, scenarios,
                                                      artifacts, declared_blocks)
    members = _parse_member_evidence(record['keys'], expected, scenarios)
    return Evidence(expected, MappingProxyType(scenarios), MappingProxyType(numerical), requirements, deferred,
                    mutations, MappingProxyType(public), views, controls, mixed, public_meta, cases, case_at,
                    reader_meta, members, declared_blocks, MappingProxyType(dict(artifacts)))


# ---- Verdict derivation -------------------------------------------------------------------------------------------


def _decl(ev: Evidence, pointer: tuple) -> dict:
    return ev.scenarios[pointer[0]]['lanes'][pointer[1]]


def _fills(decl: dict, member: tuple, branch: str, order: str | None, expected: Expected) -> bool:
    if decl['mechanic'] != member or decl['branch'] != branch or (order is not None and decl['user_order'] != order):
        return False
    if expected.holder_family:
        return decl['subject'] == (member, 'holder')
    return decl['subject'] is None


def _cell_name(member: tuple, branch: str, order: str | None) -> str:
    return f'cell {member[1]}/{branch}/{order or "either"}'


def _chance_reasons(lane: dict, decl: dict, at: str) -> list:
    """V7: the lane's rolls derived against its pinned chance contract."""
    thin, seen = [], {}
    plan = decl['chance_plan']
    for c in lane['chance']:
        key = (c['step'], c['coordinate'])
        if key in seen:
            thin.append(f'{at}: roll {c["coordinate"]} at step {c["step"]} is recorded twice')
            continue
        seen[key] = c
    for key, p in sorted(plan.items()):
        c = seen.get(key)
        where = f'{at}: roll {p["event"]}/{key[1]} at step {key[0]}'
        if p['draw'] is None:
            if c is not None:
                thin.append(f'{where} was drawn where the scenario contract requires no draw')
            continue
        if c is None:
            thin.append(f'{where}: required roll omitted')
            continue
        if (c['event'], c['role']) != (p['event'], p['role']):
            thin.append(f'{where}: observed as {c["event"]}/{c["role"]}, the contract requires {p["event"]}/{p["role"]}')
        if c['draw'] != p['draw']:
            thin.append(f'{where}: drew {c["draw"]}, the contract requires {p["draw"]}')
        if c['threshold'] != p['threshold']:
            thin.append(f'{where}: inconsistent threshold {c["threshold"]!r}, the contract requires '
                        f'{p["threshold"]!r} (outcome {p["outcome"]})')
        if c['witnessed'] is not True:
            thin.append(f'{where}: not witnessed')
    for key in sorted(set(seen) - set(plan)):
        thin.append(f'{at}: roll {key[1]} at step {key[0]} is not in the scenario contract (unplanned roll)')
    if decl['branch'] == 'M' and not any(p['draw'] is not None and p['outcome'] == 'failure' for p in plan.values()):
        thin.append(f'{at}: a miss lane without a failing threshold roll in its chance contract')
    return thin


def _numerical_lane_reasons(ev: Evidence, pointer: tuple) -> tuple:
    """``(failed, gap, thin)`` reasons of one numerical lane."""
    lane, decl = ev.numerical[pointer], _decl(ev, pointer)
    at = f'numerical {pointer[0]}:{pointer[1]}'
    failed, gap, thin = [], [], []
    if lane['terminal'] in STATE_FAILED_STATUSES:
        failed.append(f'{at}: terminal {lane["terminal"]}')
    elif lane['terminal'] != EXACT:
        gap.append(f'{at}: terminal {lane["terminal"]} (not EXACT)')
    failed += [f'{at}: state comparison at step {step} not equal' for step, equal in lane['comparisons'] if not equal]
    gap += [f'{at}: {flag}' for flag in lane['flags']]
    gap += [f'{at}: unmapped state {name}' for name in lane['unmapped']]
    if lane['requests'] < 1:
        gap.append(f'{at}: no request')
    if len(lane['comparisons']) != lane['requests']:
        gap.append(f'{at}: {lane["requests"]} requests but {len(lane["comparisons"])} state comparisons')
    if len({step for step, _ in lane['comparisons']}) != len(lane['comparisons']):
        gap.append(f'{at}: a state comparison step repeats')
    subject = decl['subject']
    self_control = subject is not None and subject[1] == 'control' and subject[0] == decl['mechanic']
    if not self_control and decl['mechanic'] not in lane['executed']:
        thin.append(f'{at}: declared mechanic {decl["mechanic"]} was not executed')
    if subject is not None and subject[1] == 'control' and subject[0] in lane['executed']:
        thin.append(f'{at}: control subject {subject[0]} executed in its control lane')
    if decl['branch'] not in lane['witnesses']:
        thin.append(f'{at}: declared branch {decl["branch"]} was not witnessed')
    thin += _chance_reasons(lane, decl, at)
    if subject is not None and subject[1] == 'holder' and subject[0] not in lane['executed']:
        thin.append(f'{at}: holder subject {subject[0]} was not executed')
    return failed, gap, thin


def _numerical_good(ev: Evidence) -> set:
    return {p for p in ev.numerical if not any(_numerical_lane_reasons(ev, p))}


def derive_state_verdict(ev: Evidence) -> Derived:
    """The state verdict from the numerical ledger.
    FAILED: a failed terminal or an unequal state comparison.
    HARNESS_GAP: any other non-EXACT terminal, a flagged lane, unmapped state, a missing or repeated comparison, or an
    errored mutation.
    THIN: a declared mechanic or branch not witnessed, a roll that disagrees with the lane's chance contract (omitted,
    unplanned, drawn where no draw is required, another draw or threshold, unwitnessed), a miss lane without a failing
    roll, a derived requirement missing, of another kind, unmet, or met without a witness on a good numerical lane at
    a compared step, an undetected mutation, a missing per-member mutation, an expected cell or holder subject without
    a good lane, a member whose integration lane is not good, or an ability or item member whose numerical obligation
    is unclassified by the specification or not backed by its chosen evidence (a detected mutation at the chosen leaf,
    or the chosen non-table witness observed on its lane).
    PROVEN otherwise."""
    if type(ev) is not Evidence:
        raise MalformedRecord('derive_state_verdict needs an Evidence')
    failed, gap, thin = [], [], []
    for pointer in sorted(ev.numerical):
        f, g, t = _numerical_lane_reasons(ev, pointer)
        failed += f
        gap += g
        thin += t
    gap += [f'mutation {leaf} errored' for leaf, _, _, errored in ev.mutations if errored]
    if failed:
        return Derived(FAILED, tuple(failed))
    if gap:
        return Derived(HARNESS_GAP, tuple(gap))
    exp = ev.expected
    good = _numerical_good(ev)
    if not ev.requirements:
        thin.append('no boundary or interaction requirement recorded')
    recorded = {r['name']: r for r in ev.requirements}
    for name, kind in exp.requirements:
        if name not in recorded:
            thin.append(f'requirement {name!r} (derived from the specification) is not recorded')
        elif recorded[name]['kind'] != kind:
            thin.append(f'requirement {name!r} is recorded as {recorded[name]["kind"]}, the specification derives {kind}')
    for r in ev.requirements:
        if r['met'] is not True:
            thin.append(f'requirement {r["name"]} not met: {r["detail"]}')
            continue
        if not r['witnesses']:
            thin.append(f'requirement {r["name"]} is met with no witness bound to an observed lane and step')
        for pointer, step in r['witnesses']:
            steps = {s for s, _ in ev.numerical[pointer]['comparisons']} if pointer in ev.numerical else set()
            if pointer not in good or step not in steps:
                thin.append(f'requirement {r["name"]}: witness {list(pointer)} step {step} is not a compared step of a '
                            'good numerical lane')
    holder_mutation = any(c is not None and c[0] == TABLE_CLASS for c in exp.numerical_class.values())
    needs_mutation = not exp.holder_family or holder_mutation
    if needs_mutation and not ev.mutations:
        thin.append('no mutation self-test')
    thin += [f'mutation {leaf} not detected' for leaf, _, detected, _ in ev.mutations if not detected]
    good_mutations = [(leaf, key) for leaf, key, detected, errored in ev.mutations if detected and not errored]
    attributed = {key for _, key in good_mutations}
    if not exp.holder_family:
        thin += [f'no detected mutation attributed to {ref}' for ref in exp.full_set if ref not in attributed]
        for ref, chosen in sorted(exp.numerical_class.items()):
            if chosen is not None and chosen[0] == MOVE_ROW_CLASS and not any(
                    key == ref and leaf.startswith(MOVE_ROW_LEAF_PREFIX) for leaf, key in good_mutations):
                thin.append(f'member {ref}: the specification classifies it move_row; no detected own-row mutation '
                            f'({MOVE_ROW_LEAF_PREFIX!r}<path>) is attributed to it')
    decls = {p: _decl(ev, p) for p in good}
    for member, branch, order in exp.ordered_cells:
        if not any(_fills(d, member, branch, order, exp) for d in decls.values()):
            thin.append(f'{_cell_name(member, branch, order)}: no good numerical lane')
    for subject in exp.subjects:
        if not any(d['subject'] == (subject, 'holder') for d in decls.values()):
            thin.append(f'subject {subject}: no good numerical holder lane')
    for member, mev in sorted(ev.members.items()):
        integration = mev['integration']
        if integration not in good or member not in ev.numerical[integration]['executed']:
            thin.append(f'member {member}: its {LANE_OBLIGATION} integration lane {list(integration)} has no good '
                        f'numerical result executing it')
        ob = mev['obligations']
        if ob is None:
            continue
        for pointer, role in zip(ob['control'], SUBJECT_ROLES):
            if pointer not in good:
                thin.append(f'member {member}: control obligation {role} lane {list(pointer)} has no good numerical '
                            'result')
        nlane, leaf, witness = ob['numerical']
        if nlane not in good or member not in ev.numerical[nlane]['executed']:
            thin.append(f'member {member}: numerical obligation lane {list(nlane)} has no good numerical result '
                        'executing it')
        chosen = exp.numerical_class.get(member)
        if chosen is None:
            thin.append(f'member {member}: the reviewed specification does not classify its numerical obligation '
                        '(spec.member_checks): the record cannot choose a mutation or a non-table witness')
        elif chosen[0] == TABLE_CLASS:
            if (leaf, member) not in good_mutations:
                thin.append(f'member {member}: numerical obligation mutation {leaf!r} is not a detected mutation '
                            'attributed to it')
        elif nlane not in ev.numerical or chosen[1] not in ev.numerical[nlane]['effects']:
            thin.append(f'member {member}: the non-table witness {chosen[1]!r} the specification chooses is not '
                        f'observed on lane {list(nlane)}')
    return Derived(THIN, tuple(thin)) if thin else Derived(PROVEN, ())


def _view_key(ev: Evidence, view: dict, observer: str) -> str | None:
    """The comparison key of one view, recomputed from its five fields (V4)."""
    if view['request_sha256'] is None:
        return None
    meta = ev.public_meta
    return comparison_key(meta['contract_version'], OBSERVER_SIDE[observer], view['request_sha256'],
                          view['owning_prefix_sha256'], meta['table_selection_sha256'])


def _public_lane_reasons(ev: Evidence, pointer: tuple) -> tuple:
    """``(failed, thin)`` reasons of one public lane over both observers."""
    decl, steps = _decl(ev, pointer), ev.scenarios[pointer[0]]['steps']
    failed, thin = [], []
    subject = decl['subject']
    self_control = subject is not None and subject[1] == 'control' and subject[0] == decl['mechanic']
    for observer in OBSERVERS:
        views = ev.public[pointer][observer]
        at = f'public {pointer[0]}:{pointer[1]} {observer}'
        if [v['step'] for v in views] != list(range(len(views))):
            thin.append(f'{at}: views are not one per step from step 0')
        if views[0]['boundary'] != 'initial' or any(v['boundary'] == 'initial' for v in views[1:]):
            thin.append(f'{at}: the initial view is missing or repeated')
        if any(v['boundary'] == 'terminal' for v in views[:-1]):
            thin.append(f'{at}: a view after the terminal view')
        last = views[-1]
        if last['boundary'] == 'terminal' and last['step'] > steps:
            thin.append(f'{at}: terminal after the scenario steps')
        if last['boundary'] != 'terminal' and last['step'] != steps:
            thin.append(f'{at}: views stop at step {last["step"]} of {steps} without a terminal view')
        for v in views:
            vat = f'{at} step {v["step"]}'
            if v['boundary'] != 'terminal' and v['request_sha256'] is None:
                thin.append(f'{vat}: no owning request')
            if v['state_equal'] is not True:
                failed.append(f'{vat}: the public step state differs from the state leg')
            if v['status'] in DEVICE_FAILED_STATUSES:
                failed.append(f'{vat}: device {v["status"]}')
            elif v['status'] in DEVICE_UNPROVEN_STATUSES:
                thin.append(f'{vat}: device {v["status"]} never earns PROVEN')
            if v['differences']:
                failed.append(f'{vat}: differences {v["differences"]}')
            other = ev.views.get((pointer, OBSERVERS[1 - OBSERVERS.index(observer)], v['step']))
            if other is not None and other['first_mover'] != v['first_mover']:
                thin.append(f'{vat}: the two observers record different first movers')
            if _excused(v, decl):
                continue
            if v['boundary'] in COMPARED_BOUNDARIES and v['compared'] is not True:
                thin.append(f'{vat}: view not compared')
            if v['refusal'] is not None:
                thin.append(f'{vat}: required view refused ({v["refusal"]["kind"]})')
        if not _compared_steps(views):
            thin.append(f'{at}: no compared reader view')
        if decl['branch'] not in {v['observed_branch'] for v in views}:
            thin.append(f'{at}: declared branch {decl["branch"]} not observed')
        observed = frozenset().union(*(v['execution_witnesses'] for v in views))
        if not self_control and decl['mechanic'] not in observed:
            thin.append(f'{at}: declared mechanic {decl["mechanic"]} never observed executing')
        if subject is not None and subject[1] == 'holder' and subject[0] not in observed:
            thin.append(f'{at}: holder subject {subject[0]} never observed executing')
        if subject is not None and subject[1] == 'control' and subject[0] in observed:
            thin.append(f'{at}: control subject {subject[0]} observed executing in its control lane')
    return failed, thin


def _public_good(ev: Evidence) -> set:
    return {p for p in ev.public if not any(_public_lane_reasons(ev, p))}


def _case_full(case: dict | None) -> str | None:
    if case is None:
        return None
    full = {case['full'][r] for r in READERS}
    return next(iter(full)) if len(full) == 1 and None not in full else None


def _control_reasons(ev: Evidence, control: dict, good: set) -> list:
    """V5: a hidden-state control names its compared steps; its digests must equal the recomputed comparison keys,
    the captured hidden-state digests and the cases' full views at those addresses."""
    a, b = control['lanes']
    sa, sb = control['steps']
    observer = control['observer']
    at = f'control {observer} {list(a)}@{sa}/{list(b)}@{sb}'
    reasons = []
    if a not in good or b not in good:
        reasons.append(f'{at}: a control lane has no good public evidence')
    if _decl(ev, a)['mechanic'] != _decl(ev, b)['mechanic']:
        reasons.append(f'{at}: the two lanes declare different mechanics')
    va, vb = ev.views.get((a, observer, sa)), ev.views.get((b, observer, sb))
    if va is None or vb is None or not _is_compared(va) or not _is_compared(vb):
        reasons.append(f'{at}: a named step is not a compared, unrefused view')
        return reasons
    keys = (_view_key(ev, va, observer), _view_key(ev, vb, observer))
    if tuple(control['public_input_sha256']) != keys:
        reasons.append(f'{at}: the public input digests are not the recomputed comparison keys of the named steps')
    if keys[0] != keys[1]:
        reasons.append(f'{at}: the public inputs differ')
    if tuple(control['hidden_state_sha256']) != (va['hidden_state_sha256'], vb['hidden_state_sha256']):
        reasons.append(f'{at}: the hidden-state digests are not the captured ones of the named steps')
    if va['hidden_state_sha256'] == vb['hidden_state_sha256']:
        reasons.append(f'{at}: the hidden states are equal')
    fulls = (_case_full(ev.case_at.get((a, observer, sa))), _case_full(ev.case_at.get((b, observer, sb))))
    if None in fulls or tuple(control['view_sha256']) != fulls:
        reasons.append(f'{at}: the view digests are not the three readers\' agreed full views of the cases at the named '
                       'steps')
    if control['view_sha256'][0] != control['view_sha256'][1]:
        reasons.append(f'{at}: the observer views differ (hidden state leaks)')
    return reasons


def _mixed_movers(ev: Evidence, group: dict) -> tuple:
    """``(reasons, {lane: first mover})`` of a mixed-order group: the actual first movers captured at its step."""
    scenario = ev.scenarios[group['scenario']]
    at = f'mixed-order group {group["scenario"]} step {group["step"]}'
    reasons, movers = [], {}
    if group['step'] > scenario['steps']:
        reasons.append(f'{at}: after the scenario steps')
    for j in group['lanes']:
        pointer = (group['scenario'], j)
        if scenario['lanes'][j]['lane_kind'] != RANDOM_ORDER:
            reasons.append(f'{at}: lane {j} is not a random-order lane')
        found = set()
        for observer in OBSERVERS:
            v = ev.views.get((pointer, observer, group['step']))
            if v is None or not _is_compared(v):
                reasons.append(f'{at}: lane {j} has no compared view for {observer} at the step')
                continue
            found.add(v['first_mover'])
        if None in found or len(found) != 1:
            reasons.append(f'{at}: lane {j} has no single captured first mover at the step')
        else:
            movers[j] = found.pop()
    if set(movers.values()) != {0, 1}:
        reasons.append(f'{at}: the captured first movers are {sorted(set(movers.values()))}, not both 0 and 1')
    return reasons, movers


def _mixed_reasons(ev: Evidence, group: dict, good: set) -> list:
    reasons, _ = _mixed_movers(ev, group)
    if any((group['scenario'], j) not in good for j in group['lanes']):
        reasons.append(f'mixed-order group {group["scenario"]} step {group["step"]}: a lane has no good public evidence')
    return reasons


def _scripted_initial_cover(ev: Evidence, pointer: tuple, observer: str, view: dict, good: set) -> bool:
    """Author ruling 2: an excused random-order initial boundary is covered by a scripted lane with the same team
    whose initial view for that observer was compared under the same comparison key."""
    key = _view_key(ev, view, observer)
    teams = _decl(ev, pointer)['teams_sha256']
    for other in good:
        d = _decl(ev, other)
        if d['lane_kind'] != SCRIPTED or d['teams_sha256'] != teams:
            continue
        v = ev.views.get((other, observer, 0))
        if v is not None and _is_compared(v) and key is not None and _view_key(ev, v, observer) == key:
            return True
    return False


def derive_public_verdict(ev: Evidence) -> Derived:
    """The public verdict from the per-lane, per-observer, per-step public ledger.
    FAILED: a view with unequal state, device B2_REFUSED, MISMATCH or STATE_DIVERGED, or differences.
    THIN: a B2_LIMIT or NOT_COMPARED view, an uncompared or refused required view (but the excused random-order
    initial boundary, which needs a scripted control of the same initial decision), observers disagreeing on the first
    mover, a declared mechanic, holder or branch never observed (or a control subject observed), an invalid control or
    mixed-order group, or a missing expected cell, subject role, integration lane, control obligation, hidden-state
    control or mixed-order group.
    PROVEN otherwise."""
    if type(ev) is not Evidence:
        raise MalformedRecord('derive_public_verdict needs an Evidence')
    failed, thin = [], []
    for pointer in sorted(ev.public):
        f, t = _public_lane_reasons(ev, pointer)
        failed += f
        thin += t
    if failed:
        return Derived(FAILED, tuple(failed + thin))
    good = _public_good(ev)
    exp = ev.expected
    decls = {p: _decl(ev, p) for p in good}
    for pointer in sorted(ev.public):
        for observer in OBSERVERS:
            v = ev.public[pointer][observer][0]
            if _excused(v, _decl(ev, pointer)) and not _scripted_initial_cover(ev, pointer, observer, v, good):
                thin.append(f'public {pointer[0]}:{pointer[1]} {observer}: the excused random-order initial boundary '
                            'has no scripted control of the same initial decision')
    for member, branch, order in exp.ordered_cells:
        if not any(_fills(d, member, branch, order, exp) for d in decls.values()):
            thin.append(f'{_cell_name(member, branch, order)}: no good public lane')
    for subject in exp.subjects:
        for role in SUBJECT_ROLES:
            if not any(d['subject'] == (subject, role) for d in decls.values()):
                thin.append(f'subject {subject}: no good public {role} lane')
    for member, mev in sorted(ev.members.items()):
        if mev['integration'] not in good:
            thin.append(f'member {member}: its {LANE_OBLIGATION} integration lane {list(mev["integration"])} has no '
                        'good public evidence for both observers')
        if mev['obligations'] is not None:
            for pointer, role in zip(mev['obligations']['control'], SUBJECT_ROLES):
                if pointer not in good:
                    thin.append(f'member {member}: control obligation {role} lane {list(pointer)} has no good public '
                                'evidence')
    valid_controls = []
    for control in ev.controls:
        reasons = _control_reasons(ev, control, good)
        thin += reasons
        if not reasons:
            valid_controls.append(control)
    for observer in OBSERVERS:
        if not any(c['observer'] == observer for c in valid_controls):
            thin.append(f'no valid hidden-state control for {observer}')
        if exp.hidden_per_member:
            for member in exp.full_set:
                if not any(c['observer'] == observer and decls[c['lanes'][0]]['mechanic'] == member
                           for c in valid_controls):
                    thin.append(f'branch H: no valid hidden-state control for {member[1]} and {observer}')
    valid_groups = 0
    for group in ev.mixed_order:
        reasons = _mixed_reasons(ev, group, good)
        thin += reasons
        valid_groups += not reasons
    if exp.mixed_order_required and not valid_groups:
        thin.append('no valid mixed-order step group (both captured first movers in one random-order step)')
    return Derived(THIN, tuple(thin)) if thin else Derived(PROVEN, ())


def _case_reasons(ev: Evidence, case: dict, good: set) -> list:
    at = f'case {case["case_id"]}'
    reasons = []
    for field in ('inputs', 'full', 'masked'):
        for reader in READERS:
            if case[field][reader] is None:
                reasons.append(f'{at}: {reader} {field} view refused')
    # V4: each reader consumed exactly the step's own input (the reducer's READER_INPUT_KEY rule).
    view = ev.views[(case['pointer'], case['observer'], case['step'])]
    key = _view_key(ev, view, case['observer'])
    for reader in READERS:
        if case['inputs'][reader] is not None and case['inputs'][reader] != key:
            reasons.append(f'{at}: {reader} consumed an input other than the step\'s own request, observer, history, '
                           'contract version and table selection (READER_INPUT_KEY)')
    full = {d for d in case['full'].values() if d is not None}
    if len(full) > 1:
        reasons.append(f'{at}: the three readers\' full views differ')
    if case['asserted'] == 0:
        reasons.append(f'{at}: the oracle mask asserts no cell; reader agreement alone never passes')
    if case['oracle_refusal'] is not None:
        reasons.append(f'{at}: the oracle refused ({case["oracle_refusal"]})')
    else:
        for reader in READERS:
            if case['masked'][reader] is not None and case['masked'][reader] != case['oracle']:
                reasons.append(f'{at}: {reader} differs from the oracle under the mask')
    if case['differences']:
        reasons.append(f'{at}: differences {list(case["differences"])}')
    if case['pointer'] not in good:
        reasons.append(f'{at}: its lane has no good public evidence')
    return reasons


def _linked_execution(ev: Evidence, case: dict, member: tuple, *, strictly_after: bool = False) -> bool:
    """V6: the case links an observed execution of ``member`` (its ``execution_step`` view witnesses it) and sits at
    that step or at the first actionable request after it; ``strictly_after`` requires a later step (downstream)."""
    e = case['execution_step']
    if e is None:
        return False
    pointer, observer = case['pointer'], case['observer']
    witness = ev.views.get((pointer, observer, e))
    if witness is None or member not in witness['execution_witnesses']:
        return False
    if strictly_after and not e < case['step']:
        return False
    first = e if _is_compared(witness) else None
    if first is None:
        later = sorted(s for (p, o, s), v in ev.views.items() if p == pointer and o == observer and s > e
                       and _is_compared(v))
        first = later[0] if later else None
    return case['step'] == first if not strictly_after else case['step'] > e


def _terminal_only(ev: Evidence, pointer: tuple, observer: str, member: tuple) -> bool:
    views = ev.public.get(pointer, {}).get(observer, ())
    hits = [v for v in views if member in v['execution_witnesses']]
    return bool(hits) and all(v['boundary'] == 'terminal' for v in hits)


def _report_reasons(ev: Evidence) -> list:
    """The bound reducer report: its schema, cohort result and the three B07 case definitions by name."""
    report = ev.reader_meta['report']
    reasons = []
    if report['schema'] != REDUCER_SCHEMA:
        reasons.append(f'reducer schema {report["schema"]!r}, expected {REDUCER_SCHEMA!r}')
    if report['passed'] is not True or report['failures']:
        reasons.append(f'reducer cohort did not pass: {list(report["failures"])[:5]}')
    for case_id, kind in B07_CASES:
        entry = report['cases'].get(case_id)
        if entry is None:
            reasons.append(f'reviewed B07 case {case_id!r} is absent from the reducer report')
        elif not _is_b07_definition(case_id, entry):
            reasons.append(f'reviewed B07 case {case_id!r} does not carry its reviewed definition (B07, {kind}, the '
                           'five whole fields, no blocks)')
        elif entry['joint_match'] < 1:
            reasons.append(f'reviewed B07 case {case_id!r} has no fully matching compared step in the cohort')
    return reasons


def derive_three_reader_verdict(ev: Evidence) -> Derived:
    """The three-reader verdict. PASS only when the bound reducer report has the reducer schema, passed with no
    failure and carries the three reviewed B07 cases by name with a joint match each; every case has all three
    readers' views, input keys equal to the recomputed comparison key of its step, equal full views, a non-empty mask,
    an oracle answer equal to every masked view, no difference and a good lane; and the passing cases cover every key,
    every full-set member per observer, a real whole view per observer, every member's integration lane per observer
    at a linked execution (a terminal-only execution needs a separately linked case of the same branch), every holder
    member's reveal (linked) and downstream (strictly after the execution) steps per observer, both captured first
    movers within one valid mixed-order group (when required), and both steps of one valid hidden-state control.
    Otherwise FAIL."""
    if type(ev) is not Evidence:
        raise MalformedRecord('derive_three_reader_verdict needs an Evidence')
    reasons = _report_reasons(ev)
    good = _public_good(ev)
    passing = []
    for case in ev.cases:
        r = _case_reasons(ev, case, good)
        reasons += r
        if not r:
            passing.append(case)
    exp = ev.expected
    covered = set().union(*(c['keys'] for c in passing)) if passing else set()
    reasons += [f'key {ref} is in no passing case' for ref in sorted(exp.keys - covered)]
    for observer in OBSERVERS:
        for member in exp.full_set:
            if not any(c['observer'] == observer and _decl(ev, c['pointer'])['mechanic'] == member
                       and member in c['keys'] for c in passing):
                reasons.append(f'full-set member {member[1]}: no passing case for {observer}')
        if not any(c['observer'] == observer and c['whole_view'] for c in passing):
            reasons.append(f'no passing whole-view case for {observer}')

    def linked(member, pointer, observer, step=None, strictly_after=False):
        return any(c['pointer'] == pointer and c['observer'] == observer and member in c['keys']
                   and (step is None or c['step'] == step)
                   and _linked_execution(ev, c, member, strictly_after=strictly_after) for c in passing)

    for member, mev in sorted(ev.members.items()):
        integration = mev['integration']
        branch = _decl(ev, integration)['branch']
        for observer in OBSERVERS:
            if not linked(member, integration, observer):
                elsewhere = _terminal_only(ev, integration, observer, member) and any(
                    c['observer'] == observer and member in c['keys'] and c['pointer'] in good
                    and _decl(ev, c['pointer'])['branch'] == branch and _linked_execution(ev, c, member)
                    for c in passing)
                if not elsewhere:
                    reasons.append(f'member {member}: no passing {observer} case on its {LANE_OBLIGATION} integration '
                                   f'lane {list(integration)} linked to an observed execution (execution step or the '
                                   'first actionable request after it)')
            ob = mev['obligations']
            if ob is None:
                continue
            for name in ('reveal', 'downstream'):
                pointer, step = ob[name]
                if not linked(member, pointer, observer, step, strictly_after=(name == 'downstream')):
                    reasons.append(f'member {member}: {name} obligation has no passing {observer} case at lane '
                                   f'{list(pointer)} step {step} linked to an observed execution')
    at = {(c['pointer'], c['observer'], c['step']) for c in passing}
    if exp.mixed_order_required:
        mixed_ok = False
        for group in ev.mixed_order:
            if _mixed_reasons(ev, group, good):
                continue
            _, movers = _mixed_movers(ev, group)
            for observer in OBSERVERS:
                seen = {movers[j] for j in group['lanes']
                        if ((group['scenario'], j), observer, group['step']) in at}
                mixed_ok = mixed_ok or seen == {0, 1}
        if not mixed_ok:
            reasons.append('no passing cases for both captured first movers within one valid mixed-order group')
    hidden_ok = False
    for control in ev.controls:
        if _control_reasons(ev, control, good):
            continue
        (a, b), (sa, sb), observer = control['lanes'], control['steps'], control['observer']
        hidden_ok = hidden_ok or ((a, observer, sa) in at and (b, observer, sb) in at)
    if not hidden_ok:
        reasons.append('no passing cases at both named steps of one valid hidden-state control')
    return Derived(FAIL, tuple(reasons)) if reasons else Derived(PASS, ())


# ---- The record ---------------------------------------------------------------------------------------------------


class VerifiedRecord(NamedTuple):
    """What :func:`check_record` returns for a record that passed every check. Not an admission."""
    family: str
    keys: frozenset
    sha256: str
    verdict: Mapping
    mode: str


def _check_simulator(value: Any) -> None:
    sim = _dict(value, ('showdown_commit', 'compiled_tree', 'checks', 'certified'), 'simulator')
    if sim['showdown_commit'] != ENGINE_MECHANICS_REVISION:
        raise SimulatorPinMismatch(f'simulator.showdown_commit {sim["showdown_commit"]!r} is not the engine pin '
                                   f'{ENGINE_MECHANICS_REVISION}')
    _hex64(sim['compiled_tree'], 'simulator.compiled_tree')
    checks = _dict(sim['checks'], ('head_is_pinned', 'compiled_tree_matches_pool', 'pool_label_is_pinned'),
                   'simulator.checks')
    for name, ok in sorted(checks.items()):
        if ok is not True:
            raise SimulatorPinMismatch(f'simulator identity check {name} is {ok!r}, not true')
    if sim['certified'] is not True:
        raise SimulatorPinMismatch(f'simulator.certified is {sim["certified"]!r}, not true')


_TABLE_COMPARISON_KEYS = ('projection', 'simulator', 'engine', 'handlers')


def _check_table_comparison(value: Any, ref: tuple, at: str) -> None:
    """V10: re-derive equality of the resolved simulator and compiled-engine row projections and check the handler
    coverage. A record-supplied ``rows_equal`` is malformed."""
    tc = _dict(value, _TABLE_COMPARISON_KEYS, f'{at}.table_comparison')
    if tc['projection'] != MOVE_ROW_PROJECTION:
        _fail(MalformedRecord, f'{at}.table_comparison.projection', f'must be {MOVE_ROW_PROJECTION!r}, got '
                                                                    f'{tc["projection"]!r}')
    sim = _dict(tc['simulator'], MOVE_ROW_FIELDS, f'{at}.table_comparison.simulator')
    eng = _dict(tc['engine'], MOVE_ROW_FIELDS, f'{at}.table_comparison.engine')
    if sim['id'] != bridge_key(*ref).simulator_ids[0]:
        raise RidingArgumentRefused(f'{at}: the simulator row projection is the row of {sim["id"]!r}, not of '
                                    f'{bridge_key(*ref).simulator_ids[0]!r}')
    differing = [f for f in MOVE_ROW_FIELDS if _canonical(sim[f]) != _canonical(eng[f])]
    if differing:
        raise RidingArgumentRefused(f'{at}: its compiled engine row differs from the resolved simulator row in '
                                    f'{differing}')
    seen = set()
    for i, h in enumerate(_list(tc['handlers'], f'{at}.table_comparison.handlers', nonempty=False)):
        hat = f'{at}.table_comparison.handlers[{i}]'
        h = _dict(h, ('scope', 'name', 'coverage'), hat)
        scope = _choice(h['scope'], HANDLER_SCOPES, f'{hat}.scope')
        name = _str(h['name'], f'{hat}.name')
        if (scope, name) in seen:
            _fail(MalformedRecord, hat, f'handler {scope}.{name} is listed twice')
        seen.add((scope, name))
        if h['coverage'] not in HANDLER_COVERAGE:
            raise RidingArgumentRefused(f'{hat}: handler {scope}.{name} has coverage {h["coverage"]!r}, not one of '
                                        f'{HANDLER_COVERAGE}')


def _check_keys(record: dict, expected: Expected) -> frozenset:
    entries = {}
    for i, raw in enumerate(_list(record['keys'], 'keys')):
        at = f'keys[{i}]'
        entry = _dict(raw, _KEY_ENTRY_KEYS, at)
        if entry['kind'] not in KINDS:
            _fail(MalformedRecord, at, f'kind must be one of {KINDS}, got {entry["kind"]!r}')
        ref = (entry['kind'], check_key(entry['kind'], entry['key']))
        if ref in entries:
            _fail(MalformedRecord, at, f'{ref[0]} {ref[1]!r} appears twice')
        bridge = _dict(entry['bridge'], ('simulator_ids', 'hidden_power_type'), f'{at}.bridge', BridgeRefused)
        if bridge != bridge_key(*ref).as_json():
            raise BridgeRefused(f'{at}: {ref[0]} {ref[1]!r} is bridged to {bridge}, expected '
                                f'{bridge_key(*ref).as_json()}')
        if ref == ('item', SHARED_ITEM_KEY):
            _check_noeffect_against_ported()
        entries[ref] = entry
    got = set(entries)
    if got != set(expected.keys):
        raise FamilyMismatch(f'family {expected.family!r}: record keys differ from the specification (missing '
                             f'{sorted(expected.keys - got)}, unexpected {sorted(got - expected.keys)})')
    reps = _refs(record['representatives'], 'representatives')
    if set(reps) != set(expected.representatives):
        raise FamilyMismatch(f'family {expected.family!r}: representatives {sorted(reps)} differ from the '
                             f'specification {sorted(expected.representatives)}')
    for ref, e in sorted(entries.items()):
        at = f'keys {ref[0]} {ref[1]!r}'
        if ref[0] in HOLDER_KINDS:
            if e['table_comparison'] is not None:
                raise ObligationEvidenceRefused(f'{at}: an ability or item member carries its four obligations, not a '
                                                'table comparison')
            if e['obligations'] is None:
                raise ObligationEvidenceRefused(f'{at}: an ability or item member needs its four obligations '
                                                f'{list(OBLIGATIONS)}')
            continue
        if e['obligations'] is not None:
            raise ObligationEvidenceRefused(f'{at}: a move member carries no ability or item obligations')
        _check_table_comparison(e['table_comparison'], ref, at)
    return frozenset(entries)


def _check_engine(value: Any) -> None:
    eng = _dict(value, ('source_commit', 'source_clean', 'ported_digest', 'pool_sha256', 'move_table_sha256'),
                'engine')
    if type(eng['source_commit']) is not str or _HEX40.fullmatch(eng['source_commit']) is None:
        _fail(MalformedRecord, 'engine.source_commit', 'must be 40 lowercase hex digits')
    if eng['source_clean'] is not True:
        raise DirtyTreeRefused('engine.source_clean is not true: the record was produced from a dirty tree')
    for k in ('ported_digest', 'pool_sha256', 'move_table_sha256'):
        _hex64(eng[k], f'engine.{k}')


def _check_harness(value: Any) -> dict:
    h = _dict(value, ('name', 'version', 'policy_sha256', 'contract_sha256'), 'harness')
    if h['name'] != HARNESS_NAME:
        _fail(MalformedRecord, 'harness.name', f'must be {HARNESS_NAME!r}, got {h["name"]!r}')
    if type(h['version']) is not int or h['version'] != HARNESS_VERSION:
        _fail(MalformedRecord, 'harness.version', f'must be {HARNESS_VERSION}, got {h["version"]!r}')
    _hex64(h['policy_sha256'], 'harness.policy_sha256')
    _hex64(h['contract_sha256'], 'harness.contract_sha256')
    return h


def _check_joins(record: dict, ev: Evidence, sources: Mapping) -> None:
    """V9: the harness policy and contract, the execution's scenarios, admissions and table rows, the reducer's source
    bindings and every capture/report digest, joined against the closure and the bound artifacts. ``sources`` has
    already been verified against the tree."""
    artifacts = ev.artifacts
    harness = record['harness']
    for field, path in (('policy_sha256', HARNESS_POLICY_PATH), ('contract_sha256', HARNESS_CONTRACT_PATH)):
        if harness[field] != sources.get(path):
            raise EvidenceBindingRefused(f'harness.{field} is not the closure entry of {path}')
    execution = record['execution']
    if execution['scenario_set_sha256'] != scenario_set_sha256(record['scenarios']):
        raise EvidenceBindingRefused('execution.scenario_set_sha256 is not the digest of the record\'s scenarios')
    admissions = {}
    for i, a in enumerate(_list(execution['admissions'], 'execution.admissions')):
        at = f'execution.admissions[{i}]'
        a = _dict(a, ('fragment', 'sha256'), at)
        if type(a['fragment']) is not str or _ADMISSION_FRAGMENT.fullmatch(a['fragment']) is None:
            _fail(MalformedRecord, f'{at}.fragment', 'must be gpu_engine/ported/<name>.json')
        if a['fragment'] in admissions:
            _fail(MalformedRecord, at, f'fragment {a["fragment"]} is listed twice')
        if _hex64(a['sha256'], f'{at}.sha256') != sources.get(a['fragment']):
            raise EvidenceBindingRefused(f'{at}: {a["fragment"]} is not that closure entry')
        admissions[a['fragment']] = a['sha256']
    exp = ev.expected
    for r in ev.requirements:
        if r['name'] in exp.reproofs:
            if r['admission'] is None:
                raise EvidenceBindingRefused(f'requirement {r["name"]}: a retired conditional re-proof links its '
                                             'admission fragment')
            fragment, digest = r['admission']
            if admissions.get(fragment) != digest:
                raise EvidenceBindingRefused(f'requirement {r["name"]}: admission {fragment} is not an admission of '
                                             'this execution')
        elif r['admission'] is not None:
            raise EvidenceBindingRefused(f'requirement {r["name"]}: only a retired conditional re-proof links an '
                                         'admission fragment')
    if artifacts['table_rows'] != table_rows_sha256(record['keys']):
        raise CaptureDigestMismatch('artifacts.table_rows is not the digest of the record\'s row projections')
    meta = ev.reader_meta
    if meta['report_sha256'] != meta['report_derived_sha256']:
        raise CaptureDigestMismatch('three_reader.report_sha256 is not the digest of the bound report')
    if meta['report_sha256'] != artifacts['reducer_report']:
        raise CaptureDigestMismatch(f'three_reader.report_sha256 {meta["report_sha256"]} differs from '
                                    f'artifacts.reducer_report {artifacts["reducer_report"]}')
    if meta['report']['capture_sha256'] != artifacts['reader_capture']:
        raise CaptureDigestMismatch('the reducer report reduced another capture than artifacts.reader_capture')
    paths = {}
    for name, (path, digest) in meta['report']['source_bindings'].items():
        if sources.get(path) != digest:
            raise EvidenceBindingRefused(f'reducer source binding {name}: {path}@{digest} is not a closure entry')
        if path in paths:
            raise EvidenceBindingRefused(f'reducer source bindings {paths[path]} and {name} name one source {path}: the '
                                         'producers are not independent')
        paths[path] = name
    for name, path in (('live_python', LIVE_ADAPTER_PATH), (ORACLE_BINDING, PROVEN_ORACLE_PATH)):
        if meta['report']['source_bindings'][name][0] != path:
            raise EvidenceBindingRefused(f'reducer source binding {name} must be the reviewed {path}')
    if meta['bindings']['table_selection_sha256'] != ev.public_meta['table_selection_sha256']:
        raise EvidenceBindingRefused('three_reader.bindings.table_selection_sha256 differs from '
                                     'public.table_selection_sha256')
    if ev.public_meta['execution']['execution_sha256'] != artifacts['public_execution']:
        raise CaptureDigestMismatch('public.execution.execution_sha256 is not artifacts.public_execution')


def _check_declaration(record: dict, ev: Evidence, pin: Any) -> None:
    """Ruling 10: the declaration digest re-derived from the bound payload over the pinned current v5 base."""
    base, blocks, keys = _parse_declaration(record['declaration'])
    if pin is None:
        raise DeclarationBindingRefused('no reviewed current v5 base is pinned (V5_BASE_CONTRACT_DESCRIPTOR_SHA256 is '
                                        'None): no declaration digest verifies')
    _hex64(pin, 'v5_base_pin', DeclarationBindingRefused)
    if base['contract_descriptor_sha256'] != pin:
        raise DeclarationBindingRefused(f'declaration.base is over v5 contract descriptor '
                                        f'{base["contract_descriptor_sha256"]}, not the current base {pin}')
    digest = declaration_sha256(base, blocks)
    if ev.public_meta['declaration_sha256'] != digest:
        raise DeclarationBindingRefused('public.declaration_sha256 is not the re-derived declaration digest')
    if ev.reader_meta['bindings']['declaration_sha256'] != digest:
        raise DeclarationBindingRefused('three_reader.bindings.declaration_sha256 is not the re-derived declaration '
                                        'digest')
    report = ev.reader_meta['report']
    wanted = None if not blocks else digest
    if report['declaration_sha256'] != wanted:
        raise DeclarationBindingRefused(f'the reducer report carries declaration {report["declaration_sha256"]!r}; for '
                                        f'{"no" if not blocks else "these"} declared blocks it carries {wanted!r}')
    if tuple(report['declared_blocks']) != keys:
        raise DeclarationBindingRefused(f'the reducer report declares blocks {list(report["declared_blocks"])}, the '
                                        f'declaration {list(keys)}')


def _check_eligibility(mode: str, ev: Evidence) -> None:
    """V1 and V2."""
    meta = ev.public_meta
    ex = meta['execution']
    if ex['platform'] != meta['backend']:
        raise EligibilityRefused(f'public.backend {meta["backend"]!r} is not the execution platform {ex["platform"]!r}')
    if ex['compiled'] != (meta['mode'] == COMPILED):
        raise EligibilityRefused(f'public.mode {meta["mode"]!r} disagrees with the execution certificate (compiled '
                                 f'{ex["compiled"]})')
    if meta['mode'] == COMPILED and (ex['compiled_functions'] < 1 or ex['eager_step_calls'] != 0):
        raise EligibilityRefused('an eager run labelled compiled: a compiled sweep has at least one compiled step '
                                 f'function and no eager step call, got {ex["compiled_functions"]} and '
                                 f'{ex["eager_step_calls"]}')
    if mode == FINAL and (meta['mode'] != COMPILED or meta['backend'] != GPU):
        raise EligibilityRefused(f'a final record needs the compiled GPU sweep\'s public evidence, got public.mode '
                                 f'{meta["mode"]!r} on backend {meta["backend"]!r}')
    exp = ev.expected
    if set(ev.deferred) != set(exp.deferred):
        raise DeferredObligationRefused(f'numerical.deferred must name exactly the unresolved deferred obligations '
                                        f'{sorted(exp.deferred)}, got {sorted(ev.deferred)}')
    recorded = {r['name'] for r in ev.requirements} & set(ev.deferred)
    if recorded:
        raise DeferredObligationRefused(f'deferred obligations {sorted(recorded)} are recorded as requirements')
    if mode == FINAL and exp.deferred:
        raise DeferredObligationRefused(f'a final record may not have unresolved deferred obligations: '
                                        f'{sorted(exp.deferred)}')


_UNSET = object()


def check_record(record_bytes: bytes, *, root: str | Path | None = None, family_table_pin: Any = _UNSET,
                 v5_base_pin: Any = _UNSET) -> VerifiedRecord:
    """Every check of a record except the receipt, the manifest and the provisional-refusal gate. ``family_table_pin``
    and ``v5_base_pin`` default to the literal pins. Returns a :class:`VerifiedRecord` or raises a named
    :class:`MechanicProofRefused`."""
    root = REPO_ROOT if root is None else Path(root)
    pin = FAMILY_TABLE_SHA256 if family_table_pin is _UNSET else family_table_pin
    base_pin = V5_BASE_CONTRACT_DESCRIPTOR_SHA256 if v5_base_pin is _UNSET else v5_base_pin
    record = _loads(record_bytes, 'record', MalformedRecord)
    if type(record) is not dict:
        raise MalformedRecord('record: must be a JSON object')
    flagged = [k for k in _FORBIDDEN_RECORD_KEYS if k in record]
    if flagged:
        raise DiagnosticRecordRefused(f'record carries {flagged}: a diagnostic or candidate record is never a '
                                      'registered mechanic proof')
    schema = record.get('schema')
    if schema == HISTORICAL_RECORD_SCHEMA:
        raise HistoricalRecordRefused(f'record schema {schema!r} is a historical move-proof record, not '
                                      f'{RECORD_SCHEMA!r}')
    if schema in DIAGNOSTIC_RECORD_SCHEMAS:
        raise DiagnosticRecordRefused(f'record schema {schema!r} is a diagnostic record')
    if schema != RECORD_SCHEMA:
        raise MalformedRecord(f'record schema {schema!r}, expected {RECORD_SCHEMA!r}')
    _dict(record, _RECORD_KEYS, 'record')
    if record_bytes != dump_record(record):
        raise MalformedRecord('record bytes are not canonical (dump_record)')
    _refuse_absolute(record, 'record')
    mode = record['mode']
    if type(mode) is not str or mode not in RECORD_MODES:
        raise EligibilityRefused(f'record mode {mode!r} is not one of {RECORD_MODES}')
    if pin is None:
        raise FamilyTableNotPinned('no reviewed family specification is pinned (FAMILY_TABLE_SHA256 is None): '
                                   'no record verifies')
    _hex64(pin, 'family_table_pin', FamilyTablePinMismatch)
    table = load_family_table(root / FAMILY_TABLE_PATH)
    if table.digest != pin:
        raise FamilyTablePinMismatch(f'{FAMILY_TABLE_PATH} has sha256 {table.digest}, the literal pin is {pin}')
    if record['family_table_sha256'] != table.digest:
        raise FamilyTablePinMismatch(f'record family_table_sha256 {record["family_table_sha256"]!r} is not the '
                                     f'pinned specification {table.digest}')
    _check_simulator(record['simulator'])
    family = _str(record['family'], 'family')
    if _FAMILY_ID.fullmatch(family) is None:
        _fail(MalformedRecord, 'family', f'malformed family id {family!r}')
    expected = expected_coverage(table, family)
    keys = _check_keys(record, expected)
    _check_engine(record['engine'])
    _check_harness(record['harness'])
    ev = evidence_of(record, expected)
    _check_sources(record['sources'], root)
    _check_joins(record, ev, record['sources'])
    _check_declaration(record, ev, base_pin)
    _check_eligibility(mode, ev)
    derived = {'state': derive_state_verdict(ev), 'public': derive_public_verdict(ev),
               'three_reader': derive_three_reader_verdict(ev)}
    verdict = {k: d.verdict for k, d in derived.items()}
    if verdict != dict(REQUIRED_VERDICT):
        raise NotProven(verdict, [f'{k}: {r}' for k, d in derived.items() for r in d.reasons])
    stored = _dict(record['verdict'], VERDICT_KEYS, 'verdict', VerdictMismatch)
    if stored != verdict:
        raise VerdictMismatch(f'stored verdict {stored} differs from the verdict derived from the evidence {verdict}')
    return VerifiedRecord(family, keys, _sha256(record_bytes), MappingProxyType(verdict), mode)


# ---- The registered receipt verifier ------------------------------------------------------------------------------


def _receipt_fields(receipt: Any) -> dict:
    fields = {}
    for name in RECEIPT_FIELDS:
        value = getattr(receipt, name, None)
        if type(value) is not str or not value:
            raise ReceiptRefused(f'receipt.{name} must be a non-empty str, got {value!r}')
        fields[name] = value
    return fields


def _verify_receipt_at(kind: str, key: str, receipt: Any, *, root: Path, manifest_path: Path,
                       manifest_sha256: str, family_table_pin: Any = _UNSET, v5_base_pin: Any = _UNSET) -> bool:
    key = check_key(kind, key)
    r = _receipt_fields(receipt)
    if r['harness'] != HARNESS_NAME:
        raise ReceiptRefused(f'receipt harness {r["harness"]!r} is not {HARNESS_NAME!r}')
    if r['verdict'] != RECEIPT_VERDICT:
        raise ReceiptRefused(f'receipt verdict {r["verdict"]!r} is not {RECEIPT_VERDICT!r}')
    if r['showdown_commit'] != ENGINE_MECHANICS_REVISION:
        raise SimulatorPinMismatch(f'receipt showdown_commit {r["showdown_commit"]!r} is not the engine pin '
                                   f'{ENGINE_MECHANICS_REVISION}')
    _hex64(r['record_sha256'], 'receipt.record_sha256', ReceiptRefused)
    match = _RECORD_RECEIPT_PATH.fullmatch(r['record'])
    if match is None:
        raise ReceiptRefused(f'receipt record {r["record"]!r} is not {RECORDS_DIR}/<family>.json')
    family = match.group(1)
    manifest = _load_manifest_at(manifest_path, manifest_sha256)
    if family not in manifest:
        raise ReceiptRefused(f'family {family!r} has no record pinned in the mechanic-proof manifest')
    if manifest[family] != r['record_sha256']:
        raise RecordHashMismatch(f'receipt record_sha256 {r["record_sha256"]} is not the manifest pin '
                                 f'{manifest[family]} for {family!r}')
    path = _tree_file(Path(root), r['record'], 'receipt.record')
    if not path.is_file():
        raise ReceiptRefused(f'record {r["record"]} is missing from the tree')
    raw = path.read_bytes()
    actual = _sha256(raw)
    if actual != r['record_sha256']:
        raise RecordHashMismatch(f'record {r["record"]} has sha256 {actual}, the receipt says {r["record_sha256"]}')
    verified = check_record(raw, root=root, family_table_pin=family_table_pin, v5_base_pin=v5_base_pin)
    if verified.family != family:
        raise MalformedRecord(f'record family {verified.family!r} does not match its file name {family!r}')
    if verified.mode != FINAL:
        raise ProvisionalRecordRefused(f'record {r["record"]} is {verified.mode}: a provisional record is never '
                                       'registered, whatever its evidence')
    if (kind, key) not in verified.keys:
        raise KeyNotCovered(f'{kind} {key!r} is not one of the keys of family {family!r}')
    return True


def verify_receipt(kind: str, key: str, receipt: Any) -> bool:
    """THE REGISTERED VERIFIER of harness :data:`HARNESS_NAME`. Returns exactly ``True`` for a receipt whose final
    record is pinned in the committed manifest, hashes to ``record_sha256``, passes :func:`check_record` against this
    tree, the pinned family specification and the pinned current v5 base, and covers ``(kind, key)``. Otherwise it
    raises a named :class:`MechanicProofRefused`."""
    return _verify_receipt_at(kind, key, receipt, root=REPO_ROOT, manifest_path=MANIFEST_PATH,
                              manifest_sha256=MANIFEST_SHA256)
