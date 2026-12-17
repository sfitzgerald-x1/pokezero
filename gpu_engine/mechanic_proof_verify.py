"""Verifier core of the Gen 3 proof lane: the registered receipt verifier for harness ``mechanic_proof.v1``.

A *mechanic proof record* (schema :data:`RECORD_SCHEMA`) is written once per proof family to
``gpu_engine/mechanic_proofs/<family>.json`` by the builder and pinned by family in
``gpu_engine/mechanic_proof_manifest.json``. That manifest is pinned in turn by the literal manifest pin of this module.

What this module trusts, and what it does not
=============================================
It trusts four things only:

1. this module's reviewed logic;
2. the reviewed family specification ``gpu_engine/proof_families.json`` (PV2), whose exact bytes must hash to the
   literal :data:`FAMILY_TABLE_SHA256` and to the record's ``family_table_sha256``;
3. the reviewed source-closure list (:data:`SOURCE_CLOSURE_FILES` and :data:`SOURCE_CLOSURE_PATTERNS`), expanded
   against the current tree;
4. the literal manifest pin.

It trusts nothing a record says about itself:

* **Expected coverage comes from the specification, not from the record** (:func:`expected_coverage`).
  The specification fixes:
  - the required keys (the family's members; there are no riders);
  - the representatives, and every member whose riding basis is ``UNRESOLVED`` (each needs the full branch set);
  - the required (branch, order) cells: ``branches`` plus ``spec.branches_ext``, both orders, minus
    ``spec.order_unreachable``;
  - for ability and item families, a holder lane and a control lane per member and the four obligations;
  - one NUM+P1+P2 integration lane per member;
  - the hidden-state controls, the observers (both, always) and the mixed-order requirement;
  - the named requirements derived from ``spec.witnesses`` and ``spec.cross_family``.
  Omitted, duplicate and unexpected members, lanes, branches, subjects and evidence entries are refused, and so is
  empty evidence.
* **A digest of a PASS is not a re-derived PASS.** The record carries a normalized evidence certificate:
  - a per-lane numerical ledger;
  - a per-lane, per-observer, per-step public ledger;
  - identifiable hidden-state controls and mixed-order step groups;
  - per-case three-reader digests bound to the exact case declarations and oracle masks;
  - per-member evidence: the integration lane and, for abilities and items, the four obligations.
  Every verdict is recomputed here from that certificate (:func:`derive_state_verdict`,
  :func:`derive_public_verdict`, :func:`derive_three_reader_verdict`). The stored ``verdict`` is compared with the
  derived verdict, never used. Raw captures and reducer inputs stay outside the repository, bound by digest in
  ``artifacts``.
* **Source closure is the reviewed fixed list, not a record-supplied subset.** The record's ``sources`` must name
  exactly the closure's expansion in the current tree, and every file is re-hashed. A file added to, removed from or
  changed in the closure stales every record. That is deliberate (design verdict, decision 2): there is no
  dependency-equivalence system.
* **Provisional and final are explicit modes.** A ``provisional`` record can pass :func:`check_record` (the builder's
  pre-write check) but **never** :func:`verify_receipt`. A ``final`` record must carry the compiled sweep's public
  evidence (``public.mode == "compiled"``).
* **B2_LIMIT never earns PROVEN**, and a refused or missing required view of a device lane, observer or reader never
  passes. There is no allowlist and no pinned-discrepancy route. An oracle refusal fails its case by name.

What it cannot check. The riding basis ``DEFINITION_IDENTITY`` or ``REVIEWED_EQUIVALENCE`` lets a member skip the
full branch set. This module checks only that the ``equivalence``, ``engine`` and ``sim`` citations are present,
non-empty and shaped like ``path:line`` citations. It cannot check that the cited lines say what the citation claims,
or that the equivalence is true: that is the table reviewer's job, before the table is pinned. Likewise a requirement's
``met`` flag and an obligation's ``witness`` text are the record's claims; the verifier checks that each derived
requirement and obligation is present, named and tied to good lanes, not that its prose is right.

There is no digest cycle. Records bind this module's *logic digest* (:func:`verifier_logic_sha256`): the sha256 of
this file with the one manifest-pin assignment line normalized to 64 zeros. Re-pinning the manifest therefore changes
no record, and any other byte of the verification logic does. Neither the manifest nor the records directory is in
the closure. The engine commit a record names is the tested source commit, not the later commit that adds the
generated records.

The module never relabels a diagnostic record. A record carrying ``diagnostic``, ``promotable`` or
``registry_eligible`` is refused by name, and so are a diagnostic schema and a historical
``pokezero.move_proof.record.v2`` record.

Dependency-light, like the registry that imports it: stdlib only, plus the stdlib-only ``gpu_engine.mechanics_pin``.
``gpu_engine.ported`` (also stdlib-only) is imported lazily, and only to cross-check the ``#noeffect`` bridge.

PUBLIC INTERFACE
================
Registry (PV6): ``RECEIPT_VERIFIERS = {HARNESS_NAME: mechanic_proof_verify.verify_receipt}``.

``verify_receipt(kind, key, receipt) -> True``
    The function returns exactly ``True`` or raises a named :class:`MechanicProofRefused`. It checks, in order:
    1. the key and its bridge;
    2. the receipt: harness, verdict ``PROVEN``, the simulator pin, and a ``gpu_engine/mechanic_proofs/<family>.json``
       path;
    3. that the manifest (checked against its literal pin) pins that family at ``record_sha256``;
    4. the record bytes;
    5. :func:`check_record` against the pinned family table;
    6. that the record's mode is ``final``;
    7. that ``(kind, key)`` is one of the record's keys.

Builder (PV5):
    * ``check_record(record_bytes, *, root=None, family_table_pin=<literal>) -> VerifiedRecord`` runs every check
      except the receipt, the manifest and the final-mode gate. It is not an admission path.
    * ``dump_record(record) -> bytes`` gives the canonical bytes.
    * ``evidence_of(record, expected)`` and the three ``derive_*`` functions each return
      ``Derived(verdict, reasons)``.
    * Spec and closure: ``expected_coverage(table, family)``, ``required_pairs(table, family)``,
      ``branch_requirements(table, family)``, ``source_closure(root)``, ``source_digest(root, path)`` and
      ``verifier_logic_sha256(data)``.
    * Keys: ``case_declaration_sha256(declaration)``, ``bridge_key``, ``key_of_simulator``, ``check_key`` and
      ``hidden_power_type_of_ivs``.
    * Manifest: ``dump_manifest(entries)``.

Family table (PV2 writes it; this module only reads it):
    * ``load_family_table(path=None)``, ``parse_family_table_bytes(raw)`` and ``parse_family_table_text(text)`` each
      return a ``FamilyTable`` whose ``digest`` is the sha256 of the exact bytes (the value ``shasum -a 256``
      prints).
    * ``parse_family_table(document)`` returns a table with ``digest=None``, which can verify no record.

THE FAMILY SPECIFICATION FORMAT (``pokezero.mechanic_proof.families.v1``; the committed PV2 table)
===================================================================================================
Strict ASCII JSON with no duplicate key in any object. Every object below holds exactly the keys shown (``?`` marks an
optional key); any other key is refused. ``ref`` is ``{kind: move|ability|item, key}``.

::

    {schema: "pokezero.mechanic_proof.families.v1", note: str,
     spec: {simulator_commit: hex prefix (>= 7) of the engine's pinned simulator commit,
            universe: {moves, hiddenpower_typed: 16, move_keys: moves + 16, abilities, items: 61, item_keys: 62,
                       shared_noeffect_key: "#noeffect"},
            status_values:    {TODAY, WAIT, WAIT_OWNER_DECISION -> str},
            branch_codes:     {S, F, M, P, U, I, O, H, R -> str},      # R is described as unused; no family lists it
            branch_codes_ext: {D, Y, T, E, W, X, Z, K, L -> str},
            basis_values:     {REPRESENTATIVE, DEFINITION_IDENTITY, REVIEWED_EQUIVALENCE, UNRESOLVED -> str},
            lane_values:      {"NUM+P1+P2" -> str},
            obligation_codes: {control, numerical, reveal, downstream -> str},
            order_rule: str, authoring: str,
            wire_batches: {"W04".."W99" -> full name starting with that id},
            noeffect: {key: "#noeffect", names_source: str, names_count: 54, rule: str},
            exceptions: [{id, kind: "move", status: EXCEPTION_DOUBLES_ONLY, proven: false,
                          members: {key: {singles_behaviour: str}}, basis: str}]},
     families: {family id: {
            status: TODAY | WAIT | WAIT_OWNER_DECISION,
            wire_batch: null (TODAY, WAIT_OWNER_DECISION) | a key of spec.wire_batches (WAIT),
            members: [ref, ...],            # non-empty, distinct, one kind
            representatives: [ref, ...],    # non-empty, distinct, a subset of members
            branches: [code, ...],          # distinct codes of S F M P U I O H, including S and O; never R
            riders: [],                     # always empty: every ability and item is a member of its own family
            notes?: str,
            spec: {census: str,
                   members: {key: {basis, lane: "NUM+P1+P2",
                                   obligations?: {control, numerical, reveal, downstream: str},  # ability/item only
                                   equivalence?, engine?, sim?: str,   # exactly with a cited basis
                                   witness?: str, row_read?: str,
                                   type?: Hidden Power type, iv?: {hp, atk, def, spa, spd, spe: 0..31}}},
                   branches_ext?: [code of D Y T E W X Z K L, ...],
                   order_unreachable?: [{branch, order: first|second, reason: str}],
                   witnesses?: [str], cross_family?: [{family, obligation}],
                   conditional_reproofs?: [{wire_batch, obligation}],
                   candidate_equivalence?: str, varying?: [str],
                   decision: str, candidate_wire_batch: null | wire batch}}}}   # the last two exactly for
                                                                                # WAIT_OWNER_DECISION

The rules the loader enforces besides the shapes:

- every key is assigned once, across family members and exception members;
- ``spec.members`` names exactly the family's members; a member's basis is ``REPRESENTATIVE`` exactly when it is a
  representative; ``DEFINITION_IDENTITY`` and ``REVIEWED_EQUIVALENCE`` need the three citations (``engine`` and
  ``sim`` shaped ``path:line``), and no other basis may carry them;
- every member's lane obligation is ``NUM+P1+P2``;
- ability and item members carry the four obligations; move members carry none;
- a family with non-representatives states ``candidate_equivalence`` and ``varying``;
- every Hidden Power key states ``type`` and ``iv``; the Gen 3 type of the IVs must be the stated type, and a typed
  key's own type;
- an ``order_unreachable`` entry names a required lane branch (not O or H), an order, and a reason; no branch is
  unreachable in both orders;
- ``cross_family`` names another family of the table; ``conditional_reproofs`` names a wire batch;
- ``#noeffect`` is the only member of its family; the 54 raw no-effect names are never keys;
- the exceptions hold exactly the owner's doubles-only moves (:data:`DOUBLES_ONLY_MOVES`), unproven.

How the expected coverage is derived (:func:`expected_coverage`). Only a ``TODAY`` family is provable; ``WAIT`` and
``WAIT_OWNER_DECISION`` families and the exception never are.

- Required keys: the family's members.
- Full-set members: the representatives and every ``UNRESOLVED`` member.
- Lane branches: ``branches`` without O and H, then ``spec.branches_ext``.
- Required (branch, order) pairs: each lane branch in ``first`` and ``second`` (O is required of every family), minus
  each ``order_unreachable`` pair. A lane may not declare an unreachable pair (no synthetic orders).
- Ordered cells: every full-set member times every required pair. A lane fills a cell when its ``mechanic`` is the
  member, its branch and order match, and its subject is null (move family) or ``(member, holder)`` (ability and item
  families).
- Ability and item families: every member needs a good holder lane and a good control lane, and its four obligations.
- Integration: every member names one NUM+P1+P2 lane that executes it, good numerically and publicly, with passing
  three-reader cases for both observers.
- Hidden-state controls: one valid control per observer for every family; with H, one per full-set member per
  observer.
- Mixed order: when some lane branch is required in both orders, one valid random-order step group holding both user
  orders, in public evidence and in the three-reader cases.
- Requirements: ``witness:<text>`` (kind ``coverage``) for each ``spec.witnesses`` entry, and
  ``cross_family:<family>:<obligation>`` (kind ``interaction``) for each ``spec.cross_family`` entry whose target
  family is ``TODAY``. Entries aimed at a waiting family, and every conditional re-proof, are deferred: they bind the
  record that the later wire batch requires, not this one.

THE RECORD (``pokezero.mechanic_proof.record.v1``; every object holds exactly the keys shown)
=============================================================================================
::

    schema, mode: provisional|final, family, family_table_sha256
    keys             [{kind, key, bridge: {simulator_ids, hidden_power_type},           # == bridge_key(kind, key)
                       table_comparison: {rows_equal: true, unhandled_handlers: []} | null,  # move members only
                       obligations: null | {                                                # ability/item only
                           control:    {holder: [scenario, lane], control: [scenario, lane]},
                           numerical:  {lane: [scenario, lane], mutation_leaf: str | null, witness: str | null},
                           reveal:     {lane: [scenario, lane], step: int >= 0},
                           downstream: {lane: [scenario, lane], step: int >= 1}},
                       integration_lane: [scenario, lane]}]                                 # the NUM+P1+P2 lane
    representatives  [{kind, key}]
    simulator        {showdown_commit, compiled_tree, checks: {head_is_pinned, compiled_tree_matches_pool,
                      pool_label_is_pinned}, certified}
    engine           {source_commit (the tested commit), source_clean: true, ported_digest, pool_sha256,
                      move_table_sha256}
    harness          {name, version, policy_sha256, contract_sha256}
    sources          {path: sha256}            # exactly source_closure(root); the verifier entry is its logic digest
    artifacts        {numerical_capture, public_capture, reader_capture, reducer_input, reducer_report,
                      oracle_output}: sha256 each
    scenarios        [{name, seed, steps >= 1, legs: subset of [numerical, public],
                       lanes: [{lane (0.. in order), mechanic: {kind, key}, branch: a lane branch code,
                                user_order: first|second, subject: null | {kind, key, role: holder|control},
                                lane_kind: recorded|scripted|random_order, teams_sha256, driver_sha256,
                                force: {coord: int}}]}]
    numerical        {lanes: [{scenario, lane, terminal, executed: [{kind, key}], branch_witnesses: [code],
                               requests, comparisons: [{step, equal}],
                               chance: [{event, role, coordinate, draw, threshold: int|null, witnessed}],
                               unmapped_state: [str], flags: {deferred, truncated, placeholder, patched}}],
                      requirements: [{name (unique), kind: boundary|interaction|coverage, met, detail}],
                      mutations: [{leaf, key: {kind, key}, detected, errored}]}
                     # exactly one lane per lane of every numerical-leg scenario
    public           {mode: eager|compiled, backend, table_selection_sha256, declaration_sha256,
                      lanes: [{scenario, lane, observers: {p1: [view], p2: [view]}}],   # every public-leg lane once
                      controls: [{observer, lanes: [[scenario, lane], [scenario, lane]],
                                  public_input_sha256: [a, b], hidden_state_sha256: [a, b], view_sha256: [a, b]}],
                      mixed_order: [{scenario, step, lanes: [lane, ...]}]}
                     view = {step, boundary: initial|request|wait|terminal, request_sha256 (the owning request),
                             observed_branch, status, state_equal, compared, differences: [str],
                             refusal: null | {kind: a named code, error: str|int}}
    three_reader     {reducer_schema, reducer_verdict, capture_version, reducer_version, report_sha256,
                      bindings: {declaration_sha256, vocabularies_sha256, item_mapping_sha256,
                                 feature_masks_sha256, table_selection_sha256},
                      cases: [{case_id, declaration: {family, keys: [{kind, key}], scenario, lane, observer, step,
                                                      oracle_groups: [names of ORACLE_GROUPS], whole_view: bool},
                               declaration_sha256 (== case_declaration_sha256(declaration)), oracle_mask_sha256,
                               inputs, full, masked: {each of READERS: sha256 | null (refused)},
                               oracle_sha256: sha256 | null, oracle_refusal: null | a named code,  # exactly one null
                               differences: [str]}]}
    verdict          {state, public, three_reader}  # must equal the derived verdict, which must be PROVEN/PROVEN/PASS

How the capture ledger maps onto the public views (PV4's ``proof_capture``; the builder translates):

- observers ``0`` and ``1`` are ``p1`` and ``p2``; reader names are :data:`READERS`, as the capture names them;
- a VIEW entry at the initial boundary is an ``initial`` view and at a later step a ``request`` view; a WAIT entry is
  a ``wait`` view and a TERMINAL entry a ``terminal`` view. Only ``initial`` and ``request`` views are reader
  comparisons, so only they must be ``compared``; a three-reader case must sit on a compared, unrefused view;
- a REFUSED entry is a view whose ``refusal.kind`` is the capture's code. It never passes, with one exception: the
  initial view of a ``random_order`` lane refused with :data:`RANDOM_ORDER_NO_MOVER` (no first mover exists before
  the first step) is excused and not counted; the lane's later views must still be compared;
- an oracle refusal (PV3's ``OracleRefusal.code``, e.g. ``ORACLE_WHOLE_VIEW_NOT_COVERED``) is the case's
  ``oracle_refusal``, with ``oracle_sha256`` null; such a case fails by name;
- a whole-view case declares every name of :data:`ORACLE_GROUPS` in that order (PV3's ``derive_whole_view`` plan).

The cross-bindings:

- ``three_reader.bindings.declaration_sha256`` equals ``public.declaration_sha256``;
- the two ``table_selection_sha256`` values are equal;
- ``three_reader.report_sha256`` equals ``artifacts.reducer_report``.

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
REDUCER_SCHEMA = 'pokezero.v6-reader-parity.v2'
REDUCER_PASS = 'PASS'
READERS = ('training_device', 'wire_fold', 'live_python')                # == proof_capture.READERS
OBSERVERS = ('p1', 'p2')
PROVISIONAL = 'provisional'
FINAL = 'final'
RECORD_MODES = (PROVISIONAL, FINAL)
PUBLIC_MODES = ('eager', 'compiled')
COMPILED = 'compiled'
# The independent oracle's covered cell groups, in its order (gpu_engine/proof_oracle.py GROUPS, :139-168). A
# whole-view case declares all of them, as proof_oracle.derive_whole_view plans them.
ORACLE_GROUPS = ('token_roles', 'attention', 'legal_actions', 'field_core', 'own_core', 'opponent_core', 'substitute')
# The capture's named refusal of a random-order lane's boundary with no first mover (proof_capture.py:690-692).
RANDOM_ORDER_NO_MOVER = 'RANDOM_ORDER_BOUNDARY_WITHOUT_MOVER'

REPO_ROOT = Path(__file__).resolve().parents[1]
RECORDS_DIR = 'gpu_engine/mechanic_proofs'
VERIFIER_PATH = 'gpu_engine/mechanic_proof_verify.py'
MANIFEST_REL_PATH = 'gpu_engine/mechanic_proof_manifest.json'
MANIFEST_PATH = Path(__file__).resolve().with_name('mechanic_proof_manifest.json')
FAMILY_TABLE_PATH = 'gpu_engine/proof_families.json'
FAMILY_TABLE_SCHEMA = 'pokezero.mechanic_proof.families.v1'

# The literal pin of the reviewed family specification: the sha256 of the exact bytes of FAMILY_TABLE_PATH, written by
# a named, reviewed refresh once the table has been reviewed. While it is None no family specification is pinned and
# every record refuses with FamilyTableNotPinned (fail closed, like the empty manifest).
FAMILY_TABLE_SHA256: str | None = None

# The manifest-pin holder: the next assignment is the only line verifier_logic_sha256 normalizes. It is the sha256 of
# the committed manifest's exact bytes; the empty manifest is the two bytes "{}".
MANIFEST_SHA256 = '44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a'

# The reviewed source closure (design verdict section 1, "Source closure"). Named files must exist. Patterns are
# expanded against the current tree, one directory level each. The record's ``sources`` must equal the expansion.
SOURCE_CLOSURE_FILES = (
    # the reviewed verifier (bound by its logic digest) and the builder
    VERIFIER_PATH, 'gpu_engine/mechanic_proof.py',
    # the numerical harness, its policy and contracts
    'gpu_engine/move_proof.py', 'gpu_engine/move_proof_contract.py', 'gpu_engine/move_proof_policy.json',
    'gpu_engine/effect_probe.py', 'gpu_engine/effect_probe_device.py', 'gpu_engine/effect_probe_device_pins.json',
    # the JS simulator bridges, the owning-request capture and the chance adapter
    'gpu_engine/effect_probe.cjs', 'gpu_engine/proof_capture.py', 'gpu_engine/proof_capture_bridge.cjs',
    'gpu_engine/chance_hooks.cjs', 'gpu_engine/chance_consumers.py',
    # mechanics, public producers and the table compiler inputs
    'gpu_engine/transition.py', 'gpu_engine/mechanics.py', 'gpu_engine/mechanics_pin.py', 'gpu_engine/state.py',
    'gpu_engine/engine_device_public_hooks.py', 'gpu_engine/ported.py', 'gpu_engine/team_rows.cjs',
    'gpu_engine/generate_teams.cjs',
    # the independent oracle
    'gpu_engine/proof_oracle.py',
    # training reader
    'gpu_engine/engine_device_trackers.py', 'gpu_engine/engine_device_observation.py', 'gpu_engine/v4_encoder.py',
    'gpu_engine/v6_observation.py',
    # wire reader
    'gpu_engine/public_wire.py', 'gpu_engine/public_field.py', 'gpu_engine/public_active.py',
    # live-play reader
    'src/pokezero/showdown.py', 'src/pokezero/live_protocol_actor.py',
    # contracts, the reducer and its CLI
    'src/pokezero/v5_contract.py', 'src/pokezero/v6_contract.py', 'src/pokezero/v6_reader_parity.py',
    'scripts/v6_reader_parity.py',
)
SOURCE_CLOSURE_PATTERNS = (
    'gpu_engine/*.py',             # every engine module: mechanics, callbacks, public catalogs, readers, compiler
    'gpu_engine/*.cjs',            # simulator bridges, chance hooks, team generation
    'gpu_engine/*.mjs',
    'gpu_engine/ported/*.json',    # generation inputs: the ported fragments
    'src/pokezero/*.py',           # live reader, contracts, vocabularies, reducer
    'src/pokezero/data/*.json',    # data files (move mechanics, vocabulary declarations, property columns)
)
# Never in the closure: the manifest is the pin holder (a cycle otherwise); the family table is bound by its own pin.
SOURCE_CLOSURE_EXCLUDED = (MANIFEST_REL_PATH, FAMILY_TABLE_PATH)

ARTIFACTS = ('numerical_capture', 'public_capture', 'reader_capture', 'reducer_input', 'reducer_report',
             'oracle_output')
THREE_READER_BINDINGS = ('declaration_sha256', 'vocabularies_sha256', 'item_mapping_sha256', 'feature_masks_sha256',
                         'table_selection_sha256')

KINDS = ('move', 'ability', 'item')
# Families whose members are held (abilities and items): their evidence is the four obligations per member.
HOLDER_KINDS = ('ability', 'item')
UNUSED_BRANCH = 'R'                                     # the table describes it; no family may list it (no riders)
BASE_BRANCH_CODES = ('S', 'F', 'M', 'P', 'U', 'I', 'O', 'H')
BRANCH_CODES = BASE_BRANCH_CODES + (UNUSED_BRANCH,)     # exactly the keys of the table's spec.branch_codes
EXT_BRANCH_CODES = ('D', 'Y', 'T', 'E', 'W', 'X', 'Z', 'K', 'L')
ORDER_BRANCH = 'O'
HIDDEN_BRANCH = 'H'
LANE_BRANCHES = ('S', 'F', 'M', 'P', 'U', 'I') + EXT_BRANCH_CODES
USER_ORDERS = ('first', 'second')
SUBJECT_ROLES = ('holder', 'control')
LANE_KINDS = ('recorded', 'scripted', 'random_order')  # == proof_capture.LANE_KINDS
RANDOM_ORDER = 'random_order'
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
EXCEPTION_STATUSES = ('EXCEPTION_DOUBLES_ONLY',)
# The owner's one exception (design verdict section 3): doubles-only moves, never proven, singles behaviour preserved.
DOUBLES_ONLY_MOVES = ('followme', 'helpinghand')
DEVICE_STATUSES = ('EXACT', 'B2_LIMIT', 'B2_REFUSED', 'MISMATCH', 'STATE_DIVERGED', 'NOT_COMPARED')
DEVICE_FAILED_STATUSES = ('B2_REFUSED', 'MISMATCH', 'STATE_DIVERGED')
DEVICE_UNPROVEN_STATUSES = ('B2_LIMIT', 'NOT_COMPARED')       # never PROVEN (design verdict section 5, row 10)
VIEW_BOUNDARIES = ('initial', 'request', 'wait', 'terminal')
COMPARED_BOUNDARIES = ('initial', 'request')
EXACT = 'EXACT'
STATE_FAILED_STATUSES = ('MISMATCH', 'INITIAL_MISMATCH', 'ENGINE_INVALID_ACTION')   # move_proof_contract.state_verdict
NUMERICAL_FLAGS = ('deferred', 'truncated', 'placeholder', 'patched')
REQUIREMENT_KINDS = ('boundary', 'interaction', 'coverage')
WITNESS_REQUIREMENT = 'witness:'
CROSS_FAMILY_REQUIREMENT = 'cross_family:'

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

# The engine's one item key for the 54 no-effect names (engine item id 1); never a Showdown id.
SHARED_ITEM_KEY = '#noeffect'
# The 54 no-effect names. They must equal gpu_engine.ported.GEN3_NOEFFECT_ITEMS (checked lazily, and by the tests).
NOEFFECT_NAMES = frozenset((
    'belueberry blukberry clawfossil cornnberry diveball domefossil dragonscale durinberry enigmaberry fastball '
    'firestone friendball greatball grepaberry heavyball helixfossil hondewberry kelpsyberry leafstone levelball '
    'loveball lureball luxuryball magostberry masterball moonball moonstone nanabberry nestball netball nomelberry '
    'oldamber pamtreberry pinapberry pokeball pomegberry premierball qualotberry rabutaberry razzberry repeatball '
    'rootfossil safariball spelonberry sportball sunstone tamatoberry thunderstone timerball ultraball upgrade '
    'waterstone watmelberry wepearberry'
).split())
# The 61 battle items: ported.GEN3_EFFECT_ITEMS (60) and Mail (checked by the tests).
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
# The 16 Gen 3 Hidden Power types (sim:data/moves.ts:8651-8876, hiddenpowerbug ... hiddenpowerwater).
HIDDEN_POWER_TYPES = ('Bug', 'Dark', 'Dragon', 'Electric', 'Fighting', 'Fire', 'Flying', 'Ghost', 'Grass', 'Ground',
                      'Ice', 'Poison', 'Psychic', 'Rock', 'Steel', 'Water')
_HP_TYPE_OF_SUFFIX = MappingProxyType({t.lower(): t for t in HIDDEN_POWER_TYPES})
# Gen 3 Hidden Power type from IVs (sim/dex.ts:324-358): index trunc(x * 15 / 63), x summing bit * (iv mod 2) over
# these stats with these bits, into this type order.
_HP_IV_BITS = (('hp', 1), ('atk', 2), ('def', 4), ('spe', 8), ('spa', 16), ('spd', 32))
_HP_TYPE_ORDER = ('Fighting', 'Flying', 'Poison', 'Ground', 'Rock', 'Bug', 'Ghost', 'Steel', 'Fire', 'Water', 'Grass',
                  'Electric', 'Psychic', 'Ice', 'Dragon', 'Dark')

_ID = re.compile(r'[a-z0-9]+')
_HEX64 = re.compile(r'[0-9a-f]{64}')
_HEX40 = re.compile(r'[0-9a-f]{40}')
_HEX_PREFIX = re.compile(r'[0-9a-f]{7,40}')
_FAMILY_ID = re.compile(r'[A-Za-z0-9][A-Za-z0-9_\-]*')
_SHORT_WIRE_BATCH = re.compile(r'W[0-9]{2}')
_WIRE_BATCH_NAME = re.compile(r'W[0-9]{2}(-[A-Za-z0-9]+)*')
_CITATION = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_./\-]*\.[A-Za-z0-9]+:[0-9]+')
_NAMED_CODE = re.compile(r'[A-Z][A-Z0-9_]*(:.*)?', re.S)
_REL_PATH = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_.\-]*(/[A-Za-z0-9_][A-Za-z0-9_.\-]*)*')
_COORDINATE = re.compile(r'[a-z_][a-z0-9_]*(\.[0-9]+)*')
_RECORD_RECEIPT_PATH = re.compile(re.escape(RECORDS_DIR) + r'/([A-Za-z0-9][A-Za-z0-9_\-]*)\.json')
_ABSOLUTE = re.compile(r'(/|\\|~|[A-Za-z]:[\\/])')
# The manifest-pin assignment, the only line the logic digest normalizes.
_PIN_LINE = re.compile(rb"^MANIFEST_SHA256 = '[0-9a-f]{64}'$", re.M)
_PIN_LINE_NORMALIZED = b"MANIFEST_SHA256 = '" + b'0' * 64 + b"'"

_RECORD_KEYS = frozenset({'schema', 'mode', 'family', 'family_table_sha256', 'keys', 'representatives', 'simulator',
                          'engine', 'harness', 'sources', 'artifacts', 'scenarios', 'numerical', 'public',
                          'three_reader', 'verdict'})
_FORBIDDEN_RECORD_KEYS = ('diagnostic', 'promotable', 'registry_eligible')


# ---- Refusals -----------------------------------------------------------------------------------------------------


class MechanicProofRefused(ValueError):
    """Every refusal of this module. The registry turns any of them into a refused receipt."""


class MalformedRecord(MechanicProofRefused):
    """The record (or a part of it) is not a well-formed record: a missing, extra, duplicate, unexpected or empty
    entry included."""


class DiagnosticRecordRefused(MechanicProofRefused):
    """A record carrying ``diagnostic``, ``promotable`` or ``registry_eligible``, or a diagnostic schema: never
    relabelled into a registered record."""


class HistoricalRecordRefused(MechanicProofRefused):
    """A historical ``pokezero.move_proof.record.v2`` record: authenticated bytes, never a mechanic proof."""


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
    """An engine key without a valid bridge to the simulator names: an unbridged or wrongly bridged typed Hidden
    Power, a ``#noeffect`` bridge that is not exactly the 54 names, or a raw no-effect name used as a key."""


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
    """A move member whose compiled engine row differs from the pinned simulator row, or which has a handler the
    representative's policy does not cover."""


class ObligationEvidenceRefused(MechanicProofRefused):
    """Member evidence of the wrong shape: an ability or item member without its four obligations (or carrying a
    table comparison), a move member carrying obligations, or an obligation or integration lane that does not point
    at a lane of this member in the right role and leg."""


class SourceClosureRefused(MechanicProofRefused):
    """The record's ``sources`` is not exactly the reviewed closure in the current tree, or a named closure file is
    missing."""


class SourceDigestMismatch(MechanicProofRefused):
    """A file the record binds changed, or the verifier has no single manifest-pin line."""


class DirtyTreeRefused(MechanicProofRefused):
    """The record was produced from a tree with uncommitted changes."""


class CaptureDigestMismatch(MechanicProofRefused):
    """The three-reader report digest differs from the record's bound artifact."""


class EvidenceBindingRefused(MechanicProofRefused):
    """A three-reader case or binding is not about this family, these keys, these steps or this declaration."""


class EligibilityRefused(MechanicProofRefused):
    """A final record without the compiled sweep's public evidence, or a mode that is not provisional or final."""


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
    """The canonical bytes of a record (sorted keys, one-space indent, ASCII, no trailing newline). The verifier
    refuses any record whose bytes are not exactly these."""
    return json.dumps(record, sort_keys=True, indent=1, ensure_ascii=True, allow_nan=False).encode('ascii')


def dump_manifest(entries: Mapping[str, str]) -> bytes:
    """The canonical bytes of a manifest of ``{family: record sha256}``; the empty manifest is ``b'{}'``."""
    return json.dumps(dict(sorted(entries.items())), sort_keys=True, indent=1, ensure_ascii=True,
                      allow_nan=False).encode('ascii')


def _canonical_digest(value: Any) -> str:
    return _sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True,
                              allow_nan=False).encode('ascii'))


def case_declaration_sha256(declaration: Mapping) -> str:
    """The digest that binds a three-reader case to its exact declaration: sha256 of the declaration's compact
    canonical JSON (sorted keys, separators ``,`` and ``:``, ASCII)."""
    return _canonical_digest(declaration)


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
    """The simulator names an engine key stands for: the raw Showdown ids and, for typed Hidden Power, the type the
    simulator plays ``hiddenpower`` with."""
    simulator_ids: tuple
    hidden_power_type: str | None

    def as_json(self) -> dict:
        return {'simulator_ids': list(self.simulator_ids), 'hidden_power_type': self.hidden_power_type}


def _check_kind(kind: Any) -> str:
    if type(kind) is not str or kind not in KINDS:
        raise KeyRefused(f'kind must be one of {KINDS}, got {kind!r}')
    return kind


def check_key(kind: str, key: str) -> str:
    """The key itself if it is a registry key of its kind (as ``proven_mechanics.registry_key`` defines keys);
    otherwise :class:`KeyRefused`, or :class:`BridgeRefused` for a typed Hidden Power with no Gen 3 type and for a raw
    no-effect name (recorded once, under ``#noeffect``)."""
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
    """The bridge from an engine key to the simulator names its proof covers. A typed Hidden Power
    ``hiddenpower<type>`` becomes (``hiddenpower``, the type). ``#noeffect`` becomes its 54 names, sorted. Any other
    key becomes itself, with no type."""
    key = check_key(kind, key)
    if kind == 'move' and key.startswith(HIDDEN_POWER) and key != HIDDEN_POWER:
        return Bridge((HIDDEN_POWER,), _HP_TYPE_OF_SUFFIX[key[len(HIDDEN_POWER):]])
    if kind == 'item' and key == SHARED_ITEM_KEY:
        return Bridge(tuple(sorted(NOEFFECT_NAMES)), None)
    return Bridge((key,), None)


def key_of_simulator(kind: str, simulator_id: str, hidden_power_type: str | None = None) -> str:
    """The reverse bridge: the engine key of a simulator name. (``hiddenpower``, a type) becomes ``hiddenpower<type>``,
    and plain ``hiddenpower`` stays generic. A no-effect item name becomes ``#noeffect``. A typed placeholder id such
    as ``hiddenpowerfire`` is refused (the simulator plays it as ``hiddenpower`` with a type), and so is a type given
    for anything but ``hiddenpower``."""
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
    """``#noeffect`` is bridged only while the 54 names equal ``gpu_engine.ported.GEN3_NOEFFECT_ITEMS`` (imported
    lazily; absent or different is a refusal)."""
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
    ref: tuple                        # (kind, key)
    basis: str
    lane: str                         # always LANE_OBLIGATION
    obligations: Mapping | None       # ability and item members: the four obligation texts
    citations: Mapping | None         # DEFINITION_IDENTITY / REVIEWED_EQUIVALENCE: equivalence, engine, sim


class FamilyEntry(NamedTuple):
    family: str
    kind: str
    census: str
    status: str                      # TODAY, WAIT or WAIT_OWNER_DECISION
    wire_batch: str | None
    candidate_wire_batch: str | None  # WAIT_OWNER_DECISION only
    decision: str | None              # WAIT_OWNER_DECISION only
    members: tuple                    # ((kind, key), ...)
    representatives: tuple
    branches: tuple                   # base codes, as listed
    branches_ext: tuple               # extension codes, as listed
    order_unreachable: Mapping        # (branch, order) -> reason
    member_specs: Mapping             # (kind, key) -> MemberSpec
    full_set: tuple                   # representatives and UNRESOLVED members, in member order
    witnesses: tuple
    cross_family: tuple               # ((family, obligation), ...)
    conditional_reproofs: tuple       # ((wire batch, obligation), ...)
    candidate_equivalence: str | None
    varying: tuple
    notes: str | None


class ExceptionEntry(NamedTuple):
    exception: str
    kind: str
    status: str
    members: tuple
    singles_behaviour: Mapping        # key -> str


class FamilyTable(NamedTuple):
    families: Mapping            # family id -> FamilyEntry
    assignments: Mapping         # (kind, key) -> family or exception id
    exceptions: Mapping          # exception id -> ExceptionEntry
    wire_batches: Mapping        # short id -> full name
    digest: str | None           # sha256 of the exact bytes parsed; None for a parsed document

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
    """The top-level ``spec``: returns ``(wire_batches, raw exceptions)``."""
    spec = _dict(value, _TOP_SPEC_KEYS, where, FamilyTableRefused)
    commit = spec['simulator_commit']
    if type(commit) is not str or _HEX_PREFIX.fullmatch(commit) is None \
            or not ENGINE_MECHANICS_REVISION.startswith(commit):
        _fail(FamilyTableRefused, f'{where}.simulator_commit',
              f'{commit!r} is not a prefix of the engine pin {ENGINE_MECHANICS_REVISION}')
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
                or _WIRE_BATCH_NAME.fullmatch(full) is None or not full.startswith(short)):
            _fail(FamilyTableRefused, f'{where}.wire_batches',
                  f'{short!r} -> {full!r} is not a W + two digits id with its full name')
    noeffect = _dict(spec['noeffect'], _NOEFFECT_KEYS, f'{where}.noeffect', FamilyTableRefused)
    if noeffect['key'] != SHARED_ITEM_KEY or type(noeffect['names_count']) is not int \
            or noeffect['names_count'] != len(NOEFFECT_NAMES):
        _fail(FamilyTableRefused, f'{where}.noeffect', f'must state the one key {SHARED_ITEM_KEY!r} for the '
                                                      f'{len(NOEFFECT_NAMES)} no-effect names, got {noeffect!r}')
    for name in ('names_source', 'rule'):
        _str(noeffect[name], f'{where}.noeffect.{name}', FamilyTableRefused)
    exceptions = _list(spec['exceptions'], f'{where}.exceptions', FamilyTableRefused)
    return MappingProxyType(dict(batches)), exceptions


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
                                             f'digits), got {wire!r}')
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
    return FamilyTable(MappingProxyType(families), MappingProxyType(assignments), MappingProxyType(exceptions),
                       batches, digest)


def parse_family_table(document: Any) -> FamilyTable:
    """The family table of a parsed document (format in the module docstring), with ``digest=None``: a table that
    did not come from exact bytes can verify no record."""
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
    """The family table of a file (default ``gpu_engine/proof_families.json`` in this tree). An absent file refuses."""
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
    """The family's base branch codes exactly as the table lists them (``branches``); the extension codes and the
    order rule are applied by :func:`required_pairs`."""
    return _entry(table, family).branches


def _lane_branches(entry: FamilyEntry) -> tuple:
    return tuple(b for b in entry.branches if b not in (ORDER_BRANCH, HIDDEN_BRANCH)) + entry.branches_ext


def required_pairs(table: FamilyTable, family: str) -> tuple:
    """The required ``(branch, order)`` pairs: every lane branch (``branches`` without O and H, then
    ``spec.branches_ext``) in both user orders, minus each ``spec.order_unreachable`` pair (each carries its reason)."""
    entry = _entry(table, family)
    orders = USER_ORDERS if ORDER_BRANCH in entry.branches else (None,)
    return tuple((b, o) for b in _lane_branches(entry) for o in orders if (b, o) not in entry.order_unreachable)


class Expected(NamedTuple):
    """The coverage a family's record must show, derived from the pinned specification alone."""
    family: str
    kind: str
    keys: frozenset              # the members
    members: tuple
    representatives: tuple
    full_set: tuple              # representatives and UNRESOLVED members: each needs the full branch set
    cited: tuple                 # DEFINITION_IDENTITY / REVIEWED_EQUIVALENCE members: integration lane only
    lane_branches: tuple         # branch codes a lane may declare
    required_pairs: tuple        # ((branch, order), ...)
    unreachable: frozenset       # (branch, order) pairs no lane may declare
    ordered_cells: tuple         # ((member ref, branch, order), ...) over full_set
    holder_family: bool          # ability or item family: lanes name the member as holder; four obligations
    subjects: tuple              # members needing a good holder lane and a good control lane
    hidden_per_member: bool      # H: a hidden-state control per full-set member and observer
    allowed_subjects: frozenset  # refs a lane may name as subject
    mixed_order_required: bool   # some lane branch is required in both orders
    requirements: tuple          # ((name, kind), ...) derived from witnesses and cross_family
    deferred: tuple              # names of obligations a later wire batch binds (not required now)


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
    requirements = tuple((WITNESS_REQUIREMENT + w, 'coverage') for w in entry.witnesses)
    requirements += tuple((f'{CROSS_FAMILY_REQUIREMENT}{t}:{o}', 'interaction') for t, o in entry.cross_family
                          if table.families[t].status == TODAY)
    deferred = tuple(f'{CROSS_FAMILY_REQUIREMENT}{t}:{o}' for t, o in entry.cross_family
                     if table.families[t].status != TODAY)
    deferred += tuple(f'conditional_reproof:{w}:{o}' for w, o in entry.conditional_reproofs)
    cited = tuple(m for m in entry.members if m not in entry.full_set)
    return Expected(family, entry.kind, frozenset(entry.members), entry.members, entry.representatives,
                    entry.full_set, cited, _lane_branches(entry), pairs, frozenset(entry.order_unreachable), cells,
                    holder, entry.members if holder else (), HIDDEN_BRANCH in entry.branches,
                    frozenset(entry.members if holder else ()), both, requirements, deferred)


# ---- The source closure -------------------------------------------------------------------------------------------


def verifier_logic_sha256(data: bytes) -> str:
    """The digest records bind for the verifier: sha256 of its bytes with the one manifest-pin assignment line
    normalized to 64 zeros, so re-pinning the manifest changes no record (no digest cycle)."""
    if type(data) is not bytes:
        raise SourceDigestMismatch('verifier bytes must be bytes')
    found = _PIN_LINE.findall(data)
    if len(found) != 1:
        raise SourceDigestMismatch(f'{VERIFIER_PATH} must hold exactly one manifest-pin line, found {len(found)}')
    return _sha256(_PIN_LINE.sub(_PIN_LINE_NORMALIZED, data))


def source_closure(root: str | Path | None = None) -> tuple:
    """The reviewed closure expanded against a tree: every named file (each must exist) and every file matching a
    pattern, less :data:`SOURCE_CLOSURE_EXCLUDED`, sorted."""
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
    scenarios: Mapping           # name -> {'steps', 'legs', 'lanes': {index: lane declaration}}
    numerical: Mapping           # (scenario, lane) -> numerical lane
    requirements: tuple          # ((name, kind, met, detail), ...)
    mutations: tuple
    public: Mapping              # (scenario, lane) -> {observer: [view, ...]}
    controls: tuple
    mixed_order: tuple
    public_meta: Mapping         # mode, backend, table_selection_sha256, declaration_sha256
    cases: tuple
    reader_meta: Mapping         # reducer_schema, reducer_verdict, capture_version, reducer_version, report_sha256,
                                 # bindings
    members: Mapping             # (kind, key) -> {'integration': pointer, 'obligations': None | {...}}


def _subject(value: Any, where: str) -> tuple | None:
    if value is None:
        return None
    s = _dict(value, ('kind', 'key', 'role'), where)
    kind = _choice(s['kind'], HOLDER_KINDS, f'{where}.kind')
    return (kind, check_key(kind, s['key'])), _choice(s['role'], SUBJECT_ROLES, f'{where}.role')


def _forced(value: Any, where: str) -> None:
    if type(value) is not dict:
        _fail(MalformedRecord, where, 'must be an object of coordinate -> int')
    for coordinate, draw in value.items():
        if _COORDINATE.fullmatch(coordinate) is None:
            _fail(MalformedRecord, where, f'coordinate {coordinate!r} is malformed')
        _int(draw, f'{where}[{coordinate!r}]', 0)


_LANE_DECL_KEYS = ('lane', 'mechanic', 'branch', 'user_order', 'subject', 'lane_kind', 'teams_sha256', 'driver_sha256',
                   'force')


def _parse_scenarios(value: Any, expected: Expected) -> dict:
    out = {}
    for i, raw in enumerate(_list(value, 'scenarios')):
        at = f'scenarios[{i}]'
        s = _dict(raw, ('name', 'seed', 'steps', 'legs', 'lanes'), at)
        name = _str(s['name'], f'{at}.name')
        if name in out:
            _fail(MalformedRecord, 'scenarios', f'scenario {name!r} appears twice')
        _str(s['seed'], f'{at}.seed')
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
            _hex64(lane['teams_sha256'], f'{lat}.teams_sha256')
            _hex64(lane['driver_sha256'], f'{lat}.driver_sha256')
            _forced(lane['force'], f'{lat}.force')
            lanes[j] = {'mechanic': mechanic, 'branch': branch, 'user_order': order, 'subject': subject,
                        'lane_kind': _choice(lane['lane_kind'], LANE_KINDS, f'{lat}.lane_kind')}
        out[name] = {'steps': steps, 'legs': frozenset(legs), 'lanes': lanes}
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


_NUMERICAL_LANE_KEYS = ('scenario', 'lane', 'terminal', 'executed', 'branch_witnesses', 'requests', 'comparisons',
                        'chance', 'unmapped_state', 'flags')


def _parse_numerical(value: Any, scenarios: Mapping) -> tuple:
    n = _dict(value, ('lanes', 'requirements', 'mutations'), 'numerical')
    lanes = {}
    for i, raw in enumerate(_list(n['lanes'], 'numerical.lanes')):
        at = f'numerical.lanes[{i}]'
        lane = _dict(raw, _NUMERICAL_LANE_KEYS, at)
        pointer = (_str(lane['scenario'], f'{at}.scenario'), _int(lane['lane'], f'{at}.lane'))
        if pointer in lanes:
            _fail(MalformedRecord, at, f'lane {list(pointer)} appears twice')
        _str(lane['terminal'], f'{at}.terminal')
        executed = _refs(lane['executed'], f'{at}.executed')
        witnesses = _list(lane['branch_witnesses'], f'{at}.branch_witnesses', nonempty=False)
        for w in witnesses:
            _choice(w, LANE_BRANCHES, f'{at}.branch_witnesses')
        _int(lane['requests'], f'{at}.requests')
        comparisons = []
        for j, c in enumerate(_list(lane['comparisons'], f'{at}.comparisons', nonempty=False)):
            c = _dict(c, ('step', 'equal'), f'{at}.comparisons[{j}]')
            comparisons.append((_int(c['step'], f'{at}.comparisons[{j}].step'),
                                _bool(c['equal'], f'{at}.comparisons[{j}].equal')))
        chance = []
        for j, c in enumerate(_list(lane['chance'], f'{at}.chance', nonempty=False)):
            cat = f'{at}.chance[{j}]'
            c = _dict(c, ('event', 'role', 'coordinate', 'draw', 'threshold', 'witnessed'), cat)
            _str(c['event'], f'{cat}.event')
            _str(c['role'], f'{cat}.role')
            if type(c['coordinate']) is not str or _COORDINATE.fullmatch(c['coordinate']) is None:
                _fail(MalformedRecord, cat, f'coordinate {c["coordinate"]!r} is malformed')
            _int(c['draw'], f'{cat}.draw')
            if c['threshold'] is not None:
                _int(c['threshold'], f'{cat}.threshold')
            chance.append(_bool(c['witnessed'], f'{cat}.witnessed'))
        unmapped = _strs(lane['unmapped_state'], f'{at}.unmapped_state')
        flags = _dict(lane['flags'], NUMERICAL_FLAGS, f'{at}.flags')
        for k in NUMERICAL_FLAGS:
            _bool(flags[k], f'{at}.flags.{k}')
        lanes[pointer] = {'terminal': lane['terminal'], 'executed': frozenset(executed),
                          'witnesses': frozenset(witnesses), 'requests': lane['requests'],
                          'comparisons': tuple(comparisons), 'chance': tuple(chance), 'unmapped': tuple(unmapped),
                          'flags': tuple(k for k in NUMERICAL_FLAGS if flags[k])}
    expected = _leg_lanes(scenarios, 'numerical')
    if set(lanes) != expected:
        _fail(MalformedRecord, 'numerical.lanes', f'must be exactly the numerical-leg lanes: missing '
                                                  f'{sorted(expected - set(lanes))}, unexpected '
                                                  f'{sorted(set(lanes) - expected)}')
    requirements, names = [], set()
    for i, r in enumerate(_list(n['requirements'], 'numerical.requirements', nonempty=False)):
        r = _dict(r, ('name', 'kind', 'met', 'detail'), f'numerical.requirements[{i}]')
        name = _str(r['name'], f'numerical.requirements[{i}].name')
        if name in names:
            _fail(MalformedRecord, f'numerical.requirements[{i}]', f'requirement {name!r} appears twice')
        names.add(name)
        _choice(r['kind'], REQUIREMENT_KINDS, f'numerical.requirements[{i}].kind')
        _bool(r['met'], f'numerical.requirements[{i}].met')
        if type(r['detail']) is not str:
            _fail(MalformedRecord, f'numerical.requirements[{i}].detail', 'must be a str')
        requirements.append((name, r['kind'], r['met'], r['detail']))
    mutations = []
    for i, m in enumerate(_list(n['mutations'], 'numerical.mutations', nonempty=False)):
        m = _dict(m, ('leaf', 'key', 'detected', 'errored'), f'numerical.mutations[{i}]')
        mutations.append((_str(m['leaf'], f'numerical.mutations[{i}].leaf'),
                          _ref(m['key'], f'numerical.mutations[{i}].key'),
                          _bool(m['detected'], f'numerical.mutations[{i}].detected'),
                          _bool(m['errored'], f'numerical.mutations[{i}].errored')))
    return lanes, tuple(requirements), tuple(mutations)


_VIEW_KEYS = ('step', 'boundary', 'request_sha256', 'observed_branch', 'status', 'state_equal', 'compared',
              'differences', 'refusal')


def _parse_view(value: Any, where: str) -> dict:
    v = _dict(value, _VIEW_KEYS, where)
    _int(v['step'], f'{where}.step')
    _choice(v['boundary'], VIEW_BOUNDARIES, f'{where}.boundary')
    _hex64_or_none(v['request_sha256'], f'{where}.request_sha256')
    if v['observed_branch'] is not None:
        _choice(v['observed_branch'], LANE_BRANCHES, f'{where}.observed_branch')
    _choice(v['status'], DEVICE_STATUSES, f'{where}.status')
    _bool(v['state_equal'], f'{where}.state_equal')
    _bool(v['compared'], f'{where}.compared')
    _strs(v['differences'], f'{where}.differences')
    if v['refusal'] is not None:
        r = _dict(v['refusal'], ('kind', 'error'), f'{where}.refusal')
        _named_code(r['kind'], f'{where}.refusal.kind')
        if type(r['error']) not in (str, int):
            _fail(MalformedRecord, f'{where}.refusal.error', 'must be a str or int')
    return v


def _parse_public(value: Any, scenarios: Mapping) -> tuple:
    p = _dict(value, ('mode', 'backend', 'table_selection_sha256', 'declaration_sha256', 'lanes', 'controls',
                      'mixed_order'), 'public')
    meta = {'mode': _choice(p['mode'], PUBLIC_MODES, 'public.mode'), 'backend': _str(p['backend'], 'public.backend'),
            'table_selection_sha256': _hex64(p['table_selection_sha256'], 'public.table_selection_sha256'),
            'declaration_sha256': _hex64(p['declaration_sha256'], 'public.declaration_sha256')}
    lanes = {}
    for i, raw in enumerate(_list(p['lanes'], 'public.lanes')):
        at = f'public.lanes[{i}]'
        lane = _dict(raw, ('scenario', 'lane', 'observers'), at)
        pointer = (_str(lane['scenario'], f'{at}.scenario'), _int(lane['lane'], f'{at}.lane'))
        if pointer in lanes:
            _fail(MalformedRecord, at, f'lane {list(pointer)} appears twice')
        observers = _dict(lane['observers'], OBSERVERS, f'{at}.observers')
        lanes[pointer] = {o: tuple(_parse_view(v, f'{at}.observers.{o}[{j}]')
                                   for j, v in enumerate(_list(observers[o], f'{at}.observers.{o}')))
                          for o in OBSERVERS}
    expected = _leg_lanes(scenarios, 'public')
    if set(lanes) != expected:
        _fail(MalformedRecord, 'public.lanes', f'must be exactly the public-leg lanes: missing '
                                               f'{sorted(expected - set(lanes))}, unexpected '
                                               f'{sorted(set(lanes) - expected)}')
    controls = []
    for i, raw in enumerate(_list(p['controls'], 'public.controls', nonempty=False)):
        at = f'public.controls[{i}]'
        c = _dict(raw, ('observer', 'lanes', 'public_input_sha256', 'hidden_state_sha256', 'view_sha256'), at)
        observer = _choice(c['observer'], OBSERVERS, f'{at}.observer')
        pair = _list(c['lanes'], f'{at}.lanes')
        if len(pair) != 2:
            _fail(MalformedRecord, f'{at}.lanes', 'must be two lanes')
        pair = tuple(_lane_pointer(x, f'{at}.lanes[{j}]') for j, x in enumerate(pair))
        if pair[0] == pair[1] or any(x not in lanes for x in pair):
            _fail(MalformedRecord, f'{at}.lanes', f'must be two distinct public lanes, got {pair}')
        digests = {}
        for k in ('public_input_sha256', 'hidden_state_sha256', 'view_sha256'):
            d = _list(c[k], f'{at}.{k}')
            if len(d) != 2:
                _fail(MalformedRecord, f'{at}.{k}', 'must be two digests')
            digests[k] = tuple(_hex64(x, f'{at}.{k}[{j}]') for j, x in enumerate(d))
        controls.append({'observer': observer, 'lanes': pair, **digests})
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
    return lanes, tuple(controls), tuple(mixed), MappingProxyType(meta)


def _excused(view: dict, decl: dict) -> bool:
    """The one refused view that does not count against a lane: a random-order lane's initial boundary, refused by
    the capture because no first mover exists yet (proof_capture.py:690-692)."""
    refusal = view['refusal']
    return (refusal is not None and view['boundary'] == 'initial' and decl['lane_kind'] == RANDOM_ORDER
            and refusal['kind'] == RANDOM_ORDER_NO_MOVER)


def _compared_steps(views: tuple, decl: dict) -> set:
    """The steps of the reader comparisons of one observer: compared, unrefused initial and request views."""
    return {v['step'] for v in views
            if v['boundary'] in COMPARED_BOUNDARIES and v['compared'] is True and v['refusal'] is None}


_CASE_KEYS = ('case_id', 'declaration', 'declaration_sha256', 'oracle_mask_sha256', 'inputs', 'full', 'masked',
              'oracle_sha256', 'oracle_refusal', 'differences')
_DECLARATION_KEYS = ('family', 'keys', 'scenario', 'lane', 'observer', 'step', 'oracle_groups', 'whole_view')


def _reader_map(value: Any, where: str) -> dict:
    m = _dict(value, READERS, where)
    return {r: _hex64_or_none(m[r], f'{where}.{r}') for r in READERS}


def _parse_three_reader(value: Any, expected: Expected, public: Mapping, scenarios: Mapping) -> tuple:
    t = _dict(value, ('reducer_schema', 'reducer_verdict', 'capture_version', 'reducer_version', 'report_sha256',
                      'bindings', 'cases'), 'three_reader')
    bindings = _dict(t['bindings'], THREE_READER_BINDINGS, 'three_reader.bindings')
    for k in THREE_READER_BINDINGS:
        _hex64(bindings[k], f'three_reader.bindings.{k}')
    meta = {'reducer_schema': _str(t['reducer_schema'], 'three_reader.reducer_schema'),
            'reducer_verdict': _str(t['reducer_verdict'], 'three_reader.reducer_verdict'),
            'capture_version': _str(t['capture_version'], 'three_reader.capture_version'),
            'reducer_version': _str(t['reducer_version'], 'three_reader.reducer_version'),
            'report_sha256': _hex64(t['report_sha256'], 'three_reader.report_sha256'),
            'bindings': MappingProxyType(dict(bindings))}
    cases, ids = [], set()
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
        pointer = (_str(d['scenario'], f'{at}.declaration.scenario'), _int(d['lane'], f'{at}.declaration.lane'))
        if pointer not in public:
            raise EvidenceBindingRefused(f'{at}: lane {list(pointer)} is not a public lane of this record')
        observer = _choice(d['observer'], OBSERVERS, f'{at}.declaration.observer')
        step = _int(d['step'], f'{at}.declaration.step')
        decl = scenarios[pointer[0]]['lanes'][pointer[1]]
        if step not in _compared_steps(public[pointer][observer], decl):
            raise EvidenceBindingRefused(f'{at}: step {step} is not a compared, unrefused reader step of lane '
                                         f'{list(pointer)} for {observer}')
        groups = _strs(d['oracle_groups'], f'{at}.declaration.oracle_groups', nonempty=True)
        if len(set(groups)) != len(groups) or any(g not in ORACLE_GROUPS for g in groups):
            _fail(MalformedRecord, f'{at}.declaration.oracle_groups', f'must be distinct names of {ORACLE_GROUPS}, '
                                                                      f'got {groups!r}')
        whole = _bool(d['whole_view'], f'{at}.declaration.whole_view')
        if whole and tuple(groups) != ORACLE_GROUPS:
            raise EvidenceBindingRefused(f'{at}: a whole-view case declares every oracle group {list(ORACLE_GROUPS)} '
                                         f'in order, got {groups!r}')
        if _hex64(c['declaration_sha256'], f'{at}.declaration_sha256') != case_declaration_sha256(d):
            raise EvidenceBindingRefused(f'{at}: declaration_sha256 is not the digest of its exact declaration')
        _hex64(c['oracle_mask_sha256'], f'{at}.oracle_mask_sha256')
        oracle = _hex64_or_none(c['oracle_sha256'], f'{at}.oracle_sha256')
        oracle_refusal = None if c['oracle_refusal'] is None else _named_code(c['oracle_refusal'],
                                                                              f'{at}.oracle_refusal')
        if (oracle is None) == (oracle_refusal is None):
            _fail(MalformedRecord, at, 'exactly one of oracle_sha256 and oracle_refusal is null')
        cases.append({'case_id': case_id, 'keys': frozenset(keys), 'pointer': pointer, 'observer': observer,
                      'step': step, 'whole_view': whole,
                      'inputs': _reader_map(c['inputs'], f'{at}.inputs'),
                      'full': _reader_map(c['full'], f'{at}.full'),
                      'masked': _reader_map(c['masked'], f'{at}.masked'),
                      'oracle': oracle, 'oracle_refusal': oracle_refusal,
                      'differences': tuple(_strs(c['differences'], f'{at}.differences'))})
    return tuple(cases), MappingProxyType(meta)


_KEY_ENTRY_KEYS = ('kind', 'key', 'bridge', 'table_comparison', 'obligations', 'integration_lane')


def _member_lane(value: Any, where: str, scenarios: Mapping, legs: tuple) -> tuple:
    pointer = _lane_pointer(value, where)
    scenario = scenarios.get(pointer[0])
    if scenario is None or pointer[1] not in scenario['lanes'] or not set(legs) <= scenario['legs']:
        _fail(ObligationEvidenceRefused, where, f'{list(pointer)} is not a lane of a scenario running the '
                                                f'{" and ".join(legs)} leg(s)')
    return pointer


def _parse_member_evidence(value: Any, expected: Expected, scenarios: Mapping) -> Mapping:
    """Per member: its NUM+P1+P2 integration lane and, for ability and item members, the four obligations."""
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


def evidence_of(record: Mapping, expected: Expected) -> Evidence:
    """Validate a decoded record's certificate against the expected coverage and index it. Structure only: missing,
    extra, duplicate, unexpected or empty entries refuse here; verdicts are derived separately."""
    if type(expected) is not Expected:
        raise FamilyTableRefused(f'an Expected is required, got {type(expected).__name__}')
    scenarios = _parse_scenarios(record['scenarios'], expected)
    numerical, requirements, mutations = _parse_numerical(record['numerical'], scenarios)
    public, controls, mixed, public_meta = _parse_public(record['public'], scenarios)
    cases, reader_meta = _parse_three_reader(record['three_reader'], expected, public, scenarios)
    members = _parse_member_evidence(record['keys'], expected, scenarios)
    return Evidence(expected, MappingProxyType(scenarios), MappingProxyType(numerical), requirements, mutations,
                    MappingProxyType(public), controls, mixed, public_meta, cases, reader_meta, members)


# ---- Verdict derivation -------------------------------------------------------------------------------------------


def _fills(decl: dict, member: tuple, branch: str, order: str | None, expected: Expected) -> bool:
    if decl['mechanic'] != member or decl['branch'] != branch or (order is not None and decl['user_order'] != order):
        return False
    if expected.holder_family:
        return decl['subject'] == (member, 'holder')
    return decl['subject'] is None


def _cell_name(member: tuple, branch: str, order: str | None) -> str:
    return f'cell {member[1]}/{branch}/{order or "either"}'


def _numerical_lane_reasons(ev: Evidence, pointer: tuple) -> tuple:
    """``(failed, gap, thin)`` reasons of one numerical lane."""
    lane, decl = ev.numerical[pointer], ev.scenarios[pointer[0]]['lanes'][pointer[1]]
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
    # A control lane of an ability or item family runs without its mechanic held: nothing of it may execute.
    self_control = subject is not None and subject[1] == 'control' and subject[0] == decl['mechanic']
    if not self_control and decl['mechanic'] not in lane['executed']:
        thin.append(f'{at}: declared mechanic {decl["mechanic"]} was not executed')
    if subject is not None and subject[1] == 'control' and subject[0] in lane['executed']:
        thin.append(f'{at}: control subject {subject[0]} executed in its control lane')
    if decl['branch'] not in lane['witnesses']:
        thin.append(f'{at}: declared branch {decl["branch"]} was not witnessed')
    if decl['branch'] == 'M' and not lane['chance']:
        thin.append(f'{at}: a miss lane without its chance witness')
    if not all(lane['chance']):
        thin.append(f'{at}: a chance event was not witnessed')
    if subject is not None and subject[1] == 'holder' and subject[0] not in lane['executed']:
        thin.append(f'{at}: holder subject {subject[0]} was not executed')
    return failed, gap, thin


def _numerical_good(ev: Evidence) -> set:
    return {p for p in ev.numerical if not any(_numerical_lane_reasons(ev, p))}


def derive_state_verdict(ev: Evidence) -> Derived:
    """The state verdict from the numerical ledger.
    FAILED: a lane terminal MISMATCH, INITIAL_MISMATCH or ENGINE_INVALID_ACTION, or an unequal state comparison.
    HARNESS_GAP: any other non-EXACT terminal, a deferred, truncated, placeholder or patched lane, unmapped state, a
    missing or repeated comparison, or an errored mutation.
    THIN: a declared mechanic not executed, a declared branch not witnessed, a miss lane without its chance witness,
    an unwitnessed chance event, a holder subject not executed, no requirement, a derived requirement missing, of
    another kind or unmet, an unmet requirement, no or undetected mutation, a full-set member of a move family with no
    detected mutation attributed to it, an expected cell or holder subject with no good numerical lane, a member whose
    integration lane is not good numerically or does not execute it, or an ability or item member whose control or
    numerical obligation is not backed by good numerical lanes (and, for a table effect, by a detected mutation
    attributed to it).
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
    if not ev.requirements:
        thin.append('no boundary or interaction requirement recorded')
    recorded = {name: (kind, met) for name, kind, met, _ in ev.requirements}
    for name, kind in exp.requirements:
        if name not in recorded:
            thin.append(f'requirement {name!r} (derived from the specification) is not recorded')
        elif recorded[name][0] != kind:
            thin.append(f'requirement {name!r} is recorded as {recorded[name][0]}, the specification derives {kind}')
    thin += [f'requirement {name} not met: {detail}' for name, _, met, detail in ev.requirements if met is not True]
    # A mutation self-test is required of every move family, and of an ability or item family as soon as one member's
    # numerical obligation names a table effect (a member with no table effect names a non-table witness instead).
    needs_mutation = not exp.holder_family or any(
        mev['obligations'] is not None and mev['obligations']['numerical'][1] is not None
        for mev in ev.members.values())
    if needs_mutation and not ev.mutations:
        thin.append('no mutation self-test')
    thin += [f'mutation {leaf} not detected' for leaf, _, detected, _ in ev.mutations if not detected]
    attributed = {key for _, key, detected, errored in ev.mutations if detected and not errored}
    if not exp.holder_family:
        thin += [f'no detected mutation attributed to {ref}' for ref in exp.full_set if ref not in attributed]
    good = _numerical_good(ev)
    decls = {p: ev.scenarios[p[0]]['lanes'][p[1]] for p in good}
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
        nlane, leaf, _witness = ob['numerical']
        if nlane not in good or member not in ev.numerical[nlane]['executed']:
            thin.append(f'member {member}: numerical obligation lane {list(nlane)} has no good numerical result '
                        'executing it')
        if leaf is not None and not any(m_leaf == leaf and key == member and detected and not errored
                                        for m_leaf, key, detected, errored in ev.mutations):
            thin.append(f'member {member}: numerical obligation mutation {leaf!r} is not a detected mutation '
                        'attributed to it')
    return Derived(THIN, tuple(thin)) if thin else Derived(PROVEN, ())


def _public_lane_reasons(ev: Evidence, pointer: tuple) -> tuple:
    """``(failed, thin)`` reasons of one public lane over both observers."""
    decl, steps = ev.scenarios[pointer[0]]['lanes'][pointer[1]], ev.scenarios[pointer[0]]['steps']
    failed, thin = [], []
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
            if _excused(v, decl):
                continue
            if v['boundary'] in COMPARED_BOUNDARIES and v['compared'] is not True:
                thin.append(f'{vat}: view not compared')
            if v['refusal'] is not None:
                thin.append(f'{vat}: required view refused ({v["refusal"]["kind"]})')
        if not _compared_steps(views, decl):
            thin.append(f'{at}: no compared reader view')
        if decl['branch'] not in {v['observed_branch'] for v in views}:
            thin.append(f'{at}: declared branch {decl["branch"]} not observed')
    return failed, thin


def _public_good(ev: Evidence) -> set:
    return {p for p in ev.public if not any(_public_lane_reasons(ev, p))}


def _control_reasons(ev: Evidence, control: dict, good: set) -> list:
    a, b = control['lanes']
    at = f'control {control["observer"]} {list(a)}/{list(b)}'
    reasons = []
    if a not in good or b not in good:
        reasons.append(f'{at}: a control lane has no good public evidence')
    da, db = (ev.scenarios[p[0]]['lanes'][p[1]] for p in (a, b))
    if da['mechanic'] != db['mechanic']:
        reasons.append(f'{at}: the two lanes declare different mechanics')
    if control['public_input_sha256'][0] != control['public_input_sha256'][1]:
        reasons.append(f'{at}: the public inputs differ')
    if control['hidden_state_sha256'][0] == control['hidden_state_sha256'][1]:
        reasons.append(f'{at}: the hidden states are equal')
    if control['view_sha256'][0] != control['view_sha256'][1]:
        reasons.append(f'{at}: the observer views differ (hidden state leaks)')
    return reasons


def _mixed_reasons(ev: Evidence, group: dict, good: set) -> list:
    scenario = ev.scenarios[group['scenario']]
    at = f'mixed-order group {group["scenario"]} step {group["step"]}'
    reasons = []
    decls = [scenario['lanes'][j] for j in group['lanes']]
    if any(d['lane_kind'] != RANDOM_ORDER for d in decls):
        reasons.append(f'{at}: a lane is not a random-order lane')
    if {d['user_order'] for d in decls} != set(USER_ORDERS):
        reasons.append(f'{at}: does not hold both user orders')
    if group['step'] > scenario['steps']:
        reasons.append(f'{at}: after the scenario steps')
    if any((group['scenario'], j) not in good for j in group['lanes']):
        reasons.append(f'{at}: a lane has no good public evidence')
    return reasons


def derive_public_verdict(ev: Evidence) -> Derived:
    """The public verdict from the per-lane, per-observer, per-step public ledger.
    FAILED: a view with unequal state, device B2_REFUSED, MISMATCH or STATE_DIVERGED, or differences.
    THIN: a B2_LIMIT or NOT_COMPARED view (never PROVEN), an uncompared initial or request view, a refused view (but
    the excused random-order initial boundary), a lane with no compared reader view, a missing step, initial or
    owning request, a declared branch not observed, an invalid control or mixed-order group, or an expected cell,
    subject role, member integration lane, control obligation, hidden-state control or required mixed-order group
    without good evidence.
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
    decls = {p: ev.scenarios[p[0]]['lanes'][p[1]] for p in good}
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
        thin.append('no valid mixed-order step group (both user orders in one random-order step)')
    return Derived(THIN, tuple(thin)) if thin else Derived(PROVEN, ())


def _case_reasons(ev: Evidence, case: dict, good: set) -> list:
    at = f'case {case["case_id"]}'
    reasons = []
    for field in ('inputs', 'full', 'masked'):
        for reader in READERS:
            if case[field][reader] is None:
                reasons.append(f'{at}: {reader} {field} view refused')
    full = {d for d in case['full'].values() if d is not None}
    if len(full) > 1:
        reasons.append(f'{at}: the three readers\' full views differ')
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


def derive_three_reader_verdict(ev: Evidence) -> Derived:
    """The three-reader verdict from the per-case digests. PASS only when all of the following hold:
    the reducer schema is :data:`REDUCER_SCHEMA` and its verdict is PASS;
    every case has all three readers' input, full and masked views (none refused), equal full views, an oracle answer
    (no oracle refusal), masked views equal to the oracle, no difference, and a lane with good public evidence;
    and the passing cases cover every key of the family, every full-set member for each observer, a whole view for
    each observer, every member's integration lane for both observers, every ability or item member's reveal and
    downstream steps for both observers, both user orders within one valid mixed-order group (when required), and both
    lanes of one valid hidden-state control. Otherwise FAIL."""
    if type(ev) is not Evidence:
        raise MalformedRecord('derive_three_reader_verdict needs an Evidence')
    reasons = []
    meta = ev.reader_meta
    if meta['reducer_schema'] != REDUCER_SCHEMA:
        reasons.append(f'reducer schema {meta["reducer_schema"]!r}, expected {REDUCER_SCHEMA!r}')
    if meta['reducer_verdict'] != REDUCER_PASS:
        reasons.append(f'reducer verdict {meta["reducer_verdict"]!r}, not {REDUCER_PASS!r}')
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
    lane_of = lambda c: ev.scenarios[c['pointer'][0]]['lanes'][c['pointer'][1]]  # noqa: E731
    for observer in OBSERVERS:
        for member in exp.full_set:
            if not any(c['observer'] == observer and lane_of(c)['mechanic'] == member for c in passing):
                reasons.append(f'full-set member {member[1]}: no passing case for {observer}')
        if not any(c['observer'] == observer and c['whole_view'] for c in passing):
            reasons.append(f'no passing whole-view case for {observer}')

    def covers(member, pointer, observer, step=None):
        return any(c['pointer'] == pointer and c['observer'] == observer and member in c['keys']
                   and (step is None or c['step'] == step) for c in passing)

    for member, mev in sorted(ev.members.items()):
        for observer in OBSERVERS:
            if not covers(member, mev['integration'], observer):
                reasons.append(f'member {member}: no passing {observer} case on its {LANE_OBLIGATION} integration '
                               f'lane {list(mev["integration"])}')
            ob = mev['obligations']
            if ob is None:
                continue
            for name in ('reveal', 'downstream'):
                pointer, step = ob[name]
                if not covers(member, pointer, observer, step):
                    reasons.append(f'member {member}: {name} obligation has no passing {observer} case at lane '
                                   f'{list(pointer)} step {step}')
    at = {(c['pointer'], c['observer'], c['step']) for c in passing}
    if exp.mixed_order_required:
        mixed_ok = False
        for group in ev.mixed_order:
            if _mixed_reasons(ev, group, good):
                continue
            scenario = ev.scenarios[group['scenario']]
            for observer in OBSERVERS:
                orders = {scenario['lanes'][j]['user_order'] for j in group['lanes']
                          if ((group['scenario'], j), observer, group['step']) in at}
                mixed_ok = mixed_ok or orders == set(USER_ORDERS)
        if not mixed_ok:
            reasons.append('no passing cases for both user orders within one valid mixed-order group')
    hidden_ok = False
    for control in ev.controls:
        if _control_reasons(ev, control, good):
            continue
        a, b = control['lanes']
        steps_a = {s for p, o, s in at if p == a and o == control['observer']}
        steps_b = {s for p, o, s in at if p == b and o == control['observer']}
        hidden_ok = hidden_ok or bool(steps_a & steps_b)
    if not hidden_ok:
        reasons.append('no passing cases on both lanes of one valid hidden-state control at one step')
    return Derived(FAIL, tuple(reasons)) if reasons else Derived(PASS, ())


# ---- The record ---------------------------------------------------------------------------------------------------


class VerifiedRecord(NamedTuple):
    """What :func:`check_record` returns for a record that passed every check. Not an admission."""
    family: str
    keys: frozenset              # {(kind, key), ...}
    sha256: str                  # sha256 of the record bytes
    verdict: Mapping             # the derived verdict (== REQUIRED_VERDICT)
    mode: str                    # 'provisional' or 'final'; only 'final' can verify a receipt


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


def _check_keys(record: dict, expected: Expected) -> frozenset:
    """Key identity: the members exactly, each bridged; move members carry an equal compiled-row comparison and no
    obligations; ability and item members carry obligations and no table comparison (their obligation evidence is
    parsed with the certificate)."""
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
        tc = _dict(e['table_comparison'], ('rows_equal', 'unhandled_handlers'), f'{at}.table_comparison')
        if tc['rows_equal'] is not True:
            raise RidingArgumentRefused(f'{at}: its compiled engine row is not equal to the pinned simulator row')
        if tc['unhandled_handlers'] != []:
            raise RidingArgumentRefused(f'{at}: handlers outside the representative policy: '
                                        f'{tc["unhandled_handlers"]!r}')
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


def _check_harness(value: Any) -> None:
    h = _dict(value, ('name', 'version', 'policy_sha256', 'contract_sha256'), 'harness')
    if h['name'] != HARNESS_NAME:
        _fail(MalformedRecord, 'harness.name', f'must be {HARNESS_NAME!r}, got {h["name"]!r}')
    if type(h['version']) is not int or h['version'] != HARNESS_VERSION:
        _fail(MalformedRecord, 'harness.version', f'must be {HARNESS_VERSION}, got {h["version"]!r}')
    _hex64(h['policy_sha256'], 'harness.policy_sha256')
    _hex64(h['contract_sha256'], 'harness.contract_sha256')


def _check_artifacts(value: Any) -> dict:
    a = _dict(value, ARTIFACTS, 'artifacts')
    for k in ARTIFACTS:
        _hex64(a[k], f'artifacts.{k}')
    return a


def _check_bindings(ev: Evidence, artifacts: dict) -> None:
    bindings = ev.reader_meta['bindings']
    if bindings['declaration_sha256'] != ev.public_meta['declaration_sha256']:
        raise EvidenceBindingRefused('three_reader.bindings.declaration_sha256 differs from public.declaration_sha256')
    if bindings['table_selection_sha256'] != ev.public_meta['table_selection_sha256']:
        raise EvidenceBindingRefused('three_reader.bindings.table_selection_sha256 differs from '
                                     'public.table_selection_sha256')
    if ev.reader_meta['report_sha256'] != artifacts['reducer_report']:
        raise CaptureDigestMismatch(f'three_reader.report_sha256 {ev.reader_meta["report_sha256"]} differs from '
                                    f'artifacts.reducer_report {artifacts["reducer_report"]}')


_UNSET = object()


def check_record(record_bytes: bytes, *, root: str | Path | None = None,
                 family_table_pin: Any = _UNSET) -> VerifiedRecord:
    """Every check of a record except the receipt, the manifest and the final-mode gate (:func:`verify_receipt` adds
    those). ``root`` is the tree everything is read from (default: this repository). ``family_table_pin`` defaults to
    the literal :data:`FAMILY_TABLE_SHA256`. Returns a :class:`VerifiedRecord` or raises a named
    :class:`MechanicProofRefused`."""
    root = REPO_ROOT if root is None else Path(root)
    pin = FAMILY_TABLE_SHA256 if family_table_pin is _UNSET else family_table_pin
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
    # The pinned, separately reviewed family specification.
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
    artifacts = _check_artifacts(record['artifacts'])
    ev = evidence_of(record, expected)
    _check_bindings(ev, artifacts)
    if mode == FINAL and ev.public_meta['mode'] != COMPILED:
        raise EligibilityRefused(f'a final record needs the compiled sweep\'s public evidence, got public.mode '
                                 f'{ev.public_meta["mode"]!r}')
    _check_sources(record['sources'], root)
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
                       manifest_sha256: str, family_table_pin: Any = _UNSET) -> bool:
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
    verified = check_record(raw, root=root, family_table_pin=family_table_pin)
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
    tree and the pinned family specification, and covers ``(kind, key)``. Otherwise it raises a named
    :class:`MechanicProofRefused`."""
    return _verify_receipt_at(kind, key, receipt, root=REPO_ROOT, manifest_path=MANIFEST_PATH,
                              manifest_sha256=MANIFEST_SHA256)
