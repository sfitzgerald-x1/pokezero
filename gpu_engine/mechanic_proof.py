"""Proof-record BUILDER of the Gen 3 proof lane (PV5): evidence packages and refusal reports, never an admission.

What it does. It turns

(a) a numerical run's evidence (``NUMERICAL_RUN_SCHEMA``), and
(b) a public capture (``proof_capture.write_capture``: ``capture.json`` and ``ledger.json``) plus the real reducer's
    report (``scripts/v6_reader_parity.py``), the oracle companion written by :class:`ObservedOracle`, and the public
    run's execution evidence,

all joined by ONE reviewed run input (``RUN_INPUT_SCHEMA``), into either a diagnostic / provisional / final evidence
PACKAGE (``PACKAGE_SCHEMA``) or an explicit REFUSAL REPORT (``REFUSAL_SCHEMA``). The package carries the record
sections the verifier (``gpu_engine/mechanic_proof_verify.py``) parses (``harness``, ``sources``, ``artifacts``,
``execution``, ``declaration``, ``scenarios``, ``numerical``, ``public``, ``three_reader``) plus the builder's own
ledger, witnesses, bindings and named refusals. It never carries a verdict: the verifier derives every verdict, and
only ``mechanic_proof_verify.verify_receipt`` admits anything.

What it never does (round-1 code review E.1, binding). There is no parameter to set PASS, to reconstruct a missing
oracle output, to substitute an empty or generated comparison, to bypass the source closure, or to turn a partial T1
report into whole-view (B07) evidence. A missing input field is a named refusal, never a default.

The binding rules it implements (review "Exact PV5 seam contract - #8-13"):

* Inputs are separately authenticated: every input is exact bytes plus the sha256 recorded for it by an independent
  channel (:class:`BuildInput`). A digest mismatch refuses. The numerical run and the public capture are joined only
  through the reviewed scenario identity: scenario name, lane, team, driver and force-plan digests (not names alone).
* #12 Steps. ONE normalised step ledger: the capture's initial boundary is step 0, capture step ``k`` is step
  ``k + 1``. Every row keeps the capture's original step id, its original step and its raw index in the ledger's
  ``entries``. Wait, replacement and terminal boundaries are kept. A gap, a duplicate or an observer asymmetry
  refuses. ``DecisionAddress.frame`` is a separate ordinal.
* #11 Per-view status, derived per boundary by :func:`derive_boundary_status` from the capture's per-boundary B2
  record (``ledger.entries[].boundary``), never copied from a lane's final status:
  1. ``STATE_DIVERGED`` if state equality failed; 2. ``MISMATCH`` if an open discrepancy exists; 3. ``B2_REFUSED`` or
  ``B2_LIMIT`` if the comparison refused (the reason is kept, and every later boundary without a comparison keeps it);
  4. ``EXACT`` only if this boundary was actually compared, with allowlisted differences listed separately;
  5. otherwise ``NOT_COMPARED``. When the ledger has no per-boundary record (today's ``proof_capture`` writes none),
  each view is REFUSED with ``CAPTURE_LACKS_BOUNDARY_STATUS`` and the output lists, at its TOP, exactly what the
  capture must record (``CAPTURE_MUST_RECORD``).
* #8 Oracle. :func:`construct_oracle` / :class:`ObservedOracle` build
  ``proof_oracle.ExpectedView(proof_oracle.T1_GROUPS, exact_state=<the reviewed run input's feature mask>)`` BEFORE any
  lane is observed. The value must be a bool and agree with every reader's declared feature configuration. The plan
  digest, masks, oracle identity and the consumed observer input of every answer (``ExpectedView.answer``'s
  ``consumed_sha256``, which ``__call__`` drops) are kept in the authenticated oracle companion and bound here. The
  builder recomputes the expected binding from the run input and refuses any other.
* #9 Live Python. The run's exact ``LabelVocabulary`` payload, its digest recomputed (``v5_contract._sha`` of
  ``asdict``), its ``source_binding_sha256`` recomputed from the source census, the ordered species axis compared
  identity by identity (matching lengths do not establish matching axes), the category-vocabulary digest compared with
  every backend's ``contract.category_vocab_sha256``, each backend's owner with its observer, and every view's
  ``DecisionAddress(stream, frame, owner)``: the stream allocated to that backend, frame the zero-based ordinal of the
  attempted view on that stream, owner the original seat.
* #10 Declaration digest (verbatim rule): "For no declared blocks, capture and reducer carry
  ``declaration_blocks=[]`` and ``declaration_sha256=null``. The mechanic-proof record's ``public.declaration_sha256``
  and ``three_reader.bindings.declaration_sha256`` both equal the current-base empty declaration's
  ``V6Declaration(()).v6_digest``. For nonempty declarations, both equal the validated declaration's actual digest."
  The digest is re-derived here, stdlib only, as sha256 of the canonical bytes of the reviewed declaration payload
  (``V6Declaration.v6_payload()``), whose ``base`` must be the reviewed current v5 base. No zero digest, digest of
  ``None`` or hash of a hand-typed ``"v5"``.
* #13 Closure. The verifier's ``source_closure`` is expanded against the given tree; a missing file is a refusal,
  never an omission or a synthetic digest. The live adapter, the wire-fold reader and the scenario probe catalogs are
  additionally REQUIRED here (``EXTRA_REQUIRED_SOURCES``, ``EXTRA_REQUIRED_PATTERNS``); the record's ``sources`` stays
  exactly the verifier's closure.
* Reducer. The report's ``capture_sha256`` must be the authenticated capture's; its source bindings and declaration
  must be the capture's; its counts must account for every capture step and every refused view. A case is evidence
  only through its provenance: a reviewed case-plan entry, registered in the report, on exactly one VIEW row of the
  ledger, whose capture step names the case, whose three reader input keys equal the comparison key recomputed from the
  step's five fields, and whose per-step reducer result exists (``REDUCER_MUST_RECORD``).
* Final. ``final`` needs authenticated execution evidence of a COMPILED run on GPU (closed backend identity) and no
  outstanding deferred obligation; compiled CPU labelled final refuses.
* Record shape (gen3-PV5-seam). ``record_sections`` follows the AMENDED verifier's record format (its module docstring,
  "THE RECORD"): ``execution`` and ``declaration`` sections, the execution certificate bound by
  ``artifacts.public_execution``, lane run ids and identities, views carrying their capture references, digests,
  first movers and execution witnesses, controls naming their steps, the bound reducer-report projection, and cases
  carrying their address, actual oracle mask (five bitmaps), oracle blocks, plan and consumed-input digests. A record
  field this builder has no source for is never filled in: each is a named item refusal ``RECORD_FIELD_UNSOURCED``
  and is listed at the TOP (``RECORD_MUST_SUPPLY``), so no package is ``complete`` until a producer supplies it.

Standard library only at import time (like the verifier). ``gpu_engine.proof_oracle`` (numpy) is imported lazily, by
the producing side (:class:`ObservedOracle`) and to recompute the expected oracle binding.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Mapping, NamedTuple

from . import mechanic_proof_verify as mpv

# ---- Schemas and constants ----------------------------------------------------------------------------------------

PACKAGE_SCHEMA = 'pokezero.mechanic_proof.package.v1'
REFUSAL_SCHEMA = 'pokezero.mechanic_proof.refusal.v1'
RUN_INPUT_SCHEMA = 'pokezero.mechanic_proof.run_input.v1'
NUMERICAL_RUN_SCHEMA = 'pokezero.mechanic_proof.numerical_run.v1'
EXECUTION_SCHEMA = 'pokezero.mechanic_proof.execution.v1'
ORACLE_COMPANION_SCHEMA = 'pokezero.mechanic_proof.oracle_companion.v1'
LEDGER_SCHEMA = 'pokezero.proof_capture.ledger.v1'                 # == proof_capture.LEDGER_SCHEMA
CAPTURE_SCHEMA = 'pokezero.v6-reader-parity-capture.v2'            # == proof_capture.CAPTURE_SCHEMA
INPUT_SCHEMAS = {'run_input': RUN_INPUT_SCHEMA, 'numerical_run': NUMERICAL_RUN_SCHEMA, 'capture': CAPTURE_SCHEMA,
                 'ledger': LEDGER_SCHEMA, 'reducer_report': mpv.REDUCER_SCHEMA,
                 'oracle_companion': ORACLE_COMPANION_SCHEMA, 'execution': EXECUTION_SCHEMA}
INPUT_NAMES = tuple(INPUT_SCHEMAS)
DIAGNOSTIC, PROVISIONAL, FINAL = 'diagnostic', 'provisional', 'final'
MODES = (DIAGNOSTIC, PROVISIONAL, FINAL)
BACKENDS = ('cpu', 'gpu')                     # the closed backend identity; only 'gpu' + compiled can be final
READERS = mpv.READERS
OBSERVERS = mpv.OBSERVERS
ENTRY_KINDS = ('VIEW', 'WAIT', 'TERMINAL', 'REFUSED')             # == proof_capture.ENTRY_KINDS
B07_CASES = ('v5.recorded_stream', 'v5.scripted_lane', 'v5.random_order_lane')
ADMISSION = ('NOT_ADMITTED: a package is evidence for the verifier, not a receipt; only '
             'mechanic_proof_verify.verify_receipt admits a final record pinned in the manifest')
PRODUCER_SOURCE = 'gpu_engine/proof_capture.py'
READER_SOURCE_PATHS = {                                            # == proof_capture reader source_paths
    'training_device': ('gpu_engine/engine_device_observation.py', 'gpu_engine/engine_device_trackers.py'),
    'wire_fold': ('gpu_engine/device_protocol_reference.py',),
    'live_python': ('src/pokezero/v6_live_python_view.py',),
}
# Required in addition to the verifier's closure (review #13 and V9). They do not enter the record's ``sources``.
EXTRA_REQUIRED_SOURCES = ('src/pokezero/v6_live_python_view.py', 'gpu_engine/device_protocol_reference.py')
EXTRA_REQUIRED_PATTERNS = ('gpu_engine/effect_probes/*.json',)
BOUNDARY_KEYS = ('b2_compared_delta', 'discrepancies', 'allowlisted', 'refusal', 'state_equal', 'device_status')
B2_LIMIT = 'B2_LIMIT'

# What the capture must record for a real record (named at the TOP of every output that lacks it).
CAPTURE_MUST_RECORD = (
    ('ledger.entries[].boundary',
     'per boundary, the same object on both observer entries: {b2_compared_delta: int >= 0 (change in the B2 '
     'comparison count at this boundary), discrepancies: [str] (open), allowlisted: [{difference: str, '
     'irrelevance_statement_sha256: hex64}], refusal: null | {kind: CODE, error: str|int}, state_equal: bool, '
     'device_status: null | one of mechanic_proof_verify.DEVICE_STATUSES (audit only, never copied)}'),
    ('ledger.entries[VIEW].live_address',
     'the DecisionAddress the live-Python reader used: {stream: int, frame: int, owner: 0|1}, or null when the reader '
     'was not invoked for that view'),
    ('ledger.live_backends',
     '[{lane_key, observer: 0|1, stream: int, owner: 0|1 (backend.owner), category_vocab_sha256: hex64 '
     '(backend.contract.category_vocab_sha256)}], one per lane and observer'),
    ('ledger.accounting.lanes[].identity.driver_sha256', 'sha256 of the lane driver (policy and choices) identity'),
    ('ledger.accounting.lanes[].identity.force_sha256',
     'sha256 of the canonical JSON of the lane force plan {coordinate: draw}'),
)
# What the reducer must record (named at the TOP of every output that lacks it).
REDUCER_MUST_RECORD = (
    ('report.step_results',
     'one per capture step: {step_id, joint: bool, refusals: [{source, reason}], digests: {reader: hex64 | null} '
     '(full view), masked: {reader: hex64 | null} (view under the oracle mask), oracle_sha256: hex64 | null}'),
    ('report.cases[] (targeted)',
     'the reviewed targeted T1 case ids registered through the reducer\'s ParityCase mechanism; the B07 cases stay'),
)
# Capture forward fields the amended record format needs on non-VIEW boundaries (a VIEW reads them from the capture
# step's metadata): mechanic_proof_verify._parse_view requires both digests on every view.
CAPTURE_MUST_RECORD += (
    ('ledger.entries[non-VIEW].owning_prefix_sha256',
     'on every WAIT, TERMINAL and REFUSED entry: hex64 digest of the observer\'s owning protocol prefix (the reducer '
     'key\'s owning_prefix_sha256), as VIEW metadata carries it'),
    ('ledger.entries[non-VIEW].hidden_state_sha256',
     'on every WAIT, TERMINAL and REFUSED entry: hex64 digest of the hidden state at that boundary, as VIEW metadata '
     'carries it'),
)
# Record fields this builder has no source for (named at the TOP of every package; each is an item refusal
# RECORD_FIELD_UNSOURCED). The builder never fills them in.
RECORD_MUST_SUPPLY = (
    ('family_table_sha256', 'sha256 of the reviewed, pinned family specification (mechanic_proof_verify.'
                            'FAMILY_TABLE_SHA256 is None; no reviewed table is pinned)'),
    ('keys', 'per member {kind, key, bridge, table_comparison (V10 simulator and compiled-engine move-row projections '
             'and handler coverage) or obligations (the four holder obligations), integration_lane}; no producer '
             'of row projections or obligation lanes exists'),
    ('representatives', 'the family\'s representatives from the pinned family specification'),
    ('simulator', 'the certified simulator identity {showdown_commit, compiled_tree, checks, certified}'),
    ('engine', 'the tested engine identity {source_commit, source_clean, ported_digest, pool_sha256, '
               'move_table_sha256}'),
    ('artifacts.table_rows', 'mechanic_proof_verify.table_rows_sha256(keys): needs the keys\' row projections'),
    ('verdict', 'written only from the verdict mechanic_proof_verify derives; never by the builder'),
)
# The reducer-report projection's source bindings (mechanic_proof_verify "THE RECORD": "<closure path>@<sha256>"):
# one closure file per binding. live_python and oracle are fixed by the verifier (LIVE_ADAPTER_PATH,
# PROVEN_ORACLE_PATH); training_device and wire_fold are the entry module each reader identity names (ASSUMPTION:
# the training reader spans two files in READER_SOURCE_PATHS, and the verifier admits one path per binding).
SOURCE_BINDING_PATHS = {
    'training_device': 'gpu_engine/engine_device_observation.py',
    'wire_fold': 'gpu_engine/device_protocol_reference.py',
    'live_python': mpv.LIVE_ADAPTER_PATH,
    mpv.ORACLE_BINDING: mpv.PROVEN_ORACLE_PATH,
}
EXECUTION_KEYS = frozenset({'schema', 'public_run_id', 'backend', 'compiled', 'device_kind', 'compiled_functions',
                            'eager_step_calls', 'admissions', 'evidence_sha256'})
REPORT_KEYS = ('schema', 'passed', 'failures', 'capture_sha256', 'declaration_sha256', 'declared_blocks', 'cases',
               'counts')
REPORT_CASE_KEYS = ('case_id', 'added_by', 'lane_kind', 'blocks', 'facts', 'attempted', 'compared', 'joint_match')
CHANCE_PLAN_KEYS = frozenset({'step', 'event', 'role', 'coordinate', 'draw', 'bound', 'threshold', 'outcome'})

_HEX64 = re.compile(r'[0-9a-f]{64}')
_CODE_HEAD = re.compile(r'[A-Z][A-Z0-9_]*')
_REQUEST_PREFIX = '|request|'
_DECLARATION_PAYLOAD_KEYS = frozenset({'schema', 'observation_schema', 'training_schema', 'base', 'blocks'})
_STEP_RESULT_KEYS = frozenset({'step_id', 'joint', 'refusals', 'digests', 'masked', 'oracle_sha256'})


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical(value: Any) -> bytes:
    """Compact canonical JSON (sorted keys, ``,``/``:``, ASCII, finite): the bytes ``proof_capture``, the reducer,
    ``v5_contract._sha`` and ``v6_contract._canonical`` all hash."""
    return json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode('ascii')


def canonical_sha256(value: Any) -> str:
    return _sha256(_canonical(value))


# Digests no declaration may carry (review #10): zero, the digest of nothing, of ``null`` and of a typed "v5".
FORGED_DECLARATION_DIGESTS = frozenset({'0' * 64, _sha256(b''), _sha256(b'null'), _sha256(b'"v5"'), _sha256(b'v5'),
                                        _sha256(b'None')})


def _hex64(value: Any) -> bool:
    return type(value) is str and _HEX64.fullmatch(value) is not None


def comparison_key(*, contract_version, observer_side, own_request_sha256, owning_prefix_sha256,
                   table_selection_sha256) -> str:
    """The reducer's comparison key (``v6_reader_parity.comparison_key``; ``proof_capture.comparison_key``): exactly
    the verifier's recomputation (``mechanic_proof_verify.comparison_key``)."""
    return mpv.comparison_key(contract_version, observer_side, own_request_sha256, owning_prefix_sha256,
                              table_selection_sha256)


def _named(text: Any, default: str) -> str:
    """A refusal as the record's named code (``CODE`` or ``CODE:detail``)."""
    text = str(text)[:2000]
    head = text.partition(':')[0]
    return text if _CODE_HEAD.fullmatch(head) is not None else f'{default}:{text}'


def _bitmap_cells(value: str, field: str) -> frozenset:
    """The set cells of one record bitmap (``mechanic_proof_verify.mask_hex`` layout)."""
    data = bytes.fromhex(value)
    n = 1
    for d in mpv.FIELD_SHAPES[field]:
        n *= d
    return frozenset(i for i in range(n) if data[i // 8] & (0x80 >> (i % 8)))


def _fact_cells(field: str, rows: Any, columns: Any) -> frozenset:
    """The cells a reducer fact ``{field, rows, columns}`` requires (null rows or columns: all of them)."""
    shape = mpv.FIELD_SHAPES[field]
    rr = range(shape[0]) if rows is None else rows
    if len(shape) == 1:
        return frozenset(rr)
    cc = range(shape[1]) if columns is None else columns
    return frozenset(r * shape[1] + c for r in rr for c in cc)


def normalized_step(original: Any) -> int:
    """Review #12: the capture's initial boundary is step 0; capture step ``k`` is step ``k + 1``."""
    if original == 'initial':
        return 0
    if type(original) is int and original >= 0:
        return original + 1
    raise ValueError(f'a capture step is "initial" or an int >= 0, got {original!r}')


# ---- Refusals -----------------------------------------------------------------------------------------------------


class BuildInput(NamedTuple):
    """One separately authenticated input: its exact bytes and the sha256 an independent channel recorded for them."""
    name: str
    data: bytes
    sha256: str


class BuildRefused(ValueError):
    """A named refusal on the producing side (oracle construction)."""

    def __init__(self, code: str, detail: str):
        super().__init__(f'{code}: {detail}')
        self.code, self.detail = code, detail


class _Fatal(Exception):
    def __init__(self, refusals):
        super().__init__('; '.join(r['code'] for r in refusals))
        self.refusals = list(refusals)


def _refusal(code: str, detail: Any, **where) -> dict:
    out = {'code': code, 'detail': str(detail)[:2000]}
    if where:
        out['where'] = where
    return out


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


def _strict_json(data: bytes, name: str) -> Any:
    try:
        text = data.decode('utf-8')
    except UnicodeDecodeError:
        raise _Fatal([_refusal('INPUT_NOT_JSON', f'{name} is not UTF-8')]) from None
    try:
        return json.loads(text, object_pairs_hook=_pairs, parse_constant=_no_constant)
    except ValueError as exc:
        raise _Fatal([_refusal('INPUT_NOT_JSON', f'{name}: {exc}')]) from None


# ---- #11: the per-boundary status rule ----------------------------------------------------------------------------


def check_boundary(value: Any, where: str) -> dict:
    """The capture's per-boundary B2 record (``CAPTURE_MUST_RECORD[0]``), validated; raises ``ValueError``."""
    if type(value) is not dict or set(value) != set(BOUNDARY_KEYS):
        got = sorted(value) if type(value) is dict else type(value).__name__
        raise ValueError(f'{where}: boundary must hold exactly {list(BOUNDARY_KEYS)}, got {got}')
    if type(value['b2_compared_delta']) is not int or value['b2_compared_delta'] < 0:
        raise ValueError(f'{where}: b2_compared_delta must be an int >= 0')
    if type(value['state_equal']) is not bool:
        raise ValueError(f'{where}: state_equal must be a bool')
    if type(value['discrepancies']) is not list or any(type(d) is not str or not d for d in value['discrepancies']):
        raise ValueError(f'{where}: discrepancies must be a list of non-empty str')
    if type(value['allowlisted']) is not list:
        raise ValueError(f'{where}: allowlisted must be a list')
    for a in value['allowlisted']:
        if (type(a) is not dict or set(a) != {'difference', 'irrelevance_statement_sha256'}
                or type(a['difference']) is not str or not a['difference']
                or not _hex64(a['irrelevance_statement_sha256'])):
            raise ValueError(f'{where}: an allowlisted difference needs its difference text and the sha256 of its '
                             'independently reviewed irrelevance statement')
    refusal = value['refusal']
    if refusal is not None and (type(refusal) is not dict or set(refusal) != {'kind', 'error'}
                                or type(refusal['kind']) is not str
                                or _CODE_HEAD.fullmatch(refusal['kind']) is None
                                or type(refusal['error']) not in (str, int)):
        raise ValueError(f'{where}: refusal must be null or {{kind: CODE, error: str|int}}')
    if value['device_status'] is not None and value['device_status'] not in mpv.DEVICE_STATUSES:
        raise ValueError(f'{where}: device_status must be null or one of {mpv.DEVICE_STATUSES}')
    return value


def derive_boundary_status(boundary: Mapping, prior_refusal: tuple | None = None) -> tuple:
    """The five-step rule of review #11, over one validated boundary record. ``prior_refusal`` is
    ``(status, reason)`` of an earlier refused comparison on the same lane. Returns ``(status, reason)``; reason is
    None only for EXACT. ``device_status`` is never read: an unperformed comparison cannot become EXACT by inheritance.
    Raises ``ValueError`` for a comparison counted after a refusal (B2 stops comparing once it refuses)."""
    if boundary['state_equal'] is not True:
        return 'STATE_DIVERGED', 'state equality failed at this boundary'
    if boundary['discrepancies']:
        return 'MISMATCH', 'open discrepancies: ' + '; '.join(boundary['discrepancies'])
    refusal = boundary['refusal']
    if refusal is not None:
        status = B2_LIMIT if refusal['kind'] == B2_LIMIT else 'B2_REFUSED'
        return status, f'{refusal["kind"]}: {refusal["error"]}'
    if prior_refusal is not None:
        if boundary['b2_compared_delta'] != 0:
            raise ValueError('a B2 comparison is counted after the lane\'s comparison refused')
        return prior_refusal[0], f'not compared after {prior_refusal[1]}'
    if boundary['b2_compared_delta'] >= 1:
        return mpv.EXACT, None
    return 'NOT_COMPARED', 'no B2 comparison was performed at this boundary'


# ---- #8: the oracle -----------------------------------------------------------------------------------------------


def _exact_state_of(run_input: Mapping) -> bool:
    """The reviewed run input's ``exact_state`` feature mask: a bool that every reader's declared feature
    configuration repeats. Raises :class:`BuildRefused`."""
    masks = run_input.get('feature_masks') if isinstance(run_input, Mapping) else None
    if not isinstance(masks, Mapping) or type(masks.get('exact_state')) is not bool:
        raise BuildRefused('EXACT_STATE_UNDECLARED', 'the reviewed run input declares no boolean '
                                                     'feature_masks.exact_state')
    exact_state = masks['exact_state']
    readers = run_input.get('readers')
    if not isinstance(readers, Mapping) or set(readers) != set(READERS):
        raise BuildRefused('READER_CONFIGURATION', f'run input readers must be exactly {list(READERS)}')
    for name in READERS:
        declared = readers[name].get('feature_masks') if isinstance(readers[name], Mapping) else None
        if not isinstance(declared, Mapping) or declared.get('exact_state') is not exact_state:
            raise BuildRefused('EXACT_STATE_DISAGREES', f'reader {name} does not declare exact_state={exact_state}')
        if dict(declared) != dict(masks):
            raise BuildRefused('FEATURE_MASKS_DISAGREE', f'reader {name} declares feature masks other than the run\'s')
    return exact_state


def _binding_of(view: Any, oracle_module: Any) -> dict:
    plan = view.plan
    return {'oracle_schema': oracle_module.SCHEMA, 'identity': view.identity, 'groups': list(plan.groups),
            'exact_state': plan.exact_state, 'plan_sha256': plan.plan_sha256,
            'masks': {field: [list(mask.shape), _sha256(mask.tobytes())] for field, mask in plan.masks.items()},
            'whole_view_plan_sha256': None if view.whole_view_plan is None else view.whole_view_plan.plan_sha256}


def expected_oracle_binding(exact_state: bool) -> dict:
    """The binding of ``ExpectedView(T1_GROUPS, exact_state=exact_state)`` (imports the oracle lazily)."""
    from . import proof_oracle
    return _binding_of(proof_oracle.ExpectedView(proof_oracle.T1_GROUPS, exact_state=exact_state), proof_oracle)


def expected_oracle_mask(exact_state: bool) -> dict:
    """The actual expected mask of ``ExpectedView(T1_GROUPS, exact_state=exact_state)``'s plan as the record's five
    bitmaps (``mechanic_proof_verify.mask_hex``, row-major); a field the plan does not assert is all zero. Imports the
    oracle lazily. Raises ``ValueError`` when a plan mask's shape is not the verifier's field shape."""
    from . import proof_oracle
    plan = proof_oracle.ExpectedView(proof_oracle.T1_GROUPS, exact_state=exact_state).plan
    out = {}
    for field in mpv.COMPARED_FIELDS:
        shape = mpv.FIELD_SHAPES[field]
        mask = plan.masks.get(field)
        if mask is None:
            n = 1
            for d in shape:
                n *= d
            out[field] = mpv.mask_hex([False] * n)
            continue
        if tuple(mask.shape) != tuple(shape):
            raise ValueError(f'oracle plan mask {field} has shape {tuple(mask.shape)}, the verifier\'s field is '
                             f'{shape}')
        out[field] = mpv.mask_hex(bool(b) for b in mask.ravel().tolist())
    return out


class ObservedOracle:
    """The capture's oracle callable (``proof_capture.Recorder(oracle=...)``), constructed from the reviewed run input
    BEFORE any lane is observed. It answers through ``ExpectedView.answer`` and keeps, per answer, the consumed
    observer input that ``ExpectedView.__call__`` drops. ``identity`` is the inner oracle's (it names the plan
    digest), so the capture's ``source_bindings['oracle']`` binds the plan fixed here."""

    def __init__(self, run_input: Mapping):
        exact_state = _exact_state_of(run_input)
        from . import proof_oracle
        self._inner = proof_oracle.ExpectedView(proof_oracle.T1_GROUPS, exact_state=exact_state)
        self.identity = self._inner.identity
        self.binding = _binding_of(self._inner, proof_oracle)
        self.consumed = []

    def __call__(self, ctx):
        answer = self._inner.answer(ctx)
        self.consumed.append({'step_id': ctx['step_id'], 'plan_sha256': answer.plan.plan_sha256,
                              'consumed_sha256': answer.consumed_sha256})
        return {'fields': dict(answer.view['fields']), 'blocks': {}}

    def companion(self) -> dict:
        return {'schema': ORACLE_COMPANION_SCHEMA, 'binding': dict(self.binding), 'consumed': list(self.consumed)}

    def companion_bytes(self) -> bytes:
        return json.dumps(self.companion(), sort_keys=True, indent=1, ensure_ascii=True,
                          allow_nan=False).encode('ascii') + b'\n'


def construct_oracle(run_input: Mapping) -> ObservedOracle:
    """Review #8: the oracle of a run, from the reviewed run input alone."""
    return ObservedOracle(run_input)


# ---- #10: the declaration digest ----------------------------------------------------------------------------------


def declaration_digest(payload: Any, v5_base: Any) -> str:
    """The proof record's declaration digest: sha256 of the canonical bytes of the reviewed declaration payload
    (``V6Declaration(...).v6_payload()``), whose ``base`` must equal the reviewed current v5 base. The payload must be
    exactly the verifier's canonical payload (``mechanic_proof_verify.declaration_payload``: its schema constants, a
    base of exactly ``V5_BASE_KEYS`` over the v5 schemas, and block payloads of exactly ``DECLARATION_BLOCK_KEYS``), so
    the digest is the one ``mechanic_proof_verify.declaration_sha256`` re-derives. Raises ``ValueError``."""
    if type(payload) is not dict or set(payload) != _DECLARATION_PAYLOAD_KEYS:
        raise ValueError(f'the declaration payload must hold exactly {sorted(_DECLARATION_PAYLOAD_KEYS)}')
    if (type(v5_base) is not dict or set(v5_base) != set(mpv.V5_BASE_KEYS)
            or v5_base['observation_schema'] != mpv.V5_OBSERVATION_SCHEMA
            or v5_base['training_schema'] != mpv.V5_TRAINING_SCHEMA
            or not _hex64(v5_base['contract_descriptor_sha256'])):
        raise ValueError(f'the reviewed v5 base must be exactly {list(mpv.V5_BASE_KEYS)} over '
                         f'{mpv.V5_OBSERVATION_SCHEMA} / {mpv.V5_TRAINING_SCHEMA} with a hex64 descriptor digest')
    if payload['base'] != v5_base:
        raise ValueError('the declaration payload is not over the reviewed current v5 base')
    if type(payload['blocks']) is not list:
        raise ValueError('the declaration payload blocks must be a list')
    for i, block in enumerate(payload['blocks']):
        if type(block) is not dict or set(block) != set(mpv.DECLARATION_BLOCK_KEYS):
            raise ValueError(f'declaration block {i} must hold exactly {list(mpv.DECLARATION_BLOCK_KEYS)}')
        if type(block['name']) is not str or not block['name'] or type(block['version']) is not int \
                or block['version'] < 1:
            raise ValueError(f'declaration block {i} needs a non-empty name and an int version >= 1')
    if payload != mpv.declaration_payload(v5_base, payload['blocks']):
        raise ValueError('the declaration payload is not the canonical v6 declaration payload (schema '
                         f'{mpv.V6_DECLARATION_SCHEMA}, {mpv.OBSERVATION_SCHEMA_VERSION_V6}, '
                         f'{mpv.TRAINING_CONTRACT_SCHEMA_V6})')
    digest = mpv.declaration_sha256(v5_base, payload['blocks'])
    if digest != canonical_sha256(payload) or digest in FORGED_DECLARATION_DIGESTS:
        raise ValueError('a forged declaration digest')
    return digest


def declaration_block_keys(blocks: list) -> list:
    """The declared block keys ``<name>.v<version>`` (``mechanic_proof_verify._parse_declaration``)."""
    return [f'{b["name"]}.v{b["version"]}' for b in blocks]


# ---- The builder --------------------------------------------------------------------------------------------------


def _file_sha(root: Path, rel: str) -> str | None:
    path = root / rel
    return _sha256(path.read_bytes()) if path.is_file() else None


def _reader_source_sha256(root: Path, paths: tuple) -> str | None:
    """``proof_capture._source_sha256``: one file's sha256, or the canonical digest of ``{path: sha256}``."""
    digests = {}
    for rel in paths:
        digest = _file_sha(root, rel)
        if digest is None:
            return None
        digests[rel] = digest
    if len(digests) == 1:
        return next(iter(digests.values()))
    return _sha256(json.dumps(digests, sort_keys=True, separators=(',', ':'), allow_nan=False).encode())


def _request_digest(lines: Any) -> str | None:
    """sha256 of the canonical JSON of the last literal ``|request|`` line, or None without one."""
    if type(lines) is not list:
        return None
    requests = [line for line in lines if type(line) is str and line.startswith(_REQUEST_PREFIX)]
    if not requests:
        return None
    try:
        return canonical_sha256(json.loads(requests[-1][len(_REQUEST_PREFIX):]))
    except ValueError:
        return None


def _split_code(code: Any) -> dict:
    """A capture refusal code ``CODE`` or ``CODE:detail`` as the record's ``{kind, error}``."""
    text = str(code)
    head, _, rest = text.partition(':')
    if _CODE_HEAD.fullmatch(head) is None:
        return {'kind': 'CAPTURE_REFUSED', 'error': text[:2000]}
    return {'kind': head, 'error': rest.strip()[:2000] or head}


class _Builder:
    def __init__(self, mode: str, root: Path, inputs: Mapping):
        self.mode, self.root, self.inputs = mode, root, inputs
        self.docs, self.digests = {}, {}
        self.refusals = []                    # item-level named refusals (the package is still produced)
        self.capture_missing, self.reducer_missing = [], []

    # -- helpers ------------------------------------------------------------------------------------------------------
    def _missing_capture(self, field: str) -> None:
        if field not in self.capture_missing:
            self.capture_missing.append(field)

    def _missing_reducer(self, field: str) -> None:
        if field not in self.reducer_missing:
            self.reducer_missing.append(field)

    def _top(self) -> dict:
        capture = [{'field': f, 'record': d} for f, d in CAPTURE_MUST_RECORD if f in self.capture_missing]
        reducer = [{'field': f, 'record': d} for f, d in REDUCER_MUST_RECORD if f in self.reducer_missing]
        record = [{'field': f, 'record': d} for f, d in RECORD_MUST_SUPPLY]
        return {'capture_must_record': capture, 'reducer_must_record': reducer, 'record_must_supply': record}

    def refusal_report(self, refusals: list) -> dict:
        out = self._top()
        out.update({'schema': REFUSAL_SCHEMA, 'mode': self.mode, 'admission': ADMISSION,
                    'inputs': dict(self.digests), 'refusals': list(refusals),
                    'item_refusals': list(self.refusals)})
        return out

    # -- stages -------------------------------------------------------------------------------------------------------
    def authenticate(self) -> None:
        fatal = []
        if self.mode not in MODES:
            fatal.append(_refusal('MODE_UNKNOWN', f'mode {self.mode!r} is not one of {MODES}'))
        for name in INPUT_NAMES:
            given = self.inputs.get(name)
            if given is None:
                fatal.append(_refusal('INPUT_MISSING', f'{name} is required'))
                continue
            if type(given) is not BuildInput or type(given.data) is not bytes or not _hex64(given.sha256):
                fatal.append(_refusal('INPUT_MALFORMED', f'{name} must be a BuildInput of bytes and its recorded '
                                                         'sha256'))
                continue
            actual = _sha256(given.data)
            if actual != given.sha256:
                fatal.append(_refusal('INPUT_DIGEST_MISMATCH', f'{name}: bytes hash to {actual}, the independent '
                                                               f'record says {given.sha256}'))
                continue
            self.digests[name] = actual
        if fatal:
            raise _Fatal(fatal)
        for name in INPUT_NAMES:
            doc = _strict_json(self.inputs[name].data, name)
            if type(doc) is not dict or doc.get('schema') != INPUT_SCHEMAS[name]:
                fatal.append(_refusal('INPUT_SCHEMA', f'{name} must be a {INPUT_SCHEMAS[name]} object'))
            self.docs[name] = doc
        if fatal:
            raise _Fatal(fatal)

    def check_run_input(self) -> None:
        run = self.docs['run_input']
        need = ('scenario_identity', 'feature_masks', 'readers', 'declaration', 'v5_base', 'table_selection',
                'item_mapping_sha256', 'contract_version', 'live_python', 'required_events', 'case_plan', 'controls',
                'mixed_order', 'obligations')
        missing = [k for k in need if k not in run]
        if missing:
            raise _Fatal([_refusal('RUN_INPUT_INCOMPLETE', f'run input lacks {missing}')])
        try:
            self.exact_state = _exact_state_of(run)
        except BuildRefused as exc:
            raise _Fatal([_refusal(exc.code, exc.detail)]) from None
        sid = run['scenario_identity']
        if (type(sid) is not dict or not {'family', 'scenario', 'move', 'seed', 'steps', 'lanes'} <= set(sid)
                or type(sid['steps']) is not int or sid['steps'] < 1 or type(sid['lanes']) is not list
                or not sid['lanes']):
            raise _Fatal([_refusal('RUN_INPUT_INCOMPLETE', 'scenario_identity needs family, scenario, move, seed, '
                                                          'steps >= 1 and lanes')])
        lane_keys = {'lane', 'mechanic', 'branch', 'user_order', 'user_side', 'subject', 'lane_kind', 'teams_sha256',
                     'driver_sha256', 'force', 'execution_witness', 'chance_plan'}
        for i, lane in enumerate(sid['lanes']):
            if (type(lane) is not dict or set(lane) != lane_keys or lane['lane'] != i
                    or lane['user_side'] not in (0, 1) or lane['user_order'] not in mpv.USER_ORDERS
                    or lane['lane_kind'] not in mpv.LANE_KINDS or not _hex64(lane['teams_sha256'])
                    or not _hex64(lane['driver_sha256']) or type(lane['force']) is not dict
                    or type(lane['execution_witness']) is not dict
                    or set(lane['execution_witness']) != {'move', 'outcome'}
                    or type(lane['chance_plan']) is not list
                    or any(type(p) is not dict or set(p) != CHANCE_PLAN_KEYS for p in lane['chance_plan'])):
                raise _Fatal([_refusal('RUN_INPUT_INCOMPLETE', f'scenario lane {i} must hold exactly '
                                                              f'{sorted(lane_keys)}, in order, with a chance_plan of '
                                                              f'entries holding exactly {sorted(CHANCE_PLAN_KEYS)}')])
        if type(sid['scenario']) is not str or not sid['scenario'] or type(sid['seed']) is not str or not sid['seed']:
            raise _Fatal([_refusal('RUN_INPUT_INCOMPLETE',
                                   'scenario_identity scenario and seed must be non-empty str')])
        self.lanes = sid['lanes']
        self.scenario = sid['scenario']
        self.identity_sha256 = canonical_sha256(sid)
        # The record's scenario lane declarations (mechanic_proof_verify._LANE_DECL_KEYS) and the reviewed lane
        # identities derived from them exactly (mechanic_proof_verify.lane_identity_sha256). They are written on the
        # numerical and public lanes only after join_identities has joined both runs to these lanes.
        self.record_lanes = [{'lane': lane['lane'], 'mechanic': lane['mechanic'], 'branch': lane['branch'],
                              'user_order': lane['user_order'], 'subject': lane['subject'],
                              'lane_kind': lane['lane_kind'], 'teams_sha256': lane['teams_sha256'],
                              'driver_sha256': lane['driver_sha256'], 'force': lane['force'],
                              'chance_plan': lane['chance_plan']} for lane in self.lanes]
        self.lane_identity = {decl['lane']: mpv.lane_identity_sha256(self.scenario, sid['seed'], decl)
                              for decl in self.record_lanes}
        if type(run['table_selection']) is not dict or not run['table_selection']:
            raise _Fatal([_refusal('RUN_INPUT_INCOMPLETE', 'table_selection must be a non-empty object')])
        self.table_selection_sha256 = canonical_sha256(run['table_selection'])
        if not _hex64(run['item_mapping_sha256']):
            raise _Fatal([_refusal('RUN_INPUT_INCOMPLETE', 'item_mapping_sha256 must be 64 hex')])
        obligations = run['obligations']
        if type(obligations) is not dict or type(obligations.get('deferred')) is not list:
            raise _Fatal([_refusal('RUN_INPUT_INCOMPLETE', 'obligations.deferred must be a list')])
        names = [d.get('name') if type(d) is dict else None for d in obligations['deferred']]
        if any(type(n) is not str or not n for n in names) or len(set(names)) != len(names):
            raise _Fatal([_refusal('RUN_INPUT_INCOMPLETE', 'each deferred obligation names itself once ({name: str, '
                                                          '...}); numerical.deferred lists these names')])
        self.deferred = obligations['deferred']
        self.deferred_names = names

    def check_execution(self) -> None:
        execution = self.docs['execution']
        fatal = []
        if set(execution) != EXECUTION_KEYS:
            raise _Fatal([_refusal('EXECUTION_MALFORMED', f'execution evidence must hold exactly '
                                                          f'{sorted(EXECUTION_KEYS)}')])
        # The record's run ids are hex64 (mechanic_proof_verify._execution_runs, lane run_id); proof_capture accepts any
        # non-empty run id, so a producer must choose 64-hex ids. Never re-encoded here.
        for name, run_id in (('public', self.docs['ledger'].get('run_id')),
                             ('numerical', self.docs['numerical_run'].get('run_id'))):
            if not _hex64(run_id):
                fatal.append(_refusal('RUN_ID_NOT_HEX64', f'the {name} run id {run_id!r} is not 64 lowercase hex '
                                                          'digits, which the record format requires'))
        if execution['backend'] not in BACKENDS:
            fatal.append(_refusal('EXECUTION_BACKEND_UNKNOWN', f'backend {execution["backend"]!r} is not one of the '
                                                               f'closed identities {BACKENDS}'))
        if (type(execution['compiled']) is not bool or not _hex64(execution['evidence_sha256'])
                or type(execution['device_kind']) is not str or not execution['device_kind'].strip()
                or type(execution['compiled_functions']) is not int or execution['compiled_functions'] < 0
                or type(execution['eager_step_calls']) is not int or execution['eager_step_calls'] < 0
                or type(execution['admissions']) is not list):
            fatal.append(_refusal('EXECUTION_MALFORMED', 'compiled must be a bool, evidence_sha256 64 hex, device_kind '
                                                         'a non-empty str, compiled_functions and eager_step_calls '
                                                         'ints >= 0 and admissions a list'))
        elif execution['compiled'] and (execution['compiled_functions'] < 1 or execution['eager_step_calls'] != 0):
            fatal.append(_refusal('EXECUTION_INCONSISTENT', 'an eager run labelled compiled: a compiled sweep has at '
                                                            'least one compiled step function and no eager step call'))
        if execution['public_run_id'] != self.docs['ledger'].get('run_id'):
            fatal.append(_refusal('EXECUTION_NOT_THIS_RUN', 'the execution evidence names another public run'))
        if self.mode == FINAL:
            if execution['backend'] != 'gpu' or execution['compiled'] is not True:
                fatal.append(_refusal('FINAL_REQUIRES_COMPILED_GPU',
                                      f'a final package needs authenticated evidence of a compiled run on GPU, got '
                                      f'backend {execution["backend"]!r} compiled={execution["compiled"]!r}'))
            if self.deferred:
                fatal.append(_refusal('FINAL_WITH_OUTSTANDING_OBLIGATIONS',
                                      f'{len(self.deferred)} deferred obligation(s) remain; a final record may have '
                                      'none (each must become a re-proof obligation first)'))
        if fatal:
            raise _Fatal(fatal)
        self.public_mode = mpv.COMPILED if execution['compiled'] else 'eager'
        self.backend = execution['backend']

    def check_sources(self) -> None:
        fatal = []
        try:
            closure = mpv.source_closure(self.root)
        except mpv.SourceClosureRefused as exc:
            raise _Fatal([_refusal('SOURCE_CLOSURE_MISSING', str(exc))]) from None
        for rel in EXTRA_REQUIRED_SOURCES:
            if not (self.root / rel).is_file():
                fatal.append(_refusal('SOURCE_CLOSURE_MISSING', f'required file {rel} is missing from the tree'))
        additional = {}
        for pattern in EXTRA_REQUIRED_PATTERNS:
            found = sorted(p for p in self.root.glob(pattern) if p.is_file())
            if not found:
                fatal.append(_refusal('SOURCE_CLOSURE_MISSING', f'no file matches the required pattern {pattern}'))
            for p in found:
                additional[p.relative_to(self.root).as_posix()] = _sha256(p.read_bytes())
        if fatal:
            raise _Fatal(fatal)
        try:
            self.sources = {rel: mpv.source_digest(self.root, rel) for rel in closure}
        except mpv.MechanicProofRefused as exc:
            raise _Fatal([_refusal('SOURCE_DIGEST', str(exc))]) from None
        for rel in EXTRA_REQUIRED_SOURCES:
            additional[rel] = _file_sha(self.root, rel)
        self.additional_sources = dict(sorted(additional.items()))
        # The execution's admission fragments (record ``execution.admissions``): ported closure files, by digest. The
        # verifier requires at least one.
        admissions = self.docs['execution']['admissions']
        if not admissions:
            fatal.append(_refusal('EXECUTION_ADMISSIONS_MISSING', 'the execution evidence names no admission fragment '
                                                                  '(gpu_engine/ported/*.json); the record needs one'))
        self.admissions = []
        for fragment in admissions:
            if (type(fragment) is not str or re.fullmatch(r'gpu_engine/ported/[A-Za-z0-9_\-]+\.json', fragment) is None
                    or fragment not in self.sources):
                fatal.append(_refusal('ADMISSION_NOT_IN_CLOSURE', f'admission {fragment!r} is not a '
                                                                  'gpu_engine/ported/*.json closure file of this tree'))
            elif any(a['fragment'] == fragment for a in self.admissions):
                fatal.append(_refusal('EXECUTION_MALFORMED', f'admission {fragment} is listed twice'))
            else:
                self.admissions.append({'fragment': fragment, 'sha256': self.sources[fragment]})
        # The reducer-report projection's source bindings: one closure file each, by its closure digest.
        self.report_source_bindings = {}
        for name, rel in SOURCE_BINDING_PATHS.items():
            if rel not in self.sources:
                fatal.append(_refusal('SOURCE_BINDING_NOT_IN_CLOSURE', f'source binding {name}: {rel} is not a '
                                                                       'closure file of this tree'))
                continue
            self.report_source_bindings[name] = f'{rel}@{self.sources[rel]}'
        self.harness = {'name': mpv.HARNESS_NAME, 'version': mpv.HARNESS_VERSION,
                        'policy_sha256': self.sources.get(mpv.HARNESS_POLICY_PATH),
                        'contract_sha256': self.sources.get(mpv.HARNESS_CONTRACT_PATH)}
        capture = self.docs['capture']
        producer = capture.get('producer')
        if type(producer) is not dict or producer.get('source_sha256') != self.sources.get(PRODUCER_SOURCE):
            fatal.append(_refusal('SOURCE_MISMATCH', f'the capture producer source is not {PRODUCER_SOURCE} of this '
                                                     'tree'))
        identities = capture.get('reader_identities')
        bindings = capture.get('source_bindings')
        for name in READERS:
            ident = identities.get(name) if type(identities) is dict else None
            expected = _reader_source_sha256(self.root, READER_SOURCE_PATHS[name])
            if type(ident) is not dict or expected is None or ident.get('source_sha256') != expected:
                fatal.append(_refusal('SOURCE_MISMATCH', f'reader {name}: its recorded source is not this tree\'s '
                                                         f'{list(READER_SOURCE_PATHS[name])}'))
            elif type(bindings) is not dict or bindings.get(name) != ident.get('identity'):
                fatal.append(_refusal('SOURCE_MISMATCH', f'reader {name}: source_bindings differ from its identity'))
        if fatal:
            raise _Fatal(fatal)

    def check_capture_bindings(self) -> None:
        run, ledger, report = self.docs['run_input'], self.docs['ledger'], self.docs['reducer_report']
        capture_sha = self.digests['capture']
        fatal = []
        if ledger.get('capture_sha256') != capture_sha:
            fatal.append(_refusal('CAPTURE_DIGEST_MISMATCH', 'the ledger names another capture.json'))
        if report.get('capture_sha256') != capture_sha:
            fatal.append(_refusal('CAPTURE_DIGEST_MISMATCH', 'the reducer report reduced another capture.json'))
        if (ledger.get('table_selection') != run['table_selection']
                or ledger.get('table_selection_sha256') != self.table_selection_sha256):
            fatal.append(_refusal('TABLE_SELECTION_MISMATCH', 'the capture table selection is not the run input\'s'))
        if ledger.get('contract_version') != run['contract_version']:
            fatal.append(_refusal('CONTRACT_VERSION_MISMATCH', 'the capture contract version is not the run input\'s'))
        if report.get('source_bindings') != self.docs['capture'].get('source_bindings'):
            fatal.append(_refusal('REDUCER_BINDINGS', 'the report\'s source bindings are not the capture\'s'))
        steps = self.docs['capture'].get('steps')
        if type(steps) is not list or not steps:
            fatal.append(_refusal('CAPTURE_MALFORMED', 'capture.json records no step'))
        if fatal:
            raise _Fatal(fatal)

    def check_declaration(self) -> None:
        run, capture, report = self.docs['run_input'], self.docs['capture'], self.docs['reducer_report']
        decl = run['declaration']
        if type(decl) is not dict or set(decl) != {'blocks', 'payload'} or type(decl['blocks']) is not list:
            raise _Fatal([_refusal('DECLARATION_MALFORMED', 'run input declaration must be {blocks, payload}')])
        try:
            digest = declaration_digest(decl['payload'], run['v5_base'])
        except ValueError as exc:
            raise _Fatal([_refusal('DECLARATION_MALFORMED', str(exc))]) from None
        fatal = []
        if declaration_block_keys(decl['payload']['blocks']) != decl['blocks']:
            fatal.append(_refusal('DECLARATION_MISMATCH', 'the declared block keys are not the payload blocks\' '
                                                          '<name>.v<version>'))
        if capture.get('declaration_blocks') != decl['blocks'] or report.get('declared_blocks') != decl['blocks']:
            fatal.append(_refusal('DECLARATION_MISMATCH', 'capture or reducer declare other blocks than the run'))
        if not decl['blocks']:
            if capture.get('declaration_sha256') is not None or report.get('declaration_sha256') is not None:
                fatal.append(_refusal('DECLARATION_MISMATCH', 'no declared blocks: capture and reducer carry '
                                                              'declaration_sha256=null'))
        elif capture.get('declaration_sha256') != digest or report.get('declaration_sha256') != digest:
            fatal.append(_refusal('DECLARATION_MISMATCH', 'capture or reducer declaration digest is not the validated '
                                                          'declaration\'s actual digest'))
        if fatal:
            raise _Fatal(fatal)
        self.declaration_sha256 = digest
        # The record's declaration section: the v5 base and the block payloads, from which the verifier re-derives
        # the digest (ruling 10).
        self.declaration_record = {'base': dict(decl['payload']['base']), 'blocks': list(decl['payload']['blocks'])}

    def check_oracle(self) -> None:
        companion = self.docs['oracle_companion']
        if set(companion) != {'schema', 'binding', 'consumed'} or type(companion['consumed']) is not list:
            raise _Fatal([_refusal('ORACLE_COMPANION_MALFORMED', 'companion must hold exactly schema, binding, '
                                                                 'consumed')])
        try:
            expected = expected_oracle_binding(self.exact_state)
            self.oracle_mask = expected_oracle_mask(self.exact_state)
        except ImportError as exc:
            raise _Fatal([_refusal('ORACLE_UNAVAILABLE', f'gpu_engine.proof_oracle does not import: {exc}')]) from None
        except ValueError as exc:
            raise _Fatal([_refusal('ORACLE_MASK_SHAPE', str(exc))]) from None
        # The oracle answers no v6 block (ObservedOracle returns blocks {}): the actual expected blocks are none.
        self.oracle_blocks = []
        self.oracle_mask_sha256 = mpv.oracle_mask_sha256(self.oracle_mask, self.oracle_blocks)
        fatal = []
        given = companion['binding'] if type(companion['binding']) is dict else {}
        if companion['binding'] != expected:
            differing = sorted(k for k in set(expected) | set(given) if given.get(k) != expected.get(k))
            fatal.append(_refusal('ORACLE_BINDING_MISMATCH', f'the companion binding is not that of '
                                                             f'ExpectedView(T1_GROUPS, exact_state='
                                                             f'{self.exact_state}): differing {differing}'))
        if self.docs['capture'].get('source_bindings', {}).get('oracle') != expected['identity']:
            fatal.append(_refusal('ORACLE_IDENTITY_MISMATCH', 'the capture bound another oracle identity'))
        consumed = {}
        for entry in companion['consumed']:
            if (type(entry) is not dict or set(entry) != {'step_id', 'plan_sha256', 'consumed_sha256'}
                    or type(entry['step_id']) is not str or not _hex64(entry['consumed_sha256'])
                    or entry['step_id'] in consumed):
                fatal.append(_refusal('ORACLE_COMPANION_MALFORMED', f'consumed entry {entry!r}'))
                continue
            consumed[entry['step_id']] = entry
        if fatal:
            raise _Fatal(fatal)
        self.oracle_binding = expected
        self.consumed = consumed

    def build_ledger(self) -> None:
        ledger, capture = self.docs['ledger'], self.docs['capture']
        accounting = ledger.get('accounting')
        entries = ledger.get('entries')
        if type(accounting) is not dict or type(accounting.get('lanes')) is not dict or type(entries) is not list:
            raise _Fatal([_refusal('LEDGER_MALFORMED', 'the ledger needs accounting.lanes and entries')])
        fatal = []
        lane_of_key = {}
        for lane_key, info in accounting['lanes'].items():
            identity = info.get('identity') if type(info) is dict else None
            if type(identity) is not dict:
                fatal.append(_refusal('LEDGER_MALFORMED', f'lane {lane_key} carries no identity'))
                continue
            lane_of_key[lane_key] = identity.get('lane')
        wanted = {f'{ledger.get("run_id")}:{self.scenario}:{lane["lane"]}': lane['lane'] for lane in self.lanes}
        if lane_of_key != wanted:
            fatal.append(_refusal('LANE_SET_MISMATCH', f'the capture lanes {sorted(lane_of_key)} are not the '
                                                       f'reviewed scenario lanes {sorted(wanted)}'))
        if fatal:
            raise _Fatal(fatal)
        rows, seen = [], set()
        steps_meta = capture['steps']
        for index, e in enumerate(entries):
            at = f'ledger.entries[{index}]'
            if (type(e) is not dict or e.get('kind') not in ENTRY_KINDS or e.get('lane_key') not in lane_of_key
                    or e.get('observer') not in (0, 1)):
                fatal.append(_refusal('LEDGER_MALFORMED', f'{at} is not a capture entry of a reviewed lane'))
                continue
            try:
                norm = normalized_step(e.get('step'))
            except ValueError as exc:
                fatal.append(_refusal('LEDGER_MALFORMED', f'{at}: {exc}'))
                continue
            if e.get('step_id') != f'{e["lane_key"]}:{e["step"]}:{e["observer"]}':
                fatal.append(_refusal('LEDGER_STEP_ID', f'{at}: step id {e.get("step_id")!r} is not its address'))
                continue
            lane = lane_of_key[e['lane_key']]
            address = (lane, e['observer'], norm)
            if address in seen:
                fatal.append(_refusal('LEDGER_DUPLICATE_BOUNDARY', f'{at}: lane {lane} observer {e["observer"]} '
                                                                   f'step {norm} appears twice'))
                continue
            seen.add(address)
            row = {'step': norm, 'original_step': e['step'], 'raw_capture_index': index, 'step_id': e['step_id'],
                   'lane': lane, 'observer': e['observer'], 'kind': e['kind'], 'entry': e, 'view_index': None,
                   'metadata': None}
            if e['kind'] == 'VIEW':
                vi = e.get('view_index')
                if type(vi) is not int or not 0 <= vi < len(steps_meta):
                    fatal.append(_refusal('VIEW_INDEX_MISMATCH', f'{at}: view_index {vi!r} is not a capture step'))
                    continue
                meta = steps_meta[vi].get('metadata') if type(steps_meta[vi]) is dict else None
                if type(meta) is not dict or meta.get('step_id') != e['step_id'] \
                        or meta.get('owner_side') != e['observer']:
                    fatal.append(_refusal('VIEW_INDEX_MISMATCH', f'{at}: capture step {vi} is another view'))
                    continue
                row['view_index'], row['metadata'] = vi, meta
            rows.append(row)
        if fatal:
            raise _Fatal(fatal)
        by_lane_observer = {}
        for row in rows:
            by_lane_observer.setdefault((row['lane'], row['observer']), []).append(row['step'])
        for lane in self.lanes:
            steps = {o: by_lane_observer.get((lane['lane'], o), []) for o in (0, 1)}
            for o in (0, 1):
                if steps[o] != list(range(len(steps[o]))) or not steps[o]:
                    fatal.append(_refusal('LEDGER_GAP', f'lane {lane["lane"]} observer {o}: normalised steps '
                                                        f'{steps[o]} are not 0..n in order (no boundary may be lost '
                                                        'or compressed out)'))
            if steps[0] != steps[1]:
                fatal.append(_refusal('LEDGER_OBSERVER_ASYMMETRY', f'lane {lane["lane"]}: the observers have '
                                                                   'different boundaries'))
        kinds = dict(Counter(e['kind'] for e in entries))
        codes = dict(Counter(e.get('code') for e in entries if e['kind'] == 'REFUSED'))
        if accounting.get('entry_kinds') != kinds or accounting.get('refusal_codes') != codes:
            fatal.append(_refusal('LEDGER_ACCOUNTING', 'the ledger accounting does not count its own entries'))
        if accounting.get('views') != len(steps_meta) or len(steps_meta) != sum(r['kind'] == 'VIEW' for r in rows):
            fatal.append(_refusal('LEDGER_ACCOUNTING', 'capture steps, ledger VIEW entries and accounting.views '
                                                       'differ'))
        if fatal:
            raise _Fatal(fatal)
        self.rows = rows
        self.row_at = {(r['lane'], r['observer'], r['step']): r for r in rows}
        self.lane_of_key = lane_of_key
        self.key_of_lane = {v: k for k, v in lane_of_key.items()}

    def join_identities(self) -> None:
        accounting = self.docs['ledger']['accounting']['lanes']
        numerical = self.docs['numerical_run']
        sid = self.docs['run_input']['scenario_identity']
        fatal = []
        for lane in self.lanes:
            info = accounting[self.key_of_lane[lane['lane']]]
            identity = info['identity']
            for field in ('driver_sha256', 'force_sha256'):
                if field not in identity:
                    self._missing_capture(f'ledger.accounting.lanes[].identity.{field}')
            if 'driver_sha256' not in identity or 'force_sha256' not in identity:
                fatal.append(_refusal('CAPTURE_IDENTITY_INCOMPLETE', f'lane {lane["lane"]}: the capture identity '
                                                                     'lacks the driver and force-plan digests'))
                continue
            got = (identity.get('scenario'), identity.get('teams_sha256'), identity.get('driver_sha256'),
                   identity.get('force_sha256'), identity.get('move'), info.get('lane_kind'))
            want = (self.scenario, lane['teams_sha256'], lane['driver_sha256'], canonical_sha256(lane['force']),
                    sid['move'], lane['lane_kind'])
            if got != want:
                fatal.append(_refusal('SCENARIO_IDENTITY_MISMATCH', f'capture lane {lane["lane"]} is not the reviewed '
                                                                    'lane (team, driver, force plan, move or kind)'))
            closed = info.get('closed') or {}
            if closed.get('reason') == 'STEPS_EXHAUSTED' and info.get('steps_executed') != sid['steps']:
                self.refusals.append(_refusal('EARLY_EXHAUSTION', f'lane {lane["lane"]} closed STEPS_EXHAUSTED after '
                                                                  f'{info.get("steps_executed")} of {sid["steps"]} '
                                                                  'steps without a witnessed terminal',
                                              lane=lane['lane']))
        if numerical.get('scenario_identity_sha256') != self.identity_sha256:
            fatal.append(_refusal('SCENARIO_IDENTITY_MISMATCH', 'the numerical run names another scenario identity'))
        if numerical.get('step_domain') != 'normalized':
            fatal.append(_refusal('NUMERICAL_STEP_DOMAIN', 'the numerical run must use the normalised step domain'))
        nlanes = numerical.get('lanes')
        if type(nlanes) is not list or [n.get('lane') if type(n) is dict else None for n in nlanes] \
                != [lane['lane'] for lane in self.lanes]:
            fatal.append(_refusal('SCENARIO_IDENTITY_MISMATCH', 'the numerical lanes are not the reviewed lanes'))
        else:
            for lane, n in zip(self.lanes, nlanes):
                ident = n.get('identity')
                want = {'teams_sha256': lane['teams_sha256'], 'driver_sha256': lane['driver_sha256'],
                        'force_sha256': canonical_sha256(lane['force'])}
                if ident != want:
                    fatal.append(_refusal('SCENARIO_IDENTITY_MISMATCH', f'numerical lane {lane["lane"]} is not the '
                                                                        'reviewed lane (team, driver or force plan)'))
        if self.docs['ledger'].get('run_id') == numerical.get('run_id'):
            fatal.append(_refusal('RUNS_NOT_SEPARATE', 'the numerical and public runs carry one run id'))
        if fatal:
            raise _Fatal(fatal)

    def check_live_python(self) -> None:
        run, ledger = self.docs['run_input'], self.docs['ledger']
        live = run['live_python']
        need = {'label_vocabulary', 'label_vocabulary_sha256', 'source_census', 'category_vocabulary_sha256'}
        if type(live) is not dict or set(live) != need:
            raise _Fatal([_refusal('LIVE_PYTHON_INPUTS_UNDECLARED', f'run input live_python must hold {sorted(need)}')])
        label, census = live['label_vocabulary'], live['source_census']
        fatal = []
        if (type(label) is not dict or set(label) != {'source_binding_sha256', 'moves', 'species_variants'}
                or type(census) is not dict
                or set(census) != {'source_hash', 'format_id', 'generation', 'source_ordered_variants'}):
            raise _Fatal([_refusal('LIVE_PYTHON_INPUTS_UNDECLARED', 'label vocabulary or source census malformed')])
        if canonical_sha256(label) != live['label_vocabulary_sha256']:
            fatal.append(_refusal('LIVE_PYTHON_INPUT_MISMATCH', 'the label vocabulary digest is not its payload\'s'))
        if canonical_sha256(census) != label['source_binding_sha256'] or census['generation'] != 3:
            fatal.append(_refusal('LIVE_PYTHON_INPUT_MISMATCH', 'the label vocabulary is not bound to this Gen 3 '
                                                                'source census'))
        rows = census['source_ordered_variants']
        axis = label['species_variants']
        if (type(rows) is not list or type(axis) is not list or len(rows) != len(axis)
                or any(type(r) is not list or len(r) != 2 or type(r[1]) is not list for r in rows)
                or any(type(a) is not list or len(a) != 2 for a in axis)
                or [r[0] for r in rows] != [a[0] for a in axis]
                or [len(r[1]) for r in rows] != [a[1] for a in axis]):
            fatal.append(_refusal('LIVE_PYTHON_INPUT_MISMATCH', 'the label species axis is not the source\'s ordered '
                                                                'variant identities (order or count)'))
        category = live['category_vocabulary_sha256']
        if not _hex64(category):
            fatal.append(_refusal('LIVE_PYTHON_INPUTS_UNDECLARED', 'category vocabulary sha256 must be 64 hex'))
        if fatal:
            raise _Fatal(fatal)
        self.vocabularies_sha256 = canonical_sha256({'label_vocabulary_sha256': live['label_vocabulary_sha256'],
                                                     'category_vocabulary_sha256': category})
        backends = ledger.get('live_backends')
        self.live = {'label_vocabulary_sha256': live['label_vocabulary_sha256'],
                     'category_vocabulary_sha256': category, 'backends': None, 'addresses_verified': False}
        if backends is None:
            self._missing_capture('ledger.live_backends')
            self.refusals.append(_refusal('LIVE_PYTHON_ADDRESS_UNRECORDED', 'the capture records no live-Python '
                                                                            'backend streams, owners or category '
                                                                            'digests'))
            return
        streams = {}
        for b in backends if type(backends) is list else [None]:
            if (type(b) is not dict or set(b) != {'lane_key', 'observer', 'stream', 'owner', 'category_vocab_sha256'}
                    or b['lane_key'] not in self.lane_of_key or b['observer'] not in (0, 1)
                    or type(b['stream']) is not int or b['stream'] < 0):
                raise _Fatal([_refusal('LIVE_PYTHON_INPUT_MISMATCH', f'live backend record {b!r} is malformed')])
            if b['owner'] != b['observer']:
                fatal.append(_refusal('LIVE_PYTHON_INPUT_MISMATCH', f'{b["lane_key"]} observer {b["observer"]}: '
                                                                    f'backend owner {b["owner"]}'))
            if b['category_vocab_sha256'] != category:
                fatal.append(_refusal('LIVE_PYTHON_INPUT_MISMATCH', f'{b["lane_key"]}: backend category vocabulary '
                                                                    'differs from the run\'s'))
            key = (self.lane_of_key[b['lane_key']], b['observer'])
            if key in streams or b['stream'] in streams.values():
                fatal.append(_refusal('LIVE_PYTHON_INPUT_MISMATCH', f'stream {b["stream"]} or backend {key} repeats'))
            streams[key] = b['stream']
        if set(streams) != {(lane['lane'], o) for lane in self.lanes for o in (0, 1)}:
            fatal.append(_refusal('LIVE_PYTHON_INPUT_MISMATCH', 'not exactly one live backend per lane and observer'))
        frames = {}
        for row in self.rows:
            if row['kind'] != 'VIEW':
                continue
            entry = row['entry']
            if 'live_address' not in entry:
                self._missing_capture('ledger.entries[VIEW].live_address')
                self.refusals.append(_refusal('LIVE_PYTHON_ADDRESS_UNRECORDED', 'no DecisionAddress recorded',
                                              lane=row['lane'], observer=row['observer'], step=row['step']))
                continue
            address = entry['live_address']
            if address is None:
                continue
            key = (row['lane'], row['observer'])
            expected_frame = frames.get(key, 0)
            if (type(address) is not dict or set(address) != {'stream', 'frame', 'owner'}
                    or address['stream'] != streams.get(key) or address['owner'] != row['observer']
                    or address['frame'] != expected_frame):
                fatal.append(_refusal('LIVE_PYTHON_INPUT_MISMATCH', f'lane {row["lane"]} observer {row["observer"]} '
                                                                    f'step {row["step"]}: DecisionAddress {address!r} '
                                                                    f'is not (stream {streams.get(key)}, frame '
                                                                    f'{expected_frame}, owner {row["observer"]})'))
            frames[key] = expected_frame + 1
            row['decision_frame'] = address['frame'] if type(address) is dict else None
        if fatal:
            raise _Fatal(fatal)
        self.live['backends'] = [{'lane': k[0], 'observer': k[1], 'stream': s} for k, s in sorted(streams.items())]
        self.live['addresses_verified'] = not any(r['code'] == 'LIVE_PYTHON_ADDRESS_UNRECORDED'
                                                  for r in self.refusals)

    def check_reducer(self) -> None:
        report = self.docs['reducer_report']
        steps_meta = self.docs['capture']['steps']
        counts = report.get('counts')
        missing = [k for k in REPORT_KEYS if k not in report]
        if (missing or type(counts) is not dict or type(report['cases']) is not list
                or type(report['passed']) is not bool or type(report['failures']) is not list
                or type(report['declared_blocks']) is not list):
            raise _Fatal([_refusal('REDUCER_MALFORMED', f'the report needs {list(REPORT_KEYS)} (missing {missing}), '
                                                        'with cases, failures and declared_blocks lists and passed a '
                                                        'bool')])
        projected = []
        for c in report['cases']:
            if type(c) is not dict or not set(REPORT_CASE_KEYS) <= set(c) or type(c['facts']) is not list \
                    or any(type(f) is not dict or set(f) != {'name', 'field', 'rows', 'columns'}
                           or f['field'] not in mpv.FIELD_SHAPES
                           or any(v is not None and (type(v) is not list or any(type(i) is not int for i in v))
                                  for v in (f['rows'], f['columns'])) for f in c['facts']) \
                    or type(c['blocks']) is not list:
                raise _Fatal([_refusal('REDUCER_MALFORMED',
                                       f'report case {c!r} must hold {list(REPORT_CASE_KEYS)} with a blocks list and '
                                       'facts of exactly {name, field, rows: null|[int], columns: null|[int]}')])
            projected.append({k: c[k] for k in REPORT_CASE_KEYS})
        # The bound reducer-report projection (record three_reader.report). Every value is copied from the real
        # report except source_bindings, which name each producer's closure file by digest (the real report names
        # identities; check_sources checked those identities against these files).
        self.report_projection = {'schema': report['schema'], 'passed': report['passed'],
                                  'failures': list(report['failures']), 'capture_sha256': report['capture_sha256'],
                                  'declaration_sha256': report['declaration_sha256'],
                                  'declared_blocks': list(report['declared_blocks']),
                                  'source_bindings': dict(self.report_source_bindings), 'cases': projected}
        self.report_cases = {c['case_id']: c for c in projected}
        get = lambda k: counts.get(k, 0)  # noqa: E731
        fatal = []
        if get('attempted') != len(steps_meta) or get('attempted') != get('metadata_refused') + get('refused') \
                + get('compared'):
            fatal.append(_refusal('REDUCER_ACCOUNTING', f'the reducer counts {counts} do not account for the '
                                                        f'{len(steps_meta)} capture steps'))
        refused_views = sum(1 for r in self.rows if r['kind'] == 'VIEW'
                            and (r['entry'].get('reader_refusals') or r['entry'].get('oracle_refusal')))
        if refused_views > get('refused') + get('metadata_refused'):
            fatal.append(_refusal('REDUCER_ACCOUNTING', f'{refused_views} views carry a capture refusal, the reducer '
                                                        f'refused {get("refused") + get("metadata_refused")}'))
        self.registered = {c.get('case_id') for c in report['cases'] if type(c) is dict}
        results = report.get('step_results')
        self.step_results = None
        if results is None:
            self._missing_reducer('report.step_results')
        else:
            by_id = {}
            for r in results if type(results) is list else [None]:
                if (type(r) is not dict or set(r) != _STEP_RESULT_KEYS or type(r['joint']) is not bool
                        or r['step_id'] in by_id or type(r['refusals']) is not list
                        or type(r['digests']) is not dict or set(r['digests']) != set(READERS)
                        or type(r['masked']) is not dict or set(r['masked']) != set(READERS)):
                    raise _Fatal([_refusal('REDUCER_MALFORMED', f'step result {r!r} is malformed')])
                by_id[r['step_id']] = r
            if set(by_id) != {s['metadata']['step_id'] for s in steps_meta}:
                fatal.append(_refusal('REDUCER_ACCOUNTING', 'the per-step results are not exactly the capture steps'))
            self.step_results = by_id
        if fatal:
            raise _Fatal(fatal)
        for c in report['cases']:
            if type(c) is dict and c.get('case_id') in B07_CASES and c.get('joint_match', 0) < 1:
                self.b07_open = True

    # -- extraction ---------------------------------------------------------------------------------------------------
    def execution_witnesses(self) -> dict:
        """Per lane: the first normalised step whose protocol witnesses show the lane's user executing the reviewed
        move with the reviewed outcome, and the actual first mover there (both observers' entries carry one step's
        witnesses; observer 0's are read)."""
        out = {}
        for lane in self.lanes:
            rule = lane['execution_witness']
            found = None
            for step in range(0, 1 + max(r['step'] for r in self.rows if r['lane'] == lane['lane'])):
                row = self.row_at.get((lane['lane'], 0, step))
                if row is None:
                    continue
                for use in row['entry'].get('witnesses') or []:
                    if (type(use) is dict and use.get('user_side') == lane['user_side']
                            and use.get('move') == rule['move']
                            and all(use.get(flag) == value for flag, value in rule['outcome'].items())):
                        found = {'lane': lane['lane'], 'step': step, 'move': rule['move'],
                                 'user_side': lane['user_side'], 'first_mover': row['entry'].get('first_mover'),
                                 'outcome': dict(rule['outcome'])}
                        break
                if found:
                    break
            if found is None:
                self.refusals.append(_refusal('BRANCH_NOT_OBSERVED', f'lane {lane["lane"]}: the reviewed execution '
                                                                     f'witness {rule!r} is never observed',
                                              lane=lane['lane']))
            else:
                expected = lane['user_side'] if lane['user_order'] == 'first' else 1 - lane['user_side']
                if found['first_mover'] != expected:
                    self.refusals.append(_refusal('ORDER_NOT_OBSERVED', f'lane {lane["lane"]} declares user order '
                                                                        f'{lane["user_order"]}, the actual first '
                                                                        f'mover is {found["first_mover"]}',
                                                  lane=lane['lane'], step=found['step']))
                    found['order_observed'] = False
                else:
                    found['order_observed'] = True
            out[lane['lane']] = found
        return out

    def numerical(self) -> tuple:
        numerical, run = self.docs['numerical_run'], self.docs['run_input']
        steps = run['scenario_identity']['steps']
        lane_keys = {'lane', 'identity', 'terminal', 'executed', 'branch_witnesses', 'effect_witnesses', 'requests',
                     'comparisons', 'chance', 'unmapped_state', 'flags'}
        chance_keys = {'step', 'event', 'role', 'coordinate', 'draw', 'threshold', 'witnessed'}
        record_lanes, chance_witnesses = [], []
        by_lane = {}
        for n in numerical['lanes']:
            if set(n) != lane_keys or type(n['chance']) is not list or type(n['comparisons']) is not list:
                raise _Fatal([_refusal('NUMERICAL_MALFORMED', f'numerical lane {n.get("lane")} must hold exactly '
                                                              f'{sorted(lane_keys)}')])
            chance = []
            for c in n['chance']:
                if type(c) is not dict or set(c) != chance_keys or type(c['step']) is not int:
                    raise _Fatal([_refusal('NUMERICAL_MALFORMED', f'lane {n["lane"]}: chance entries hold exactly '
                                                                  f'{sorted(chance_keys)}')])
                chance.append(c)
                chance_witnesses.append(dict(c, lane=n['lane']))
            for comp in n['comparisons']:
                if type(comp) is not dict or type(comp.get('step')) is not int or not 0 <= comp['step'] <= steps:
                    self.refusals.append(_refusal('NUMERICAL_STEP_OUTSIDE_DOMAIN', f'comparison {comp!r} is not a '
                                                                                   'normalised step of the scenario',
                                                  lane=n['lane']))
            by_lane[n['lane']] = chance
            # V7: the record's chance entries keep their normalised step (the verifier joins each to the lane's pinned
            # chance contract by (step, coordinate)).
            record_lanes.append({'scenario': self.scenario, 'lane': n['lane'],
                                 'run_id': numerical['run_id'], 'identity_sha256': self.lane_identity[n['lane']],
                                 'terminal': n['terminal'],
                                 'executed': n['executed'], 'branch_witnesses': n['branch_witnesses'],
                                 'effect_witnesses': n['effect_witnesses'],
                                 'requests': n['requests'], 'comparisons': n['comparisons'],
                                 'chance': [{k: c[k] for k in ('step', 'event', 'role', 'coordinate', 'draw',
                                                               'threshold', 'witnessed')} for c in chance],
                                 'unmapped_state': n['unmapped_state'], 'flags': n['flags']})
        plans = {lane['lane']: {(p['step'], p['coordinate']): p for p in lane['chance_plan']} for lane in self.lanes}
        for req in run['required_events']:
            if (type(req) is not dict or set(req) != {'lane', 'step', 'event', 'role', 'coordinate', 'outcome'}
                    or req['outcome'] not in ('below', 'at_or_above', 'no_draw') or req['lane'] not in by_lane):
                raise _Fatal([_refusal('RUN_INPUT_INCOMPLETE', f'required event {req!r} is malformed')])
            where = dict(lane=req['lane'], step=req['step'], event=req['event'])
            # The reviewed required event must be the lane's pinned chance contract entry (record scenarios lane
            # chance_plan): the same roll, and draw/no-draw and outcome agreeing.
            p = plans[req['lane']].get((req['step'], req['coordinate']))
            want = {'below': 'success', 'at_or_above': 'failure', 'no_draw': None}[req['outcome']]
            if (p is None or (p['event'], p['role']) != (req['event'], req['role'])
                    or (p['draw'] is None) != (req['outcome'] == 'no_draw') or p['outcome'] != want):
                raise _Fatal([_refusal('CHANCE_PLAN_DISAGREES', f'required event {req!r} is not the lane\'s pinned '
                                                                'chance contract entry')])
            hits = [c for c in by_lane[req['lane']] if (c['step'], c['event'], c['role'], c['coordinate'])
                    == (req['step'], req['event'], req['role'], req['coordinate'])]
            if req['outcome'] == 'no_draw':
                if hits:
                    self.refusals.append(_refusal('UNEXPECTED_DRAW', 'a draw the scenario contract forbids', **where))
                continue
            if len(hits) != 1:
                self.refusals.append(_refusal('REQUIRED_EVENT_OMITTED', f'{len(hits)} matching chance entries, '
                                                                        'exactly one required', **where))
                continue
            c = hits[0]
            if c['witnessed'] is not True:
                self.refusals.append(_refusal('CHANCE_UNWITNESSED', 'the required roll was not witnessed', **where))
            if type(c['threshold']) is not int or type(c['draw']) is not int:
                self.refusals.append(_refusal('THRESHOLD_INCONSISTENT', 'a required roll needs an int draw and '
                                                                        'threshold', **where))
            elif (c['draw'] < c['threshold']) != (req['outcome'] == 'below'):
                self.refusals.append(_refusal('THRESHOLD_INCONSISTENT', f'draw {c["draw"]} against threshold '
                                                                        f'{c["threshold"]} is not '
                                                                        f'{req["outcome"]}', **where))
        if type(numerical.get('requirements')) is not list or type(numerical.get('mutations')) is not list:
            raise _Fatal([_refusal('NUMERICAL_MALFORMED', 'requirements and mutations must be lists')])
        section = {'lanes': record_lanes, 'requirements': numerical['requirements'],
                   'deferred': list(self.deferred_names), 'mutations': numerical['mutations']}
        return section, chance_witnesses

    def public(self, executions: dict) -> tuple:
        """Record views per lane and observer, the step ledger and the state/exposure witnesses."""
        run = self.docs['run_input']
        lanes_out, ledger_rows, state, exposure = [], [], [], []
        statuses = {}
        for lane in self.lanes:
            prior = None
            for step in range(len([r for r in self.rows if r['lane'] == lane['lane'] and r['observer'] == 0])):
                pair = [self.row_at[(lane['lane'], o, step)] for o in (0, 1)]
                records = [r['entry'].get('boundary') for r in pair]
                if any(rec is None for rec in records):
                    self._missing_capture('ledger.entries[].boundary')
                    statuses[(lane['lane'], step)] = None
                    continue
                try:
                    records = [check_boundary(rec, f'lane {lane["lane"]} step {step}') for rec in records]
                except ValueError as exc:
                    raise _Fatal([_refusal('BOUNDARY_MALFORMED', str(exc))]) from None
                if records[0] != records[1]:
                    raise _Fatal([_refusal('BOUNDARY_OBSERVER_DISAGREES', f'lane {lane["lane"]} step {step}: B2 is '
                                                                          'joint, one boundary record is attached '
                                                                          'to both observers')])
                try:
                    status, reason = derive_boundary_status(records[0], prior)
                except ValueError as exc:
                    raise _Fatal([_refusal('BOUNDARY_INCONSISTENT', f'lane {lane["lane"]} step {step}: {exc}')]) \
                        from None
                if status in ('B2_REFUSED', B2_LIMIT) and prior is None:
                    prior = (status, reason)
                statuses[(lane['lane'], step)] = (status, reason, records[0])
        self.compared_at = set()
        for lane in self.lanes:
            exec_step = (executions.get(lane['lane']) or {}).get('step')
            subject = lane['subject']
            if exec_step is not None and type(subject) is dict and subject.get('role') == 'holder':
                # V6: a holder lane must show its holder executing; the builder's reviewed execution witness covers only
                # the lane's mechanic, so it has no source for the holder's execution.
                self.refusals.append(_refusal('HOLDER_EXECUTION_UNWITNESSED', 'no reviewed witness rule observes the '
                                                                              'holder subject executing',
                                              lane=lane['lane']))
            observers = {}
            for o, name in enumerate(OBSERVERS):
                views = []
                for row in [r for r in self.rows if r['lane'] == lane['lane'] and r['observer'] == o]:
                    e = row['entry']
                    derived = statuses.get((lane['lane'], row['step']))
                    refusal = None
                    if row['kind'] == 'REFUSED':
                        refusal = _split_code(e.get('code'))
                    elif row['kind'] == 'VIEW' and e.get('reader_refusals'):
                        refusal = {'kind': 'READER_REFUSED',
                                   'error': json.dumps(e['reader_refusals'], sort_keys=True)[:2000]}
                    if derived is None:
                        status, reason, record = 'NOT_COMPARED', 'CAPTURE_LACKS_BOUNDARY_STATUS', None
                        self.refusals.append(_refusal('CAPTURE_LACKS_BOUNDARY_STATUS',
                                                      'the capture ledger has no per-boundary B2 record for this view',
                                                      lane=lane['lane'], observer=o, step=row['step']))
                        if refusal is None:
                            refusal = {'kind': 'CAPTURE_LACKS_BOUNDARY_STATUS',
                                       'error': 'no per-boundary status recorded'}
                        state_equal = False          # an unrecorded state comparison is never equal
                    else:
                        status, reason, record = derived
                        state_equal = record['state_equal']
                    boundary = {'VIEW': 'initial' if row['step'] == 0 else 'request', 'WAIT': 'wait',
                                'TERMINAL': 'terminal',
                                'REFUSED': 'initial' if row['step'] == 0 else 'request'}[row['kind']]
                    if row['kind'] == 'VIEW':
                        request = row['metadata'].get('own_request_sha256')
                    elif row['kind'] == 'TERMINAL':
                        request = None
                    else:
                        request = _request_digest(e.get('request_lines'))
                    compared = (row['kind'] == 'VIEW' and status == mpv.EXACT and refusal is None)
                    if compared:
                        self.compared_at.add((lane['lane'], o, row['step']))
                    # The view's owning-prefix and hidden-state digests: the capture step's metadata for a VIEW, the
                    # ledger entry's forward fields otherwise (CAPTURE_MUST_RECORD); never synthesised.
                    source = row['metadata'] if row['kind'] == 'VIEW' else e
                    digests = {}
                    for field in ('owning_prefix_sha256', 'hidden_state_sha256'):
                        value = source.get(field)
                        if not _hex64(value):
                            if row['kind'] != 'VIEW':
                                self._missing_capture(f'ledger.entries[non-VIEW].{field}')
                            self.refusals.append(_refusal('CAPTURE_LACKS_VIEW_DIGEST', f'no {field} recorded for this '
                                                                                       'view', lane=lane['lane'],
                                                          observer=o, step=row['step']))
                            value = None
                        digests[field] = value
                    at_execution = row['step'] == exec_step
                    views.append({'step': row['step'],
                                  'capture_step': None if row['original_step'] == 'initial' else row['original_step'],
                                  'capture_step_id': row['step_id'], 'raw_index': row['raw_capture_index'],
                                  'boundary': boundary, 'request_sha256': request,
                                  'owning_prefix_sha256': digests['owning_prefix_sha256'],
                                  'hidden_state_sha256': digests['hidden_state_sha256'],
                                  'first_mover': e.get('first_mover'),
                                  'observed_branch': lane['branch'] if at_execution else None,
                                  'execution_witnesses': [dict(lane['mechanic'])] if at_execution else [],
                                  'status': status, 'state_equal': state_equal, 'compared': compared,
                                  'differences': list(record['discrepancies']) if record else [],
                                  'refusal': refusal})
                    ledger_rows.append({'step': row['step'], 'original_step': row['original_step'],
                                        'raw_capture_index': row['raw_capture_index'], 'step_id': row['step_id'],
                                        'lane': lane['lane'], 'observer': o, 'kind': row['kind'],
                                        'view_index': row['view_index'],
                                        'decision_frame': row.get('decision_frame'),
                                        'status': status, 'status_reason': reason,
                                        'allowlisted': list(record['allowlisted']) if record else [],
                                        'device_status_audit': record['device_status'] if record else None})
                    state.append({'lane': lane['lane'], 'observer': o, 'step': row['step'],
                                  'state_equal': state_equal, 'recorded': record is not None})
                    exposure.append({'lane': lane['lane'], 'observer': o, 'step': row['step'], 'kind': row['kind'],
                                     'line_kinds': list(e.get('line_kinds') or []),
                                     'requests': len([x for x in e.get('request_lines') or []
                                                      if type(x) is str and x.startswith(_REQUEST_PREFIX)]),
                                     'replaced': bool(e.get('replaced'))})
                observers[name] = views
            lanes_out.append({'scenario': self.scenario, 'lane': lane['lane'], 'run_id': self.docs['ledger']['run_id'],
                              'identity_sha256': self.lane_identity[lane['lane']], 'observers': observers})
        mixed = []
        for group in run['mixed_order']:
            if (type(group) is not dict or set(group) != {'step', 'lanes'} or type(group['step']) is not int
                    or group['step'] < 1 or type(group['lanes']) is not list or not group['lanes']
                    or any(type(j) is not int or not 0 <= j < len(self.lanes) for j in group['lanes'])
                    or len(set(group['lanes'])) != len(group['lanes'])):
                raise _Fatal([_refusal('RUN_INPUT_INCOMPLETE', f'mixed-order group {group!r} is malformed')])
            movers, ok = set(), True
            for j in group['lanes']:
                row = self.row_at.get((j, 0, group['step']))
                if row is None or row['kind'] != 'VIEW' or self.lanes[j]['lane_kind'] != mpv.RANDOM_ORDER:
                    ok = False
                    continue
                movers.add(row['entry'].get('first_mover'))
            if not ok or movers != {0, 1}:
                self.refusals.append(_refusal('MIXED_ORDER_NOT_OBSERVED', f'group {group!r}: actual first movers '
                                                                          f'{sorted(map(str, movers))} in one '
                                                                          'random-order step, both 0 and 1 required'))
                continue
            mixed.append({'scenario': self.scenario, 'step': group['step'], 'lanes': list(group['lanes'])})
        return lanes_out, mixed, ledger_rows, state, exposure

    def _view_key(self, row) -> str:
        """The comparison key of a VIEW row exactly as the verifier recomputes it from the record (V4): the record's
        contract version and table selection (the run input's), the observer's side, and the view's own request and
        owning-prefix digests. The capture's own metadata and key must agree with it (checked in :meth:`cases`)."""
        meta = row['metadata']
        return comparison_key(contract_version=self.docs['run_input']['contract_version'],
                              observer_side=row['observer'], own_request_sha256=meta.get('own_request_sha256'),
                              owning_prefix_sha256=meta.get('owning_prefix_sha256'),
                              table_selection_sha256=self.table_selection_sha256)

    def controls(self) -> tuple:
        run = self.docs['run_input']
        out, witnesses = [], []
        for c in run['controls']:
            if type(c) is not dict or set(c) != {'observer', 'lanes', 'step'} or c['observer'] not in OBSERVERS \
                    or type(c['lanes']) is not list or len(c['lanes']) != 2 or type(c['step']) is not int \
                    or any(type(j) is not int for j in c['lanes']):
                raise _Fatal([_refusal('RUN_INPUT_INCOMPLETE', f'control {c!r} is malformed')])
            o = OBSERVERS.index(c['observer'])
            rows = [self.row_at.get((j, o, c['step'])) for j in c['lanes']]
            where = dict(observer=c['observer'], lanes=list(c['lanes']), step=c['step'])
            if any(r is None or r['kind'] != 'VIEW' or r['entry'].get('reader_refusals')
                   or (r['lane'], o, r['step']) not in self.compared_at for r in rows):
                self.refusals.append(_refusal('CONTROL_INCOMPLETE', 'a control lane has no compared, unrefused VIEW at '
                                                                    'the named step', **where))
                continue
            keys = [self._view_key(r) for r in rows]
            hidden = [r['metadata'].get('hidden_state_sha256') for r in rows]
            if self.step_results is None:
                self.refusals.append(_refusal('CONTROL_INCOMPLETE', 'no per-step reducer digests (report.step_results)',
                                              **where))
                continue
            results = [self.step_results.get(r['step_id']) for r in rows]
            views = []
            for result in results:
                digests = set((result or {}).get('digests', {}).values())
                views.append(digests.pop() if len(digests) == 1 and None not in digests else None)
            if keys[0] != keys[1] or hidden[0] == hidden[1] or None in views or views[0] != views[1]:
                self.refusals.append(_refusal('CONTROL_INCOMPLETE', 'a control needs equal public inputs, different '
                                                                    'hidden states and one identical view on both '
                                                                    'lanes', **where))
                continue
            out.append({'observer': c['observer'], 'lanes': [[self.scenario, j] for j in c['lanes']],
                        'steps': [c['step'], c['step']],
                        'public_input_sha256': keys, 'hidden_state_sha256': hidden, 'view_sha256': views})
            witnesses.append(dict(where, step_ids=[r['step_id'] for r in rows]))
        return out, witnesses

    def cases(self, executions: dict) -> tuple:
        run = self.docs['run_input']
        plan = run['case_plan']
        plan_ids, addresses = set(), set()
        for p in plan:
            keys = {'reducer_case_id', 'lane', 'observer', 'step', 'keys', 'oracle_groups', 'whole_view'}
            if (type(p) is not dict or set(p) != keys or p['observer'] not in OBSERVERS or type(p['lane']) is not int
                    or type(p['step']) is not int or type(p['keys']) is not list
                    or type(p['oracle_groups']) is not list or type(p['whole_view']) is not bool):
                raise _Fatal([_refusal('RUN_INPUT_INCOMPLETE', f'case plan entry {p!r} is malformed')])
            # V5: one case per (capture, scenario, lane, normalised step, observer) address.
            address = (p['lane'], p['observer'], p['step'])
            if address in addresses:
                raise _Fatal([_refusal('CASE_ADDRESS_REPEATS', f'case plan names lane {p["lane"]} {p["observer"]} step '
                                                               f'{p["step"]} twice; a step has one case address')])
            addresses.add(address)
            if p['whole_view'] is not False and p['reducer_case_id'] not in B07_CASES:
                raise _Fatal([_refusal('PARTIAL_T1_NOT_WHOLE_VIEW', f'case {p["reducer_case_id"]}: a targeted T1 case '
                                                                    'is never whole-view (B07) evidence')])
            if p['whole_view'] is True and list(p['oracle_groups']) == list(self.oracle_binding['groups']):
                raise _Fatal([_refusal('PARTIAL_T1_NOT_WHOLE_VIEW', 'the seven T1 groups do not cover the whole '
                                                                    'view')])
            plan_ids.add(p['reducer_case_id'])
        named = set()
        for s in self.docs['capture']['steps']:
            named |= set(s['metadata'].get('case_ids') or [])
        post_hoc = sorted(named - plan_ids)
        if post_hoc:
            raise _Fatal([_refusal('POST_HOC_CASE', f'capture steps name cases {post_hoc} that the reviewed case '
                                                    'plan does not declare')])
        out, provenance = [], []
        family = run['scenario_identity']['family']
        for p in plan:
            where = dict(case=p['reducer_case_id'], lane=p['lane'], observer=p['observer'], step=p['step'])
            if p['reducer_case_id'] not in self.registered:
                self.refusals.append(_refusal('CASE_NOT_REGISTERED', 'the reducer report registers no such case',
                                              **where))
                continue
            if list(p['oracle_groups']) != list(self.oracle_binding['groups']):
                self.refusals.append(_refusal('CASE_GROUPS_DIFFER_FROM_PLAN', 'a case declares the groups of the '
                                                                              'oracle plan fixed before observation',
                                              **where))
                continue
            registered = self.report_cases[p['reducer_case_id']]
            lane_kind = self.lanes[p['lane']]['lane_kind'] if 0 <= p['lane'] < len(self.lanes) else None
            if registered['lane_kind'] != lane_kind:
                self.refusals.append(_refusal('CASE_LANE_KIND_MISMATCH',
                                              f'the reducer case is a {registered["lane_kind"]} case; the lane is '
                                              f'{lane_kind}', **where))
                continue
            # The case's address is a step of the capture ledger (row_at is built from ledger.entries) that the
            # public section records as a compared, unrefused reader view (mechanic_proof_verify._parse_three_reader).
            row = self.row_at.get((p['lane'], OBSERVERS.index(p['observer']), p['step']))
            if row is None or row['kind'] != 'VIEW':
                self.refusals.append(_refusal('CASE_STEP_NOT_A_VIEW', 'the case step is not a VIEW of that lane and '
                                                                      'observer', **where))
                continue
            if (p['lane'], OBSERVERS.index(p['observer']), p['step']) not in self.compared_at:
                self.refusals.append(_refusal('CASE_STEP_NOT_COMPARED', 'the case step is not a compared, unrefused '
                                                                        'reader view (status EXACT, no refusal)',
                                              **where))
                continue
            # The reducer's coverage rule: every fact of the named reducer case is asserted by the actual mask and
            # every block it needs is an oracle block.
            uncovered = [f['name'] for f in registered['facts']
                         if not _fact_cells(f['field'], f['rows'], f['columns'])
                         <= _bitmap_cells(self.oracle_mask[f['field']], f['field'])]
            if uncovered or not set(registered['blocks']) <= set(self.oracle_blocks):
                self.refusals.append(_refusal('CASE_NOT_COVERED_BY_MASK',
                                              f'facts {uncovered} or blocks {list(registered["blocks"])} of the '
                                              'reducer case are not asserted by the oracle plan', **where))
                continue
            meta, entry = row['metadata'], row['entry']
            if p['reducer_case_id'] not in (meta.get('case_ids') or []):
                self.refusals.append(_refusal('CASE_NOT_IN_CAPTURE_STEP', 'the capture step does not name the case',
                                              **where))
                continue
            key = self._view_key(row)
            if meta.get('table_selection_sha256') != self.table_selection_sha256 \
                    or meta.get('contract_version') != run['contract_version'] or entry.get('comparison_key') != key:
                self.refusals.append(_refusal('READER_INPUT_KEY_MISMATCH', 'the step key is not bound to the run\'s '
                                                                           'table selection and contract', **where))
                continue
            inputs = meta.get('reader_input_keys') or {}
            wrong = [r for r in READERS if inputs.get(r) != key]
            if wrong:
                self.refusals.append(_refusal('READER_INPUT_KEY_MISMATCH', f'readers {wrong} consumed another input '
                                                                           'than the step\'s five fields', **where))
                continue
            exec_step = (executions.get(p['lane']) or {}).get('step')
            if exec_step is None or p['step'] < exec_step:
                self.refusals.append(_refusal('CASE_BEFORE_EXECUTION', f'the lane executes at step {exec_step}; a case '
                                                                       'before it witnesses nothing', **where))
                continue
            if self.step_results is None:
                self.refusals.append(_refusal('REDUCER_LACKS_PER_STEP_RESULTS', 'no per-step reducer result for the '
                                                                                'case step', **where))
                continue
            result = self.step_results[row['step_id']]
            oracle_refusal = entry.get('oracle_refusal')
            if oracle_refusal is None and result['oracle_sha256'] is None:
                self.refusals.append(_refusal('ORACLE_OUTPUT_MISSING', 'neither an oracle answer nor a named oracle '
                                                                       'refusal; never reconstructed', **where))
                continue
            if oracle_refusal is not None and result['oracle_sha256'] is not None:
                raise _Fatal([_refusal('ORACLE_OUTPUT_CONFLICT', f'step {row["step_id"]}: an oracle answer and an '
                                                                 'oracle refusal')])
            # Only the targeted T1 plan reaches here: a whole-view entry is refused above (PARTIAL_T1_NOT_WHOLE_VIEW or
            # CASE_GROUPS_DIFFER_FROM_PLAN), so the actual mask is the T1 plan's mask and the plan digest its digest.
            plan_sha = self.oracle_binding['plan_sha256']
            consumed = self.consumed.get(row['step_id'])
            if oracle_refusal is None and (consumed is None or consumed['plan_sha256'] != plan_sha):
                self.refusals.append(_refusal('ORACLE_CONSUMED_INPUT_MISSING', 'the companion holds no consumed '
                                                                               'observer input under the plan',
                                              **where))
                continue
            # The record's case declaration (mechanic_proof_verify._DECLARATION_KEYS): its address names the bound
            # public capture (artifacts.public_capture, the ledger digest), the lane's observed execution step and the
            # real reducer case id.
            declaration = {'family': family, 'keys': p['keys'], 'capture_sha256': self.digests['ledger'],
                           'scenario': self.scenario, 'lane': p['lane'], 'observer': p['observer'], 'step': p['step'],
                           'execution_step': exec_step, 'oracle_groups': list(p['oracle_groups']),
                           'whole_view': p['whole_view'], 'reducer_case_ids': [p['reducer_case_id']]}
            case_id = f'{p["reducer_case_id"]}@{p["lane"]}:{p["observer"]}:{p["step"]}'
            out.append({'case_id': case_id, 'declaration': declaration,
                        'declaration_sha256': mpv.case_declaration_sha256(declaration),
                        'mask': dict(self.oracle_mask), 'oracle_blocks': list(self.oracle_blocks),
                        'oracle_mask_sha256': self.oracle_mask_sha256,
                        'oracle_plan_sha256': plan_sha,
                        'oracle_consumed_sha256': None if consumed is None else consumed['consumed_sha256'],
                        'inputs': {r: inputs[r] for r in READERS},
                        'full': {r: result['digests'][r] for r in READERS},
                        'masked': {r: result['masked'][r] for r in READERS},
                        'oracle_sha256': result['oracle_sha256'],
                        'oracle_refusal': None if oracle_refusal is None else _named(oracle_refusal, 'ORACLE_REFUSED'),
                        'differences': [f'{x.get("source")}: {x.get("reason")}' for x in result['refusals']
                                        if type(x) is dict]})
            provenance.append(dict(where, case_id=case_id, step_id=row['step_id'],
                                   raw_capture_index=row['raw_capture_index'], view_index=row['view_index'],
                                   consumed_sha256=None if consumed is None else consumed['consumed_sha256']))
        foreign = sorted(set(self.consumed) - {r['step_id'] for r in self.rows if r['kind'] == 'VIEW'})
        if foreign:
            raise _Fatal([_refusal('ORACLE_COMPANION_FOREIGN_STEP', f'consumed inputs for steps {foreign} that are '
                                                                    'no VIEW of this capture')])
        return out, provenance

    # -- assembly -----------------------------------------------------------------------------------------------------
    def run(self) -> dict:
        try:
            self.authenticate()
            self.check_run_input()
            self.check_execution()
            self.check_sources()
            self.check_capture_bindings()
            self.check_declaration()
            self.check_oracle()
            self.build_ledger()
            self.join_identities()
            self.check_live_python()
            self.b07_open = False
            self.check_reducer()
            executions = self.execution_witnesses()
            numerical, chance = self.numerical()
            lanes, mixed, ledger_rows, state, exposure = self.public(executions)
            controls, control_witnesses = self.controls()
            cases, provenance = self.cases(executions)
        except _Fatal as fatal:
            return self.refusal_report(fatal.refusals)
        # A record field without a source is a named refusal, never a default (RECORD_MUST_SUPPLY, at the TOP).
        for field, _ in RECORD_MUST_SUPPLY:
            self.refusals.append(_refusal('RECORD_FIELD_UNSOURCED', f'record field {field} has no producer; the '
                                                                    'builder does not fill it in', field=field))
        if self.mode == FINAL and (self.refusals or self.capture_missing or self.reducer_missing):
            return self.refusal_report([_refusal('FINAL_INCOMPLETE', 'a final package needs every item verified')])
        run, report = self.docs['run_input'], self.docs['reducer_report']
        sid = run['scenario_identity']
        execution = self.docs['execution']
        bindings = {'declaration_sha256': self.declaration_sha256, 'vocabularies_sha256': self.vocabularies_sha256,
                    'item_mapping_sha256': run['item_mapping_sha256'],
                    'feature_masks_sha256': canonical_sha256(run['feature_masks']),
                    'table_selection_sha256': self.table_selection_sha256}
        scenarios = [{'name': self.scenario, 'seed': sid['seed'], 'steps': sid['steps'], 'legs': list(mpv.LEGS),
                      'lanes': [dict(decl) for decl in self.record_lanes]}]
        # The execution certificate is the authenticated execution evidence itself: its digest is the bound
        # artifacts.public_execution (mechanic_proof_verify._check_joins).
        certificate = {'platform': execution['backend'], 'compiled': execution['compiled'],
                       'device_kind': execution['device_kind'], 'compiled_functions': execution['compiled_functions'],
                       'eager_step_calls': execution['eager_step_calls'],
                       'execution_sha256': self.digests['execution']}
        out = self._top()
        out.update({
            'schema': PACKAGE_SCHEMA, 'mode': self.mode, 'admission': ADMISSION,
            'complete': not (self.refusals or self.capture_missing or self.reducer_missing),
            'inputs': dict(self.digests),
            'scenario_identity': {'family': sid['family'], 'scenario': self.scenario,
                                  'sha256': self.identity_sha256,
                                  'numerical_run_id': self.docs['numerical_run'].get('run_id'),
                                  'public_run_id': self.docs['ledger'].get('run_id')},
            'step_ledger': ledger_rows,
            'witnesses': {'branch': [e for e in executions.values() if e is not None], 'chance': chance,
                          'mutation': list(numerical['mutations']), 'state': state, 'control': control_witnesses,
                          'exposure': exposure},
            'oracle': {'binding': self.oracle_binding, 'constructed_from': 'run_input.feature_masks.exact_state',
                       'consumed_inputs': len(self.consumed)},
            'live_python': self.live,
            'declaration': {'blocks': list(run['declaration']['blocks']), 'sha256': self.declaration_sha256,
                            'capture_and_reducer_digest': self.docs['capture'].get('declaration_sha256')},
            'reducer': {'schema': report.get('schema'), 'passed': report['passed'],
                        'failures': list(report.get('failures') or []), 'counts': report['counts'],
                        'refusals': list(report.get('refusals') or []), 'b07_whole_view_open': self.b07_open,
                        'case_provenance': provenance},
            'deferred_obligations': list(self.deferred),
            'additional_required_sources': self.additional_sources,
            # The record sections in the amended verifier's format. Omitted (RECORD_MUST_SUPPLY): family_table_sha256,
            # keys, representatives, simulator, engine, artifacts.table_rows, verdict; schema, mode and family are the
            # record writer's (RECORD_SCHEMA; the package mode; scenario_identity.family).
            'record_sections': {
                'harness': dict(self.harness),
                'sources': dict(sorted(self.sources.items())),
                # artifacts.reducer_report is the digest of the bound report projection (== three_reader.report_sha256);
                # the raw report bytes' digest is inputs.reducer_report.
                'artifacts': {'numerical_capture': self.digests['numerical_run'],
                              'public_capture': self.digests['ledger'],
                              'public_execution': self.digests['execution'],
                              'reader_capture': self.digests['capture'],
                              'reducer_input': self.digests['capture'],
                              'reducer_report': mpv.report_sha256(self.report_projection),
                              'oracle_output': self.digests['oracle_companion']},
                'execution': {'numerical_run_id': self.docs['numerical_run']['run_id'],
                              'public_run_id': self.docs['ledger']['run_id'],
                              'scenario_set_sha256': mpv.scenario_set_sha256(scenarios),
                              'admissions': [dict(a) for a in self.admissions]},
                'declaration': {'base': dict(self.declaration_record['base']),
                                'blocks': list(self.declaration_record['blocks'])},
                'scenarios': scenarios,
                'numerical': numerical,
                'public': {'mode': self.public_mode, 'backend': self.backend,
                           'contract_version': run['contract_version'], 'execution': certificate,
                           'table_selection_sha256': self.table_selection_sha256,
                           'declaration_sha256': self.declaration_sha256, 'lanes': lanes, 'controls': controls,
                           'mixed_order': mixed},
                'three_reader': {'capture_version': self.docs['capture']['schema'],
                                 'reducer_version': report['schema'],
                                 'report_sha256': mpv.report_sha256(self.report_projection),
                                 'report': self.report_projection, 'bindings': bindings,
                                 'cases': cases},
            },
            'refusals': list(self.refusals),
        })
        return out


def build_package(*, mode: str, root: str | Path, run_input: BuildInput, numerical_run: BuildInput,
                  capture: BuildInput, ledger: BuildInput, reducer_report: BuildInput, oracle_companion: BuildInput,
                  execution: BuildInput) -> dict:
    """Build one evidence package, or a refusal report (``schema`` tells which). ``root`` is the source tree whose
    closure is bound. Never raises for data; never sets a verdict."""
    inputs = {'run_input': run_input, 'numerical_run': numerical_run, 'capture': capture, 'ledger': ledger,
              'reducer_report': reducer_report, 'oracle_companion': oracle_companion, 'execution': execution}
    return _Builder(mode, Path(root), inputs).run()


def dump_package(package: Mapping) -> bytes:
    """The package or refusal report as bytes, keeping key order (what the capture/reducer must record stays at the
    TOP). ASCII, one-space indent, no NaN."""
    return json.dumps(package, indent=1, ensure_ascii=True, allow_nan=False).encode('ascii') + b'\n'
