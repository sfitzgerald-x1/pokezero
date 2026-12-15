"""Literal-route lower W adapter, per-owner ingestion ledger, and boundary request reconciliation.

Replaces the collapsing feed in `gpu_engine/device_protocol_reference.py:104-125` for the literal route
without fabricating a production `ActorContract` or `JaxBackend`:
- `lower_game(factory, *, owner_side, stream_id, battle_id)` and `LowerReference`: flushes
  `JaxRecordedAdapter.feed` at EVERY `|request|` line and before terminal controls, validates every
  request packet and owner via `live_protocol_actor._packet` and `v4_encoder.parse_own_requests`,
  checks held Destiny Bond transactions (`deferred_activation`) before requests and terminals,
  consumes canonical `|win|`/`|tie|` outside the public feature fold, retains the final carry, and
  enforces post-terminal lifecycle rules and sticky refusal (mirroring `live_protocol_actor.py:674-725`).
- `OwnerIngestLedger` and `row_ingest(...)`: cumulative per-owner ingestion ledger matching the frozen
  `a2_schema.py` `readers.<R>.ingest` spec (`prefix_sha256`, `lines`, `requests`, `request_positions`,
  `source='captured_stream'`), reusable for W, P, and the projected captured stream reference.
- `ledger_record(...)`: boundary-level reconciliation of each owner's captured stream chunk and reader
  ingestion ledgers against independently captured boundary request state (recording `request_source`,
  explicit `absent_absent`, forbidding stale last-request reuse, checking waiting seats, and refusing
  unreconciled choice corrections or skipped repeated requests).
- `CapturedPythonOwner`: drives a `PythonOwner` from literal projected captured lines verbatim
  (never re-serializing requests and never suppressing wait or repeated identical requests).
"""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np

from . import a2_schema as S

SOURCE_CAPTURED_STREAM = 'captured_stream'

# Closed set of independent simulator boundary request sources. Stream-cache fallbacks are refused.
INDEPENDENT_REQUEST_SOURCES = (
    'side.activeRequest',
    'battle.getRequests',
    'deserialize_probe',
)


def _owner_name(owner_side):
    if type(owner_side) is not int or owner_side not in (0, 1):
        raise ValueError('absolute owning side 0 or 1 required')
    return f'p{owner_side + 1}'


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _line_kind(line):
    pieces = line.split('|', 2)
    return pieces[1] if len(pieces) > 1 else 'MALFORMED_LINE'


def canonical_request_sha256(request):
    """SHA-256 of the canonical sorted-key JSON of a request dict, or None when request is None."""
    if request is None:
        return None
    if type(request) is not dict:
        raise ValueError('request must be a dict or None')
    blob = json.dumps(request, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('utf-8')
    return hashlib.sha256(blob).hexdigest()


def _parse_request_packet(line, owner=None):
    """Strict JSON parse of a literal `|request|...` line (no duplicate keys, no NaN/Infinity).

    When `owner` is given, enforces exact `live_protocol_actor._packet(line, owner)` rules.
    """
    from pokezero.live_protocol_actor import _packet
    if owner is not None:
        return _packet(line, owner)
    def pairs(items):
        out = {}
        for k, v in items:
            _require(k not in out, 'duplicate request key')
            out[k] = v
        return out
    raw = json.loads(
        line[len('|request|'):],
        object_pairs_hook=pairs,
        parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite request')),
    )
    _require(type(raw) is dict and type(raw.get('side')) is dict, 'owning request identity required')
    return raw


class OwnerIngestLedger:
    """Cumulative per-owner ingestion ledger over literal captured-stream chunks.

    Tracks the ordered prefix digest, cumulative line count, request count (ordinal), 0-based line
    positions of every ingested `|request|` line, correction requests (`update: true`), and `|error|`
    lines. Each call to `record(lines)` also records a chunk-local summary with NO stale last-request
    carry-over across boundaries.
    """

    def __init__(self, owner_side, *, source=SOURCE_CAPTURED_STREAM, validate_owner=True):
        self.owner_side = owner_side
        self.owner = _owner_name(owner_side)
        if source != SOURCE_CAPTURED_STREAM:
            raise ValueError(f'ingest source must be {SOURCE_CAPTURED_STREAM!r}, got {source!r}')
        self.source = source
        self.validate_owner = bool(validate_owner)
        self._prefix = hashlib.sha256()
        self.lines = 0
        self.request_positions = []
        self.request_sha256s = []
        self.request_canonical_sha256s = []
        self.correction_positions = []
        self.error_positions = []
        self.error_lines = []
        self.raw_line_counts = {}
        self.chunks = []

    @property
    def prefix_sha256(self):
        return self._prefix.hexdigest()

    @property
    def request_count(self):
        return len(self.request_positions)

    def record(self, lines):
        """Record one boundary's ordered owner lines and return its chunk-local summary.

        Raises ValueError on malformed line types or invalid request packets (when validating).
        """
        if not isinstance(lines, (tuple, list)):
            raise ValueError('literal owning protocol lines required')
        for line in lines:
            if type(line) is not str or '\n' in line or '\r' in line:
                raise ValueError('literal single owning protocol lines required')
        start = self.lines
        chunk_requests = []
        chunk_corrections = []
        chunk_errors = []
        for line in lines:
            pos = self.lines
            self._prefix.update((line + '\n').encode('utf-8'))
            self.lines += 1
            kind = _line_kind(line)
            self.raw_line_counts[kind] = self.raw_line_counts.get(kind, 0) + 1
            if line.startswith('|request|'):
                packet = _parse_request_packet(line, self.owner if self.validate_owner else None)
                raw_sha = hashlib.sha256(line.encode('utf-8')).hexdigest()
                canon_sha = canonical_request_sha256(packet)
                self.request_positions.append(pos)
                self.request_sha256s.append(raw_sha)
                self.request_canonical_sha256s.append(canon_sha)
                entry = dict(
                    position=pos,
                    ordinal=len(self.request_positions),
                    line=line,
                    raw_sha256=raw_sha,
                    canonical_sha256=canon_sha,
                    update=packet.get('update') is True,
                    wait=bool(packet.get('wait')),
                    rqid=packet.get('rqid'),
                )
                chunk_requests.append(entry)
                if entry['update']:
                    self.correction_positions.append(pos)
                    chunk_corrections.append(dict(
                        position=pos, ordinal=entry['ordinal'],
                        raw_sha256=raw_sha, canonical_sha256=canon_sha,
                    ))
            elif line.startswith('|error|'):
                self.error_positions.append(pos)
                self.error_lines.append(line)
                chunk_errors.append(dict(position=pos, line=line))
        # Chunk-local final request ONLY (None when this chunk carried no |request| line: no stale reuse).
        last = chunk_requests[-1] if chunk_requests else None
        chunk = dict(
            start_line=start,
            end_line=self.lines,
            lines=len(lines),
            requests=chunk_requests,
            superseded_requests=chunk_requests[:-1],
            last_request=last,
            corrections=chunk_corrections,
            errors=chunk_errors,
            prefix_sha256=self.prefix_sha256,
        )
        self.chunks.append(chunk)
        return chunk

    def last_chunk(self):
        return self.chunks[-1] if self.chunks else None

    def row_ingest(self):
        """Exact `a2_schema.py` `readers.<R>.ingest` dict (cumulative up to this boundary)."""
        record = dict(
            prefix_sha256=self.prefix_sha256,
            lines=self.lines,
            requests=len(self.request_positions),
            request_positions=list(self.request_positions),
            source=self.source,
        )
        S.check(S._READER['ingest'], record, 'ingest')
        return record

    def snapshot(self):
        """Full cumulative ledger summary."""
        return dict(
            owner_side=self.owner_side,
            owner=self.owner,
            source=self.source,
            prefix_sha256=self.prefix_sha256,
            lines=self.lines,
            request_count=len(self.request_positions),
            request_positions=list(self.request_positions),
            request_sha256s=list(self.request_sha256s),
            correction_positions=list(self.correction_positions),
            error_positions=list(self.error_positions),
            raw_line_counts=dict(sorted(self.raw_line_counts.items())),
        )


def row_ingest(reader_or_ledger):
    """Extract and validate the `a2_schema.py` `readers.<R>.ingest` dict from a reader, ledger, or dict.

    Returns None if `reader_or_ledger` is None.
    """
    if reader_or_ledger is None:
        return None
    if hasattr(reader_or_ledger, 'row_ingest') and callable(reader_or_ledger.row_ingest):
        record = reader_or_ledger.row_ingest()
    elif isinstance(reader_or_ledger, dict):
        record = dict(reader_or_ledger)
    else:
        raise TypeError(f'expected reader with row_ingest(), OwnerIngestLedger, or dict; got {type(reader_or_ledger).__name__}')
    S.check(S._READER['ingest'], record, 'ingest')
    return record


# --------------------------------------------------------------------------------------------------------------------
# Literal-route lower W adapter (contract-free, per-request segmentation).

class LowerReference:
    """Contract-free lower W reference over `JaxRecordedAdapter` with per-request segmentation.

    Mirrors `pokezero.live_protocol_actor.JaxBackend.ingest` and `encode` (`live_protocol_actor.py:674-725`)
    without fabricating a production `ActorContract` or `JaxBackend`:
    - flushes `adapter.feed(tuple(segment))` at EVERY `|request|` line and before terminal controls;
    - validates each request packet and owner via `_packet(line, owner)` and `parse_own_requests`;
    - enforces no held Destiny Bond activation (`adapter.host.deferred_activation`) across requests/terminals;
    - consumes canonical `|win|<winner>` / `|tie` outside the public feature fold, retaining `adapter.state`;
    - allows only bare `|` after terminal within the same feed and refuses any subsequent feed or view;
    - maintains a cumulative `OwnerIngestLedger` and sticky refusal matching `BackendReference`.
    """

    def __init__(self, adapter, capture, append, owner_side):
        self.owner_side = owner_side
        self.owner = _owner_name(owner_side)
        self.adapter = adapter
        self.capture = capture
        self.append = append
        self.catalog = adapter.catalog
        self._catalog_binding = np.asarray(self.catalog.binding).copy() if hasattr(self.catalog, 'binding') else None
        self.request = None
        self.request_line = None
        self.terminal_line = None
        self.refusal = None
        self.history = []
        self.segments = []
        self.total_segments = 0
        self.ledger = OwnerIngestLedger(owner_side, source=SOURCE_CAPTURED_STREAM, validate_owner=True)
        # Compatible counters/prefix with device_protocol_reference.Reference / BackendReference.
        self.prefix = self.ledger._prefix
        self.request_count = 0
        self.raw_line_counts = self.ledger.raw_line_counts

    @property
    def held_public_line(self):
        return getattr(getattr(self.adapter, 'host', None), 'deferred_activation', None) is not None

    def _refuse(self, error, kind='ALL', column='ALL'):
        if self.refusal is None:
            text = str(error)
            match = re.search(r'kind=([^ ]+)', text)
            self.refusal = dict(
                source='B2_PROTOCOL',
                kind=match.group(1) if match else kind,
                column=column,
                reason=type(error).__name__ + ': ' + text[:2000],
            )
        return dict(self.refusal)

    def _check_binding(self):
        _require(
            self.adapter.owner_side == self.owner_side
            and self.adapter.catalog is self.catalog
            and self.adapter.compiled_functions is self.capture,
            'JAX owner/catalog/function drift',
        )
        if hasattr(self.adapter, '_check_compiled_functions'):
            self.adapter._check_compiled_functions()
        if self._catalog_binding is not None:
            _require(
                np.array_equal(np.asarray(self.catalog.binding), self._catalog_binding),
                'JAX catalog binding drift',
            )
        jax_mod = getattr(self.adapter, 'jax', None)
        if jax_mod is not None:
            _require(
                not jax_mod.config.jax_enable_x64
                and jax_mod.config.jax_default_matmul_precision == 'highest',
                'JAX precision drift',
            )

    def _require_no_held_line(self, control):
        _require(
            getattr(getattr(self.adapter, 'host', None), 'deferred_activation', None) is None,
            f"held Destiny Bond activation requires its user's faint before a {control} line",
        )

    def feed(self, lines):
        """Ingest one seat's literal projected captured lines; refusal is sticky for all later calls."""
        if not isinstance(lines, (tuple, list)) or any(
            type(line) is not str or '\n' in line or '\r' in line for line in lines
        ):
            return self._refuse(ValueError('literal owning protocol lines required'), 'MALFORMED_LINE')
        if self.refusal is not None:
            return dict(self.refusal)
        from pokezero.live_protocol_actor import _packet, _terminal

        # Update cumulative prefix/ledger and validate request packets (matching BackendReference order).
        request = self.request
        request_line = self.request_line
        parsed_requests = {}
        try:
            chunk = self.ledger.record(lines)
        except (ValueError, TypeError, AttributeError) as error:
            self.request_count = self.ledger.request_count
            return self._refuse(error, 'request')
        self.request_count = self.ledger.request_count
        for req_entry in chunk['requests']:
            idx = req_entry['position'] - chunk['start_line']
            pkt = _packet(req_entry['line'], self.owner)
            parsed_requests[idx] = pkt
            request = pkt
            request_line = req_entry['line']

        # Per-request segmented fold + held-transaction check + terminal lifecycle outside the fold
        # (exact mirror of live_protocol_actor.JaxBackend.ingest, lines 674-706).
        flushed = 0
        try:
            self._check_binding()
            _require(self.terminal_line is None, 'JAX lifecycle already terminal')
            segment = []
            for idx, line in enumerate(lines):
                if self.terminal_line is not None:
                    _require(line == '|', 'postterminal JAX lifecycle input')
                elif _terminal(line):
                    if segment:
                        self.adapter.feed(tuple(segment))
                        flushed += 1
                        segment = []
                    self._require_no_held_line('terminal')
                    self.terminal_line = line
                elif line.startswith('|request|'):
                    if segment:
                        self.adapter.feed(tuple(segment))
                        flushed += 1
                        segment = []
                    self._require_no_held_line('request')
                    packet = parsed_requests[idx]
                    self.adapter.encoder.parse_own_requests(
                        self.catalog, [packet], owner_sides=[self.owner_side]
                    )
                else:
                    segment.append(line)
            if segment:
                self.adapter.feed(tuple(segment))
                flushed += 1
        except Exception as error:
            self.segments.append(flushed)
            self.total_segments += flushed
            return self._refuse(error)

        self.segments.append(flushed)
        self.total_segments += flushed
        self.request = request
        self.request_line = request_line
        self.history.extend(lines)
        return None

    def view(self):
        """Encode the current own request through JaxRecordedAdapter + public29 append (refuses post-terminal)."""
        if self.refusal is not None:
            return None, dict(self.refusal)
        if self.terminal_line is not None:
            return None, self._refuse(ValueError('no encoding after JAX terminal lifecycle'))
        if self.request is None or self.request_line is None:
            return None, dict(source='B2_PROTOCOL', kind='request', column='ALL', reason='MISSING_OWN_REQUEST')
        try:
            from pokezero.live_protocol_actor import _packet
            from .private_requests import action_inputs

            self._check_binding()
            packet = _packet(self.request_line, self.owner)
            before = self.capture.calls
            encoded_arrays = self.adapter.encode(packet, owner_side=self.owner_side)
            own = self.adapter.encoder.parse_own_requests(
                self.catalog, [packet], owner_sides=[self.owner_side]
            )
            actions = action_inputs(own.actions.request, observer_side=self.owner_side)
            _require(
                np.array_equal(encoded_arrays['legal_action_mask'], np.asarray(actions.legal)[0]),
                'encoded/request legal mask differs',
            )
            targets = tuple(int(x) for x in np.asarray(actions.switch_targets)[0])
            if self.capture.calls != before + 1 or self.capture.captured is None:
                raise ValueError('one original B2 encode result required')
            state, encoded, side, post = self.capture.captured
            if (post is None) != (getattr(self.capture.catalog.masks, 'set_posterior_law', None) is None):
                raise ValueError('set_posterior_law encode capture differs from the catalog')
            if post is not None and post is not self.adapter.last_law_inputs:
                raise ValueError('law inputs changed during encode')
            result = self.append(encoded, state, side) if post is None else self.append(encoded, state, side, post)
            arrays = {
                name: np.asarray(getattr(result, name))[0]
                for name in S.VIEW_FIELDS
            }
            arrays['admitted'] = bool(np.asarray(result.admitted)[0])
            if tuple(int(x) for x in arrays['switch_targets']) != targets:
                raise ValueError("public29 switch targets differ from the lower encode's request targets")
            if not arrays['admitted']:
                return None, self._refuse(ValueError('public29 append refused'), 'APPEND_PUBLIC29')
            return arrays, None
        except Exception as error:
            return None, self._refuse(error)

    def row_ingest(self):
        """Exact `a2_schema.py` `readers.W.ingest` dict."""
        return self.ledger.row_ingest()

    def ingest_ledger(self):
        """Full cumulative ingestion ledger plus segmentation and lifecycle metadata."""
        return dict(
            self.ledger.snapshot(),
            terminal_line=self.terminal_line,
            refusal=None if self.refusal is None else dict(self.refusal),
            segments=list(self.segments),
            total_segments=self.total_segments,
        )

    def metadata(self):
        return dict(
            prefix_sha256=self.ledger.prefix_sha256,
            owner_side=self.owner_side,
            lines=self.ledger.lines,
            request_count=self.ledger.request_count,
            request_positions=list(self.ledger.request_positions),
            raw_line_counts=dict(self.ledger.raw_line_counts),
            refusal=None if self.refusal is None else dict(self.refusal),
            terminal_line=self.terminal_line,
            segments=list(self.segments),
            total_segments=self.total_segments,
            source=self.ledger.source,
        )


def lower_game(factory, *, owner_side, stream_id, battle_id):
    """Build one contract-free `LowerReference` on a `device_protocol_reference.Factory`.

    Uses `factory.catalog`, `factory.functions`, `factory.append`, and `factory.law_prior` with NO
    `ActorContract` and NO `JaxBackend`, enforcing the factory's unique owning game address ledger.
    """
    from pokezero.recorded_encoder_runner import JaxRecordedAdapter
    from .device_protocol_reference import _RetainEncoded

    _owner_name(owner_side)
    if (owner_side, stream_id) in factory.streams or (owner_side, battle_id) in factory.battles:
        raise ValueError('duplicate owning game address')
    capture = _RetainEncoded(factory.functions)
    adapter = JaxRecordedAdapter(
        factory.catalog,
        owner_side=owner_side,
        compiled_functions=capture,
        law_prior=factory.law_prior,
    )
    adapter.reset(stream_id=stream_id, battle_id=battle_id)
    factory.streams.add((owner_side, stream_id))
    factory.battles.add((owner_side, battle_id))
    return LowerReference(adapter, capture, factory.append, owner_side)


# --------------------------------------------------------------------------------------------------------------------
# Captured-stream P driver (no request re-serialization, no wait/duplicate suppression).

class CapturedPythonOwner:
    """Drives an `a2_python_view.PythonOwner` directly from literal projected captured owner chunks.

    - Ingests EVERY line in captured order, including wait requests, repeated identical requests, and
      corrected (`update: true`) requests, updating a cumulative `OwnerIngestLedger`.
    - `view()` encodes the EXACT captured `|request|` line from the current boundary chunk — never
      re-serializing a simulator request dict and never reusing a stale earlier request.
    """

    def __init__(self, owner):
        self.owner = owner
        self.owner_side = owner.owner_side
        self.ledger = OwnerIngestLedger(owner.owner_side, source=SOURCE_CAPTURED_STREAM, validate_owner=True)
        self.last_chunk_request_line = None

    @property
    def refusal(self):
        return self.owner.refusal

    def feed(self, lines, *, step=None):
        """Feed projected captured lines (including any `|request|` lines) verbatim in order."""
        from .a2_python_view import PRefused

        self.owner._check('feed', step)
        if step is not None:
            self.owner.step = step
        try:
            if not isinstance(lines, (list, tuple)):
                raise ValueError('literal owner lines required')
            for line in lines:
                if type(line) is not str or not line.startswith('|') or '\n' in line or '\r' in line:
                    raise ValueError('literal single owner protocol lines required')
            chunk = self.ledger.record(lines)
            if lines:
                from .a2_python_constructed import consuming
                with consuming(self.owner):
                    self.owner._ingest(list(lines))
            self.owner.request_count = self.ledger.request_count
            if chunk['last_request'] is not None:
                self.last_chunk_request_line = chunk['last_request']['line']
                self.owner.request_line = self.last_chunk_request_line
            else:
                self.last_chunk_request_line = None
            self.owner._event(dict(
                event='feed_captured',
                step=self.owner.step,
                lines=len(lines),
                requests=len(chunk['requests']),
                prefix_sha256=self.ledger.prefix_sha256,
            ))
        except PRefused:
            raise
        except Exception as error:
            self.owner._refuse(error, 'feed')

    def view(self, *, step=None):
        """Encode P's view from the current boundary chunk's literal captured `|request|` line."""
        from .a2_python_view import PRefused, VIEW_SHAPES
        from . import a2_records

        self.owner._check('view', step)
        if step is not None:
            self.owner.step = step
        line = self.last_chunk_request_line
        if line is None:
            raise ValueError('no captured request line at this boundary (stale reuse forbidden)')
        packet = _parse_request_packet(line, self.owner.owner)
        requested, _, _, _ = a2_records.sim_seat(packet)
        if not requested:
            raise ValueError('no view for a seat that is not requested')
        try:
            from pokezero.live_protocol_actor import OwnerSnapshot
            snapshot = OwnerSnapshot(
                self.owner.contract.namespace,
                self.owner.battle_id,
                self.owner.owner,
                0,
                self.owner.stream_id,
                0,
                tuple(self.owner.history),
                self.owner.prefix.hexdigest(),
                self.owner.request_count,
                line,
            )
            from .a2_python_constructed import consuming
            with consuming(self.owner):
                observation, targets = self.owner.backend.encode(snapshot)
            result = {}
            for name, (shape, dtype) in VIEW_SHAPES.items():
                value = np.asarray(targets if name == 'switch_targets' else getattr(observation, name))
                if value.shape != shape:
                    raise ValueError(f'Python view {name} has shape {value.shape}, not {shape}')
                if dtype is np.int32 and (value.dtype.kind not in 'iu' or np.any(value < -1) or np.any(value >= 2**31)):
                    raise ValueError(f'Python view {name} is not an int32 id array')
                if dtype is np.bool_ and value.dtype.kind not in 'bui':
                    raise ValueError(f'Python view {name} is not a mask')
                result[name] = value.astype(dtype)
            result['admitted'] = True
            self.owner.views += 1
            from .a2_digest import leaves_digest
            self.owner._event(dict(
                event='view',
                step=self.owner.step,
                request_sha256=hashlib.sha256(line.encode('utf-8')).hexdigest(),
                view_sha256=leaves_digest({k: v for k, v in result.items() if k != 'admitted'}),
            ))
            return result
        except PRefused:
            raise
        except Exception as error:
            self.owner._refuse(error, 'view')

    def row_ingest(self):
        """Exact `a2_schema.py` `readers.P.ingest` dict."""
        return self.ledger.row_ingest()

    def close(self):
        self.owner.close()


# --------------------------------------------------------------------------------------------------------------------
# Boundary reconciliation ledger (for the BOUNDARY record).

def _compare_reader_ingest(expected_ingest, actual_ingest, reader_name):
    """Compare one reader's cumulative `row_ingest()` against the projected captured stream's ledger.

    Returns (ok, codes, detail). Catches a skipped repeated identical request even when the last-request
    digest is unchanged (via `requests`, `request_positions`, `lines`, and `prefix_sha256`).
    """
    codes = []
    if actual_ingest is None:
        return False, ['INGEST_MISSING'], dict(reader=reader_name, reason='reader ingest missing')
    try:
        actual = row_ingest(actual_ingest)
    except (S.SchemaError, TypeError, ValueError) as error:
        return False, ['INGEST_SCHEMA_INVALID'], dict(reader=reader_name, reason=str(error))
    if actual['source'] != expected_ingest['source']:
        codes.append('INGEST_SOURCE_MISMATCH')
    if actual['requests'] != expected_ingest['requests']:
        codes.append('INGEST_REQUEST_COUNT_MISMATCH')
    if actual['request_positions'] != expected_ingest['request_positions']:
        codes.append('INGEST_REQUEST_POSITIONS_MISMATCH')
    if actual['lines'] != expected_ingest['lines']:
        codes.append('INGEST_LINE_COUNT_MISMATCH')
    if actual['prefix_sha256'] != expected_ingest['prefix_sha256']:
        codes.append('INGEST_PREFIX_MISMATCH')
    return (not codes), codes, dict(
        reader=reader_name,
        ok=not codes,
        codes=codes,
        expected=expected_ingest,
        actual=actual,
    )


def _reconcile_corrections(chunk, choice_event, *, allow_corrections):
    """Reconcile rejected/corrected choice events and superseded requests in one seat's boundary chunk.

    Returns (status, ok, codes, summary). Any observed `|error|` line, `update: true` request, or
    superseded request not explicitly accounted for by `choice_event` refuses with
    `UNRECONCILED_CORRECTION` (or `UNRECONCILED_SUPERSEDED_REQUEST`).
    """
    error_count = len(chunk['errors'])
    correction_count = len(chunk['corrections'])
    superseded_count = len(chunk['superseded_requests'])
    has_stream_correction = error_count > 0 or correction_count > 0 or superseded_count > 0

    if choice_event is None:
        recorded = dict(submitted=0, rejected=0, corrected=0)
    elif isinstance(choice_event, dict):
        for key in ('submitted', 'rejected', 'corrected'):
            val = choice_event.get(key, 0)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f'choice_event.{key} must be a non-negative integer')
        recorded = dict(
            submitted=choice_event.get('submitted', 0),
            rejected=choice_event.get('rejected', 0),
            corrected=choice_event.get('corrected', 0),
        )
    else:
        raise ValueError('choice_event must be a dict or None')

    has_recorded_correction = recorded['rejected'] > 0 or recorded['corrected'] > 0
    codes = []

    if not has_stream_correction and not has_recorded_correction:
        return 'none', True, codes, dict(
            recorded=recorded,
            observed=dict(errors=0, correction_requests=0, superseded_requests=0),
        )

    if not allow_corrections:
        codes.append('UNSUPPORTED_CORRECTION')

    # Every observed choice error and correction request must match the recorded choice events.
    if recorded['rejected'] != error_count or recorded['corrected'] != correction_count:
        codes.append('UNRECONCILED_CORRECTION')

    # A superseded request in the chunk is only legitimate if accounted for by a recorded correction
    # or explicit extra submission; two ordinary decisions must never be silently merged into one chunk.
    expected_superseded = max(recorded['corrected'], recorded['rejected'])
    if superseded_count > expected_superseded:
        codes.append('UNRECONCILED_SUPERSEDED_REQUEST')
        if 'UNRECONCILED_CORRECTION' not in codes:
            codes.append('UNRECONCILED_CORRECTION')

    # If a choice was rejected and required another client choice, submitted count must cover
    # at least the rejected attempts plus the corrected choice when a new post-correction request arrived.
    if recorded['rejected'] > 0 and recorded['submitted'] < recorded['rejected']:
        if 'UNRECONCILED_CORRECTION' not in codes:
            codes.append('UNRECONCILED_CORRECTION')

    status = 'reconciled' if not codes else 'refused'
    return status, (not codes), codes, dict(
        recorded=recorded,
        observed=dict(
            errors=error_count,
            correction_requests=correction_count,
            superseded_requests=superseded_count,
        ),
    )


def ledger_record(
    captured_ledgers,
    boundary_requests,
    *,
    request_source,
    reader_ingests=None,
    choice_events=None,
    allow_corrections=True,
):
    """Build the boundary-level ingestion and request reconciliation record for both seats.

    Parameters
    ----------
    captured_ledgers:
        Sequence of 2 `OwnerIngestLedger` instances `[p1_ledger, p2_ledger]` over the projected
        captured client stream, already advanced through the current boundary chunk via `.record(...)`.
    boundary_requests:
        Sequence of 2 independently captured boundary request dicts `[p1_req, p2_req]` (each `dict | None`),
        or a mapping `{'p1': ..., 'p2': ...}`.
    request_source:
        String naming the underlying independent source (must be in `INDEPENDENT_REQUEST_SOURCES`, e.g.
        `'side.activeRequest'` or `'battle.getRequests'`; stream-cache fallbacks are refused).
    reader_ingests:
        Optional mapping `{reader_name: [p1_ingest, p2_ingest]}` for active readers (e.g. `'W'`, `'P'`),
        where each entry is a `LowerReference`, `CapturedPythonOwner`, `OwnerIngestLedger`, or
        `a2_schema` ingest dict (or `None` when the reader is absent/refused and checked elsewhere).
    choice_events:
        Optional sequence of 2 dicts `[p1_evt, p2_evt]` (or mapping `{'p1': ..., 'p2': ...}`) giving
        `{submitted, rejected, corrected}` for this boundary.
    allow_corrections:
        If False, any observed or recorded correction refuses with `UNSUPPORTED_CORRECTION` in addition
        to checking reconciliation.
    """
    if len(captured_ledgers) != 2:
        raise ValueError('two per-seat OwnerIngestLedger instances required')
    if isinstance(boundary_requests, dict):
        reqs = (boundary_requests.get('p1'), boundary_requests.get('p2'))
    elif isinstance(boundary_requests, (list, tuple)) and len(boundary_requests) == 2:
        reqs = (boundary_requests[0], boundary_requests[1])
    else:
        raise ValueError('boundary_requests must be a 2-sequence or {p1, p2} dict')

    if choice_events is None:
        evts = (None, None)
    elif isinstance(choice_events, dict):
        evts = (choice_events.get('p1'), choice_events.get('p2'))
    elif isinstance(choice_events, (list, tuple)) and len(choice_events) == 2:
        evts = (choice_events[0], choice_events[1])
    else:
        raise ValueError('choice_events must be None, a 2-sequence, or {p1, p2} dict')

    top_codes = []
    source_independent = isinstance(request_source, str) and request_source in INDEPENDENT_REQUEST_SOURCES
    if not source_independent:
        top_codes.append('REQUEST_SOURCE_NOT_INDEPENDENT')

    seats = []
    for seat in (0, 1):
        owner = f'p{seat + 1}'
        ledger = captured_ledgers[seat]
        chunk = ledger.last_chunk()
        if chunk is None:
            chunk = dict(
                start_line=ledger.lines, end_line=ledger.lines, lines=0,
                requests=[], superseded_requests=[], last_request=None,
                corrections=[], errors=[], prefix_sha256=ledger.prefix_sha256,
            )
        last_req = chunk['last_request']
        boundary_req = reqs[seat]
        boundary_canon = canonical_request_sha256(boundary_req)
        seat_codes = []
        if not source_independent:
            seat_codes.append('REQUEST_SOURCE_NOT_INDEPENDENT')

        # Explicit 4-way reconciliation against independent boundary request state (both seats, waiting included;
        # chunk-local last_req ONLY, never reusing a stale request from an earlier boundary).
        if last_req is None and boundary_req is None:
            status = 'absent_absent'
        elif last_req is not None and boundary_req is None:
            status = 'present_absent'
            seat_codes.append('REQUEST_OWNERSHIP_DIFF')
        elif last_req is None and boundary_req is not None:
            status = 'absent_present'
            seat_codes.append('REQUEST_OWNERSHIP_DIFF')
        else:
            if last_req['canonical_sha256'] == boundary_canon:
                status = 'matched'
            else:
                status = 'content_diff'
                seat_codes.append('REQUEST_CONTENT_DIFF')

        # Reconcile choice rejections, corrections, and superseded requests.
        corr_status, corr_ok, corr_codes, corr_summary = _reconcile_corrections(
            chunk, evts[seat], allow_corrections=allow_corrections
        )
        for c in corr_codes:
            if c not in seat_codes:
                seat_codes.append(c)

        # Compare each active reader's cumulative ingest ledger against the projected captured stream ledger.
        expected = ledger.row_ingest()
        readers_out = {}
        if reader_ingests:
            for rname, pair in sorted(reader_ingests.items()):
                actual_src = pair[seat] if isinstance(pair, (list, tuple)) else pair.get(owner)
                r_ok, r_codes, r_detail = _compare_reader_ingest(expected, actual_src, rname)
                readers_out[rname] = r_detail
                for c in r_codes:
                    if c not in seat_codes:
                        seat_codes.append(c)

        for c in seat_codes:
            if c not in top_codes:
                top_codes.append(c)

        seats.append(dict(
            seat=seat,
            owner=owner,
            status=status,
            request_source=request_source,
            source_independent=source_independent,
            captured_stream_source=ledger.source,
            captured_prefix_sha256=ledger.prefix_sha256,
            captured_lines=ledger.lines,
            captured_request_count=ledger.request_count,
            captured_request_positions=list(ledger.request_positions),
            request_position=None if last_req is None else last_req['position'],
            request_ordinal=None if last_req is None else last_req['ordinal'],
            request_sha256=None if last_req is None else last_req['raw_sha256'],
            request_canonical_sha256=None if last_req is None else last_req['canonical_sha256'],
            boundary_request_canonical_sha256=boundary_canon,
            wait=None if boundary_req is None else bool(boundary_req.get('wait')),
            superseded_requests=[
                dict(
                    position=r['position'],
                    ordinal=r['ordinal'],
                    request_sha256=r['raw_sha256'],
                    request_canonical_sha256=r['canonical_sha256'],
                    update=r['update'],
                )
                for r in chunk['superseded_requests']
            ],
            corrections=list(chunk['corrections']),
            errors=list(chunk['errors']),
            correction_status=corr_status,
            correction_summary=corr_summary,
            readers=readers_out,
            ok=not seat_codes,
            codes=seat_codes,
        ))

    return dict(
        schema='pokezero.a2.ingest_reconciliation.v1',
        ok=not top_codes,
        codes=top_codes,
        request_source=request_source,
        source_independent=source_independent,
        seats=seats,
    )


# --------------------------------------------------------------------------------------------------------------------
# Witness transport-capture on/off equality check (effect_probe.cjs a2 mode).

# Showdown Battle transport cursors mutated only by Battle.sendUpdates() (sim/battle.ts:3288-3328).
TRANSPORT_BATTLE_FIELDS = ('sentLogPos', 'sentRequests', 'sentEnd')
_WALL_CLOCK_LINE = re.compile(r'^\|t:\|\d+$')


def strip_transport_state(serialized_battle):
    """Copy of `State.serializeBattle(b)` with Showdown's transport-only cursor fields removed."""
    if serialized_battle is None:
        return None
    return {k: v for k, v in serialized_battle.items() if k not in TRANSPORT_BATTLE_FIELDS}


def _normalize_wall_clock(value):
    """Replace only Showdown's wall-clock `|t:|<unix_seconds>` log lines with `|t:|<TS>` so sequential
    instrumentation-on vs instrumentation-off runs crossing a 1-second boundary compare deterministically."""
    if isinstance(value, str):
        return '|t:|<TS>' if _WALL_CLOCK_LINE.match(value) else value
    if isinstance(value, list):
        return [_normalize_wall_clock(x) for x in value]
    if isinstance(value, dict):
        return {k: _normalize_wall_clock(v) for k, v in value.items()}
    return value


def _is_own_struggle_sideupdate(line, seat):
    """Gen <= 4 Struggle emits `|-activate|<own>: <Mon>|move: Struggle` via `side.send` (sim/side.ts:685),
    a private `sideupdate` that never enters `battle.log` (admitted by public_annotations.py:99)."""
    parts = line.split('|')
    return (
        len(parts) >= 4
        and parts[1] == '-activate'
        and parts[2].startswith(f'p{seat + 1}')
        and parts[3] == 'move: Struggle'
    )


def _run_witness_probe(showdown, scenario, case, *, a2, capture=True):
    """Drive one witness case through `effect_probe.cjs` and collect per-boundary outputs."""
    from . import effect_probe as EP

    prepared = showdown.ask(cmd='prepare', teams=scenario['teams'])
    tie = EP.step_inputs(scenario, case, 0)[1]['initial_tie']
    start_cmd = dict(
        cmd='start',
        format=scenario['format'],
        seed=scenario['seed'],
        cases=1,
        sets=prepared['sets'],
        initial_ties=[tie],
        device=True,
        a2=a2,
    )
    if a2:
        start_cmd['capture'] = capture
    started = showdown.ask(**start_cmd)
    snapshot = started['snapshots'][0]
    steps_out = []
    last_tape = last_aux = None
    for step, script in enumerate(scenario['script']):
        if snapshot['ended']:
            break
        pending = bool(snapshot.get('residual_pending'))
        body, aux = EP.step_inputs(scenario, case, step)
        if pending and last_tape is not None:
            body, aux = last_tape, dict(last_aux, entry_ties=aux['entry_ties'])
        else:
            last_tape, last_aux = body, aux
        tape = dict(
            schema=EP.TAPE_SCHEMA,
            nonce=f"{scenario['move']}:0:{step}",
            **body,
            entry_ties=list(aux['entry_ties']),
            resuming=pending,
        )
        reply = showdown.ask(cmd='step', tapes=[tape], choices=[list(script)], live=[True])['results'][0]
        steps_out.append(reply)
        snapshot = reply['snapshot']
        if reply['error'] or any(e['kind'] == 'UNRESOLVED' for e in reply['audit']):
            break
    finalized = showdown.ask(cmd='finalize') if a2 else None
    return dict(started=started, steps=steps_out, finalized=finalized)


def verify_witness_capture_on_off(showdown_root, node, scenario_paths):
    """Run each scenario with instrumentation OFF (`a2=False` and `a2=True, capture=False`) and ON
    (`a2=True, capture=True`), asserting exact equality of simulator outcomes, chance audits, log-projected
    channels, independent boundary requests, and all non-transport serialized battle state, plus full
    boundary ledger reconciliation of the captured `streams`.
    """
    from . import effect_probe as EP

    sd_plain = EP.Showdown(node, showdown_root)
    sd_off = EP.Showdown(node, showdown_root)
    sd_on = EP.Showdown(node, showdown_root)
    checked_cases = 0
    checked_boundaries = 0
    private_struggle_sideupdates = 0
    failures = []
    try:
        for path in scenario_paths:
            scenario = EP.load_scenario(path)
            for case in EP.enumerate_cases(scenario):
                checked_cases += 1
                case_id = f"{scenario['move']}/{case['case_id']}"
                r_plain = _run_witness_probe(sd_plain, scenario, case, a2=False)
                r_off = _run_witness_probe(sd_off, scenario, case, a2=True, capture=False)
                r_on = _run_witness_probe(sd_on, scenario, case, a2=True, capture=True)

                # Initial boundary equality (outcomes, chance audits, detectors, channels, requests, non-transport state).
                s_plain, s_off, s_on = r_plain['started'], r_off['started'], r_on['started']
                nw = _normalize_wall_clock
                if nw(s_plain['snapshots']) != nw(s_on['snapshots']) or nw(s_off['snapshots']) != nw(s_on['snapshots']):
                    failures.append(dict(case=case_id, boundary=0, kind='SNAPSHOT_DIFF'))
                if s_plain['audit'] != s_on['audit'] or s_off['audit'] != s_on['audit']:
                    failures.append(dict(case=case_id, boundary=0, kind='AUDIT_DIFF'))
                if nw(s_plain['detectors']) != nw(s_on['detectors']) or nw(s_off['detectors']) != nw(s_on['detectors']):
                    failures.append(dict(case=case_id, boundary=0, kind='DETECTOR_DIFF'))
                if nw(s_plain['channels']) != nw(s_on['channels']) or nw(s_off['channels']) != nw(s_on['channels']):
                    failures.append(dict(case=case_id, boundary=0, kind='CHANNEL_DIFF'))
                if s_off['requests'] != s_on['requests']:
                    failures.append(dict(case=case_id, boundary=0, kind='REQUEST_DIFF'))
                if nw(strip_transport_state(s_off['battles'][0])) != nw(strip_transport_state(s_on['battles'][0])):
                    failures.append(dict(case=case_id, boundary=0, kind='NON_TRANSPORT_BATTLE_DIFF'))

                # Check log projection against captured stream & reconcile initial boundary ledger.
                ledgers = [OwnerIngestLedger(0), OwnerIngestLedger(1)]
                for seat in (0, 1):
                    stream_lines = s_on['streams'][0][seat]
                    ledgers[seat].record(stream_lines)
                    non_req = [x for x in stream_lines if not x.startswith('|request|') and not x.startswith('|error|')]
                    if non_req != s_on['channels'][0][seat]:
                        failures.append(dict(case=case_id, boundary=0, seat=seat, kind='STREAM_LOG_CHECK_DIFF'))
                rec0 = ledger_record(ledgers, s_on['requests'][0], request_source=s_on['request_source'])
                checked_boundaries += 1
                if not rec0['ok']:
                    failures.append(dict(case=case_id, boundary=0, kind='LEDGER_RECONCILE_FAIL', codes=rec0['codes']))

                # Step-by-step equality + reconciliation.
                if not (len(r_plain['steps']) == len(r_off['steps']) == len(r_on['steps'])):
                    failures.append(dict(case=case_id, boundary='steps', kind='STEP_COUNT_DIFF'))
                    continue
                for idx, (st_p, st_o, st_n) in enumerate(zip(r_plain['steps'], r_off['steps'], r_on['steps']), 1):
                    if nw(st_p['snapshot']) != nw(st_n['snapshot']) or nw(st_o['snapshot']) != nw(st_n['snapshot']):
                        failures.append(dict(case=case_id, boundary=idx, kind='SNAPSHOT_DIFF'))
                    if st_p['audit'] != st_n['audit'] or st_o['audit'] != st_n['audit']:
                        failures.append(dict(case=case_id, boundary=idx, kind='AUDIT_DIFF'))
                    if st_p['error'] != st_n['error'] or st_o['error'] != st_n['error']:
                        failures.append(dict(case=case_id, boundary=idx, kind='ERROR_DIFF'))
                    if st_p['ignored'] != st_n['ignored'] or st_o['ignored'] != st_n['ignored']:
                        failures.append(dict(case=case_id, boundary=idx, kind='IGNORED_DIFF'))
                    if nw(st_p['detector']) != nw(st_n['detector']) or nw(st_o['detector']) != nw(st_n['detector']):
                        failures.append(dict(case=case_id, boundary=idx, kind='DETECTOR_DIFF'))
                    if nw(st_p['channels']) != nw(st_n['channels']) or nw(st_o['channels']) != nw(st_n['channels']):
                        failures.append(dict(case=case_id, boundary=idx, kind='CHANNEL_DIFF'))
                    if st_o['requests'] != st_n['requests']:
                        failures.append(dict(case=case_id, boundary=idx, kind='REQUEST_DIFF'))
                    if nw(strip_transport_state(st_o['battle'])) != nw(strip_transport_state(st_n['battle'])):
                        failures.append(dict(case=case_id, boundary=idx, kind='NON_TRANSPORT_BATTLE_DIFF'))
                    for seat in (0, 1):
                        stream_lines = st_n['streams'][seat]
                        ledgers[seat].record(stream_lines)
                        struggle_priv = [x for x in stream_lines if _is_own_struggle_sideupdate(x, seat)]
                        private_struggle_sideupdates += len(struggle_priv)
                        non_req = [
                            x for x in stream_lines
                            if not x.startswith('|request|')
                            and not x.startswith('|error|')
                            and not _is_own_struggle_sideupdate(x, seat)
                        ]
                        if non_req != st_n['channels'][seat]:
                            failures.append(dict(
                                case=case_id, boundary=idx, seat=seat, kind='STREAM_LOG_CHECK_DIFF',
                                stream_only=[x for x in non_req if x not in st_n['channels'][seat]][:5],
                                log_only=[x for x in st_n['channels'][seat] if x not in non_req][:5],
                            ))
                    rec = ledger_record(ledgers, st_n['requests'], request_source=st_n['request_source'])
                    checked_boundaries += 1
                    if not rec['ok']:
                        failures.append(dict(case=case_id, boundary=idx, kind='LEDGER_RECONCILE_FAIL', codes=rec['codes']))

                # Finalize drain must leave no undrained lines after a normal step drain.
                fin = r_on['finalized']
                if fin['streams'][0] != [[], []]:
                    failures.append(dict(case=case_id, boundary='finalize', kind='UNDRAINED_FINALIZE_LINES',
                                         streams=fin['streams'][0]))
    finally:
        for sd in (sd_plain, sd_off, sd_on):
            try:
                sd.close()
            except Exception:
                pass
    return dict(
        ok=not failures,
        scenarios=len(scenario_paths),
        cases=checked_cases,
        boundaries=checked_boundaries,
        private_struggle_sideupdates=private_struggle_sideupdates,
        failures=failures[:100],
        failure_count=len(failures),
    )

