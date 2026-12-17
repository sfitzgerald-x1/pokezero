"""Proof-capture producer: records one three-reader capture from simulator-coupled move_proof lanes.

This is the capture producer the v6 reader-parity reducer names but does not contain (``pokezero.v6_reader_parity``;
``scripts/v6_reader_parity.py`` reduces what this module writes). It derives no verdict, writes no record and changes
no diagnostic: move_proof's diagnostic record, its ``PUBLIC_VERDICT``, its CLI and its schemas are untouched. It is
diagnostic tooling until a reviewed builder and verifier consume its output.

How a capture is made:

- The lanes run through ``move_proof._run_scenario`` with the device leg and its optional ``capture=`` callback, which
  is a ``Recorder``. The simulator side is ``CaptureBridge`` (``gpu_engine/proof_capture_bridge.cjs``), a separate
  bridge that returns, per battle and player, the literal owning stream (``|request|`` packets included, in the order
  the simulator sends them) at the initial boundary and after every step. No request is rebuilt from an engine mask or
  from the omniscient snapshot.
- The hook hands the callback immutable bindings only: opaque identity tokens (``identity_token``: kind, type and
  object identity, a str) of the engine table, the device belief tables and the B2 catalog, and the vocabulary digest.
  It never hands over the live objects. Each production reader holds its own references, bound when it was built, and
  refuses a view whose event tokens are not the tokens of its own references (``FOREIGN_TABLES``).
- At every boundary of every live lane, for BOTH observers, the recorder feeds that observer's new owning lines (one
  DECLARED format normalisation, ``effect_probe_device.wire_lines``, the same for every protocol reader; see
  ``NORMALISATION``) to the wire-fold and live-Python readers, takes the last literal request line, and records
  exactly one ledger entry: a VIEW (the three readers and the oracle on that request), WAIT (a ``wait`` request: no
  decision), TERMINAL (the battle ended), or REFUSED with a named code. Every omitted or rewritten line is listed in
  the entry; a normalisation that is not exactly the declared one, or that drops a battle-end line at a boundary the
  simulator does not show as ended, fails the run. The raw owning streams are kept and written (``streams.json``),
  with the raw and adapted prefix digests of every boundary in the ledger.
- Per boundary the recorder also derives B2's device comparison status for that boundary alone (``device`` in the
  entry; the five-step rule in ``Recorder._device_boundary``): the change in B2's comparison count, that boundary's
  open, allow-listed and numeric differences, its refusal, its state equality. B2 compares both owning folds of a
  lane jointly, so the same boundary record is attached to both observer entries; each observer's reader fields
  (refusals, request digests, keys) stay separate. A boundary that was not compared is ``NOT_COMPARED``: a status is
  never inherited from an earlier boundary.
- The capture does not depend on B2's diagnostic status in move_proof. A lane that fails, diverges, ends or runs out
  of steps is accounted for by name; a missing owning stream or request, a missing boundary, a missing scenario end,
  or a scenario end reached before every planned boundary without a witnessed terminal or failed closure is a lost
  capture and fails the run (``ProofCaptureRefusal``).
- The three readers, each through its production entry point:

  * ``training_device``: ``engine_device_observation.encode`` over ``engine_device_trackers.readout`` of the device
    public state and trackers the hook delivered, with ``transition.action_mask`` (the call form of
    ``device_observation_collector.prepare``);
  * ``wire_fold``: ``device_protocol_reference.Reference`` (B2's owning fold plus the public29 append), fed the
    normalised owning lines including the ``|request|`` packets;
  * ``live_python``: ``pokezero.v6_live_python_view.complete_view(state, declaration)`` over the public state that
    module's ``capture_python_state`` reads from a live Python backend fed the same owning lines. When that module is
    absent every live-Python view is refused by name (``LIVE_PYTHON_VIEW_ABSENT``) and the capture cannot pass.

  Each reader reports the input it consumed (its own request and owning prefix where it holds them, and its table
  selection); the recorder turns that into the reader's comparison key, so a reader fed anything else is refused by
  the reducer. The training reader consumes device state, not protocol: its comparison key is only the ALIGNMENT key
  of the hook event that delivered that state. Its evidence of what it consumed is ``bound``: the digests of the
  sliced device state and trackers of its row, the row, the observer, the digests of its compiled observation tables
  and engine table, the tokens of its own table and catalog, and the actual legal mask it passed to ``encode``. The
  recorder recomputes the row digests and tokens from the event itself and refuses the training view
  (``TRAINING_INPUT_IDENTITY``) on any difference.
- The oracle is a separate callable (``gpu_engine.proof_oracle.expected_view`` by default). It receives only the
  observer's owning lines, its literal request, the declaration and the table selection: never the snapshot. An
  oracle refusal is recorded by its named code (``CODE: detail``), the form the verifier's record requires.
- Mixed packing: ``_run_scenario`` holds one move and one interaction contract per scenario, so its numerical coverage
  cannot be attributed across unrelated packed moves. A capture run is therefore never numerical evidence
  (``NUMERICAL_EVIDENCE``). Per lane the recorder derives its own identity (scenario, lane, case, authored teams).
  ``audit_branch_witnesses`` (each use's user side, move and the line kinds after it) is labelled AUDIT data only: it
  groups every line after a use up to the next use or turn boundary, so it can attribute unrelated damage to a use and
  establishes no ability or item activation, hidden duration or per-hit cause. It is not a proof classifier.
- Steps: every entry keeps the hook's raw ``step`` (``'initial'`` or the move_proof step index), its ``step_id``, its
  own position ``entry_index`` in the ledger's entries, the raw ``capture_event_index`` (the hook event's ordinal in
  this recorder) and ``lane_event_index``; ``boundary_kind`` is the hook boundary and ``boundary_ordinal`` the lane's
  boundary count (initial 0, step k -> k+1), the input of the builder's normalised step mapping.

Output (``write_capture``): ``capture.json`` (schema ``pokezero.v6-reader-parity-capture.v2``), one ``.npz`` per VIEW
under ``steps/``, ``streams.json`` with every lane's raw owning streams and their raw and adapted digests, and
``ledger.json`` with every entry, lane identity, audit witness, literal request line, per-boundary device status,
normalisation and refusal.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import hashlib
import importlib
import io
import json
import math
from pathlib import Path
import re
import subprocess
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

LEDGER_SCHEMA = 'pokezero.proof_capture.ledger.v2'
EVENT_SCHEMA = 'pokezero.move_proof.capture_event.v2'
BRIDGE_SCHEMA = 'pokezero.proof_capture_bridge.v1'
STREAMS_SCHEMA = 'pokezero.proof_capture.streams.v1'
# The reducer's capture schema, readers, fields, lane kinds and comparison key (pokezero.v6_reader_parity). They are
# repeated here so the recorder runs where the reducer is not yet merged; tests/test_gpu_engine_proof_capture.py
# checks them against the reducer whenever it is importable.
CAPTURE_SCHEMA = 'pokezero.v6-reader-parity-capture.v2'
READERS = ('training_device', 'wire_fold', 'live_python')
ORACLE = 'oracle'
FIELDS = {
    'categorical_ids': ((29, 41), np.dtype('int32')),
    'numeric_features': ((29, 132), np.dtype('float32')),
    'token_type_ids': ((29,), np.dtype('int32')),
    'attention_mask': ((29,), np.dtype('bool')),
    'legal_action_mask': ((9,), np.dtype('bool')),
}
LANE_KINDS = ('recorded', 'scripted', 'random_order')
COMPARISON_KEY_FIELDS = ('contract_version', 'observer_side', 'own_request_sha256', 'owning_prefix_sha256',
                         'table_selection_sha256')
BOUNDARIES = ('initial', 'step', 'lane_closed', 'scenario_end')
# The hook's bindings: exactly these keys, every value a str (immutable). The three tokens are identity_token values.
BINDING_KEYS = ('table_token', 'belief_tables_token', 'catalog_token', 'vocabulary_sha256')
LIVE_VIEW_MODULE = 'pokezero.v6_live_python_view'
ORACLE_MODULE = 'gpu_engine.proof_oracle'
NUMERICAL_EVIDENCE = ('REFUSED: a capture run is public evidence only; move_proof holds one move and contract per '
                      'scenario, so numerical evidence comes from per-move move_proof runs')
ENTRY_KINDS = ('VIEW', 'WAIT', 'TERMINAL', 'REFUSED')
# Per-boundary device status (the five-step rule, Recorder._device_boundary).
DEVICE_STATUSES = ('STATE_DIVERGED', 'MISMATCH', 'B2_REFUSED', 'B2_LIMIT', 'EXACT', 'NOT_COMPARED')
B2_STOPPED = ('B2_REFUSED', 'B2_LIMIT')
# Closures a lane may end on without a failure: the simulator showed the battle ended, or every planned boundary ran.
SUCCESS_CLOSURES = ('TERMINAL', 'STEPS_EXHAUSTED')
ALLOWLIST_REVIEW_NOTE = ('each allow-listed difference carries the B2 allowlist reason (effect_probe_device.'
                         'apply_allowlist); the capture binds no independently reviewed statement of model irrelevance')
AUDIT_WITNESS_NOTE = ('audit data, not a proof classifier: every line after a use up to the next use or turn boundary '
                      'is grouped with it; no ability or item activation, hidden duration or per-hit cause is '
                      'established')

# The declared wire normalisation (effect_probe_device.wire_lines, the one adaptation every protocol reader and the
# oracle receive). Each class: what it matches, why it is irrelevant to the compared reader path, and the reader
# evidence. normalise_owning recomputes the normalisation from these classes and fails the run on any other change.
NORMALISATION = (
    dict(cls='DEBUG_LINE', action='omit', match="a line starting '|debug|'",
         why='debug-format output of the probe battles (Custom Game); a Gen 3 Random Battle owning stream carries none',
         readers='wire_fold: effect_probe_device module docstring (format adaptation: debug lines dropped, B2 admits '
                 'the Gen 3 Random Battle wire only); oracle: proof_oracle._IGNORED lists debug; live_python: its '
                 'handling of debug lines is not cited here'),
    dict(cls='RAW_INFOBOX', action='omit', match="a line starting '|raw|'",
         why="the Custom Game custom-rule infobox; Gen 3 Random Battle announces Sleep Clause Mod by its |rule| line",
         readers='wire_fold: effect_probe_device module docstring; oracle: proof_oracle._IGNORED lists raw; '
                 'live_python: websocket_owning.ROOM_ONLY lists raw, so the production live stream never carries it'),
    dict(cls='NOTHING_MESSAGE', action='omit', match="exactly '|-nothing'",
         why="Splash's message (the probes' filler move): no public fact, and per the effect_probe_device docstring "
             "Splash is in no Gen 3 random set",
         readers='wire_fold: effect_probe_device module docstring (B2 has no consumer for it); oracle: '
                 'proof_oracle._IGNORED lists -nothing; live_python: its handling of -nothing is not cited here'),
    dict(cls='EV_LIMIT_WARNING', action='omit', match='exactly effect_probe_device.EV_LIMIT_WARNING (a |bigerror| line)',
         why='the start-of-battle EV-limit warning caused by authored EVs; random sets keep the limit',
         readers='wire_fold: effect_probe_device module docstring; oracle: not a folded kind, it never sees it; '
                 'live_python: websocket_owning.ROOM_ONLY lists bigerror, so the production live stream never '
                 'carries it'),
    dict(cls='BATTLE_END', action='omit', match="a line whose kind is in effect_probe_device.BATTLE_END ('win', 'tie')",
         why='only at a boundary the simulator shows as ended (enforced: NORMALISATION_DROPPED_MODEL_EVENT); that '
             'boundary is a TERMINAL entry and the lane closes, so no reader view consumes a line at or after it',
         readers='all readers: Recorder._boundary records TERMINAL without a view and closes the lane; wire_fold: '
                 'effect_probe_device.BATTLE_END comment (production never feeds B2 either line)'),
    dict(cls='TIER_HEADER', action='rewrite', match="a line starting '|tier|' (rewritten to effect_probe_device.TIER_LINE)",
         why='the probe battles run Custom Game; the readers admit the Gen 3 Random Battle header only',
         readers='wire_fold: effect_probe_device module docstring (replaces the |tier| header); oracle: '
                 'proof_oracle._IGNORED lists tier'),
)
NORMALISATION_CLASSES = tuple(n['cls'] for n in NORMALISATION)


class ProofCaptureRefusal(RuntimeError):
    """A named refusal that fails the capture run (a lost capture, a configuration the producer cannot record)."""
    def __init__(self, code, detail=''):
        super().__init__(f'{code}: {detail}' if detail else code)
        self.code, self.detail = code, detail


class ReaderRefusal(Exception):
    """One reader refuses one view; recorded as that reader's refusal (data), never hidden."""
    def __init__(self, code, detail=''):
        super().__init__(f'{code}: {detail}' if detail else code)
        self.code, self.detail = code, detail


# ---------------------------------------------------------------------------------------------------- pure helpers

# The head of a named code (mechanic_proof_verify ``_NAMED_CODE`` is this head, then optionally ``:`` and any detail).
_CODE = re.compile(r'[A-Z][A-Z0-9_]*')


def _coded_reason(error):
    """``CODE`` or ``CODE: detail`` for an error that carries a named ``code`` (e.g. ``proof_oracle.OracleRefusal``);
    None for an error without one."""
    code = getattr(error, 'code', None)
    if type(code) is not str or _CODE.fullmatch(code) is None:return None
    detail = getattr(error, 'detail', '')
    return (f'{code}: {detail}' if detail not in ('', None) else code)[:2000]


def _sha256(payload):
    return hashlib.sha256(payload).hexdigest()


def _canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def _hex64(value):
    return type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def _plain(value):
    """A JSON-safe copy of hook data (numpy scalars and arrays to lists, sets sorted, non-finite floats as text)."""
    if value is None or type(value) in (bool, int, str):return value
    if isinstance(value, float):return value if math.isfinite(value) else repr(value)
    if isinstance(value, np.generic):return _plain(value.item())
    if isinstance(value, np.ndarray):return _plain(value.tolist())
    if isinstance(value, Mapping):return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):return [_plain(v) for v in value]
    if isinstance(value, (set, frozenset)):return sorted((_plain(v) for v in value), key=repr)
    return repr(value)


def identity_token(kind, obj):
    """The opaque identity token the hook gives the callback in place of a live object: kind, type and object
    identity. move_proof._run_scenario builds it with the same expression. Two tokens are equal only for one object
    alive in both places; a token gives no access to the object."""
    return f'{kind}:{type(obj).__module__}.{type(obj).__qualname__}@{id(obj):x}'


def prefix_sha256(lines):
    """SHA-256 of an owning prefix: every line's UTF-8 bytes followed by a newline, in order (the convention of
    ``device_protocol_reference.Reference.prefix``)."""
    h = hashlib.sha256()
    for line in lines:
        h.update((line + '\n').encode())
    return h.hexdigest()


def request_sha256(packet):
    """SHA-256 of a parsed owning request packet in canonical JSON (sorted keys, compact separators)."""
    return _sha256(_canonical(packet))


def table_selection_sha256(selection):
    if not isinstance(selection, dict) or not selection:
        raise ValueError('a non-empty table selection mapping is required')
    return _sha256(_canonical(selection))


def comparison_key(*, contract_version, observer_side, own_request_sha256, owning_prefix_sha256, table_selection_sha256):
    """The reducer's comparison key (``pokezero.v6_reader_parity.comparison_key``): SHA-256 of the canonical JSON of
    exactly ``COMPARISON_KEY_FIELDS``."""
    payload = dict(contract_version=contract_version, observer_side=observer_side,
                   own_request_sha256=own_request_sha256, owning_prefix_sha256=owning_prefix_sha256,
                   table_selection_sha256=table_selection_sha256)
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def parse_request(line, observer):
    """The production parse of one literal owning request line (``live_protocol_actor._packet``)."""
    from pokezero.live_protocol_actor import _packet
    return _packet(line, 'p1' if observer == 0 else 'p2')


def adapt_owning(lines):
    """The one format adaptation every protocol reader receives (``effect_probe_device.wire_lines``: the probe battles
    run Custom Game; request lines pass unchanged)."""
    from gpu_engine.effect_probe_device import wire_lines
    return tuple(wire_lines(lines))


def normalisation_class(line):
    """The ``NORMALISATION`` class of one raw owning line, or None for a line that passes unchanged."""
    from gpu_engine import effect_probe_device as dev
    if line.startswith('|debug|'):return 'DEBUG_LINE'
    if line.startswith('|raw|'):return 'RAW_INFOBOX'
    if line == '|-nothing':return 'NOTHING_MESSAGE'
    if line == dev.EV_LIMIT_WARNING:return 'EV_LIMIT_WARNING'
    if line.startswith('|') and line.split('|')[1] in dev.BATTLE_END:return 'BATTLE_END'
    if line.startswith('|tier|'):return 'TIER_HEADER'
    return None


def normalise_owning(lines, *, terminal):
    """One boundary's raw owning lines through ``adapt_owning``, checked against the declared ``NORMALISATION``.

    Returns (adapted lines, omissions): every omitted line and every rewritten header, with its raw index and class.
    The adaptation must equal the declared classes exactly (``NORMALISATION_UNDECLARED`` otherwise), and a battle-end
    line may be omitted only at a boundary the simulator shows as ended (``NORMALISATION_DROPPED_MODEL_EVENT``)."""
    from gpu_engine import effect_probe_device as dev
    lines = list(lines)
    adapted = adapt_owning(lines)
    expected, omitted = [], []
    for index, line in enumerate(lines):
        cls = normalisation_class(line)
        if cls is None:
            expected.append(line)
        elif cls == 'TIER_HEADER':
            expected.append(dev.TIER_LINE)
            if line != dev.TIER_LINE:omitted.append(dict(index=index, line=line, cls=cls, replaced_by=dev.TIER_LINE))
        else:
            omitted.append(dict(index=index, line=line, cls=cls))
    if list(adapted) != expected:
        raise ProofCaptureRefusal('NORMALISATION_UNDECLARED', 'the wire adaptation differs from the declared '
                                                              'normalisation classes')
    if not terminal and any(o['cls'] == 'BATTLE_END' for o in omitted):
        raise ProofCaptureRefusal('NORMALISATION_DROPPED_MODEL_EVENT', 'a battle-end line at a boundary the simulator '
                                                                       'does not show as ended')
    return adapted, omitted


def line_kinds(lines):
    out = set()
    for line in lines:
        parts = line.split('|')
        if len(parts) > 1 and parts[1]:out.add(parts[1])
    return sorted(out)


def branch_witnesses(fresh):
    """AUDIT data (not a proof classifier): each use in one step's new omniscient protocol lines: user, its side,
    move, target, the kinds of the lines that follow it up to the next use or turn boundary, and the outcome flags
    read from them (pure). See ``AUDIT_WITNESS_NOTE``."""
    from gpu_engine import move_proof_contract as mc
    uses, current = [], None
    for line in fresh:
        parts = line.split('|')
        kind = parts[1] if len(parts) > 1 else ''
        if kind == 'move' and len(parts) > 3:
            current = dict(user=parts[2], user_side=mc._ident_side(parts[2]), move=parts[3],
                           target=parts[4] if len(parts) > 4 else '', kinds=[], activations=[])
            uses.append(current)
            continue
        if kind in mc.TURN_BOUNDARY:
            current = None
            continue
        if current is None or not kind:continue
        current['kinds'].append(kind)
        if kind == '-activate' and len(parts) > 3:current['activations'].append(parts[3])
    for use in uses:
        kinds = set(use['kinds'])
        use.update(missed='-miss' in kinds, immune='-immune' in kinds, failed='-fail' in kinds, crit='-crit' in kinds,
                   damaged='-damage' in kinds,
                   protected=any('Protect' in a or 'Detect' in a for a in use['activations']),
                   substitute=any('Substitute' in a for a in use['activations']))
    return uses


def first_mover(uses):
    return uses[0]['user_side'] if uses else None


def hidden_state_sha256(snapshot):
    """SHA-256 of the omniscient simulator state at a boundary (the snapshot without its log tail)."""
    return _sha256(_canonical({k: v for k, v in snapshot.items() if k != 'log_tail'}))


def _is_namedtuple(x):
    return isinstance(x, tuple) and hasattr(x, '_fields')


def _map_tree(fn, tree):
    if tree is None:return None
    if _is_namedtuple(tree):return type(tree)(*(_map_tree(fn, x) for x in tree))
    if isinstance(tree, dict):return {k: _map_tree(fn, v) for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):return type(tree)(_map_tree(fn, x) for x in tree)
    return fn(tree)


def _leaves(tree, out):
    if tree is None:return out
    if _is_namedtuple(tree) or isinstance(tree, (list, tuple)):
        for x in tree:_leaves(x, out)
    elif isinstance(tree, dict):
        for k in sorted(tree):_leaves(tree[k], out)
    else:
        out.append(np.asarray(tree))
    return out


def slice_row(tree, row, batch):
    """The batch-1 tree of one row: every array leaf whose first axis is the engine batch keeps ``row:row+1``."""
    def cut(x):
        a = np.asarray(x)
        return a[row:row + 1].copy() if a.ndim >= 1 and a.shape[0] == batch else a.copy()
    return _map_tree(cut, tree)


def tree_sha256(tree):
    """SHA-256 over every array leaf's dtype, shape and bytes, in tree order. A leaf that is not a numeric or bool
    array (an object array would hash pointers) is refused."""
    h = hashlib.sha256()
    for a in _leaves(tree, []):
        if a.dtype.kind not in 'biufc':raise ValueError(f'tree leaf of dtype {a.dtype} has no byte identity')
        h.update(str(a.dtype).encode() + b'\0' + str(a.shape).encode() + b'\0' + np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def legal_mask_sha256(mask):
    return _sha256(np.ascontiguousarray(np.asarray(mask, dtype=np.bool_)).tobytes())


def canonical_view_fields(raw):
    """Lossless conversion of one reader's arrays to the compared dtypes; anything else is a ReaderRefusal by name."""
    if not isinstance(raw, dict):
        raise ReaderRefusal('VIEW_NOT_A_MAPPING', type(raw).__name__)
    out = {}
    for name, (shape, dtype) in FIELDS.items():
        if name not in raw:raise ReaderRefusal('VIEW_FIELD_MISSING', name)
        a = np.asarray(raw[name])
        if a.shape != shape:raise ReaderRefusal('VIEW_FIELD_SHAPE', f'{name} {a.shape} is not {shape}')
        if dtype.kind == 'b':
            if a.dtype.kind != 'b':raise ReaderRefusal('VIEW_FIELD_DTYPE', f'{name} {a.dtype}')
            out[name] = np.ascontiguousarray(a, dtype=np.bool_)
        elif dtype.kind == 'i':
            if a.dtype.kind not in 'iu':raise ReaderRefusal('VIEW_FIELD_DTYPE', f'{name} {a.dtype}')
            if a.size and (int(a.min()) < 0 or int(a.max()) > np.iinfo(dtype).max):
                raise ReaderRefusal('VIEW_FIELD_RANGE', name)
            out[name] = np.ascontiguousarray(a, dtype=dtype)
        else:
            if a.dtype.kind != 'f':raise ReaderRefusal('VIEW_FIELD_DTYPE', f'{name} {a.dtype}')
            if not np.isfinite(a).all():raise ReaderRefusal('VIEW_FIELD_NONFINITE', name)
            c = a.astype(np.float32)
            if (not np.array_equal(c.astype(np.float64), a.astype(np.float64))
                    or not np.array_equal(np.signbit(c), np.signbit(a))):
                raise ReaderRefusal('VIEW_FIELD_NOT_FLOAT32', name)
            out[name] = np.ascontiguousarray(c)
    return out


def _source_sha256(paths):
    """SHA-256 of one source file, or of the canonical {path: sha256} map of several; None when one is missing."""
    digests = {}
    for p in paths:
        path = Path(p) if Path(p).is_absolute() else ROOT / p
        if not path.is_file():return None
        digests[str(p)] = _sha256(path.read_bytes())
    if len(digests) == 1:return next(iter(digests.values()))
    return _sha256(_canonical(digests))


# ---------------------------------------------------------------------------------------------------- the bridge

class CaptureBridge:
    """The capture-capable simulator bridge (``proof_capture_bridge.cjs``), with move_proof's bridge interface
    (ask, spawn, close). Every reply must carry the bridge's schema and its owning streams; anything less fails."""
    schema = BRIDGE_SCHEMA

    def __init__(self, node, showdown_root):
        self.node, self.root = node, showdown_root
        self.process = subprocess.Popen([node, str(ROOT / 'gpu_engine/proof_capture_bridge.cjs'), str(showdown_root)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def ask(self, **command):
        self.process.stdin.write(json.dumps(command) + '\n')
        self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:raise RuntimeError('proof_capture_bridge.cjs exited')
        reply = json.loads(line)
        if not reply.pop('ok'):raise RuntimeError(reply['error'])
        check_bridge_reply(command, reply)
        return reply

    def spawn(self):
        return CaptureBridge(self.node, self.root)

    def close(self):
        try:
            self.process.stdin.close()
            self.process.wait(timeout=30)
        except Exception:
            self.process.kill()


def _owning_ok(owning):
    return type(owning) is list and len(owning) == 2 and all(
        type(side) is list and all(type(line) is str for line in side) for side in owning)


def check_bridge_reply(command, reply):
    """A capture bridge reply carries its schema, and every battle's owning streams and standing requests."""
    if reply.get('bridge') != BRIDGE_SCHEMA:
        raise ProofCaptureRefusal('BRIDGE_IDENTITY', f'reply names bridge {reply.get("bridge")!r}, not {BRIDGE_SCHEMA}')
    if command.get('cmd') == 'start':
        cases = command.get('cases')
        owning, standing = reply.get('owning'), reply.get('standing')
        if (type(owning) is not list or len(owning) != cases or not all(_owning_ok(o) for o in owning)
                or type(standing) is not list or len(standing) != cases):
            raise ProofCaptureRefusal('OWNING_STREAM_MISSING', 'start reply lacks per-battle owning streams')
    elif command.get('cmd') == 'step':
        for k, result in enumerate(reply.get('results') or []):
            if result is None:continue
            if not _owning_ok(result.get('owning')) or type(result.get('standing')) is not dict:
                raise ProofCaptureRefusal('OWNING_STREAM_MISSING', f'step reply battle {k} lacks owning streams')


# ---------------------------------------------------------------------------------------------------- readers

class TrainingDeviceReader:
    """``engine_device_observation.encode`` (production entry point) on the hook's device public state and trackers,
    one batch row, the observer's own seat; the legal mask is ``transition.action_mask`` of that state.

    The reader holds its own engine table, compiled observation tables and catalog, bound at construction
    (``_bind``); the hook's event carries only their identity tokens, and a view whose tokens are not those of the
    reader's own references is refused (``FOREIGN_TABLES``). Each view reports ``consumed['bound']``: the row, the
    observer, the digests of the sliced device state and trackers it encoded, the digests of its observation tables
    and engine table, its tokens, and the actual legal mask row it passed to ``encode``."""
    name = 'training_device'
    identity = 'gpu_engine.engine_device_observation.encode'
    source_paths = ('gpu_engine/engine_device_observation.py', 'gpu_engine/engine_device_trackers.py')

    def __init__(self, *, engine_table, observation_tables, catalog, table_selection, declaration=None):
        import jax
        import jax.numpy as j
        from gpu_engine import engine_device_observation as encoder, engine_device_trackers as public, transition
        self._bind(engine_table=engine_table, observation_tables=observation_tables, catalog=catalog,
                   table_selection=table_selection, declaration=declaration)
        def observe(state, trackers, side):
            b = state.hp.shape[0]
            owners = j.full((b,), side, j.int32)
            mask = transition.action_mask(state, engine_table)[:, side]
            return encoder.encode(state, public.readout(trackers, owners), observation_tables, observer_sides=owners,
                                  legal_action_mask=mask), mask
        self._observe = jax.jit(observe, static_argnums=2)

    def _bind(self, *, engine_table, observation_tables, catalog, table_selection, declaration=None):
        """The reader's own pre-bound references, their tokens and their content digests (computed once)."""
        self.engine_table, self.observation_tables, self.catalog = engine_table, observation_tables, catalog
        self.declaration = declaration
        self.selection = dict(table_selection)
        self.tokens = dict(table_token=identity_token('table', engine_table),
                           catalog_token=identity_token('catalog', catalog))
        try:
            self.engine_table_sha256 = tree_sha256(engine_table)
            self.observation_tables_sha256 = tree_sha256(observation_tables)
        except ValueError as error:
            raise ProofCaptureRefusal('TABLE_DIGEST', f'the training tables have no byte identity: {error}') from None

    def source_sha256(self):
        return _source_sha256(self.source_paths)

    def begin(self, lane_key, observer):
        return None

    def feed(self, lane_key, observer, lines):
        return None

    def view(self, ctx):
        event = ctx['event']
        if self.declaration is not None and self.declaration.v6_blocks:
            raise ReaderRefusal('V6_BLOCKS_NOT_PRODUCED', 'this producer has no device v6 block writer')
        bindings = event['bindings']
        foreign = sorted(k for k, token in self.tokens.items() if bindings.get(k) != token)
        if foreign:raise ReaderRefusal('FOREIGN_TABLES', f'the event names other objects for {foreign}')
        observer = int(ctx['observer'])
        row, batch = event['lane'], event['engine_lanes']
        state, trackers = slice_row(event['state'], row, batch), slice_row(event['trackers'], row, batch)
        obs, mask = self._observe(state, trackers, observer)
        if int(np.asarray(obs.error)[0]) != 0:
            raise ReaderRefusal('DEVICE_OBSERVATION_ERROR', f'error bits {int(np.asarray(obs.error)[0])}')
        mask_row = np.asarray(mask)[0]
        if mask_row.shape != (9,) or mask_row.dtype != np.bool_:
            raise ReaderRefusal('DEVICE_LEGAL_MASK', f'{mask_row.shape} {mask_row.dtype}')
        fields = {name: np.asarray(getattr(obs, name))[0] for name in FIELDS}
        bound = dict(lane_row=row, observer=observer, device_state_sha256=tree_sha256(state),
                     trackers_sha256=tree_sha256(trackers), observation_tables_sha256=self.observation_tables_sha256,
                     engine_table_sha256=self.engine_table_sha256, legal_action_mask=[bool(x) for x in mask_row],
                     legal_action_mask_sha256=legal_mask_sha256(mask_row), **self.tokens)
        # the request and prefix digests are the ALIGNMENT key of the hook event that delivered this state; ``bound``
        # is the evidence of what was consumed
        consumed = dict(own_request_sha256=ctx['own_request_sha256'], owning_prefix_sha256=ctx['owning_prefix_sha256'],
                        table_selection_sha256=table_selection_sha256(self.selection), bound=bound)
        return dict(fields=fields, blocks={}, consumed=consumed)


class WireFoldReader:
    """``device_protocol_reference.Reference`` per lane and observer: B2's owning fold and the public29 append, fed
    the normalised owning lines with their ``|request|`` packets. A view whose event names another catalog than the
    factory's is refused (``FOREIGN_TABLES``)."""
    name = 'wire_fold'
    identity = 'gpu_engine.device_protocol_reference.Reference'
    source_paths = ('gpu_engine/device_protocol_reference.py',)

    def __init__(self, *, factory, catalog, table_selection, declaration=None):
        if factory.catalog is not catalog:
            raise ProofCaptureRefusal('WIRE_FOLD_CATALOG', 'the reference factory must hold the run catalog')
        self.factory, self.catalog, self.declaration = factory, catalog, declaration
        self.catalog_token = identity_token('catalog', catalog)
        self.selection = dict(table_selection)
        self.refs, self.next_stream = {}, 1

    def source_sha256(self):
        return _source_sha256(self.source_paths)

    def begin(self, lane_key, observer):
        self.refs[(lane_key, observer)] = self.factory.game(owner_side=observer, stream_id=self.next_stream,
                                                            battle_id=lane_key)
        self.next_stream += 1

    def feed(self, lane_key, observer, lines):
        refusal = self.refs[(lane_key, observer)].feed(list(lines))
        if refusal is not None:raise ReaderRefusal('B2_PROTOCOL', json.dumps(refusal, sort_keys=True, default=str))

    def view(self, ctx):
        if self.declaration is not None and self.declaration.v6_blocks:
            raise ReaderRefusal('V6_BLOCKS_NOT_PRODUCED', 'the wire fold has no v6 block writer in this producer')
        if ctx['event']['bindings'].get('catalog_token') != self.catalog_token:
            raise ReaderRefusal('FOREIGN_TABLES', 'the event names another catalog than the reference factory')
        ref = self.refs[(ctx['lane_key'], ctx['observer'])]
        arrays, refusal = ref.view()
        if refusal is not None:raise ReaderRefusal('B2_PROTOCOL', json.dumps(refusal, sort_keys=True, default=str))
        consumed = dict(own_request_sha256=request_sha256(ref.request),
                        owning_prefix_sha256=ref.metadata()['prefix_sha256'],
                        table_selection_sha256=table_selection_sha256(self.selection))
        return dict(fields={name: arrays[name] for name in FIELDS}, blocks={}, consumed=consumed)


class LivePythonReader:
    """The live-play Python reader completed to the v5 tokens and selected v6 blocks by
    ``pokezero.v6_live_python_view`` (written by another batch). The backend comes from
    ``backend_factory(battle_id=..., owner='p1'|'p2', stream_id=...)`` (a production live Python backend, e.g.
    ``live_protocol_actor.PythonReferenceBackend`` with its contract bound) and is fed the normalised owning lines with
    ``ingest``. At a view the reader's public state is read with that module's
    ``capture_python_state(backend, snapshot, label_vocabulary=..., address=..., category_vocabulary_sha256=...)``
    (``snapshot`` carries the literal own request line, the only field ``PythonBackend.encode`` reads; ``address`` is
    ``DecisionAddress(stream, frame, owner)`` with the backend's stream id and the view's ordinal on that lane and
    observer), then ``complete_view(state, declaration)`` returns ``{'fields': {five v5 fields}, 'blocks': {...}}``.
    The label vocabulary and category vocabulary digest are run inputs the producer must be given; without them every
    view is refused as ``LIVE_PYTHON_INPUTS_UNDECLARED``. The module's named refusal (``PythonViewRefused``) is
    recorded as ``LIVE_PYTHON_VIEW_REFUSED``. Absent module: every view is refused as ``LIVE_PYTHON_VIEW_ABSENT``."""
    name = 'live_python'
    identity = 'pokezero.v6_live_python_view.complete_view'

    def __init__(self, *, backend_factory, table_selection, declaration=None, label_vocabulary=None,
                 category_vocabulary_sha256=None):
        self.backend_factory, self.declaration = backend_factory, declaration
        self.label_vocabulary, self.category_vocabulary_sha256 = label_vocabulary, category_vocabulary_sha256
        self.selection = dict(table_selection)
        self.backends, self.hashers, self.streams, self.frames, self.next_stream = {}, {}, {}, {}, 1
        self.absent, self.source_paths, self.complete_view = None, (), None
        self.capture_python_state, self.view_refused = None, None
        try:
            module = importlib.import_module(LIVE_VIEW_MODULE)
            self.complete_view = module.complete_view
            self.capture_python_state = module.capture_python_state
            self.view_refused = module.PythonViewRefused
            self.source_paths = (module.__file__,)
        except (ImportError, AttributeError) as error:
            self.absent = (f'{LIVE_VIEW_MODULE}.complete_view / capture_python_state / PythonViewRefused is not '
                           f'importable ({type(error).__name__}: {error})')

    def source_sha256(self):
        return None if self.absent else _source_sha256(self.source_paths)

    def begin(self, lane_key, observer):
        if self.absent:return
        self.backends[(lane_key, observer)] = self.backend_factory(battle_id=lane_key, owner='p1' if observer == 0 else 'p2',
                                                                   stream_id=self.next_stream)
        self.hashers[(lane_key, observer)] = hashlib.sha256()
        self.streams[(lane_key, observer)], self.frames[(lane_key, observer)] = self.next_stream, 0
        self.next_stream += 1

    def feed(self, lane_key, observer, lines):
        if self.absent:return
        lines = tuple(lines)
        self.backends[(lane_key, observer)].ingest(lines)
        h = self.hashers[(lane_key, observer)]
        for line in lines:h.update((line + '\n').encode())

    def view(self, ctx):
        if self.absent:raise ReaderRefusal('LIVE_PYTHON_VIEW_ABSENT', self.absent)
        if self.label_vocabulary is None or not _hex64(self.category_vocabulary_sha256):
            raise ReaderRefusal('LIVE_PYTHON_INPUTS_UNDECLARED', 'capture_python_state needs the run label vocabulary '
                                                                 'and the category vocabulary sha256')
        from pokezero.v5_contract import DecisionAddress
        key = (ctx['lane_key'], ctx['observer'])
        backend = self.backends[key]
        address = DecisionAddress(self.streams[key], self.frames[key], ctx['observer'])
        self.frames[key] += 1
        snapshot = SimpleNamespace(own_request_line=ctx['request_line'])
        try:
            state = self.capture_python_state(backend, snapshot, label_vocabulary=self.label_vocabulary,
                                              address=address,
                                              category_vocabulary_sha256=self.category_vocabulary_sha256)
            result = self.complete_view(state, self.declaration)
        except self.view_refused as error:
            raise ReaderRefusal('LIVE_PYTHON_VIEW_REFUSED', str(error)) from None
        if not isinstance(result, dict) or set(result) != {'fields', 'blocks'}:
            got = sorted(map(str, result)) if isinstance(result, dict) else type(result).__name__
            raise ReaderRefusal('LIVE_PYTHON_VIEW_KEYS', f"exactly 'fields' and 'blocks' required, got {got}")
        fields, blocks = result['fields'], result['blocks']
        if not isinstance(fields, dict) or set(fields) != set(FIELDS):
            raise ReaderRefusal('LIVE_PYTHON_VIEW_SHAPE', f'fields must hold exactly {sorted(FIELDS)}')
        if not isinstance(blocks, dict):raise ReaderRefusal('LIVE_PYTHON_VIEW_SHAPE', 'blocks must be a mapping')
        owner = 'p1' if ctx['observer'] == 0 else 'p2'
        held = getattr(getattr(backend, 'env', None), '_latest_requests', {}).get(owner)
        if held is None:raise ReaderRefusal('LIVE_PYTHON_REQUEST_ABSENT', 'the backend holds no own request')
        consumed = dict(own_request_sha256=request_sha256(held), owning_prefix_sha256=self.hashers[key].hexdigest(),
                        table_selection_sha256=table_selection_sha256(self.selection))
        return dict(fields=dict(fields), blocks=dict(blocks), consumed=consumed)


def production_readers(*, engine_table, observation_tables, catalog, public29_adapter, live_backend_factory,
                       table_selection, declaration=None, label_vocabulary=None, category_vocabulary_sha256=None):
    """The three readers through their production entry points, on one catalog and one table selection.
    ``label_vocabulary`` and ``category_vocabulary_sha256`` are the live-Python reader's run inputs
    (``v6_live_python_view.capture_python_state``). ``engine_table`` and ``catalog`` must be the very objects the run
    uses (the hook's tokens are compared with theirs)."""
    from gpu_engine.device_protocol_reference import Factory
    return {
        'training_device': TrainingDeviceReader(engine_table=engine_table, observation_tables=observation_tables,
                                                catalog=catalog, table_selection=table_selection, declaration=declaration),
        'wire_fold': WireFoldReader(factory=Factory(catalog, public29_adapter), catalog=catalog,
                                    table_selection=table_selection, declaration=declaration),
        'live_python': LivePythonReader(backend_factory=live_backend_factory, table_selection=table_selection,
                                        declaration=declaration, label_vocabulary=label_vocabulary,
                                        category_vocabulary_sha256=category_vocabulary_sha256),
    }


def resolve_oracle():
    """The independent oracle's expected-view function, or ORACLE_ABSENT by name."""
    try:
        module = importlib.import_module(ORACLE_MODULE)
        oracle = module.expected_view
    except (ImportError, AttributeError) as error:
        raise ProofCaptureRefusal('ORACLE_ABSENT', f'{ORACLE_MODULE}.expected_view is not importable '
                                                   f'({type(error).__name__}: {error})')
    return oracle


# ---------------------------------------------------------------------------------------------------- the recorder

class Recorder:
    """The ``capture=`` callback for ``move_proof._run_scenario``. Call it with each event; it returns True or raises.

    ``scenarios``: the move_proof scenarios this run plays (names unique). ``lane_kinds``: scenario name -> one of
    ``LANE_KINDS``. ``case_ids``: scenario name -> the reducer case ids its views belong to. ``readers``: exactly
    ``READERS`` -> reader objects (``production_readers``). ``oracle``: callable(context) -> {'fields': {name:
    (values, mask)}, 'blocks': {key: values}}. ``table_selection``: the run's table selection; it must name the
    ``vocabulary_sha256`` every event's bindings carry."""

    def __init__(self, *, run_id, scenarios, lane_kinds, case_ids, readers, oracle, table_selection,
                 contract_version=None, declaration=None):
        if type(run_id) is not str or not run_id:raise ValueError('run_id: a non-empty string is required')
        names = [s['name'] for s in scenarios]
        if not names or len(set(names)) != len(names):raise ValueError('scenarios: non-empty, unique names required')
        self.scenarios = {s['name']: s for s in scenarios}
        if set(lane_kinds) != set(names) or any(k not in LANE_KINDS for k in lane_kinds.values()):
            raise ValueError(f'lane_kinds: one of {LANE_KINDS} for exactly every scenario')
        if set(case_ids) != set(names) or any(type(c) not in (list, tuple) or not c or any(type(x) is not str for x in c)
                                              or len(set(c)) != len(c) for c in case_ids.values()):
            raise ValueError('case_ids: a non-empty list of distinct case ids for exactly every scenario')
        if not isinstance(readers, dict) or set(readers) != set(READERS):
            raise ValueError(f'readers: exactly {list(READERS)} required')
        for name, reader in readers.items():
            if getattr(reader, 'name', None) != name:raise ValueError(f'reader {name}: its name attribute differs')
        if not callable(oracle):raise ValueError('oracle: a callable is required')
        if not isinstance(table_selection, dict) or not _hex64(table_selection.get('vocabulary_sha256')):
            raise ValueError('table_selection: a mapping naming the run vocabulary_sha256 is required')
        if contract_version is None:
            from pokezero.v5_contract import TRAINING_CONTRACT_SCHEMA
            contract_version = TRAINING_CONTRACT_SCHEMA
        if type(contract_version) is not str or not contract_version:raise ValueError('contract_version: a string')
        self.run_id, self.readers, self.oracle = run_id, readers, oracle
        self.lane_kinds, self.case_ids = dict(lane_kinds), {k: list(v) for k, v in case_ids.items()}
        self.table_selection = dict(table_selection)
        self.selection_sha = table_selection_sha256(self.table_selection)
        self.contract_version, self.declaration = contract_version, declaration
        self.lanes, self.views, self.entries = {}, [], []
        self.events_seen, self.current, self.training_tables = 0, None, None
        self.finalized, self.summary = False, None

    # -- events -------------------------------------------------------------------------------------------------------
    def __call__(self, event):
        if self.finalized:raise ProofCaptureRefusal('EVENT_AFTER_FINALIZE', 'the recorder is finalized')
        self._check_event(event)
        key = (event['scenario'], event['lane'])
        boundary = event['boundary']
        index = self.events_seen
        self.events_seen += 1
        if boundary == 'initial':
            if key in self.lanes:raise ProofCaptureRefusal('DUPLICATE_INITIAL', f'{key}')
            lane = self._open(event)
            self._begin_event(lane, event, index)
            if not event['live']:
                self._refuse_both(lane, event, f"LANE_NOT_LIVE_AT_INITIAL:{event['lane_status']}")
                self._close(lane, f"LANE_NOT_LIVE_AT_INITIAL:{event['lane_status']}", 'initial')
            else:
                self._boundary(lane, event)
            return True
        lane = self.lanes.get(key)
        if lane is None:raise ProofCaptureRefusal('LOST_BOUNDARY', f'{key}: {boundary} before its initial boundary')
        if boundary == 'scenario_end':
            self._scenario_end(lane, event, index)
            return True
        if lane['closed'] is not None:
            raise ProofCaptureRefusal('EVENT_AFTER_CLOSE', f"{key}: {boundary} after close {lane['closed']['reason']}")
        step = event['step']
        expected = 0 if lane['last_step'] == 'initial' else lane['last_step'] + 1
        if type(step) is not int or step != expected:
            raise ProofCaptureRefusal('LOST_BOUNDARY', f'{key}: step {step!r} where {expected} was due')
        lane['last_step'] = step
        self._begin_event(lane, event, index)
        if boundary == 'lane_closed':
            reason = f"LANE_CLOSED:{event['lane_status']}"
            streams = self._keep_raw_only(lane, event)
            for observer in (0, 1):self._entry(lane, event, observer, 'REFUSED', code=reason, streams=streams[observer])
            self._close(lane, reason, step)
            return True
        lane['compared_steps'] += 1
        terminal = self._boundary(lane, event)
        if event['lane_status'] is not None:
            self._close(lane, f"LANE_STATE_DIVERGED:{event['lane_status']}", step)
        elif not event['live']:
            # a lane closes TERMINAL only on the simulator's positive witness that the battle ended
            self._close(lane, 'TERMINAL' if terminal else 'LANE_ENDED_WITHOUT_SIMULATOR_TERMINAL', step)
        return True

    def _check_event(self, event):
        if type(event) is not dict or event.get('schema') != EVENT_SCHEMA:
            raise ProofCaptureRefusal('EVENT_SCHEMA', f'an exact {EVENT_SCHEMA} dict is required')
        if event.get('boundary') not in BOUNDARIES:raise ProofCaptureRefusal('EVENT_BOUNDARY', repr(event.get('boundary')))
        scenario = self.scenarios.get(event.get('scenario'))
        if scenario is None:raise ProofCaptureRefusal('EVENT_SCENARIO', f"unknown scenario {event.get('scenario')!r}")
        lane = event.get('lane')
        if type(lane) is not int or not 0 <= lane < scenario['lanes'] or event.get('lanes') != scenario['lanes']:
            raise ProofCaptureRefusal('EVENT_LANE', f'lane {lane!r} outside the scenario (padding lanes never capture)')
        bindings = event.get('bindings')
        if (not isinstance(bindings, Mapping) or set(bindings) != set(BINDING_KEYS)
                or any(type(v) is not str for v in bindings.values())):
            raise ProofCaptureRefusal('BINDINGS_NOT_IMMUTABLE', f'the hook must deliver exactly {list(BINDING_KEYS)}, '
                                                                'each a str (identity tokens, never a live object)')
        if event['boundary'] in ('initial', 'step'):
            if bindings.get('vocabulary_sha256') != self.table_selection['vocabulary_sha256']:
                raise ProofCaptureRefusal('TABLE_SELECTION_MISMATCH', 'the event vocabulary is not the selected one')

    def _open(self, event):
        from gpu_engine import move_proof as mp
        scenario = self.scenarios[event['scenario']]
        lane_key = f"{self.run_id}:{event['scenario']}:{event['lane']}"
        teams = mp.lane_teams(scenario, event['lane'])
        identity = dict(run_id=self.run_id, scenario=event['scenario'], lane=event['lane'], case=event['case'],
                        teams_sha256=_sha256(_canonical(teams)), move=event['move'])
        lane = dict(lane_key=lane_key, identity=identity, identity_sha256=_sha256(_canonical(identity)),
                    lane_kind=self.lane_kinds[event['scenario']], prefix=[[], []], raw=[[], []],
                    raw_hash=[hashlib.sha256(), hashlib.sha256()], adapted_hash=[hashlib.sha256(), hashlib.sha256()],
                    refused=[{}, {}], last_step='initial', compared_steps=0, events=0,
                    closed=None, ended=False, final_status=None, final_b2_status=None, deferred=None,
                    log_tail_truncations=None, scenario_end_capture_event_index=None,
                    executed_moves=[set(), set()], steps_planned=scenario['steps'],
                    device_prev=dict(steps_compared=0, steps_len=0, status=None))
        self.lanes[(event['scenario'], event['lane'])] = lane
        for observer in (0, 1):
            for name in READERS:
                try:
                    self.readers[name].begin(lane_key, observer)
                except Exception as error:
                    lane['refused'][observer][name] = self._reason(error)
        return lane

    def _begin_event(self, lane, event, index):
        """The identity fields every entry of this boundary carries, and the boundary's device status record."""
        ordinal = 0 if event['step'] == 'initial' else event['step'] + 1
        self.current = dict(capture_event_index=index, lane_event_index=lane['events'], boundary_kind=event['boundary'],
                            boundary_ordinal=ordinal, device=self._device_boundary(lane, event))
        lane['events'] += 1

    def _device_boundary(self, lane, event):
        """B2's device comparison status at THIS boundary, from the change in the lane's device record since the
        previous boundary (move_proof calls ``Device.compare`` before it emits the boundary). The five-step rule:

        1. ``STATE_DIVERGED`` if state equality failed at this boundary or at an earlier one of the lane;
        2. ``MISMATCH`` if this boundary was compared and the comparison has an open discrepancy;
        3. ``B2_REFUSED`` / ``B2_LIMIT`` if B2 refused at this boundary (the refusal, with its reason, is kept);
        4. ``EXACT`` only if this boundary was actually compared (B2's comparison count rose by one) and nothing is
           open; allow-listed and numeric differences are listed separately;
        5. otherwise ``NOT_COMPARED``, with the reason (a B2 stop at an earlier boundary is never inherited as a
           status)."""
        where = f"{lane['lane_key']} step {event['step']}"
        record = event.get('lane_record')
        device = record.get('device') if isinstance(record, dict) else None
        if (not isinstance(device, dict) or type(device.get('steps_compared')) is not int
                or type(device.get('steps')) is not list):
            raise ProofCaptureRefusal('DEVICE_RECORD_MISSING', f'{where}: the lane record carries no device ledger')
        prev = lane['device_prev']
        delta = device['steps_compared'] - prev['steps_compared']
        before, after = prev['status'], device.get('status')
        refused_here = before is None and after in B2_STOPPED
        if delta not in (0, 1) or len(device['steps']) < prev['steps_len']:
            raise ProofCaptureRefusal('DEVICE_LEDGER_INCONSISTENT', f'{where}: B2 comparison count moved by {delta}')
        new = device['steps'][prev['steps_len']:]
        if any(not isinstance(x, dict) or x.get('step') != event['step'] for x in new) or (new and delta != 1):
            raise ProofCaptureRefusal('DEVICE_LEDGER_INCONSISTENT', f'{where}: a discrepancy entry of another boundary')
        if (after != before and not refused_here) or (refused_here and delta):
            raise ProofCaptureRefusal('DEVICE_LEDGER_INCONSISTENT', f'{where}: B2 status {before!r} -> {after!r}')
        open_ = [_plain(d) for x in new for d in x.get('diffs') or []]
        allowed = [_plain(d) for x in new for d in x.get('allowlisted') or []]
        numeric = [_plain(d) for x in new for d in x.get('numeric') or []]
        # this boundary's equality, and the lane's since its start (move_proof folds each boundary in before emitting)
        state_equal = event.get('state_equal') is True
        cumulative = device.get('state_equal') is True
        reason = None
        if not (state_equal and cumulative):
            status = 'STATE_DIVERGED'
        elif delta and open_:
            status = 'MISMATCH'
        elif refused_here:
            status = after
        elif delta:
            status = 'EXACT'
        else:
            status = 'NOT_COMPARED'
            if before in B2_STOPPED:reason = f'B2_STOPPED_AT_EARLIER_BOUNDARY:{before}'
            elif event['boundary'] == 'lane_closed':reason = f"LANE_CLOSED:{event['lane_status']}"
            elif event['boundary'] == 'initial' and not event['live']:
                reason = f"LANE_NOT_LIVE_AT_INITIAL:{event['lane_status']}"
            else:reason = 'B2_COMPARISON_NOT_PERFORMED'
        lane['device_prev'] = dict(steps_compared=device['steps_compared'], steps_len=len(device['steps']), status=after)
        return dict(status=status, compared=bool(delta), b2_steps_compared_before=prev['steps_compared'],
                    b2_steps_compared_after=device['steps_compared'], b2_steps_compared_delta=delta,
                    discrepancies=open_, allowlisted=allowed, numeric=numeric,
                    allowed_differences=bool(status == 'EXACT' and (allowed or numeric)),
                    allowlisted_review=ALLOWLIST_REVIEW_NOTE if allowed else None,
                    refused_at_this_boundary=refused_here,
                    refusal=_plain(device.get('refusal')) if refused_here else None,
                    b2_status_before=before, b2_status_after=after, state_equal=state_equal,
                    state_equal_since_start=cumulative, not_compared_reason=reason)

    def _scenario_end(self, lane, event, index):
        """The lane's end: an open lane must have run every planned boundary (``EARLY_EXHAUSTION`` otherwise: no
        witnessed terminal or failed closure); a lane closed as a success must end EXACT or DEFERRED; the hook's count
        of compared steps must be the recorder's. The final status, deferred difference and log-tail truncation count
        are kept."""
        key = lane['lane_key']
        if lane['ended']:raise ProofCaptureRefusal('DUPLICATE_SCENARIO_END', key)
        record = event.get('lane_record') if isinstance(event.get('lane_record'), dict) else {}
        final = event['lane_status']
        if lane['closed'] is None:
            executed = 0 if lane['last_step'] == 'initial' else lane['last_step'] + 1
            if executed != lane['steps_planned']:
                raise ProofCaptureRefusal('EARLY_EXHAUSTION', f"{key}: {executed} of {lane['steps_planned']} planned "
                                                              'steps, no witnessed terminal or failed closure')
            self._close(lane, 'STEPS_EXHAUSTED', lane['last_step'])
        if lane['closed']['reason'] in SUCCESS_CLOSURES and not (
                final == 'EXACT' or (type(final) is str and final.startswith('DEFERRED:'))):
            raise ProofCaptureRefusal('SCENARIO_END_DISAGREES', f"{key}: closed {lane['closed']['reason']} but the lane "
                                                                f'ended {final!r}')
        if record.get('steps') != lane['compared_steps']:
            raise ProofCaptureRefusal('LOST_BOUNDARY', f"{key}: the hook compared {record.get('steps')!r} steps, the "
                                                       f"recorder saw {lane['compared_steps']}")
        deferred = record.get('deferred')
        lane.update(ended=True, final_status=final, final_b2_status=event.get('b2_status'),
                    deferred=(dict(cls=_plain(deferred.get('cls')), step=_plain(deferred.get('step')),
                                   diffs=_plain(deferred.get('diffs')))
                              if isinstance(deferred, dict) else None),
                    log_tail_truncations=_plain(event.get('log_tail_truncations')),
                    scenario_end_capture_event_index=index)
        lane['events'] += 1

    @staticmethod
    def _reason(error):
        if isinstance(error, (ReaderRefusal, ProofCaptureRefusal)):return str(error)[:2000]
        coded = _coded_reason(error)
        if coded is not None:return coded
        return f'{type(error).__name__}: {error}'[:2000]

    @staticmethod
    def _oracle_reason(error):
        """The oracle refusal as the verifier's named code (``CODE`` or ``CODE: detail``; mechanic_proof_verify
        ``_NAMED_CODE``): a coded refusal (``proof_oracle.OracleRefusal``, ``ReaderRefusal``) by its own code, never as
        ``'OracleRefusal: ...'``; an uncoded oracle error as ``ORACLE_EXCEPTION`` naming its type and message."""
        if isinstance(error, (ReaderRefusal, ProofCaptureRefusal)):return str(error)[:2000]
        coded = _coded_reason(error)
        if coded is not None:return coded
        return f'ORACLE_EXCEPTION: {type(error).__name__}: {error}'[:2000]

    def _close(self, lane, reason, step):
        lane['closed'] = dict(reason=reason, step=step)

    def _entry(self, lane, event, observer, kind, **extra):
        step_id = f"{lane['lane_key']}:{event['step']}:{observer}"
        cur = self.current
        entry = dict(step_id=step_id, lane_key=lane['lane_key'], step=event['step'], observer=observer, kind=kind,
                     entry_index=len(self.entries), capture_event_index=cur['capture_event_index'],
                     lane_event_index=cur['lane_event_index'], boundary_kind=cur['boundary_kind'],
                     boundary_ordinal=cur['boundary_ordinal'], device=cur['device'], **extra)
        self.entries.append(entry)
        return entry

    def _refuse_both(self, lane, event, code):
        for observer in (0, 1):self._entry(lane, event, observer, 'REFUSED', code=code)

    def _keep_raw_only(self, lane, event):
        """A closed lane's last owning lines, when the bridge sent them: kept in the raw stream (``streams.json``) and
        hashed, never normalised or fed to a reader (the lane is not compared there). None per observer when absent."""
        sim = event.get('simulator')
        if type(sim) is not dict or not _owning_ok(sim.get('owning')):return [None, None]
        out = []
        for observer in (0, 1):
            raw = sim['owning'][observer]
            start = len(lane['raw'][observer])
            lane['raw'][observer].extend(raw)
            for line in raw:lane['raw_hash'][observer].update((line + '\n').encode())
            out.append(dict(raw_delta=[start, start + len(raw)], raw_delta_sha256=prefix_sha256(raw),
                            raw_prefix_sha256=lane['raw_hash'][observer].hexdigest(), adapted_delta_sha256=None,
                            adapted_prefix_sha256=lane['adapted_hash'][observer].hexdigest(), omitted=None,
                            not_fed='LANE_CLOSED: kept raw, not normalised or fed to any reader'))
        return out

    def _boundary(self, lane, event):
        """Both observers' entries at one compared boundary. Returns whether the simulator shows the battle ended."""
        sim = event.get('simulator')
        where = f"{lane['lane_key']} step {event['step']}"
        if type(sim) is not dict or not _owning_ok(sim.get('owning')):
            raise ProofCaptureRefusal('OWNING_STREAM_MISSING', f'{where}: no owning streams (the capture bridge is required)')
        standing, snapshot = sim.get('standing'), sim.get('snapshot')
        if type(standing) is not dict:raise ProofCaptureRefusal('STANDING_MISSING', where)
        if standing.get('flush_error'):raise ProofCaptureRefusal('OWNING_FLUSH_FAILED', f"{where}: {standing['flush_error']}")
        if type(snapshot) is not dict:raise ProofCaptureRefusal('SNAPSHOT_MISSING', where)
        terminal = bool(snapshot.get('ended')) or bool(standing.get('ended'))
        uses = branch_witnesses(sim.get('_fresh') or []) if event['boundary'] == 'step' else []
        mover = first_mover(uses)
        for use in uses:
            if use['user_side'] in (0, 1):lane['executed_moves'][use['user_side']].add(use['move'])
        truncations = event.get('log_tail_truncations')
        truncated_here = (type(truncations) is int and truncations > (lane['log_tail_truncations'] or 0))
        if type(truncations) is int:lane['log_tail_truncations'] = truncations
        if event.get('state') is not None:
            row, batch = event['lane'], event['engine_lanes']
            self.current['row'] = dict(device_state_sha256=tree_sha256(slice_row(event['state'], row, batch)),
                                       trackers_sha256=tree_sha256(slice_row(event['trackers'], row, batch)))
        for observer in (0, 1):
            raw = sim['owning'][observer]
            adapted, omitted = normalise_owning(raw, terminal=terminal)
            start = len(lane['raw'][observer])
            lane['raw'][observer].extend(raw)
            lane['prefix'][observer].extend(adapted)
            for line in raw:lane['raw_hash'][observer].update((line + '\n').encode())
            for line in adapted:lane['adapted_hash'][observer].update((line + '\n').encode())
            streams = dict(raw_delta=[start, start + len(raw)], raw_delta_sha256=prefix_sha256(raw),
                           adapted_delta_sha256=prefix_sha256(adapted),
                           raw_prefix_sha256=lane['raw_hash'][observer].hexdigest(),
                           adapted_prefix_sha256=lane['adapted_hash'][observer].hexdigest(), omitted=omitted)
            for name in READERS:
                if name in lane['refused'][observer]:continue
                try:
                    self.readers[name].feed(lane['lane_key'], observer, adapted)
                except Exception as error:
                    lane['refused'][observer][name] = self._reason(error)
            requests = [line for line in raw if line.startswith('|request|')]
            seat = standing.get(f'p{observer + 1}')
            common = dict(request_lines=requests, replaced=len(requests) > 1, standing=seat, terminal=terminal,
                          audit_branch_witnesses=uses, first_mover=mover, line_kinds=line_kinds(adapted),
                          streams=streams, log_tail_truncations=truncations,
                          log_tail_truncation_in_scenario_step=truncated_here)
            if event['lane_status'] is not None:
                self._entry(lane, event, observer, 'REFUSED', code=f"LANE_STATE_DIVERGED:{event['lane_status']}", **common)
                continue
            if event.get('state_equal') is not True:
                self._entry(lane, event, observer, 'REFUSED', code='PUBLIC_STATE_DIVERGED', **common)
                continue
            if terminal:
                self._entry(lane, event, observer, 'TERMINAL', **common)
                continue
            if not requests:
                raise ProofCaptureRefusal('REQUEST_MISSING', f'{where} observer {observer}: no owning request at a '
                                                             'non-terminal boundary')
            try:
                packet = parse_request(requests[-1], observer)
            except Exception as error:
                raise ProofCaptureRefusal('REQUEST_UNPARSEABLE', f'{where} observer {observer}: {self._reason(error)}')
            if (type(seat) is not dict or bool(seat.get('wait')) != bool(packet.get('wait'))
                    or seat.get('forceSwitch') != packet.get('forceSwitch')):
                raise ProofCaptureRefusal('REQUEST_STANDING_DISAGREES', f'{where} observer {observer}: the literal '
                                                                        f'request and the standing request differ')
            if packet.get('wait'):
                self._entry(lane, event, observer, 'WAIT', **common)
                continue
            if lane['lane_kind'] == 'random_order' and mover is None:
                self._entry(lane, event, observer, 'REFUSED', code='RANDOM_ORDER_BOUNDARY_WITHOUT_MOVER', **common)
                continue
            self._view(lane, event, observer, requests[-1], packet, snapshot, common)
        return terminal

    def _check_training_input(self, event, observer, bound):
        """The training reader's ``bound`` against the event itself: its row, observer, the digests of that row's
        device state and trackers (recomputed here), the event's table and catalog tokens, a well-formed legal mask
        with its digest, and one pair of table digests for the whole run."""
        if not isinstance(bound, dict):
            raise ReaderRefusal('TRAINING_INPUT_UNBOUND', 'the training reader named no bound device input')
        bindings = event['bindings']
        expect = dict(lane_row=event['lane'], observer=observer, **self.current['row'],
                      table_token=bindings['table_token'], catalog_token=bindings['catalog_token'])
        wrong = sorted(k for k, v in expect.items() if bound.get(k) != v)
        mask = bound.get('legal_action_mask')
        if (type(mask) is not list or len(mask) != 9 or any(type(x) is not bool for x in mask)
                or bound.get('legal_action_mask_sha256') != legal_mask_sha256(mask)):
            wrong.append('legal_action_mask')
        wrong += [k for k in ('observation_tables_sha256', 'engine_table_sha256') if not _hex64(bound.get(k))]
        if wrong:raise ReaderRefusal('TRAINING_INPUT_IDENTITY', f'bound input differs from this row: {wrong}')
        tables = (bound['observation_tables_sha256'], bound['engine_table_sha256'])
        if self.training_tables is None:self.training_tables = tables
        elif tables != self.training_tables:
            raise ReaderRefusal('TRAINING_TABLES_CHANGED', 'the training tables differ from the run\'s first view')
        return dict(expect, legal_action_mask=list(mask), legal_action_mask_sha256=bound['legal_action_mask_sha256'],
                    observation_tables_sha256=tables[0], engine_table_sha256=tables[1])

    def _view(self, lane, event, observer, line, packet, snapshot, common):
        own_request, prefix = request_sha256(packet), prefix_sha256(lane['prefix'][observer])
        key = comparison_key(contract_version=self.contract_version, observer_side=observer,
                             own_request_sha256=own_request, owning_prefix_sha256=prefix,
                             table_selection_sha256=self.selection_sha)
        ctx = dict(event=event, lane_key=lane['lane_key'], observer=observer, packet=packet, request_line=line,
                   own_request_sha256=own_request, owning_prefix_sha256=prefix)
        readers, input_keys, training_input = {}, {}, None
        for name in READERS:
            reason = lane['refused'][observer].get(name)
            if reason is None:
                try:
                    got = self.readers[name].view(ctx)
                    fields = canonical_view_fields(got['fields'])
                    blocks = {k: np.asarray(v) for k, v in got['blocks'].items()}
                    consumed = got['consumed']
                    if not all(_hex64(consumed.get(k)) for k in ('own_request_sha256', 'owning_prefix_sha256',
                                                                  'table_selection_sha256')):
                        raise ReaderRefusal('READER_INPUT_IDENTITY', 'the reader named no consumed input digests')
                    if name == 'training_device':
                        training_input = self._check_training_input(event, observer, consumed.get('bound'))
                    readers[name] = dict(fields=fields, blocks=blocks)
                    input_keys[name] = comparison_key(contract_version=self.contract_version, observer_side=observer,
                                                      **{k: consumed[k] for k in ('own_request_sha256',
                                                                                  'owning_prefix_sha256',
                                                                                  'table_selection_sha256')})
                    continue
                except Exception as error:
                    reason = self._reason(error)
            readers[name] = dict(refusal=reason)
            input_keys[name] = _sha256(('REFUSED:' + reason).encode())
        octx = dict(step_id=f"{lane['lane_key']}:{event['step']}:{observer}", observer=observer, request_line=line,
                    packet=packet, owning_lines=tuple(lane['prefix'][observer]), declaration=self.declaration,
                    table_selection=dict(self.table_selection), case_ids=list(self.case_ids[event['scenario']]))
        oracle, oracle_refusal = None, None
        try:
            oracle = self._oracle_view(self.oracle(octx))
        except Exception as error:
            oracle_refusal = self._oracle_reason(error)
        metadata = dict(step_id=octx['step_id'], lane_id=lane['lane_key'], lane_kind=lane['lane_kind'],
                        step_group=f"{self.run_id}:{event['scenario']}:{event['step']}", owner_side=observer,
                        turn=int(snapshot.get('turn') or 0), first_mover=common['first_mover'],
                        owning_prefix_sha256=prefix, own_request_sha256=own_request,
                        contract_version=self.contract_version, table_selection_sha256=self.selection_sha,
                        hidden_state_sha256=hidden_state_sha256(snapshot), reader_input_keys=input_keys,
                        case_ids=list(self.case_ids[event['scenario']]), line_kinds=common['line_kinds'])
        self.views.append(dict(metadata=metadata, readers=readers, oracle=oracle))
        device_input = tree_sha256([slice_row(event['state'], event['lane'], event['engine_lanes']),
                                    slice_row(event['trackers'], event['lane'], event['engine_lanes'])])
        self._entry(lane, event, observer, 'VIEW', view_index=len(self.views) - 1, comparison_key=key,
                    reader_refusals={n: r['refusal'] for n, r in readers.items() if 'refusal' in r},
                    oracle_refusal=oracle_refusal, device_input_sha256=device_input, training_input=training_input,
                    **common)

    def _oracle_view(self, raw):
        if not isinstance(raw, dict) or set(raw) != {'fields', 'blocks'}:
            raise ReaderRefusal('ORACLE_KEYS', 'exactly fields and blocks required')
        fields = {}
        for name, pair in raw['fields'].items():
            if name not in FIELDS or type(pair) not in (tuple, list) or len(pair) != 2:
                raise ReaderRefusal('ORACLE_FIELD', repr(name))
            shape, dtype = FIELDS[name]
            values, mask = np.asarray(pair[0]), np.asarray(pair[1])
            if values.shape != shape or values.dtype != dtype or mask.shape != shape or mask.dtype != np.bool_:
                raise ReaderRefusal('ORACLE_TENSOR', f'{name}: exact shape {shape}, dtype {dtype} and a bool mask required')
            fields[name] = (np.ascontiguousarray(values), np.ascontiguousarray(mask))
        blocks = {k: np.asarray(v) for k, v in raw['blocks'].items()}
        if not any(m.any() for _, m in fields.values()) and not blocks:
            raise ReaderRefusal('ORACLE_EMPTY', 'the oracle asserts no cell')
        return dict(fields=fields, blocks=blocks)

    # -- the end ------------------------------------------------------------------------------------------------------
    def finalize(self):
        """Account for every lane; a lane without its scenario end or a scenario lane never opened is a lost capture."""
        if self.finalized:return self.summary
        for name, scenario in self.scenarios.items():
            for lane_index in range(scenario['lanes']):
                lane = self.lanes.get((name, lane_index))
                if lane is None:raise ProofCaptureRefusal('LOST_LANE', f'{name}:{lane_index} never reached its initial boundary')
                if not lane['ended']:raise ProofCaptureRefusal('LOST_SCENARIO_END', f"{lane['lane_key']}")
        lanes = {}
        for lane in self.lanes.values():
            executed = 0 if lane['last_step'] == 'initial' else lane['last_step'] + 1
            closed = lane['closed']
            not_run = lane['steps_planned'] - executed if closed['reason'] not in SUCCESS_CLOSURES else 0
            lanes[lane['lane_key']] = dict(identity=lane['identity'], identity_sha256=lane['identity_sha256'],
                                           lane_kind=lane['lane_kind'], final_status=lane['final_status'],
                                           final_b2_status=lane['final_b2_status'], closed=closed,
                                           steps_planned=lane['steps_planned'], steps_executed=executed,
                                           compared_steps=lane['compared_steps'], steps_not_run=not_run,
                                           truncated=not_run > 0, deferred=lane['deferred'],
                                           log_tail_truncations=lane['log_tail_truncations'],
                                           scenario_end_capture_event_index=lane['scenario_end_capture_event_index'],
                                           audit_executed_moves=[sorted(s) for s in lane['executed_moves']],
                                           reader_stream_refusals=[dict(r) for r in lane['refused']])
        kinds = Counter(e['kind'] for e in self.entries)
        codes = Counter(e['code'] for e in self.entries if e['kind'] == 'REFUSED')
        device = Counter(e['device']['status'] for e in self.entries)
        self.summary = dict(lanes=lanes, entry_kinds=dict(kinds), refusal_codes=dict(codes),
                            device_boundary_statuses=dict(device), views=len(self.views), events=self.events_seen,
                            numerical_evidence=NUMERICAL_EVIDENCE, audit_witness_note=AUDIT_WITNESS_NOTE)
        self.finalized = True
        return self.summary


# ---------------------------------------------------------------------------------------------------- run and write

def run_public_capture(ep, engine, bridge, metadata, scenarios, move, contract, blockers, device, recorder):
    """Play ``scenarios`` through ``move_proof._run_scenario`` with the recorder as its capture callback. Any error
    fails the run (no scenario is caught and replaced). Returns the scenario results, the recorder's accounting and the
    numerical-evidence refusal."""
    from gpu_engine import move_proof as mp
    if getattr(bridge, 'schema', None) != BRIDGE_SCHEMA:
        raise ProofCaptureRefusal('CAPTURE_BRIDGE_REQUIRED', 'the simulator side must be proof_capture_bridge.cjs')
    if getattr(device, 'narrowing', None) is not None:
        raise ProofCaptureRefusal('SET_POSTERIOR_NARROWING_UNSUPPORTED', 'B2 narrowing changes the device belief tables')
    if [s['name'] for s in scenarios] != list(recorder.scenarios):
        raise ProofCaptureRefusal('SCENARIO_SET', 'the run must play exactly the recorder scenarios, in order')
    results = [mp._run_scenario(ep, engine, bridge, metadata, s, move, contract, blockers, device, capture=recorder)
               for s in scenarios]
    return dict(results=results, accounting=recorder.finalize(), numerical_evidence=NUMERICAL_EVIDENCE)


def _oracle_identity(oracle):
    name = getattr(oracle, 'identity', None)
    if type(name) is str and name:return name
    return f"{getattr(oracle, '__module__', '?')}.{getattr(oracle, '__qualname__', type(oracle).__name__)}"


def streams_document(recorder):
    """The raw owning streams of every lane and observer, as the bridge delivered them, with their raw and adapted
    prefix digests (the same convention as ``prefix_sha256``)."""
    lanes = {}
    for lane in recorder.lanes.values():
        lanes[lane['lane_key']] = [dict(observer=o, raw=list(lane['raw'][o]), raw_sha256=prefix_sha256(lane['raw'][o]),
                                        adapted_sha256=prefix_sha256(lane['prefix'][o])) for o in (0, 1)]
    return dict(schema=STREAMS_SCHEMA, run_id=recorder.run_id, lanes=lanes)


def write_capture(recorder, out_dir):
    """Write ``capture.json``, ``steps/*.npz``, ``streams.json`` and ``ledger.json`` into a fresh folder. Returns their
    digests."""
    if not recorder.finalized:raise ProofCaptureRefusal('NOT_FINALIZED', 'finalize the recorder first')
    if not recorder.views:raise ProofCaptureRefusal('NO_VIEW', 'no actionable request view was recorded')
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if any((out / name).exists() for name in ('capture.json', 'steps', 'ledger.json', 'streams.json')):
        raise ProofCaptureRefusal('OUTPUT_EXISTS', 'the capture folder must be fresh')
    (out / 'steps').mkdir()
    steps = []
    for n, view in enumerate(recorder.views):
        arrays = {}
        for name in READERS:
            record = view['readers'][name]
            if 'refusal' in record:
                arrays[f'{name}__refusal'] = np.array(str(record['refusal']))
                continue
            for field, value in record['fields'].items():arrays[f'{name}__{field}'] = value
            for key, value in record['blocks'].items():arrays[f'{name}__block__{key}'] = value
        if view['oracle'] is not None:
            for field, (values, mask) in view['oracle']['fields'].items():
                arrays[f'{ORACLE}__{field}'] = values
                arrays[f'{ORACLE}__{field}__mask'] = mask
            for key, value in view['oracle']['blocks'].items():arrays[f'{ORACLE}__block__{key}'] = value
        buffer = io.BytesIO()
        np.savez(buffer, **arrays)
        payload = buffer.getvalue()
        relative = f'steps/{n:06d}.npz'
        with (out / relative).open('xb') as stream:
            stream.write(payload)
        steps.append(dict(metadata=view['metadata'], tensors=dict(path=relative, sha256=_sha256(payload))))
    identities, bindings = {}, {}
    for name in READERS:
        reader = recorder.readers[name]
        digest = reader.source_sha256()
        if digest is not None:
            identities[name] = dict(identity=reader.identity, source_sha256=digest)
            bindings[name] = reader.identity
        else:
            bindings[name] = 'ABSENT:' + reader.identity
    bindings[ORACLE] = _oracle_identity(recorder.oracle)
    declaration = recorder.declaration
    doc = dict(schema=CAPTURE_SCHEMA,
               producer=dict(identity='gpu_engine.proof_capture', source_sha256=_sha256(Path(__file__).read_bytes())),
               reader_identities=identities, source_bindings=bindings,
               declaration_blocks=[] if declaration is None else [b.v6_key for b in declaration.v6_blocks],
               declaration_sha256=None if declaration is None or not declaration.v6_blocks else declaration.v6_digest,
               steps=steps)
    capture_bytes = (json.dumps(doc, sort_keys=True, indent=1, allow_nan=False) + '\n').encode()
    with (out / 'capture.json').open('xb') as stream:
        stream.write(capture_bytes)
    streams_bytes = (json.dumps(streams_document(recorder), sort_keys=True, indent=1, allow_nan=False) + '\n').encode()
    with (out / 'streams.json').open('xb') as stream:
        stream.write(streams_bytes)
    ledger = dict(schema=LEDGER_SCHEMA, event_schema=EVENT_SCHEMA, run_id=recorder.run_id,
                  capture_sha256=_sha256(capture_bytes), streams_sha256=_sha256(streams_bytes),
                  contract_version=recorder.contract_version, table_selection=recorder.table_selection,
                  table_selection_sha256=recorder.selection_sha, normalisation=[dict(n) for n in NORMALISATION],
                  device_statuses=list(DEVICE_STATUSES), accounting=recorder.summary, entries=recorder.entries)
    ledger_bytes = (json.dumps(ledger, sort_keys=True, indent=1, allow_nan=False, default=sorted) + '\n').encode()
    with (out / 'ledger.json').open('xb') as stream:
        stream.write(ledger_bytes)
    return dict(capture_sha256=_sha256(capture_bytes), streams_sha256=_sha256(streams_bytes),
                ledger_sha256=_sha256(ledger_bytes), steps=len(steps))
