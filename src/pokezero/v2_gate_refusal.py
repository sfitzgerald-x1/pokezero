"""Durable refusal receipts for the rank-state gates (``--rank-state-digests``).

When a gate refuses, every rank writes one receipt before it exits with ``GATE_REFUSAL_EXIT``. The receipt goes to
``<out>/refusals/<attempt>-c<committed rounds>-rank<rank>.json`` and is created exclusively, so it is never overwritten.
It is bound to:

- the attempt, the launcher's run name;
- the committed round count and the SHA-256 of the committed state pointer at detection;
- the checkpoint concerned.

The receipt carries the EVIDENCE, every rank's digest records as the ranks exchanged them, and the category it implies.
A reader never accepts the category on the writer's word: ``derive_category`` recomputes it from the evidence, and
``checked_receipt`` refuses a receipt whose stated category differs from the derived one. Every value at this JSON
boundary is type-checked exactly, nested values included: a bool is not an int and 1.0 is not 1.

Categories:

- ``agreement``: at a commit, ranks hold different parameters or optimizer state;
- ``restore``: on a resume, a rank's restored state differs from its committed record;
- ``record``: on a resume, a rank could not establish its records (the committed record is missing or malformed, the
  load is not a native resume, or its digests could not be computed); the error text is the evidence;
- ``digest_failed``: a rank could not compute its digests.

Admission (``refuse_uncleared``, called by ``gpu_engine.v2_fused.main`` on a run with ``--rank-state-digests``,
before any learner is created or restored) and the resume check (scripts/v2_resume_check.py) apply ONE rule: they stop
while ``<out>/refusals`` holds ANY entry (a receipt from any attempt or round, valid or not, hidden or partial), while
that path is anything but an absent or genuinely empty plain folder, and while the coordinator's last raw exit record
(``rank-exit.json``) shows the reserved refusal exit or cannot be read. They do not judge whether old evidence was really
a refusal: that judgement is a person's. Clearing is a person's act and no code performs it: move the evidence into
``<out>/refusals-cleared/<UTC timestamp>/`` beside a one-paragraph note of what was investigated.

An admission refusal is itself a ``GateRefusal``: the rank exits with the reserved code, so the coordinator's new raw
record keeps the latch when it replaces the old one.

One limit is not closed: if a pod is killed after a gate has decided and before any durable evidence or reserved exit
escapes, that cannot later be told from an ordinary preemption. A re-admitted Job then reruns the gate from scratch, so
a persistent fault refuses again and a transient one does not.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import stat
import tempfile

SCHEMA = 'v2-gate-refusal.v1'
RESERVED_EXIT = 79          # gpu_engine.v2_distributed.GATE_REFUSAL_EXIT; a test keeps the copies equal
EXIT_RECORD = 'rank-exit.json'
EXIT_RECORD_KEYS = frozenset(('attempt', 'codes', 'coordinator_exit', 'gate_refusal', 'wall_seconds', 'world_size'))
GATES = ('commit_agreement', 'restore')
CATEGORIES = ('agreement', 'restore', 'record', 'digest_failed')
RECEIPT_KEYS = ('attempt', 'category', 'checkpoint_sha256', 'committed_rounds', 'evidence', 'gate', 'rank', 'schema',
                'state_sha256', 'world_size')
ENTRY_KEYS = ('current', 'error', 'rank', 'recorded')
_NAME = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]{0,127}')
_HEX = re.compile(r'[0-9a-f]{64}')
_FILE = re.compile(r'(?P<attempt>[A-Za-z0-9][A-Za-z0-9._-]{0,127})-c(?P<rounds>0|[1-9][0-9]*)-rank(?P<rank>0|[1-9][0-9]*)\.json')


class GateRefusal(ValueError):
    """A rank-state gate refused. The message keeps the gate's own wording."""


class UnclearedRefusal(GateRefusal):
    """Admission refused: the output records gate refusal evidence that no person has cleared. A gate refusal, so the
    rank exits with the reserved code and the latch survives the coordinator's new exit record."""


def checked_attempt(value):
    if type(value) is not str or not _NAME.fullmatch(value):
        raise ValueError('a gate refusal needs the launcher run name as its attempt')
    return value


def _int(value, low=0):
    if type(value) is not int or value < low:
        raise ValueError('a gate refusal field needs a non-negative integer')
    return value


def _hex_or_none(value):
    if value is not None and (type(value) is not str or not _HEX.fullmatch(value)):
        raise ValueError('a gate refusal digest must be a lowercase hexadecimal SHA-256 or null')
    return value


def _entry(value, world_size, gate):
    """One rank's evidence, in one of the forms its gate can produce (v2_fused.committed_rank_state and
    check_restored_rank_state):

    - commit: no committed record, and exactly one of a current record or an error;
    - restore without an error: both records;
    - restore with an error: no current record (it was not established); the committed record may or may not have been.
    """
    from .v2_rank_state import checked_record
    if type(value) is not dict or tuple(sorted(value)) != ENTRY_KEYS:
        raise ValueError('a gate refusal evidence entry needs exactly rank, current, recorded and error')
    rank = _int(value['rank'])
    if rank >= world_size:
        raise ValueError('a gate refusal evidence entry names a rank outside the world')
    for name in ('current', 'recorded'):
        if value[name] is not None:
            checked_record(value[name])
    current, recorded, error = value['current'], value['recorded'], value['error']
    if error is not None and (type(error) is not str or not error):
        raise ValueError('a gate refusal evidence error must be a non-empty string or null')
    if gate == 'commit_agreement':
        if recorded is not None:
            raise ValueError('commit evidence carries no committed record')
        if (current is None) == (error is None):
            raise ValueError('a commit evidence entry needs exactly one of a current record or an error')
    elif error is None:
        if current is None or recorded is None:
            raise ValueError('restore evidence without an error needs both records')
    elif current is not None:
        raise ValueError('a restore evidence entry with an error has no current record')
    return value


def derive_category(gate, evidence, world_size):
    """The refusal this evidence implies, recomputed from the records; ValueError if it implies none."""
    from .v2_rank_state import check_agreement, check_restored
    if gate not in GATES:
        raise ValueError('unknown rank-state gate')
    if type(world_size) is not int or world_size < 1:
        raise ValueError('a gate refusal needs a positive integer world size')
    if type(evidence) is not list or len(evidence) != world_size:
        raise ValueError('a gate refusal needs one evidence entry per rank')
    entries = [_entry(item, world_size, gate) for item in evidence]
    if [item['rank'] for item in entries] != list(range(world_size)):
        raise ValueError('gate refusal evidence must list every rank once, in order')
    if gate == 'commit_agreement':
        if any(item['error'] is not None for item in entries):
            return 'digest_failed'
        try:
            check_agreement([item['current'] for item in entries], world_size)
        except ValueError:
            return 'agreement'
        raise ValueError('the commit evidence shows agreement: it is not a refusal')
    if any(item['error'] is not None for item in entries):
        return 'record'
    for item in entries:
        try:
            check_restored(item['current'], item['recorded'])
        except ValueError:
            return 'restore'
    raise ValueError('the restore evidence shows equal records: it is not a refusal')


def checked_receipt(value):
    """A receipt with every field exactly typed and its category re-derived from its own evidence."""
    if type(value) is not dict or tuple(sorted(value)) != RECEIPT_KEYS:
        raise ValueError('a gate refusal receipt needs exactly its ten fields')
    if value['schema'] != SCHEMA or type(value['schema']) is not str:
        raise ValueError('unknown gate refusal receipt schema')
    checked_attempt(value['attempt'])
    world_size = _int(value['world_size'], 1)
    if _int(value['rank']) >= world_size:
        raise ValueError('a gate refusal receipt names a rank outside the world')
    _int(value['committed_rounds'])
    _hex_or_none(value['state_sha256'])
    _hex_or_none(value['checkpoint_sha256'])
    if type(value['gate']) is not str or type(value['category']) is not str or value['category'] not in CATEGORIES:
        raise ValueError('unknown gate refusal category')
    derived = derive_category(value['gate'], value['evidence'], world_size)
    if derived != value['category']:
        raise ValueError('the stated refusal category differs from the one its evidence implies')
    return value


def _no_constant(name):
    raise ValueError(f'{name} is not a JSON number')


def _unique(pairs):
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError('a gate refusal receipt repeats a member')
    return dict(pairs)


def receipt_name(attempt, committed_rounds, rank):
    return f'{checked_attempt(attempt)}-c{_int(committed_rounds)}-rank{_int(rank)}.json'


def state_sha256(out):
    try:
        return hashlib.sha256((Path(out) / 'state.json').read_bytes()).hexdigest()
    except FileNotFoundError:
        return None


def _encode(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode() + b'\n'


def write_receipt(out, *, attempt, gate, rank, world_size, committed_rounds, checkpoint_sha256, evidence):
    """Derive the category, then create this rank's receipt exclusively and durably. Returns (path, receipt)."""
    receipt = dict(schema=SCHEMA, attempt=attempt, gate=gate, rank=rank, world_size=world_size,
                   committed_rounds=committed_rounds, state_sha256=state_sha256(out),
                   checkpoint_sha256=checkpoint_sha256, evidence=evidence,
                   category=derive_category(gate, evidence, world_size))
    checked_receipt(receipt)
    folder = Path(out) / 'refusals'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / receipt_name(attempt, committed_rounds, rank)
    data = _encode(receipt)
    with tempfile.NamedTemporaryFile(dir=folder, prefix='.', suffix='.partial', delete=False) as stream:
        temporary = Path(stream.name)
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    try:
        os.link(temporary, path)
    except FileExistsError:
        if path.read_bytes() != data:
            raise ValueError(f'a different gate refusal receipt already exists: {path.name}')
    finally:
        temporary.unlink(missing_ok=True)
    descriptor = os.open(folder, os.O_RDONLY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    return path, receipt


def read_receipts(out):
    """Every published receipt in ``<out>/refusals``: ``(valid, invalid, partial)``.

    ``valid`` is a list of ``(name, receipt)``, each re-derived from its own evidence and consistent with its file name.
    ``invalid`` lists ``(name, reason)`` for receipts that fail either. ``partial`` names leftover temporary files from
    an interrupted publication; these are never receipts.
    """
    folder = Path(out) / 'refusals'
    valid, invalid, partial = [], [], []
    if not folder.is_dir():
        return valid, invalid, partial
    for path in sorted(folder.iterdir()):
        name = path.name
        if name.startswith('.'):
            partial.append(name)
            continue
        try:
            match = _FILE.fullmatch(name)
            if match is None or path.is_symlink() or not path.is_file():
                raise ValueError('not a gate refusal receipt file')
            receipt = checked_receipt(json.loads(path.read_bytes(), object_pairs_hook=_unique))
            if (match['attempt'], int(match['rounds']), int(match['rank'])) != (
                    receipt['attempt'], receipt['committed_rounds'], receipt['rank']):
                raise ValueError('the receipt differs from its file name')
            valid.append((name, receipt))
        except (ValueError, OSError) as error:
            invalid.append((name, str(error)))
    return valid, invalid, partial


def clearing_instruction(out):
    """The words that tell a person how to clear recorded refusal evidence; nothing in code follows them."""
    out = Path(out)
    return (f'A person clears it, never code: move every entry of {out / "refusals"}, and {out / EXIT_RECORD} when it '
            f'shows exit {RESERVED_EXIT} or cannot be read, into {out / "refusals-cleared"}/<UTC timestamp>/ beside a '
            'one-paragraph note of what was investigated.')


def uncleared_entries(out):
    """Every entry of ``<out>/refusals``, sorted; ``[]`` only when the path is absent or a genuinely empty plain folder.

    Raises OSError or ValueError when the path exists but is not a plain folder (a file, a link) or cannot be listed.
    """
    folder = Path(out) / 'refusals'
    try:
        mode = os.lstat(folder).st_mode
    except FileNotFoundError:
        return []
    if not stat.S_ISDIR(mode):
        raise ValueError(f'{folder} is not a plain folder')
    return sorted(os.listdir(folder))


def read_exit_record(out):
    """The coordinator's raw exit record for its last attempt, or None when there is none.

    ValueError for any record that cannot be trusted: repeated members, a non-object, unknown members, a missing or
    invalid attempt or world size, an empty or incomplete rank code map, a code that is not an exact integer, or a
    missing or non-integer ``coordinator_exit`` (the coordinator's own return for that attempt). Only runs with
    rank-state digests read these records, and theirs always carry both the attempt and the coordinator exit; a record
    in the older form (codes, wall seconds and world size only) lacks them and so stops.
    """
    try:
        data = (Path(out) / EXIT_RECORD).read_bytes()
    except FileNotFoundError:
        return None
    try:
        record = json.loads(data, object_pairs_hook=_unique, parse_constant=_no_constant)
    except json.JSONDecodeError as error:
        raise ValueError(f'the coordinator exit record is not JSON: {error}') from error
    if type(record) is not dict or not record.keys() <= EXIT_RECORD_KEYS:
        raise ValueError('the coordinator exit record is not an object of its known members')
    attempt = checked_attempt(record.get('attempt'))
    world_size = record.get('world_size')
    if type(world_size) is not int or world_size < 1:
        raise ValueError('the coordinator exit record needs a positive integer world size')
    codes = record.get('codes')
    ranks = {str(rank) for rank in range(world_size)}
    if type(codes) is not dict or not ranks <= codes.keys() or not codes.keys() <= ranks | {'deadline', 'idle'}:
        raise ValueError('the coordinator exit record needs a code for every rank and nothing else but its outcomes')
    if any(type(code) is not int for code in codes.values()):
        raise ValueError('the coordinator exit record has a code that is not an integer')
    coordinator_exit = record.get('coordinator_exit')
    if type(coordinator_exit) is not int:
        raise ValueError("the coordinator exit record needs the coordinator's own exit code as an integer")
    return dict(attempt=attempt, world_size=world_size, codes=dict(codes), coordinator_exit=coordinator_exit)


def admission_findings(out):
    """Every reason recorded in ``out`` that stops admission and resubmission; [] when nothing does."""
    findings = []
    try:
        entries = uncleared_entries(out)
    except (OSError, ValueError) as error:
        findings.append(f'the refusals folder cannot be read ({type(error).__name__}: {error})')
    else:
        if entries:
            shown = ', '.join(entries[:4]) + (', ...' if len(entries) > 4 else '')
            findings.append(f'{len(entries)} entries in {Path(out) / "refusals"} ({shown})')
    try:
        record = read_exit_record(out)
    except (OSError, ValueError) as error:
        findings.append(f'the coordinator exit record cannot be read ({type(error).__name__}: {error})')
    else:
        if record is not None and RESERVED_EXIT in record['codes'].values():
            findings.append(f"attempt {record['attempt']} exited with the reserved refusal code {RESERVED_EXIT}")
        if record is not None and record['coordinator_exit'] == RESERVED_EXIT:
            findings.append(f"attempt {record['attempt']}: the coordinator returned the reserved refusal code "
                            f'{RESERVED_EXIT}')
    return findings


def mark_incomplete_inspection(out, attempt, reason):
    """The coordinator could not inspect the refusal evidence: leave a marker in ``<out>/refusals`` so the finding
    survives even when the raw rank codes were ordinary. Its presence alone stops admission and resubmission (any
    entry does); its contents are for the person reading. Never raises; returns the marker's path, or None when it could
    not be written either."""
    import uuid
    try:
        name = checked_attempt(attempt)
    except ValueError:
        name = 'unnamed'
    try:
        folder = Path(out) / 'refusals'
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / f'{name}-inspection-failed-{uuid.uuid4().hex[:12]}.json'
        with open(path, 'x') as stream:
            stream.write(json.dumps(dict(kind='coordinator-inspection-failed', attempt=attempt, reason=str(reason)),
                                    sort_keys=True) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
        return path
    except Exception:   # noqa: BLE001 - the coordinator still returns the reserved exit
        return None


def refuse_uncleared(out):
    """Admission: refuse while any refusal evidence is recorded in ``out``, whatever its attempt, round or validity."""
    findings = admission_findings(out)
    if findings:
        raise UnclearedRefusal(f'uncleared gate refusals: {"; ".join(findings)}. {clearing_instruction(out)}')
