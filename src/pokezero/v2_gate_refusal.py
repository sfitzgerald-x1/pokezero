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
"""
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile

SCHEMA = 'v2-gate-refusal.v1'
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


def _entry(value, world_size):
    from .v2_rank_state import checked_record
    if type(value) is not dict or tuple(sorted(value)) != ENTRY_KEYS:
        raise ValueError('a gate refusal evidence entry needs exactly rank, current, recorded and error')
    rank = _int(value['rank'])
    if rank >= world_size:
        raise ValueError('a gate refusal evidence entry names a rank outside the world')
    for name in ('current', 'recorded'):
        if value[name] is not None:
            checked_record(value[name])
    if value['error'] is not None and (type(value['error']) is not str or not value['error']):
        raise ValueError('a gate refusal evidence error must be a non-empty string or null')
    return value


def derive_category(gate, evidence, world_size):
    """The refusal this evidence implies, recomputed from the records; ValueError if it implies none."""
    from .v2_rank_state import check_agreement, check_restored
    if gate not in GATES:
        raise ValueError('unknown rank-state gate')
    if type(evidence) is not list or len(evidence) != world_size:
        raise ValueError('a gate refusal needs one evidence entry per rank')
    entries = [_entry(item, world_size) for item in evidence]
    if [item['rank'] for item in entries] != list(range(world_size)):
        raise ValueError('gate refusal evidence must list every rank once, in order')
    if gate == 'commit_agreement':
        if any(item['recorded'] is not None for item in entries):
            raise ValueError('commit evidence carries no committed record')
        if any(item['error'] is not None for item in entries):
            if any(item['current'] is not None for item in entries if item['error'] is not None):
                raise ValueError('a failed digest has no record')
            return 'digest_failed'
        if any(item['current'] is None for item in entries):
            raise ValueError('commit evidence needs every rank\'s record')
        try:
            check_agreement([item['current'] for item in entries], world_size)
        except ValueError:
            return 'agreement'
        raise ValueError('the commit evidence shows agreement: it is not a refusal')
    if any(item['error'] is not None for item in entries):
        return 'record'
    if any(item['current'] is None or item['recorded'] is None for item in entries):
        raise ValueError('restore evidence needs both records for every rank without an error')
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


def _unique(pairs):
    keys = [key for key, _ in pairs]
    if len(set(keys)) != len(keys):
        raise ValueError('a gate refusal receipt repeats a member')
    return dict(pairs)


def _constant(name):
    raise ValueError(f'a gate refusal receipt cannot hold {name}')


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
            receipt = checked_receipt(json.loads(path.read_bytes(), object_pairs_hook=_unique, parse_constant=_constant))
            if (match['attempt'], int(match['rounds']), int(match['rank'])) != (
                    receipt['attempt'], receipt['committed_rounds'], receipt['rank']):
                raise ValueError('the receipt differs from its file name')
            valid.append((name, receipt))
        except (ValueError, OSError) as error:
            invalid.append((name, str(error)))
    return valid, invalid, partial
