"""Atomic reply bundles and the single committed-record verification boundary.

All loaders, recovery and store construction consume this verifier. A digest
covers actual arrays and the declared role, binding, census and source groups;
a manifest entry must also equal its committed record, not merely its NPZ hash.

Compatibility covers historical UNBOUND inventories only. A replay-bound Foul Play
record without its request annotation is refused explicitly; the annotation is never
optional for it. The annotation is excluded from model features and training
decisions, but the record and manifest digests, and so the run signature, include it.
"""
from __future__ import annotations

from dataclasses import dataclass
import copy
import hashlib
import io
import math
import os
from pathlib import Path
import tempfile
import zipfile
import zlib

import numpy as np

from . import v5_reply_contract as c

RECORD_SCHEMA = 'pokezero.reply.record.v2'
MANIFEST_SCHEMA = 'pokezero.reply.manifest.v2'
RECORD_KEYS = ('schema', 'ordinal', 'split', 'dataset_sha256', 'binding_sha256', 'source_groups',
               'census', 'status', 'rows', 'execution', 'content_sha256', 'arrays_sha256', 'shard_key')
EXECUTION_KEYS = ('schema', 'source_archive_sha256', 'resources_sha256', 'target', 'inputs_sha256', 'outputs_sha256')
# The Foul Play request annotation (closed schema): one character per committed row in each column, in row order,
# joined to the rows by row_ids_sha256 over the arrays' stable row ids. Derived by the replay child from the request
# the replay consumed for that decision; sealed in the record's execution, so content_sha256 covers it. It is
# excluded from model features and training decisions: it is never a row array, so batches are byte-identical
# with or without it. It is not invisible to training: the loader verifies every record, and the record and
# manifest digests (and so the run signature) include it.
# Compatibility covers historical UNBOUND inventories only: a replay-bound Foul Play record without the annotation
# is refused explicitly; the annotation is never optional for it (PREREG 22:45).
ANNOTATION_MISSING = ('a replay-bound Foul Play record without its request annotation is refused '
                      '(compatibility covers historical unbound inventories only)')
FP_ANNOTATION_SCHEMA = 'pokezero.reply.fp-request-annotation.v1'
FP_ANNOTATION_CODES = dict(availability='osi', chosen_kind='wsm', move_disabled='0123456789abcdef',
                           move_pp_zero='0123456789abcdef', pp_omitted='01', trapped='01', maybe_trapped='01')


def fp_annotated(declared, game):
    """A prepared Foul Play record of a replay-bound inventory carries the annotation; every other record does not."""
    return game['origin'] == 'fp' and 'replay_environment' in declared['binding']['resources']


def check_fp_annotation(annotation, arrays):
    """Shape, join and meaning: each refusal names its cause. A request that offers Struggle beside another usable
    move is recorded as `i` and counted, never refused; an annotation that contradicts its own rows is corrupt."""
    c.keys(annotation, ('schema', 'row_ids_sha256') + tuple(FP_ANNOTATION_CODES))
    n = len(arrays['label'])
    c.require(annotation['schema'] == FP_ANNOTATION_SCHEMA, 'Foul Play request annotation schema differs')
    c.require(all(type(annotation[k]) is str and len(annotation[k]) == n for k in FP_ANNOTATION_CODES),
              'Foul Play request annotation length differs from its rows')
    c.require(all(set(annotation[k]) <= set(codes) for k, codes in FP_ANNOTATION_CODES.items()),
              'Foul Play request annotation holds an unknown code')
    c.require(annotation['row_ids_sha256'] == hashlib.sha256(np.ascontiguousarray(arrays['row_id']).tobytes()).hexdigest(),
              'Foul Play request annotation is joined to other rows')
    labels = [int(x) for x in arrays['label']]; forced = [bool(x) for x in arrays['forced']]
    chosen, available = annotation['chosen_kind'], annotation['availability']
    c.require(all((kind == 'w') == (label >= 4) for kind, label in zip(chosen, labels)),
              'Foul Play request annotation chosen_kind contradicts the row label')
    c.require(all(not f or (kind == 'w' and avail == 'o') for f, kind, avail in zip(forced, chosen, available)),
              'Foul Play request annotation contradicts the forced-switch flag')
    c.require(all(kind != 's' or avail in 'si' for kind, avail in zip(chosen, available)),
              'Foul Play request annotation records a Struggle choice without Struggle availability')
    c.require(all(avail != 's' or label >= 4 or kind == 's' for avail, label, kind in zip(available, labels, chosen)),
              'Foul Play request annotation records a move choice from a Struggle-only request')


@dataclass(frozen=True, init=False)
class Dataset:
    raw: bytes
    sha256: str
    _binding_raw: bytes

    def __init__(self, raw, sha256, expected_binding):
        declared = c.declaration(raw, expected_sha256=sha256, expected_binding=expected_binding)
        object.__setattr__(self, 'raw', raw)
        object.__setattr__(self, 'sha256', sha256)
        object.__setattr__(self, '_binding_raw', c.canonical(expected_binding))
        # Validate the all-role inventory once, not once per shard or minibatch.
        # The cached tree is private; public inspection returns an owned copy.
        object.__setattr__(self, '_declared', declared)
        object.__setattr__(self, 'binding_sha256', c.sha(declared['binding']))

    @property
    def expected_binding(self): return c.document(self._binding_raw)

    def read(self):
        return copy.deepcopy(self._declared)


@c.entrance
def load_dataset(path, *, expected_sha256, expected_binding):
    return Dataset(c.pinned_bytes(path, limit=c.MAX_INVENTORY, expected=expected_sha256),
                   expected_sha256, c.document(c.canonical(expected_binding)))


@c.entrance
def read_arrays(raw):
    """Bound NPY headers and expanded sizes before numpy allocates anything."""
    c.require(type(raw) is bytes and len(raw) <= c.MAX_ARRAY_BYTES, 'bounded array snapshot required')
    try:
        archive = zipfile.ZipFile(io.BytesIO(raw))
        with archive:
            entries = archive.infolist()
            c.require(0 < len(entries) <= 128 and len({x.filename for x in entries}) == len(entries),
                      'unique bounded NPZ inventory required')
            c.require(sum(x.file_size for x in entries) <= c.MAX_ARRAY_BYTES, 'expanded NPZ size limit')
            arrays = {}
            for entry in entries:
                name = entry.filename
                c.require(name.endswith('.npy') and '/' not in name and '\\' not in name
                    and entry.compress_type in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED), 'plain NPZ array required')
                with archive.open(entry) as stream:
                    magic = np.lib.format.read_magic(stream)
                    c.require(magic in ((1, 0), (2, 0)), 'supported NPY header required')
                    reader = (np.lib.format.read_array_header_1_0 if magic == (1, 0)
                              else np.lib.format.read_array_header_2_0)
                    shape, fortran, dtype = reader(stream, max_header_size=4096)
                    c.require(not fortran and dtype.kind in 'bifu' and len(shape) <= 6
                        and all(type(x) is int and 0 <= x <= 2**31-1 for x in shape), 'bounded numeric NPY layout required')
                    size = math.prod(shape) * dtype.itemsize
                    c.require(size <= c.MAX_ARRAY_BYTES and size == entry.file_size-stream.tell(), 'NPY extent differs')
                    data = stream.read(size+1)
                    c.require(len(data) == size, 'truncated NPY data')
                    value = np.frombuffer(data, dtype=dtype).reshape(shape)
                    arrays[name[:-4]] = value
            return arrays
    except (zipfile.BadZipFile, EOFError, RuntimeError, zlib.error) as error:
        raise c.DatasetError('invalid array archive') from error


def content_digest(arrays, record):
    header = {k: v for k, v in record.items() if k not in ('arrays_sha256', 'content_sha256')}
    result = hashlib.sha256(c.canonical(header))
    for key, value in sorted(arrays.items()):
        result.update(c.canonical([key, value.dtype.str, list(value.shape)]))
        result.update(np.ascontiguousarray(value).tobytes())
    return result.hexdigest()


def array_digest(arrays):
    return content_digest(arrays, {})


@c.entrance
def verify_committed_record(record_raw, arrays_raw, *, dataset, manifest_entry=None):
    """One verifier for recovery, direct loading, materialization and training."""
    declared = dataset._declared
    record = c.document(record_raw); c.keys(record, RECORD_KEYS)
    if manifest_entry is not None:
        c.require(record == manifest_entry, 'manifest entry differs from committed record')
    c.require(record['schema'] == RECORD_SCHEMA and record['dataset_sha256'] == dataset.sha256,
              'committed dataset binding differs')
    ordinal = c.integer(record['ordinal'], high=len(declared['games'])-1)
    game = declared['games'][ordinal]
    c.require(record['shard_key'] == f'{ordinal:08d}.bundle' and record['split'] == game['role']
        and record['source_groups'] == [game['split_group']], 'committed source, ordinal or role differs')
    c.require(record['binding_sha256'] == dataset.binding_sha256, 'committed view binding differs')
    c.require(hashlib.sha256(arrays_raw).hexdigest() == c.digest(record['arrays_sha256']), 'committed array bytes differ')
    arrays = read_arrays(arrays_raw)
    execution = record['execution']
    if declared['purpose'] == 'prepared':
        annotated = fp_annotated(declared, game)
        if annotated: c.require(type(execution) is dict and 'annotations' in execution, ANNOTATION_MISSING)
        c.keys(execution, EXECUTION_KEYS + (('annotations',) if annotated else ()))
        if annotated: check_fp_annotation(execution['annotations'], arrays)
        c.require(execution['schema'] == 'pokezero.reply.prepared-source.v1'
            and execution['source_archive_sha256'] == declared['binding']['source_archive_sha256']
            and execution['resources_sha256'] == c.sha(declared['binding']['resources'])
            and execution['target'] == declared['binding']['preparation'], 'prepared execution identity differs')
        c.require(array_digest(arrays) == c.digest(execution['outputs_sha256'])
            and array_digest({k: v for k, v in arrays.items() if not k.startswith('v5_calc.')})
                == c.digest(execution['inputs_sha256']), 'prepared inputs or outputs differ')
    else:
        c.require(execution is None, 'diagnostic publication cannot claim production preparation')
    fitting, partial = c.rows(arrays, dataset=declared, source_ordinals=[ordinal], role=record['split'])
    n = c.integer(record['rows'], high=c.MAX_ROWS)
    c.require(n == len(arrays['label']) and fitting.all(), 'stored rows must be exactly fitting targets')
    census = record['census']
    c.keys(census, ('attempted', 'encoded', 'discarded', 'filtered', 'fitting', 'full', 'partial', 'causes', 'count_known'))
    c.require(type(census['count_known']) is bool, 'typed admission count coverage required')
    for name, value in census.items():
        if name not in ('causes', 'count_known'): c.integer(value)
    c.require(type(census['causes']) is dict and all(type(k) is str and 0 < len(k) <= 160
        and type(v) is int and 0 <= v <= census['attempted'] for k, v in census['causes'].items()),
        'bounded cause census required')
    c.require(census['attempted'] == census['encoded'] + census['discarded']
        and census['encoded'] == census['filtered'] + n
        and census['fitting'] == n == census['full'] + census['partial']
        and census['partial'] == int(partial.sum()), 'committed admission census does not reconcile')
    c.require(record['status'] in ('accepted', 'refused', 'excluded'), 'explicit source status required')
    c.require((record['status'] == 'excluded') == (game['role'] in ('excluded', 'retired', 'unused')),
              'excluded status differs from declared role')
    if record['status'] == 'refused':
        c.require(bool(census['causes']), 'refused source requires an admission cause')
    if record['status'] == 'accepted':
        c.require(census['count_known'], 'accepted decision count must be established')
    if record['status'] != 'accepted':
        c.require(n == 0 and census['encoded'] == 0, 'refused or excluded source has retained rows')
    c.require(content_digest(arrays, record) == c.digest(record['content_sha256']),
              'committed arrays or metadata content digest differs')
    return record, arrays


def atomic_bytes(path, raw):
    path = Path(path)
    with tempfile.NamedTemporaryFile(prefix='.publish-', dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(raw); stream.flush(); os.fsync(stream.fileno())
            os.link(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


@c.entrance
def initialize(directory, *, dataset):
    directory = Path(directory)
    identity = c.canonical(dict(schema=MANIFEST_SCHEMA, dataset_sha256=dataset.sha256))
    if directory.exists():
        c.require((directory/'input.json').is_file(), 'existing build lacks its dataset identity')
        c.require(c.read_bytes(directory/'input.json', limit=1024) == identity, 'resumed dataset differs')
    else:
        directory.mkdir(parents=True)
        atomic_bytes(directory/'input.json', identity)
    return directory


@c.entrance
def save_shard(directory, arrays, *, dataset, ordinal, census, status='accepted'):
    """Raw-array publication is permanently diagnostic, including repacked arrays."""
    c.require(dataset._declared['purpose'] in ('diagnostic', 'authored'),
              'raw arrays cannot publish a fit-capable dataset')
    c.require(dataset._declared['binding']['preparation'] is None,
              'calculator-on rows are published only by the feature repack')
    return _save(directory, arrays, dataset=dataset, ordinal=ordinal, census=census,
                 status=status, execution=None)


@c.entrance
def save_prepared(directory, prepared, *, dataset):
    from .v5_reply_prepare import PreparedSource
    c.require(type(prepared) is PreparedSource, 'immutable prepared source required')
    context = prepared.context
    c.require(context['dataset_sha256'] == dataset.sha256 and dataset._declared['purpose'] == 'prepared',
              'prepared source cannot be relabelled or repacked into another recipe')
    c.require(dataset._declared['binding']['preparation'] is None,
              'calculator-on rows are published only by the feature repack')
    return _save(directory, read_arrays(prepared.arrays_raw), dataset=dataset,
        ordinal=context['ordinal'], census=context['census'], status=context['status'],
        execution=context['execution'])


def _save(directory, arrays, *, dataset, ordinal, census, status, execution):
    directory = initialize(directory, dataset=dataset)
    declared = dataset._declared; c.integer(ordinal, high=len(declared['games'])-1)
    game = declared['games'][ordinal]
    c.rows(arrays, dataset=declared, source_ordinals=[ordinal], role=game['role'])
    buffer = io.BytesIO(); np.savez_compressed(buffer, **arrays); raw = buffer.getvalue()
    record = dict(schema=RECORD_SCHEMA, ordinal=ordinal, split=game['role'], dataset_sha256=dataset.sha256,
        binding_sha256=dataset.binding_sha256, source_groups=[game['split_group']], census=census,
        status=status, execution=execution, rows=len(arrays['label']), shard_key=f'{ordinal:08d}.bundle',
        arrays_sha256=hashlib.sha256(raw).hexdigest())
    record['content_sha256'] = content_digest(arrays, record)
    record_raw = c.canonical(record)
    verify_committed_record(record_raw, raw, dataset=dataset)
    target = directory/record['shard_key']
    if target.exists():
        old, _ = verify_committed_record(c.read_bytes(target/'record.json', limit=c.MAX_DOCUMENT),
            c.read_bytes(target/'rows.npz', limit=c.MAX_ARRAY_BYTES), dataset=dataset)
        c.require(old == record, 'resumed committed source differs')
        return old
    with tempfile.TemporaryDirectory(prefix='.stage-', dir=directory) as tmp:
        staged = Path(tmp)/'bundle'; staged.mkdir()
        atomic_bytes(staged/'rows.npz', raw); atomic_bytes(staged/'record.json', record_raw)
        staged.rename(target)
    return record


@c.entrance
def recover_manifest(directory, *, dataset, complete=False):
    directory = initialize(directory, dataset=dataset)
    records = []
    for bundle in sorted(directory.glob('*.bundle')):
        record, _ = verify_committed_record(c.read_bytes(bundle/'record.json', limit=c.MAX_DOCUMENT),
            c.read_bytes(bundle/'rows.npz', limit=c.MAX_ARRAY_BYTES), dataset=dataset)
        c.require(bundle.name == record['shard_key'], 'bundle ordinal differs')
        records.append(record)
    c.require(len({r['ordinal'] for r in records}) == len(records), 'duplicate committed game')
    if complete:
        c.require([r['ordinal'] for r in records] == list(range(len(dataset._declared['games']))),
                  'dataset roles are not completely accounted for')
    return records


@c.entrance
def publish_manifest(directory, *, dataset):
    records = recover_manifest(directory, dataset=dataset, complete=True)
    raw = c.canonical(dict(schema=MANIFEST_SCHEMA, dataset_sha256=dataset.sha256, records=records))
    c.require(len(raw) <= c.MAX_INVENTORY, 'published inventory exceeds bounded size')
    path = Path(directory)/'manifest.json'
    if path.exists():   # an already-published manifest stays readable under its own pin
        c.require(c.read_bytes(path, limit=c.MAX_INVENTORY) == raw, 'published manifest differs')
    else:
        _require_replay_binding(dataset, records)
        atomic_bytes(path, raw)
    return hashlib.sha256(raw).hexdigest()


def _require_replay_binding(dataset, records):
    """A NEW fit-capable manifest for an inventory containing archive games requires its declaration to
    bind the replay environment, and every committed archive record to have been prepared under it."""
    declared = dataset._declared
    if declared['purpose'] != 'prepared' or not any(g['origin'] == 'fp' for g in declared['games']): return
    resources = declared['binding']['resources']
    c.require('replay_environment' in resources,
              'a new manifest for an inventory with archive games requires a declared replay environment')
    expected = c.sha(resources)
    for record in records:
        if declared['games'][record['ordinal']]['origin'] == 'fp':
            c.require(type(record['execution']) is dict and record['execution']['resources_sha256'] == expected,
                      'an archive record was not prepared under the declared replay environment')


@c.entrance
def columns(rows, *, dataset, ordinal):
    """Normalize encoder output once. Verification never coerces loaded dtypes."""
    declared = dataset._declared; game = declared['games'][ordinal]
    view = declared['binding']; layout = c.row_layout(dict(view, calculator=None, preparation=None))
    arrays = {k: np.empty((len(rows),)+shape, dtype) for k, (shape, dtype) in layout.items()}
    for i, row in enumerate(rows):
        for key in c.OBSERVATIONS: arrays[key][i] = row['obs'][key]
        for key in c.SCALARS:
            if key not in ('game', 'opponent_type'): arrays[key][i] = row[key]
        rating = float(row['rating'])
        arrays['opponent_type'][i] = 5 if game['origin'] == 'fp' else (1 if rating <= 0 else 2 if rating < 1200 else 3 if rating < 1500 else 4)
        arrays['game'][i] = ordinal
        arrays['row_id'][i] = np.frombuffer(c.row_id(game['game_id'], row['seat'], row['decision'], row['imputation']), np.uint8)
    arrays['numeric_features'][:, :23, 34:36] = 0
    # The calculator is added only after this cheap population selection.
    raw_declaration = dict(declared, binding=dict(view, calculator=None, preparation=None))
    fitting, _ = c.rows(arrays, dataset=raw_declaration, source_ordinals=[ordinal], role=game['role'])
    return {k: value[fitting] for k, value in arrays.items()}, fitting
