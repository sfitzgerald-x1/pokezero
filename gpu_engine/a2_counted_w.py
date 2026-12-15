"""Counted-standard declared W/P verification, sealed equivalence records, evaluator verifier, and negatives.

Three responsibilities for A2 W-construction equivalence and declared-route W/P attestation:

1. Production W and P attestation on the declared route (`verify_declared_readers`, `verify_production_w_stream`,
   `verify_production_p_owner`, `verify_row_digests`): positively checks that production W is built through
   `live_protocol_actor.JaxBackend` on the full declared set source (`sets-24c80eef`, `c77b19b6990ed2e5`) and the
   hash-pinned K1 prior (`50831535...`), that production P is built through `DeclaredSourceConfig` + `PythonBackend`
   (or `PythonReferenceBackend` under law 3), and that every compared row's `readers.W.sha256` and `readers.P.sha256`
   match the views persisted in `d_shards/<unit>.npz`.
2. Strict sealed equivalence record codec (`seal_equivalence`) reusing `a2_schema.check/loads/dumps` and
   `a2_schema.SPECS['seal']` without modifying the frozen schema module.
3. Independent evaluator verifier (`verify_equivalence`) that recomputes every finding from `coordinates.jsonl` and
   from the input parity run's own `seal.json`, `units.jsonl`, `rows.jsonl`, `boundaries.jsonl[.gz]`, and
   `d_shards/*.npz`, never trusting `w_equivalence.json`'s `verdict` or `totals`, and taking `expected_units` from
   the caller (registration).

Unique finding codes (every code is distinct and recomputed independently):
  EQ_SEAL_UNREADABLE            equivalence seal.json is missing, unreadable, or fails pokezero.a2.seal.v2
  EQ_SEAL_MISSING_FILE          a required equivalence file is missing from seal.json
  EQ_SEAL_FILE_ABSENT           a file listed in seal.json is missing from disk
  EQ_SEAL_STALE                 a sealed equivalence file's sha256, bytes, or record count differs from seal.json
  EQ_SEAL_UNEXPECTED_FILE       seal.json lists a file outside the closed equivalence inventory
  EQ_SEAL_UNLISTED_FILE         an unsealed file sits on disk in the equivalence output directory
  EQ_SEAL_DIGEST_MISMATCH       seal.json sha256 differs from the caller's expected bound digest
  EQ_RECORD_INVALID             w_equivalence.json or coordinates.jsonl fails strict schema check or duplicates a coord
  EQ_COORDINATES_DIGEST_MISMATCH coordinates.jsonl sha256, bytes, record count, or per-leg coordinates_sha256 disagrees
  EQ_RUN_SEAL_INVALID           input parity run's seal.json is unreadable, stale, or disagrees with run_seal_sha256
  EQ_NOT_DECLARED_K1            readers or record are not on the declared source + K1 prior with shared catalog
  EQ_BINDING_MISMATCH           exec_id, source_hash, k1_prior_sha256, or run_seal_sha256 disagrees with expected binding
  EQ_EMPTY_RUN                  no units or zero viewed coordinates were compared
  EQ_MISSING_UNIT               an expected/registered unit is missing from legs or input run records
  EQ_EXTRA_UNIT                 an unexpected unit appears outside expected_units
  EQ_DUPLICATE_BOUNDARY         input boundaries.jsonl[.gz] has duplicate (unit, step) entries
  EQ_MISSING_BOUNDARY           exact step coverage failed: a boundary step in 0..request_steps is missing
  EQ_EXTRA_BOUNDARY             an out-of-range step appears for a unit
  EQ_ROW_COVERAGE               input run's rows.jsonl does not cover exact (0..request_steps) x {0, 1}
  EQ_OWNERSHIP_MISMATCH         seat request ownership or boundary_kind disagrees with rows.jsonl or across constructions
  EQ_SEGMENTATION_MISMATCH      public feed segments or request positions differ between production W and lower W
  EQ_REFUSAL_MISMATCH           feed/view refusal presence, payload, or stickiness differs between production W and lower W
  EQ_UNEXPECTED_REFUSAL         a clean declared unit encountered a refusal (never allowed on clean declared units)
  EQ_REFUSAL_COUNTED_AS_VIEWED  a refused coordinate (or missing view digest) was marked viewed or counted in views_compared
  EQ_VIEW_DIFF                  byte equality failed on view arrays, admitted, dtype, shape, or view digest
  EQ_CARRY_DIFF                 observation-relevant carry (fold state, host wire state, or law fold inputs) differs
  EQ_TERMINAL_MISMATCH          terminal lifecycle (terminal_line or held_public_line) differs between constructions
  EQ_LIFECYCLE_MISMATCH         prefix_sha256, lines, request_count, or raw_line_counts differs between constructions
  EQ_RUN_DIGEST_MISMATCH        replayed production W digest or run_row_w_sha256 disagrees with rows.jsonl or d_shards
  EQ_TOTALS_MISMATCH            summary totals, coverage, or per-leg counts disagree with recomputed coordinates
  EQ_FALSE_PASS                 w_equivalence.json or a leg claims PASS despite findings or zero views
"""
import argparse
import gzip
import hashlib
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from . import a2_schema as S

SCHEMA_EQUIVALENCE = 'pokezero.a2.w_equivalence.v2'
SCHEMA_COORD = 'pokezero.a2.w_equivalence_coord.v2'
RULING_K1_PRIOR_SHA256 = '50831535aea4028b7323da4fe8c2de1e3d4b795f30b9a434e70ac3763a05183a'
DECLARED_SOURCE_PIN = 'sets-24c80eef'
DECLARED_SOURCE_HASH = 'c77b19b6990ed2e5'
REQUIRED_FILES = ('w_equivalence.json', 'coordinates.jsonl')
ALLOWED_FILES = frozenset(REQUIRED_FILES)

CODES = frozenset((
    'EQ_SEAL_UNREADABLE', 'EQ_SEAL_MISSING_FILE', 'EQ_SEAL_FILE_ABSENT', 'EQ_SEAL_STALE',
    'EQ_SEAL_UNEXPECTED_FILE', 'EQ_SEAL_UNLISTED_FILE', 'EQ_SEAL_DIGEST_MISMATCH',
    'EQ_RECORD_INVALID', 'EQ_COORDINATES_DIGEST_MISMATCH', 'EQ_RUN_SEAL_INVALID',
    'EQ_NOT_DECLARED_K1', 'EQ_BINDING_MISMATCH', 'EQ_EMPTY_RUN',
    'EQ_MISSING_UNIT', 'EQ_EXTRA_UNIT', 'EQ_DUPLICATE_BOUNDARY', 'EQ_MISSING_BOUNDARY',
    'EQ_EXTRA_BOUNDARY', 'EQ_ROW_COVERAGE', 'EQ_OWNERSHIP_MISMATCH', 'EQ_SEGMENTATION_MISMATCH',
    'EQ_REFUSAL_MISMATCH', 'EQ_UNEXPECTED_REFUSAL', 'EQ_REFUSAL_COUNTED_AS_VIEWED',
    'EQ_VIEW_DIFF', 'EQ_CARRY_DIFF', 'EQ_TERMINAL_MISMATCH', 'EQ_LIFECYCLE_MISMATCH',
    'EQ_RUN_DIGEST_MISMATCH', 'EQ_TOTALS_MISMATCH', 'EQ_FALSE_PASS',
))

SPEC_LIFECYCLE = {
    'prefix_sha256': 'sha256',
    'lines': 'nat',
    'request_count': 'nat',
    'request_positions': ('list', 'nat'),
    'raw_line_counts': ('map', 'nat'),
    'terminal_line': ('opt', 'str'),
    'held_public_line': 'bool',
    'segments': ('list', 'nat'),
    'total_segments': 'nat',
    'refusal': ('opt', 'any'),
}

SPEC_COORD = {
    'schema': ('enum', (SCHEMA_COORD,)),
    'unit': 'str',
    'step': 'nat',
    'seat': ('enum', (0, 1)),
    'boundary_kind': ('enum', S.BOUNDARY_KINDS),
    'requested': 'bool',
    'fed_lines': 'nat',
    'viewed': 'bool',
    'refused': 'bool',
    'backend_view_sha256': ('opt', 'sha256'),
    'lower_view_sha256': ('opt', 'sha256'),
    'run_row_w_sha256': ('opt', 'sha256'),
    'backend_carry_sha256': ('opt', 'sha256'),
    'lower_carry_sha256': ('opt', 'sha256'),
    'backend_lifecycle': SPEC_LIFECYCLE,
    'lower_lifecycle': SPEC_LIFECYCLE,
    'diff_codes': ('list', 'str'),
}

SPEC_LEG = {
    'unit': 'str',
    'unit_kind': 'str',
    'expected_steps': 'nat',
    'boundaries_compared': 'nat',
    'step_range': ('opt', ('tuple', 'nat', 'nat')),
    'exact_step_coverage': 'bool',
    'views_compared': 'nat',
    'refused_coordinates': 'nat',
    'differing_coordinates': 'nat',
    'terminal_lines': ('tuple', ('opt', 'str'), ('opt', 'str')),
    'lower_terminal_lines': ('tuple', ('opt', 'str'), ('opt', 'str')),
    'coordinates_sha256': 'sha256',
    'verdict': ('enum', ('PASS', 'FAIL')),
}

SPEC_FINDING = {'code': 'str', 'where': 'str', 'detail': 'str'}

SPEC_EQUIVALENCE = {
    'schema': ('enum', (SCHEMA_EQUIVALENCE,)),
    'exec_id': 'str',
    'route': ('enum', ('declared',)),
    'verdict': ('enum', ('PASS', 'FAIL')),
    'run_seal_sha256': ('opt', 'sha256'),
    'boundaries_sha256': ('opt', 'sha256'),
    'recipe_sha256': ('opt', 'sha256'),
    'source_binding': 'str',
    'source_hash': ('opt', 'str'),
    'k1_prior_sha256': ('opt', 'sha256'),
    'constructions': {
        'production': 'str',
        'lower': 'str',
        'same_catalog': 'bool',
        'same_k1_prior': 'bool',
        'address_released': 'bool',
    },
    'coverage': {
        'expected_units': 'nat',
        'compared_units': 'nat',
        'missing_units': ('list', 'str'),
        'extra_units': ('list', 'str'),
        'expected_boundaries': 'nat',
        'compared_boundaries': 'nat',
        'expected_coordinates': 'nat',
        'compared_coordinates': 'nat',
    },
    'totals': {
        'units': 'nat',
        'boundaries': 'nat',
        'coordinates': 'nat',
        'views_compared': 'nat',
        'refused_coordinates': 'nat',
        'differing_coordinates': 'nat',
        'findings': 'nat',
    },
    'legs': ('list', SPEC_LEG),
    'findings': ('list', SPEC_FINDING),
    'removed_line_kinds': ('map', 'nat'),
    'coordinates_file': 'str',
    'coordinates_sha256': 'sha256',
    'coordinates_bytes': 'nat',
    'coordinates_records': 'nat',
}


class _LocalFindings:
    def __init__(self):
        self.items = []

    def fail(self, code, where, detail=''):
        self.items.append(dict(code=code, where=str(where), detail=str(detail)))


def _lines(path):
    opener = gzip.open if str(path).endswith('.gz') else open
    with opener(path, 'rt', encoding='utf-8') as fh:
        return fh.read().splitlines()


def _coord_sha(coords):
    h = hashlib.sha256()
    for c in coords:
        h.update(S.dumps(c).encode('utf-8'))
    return h.hexdigest()


# ---------------------------------------------------------------------------------------------------------------
# Task 1: Positive attestation of production W (JaxBackend) and P (DeclaredSourceConfig + PythonBackend) on the
# declared route.

def verify_declared_readers(readers, *, expected_source_hash=DECLARED_SOURCE_HASH,
                            expected_k1_prior_sha256=RULING_K1_PRIOR_SHA256):
    """Positively verify that `readers` holds the declared production W (JaxBackend + K1) and P
    (DeclaredSourceConfig + PythonBackend) constructions on the full declared source. Raises ValueError on any drift."""
    from pokezero.live_protocol_actor import ActorContract
    from pokezero.local_showdown import DeclaredSourceConfig
    from pokezero.recorded_encoder_runner import _k1_prior
    from pokezero import set_posterior_law as LAW
    from .device_protocol_reference import Factory
    from .device_set_posterior import bound_source

    if getattr(readers, 'source_binding', None) != 'DECLARED':
        raise ValueError(f"REFUSE_DECLARED_READERS: source_binding is {getattr(readers, 'source_binding', None)!r}, "
                         "not 'DECLARED'")
    if getattr(readers, 'law_prior', None) is not None or getattr(readers, 'law_prior_sha256', None) is not None:
        raise ValueError('REFUSE_DECLARED_READERS: declared readers must use the K1 prior, never a literal law_prior')
    source_hash = getattr(getattr(getattr(readers, 'source', None), 'metadata', None), 'source_hash', None)
    catalog_hash = getattr(getattr(getattr(readers, 'catalog', None), 'source', None), 'source_hash', None)
    if source_hash != expected_source_hash or catalog_hash != expected_source_hash:
        raise ValueError(f'REFUSE_DECLARED_READERS: source_hash={source_hash!r}, catalog_hash={catalog_hash!r}, '
                         f'expected {expected_source_hash!r}')
    factory = getattr(readers, 'factory', None)
    if not isinstance(factory, Factory):
        raise ValueError(f'REFUSE_DECLARED_READERS: factory is {type(factory).__name__}, not Factory')
    if factory.catalog is not readers.catalog or factory.law_prior is not None:
        raise ValueError('REFUSE_DECLARED_READERS: factory catalog/law_prior disagrees with declared readers')
    if type(factory.contract) is not ActorContract:
        raise ValueError(f'REFUSE_DECLARED_READERS: factory.contract is {type(factory.contract).__name__}, '
                         'exact ActorContract required')
    if factory.contract.belief_set_source_hash != expected_source_hash:
        raise ValueError('REFUSE_DECLARED_READERS: factory.contract belief_set_source_hash differs from declared source')
    law = getattr(readers.catalog.masks, 'set_posterior_law', None)
    k1_sha = None
    if law is not None:
        prior = _k1_prior(bound_source(catalog_hash))
        k1_sha = LAW.prior_sha256(prior)
        if k1_sha != expected_k1_prior_sha256:
            raise ValueError(f'REFUSE_DECLARED_READERS: K1 prior sha256 {k1_sha} != {expected_k1_prior_sha256}')
    p_cfg = getattr(readers, 'python_config', None)
    if type(p_cfg) is not DeclaredSourceConfig:
        raise ValueError(f'REFUSE_DECLARED_READERS: python_config is {type(p_cfg).__name__}, '
                         'exact DeclaredSourceConfig required')
    if p_cfg.set_source != DECLARED_SOURCE_PIN:
        raise ValueError(f'REFUSE_DECLARED_READERS: DeclaredSourceConfig.set_source is {p_cfg.set_source!r}, '
                         f'expected {DECLARED_SOURCE_PIN!r}')
    p_hash = p_cfg.set_source_tables.world.source.metadata.source_hash
    if p_hash != expected_source_hash:
        raise ValueError(f'REFUSE_DECLARED_READERS: P DeclaredSourceConfig source_hash {p_hash!r} != '
                         f'{expected_source_hash!r}')
    return dict(
        source_binding='DECLARED',
        source_hash=source_hash,
        k1_prior_sha256=k1_sha,
        set_posterior_law=law,
        w_backend='pokezero.live_protocol_actor.JaxBackend',
        p_config_type='pokezero.local_showdown.DeclaredSourceConfig',
        p_set_source=p_cfg.set_source,
        p_backend_type='pokezero.live_protocol_actor.PythonReferenceBackend'
        if law is not None else 'pokezero.live_protocol_actor.PythonBackend',
    )


def verify_production_w_stream(stream):
    """Positively check that a W stream is BackendReference over live_protocol_actor.JaxBackend."""
    from pokezero.live_protocol_actor import JaxBackend
    from .device_protocol_reference import BackendReference
    if not isinstance(stream, BackendReference):
        raise ValueError(f'REFUSE_PRODUCTION_W: expected BackendReference, got {type(stream).__name__}')
    if type(stream.backend) is not JaxBackend:
        raise ValueError(f'REFUSE_PRODUCTION_W: expected JaxBackend, got {type(stream.backend).__name__}')
    if stream.adapter is not stream.backend.adapter:
        raise ValueError('REFUSE_PRODUCTION_W: BackendReference.adapter is not backend.adapter')
    return dict(backend='pokezero.live_protocol_actor.JaxBackend', owner=stream.backend.owner,
                encodes=int(getattr(stream, 'backend_encodes', 0)))


def verify_production_p_owner(owner):
    """Positively check that a P owner wraps PythonBackend / PythonReferenceBackend over DeclaredSourceConfig."""
    from pokezero.live_protocol_actor import PythonBackend
    from pokezero.local_showdown import DeclaredSourceConfig
    if owner is None or getattr(owner, 'backend', None) is None:
        raise ValueError('REFUSE_PRODUCTION_P: P owner has no constructed backend')
    if not isinstance(owner.backend, PythonBackend):
        raise ValueError(f'REFUSE_PRODUCTION_P: expected PythonBackend, got {type(owner.backend).__name__}')
    cfg = owner.backend.env.config
    if type(cfg) is not DeclaredSourceConfig:
        raise ValueError(f'REFUSE_PRODUCTION_P: expected DeclaredSourceConfig, got {type(cfg).__name__}')
    return dict(backend=f'{type(owner.backend).__module__}.{type(owner.backend).__name__}',
                owner=owner.owner, set_source=cfg.set_source,
                source_hash=owner.backend.env._belief_set_source.metadata.source_hash)


def verify_row_digests(run_dir, *, findings=None):
    """Verify that a declared parity run recorded production W (JaxBackend + K1) and P (DeclaredSourceConfig +
    PythonBackend) metadata and that every compared row's readers.W.sha256 and readers.P.sha256 equal the exact views
    rebuilt from d_shards/<unit>.npz."""
    run = Path(run_dir)
    f = _LocalFindings() if findings is None else findings
    try:
        run_doc = json.loads((run / 'run.json').read_text())
    except (OSError, ValueError) as error:
        f.fail('EQ_RUN_SEAL_INVALID', 'run.json', error)
        return False, f.items
    constructors = run_doc.get('constructors') or {}
    w_con = run_doc.get('w_constructed') or {}
    p_con = run_doc.get('p_constructed') or {}
    checked_segments = [k for k in ('bridge', 'witness') if k in constructors]
    if not checked_segments:
        f.fail('EQ_NOT_DECLARED_K1', 'run.json', 'no constructors recorded')
    for seg in checked_segments:
        c = constructors.get(seg) or {}
        if c.get('w_ingest') != 'pokezero/live_protocol_actor.py JaxBackend.ingest':
            f.fail('EQ_NOT_DECLARED_K1', f'run.json.constructors.{seg}', f"w_ingest={c.get('w_ingest')!r}")
        pcfg = c.get('p_config') or {}
        if pcfg.get('type') != 'DeclaredSourceConfig' or pcfg.get('set_source') != DECLARED_SOURCE_PIN \
                or pcfg.get('source_hash') != DECLARED_SOURCE_HASH:
            f.fail('EQ_NOT_DECLARED_K1', f'run.json.constructors.{seg}.p_config', repr(pcfg))
        hf = (w_con.get(seg) or {}).get('hostfold_prior') or {}
        if hf.get('prior_sha256') != RULING_K1_PRIOR_SHA256 or not hf.get('equals_ruling'):
            f.fail('EQ_NOT_DECLARED_K1', f'run.json.w_constructed.{seg}.hostfold_prior', repr(hf))
    if p_con and (p_con.get('source_hash') != DECLARED_SOURCE_HASH or not p_con.get('vocabulary_verified')):
        f.fail('EQ_NOT_DECLARED_K1', 'run.json.p_constructed', 'P constructed source_hash or vocabulary_verified invalid')
    rows = S.read(_lines(run / 'rows.jsonl'), 'row')
    units = {u['unit']: u for u in S.read(_lines(run / 'units.jsonl'), 'unit')}
    by_unit = {}
    for r in rows:
        by_unit.setdefault(r['unit'], []).append(r)
    for unit_name, urows in sorted(by_unit.items()):
        u = units.get(unit_name)
        if u is None or not u.get('shard'):
            f.fail('EQ_RUN_DIGEST_MISMATCH', unit_name, 'unit or shard missing')
            continue
        shard_path = run / 'd_shards' / u['shard']
        if not shard_path.is_file():
            f.fail('EQ_RUN_DIGEST_MISMATCH', unit_name, f'shard absent: {u["shard"]}')
            continue
        with np.load(shard_path, allow_pickle=False) as shard:
            for r in urows:
                if r['class'] != 'COMPARED':
                    continue
                where = f"{unit_name}/{r['step']}/{r['seat']}"
                prefix = f"{r['step']}/{r['seat']}/"
                d = {k[len(prefix) + 2:]: shard[k] for k in shard.files if k.startswith(prefix + 'd/')}
                if not d or S.view_digest(d, 29) != r['readers']['D']['sha256']:
                    f.fail('EQ_RUN_DIGEST_MISMATCH', where, 'D shard view disagrees with row readers.D.sha256')
                    continue
                for reader, key, tokens in (('W', 'w', 29), ('P', 'p', 23)):
                    entry = r['readers'][reader]
                    if not entry['present'] or entry['sha256'] is None:
                        f.fail('EQ_RUN_DIGEST_MISMATCH', where, f'{reader} missing on COMPARED row')
                        continue
                    delta = {k[len(prefix) + 2:]: shard[k] for k in shard.files if k.startswith(prefix + key + '/')}
                    try:
                        S.decode_delta(d, delta, tokens, entry['sha256'])
                    except (KeyError, S.SchemaError) as error:
                        f.fail('EQ_RUN_DIGEST_MISMATCH', where, f'{reader} shard delta mismatch: {error}')
    return not f.items, f.items


# ---------------------------------------------------------------------------------------------------------------
# Sealing and independent evaluator verification of W-construction equivalence records.

def seal_equivalence(out_dir, result, coordinates):
    """Write canonical `coordinates.jsonl`, `w_equivalence.json`, and `seal.json` (pokezero.a2.seal.v2) into
    `out_dir`, strictly validated on write. Returns the sha256 of `seal.json`."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    seen = set()
    coord_buf = bytearray()
    for i, coord in enumerate(coordinates):
        S.check(SPEC_COORD, coord, f'coordinates[{i}]')
        key = (coord['unit'], coord['step'], coord['seat'])
        if key in seen:
            raise S.SchemaError('DUPLICATE_COORDINATE', f'coordinates[{i}]', repr(key))
        seen.add(key)
        coord_buf.extend(S.dumps(coord).encode('utf-8'))
    coord_path = out / 'coordinates.jsonl'
    coord_path.write_bytes(bytes(coord_buf))
    coord_sha = hashlib.sha256(coord_buf).hexdigest()

    doc = dict(result)
    doc['coordinates_file'] = 'coordinates.jsonl'
    doc['coordinates_sha256'] = coord_sha
    doc['coordinates_bytes'] = len(coord_buf)
    doc['coordinates_records'] = len(coordinates)
    S.check(SPEC_EQUIVALENCE, doc, 'w_equivalence')
    eq_bytes = S.dumps(doc).encode('utf-8')
    eq_path = out / 'w_equivalence.json'
    eq_path.write_bytes(eq_bytes)

    files = {
        'coordinates.jsonl': dict(sha256=coord_sha, bytes=len(coord_buf), records=len(coordinates)),
        'w_equivalence.json': dict(sha256=hashlib.sha256(eq_bytes).hexdigest(), bytes=len(eq_bytes), records=None),
    }
    seal_doc = dict(schema='pokezero.a2.seal.v2', exec_id=doc['exec_id'], files=files)
    S.check(S.SPECS['seal'], seal_doc, 'seal')
    seal_bytes = S.dumps(seal_doc).encode('utf-8')
    seal_path = out / 'seal.json'
    seal_path.write_bytes(seal_bytes)
    return hashlib.sha256(seal_bytes).hexdigest()


def _check_eq_seal(out, f, expected_seal_sha256):
    seal_path = out / 'seal.json'
    try:
        seal_bytes = seal_path.read_bytes()
        seals = S.read(seal_bytes.decode('utf-8').splitlines(), 'seal')
    except (OSError, UnicodeDecodeError, S.SchemaError, ValueError) as error:
        f.fail('EQ_SEAL_UNREADABLE', 'seal.json', error)
        return None
    if len(seals) != 1:
        f.fail('EQ_SEAL_UNREADABLE', 'seal.json', f'{len(seals)} records')
        return None
    if expected_seal_sha256 is not None:
        actual = hashlib.sha256(seal_bytes).hexdigest()
        if actual != expected_seal_sha256:
            f.fail('EQ_SEAL_DIGEST_MISMATCH', 'seal.json', f'actual {actual}, expected {expected_seal_sha256}')
    files = seals[0]['files']
    for name in REQUIRED_FILES:
        if name not in files:
            f.fail('EQ_SEAL_MISSING_FILE', name)
    for name in sorted(files):
        if name not in ALLOWED_FILES:
            f.fail('EQ_SEAL_UNEXPECTED_FILE', name)
    for name, entry in sorted(files.items()):
        path = out / name
        if not path.is_file():
            f.fail('EQ_SEAL_FILE_ABSENT', name)
            continue
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != entry['sha256'] or len(blob) != entry['bytes']:
            f.fail('EQ_SEAL_STALE', name, 'content differs from seal.json')
        elif entry['records'] is not None:
            recs = sum(1 for line in blob.splitlines() if line.strip())
            if recs != entry['records']:
                f.fail('EQ_SEAL_STALE', name, f'record count {recs} differs from sealed {entry["records"]}')
    on_disk = {str(p.relative_to(out)) for p in out.rglob('*') if p.is_file()}
    for extra in sorted(on_disk - set(files) - {'seal.json'}):
        f.fail('EQ_SEAL_UNLISTED_FILE', extra)
    return seals[0]


def _read_run_seal(run, f, expected_run_seal_sha256, expected_boundaries_sha256):
    seal_path = run / 'seal.json'
    try:
        raw = seal_path.read_bytes()
        seals = S.read(raw.decode('utf-8').splitlines(), 'seal')
    except (OSError, UnicodeDecodeError, S.SchemaError, ValueError) as error:
        f.fail('EQ_RUN_SEAL_INVALID', 'run/seal.json', error)
        return None, None
    if len(seals) != 1:
        f.fail('EQ_RUN_SEAL_INVALID', 'run/seal.json', f'{len(seals)} records')
        return None, None
    actual_sha = hashlib.sha256(raw).hexdigest()
    if expected_run_seal_sha256 is not None and actual_sha != expected_run_seal_sha256:
        f.fail('EQ_RUN_SEAL_INVALID', 'run/seal.json',
               f'actual {actual_sha} != recorded {expected_run_seal_sha256}')
    files = seals[0]['files']
    bname = 'boundaries.jsonl.gz' if (run / 'boundaries.jsonl.gz').exists() else 'boundaries.jsonl'
    for name in ('units.jsonl', 'rows.jsonl', bname):
        entry = files.get(name)
        path = run / name
        if entry is None or not path.is_file():
            f.fail('EQ_RUN_SEAL_INVALID', f'run/{name}', 'missing from run seal or disk')
            continue
        blob = path.read_bytes()
        if hashlib.sha256(blob).hexdigest() != entry['sha256'] or len(blob) != entry['bytes']:
            f.fail('EQ_RUN_SEAL_INVALID', f'run/{name}', 'stale against run/seal.json')
    if expected_boundaries_sha256 is not None:
        bentry = files.get(bname)
        if bentry is None or bentry['sha256'] != expected_boundaries_sha256:
            f.fail('EQ_RUN_SEAL_INVALID', f'run/{bname}', 'boundaries_sha256 differs from run seal')
    return seals[0], bname


def _read_coords(path, f):
    out, seen = [], set()
    try:
        lines = path.read_text(encoding='utf-8').splitlines()
    except (OSError, UnicodeDecodeError) as error:
        f.fail('EQ_RECORD_INVALID', 'coordinates.jsonl', error)
        return None
    for n, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rec = S.check(SPEC_COORD, S.loads(line), f'coordinates[{n}]')
        except (S.SchemaError, ValueError) as error:
            f.fail('EQ_RECORD_INVALID', f'coordinates[{n}]', error)
            return None
        key = (rec['unit'], rec['step'], rec['seat'])
        if key in seen:
            f.fail('EQ_RECORD_INVALID', f'coordinates[{n}]', f'duplicate coordinate {key!r}')
            return None
        seen.add(key)
        out.append(rec)
    return out


def verify_equivalence(out_dir, *, run_dir, expected_units, findings=None, expected_seal_sha256=None,
                       expected_source_hash=DECLARED_SOURCE_HASH, expected_k1_prior_sha256=RULING_K1_PRIOR_SHA256,
                       expected_exec_id=None, allowed_refusals=None):
    """Independent evaluator check of a sealed W-construction equivalence output directory.

    Recomputes every check from `out_dir/coordinates.jsonl` and `run_dir`'s own `seal.json`, `units.jsonl`,
    `rows.jsonl`, `boundaries.jsonl[.gz]`, and `d_shards/*.npz`. Never trusts `w_equivalence.json['verdict']` or
    `totals`, and takes `expected_units` from the caller (registration).
    Returns `(verdict, findings.items, stats)` where verdict is `'PASS'` iff no findings were recorded.
    """
    out, run = Path(out_dir), Path(run_dir)
    f = _LocalFindings() if findings is None else findings
    allowed_ref = set(allowed_refusals or ())
    expected_set = set(expected_units)

    seal = _check_eq_seal(out, f, expected_seal_sha256)
    if seal is None:
        return 'FAIL', f.items, {}

    try:
        eq_lines = (out / 'w_equivalence.json').read_text(encoding='utf-8').splitlines()
        if len(eq_lines) != 1:
            raise S.SchemaError('LINES', 'w_equivalence.json', f'{len(eq_lines)} lines, expected 1')
        doc = S.check(SPEC_EQUIVALENCE, S.loads(eq_lines[0]), 'w_equivalence')
    except (OSError, UnicodeDecodeError, S.SchemaError, ValueError) as error:
        f.fail('EQ_RECORD_INVALID', 'w_equivalence.json', error)
        return 'FAIL', f.items, {}

    coords = _read_coords(out / 'coordinates.jsonl', f)
    if coords is None:
        return 'FAIL', f.items, {}

    coord_blob = (out / 'coordinates.jsonl').read_bytes()
    if (doc['coordinates_file'] != 'coordinates.jsonl'
            or doc['coordinates_sha256'] != hashlib.sha256(coord_blob).hexdigest()
            or doc['coordinates_bytes'] != len(coord_blob)
            or doc['coordinates_records'] != len(coords)):
        f.fail('EQ_COORDINATES_DIGEST_MISMATCH', 'coordinates.jsonl', 'header digest/bytes/records disagree')

    # Declared source + K1 binding checks.
    cons = doc['constructions']
    if (doc['route'] != 'declared' or doc['source_binding'] != 'DECLARED'
            or not cons['same_catalog'] or not cons['same_k1_prior']
            or cons['production'] != 'pokezero.live_protocol_actor.JaxBackend'
            or cons['lower'] != 'pokezero.recorded_encoder_runner.JaxRecordedAdapter'):
        f.fail('EQ_NOT_DECLARED_K1', 'w_equivalence.json', 'constructions/route/source_binding not declared+K1')
    if expected_source_hash is not None and doc['source_hash'] != expected_source_hash:
        f.fail('EQ_NOT_DECLARED_K1', 'source_hash', f"{doc['source_hash']!r} != {expected_source_hash!r}")
    if expected_k1_prior_sha256 is not None and doc['k1_prior_sha256'] != expected_k1_prior_sha256:
        f.fail('EQ_NOT_DECLARED_K1', 'k1_prior_sha256',
               f"{doc['k1_prior_sha256']!r} != {expected_k1_prior_sha256!r}")
    if expected_exec_id is not None and (doc['exec_id'] != expected_exec_id or seal['exec_id'] != expected_exec_id):
        f.fail('EQ_BINDING_MISMATCH', 'exec_id', f"doc={doc['exec_id']!r}, seal={seal['exec_id']!r}")

    # Input parity run verification (seal, units, rows, boundaries, shards).
    run_seal, bname = _read_run_seal(run, f, doc['run_seal_sha256'], doc['boundaries_sha256'])
    if run_seal is None:
        return 'FAIL', f.items, {}
    try:
        run_units = {u['unit']: u for u in S.read(_lines(run / 'units.jsonl'), 'unit')}
        run_rows = S.read(_lines(run / 'rows.jsonl'), 'row')
        run_boundaries_raw = [S.loads(line) for line in _lines(run / bname) if line.strip()]
    except (OSError, S.SchemaError, ValueError) as error:
        f.fail('EQ_RUN_SEAL_INVALID', 'run records', error)
        return 'FAIL', f.items, {}

    rows_by_unit = {}
    for r in run_rows:
        rows_by_unit.setdefault(r['unit'], {})[(r['step'], r['seat'])] = r

    bounds_by_unit = {}
    for b in run_boundaries_raw:
        u_name, step = b['case'], int(b['step'])
        slot = bounds_by_unit.setdefault(u_name, {})
        if step in slot:
            f.fail('EQ_DUPLICATE_BOUNDARY', f'{u_name}/{step}', 'duplicate boundary in run boundaries')
        slot[step] = b

    coords_by_unit = {}
    for c in coords:
        coords_by_unit.setdefault(c['unit'], {})[(c['step'], c['seat'])] = c

    legs_by_unit = {}
    for leg in doc['legs']:
        if leg['unit'] in legs_by_unit:
            f.fail('EQ_RECORD_INVALID', f"legs.{leg['unit']}", 'duplicate leg')
        legs_by_unit[leg['unit']] = leg

    if not expected_set:
        f.fail('EQ_EMPTY_RUN', 'expected_units', 'empty expected unit set')

    observed_units = set(coords_by_unit) | set(legs_by_unit)
    for missing in sorted(expected_set - set(legs_by_unit)):
        f.fail('EQ_MISSING_UNIT', missing, 'missing from legs')
    for missing in sorted(expected_set - set(coords_by_unit)):
        f.fail('EQ_MISSING_UNIT', missing, 'missing from coordinates.jsonl')
    for extra in sorted(observed_units - expected_set):
        f.fail('EQ_EXTRA_UNIT', extra, 'unit outside expected_units')

    total_boundaries = 0
    total_coords = 0
    total_views = 0
    total_refused = 0
    total_diff_coords = 0
    expected_total_boundaries = 0
    expected_total_coords = 0

    for u_name in sorted(expected_set):
        u_rec = run_units.get(u_name)
        if u_rec is None:
            f.fail('EQ_MISSING_UNIT', u_name, 'absent from run/units.jsonl')
            continue
        expected_steps = int(u_rec['request_steps']) + 1
        expected_total_boundaries += expected_steps
        expected_total_coords += 2 * expected_steps
        want_steps = set(range(expected_steps))
        want_coords = {(s, seat) for s in range(expected_steps) for seat in (0, 1)}

        u_rows = rows_by_unit.get(u_name, {})
        if set(u_rows) != want_coords:
            f.fail('EQ_ROW_COVERAGE', u_name,
                   f'rows.jsonl has {len(u_rows)} coords, expected {len(want_coords)} for {expected_steps} steps')

        u_bounds = bounds_by_unit.get(u_name, {})
        for ms in sorted(want_steps - set(u_bounds)):
            f.fail('EQ_MISSING_BOUNDARY', f'{u_name}/{ms}', 'missing from run boundaries.jsonl')
        for xs in sorted(set(u_bounds) - want_steps):
            f.fail('EQ_EXTRA_BOUNDARY', f'{u_name}/{xs}', 'out-of-range step in run boundaries.jsonl')

        u_coords = coords_by_unit.get(u_name, {})
        coord_steps = {s for s, _ in u_coords}
        for ms in sorted(want_steps - coord_steps):
            f.fail('EQ_MISSING_BOUNDARY', f'{u_name}/{ms}', 'missing from equivalence coordinates.jsonl')
        for xs in sorted(coord_steps - want_steps):
            f.fail('EQ_EXTRA_BOUNDARY', f'{u_name}/{xs}', 'out-of-range step in equivalence coordinates.jsonl')
        for s in sorted(want_steps & coord_steps):
            for seat in (0, 1):
                if (s, seat) not in u_coords:
                    f.fail('EQ_MISSING_BOUNDARY', f'{u_name}/{s}/{seat}', 'missing seat coordinate')

        shard_path = None if not u_rec.get('shard') else run / 'd_shards' / u_rec['shard']
        shard = None
        if shard_path is None or not shard_path.is_file():
            f.fail('EQ_RUN_DIGEST_MISMATCH', u_name, 'unit shard absent')
        else:
            shard_sha = hashlib.sha256(shard_path.read_bytes()).hexdigest()
            sealed_shard = run_seal['files'].get(f"d_shards/{u_rec['shard']}", {}).get('sha256')
            if shard_sha != u_rec['shard_sha256'] or shard_sha != sealed_shard:
                f.fail('EQ_RUN_SEAL_INVALID', f"d_shards/{u_rec['shard']}", 'shard sha256 disagrees with unit/run seal')
            shard = np.load(shard_path, allow_pickle=False)

        unit_views = 0
        unit_refused = 0
        unit_diffs = 0
        ordered_u_coords = [u_coords[k] for k in sorted(u_coords)]
        total_boundaries += len(coord_steps)
        total_coords += len(ordered_u_coords)

        try:
            for c in ordered_u_coords:
                step, seat = c['step'], c['seat']
                where = f'{u_name}/{step}/{seat}'
                row = u_rows.get((step, seat))
                bl, ll = c['backend_lifecycle'], c['lower_lifecycle']
                coord_bad = False

                has_refusal = bool(c['refused'] or bl['refusal'] is not None or ll['refusal'] is not None)
                if has_refusal:
                    unit_refused += 1
                    if c['viewed']:
                        f.fail('EQ_REFUSAL_COUNTED_AS_VIEWED', where, 'refused coordinate marked viewed=True')
                        coord_bad = True
                    if (u_name, step, seat) not in allowed_ref:
                        f.fail('EQ_UNEXPECTED_REFUSAL', where,
                               f"backend={bl['refusal']!r}, lower={ll['refusal']!r}")
                        coord_bad = True
                if c['viewed'] and c['boundary_kind'] != 'PR':
                    f.fail('EQ_OWNERSHIP_MISMATCH', where,
                           f"viewed=True on non-PR boundary kind {c['boundary_kind']!r}")
                    coord_bad = True
                if c['viewed']:
                    if c['backend_view_sha256'] is None or c['lower_view_sha256'] is None:
                        f.fail('EQ_REFUSAL_COUNTED_AS_VIEWED', where, 'viewed=True without both view digests')
                        coord_bad = True
                    elif not has_refusal:
                        unit_views += 1

                if bl['refusal'] != ll['refusal']:
                    f.fail('EQ_REFUSAL_MISMATCH', where, f"backend={bl['refusal']!r}, lower={ll['refusal']!r}")
                    coord_bad = True
                if c['backend_view_sha256'] != c['lower_view_sha256']:
                    f.fail('EQ_VIEW_DIFF', where,
                           f"backend={c['backend_view_sha256']}, lower={c['lower_view_sha256']}")
                    coord_bad = True
                if c['backend_carry_sha256'] != c['lower_carry_sha256']:
                    f.fail('EQ_CARRY_DIFF', where,
                           f"backend={c['backend_carry_sha256']}, lower={c['lower_carry_sha256']}")
                    coord_bad = True
                if (bl['segments'] != ll['segments'] or bl['total_segments'] != ll['total_segments']
                        or bl['request_positions'] != ll['request_positions']):
                    f.fail('EQ_SEGMENTATION_MISMATCH', where,
                           f"backend segments={bl['segments']} pos={bl['request_positions']}, "
                           f"lower segments={ll['segments']} pos={ll['request_positions']}")
                    coord_bad = True
                if bl['terminal_line'] != ll['terminal_line'] or bl['held_public_line'] != ll['held_public_line']:
                    f.fail('EQ_TERMINAL_MISMATCH', where,
                           f"backend term={bl['terminal_line']!r} held={bl['held_public_line']}, "
                           f"lower term={ll['terminal_line']!r} held={ll['held_public_line']}")
                    coord_bad = True
                if (bl['prefix_sha256'] != ll['prefix_sha256'] or bl['lines'] != ll['lines']
                        or bl['request_count'] != ll['request_count']
                        or bl['raw_line_counts'] != ll['raw_line_counts']):
                    f.fail('EQ_LIFECYCLE_MISMATCH', where, 'prefix/lines/request_count/raw_line_counts differ')
                    coord_bad = True

                if row is not None:
                    if c['requested'] != row['sim']['requested'] or c['boundary_kind'] != row['boundary_kind']:
                        f.fail('EQ_OWNERSHIP_MISMATCH', where,
                               f"coord requested={c['requested']} kind={c['boundary_kind']}, "
                               f"row requested={row['sim']['requested']} kind={row['boundary_kind']}")
                        coord_bad = True
                    row_w = row['readers']['W']
                    if c['run_row_w_sha256'] != row_w['sha256']:
                        f.fail('EQ_RUN_DIGEST_MISMATCH', where,
                               f"coord run_row_w_sha256={c['run_row_w_sha256']} != row readers.W.sha256={row_w['sha256']}")
                        coord_bad = True
                    if row_w['present'] and row_w['sha256'] is not None:
                        if c['backend_view_sha256'] != row_w['sha256']:
                            f.fail('EQ_RUN_DIGEST_MISMATCH', where,
                                   f"replayed W {c['backend_view_sha256']} != row readers.W.sha256 {row_w['sha256']}")
                            coord_bad = True
                        if shard is not None:
                            prefix = f'{step}/{seat}/'
                            d = {k[len(prefix) + 2:]: shard[k] for k in shard.files if k.startswith(prefix + 'd/')}
                            w_delta = {k[len(prefix) + 2:]: shard[k] for k in shard.files if k.startswith(prefix + 'w/')}
                            try:
                                S.decode_delta(d, w_delta, 29, row_w['sha256'])
                            except (KeyError, S.SchemaError) as error:
                                f.fail('EQ_RUN_DIGEST_MISMATCH', where, f'shard W delta fails digest: {error}')
                                coord_bad = True

                if c['diff_codes']:
                    coord_bad = True
                    for code in c['diff_codes']:
                        if not any(x['code'] == code and x['where'] == where for x in f.items):
                            f.fail(code, where, 'recorded in coordinate diff_codes')
                if coord_bad:
                    unit_diffs += 1
        finally:
            if shard is not None:
                shard.close()

        total_views += unit_views
        total_refused += unit_refused
        total_diff_coords += unit_diffs

        if unit_views == 0:
            f.fail('EQ_EMPTY_RUN', u_name, 'zero viewed coordinates')

        leg = legs_by_unit.get(u_name)
        if leg is not None:
            exact_cov = set(u_coords) == want_coords and set(u_bounds) == want_steps
            if leg['views_compared'] != unit_views:
                code = 'EQ_REFUSAL_COUNTED_AS_VIEWED' if leg['views_compared'] > unit_views and unit_refused > 0 \
                    else 'EQ_TOTALS_MISMATCH'
                f.fail(code, f'leg.{u_name}',
                       f"leg views_compared={leg['views_compared']}, recomputed={unit_views}")
            if (leg['expected_steps'] != expected_steps
                    or leg['boundaries_compared'] != len(coord_steps)
                    or leg['exact_step_coverage'] != exact_cov
                    or leg['refused_coordinates'] != unit_refused
                    or leg['differing_coordinates'] != unit_diffs):
                f.fail('EQ_TOTALS_MISMATCH', f'leg.{u_name}', 'leg counts disagree with recomputed coordinates')
            if leg['coordinates_sha256'] != _coord_sha(ordered_u_coords):
                f.fail('EQ_COORDINATES_DIGEST_MISMATCH', f'leg.{u_name}', 'leg coordinates_sha256 disagrees')
            if leg['verdict'] == 'PASS' and (unit_diffs > 0 or unit_views == 0 or not exact_cov):
                f.fail('EQ_FALSE_PASS', f'leg.{u_name}', 'leg claims PASS despite failures')

    if total_views == 0:
        f.fail('EQ_EMPTY_RUN', 'run', 'zero viewed coordinates across all units')

    want_totals = dict(units=len(expected_set & set(coords_by_unit)), boundaries=total_boundaries,
                       coordinates=total_coords, views_compared=total_views, refused_coordinates=total_refused,
                       differing_coordinates=total_diff_coords)
    for k, v in want_totals.items():
        if doc['totals'][k] != v:
            code = 'EQ_REFUSAL_COUNTED_AS_VIEWED' if k == 'views_compared' and doc['totals'][k] > v and total_refused > 0 \
                else 'EQ_TOTALS_MISMATCH'
            f.fail(code, f'totals.{k}', f"recorded={doc['totals'][k]}, recomputed={v}")

    cov = doc['coverage']
    if (cov['expected_units'] != len(expected_set)
            or cov['expected_boundaries'] != expected_total_boundaries
            or cov['expected_coordinates'] != expected_total_coords
            or cov['compared_boundaries'] != total_boundaries
            or cov['compared_coordinates'] != total_coords):
        f.fail('EQ_TOTALS_MISMATCH', 'coverage', 'coverage counts disagree with recomputed values')

    if doc['verdict'] == 'PASS' and f.items:
        f.fail('EQ_FALSE_PASS', 'w_equivalence.json', f'claims PASS despite {len(f.items)} recomputed finding(s)')

    stats = dict(units=len(expected_set), boundaries=total_boundaries, coordinates=total_coords,
                 views_compared=total_views, refused_coordinates=total_refused,
                 differing_coordinates=total_diff_coords, findings=len(f.items))
    return ('PASS' if not f.items else 'FAIL'), f.items, stats


# ---------------------------------------------------------------------------------------------------------------
# Task 3: Production-path negatives in the style of gpu_engine/a2_slice_mutations.py.

def _reseal_parity_run(run):
    from .observation_parity_gate import seal_run
    seal_path = Path(run) / 'seal.json'
    if seal_path.exists():
        seal_path.unlink()
    seal_run(run)


def _rewrite_boundaries(run, edit_fn):
    run = Path(run)
    gz = (run / 'boundaries.jsonl.gz').exists()
    path = run / ('boundaries.jsonl.gz' if gz else 'boundaries.jsonl')
    rows = [json.loads(line) for line in _lines(path) if line.strip()]
    edited = edit_fn(rows)
    payload = ''.join(S.dumps(r) for r in edited).encode('utf-8')
    if gz:
        path.write_bytes(gzip.compress(payload))
    else:
        path.write_bytes(payload)
    _reseal_parity_run(run)


def mutate_dropped_middle_boundary(run):
    """Drop a middle boundary (step 1 of the first unit with >=3 boundaries) from a real sealed run and re-seal."""
    def edit(rows):
        by_u = {}
        for r in rows:
            by_u.setdefault(r['case'], []).append(int(r['step']))
        target = next((u for u, steps in sorted(by_u.items()) if len(steps) >= 3), None)
        if target is None:
            raise RuntimeError('dropped_middle_boundary requires a unit with at least 3 boundaries')
        steps = sorted(by_u[target])
        mid = steps[len(steps) // 2]
        return [r for r in rows if not (r['case'] == target and int(r['step']) == mid)]
    _rewrite_boundaries(run, edit)


def mutate_refusal_in_boundary(run):
    """Inject an unsupported wire line into a viewed boundary so W refuses, then re-seal the parity run."""
    def edit(rows):
        target = next((r for r in rows if int(r['step']) == 0), rows[0])
        out = []
        for r in rows:
            if r is target:
                r = json.loads(json.dumps(r))
                r['owner_lines'][0] = list(r['owner_lines'][0]) + ['|a2_unsupported_mutation|x']
            out.append(r)
        return out
    _rewrite_boundaries(run, edit)


def mutate_refusal_counted_as_viewed(eq_dir):
    """Mutate a real sealed equivalence output so a refused coordinate claims viewed=True, then re-seal it so the
    fault reaches the evaluator's semantic check."""
    eq_dir = Path(eq_dir)
    doc = S.loads((eq_dir / 'w_equivalence.json').read_text(encoding='utf-8'))
    coords = [S.loads(line) for line in (eq_dir / 'coordinates.jsonl').read_text(encoding='utf-8').splitlines()
              if line.strip()]
    target = next((c for c in coords if c['viewed']), None)
    if target is None:
        raise RuntimeError('refusal_counted_as_viewed requires at least one viewed coordinate')
    target['refused'] = True
    refusal = dict(source='B2_PROTOCOL', kind='MUTATED', column='ALL', reason='ValueError: injected refusal')
    target['backend_lifecycle']['refusal'] = dict(refusal)
    target['lower_lifecycle']['refusal'] = dict(refusal)
    target['viewed'] = True      # the forbidden lie: a refused coordinate still claimed as viewed
    # Re-hash per-leg coordinates_sha256 and re-seal so seal checks pass and the semantic check fires.
    by_u = {}
    for c in coords:
        by_u.setdefault(c['unit'], []).append(c)
    for leg in doc['legs']:
        leg['coordinates_sha256'] = _coord_sha(sorted(by_u[leg['unit']], key=lambda x: (x['step'], x['seat'])))
    seal_equivalence(eq_dir, doc, coords)


def mutate_stale_seal(eq_dir):
    """Modify w_equivalence.json without re-sealing so EQ_SEAL_STALE fires."""
    path = Path(eq_dir) / 'w_equivalence.json'
    path.write_bytes(path.read_bytes() + b'\n')


def _one_cell_perturb(arrays, unit, step, seat, state):
    """Perturb exactly one cell of the first viewed coordinate's lower W output."""
    if state['done']:
        return arrays
    state['done'] = True
    out = dict(arrays)
    arr = np.asarray(out['numeric_features']).copy()
    arr[0, 0] = np.float32(arr[0, 0] + np.float32(1.0))
    out['numeric_features'] = arr
    return out


def run_negatives(run_dir, *, readers, expected_units=None, lower_builder=None, allow_legacy_lower=False,
                  eq_out_dir=None):
    """Run clean equivalence + all production-path negatives on copies of a real sealed parity run.

    Negatives (every one asserts its exact code):
      1. dropped_middle_boundary       -> EQ_MISSING_BOUNDARY
      2. refusal_never_counted_viewed  -> EQ_UNEXPECTED_REFUSAL (with viewed=False, refused=True)
      3. refusal_counted_as_viewed     -> EQ_REFUSAL_COUNTED_AS_VIEWED (re-sealed equivalence record)
      4. one_cell_output_diff          -> EQ_VIEW_DIFF
      5. stale_seal                    -> EQ_SEAL_STALE
    """
    from . import a2_construction_equivalence as E
    run_dir = Path(run_dir)
    if expected_units is None:
        expected_units = sorted(E.expected_units(run_dir))

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        def _reset_factory():
            if hasattr(readers.factory, 'streams'):
                readers.factory.streams.clear()
            if hasattr(readers.factory, 'battles'):
                readers.factory.battles.clear()

        _reset_factory()
        clean_eq = Path(eq_out_dir) if eq_out_dir is not None else tmp / 'clean_eq'
        clean_res, clean_coords = E.run_on_dir(readers, run_dir, expected=expected_units,
                                               lower_builder=lower_builder, allow_legacy_lower=allow_legacy_lower)
        seal_sha = seal_equivalence(clean_eq, clean_res, clean_coords)
        v_clean, f_clean, s_clean = verify_equivalence(
            clean_eq, run_dir=run_dir, expected_units=expected_units, expected_seal_sha256=seal_sha)
        row_ok, row_findings = verify_row_digests(run_dir)
        out = dict(
            clean=dict(verdict=v_clean, seal_sha256=seal_sha, findings=f_clean[:20], stats=s_clean,
                       row_digests_ok=row_ok, row_digest_findings=row_findings[:20]),
        )
        all_ok = (v_clean == 'PASS' and row_ok)

        # 1. Dropped middle boundary -> EQ_MISSING_BOUNDARY
        _reset_factory()
        c1 = tmp / 'drop_mid_run'
        shutil.copytree(run_dir, c1)
        mutate_dropped_middle_boundary(c1)
        r1, coords1 = E.run_on_dir(readers, c1, expected=expected_units, lower_builder=lower_builder,
                                   allow_legacy_lower=allow_legacy_lower)
        eq1 = tmp / 'drop_mid_eq'
        seal_equivalence(eq1, r1, coords1)
        v1, f1, _ = verify_equivalence(eq1, run_dir=c1, expected_units=expected_units)
        codes1 = sorted({x['code'] for x in r1['findings']} | {x['code'] for x in f1})
        hit1 = r1['verdict'] == 'FAIL' and v1 == 'FAIL' and 'EQ_MISSING_BOUNDARY' in codes1
        out['dropped_middle_boundary'] = dict(run_verdict=r1['verdict'], verify_verdict=v1, codes=codes1,
                                              expected=['EQ_MISSING_BOUNDARY'], passed=hit1)
        all_ok = all_ok and hit1

        # 2. Runtime refusal never counted as viewed -> EQ_UNEXPECTED_REFUSAL, viewed=False
        _reset_factory()
        c2 = tmp / 'refusal_run'
        shutil.copytree(run_dir, c2)
        mutate_refusal_in_boundary(c2)
        r2, coords2 = E.run_on_dir(readers, c2, expected=expected_units, lower_builder=lower_builder,
                                   allow_legacy_lower=allow_legacy_lower)
        eq2 = tmp / 'refusal_eq'
        seal_equivalence(eq2, r2, coords2)
        v2, f2, _ = verify_equivalence(eq2, run_dir=c2, expected_units=expected_units)
        codes2 = sorted({x['code'] for x in r2['findings']} | {x['code'] for x in f2})
        refused_never_viewed = any(c['refused'] for c in coords2) and not any(c['refused'] and c['viewed'] for c in coords2)
        hit2 = (r2['verdict'] == 'FAIL' and v2 == 'FAIL' and refused_never_viewed
                and 'EQ_UNEXPECTED_REFUSAL' in codes2)
        out['refusal_never_counted_as_viewed'] = dict(run_verdict=r2['verdict'], verify_verdict=v2,
                                                      refused_never_viewed=refused_never_viewed, codes=codes2,
                                                      expected=['EQ_UNEXPECTED_REFUSAL'], passed=hit2)
        all_ok = all_ok and hit2

        # 3. Sealed record claiming refusal counted as viewed -> EQ_REFUSAL_COUNTED_AS_VIEWED
        eq3 = tmp / 'refusal_as_viewed_eq'
        shutil.copytree(clean_eq, eq3)
        mutate_refusal_counted_as_viewed(eq3)
        v3, f3, _ = verify_equivalence(eq3, run_dir=run_dir, expected_units=expected_units)
        codes3 = sorted({x['code'] for x in f3})
        hit3 = v3 == 'FAIL' and 'EQ_REFUSAL_COUNTED_AS_VIEWED' in codes3
        out['refusal_counted_as_viewed'] = dict(verify_verdict=v3, codes=codes3,
                                                expected=['EQ_REFUSAL_COUNTED_AS_VIEWED'], passed=hit3)
        all_ok = all_ok and hit3

        # 4. One-cell output difference -> EQ_VIEW_DIFF
        _reset_factory()
        pstate = {'done': False}
        r4, coords4 = E.run_on_dir(
            readers, run_dir, expected=expected_units, lower_builder=lower_builder,
            allow_legacy_lower=allow_legacy_lower,
            perturb_lower_view=lambda arr, u, s, seat: _one_cell_perturb(arr, u, s, seat, pstate))
        eq4 = tmp / 'one_cell_eq'
        seal_equivalence(eq4, r4, coords4)
        v4, f4, _ = verify_equivalence(eq4, run_dir=run_dir, expected_units=expected_units)
        codes4 = sorted({x['code'] for x in r4['findings']} | {x['code'] for x in f4})
        hit4 = r4['verdict'] == 'FAIL' and v4 == 'FAIL' and 'EQ_VIEW_DIFF' in codes4
        out['one_cell_output_diff'] = dict(run_verdict=r4['verdict'], verify_verdict=v4, codes=codes4,
                                           expected=['EQ_VIEW_DIFF'], passed=hit4)
        all_ok = all_ok and hit4

        # 5. Stale seal -> EQ_SEAL_STALE
        eq5 = tmp / 'stale_seal_eq'
        shutil.copytree(clean_eq, eq5)
        mutate_stale_seal(eq5)
        v5, f5, _ = verify_equivalence(eq5, run_dir=run_dir, expected_units=expected_units)
        codes5 = sorted({x['code'] for x in f5})
        hit5 = v5 == 'FAIL' and 'EQ_SEAL_STALE' in codes5
        out['stale_seal'] = dict(verify_verdict=v5, codes=codes5, expected=['EQ_SEAL_STALE'], passed=hit5)
        all_ok = all_ok and hit5

    return all_ok, out


def main(argv=None):
    from . import observation_parity_gate as G
    p = argparse.ArgumentParser(description='Run counted W-construction equivalence and production-path negatives.')
    p.add_argument('--run-dir', required=True)
    p.add_argument('--pool', required=True)
    p.add_argument('--showdown-root', required=True)
    p.add_argument('--node', required=True)
    p.add_argument('--recipe', required=True)
    p.add_argument('--unit', action='append', default=None)
    p.add_argument('--out-eq', default=None, help='optional directory to keep the clean sealed equivalence output')
    p.add_argument('--out-json', default=None, help='optional JSON report path')
    p.add_argument('--allow-legacy-lower', action='store_true',
                   help='development pre-integration only: allow Factory.game fallback if a2_lower_w is absent')
    a = p.parse_args(argv)
    G.production_precision()
    with np.load(a.pool, allow_pickle=False) as z:
        metadata = json.loads(z['metadata_utf8'].tobytes())
    recipe = G.load_recipe(a.recipe)
    readers = G.prepare_readers(a.showdown_root, a.node, metadata, recipe)
    attest = verify_declared_readers(readers)
    ok, report = run_negatives(a.run_dir, readers=readers, expected_units=a.unit,
                               allow_legacy_lower=a.allow_legacy_lower, eq_out_dir=a.out_eq)
    report['declared_readers'] = attest
    text = json.dumps(report, indent=1, sort_keys=True, default=str) + '\n'
    if a.out_json:
        Path(a.out_json).write_text(text)
    print(text)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
