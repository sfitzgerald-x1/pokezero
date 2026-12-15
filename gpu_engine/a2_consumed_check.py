"""Independent consumed-object check for qualifying observation-parity (A2) runs.

A qualifying run invokes this AFTER its readers are constructed, against the LIVE objects those readers actually
consume, and compares them with the preregistered lineage of the declared set source and the frozen runtime
registration. Nothing a constructor declared about itself is trusted: every identity is recomputed from the live
slots, rechecked at startup, at use, after every unit, and at finalisation, and persisted as two sealed files:

    consumed.json    run-level consumed evidence record (CONSUMED_RUN_SPEC)
    consumed.jsonl   one sealed per-unit record per unit (CONSUMED_UNIT_SPEC), bound by unit_digest

No record carries a self-reported ``ok``, ``complete``, or ``ownership_verified`` boolean. The offline verifier
``verify_consumed(run_dir, *, units, route, registration, findings)`` derives required items, owners, use events,
recheck phases, and process ownership independently from ``(route, units, registration)`` and verifies every item's
recorded evidence against its registered expected value.

Routes (closed; matching design v2 section 1a and a2_schema.ROUTES):
    declared      D, W, P on the declared source sets-24c80eef, K1 prior, law 3 (bridge, slice, legal witnesses)
    literal_L3    D, W on the literal witness source at L3, uniform literal prior, law 3, process isolation
    custom_P      P on custom witnesses at freeze T (DeclaredSourceConfig, sets-24c80eef, consumed law prior NULL)
    guard_d_only  D only on registered source-guard witnesses (sets-24c80eef, K1 prior, law 3)

Named limits (closed, exact — NAMED_LIMITS):
    forced_actor             checks actor archive pairing, contract and dimensions, not a loaded trained model
    point_in_time_use_bound  verifies live slots at startup, at recorded consumer use, per unit, and at finalisation
                             rather than proving continuous absence of transient out-of-band mutation

In-process refusal codes (ConsumedRefusal.code):
    REFUSE_CONSUMED_REGISTRATION        runtime registration missing, malformed, wrong sha256 or wrong lineage
    REFUSE_CONSUMED_BINDING             vocabulary class, rows, aliases, index, encode, sharing or coverage mismatch
    REFUSE_CONSUMED_SOURCE              set source hash, payload, census, registry, labels or P config mismatch
    REFUSE_CONSUMED_PIN                 search-table pin or lineage record mismatch
    REFUSE_CONSUMED_CATALOG             compiled catalog or compiled source content mismatch
    REFUSE_CONSUMED_WIRE_CATALOG        W factory, W adapter, or per-game W stream catalog missing or substituted
    REFUSE_CONSUMED_DEX                 dex root, HEAD, compiled tree, cache object, content or P dex read mismatch
    REFUSE_CONSUMED_NODE                Node path, sha256, version, build, or child executable/root/ownership mismatch
    REFUSE_CONSUMED_PRIOR               K1 prior, uniform literal prior, D law tables (absent/wrong), registry, or P
                                        non-null law prior
    REFUSE_CONSUMED_ACTOR               actor contract, pairing, loaded archive shapes/metadata, or padding mismatch
    REFUSE_CONSUMED_ISOLATION           literal_L3 process registered the declared source or its priors
    REFUSE_CONSUMED_MUTATED             a sealed live slot moved, emptied, or mutated after the check
    REFUSE_CONSUMED_PROCESS             producing process identity changed or /proc unavailable
    REFUSE_CONSUMED_DUPLICATE_OWNER     duplicate (unit, owner) entry for W or P
    REFUSE_CONSUMED_VERIFIER_USE_EVENT  a use event originated from the verifier rather than a real consumer
    REFUSE_CONSUMED_USE_EVENT           missing consumer instrumentation or missing positive consumer use event
    REFUSE_CONSUMED_INCOMPLETE          missing required item, unit, owner, or recheck phase

Offline evaluator finding codes (verify_consumed -> findings.fail):
    CONSUMED_UNREADABLE                 consumed.json or consumed.jsonl missing, unreadable, or fails schema
    CONSUMED_SEAL_UNBOUND               consumed.json or consumed.jsonl absent from seal.json or digest/size/count mismatch
    CONSUMED_ROUTE_MISMATCH             route or exec_id disagrees across records or caller expectation
    CONSUMED_RUNNER_REFUSAL             runner recorded a non-null refusal or non-empty reasons
    CONSUMED_NAMED_LIMITS               named_limits differs from NAMED_LIMITS
    CONSUMED_ZERO_ITEMS                 empty items or empty expected_items (vacuous zero-item receipt)
    CONSUMED_MISSING_ITEM               route-derived required item absent from items
    CONSUMED_EXTRA_ITEM                 unexpected item present outside EXPECTED_ITEMS[route]
    CONSUMED_ITEM_EVIDENCE              item evidence does not match its registered expected value
    CONSUMED_MISSING_LAW_TABLES         law tables absent, null, wrong law, missing arrays, or wrong digest
    CONSUMED_WIRE_CATALOG_SUBSTITUTED   W factory, W adapter, or per-unit W owner catalog differs from checked catalog
    CONSUMED_P_LAW_PRIOR_NONNULL        P's consumed law prior is not null (e.g. claimed K1 or literal)
    CONSUMED_P_CONFIG_UNDECLARED        P's config is not DeclaredSourceConfig or source is not declared lineage
    CONSUMED_VERIFIER_USE_EVENT         a use event has origin != 'consumer' or a verifier call site
    CONSUMED_MISSING_USE_EVENT          a required reader or (unit, owner) lacks a positive consumer use event
    CONSUMED_USE_EVENT_MISMATCH         a consumer use event contradicts the sealed object, unit, or owner
    CONSUMED_DUPLICATE_OWNER            duplicate (unit, owner) in w_owners or p_owners
    CONSUMED_MISSING_OWNER              required (unit, owner) derived from unit roster is absent
    CONSUMED_EXTRA_OWNER                unexpected (unit, owner) not derived from unit roster/route
    CONSUMED_OWNER_EVIDENCE             per-owner evidence fails verification against registered expected values
    CONSUMED_UNIT_MISSING               expected unit missing from consumed.jsonl or unit_digests
    CONSUMED_UNIT_EXTRA                 unexpected unit present in consumed.jsonl or unit_digests
    CONSUMED_UNIT_DIGEST                per-unit unit_digest does not match recomputed digest or unit_digests entry
    CONSUMED_RECHECK_MISSING            startup, per-unit, or final recheck missing, incomplete, or slot digest drifted
    CONSUMED_PROCESS_MISMATCH           process identity mismatch or child launch/ownership chain invalid
"""
import copy
import dataclasses
import hashlib
import inspect
import json
import os
import platform
import subprocess
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType

import numpy as np

from . import a2_digest
from . import a2_schema as S

SCHEMA = 'pokezero.a2.consumed_check.v2'
UNIT_SCHEMA = 'pokezero.a2.consumed_unit.v2'
REGISTRATION_SCHEMA = 'pokezero.a2.consumed_registration.v1'

ROUTES = ('declared', 'literal_L3', 'custom_P', 'guard_d_only')
OWNERS = ('p1', 'p2')
NAMED_LIMITS = ('forced_actor', 'point_in_time_use_bound')
REQUIRED_LAW = 3
LAW_TABLE_ARRAYS = ('law_valid', 'law_logp', 'law_p1', 'law_count')
ROOT_VARIABLES = ('POKEZERO_ENGINE_SHOWDOWN_ROOT', 'POKEZERO_SHOWDOWN_ROOT', 'SHOWDOWN_ROOT')
NODE_VERSION = 'v22.22.2'
ARCH_NAMES = {'x86_64': 'x86-64', 'amd64': 'x86-64', 'aarch64': 'arm64', 'arm64': 'arm64'}

# Preregistered lineage of the declared December set source, COPIED here (set_source.py LINEAGES['sets-24c80eef']).
# The module's own registry is checked against this copy (item lineage.record); nothing here is read from it.
REGISTERED_LINEAGE = MappingProxyType(dict(
    lineage='randbat-24c80eef-1', pin='sets-24c80eef',
    pin_sha256='67c4578deb682c708afa5e95975a766d2e57594c6c8bb203d7c122be3af10321',
    source_hash='c77b19b6990ed2e5',
    source_rows_sha256='b0149a82118d14cefd5f0d6635b7bf994302efd82773a7f7f10347793c68781c',
    source_payload_sha256='1e84efa24e93c7c1635eaf73805ad194ecb21dd419be197df6942987c3719633',
    k1_prior_sha256='50831535aea4028b7323da4fe8c2de1e3d4b795f30b9a434e70ac3763a05183a',
    k1_tables_sha256='ab16846c8328d76aedaa1f13e34b2932ec4234e9fbc9ef9d0772fb88a96fc8ea',
    category_vocabulary_sha256='0c91474a53d5e5dfa8c2fcd9591ec920ca9b4390cf9c7729a457fa23b604c1f3',
    category_vocabulary_binding='d3eac3f21516f4ad6b860a0bff341e0eab3009c60a292bb40bfd65ab1cebcf91',
    category_vocab_size=917,
    label_vocabulary_sha256='b655b3972b2c35b4f6c9d56e2c408f9f425a46f7f89396dfe04392f441043730'))
OOV_BUCKETS = 16

# Frozen digest of D's four compiled K1 device law tables (law_valid, law_logp, law_p1, law_count) for sets-24c80eef.
REGISTERED_K1_DEVICE_TABLES_SHA256 = '2c51dc1b1d83de4f063efa8e84cd568999690b2f741c5abfb7db12fc217b5a70'

# The sha256 of the registered runtime registration file for x86-64 and arm64 runtimes. Any other file refuses.
REGISTERED_REGISTRATION_SHA256 = '371eb125d5f44cdb2839d31f348b527e9a3865e0f1e0bb434bc6894249034210'

# Independently stated item lists per route. Never self-reported.
_COMMON = ('registration.bound', 'lineage.record',
           'binding.class', 'binding.rows', 'binding.aliases', 'binding.index', 'binding.encode', 'binding.shared',
           'dex.root', 'dex.head', 'dex.compiled_tree', 'dex.object', 'dex.content',
           'node.path', 'node.sha256', 'node.version', 'node.build', 'node.process',
           'actor.contract', 'actor.pairing', 'actor.padding')
_DECLARED_SOURCE = ('binding.coverage', 'source.hash', 'source.payload', 'source.census', 'source.registry',
                    'source.labels', 'pin.record')
_WIRE_CATALOG = ('catalog.compiled', 'catalog.w_factory', 'catalog.w_adapter')
_DECLARED_PRIOR = ('prior.w_fold', 'prior.d_tables', 'prior.registry')

EXPECTED_ITEMS = MappingProxyType({
    'declared': _COMMON + _DECLARED_SOURCE + _WIRE_CATALOG + _DECLARED_PRIOR,
    'literal_L3': _COMMON + ('source.witness_literal',) + _WIRE_CATALOG + (
        'prior.witness', 'prior.d_tables', 'process.isolation'),
    'custom_P': _COMMON + ('binding.coverage', 'source.hash', 'source.payload', 'source.census',
                           'source.labels', 'pin.record', 'prior.p_null'),
    'guard_d_only': _COMMON + _DECLARED_SOURCE + ('catalog.compiled', 'prior.d_tables', 'prior.registry'),
})

ROUTE_READERS = MappingProxyType({
    'declared': ('D', 'W', 'P'),
    'literal_L3': ('D', 'W'),
    'custom_P': ('P',),
    'guard_d_only': ('D',),
})
ROUTE_W_REQUIRED = MappingProxyType({r: 'W' in readers for r, readers in ROUTE_READERS.items()})
ROUTE_P_REQUIRED = MappingProxyType({r: 'P' in readers for r, readers in ROUTE_READERS.items()})
ROUTE_D_REQUIRED = MappingProxyType({r: 'D' in readers for r, readers in ROUTE_READERS.items()})

W_ITEMS = ('w.catalog', 'w.vocabulary', 'w.source', 'w.law_prior', 'w.contract')
P_ITEMS = ('p.dex', 'p.belief_source', 'p.vocabulary', 'p.node', 'p.contract', 'p.law_prior')

# ------------------------------------------------------------------------------------------- strict specs (no 'ok'!)

_PROC_LINK_SPEC = {'pid': 'nat', 'ppid': 'nat', 'start_time': 'str'}
_PROCESS_SPEC = {'pid': 'nat', 'ppid': 'nat', 'start_time': 'str', 'exec_id': 'str'}
_CHILD_SPEC = {
    'pid': 'nat', 'ppid': 'nat', 'start_time': 'str', 'parent_start_time': ('opt', 'str'),
    'ancestor_chain': ('list', _PROC_LINK_SPEC), 'role': 'str',
    'exe': 'str', 'sha256': 'sha256', 'roots': ('map', ('opt', 'str')),
    'cmdline': ('list', 'str'), 'cwd': 'str',
}
_ITEM_ENTRY_SPEC = {'evidence': 'any', 'detail': ('opt', 'str')}
_REFUSAL_SPEC = {'code': 'str', 'item': 'str', 'detail': 'str'}
_RECHECK_SPEC = {
    'phase': ('enum', ('startup', 'unit', 'final')),
    'unit': ('opt', 'str'),
    'slots_checked': ('list', 'str'),
    'slot_digests': ('map', 'str'),
    'detail': ('opt', 'str'),
}
_W_OWNER_SPEC = {
    'unit': 'str', 'owner': ('enum', OWNERS),
    'catalog_sha256': ('opt', 'sha256'), 'vocabulary_sha256': ('opt', 'sha256'),
    'source_hash': ('opt', 'str'), 'law': ('opt', 'int'), 'law_prior_sha256': ('opt', 'sha256'),
    'contract_source_hash': ('opt', 'str'),
    'items': ('map', _ITEM_ENTRY_SPEC),
    'sealed_rechecked': 'nat',
    'not_built': ('opt', 'str'),
}
_P_OWNER_SPEC = {
    'unit': 'str', 'owner': ('enum', OWNERS),
    'config_type': ('opt', 'str'),
    'source_hash': ('opt', 'str'), 'source_payload_sha256': ('opt', 'sha256'),
    'vocabulary_sha256': ('opt', 'sha256'),
    'dex_root': ('opt', 'str'), 'dex_content_sha256': ('opt', 'sha256'),
    'node_path': ('opt', 'str'),
    'law_prior_sha256': ('opt', 'sha256'),      # MUST be None (JSON null) on declared & custom_P!
    'items': ('map', _ITEM_ENTRY_SPEC),
    'sealed_rechecked': 'nat',
    'not_built': ('opt', 'str'),
}
_USE_EVENT_SPEC = {
    'reader': ('enum', ('D', 'W', 'P')),
    'unit': 'str',
    'owner': ('opt', ('enum', OWNERS)),
    'origin': ('enum', ('consumer', 'verifier')),
    'kind': 'str',
    'site': 'str',
    'live_slot_bound': 'bool',
    'evidence': 'any',
}

CONSUMED_UNIT_SPEC = {
    'schema': ('enum', (UNIT_SCHEMA,)),
    'exec_id': 'str',
    'route': ('enum', ROUTES),
    'unit': 'str',
    'registration_sha256': 'sha256',
    'lineage_sha256': 'sha256',
    'process': _PROCESS_SPEC,
    'simulator_children': ('list', _CHILD_SPEC),
    'w_owners': ('list', _W_OWNER_SPEC),
    'p_owners': ('list', _P_OWNER_SPEC),
    'use_events': ('list', _USE_EVENT_SPEC),
    'recheck': _RECHECK_SPEC,
    'named_limits': ('list', 'str'),
    'unit_digest': 'sha256',
    'refusal': ('opt', _REFUSAL_SPEC),
}

CONSUMED_RUN_SPEC = {
    'schema': ('enum', (SCHEMA,)),
    'exec_id': 'str',
    'route': ('enum', ROUTES),
    'lineage': 'str',
    'lineage_sha256': 'sha256',
    'registration_sha256': 'sha256',
    'process': _PROCESS_SPEC,
    'expected_items': ('list', 'str'),
    'items': ('map', _ITEM_ENTRY_SPEC),
    'w_items': ('list', 'str'),
    'p_items': ('list', 'str'),
    'expected_units': ('list', 'str'),
    'unit_digests': ('map', 'sha256'),
    'rechecks': {
        'startup': ('opt', _RECHECK_SPEC),
        'units': ('list', 'str'),
        'final': ('opt', _RECHECK_SPEC),
        'count': 'nat',
    },
    'simulator_children': ('list', _CHILD_SPEC),
    'node_agreement': ('opt', {
        'runner_children': 'nat',
        'matched': 'nat',
        'unmatched': ('list', {'pid': 'nat', 'sha256': 'sha256'}),
    }),
    'named_limits': ('list', 'str'),
    'refusal': ('opt', _REFUSAL_SPEC),
    'reasons': ('list', 'str'),
}


class ConsumedRefusal(Exception):
    def __init__(self, code, item, detail):
        super().__init__(f'{code}: {item}: {detail}')
        self.code, self.item, self.detail = code, item, str(detail)


_CODES = dict(
    process='REFUSE_CONSUMED_ISOLATION', registration='REFUSE_CONSUMED_REGISTRATION',
    lineage='REFUSE_CONSUMED_PIN', pin='REFUSE_CONSUMED_PIN',
    binding='REFUSE_CONSUMED_BINDING', source='REFUSE_CONSUMED_SOURCE',
    catalog='REFUSE_CONSUMED_CATALOG',
    dex='REFUSE_CONSUMED_DEX', node='REFUSE_CONSUMED_NODE',
    prior='REFUSE_CONSUMED_PRIOR', actor='REFUSE_CONSUMED_ACTOR',
)


def _code(item):
    if item in ('catalog.w_factory', 'catalog.w_adapter', 'w.catalog'):
        return 'REFUSE_CONSUMED_WIRE_CATALOG'
    if item.startswith('p.'):
        return 'REFUSE_CONSUMED_' + {
            'p.dex': 'DEX', 'p.belief_source': 'SOURCE', 'p.vocabulary': 'BINDING',
            'p.node': 'NODE', 'p.contract': 'ACTOR', 'p.law_prior': 'PRIOR', 'p.owner': 'DUPLICATE_OWNER',
        }[item]
    if item.startswith('w.'):
        return 'REFUSE_CONSUMED_' + {
            'w.vocabulary': 'BINDING', 'w.source': 'SOURCE', 'w.law_prior': 'PRIOR',
            'w.contract': 'ACTOR', 'w.owner': 'DUPLICATE_OWNER',
        }[item]
    return _CODES[item.split('.')[0]]


# ------------------------------------------------------------------------------------------- independent digests

def _json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _normalize(value):
    return str(value or '').strip().lower()


def tokens_sha256(tokens):
    return _json_sha(list(tokens))


def binding_sha256(tokens, oov_buckets, aliases):
    return _json_sha(dict(tokens=list(tokens), oov_buckets=oov_buckets, aliases=dict(aliases)))


def independent_lookup(tokens, aliases):
    index = {}
    for row, token in enumerate(tokens, start=1):
        key = _normalize(token)
        if type(token) is not str or not key or key in index:
            raise ValueError(f'row {row} ({token!r}) is empty or repeats a row')
        index[key] = row
    rows = dict(index)
    for alias, base in aliases.items():
        row = rows.get(_normalize(base))
        if row is not None:
            index[_normalize(alias)] = row
    return index


def _plain(value):
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, (dict, MappingProxyType)):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (set, frozenset)):
        return sorted(_plain(v) for v in value)
    if isinstance(value, Fraction):
        return f'{value.numerator}/{value.denominator}'
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f'no canonical form for {type(value).__name__}')


def dex_content_sha256(dex):
    return _json_sha(dict(moves=_plain(dex.moves), species=_plain(dex.species), type_chart=_plain(dex.type_chart)))


def prior_sha256(prior):
    return _json_sha({key: [f'{p.numerator}/{p.denominator}' for p in row] for key, row in sorted(prior.items())})


def pin_sha256(pin):
    return hashlib.sha256(repr(sorted(dict(pin.__dict__).items())).encode()).hexdigest()


def catalog_digest(catalog):
    """Canonical content digest of a compiled encoder catalog (independent of its vocabulary alone)."""
    return a2_digest.digest('catalog', a2_digest.lower(catalog))


def compiled_source_digest(compiled_source):
    """Canonical content digest of compiled public_belief.SourceTables."""
    return a2_digest.digest('compiled_source', a2_digest.lower(compiled_source))


def unit_record_digest(record):
    """Canonical sha256 of a per-unit record, excluding the unit_digest field itself."""
    body = {k: v for k, v in record.items() if k != 'unit_digest'}
    return _json_sha(body)


def _file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _origin(fn):
    try:
        path = inspect.getsourcefile(fn)
        return dict(file=Path(path).name, sha256=_file_sha(path))
    except (TypeError, OSError):
        return dict(file=None, sha256=None)


def _source_payload_sha256(source):
    from pokezero import set_source as SS
    return SS.source_payload_sha256(source)


def _law_tables_digest(tables):
    if tables is None:
        return None
    arrays = {k: np.asarray(getattr(tables, k)) for k in LAW_TABLE_ARRAYS if getattr(tables, k, None) is not None}
    if len(arrays) != len(LAW_TABLE_ARRAYS):
        return None
    return a2_digest.leaves_digest(arrays)


def _independent_law_tables(source, compiled_source, prior):
    """Compute (law_valid, law_logp, law_p1, law_count) directly from source + prior without calling
    engine_device_belief.law_source_tables, and verify compiled_source's species/variant axis against source."""
    from pokezero import set_posterior_law as LAW
    from pokezero.randbat import canonical_gen3_randbat_species_id
    universes = tuple(source.universes.values())
    expected_names = ('',) + tuple(u.species for u in universes)
    if tuple(compiled_source.species_names) != expected_names:
        raise ValueError('compiled_source species_names differs from source universes')
    for sid, u in enumerate(universes, start=1):
        got_variants = compiled_source.variants[sid]
        if len(got_variants) != len(u.variants):
            raise ValueError(f'compiled_source variant count differs for {u.species}')
        for a, b in zip(got_variants, u.variants):
            if a.to_summary() != b.to_summary():
                raise ValueError(f'compiled_source variant summary differs for {u.species}')
    rows = len(expected_names)
    valid = np.zeros((rows, 2), np.uint32)
    logp = np.zeros((rows, 64), np.int32)
    p1 = np.zeros((rows, 64), np.float32)
    count = np.zeros((rows,), np.int32)
    for sid, name in enumerate(expected_names):
        if not sid:
            continue
        row = prior[canonical_gen3_randbat_species_id(name)]
        if len(row) != len(compiled_source.variants[sid]):
            raise ValueError(f'prior row length differs from variants for {name}')
        for v, (p, q) in enumerate(zip(row, LAW.logp_row(row))):
            if p > 0:
                valid[sid, v // 32] |= np.uint32(1 << (v % 32))
                logp[sid, v] = q
        p1[sid, :len(row)] = LAW.p1_lanes(row)
        count[sid] = LAW.valid_count(row)
    return dict(law_valid=valid, law_logp=logp, law_p1=p1, law_count=count)


def _uniform_literal_prior(source):
    from pokezero.randbat import canonical_gen3_randbat_species_id
    prior = {}
    for key, universe in source.universes.items():
        n = len(universe.variants)
        if n <= 0:
            raise ValueError(f'empty variant universe for {key!r}')
        prior[canonical_gen3_randbat_species_id(getattr(universe, 'species', key))] = tuple(
            Fraction(1, n) for _ in range(n))
    return prior


def _is_verifier_site(site):
    s = str(site or '').strip().lower()
    head = s.split(':', 1)[0]
    base = Path(head).name if head else ''
    return (base in ('a2_consumed_check.py', 'a2_consumed_check')
            or ':verify_consumed:' in s or ':check_consumed:' in s
            or ':check_p_owner:' in s or ':check_w_owner:' in s
            or s.startswith(('verify_consumed:', 'check_consumed:', 'check_p_owner:', 'check_w_owner:')))


def _caller_site(skip=2):
    """'<filename>:<func>:<line>' of the immediate caller at depth ``skip``. If that caller is inside
    a2_consumed_check itself, returns its verifier site so _is_verifier_site rejects it."""
    frame = inspect.currentframe()
    try:
        for _ in range(skip):
            if frame is not None:
                frame = frame.f_back
        if frame is None:
            return 'unknown:0'
        fpath = Path(frame.f_code.co_filename).resolve() if frame.f_code.co_filename else None
        return f'{fpath.name if fpath else "?"}:{frame.f_code.co_name}:{frame.f_lineno}'
    finally:
        del frame


# ------------------------------------------------------------------------------------------- runtime & /proc probes

def git_head(root):
    out = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=60)
    return out.stdout.strip() or None


def compiled_tree_sha256(root, node_path):
    script = Path(__file__).with_name('gender_policy.cjs')
    code = "const p=require(process.argv[1]); console.log(JSON.stringify(p.compiledTree(process.argv[2])));"
    out = subprocess.check_output([str(node_path), '-e', code, str(script), str(Path(root) / 'dist')], text=True,
                                  timeout=600)
    return json.loads(out)['sha256']


def node_identity(node_path):
    path = Path(node_path).resolve()
    version = subprocess.run([str(path), '--version'], capture_output=True, text=True, timeout=60).stdout.strip()
    code = ("console.log(JSON.stringify({versions:process.versions,arch:process.arch,platform:process.platform,"
            "release:process.release}))")
    build = json.loads(subprocess.check_output([str(path), '-e', code], text=True, timeout=60))
    return dict(path=str(path), sha256=_file_sha(path), version=version, build_sha256=_json_sha(build), build=build)


@dataclasses.dataclass(frozen=True)
class Registration:
    """The runtime registration file's exact bytes; ``document`` is parsed from them on every read."""
    blob: bytes

    @property
    def sha256(self):
        return hashlib.sha256(self.blob).hexdigest()

    @property
    def document(self):
        return json.loads(self.blob)


def load_registration(path, sha256=None):
    registration = Registration(Path(path).read_bytes())
    document = registration.document
    if type(document) is not dict or document.get('schema') != REGISTRATION_SCHEMA:
        raise ConsumedRefusal('REFUSE_CONSUMED_REGISTRATION', 'registration.bound', 'not a consumed-check registration')
    if sha256 is not None and registration.sha256 != sha256:
        raise ConsumedRefusal('REFUSE_CONSUMED_REGISTRATION', 'registration.bound',
                              f'file sha256 {registration.sha256} is not the declared {sha256}')
    return registration


_EXE_SHA = {}   # (pid, start_time) -> sha256 of /proc/<pid>/exe


def _proc_stat(pid):
    """Return {'pid': int, 'ppid': int, 'start_time': str} from /proc/<pid>/stat, or None if unavailable."""
    try:
        fields = Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()
        return dict(pid=int(pid), ppid=int(fields[1]), start_time=str(fields[19]))
    except (OSError, ValueError, IndexError):
        return None


def current_process_identity(exec_id='development'):
    """Observed producing-process identity from /proc/self/stat (or None if /proc is unavailable)."""
    info = _proc_stat(os.getpid())
    if info is None:
        return None
    return dict(pid=info['pid'], ppid=info['ppid'], start_time=info['start_time'], exec_id=str(exec_id))


def _ancestor_chain(pid, root_pid, stat_map):
    """Walk ppid links from ``pid`` up to ``root_pid`` (inclusive), returning [{pid, ppid, start_time}, ...]."""
    chain, seen, cur = [], set(), int(pid)
    while cur not in seen and cur in stat_map:
        seen.add(cur)
        entry = stat_map[cur]
        chain.append(dict(pid=entry['pid'], ppid=entry['ppid'], start_time=entry['start_time']))
        if cur == root_pid or entry['ppid'] <= 0 or entry['ppid'] == cur:
            break
        cur = entry['ppid']
    return chain


def _read_node_process(pid, root_pid, stat_map, role='node_child'):
    """Inspect one live Node process via /proc/<pid> with its observed launch/ownership ancestor chain."""
    try:
        exe = os.readlink(f'/proc/{pid}/exe')
        if not Path(exe.replace(' (deleted)', '')).name.startswith('node'):
            return None
        info = stat_map.get(pid) or _proc_stat(pid)
        if info is None:
            return None
        key = (pid, info['start_time'])
        if key not in _EXE_SHA:
            with open(f'/proc/{pid}/exe', 'rb') as handle:
                _EXE_SHA[key] = hashlib.file_digest(handle, 'sha256').hexdigest()
        environ = dict(item.split('=', 1) for item in
                       Path(f'/proc/{pid}/environ').read_bytes().decode(errors='replace').split('\0') if '=' in item)
        chain = _ancestor_chain(pid, root_pid, stat_map)
        parent_info = stat_map.get(info['ppid']) or _proc_stat(info['ppid'])
        cmdline = [x for x in Path(f'/proc/{pid}/cmdline').read_bytes().decode(errors='replace').split('\0')[:8] if x]
        return dict(
            pid=pid, ppid=info['ppid'], start_time=info['start_time'],
            parent_start_time=None if parent_info is None else parent_info['start_time'],
            ancestor_chain=chain, role=role,
            exe=exe, sha256=_EXE_SHA[key],
            roots={name: environ.get(name) for name in ROOT_VARIABLES},
            cmdline=cmdline, cwd=os.readlink(f'/proc/{pid}/cwd'),
        )
    except (OSError, ValueError):
        return None


def node_children(root_pid=None, *, extra_pids=None):
    """Every live descendant of ``root_pid`` executing Node (plus any explicitly registered ``extra_pids``
    with their roles), as the kernel reports them via /proc, including the observed launch/ownership
    ancestor chain. Returns None where /proc is unavailable."""
    if not Path('/proc/self/exe').exists():
        return None
    root_pid = os.getpid() if root_pid is None else int(root_pid)
    stat_map = {}
    for entry in Path('/proc').iterdir():
        if entry.name.isdigit():
            info = _proc_stat(int(entry.name))
            if info is not None:
                stat_map[info['pid']] = info
    descendants, frontier = set(), {root_pid}
    while frontier:
        frontier = {pid for pid, st in stat_map.items() if st['ppid'] in frontier} - descendants
        descendants |= frontier
    roles = dict(extra_pids or {})
    targets = sorted(descendants | set(roles))
    found = []
    for pid in targets:
        rec = _read_node_process(pid, root_pid, stat_map, role=roles.get(pid, 'node_child'))
        if rec is not None:
            found.append(rec)
    return found


def _chain_owned_by(child, owner_proc):
    """Pure verifier check: does ``child['ancestor_chain']`` trace an unbroken ppid chain to ``owner_proc``?"""
    chain = child.get('ancestor_chain') or []
    if len(chain) < 2:
        return False
    if (chain[0]['pid'] != child['pid'] or chain[0]['ppid'] != child['ppid']
            or chain[0]['start_time'] != child['start_time']):
        return False
    for a, b in zip(chain, chain[1:]):
        if a['ppid'] != b['pid']:
            return False
    last = chain[-1]
    return (last['pid'] == owner_proc['pid'] and last['ppid'] == owner_proc['ppid']
            and last['start_time'] == owner_proc['start_time'])


# ------------------------------------------------------------------------------------------- what is consumed

@dataclasses.dataclass
class Consumed:
    """The live objects the readers actually hold, plus live slot getters (``consumed_from_readers``)."""
    route: str                      # 'declared' | 'literal_L3' | 'custom_P' | 'guard_d_only'
    vocabulary: object              # primary CategoryVocabulary
    vocabularies: dict              # {slot_name: CategoryVocabulary}
    source: object                  # Gen3RandbatSource (declared or literal)
    compiled_source: object         # public_belief.SourceTables or None (custom_P)
    dex: object                     # ShowdownDex
    showdown_root: str
    node_paths: dict                # {reader: node path}
    contract: object
    model_config: object
    bindings: object
    labels_vocabulary: object
    law: object                     # required 3 on counted routes with law
    belief_tables: object           # D's belief tables (law lanes) or None (custom_P)
    catalog: object = None          # compiled v4_encoder.Catalog (D/W routes)
    w_factory: object = None        # device_protocol_reference.Factory (W routes)
    w_adapter: object = None        # v5_observation adapter (W routes)
    law_prior: object = None        # explicit prior handed to W and D (literal_L3 only; None for declared/custom_P)
    law_prior_sha256: object = None
    p_law_prior: object = None      # P's consumed law prior (MUST be None on declared and custom_P!)
    expected_literal_source_sha256: object = None   # registered literal source payload sha256 (literal_L3)
    recipe_learner_sides: tuple = ()
    actor_params: object = None     # loaded archive params; None for forced actor
    actor_metadata: object = None
    exec_id: str = 'development'
    slots: dict = dataclasses.field(default_factory=dict)  # {name: zero-arg live getter}


def _adapter_catalog(adapter):
    """Retrieve the live Catalog bound by a v5_observation.Adapter (via check_adapter) or a duck-typed adapter."""
    if adapter is None:
        return None
    cat = getattr(adapter, 'catalog', None)
    if cat is not None:
        return cat
    try:
        from . import v5_observation
        if isinstance(adapter, v5_observation.Adapter):
            return v5_observation.check_adapter(adapter)
    except Exception:
        return None
    return None


def consumed_from_readers(readers, *, node_paths, route=None, exec_id='development',
                          expected_literal_source_sha256=None):
    """Build a ``Consumed`` with LIVE slot getters directly addressing ``readers``."""
    catalog = readers.catalog
    if route is None:
        if getattr(readers, 'source_binding', None) == 'WITNESS_LITERAL':
            route = 'literal_L3'
        elif getattr(readers, 'factory', None) is None and getattr(readers, 'tables', None) is not None:
            route = 'guard_d_only'
        else:
            route = 'declared'
    if route not in ROUTES:
        raise ValueError(f'unknown route {route!r}; expected one of {ROUTES}')

    vocabularies = {}
    slots = {}
    if getattr(readers, 'python_config', None) is not None:
        vocabularies['python_config'] = readers.python_config.category_vocab
        slots['vocabulary.python_config'] = lambda: readers.python_config.category_vocab
    if catalog is not None:
        slots['catalog'] = lambda: readers.catalog
        slots['vocabulary'] = lambda: readers.catalog.vocabulary
        slots['dex'] = lambda: readers.catalog.dex
        slots['compiled_source'] = lambda: readers.catalog.source
    slots['source'] = lambda: readers.source
    if getattr(readers, 'tables', None) is not None:
        slots['belief_tables'] = lambda: readers.tables.belief
    factory = getattr(readers, 'factory', None)
    if factory is not None:
        fc = getattr(factory, 'catalog', None)
        if fc is not None:
            vocabularies['w_factory'] = fc.vocabulary
        slots['catalog.w_factory'] = lambda: readers.factory.catalog
        slots['vocabulary.w_factory'] = lambda: readers.factory.catalog.vocabulary
        if getattr(factory, 'functions', None) is not None:
            slots['catalog.w_factory.functions'] = lambda: readers.factory.functions.catalog
        if getattr(factory, 'adapter', None) is not None:
            slots['catalog.w_factory.adapter'] = lambda: _adapter_catalog(readers.factory.adapter)
    adapter = getattr(readers, 'adapter', None)
    if adapter is not None:
        ac = _adapter_catalog(adapter)
        if ac is not None:
            vocabularies['w_adapter'] = ac.vocabulary
        slots['catalog.w_adapter'] = lambda: _adapter_catalog(readers.adapter)
        slots['vocabulary.w_adapter'] = lambda: _adapter_catalog(readers.adapter).vocabulary

    from .observation_parity_gate import learner_mask
    vocab = catalog.vocabulary if catalog is not None else readers.python_config.category_vocab
    dex = catalog.dex if catalog is not None else None
    compiled_source = catalog.source if catalog is not None else None
    law = getattr(catalog.masks, 'set_posterior_law', None) if catalog is not None else getattr(
        getattr(readers, 'contract', None), 'set_posterior_law', None)
    belief_tables = readers.tables.belief if getattr(readers, 'tables', None) is not None else None
    return Consumed(
        route=route, vocabulary=vocab, vocabularies=vocabularies, source=readers.source,
        compiled_source=compiled_source, dex=dex, catalog=catalog,
        w_factory=factory, w_adapter=adapter,
        showdown_root=str(readers.python_config.showdown_root), node_paths=dict(node_paths),
        contract=readers.contract, model_config=readers.model_config, bindings=readers.bindings,
        labels_vocabulary=readers.model_config.label_vocabulary,
        law=law, belief_tables=belief_tables,
        law_prior=getattr(readers, 'law_prior', None),
        law_prior_sha256=getattr(readers, 'law_prior_sha256', None),
        p_law_prior=None,
        expected_literal_source_sha256=expected_literal_source_sha256,
        recipe_learner_sides=tuple(learner_mask(readers.recipe)),
        exec_id=str(exec_id),
        slots=slots,
    )


# ------------------------------------------------------------------------------------------- the live Seal

class Seal:
    """Live consumed-object seal: deep copies, live slot getters, per-unit W/P owners, consumer use events,
    observed child-process ownership, and startup / per-unit / final rechecks."""

    def __init__(self, consumed, registration):
        self.consumed = consumed
        self.registration_file = registration
        self.registration = registration.document
        self.registration_sha256 = registration.sha256
        self.exec_id = str(consumed.exec_id)
        self.route = consumed.route
        self.process = current_process_identity(self.exec_id)
        self.items = {}                 # item -> {'evidence': dict, 'detail': str | None}
        self._passed_items = set()      # internal tracking only (never written as 'ok'!)
        self.watch = {}                 # name -> (getter, id, digest_fn, digest_val)
        self.copies = {}
        self.cluster = None
        self.node_path = None
        self.catalog_sha256 = None
        self.law_tables_sha256 = None
        self._dex_cache_obj = None

        # Per-unit state
        self.unit_watch = {}            # unit-scoped live slot seals (W & P owners)
        self._unit_w_owners = {}        # (unit, owner) -> (stream, record, seal_keys)
        self._unit_p_owners = {}        # (unit, owner) -> (p_owner, record, seal_keys)
        self._seen_w_keys = set()       # global unique (unit, owner) across entire run
        self._seen_p_keys = set()       # global unique (unit, owner) across entire run
        self._use_events = {}           # unit -> [use_event_dict]
        self._unit_children = {}        # unit -> {pid: child_dict}
        self._registered_child_pids = {}  # pid -> role
        self.node_processes = {}        # (pid, start_time) -> child_dict
        self.unit_records = {}          # unit -> strict CONSUMED_UNIT_SPEC dict
        self.unit_order = []            # [unit, ...] in recheck order

        # Recheck records
        self.startup_recheck = None
        self.final_recheck = None
        self.recheck_count = 0
        self.refusal = None
        self._consumed_stream = None

    def attach_unit_stream(self, stream):
        """Optional open text stream (consumed.jsonl) to write each sealed per-unit record as units complete."""
        self._consumed_stream = stream

    # -- bookkeeping (no 'ok' written into items!)
    def _record_item(self, item, evidence, *, passed, detail=None):
        self.items[item] = dict(evidence=evidence, detail=None if detail is None else str(detail)[:2000])
        if passed:
            self._passed_items.add(item)
        else:
            self._passed_items.discard(item)

    def _pass(self, item, **evidence):
        self._record_item(item, dict(evidence), passed=True, detail=None)

    def _fail(self, item, detail, **evidence):
        self._record_item(item, dict(evidence), passed=False, detail=detail)
        code = _code(item)
        self.refusal = self.refusal or dict(code=code, item=item, detail=str(detail)[:2000])
        raise ConsumedRefusal(code, item, detail)

    def _require(self, item, condition, detail, **evidence):
        if not condition:
            self._fail(item, detail, **evidence)
        self._pass(item, **evidence)

    def _slot_getter(self, name, default_getter):
        return self.consumed.slots.get(name, default_getter)

    def _seal(self, name, getter, digest, *, unit_scoped=False, allow_none=False):
        obj = getter()
        if obj is None and not allow_none:
            detail = f'cannot seal absent live slot {name}'
            self.refusal = self.refusal or dict(code='REFUSE_CONSUMED_MUTATED', item=name, detail=detail)
            raise ConsumedRefusal('REFUSE_CONSUMED_MUTATED', name, detail)
        val = 'NONE' if obj is None else str(digest(obj))
        target = self.unit_watch if unit_scoped else self.watch
        target[name] = (getter, id(obj), digest, val, allow_none)

    def _check_process_alive(self, context):
        now = current_process_identity(self.exec_id)
        if self.process is None or now is None:
            detail = f'no /proc process identity ({context})'
            self.refusal = self.refusal or dict(code='REFUSE_CONSUMED_PROCESS', item='process', detail=detail)
            raise ConsumedRefusal('REFUSE_CONSUMED_PROCESS', 'process', detail)
        if now['pid'] != self.process['pid'] or now['start_time'] != self.process['start_time']:
            detail = f'process identity moved ({context}): {now} vs {self.process}'
            self.refusal = self.refusal or dict(code='REFUSE_CONSUMED_PROCESS', item='process', detail=detail)
            raise ConsumedRefusal('REFUSE_CONSUMED_PROCESS', 'process', detail)

    def _check_watch_table(self, table, context):
        checked, digests = [], {}
        for name, (getter, ident, digest, value, allow_none) in list(table.items()):
            try:
                obj = getter()
                now = 'NONE' if (obj is None and allow_none) else str(digest(obj))
            except Exception as error:
                obj, now = None, f'{type(error).__name__}: {error}'
            bad_obj = (obj is None and not allow_none) or id(obj) != ident
            if bad_obj or now != value:
                detail = (f'{name} moved after the check ({context})'
                          + (': another object in its live slot' if bad_obj else ': content mutated'))
                self.refusal = self.refusal or dict(code='REFUSE_CONSUMED_MUTATED', item=name, detail=detail)
                raise ConsumedRefusal('REFUSE_CONSUMED_MUTATED', name, detail)
            checked.append(name)
            digests[name] = now
        return checked, digests

    # -- child process registration & verification
    def register_simulator_child(self, pid, *, role='simulator', unit=None):
        """Explicitly register a launched simulator/reader child PID and verify its kernel launch/ownership chain."""
        self._registered_child_pids[int(pid)] = str(role)
        self.verify_node_processes(unit=unit)

    def verify_node_processes(self, unit=None):
        """Verify every live Node child (including any registered simulator child): executable path, image sha256,
        all ROOT_VARIABLES in its environment, and its observed launch/ownership ancestor chain back to this process."""
        if self.node_path is None:
            return 0
        self._check_process_alive(f'node.process/{unit}')
        arch = ARCH_NAMES.get(platform.machine(), platform.machine())
        sha = (self.registration['node']['arch'].get(arch) or {}).get('sha256')
        root = self.registration['dex']['roots'].get(self.cluster)
        children = node_children(self.process['pid'], extra_pids=self._registered_child_pids)
        if children is None:
            return 0
        for child in children:
            problems = []
            if child['exe'] != self.node_path:
                problems.append(f'runs {child["exe"]}, registered {self.node_path}')
            if child['sha256'] != sha:
                problems.append(f'running image sha256 {child["sha256"]}, registered {sha}')
            present_roots = {var: str(Path(val).resolve()) for var, val in child['roots'].items() if val is not None}
            if not present_roots:
                problems.append(f'no root variable set in child env (need at least one of {ROOT_VARIABLES})')
            wrong = {var: resolved for var, resolved in present_roots.items() if resolved != root}
            if wrong:
                problems.append(f'env names root {wrong}, registered {root}')
            cmd = child.get('cmdline') or []
            for idx, arg in enumerate(cmd):
                if arg == '--showdown-root' and idx + 1 < len(cmd):
                    if str(Path(cmd[idx + 1]).resolve()) != root:
                        problems.append(f'--showdown-root {cmd[idx + 1]} != registered {root}')
            if not _chain_owned_by(child, self.process):
                problems.append(f'ancestor chain {child["ancestor_chain"]} does not trace to producing process '
                                f'{self.process["pid"]}')
            if problems:
                detail = (f'Node child {child["pid"]}'
                          + (f' (unit {unit})' if unit is not None else '')
                          + ': ' + '; '.join(problems))
                self._record_item('node.process', dict(verified_count=len(self.node_processes),
                                                       child_pids=sorted(k[0] for k in self.node_processes)),
                                  passed=False, detail=detail)
                self.refusal = self.refusal or dict(code='REFUSE_CONSUMED_NODE', item='node.process', detail=detail)
                raise ConsumedRefusal('REFUSE_CONSUMED_NODE', 'node.process', detail)
            key = (child['pid'], child['start_time'])
            self.node_processes[key] = child
            if unit is not None:
                self._unit_children.setdefault(str(unit), {})[child['pid']] = child
        if self.node_processes:
            self._pass('node.process', verified_count=len(self.node_processes),
                       child_pids=sorted({k[0] for k in self.node_processes}))
        return len(children)

    # -- consumer use events (NEVER from verifier!)
    def record_use_event(self, *, reader, unit, owner, origin, kind, site, live_slot_bound, evidence):
        """Record one use event; refuses immediately if origin != 'consumer' or site originates in the verifier."""
        unit = str(unit)
        if origin != 'consumer' or _is_verifier_site(site):
            detail = f'rejected verifier-origin use event ({reader} {unit}/{owner} origin={origin!r} site={site!r})'
            self.refusal = self.refusal or dict(code='REFUSE_CONSUMED_VERIFIER_USE_EVENT', item='use_event',
                                                detail=detail)
            raise ConsumedRefusal('REFUSE_CONSUMED_VERIFIER_USE_EVENT', 'use_event', detail)
        if not live_slot_bound:
            detail = f'use event not bound to live slot ({reader} {unit}/{owner} {kind})'
            self.refusal = self.refusal or dict(code='REFUSE_CONSUMED_USE_EVENT', item='use_event', detail=detail)
            raise ConsumedRefusal('REFUSE_CONSUMED_USE_EVENT', 'use_event', detail)
        event = dict(reader=reader, unit=unit, owner=owner, origin='consumer', kind=str(kind),
                     site=str(site), live_slot_bound=True, evidence=evidence)
        S.check(_USE_EVENT_SPEC, event, 'use_event')
        self._use_events.setdefault(unit, []).append(event)
        return event

    def record_d_use(self, unit, *, site=None, steps=None):
        """Called by the consuming D advance/observer path for ``unit``: verifies D's live slots AT USE and logs
        a consumer use event."""
        caller = site if site is not None else _caller_site(skip=2)
        if _is_verifier_site(caller):
            raise ConsumedRefusal('REFUSE_CONSUMED_VERIFIER_USE_EVENT', 'd.use',
                                  f'D use event called from verifier site {caller!r}')
        self._check_process_alive(f'd_use/{unit}')
        c = self.consumed
        cat_slot = self._slot_getter('catalog', lambda: c.catalog)()
        bt_slot = self._slot_getter('belief_tables', lambda: c.belief_tables)()
        if cat_slot is not c.catalog:
            raise ConsumedRefusal('REFUSE_CONSUMED_MUTATED', 'catalog', f'D catalog slot moved at use ({unit})')
        if bt_slot is not c.belief_tables:
            raise ConsumedRefusal('REFUSE_CONSUMED_MUTATED', 'prior.d_tables',
                                  f'D belief_tables slot moved at use ({unit})')
        bt_sha = _law_tables_digest(bt_slot)
        if bt_sha is None or bt_sha != self.law_tables_sha256:
            raise ConsumedRefusal('REFUSE_CONSUMED_PRIOR', 'prior.d_tables',
                                  f'D law tables missing or mutated at use ({unit}): {bt_sha}')
        return self.record_use_event(
            reader='D', unit=str(unit), owner=None, origin='consumer', kind='d_advance', site=caller,
            live_slot_bound=True,
            evidence=dict(catalog_sha256=self.catalog_sha256, law_tables_sha256=bt_sha,
                          steps=None if steps is None else int(steps)),
        )

    # -- W per-game live owners
    def check_w_owner(self, stream, *, unit, owner=None):
        """Check and seal one per-game W owner stream (BackendReference, Reference, JaxBackend, or
        JaxRecordedAdapter), enforce unique (unit, owner), and hook its live encode for at-use checks."""
        c = self.consumed
        unit = str(unit)
        if owner is None:
            side = getattr(stream, 'owner_side', None)
            if side in (0, 1):
                owner = f'p{side + 1}'
            else:
                owner = getattr(stream, 'owner', None) or getattr(getattr(stream, 'backend', None), 'owner', None)
        if owner not in OWNERS:
            raise ConsumedRefusal('REFUSE_CONSUMED_INCOMPLETE', 'w.owner', f'invalid W owner {owner!r} for {unit}')
        key = (unit, owner)
        if key in self._seen_w_keys:
            detail = f'duplicate W owner ({unit}, {owner})'
            self.refusal = self.refusal or dict(code='REFUSE_CONSUMED_DUPLICATE_OWNER', item='w.owner', detail=detail)
            raise ConsumedRefusal('REFUSE_CONSUMED_DUPLICATE_OWNER', 'w.owner', detail)
        self._seen_w_keys.add(key)

        adapter = getattr(stream, 'adapter', stream)
        backend = getattr(stream, 'backend', None)
        capture = getattr(stream, 'capture', None)
        record = dict(
            unit=unit, owner=owner,
            catalog_sha256=None, vocabulary_sha256=None, source_hash=None,
            law=None, law_prior_sha256=None, contract_source_hash=None,
            items={}, sealed_rechecked=0, not_built=None,
        )
        if adapter is None:
            record['not_built'] = 'no W adapter'
            self._unit_w_owners[key] = (stream, record, ())
            return record

        def check_item(item, condition, detail, **evidence):
            record['items'][item] = dict(evidence=dict(evidence), detail=None if condition else str(detail)[:2000])
            if not condition:
                code = _code(item)
                self.refusal = self.refusal or dict(code=code, item=item, detail=str(detail)[:2000])
                raise ConsumedRefusal(code, item, detail)

        # w.catalog: live adapter, backend, and capture MUST hold the exact checked catalog
        acat = getattr(adapter, 'catalog', None)
        bcat = getattr(backend, 'catalog', None) if backend is not None else acat
        ccat = getattr(capture, 'catalog', None) if capture is not None else acat
        acat_sha = None if acat is None else catalog_digest(acat)
        same_cat = (acat is c.catalog and bcat is c.catalog and ccat is c.catalog
                    and acat_sha == self.catalog_sha256)
        record['catalog_sha256'] = acat_sha
        check_item('w.catalog', same_cat,
                   f'W owner ({unit}, {owner}) catalog substituted: {acat_sha} vs sealed {self.catalog_sha256}',
                   catalog_sha256=acat_sha, same_adapter=(acat is c.catalog),
                   same_backend=(bcat is c.catalog), same_capture=(ccat is c.catalog))

        # w.vocabulary
        avoc = getattr(acat, 'vocabulary', None)
        avoc_sha = None if avoc is None else tokens_sha256(avoc.tokens)
        record['vocabulary_sha256'] = avoc_sha
        check_item('w.vocabulary', avoc is c.vocabulary and avoc_sha == REGISTERED_LINEAGE['category_vocabulary_sha256'],
                   f'W owner ({unit}, {owner}) vocabulary is not the sealed vocabulary',
                   vocabulary_sha256=avoc_sha, same_object=(avoc is c.vocabulary))

        # w.source
        asrc = getattr(acat, 'source', None)
        asrc_hash = getattr(asrc, 'source_hash', None)
        expected_sh = REGISTERED_LINEAGE['source_hash'] if c.route == 'declared' else c.source.metadata.source_hash
        record['source_hash'] = asrc_hash
        check_item('w.source', asrc is c.compiled_source and asrc_hash == expected_sh,
                   f'W owner ({unit}, {owner}) source {asrc_hash!r}, expected {expected_sh!r}',
                   source_hash=asrc_hash, same_object=(asrc is c.compiled_source))

        # w.law_prior: None on declared (resolves K1), exact uniform literal prior on literal_L3
        alaw = getattr(getattr(acat, 'masks', None), 'set_posterior_law', None)
        aprior = getattr(adapter, 'law_prior', None)
        aprior_sha = None if aprior is None else prior_sha256(aprior)
        record['law'] = alaw
        record['law_prior_sha256'] = aprior_sha
        if c.route == 'declared':
            lp_ok = (alaw == REQUIRED_LAW and aprior is None)
            lp_detail = f'declared W owner ({unit}, {owner}) has law={alaw!r}, explicit law_prior={aprior_sha!r}'
        else:
            expected_lp = prior_sha256(c.law_prior) if c.law_prior is not None else None
            lp_ok = (alaw == REQUIRED_LAW and aprior is c.law_prior and aprior_sha is not None
                     and aprior_sha == expected_lp)
            lp_detail = f'literal_L3 W owner ({unit}, {owner}) law_prior {aprior_sha!r}, expected {expected_lp!r}'
        check_item('w.law_prior', lp_ok, lp_detail, law=alaw, law_prior_sha256=aprior_sha,
                   same_object=(aprior is c.law_prior))

        # w.contract
        bcontract = getattr(backend, 'contract', None) if backend is not None else c.contract
        csh = getattr(bcontract, 'belief_set_source_hash', None)
        record['contract_source_hash'] = csh
        contract_ok = (bcontract is not None and (bcontract is c.contract or bcontract == c.contract)
                       and csh == expected_sh)
        check_item('w.contract', contract_ok,
                   f'W owner ({unit}, {owner}) contract differs from checked contract',
                   source_hash=csh, matches_checked=contract_ok)

        # Seal unit-scoped live slots
        tag = f'w:{unit}:{owner}'
        seal_keys = [f'{tag}.adapter_catalog', f'{tag}.law_prior']
        self._seal(f'{tag}.adapter_catalog', lambda: getattr(adapter, 'catalog', None),
                   lambda o: self.catalog_sha256 if o is c.catalog else catalog_digest(o), unit_scoped=True)
        self._seal(f'{tag}.law_prior', lambda: getattr(adapter, 'law_prior', None),
                   lambda o: prior_sha256(o), unit_scoped=True, allow_none=(c.route == 'declared'))
        if backend is not None:
            seal_keys.append(f'{tag}.backend_catalog')
            self._seal(f'{tag}.backend_catalog', lambda: getattr(backend, 'catalog', None),
                       lambda o: self.catalog_sha256 if o is c.catalog else catalog_digest(o), unit_scoped=True)
        if capture is not None:
            seal_keys.append(f'{tag}.capture_catalog')
            self._seal(f'{tag}.capture_catalog', lambda: getattr(capture, 'catalog', None),
                       lambda o: self.catalog_sha256 if o is c.catalog else catalog_digest(o), unit_scoped=True)

        # Hook live consumer encode on adapter (idempotent) to verify live slots AT USE and emit consumer use event
        self._hook_w_encode(adapter, backend, unit, owner)
        self._unit_w_owners[key] = (stream, record, tuple(seal_keys))
        return record

    def _hook_w_encode(self, adapter, backend, unit, owner):
        orig = getattr(adapter, 'encode', None)
        if not callable(orig) or getattr(orig, '_a2_consumed_w_hook', False):
            return
        seal = self
        c = self.consumed

        def observed_encode(*args, **kwargs):
            site = _caller_site(skip=2)
            if _is_verifier_site(site):
                raise ConsumedRefusal('REFUSE_CONSUMED_VERIFIER_USE_EVENT', 'w.encode',
                                      f'W encode invoked by verifier ({site})')
            live_cat = getattr(adapter, 'catalog', None)
            if live_cat is not c.catalog:
                raise ConsumedRefusal('REFUSE_CONSUMED_WIRE_CATALOG', 'w.catalog',
                                      f'W adapter catalog substituted at use ({unit}, {owner})')
            if backend is not None and getattr(backend, 'catalog', None) is not c.catalog:
                raise ConsumedRefusal('REFUSE_CONSUMED_WIRE_CATALOG', 'w.catalog',
                                      f'W backend catalog substituted at use ({unit}, {owner})')
            live_voc = getattr(live_cat, 'vocabulary', None)
            if live_voc is not c.vocabulary:
                raise ConsumedRefusal('REFUSE_CONSUMED_MUTATED', 'w.vocabulary',
                                      f'W vocabulary substituted at use ({unit}, {owner})')
            live_prior = getattr(adapter, 'law_prior', None)
            if c.route == 'declared' and live_prior is not None:
                raise ConsumedRefusal('REFUSE_CONSUMED_PRIOR', 'w.law_prior',
                                      f'declared W adapter given explicit law_prior at use ({unit}, {owner})')
            if c.route == 'literal_L3' and live_prior is not c.law_prior:
                raise ConsumedRefusal('REFUSE_CONSUMED_PRIOR', 'w.law_prior',
                                      f'literal_L3 W adapter law_prior moved at use ({unit}, {owner})')
            result = orig(*args, **kwargs)
            seal.record_use_event(
                reader='W', unit=unit, owner=owner, origin='consumer', kind='w_encode', site=site,
                live_slot_bound=True,
                evidence=dict(catalog_sha256=seal.catalog_sha256,
                              vocabulary_sha256=tokens_sha256(live_voc.tokens),
                              source_hash=live_cat.source.source_hash,
                              law_prior_sha256=None if live_prior is None else prior_sha256(live_prior)),
            )
            return result

        observed_encode._a2_consumed_w_hook = True
        observed_encode.__wrapped__ = orig
        adapter.encode = observed_encode

    # -- P per-game live owners
    def check_p_owner(self, owner, *, case=None, unit=None):
        """Check and seal one P owner just built: requires DeclaredSourceConfig on EVERY route with P
        (declared and custom_P), verifies P's consumed law prior is honestly NULL, enforces unique (unit, owner),
        seals live slots, and hooks live backend.encode for at-use checks and consumer use events."""
        c = self.consumed
        L = REGISTERED_LINEAGE
        unit_id = str(unit if unit is not None else (case if case is not None else getattr(owner, 'case', None)))
        owner_name = getattr(owner, 'owner', None)
        if owner_name not in OWNERS:
            raise ConsumedRefusal('REFUSE_CONSUMED_INCOMPLETE', 'p.owner',
                                  f'invalid P owner {owner_name!r} for {unit_id}')
        key = (unit_id, owner_name)
        if key in self._seen_p_keys:
            detail = f'duplicate P owner ({unit_id}, {owner_name})'
            self.refusal = self.refusal or dict(code='REFUSE_CONSUMED_DUPLICATE_OWNER', item='p.owner', detail=detail)
            raise ConsumedRefusal('REFUSE_CONSUMED_DUPLICATE_OWNER', 'p.owner', detail)
        self._seen_p_keys.add(key)

        record = dict(
            unit=unit_id, owner=owner_name,
            config_type=None, source_hash=None, source_payload_sha256=None,
            vocabulary_sha256=None, dex_root=None, dex_content_sha256=None,
            node_path=None, law_prior_sha256=None,
            items={}, sealed_rechecked=0, not_built=None,
        )
        if getattr(owner, 'backend', None) is None:
            record['not_built'] = str((getattr(owner, 'refusal', None) or {}).get('reason', 'no backend'))[:500]
            self._unit_p_owners[key] = (owner, record, ())
            return record

        env = owner.backend.env
        tag = f'p:{unit_id}:{owner_name}'
        seal_keys = []

        def check_item(item, condition, detail, **evidence):
            record['items'][item] = dict(evidence=dict(evidence), detail=None if condition else str(detail)[:2000])
            if not condition:
                code = _code(item)
                self.refusal = self.refusal or dict(code=code, item=item, detail=str(detail)[:2000])
                raise ConsumedRefusal(code, item, detail)

        # p.dex: check root & live cache or seam WITHOUT emitting any consumer use event
        from pokezero import dex as D
        root = Path(env.config.resolved_showdown_root()).resolve()
        registered_root = self.registration['dex']['roots'].get(self.cluster)
        registered_dex_sha = self.registration['dex']['content_sha256']
        seam = getattr(env, '_mechanics_dex', None)
        record['dex_root'] = str(root)
        seam_dex_id = None
        if seam is None:
            slot = lambda: D._DEX_CACHE.get(root)
            cached = slot()
            cached_sha = None if cached is None else dex_content_sha256(cached)
            record['dex_content_sha256'] = cached_sha
            expected_cached = self._dex_cache_obj if self._dex_cache_obj is not None else c.dex
            dex_ok = (registered_root is not None and str(root) == registered_root
                      and cached is not None and cached is expected_cached and cached_sha == registered_dex_sha)
            check_item('p.dex', dex_ok,
                       f'P reads dex of {root} (sha {cached_sha}, same_cache={cached is expected_cached}), '
                       f'registered {registered_root}',
                       root=str(root), content_sha256=cached_sha, seam=False,
                       same_cache_object=(cached is expected_cached))
            self._seal(f'{tag}.dex_slot', slot, id, unit_scoped=True)
            seal_keys.append(f'{tag}.dex_slot')
        else:
            # Inspect the unwrapped underlying seam directly (never records a consumer use event!)
            unwrapped = getattr(seam, '__wrapped__', seam)
            own = unwrapped(root)
            own_sha = dex_content_sha256(own)
            seam_dex_id = id(own)
            record['dex_content_sha256'] = own_sha
            dex_ok = (registered_root is not None and str(root) == registered_root and own_sha == registered_dex_sha)
            check_item('p.dex', dex_ok,
                       f'P mechanics dex seam returns content {own_sha} for {root}, registered {registered_dex_sha}',
                       root=str(root), content_sha256=own_sha, seam=True)
            # Seal the LIVE seam attribute on env (not a lambda capturing a local variable)
            self._seal(f'{tag}.dex_slot', lambda: getattr(env, '_mechanics_dex', None),
                       lambda s: dex_content_sha256(getattr(s, '__wrapped__', s)(root)), unit_scoped=True)
            seal_keys.append(f'{tag}.dex_slot')

        # p.belief_source: DeclaredSourceConfig REQUIRED on every qualifying P route (declared AND custom_P!)
        source = getattr(env, '_belief_set_source', None)
        from pokezero import local_showdown as LS
        declared_config = getattr(LS, 'DeclaredSourceConfig', None)
        cfg_type = type(env.config).__name__
        src_hash = None if source is None else source.metadata.source_hash
        src_payload = None if source is None else _source_payload_sha256(source)
        record['config_type'] = cfg_type
        record['source_hash'] = src_hash
        record['source_payload_sha256'] = src_payload
        same_as_w = (source is c.source)
        src_ok = (declared_config is not None and type(env.config) is declared_config
                  and source is not None and src_hash == L['source_hash']
                  and src_payload == L['source_payload_sha256']
                  and (c.route != 'declared' or same_as_w))
        check_item('p.belief_source', src_ok,
                   f'P config is {cfg_type} (DeclaredSourceConfig required); source {src_hash} '
                   f'payload {src_payload} same_object={same_as_w}',
                   config_type=cfg_type, source_hash=src_hash, payload_sha256=src_payload,
                   same_object=same_as_w)
        self._seal(f'{tag}.belief_source', lambda: getattr(env, '_belief_set_source', None),
                   id if same_as_w else _source_payload_sha256, unit_scoped=True)
        seal_keys.append(f'{tag}.belief_source')

        # p.vocabulary
        pvoc = getattr(env.config, 'category_vocab', None)
        pvoc_sha = None if pvoc is None else tokens_sha256(pvoc.tokens)
        record['vocabulary_sha256'] = pvoc_sha
        check_item('p.vocabulary', pvoc is c.vocabulary and pvoc_sha == L['category_vocabulary_sha256'],
                   f'P category vocabulary is not the sealed object ({pvoc_sha})',
                   vocabulary_sha256=pvoc_sha, same_object=(pvoc is c.vocabulary))
        self._seal(f'{tag}.vocabulary', lambda: getattr(env.config, 'category_vocab', None), id, unit_scoped=True)
        seal_keys.append(f'{tag}.vocabulary')

        # p.node
        node = getattr(env.config, 'node_binary', None)
        resolved_node = None if node is None else str(Path(node).resolve())
        record['node_path'] = resolved_node
        check_item('p.node', resolved_node is not None and self.node_path is not None
                   and resolved_node == self.node_path,
                   f'P runs Node {resolved_node}, registered {self.node_path}',
                   node_path=resolved_node)

        # p.contract
        contract = getattr(owner, 'contract', None)
        contract_ok = contract is not None and (contract is c.contract or contract == c.contract)
        check_item('p.contract', contract_ok, 'P actor contract is not the checked contract',
                   source_hash=getattr(contract, 'belief_set_source_hash', None),
                   matches_checked=contract_ok)

        # p.law_prior: P is declared-source, incremental, reference-only under law 3; consumed law prior MUST be NULL!
        p_prior = getattr(env, '_set_posterior_law_prior', None)
        p_prior_sha = None if p_prior is None else prior_sha256(p_prior)
        record['law_prior_sha256'] = p_prior_sha
        check_item('p.law_prior', p_prior is None,
                   f'P consumed law prior must be NULL (honest null, not K1/literal), got {p_prior_sha}',
                   law_prior_sha256=p_prior_sha)
        self._seal(f'{tag}.law_prior', lambda: getattr(env, '_set_posterior_law_prior', None),
                   lambda o: prior_sha256(o), unit_scoped=True, allow_none=True)
        seal_keys.append(f'{tag}.law_prior')

        # Hook live backend.encode to check live slots AT USE and emit genuine consumer use events
        self._hook_p_encode(owner, env, unit_id, owner_name, seam_dex_id)
        self._unit_p_owners[key] = (owner, record, tuple(seal_keys), seam_dex_id)
        return record

    def _hook_p_encode(self, p_owner, env, unit, owner_name, seam_dex_id):
        backend = p_owner.backend
        orig = getattr(backend, 'encode', None)
        if not callable(orig) or getattr(orig, '_a2_consumed_p_hook', False):
            return
        seal = self
        c = self.consumed
        L = REGISTERED_LINEAGE

        def observed_encode(*args, **kwargs):
            site = _caller_site(skip=2)
            if _is_verifier_site(site):
                raise ConsumedRefusal('REFUSE_CONSUMED_VERIFIER_USE_EVENT', 'p.encode',
                                      f'P encode invoked by verifier ({site})')
            live_src = getattr(env, '_belief_set_source', None)
            if live_src is None or live_src.metadata.source_hash != L['source_hash']:
                raise ConsumedRefusal('REFUSE_CONSUMED_MUTATED', 'p.belief_source',
                                      f'P belief source moved at use ({unit}, {owner_name})')
            live_voc = getattr(env.config, 'category_vocab', None)
            if live_voc is not c.vocabulary:
                raise ConsumedRefusal('REFUSE_CONSUMED_MUTATED', 'p.vocabulary',
                                      f'P vocabulary moved at use ({unit}, {owner_name})')
            live_prior = getattr(env, '_set_posterior_law_prior', None)
            if live_prior is not None:
                raise ConsumedRefusal('REFUSE_CONSUMED_PRIOR', 'p.law_prior',
                                      f'P law_prior became non-null at use ({unit}, {owner_name})')
            result = orig(*args, **kwargs)
            seal.record_use_event(
                reader='P', unit=unit, owner=owner_name, origin='consumer', kind='p_encode', site=site,
                live_slot_bound=True,
                evidence=dict(config_type=type(env.config).__name__,
                              source_hash=live_src.metadata.source_hash,
                              source_payload_sha256=_source_payload_sha256(live_src),
                              vocabulary_sha256=tokens_sha256(live_voc.tokens),
                              law_prior_sha256=None),
            )
            return result

        observed_encode._a2_consumed_p_hook = True
        observed_encode.__wrapped__ = orig
        backend.encode = observed_encode

    def _recheck_dex_consumption(self, unit):
        """Require instrumentation import (no silent skip!) and validate every recorded P dex consumption event."""
        if not self._unit_p_owners:
            return
        try:
            from gpu_engine.a2_python_constructed import dex_consumption
        except ImportError as error:
            detail = f'missing P dex consumption instrumentation: {error}'
            self.refusal = self.refusal or dict(code='REFUSE_CONSUMED_USE_EVENT', item='p.dex', detail=detail)
            raise ConsumedRefusal('REFUSE_CONSUMED_USE_EVENT', 'p.dex', detail) from None
        registered_root = self.registration['dex']['roots'].get(self.cluster)
        valid_ids = {id(self.consumed.dex)} if self.consumed.dex is not None else set()
        if self._dex_cache_obj is not None:
            valid_ids.add(id(self._dex_cache_obj))
        for (u, owner_name), entry in list(self._unit_p_owners.items()):
            if u != unit:
                continue
            p_owner, record = entry[0], entry[1]
            if record.get('not_built') is not None:
                continue
            seam_id = entry[3] if len(entry) > 3 else None
            allowed = valid_ids | ({seam_id} if seam_id is not None else set())
            calls = dex_consumption(p_owner)
            if not calls:
                detail = f'P owner ({u}, {owner_name}) recorded zero dex consumption events'
                self.refusal = self.refusal or dict(code='REFUSE_CONSUMED_USE_EVENT', item='p.dex', detail=detail)
                raise ConsumedRefusal('REFUSE_CONSUMED_USE_EVENT', 'p.dex', detail)
            for call in calls:
                site = str(call.get('site') or '')
                if _is_verifier_site(site):
                    detail = f'P owner ({u}, {owner_name}) dex read came from verifier site {site!r}'
                    self.refusal = self.refusal or dict(code='REFUSE_CONSUMED_VERIFIER_USE_EVENT', item='p.dex',
                                                        detail=detail)
                    raise ConsumedRefusal('REFUSE_CONSUMED_VERIFIER_USE_EVENT', 'p.dex', detail)
                if str(call.get('resolved')) != registered_root or call.get('id') not in allowed:
                    detail = (f'P owner ({u}, {owner_name}) read another dex at {site} '
                              f'({call.get("resolved")}, id={call.get("id")})')
                    self.refusal = self.refusal or dict(code='REFUSE_CONSUMED_DEX', item='p.dex', detail=detail)
                    raise ConsumedRefusal('REFUSE_CONSUMED_DEX', 'p.dex', detail)
                self.record_use_event(
                    reader='P', unit=u, owner=owner_name, origin='consumer', kind='dex_read', site=site,
                    live_slot_bound=True,
                    evidence=dict(resolved=str(call.get('resolved')), seam=call.get('seam')),
                )

    # -- startup, per-unit, and final rechecks
    def _recheck_phase(self, phase, unit=None):
        self._check_process_alive(f'{phase}/{unit}')
        g_checked, g_digests = self._check_watch_table(self.watch, f'{phase}/{unit}')
        u_checked, u_digests = self._check_watch_table(self.unit_watch, f'{phase}/{unit}')
        self.verify_node_processes(unit=unit)
        self.recheck_count += 1
        all_checked = sorted(set(g_checked) | set(u_checked))
        all_digests = dict(g_digests, **u_digests)
        return dict(phase=phase, unit=None if unit is None else str(unit),
                    slots_checked=all_checked, slot_digests=all_digests, detail=None)

    def recheck_startup(self):
        rec = self._recheck_phase('startup', unit=None)
        self.startup_recheck = rec
        return rec

    def recheck(self, unit=None, *, require_use_events=True):
        """Recheck every live slot (global and unit-scoped), validate consumer use events for ``unit``,
        build and seal the per-unit consumed record (CONSUMED_UNIT_SPEC), and release unit-scoped owners."""
        if unit is None:
            return self.recheck_startup()
        unit = str(unit)
        recheck_rec = self._recheck_phase('unit', unit=unit)
        self._recheck_dex_consumption(unit)

        # Update per-owner rechecked counts and collect unit owners
        w_list = []
        for (u, owner_name) in sorted(k for k in self._unit_w_owners if k[0] == unit):
            _, rec, seal_keys = self._unit_w_owners.pop((u, owner_name))
            rec['sealed_rechecked'] = sum(1 for sk in seal_keys if sk in recheck_rec['slot_digests'])
            w_list.append(rec)
        p_list = []
        for (u, owner_name) in sorted(k for k in self._unit_p_owners if k[0] == unit):
            entry = self._unit_p_owners.pop((u, owner_name))
            rec, seal_keys = entry[1], entry[2]
            rec['sealed_rechecked'] = sum(1 for sk in seal_keys if sk in recheck_rec['slot_digests'])
            p_list.append(rec)

        # Clear unit-scoped seals for this unit so no owner outlives its unit
        self.unit_watch = {k: v for k, v in self.unit_watch.items()
                           if not (k.startswith(f'w:{unit}:') or k.startswith(f'p:{unit}:'))}

        events = list(self._use_events.get(unit, ()))
        if require_use_events:
            self._require_unit_use_events(unit, w_list, p_list, events)

        children_map = self._unit_children.get(unit) or {k[0]: v for k, v in self.node_processes.items()}
        unit_children = [children_map[pid] for pid in sorted(children_map)]

        unit_record = dict(
            schema=UNIT_SCHEMA,
            exec_id=self.exec_id,
            route=self.route,
            unit=unit,
            registration_sha256=self.registration_sha256,
            lineage_sha256=_json_sha(dict(REGISTERED_LINEAGE)),
            process=dict(self.process),
            simulator_children=unit_children,
            w_owners=w_list,
            p_owners=p_list,
            use_events=events,
            recheck=recheck_rec,
            named_limits=list(NAMED_LIMITS),
            refusal=None if self.refusal is None else dict(self.refusal),
        )
        unit_record['unit_digest'] = unit_record_digest(unit_record)
        S.check(CONSUMED_UNIT_SPEC, unit_record, f'consumed_unit[{unit}]')
        self.unit_records[unit] = unit_record
        if unit not in self.unit_order:
            self.unit_order.append(unit)
        if self._consumed_stream is not None:
            self._consumed_stream.write(S.dumps(unit_record))
            self._consumed_stream.flush()
        return unit_record

    def _require_unit_use_events(self, unit, w_list, p_list, events):
        if ROUTE_D_REQUIRED[self.route]:
            if not any(e['reader'] == 'D' and e['origin'] == 'consumer' for e in events):
                detail = f'unit {unit} has no consumer D use event'
                self.refusal = self.refusal or dict(code='REFUSE_CONSUMED_USE_EVENT', item='d.use', detail=detail)
                raise ConsumedRefusal('REFUSE_CONSUMED_USE_EVENT', 'd.use', detail)
        if ROUTE_W_REQUIRED[self.route]:
            for rec in w_list:
                if rec.get('not_built') is not None:
                    continue
                if not any(e['reader'] == 'W' and e['owner'] == rec['owner'] and e['origin'] == 'consumer'
                           for e in events):
                    detail = f'unit {unit} W owner {rec["owner"]} has no consumer use event'
                    self.refusal = self.refusal or dict(code='REFUSE_CONSUMED_USE_EVENT', item='w.use', detail=detail)
                    raise ConsumedRefusal('REFUSE_CONSUMED_USE_EVENT', 'w.use', detail)
        if ROUTE_P_REQUIRED[self.route]:
            for rec in p_list:
                if rec.get('not_built') is not None:
                    continue
                if not any(e['reader'] == 'P' and e['owner'] == rec['owner'] and e['kind'] == 'dex_read'
                           and e['origin'] == 'consumer' for e in events):
                    detail = f'unit {unit} P owner {rec["owner"]} has no consumer dex_read event'
                    self.refusal = self.refusal or dict(code='REFUSE_CONSUMED_USE_EVENT', item='p.dex', detail=detail)
                    raise ConsumedRefusal('REFUSE_CONSUMED_USE_EVENT', 'p.dex', detail)
                if not any(e['reader'] == 'P' and e['owner'] == rec['owner'] and e['kind'] == 'p_encode'
                           and e['origin'] == 'consumer' for e in events):
                    detail = f'unit {unit} P owner {rec["owner"]} has no consumer p_encode event'
                    self.refusal = self.refusal or dict(code='REFUSE_CONSUMED_USE_EVENT', item='p.encode', detail=detail)
                    raise ConsumedRefusal('REFUSE_CONSUMED_USE_EVENT', 'p.encode', detail)

    def final(self, *, expected_units=None, runner_node_children=None):
        """Finalise the seal: run the final recheck and return the strict run-level record (CONSUMED_RUN_SPEC).
        Contains NO 'ok' or 'complete' booleans; the evaluator recomputes the verdict from evidence."""
        reasons = []
        try:
            self.final_recheck = self._recheck_phase('final', unit=None)
        except ConsumedRefusal as refusal:
            reasons.append(refusal.code)
        expected = EXPECTED_ITEMS[self.route]
        missing_items = [item for item in expected if item not in self._passed_items]
        extra_items = sorted(set(self.items) - set(expected))
        if missing_items or extra_items:
            reasons.append('REFUSE_CONSUMED_INCOMPLETE')

        units_list = list(self.unit_order) if expected_units is None else [str(u) for u in expected_units]
        if set(self.unit_records) != set(units_list):
            reasons.append('REFUSE_CONSUMED_INCOMPLETE')
        for u in units_list:
            urec = self.unit_records.get(u)
            if urec is None:
                continue
            if ROUTE_W_REQUIRED[self.route]:
                got_w = [o['owner'] for o in urec['w_owners'] if o.get('not_built') is None]
                if sorted(got_w) != list(OWNERS):
                    reasons.append('REFUSE_CONSUMED_INCOMPLETE')
            if ROUTE_P_REQUIRED[self.route]:
                got_p = [o['owner'] for o in urec['p_owners'] if o.get('not_built') is None]
                if sorted(got_p) != list(OWNERS):
                    reasons.append('REFUSE_CONSUMED_INCOMPLETE')

        agreement = None
        if runner_node_children is not None:
            mine = {(k[0], v['sha256']) for k, v in self.node_processes.items()}
            theirs = {(int(ch['pid']), ch['sha256']) for ch in runner_node_children.get('children', [])}
            unmatched = sorted(theirs - mine)
            agreement = dict(runner_children=len(theirs), matched=len(theirs) - len(unmatched),
                             unmatched=[dict(pid=pid, sha256=sha) for pid, sha in unmatched])
            if unmatched:
                reasons.append('REFUSE_CONSUMED_NODE')
                self.refusal = self.refusal or dict(
                    code='REFUSE_CONSUMED_NODE', item='node.process',
                    detail=f'runner verified Node children this check did not: {unmatched[:4]}')

        if self.refusal and self.refusal['code'] not in reasons:
            reasons.append(self.refusal['code'])

        children_list = [self.node_processes[k] for k in sorted(self.node_processes)]
        proc = self.process or dict(pid=os.getpid(), ppid=os.getppid(), start_time='', exec_id=self.exec_id)
        record = dict(
            schema=SCHEMA,
            exec_id=self.exec_id,
            route=self.route,
            lineage=REGISTERED_LINEAGE['lineage'],
            lineage_sha256=_json_sha(dict(REGISTERED_LINEAGE)),
            registration_sha256=self.registration_sha256,
            process=dict(proc),
            expected_items=list(expected),
            items=self.items,
            w_items=list(W_ITEMS) if ROUTE_W_REQUIRED[self.route] else [],
            p_items=list(P_ITEMS) if ROUTE_P_REQUIRED[self.route] else [],
            expected_units=list(units_list),
            unit_digests={u: self.unit_records[u]['unit_digest'] for u in sorted(self.unit_records)},
            rechecks=dict(startup=self.startup_recheck, units=list(self.unit_order),
                          final=self.final_recheck, count=self.recheck_count),
            simulator_children=children_list,
            node_agreement=agreement,
            named_limits=list(NAMED_LIMITS),
            refusal=None if self.refusal is None else dict(self.refusal),
            reasons=sorted(set(reasons)),
        )
        S.check(CONSUMED_RUN_SPEC, record, 'consumed_run')
        return record


# ------------------------------------------------------------------------------------------- writing sealed files

def write_consumed(out_dir, run_record, unit_records):
    """Write strictly validated consumed.json and consumed.jsonl into ``out_dir`` (before seal_run)."""
    out = Path(out_dir)
    S.check(CONSUMED_RUN_SPEC, run_record, 'consumed_run')
    seen = set()
    lines = []
    for rec in unit_records:
        S.check(CONSUMED_UNIT_SPEC, rec, f'consumed_unit[{rec.get("unit")}]')
        u = rec['unit']
        if u in seen:
            raise S.SchemaError('DUPLICATE_COORDINATE', 'consumed.jsonl', repr(u))
        seen.add(u)
        lines.append(S.dumps(rec))
    (out / 'consumed.jsonl').write_text(''.join(lines), encoding='utf-8')
    (out / 'consumed.json').write_text(S.dumps(run_record), encoding='utf-8')


# ------------------------------------------------------------------------------------------- startup check

def check_consumed(consumed, registration):
    """Run every required item of EXPECTED_ITEMS[consumed.route] on the live consumed objects and return a Seal."""
    if type(registration) is not Registration:
        raise ConsumedRefusal('REFUSE_CONSUMED_REGISTRATION', 'registration.bound', 'not a loaded registration')
    if consumed.route not in EXPECTED_ITEMS:
        raise ValueError(f'route {consumed.route!r} not in {ROUTES}')
    seal = Seal(consumed, registration)
    try:
        _check(seal, consumed, seal.registration, seal.registration_sha256)
    except ConsumedRefusal as refusal:
        refusal.seal = seal
        raise
    return seal


def _check(seal, consumed, registration, registration_sha256):
    c, L, reg = consumed, REGISTERED_LINEAGE, registration

    if seal.process is None:
        raise ConsumedRefusal('REFUSE_CONSUMED_PROCESS', 'process', 'no /proc: cannot observe process identity')

    # -- registration / lineage
    if reg.get('lineage') != L['lineage']:
        seal._fail('registration.bound', f'registration is for lineage {reg.get("lineage")!r}',
                   sha256=registration_sha256, lineage=reg.get('lineage'))
    if REGISTERED_REGISTRATION_SHA256 is not None and registration_sha256 != REGISTERED_REGISTRATION_SHA256:
        seal._fail('registration.bound',
                   f'registration {registration_sha256} is not registered {REGISTERED_REGISTRATION_SHA256}',
                   sha256=registration_sha256, lineage=reg.get('lineage'))
    if REGISTERED_REGISTRATION_SHA256 is None:
        seal._record_item('registration.bound', dict(sha256=registration_sha256, lineage=reg.get('lineage')),
                          passed=False, detail='no registration is registered yet (candidate only)')
    else:
        seal._pass('registration.bound', sha256=registration_sha256, lineage=reg.get('lineage'))

    from pokezero import set_source as SS
    record = SS.LINEAGES.get(L['pin'])
    lineage_dict = (dict(zip(type(record)._fields, tuple.__iter__(record)))
                    if record is not None and tuple.__len__(record) == len(L) else {})
    seal._require('lineage.record', lineage_dict == dict(L),
                  'the module lineage record differs from the registered copy',
                  **lineage_dict, sha256=_json_sha(lineage_dict))

    # -- vocabulary binding
    from pokezero.category_vocab import CategoryVocabulary
    v = c.vocabulary
    ext = list(getattr(v, 'extension', ()))
    seal._require('binding.class', type(v) is CategoryVocabulary and ext == []
                  and type(v.tokens) is tuple and type(v.oov_buckets) is int,
                  f'consumed vocabulary is {type(v).__name__}, not plain CategoryVocabulary',
                  class_name=type(v).__name__, extension=ext,
                  tokens_type=type(v.tokens).__name__, oov_buckets_type=type(v.oov_buckets).__name__,
                  encode_origin=_origin(CategoryVocabulary.encode))
    tokens, aliases = tuple(v.tokens), dict(v.aliases)
    t_sha = tokens_sha256(tokens)
    v_size = 1 + len(tokens) + v.oov_buckets
    seal._require('binding.rows', t_sha == L['category_vocabulary_sha256']
                  and v_size == L['category_vocab_size'] and v.oov_buckets == OOV_BUCKETS,
                  f'rows digest {t_sha} / size {v_size}',
                  sha256=t_sha, rows=len(tokens), oov_buckets=v.oov_buckets, size=v_size)
    b_sha = binding_sha256(tokens, v.oov_buckets, aliases)
    seal._require('binding.aliases', b_sha == L['category_vocabulary_binding'],
                  f'binding digest {b_sha}',
                  binding_sha256=b_sha, aliases=len(aliases))
    expected_idx = independent_lookup(tokens, aliases)
    index = getattr(v, '_index', None)
    wrong = sorted(k for k in set(expected_idx) | set(index or {}) if (index or {}).get(k) != expected_idx.get(k))
    oov_off = getattr(v, '_oov_offset', None)
    obs_oov = sorted(getattr(v, '_observed_oov', set()) or ())
    seal._require('binding.index', type(index) is dict and not wrong
                  and oov_off == 1 + len(tokens) and not obs_oov,
                  f'{len(wrong)} index entries differ (first {wrong[:4]}), oov_offset {oov_off}',
                  entries=len(expected_idx), wrong_count=len(wrong), oov_offset=oov_off, observed_oov=obs_oov)
    bad = [key for key, row in expected_idx.items() if v.encode(key) != row]
    empty_row = v.encode('')
    obs_after = sorted(getattr(v, '_observed_oov', set()) or ())
    seal._require('binding.encode', not bad and empty_row == 0 and not obs_after,
                  f'{len(bad)} strings encode to another row (first {bad[:4]})',
                  strings=len(expected_idx), bad_count=len(bad), empty_row=empty_row, observed_oov=obs_after)
    others = sorted(name for name, obj in c.vocabularies.items() if obj is not v)
    seal._require('binding.shared', not others, f'readers hold other vocabulary objects: {others}',
                  readers=sorted(c.vocabularies), mismatched=others)
    seal.copies.update(tokens=copy.deepcopy(tokens), aliases=copy.deepcopy(aliases), index=copy.deepcopy(index))
    vocab_digest = lambda o: _json_sha(dict(tokens=list(o.tokens), oov=o.oov_buckets, aliases=dict(o.aliases),
                                            index=sorted(o._index.items()), offset=o._oov_offset,
                                            observed=sorted(o._observed_oov), cls=type(o).__qualname__))
    seal._seal('vocabulary', seal._slot_getter('vocabulary', lambda: c.vocabulary), vocab_digest)
    for name in sorted(c.vocabularies):
        seal._seal(f'vocabulary.{name}',
                   seal._slot_getter(f'vocabulary.{name}', lambda name=name: c.vocabularies[name]), vocab_digest)

    # -- dex (must precede source coverage when dex is checked)
    _check_dex(seal, c, reg)

    # -- source, pin, compiled catalog & wire catalog
    _check_source_and_catalog(seal, c)

    # -- node
    _check_node(seal, c, reg)

    # -- prior, law tables, isolation
    if c.route in ('declared', 'guard_d_only'):
        _check_declared_prior(seal, c)
    elif c.route == 'literal_L3':
        _check_literal_prior(seal, c)
        _check_isolation(seal, c)
    elif c.route == 'custom_P':
        _check_custom_p_prior(seal, c)

    # -- actor
    _check_actor(seal, c, reg)

    # -- startup recheck
    seal.recheck_startup()


def _check_dex(seal, c, reg):
    from pokezero import dex as D
    root = Path(c.showdown_root).expanduser().resolve()
    envs = {name: os.environ.get(name) for name in ROOT_VARIABLES}
    roots = reg['dex']['roots']
    clusters = [name for name, path in sorted(roots.items()) if path and str(root) == path]
    seal.cluster = clusters[0] if len(clusters) == 1 else None
    env_resolved = {k: (None if val is None else str(Path(val).resolve())) for k, val in envs.items()}
    seal._require('dex.root', seal.cluster is not None and all(
        val is not None and val == str(root) for val in env_resolved.values()),
        f'readers configured with {root}, environment {envs}, registered roots {roots}',
        root=str(root), cluster=seal.cluster, env_roots=env_resolved)
    head = git_head(root)
    seal._require('dex.head', head == reg['dex']['head'], f'HEAD {head}, registered {reg["dex"]["head"]}', head=head)
    node_for_tree = c.node_paths.get('runner') or next(iter(c.node_paths.values()))
    tree = compiled_tree_sha256(root, node_for_tree)
    seal._require('dex.compiled_tree', tree == reg['dex']['compiled_tree_sha256'],
                  f'compiled tree {tree}, registered {reg["dex"]["compiled_tree_sha256"]}', sha256=tree)
    cached = D._DEX_CACHE.get(root)
    target_dex = c.dex if c.dex is not None else cached
    cached_sha = None if cached is None else dex_content_sha256(cached)
    target_sha = None if target_dex is None else dex_content_sha256(target_dex)
    frozen_copy = target_dex is not None and isinstance(getattr(target_dex, 'moves', None), MappingProxyType)
    same_obj = cached is not None and cached is target_dex
    obj_ok = (cached is not None and target_dex is not None
              and cached_sha == reg['dex']['content_sha256']
              and (same_obj or (frozen_copy and target_sha == cached_sha)))
    seal._require('dex.object', obj_ok,
                  f'dex cache mismatch (same_object={same_obj}, frozen_copy={frozen_copy}, cache_sha={cached_sha})',
                  cache_present=(cached is not None), cache_content_sha256=cached_sha,
                  frozen_copy=frozen_copy, same_object=same_obj)
    seal._dex_cache_obj = cached
    fresh = D.load_showdown_dex(root)
    fresh_sha = dex_content_sha256(fresh)
    seal._require('dex.content', target_sha == fresh_sha == reg['dex']['content_sha256'],
                  f'consumed dex content {target_sha}; fresh {fresh_sha}; registered {reg["dex"]["content_sha256"]}',
                  sha256=target_sha, fresh_sha256=fresh_sha)
    if c.dex is not None:
        seal._seal('dex', seal._slot_getter('dex', lambda: c.dex), dex_content_sha256)
    seal._seal('dex.cache_slot', lambda: D._DEX_CACHE.get(root), dex_content_sha256)


def _check_source_and_catalog(seal, c):
    from gpu_engine import device_set_posterior as DSP
    from pokezero import set_source as SS
    L = REGISTERED_LINEAGE
    src = c.source
    dex_for_cov = c.dex if c.dex is not None else seal._dex_cache_obj

    if c.route in ('declared', 'guard_d_only', 'custom_P'):
        from pokezero import search_tables as ST
        from pokezero.v5_contract import source_variant_census
        problems = SS.variant_coverage(src, c.vocabulary, dex_for_cov)['problems']
        seal._require('binding.coverage', not problems,
                      f'{len(problems)} variant value(s) lack an enumerated row',
                      problems_count=len(problems))
        comp_hash = None if c.compiled_source is None else c.compiled_source.source_hash
        hash_ok = (src.metadata.source_hash == L['source_hash']
                   and (c.route == 'custom_P' or comp_hash == L['source_hash']))
        seal._require('source.hash', hash_ok,
                      f'source {src.metadata.source_hash}, compiled {comp_hash}',
                      source_hash=src.metadata.source_hash, compiled_source_hash=comp_hash)
        payload = _source_payload_sha256(src)
        seal._require('source.payload', payload == L['source_payload_sha256'], f'payload {payload}', sha256=payload)
        census = source_variant_census(src)
        over = list(census['species_over_capacity'])
        seal._require('source.census', census['source_rows_sha256'] == L['source_rows_sha256'] and not over,
                      f'census rows {census["source_rows_sha256"]}',
                      source_rows_sha256=census['source_rows_sha256'],
                      species=len(census['species_variants']), species_over_capacity=over)
        if c.route != 'custom_P':
            same_reg = DSP._SOURCES.get(L['source_hash']) is src
            seal._require('source.registry', same_reg,
                          'the source registry does not hold the checked source object',
                          source_hash=L['source_hash'], same_object=same_reg)
            seal._seal('source.registry_slot', lambda: DSP._SOURCES.get(L['source_hash']), _source_payload_sha256)
        seal._seal('source', seal._slot_getter('source', lambda: c.source), _source_payload_sha256)
        labels = c.labels_vocabulary
        seal._require('source.labels', labels.sha256 == L['label_vocabulary_sha256']
                      and labels.source_binding_sha256 == L['source_rows_sha256'],
                      f'label vocabulary {labels.sha256}',
                      sha256=labels.sha256, source_binding_sha256=labels.source_binding_sha256)
        pin = ST.search_table_pin(L['pin'])
        p_sha = pin_sha256(pin)
        seal._require('pin.record', p_sha == L['pin_sha256'] and pin.sha256 == L['pin_sha256']
                      and pin.source_hash == L['source_hash'] and pin.k1_prior_sha256 == L['k1_prior_sha256'],
                      f'pin {p_sha}',
                      sha256=p_sha, attr_sha256=pin.sha256, source_hash=pin.source_hash,
                      k1_prior_sha256=pin.k1_prior_sha256)
    else:
        # literal_L3: verify literal source content, compiled source hash, registry identity, and expected digest
        literal = src.metadata.source_hash
        payload = _source_payload_sha256(src)
        comp_hash = None if c.compiled_source is None else c.compiled_source.source_hash
        comp_sha = None if c.compiled_source is None else compiled_source_digest(c.compiled_source)
        reg_same = DSP._SOURCES.get(literal) is src
        exp_payload = c.expected_literal_source_sha256
        lit_ok = (literal != L['source_hash'] and c.compiled_source is not None
                  and comp_hash == literal and reg_same
                  and (exp_payload is None or payload == exp_payload))
        seal._require('source.witness_literal', lit_ok,
                      f'literal source {literal} (payload {payload}, expected {exp_payload}, reg_same={reg_same})',
                      source_hash=literal, payload_sha256=payload, compiled_source_hash=comp_hash,
                      compiled_content_sha256=comp_sha, registry_same_object=reg_same,
                      expected_payload_sha256=exp_payload)
        seal._seal('source', seal._slot_getter('source', lambda: c.source), _source_payload_sha256)
        seal._seal('source.registry_slot', lambda: DSP._SOURCES.get(literal), _source_payload_sha256)

    # Compiled catalog & wire catalog (all D/W routes; mandatory wire catalog checks on declared & literal_L3!)
    if c.route in ('declared', 'literal_L3', 'guard_d_only'):
        cat = c.catalog
        if cat is None:
            seal._fail('catalog.compiled', 'compiled catalog is absent', catalog_sha256=None)
        cat_sha = catalog_digest(cat)
        comp_sha = None if c.compiled_source is None else compiled_source_digest(c.compiled_source)
        cat_src = getattr(cat, 'source', None)
        cat_voc = getattr(cat, 'vocabulary', None)
        cat_dex = getattr(cat, 'dex', None)
        cat_law = getattr(getattr(cat, 'masks', None), 'set_posterior_law', None)
        cat_ckpt = getattr(cat, 'checkpoint_sha256', None)
        cat_voc_sha = None if cat_voc is None else tokens_sha256(cat_voc.tokens)
        cat_dex_sha = None if cat_dex is None else dex_content_sha256(cat_dex)
        expected_sh = L['source_hash'] if c.route in ('declared', 'guard_d_only') else src.metadata.source_hash
        cat_ok = (cat_src is c.compiled_source
                  and getattr(cat_src, 'source_hash', None) == expected_sh
                  and cat_voc is c.vocabulary and cat_voc_sha == L['category_vocabulary_sha256']
                  and cat_dex is c.dex and cat_dex_sha == seal.registration['dex']['content_sha256']
                  and cat_law == c.law)
        seal._require('catalog.compiled', cat_ok,
                      f'compiled catalog {cat_sha} does not match consumed source/vocab/dex/law',
                      catalog_sha256=cat_sha, compiled_source_sha256=comp_sha,
                      source_hash=getattr(cat_src, 'source_hash', None),
                      vocab_sha256=cat_voc_sha, dex_content_sha256=cat_dex_sha,
                      law=cat_law, checkpoint_sha256=cat_ckpt)
        seal.catalog_sha256 = cat_sha
        seal._seal('catalog', seal._slot_getter('catalog', lambda: c.catalog), catalog_digest)
        seal._seal('compiled_source', seal._slot_getter('compiled_source', lambda: c.compiled_source),
                   compiled_source_digest)

    if ROUTE_W_REQUIRED[c.route]:
        # Factory catalog (MANDATORY — never optional!)
        fac = c.w_factory
        fcat = None if fac is None else getattr(fac, 'catalog', None)
        ffunc_cat = None if fac is None else getattr(getattr(fac, 'functions', None), 'catalog', None)
        fadap_cat = None if fac is None else _adapter_catalog(getattr(fac, 'adapter', None))
        fcat_sha = None if fcat is None else catalog_digest(fcat)
        same_f = fcat is c.catalog
        same_ff = (ffunc_cat is None or ffunc_cat is c.catalog) and (getattr(fac, 'functions', None) is None or ffunc_cat is c.catalog)
        same_fa = (fadap_cat is None or fadap_cat is c.catalog) and (getattr(fac, 'adapter', None) is None or fadap_cat is c.catalog)
        seal._require('catalog.w_factory',
                      fac is not None and same_f and same_ff and same_fa and fcat_sha == seal.catalog_sha256,
                      f'W factory catalog substituted or missing: {fcat_sha} vs {seal.catalog_sha256} '
                      f'(same={same_f}, functions={same_ff}, adapter={same_fa})',
                      catalog_sha256=fcat_sha, same_object=same_f,
                      functions_same_object=same_ff, adapter_same_object=same_fa)
        seal._seal('catalog.w_factory',
                   seal._slot_getter('catalog.w_factory', lambda: getattr(c.w_factory, 'catalog', None)),
                   lambda o: seal.catalog_sha256 if o is c.catalog else catalog_digest(o))
        if getattr(fac, 'functions', None) is not None:
            seal._seal('catalog.w_factory.functions',
                       seal._slot_getter('catalog.w_factory.functions',
                                         lambda: getattr(c.w_factory.functions, 'catalog', None)),
                       lambda o: seal.catalog_sha256 if o is c.catalog else catalog_digest(o))
        if getattr(fac, 'adapter', None) is not None:
            seal._seal('catalog.w_factory.adapter',
                       seal._slot_getter('catalog.w_factory.adapter',
                                         lambda: _adapter_catalog(getattr(c.w_factory, 'adapter', None))),
                       lambda o: seal.catalog_sha256 if o is c.catalog else catalog_digest(o))

        # Adapter catalog (MANDATORY — never optional; resolves v5_observation.Adapter via check_adapter!)
        adap = c.w_adapter
        acat = _adapter_catalog(adap)
        acat_sha = None if acat is None else catalog_digest(acat)
        same_a = acat is c.catalog
        seal._require('catalog.w_adapter',
                      adap is not None and same_a and acat_sha == seal.catalog_sha256,
                      f'W adapter catalog substituted or missing: {acat_sha} vs {seal.catalog_sha256}',
                      catalog_sha256=acat_sha, same_object=same_a)
        seal._seal('catalog.w_adapter',
                   seal._slot_getter('catalog.w_adapter', lambda: _adapter_catalog(c.w_adapter)),
                   lambda o: seal.catalog_sha256 if o is c.catalog else catalog_digest(o))


def _check_node(seal, c, reg):
    node_path = reg['node']['paths'].get(seal.cluster)
    arch = ARCH_NAMES.get(platform.machine(), platform.machine())
    per_arch = reg['node']['arch'].get(arch) or {}
    seal.node_path = node_path
    paths = {name: str(Path(p).resolve()) for name, p in c.node_paths.items()}
    seal._require('node.path', node_path is not None and bool(paths) and set(paths.values()) == {node_path},
                  f'readers run Node {paths}, registered {node_path} on {seal.cluster}',
                  cluster=seal.cluster, expected_path=node_path, paths=paths)
    ident = node_identity(node_path)
    seal._require('node.sha256', ident['sha256'] == per_arch.get('sha256'),
                  f'Node sha256 {ident["sha256"]} on {arch}, registered {per_arch.get("sha256")}',
                  arch=arch, sha256=ident['sha256'])
    seal._require('node.version', ident['version'] == NODE_VERSION == reg['node']['version'],
                  f'Node {ident["version"]}', version=ident['version'])
    seal._require('node.build', ident['build_sha256'] == per_arch.get('build_sha256'),
                  f'Node build {ident["build_sha256"]} on {arch}',
                  arch=arch, sha256=ident['build_sha256'])
    seal._seal('node.binary', lambda: node_path, lambda p: _file_sha(p))
    if node_children(seal.process['pid']) is None:
        seal._fail('node.process', 'no /proc: child process executables cannot be verified',
                   verified_count=0, child_pids=[])
    seal.verify_node_processes('startup')


def _check_d_law_tables(seal, c, prior, *, registered_sha=None):
    """Mandatory D law-tables verification: absent belief_tables or law_valid=None ALWAYS fails!
    Verifies against independently recomputed arrays (not EDB.law_source_tables) and registered_sha if given."""
    got = c.belief_tables
    present_arrays = ([k for k in LAW_TABLE_ARRAYS if getattr(got, k, None) is not None]
                      if got is not None else [])
    shapes = ({k: list(np.asarray(getattr(got, k)).shape) for k in present_arrays}
              if got is not None else {})
    got_sha = _law_tables_digest(got)
    if c.law != REQUIRED_LAW:
        seal._fail('prior.d_tables', f'counted law {REQUIRED_LAW} required, got law={c.law!r}',
                   law=c.law, tables_present=False, sha256=got_sha, independent_sha256=None,
                   arrays_present=present_arrays, shapes=shapes)
    if got is None or len(present_arrays) != len(LAW_TABLE_ARRAYS):
        seal._fail('prior.d_tables',
                   f'D law tables absent or incomplete (present arrays: {present_arrays})',
                   law=c.law, tables_present=False, sha256=got_sha, independent_sha256=None,
                   arrays_present=present_arrays, shapes=shapes)
    try:
        indep = _independent_law_tables(c.source, c.compiled_source, prior)
        indep_sha = a2_digest.leaves_digest(indep)
    except Exception as error:
        seal._fail('prior.d_tables', f'independent law-table derivation failed: {type(error).__name__}: {error}',
                   law=c.law, tables_present=True, sha256=got_sha, independent_sha256=None,
                   arrays_present=present_arrays, shapes=shapes)
    arrays_equal = all(np.array_equal(np.asarray(getattr(got, k)), indep[k]) for k in LAW_TABLE_ARRAYS)
    reg_ok = (registered_sha is None or got_sha == registered_sha)
    seal._require('prior.d_tables', arrays_equal and got_sha == indep_sha and reg_ok,
                  f'D law tables {got_sha} differ from independent {indep_sha} / registered {registered_sha}',
                  law=c.law, tables_present=True, sha256=got_sha, independent_sha256=indep_sha,
                  arrays_present=present_arrays, shapes=shapes)
    seal.law_tables_sha256 = got_sha
    seal._seal('prior.d_tables', seal._slot_getter('belief_tables', lambda: c.belief_tables), _law_tables_digest)


def _check_declared_prior(seal, c):
    from gpu_engine import device_set_posterior as DSP, engine_device_belief as EDB
    from pokezero import recorded_encoder_runner as RER
    L = REGISTERED_LINEAGE
    if c.law != REQUIRED_LAW:
        if c.route == 'declared':
            seal._fail('prior.w_fold', f'counted declared route requires law {REQUIRED_LAW}, got {c.law!r}',
                       law=c.law, sha256=None)
        seal._fail('prior.d_tables', f'counted route requires law {REQUIRED_LAW}, got {c.law!r}',
                   law=c.law, tables_present=False, sha256=None, independent_sha256=None,
                   arrays_present=[], shapes={})
    try:
        prior = c.law_prior if c.law_prior is not None else RER._k1_prior(DSP.bound_source(L['source_hash']))
        digest = prior_sha256(prior)
    except Exception as error:
        if c.route == 'declared':
            seal._fail('prior.w_fold', f'W host fold cannot resolve K1 prior: {type(error).__name__}: {error}',
                       law=c.law, sha256=None)
        seal._fail('prior.d_tables', f'cannot resolve K1 prior: {type(error).__name__}: {error}',
                   law=c.law, tables_present=False, sha256=None, independent_sha256=None,
                   arrays_present=[], shapes={})
    if c.route == 'declared':
        seal._require('prior.w_fold', digest == L['k1_prior_sha256'],
                      f'W fold prior is {digest}, registered {L["k1_prior_sha256"]}',
                      law=c.law, sha256=digest)
        seal.copies['prior'] = {k: tuple(row) for k, row in prior.items()}
        key = (L['source_hash'], __import__('pokezero.set_posterior_tables', fromlist=['k1_prior']).k1_prior)
        seal._seal('prior.w_slot', lambda: RER._K1_PRIORS.get(key), prior_sha256)
    _check_d_law_tables(seal, c, prior, registered_sha=REGISTERED_K1_DEVICE_TABLES_SHA256)
    lit_reg = EDB._LAW_PRIORS.get(L['source_hash']) is not None
    seal._require('prior.registry', not lit_reg and c.law_prior is None,
                  'a literal law prior is registered or passed for the declared lineage source',
                  literal_registered=lit_reg, explicit_law_prior=None if c.law_prior is None else prior_sha256(c.law_prior))


def _check_literal_prior(seal, c):
    from gpu_engine import engine_device_belief as EDB
    L = REGISTERED_LINEAGE
    if c.law != REQUIRED_LAW:
        seal._fail('prior.witness', f'literal_L3 route requires law {REQUIRED_LAW}, got {c.law!r}',
                   law=c.law, sha256=None, expected_uniform_sha256=None, slot_same_object=False)
    expected_prior = _uniform_literal_prior(c.source)
    expected_sha = prior_sha256(expected_prior)
    got_sha = None if c.law_prior is None else prior_sha256(c.law_prior)
    slot = EDB._LAW_PRIORS.get(c.source.metadata.source_hash)
    slot_same = (c.law_prior is not None and slot is c.law_prior)
    seal._require('prior.witness',
                  got_sha == expected_sha and got_sha != L['k1_prior_sha256'] and slot_same,
                  f'literal_L3 prior {got_sha} != uniform {expected_sha} (slot_same={slot_same})',
                  law=c.law, sha256=got_sha, expected_uniform_sha256=expected_sha, slot_same_object=slot_same)
    seal._seal('prior.witness_slot', lambda: EDB._LAW_PRIORS.get(c.source.metadata.source_hash), prior_sha256)
    # Mandatory D law tables on literal_L3 — belief_tables=None ALWAYS FAILS!
    _check_d_law_tables(seal, c, expected_prior, registered_sha=None)


def _check_custom_p_prior(seal, c):
    """custom_P route: P is declared-source, incremental, reference-only under law 3; its consumed law prior
    MUST be NULL (not K1, not literal), checked honestly."""
    p_prior_sha = None if c.p_law_prior is None else prior_sha256(c.p_law_prior)
    if c.law_prior is not None and p_prior_sha is None:
        p_prior_sha = prior_sha256(c.law_prior)
    seal._require('prior.p_null', c.p_law_prior is None and c.law_prior is None,
                  f'custom_P consumed law prior must be NULL (honest null, not K1), got {p_prior_sha}',
                  law_prior_sha256=p_prior_sha)


def _declared_keys():
    from gpu_engine import device_set_posterior as DSP, engine_device_belief as EDB
    from pokezero import recorded_encoder_runner as RER
    h = REGISTERED_LINEAGE['source_hash']
    return (
        ('device_set_posterior._SOURCES', DSP._SOURCES, lambda k: k == h),
        ('engine_device_belief._LAW_PRIORS', EDB._LAW_PRIORS, lambda k: k == h),
        ('recorded_encoder_runner._K1_PRIORS', RER._K1_PRIORS, lambda k: isinstance(k, tuple) and k and k[0] == h),
    )


def _check_isolation(seal, c):
    found = [name for name, registry, names_it in _declared_keys() if any(names_it(k) for k in list(registry))]
    sh = c.source.metadata.source_hash
    regs = [n for n, _, _ in _declared_keys()]
    seal._require('process.isolation', not found and sh != REGISTERED_LINEAGE['source_hash'],
                  f'declared source is registered in literal_L3 process: {found}',
                  source_hash=sh, declared_entries_found=found, registries=regs)
    for name, registry, names_it in _declared_keys():
        seal._seal(f'process.{name}', lambda registry=registry: registry,
                   lambda r, names_it=names_it: _json_sha(sorted(repr(k) for k in list(r) if names_it(k))))


def _check_actor(seal, c, reg):
    v, k = c.vocabulary, c.contract
    rows = tokens_sha256(v.tokens)
    source_hash = c.source.metadata.source_hash
    is_declared = c.route in ('declared', 'guard_d_only', 'custom_P')
    contract_ok = (k.belief_set_source_hash == source_hash
                   and k.category_vocab_sha256 == rows and k.categorical_vocab_size == v.size
                   and k.set_posterior_law == c.law
                   and (not is_declared or (source_hash == REGISTERED_LINEAGE['source_hash']
                                            and rows == REGISTERED_LINEAGE['category_vocabulary_sha256'])))
    seal._require('actor.contract', contract_ok,
                  'actor contract does not bind consumed source / rows / size / law',
                  source_hash=k.belief_set_source_hash, category_vocab_sha256=k.category_vocab_sha256,
                  categorical_vocab_size=k.categorical_vocab_size, law=k.set_posterior_law)

    b = c.bindings
    pairing = reg.get('actor', {})
    binding = binding_sha256(v.tokens, v.oov_buckets, v.aliases)
    problems = []
    if tuple(b.actor_archives) != tuple(pairing.get('archives', ())):
        problems.append(f'archives {tuple(b.actor_archives)} are not the registered pairing')
    if tuple(b.learner_sides) != tuple(c.recipe_learner_sides):
        problems.append(f'learner seats {tuple(b.learner_sides)} are not the recipe\'s')
    cat_bind_ok = (b.category_sha256 == c.model_config.category_vocabulary_sha256 == binding)
    if not cat_bind_ok:
        problems.append('bindings / model category binding is not the consumed vocabulary\'s')
    label_same = (b.label_vocabulary is c.labels_vocabulary)
    if not label_same:
        problems.append('bindings hold another label vocabulary')
    if c.actor_params is None:
        if pairing.get('forced') is not True:
            problems.append('no loaded actor archive, and registration does not register the forced actor')
        actor = dict(forced=True)
    else:
        # Loaded actor path: require ALL expected heads and BOTH metadata keys (no absent-key bypass!)
        shapes = {name: tuple(np.shape(val)) for name, val in c.actor_params.items()}
        labels = c.labels_vocabulary
        wanted = {
            'category_embedding.weight': v.size,
            'opponent_semantic_head.weight': len(labels.opponent_classes),
            'hidden_species_head.weight': len(labels.species),
            'hidden_variant_head.weight': 64,
        }
        for name, expected_rows in wanted.items():
            if name not in shapes:
                problems.append(f'archive missing required tensor {name}')
            elif shapes[name][0] != expected_rows:
                problems.append(f'{name} has {shapes[name][0]} rows, expected {expected_rows}')
        meta = c.actor_metadata if isinstance(c.actor_metadata, dict) else {}
        for key, expected_val in (('category_vocabulary_sha256', binding), ('label_vocabulary_sha256', labels.sha256)):
            if key not in meta:
                problems.append(f'archive metadata missing {key}')
            elif meta[key] != expected_val:
                problems.append(f'archive metadata {key} differs from consumed value')
        actor = dict(forced=False, category_rows=shapes.get('category_embedding.weight', (None,))[0])
    seal._require('actor.pairing', not problems, '; '.join(problems),
                  archives=list(b.actor_archives), learner_sides=list(b.learner_sides),
                  category_binding_sha256=b.category_sha256 if cat_bind_ok else None,
                  label_vocab_same=label_same, problems=problems, **actor)

    counts = [n for _, n in c.labels_vocabulary.species_variants]
    min_v = min(counts) if counts else 0
    max_v = max(counts) if counts else 0
    empty_row = v.encode('')
    oov_off = getattr(v, '_oov_offset', None)
    pad_ok = (empty_row == 0 and oov_off == 1 + len(v.tokens)
              and c.model_config.category_vocab_size == v.size == 1 + len(v.tokens) + v.oov_buckets
              and (not is_declared or v.size == REGISTERED_LINEAGE['category_vocab_size'])
              and len(counts) > 0
              and all(type(n) is int and 1 <= n <= 64 for n in counts))
    seal._require('actor.padding', pad_ok,
                  f'category size {c.model_config.category_vocab_size} / {v.size}, species {len(counts)}',
                  empty_row=empty_row, oov_offset=oov_off,
                  model_vocab_size=c.model_config.category_vocab_size, vocab_size=v.size,
                  label_species=len(counts), min_variants=min_v, max_variants=max_v)


# ------------------------------------------------------------------------------------------- offline evaluator verifier

def _unit_id(u):
    return u['unit'] if isinstance(u, dict) else str(u)


def _check_seal_binding(run_dir, sealed_files, findings):
    seal_path = run_dir / 'seal.json'
    files = sealed_files
    if files is None and seal_path.is_file():
        try:
            seals = S.read(seal_path.read_text(encoding='utf-8').splitlines(), 'seal')
            if len(seals) == 1:
                files = seals[0]['files']
            else:
                findings.fail('CONSUMED_SEAL_UNBOUND', 'seal.json', f'{len(seals)} seal records')
                return
        except (OSError, S.SchemaError, ValueError) as error:
            findings.fail('CONSUMED_SEAL_UNBOUND', 'seal.json', error)
            return
    if files is None:
        return
    for name in ('consumed.json', 'consumed.jsonl'):
        entry = files.get(name)
        path = run_dir / name
        if entry is None:
            findings.fail('CONSUMED_SEAL_UNBOUND', name, 'absent from seal.json')
            continue
        if not path.is_file():
            findings.fail('CONSUMED_SEAL_UNBOUND', name, 'file absent on disk')
            continue
        blob = path.read_bytes()
        sha = hashlib.sha256(blob).hexdigest()
        if sha != entry['sha256'] or len(blob) != entry['bytes']:
            findings.fail('CONSUMED_SEAL_UNBOUND', name, 'content differs from sealed digest/bytes')
        if name.endswith('.jsonl'):
            n_rec = sum(1 for ln in blob.splitlines() if ln.strip())
            if entry.get('records') is not None and entry['records'] != n_rec:
                findings.fail('CONSUMED_SEAL_UNBOUND', name, f'record count {n_rec} != sealed {entry["records"]}')


def _verify_child_record(child, owner_proc, reg, cluster, findings, where):
    if not _chain_owned_by(child, owner_proc):
        findings.fail('CONSUMED_PROCESS_MISMATCH', where,
                      f'child {child["pid"]} ancestor chain does not trace to producing process {owner_proc["pid"]}')
    reg_node = reg['node']['paths'].get(cluster)
    if reg_node is None or child['exe'] != reg_node:
        findings.fail('CONSUMED_PROCESS_MISMATCH', where,
                      f'child {child["pid"]} exe {child["exe"]} != registered {reg_node}')
    valid_shas = {v.get('sha256') for v in (reg['node'].get('arch') or {}).values()}
    if child['sha256'] not in valid_shas:
        findings.fail('CONSUMED_PROCESS_MISMATCH', where,
                      f'child {child["pid"]} sha256 {child["sha256"]} not in registered arch set')
    reg_root = reg['dex']['roots'].get(cluster)
    present_roots = {var: str(Path(val).resolve()) for var, val in (child.get('roots') or {}).items()
                     if val is not None}
    if not present_roots or reg_root is None:
        findings.fail('CONSUMED_PROCESS_MISMATCH', where,
                      f'child {child["pid"]} has no root variable in env (registered {reg_root})')
    for var, resolved in present_roots.items():
        if resolved != reg_root:
            findings.fail('CONSUMED_PROCESS_MISMATCH', where,
                          f'child {child["pid"]} env {var}={resolved!r} != registered {reg_root}')
    cmd = child.get('cmdline') or []
    for idx, arg in enumerate(cmd):
        if arg == '--showdown-root' and idx + 1 < len(cmd):
            if reg_root is None or str(Path(cmd[idx + 1]).resolve()) != reg_root:
                findings.fail('CONSUMED_PROCESS_MISMATCH', where,
                              f'child {child["pid"]} --showdown-root {cmd[idx + 1]!r} != registered {reg_root}')


def _verify_items_against_registration(run_rec, route, reg, reg_sha, findings, *, expected_literal_source_sha256=None):
    """Independently verify EVERY required item's recorded evidence against REGISTERED_LINEAGE and ``reg``.
    Never checks an 'ok' boolean (there is none!)."""
    L = REGISTERED_LINEAGE
    items = run_rec['items']
    expected = list(EXPECTED_ITEMS[route])
    if not items or not run_rec['expected_items']:
        findings.fail('CONSUMED_ZERO_ITEMS', 'consumed.json',
                      f'vacuous receipt: items={len(items)}, expected_items={len(run_rec["expected_items"])}')
        return None, None, None
    if run_rec['expected_items'] != expected:
        findings.fail('CONSUMED_MISSING_ITEM', 'consumed.json.expected_items',
                      f'recorded expected_items differs from route {route} required list')
    for name in expected:
        if name not in items:
            code = 'CONSUMED_MISSING_LAW_TABLES' if name == 'prior.d_tables' else (
                'CONSUMED_WIRE_CATALOG_SUBSTITUTED' if name in ('catalog.w_factory', 'catalog.w_adapter')
                else 'CONSUMED_MISSING_ITEM')
            findings.fail(code, f'consumed.json.items.{name}', 'required item missing')
    for name in sorted(set(items) - set(expected)):
        findings.fail('CONSUMED_EXTRA_ITEM', f'consumed.json.items.{name}', 'unexpected item for route')

    def ev(name):
        entry = items.get(name)
        return entry['evidence'] if isinstance(entry, dict) and isinstance(entry.get('evidence'), dict) else {}

    def req(name, cond, detail, *, code='CONSUMED_ITEM_EVIDENCE'):
        if name in items and not cond:
            findings.fail(code, f'consumed.json.items.{name}', detail)

    # registration / lineage
    e = ev('registration.bound')
    req('registration.bound',
        e.get('sha256') == reg_sha and e.get('lineage') == L['lineage']
        and (REGISTERED_REGISTRATION_SHA256 is None or e.get('sha256') == REGISTERED_REGISTRATION_SHA256),
        f'sha256={e.get("sha256")} lineage={e.get("lineage")}')
    if REGISTERED_REGISTRATION_SHA256 is None:
        findings.fail('CONSUMED_ITEM_EVIDENCE', 'consumed.json.items.registration.bound',
                      'REGISTERED_REGISTRATION_SHA256 is None (unregistered)')

    e = ev('lineage.record')
    want_lin = dict(L)
    got_lin = {k: e.get(k) for k in want_lin}
    req('lineage.record', got_lin == want_lin and e.get('sha256') == _json_sha(want_lin),
        'lineage record evidence differs from REGISTERED_LINEAGE')

    # vocabulary binding
    e = ev('binding.class')
    req('binding.class',
        e.get('class_name') == 'CategoryVocabulary' and e.get('extension') == []
        and e.get('tokens_type') == 'tuple' and e.get('oov_buckets_type') == 'int',
        f'bad vocabulary class evidence {e}')
    e = ev('binding.rows')
    rows_n = e.get('rows')
    req('binding.rows',
        e.get('sha256') == L['category_vocabulary_sha256'] and e.get('oov_buckets') == OOV_BUCKETS
        and e.get('size') == L['category_vocab_size']
        and isinstance(rows_n, int) and not isinstance(rows_n, bool)
        and 1 + rows_n + OOV_BUCKETS == L['category_vocab_size'],
        f'bad vocabulary rows evidence {e}')
    e = ev('binding.aliases')
    req('binding.aliases',
        e.get('binding_sha256') == L['category_vocabulary_binding']
        and isinstance(e.get('aliases'), int) and e.get('aliases', 0) > 0,
        f'bad vocabulary aliases evidence {e}')
    e = ev('binding.index')
    idx_entries = e.get('entries')
    req('binding.index',
        e.get('wrong_count') == 0 and isinstance(idx_entries, int) and idx_entries > 0
        and isinstance(rows_n, int) and e.get('oov_offset') == 1 + rows_n
        and e.get('observed_oov') == [],
        f'bad vocabulary index evidence {e}')
    e = ev('binding.encode')
    req('binding.encode',
        e.get('bad_count') == 0 and e.get('strings') == idx_entries
        and e.get('empty_row') == 0 and e.get('observed_oov') == [],
        f'bad vocabulary encode evidence {e}')
    e = ev('binding.shared')
    req('binding.shared', e.get('mismatched') == [] and bool(e.get('readers')),
        f'bad vocabulary shared evidence {e}')

    # dex
    e = ev('dex.root')
    cluster = e.get('cluster')
    reg_root = reg['dex']['roots'].get(cluster) if isinstance(cluster, str) else None
    env_roots = e.get('env_roots') if isinstance(e.get('env_roots'), dict) else {}
    req('dex.root',
        reg_root is not None and e.get('root') == reg_root
        and all(env_roots.get(v) == reg_root for v in ROOT_VARIABLES),
        f'bad dex.root evidence {e}')
    e = ev('dex.head')
    req('dex.head', e.get('head') == reg['dex']['head'], f'dex head {e.get("head")} != {reg["dex"]["head"]}')
    e = ev('dex.compiled_tree')
    req('dex.compiled_tree', e.get('sha256') == reg['dex']['compiled_tree_sha256'],
        f'compiled tree {e.get("sha256")} != {reg["dex"]["compiled_tree_sha256"]}')
    e = ev('dex.object')
    req('dex.object',
        e.get('cache_present') is True and e.get('cache_content_sha256') == reg['dex']['content_sha256']
        and (e.get('same_object') is True or e.get('frozen_copy') is True),
        f'bad dex.object evidence {e}')
    e = ev('dex.content')
    req('dex.content',
        e.get('sha256') == reg['dex']['content_sha256'] and e.get('fresh_sha256') == reg['dex']['content_sha256'],
        f'dex content {e}')

    # node
    e = ev('node.path')
    reg_node = reg['node']['paths'].get(cluster) if isinstance(cluster, str) else None
    paths = e.get('paths') if isinstance(e.get('paths'), dict) else {}
    req('node.path',
        reg_node is not None and e.get('expected_path') == reg_node
        and bool(paths) and set(paths.values()) == {reg_node},
        f'bad node.path evidence {e}')
    e = ev('node.sha256')
    arch = e.get('arch')
    per_arch = reg['node']['arch'].get(arch) if isinstance(arch, str) else None
    req('node.sha256', per_arch is not None and e.get('sha256') == per_arch.get('sha256'),
        f'bad node.sha256 evidence {e}')
    e = ev('node.version')
    req('node.version', e.get('version') == NODE_VERSION == reg['node']['version'],
        f'bad node.version evidence {e}')
    e = ev('node.build')
    req('node.build', per_arch is not None and e.get('sha256') == per_arch.get('build_sha256'),
        f'bad node.build evidence {e}')
    e = ev('node.process')
    req('node.process',
        isinstance(e.get('verified_count'), int) and e.get('verified_count', 0) >= 1
        and bool(e.get('child_pids')),
        f'bad node.process evidence {e}')

    # source & pin
    expected_source_hash = L['source_hash']
    if route in ('declared', 'guard_d_only', 'custom_P'):
        req('binding.coverage', ev('binding.coverage').get('problems_count') == 0, 'variant coverage problems')
        e = ev('source.hash')
        req('source.hash',
            e.get('source_hash') == L['source_hash']
            and (route == 'custom_P' or e.get('compiled_source_hash') == L['source_hash']),
            f'bad source.hash {e}')
        req('source.payload', ev('source.payload').get('sha256') == L['source_payload_sha256'],
            f'bad source.payload {ev("source.payload")}')
        e = ev('source.census')
        req('source.census',
            e.get('source_rows_sha256') == L['source_rows_sha256']
            and isinstance(e.get('species'), int) and e.get('species', 0) > 0
            and e.get('species_over_capacity') == [],
            f'bad source.census {e}')
        if route != 'custom_P':
            e = ev('source.registry')
            req('source.registry', e.get('source_hash') == L['source_hash'] and e.get('same_object') is True,
                f'bad source.registry {e}')
        e = ev('source.labels')
        req('source.labels',
            e.get('sha256') == L['label_vocabulary_sha256']
            and e.get('source_binding_sha256') == L['source_rows_sha256'],
            f'bad source.labels {e}')
        e = ev('pin.record')
        req('pin.record',
            e.get('sha256') == L['pin_sha256'] and e.get('attr_sha256') == L['pin_sha256']
            and e.get('source_hash') == L['source_hash'] and e.get('k1_prior_sha256') == L['k1_prior_sha256'],
            f'bad pin.record {e}')
    else:
        e = ev('source.witness_literal')
        expected_source_hash = e.get('source_hash')
        lit_ok = (isinstance(expected_source_hash, str) and bool(expected_source_hash)
                  and expected_source_hash != L['source_hash']
                  and e.get('compiled_source_hash') == expected_source_hash
                  and e.get('registry_same_object') is True
                  and isinstance(e.get('payload_sha256'), str) and bool(S.SHA256.match(e['payload_sha256']))
                  and isinstance(e.get('compiled_content_sha256'), str)
                  and bool(S.SHA256.match(e['compiled_content_sha256']))
                  and (expected_literal_source_sha256 is None
                       or e.get('payload_sha256') == expected_literal_source_sha256))
        req('source.witness_literal', lit_ok, f'bad source.witness_literal {e}')

    # compiled catalog & wire catalog
    catalog_sha = None
    if route in ('declared', 'literal_L3', 'guard_d_only'):
        e = ev('catalog.compiled')
        catalog_sha = e.get('catalog_sha256')
        cat_ok = (isinstance(catalog_sha, str) and bool(S.SHA256.match(catalog_sha))
                  and isinstance(e.get('compiled_source_sha256'), str)
                  and bool(S.SHA256.match(e['compiled_source_sha256']))
                  and e.get('source_hash') == expected_source_hash
                  and e.get('vocab_sha256') == L['category_vocabulary_sha256']
                  and e.get('dex_content_sha256') == reg['dex']['content_sha256']
                  and e.get('law') == REQUIRED_LAW)
        req('catalog.compiled', cat_ok, f'bad catalog.compiled {e}')

    if ROUTE_W_REQUIRED[route]:
        e = ev('catalog.w_factory')
        req('catalog.w_factory',
            catalog_sha is not None and e.get('catalog_sha256') == catalog_sha
            and e.get('same_object') is True and e.get('functions_same_object') is True
            and e.get('adapter_same_object') is True,
            f'W factory catalog mismatch: {e} vs {catalog_sha}',
            code='CONSUMED_WIRE_CATALOG_SUBSTITUTED')
        e = ev('catalog.w_adapter')
        req('catalog.w_adapter',
            catalog_sha is not None and e.get('catalog_sha256') == catalog_sha
            and e.get('same_object') is True,
            f'W adapter catalog mismatch: {e} vs {catalog_sha}',
            code='CONSUMED_WIRE_CATALOG_SUBSTITUTED')

    # prior, law tables & isolation
    law_tables_sha = None
    if route in ('declared', 'guard_d_only'):
        if route == 'declared':
            e = ev('prior.w_fold')
            req('prior.w_fold', e.get('law') == REQUIRED_LAW and e.get('sha256') == L['k1_prior_sha256'],
                f'bad prior.w_fold {e}')
        e = ev('prior.d_tables')
        law_tables_sha = e.get('sha256')
        req('prior.d_tables',
            e.get('law') == REQUIRED_LAW and e.get('tables_present') is True
            and e.get('arrays_present') == list(LAW_TABLE_ARRAYS)
            and law_tables_sha == REGISTERED_K1_DEVICE_TABLES_SHA256
            and e.get('independent_sha256') == REGISTERED_K1_DEVICE_TABLES_SHA256,
            f'missing or mismatched K1 law tables: {e}',
            code='CONSUMED_MISSING_LAW_TABLES')
        e = ev('prior.registry')
        req('prior.registry', e.get('literal_registered') is False and e.get('explicit_law_prior') is None,
            f'bad prior.registry {e}')
    elif route == 'literal_L3':
        e = ev('prior.witness')
        req('prior.witness',
            e.get('law') == REQUIRED_LAW
            and isinstance(e.get('sha256'), str) and bool(S.SHA256.match(e['sha256']))
            and e.get('sha256') == e.get('expected_uniform_sha256')
            and e.get('sha256') != L['k1_prior_sha256']
            and e.get('slot_same_object') is True,
            f'bad prior.witness {e}')
        e = ev('prior.d_tables')
        law_tables_sha = e.get('sha256')
        req('prior.d_tables',
            e.get('law') == REQUIRED_LAW and e.get('tables_present') is True
            and e.get('arrays_present') == list(LAW_TABLE_ARRAYS)
            and isinstance(law_tables_sha, str) and bool(S.SHA256.match(law_tables_sha))
            and law_tables_sha == e.get('independent_sha256'),
            f'missing or mismatched literal_L3 law tables: {e}',
            code='CONSUMED_MISSING_LAW_TABLES')
        e = ev('process.isolation')
        req('process.isolation',
            e.get('source_hash') == expected_source_hash and e.get('source_hash') != L['source_hash']
            and e.get('declared_entries_found') == [] and len(e.get('registries') or ()) == 3,
            f'bad process.isolation {e}')
    elif route == 'custom_P':
        e = ev('prior.p_null')
        req('prior.p_null', 'law_prior_sha256' in e and e.get('law_prior_sha256') is None,
            f'custom_P law prior must be NULL, got {e.get("law_prior_sha256")!r}',
            code='CONSUMED_P_LAW_PRIOR_NONNULL')

    # actor
    e = ev('actor.contract')
    req('actor.contract',
        e.get('source_hash') == expected_source_hash
        and e.get('category_vocab_sha256') == L['category_vocabulary_sha256']
        and e.get('categorical_vocab_size') == L['category_vocab_size']
        and e.get('law') == REQUIRED_LAW,
        f'bad actor.contract {e}')
    e = ev('actor.pairing')
    req('actor.pairing',
        e.get('archives') == list(reg['actor']['archives'])
        and e.get('forced') == reg['actor']['forced']
        and e.get('category_binding_sha256') == L['category_vocabulary_binding']
        and e.get('label_vocab_same') is True and e.get('problems') == [],
        f'bad actor.pairing {e}')
    e = ev('actor.padding')
    req('actor.padding',
        e.get('empty_row') == 0 and isinstance(rows_n, int) and e.get('oov_offset') == 1 + rows_n
        and e.get('model_vocab_size') == e.get('vocab_size') == L['category_vocab_size']
        and isinstance(e.get('label_species'), int) and e.get('label_species', 0) > 0
        and isinstance(e.get('min_variants'), int) and e.get('min_variants', 0) >= 1
        and isinstance(e.get('max_variants'), int) and e.get('max_variants', 999) <= 64,
        f'bad actor.padding {e}')

    return cluster, catalog_sha, law_tables_sha


def verify_consumed(run_dir, *, units, route, registration, findings,
                    expected_exec_id=None, expected_literal_source_sha256=None, sealed_files=None):
    """Independent offline verifier called by the evaluator on a sealed run directory.

    Reads ``consumed.json`` and ``consumed.jsonl`` strictly, verifies seal binding (if ``seal.json`` or
    ``sealed_files`` is present), derives required items, owners, use events, rechecks, and child-process
    launch ownership from ``(route, units, registration)``, and reports every failure to ``findings.fail(...)``.
    """
    run_dir = Path(run_dir)
    if route not in ROUTES:
        findings.fail('CONSUMED_ROUTE_MISMATCH', 'consumed', f'unknown route {route!r}')
        return {}
    if isinstance(registration, (str, Path)):
        try:
            registration = load_registration(registration)
        except (OSError, ConsumedRefusal, ValueError) as error:
            findings.fail('CONSUMED_UNREADABLE', 'registration', error)
            return {}
    if type(registration) is not Registration:
        findings.fail('CONSUMED_UNREADABLE', 'registration', 'Registration object or path required')
        return {}
    reg, reg_sha = registration.document, registration.sha256
    L = REGISTERED_LINEAGE
    expected_units = [_unit_id(u) for u in units]

    _check_seal_binding(run_dir, sealed_files, findings)

    # Strict load of consumed.json and consumed.jsonl
    try:
        raw_run = S.loads((run_dir / 'consumed.json').read_text(encoding='utf-8'))
        run_rec = S.check(CONSUMED_RUN_SPEC, raw_run, 'consumed.json')
    except (OSError, S.SchemaError, ValueError) as error:
        findings.fail('CONSUMED_UNREADABLE', 'consumed.json', error)
        return {}

    unit_recs = []
    try:
        for idx, line in enumerate((run_dir / 'consumed.jsonl').read_text(encoding='utf-8').splitlines()):
            if not line.strip():
                continue
            unit_recs.append(S.check(CONSUMED_UNIT_SPEC, S.loads(line), f'consumed.jsonl[{idx}]'))
    except (OSError, S.SchemaError, ValueError) as error:
        findings.fail('CONSUMED_UNREADABLE', 'consumed.jsonl', error)
        return {}

    # Top-level route, exec_id, named limits, runner refusal, lineage & registration binding
    if run_rec['route'] != route:
        findings.fail('CONSUMED_ROUTE_MISMATCH', 'consumed.json',
                      f'record route {run_rec["route"]!r} != expected {route!r}')
    exec_id = expected_exec_id if expected_exec_id is not None else run_rec['exec_id']
    if run_rec['exec_id'] != exec_id or run_rec['process']['exec_id'] != exec_id:
        findings.fail('CONSUMED_ROUTE_MISMATCH', 'consumed.json',
                      f'exec_id mismatch: {run_rec["exec_id"]!r} / {run_rec["process"]["exec_id"]!r} vs {exec_id!r}')
    if run_rec['named_limits'] != list(NAMED_LIMITS):
        findings.fail('CONSUMED_NAMED_LIMITS', 'consumed.json',
                      f'named_limits {run_rec["named_limits"]} != {list(NAMED_LIMITS)}')
    if run_rec['refusal'] is not None or run_rec['reasons']:
        findings.fail('CONSUMED_RUNNER_REFUSAL', 'consumed.json',
                      f'refusal={run_rec["refusal"]} reasons={run_rec["reasons"]}')
    if run_rec['registration_sha256'] != reg_sha:
        findings.fail('CONSUMED_ITEM_EVIDENCE', 'consumed.json.registration_sha256',
                      f'{run_rec["registration_sha256"]} != {reg_sha}')
    if run_rec['lineage'] != L['lineage'] or run_rec['lineage_sha256'] != _json_sha(dict(L)):
        findings.fail('CONSUMED_ITEM_EVIDENCE', 'consumed.json.lineage', 'lineage digest mismatch')

    # Verify every required item's evidence against registered expected values
    cluster, catalog_sha, law_tables_sha = _verify_items_against_registration(
        run_rec, route, reg, reg_sha, findings,
        expected_literal_source_sha256=expected_literal_source_sha256)

    # Rechecks: startup and final must exist and global slot digests must not drift!
    rechecks = run_rec['rechecks']
    startup = rechecks.get('startup')
    final_rc = rechecks.get('final')
    if startup is None or startup.get('phase') != 'startup' or not startup.get('slots_checked'):
        findings.fail('CONSUMED_RECHECK_MISSING', 'consumed.json.rechecks.startup', 'startup recheck missing')
    if final_rc is None or final_rc.get('phase') != 'final' or not final_rc.get('slots_checked'):
        findings.fail('CONSUMED_RECHECK_MISSING', 'consumed.json.rechecks.final', 'final recheck missing')
    startup_digests = (startup or {}).get('slot_digests') or {}
    final_digests = (final_rc or {}).get('slot_digests') or {}
    if startup and final_rc:
        for slot, val in startup_digests.items():
            if final_digests.get(slot) != val:
                findings.fail('CONSUMED_RECHECK_MISSING', f'consumed.json.rechecks.final.{slot}',
                              f'slot digest drifted between startup and final')

    # Run-level child process ownership
    run_proc = run_rec['process']
    if not run_rec['simulator_children']:
        findings.fail('CONSUMED_PROCESS_MISMATCH', 'consumed.json.simulator_children',
                      'no observed simulator/node child process')
    for ch in run_rec['simulator_children']:
        _verify_child_record(ch, run_proc, reg, cluster, findings, f'consumed.json.child[{ch["pid"]}]')
    if run_rec['node_agreement'] is not None and run_rec['node_agreement']['unmatched']:
        findings.fail('CONSUMED_PROCESS_MISMATCH', 'consumed.json.node_agreement',
                      f'unmatched runner node children: {run_rec["node_agreement"]["unmatched"]}')

    # Per-unit records: exact unit roster, no duplicates, digest bound, owners unique, use events from consumer only
    by_unit = {}
    for rec in unit_recs:
        u = rec['unit']
        if u in by_unit:
            findings.fail('CONSUMED_UNIT_EXTRA', f'consumed.jsonl:{u}', 'duplicate unit record')
            continue
        by_unit[u] = rec

    exp_set, got_set = set(expected_units), set(by_unit)
    for missing_u in sorted(exp_set - got_set):
        findings.fail('CONSUMED_UNIT_MISSING', f'consumed.jsonl:{missing_u}', 'unit missing from consumed.jsonl')
    for extra_u in sorted(got_set - exp_set):
        findings.fail('CONSUMED_UNIT_EXTRA', f'consumed.jsonl:{extra_u}', 'unexpected unit in consumed.jsonl')
    if set(run_rec['unit_digests']) != exp_set:
        for m in sorted(exp_set - set(run_rec['unit_digests'])):
            findings.fail('CONSUMED_UNIT_MISSING', f'consumed.json.unit_digests.{m}', 'unit missing from unit_digests')
        for x in sorted(set(run_rec['unit_digests']) - exp_set):
            findings.fail('CONSUMED_UNIT_EXTRA', f'consumed.json.unit_digests.{x}', 'unexpected unit in unit_digests')
    if set(rechecks['units']) != exp_set or rechecks['count'] < len(exp_set) + 2:
        findings.fail('CONSUMED_RECHECK_MISSING', 'consumed.json.rechecks.units',
                      f'rechecked units {rechecks["units"]} / count {rechecks["count"]} for {len(exp_set)} unit(s)')

    w_total = p_total = use_total = 0
    reg_root = reg['dex']['roots'].get(cluster) if isinstance(cluster, str) else None
    reg_node = reg['node']['paths'].get(cluster) if isinstance(cluster, str) else None
    reg_dex_sha = reg['dex']['content_sha256']
    literal_prior_sha = ((run_rec['items'].get('prior.witness') or {}).get('evidence') or {}).get('sha256')
    lit_source_hash = ((run_rec['items'].get('source.witness_literal') or {}).get('evidence') or {}).get('source_hash')
    expected_sh = L['source_hash'] if route in ('declared', 'guard_d_only', 'custom_P') else lit_source_hash

    for u in sorted(exp_set & got_set):
        rec = by_unit[u]
        where_u = f'consumed.jsonl:{u}'
        recomputed_digest = unit_record_digest(rec)
        if rec['unit_digest'] != recomputed_digest or run_rec['unit_digests'].get(u) != recomputed_digest:
            findings.fail('CONSUMED_UNIT_DIGEST', where_u,
                          f'digest {rec["unit_digest"]} != recomputed {recomputed_digest} / run {run_rec["unit_digests"].get(u)}')
        if rec['route'] != route or rec['exec_id'] != exec_id:
            findings.fail('CONSUMED_ROUTE_MISMATCH', where_u,
                          f'route={rec["route"]!r} exec_id={rec["exec_id"]!r}')
        if rec['registration_sha256'] != reg_sha or rec['lineage_sha256'] != _json_sha(dict(L)):
            findings.fail('CONSUMED_ITEM_EVIDENCE', where_u, 'unit registration/lineage digest mismatch')
        if rec['named_limits'] != list(NAMED_LIMITS):
            findings.fail('CONSUMED_NAMED_LIMITS', where_u, f'named_limits {rec["named_limits"]}')
        if rec['refusal'] is not None:
            findings.fail('CONSUMED_RUNNER_REFUSAL', where_u, f'unit refusal {rec["refusal"]}')
        if rec['process'] != run_proc:
            findings.fail('CONSUMED_PROCESS_MISMATCH', where_u,
                          f'unit process {rec["process"]} != run process {run_proc}')
        if not rec['simulator_children']:
            findings.fail('CONSUMED_PROCESS_MISMATCH', where_u, 'unit has no observed simulator/node child')
        for ch in rec['simulator_children']:
            _verify_child_record(ch, run_proc, reg, cluster, findings, f'{where_u}.child[{ch["pid"]}]')

        # Unit recheck & no drift from startup
        urc = rec['recheck']
        if urc['phase'] != 'unit' or urc['unit'] != u or not urc['slots_checked']:
            findings.fail('CONSUMED_RECHECK_MISSING', f'{where_u}.recheck', 'invalid unit recheck')
        for slot, val in startup_digests.items():
            if urc['slot_digests'].get(slot) != val:
                findings.fail('CONSUMED_RECHECK_MISSING', f'{where_u}.recheck.{slot}',
                              'global slot digest drifted at unit recheck')

        # W owners (unique (unit, owner) derived from route)
        seen_w = set()
        for wo in rec['w_owners']:
            key = (wo['unit'], wo['owner'])
            w_where = f'{where_u}.w[{wo["owner"]}]'
            if wo['unit'] != u:
                findings.fail('CONSUMED_EXTRA_OWNER', w_where, f'W owner unit {wo["unit"]!r} != {u!r}')
            if key in seen_w:
                findings.fail('CONSUMED_DUPLICATE_OWNER', w_where, f'duplicate W owner {key}')
                continue
            seen_w.add(key)
            if not ROUTE_W_REQUIRED[route]:
                findings.fail('CONSUMED_EXTRA_OWNER', w_where, f'unexpected W owner on route {route}')
                continue
            if wo.get('not_built') is not None:
                findings.fail('CONSUMED_OWNER_EVIDENCE', w_where, f'W owner not built: {wo["not_built"]}')
                continue
            if set(wo['items']) != set(W_ITEMS):
                findings.fail('CONSUMED_OWNER_EVIDENCE', w_where, f'W items {sorted(wo["items"])} != {list(W_ITEMS)}')
            if catalog_sha is None or wo['catalog_sha256'] != catalog_sha:
                findings.fail('CONSUMED_WIRE_CATALOG_SUBSTITUTED', w_where,
                              f'W owner catalog {wo["catalog_sha256"]} != checked {catalog_sha}')
            if wo['vocabulary_sha256'] != L['category_vocabulary_sha256']:
                findings.fail('CONSUMED_OWNER_EVIDENCE', w_where, 'W owner vocabulary mismatch')
            if wo['source_hash'] != expected_sh or wo['contract_source_hash'] != expected_sh:
                findings.fail('CONSUMED_OWNER_EVIDENCE', w_where, 'W owner source/contract hash mismatch')
            if wo['law'] != REQUIRED_LAW:
                findings.fail('CONSUMED_OWNER_EVIDENCE', w_where, f'W owner law {wo["law"]!r} != {REQUIRED_LAW}')
            if route == 'declared' and wo['law_prior_sha256'] is not None:
                findings.fail('CONSUMED_OWNER_EVIDENCE', w_where,
                              f'declared W owner had explicit law_prior {wo["law_prior_sha256"]}')
            if route == 'literal_L3' and (not literal_prior_sha or wo['law_prior_sha256'] != literal_prior_sha):
                findings.fail('CONSUMED_OWNER_EVIDENCE', w_where,
                              f'literal_L3 W owner law_prior {wo["law_prior_sha256"]} != {literal_prior_sha}')
            if wo['sealed_rechecked'] < 2:
                findings.fail('CONSUMED_RECHECK_MISSING', w_where,
                              f'W owner live slots rechecked {wo["sealed_rechecked"]} < 2')
            w_total += 1
        if ROUTE_W_REQUIRED[route]:
            for want_o in OWNERS:
                if (u, want_o) not in seen_w:
                    findings.fail('CONSUMED_MISSING_OWNER', f'{where_u}.w[{want_o}]',
                                  f'missing required W owner ({u}, {want_o})')

        # P owners (unique (unit, owner) derived from route; DeclaredSourceConfig & NULL law prior!)
        seen_p = set()
        for po in rec['p_owners']:
            key = (po['unit'], po['owner'])
            p_where = f'{where_u}.p[{po["owner"]}]'
            if po['unit'] != u:
                findings.fail('CONSUMED_EXTRA_OWNER', p_where, f'P owner unit {po["unit"]!r} != {u!r}')
            if key in seen_p:
                findings.fail('CONSUMED_DUPLICATE_OWNER', p_where, f'duplicate P owner {key}')
                continue
            seen_p.add(key)
            if not ROUTE_P_REQUIRED[route]:
                findings.fail('CONSUMED_EXTRA_OWNER', p_where, f'unexpected P owner on route {route}')
                continue
            if po.get('not_built') is not None:
                findings.fail('CONSUMED_OWNER_EVIDENCE', p_where, f'P owner not built: {po["not_built"]}')
                continue
            if set(po['items']) != set(P_ITEMS):
                findings.fail('CONSUMED_OWNER_EVIDENCE', p_where, f'P items {sorted(po["items"])} != {list(P_ITEMS)}')
            if po['config_type'] != 'DeclaredSourceConfig':
                findings.fail('CONSUMED_P_CONFIG_UNDECLARED', p_where,
                              f'P config_type {po["config_type"]!r} != DeclaredSourceConfig')
            if po['source_hash'] != L['source_hash'] or po['source_payload_sha256'] != L['source_payload_sha256']:
                findings.fail('CONSUMED_P_CONFIG_UNDECLARED', p_where,
                              f'P declared source mismatch: {po["source_hash"]} / {po["source_payload_sha256"]}')
            if po['vocabulary_sha256'] != L['category_vocabulary_sha256']:
                findings.fail('CONSUMED_OWNER_EVIDENCE', p_where, 'P vocabulary mismatch')
            if po['dex_root'] != reg_root or po['dex_content_sha256'] != reg_dex_sha:
                findings.fail('CONSUMED_OWNER_EVIDENCE', p_where,
                              f'P dex mismatch: {po["dex_root"]} / {po["dex_content_sha256"]}')
            if po['node_path'] != reg_node:
                findings.fail('CONSUMED_OWNER_EVIDENCE', p_where, f'P node {po["node_path"]} != {reg_node}')
            # Honest NULL law prior on P (both declared and custom_P!)
            p_lp_item = (po['items'].get('p.law_prior') or {}).get('evidence') or {}
            if po['law_prior_sha256'] is not None or p_lp_item.get('law_prior_sha256') is not None:
                findings.fail('CONSUMED_P_LAW_PRIOR_NONNULL', p_where,
                              f'P consumed law prior must be NULL, got {po["law_prior_sha256"]!r}')
            if po['sealed_rechecked'] < 4:
                findings.fail('CONSUMED_RECHECK_MISSING', p_where,
                              f'P owner live slots rechecked {po["sealed_rechecked"]} < 4')
            p_total += 1
        if ROUTE_P_REQUIRED[route]:
            for want_o in OWNERS:
                if (u, want_o) not in seen_p:
                    findings.fail('CONSUMED_MISSING_OWNER', f'{where_u}.p[{want_o}]',
                                  f'missing required P owner ({u}, {want_o})')

        # Consumer use events: ZERO verifier-origin events, positive consumer events for every required reader/owner!
        valid_events = []
        for idx, ev in enumerate(rec['use_events']):
            e_where = f'{where_u}.use_events[{idx}]'
            if ev['origin'] != 'consumer' or _is_verifier_site(ev['site']):
                findings.fail('CONSUMED_VERIFIER_USE_EVENT', e_where,
                              f'use event from verifier: origin={ev["origin"]!r} site={ev["site"]!r}')
                continue
            if ev['unit'] != u or not ev['live_slot_bound']:
                findings.fail('CONSUMED_USE_EVENT_MISMATCH', e_where,
                              f'unit={ev["unit"]!r} live_slot_bound={ev["live_slot_bound"]}')
                continue
            # Cross-check use event evidence against sealed values
            eev = ev['evidence'] if isinstance(ev['evidence'], dict) else {}
            if ev['reader'] == 'D':
                if catalog_sha and eev.get('catalog_sha256') != catalog_sha:
                    findings.fail('CONSUMED_USE_EVENT_MISMATCH', e_where, 'D use event catalog mismatch')
                if law_tables_sha and eev.get('law_tables_sha256') != law_tables_sha:
                    findings.fail('CONSUMED_MISSING_LAW_TABLES', e_where, 'D use event law_tables_sha256 mismatch')
            elif ev['reader'] == 'W':
                if catalog_sha and eev.get('catalog_sha256') != catalog_sha:
                    findings.fail('CONSUMED_WIRE_CATALOG_SUBSTITUTED', e_where, 'W use event catalog mismatch')
                if eev.get('vocabulary_sha256') != L['category_vocabulary_sha256']:
                    findings.fail('CONSUMED_USE_EVENT_MISMATCH', e_where, 'W use event vocabulary mismatch')
            elif ev['reader'] == 'P':
                if ev['kind'] == 'dex_read':
                    if eev.get('resolved') != reg_root:
                        findings.fail('CONSUMED_USE_EVENT_MISMATCH', e_where,
                                      f'P dex_read root {eev.get("resolved")} != {reg_root}')
                elif ev['kind'] == 'p_encode':
                    if eev.get('config_type') != 'DeclaredSourceConfig':
                        findings.fail('CONSUMED_P_CONFIG_UNDECLARED', e_where, 'P encode config not DeclaredSourceConfig')
                    if eev.get('source_payload_sha256') != L['source_payload_sha256']:
                        findings.fail('CONSUMED_USE_EVENT_MISMATCH', e_where, 'P encode payload mismatch')
                    if eev.get('law_prior_sha256') is not None:
                        findings.fail('CONSUMED_P_LAW_PRIOR_NONNULL', e_where, 'P encode law_prior not NULL')
            valid_events.append(ev)
            use_total += 1

        if ROUTE_D_REQUIRED[route] and not any(e['reader'] == 'D' for e in valid_events):
            findings.fail('CONSUMED_MISSING_USE_EVENT', f'{where_u}.D', 'missing consumer D use event')
        if ROUTE_W_REQUIRED[route]:
            for want_o in OWNERS:
                if not any(e['reader'] == 'W' and e['owner'] == want_o and e['kind'] == 'w_encode'
                           for e in valid_events):
                    findings.fail('CONSUMED_MISSING_USE_EVENT', f'{where_u}.W.{want_o}',
                                  f'missing consumer w_encode use event for ({u}, {want_o})')
        if ROUTE_P_REQUIRED[route]:
            for want_o in OWNERS:
                if not any(e['reader'] == 'P' and e['owner'] == want_o and e['kind'] == 'dex_read'
                           for e in valid_events):
                    findings.fail('CONSUMED_MISSING_USE_EVENT', f'{where_u}.P.{want_o}',
                                  f'missing consumer dex_read use event for ({u}, {want_o})')
                if not any(e['reader'] == 'P' and e['owner'] == want_o and e['kind'] == 'p_encode'
                           for e in valid_events):
                    findings.fail('CONSUMED_MISSING_USE_EVENT', f'{where_u}.P.{want_o}',
                                  f'missing consumer p_encode use event for ({u}, {want_o})')

    return dict(route=route, units_verified=len(exp_set & got_set), items_verified=len(run_rec['items']),
                w_owners_verified=w_total, p_owners_verified=p_total, use_events_verified=use_total)


# ------------------------------------------------------------------------------------------- registration authoring

def measure_registration(root, node_path, *, cluster, archives, forced=True, base=None):
    from pokezero import dex as D
    root = Path(root).expanduser().resolve()
    ident = node_identity(node_path)
    arch = ARCH_NAMES.get(platform.machine(), platform.machine())
    dex = dict(head=git_head(root), compiled_tree_sha256=compiled_tree_sha256(root, ident['path']),
               content_sha256=dex_content_sha256(D.load_showdown_dex(root)))
    document = copy.deepcopy(base) if base else dict(
        schema=REGISTRATION_SCHEMA, lineage=REGISTERED_LINEAGE['lineage'], dex=dict(roots={}, **dex),
        node=dict(version=NODE_VERSION, paths={}, arch={}), actor=dict(archives=list(archives), forced=bool(forced)))
    for key, value in dex.items():
        if document['dex'][key] != value:
            raise ValueError(f'{cluster}: dex {key} {value} differs from base registration {document["dex"][key]}')
    if ident['version'] != NODE_VERSION:
        raise ValueError(f'Node {ident["version"]} is not {NODE_VERSION}')
    known = document['node']['arch'].get(arch)
    entry = dict(sha256=ident['sha256'], build_sha256=ident['build_sha256'], build=ident['build'])
    if known is not None and known != entry:
        raise ValueError(f'{cluster}: Node on {arch} differs from base registration')
    document['dex']['roots'][cluster] = str(root)
    document['node']['paths'][cluster] = ident['path']
    document['node']['arch'][arch] = entry
    return document


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description='author a candidate consumed-check registration (not evidence until registered)')
    p.add_argument('--root', required=True)
    p.add_argument('--node', required=True)
    p.add_argument('--cluster', required=True, help='the cluster name the root and Node path belong to')
    p.add_argument('--base', default=None, help='a candidate measured on another cluster or architecture, to merge into')
    p.add_argument('--archives', default='a2' * 32 + ',' + 'a3' * 32)
    p.add_argument('--out', required=True)
    a = p.parse_args(argv)
    base = json.loads(Path(a.base).read_text()) if a.base else None
    document = measure_registration(a.root, a.node, cluster=a.cluster, archives=a.archives.split(','), base=base)
    blob = (json.dumps(document, indent=1, sort_keys=True) + '\n').encode()
    Path(a.out).write_bytes(blob)
    print(json.dumps(dict(out=a.out, sha256=hashlib.sha256(blob).hexdigest())))


if __name__ == '__main__':
    main()
