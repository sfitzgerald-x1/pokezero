"""Independent consumed-object check for a qualifying observation-parity (A2) run.

A qualifying run calls this AFTER the wire reader (W) and the Python reader (P) are constructed, against the objects
those readers ACTUALLY consume, and compares them with the PREREGISTERED lineage of the declared set source. Nothing a
constructor recorded about itself is read as evidence: every identity below is recomputed here from the live object.

    seal = check_consumed(consumed_from_readers(readers, ...), registration)   # W built; raises ConsumedRefusal
    seal.check_p_owner(owner)                                                  # each P owner, once built
    seal.recheck(unit)                                                         # after every unit
    record = seal.final(p_owners_expected=n)                                   # before run.json; complete or not

The verdict is a COUNT against a stated list (``EXPECTED_ITEMS`` and ``P_ITEMS``), never the absence of failure: a run
is complete only when every listed item was checked and passed, every expected P owner was checked, and every recheck
found nothing moved. Each failure refuses by name (``ConsumedRefusal.code``):

    REFUSE_CONSUMED_REGISTRATION  the runtime registration file is not the registered one
    REFUSE_CONSUMED_BINDING       a vocabulary row, index entry or alias differs from the lineage (set_source.py
                                  checked_lookup / vocabulary_identities), or readers do not share one vocabulary
    REFUSE_CONSUMED_SOURCE        the set source's hash, payload, census, labels or source registry
    REFUSE_CONSUMED_PIN           the search-table pin or the lineage record
    REFUSE_CONSUMED_DEX           the effective dex: root, git HEAD, compiled tree, cache object or content
    REFUSE_CONSUMED_NODE          the Node binary: path, sha256, version or build
    REFUSE_CONSUMED_PRIOR         the K1 prior W's host fold reads, D's law tables, or the prior registries
    REFUSE_CONSUMED_ACTOR         the actor contract, pairing or padding
    REFUSE_CONSUMED_ISOLATION     a witness run's process has registered the declared source (or its priors)
    REFUSE_CONSUMED_MUTATED       anything sealed moved, was mutated, or a cache entry was substituted after the check
    REFUSE_CONSUMED_INCOMPLETE    final(): not every expected item / P owner was checked

Protection against later mutation or cache substitution: the check deep-copies what it compared (rows, aliases, the
index, the prior), records the identity (``id``) of every consumed object AND of the cache slot it was reached
through, and ``recheck``/``final`` recompute every digest on the live objects, refusing if any object, slot or digest
moved.
"""
import copy
import dataclasses
import hashlib
import json
import os
import subprocess
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType

import numpy as np

from . import a2_digest

SCHEMA = 'pokezero.a2.consumed_check.v1'
REGISTRATION_SCHEMA = 'pokezero.a2.consumed_registration.v1'
ROOT_VARIABLES = ('POKEZERO_ENGINE_SHOWDOWN_ROOT', 'POKEZERO_SHOWDOWN_ROOT', 'SHOWDOWN_ROOT')
NODE_VERSION = 'v22.22.2'
ARCH_NAMES = {'x86_64': 'x86-64', 'amd64': 'x86-64', 'aarch64': 'arm64', 'arm64': 'arm64'}

# The preregistered lineage of the declared December set source, COPIED here (registered 13 December, set_source.py
# LINEAGES['sets-24c80eef']). The module's own registry is compared against this copy (item lineage.record); nothing
# here is read from it.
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
# The sha256 of the registered runtime registration file (dex root/HEAD/compiled tree/content, Node path/sha/build,
# actor pairing) for the x86-64 and the arm64 runtime, registered 14 December 2026. Any other file refuses.
REGISTERED_REGISTRATION_SHA256 = '371eb125d5f44cdb2839d31f348b527e9a3865e0f1e0bb434bc6894249034210'

# The independently stated item lists. ``final`` compares the set of items checked with exactly this list.
_COMMON = ('registration.bound', 'lineage.record',
           'binding.class', 'binding.rows', 'binding.aliases', 'binding.index', 'binding.encode', 'binding.shared',
           'dex.root', 'dex.head', 'dex.compiled_tree', 'dex.object', 'dex.content',
           'node.path', 'node.sha256', 'node.version', 'node.build', 'node.process',
           'actor.contract', 'actor.pairing', 'actor.padding')
EXPECTED_ITEMS = MappingProxyType({
    # The real declared source (bridge pairs, the real-wire slice): the full lineage.
    'declared': _COMMON + ('binding.coverage', 'source.hash', 'source.payload', 'source.census', 'source.registry',
                           'source.labels', 'pin.record', 'prior.w_fold', 'prior.d_tables', 'prior.registry'),
    # Witness runs: the literal source of their authored sets under the uniform literal prior (disclosed).
    'witness': _COMMON + ('source.witness_literal', 'prior.witness', 'process.isolation'),
})
# Per P owner (both seats of every unit with P on).
P_ITEMS = ('p.dex', 'p.belief_source', 'p.vocabulary', 'p.node', 'p.contract')


class ConsumedRefusal(Exception):
    def __init__(self, code, item, detail):
        super().__init__(f'{code}: {item}: {detail}')
        self.code, self.item, self.detail = code, item, str(detail)


_CODES = dict(process='REFUSE_CONSUMED_ISOLATION', registration='REFUSE_CONSUMED_REGISTRATION', lineage='REFUSE_CONSUMED_PIN', pin='REFUSE_CONSUMED_PIN',
              binding='REFUSE_CONSUMED_BINDING', source='REFUSE_CONSUMED_SOURCE', dex='REFUSE_CONSUMED_DEX',
              node='REFUSE_CONSUMED_NODE', prior='REFUSE_CONSUMED_PRIOR', actor='REFUSE_CONSUMED_ACTOR')


def _code(item):
    return 'REFUSE_CONSUMED_' + {'p.dex': 'DEX', 'p.belief_source': 'SOURCE', 'p.vocabulary': 'BINDING',
                                 'p.node': 'NODE', 'p.contract': 'ACTOR'}[item] if item.startswith('p.') \
        else _CODES[item.split('.')[0]]


# ------------------------------------------------------------------------------------------- independent digests
# Each is written out here from its definition (not imported), so a changed or substituted helper in the readers'
# modules cannot make a wrong object hash like the registered one.

def _json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _normalize(value):
    """The category rule: stripped, lowercased (category_vocab.normalize_category_value)."""
    return str(value or '').strip().lower()


def tokens_sha256(tokens):
    """The rows' digest (live_protocol_actor._vocab_sha for a plain vocabulary): canonical JSON of the token list."""
    return _json_sha(list(tokens))


def binding_sha256(tokens, oov_buckets, aliases):
    """The full binding (v5_phasec.category_binding of a plain vocabulary): tokens, spare rows and every alias."""
    return _json_sha(dict(tokens=list(tokens), oov_buckets=oov_buckets, aliases=dict(aliases)))


def independent_lookup(tokens, aliases):
    """Every string the reader looks up -> its row, from the rows and aliases alone: each row's normalised token
    (1-based, unique, non-empty), then each alias whose normalised base is a row."""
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
    """A JSON value of a dataclass / mapping / sequence / scalar tree (sets sorted); anything else refused."""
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
    """The dex content every reader reads: moves, species and the type chart (canonical JSON)."""
    return _json_sha(dict(moves=_plain(dex.moves), species=_plain(dex.species), type_chart=_plain(dex.type_chart)))


def prior_sha256(prior):
    """set_posterior_law.prior_sha256, written out: species key -> source-order Fractions as 'n/d' strings."""
    return _json_sha({key: [f'{p.numerator}/{p.denominator}' for p in row] for key, row in sorted(prior.items())})


def pin_sha256(pin):
    """search_tables.SearchTablePin.sha256, written out: repr of the sorted identity items."""
    return hashlib.sha256(repr(sorted(dict(pin.__dict__).items())).encode()).hexdigest()


def _file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _origin(fn):
    """(file, sha256 of that file) of a callable: the code a reader actually runs."""
    import inspect
    try:
        path = inspect.getsourcefile(fn)
        return dict(file=Path(path).name, sha256=_file_sha(path))
    except (TypeError, OSError):
        return dict(file=None, sha256=None)


# ------------------------------------------------------------------------------------------- runtime probes

def git_head(root):
    out = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True, text=True, timeout=60)
    return out.stdout.strip() or None


def compiled_tree_sha256(root, node_path):
    """gender_policy.cjs compiledTree over <root>/dist (the evaluators' definition), run by the consumed Node."""
    script = Path(__file__).with_name('gender_policy.cjs')
    code = "const p=require(process.argv[1]); console.log(JSON.stringify(p.compiledTree(process.argv[2])));"
    out = subprocess.check_output([str(node_path), '-e', code, str(script), str(Path(root) / 'dist')], text=True,
                                  timeout=600)
    return json.loads(out)['sha256']


def node_identity(node_path):
    """{path (resolved), sha256 of the binary, --version, build: sha256 of process.versions/arch/platform/release}."""
    path = Path(node_path).resolve()
    version = subprocess.run([str(path), '--version'], capture_output=True, text=True, timeout=60).stdout.strip()
    code = ("console.log(JSON.stringify({versions:process.versions,arch:process.arch,platform:process.platform,"
            "release:process.release}))")
    build = json.loads(subprocess.check_output([str(path), '-e', code], text=True, timeout=60))
    return dict(path=str(path), sha256=_file_sha(path), version=version, build_sha256=_json_sha(build),
                build=build)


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


_EXE_SHA = {}   # (pid, start time) -> sha256 of /proc/<pid>/exe


def _proc_start(pid):
    return Path(f'/proc/{pid}/stat').read_text().rsplit(')', 1)[1].split()[19]


def node_children(root_pid=None):
    """Every live descendant of ``root_pid`` (this process) executing Node, as the KERNEL reports it: the executable
    actually running (readlink /proc/<pid>/exe, and the sha256 of that image, read through /proc/<pid>/exe), its
    root variables from /proc/<pid>/environ, its cmdline and cwd. None where /proc is unavailable."""
    if not Path('/proc/self/exe').exists():
        return None
    root_pid = os.getpid() if root_pid is None else root_pid
    parent = {}
    for entry in Path('/proc').iterdir():
        if entry.name.isdigit():
            try:
                parent[int(entry.name)] = int((entry / 'stat').read_text().rsplit(')', 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                continue
    descendants, frontier = set(), {root_pid}
    while frontier:
        frontier = {pid for pid, ppid in parent.items() if ppid in frontier} - descendants
        descendants |= frontier
    found = []
    for pid in sorted(descendants):
        try:
            exe = os.readlink(f'/proc/{pid}/exe')
            if not Path(exe.replace(' (deleted)', '')).name.startswith('node'):
                continue
            key = (pid, _proc_start(pid))
            if key not in _EXE_SHA:
                with open(f'/proc/{pid}/exe', 'rb') as handle:
                    _EXE_SHA[key] = hashlib.file_digest(handle, 'sha256').hexdigest()
            environ = dict(item.split('=', 1) for item in
                           Path(f'/proc/{pid}/environ').read_bytes().decode(errors='replace').split('\0') if '=' in item)
            found.append(dict(pid=pid, exe=exe, sha256=_EXE_SHA[key],
                              roots={name: environ.get(name) for name in ROOT_VARIABLES},
                              cmdline=Path(f'/proc/{pid}/cmdline').read_bytes().decode(errors='replace')
                              .split('\0')[:8], cwd=os.readlink(f'/proc/{pid}/cwd')))
        except (OSError, ValueError):
            continue            # exited while being read
    return found


def load_registration(path, sha256=None):
    """The runtime registration (dex root/head/compiled tree/content, Node path/sha/version/build, actor pairing), as
    its file's bytes. ``sha256``, when given, must be the file's."""
    registration = Registration(Path(path).read_bytes())
    document = registration.document
    if type(document) is not dict or document.get('schema') != REGISTRATION_SCHEMA:
        raise ConsumedRefusal('REFUSE_CONSUMED_REGISTRATION', 'registration.bound', 'not a consumed-check registration')
    if sha256 is not None and registration.sha256 != sha256:
        raise ConsumedRefusal('REFUSE_CONSUMED_REGISTRATION', 'registration.bound',
                              f'file sha256 {registration.sha256} is not the declared {sha256}')
    return registration


# ------------------------------------------------------------------------------------------- what is consumed

@dataclasses.dataclass
class Consumed:
    """The objects the readers actually hold, reached through the readers themselves (``consumed_from_readers``)."""
    mode: str                       # 'declared' | 'witness'
    vocabulary: object              # W's catalog.vocabulary (the object W's encode reads)
    vocabularies: dict              # every other place a reader reaches a vocabulary: {name: object}
    source: object                  # the Gen3RandbatSource W's fold and the catalog bind
    compiled_source: object         # catalog.source (public_belief.SourceTables) or None
    dex: object                     # W's catalog.dex
    showdown_root: str              # the root the readers were configured with
    node_paths: dict                # {reader: node path it runs}
    contract: object                # the actor contract the owning backend checks
    model_config: object
    bindings: object                # v5_device_rollout.Bindings
    labels_vocabulary: object       # the label vocabulary the model config binds
    law: object                     # catalog.masks.set_posterior_law (None, 2, 3)
    belief_tables: object           # D's belief tables (law lanes) or None
    law_prior: object = None        # the explicit prior handed to W and D (witness only; None for declared)
    law_prior_sha256: object = None
    recipe_learner_sides: tuple = ()
    actor_params: object = None     # the LOADED actor archive's parameters ({name: array}); None for the forced actor
    actor_metadata: object = None   # the loaded archive's metadata (category binding, label vocabulary sha256)


def consumed_from_readers(readers, *, node_paths):
    """A ``Consumed`` from the runner's prepared readers (observation_parity_gate.prepare_readers)."""
    catalog = readers.catalog
    vocabularies = dict(python_config=readers.python_config.category_vocab)
    factory_catalog = getattr(readers.factory, 'catalog', None)
    if factory_catalog is not None:
        vocabularies['w_factory'] = factory_catalog.vocabulary
    adapter_catalog = getattr(readers.adapter, 'catalog', None)
    if adapter_catalog is not None:
        vocabularies['w_adapter'] = adapter_catalog.vocabulary
    from .observation_parity_gate import learner_mask
    mode = 'witness' if readers.source_binding == 'WITNESS_LITERAL' else 'declared'
    return Consumed(mode=mode, vocabulary=catalog.vocabulary, vocabularies=vocabularies, source=readers.source,
                    compiled_source=catalog.source, dex=catalog.dex,
                    showdown_root=str(readers.python_config.showdown_root), node_paths=dict(node_paths),
                    contract=readers.contract, model_config=readers.model_config, bindings=readers.bindings,
                    labels_vocabulary=readers.model_config.label_vocabulary,
                    law=getattr(catalog.masks, 'set_posterior_law', None), belief_tables=readers.tables.belief,
                    law_prior=readers.law_prior, law_prior_sha256=readers.law_prior_sha256,
                    recipe_learner_sides=tuple(learner_mask(readers.recipe)))


# ------------------------------------------------------------------------------------------- the check

class Seal:
    """What was checked: deep copies, object identities and digests; rechecked after every unit and at the end."""

    def __init__(self, consumed, registration):
        self.consumed, self.registration_file = consumed, registration
        self.registration, self.registration_sha256 = registration.document, registration.sha256
        self.items = {}                 # item -> {'ok': bool, 'detail': ...}
        self.watch = {}                 # name -> (getter of the live object, id at check, digest fn, digest at check)
        self.copies = {}                # deep copies of what was compared
        self.p_owners = []
        self.rechecks = 0
        self.cluster = self.node_path = None
        self._owners = []               # this unit's (P owner, its record): rechecked against the dex it recorded
        self.unit_watch = {}            # this unit's P-owner seals
        self.p_sealed_rechecked = 0
        self.node_processes = {}         # (pid, exe sha256) -> record of every Node child verified
        self.refusal = None

    # -- bookkeeping
    def _pass(self, item, **detail):
        self.items[item] = dict(ok=True, **detail)

    def _fail(self, item, detail):
        self.items[item] = dict(ok=False, detail=str(detail)[:2000])
        self.refusal = self.refusal or dict(code=_code(item), item=item, detail=str(detail)[:2000])
        raise ConsumedRefusal(_code(item), item, detail)

    def _require(self, item, condition, detail, **record):
        if not condition:
            self._fail(item, detail)
        self._pass(item, **record)

    def _seal(self, name, getter, digest, *, unit_scoped=False):
        """Seal an object by its slot, id and digest. A unit-scoped seal (a P owner's: it lives for one unit) is
        rechecked once, at the end of its unit, then released, so no owner outlives its unit through the seal."""
        obj = getter()
        (self.unit_watch if unit_scoped else self.watch)[name] = (getter, id(obj), digest, digest(obj))

    # -- recheck
    def recheck(self, unit=None):
        """Every sealed object is still the one checked (same id through its slot) with the same content."""
        for name, (getter, ident, digest, value) in list(self.watch.items()) + list(self.unit_watch.items()):
            try:
                obj = getter()
                now = digest(obj)
            except Exception as error:      # a slot emptied or an object no longer readable
                obj, now = None, f'{type(error).__name__}: {error}'
            if obj is None or id(obj) != ident or now != value:
                detail = (f'{name} moved after the check' + (f' (unit {unit})' if unit is not None else '')
                          + ('' if obj is not None and id(obj) == ident else ': another object in its slot'))
                self.refusal = self.refusal or dict(code='REFUSE_CONSUMED_MUTATED', item=name, detail=detail)
                raise ConsumedRefusal('REFUSE_CONSUMED_MUTATED', name, detail)
        self._recheck_dex_consumption(unit)
        self.verify_node_processes(unit)
        self.p_sealed_rechecked += len(self.unit_watch)
        self.unit_watch, self._owners = {}, []      # the unit's P owners are released here
        self.rechecks += 1

    def verify_node_processes(self, unit=None):
        """Every live Node child runs the registered executable (path and sha256 of the running image) with the
        registered root in its environment. Returns how many were verified now."""
        if self.node_path is None:
            return 0
        import platform
        arch = ARCH_NAMES.get(platform.machine(), platform.machine())
        sha = (self.registration['node']['arch'].get(arch) or {}).get('sha256')
        root = self.registration['dex']['roots'].get(self.cluster)
        children = node_children()
        if children is None:
            return 0
        for child in children:
            problems = []
            if child['exe'] != self.node_path:
                problems.append(f'runs {child["exe"]}, registered {self.node_path}')
            if child['sha256'] != sha:
                problems.append(f'its running image is sha256 {child["sha256"]}, registered {sha}')
            wrong = {k: v for k, v in child['roots'].items() if v is not None and str(Path(v).resolve()) != root}
            if wrong:
                problems.append(f'its environment names root {wrong}, registered {root}')
            if problems:
                detail = f'Node child {child["pid"]}' + (f' (unit {unit})' if unit is not None else '') + ': ' + \
                         '; '.join(problems)
                self.items['node.process'] = dict(ok=False, detail=detail[:2000])
                self.refusal = self.refusal or dict(code='REFUSE_CONSUMED_NODE', item='node.process', detail=detail)
                raise ConsumedRefusal('REFUSE_CONSUMED_NODE', 'node.process', detail)
            self.node_processes.setdefault(f'{child["pid"]}:{child["sha256"][:12]}',
                                           dict(exe=child['exe'], sha256=child['sha256'], cmdline=child['cmdline'],
                                                cwd=child['cwd'], first_unit=unit))
        if self.node_processes and not self.items.get('node.process', {}).get('ok'):
            self._pass('node.process', verified=len(self.node_processes))
        elif self.node_processes:
            self.items['node.process']['verified'] = len(self.node_processes)
        return len(children)

    def _recheck_dex_consumption(self, unit):
        """Where the Python reader records every dex it was handed (a2_python_constructed.dex_consumption: site, key,
        resolved root, id), every record must be the sealed dex of the registered root."""
        try:
            from gpu_engine.a2_python_constructed import dex_consumption
        except ImportError:
            return
        for index, (owner, record) in enumerate(self._owners):
            for call in dex_consumption(owner):
                if str(call.get('resolved')) != self.registration['dex']['roots'].get(self.cluster) \
                        or call.get('id') not in {id(self.consumed.dex), record.get('seam_dex_id')}:
                    detail = f'P owner {index} read another dex at {call.get("site")} ({call.get("resolved")})'
                    self.refusal = self.refusal or dict(code='REFUSE_CONSUMED_DEX', item='p.dex', detail=detail)
                    raise ConsumedRefusal('REFUSE_CONSUMED_DEX', 'p.dex', detail)
            record['dex_consumption_rechecks'] = record.get('dex_consumption_rechecks', 0) + 1

    def final(self, *, p_owners_expected, runner_node_children=None):
        """The record for run.json. ``complete`` only when every expected item and P owner was checked and passed and
        the final recheck found nothing moved. Never raises for incompleteness: the runner exits non-zero on it."""
        reasons = []
        try:
            self.recheck('final')
        except ConsumedRefusal as refusal:
            reasons.append(refusal.code)
        expected = EXPECTED_ITEMS[self.consumed.mode]
        checked = [item for item in expected if self.items.get(item, {}).get('ok')]
        missing = [item for item in expected if item not in checked]
        extra = sorted(set(self.items) - set(expected))
        if missing:
            reasons.append('REFUSE_CONSUMED_INCOMPLETE')
        p_ok = [o for o in self.p_owners if all(o['items'].get(i, {}).get('ok') for i in P_ITEMS)]
        if type(p_owners_expected) is not int or len(self.p_owners) != p_owners_expected or len(p_ok) != p_owners_expected:
            reasons.append('REFUSE_CONSUMED_INCOMPLETE')
        if self.p_sealed_rechecked != 2 * len(self.p_owners):     # every P owner's two seals rechecked once
            reasons.append('REFUSE_CONSUMED_INCOMPLETE')
        # The runner's own Node-child check (run.json node_children) and this one read the same processes: every child
        # the runner verified must be one this check verified, with the same running image. A disagreement refuses.
        agreement = None
        if runner_node_children is not None:
            mine = {(int(k.split(':')[0]), v['sha256']) for k, v in self.node_processes.items()}
            theirs = {(int(c['pid']), c['sha256']) for c in runner_node_children.get('children', [])}
            unmatched = sorted(theirs - mine)
            agreement = dict(runner_children=len(theirs), matched=len(theirs) - len(unmatched),
                             unmatched=[dict(pid=pid, sha256=sha) for pid, sha in unmatched])
            if unmatched:
                reasons.append('REFUSE_CONSUMED_NODE')
                self.refusal = self.refusal or dict(code='REFUSE_CONSUMED_NODE', item='node.process',
                                                    detail=f'the runner verified Node children this check did not: '
                                                           f'{unmatched[:4]}')
        if self.refusal and self.refusal['code'] not in reasons:
            reasons.append(self.refusal['code'])
        return dict(schema=SCHEMA, mode=self.consumed.mode, lineage=REGISTERED_LINEAGE['lineage'],
                    lineage_sha256=_json_sha(dict(REGISTERED_LINEAGE)), registration_sha256=self.registration_sha256,
                    expected_items=list(expected), expected_count=len(expected), checked_count=len(checked),
                    missing=missing, extra=extra, items=self.items,
                    p_items=list(P_ITEMS), p_owners_expected=p_owners_expected, p_owners_checked=len(p_ok),
                    p_owners=[dict(case=o['case'], owner=o['owner'], ok=o in p_ok) for o in self.p_owners],
                    sealed={name: dict(digest=w[3]) for name, w in sorted(self.watch.items())},
                    node_processes=self.node_processes, node_agreement=agreement, rechecks=self.rechecks, p_sealed_rechecked=self.p_sealed_rechecked, refusal=self.refusal, reasons=sorted(set(reasons)),
                    complete=not reasons)

    # -- P owners
    def check_p_owner(self, owner, *, case=None):
        """One P owner just built: its env's effective dex, belief set source, vocabulary, Node and contract are the
        ones checked for W (the same objects, or for the source the lineage's content)."""
        c = self.consumed
        record = dict(case=str(case if case is not None else getattr(owner, 'case', None)),
                      owner=getattr(owner, 'owner', None), items={})
        self.p_owners.append(record)
        if getattr(owner, 'backend', None) is None:
            # P refused at construction (its sticky refusal is the runner's to record): nothing was consumed, nothing
            # is checked, and the count stays short, so the run is not complete.
            record['not_built'] = str((getattr(owner, 'refusal', None) or {}).get('reason', 'no backend'))[:500]
            return record
        env = owner.backend.env
        self._owners.append((owner, record))
        key = f'p{len(self.p_owners) - 1}'

        def check(item, condition, detail):
            record['items'][item] = dict(ok=bool(condition))
            if not condition:
                record['items'][item]['detail'] = str(detail)[:2000]
                self.refusal = self.refusal or dict(code=_code(item), item=item, detail=str(detail)[:2000])
                raise ConsumedRefusal(_code(item), item, detail)

        from pokezero import dex as D
        root = Path(env.config.resolved_showdown_root())
        registered_root = self.registration['dex']['roots'].get(self.cluster)
        seam = getattr(env, '_mechanics_dex', None)
        if seam is None:
            # P reads load_showdown_dex_cached(root): the path-keyed process cache must hand out W's checked object.
            slot = lambda: D._DEX_CACHE.get(root)
            cached = slot()
            check('p.dex', registered_root is not None and str(root) == registered_root and cached is c.dex,
                  f'P reads the dex of {root} (cache object {"the checked one" if cached is c.dex else "another"}), '
                  f'registered {registered_root}')
            # The slot must keep handing out the checked object; its content is sealed once, as 'dex'.
            self._seal(f'{key}.dex_slot', slot, id, unit_scoped=True)
        else:
            # A reader with its own mechanics-dex seam (a checked copy of the verified checkout): the dex it returns
            # must have the registered content; its id joins those P's recorded reads may name.
            own = getattr(seam, '__wrapped__', seam)(root)
            check('p.dex', registered_root is not None and str(root) == registered_root
                  and dex_content_sha256(own) == self.registration['dex']['content_sha256'],
                  f'P\'s own dex seam returns content {dex_content_sha256(own)} for {root}')
            record['seam_dex_id'] = id(own)
            self._seal(f'{key}.dex_slot', lambda: own, dex_content_sha256, unit_scoped=True)
        source = env._belief_set_source
        from pokezero import local_showdown as LS
        declared_config = getattr(LS, 'DeclaredSourceConfig', None)
        if c.mode == 'declared':
            # The declared route: P's config is exactly a DeclaredSourceConfig and P's env reads the SAME source object
            # W and D read (identity), whose recomputed content is the lineage's.
            ok = (declared_config is not None and type(env.config) is declared_config and source is c.source
                  and source.metadata.source_hash == REGISTERED_LINEAGE['source_hash']
                  and _source_payload_sha256(source) == REGISTERED_LINEAGE['source_payload_sha256'])
        else:
            # Witness runs: P keeps the checkout's cached default source (W reads the literal source); it must be the
            # lineage's by recomputed content.
            ok = (source is not None and source.metadata.source_hash == REGISTERED_LINEAGE['source_hash']
                  and _source_payload_sha256(source) == REGISTERED_LINEAGE['source_payload_sha256'])
        check('p.belief_source', ok, f'P\'s config is a {type(env.config).__name__}; its belief set source is '
              + ('absent' if source is None else f'{source.metadata.source_hash} '
                 f'({"the" if source is c.source else "NOT the"} object W and D read)'))
        # Declared: the same object as W's, whose content is sealed once ('source'); otherwise its own content.
        self._seal(f'{key}.belief_source', lambda: env._belief_set_source,
                   id if source is c.source else _source_payload_sha256, unit_scoped=True)
        check('p.vocabulary', env.config.category_vocab is c.vocabulary,
              'P\'s category vocabulary is not the object checked for W')
        node = env.config.node_binary
        check('p.node', node is not None and self.node_path is not None and str(Path(node).resolve()) == self.node_path,
              f'P runs Node {node}, registered {self.node_path}')
        contract = getattr(owner, 'contract', None)
        check('p.contract', contract is c.contract or contract == c.contract,
              'P\'s actor contract is not the checked contract')
        return record


def _source_payload_sha256(source):
    from pokezero import set_source as SS
    return SS.source_payload_sha256(source)


def check_consumed(consumed, registration):
    """Run every item of EXPECTED_ITEMS[consumed.mode] on the consumed objects; return the Seal. ``registration`` is
    what load_registration returned. The first failure raises ConsumedRefusal (with ``.seal``: how far it got);
    ``seal.final`` reports the count."""
    if type(registration) is not Registration:
        raise ConsumedRefusal('REFUSE_CONSUMED_REGISTRATION', 'registration.bound', 'not a loaded registration')
    seal = Seal(consumed, registration)
    if consumed.mode not in EXPECTED_ITEMS:
        raise ValueError(f'mode {consumed.mode!r}')
    try:
        _check(seal, consumed, seal.registration, seal.registration_sha256)
    except ConsumedRefusal as refusal:
        refusal.seal = seal                 # the runner records how far the check got
        raise
    return seal


def _check(seal, consumed, registration, registration_sha256):
    c, L, reg = consumed, REGISTERED_LINEAGE, registration

    # registration / lineage
    if reg.get('lineage') != L['lineage']:
        seal._fail('registration.bound', f'the registration is for lineage {reg.get("lineage")!r}')
    if REGISTERED_REGISTRATION_SHA256 is not None and registration_sha256 != REGISTERED_REGISTRATION_SHA256:
        seal._fail('registration.bound', f'registration {registration_sha256} is not the registered '
                                         f'{REGISTERED_REGISTRATION_SHA256}')
    if REGISTERED_REGISTRATION_SHA256 is None:
        # Before registration (trials): every other item still runs against this candidate file, but the item stays
        # unchecked, so no run is complete.
        seal.items['registration.bound'] = dict(ok=False, detail='no registration is registered yet (candidate only)',
                                                sha256=registration_sha256)
    else:
        seal._pass('registration.bound', sha256=registration_sha256)
    from pokezero import set_source as SS
    record = SS.LINEAGES.get(L['pin'])
    seal._require('lineage.record', record is not None and tuple.__len__(record) == len(L) - 0
                  and dict(zip(type(record)._fields, tuple.__iter__(record))) == dict(L),
                  'the module lineage record differs from the registered copy', sha256=_json_sha(dict(L)))

    # binding: rows, aliases, index, encode, sharing (set_source.py checked_lookup / vocabulary_identities)
    from pokezero.category_vocab import CategoryVocabulary
    v = c.vocabulary
    seal._require('binding.class', type(v) is CategoryVocabulary and tuple(getattr(v, 'extension', ())) == ()
                  and type(v.tokens) is tuple and type(v.oov_buckets) is int,
                  f'the consumed vocabulary is a {type(v).__name__}, not a plain CategoryVocabulary',
                  encode=_origin(CategoryVocabulary.encode))
    tokens, aliases = tuple(v.tokens), dict(v.aliases)
    seal._require('binding.rows', tokens_sha256(tokens) == L['category_vocabulary_sha256']
                  and 1 + len(tokens) + v.oov_buckets == L['category_vocab_size'] and v.oov_buckets == OOV_BUCKETS,
                  f'rows digest {tokens_sha256(tokens)} / size {1 + len(tokens) + v.oov_buckets}',
                  rows=len(tokens))
    seal._require('binding.aliases', binding_sha256(tokens, v.oov_buckets, aliases) == L['category_vocabulary_binding'],
                  f'binding digest {binding_sha256(tokens, v.oov_buckets, aliases)} (rows, spare rows and aliases)',
                  aliases=len(aliases))
    expected = independent_lookup(tokens, aliases)
    index = getattr(v, '_index', None)
    wrong = sorted(k for k in set(expected) | set(index or {}) if (index or {}).get(k) != expected.get(k))
    seal._require('binding.index', type(index) is dict and not wrong
                  and getattr(v, '_oov_offset', None) == 1 + len(tokens) and getattr(v, '_observed_oov', None) == set(),
                  f'{len(wrong)} index entries differ from the lineage rows/aliases (first {wrong[:4]}), '
                  f'oov offset {getattr(v, "_oov_offset", None)}', entries=len(expected))
    # Every string through the reader's own encode (what it actually looks up), plus the padding row.
    bad = [key for key, row in expected.items() if v.encode(key) != row]
    seal._require('binding.encode', not bad and v.encode('') == 0 and getattr(v, '_observed_oov', None) == set(),
                  f'{len(bad)} strings encode to another row (first {bad[:4]})', strings=len(expected))
    others = {name: obj for name, obj in c.vocabularies.items() if obj is not v}
    seal._require('binding.shared', not others, f'readers hold other vocabulary objects: {sorted(others)}',
                  readers=sorted(c.vocabularies))
    seal.copies.update(tokens=copy.deepcopy(tokens), aliases=copy.deepcopy(aliases), index=copy.deepcopy(index))
    vocab_digest = lambda o: _json_sha(dict(tokens=list(o.tokens), oov=o.oov_buckets, aliases=dict(o.aliases),
                                            index=sorted(o._index.items()), offset=o._oov_offset,
                                            observed=sorted(o._observed_oov), cls=type(o).__qualname__))
    seal._seal('vocabulary', lambda: c.vocabulary, vocab_digest)
    for name in c.vocabularies:
        seal._seal(f'vocabulary.{name}', lambda name=name: c.vocabularies[name], vocab_digest)

    # source: hash, payload, census, registry, labels; pin
    from gpu_engine import device_set_posterior as DSP, engine_device_belief as EDB
    src = c.source
    if c.mode == 'declared':
        from pokezero import search_tables as ST
        from pokezero.v5_contract import source_variant_census
        seal._require('binding.coverage', not SS.variant_coverage(src, v, c.dex)['problems'],
                      'a variant value lacks its own enumerated row')
        seal._require('source.hash', src.metadata.source_hash == L['source_hash']
                      and c.compiled_source.source_hash == L['source_hash'],
                      f'source {src.metadata.source_hash}, compiled {c.compiled_source.source_hash}')
        payload = _source_payload_sha256(src)
        seal._require('source.payload', payload == L['source_payload_sha256'], f'payload {payload}', sha256=payload)
        census = source_variant_census(src)
        seal._require('source.census', census['source_rows_sha256'] == L['source_rows_sha256']
                      and not census['species_over_capacity'], f'census rows {census["source_rows_sha256"]}',
                      species=len(census['species_variants']))
        seal._require('source.registry', DSP._SOURCES.get(L['source_hash']) is src,
                      'the source registry does not hold the checked source object')
        seal._seal('source', lambda: src, _source_payload_sha256)
        seal._seal('source.registry_slot', lambda: DSP._SOURCES.get(L['source_hash']), _source_payload_sha256)
        labels = c.labels_vocabulary
        seal._require('source.labels', labels.sha256 == L['label_vocabulary_sha256']
                      and labels.source_binding_sha256 == L['source_rows_sha256'],
                      f'label vocabulary {labels.sha256}')
        pin = ST.search_table_pin(L['pin'])
        seal._require('pin.record', pin_sha256(pin) == L['pin_sha256'] and pin.sha256 == L['pin_sha256']
                      and pin.source_hash == L['source_hash'] and pin.k1_prior_sha256 == L['k1_prior_sha256'],
                      f'pin {pin_sha256(pin)}')
    else:
        literal = src.metadata.source_hash
        seal._require('source.witness_literal', c.compiled_source.source_hash == literal
                      and DSP._SOURCES.get(literal) is src, 'the witness literal source is not the registered object')
        seal._seal('source', lambda: src, _source_payload_sha256)

    # dex: root, head, compiled tree, the cache object, content. The registration names one root per cluster; the
    # consumed root must be exactly one of them, and that cluster's Node path is then the registered one.
    from pokezero import dex as D
    root = Path(c.showdown_root).expanduser().resolve()
    envs = {name: os.environ.get(name) for name in ROOT_VARIABLES}
    roots = reg['dex']['roots']
    clusters = [name for name, path in sorted(roots.items()) if path and str(root) == path]
    seal.cluster = clusters[0] if len(clusters) == 1 else None
    seal._require('dex.root', seal.cluster is not None and all(
        value is not None and str(Path(value).resolve()) == str(root) for value in envs.values()),
        f'readers configured with {root}, environment {envs}, registered roots {roots}', root=str(root),
        cluster=seal.cluster)
    head = git_head(root)
    seal._require('dex.head', head == reg['dex']['head'], f'HEAD {head}, registered {reg["dex"]["head"]}', head=head)
    node_for_tree = c.node_paths.get('runner') or next(iter(c.node_paths.values()))
    tree = compiled_tree_sha256(root, node_for_tree)
    seal._require('dex.compiled_tree', tree == reg['dex']['compiled_tree_sha256'],
                  f'compiled tree {tree}, registered {reg["dex"]["compiled_tree_sha256"]}', sha256=tree)
    seal._require('dex.object', D._DEX_CACHE.get(root) is c.dex,
                  'W\'s dex is not the process cache entry of the registered root (cache substitution)')
    fresh = D.load_showdown_dex(root)
    content = dex_content_sha256(c.dex)
    seal._require('dex.content', content == dex_content_sha256(fresh) == reg['dex']['content_sha256'],
                  f'consumed dex content {content}; fresh load / registered {reg["dex"]["content_sha256"]}',
                  sha256=content)
    seal._seal('dex', lambda: c.dex, dex_content_sha256)
    seal._seal('dex.cache_slot', lambda: D._DEX_CACHE.get(root), dex_content_sha256)

    # node: every reader's Node is the registered binary of this cluster, with this architecture's sha and build
    import platform
    node_path = reg['node']['paths'].get(seal.cluster)
    arch = ARCH_NAMES.get(platform.machine(), platform.machine())
    per_arch = reg['node']['arch'].get(arch) or {}
    seal.node_path = node_path
    paths = {name: str(Path(p).resolve()) for name, p in c.node_paths.items()}
    seal._require('node.path', node_path is not None and set(paths.values()) == {node_path},
                  f'readers run Node {paths}, registered {node_path} on {seal.cluster}', paths=paths)
    ident = node_identity(node_path)
    seal._require('node.sha256', ident['sha256'] == per_arch.get('sha256'),
                  f'Node sha256 {ident["sha256"]} on {arch}, registered {per_arch.get("sha256")}',
                  sha256=ident['sha256'], arch=arch)
    seal._require('node.version', ident['version'] == NODE_VERSION == reg['node']['version'],
                  f'Node {ident["version"]}', version=ident['version'])
    seal._require('node.build', ident['build_sha256'] == per_arch.get('build_sha256'),
                  f'Node build {ident["build_sha256"]} on {arch}', sha256=ident['build_sha256'])
    seal._seal('node.binary', lambda: node_path, lambda p: _file_sha(p))
    if node_children() is None:
        seal._fail('node.process', 'no /proc: the executables of the child processes cannot be verified here')
    seal.verify_node_processes('check')    # passes once a Node child has been verified (rechecked every unit)

    # prior
    if c.mode == 'declared':
        _check_declared_prior(seal, c)
    else:
        _check_witness_prior(seal, c)
        _check_isolation(seal, c)

    # actor: contract, pairing, padding
    _check_actor(seal, c, reg)
    seal.recheck('check')


def _law_tables_digest(tables):
    return a2_digest.leaves_digest({k: np.asarray(getattr(tables, k)) for k in
                                    ('law_valid', 'law_logp', 'law_p1', 'law_count') if getattr(tables, k) is not None})


def _check_declared_prior(seal, c):
    """W's host fold reads recorded_encoder_runner._k1_prior(bound_source(hash)) (no explicit prior on the declared
    path); D's law tables come from the same resolution. Both must be the lineage's K1 prior, and no literal prior may
    be registered for the lineage's source (it would replace K1 in D)."""
    from gpu_engine import device_set_posterior as DSP, engine_device_belief as EDB
    from pokezero import recorded_encoder_runner as RER
    L = REGISTERED_LINEAGE
    if c.law is None:
        seal._require('prior.w_fold', c.law_prior is None, 'a prior is handed to W without the law', law=None)
        seal._require('prior.d_tables', c.belief_tables is None or getattr(c.belief_tables, 'law_valid', None) is None,
                      'D carries law tables without the law', law=None)
    else:
        try:
            prior = c.law_prior if c.law_prior is not None else RER._k1_prior(DSP.bound_source(L['source_hash']))
            digest = prior_sha256(prior)
        except Exception as error:
            seal._fail('prior.w_fold', f'W\'s host fold cannot resolve its prior: {type(error).__name__}: {error}')
        seal._require('prior.w_fold', digest == L['k1_prior_sha256'], f'W\'s fold prior is {digest}', sha256=digest)
        seal.copies['prior'] = {key: tuple(row) for key, row in prior.items()}   # Fractions are immutable
        expected = EDB.law_source_tables(c.compiled_source, prior=prior)
        got = c.belief_tables
        ok = got is not None and got.law_valid is not None and all(
            np.array_equal(np.asarray(getattr(got, k)), e) for k, e in
            zip(('law_valid', 'law_logp', 'law_p1', 'law_count'), expected))
        seal._require('prior.d_tables', ok, 'D\'s law tables differ from those of the lineage K1 prior',
                      sha256=_law_tables_digest(got) if got is not None else None)
        seal._seal('prior.d_tables', lambda: c.belief_tables, _law_tables_digest)
        key = (L['source_hash'], __import__('pokezero.set_posterior_tables', fromlist=['k1_prior']).k1_prior)
        seal._seal('prior.w_slot', lambda: RER._K1_PRIORS.get(key), prior_sha256)
    seal._require('prior.registry', EDB._LAW_PRIORS.get(L['source_hash']) is None and c.law_prior is None,
                  'a literal law prior is registered for the lineage source (it replaces K1)')


def _check_witness_prior(seal, c):
    """Witness runs: the uniform literal prior (Fraction(1, n) per authored variant), recomputed here, must be the one
    D and W share (engine_device_belief registry and the readers' explicit prior)."""
    from gpu_engine import engine_device_belief as EDB
    from pokezero.randbat import canonical_gen3_randbat_species_id
    if c.law is None:
        seal._require('prior.witness', c.law_prior is None, 'a prior without the law')
        return
    prior = {}
    for key, universe in c.source.universes.items():
        n = len(universe.variants)
        prior[canonical_gen3_randbat_species_id(getattr(universe, 'species', key))] = tuple(Fraction(1, n)
                                                                                            for _ in range(n))
    digest = prior_sha256(prior)
    slot = EDB._LAW_PRIORS.get(c.source.metadata.source_hash)
    tables_ok = True
    if c.belief_tables is not None and getattr(c.belief_tables, 'law_valid', None) is not None:
        expected = EDB.law_source_tables(c.compiled_source, prior=prior)
        tables_ok = all(np.array_equal(np.asarray(getattr(c.belief_tables, k)), e) for k, e in
                        zip(('law_valid', 'law_logp', 'law_p1', 'law_count'), expected))
        seal._seal('prior.d_tables', lambda: c.belief_tables, _law_tables_digest)
    seal._require('prior.witness', c.law_prior is not None and prior_sha256(c.law_prior) == digest
                  and slot is c.law_prior and tables_ok,
                  f'the witness prior (W and D) is not the uniform literal prior ({digest})', sha256=digest)
    seal._seal('prior.witness_slot', lambda: EDB._LAW_PRIORS.get(c.source.metadata.source_hash), prior_sha256)


def _declared_keys():
    """Where the declared source could be registered in this process: (registry name, the dict, its keys naming the
    lineage's source hash)."""
    from gpu_engine import device_set_posterior as DSP, engine_device_belief as EDB
    from pokezero import recorded_encoder_runner as RER
    h = REGISTERED_LINEAGE['source_hash']
    return (('device_set_posterior._SOURCES', DSP._SOURCES, lambda k: k == h),
            ('engine_device_belief._LAW_PRIORS', EDB._LAW_PRIORS, lambda k: k == h),
            ('recorded_encoder_runner._K1_PRIORS', RER._K1_PRIORS, lambda k: isinstance(k, tuple) and k and k[0] == h))


def _check_isolation(seal, c):
    """Witness (custom-set) runs: the registries and caches the check seals belong to a process that never registered
    the declared source (its source, its K1 prior, a law prior under its hash). Sealed: a later registration refuses."""
    found = [name for name, registry, names_it in _declared_keys() if any(names_it(k) for k in list(registry))]
    seal._require('process.isolation', not found and c.source.metadata.source_hash != REGISTERED_LINEAGE['source_hash'],
                  f'the declared source is registered in this process: {found}', registries=[n for n, _, _ in _declared_keys()])
    for name, registry, names_it in _declared_keys():
        seal._seal(f'process.{name}', lambda registry=registry: registry,
                   lambda r, names_it=names_it: sorted(repr(k) for k in list(r) if names_it(k)))


def _check_actor(seal, c, reg):
    """Contract: the owning backend's contract binds the consumed source, vocabulary rows and size, and the catalog's
    law. Pairing: the actor archives per seat and the learner seats are the registered ones and the recipe's.
    Padding: row 0 is the padding row, the spare (OOV) band follows the rows, and the model's category size is the
    lineage's; the label axis is 1..64 per species (padded lanes beyond each species' count)."""
    v, k = c.vocabulary, c.contract
    rows = tokens_sha256(v.tokens)
    source_hash = c.source.metadata.source_hash
    seal._require('actor.contract', k.belief_set_source_hash == source_hash
                  and k.category_vocab_sha256 == rows and k.categorical_vocab_size == v.size
                  and k.set_posterior_law == c.law
                  and (c.mode != 'declared' or (source_hash == REGISTERED_LINEAGE['source_hash']
                                                and rows == REGISTERED_LINEAGE['category_vocabulary_sha256'])),
                  'the actor contract does not bind the consumed source / rows / size / law')
    b = c.bindings
    pairing = reg.get('actor', {})
    binding = binding_sha256(v.tokens, v.oov_buckets, v.aliases)
    problems = []
    if tuple(b.actor_archives) != tuple(pairing.get('archives', ())):
        problems.append(f'archives {tuple(b.actor_archives)} are not the registered pairing')
    if tuple(b.learner_sides) != tuple(c.recipe_learner_sides):
        problems.append(f'learner seats {tuple(b.learner_sides)} are not the recipe\'s')
    if not (b.category_sha256 == c.model_config.category_vocabulary_sha256 == binding):
        problems.append('the bindings / model category binding is not the consumed vocabulary\'s')
    if b.label_vocabulary is not c.labels_vocabulary:
        problems.append('the bindings hold another label vocabulary')
    # The actor model is keyed to the SAME vocabulary: its category embedding rows and label heads, read from the
    # LOADED archive's parameters (never the recipe). The forced actor (no model) must be registered as such.
    if c.actor_params is None:
        if pairing.get('forced') is not True:
            problems.append('no loaded actor archive, and the registration does not register the forced actor')
        actor = dict(forced=True)
    else:
        shapes = {name: tuple(np.shape(value)) for name, value in c.actor_params.items()}
        labels = c.labels_vocabulary
        wanted = {'category_embedding.weight': v.size,
                  'opponent_semantic_head.weight': len(labels.opponent_classes),
                  'hidden_species_head.weight': len(labels.species), 'hidden_variant_head.weight': 64}
        for name, rows in wanted.items():
            if name == 'category_embedding.weight' and name not in shapes:
                problems.append('the archive has no category embedding')
            elif name in shapes and shapes[name][0] != rows:
                problems.append(f'{name} has {shapes[name][0]} rows, the consumed objects {rows}')
        meta = c.actor_metadata or {}
        for key, value in (('category_vocabulary_sha256', binding), ('label_vocabulary_sha256', labels.sha256)):
            if key in meta and meta[key] != value:
                problems.append(f'the archive metadata {key} is not the consumed one')
        actor = dict(forced=False, category_rows=shapes.get('category_embedding.weight', (None,))[0])
    seal._require('actor.pairing', not problems, '; '.join(problems), archives=list(b.actor_archives),
                  learner_sides=list(b.learner_sides), **actor)
    counts = [n for _, n in c.labels_vocabulary.species_variants]
    seal._require('actor.padding', v.encode('') == 0 and getattr(v, '_oov_offset', None) == 1 + len(v.tokens)
                  and c.model_config.category_vocab_size == v.size == 1 + len(v.tokens) + v.oov_buckets
                  and (c.mode != 'declared' or v.size == REGISTERED_LINEAGE['category_vocab_size'])
                  and all(type(n) is int and 1 <= n <= 64 for n in counts),
                  f'category size {c.model_config.category_vocab_size} / {v.size}', category_rows=v.size,
                  label_species=len(counts))


# ------------------------------------------------------------------------------------------- registration authoring

def measure_registration(root, node_path, *, cluster, archives, forced=True, base=None):
    """A CANDIDATE runtime registration: the dex (one root per cluster; HEAD, compiled tree and content, equal on every
    cluster), Node v22.22.2 (one path per cluster; sha256 and build per architecture) and the actor pairing, measured
    here for ``cluster`` and this machine's architecture and merged into ``base`` (another cluster's measurement).
    It becomes evidence only once its file sha256 is registered (REGISTERED_REGISTRATION_SHA256)."""
    import platform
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
            raise ValueError(f'{cluster}: dex {key} {value} differs from the base registration\'s {document["dex"][key]}')
    if ident['version'] != NODE_VERSION:
        raise ValueError(f'Node {ident["version"]} is not {NODE_VERSION}')
    known = document['node']['arch'].get(arch)
    entry = dict(sha256=ident['sha256'], build_sha256=ident['build_sha256'], build=ident['build'])
    if known is not None and known != entry:
        raise ValueError(f'{cluster}: Node on {arch} differs from the base registration\'s')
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
