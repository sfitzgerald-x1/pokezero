"""The verified authorities of a DECLARED run: what every declared route compares with, established once from independent
authorities and handed on, never reassembled by each route from values its own caller supplied.

Undeclared runs never reach this module: their routes keep their original checks, byte for byte.

- ``verify_mechanics_checkout(runtime, contract)`` -> ``VerifiedCheckout``. The mechanics checkout ITSELF:
  - git on ``runtime['showdown']['root']``: HEAD equals the contract's Showdown revision (the registry by name, via
    ``ActorContract.for_set_source``), and no tracked file is modified;
  - the declared Node executable (its realpath, its bytes equal to the runtime's recorded digest) computes the
    compiled tree of its ``dist``, which equals the runtime's recorded digest;
  - the dex is loaded FRESH from the checkout (never the path-keyed cache) by that same Node executable, then git, the
    compiled tree and the executable's bytes are checked again;
  - the verifier records what it verified, and its own copy of the dex, in a module-private table keyed by the
    returned object's identity. ``check_checkout`` compares an object with that record only, and every declared
    consumer takes its dex from ``checked_dex`` (a fresh copy of the verifier's), never from the object.
- ``admit_calculator(...)``: the v5 calculator compiled ONCE, at run admission, from verified inputs only (K1 tables
  checked by content against the lineage, the runtime vocabulary, the model config, the verified dex). Returns its
  dense tables, its layer declaration and the commitment ``v5_calc_sha256`` = sha256 of the canonical layer declaration
  (which carries ``tables_sha256`` over every dense array the inference path reads). The run declaration binds the
  commitment beforehand (``Plan.v5_calc_sha256``); admission recompiles and compares, so a value copied from an
  archive is never trusted: it either equals what the verified inputs compile to, or the run refuses.
- ``check_calculator(tables, layer_declaration, expected_v5_calc_sha256)``: every later reader (trainer creation,
  checkpoint save and restore, export, archive load) compares the tables and declaration it holds with the RUN's
  commitment, never with the artifact's own.
"""
from __future__ import annotations

import copy
from collections.abc import Mapping
import dataclasses
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading
from typing import Any


class DeclaredBindingError(ValueError):
    """Every refusal of this module."""


def _refuse(message: str) -> DeclaredBindingError:
    return DeclaredBindingError(message)


def _sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _hex(value: Any, size: int = 64) -> bool:
    return type(value) is str and len(value) == size and all(c in '0123456789abcdef' for c in value)


# ----------------------------------------------------------------------------------------------------- the checkout

def dex_sha256(dex: Any) -> str:
    """The content digest of a loaded dex: every move, species and type-chart entry, canonical JSON."""
    from .dex import ShowdownDex
    if type(dex) is not ShowdownDex:
        raise _refuse(f'declared binding: a dex is exactly a ShowdownDex, not {type(dex).__name__}')
    return hashlib.sha256(json.dumps(_canonical(dex), sort_keys=True, separators=(',', ':'),
                                     default=repr).encode()).hexdigest()


def _canonical(value: Any) -> Any:
    """``value`` as plain JSON-able data, read field by field and never copied: a dataclass as the dict of its fields, any
    Mapping (a serving catalog's frozen ``MappingProxyType`` included) as a dict, a list or tuple as a list. So a dex and
    the same dex frozen by ``v4_encoder.compile_encoder`` have ONE digest, and it is the digest ``dataclasses.asdict``
    gave for an unfrozen dex (which cannot copy a mappingproxy)."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {field.name: _canonical(getattr(value, field.name)) for field in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {key: _canonical(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical(item) for item in value]
    return value


@dataclass(frozen=True, eq=False)
class VerifiedCheckout:
    """A mechanics checkout verified by ``verify_mechanics_checkout``. The object carries no authority of its own: the
    verifier keeps, in a module-private table keyed by the object's identity, its own record of what it verified (root,
    revision, compiled tree, Node executable and digest, dex digest) and its own copy of the dex. ``check_checkout``
    compares the object with THAT record at every use, and consumers take the dex from ``checked_dex``, a fresh copy of
    the verifier's, never from ``dex`` here. A copy, a ``dataclasses.replace``, a hand-built instance or an object changed
    in place is refused."""
    root: str
    revision: str
    compiled_tree_sha256: str
    node_path: str
    node_sha256: str
    dex: Any
    dex_sha256: str

    def identity(self) -> dict[str, str]:
        record = _record_of(self, context='declared binding')
        return dict(revision=record.revision, compiled_tree_sha256=record.compiled_tree_sha256,
                    dex_sha256=record.dex_sha256)


@dataclass(frozen=True, eq=False)
class _Verified:
    """The verifier's own record of one checkout it verified. Never handed out."""
    checkout: VerifiedCheckout   # the object itself: held, so its identity is never reused by another object
    root: str
    revision: str
    compiled_tree_sha256: str
    node_path: str
    node_sha256: str
    dex_sha256: str
    dex: Any   # the verifier's private deep copy of the dex it loaded
    node_stat: tuple   # the executable's file identity when its bytes were last hashed (device, inode, size, times)


_CHECKOUT_FIELDS = ('root', 'revision', 'compiled_tree_sha256', 'node_path', 'node_sha256', 'dex_sha256')
_VERIFIED: dict[int, _Verified] = {}
_VERIFIED_LOCK = threading.Lock()


def _record_of(checkout: Any, *, context: str) -> _Verified:
    """The verifier's record of ``checkout``, after comparing the object with it field by field (exact types first),
    its dex's content with the RECORD's digest, and the Node executable's bytes with the record's digest."""
    if type(checkout) is not VerifiedCheckout:
        raise _refuse(f'{context}: not a verified mechanics checkout (a {type(checkout).__name__}, not an object '
                      f'verify_mechanics_checkout returned)')
    with _VERIFIED_LOCK:
        record = _VERIFIED.get(id(checkout))
    if record is None or record.checkout is not checkout:
        raise _refuse(f'{context}: not a verified mechanics checkout (verify_mechanics_checkout returned no such object: '
                      f'a copy, a replace() or a hand-built instance is not verified)')
    for name in _CHECKOUT_FIELDS:
        held, verified = object.__getattribute__(checkout, name), getattr(record, name)
        if type(held) is not str:
            raise _refuse(f"{context}: the verified checkout's {name} is a {type(held).__name__}, not the verifier's str")
        if held != verified:
            raise _refuse(f"{context}: the verified checkout's {name} is {held!r}, not the verifier's {verified!r}")
    if dex_sha256(object.__getattribute__(checkout, 'dex')) != record.dex_sha256:
        raise _refuse(f'{context}: the verified checkout\'s dex was changed after its verification (its content no '
                      f'longer hashes to the verifier\'s digest)')
    # The executable's file identity (no read): a replaced or rewritten file refuses at every use. Its BYTES are
    # re-hashed where it is about to run (checked_node) and around the verifier's own Node steps.
    if _node_stat(record.node_path, context=context, when='since the checkout was verified') != record.node_stat:
        raise _refuse(f'{context}: the declared Node executable changed since the checkout was verified ('
                      f'{record.node_path} was replaced or rewritten: its file identity is not the verified one)')
    return record


def check_checkout(checkout: Any, *, context: str = 'declared binding') -> VerifiedCheckout:
    """``checkout`` exactly as ``verify_mechanics_checkout`` returned it: the exact class, the very object the verifier
    recorded, every field equal to the verifier's record, its dex's content hashing to the record's digest, and the
    declared Node executable's bytes still the record's."""
    _record_of(checkout, context=context)
    return checkout


def checked_dex(checkout: Any, *, context: str = 'declared binding') -> Any:
    """The verified dex for a consumer: a fresh deep copy of the VERIFIER's own copy, after ``check_checkout``. A
    consumer never reads ``checkout.dex``, and what it does with its copy changes nothing the verifier holds."""
    return copy.deepcopy(_record_of(checkout, context=context).dex)


def check_association(checkout: Any, runtime: Any, *, context: str) -> VerifiedCheckout:
    """``checkout`` after ``check_checkout``, and the RUNTIME document's own mechanics checkout: its root (resolved),
    commit, compiled tree, and Node executable (resolved path and digest) equal the verifier's record, exact types
    first. A checkout verified for one runtime is never consumed for another."""
    record = _record_of(checkout, context=context)
    show = runtime.get('showdown') if type(runtime) is dict else None
    node = show.get('node') if type(show) is dict else None
    if (type(show) is not dict or type(node) is not dict or type(show.get('root')) is not str
            or not _hex(show.get('commit'), 40) or not _hex(show.get('compiled_tree_sha256'))
            or type(node.get('path')) is not str or not _hex(node.get('sha256'))):
        raise _refuse(f'{context}: the runtime document does not record its mechanics checkout exactly')
    try:
        root, node_path = str(Path(show['root']).resolve(strict=True)), str(Path(node['path']).resolve(strict=True))
    except OSError as error:
        raise _refuse(f"{context}: the runtime's mechanics checkout or Node executable cannot be resolved "
                      f'({type(error).__name__})') from None
    runtime_side = dict(root=root, revision=show['commit'], compiled_tree_sha256=show['compiled_tree_sha256'],
                        node_path=node_path, node_sha256=node['sha256'])
    for name, value in runtime_side.items():
        if value != getattr(record, name):
            raise _refuse(f"{context}: the verified checkout is not this runtime's mechanics checkout (its {name} is "
                          f"{getattr(record, name)!r}, the runtime's is {value!r})")
    return checkout


def checked_node(checkout: Any, *, context: str = 'declared binding') -> str:
    """The verified Node executable for a consumer's own Node steps: the VERIFIER's recorded realpath, after
    ``check_checkout`` and a re-hash of the executable's bytes against the record (it is about to run)."""
    record = _record_of(checkout, context=context)
    _check_node(record.node_path, record.node_sha256, context=context, when='since the checkout was verified')
    return record.node_path


def _node_stat(path: str, *, context: str, when: str) -> tuple:
    try:
        stat = os.stat(path)
    except OSError as error:
        raise _refuse(f'{context}: the declared Node executable {path} cannot be read {when} '
                      f'({type(error).__name__})') from None
    return (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)


def _check_node(path: str, expected_sha256: str, *, context: str, when: str) -> None:
    from . import v5_worker as worker
    try:
        real = str(Path(path).resolve(strict=True))
        digest = worker._file_sha(real)
    except OSError as error:
        raise _refuse(f'{context}: the declared Node executable {path} cannot be read {when} '
                      f'({type(error).__name__})') from None
    if real != path or digest != expected_sha256:
        raise _refuse(f'{context}: the declared Node executable changed {when} ({real} with sha256 {digest}, not the '
                      f'verified {path} with sha256 {expected_sha256})')


def _declared_node(record: Any, *, context: str) -> tuple[str, str]:
    """(realpath, sha256) of the runtime's declared Node executable, after checking its bytes against the runtime
    document's record. Every Node run of the verifier, the dex load included, uses this one path."""
    from . import v5_worker as worker
    worker._keys(record, ('path', 'sha256'))
    worker._absolute(record['path'])
    worker._digest(record['sha256'])
    try:
        real = str(Path(record['path']).resolve(strict=True))
        digest = worker._file_sha(real)
    except OSError as error:
        raise _refuse(f"{context}: the declared Node executable {record['path']} cannot be read "
                      f'({type(error).__name__})') from None
    if digest != record['sha256']:
        raise _refuse(f"{context}: the declared Node executable {real} has sha256 {digest}, not the runtime's recorded "
                      f"{record['sha256']}")
    return real, digest


def _git(root: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run(['git', '-C', root, *args], capture_output=True, text=True, timeout=300)


def _git_state(root: str, *, context: str) -> tuple[str, str]:
    head, status = _git(root, 'rev-parse', 'HEAD'), _git(root, 'status', '--porcelain', '--untracked-files=no')
    if head.returncode != 0 or status.returncode != 0:
        raise _refuse(f'{context}: the mechanics checkout {root!r} is not a readable git checkout')
    return head.stdout.strip(), status.stdout


def verify_mechanics_checkout(runtime: Any, contract: Any, *, context: str = 'runtime') -> VerifiedCheckout:
    """The mechanics checkout itself, against the contract's revision (the registry by name), git and Node; see the
    module docstring. For every DECLARED route, and the engine-side guard's lanes."""
    from . import v5_worker as worker
    from .dex import load_showdown_dex
    from .live_protocol_actor import ActorContract
    ActorContract.require_set_source_fields(contract)   # exactly an ActorContract, every field re-validated
    if type(runtime) is not dict:
        raise _refuse(f'{context}: a runtime document is exactly a dict, not {type(runtime).__name__}')
    show = runtime['showdown']
    worker._keys(show, ('root', 'commit', 'compiled_tree_sha256', 'node'))
    worker._absolute(show['root']); worker._digest(show['compiled_tree_sha256'])
    if not _hex(show['commit'], 40):
        raise _refuse(f"{context}: the runtime's recorded Showdown commit is not a 40-character lowercase hex str")
    # The declared Node, bound by its digest: its realpath runs the compiled-tree hash AND the dex load.
    node, node_sha256 = _declared_node(show['node'], context=context)
    root = str(Path(show['root']).resolve(strict=True))
    revision = contract.showdown_revision
    head, dirty = _git_state(root, context=context)
    if head != revision or show['commit'] != revision:
        raise _refuse(f"{context}: the mechanics checkout is at {head!r} (the runtime records {show['commit']!r}), but the "
                      f"run is built on Showdown revision {revision}")
    if dirty:
        raise _refuse(f'{context}: the mechanics checkout at {head} has modified tracked files')
    script = Path(__file__).resolve().parents[2] / 'gpu_engine' / 'gender_policy.cjs'
    code = "const p=require(process.argv[1]); console.log(JSON.stringify(p.compiledTree(process.argv[2])));"

    def compiled_tree():
        tree = json.loads(subprocess.check_output([node, '-e', code, str(script), str(Path(root) / 'dist')],
                                                  text=True, timeout=600))
        if type(tree) is not dict or type(tree.get('sha256')) is not str:
            raise _refuse(f'{context}: the compiled tree of the mechanics checkout could not be computed')
        return tree

    compiled = compiled_tree()
    if compiled['sha256'] != show['compiled_tree_sha256']:
        raise _refuse(f"{context}: the mechanics checkout's compiled tree is not the runtime's recorded one")
    dex = load_showdown_dex(root, node=node)   # fresh (never the path-keyed cache), by the verified Node
    # git, the compiled tree AND the Node executable again after the load: HEAD and a clean status do not show that
    # dist stayed unchanged, and the digest checked before the load does not show the executable that ran it
    if _git_state(root, context=context) != (head, dirty) or compiled_tree()['sha256'] != compiled['sha256']:
        raise _refuse(f'{context}: the mechanics checkout changed while its dex was loaded')
    node_stat = _node_stat(node, context=context, when='while the dex was loaded')
    _check_node(node, node_sha256, context=context, when='while the dex was loaded')
    if _node_stat(node, context=context, when='while the dex was loaded') != node_stat:
        raise _refuse(f'{context}: the declared Node executable changed while it was hashed')
    digest = dex_sha256(dex)
    private = copy.deepcopy(dex)
    checkout = VerifiedCheckout(root, revision, compiled['sha256'], node, node_sha256, dex, digest)
    with _VERIFIED_LOCK:
        _VERIFIED[id(checkout)] = _Verified(checkout, root, revision, compiled['sha256'], node, node_sha256, digest,
                                            private, node_stat)
    return checkout


# ------------------------------------------------------------------------------------------------- the calculator

def calculator_commitment(layer_declaration: Any) -> str:
    """``v5_calc_sha256``: sha256 of the canonical v5 calculator layer declaration (``v5_calc_model.declaration``), which
    carries the calculator version, normalisation, rung, law, K1 identity, Showdown commit, width, blocks and
    ``tables_sha256`` over every dense array."""
    if type(layer_declaration) is not dict:
        raise _refuse('declared binding: a calculator layer declaration is a dict')
    return _sha(layer_declaration)


def admit_calculator(runtime_document: Any, model_config: Any, k1: Any, *, set_source: Any, mechanics_revision: Any,
                     checkout: VerifiedCheckout, rung: Any = None, set_posterior_law: Any = None):
    """(tables, layer declaration, meta, v5_calc_sha256): the v5 calculator compiled once from verified inputs for a
    declared run. The launch owner's script and run admission call THIS function; admission then compares the
    commitment with the run declaration's ``v5_calc_sha256``."""
    from . import v5_calc_model as v5_layer
    check_association(checkout, runtime_document, context='calculator admission')
    if set_source is None:
        # A mechanics-only declaration: the effective default K1 tables, checked by CONTENT against the frozen
        # default (set_posterior_tables' K1_TABLES_SHA256, the champion source and K1 prior), not by embedded strings.
        k1 = _verified_default_k1(k1)
    tables, declared, meta = v5_layer.build(runtime_document, model_config, k1, rung=rung,
                                            set_posterior_law=set_posterior_law, set_source=set_source,
                                            dex=checked_dex(checkout, context='calculator admission'))
    if declared['source']['showdown'] != checkout.revision:
        raise _refuse('calculator admission: the calculator was built on another Showdown revision than the verified checkout')
    layer = v5_layer.declaration(declared, width=model_config.width)
    return tables, layer, meta, calculator_commitment(layer)


def _verified_default_k1(k1: Any) -> dict:
    from . import set_source as declared_source
    from .live_protocol_actor import ActorContract
    from .set_posterior_tables import K1_PRIOR_SHA256, K1_TABLES_SHA256
    payload = declared_source._plain(k1) if declared_source._mapping(k1) else None
    if type(payload) is not dict or type(payload.get('species')) is not dict or not payload['species']:
        raise _refuse('calculator admission: the default K1 class tables are not a complete payload')
    content = {key: value for key, value in payload.items() if key != 'sha256'}
    recomputed = hashlib.sha256(json.dumps(content, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if (recomputed != K1_TABLES_SHA256 or payload.get('sha256') != K1_TABLES_SHA256
            or payload.get('source_hash') != ActorContract.champion().belief_set_source_hash
            or payload.get('prior_sha256') != K1_PRIOR_SHA256):
        raise _refuse('calculator admission: the K1 class tables are not the frozen default tables by content')
    return json.loads(json.dumps(payload))


def check_calculator(tables: Any, layer_declaration: Any, expected_v5_calc_sha256: Any, *, context: str) -> None:
    """The tables and layer declaration a reader holds, against the RUN's commitment (never the artifact's own): the
    tables hash to the declaration's ``tables_sha256``, and the declaration hashes to ``expected_v5_calc_sha256``."""
    from . import v5_calc_classes as vcl
    if not _hex(expected_v5_calc_sha256):
        raise _refuse(f'{context}: a declared run\'s calculator needs the run\'s v5_calc_sha256; none was given')
    calc = layer_declaration.get('calc') if type(layer_declaration) is dict else None
    if type(calc) is not dict or vcl.tables_sha256(tables) != calc.get('tables_sha256'):
        raise _refuse(f'{context}: the calculator tables do not hash to their declaration')
    if calculator_commitment(layer_declaration) != expected_v5_calc_sha256:
        raise _refuse(f'{context}: the calculator is not the run\'s committed one (v5_calc_sha256 differs)')
    _check_held_column(tables, calc, context=context)


def _check_held_column(tables: Any, calc: dict, *, context: str) -> None:
    """The effective law column of the calculator's tables: a layer built under a law declares the held-item column
    and its tables carry ``law.held`` of exactly that length (the traced consumer reads the column from the array's
    shape); a layer built without a law carries neither."""
    from . import v5_calc as v5
    k1 = calc.get('k1')
    if type(k1) is not dict or type(tables) is not dict:
        raise _refuse(f'{context}: the calculator declaration carries no K1 entry')
    law = k1.get('law')
    if law is not None and type(law) is not int:
        raise _refuse(f"{context}: the calculator's K1 law entry is malformed")
    carried = tables.get(v5.LAW_HELD_KEY)
    if law is not None and v5.HELD_ITEM_COLUMN is not None:
        column = k1.get('held_column')
        if (type(column) is not int or column != v5.HELD_ITEM_COLUMN or carried is None
                or tuple(getattr(carried, 'shape', ())) != (v5.HELD_ITEM_COLUMN + 1,)):
            raise _refuse(f"{context}: a calculator built under set-posterior law {law} carries the held-item column "
                          f'{v5.HELD_ITEM_COLUMN} in its declaration and its tables')
    elif carried is not None or 'held_column' in k1:
        raise _refuse(f'{context}: a calculator built without a set-posterior law carries no held-item column')


def check_calculator_inputs(layer_declaration: Any, *, set_posterior_law: Any, set_source: Any, mechanics_revision: Any,
                            context: str) -> None:
    """What a calculator layer was BUILT from (its declaration's ``calc``: the K1 entry and the Showdown revision)
    against the run's own declarations, independently of any commitment: the K1 tables' digest, prior and source hash
    are the run's set source's (the lineage's, or the frozen defaults); the law version and hash are the run's law,
    recomputed from its version and set source; the Showdown revision is the run's mechanics (the champion's when
    none is declared). A layer that matches some commitment but was built under other inputs (another law changes the
    held-item column) is refused."""
    from . import set_source as declared_source, mechanics_revision as declared_mechanics
    from .posterior_law_flag import check as check_law, run_declaration as law_of
    calc = layer_declaration.get('calc') if type(layer_declaration) is dict else None
    k1 = calc.get('k1') if type(calc) is dict else None
    source = calc.get('source') if type(calc) is dict else None
    if type(k1) is not dict or type(source) is not dict:
        raise _refuse(f'{context}: the calculator declaration carries no K1 entry or source')
    name = declared_source.check(set_source, context=context)
    revision = declared_mechanics.check(mechanics_revision, context=context)
    if name is None:
        from .live_protocol_actor import ActorContract
        from .set_posterior_tables import K1_PRIOR_SHA256, K1_TABLES_SHA256
        expected_k1 = (K1_TABLES_SHA256, K1_PRIOR_SHA256, ActorContract.champion().belief_set_source_hash)
    else:
        record = declared_source.lineage(name)
        expected_k1 = (record.k1_tables_sha256, record.k1_prior_sha256, record.source_hash)
    found_k1 = (k1.get('sha256'), k1.get('prior_sha256'), k1.get('source_hash'))
    if any(type(value) is not str for value in found_k1) or found_k1 != expected_k1:
        raise _refuse(f"{context}: the calculator's K1 tables are not the run's set source's")
    showdown = source.get('showdown')
    expected_showdown = declared_mechanics.champion_revision() if revision is None else revision
    if type(showdown) is not str or showdown != expected_showdown:
        raise _refuse(f"{context}: the calculator was built on Showdown {showdown!r}, not the run's mechanics "
                      f"{expected_showdown!r}")
    version, law_hash = law_of(check_law(set_posterior_law), set_source)
    built, built_hash = k1.get('law'), k1.get('law_sha256')
    if (built is not None and type(built) is not int) or (built_hash is not None and type(built_hash) is not str):
        raise _refuse(f"{context}: the calculator's K1 law entry is malformed")
    if built != version or built_hash != law_hash:
        raise _refuse(f"{context}: the calculator was built under set-posterior law {built!r} ({built_hash!r}), not the "
                      f"run's {version!r} ({law_hash!r})")
