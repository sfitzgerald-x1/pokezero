"""The effective binding of a DECLARED run: what every declared route compares with, established once from independent
authorities and handed on, never reassembled by each route from values its own caller supplied.

Undeclared runs never reach this module: their routes keep their original checks, byte for byte.

- ``verify_mechanics_checkout(runtime, contract)`` -> ``VerifiedCheckout``. The mechanics checkout ITSELF:
  - git on ``runtime['showdown']['root']``: HEAD equals the contract's Showdown revision (the registry by name, via
    ``ActorContract.for_set_source``), and no tracked file is modified;
  - the declared Node (bound by its digest) computes the compiled tree of its ``dist``, which equals the runtime's
    recorded digest;
  - the dex is loaded FRESH from the checkout (never the path-keyed cache), then git is checked again, and the dex's
    content digest is recorded. Every declared consumer takes its dex from this object.
- ``EffectiveBinding``: set source, mechanics revision, the verified checkout (revision, compiled tree, dex digest),
  category and label identities, the posterior law and the calculator commitment, as one frozen value. Routes compare
  with it instead of assembling their own subset.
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

import dataclasses
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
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
    return hashlib.sha256(json.dumps(dataclasses.asdict(dex), sort_keys=True, separators=(',', ':'),
                                     default=repr).encode()).hexdigest()


_SEAL = object()


@dataclass(frozen=True, eq=False)
class VerifiedCheckout:
    """A mechanics checkout verified by ``verify_mechanics_checkout`` (only it makes one: ``seal`` is module-private).
    ``check_checkout`` re-validates it at every use, including the dex's content against its recorded digest."""
    root: str
    revision: str
    compiled_tree_sha256: str
    dex: Any
    dex_sha256: str
    seal: Any = dataclasses.field(default=None, repr=False)

    def identity(self) -> dict[str, str]:
        check_checkout(self)
        return dict(revision=self.revision, compiled_tree_sha256=self.compiled_tree_sha256, dex_sha256=self.dex_sha256)


def check_checkout(checkout: Any, *, context: str = 'declared binding') -> VerifiedCheckout:
    """``checkout`` exactly as ``verify_mechanics_checkout`` made it: the exact class, the module's seal, well-formed
    identities, and its dex's content still hashing to the recorded digest."""
    if (type(checkout) is not VerifiedCheckout or object.__getattribute__(checkout, 'seal') is not _SEAL
            or type(checkout.root) is not str or not _hex(checkout.revision, 40)
            or not _hex(checkout.compiled_tree_sha256) or not _hex(checkout.dex_sha256)):
        raise _refuse(f'{context}: not a verified mechanics checkout')
    if dex_sha256(checkout.dex) != checkout.dex_sha256:
        raise _refuse(f'{context}: the verified checkout\'s dex was changed after its verification')
    return checkout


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
    show = runtime['showdown']
    worker._keys(show, ('root', 'commit', 'compiled_tree_sha256', 'node'))
    worker._absolute(show['root']); worker._digest(show['compiled_tree_sha256'])
    worker._record(show['node'], json_value=False)   # the declared Node, bound by its digest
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
        tree = json.loads(subprocess.check_output([show['node']['path'], '-e', code, str(script), str(Path(root) / 'dist')],
                                                  text=True, timeout=600))
        if type(tree) is not dict or type(tree.get('sha256')) is not str:
            raise _refuse(f'{context}: the compiled tree of the mechanics checkout could not be computed')
        return tree

    compiled = compiled_tree()
    if compiled['sha256'] != show['compiled_tree_sha256']:
        raise _refuse(f"{context}: the mechanics checkout's compiled tree is not the runtime's recorded one")
    dex = load_showdown_dex(root)   # fresh: never the path-keyed cache
    # git AND the compiled tree again after the load: HEAD and a clean status do not show that dist stayed unchanged
    if _git_state(root, context=context) != (head, dirty) or compiled_tree()['sha256'] != compiled['sha256']:
        raise _refuse(f'{context}: the mechanics checkout changed while its dex was loaded')
    return VerifiedCheckout(root, revision, compiled['sha256'], dex, dex_sha256(dex), _SEAL)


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
    check_checkout(checkout, context='calculator admission')
    if set_source is None:
        # A mechanics-only declaration: the effective default K1 tables, checked by CONTENT against the frozen
        # default (set_posterior_tables' K1_TABLES_SHA256, the champion source and K1 prior), not by embedded strings.
        k1 = _verified_default_k1(k1)
    tables, declared, meta = v5_layer.build(runtime_document, model_config, k1, rung=rung,
                                            set_posterior_law=set_posterior_law, set_source=set_source,
                                            dex=checkout.dex)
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


# ----------------------------------------------------------------------------------------------- the binding

@dataclass(frozen=True, eq=False)
class EffectiveBinding:
    """Everything a declared route compares with, from independent authorities (see the module docstring). Built only
    by ``effective_binding``; ``identity()`` is the canonical value two routes compare."""
    set_source: str | None
    mechanics_revision: str | None
    checkout: VerifiedCheckout
    category_binding: str
    category_vocab_size: int
    label_vocabulary_sha256: str
    set_posterior_law: int | None
    v5_calc_sha256: str | None
    seal: Any = dataclasses.field(default=None, repr=False)

    def identity(self) -> dict[str, Any]:
        check_binding(self)
        return dict(set_source=self.set_source, mechanics_revision=self.mechanics_revision,
                    checkout=VerifiedCheckout.identity(self.checkout),
                    category_binding=self.category_binding, category_vocab_size=self.category_vocab_size,
                    label_vocabulary_sha256=self.label_vocabulary_sha256, set_posterior_law=self.set_posterior_law,
                    v5_calc_sha256=self.v5_calc_sha256)


def check_binding(binding: Any, *, context: str = 'declared binding') -> EffectiveBinding:
    if type(binding) is not EffectiveBinding or object.__getattribute__(binding, 'seal') is not _SEAL:
        raise _refuse(f'{context}: not an effective binding')
    check_checkout(binding.checkout, context=context)
    _validate_binding_fields(binding.set_source, binding.mechanics_revision, binding.category_binding,
                             binding.category_vocab_size, binding.label_vocabulary_sha256, binding.set_posterior_law,
                             binding.v5_calc_sha256, checkout=binding.checkout, context=context)
    return binding


def _validate_binding_fields(set_source, mechanics_revision, binding_sha, size, label_sha, law, v5_calc_sha256,
                             *, checkout, context):
    from . import set_source as declared_source, mechanics_revision as declared_mechanics
    from .live_protocol_actor import ActorContract
    from .posterior_law_flag import check as check_law
    name = declared_source.check(set_source, context=context)
    revision = declared_mechanics.check(mechanics_revision, context=context)
    if name is None and revision is None:
        raise _refuse(f'{context}: an effective binding is for a declared run only')
    declared_mechanics.require_supported(name, revision, context=context)
    contract = ActorContract.for_set_source(name, revision)
    if checkout.revision != contract.showdown_revision:
        raise _refuse(f'{context}: the verified checkout is not at the run\'s Showdown revision')
    if name is not None:
        record = declared_source.lineage(name)
        if (binding_sha, size, label_sha) != (record.category_vocabulary_binding, record.category_vocab_size,
                                              record.label_vocabulary_sha256):
            raise _refuse(f"{context}: the vocabularies are not set source '{name}''s lineage's")
    if not (_hex(binding_sha) and _hex(label_sha) and type(size) is int and size > 0):
        raise _refuse(f'{context}: category and label identities are exact sha256 hex strs and a positive int size')
    check_law(law, context=context)
    if v5_calc_sha256 is not None and not _hex(v5_calc_sha256):
        raise _refuse(f'{context}: v5_calc_sha256 is a sha256 hex str or absent')


def effective_binding(plan: Any, checkout: VerifiedCheckout, *, context: str = 'declared run') -> EffectiveBinding:
    """The effective binding of a DECLARED plan (admitted against the registries by name) and its verified checkout."""
    check_checkout(checkout, context=context)
    model = plan.model
    values = (getattr(plan, 'set_source', None), getattr(plan, 'mechanics_revision', None),
              model.category_vocabulary_sha256, model.category_vocab_size, model.label_vocabulary.sha256,
              getattr(plan, 'set_posterior_law', None), getattr(plan, 'v5_calc_sha256', None))
    _validate_binding_fields(*values, checkout=checkout, context=context)
    return EffectiveBinding(*values[:2], checkout, *values[2:], _SEAL)
