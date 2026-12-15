"""The compiled form of the replay rules, and admission of the catalogs that fold under them.

``compiled(rules)`` is generated from ``pokezero.replay_rules`` at import. There is one interned
CompiledRules per described revision, and no other constant. It is a static pytree node with no
leaves whose auxiliary data is the record itself. That puts the rule identity into every jit
specialisation that carries it: two revisions never share a trace, and a program that reads no field
lowers exactly as it did without it.

Admission has two entry points, one for each binding, and neither takes a revision:

* ``admit_world(catalog, contract)``: a wire tracker's catalog. The rules come from the authenticated
  contract.
* ``admit_engine(catalog)``: a device consumer that mirrors the engine's own battle.

Each one authenticates the catalog as the original compiled object. It then requires every alias of
the rules that the fold consumes (``RULE_PATHS`` for that catalog type) to be the one compiled
record, and returns an ``Admitted`` token. A public dispatch calls ``check`` on the token outside any
trace, on every call, including calls a compilation cache would serve. A cached executable is never
evidence of admission.
"""
from __future__ import annotations

import hashlib
import json
import weakref

import jax

from pokezero import replay_rules
from pokezero.replay_rules import ReplayRuleError, validated


_TOKEN = object()


class _Sealed(type):
    def __new__(mcls, name, bases, namespace, *, _token=None):
        if _token is not _TOKEN:
            raise TypeError(f'{name} cannot be subclassed or re-created')
        return super().__new__(mcls, name, bases, namespace)

    def __init__(cls, name, bases, namespace, *, _token=None):
        super().__init__(name, bases, namespace)

    def __call__(cls, *args, **kwargs):
        raise TypeError(f'{cls.__name__} has no public constructor')

    def __setattr__(cls, name, value):
        raise TypeError(f'the attributes of {cls.__name__} are fixed')

    def __delattr__(cls, name):
        raise TypeError(f'the attributes of {cls.__name__} are fixed')


def _no_subclass(cls, **kwargs):
    raise TypeError('sealed type')


def _fixed(self, *args):
    raise TypeError(f'{type(self).__name__} is immutable')


# ---- the compiled form ------------------------------------------------------------------------------

def _compiled_namespace():
    def __eq__(self, other):
        _own(self)
        return type(other) is CompiledRules and _own(other) is self

    def __hash__(self):
        return hash((CompiledRules, _own(self).digest))

    ns = dict(__module__=__name__, __qualname__='CompiledRules', __slots__=('_rules', '__weakref__'),
              __doc__='Static, hashable compiled replay rules; read fields by name inside a trace.',
              __init_subclass__=classmethod(_no_subclass), __eq__=__eq__, __ne__=lambda s, o: not __eq__(s, o),
              __hash__=__hash__, __repr__=lambda self: f'CompiledRules({_own(self).revision[:8]})',
              __setattr__=_fixed, __delattr__=_fixed,
              __reduce__=lambda self: (compiled_for_revision, (_own(self).revision,)),
              __copy__=lambda self: _own(self), __deepcopy__=lambda self, memo: _own(self),
              rules=property(lambda self: object.__getattribute__(_own(self), '_rules')),
              revision=property(lambda self: _own(self).rules.revision),
              digest=property(lambda self: _own(self).rules.digest))
    for name in replay_rules.FIELD_NAMES:
        ns[name] = property(lambda self, n=name: getattr(_own(self).rules, n))
    return ns


CompiledRules = _Sealed('CompiledRules', (), _compiled_namespace(), _token=_TOKEN)


def _make_compiled(rules):
    value = object.__new__(CompiledRules)
    object.__setattr__(value, '_rules', validated(rules))
    return value


_COMPILED = {revision: _make_compiled(replay_rules.described_rules(revision))
             for revision in replay_rules.DESCRIBED_REVISIONS}


def _own(value):
    """value itself if it is exactly one of the interned compiled records; otherwise refuse."""
    if type(value) is not CompiledRules:
        raise ReplayRuleError(f'compiled replay rules required, got {type(value).__name__}')
    try:
        rules = object.__getattribute__(value, '_rules')
    except AttributeError:
        raise ReplayRuleError('malformed compiled replay rules') from None
    if type(rules) is not replay_rules.ReplayRules or _COMPILED.get(validated(rules).revision) is not value:
        raise ReplayRuleError('compiled replay rules are not the registry\'s own')
    return value


def compiled(rules):
    """The compiled form generated from a registry record."""
    return _COMPILED[validated(rules).revision]


def compiled_for_revision(revision):
    return compiled(replay_rules.described_rules(revision))


def require_compiled(value):
    """For readers inside a trace: value must be exactly an interned compiled record."""
    return _own(value)


def _check_generated():
    if tuple(_COMPILED) != replay_rules.DESCRIBED_REVISIONS:
        raise ImportError('compiled replay rules must cover exactly the described revisions')
    for revision, value in _COMPILED.items():
        rules = replay_rules.described_rules(revision)
        if value.rules is not rules or value.digest != rules.digest:
            raise ImportError('compiled replay rules differ from the registry')
        for name in replay_rules.FIELD_NAMES:
            got, want = getattr(value, name), getattr(rules, name)
            if type(got) is not str or got != want or want != replay_rules.SPECS[name].values[revision]:
                raise ImportError(f'compiled replay rule {name!r} differs from the registry')


_check_generated()

# No leaves: the record itself is the auxiliary data, so it is part of the treedef (the jit key).
jax.tree_util.register_pytree_node(CompiledRules, lambda value: ((), _own(value)),
                                   lambda aux, _: _own(aux))


# ---- admission --------------------------------------------------------------------------------------

WORLD, ENGINE = 'world', 'engine'

# Catalog type -> (authenticator, every attribute path whose value the fold reads as its rules).
# A type is admitted only when it is registered here; until a catalog carries its rules, it is not.
_CATALOG_TYPES: dict = {}


def _register_catalog_type(catalog_type, authenticate, paths):
    """Called once, by the module that defines a catalog type, when that catalog carries its rules."""
    if (type(catalog_type) is not type or catalog_type in _CATALOG_TYPES or not callable(authenticate)
            or type(paths) is not tuple or not paths
            or any(type(p) is not tuple or not p or any(type(n) is not str for n in p) for p in paths)):
        raise ReplayRuleError('a catalog type registers once, with an authenticator and its rule paths')
    _CATALOG_TYPES[catalog_type] = (authenticate, paths)


def rule_paths(catalog_type) -> tuple:
    entry = _CATALOG_TYPES.get(catalog_type)
    return () if entry is None else entry[1]


def _authenticate(catalog):
    entry = _CATALOG_TYPES.get(type(catalog))
    if entry is None:
        raise ReplayRuleError(f'{type(catalog).__name__} does not carry replay rules; it cannot be admitted')
    authenticate, paths = entry
    authenticate(catalog)
    return paths


def _resolve(catalog, path):
    value = catalog
    for name in path:
        value = getattr(value, name)
    return value


def _require_aliases(catalog, paths, rules):
    for path in paths:
        if _resolve(catalog, path) is not rules:
            raise ReplayRuleError(f'catalog alias {".".join(path)} does not hold the admitted rules')


def _not_tracing():
    import jax.numpy as jnp
    if isinstance(jnp.zeros((), jnp.int32), jax.core.Tracer):
        raise ReplayRuleError('replay rule admission cannot run inside a trace')


def _admitted_namespace():
    ns = dict(__module__=__name__, __qualname__='Admitted', __slots__=('__weakref__',),
              __doc__='Proof that one catalog was admitted under one binding. Check it on every dispatch.',
              __init_subclass__=classmethod(_no_subclass),
              __eq__=lambda self, other: self is other, __hash__=object.__hash__,
              __setattr__=_fixed, __delattr__=_fixed,
              __reduce__=lambda self: _refuse_rebuild(), __reduce_ex__=lambda self, protocol: _refuse_rebuild(),
              __copy__=lambda self: self, __deepcopy__=lambda self, memo: self)
    return ns


def _refuse_rebuild():
    raise ReplayRuleError('an admission cannot be pickled or rebuilt')


Admitted = _Sealed('Admitted', (), _admitted_namespace(), _token=_TOKEN)

# token -> (weak reference to the catalog, compiled rules, binding); only _admit writes it.
_ADMISSIONS: 'weakref.WeakKeyDictionary' = weakref.WeakKeyDictionary()


def _admit(catalog, rules, binding):
    _not_tracing()
    paths = _authenticate(catalog)
    if not paths:
        raise ReplayRuleError('a catalog type without rule aliases cannot be admitted')
    _require_aliases(catalog, paths, rules)
    token = object.__new__(Admitted)
    _ADMISSIONS[token] = (weakref.ref(catalog), rules, binding)
    return token


def admit_world(catalog, contract):
    """Admit a wire tracker's catalog under the rules of its authenticated world contract."""
    return _admit(catalog, compiled(replay_rules.world_rules(contract)), WORLD)


def admit_engine(catalog):
    """Admit a device consumer's catalog under the engine's own rules."""
    return _admit(catalog, compiled(replay_rules.engine_rules()), ENGINE)


def check(token, catalog):
    """Re-authenticate an admission for one public dispatch, outside any trace, and return its rules.

    The catalog must be the very object admitted, still authentic and unmutated, with every rule
    alias still the admitted record. A forged, copied or foreign token is refused.
    """
    _not_tracing()
    if type(token) is not Admitted:
        raise ReplayRuleError('admission token required')
    entry = _ADMISSIONS.get(token)
    if entry is None:
        raise ReplayRuleError('admission token was not issued by admission')
    reference, rules, binding = entry
    if reference() is not catalog or catalog is None:
        raise ReplayRuleError('admission token belongs to another catalog')
    paths = _authenticate(catalog)
    _require_aliases(catalog, paths, rules)
    expected = compiled(replay_rules.engine_rules()) if binding == ENGINE else None
    if expected is not None and rules is not expected:
        raise ReplayRuleError('engine admission no longer matches the engine revision')
    return rules


def binding(token):
    entry = _ADMISSIONS.get(token) if type(token) is Admitted else None
    if entry is None:
        raise ReplayRuleError('admission token was not issued by admission')
    return entry[2]


def identity(token, catalog) -> dict:
    """The admission identity for executable selection and evidence: binding, revision and rule digest."""
    rules = check(token, catalog)
    return dict(binding=binding(token), revision=rules.revision, replay_rules_sha256=rules.digest)


def identity_key(token, catalog) -> str:
    text = json.dumps(identity(token, catalog), sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(text.encode()).hexdigest()
