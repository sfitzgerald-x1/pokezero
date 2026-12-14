"""What the Python view's constructor PRODUCED, hashed for the parity run record (`p_constructed` in run.json).

Every value is read from the live objects a constructed PythonOwner consumes (its LocalShowdownEnv), never from the
configuration that asked for them, and hashed with the shared canonical digest (gpu_engine.a2_digest), so the wire
reader's `w_constructed` and this record compare name by name. Names that do not apply to the Python reader are
recorded as null, never omitted.

- reader_tables: the belief set source the env reads (`env._belief_set_source`), lowered;
- vocabulary_rows / vocabulary_aliases: the category vocabulary's rows ({tokens, extension or None}) and aliases;
- lineage_label: the set source's registered lineage name (set_source.LINEAGES, matched by source hash), else its hash;
- pressure_species: own_moves.pressure_species(source), the always-Pressure membership;
- masks: the env's resolved observation feature masks;
- belief_constants: the belief ledger module's constant tables;
- cb_whitelist: the Choice Band whitelist cache entry the env reads (its actual key, its source hash, its content);
- vocabulary_binding: {verdict, binding_sha256, lineage_binding_sha256}, verified against the lineage's registered
  binding (REFUSE_VOCABULARY_BINDING on any mismatch or an unregistered lineage);
- dex_root: the dex the env ACTUALLY read, captured where it is consumed (every load_showdown_dex_cached call the
  env makes while this owner runs): path, the checkout's git HEAD, a compiled-tree digest, the Node binary and its
  sha256; REFUSE_DEX_ROOT unless every consumed dex is the registered December checkout.
"""
import contextvars
import hashlib
import os
from pathlib import Path
import shutil
import sys
import threading

NAMES = ('reader_tables', 'catalog', 'adapter', 'hostfold_law', 'tail', 'vocabulary_rows', 'vocabulary_aliases',
         'lineage_label', 'pressure_species', 'masks', 'belief_constants', 'cb_whitelist')
SCHEMA = 'pokezero.a2.p_constructed.v1'

_CURRENT = contextvars.ContextVar('a2_python_owner', default=None)
_RECORDS = {}           # id(owner) -> [consumption record]
_LOCK = threading.Lock()
_TREE_DIGESTS = {}


# -- dex consumption ---------------------------------------------------------------------------------------------
def install_dex_probe():
    """Record every dex the Python reader's env consumes: wrap local_showdown's load_showdown_dex_cached reference
    (the call sites the env uses) with a recorder that returns the very same object. Idempotent; the original is kept
    as `__wrapped__`."""
    from pokezero import local_showdown as ls
    current = ls.load_showdown_dex_cached
    if getattr(current, '_a2_dex_probe', False):
        return current
    original = current

    def probe(showdown_root, *args, **kwargs):
        dex = original(showdown_root, *args, **kwargs)
        owner = _CURRENT.get()
        if owner is not None:
            frame = sys._getframe(1)
            record = dict(site='%s:%d' % (frame.f_code.co_name, frame.f_lineno), key=str(showdown_root),
                          resolved=str(Path(showdown_root).expanduser().resolve()), id=id(dex))
            with _LOCK:
                _RECORDS.setdefault(owner, []).append(record)
        return dex
    probe._a2_dex_probe = True
    probe.__wrapped__ = original
    ls.load_showdown_dex_cached = probe
    return probe


def instrument_env(owner):
    """Declared readers take their dex through the env's own `_mechanics_dex(root)` seam (the verified checkout's
    checked copy) instead of the module cache; record those reads too, on this env only. Absent seam: nothing to do."""
    env = getattr(owner.backend, 'env', None)
    seam = getattr(env, '_mechanics_dex', None)
    if seam is None or getattr(seam, '_a2_dex_probe', False):
        return
    key = id(owner)

    def probe(root, *args, **kwargs):
        dex = seam(root, *args, **kwargs)
        frame = sys._getframe(1)
        with _LOCK:
            _RECORDS.setdefault(key, []).append(dict(site='%s:%d' % (frame.f_code.co_name, frame.f_lineno),
                                                     key=str(root), resolved=str(Path(root).expanduser().resolve()),
                                                     id=id(dex), seam='_mechanics_dex'))
        return dex
    probe._a2_dex_probe = True
    probe.__wrapped__ = seam
    env._mechanics_dex = probe


class consuming:
    """Context: dex reads inside it are attributed to `owner`."""
    def __init__(self, owner):
        self.key = id(owner)

    def __enter__(self):
        self.token = _CURRENT.set(self.key)

    def __exit__(self, *exc):
        _CURRENT.reset(self.token)


def dex_consumption(owner):
    """[(site, key, resolved, id)] of every dex the owner's env consumed, in order."""
    with _LOCK:
        return [dict(r) for r in _RECORDS.get(id(owner), ())]


def _git_dirs(root):
    """(the checkout's git directory, its common directory): a plain checkout's .git directory, or a worktree's
    `gitdir:` pointer file and the `commondir` it names."""
    dot = Path(root) / '.git'
    if dot.is_dir():
        return dot, dot
    if not dot.is_file():
        return None, None
    text = dot.read_text().strip()
    if not text.startswith('gitdir: '):
        return None, None
    gitdir = Path(text[8:])
    if not gitdir.is_absolute():
        gitdir = (Path(root) / gitdir).resolve()
    common = gitdir
    pointer = gitdir / 'commondir'
    if pointer.is_file():
        common = Path(pointer.read_text().strip())
        if not common.is_absolute():
            common = (gitdir / common).resolve()
    return gitdir, common


def _git_head(root):
    """The checkout's HEAD commit, read from git metadata (no git process): a detached HEAD, or the ref it names, in the
    git directory, the common directory or their packed refs."""
    gitdir, common = _git_dirs(root)
    if gitdir is None or not (gitdir / 'HEAD').is_file():
        return None
    text = (gitdir / 'HEAD').read_text().strip()
    if not text.startswith('ref: '):
        return text
    ref = text[5:]
    for base in (gitdir, common):
        if (base / ref).is_file():
            return (base / ref).read_text().strip()
    for base in (gitdir, common):
        packed = base / 'packed-refs'
        if packed.is_file():
            for line in packed.read_text().splitlines():
                if line.endswith(' ' + ref):
                    return line.split()[0]
    return None


def compiled_tree_sha256(root):
    """sha256 over the sorted (relative path, file sha256) pairs of every file under the checkout's dist/ (the
    compiled tree the dex loader reads). Cached per resolved root."""
    root = Path(root).resolve()
    if root in _TREE_DIGESTS:
        return _TREE_DIGESTS[root]
    dist = root / 'dist'
    if not dist.is_dir():
        return None
    h = hashlib.sha256()
    for path in sorted(p for p in dist.rglob('*') if p.is_file()):
        h.update(path.relative_to(root).as_posix().encode() + b'\0')
        h.update(hashlib.sha256(path.read_bytes()).hexdigest().encode() + b'\n')
    _TREE_DIGESTS[root] = h.hexdigest()
    return _TREE_DIGESTS[root]


def _node(env):
    name = getattr(env.config, 'node_binary', None) or 'node'
    path = shutil.which(str(name)) or (str(name) if Path(str(name)).is_file() else None)
    if path is None:
        return None, None
    path = str(Path(path).resolve())
    return path, hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dex_root(owner, registered_root=None, registered_head=None):
    """The dex root(s) the owner's env consumed, with the verdict: 'ok', or 'REFUSE_DEX_ROOT' when a consumed root is not
    the registered checkout (path and git HEAD), or when nothing was consumed."""
    if registered_head is None:
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        registered_head = ENGINE_MECHANICS_REVISION
    records = dex_consumption(owner)
    node_path, node_sha = _node(owner.backend.env)
    roots = []
    for resolved in sorted({r['resolved'] for r in records}):
        roots.append(dict(path=resolved, head=_git_head(resolved), compiled_tree_sha256=compiled_tree_sha256(resolved),
                          node_path=node_path, node_sha256=node_sha,
                          ids=sorted({r['id'] for r in records if r['resolved'] == resolved}),
                          sites=sorted({r['site'] for r in records if r['resolved'] == resolved})))
    want = None if registered_root is None else str(Path(registered_root).resolve())
    ok = bool(roots) and all((want is None or r['path'] == want) and r['head'] == registered_head for r in roots)
    reason = None if ok else ('no dex consumed' if not roots else 'consumed dex root is not the registered checkout')
    return dict(verdict='ok' if ok else 'REFUSE_DEX_ROOT', reason=reason, registered_root=want,
                registered_head=registered_head, roots=roots, consumption=records)


# -- constructed content -----------------------------------------------------------------------------------------
def _lineage_of(source):
    try:
        from pokezero import set_source
    except ImportError:
        return None
    hash_ = getattr(getattr(source, 'metadata', None), 'source_hash', None)
    for record in set_source.LINEAGES.values():
        if record.source_hash == hash_:
            return record
    return None


def vocabulary_binding(vocabulary, lineage):
    from gpu_engine import a2_digest as D
    binding = D.vocabulary_binding(vocabulary)
    rows = D.vocabulary_sha256(vocabulary)
    if lineage is None:
        return dict(verdict='REFUSE_VOCABULARY_BINDING', reason='no registered lineage for the consumed set source',
                    binding_sha256=binding, lineage_binding_sha256=None), False
    ok = binding == lineage.category_vocabulary_binding and rows == lineage.category_vocabulary_sha256
    return dict(verdict='ok' if ok else 'REFUSE_VOCABULARY_BINDING',
                reason=None if ok else 'the constructed vocabulary differs from the lineage\'s registered identities',
                binding_sha256=binding, lineage_binding_sha256=lineage.category_vocabulary_binding), ok


def _belief_constants():
    from pokezero import belief
    out = {}
    for name in sorted(vars(belief)):
        if not name.isupper() and not (name.startswith('_') and name[1:].isupper()):
            continue
        value = getattr(belief, name)
        if callable(value) or isinstance(value, type):
            continue
        out[name] = value
    return out


def p_constructed(owner, *, registered_root=None, registered_head=None):
    """The run record's `p_constructed` for one constructed PythonOwner (after at least one view, so that the dex and
    the Choice Band whitelist it consumes are recorded)."""
    from gpu_engine import a2_digest as D
    env = owner.backend.env
    source = env._belief_set_source
    vocabulary = env.config.category_vocab
    lineage = _lineage_of(source) if source is not None else None
    digests = dict.fromkeys(NAMES)
    errors = {}

    def put(name, build):
        try:
            digests[name] = build()
        except Exception as error:
            digests[name] = None
            errors[name] = '%s: %s' % (type(error).__name__, str(error)[:300])

    put('reader_tables', lambda: None if source is None else D.digest('reader_tables', D.lower(source)))
    extension = tuple(getattr(vocabulary, 'extension', ()) or ())
    put('vocabulary_rows', lambda: D.digest('vocabulary_rows', dict(tokens=tuple(vocabulary.tokens),
                                                                     extension=extension or None)))
    put('vocabulary_aliases', lambda: D.digest('vocabulary_aliases', dict(vocabulary.aliases)))
    # The same five fields the wire reader's lineage_label digests: the declared set-source name, the lineage's pin and
    # name, the consumed source's hash and how the source is bound (DECLARED for a declared reader).
    declared = getattr(env.config, 'set_source', None)
    label = dict(set_source=declared, pin=getattr(lineage, 'pin', None), lineage=getattr(lineage, 'lineage', None),
                 source_hash=getattr(getattr(source, 'metadata', None), 'source_hash', None),
                 source_binding='DECLARED' if declared is not None else None)
    put('lineage_label', lambda: D.digest('lineage_label', label))

    def pressure():
        from pokezero.own_moves import pressure_species
        return D.digest('pressure_species', tuple(sorted(pressure_species(source))))
    put('pressure_species', pressure if source is not None else (lambda: None))
    put('masks', lambda: D.digest('masks', D.lower(env.config.feature_masks)))
    put('belief_constants', lambda: D.digest('belief_constants', D.lower(_belief_constants())))

    def whitelist():
        from pokezero import tier2
        key = getattr(getattr(source, 'metadata', None), 'source_hash', None) or 'id:%d' % id(source)
        cached = getattr(tier2, '_WHITELIST_CACHE', {}).get(key)
        return D.digest('cb_whitelist', dict(key=key, source_hash=getattr(source.metadata, 'source_hash', None),
                                             content=None if cached is None else D.lower(dict(cached))))
    put('cb_whitelist', whitelist if source is not None else (lambda: None))

    binding, verified = vocabulary_binding(vocabulary, lineage)
    cb_key = None if source is None else (getattr(source.metadata, 'source_hash', None) or 'id:%d' % id(source))
    cb_source = getattr(getattr(source, 'metadata', None), 'source_hash', None)
    reads_declared = getattr(env, '_reads_declared_source', None)
    if callable(reads_declared) and reads_declared() and hasattr(env, '_cb_whitelist_key'):
        # A declared reader keys its own whitelist cache by (the source's payload digest, the checked dex's digest);
        # read the key for the dex the env actually consumes (its seam's original, so this read is not recorded).
        seam = getattr(env, '_mechanics_dex')
        seam = getattr(seam, '__wrapped__', seam)
        try:
            cb_key = list(env._cb_whitelist_key(seam(env.config.resolved_showdown_root())))
            cb_source = 'declared:' + str(getattr(env.config, 'set_source', None))
            put('cb_whitelist', lambda: D.digest('cb_whitelist', dict(key=tuple(cb_key), source=cb_source)))
        except Exception as error:
            errors['cb_whitelist_key'] = '%s: %s' % (type(error).__name__, str(error)[:300])
    # The set-posterior law's prior: the Python reader consumes one only where its env hands the encoder law rows
    # (an env attribute naming them); null when it consumes none.
    law_prior = None
    prior = getattr(env, '_set_posterior_law_prior', None)
    if prior is not None:
        from pokezero.set_posterior_law import prior_sha256
        law_prior = prior_sha256(prior)
    return dict(schema=SCHEMA, digests=digests, total=D.digest('p_constructed', digests), errors=errors,
                law_prior_sha256=law_prior, binding=binding['binding_sha256'],
                lineage=None if lineage is None else lineage.lineage,
                source_hash=getattr(getattr(source, 'metadata', None), 'source_hash', None),
                vocabulary_sha256=D.vocabulary_sha256(vocabulary),
                vocabulary_aliases_sha256=D.vocabulary_aliases_sha256(vocabulary),
                vocabulary_verified=verified, vocabulary_binding=binding,
                cb_whitelist_key=cb_key, cb_whitelist_source=cb_source,
                dex_root=dex_root(owner, registered_root, registered_head))
