"""Resumable registered reply fitting that reads data only through the verified store.

The single data entrance is ``v5_reply_store.load_store(..., purpose='fit')``:
every pin is mandatory and validated before any file is opened, a declaration
naming a hold-out (or any materialized non-fit) role refuses before the store's
snapshot is acquired, and only the train and validation roles are ever
requested. The fit signature binds the verified source archive the worker
executes and the effective numerics read back from the process; a resume
under a different worker context refuses. Training state, the selected
checkpoint, its validation predictions and the validation history form one
integrity-bound generation behind an atomically replaced pointer, so a crash at
any publication step leaves the previous complete generation in force.
Resumption happens only at a completed optimizer boundary and restores data
order, RNG, optimizer, schedule and counters exactly.
"""
from __future__ import annotations

import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

from . import v5_reply_augmentation as augmentation
from . import v5_reply_contract as c
from . import v5_reply_metrics as metrics
from . import v5_reply_model as model_io
from . import v5_reply_worker as worker

GENERATION_SCHEMA = 'pokezero.reply.generation.v1'
SIGNATURE_SCHEMA = 'pokezero.reply.fit-signature.v2'
FIT_ROLES = ('train', 'validation')
BUILD_PIN_SCHEMA = 'pokezero.reply.build-pin.v2'
BUILD_PIN_KEYS = ('schema', 'purpose', 'build_commit', 'build_source_archive_sha256', 'closure_table_sha256')
BUILD_PIN_PURPOSES = ('registered', 'diagnostic')
MAX_BUILD_PIN = 4096
REGISTERED_PINS_SCHEMA = 'pokezero.reply.registered-pins.v1'
MAX_PINS_FILE = 1024 * 1024
PROHIBITED_ROLES = ('holdout',)
POINTER_SCHEMA = 'pokezero.reply.pointer.v1'
POINTER = 'CURRENT.json'
GENERATIONS = 'generations'
INTERRUPTED_EXIT_CODE = 75
VALIDATION_CHUNK = 256
MAX_POINTER = 4096
MAX_GENERATION_DOCUMENT = 64 * 1024 * 1024
OVERRIDE_KEYS = frozenset(('epochs', 'batch_size', 'validate_every'))
STATE_FILES = ('state.pt', 'selected.pt', 'predictions.npy')
NAMESPACE_KEYS = ('category_vocabulary_sha256', 'category_vocab_size', 'label_vocabulary_sha256')
require = model_io.require
ReplyError = model_io.ReplyError


# ---------------------------------------------------------------- recipe helpers

def learning_rate_scale(update, total):
    """Multiplier for 0-based optimizer update ``update`` of ``total`` updates.

    Warm-up covers the first ceil(5%) updates linearly, ending at 1.0. Cosine
    decay then runs over the remaining updates so the LAST APPLIED update
    (index total-1) uses exactly the registered final scale 0.1.
    """
    require(type(update) is int and type(total) is int and 0 <= update < total, 'bounded update index required')
    warm = max(1, math.ceil(model_io.RECIPE['warmup_fraction'] * total))
    if update < warm:
        return (update + 1) / warm
    span = total - 1 - warm
    progress = 1.0 if span <= 0 else (update - warm) / span
    final = model_io.RECIPE['final_scale']
    return final + (1 - final) * (1 + math.cos(math.pi * progress)) / 2


def epoch_order(eligible, seed, epoch):
    """Visit every eligible combined-domain row exactly once in each epoch."""
    return np.random.default_rng([seed, epoch]).permutation(np.asarray(eligible, dtype=np.int64))


def apply_type_dropout(kinds, probability):
    import torch
    require(0 <= probability <= 1, 'type dropout must be in [0, 1]')
    dropped = torch.rand(len(kinds), device=kinds.device) < probability
    return torch.where(dropped, torch.zeros_like(kinds), kinds), dropped


def is_better(score, best):
    """Strictly lower wins, so a tie keeps the earlier checkpoint; nonfinite refuses."""
    if not math.isfinite(score):
        raise FloatingPointError('nonfinite validation score')
    return score < best


def loss(logits, legal, labels, partial):
    """Full labels: masked NLL. Partial labels: -log P(any legal move lane)."""
    import torch
    logp = torch.log_softmax(logits.masked_fill(~legal, -torch.inf), -1)
    full = -logp.gather(1, labels.clamp(0, 8)[:, None]).squeeze(1)
    # Do not backpropagate through logsumexp over lanes a full-label row never uses.
    move = -torch.logsumexp(torch.where(partial[:, None], logp[:, :4], torch.zeros_like(logp[:, :4])), -1)
    return torch.where(partial, move, full).mean()


def domain_mask(opponent_type, domain):
    foulplay = np.asarray(opponent_type) == model_io.FOULPLAY
    if domain == 'foulplay':
        return foulplay
    if domain == 'human':
        return ~foulplay
    require(domain == 'unified', 'unknown reply domain')
    return np.ones(len(foulplay), bool)


def selection_score(by_domain, domain):
    """Full-label validation NLL; unified is the equal-weight domain mean."""
    if domain == 'unified':
        require(set(by_domain) == {'human', 'foulplay'}, 'unified selection requires both validation domains')
        return float((by_domain['human'] + by_domain['foulplay']) / 2)
    require(domain in by_domain, 'empty validation domain')
    return float(by_domain[domain])


def partial_mask(censor):
    return np.isin(np.asarray(censor), [c.CENSORS.index(k) for k in c.PARTIAL_CENSORS])


def tensor_batch(arrays, device):
    import torch
    result = {}
    for key in ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask'):
        dtype = torch.float32 if key == 'numeric_features' else torch.bool if key == 'attention_mask' else torch.long
        result[key] = torch.as_tensor(np.ascontiguousarray(arrays[key][:, None]), device=device, dtype=dtype)
    for key, value in arrays.items():
        if key.startswith('v5_calc.'):
            dtype = torch.float32 if value.dtype.kind == 'f' else torch.bool if value.dtype.kind == 'b' else torch.long
            result[key] = torch.as_tensor(np.ascontiguousarray(value), device=device, dtype=dtype)
    return result


def calculator_identity(binding, repack, qualification):
    """Calculator declaration, repack provenance and the qualified executable identity.

    The fit loader has already verified the qualification bytes against the
    pinned target; the executable and qualified-serving digests are carried so
    an export and its serving loader must name the same executable.
    """
    if binding['calculator'] is None:
        require(repack is None and qualification is None, 'calculator-off fit carries calculator provenance')
        return dict(declaration=None, preparation=None, qualification_sha256=None, executable_sha256=None,
                    executable_identity_sha256=None, qualified_serving_sha256=None, repack=None)
    proof = c.document(qualification)
    require(type(repack) is dict, 'calculator-on fit requires its feature-repack provenance')
    return dict(declaration=binding['calculator'], preparation=binding['preparation'],
                qualification_sha256=model_io.sha_bytes(qualification), executable_sha256=proof['executable_sha256'],
                executable_identity_sha256=proof['executable_identity_sha256'],
                qualified_serving_sha256=proof['serving_sha256'], repack=repack)


def worker_context(source, numerics):
    """The executing source archive, its numerical modules and the effective numerics."""
    return dict(source_archive_sha256=source.verify_modules(), modules=source.modules(), numerics=numerics)


def require_build_head(binding, *, build_pin, build_pin_sha256):
    """The store's preparation archive must be the pinned build head's; returns the verified pin record.

    ``build_pin`` is the raw bytes of a small JSON record
    ``{schema, purpose, build_commit, build_source_archive_sha256, closure_table_sha256}``
    selected independently of the store and rehashed against
    ``build_pin_sha256``; ``purpose`` (``registered`` or ``diagnostic``) is
    covered by that digest. A caller-supplied expected binding is otherwise only
    compared with itself; this ties its ``source_archive_sha256`` to the pin.
    The digest of a registered pin is never the job's own: launchers take it
    from the Captain's pins file (``registered_build_pin_sha256``).
    """
    import re
    c.digest(build_pin_sha256)
    require(type(build_pin) is bytes and len(build_pin) <= MAX_BUILD_PIN, 'bounded build-head pin bytes required')
    require(model_io.sha_bytes(build_pin) == build_pin_sha256, 'build-head pin differs from its digest')
    pin = c.document(build_pin, max_bytes=MAX_BUILD_PIN)
    require(type(pin) is dict and set(pin) == set(BUILD_PIN_KEYS) and pin['schema'] == BUILD_PIN_SCHEMA,
            'malformed build-head pin')
    require(pin['purpose'] in BUILD_PIN_PURPOSES, 'build-head pin requires an explicit purpose')
    require(type(pin['build_commit']) is str and re.fullmatch('[0-9a-f]{40}', pin['build_commit']) is not None,
            'build-head pin requires a full build commit')
    c.digest(pin['build_source_archive_sha256']); c.digest(pin['closure_table_sha256'])
    require(type(binding) is dict and binding.get('source_archive_sha256') == pin['build_source_archive_sha256'],
            'store binding names a different build source archive than the pinned build head')
    return dict(build_pin_sha256=build_pin_sha256, purpose=pin['purpose'], build_commit=pin['build_commit'],
                build_source_archive_sha256=pin['build_source_archive_sha256'],
                closure_table_sha256=pin['closure_table_sha256'])


def registered_build_pin_sha256(pins_file, pins_file_sha256):
    """Launcher side: the registered build-pin digest, read from the Captain's pinned pins file.

    The pins file is exactly ``{"schema": "pokezero.reply.registered-pins.v1",
    "registered_build_pin_sha256": <sha256 of the approved v2 registered pin bytes>}``,
    read once against its own externally supplied digest. A registered fit's
    expected build-pin digest comes only from here, never from the job's pin.
    """
    document = c.document(c.pinned_bytes(pins_file, limit=MAX_PINS_FILE, expected=pins_file_sha256),
                          max_bytes=MAX_PINS_FILE)
    require(type(document) is dict and set(document) == {'schema', 'registered_build_pin_sha256'}
            and document['schema'] == REGISTERED_PINS_SCHEMA, 'the Captain\'s registered pins file is required')
    return c.digest(document['registered_build_pin_sha256'])


def _snapshot(value):
    """A detached canonical copy of a caller's JSON value; non-JSON values are left for validation to refuse."""
    if type(value) is not dict:
        return value
    try:
        return c.document(model_io.canonical(value))
    except (TypeError, ValueError) as error:
        raise model_io.ReplyError('caller documents (binding, target, overrides) must be JSON') from error


def require_fit_roles(store, *, store_sha256, dataset_sha256, manifest_sha256, expected_binding):
    """Refuse a prohibited or materialized non-fit role before any snapshot is acquired.

    The pinned declaration is checked first: a hold-out game refuses outright.
    Other non-fit roles may only be declared as non-materialized entries (no
    rows) in the pinned manifest. The store's own snapshot verifies every
    declared record, so this check runs before it can decode a single array.
    """
    from . import v5_reply_data as data
    store = Path(store)
    record = c.document(c.pinned_bytes(store/'store.json', limit=4096, expected=store_sha256))
    require(type(record) is dict and record.get('dataset_sha256') == dataset_sha256
            and record.get('manifest_sha256') == manifest_sha256, 'store manifest differs from its pin')
    games = data.load_dataset(store/'dataset.json', expected_sha256=dataset_sha256,
                              expected_binding=expected_binding).read()['games']
    prohibited = sorted({game['role'] for game in games} & set(PROHIBITED_ROLES))
    require(not prohibited, 'dataset declares a role prohibited from fitting: ' + ', '.join(prohibited))
    manifest = c.document(c.pinned_bytes(store/'manifest.json', limit=c.MAX_INVENTORY, expected=manifest_sha256),
                          max_bytes=c.MAX_INVENTORY)
    records = manifest.get('records') if type(manifest) is dict else None
    require(type(records) is list and len(records) == len(games), 'manifest role inventory differs')
    for ordinal, (entry, game) in enumerate(zip(records, games)):
        require(type(entry) is dict and entry.get('ordinal') == ordinal and entry.get('split') == game['role'],
                'manifest role differs from the declaration')
        if game['role'] not in FIT_ROLES:
            require(entry.get('rows') == 0 and entry.get('status') == 'excluded',
                    'non-fit role carries prepared rows: ' + game['role'])


# ---------------------------------------------------------------- generations

def _fsync_directory(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _publish_hook(stage):
    """Named publication boundaries; tests inject failures here."""


def _write_new(path, raw):
    with open(path, 'xb') as stream:
        stream.write(raw); stream.flush(); os.fsync(stream.fileno())


def _torch_bytes(value):
    import torch
    buffer = io.BytesIO(); torch.save(value, buffer)
    return buffer.getvalue()


def _npy_bytes(array):
    buffer = io.BytesIO(); np.save(buffer, np.ascontiguousarray(array), allow_pickle=False)
    return buffer.getvalue()


def publish_generation(out, document, files):
    """Stage a complete generation, rename it, then atomically move the pointer.

    ``files`` maps each name to bytes. The document records every file digest
    and the previous generation; the pointer names the generation and pins the
    digest of its document bytes.
    """
    out = Path(out); root = out/GENERATIONS; root.mkdir(parents=True, exist_ok=True)
    document = dict(document, files={name: model_io.sha_bytes(raw) for name, raw in sorted(files.items())})
    raw = model_io.canonical(document)
    digest = model_io.sha_bytes(raw)
    name = f"g{document['step']:010d}-{digest[:16]}-{os.urandom(4).hex()}"
    staged = Path(tempfile.mkdtemp(prefix='.stage-', dir=root))
    try:
        for file_name, content in sorted(files.items()):
            _write_new(staged/file_name, content)
            _publish_hook('file:' + file_name)
        _write_new(staged/'generation.json', raw)
        _publish_hook('document')
        _fsync_directory(staged)
        target = root/name
        require(not target.exists(), 'generation already published')
        staged.rename(target); _fsync_directory(root)
        _publish_hook('renamed')
        pointer = model_io.canonical(dict(schema=POINTER_SCHEMA, generation=name, sha256=digest))
        temporary = out/('.' + POINTER + '.partial')
        temporary.unlink(missing_ok=True)
        _write_new(temporary, pointer)
        _publish_hook('pointer-staged')
        os.replace(temporary, out/POINTER); _fsync_directory(out)
        _publish_hook('pointer')
    except BaseException:
        if staged.exists():
            for child in staged.iterdir():
                child.unlink()
            staged.rmdir()
        raise
    for old in sorted(root.glob('g*')):
        if old.name != name:
            for child in old.iterdir():
                child.unlink()
            old.rmdir()
    return digest


def read_generation(out):
    """Verified current generation: (document, {file: bytes}, digest). No reopen gap."""
    out = Path(out)
    pointer = c.document(c.read_bytes(out/POINTER, limit=MAX_POINTER))
    c.keys(pointer, ('schema', 'generation', 'sha256'))
    require(pointer['schema'] == POINTER_SCHEMA and type(pointer['generation']) is str
            and pointer['generation'].startswith('g') and '/' not in pointer['generation'], 'malformed pointer')
    directory = out/GENERATIONS/pointer['generation']
    raw = c.pinned_bytes(directory/'generation.json', limit=MAX_GENERATION_DOCUMENT, expected=pointer['sha256'])
    document = c.document(raw, max_bytes=MAX_GENERATION_DOCUMENT)
    require(type(document) is dict and document.get('schema') == GENERATION_SCHEMA, 'generation schema differs')
    inventory = set(STATE_FILES) if document['best'] is not None else {'state.pt'}
    require(type(document['files']) is dict and set(document['files']) == inventory, 'generation file inventory differs')
    files = {}
    for name, digest in document['files'].items():
        files[name] = c.pinned_bytes(directory/name, limit=c.MAX_ARRAY_BYTES * 8, expected=digest)
    return document, files, pointer['sha256']


def _load_torch(raw):
    import torch
    return torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)


# ---------------------------------------------------------------- store access

class _RoleGuard:
    """Only train and validation are ever requested; every request is counted."""
    def __init__(self, source):
        self._source = source
        self.reads = {role: 0 for role in c.ROLES}

    def batch(self, role, indices):
        require(role in ('train', 'validation'), 'trainer requested a non-fitting role')
        self.reads[role] += 1
        return self._source.batch(role, indices)


def _scalars(guard, role, count, names):
    """Small per-row columns of one role, read in bounded chunks."""
    out = {name: [] for name in names}
    for start in range(0, count, VALIDATION_CHUNK):
        rows = guard.batch(role, np.arange(start, min(count, start + VALIDATION_CHUNK)))
        for name in names:
            out[name].append(rows[name])
    return {name: np.concatenate(values) if values else np.empty(0) for name, values in out.items()}


def evaluate(model, guard, count, *, device, batch_size):
    """Validation logits in role order, each row under its own opponent type."""
    import torch
    worker.require_no_autocast()
    model.eval(); logits = []
    with torch.no_grad():
        for start in range(0, count, batch_size):
            rows = guard.batch('validation', np.arange(start, min(count, start + batch_size)))
            types = torch.as_tensor(rows['opponent_type'], device=device, dtype=torch.long)
            logits.append(model(tensor_batch(rows, device), types).float().cpu().numpy())
    return np.concatenate(logits)


def validation_nll(logits, scalars):
    """Full-label NLL by validation domain, over all legal full labels."""
    take = metrics.decision_mask(scalars)
    result = {}
    for name, flag in (('human', False), ('foulplay', True)):
        rows = take & ((scalars['opponent_type'] == model_io.FOULPLAY) == flag)
        if rows.any():
            probs = metrics.probabilities(logits[rows], scalars['legal_action_mask'][rows])
            result[name] = metrics.metrics(probs, scalars['label'][rows])['nll']
    return result


# ---------------------------------------------------------------- public entrance

def _validate_entrance(**kw):
    for name in ('store_sha256', 'dataset_sha256', 'manifest_sha256', 'checkpoint_sha256', 'source_archive_sha256'):
        c.digest(kw[name])
    require(isinstance(kw['source_archive'], (str, os.PathLike)), 'the verified source archive is required')
    model_io.arm(kw['arm_name'])
    require(kw['mode'] in model_io.MODES, 'explicit fit mode required')
    require(type(kw['resume']) is bool, 'explicit resume decision required')
    require(type(kw['threads']) is int and 1 <= kw['threads'] <= 256, 'explicit bounded thread count required')
    device = kw['device']
    require(type(device) is str and (device == 'cpu' or (device.startswith('cuda:') and device[5:].isdigit())),
            'explicit device required')
    require(type(kw['checkpoint_every']) is int and kw['checkpoint_every'] > 0, 'explicit checkpoint cadence required')
    stop = kw['stop_after']
    require(stop is None or (type(stop) is int and stop > 0), 'stop_after must be None or a positive update count')
    overrides = kw['diagnostic_overrides']
    if kw['mode'] == 'registered':
        require(kw['build_pin'] is not None and kw['build_pin_sha256'] is not None,
                'a registered fit requires the pinned build head')
        pinned = require_build_head(kw['expected_binding'], build_pin=kw['build_pin'],
                                    build_pin_sha256=kw['build_pin_sha256'])
        require(pinned['purpose'] == 'registered', 'a registered fit refuses a diagnostic-purpose build pin')
        require(overrides is None, 'registered fits use the exact arm recipe')
        require(device.startswith('cuda:'), 'registered fits require an explicit accelerator')
    else:
        require(type(overrides) is dict and set(overrides) <= OVERRIDE_KEYS
                and all(type(v) is int and v > 0 for v in overrides.values()), 'explicit bounded diagnostic overrides required')
    require(type(kw['expected_binding']) is dict, 'independently selected binding required')
    calculator_on = kw['expected_binding'].get('calculator') is not None
    if calculator_on:
        # The qualification digest is its own mandatory external pin; the bytes,
        # the selected target and the dataset declaration must all name it.
        pin = c.digest(kw['qualification_sha256'])
        require(type(kw['qualification']) is bytes and type(kw['expected_target']) is dict
                and model_io.sha_bytes(kw['qualification']) == pin
                and kw['expected_target'].get('qualification_sha256') == pin
                and type(kw['expected_binding'].get('preparation')) is dict
                and kw['expected_binding']['preparation'].get('qualification_sha256') == pin,
                'calculator-on fit requires its pinned target and the externally pinned qualification')
    else:
        require(kw['qualification'] is None and kw['expected_target'] is None and kw['qualification_sha256'] is None,
                'calculator-off fit cannot carry a calculator qualification')
    if kw['mode'] == 'registered':
        require(calculator_on, 'registered fits are calculator-on')


def train(*, store, store_sha256, dataset_sha256, manifest_sha256, expected_binding, checkpoint,
          checkpoint_sha256, arm_name, mode, out, resume, expected_target, qualification, qualification_sha256,
          diagnostic_overrides, device, threads, checkpoint_every, stop_after, source_archive, source_archive_sha256,
          build_pin=None, build_pin_sha256=None, registered_pins=None, registered_pins_sha256=None):
    """Fit one arm; returns a detached receipt. Every parameter except the build-head ones is required.

    ``stop_after`` (or SIGTERM) ends at a completed optimizer boundary with a
    published generation and status ``interrupted``. ``resume`` must be stated:
    True continues the pointed generation, False refuses an existing run.
    ``source_archive`` is the launcher-verified archive this worker's source
    tree was extracted from, pinned by ``source_archive_sha256``.
    ``build_pin``/``build_pin_sha256`` name the pinned build head the store was
    prepared at (``require_build_head``): required for a registered fit; a
    diagnostic fit without them records the build head as absent. A registered
    fit refuses a diagnostic-purpose pin, and resolves its expected build-pin
    digest itself from the Captain's registered pins file
    (``registered_pins``/``registered_pins_sha256``, read once): a caller digest
    may only repeat it.
    """
    # Detached snapshots: the caller's dictionaries are never consulted again.
    expected_binding = _snapshot(expected_binding)
    expected_target = _snapshot(expected_target)
    diagnostic_overrides = _snapshot(diagnostic_overrides)
    if mode == 'registered':
        require(registered_pins is not None and registered_pins_sha256 is not None,
                "a registered fit takes its build-pin digest from the Captain's registered pins file")
        authority = registered_build_pin_sha256(registered_pins, registered_pins_sha256)
        require(build_pin_sha256 is None or build_pin_sha256 == authority,
                "the supplied build-pin digest is not the Captain's registered build pin")
        build_pin_sha256 = authority
    else:
        require(registered_pins is None and registered_pins_sha256 is None,
                'the registered pins file is for registered fits only')
    _validate_entrance(**{k: v for k, v in locals().items() if k != 'authority'})
    if build_pin is None and build_pin_sha256 is None:
        build = None
    else:
        build = require_build_head(expected_binding, build_pin=build_pin, build_pin_sha256=build_pin_sha256)
    from . import v5_reply_store
    out = Path(out)
    if resume:
        require((out/POINTER).is_file(), 'explicit resume requires a published generation')
    else:
        require(not out.exists() or not any(out.iterdir()), 'existing run output requires explicit resume')
    recipe = model_io.arm(arm_name)
    resolved = recipe.document()
    if diagnostic_overrides:
        resolved.update(diagnostic_overrides)
    validate_every = (diagnostic_overrides or {}).get('validate_every', model_io.RECIPE['validate_every'])
    seed = model_io.RECIPE['seed']
    numerics = worker.configure(device, threads, seed)
    archive = worker.SourceArchive(source_archive, source_archive_sha256)
    require_fit_roles(store, store_sha256=store_sha256, dataset_sha256=dataset_sha256,
                      manifest_sha256=manifest_sha256, expected_binding=expected_binding)
    with v5_reply_store.load_store(store, store_sha256=store_sha256, dataset_sha256=dataset_sha256,
            expected_binding=expected_binding, purpose='fit', expected_target=expected_target,
            qualification=qualification) as source:
        require(source.purpose == 'fit' and source.allowed_roles == frozenset(('train', 'validation')),
                'trainer requires a fit-purpose store')
        receipt = source.fitting_receipt()
        require(receipt['dataset_sha256'] == dataset_sha256 and receipt['manifest_sha256'] == manifest_sha256,
                'store manifest differs from its pin')
        declared = source.dataset.read(); binding = declared['binding']
        require(binding == expected_binding and binding['checkpoint_sha256'] == checkpoint_sha256,
                'store binding names a different base checkpoint')
        require(build is None or binding['source_archive_sha256'] == build['build_source_archive_sha256'],
                'loaded store declaration names a different build source archive than the pinned build head')
        guard = _RoleGuard(source)
        return _fit(guard, source, out=out, resume=resume, receipt=receipt, binding=binding,
                    repack=declared.get('repack'),
                    checkpoint=checkpoint, checkpoint_sha256=checkpoint_sha256, store_sha256=store_sha256,
                    recipe=recipe, resolved=resolved, mode=mode, overrides=diagnostic_overrides,
                    validate_every=validate_every, seed=seed, qualification=qualification, device=device,
                    threads=threads, checkpoint_every=checkpoint_every, stop_after=stop_after,
                    archive=archive, numerics=numerics, build=build)


def _fit(guard, source, *, out, resume, receipt, binding, repack, checkpoint, checkpoint_sha256, store_sha256,
         recipe, resolved, mode, overrides, validate_every, seed, qualification, device, threads,
         checkpoint_every, stop_after, archive, numerics, build):
    import signal
    import torch
    base, payload, description = model_io.load_base(checkpoint, expected_sha256=checkpoint_sha256,
        arm_name=recipe.name, calculator=binding['calculator'], mode=mode)
    for key in ('category_vocabulary_sha256', 'category_vocab_size', 'label_vocabulary_sha256',
                'self_moves', 'set_posterior_law'):
        require(description[key] == binding[key], 'base checkpoint differs from dataset binding: ' + key)
    require(description['set_posterior_law_sha256'] == binding['law_sha256'], 'posterior law hash differs')
    typed = recipe.type_lr is not None
    model = model_io.build(base, typed=typed).to(device)
    require(all(p.dtype == torch.float32 for p in model.parameters()), 'float32 reply parameters required')
    frozen = {name: value.detach().clone() for name, value in model.named_parameters() if not value.requires_grad}
    groups = [dict(params=[p for p in model.base.parameters() if p.requires_grad], lr=recipe.lr)]
    if typed:
        groups.append(dict(params=[model.type_embedding], lr=recipe.type_lr))
    optimizer = torch.optim.AdamW(groups, betas=model_io.RECIPE['betas'], eps=model_io.RECIPE['eps'],
                                  weight_decay=resolved['weight_decay'])
    rates = [recipe.lr] + ([recipe.type_lr] if typed else [])

    counts = {role: source.count(role) for role in ('train', 'validation')}
    train_scalars = _scalars(guard, 'train', counts['train'], ('opponent_type', 'censor', 'row_id'))
    val_scalars = _scalars(guard, 'validation', counts['validation'],
                           ('opponent_type', 'censor', 'label', 'legal_action_mask', 'row_id'))
    eligible = np.flatnonzero(domain_mask(train_scalars['opponent_type'], recipe.domain))
    require(len(eligible) > 0, 'empty eligible training domain')
    if recipe.domain == 'unified':
        for flag in (False, True):
            require(((train_scalars['opponent_type'][eligible] == model_io.FOULPLAY) == flag).any(),
                    'unified training requires both domains')
    partial = partial_mask(train_scalars['censor'])
    val_domains = validation_nll(np.zeros((counts['validation'], 9), np.float32), val_scalars)
    selection_score(val_domains, recipe.domain)    # refuses an empty selection domain before fitting
    batch_size = resolved['batch_size']; epochs = resolved['epochs']
    per_epoch = math.ceil(len(eligible) / batch_size); total = per_epoch * epochs
    calculator = calculator_identity(binding, repack, qualification)
    signature = dict(schema=SIGNATURE_SCHEMA, mode=mode, arm=resolved, recipe=dict(model_io.RECIPE),
        overrides=overrides, typed=typed, validate_every=validate_every, total_steps=total, per_epoch=per_epoch,
        fit=dict(receipt, store_sha256=store_sha256), binding_sha256=c.sha(binding), calculator=calculator,
        namespace={k: binding[k] for k in NAMESPACE_KEYS},
        base=description, worker=worker_context(archive, numerics), build=build,
        bench_augmentation=augmentation.POLICY, censors=list(c.CENSORS), partial_censors=list(c.PARTIAL_CENSORS),
        row_identity=dict(train=hashlib.sha256(train_scalars['row_id'].tobytes()).hexdigest(),
                          validation=hashlib.sha256(val_scalars['row_id'].tobytes()).hexdigest()),
        eligible=dict(rows=int(len(eligible)), partial=int(partial[eligible].sum()),
            foulplay=int((train_scalars['opponent_type'][eligible] == model_io.FOULPLAY).sum())))
    signature = c.document(model_io.canonical(signature))
    signature_sha256 = c.sha(signature)

    step, best, validations, previous = 0, None, [], None
    visits = [0] * epochs
    type_counts = np.zeros(13, np.int64)
    trace = []
    selected_raw = predictions_raw = None
    if resume:
        document, files, previous = read_generation(out)
        recorded = document['signature'].get('worker') if type(document['signature']) is dict else None
        differs = worker.context_differences(recorded, signature['worker'])
        require(not differs, 'resume worker context differs from the checkpoint: ' + ', '.join(differs))
        require(document['signature_sha256'] == signature_sha256 and document['signature'] == signature,
                'resume recipe, data, runtime or source differs')
        require(not document['complete'], 'completed fit cannot be resumed')
        state = _load_torch(files['state.pt'])
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['torch_rng'])
        if device.startswith('cuda'):
            torch.cuda.set_rng_state(state['cuda_rng'], torch.device(device))
        step = document['step']; best = document['best']; validations = document['validations']
        visits = list(state['visits']); type_counts = np.asarray(state['type_counts'], np.int64)
        trace = [list(x) for x in state['trace']]
        require(state['step'] == step and len(trace) == step, 'generation state differs from its document')
        selected_raw = files.get('selected.pt'); predictions_raw = files.get('predictions.npy')
        if best is not None:
            selected = _load_torch(selected_raw)
            require(selected['step'] == best['step'] and selected['score'] == best['score'],
                    'selected checkpoint differs from the generation record')

    def publish(complete=False, fitting=None):
        nonlocal previous
        archive.verify_modules()        # modules imported since the start are archive members too
        require(worker.effective_numerics(device, threads) == numerics, 'effective numerics changed during the fit')
        state = dict(model=model.state_dict(), optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(torch.device(device)) if device.startswith('cuda') else torch.zeros(0, dtype=torch.uint8),
                     step=step, visits=list(visits), type_counts=type_counts.tolist(), trace=trace)
        files = {'state.pt': _torch_bytes(state)}
        if best is not None:
            files.update({'selected.pt': selected_raw, 'predictions.npy': predictions_raw})
        document = dict(schema=GENERATION_SCHEMA, signature=signature, signature_sha256=signature_sha256,
                        step=step, complete=complete, best=best, validations=validations,
                        previous=previous, fitting=fitting)
        previous = publish_generation(out, document, files)
        return previous

    stopping = [False]
    handler = None
    try:
        handler = signal.signal(signal.SIGTERM, lambda *_: stopping.__setitem__(0, True))
    except ValueError:      # not the main thread; stop_after remains available
        handler = None
    try:
        if not resume:
            publish()
        orders = {}
        while step < total:
            update = step
            epoch, position = divmod(update, per_epoch)
            if epoch not in orders:
                orders = {epoch: epoch_order(eligible, seed, epoch)}
            selected = orders[epoch][position*batch_size:(position+1)*batch_size]
            rows = guard.batch('train', selected)
            worker.require_no_autocast()
            model.train()
            original = torch.as_tensor(rows['opponent_type'], device=device, dtype=torch.long)
            if typed:
                kinds, dropped = apply_type_dropout(original, resolved['type_dropout'])
            else:
                kinds, dropped = original, torch.zeros(len(original), dtype=torch.bool, device=device)
            scale = learning_rate_scale(update, total)
            for group, rate in zip(optimizer.param_groups, rates):
                group['lr'] = rate * scale
            inputs, legal, labels = augmentation.shuffle_bench(
                tensor_batch(rows, device),
                torch.as_tensor(rows['legal_action_mask'], device=device, dtype=torch.bool),
                torch.as_tensor(rows['label'], device=device, dtype=torch.long))
            logits = model(inputs, kinds)
            require(logits.dtype == torch.float32, 'float32 reply logits required')
            objective = loss(logits, legal, labels, torch.as_tensor(partial_mask(rows['censor']), device=device))
            if not torch.isfinite(objective):
                raise FloatingPointError('nonfinite reply loss')
            optimizer.zero_grad(set_to_none=True)
            objective.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), model_io.RECIPE['clip_grad_norm'],
                                                  error_if_nonfinite=True)
            optimizer.step()
            step = update + 1
            visits[epoch] += len(selected)
            type_counts[:6] += np.bincount(original.cpu().numpy(), minlength=6)
            type_counts[6:12] += np.bincount(kinds.cpu().numpy(), minlength=6)
            type_counts[12] += int(dropped.sum())
            trace.append([update, float(objective.detach()), scale, float(norm), optimizer.param_groups[0]['lr']])
            published = False
            if step % validate_every == 0 or step == total:
                logits_val = evaluate(model, guard, counts['validation'], device=device, batch_size=batch_size)
                by_domain = validation_nll(logits_val, val_scalars)
                score = selection_score(by_domain, recipe.domain)
                better = is_better(score, math.inf if best is None else best['score'])
                validations.append(dict(step=step, score=score, by_domain=by_domain, selected=better))
                if better:
                    best = dict(step=step, score=score)
                    selected_raw = _torch_bytes(dict(model=model.state_dict(), step=step, score=score))
                    predictions_raw = _npy_bytes(logits_val.astype(np.float32))
                if step < total:
                    publish(); published = True
            elif step % checkpoint_every == 0:
                publish(); published = True
            if step < total and (stopping[0] or stop_after == step):
                if not published:
                    publish()
                return _result(out, 'interrupted', guard)
        require(visits == [len(eligible)] * epochs, 'training did not visit each eligible row once per epoch')
        for name, value in model.named_parameters():
            require(name not in frozen or torch.equal(value.detach(), frozen[name]), 'frozen parameter changed: ' + name)
        fitting = dict(steps=step, bench_shuffle_updates=step, best=best, visits_per_epoch=visits,
                       original_type_counts=type_counts[:6].tolist(), effective_type_counts=type_counts[6:12].tolist(),
                       type_dropout_rows=int(type_counts[12]), frozen_parameters_unchanged=sorted(frozen),
                       final_learning_rate_scale=trace[-1][2] if trace else None)
        publish(complete=True, fitting=fitting)
        return _result(out, 'complete', guard)
    finally:
        if handler is not None:
            signal.signal(signal.SIGTERM, handler)


def _result(out, status, guard):
    document, _, digest = read_generation(out)
    # The mode is reported, but a receipt is not evidence of it: consumers require the
    # verified generation's signature.mode (selected_state(..., mode=...)).
    return c.document(model_io.canonical(dict(status=status, mode=document['signature']['mode'],
        generation_sha256=digest, step=document['step'],
        complete=document['complete'], best=document['best'], validations=document['validations'],
        roles_read=dict(guard.reads), fitting=document['fitting'], build=document['signature']['build'],
        fit_source_archive_sha256=document['signature']['worker']['source_archive_sha256'])))


def selected_state(out, *, generation_sha256, mode=None):
    """The completed generation's verified selected checkpoint and predictions.

    With ``mode``, the verified generation's ``signature.mode`` must equal it;
    a registered consumer passes ``mode='registered'`` rather than trusting a
    receipt or the presence of a build pin.
    """
    c.digest(generation_sha256)
    require(mode is None or mode in model_io.MODES, 'explicit fit mode required')
    document, files, digest = read_generation(out)
    require(digest == generation_sha256, 'current generation differs from its pin')
    require(mode is None or document['signature']['mode'] == mode, 'the verified generation was fitted in another mode')
    require(document['complete'] is True and document['best'] is not None, 'completed fit with a selection required')
    selected = _load_torch(files['selected.pt'])
    require(selected['step'] == document['best']['step'] and selected['score'] == document['best']['score'],
            'selected checkpoint differs from the generation record')
    predictions = np.load(io.BytesIO(files['predictions.npy']), allow_pickle=False)
    predictions.setflags(write=False)
    return copy.deepcopy(document), selected, predictions


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('store', 'store-sha256', 'dataset-sha256', 'manifest-sha256', 'binding', 'binding-sha256',
                 'checkpoint', 'checkpoint-sha256', 'arm', 'mode', 'out', 'device'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--threads', type=int, required=True)
    p.add_argument('--checkpoint-every', type=int, required=True)
    p.add_argument('--resume', choices=('yes', 'no'), required=True)
    p.add_argument('--target', help='independently selected calculator target JSON (calculator-on only)')
    p.add_argument('--target-sha256')
    p.add_argument('--qualification', help='pinned calculator qualification (calculator-on only)')
    p.add_argument('--qualification-sha256', help='the externally pinned qualification digest')
    p.add_argument('--overrides', help='diagnostic-only JSON overrides')
    p.add_argument('--source-archive', required=True, help='the launcher-verified source archive of this worker')
    p.add_argument('--source-archive-sha256', required=True)
    p.add_argument('--build-pin', help='the pinned build-head record (required for registered fits)')
    p.add_argument('--build-pin-sha256', help='a registered fit resolves it from the pins file; may only repeat it')
    p.add_argument('--pins-file', help="the Captain's registered pins file (registered fits)")
    p.add_argument('--pins-file-sha256')
    args = p.parse_args(argv)
    binding = c.document(c.pinned_bytes(args.binding, limit=c.MAX_DOCUMENT, expected=args.binding_sha256))
    target = qualification = None
    if args.target is not None:
        target = c.document(c.pinned_bytes(args.target, limit=c.MAX_DOCUMENT, expected=args.target_sha256))
        qualification = c.pinned_bytes(args.qualification, limit=c.MAX_DOCUMENT, expected=args.qualification_sha256)
    else:
        require(args.qualification is None and args.qualification_sha256 is None, 'calculator-off fit has no qualification')
    result = train(store=args.store, store_sha256=args.store_sha256, dataset_sha256=args.dataset_sha256,
        manifest_sha256=args.manifest_sha256, expected_binding=binding, checkpoint=args.checkpoint,
        checkpoint_sha256=args.checkpoint_sha256, arm_name=args.arm, mode=args.mode, out=args.out,
        resume=args.resume == 'yes', expected_target=target, qualification=qualification,
        qualification_sha256=args.qualification_sha256,
        diagnostic_overrides=None if args.overrides is None else json.loads(args.overrides),
        device=args.device, threads=args.threads, checkpoint_every=args.checkpoint_every, stop_after=None,
        source_archive=args.source_archive, source_archive_sha256=args.source_archive_sha256,
        build_pin=None if args.build_pin is None else c.read_bytes(args.build_pin, limit=MAX_BUILD_PIN),
        build_pin_sha256=args.build_pin_sha256, registered_pins=args.pins_file,
        registered_pins_sha256=args.pins_file_sha256)
    print(json.dumps(result, sort_keys=True), flush=True)
    return INTERRUPTED_EXIT_CODE if result['status'] == 'interrupted' else 0


if __name__ == '__main__':
    sys.exit(main())
