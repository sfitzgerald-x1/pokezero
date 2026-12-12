"""Matched-data control: the incumbent's recipe on frozen A's admitted human rows, with corrected requests.

Registration (PREREG.md): the 05:16 UTC matched-control reconstruction amendment, the 06:50 UTC
encoder-drift amendment, the 09:12 UTC deterministic-algorithms note and the "Mandatory matched-data
control" recipe. This is the incumbent's architecture, encoder, redaction, optimizer, loss and schedule
applied to v5's admitted human population. The control is not a replication of the served model: it
uses seed 0 (the served F-s1 is seed 1), current-source v4 observations of corrected requests, the
whole-block bench shuffle and deterministic algorithms. It borrows nothing from the v5 trainer's recipe.

Entrance. ``train_control`` is the only route to a control fit, and the only route to a registered one.
It takes no arrays. Its identities come from ONE pinned record (``read_pins``; the record's own digest is
a parameter): the store, dataset, manifest and dataset binding, the validation roster (file and
membership digests), the incumbent extractor, the base trunk and the source archive. Each is verified
against bytes. The fit then runs exactly the new model's trainer boundary by calling its code:
``v5_reply_worker.configure`` (fatal deterministic float32 numerics, clean accelerator entrance; its own entry
check runs as in the v5 trainer), ``v5_reply_worker.SourceArchive`` and ``v5_reply_train.worker_context`` (a resume
under another worker context refuses), and ``v5_reply_train.require_fit_roles`` BEFORE ``v5_reply_store.load_store(
purpose='fit')`` (a declared hold-out game or a materialized non-fit role refuses before any record is decoded).
The extractor and the base trunk are read once from their pinned bytes and loaded from a private copy. The build
head (``v5_reply_train.require_build_head``) is checked before any store access: the pinned record carries the build
pin's digest, the entrance reads the pin's bytes once, and the returned build identity (pin digest, build commit,
build source archive, closure table) is bound in the signature and ``control.pt``; a registered fit requires it with
purpose 'registered' and with the digest named by the Captain's registered pins file
(``v5_reply_train.registered_build_pin_sha256``, read by the entrance from the file the launcher passes), never the
job's own; a diagnostic fit without one records it absent. Resume and export recovery read the selected state only
from a verified generation whose signature (mode included) equals the entrance's.

Numerics. The control mirrors the incumbent's exact-attention setting (``human_reply_train.set_exact``), so the
attention fast path is OFF; this is the one difference between the control's registered numerics and the v5
trainer's. A control fit has exactly ONE numerics record, produced by track 1's own read-back
(``v5_reply_worker.effective_numerics(..., mha_fastpath=False)``: the same fields and assertions, including the
effective cuBLAS and cuBLASLt workspace sizes on an accelerator) inside the fit (``control_numerics``), before the
first update; it is re-read and required unchanged at every published generation and before ``control.pt`` is
written, and compared on resume through the worker context. ``v5_reply_train``'s own publish is not used: the
control publishes through the same ``publish_generation`` and runs the same read-back with its expected fast path
at the same points, together with ``SourceArchive.verify_modules``.

Population. Everything the store does not carry is derived inside the entrance from verified rows,
streamed one game at a time into preallocated arrays: each human train/validation game's declared source
bytes (``input_sha256``) are re-encoded through the OLD v4 observation interface from frozen A's own
pre-decision requests (``reconstruct``); every legal bit and full label must agree with the store and
every admitted row must be reconstructed, or the fit refuses. Then the incumbent finalization: float32,
own-credit redaction, the seed-0 whole-block bench permutation (train rows, then validation rows, each
in store order). Validation games must be in the pinned roster and training games outside it.
``content_sha256`` binds the finalized population (every fitting input and target with its dtype and
shape) and its validation subset; both are bound in the first published generation (step 0, before any
update), rechecked against the arrays the loop receives, required equal on resume, and carried in
``control.pt`` for the scoring producer. State is published as the v5 trainer's digest-bound generations
(``v5_reply_train.publish_generation`` / ``read_generation``); ``control.pt`` (schema v4: v3's keys plus
``served_predictions_sha256``) records the final generation's digest, the selected model's own-band validation-
prediction digest, and the digest of its served-mode (band 0) validation predictions, which the complete generation
also binds (its selected.pt carries the bytes and its document the digest).

Training. ``RECIPE`` is immutable and checked against an independent reference: seed 0, 8 epochs,
batch 512, trunk 6e-5, new 3e-4, AdamW weight decay 0.01, gradient clip 1, band dropout 0.15, FIXED
200-update linear warm-up, then cosine to 10%; validation every 300 updates and at completion, strict
``<`` with step 0 eligible. Selection refuses when no full-label validation row exists or a validation
NLL is not finite. A diagnostic run (``mode='diagnostic'``) may cap steps, shrink the batch and checkpoint
more often; it is never registered. A registered run requires an accelerator and no overrides.
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import os
from pathlib import Path
import types

import numpy as np

from . import human_reply_train as hr
from . import v5_reply_contract as contract
from . import v5_reply_views as frozen

SCHEMA = 'pokezero.reply.matched-control.v4'
PINS_SCHEMA = 'pokezero.reply.matched-control.pins.v1'
CONTENT_SCHEMA = 'pokezero.reply.matched-control.content.v1'
SIGNATURE_SCHEMA = 'pokezero.reply.matched-control.signature.v1'
PARTIAL = ('cant', 'fainted_before_acting', 'executed_move_substituted')
# The registered recipe: an immutable reference (a tuple) and a read-only view of it.
_RECIPE_ITEMS = (('seed', 0), ('epochs', 8), ('batch', 512), ('lr', 6e-5), ('new_lr', 3e-4), ('weight_decay', 0.01),
                 ('clip', 1.0), ('band_dropout', 0.15), ('warmup', 200), ('final_lr_fraction', 0.1), ('eval_every', 300),
                 ('ckpt_every', 300), ('bands', True), ('history', False), ('events', 32), ('ignore_gender', True))
RECIPE = types.MappingProxyType(dict(_RECIPE_ITEMS))
DIAGNOSTIC_KEYS = ('max_steps', 'ckpt_every', 'batch')
MODES = ('registered', 'diagnostic')
ROLE_CODES = ('train', 'validation')
# Every fitting input and target, in order, with its exact dtype: what the content digest binds.
CONTENT_FIELDS = (('row_id', '|u1'), ('role', '<i8'), ('censor', '<i8'), ('label', '<i8'), ('partial', '|b1'),
                  ('legal', '|b1'), ('categorical_ids', '<i4'), ('numeric_features', '<f4'), ('token_type_ids', '<i2'),
                  ('attention_mask', '|b1'), ('bench_perm', '<i8'), ('band', '<i8'))
ROW_ID_BYTES = 32           # v5_reply_contract.row_id: sha256(canonical([game, seat, decision, imputation])).digest()
CONTENT_TRAILING = dict(row_id=(ROW_ID_BYTES,), role=(), censor=(), label=(), partial=(), legal=(9,), bench_perm=(5,), band=())
PIN_KEYS = ('schema', 'store', 'roster', 'extractor_sha256', 'base_checkpoint_sha256', 'source_archive_sha256', 'build_pin_sha256')
STORE_PIN_KEYS = ('store_sha256', 'dataset_sha256', 'manifest_sha256', 'binding')
ROSTER_PIN_KEYS = ('file_sha256', 'membership_sha256', 'games', 'pin_document_sha256')
ROSTER_PREFIX = 'human:'     # roster ids are canonical human game ids (contract.game_identity('human', native id))
# The registered validation roster, pinned by the Captain (2026-12-12T12:32Z): 872 canonical ``human:``-prefixed
# game ids of the original v11 base-only validation roster; membership digest sha256(canonical(sorted ids)).
REGISTERED_ROSTER = types.MappingProxyType(dict(
    membership_sha256='5c667db16ab5ff96a04667af8fe8fd094c844569775f9d119f061b4c35636b66', games=872,
    pin_document_sha256='e5c925e20e82a46dea2183d547d80c5b6146070c0003d8357bc3174cb7bc5999'))
MAX_ROSTER = 64 * 1024 * 1024
MAX_PINS = 1024 * 1024


class ControlError(ValueError):
    pass


def need(condition, message):
    if not condition:
        raise ControlError(message)


def entrance(fn):
    @functools.wraps(fn)
    def checked(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except ControlError:
            raise
        except (ValueError, TypeError, KeyError, IndexError, AttributeError, OverflowError) as error:
            raise ControlError('invalid matched-control evidence: ' + str(error)) from error
    return checked


# ---- recipe -------------------------------------------------------------------------------------------------------------------

def registered_recipe():
    """A fresh copy of the registered recipe (callers can never reach the reference)."""
    return dict(_RECIPE_ITEMS)


def check_recipe(recipe):
    """The registered incumbent recipe, exactly (no v5 schedule, no five-percent warm-up)."""
    reference = dict(_RECIPE_ITEMS)
    need(isinstance(recipe, (dict, types.MappingProxyType)) and set(recipe) == set(reference), 'complete matched-control recipe required')
    for key, value in reference.items():
        need(type(recipe[key]) is type(value) and recipe[key] == value, f'matched-control recipe differs: {key}')
    return dict(recipe)


def lr_factor(step, warmup, total, floor):
    """The incumbent's LambdaLR factor: linear warm-up over a FIXED update count, then cosine to ``floor`` (10%)."""
    if step < warmup:
        return (step + 1) / warmup
    return floor + (1 - floor) * .5 * (1 + math.cos(math.pi * min(1., (step - warmup) / max(1, total - warmup))))


def improves(best, candidate):
    """Selection rule: strictly lower full-label validation NLL; the earlier step (including step 0) wins a tie."""
    return candidate['val_nll'] < best['val_nll']


def schedule(n_train, recipe, max_steps=None, batch=None):
    """(steps_per_epoch, total updates, epochs) of the incumbent's loop."""
    need(type(n_train) is int and n_train > 0, 'nonempty training population required')
    batch = recipe['batch'] if batch is None else batch
    need(type(batch) is int and batch > 0, 'positive batch required')
    spe = math.ceil(n_train / batch)
    total, epochs = spe * recipe['epochs'], recipe['epochs']
    if max_steps is not None:
        need(type(max_steps) is int and 0 < max_steps <= total, 'bounded diagnostic step cap required')
        total, epochs = max_steps, math.ceil(max_steps / spe)
    return spe, total, epochs


# ---- content digests ----------------------------------------------------------------------------------------------------------------

def content_sha256(arrays, select=None):
    """Canonical digest of the finalized fitting population (or the rows ``select`` picks, in order).

    For each of ``CONTENT_FIELDS`` in order: the canonical JSON header {name, dtype, shape} and the
    C-order bytes, each preceded by its length as 8 little-endian bytes. A dtype other than the declared
    one, a field with another row count, ``row_id`` other than [n, 32] uint8 (B's sha256 row identity),
    ``legal`` other than [n, 9] or ``bench_perm`` other than [n, 5] refuses. ``select`` is a boolean row
    mask (the validation subset uses role == 1).
    """
    _require_row_ids(arrays['row_id'])
    n = len(arrays['row_id'])
    h = hashlib.sha256(CONTENT_SCHEMA.encode())
    for name, dtype in CONTENT_FIELDS:
        value = np.asarray(arrays[name])
        need(value.dtype.str == dtype, f'content field {name} must be {dtype}, not {value.dtype.str}')
        need(value.ndim >= 1 and len(value) == n and value.shape[1:] == CONTENT_TRAILING.get(name, value.shape[1:]),
             f'content field {name} has shape {value.shape}')
        if select is not None:
            value = value[select]
        value = np.ascontiguousarray(value)
        header = contract.canonical(dict(name=name, dtype=dtype, shape=list(value.shape)))
        raw = value.tobytes()
        for part in (header, raw):
            h.update(len(part).to_bytes(8, 'little')); h.update(part)
    return h.hexdigest()


def _require_row_ids(row_id):
    """Exactly B's representation: 2-D uint8, one 32-byte sha256 row identity per row, never truncated."""
    need(isinstance(row_id, np.ndarray) and row_id.dtype == np.uint8 and row_id.ndim == 2 and row_id.shape[1] == ROW_ID_BYTES,
         'row identities must be 2-D uint8 with 32 bytes per row')


def validation_sha256(arrays):
    return content_sha256(arrays, np.asarray(arrays['role']) == ROLE_CODES.index('validation'))


def rows_sha256(row_id, role):
    """Ordered row identities with their roles (the block order the scoring producer reproduces)."""
    _require_row_ids(row_id)
    role = np.asarray(role)
    need(role.dtype == np.int64 and role.shape == (len(row_id),), 'one int64 role per row required')
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(row_id).tobytes()); h.update(np.ascontiguousarray(role).tobytes())
    return h.hexdigest()


def roster_sha256(roster):
    return hashlib.sha256(contract.canonical(sorted(roster))).hexdigest()


# ---- pins -----------------------------------------------------------------------------------------------------------------------

def _file_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1 << 22), b''):
            h.update(block)
    return h.hexdigest()


@entrance
def read_pins(path, sha256):
    """The one pinned record of every identity the control depends on (its own digest is the parameter)."""
    contract.digest(sha256)
    pins = json.loads(contract.pinned_bytes(path, limit=MAX_PINS, expected=sha256))
    need(type(pins) is dict and set(pins) == set(PIN_KEYS) and pins['schema'] == PINS_SCHEMA, 'matched-control pin record required')
    need(type(pins['store']) is dict and set(pins['store']) == set(STORE_PIN_KEYS), 'store pins required')
    need(type(pins['roster']) is dict and set(pins['roster']) == set(ROSTER_PIN_KEYS), 'roster pins required')
    for value in (pins['store']['store_sha256'], pins['store']['dataset_sha256'], pins['store']['manifest_sha256'],
                  pins['roster']['file_sha256'], pins['roster']['membership_sha256'], pins['roster']['pin_document_sha256'],
                  pins['extractor_sha256'],
                  pins['base_checkpoint_sha256'], pins['source_archive_sha256']):
        contract.digest(value)
    need(type(pins['store']['binding']) is dict, 'pinned dataset binding required')
    need(pins['store']['binding'].get('calculator') is None, 'the control reads a calculator-off store')
    need(type(pins['roster']['games']) is int and pins['roster']['games'] > 0, 'pinned roster size required')
    if pins['build_pin_sha256'] is not None:          # absent only for a diagnostic fit
        contract.digest(pins['build_pin_sha256'])
    return pins


@entrance
def read_roster(path, pins, pin_document):
    """The validation roster: sorted unique canonical ``human:``-prefixed game ids, whose membership digest
    sha256(canonical(sorted ids)) must equal the pinned registered roster. The roster pin document itself is
    rehashed against ``pin_document_sha256`` and must name the same membership digest and size."""
    raw = contract.pinned_bytes(path, limit=MAX_ROSTER, expected=pins['roster']['file_sha256'])
    games = json.loads(raw)
    need(type(games) is list and all(type(g) is str and g.startswith(ROSTER_PREFIX) for g in games) and games == sorted(set(games)),
         'roster file must be the sorted unique canonical human: game ids')
    need(len(games) == pins['roster']['games'] and roster_sha256(games) == pins['roster']['membership_sha256'],
         'validation roster differs from the pinned registered roster')
    document = json.loads(contract.pinned_bytes(pin_document, limit=MAX_PINS, expected=pins['roster']['pin_document_sha256']))
    need(type(document) is dict and document.get('roster_sha256') == pins['roster']['membership_sha256']
         and document.get('games') == pins['roster']['games'], 'roster pin document differs from the pin record')
    return frozenset(games)


def tables_identity(tables):
    """The reconstruction identities the store's dataset binding declares (``v5_reply_prepare.resource_identity``)."""
    from dataclasses import asdict
    from . import v5_reply_prepare as prep
    return dict(source_sha256=contract.sha({'pinned_source_hash': tables.source.metadata.source_hash}),
                dex_sha256=contract.sha(prep._resource_value(tables.dex)),
                reconstruction_sha256=contract.sha(prep._resource_value(dict(gen=tables.gen, gender=tables.gender,
                    universes={k: asdict(v) for k, v in tables.universes.items()},
                    move_metadata=tables.source.move_metadata, species_metadata=tables.source.species_metadata))))


MAX_MODEL_FILE = 2 * 1024 * 1024 * 1024


class _PinnedFile:
    """The pinned bytes of a model file, read once, verified, and exposed only as a private copy of those bytes.

    The loaders take paths; they load the private copy, so the caller's path is never reopened after hashing.
    """
    def __init__(self, path, sha256):
        self.raw = contract.pinned_bytes(path, limit=MAX_MODEL_FILE, expected=sha256)

    def __enter__(self):
        import tempfile
        self._directory = tempfile.TemporaryDirectory(prefix='control-pinned-')
        path = Path(self._directory.name)/'pinned.pt'
        with open(path, 'xb') as stream:
            stream.write(self.raw)
        return path

    def __exit__(self, *_):
        self._directory.cleanup()


@entrance
def load_encoder(extractor, pins, *, showdown_root, node):
    """The incumbent extractor (read once from its pinned bytes) and the reconstruction tables (equal to the store's
    declared resources)."""
    from . import g3rb_views as old
    try:
        pinned = _PinnedFile(extractor, pins['extractor_sha256'])
    except ValueError as error:
        raise ControlError('extractor differs from its pin') from error
    tables = old.Tables(showdown_root, node)
    declared = pins['store']['binding']['resources']
    identity = tables_identity(tables)
    need(all(identity[k] == declared[k] for k in identity), 'reconstruction tables differ from the store binding')
    with pinned as path:
        return tables, old.load_model(str(path), showdown_root)


@entrance
def load_base(path, pins):
    """The base trunk, read once from its pinned bytes."""
    from pokezero.neural_policy import load_transformer_checkpoint
    try:
        pinned = _PinnedFile(path, pins['base_checkpoint_sha256'])
    except ValueError as error:
        raise ControlError('base trunk differs from its pin') from error
    with pinned as copy:
        base, _ = load_transformer_checkpoint(copy, map_location='cpu')
    return base.eval()


# ---- corrected-request reconstruction (the reviewed private route, unchanged in substance) ----------------------------------------

@entrance
def target(censor, label, legal, forced):
    legal = np.asarray(legal)
    need(legal.dtype == np.bool_ and legal.shape == (9,) and legal.any(), 'nine-action legal mask required')
    need(type(forced) is bool and type(label) in (int, np.int64, np.int32), 'typed target and forced flag required')
    if censor in PARTIAL:
        need(not forced and legal[:4].any() and int(label) == -1, 'partial must be an ordinary move target')
        return -1, True
    need(censor == 'none', 'unsupported target class')
    need(0 <= label < 9 and legal[label], 'full target outside legal set')
    return int(label), False


def _key(row):
    values = tuple(row[name] for name in ('imputation', 'decision', 'seat'))
    need(all(type(v) in (int, np.int64, np.int32) and v >= 0 for v in values), 'typed stable decision key required')
    need(values[0] == 0 and values[2] in (0, 1), 'one-imputation control required')
    return tuple(map(int, values))


@entrance
def reconstruct(tables, model, row, admitted):
    """v4 observations for exactly the supplied frozen-A fitting rows of one game, in their order.

    ``model`` is ``g3rb_views.load_model(<incumbent extractor>)`` (spec, masks, vocabulary). Every
    full label and legal bit must agree across encoders; a discrepancy fails, it never drops a row.
    """
    from . import g3rb_views as old
    from pokezero.policy_opponent_view import build_policy_opponent_view
    from pokezero.teacher_capture import action_index_from_choice_string
    need(tuple(frozen.PARTIAL_CENSORS) == PARTIAL, 'frozen partial vocabulary changed')
    need(type(admitted) is list and len(admitted) <= 65536, 'bounded admitted rows required')
    expected = {}
    for value in admitted:
        key = _key(value)
        need(key not in expected and int(value['replay']) == row['index'], 'duplicate or foreign admitted decision')
        censor = frozen.CENSORS[int(value['censor'])]
        target(censor, value['label'], value['obs']['legal_action_mask'], bool(value['forced']))
        expected[key] = value
    decisions = frozen.human_decisions(tables, row, imputations=1)
    output = {}
    for decision in decisions:
        key = (decision['imputation'], decision['decision'], int(decision['seat'][1]) - 1)
        if key not in expected:
            continue
        need(not decision['causes'] and decision['request'] is not None, 'admitted key is now refused')
        value = expected[key]
        need(decision['turn'] == value['turn'] and old.KINDS.index(decision['kind']) == value['kind'], 'decision identity changed')
        request = decision['request']
        public = old.seat_lines(frozen.human_encoding_lines(decisions.lines[:decision['end']]), decision['seat'])
        view = build_policy_opponent_view(public_lines=public, hp_visibility={'p1': 'exact', 'p2': 'exact'},
            sampled_self_request=request, opponent_slot=decision['seat'], battle_id=str(row['id']),
            battle_seed=0, format_id=old.FORMAT, set_source=tables.source,
            spec=model['spec'], feature_masks=model['masks'])
        obs = view.observation(category_vocab=model['vocab'], dex=tables.dex)
        legal = np.asarray(obs.legal_action_mask, bool)
        need(np.array_equal(legal, value['obs']['legal_action_mask']), 'v4/v5 corrected legal mask differs')
        censor = frozen.CENSORS[int(value['censor'])]
        if censor == 'none':
            choice = old.choice(request, decision['label'])
            action = action_index_from_choice_string(view.state, choice)
            need(action == int(value['label']), 'v4/v5 full target differs')
        else:
            need(censor == decision['censor'], 'partial censor identity differs')
            action = -1
        label, partial = target(censor, action, legal, bool(value['forced']))
        output[key] = dict(categorical_ids=np.asarray(obs.categorical_ids, np.int32),
            numeric_features=np.asarray(obs.numeric_features, np.float32),
            token_type_ids=np.asarray(obs.token_type_ids, np.int16),
            attention_mask=np.asarray(obs.attention_mask, bool), legal=legal,
            label=label, partial=partial, censor=int(value['censor']),
            replay=int(value['replay']), seat=key[2], turn=int(value['turn']),
            kind=int(value['kind']), imputation=key[0], decision=key[1],
            rating=float(value['rating']))
    need(set(output) == set(expected), 'not every admitted row reconstructed')
    return [output[_key(value)] for value in admitted]


# ---- population (streamed per game) --------------------------------------------------------------------------------------------

def _plan(snapshot):
    """Per role, each game's in-role row indices in first-appearance order (reads only bounded chunks)."""
    plan = []
    for role in ROLE_CODES:
        n = snapshot.count(role); games = {}
        for lo in range(0, n, contract.MAX_ROWS):
            idx = np.arange(lo, min(n, lo + contract.MAX_ROWS), dtype=np.int64)
            ordinals = snapshot.batch(role, idx)['game']
            for ordinal in ordinals[np.sort(np.unique(ordinals, return_index=True)[1])].tolist():
                games.setdefault(int(ordinal), []).append(idx[ordinals == ordinal])
        plan += [(role, ordinal, np.concatenate(parts)) for ordinal, parts in games.items()]
    return plan


@entrance
def materialize(snapshot, sources, *, tables, model, roster):
    """The finalized control population from a fit snapshot: (arrays, census). Internal to ``train_control``.

    ``sources(ordinal)`` returns a human game's exact declared source bytes (verified against
    ``input_sha256``). ``roster`` is the pinned base-only validation roster.
    """
    need(getattr(snapshot, 'purpose', None) == 'fit' and snapshot.allowed_roles == frozenset(ROLE_CODES),
         'a fit snapshot is required for the control population')
    games = snapshot.dataset.read()['games']
    plan = _plan(snapshot)
    human = [(role, o, idx) for role, o, idx in plan if games[o]['origin'] == 'human']
    census = dict(archive_rows_not_consumed=int(sum(len(idx) for role, o, idx in plan if games[o]['origin'] != 'human')),
                  human_games={r: sum(1 for role, _, _ in human if role == r) for r in ROLE_CODES},
                  roster_sha256=roster_sha256(roster), fitting_receipt=snapshot.fitting_receipt())
    total = int(sum(len(idx) for _, _, idx in human))
    need(census['human_games']['train'] and census['human_games']['validation'], 'nonempty human train and validation populations required')
    arrays = None; position = 0
    for role, ordinal, idx in human:
        game = games[ordinal]
        need(game['role'] == role, 'row role differs from its declared game role')
        if role == 'validation':
            need(game['game_id'] in roster, 'validation game outside the original base-only validation roster')
        else:
            need(game['game_id'] not in roster, 'a validation-roster game cannot be a training game')
        raw = sources(ordinal)
        need(isinstance(raw, bytes) and hashlib.sha256(raw).hexdigest() == game['input_sha256'], 'exact declared human source bytes required')
        source = json.loads(raw)
        need(source['id'] == game['native_id'] and int(source['index']) == game['source_index'], 'source identity differs')
        need(len(idx) <= contract.MAX_ROWS, 'one game exceeds the bounded batch')
        stored = snapshot.batch(role, idx)
        admitted = []
        for i in range(len(idx)):
            item = {k: stored[k][i] for k in contract.SCALARS}
            item['obs'] = {'legal_action_mask': stored['legal_action_mask'][i]}
            admitted.append(item)
        corrected = reconstruct(tables, model, source, admitted)
        need(len(corrected) == len(idx), 'row dropped')
        if arrays is None:
            arrays = {k: np.empty((total,) + np.asarray(v).shape, np.asarray(v).dtype) for k, v in corrected[0].items()}
            arrays.update(row_id=np.empty((total,) + stored['row_id'].shape[1:], np.uint8), game=np.empty(total, np.int64),
                          role=np.empty(total, np.int64))
        for i, value in enumerate(corrected):
            row_id = np.asarray(stored['row_id'][i], np.uint8)
            need(row_id.tobytes() == contract.row_id(game['game_id'], value['seat'], value['decision'], 0), 'stable row identity differs')
            for k, v in value.items():
                arrays[k][position] = v
            arrays['row_id'][position] = row_id; arrays['game'][position] = ordinal
            arrays['role'][position] = ROLE_CODES.index(role); position += 1
    need(position == total, 'population incomplete')
    arrays = finalize(arrays)
    census['rows_sha256'] = rows_sha256(arrays['row_id'], arrays['role'])
    census['population_sha256'] = content_sha256(arrays)
    census['validation_sha256'] = validation_sha256(arrays)
    census['roles'] = census_of(arrays)
    return arrays, census


@entrance
def finalize(arrays):
    """Incumbent finalization in place on the whole control block: float32, redaction, seed-0 bench permutation, partial, band."""
    roles = arrays['role']
    need(len(roles) and (np.diff(roles) >= 0).all(), 'canonical order (train rows, then validation rows) required')
    arrays['numeric_features'] = arrays['numeric_features'].astype(np.float32, copy=False)
    arrays['label'] = arrays['label'].astype(np.int64, copy=False)
    arrays['censor'] = arrays['censor'].astype(np.int64, copy=False)
    hr.redact_own_credit(arrays['numeric_features'])
    arrays['bench_perm'] = hr.shuffle_bench(arrays, 0).astype(np.int64, copy=False)
    partial_codes = [frozen.CENSORS.index(c) for c in PARTIAL]
    partial = np.isin(arrays['censor'], partial_codes) & arrays['legal'][:, :hr.MOVES].any(1) & (arrays['label'] < 0)
    need(np.array_equal(partial, arrays.pop('partial').astype(bool)), 'partial targets differ from the three registered classes')
    arrays['partial'] = partial
    arrays['band'] = hr.band_of(arrays['rating']).astype(np.int64, copy=False)
    need(np.isfinite(arrays['numeric_features']).all(), 'nonfinite control input')
    full = ~partial
    need(((arrays['label'][full] >= 0) & arrays['legal'][np.flatnonzero(full), arrays['label'][full]]).all(),
         'full label outside the corrected legal set')
    need((full & (roles == 1)).any(), 'no full-label validation row: selection is undefined')
    return arrays


def census_of(arrays):
    out = {}
    for code, role in enumerate(ROLE_CODES):
        m = arrays['role'] == code
        out[role] = dict(rows=int(m.sum()), games=int(len(np.unique(arrays['game'][m]))),
                         partial={c: int((m & (arrays['censor'] == frozen.CENSORS.index(c))).sum()) for c in PARTIAL},
                         full=int((m & ~arrays['partial']).sum()))
    return out


# ---- the control's numerics ----------------------------------------------------------------------------------------------------

# The registered control numerics are track 1's asserted set (``v5_reply_worker.effective_numerics``: fp32,
# fatal deterministic algorithms, highest matmul precision, TF32 off, deterministic cuDNN, no autocast, cuBLAS,
# no BLAS overrides, the deterministic cuBLAS workspace and a positive effective cuBLASLt workspace on an
# accelerator) with ONE difference: the attention fast path is expected OFF, because the control mirrors the
# incumbent's exact-attention setting (``human_reply_train.set_exact``).
CONTROL_MHA_FASTPATH = False


def control_numerics(device, threads):
    """The control fit's one numerics record: track 1's own read-back, asserted, with the fast path expected OFF."""
    from . import v5_reply_worker as worker
    try:
        record = worker.effective_numerics(device, threads, mha_fastpath=CONTROL_MHA_FASTPATH)
    except ValueError as error:
        raise ControlError('control numerics differ from the registered set: ' + str(error)) from error
    need(record['blas']['mha_fastpath'] is CONTROL_MHA_FASTPATH, 'control numerics differ from the registered set: mha_fastpath')
    return record


# ---- the entrance -------------------------------------------------------------------------------------------------------------------

def _diagnostic(mode, overrides, device):
    need(mode in MODES, 'explicit control mode required')
    if mode == 'registered':
        need(overrides is None, 'registered control fits use the exact recipe')
        need(type(device) is str and device.startswith('cuda:') and device[5:].isdigit(), 'registered control fits require an accelerator')
        return {}
    need(type(overrides) is dict and overrides and set(overrides) <= set(DIAGNOSTIC_KEYS)
         and all(type(v) is int and v > 0 for v in overrides.values()), 'explicit bounded diagnostic overrides required')
    return dict(overrides)


@entrance
def train_control(*, pins, pins_sha256, store, roster, roster_pin, extractor, base_checkpoint, source_archive, showdown_root, node,
                  sources, mode, out, resume, device, threads, build_pin=None, registered_pins=None, registered_pins_sha256=None,
                  stop_after=None, diagnostic_overrides=None,
                  log=print):
    """The single entrance to a matched-control fit (module docstring). Every identity comes from the pinned record.

    The incumbent's exact settings disable the process-global attention fast path for the fit; the entrance
    restores the caller's setting when it returns or refuses, so the worker's configuration (which requires
    the default fast path at entry) holds for the next fit in the same process.
    """
    import torch
    fastpath = torch.backends.mha.get_fastpath_enabled()
    try:
        return _entrance(pins=pins, pins_sha256=pins_sha256, store=store, roster=roster, roster_pin=roster_pin, extractor=extractor,
                         base_checkpoint=base_checkpoint, source_archive=source_archive, showdown_root=showdown_root, node=node,
                         sources=sources, mode=mode, out=out, resume=resume, device=device, threads=threads, build_pin=build_pin,
                         registered_pins=registered_pins, registered_pins_sha256=registered_pins_sha256,
                         stop_after=stop_after, diagnostic_overrides=diagnostic_overrides, log=log)
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)


def _entrance(*, pins, pins_sha256, store, roster, roster_pin, extractor, base_checkpoint, source_archive, showdown_root, node,
              sources, mode, out, resume, device, threads, build_pin, registered_pins, registered_pins_sha256, stop_after,
              diagnostic_overrides, log):
    from . import v5_reply_store, v5_reply_train as fit, v5_reply_worker as worker
    import torch
    diagnostic = _diagnostic(mode, diagnostic_overrides, device)
    need(type(resume) is bool, 'explicit resume decision required')
    need(stop_after is None or (type(stop_after) is int and stop_after > 0), 'stop_after must be None or a positive update count')
    need(callable(sources), 'a source reader is required')
    out = Path(out)
    if resume:
        need((out/fit.POINTER).is_file(), 'explicit resume requires a published control generation')
    else:
        need(not out.exists() or not any(out.iterdir()), 'existing run output requires explicit resume')
    p = read_pins(pins, pins_sha256)
    # The build head (Captain 15:10): the pinned record carries the build pin's digest (one source of truth); the
    # pin's bytes are read once here and checked by the v5 trainer's own require_build_head before any store access.
    if mode == 'registered':
        need(p['build_pin_sha256'] is not None and build_pin is not None, 'a registered control fit requires the pinned build head')
        # The registered build-pin digest comes from the Captain's pins file (via the launcher), never from the job.
        need(registered_pins is not None and registered_pins_sha256 is not None,
             "a registered control fit takes its build-pin digest from the Captain's registered pins file")
        need(fit.registered_build_pin_sha256(registered_pins, registered_pins_sha256) == p['build_pin_sha256'],
             "the pinned record's build pin is not the Captain's registered build pin")
    else:
        need(registered_pins is None and registered_pins_sha256 is None, 'the registered pins file is for registered fits only')
    if p['build_pin_sha256'] is None:
        need(build_pin is None, 'a build pin requires its digest in the pinned record')
        build = None                                    # a diagnostic fit without a build head records it absent
    else:
        need(build_pin is not None, 'the pinned record names a build head: its pin is required')
        build = fit.require_build_head(p['store']['binding'], build_pin=contract.read_bytes(build_pin, limit=fit.MAX_BUILD_PIN),
                                       build_pin_sha256=p['build_pin_sha256'])
        need(mode != 'registered' or build['purpose'] == 'registered', 'a registered control fit refuses a diagnostic-purpose build pin')
    if mode == 'registered':
        need(all(p['roster'][k] == v for k, v in REGISTERED_ROSTER.items()),
             'a registered control fit selects on the pinned registered roster (872 human: game ids)')
    recipe = registered_recipe()
    # Track 1's entry configuration and its own check (which requires the default attention fast path), then the
    # incumbent's exact-attention setting on top. Configure's record is not kept: the fit reads back its own.
    worker.configure(device, threads, recipe['seed'])
    hr.set_exact(torch)
    archive = worker.SourceArchive(source_archive, p['source_archive_sha256'])
    validation_roster = read_roster(roster, p, roster_pin)
    tables, model = load_encoder(extractor, p, showdown_root=showdown_root, node=node)
    base = load_base(base_checkpoint, p)
    s = p['store']
    fit.require_fit_roles(store, store_sha256=s['store_sha256'], dataset_sha256=s['dataset_sha256'],
                          manifest_sha256=s['manifest_sha256'], expected_binding=s['binding'])
    with v5_reply_store.load_store(store, store_sha256=s['store_sha256'], dataset_sha256=s['dataset_sha256'],
            expected_binding=s['binding'], purpose='fit', expected_target=None, qualification=None) as snapshot:
        receipt = snapshot.fitting_receipt()
        need(receipt['dataset_sha256'] == s['dataset_sha256'] and receipt['manifest_sha256'] == s['manifest_sha256'],
             'store fitting receipt differs from the pinned store')
        need(snapshot.dataset.read()['binding'] == s['binding'], 'store binding differs from its pin')
        arrays, census = materialize(snapshot, sources, tables=tables, model=model, roster=validation_roster)
    need(census['roster_sha256'] == p['roster']['membership_sha256'], 'population roster differs from its pin')
    signature = dict(schema=SIGNATURE_SCHEMA, mode=mode, registered=mode == 'registered', pins_sha256=pins_sha256,
                     recipe=recipe, diagnostic=diagnostic or None, build=build,
                     rows_sha256=census['rows_sha256'], population_sha256=census['population_sha256'],
                     validation_sha256=census['validation_sha256'], roles=census['roles'],
                     archive_rows_not_consumed=census['archive_rows_not_consumed'], fitting_receipt=receipt)
    return _fit(arrays, base, torch=torch, device=device, threads=threads, out=out, resume=resume, signature=signature,
                archive=archive, stop_after=stop_after, log=log)


# ---- the incumbent's loop (private) ----------------------------------------------------------------------------------------------

SERVED_BAND = hr.BANDS.index('unknown')     # 0: the registered served mode (band 'unknown')
SERVED_PREDICT_SIZE = 2048                   # human_reply_train.predict's default batch


def served_predictions(model, store, val_rows, torch, embed_tokens):
    """The selected model's validation probabilities in the SERVED mode, by the scoring producer's routine.

    Exactly ``human_reply_train.predict(model, store, val_rows, torch, embed_tokens, band=0, size=2048)``: the
    store is the whole finalized control block (train then validation; float32 cast, redaction, seed-0 bench
    permutation applied), ``val_rows`` are ``np.flatnonzero(role == 1)`` in the block's canonical order, batches of
    2048 in that order, softmax over legal-masked logits, float32 [n, 9]. Track 3's control scoring producer uses this
    same routine (agreed with track 3); a change here must change it there. Stored output only: checkpoint selection
    stays on each row's own band (``validate``).
    """
    return hr.predict(model, store, val_rows, torch, embed_tokens, band=SERVED_BAND, size=SERVED_PREDICT_SIZE)


def _write(path, raw):
    tmp = path.with_name(path.name + '.tmp'); tmp.write_bytes(raw); os.replace(tmp, path)


def _fit(arrays, base, *, torch, device, threads, out, resume, signature, archive, stop_after, log):
    """hrs_entry.run_arm at the incumbent's commit, on the bound control population.

    State is published as the v5 trainer's digest-bound generations (``v5_reply_train.publish_generation`` /
    ``read_generation``): state.pt (training state), selected.pt (the selected model) and predictions.npy (its
    validation probabilities, own band), under a document that carries the signature. Track 1's file inventory is kept
    exact: in the COMPLETE generation only, selected.pt also carries ``served_predictions`` (a uint8 tensor of the .npy bytes of the
    selected model's validation probabilities in the served mode, band 0, from ``served_predictions``) and the
    document carries their ``served_predictions_sha256``. Stored output only: it never enters selection. The first generation (step 0,
    before any update) binds the population and the numerics record.
    """
    from . import v5_reply_train as fit, v5_reply_worker as worker
    recipe = check_recipe(signature['recipe'])
    diagnostic = dict(signature['diagnostic'] or {})
    registered = signature['registered']
    need(registered == (signature['mode'] == 'registered') and (not registered or not diagnostic), 'registered fits take no overrides')
    # The arrays the loop is handed must be the population the signature binds, before the first update.
    need(content_sha256(arrays) == signature['population_sha256'] and validation_sha256(arrays) == signature['validation_sha256'],
         'population differs from its bound content digest')
    need(rows_sha256(arrays['row_id'], arrays['role']) == signature['rows_sha256'], 'population order differs from its binding')
    # The ONE numerics record: read back here, in the fit, and required to be the registered control set.
    numerics = control_numerics(device, threads)
    signature = contract.document(contract.canonical(dict(signature, worker=fit.worker_context(archive, numerics))))
    signature_sha256 = contract.sha(signature)

    def recheck():
        archive.verify_modules()
        current = control_numerics(device, threads)
        differs = sorted(k for k in set(current) | set(numerics) if current.get(k) != numerics.get(k))
        need(not differs, 'effective control numerics changed during the fit: ' + ', '.join(differs))

    rows = dict(train=np.flatnonzero(arrays['role'] == 0), val=np.flatnonzero(arrays['role'] == 1))
    need(len(rows['train']) and len(rows['val']) and len(rows['train']) + len(rows['val']) == len(arrays['role']),
         'train and validation roles only')
    need(rows['train'].max() < rows['val'].min(), 'canonical role order required')
    need((~arrays['partial'][rows['val']]).any(), 'no full-label validation row: selection is undefined')
    torch.manual_seed(recipe['seed']); rng = np.random.default_rng(recipe['seed'])
    HumanReply, embed_tokens = hr.build(torch)
    store = hr.Store(arrays, torch, device)
    probe = rows['val'][:4096]
    champion_probe = hr.predict(HumanReply(base).to(device), store, probe, torch, embed_tokens, base_only=True)
    model = HumanReply(base, bands=recipe['bands'], history=recipe['history'], events=recipe['events'],
                       ignore_gender=recipe['ignore_gender']).to(device)
    wrapped = hr.predict(model, store, probe, torch, embed_tokens); plain = hr.predict(model, store, probe, torch, embed_tokens, base_only=True)
    identity = float(np.abs(wrapped - plain).max()); gender_blind_change = float(np.abs(plain - champion_probe).max())
    need(identity <= hr.IDENTITY_TOLERANCE, f'the untrained wrapper differs from the champion by {identity}')
    new = model.new_parameters(); new_ids = {id(q) for q in new}
    groups = [dict(params=[q for q in model.parameters() if id(q) not in new_ids], lr=recipe['lr'])]
    if new:
        groups.append(dict(params=new, lr=recipe['new_lr']))
    optimizer = torch.optim.AdamW(groups, weight_decay=recipe['weight_decay'])
    batch = diagnostic.get('batch', recipe['batch'])
    spe, total, epochs = schedule(int(len(rows['train'])), recipe, diagnostic.get('max_steps'), batch)
    warmup, eval_every, floor = recipe['warmup'], recipe['eval_every'], recipe['final_lr_fraction']
    ckpt_every = diagnostic.get('ckpt_every', recipe['ckpt_every'])
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda q: lr_factor(q, warmup, total, floor))
    generator = torch.Generator(device=device); generator.manual_seed(recipe['seed'])
    cuda = str(device).startswith('cuda')

    def validate():
        prob = hr.predict(model, store, rows['val'], torch, embed_tokens)
        v = arrays['partial'][rows['val']]; nl = hr.label_nll(prob, arrays['label'][rows['val']], v)
        result = dict(val_nll=float(nl[~v].mean()), val_partial_nll=float(nl[v].mean()) if v.any() else None)
        need(math.isfinite(result['val_nll']) and (result['val_partial_nll'] is None or math.isfinite(result['val_partial_nll'])),
             'validation NLL is not finite: selection refused')
        return result, prob

    def npy(array):
        import io
        buffer = io.BytesIO(); np.save(buffer, np.ascontiguousarray(array, np.float32), allow_pickle=False)
        return buffer.getvalue()

    cpu_state = lambda: {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    step = 0; losses = []; epoch0 = 0; lo0 = 0; order = None; resumed_from = None; previous = None
    traced = {1, warmup, warmup + 1, eval_every, total}; applied_lr = {}
    if resume:
        document, files, previous = fit.read_generation(out)
        recorded = document['signature'].get('worker') if type(document.get('signature')) is dict else None
        differs = worker.context_differences(recorded, signature['worker'])
        need(not differs, 'resume under a different worker context: ' + ', '.join(differs))
        need(document['signature'].get('mode') == signature['mode'], 'the verified generation was fitted in another mode')
        need(document['signature_sha256'] == signature_sha256 and document['signature'] == signature,
             'control signature differs from the started run: refusing to resume')
        recovering = bool(document['complete'])
        if recovering:          # export recovery: the complete generation exists, its export was interrupted
            need(not (out/'report.json').exists(), 'the control fit is already complete and exported')
        state = fit._load_torch(files['state.pt'])
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        rng.bit_generator.state = state['numpy_rng']; torch.set_rng_state(state['torch_rng'])
        if cuda:
            torch.cuda.set_rng_state(state['cuda_rng'], device)
        generator.set_state(state['generator'])
        step, losses, epoch0, lo0 = state['step'], list(state['losses']), state['epoch'], state['lo']
        order = None if state['order'] is None else state['order'].numpy()
        need(step == document['step'], 'generation state differs from its document')
        best, history = document['best'], document['history']
        resumed_from = document['resumed_from_step'] if recovering else step
        applied_lr = {int(k): v for k, v in document['applied_lr'].items()}
        selected = fit._load_torch(files['selected.pt'])
        need(selected['step'] == best['step'], 'selected model differs from the generation record')
        best_state = selected['model']; predictions_raw = files['predictions.npy']
        served = selected.get('served_predictions')        # the .npy bytes as a uint8 tensor (weights-only loadable)
        served_raw = None if served is None else bytes(served.numpy().tobytes())
        need((served_raw is not None) == recovering and ('served_predictions_sha256' in document) == recovering,
             'served-mode predictions belong to the complete generation only')
        need(not recovering or (type(served_raw) is bytes
                                and hashlib.sha256(served_raw).hexdigest() == document['served_predictions_sha256']),
             'served-mode predictions differ from the generation record')
        log(dict(event='EXPORT_RECOVERY' if recovering else 'RESUMED', step=step))
    else:
        recovering = False; served_raw = None
        v, prob = validate()
        best = dict(step=0, **v); best_state = cpu_state(); predictions_raw = npy(prob)   # step 0 is eligible
        history = [dict(step=0, epoch=0., **v)]
        log(dict(event='EVAL', **history[-1]))

    def publish(epoch, lo, complete=False):
        nonlocal previous
        recheck()
        state = dict(model=cpu_state(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                     numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(device) if cuda else None, generator=generator.get_state(),
                     step=step, losses=losses, epoch=epoch, lo=lo, order=None if order is None else torch.as_tensor(order))
        selected = dict(model=best_state, step=best['step'])
        document = dict(schema=fit.GENERATION_SCHEMA, signature=signature, signature_sha256=signature_sha256, step=step,
                        complete=complete, best=best, history=history, applied_lr={str(k): w for k, w in sorted(applied_lr.items())},
                        resumed_from_step=resumed_from, previous=previous)
        if complete:
            need(type(served_raw) is bytes, 'the complete generation requires the served-mode predictions')
            selected['served_predictions'] = torch.frombuffer(bytearray(served_raw), dtype=torch.uint8).clone()
            document['served_predictions_sha256'] = hashlib.sha256(served_raw).hexdigest()
        files = {'state.pt': fit._torch_bytes(state), 'selected.pt': fit._torch_bytes(selected), 'predictions.npy': predictions_raw}
        previous = fit.publish_generation(out, document, files)
        return previous

    if not resume:
        out.mkdir(parents=True, exist_ok=True)
        publish(0, 0)          # binds the population and numerics before the first update
    if recovering:
        need(step == total, 'a complete generation must hold the final update')
        final_sha = hashlib.sha256(b''.join(v.numpy().tobytes() for v in state['model'].values())).hexdigest()
        return _export(model, out, torch=torch, recheck=recheck, signature=signature, registered=registered, recipe=recipe,
                       best=best, best_state=best_state, predictions_raw=predictions_raw, served_raw=served_raw,
                       generation=previous, history=history,
                       applied_lr=applied_lr, report=dict(identity=identity, gender_blind_change=gender_blind_change,
                       steps_per_epoch=spe, total_steps=total, resumed_from_step=resumed_from, final_train_state_sha256=final_sha,
                       export_recovered=True))
    done = step >= total
    for epoch in range(epoch0, epochs):
        if done:
            break
        if not (epoch == epoch0 and order is not None):
            order = rng.permutation(rows['train']); lo0 = 0
        for lo in range(lo0, len(order), batch):
            model.train(); idx = torch.as_tensor(order[lo:lo + batch], device=device)
            inputs = store.inputs(idx, embed_tokens, model, dropout=recipe['band_dropout'], generator=generator)
            inputs, legal, label = hr.shuffle_bench_batch(torch, inputs, store.legal[idx], store.label[idx], generator)
            logits = model(**inputs)
            loss = hr.loss_terms(torch, logits, legal, label, store.partial[idx]).mean()
            optimizer.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), recipe['clip'])
            if step + 1 in traced:
                applied_lr[step + 1] = [float(g['lr']) for g in optimizer.param_groups]
            optimizer.step(); scheduler.step()
            losses.append(float(loss.detach())); step += 1
            if step % eval_every == 0 or step == total:
                v, prob = validate()
                history.append(dict(step=step, epoch=round(step / spe, 3), train_loss=float(np.mean(losses)), **v))
                losses = []; log(dict(event='EVAL', **history[-1]))
                if improves(best, v):
                    best = dict(step=step, **v); best_state = cpu_state(); predictions_raw = npy(prob)
            if step < total and (step % ckpt_every == 0 or (stop_after is not None and step == stop_after)):
                publish(epoch, lo + batch)
            if stop_after is not None and step == stop_after and step < total:
                return dict(stopped_at=step, registered=registered, generation_sha256=previous)
            if step >= total:
                done = True; break
        lo0 = 0; order = None if not done else order
    final_sha = hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    # Served-mode predictions of the SELECTED model: load it, predict (eval, no grad, no generator), restore the final
    # state bit for bit, so the complete generation's training state and every existing output are unchanged.
    final_state = cpu_state()
    model.load_state_dict(best_state)
    served_raw = npy(served_predictions(model, store, rows['val'], torch, embed_tokens))
    model.load_state_dict(final_state)
    need(hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest() == final_sha,
         'final training state not restored after the served-mode predictions')
    generation = publish(epoch, 0, complete=True)
    return _export(model, out, torch=torch, recheck=recheck, signature=signature, registered=registered, recipe=recipe,
                   best=best, best_state=best_state, predictions_raw=predictions_raw, served_raw=served_raw,
                   generation=generation, history=history,
                   applied_lr=applied_lr, report=dict(identity=identity, gender_blind_change=gender_blind_change,
                   steps_per_epoch=spe, total_steps=total, resumed_from_step=resumed_from, final_train_state_sha256=final_sha,
                   export_recovered=False))


def _export(model, out, *, torch, recheck, signature, registered, recipe, best, best_state, predictions_raw, served_raw,
            generation, history, applied_lr, report):
    """control.pt and report.json from the complete generation's contents (also the export-recovery path)."""
    model.load_state_dict(best_state)
    need(hr.gender_columns_zero(model), 'gender-blind run: the gender projection columns are not zero')
    best_sha = hashlib.sha256(b''.join(v.numpy().tobytes() for v in best_state.values())).hexdigest()
    recheck()                  # the source modules and numerics, again, before the export is written
    predictions_sha256 = hashlib.sha256(predictions_raw).hexdigest()
    served_sha256 = hashlib.sha256(served_raw).hexdigest()
    control = dict(schema=SCHEMA, signature=signature, registered=registered, state_dict=best_state,
                   generation_sha256=generation, predictions_sha256=predictions_sha256,
                   served_predictions_sha256=served_sha256,
                   wrapper=dict(bands=recipe['bands'], history=recipe['history'], events=recipe['events'],
                                ignore_gender=recipe['ignore_gender']))
    report = dict(report, schema=SCHEMA, registered=registered, signature=signature, history=history, best=best,
                  best_state_sha256=best_sha, generation_sha256=generation, predictions_sha256=predictions_sha256,
                  served_predictions_sha256=served_sha256,
                  applied_lr={str(k): w for k, w in sorted(applied_lr.items())})
    _export_files(out, control, report, torch)
    return report


def _export_files(out, control, report, torch):
    """control.pt, then report.json (the completion marker); each written atomically."""
    tmp = out/'control.pt.tmp'
    torch.save(control, tmp)
    os.replace(tmp, out/'control.pt')
    _write(out/'report.json', json.dumps(report, sort_keys=True, indent=1).encode())
