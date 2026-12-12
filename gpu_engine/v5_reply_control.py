"""Matched-data control: the incumbent's recipe on frozen A's admitted human rows, with corrected requests.

Registration (PREREG.md): the 05:16 UTC matched-control reconstruction amendment, the 06:50 UTC
encoder-drift amendment and the "Mandatory matched-data control" recipe. This is the incumbent's
architecture, encoder, redaction, optimizer, loss and schedule applied to v5's admitted human
population. It is NOT a replication of the incumbent and borrows nothing from the v5 trainer.

Data. The rows come from a verified v5 reply store (``v5_reply_store.load_store(purpose='fit')``):
exactly its human ``train`` and ``validation`` rows, with their stable row identities, decision
ordinals, legal masks, full labels and all three move-partial targets (``cant``,
``fainted_before_acting``, ``executed_move_substituted``). Archive (FP) rows are not part of the
human control and are counted, never consumed. Each human game is re-encoded through the OLD v4
observation interface (``g3rb_views`` + ``policy_opponent_view``) from frozen A's own pre-decision
requests (``reconstruct``). Every legal bit and full label must agree with the store; a single
disagreement fails the whole population. The incumbent redaction (``redact_own_credit``) and the
seed-0 whole-block bench permutation (``human_reply_train.shuffle_bench``) are applied once to the
control population in canonical order (train rows, then validation rows, each in store order).

Selection. Validation is the v5-admissible subset of the original base-only validation roster:
every validation row's game must be in the caller's frozen roster (canonical game ids), and a
validation game outside it refuses. The best checkpoint is the lowest full-label validation NLL over
step 0, every 300 updates and completion, strict ``<`` so the earlier step wins ties.

Training. ``RECIPE`` is fixed and checked: seed 0, 8 epochs, batch 512, trunk 6e-5, new 3e-4,
AdamW weight decay 0.01, gradient clip 1, band dropout 0.15, FIXED 200-update linear warm-up, then
cosine to 10%. The loss is ``human_reply_train.loss_terms``: masked-action NLL for full labels and
``-log P(some legal move)`` for every partial class; the substituted class adds a label category,
not a new loss. A diagnostic run (``diagnostic=...``) may cap steps and checkpoint more often to
prove resume parity; it is marked ``registered=False`` and can never be reported as the control.
Deterministic algorithms are enabled so that an interrupted and resumed run equals an uninterrupted one
bit for bit; this fixes summation order only (the incumbent's own run did not have it).
"""
from __future__ import annotations

import functools
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

from . import human_reply_train as hr
from . import v5_reply_contract as contract
from . import v5_reply_views as frozen

SCHEMA = 'pokezero.reply.matched-control.v1'
PARTIAL = ('cant', 'fainted_before_acting', 'executed_move_substituted')
RECIPE = dict(seed=0, epochs=8, batch=512, lr=6e-5, new_lr=3e-4, weight_decay=0.01, clip=1.0,
              band_dropout=0.15, warmup=200, final_lr_fraction=0.1, eval_every=300, ckpt_every=300,
              bands=True, history=False, events=32, ignore_gender=True)
DIAGNOSTIC_KEYS = ('max_steps', 'ckpt_every', 'stop_at', 'batch', 'deterministic')
# A registered run must bind every input the computation depends on (base, encoder, source, store, roster).
REGISTERED_BINDING = ('base_checkpoint_sha256', 'extractor_sha256', 'source_commit', 'store_sha256', 'dataset_sha256',
                      'manifest_sha256', 'roster_sha256', 'rows_sha256')
DERIVED_BINDING = ('dataset_sha256', 'manifest_sha256', 'roster_sha256', 'rows_sha256')   # never caller-supplied
ROLE_CODES = ('train', 'validation')
COLUMNS = ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask', 'legal', 'label', 'partial',
           'censor', 'band', 'rating', 'replay', 'seat', 'turn', 'kind', 'imputation', 'decision', 'row_id', 'game', 'role')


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

def check_recipe(recipe):
    """The registered incumbent recipe, exactly (no v5 schedule, no five-percent warm-up)."""
    need(isinstance(recipe, dict) and set(recipe) == set(RECIPE), 'complete matched-control recipe required')
    for key, value in RECIPE.items():
        need(type(recipe[key]) is type(value) and recipe[key] == value, f'matched-control recipe differs: {key}')
    return recipe


def lr_factor(step, warmup, total, floor=0.1):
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
    output = {}; requests = {}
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
        requests[key] = request
    need(set(output) == set(expected), 'not every admitted row reconstructed')
    return [output[_key(value)] for value in admitted], requests


# ---- population -------------------------------------------------------------------------------------------------------------------

def _store_rows(snapshot, role):
    n = snapshot.count(role)
    out = {}
    for lo in range(0, n, contract.MAX_ROWS):
        part = snapshot.batch(role, np.arange(lo, min(n, lo + contract.MAX_ROWS), dtype=np.int64))
        for k, v in part.items():
            out.setdefault(k, []).append(v)
    return {k: np.concatenate(v) for k, v in out.items()} if out else {}


@entrance
def population(snapshot, sources, *, tables, model, validation_roster):
    """The control population from a fit snapshot: (row list, census).

    ``sources`` maps a human game ordinal to its exact declared source bytes (``input_sha256``).
    ``validation_roster`` is the frozen set of canonical game ids of the original base-only
    validation roster; any human validation game outside it refuses (foreign rows).
    """
    need(getattr(snapshot, 'purpose', None) == 'fit', 'a fit snapshot is required for the control population')
    need(isinstance(validation_roster, frozenset) and validation_roster
         and all(type(g) is str for g in validation_roster), 'frozen nonempty validation roster required')
    games = snapshot.dataset._declared['games']
    census = {'archive_rows_not_consumed': 0, 'human_games': {'train': 0, 'validation': 0},
              'roster_sha256': roster_sha256(validation_roster), 'fitting_receipt': snapshot.fitting_receipt()}
    rows = []
    for role in ROLE_CODES:
        arrays = _store_rows(snapshot, role)
        if not arrays:
            continue
        ordinals = arrays['game']
        for ordinal in sorted(set(ordinals.tolist()), key=lambda o: int(np.flatnonzero(ordinals == o)[0])):
            game = games[int(ordinal)]
            selected = np.flatnonzero(ordinals == ordinal)
            need(game['role'] == role, 'row role differs from its declared game role')
            if game['origin'] != 'human':
                census['archive_rows_not_consumed'] += int(len(selected))
                continue
            if role == 'validation':
                need(game['game_id'] in validation_roster, 'validation game outside the original base-only validation roster')
            else:
                need(game['game_id'] not in validation_roster, 'a validation-roster game cannot be a training game')
            raw = sources.get(int(ordinal))
            need(isinstance(raw, bytes) and hashlib.sha256(raw).hexdigest() == game['input_sha256'],
                 'exact declared human source bytes required')
            source = json.loads(raw)
            need(source['id'] == game['native_id'] and int(source['index']) == game['source_index'], 'source identity differs')
            admitted = []
            for i in selected:
                item = {k: arrays[k][i] for k in contract.SCALARS}
                item['obs'] = {'legal_action_mask': arrays['legal_action_mask'][i]}
                admitted.append(item)
            corrected, _ = reconstruct(tables, model, source, admitted)
            need(len(corrected) == len(selected), 'row dropped')
            for i, value in zip(selected, corrected):
                value.update(row_id=np.asarray(arrays['row_id'][i], np.uint8), game=int(ordinal), role=ROLE_CODES.index(role))
                need(value['row_id'].tobytes() == contract.row_id(game['game_id'], value['seat'], value['decision'], 0),
                     'stable row identity differs')
                rows.append(value)
            census['human_games'][role] += 1
    need(rows and any(r['role'] == 0 for r in rows) and any(r['role'] == 1 for r in rows),
         'nonempty human train and validation populations required')
    census['rows_sha256'] = rows_sha256(np.stack([r['row_id'] for r in rows]), np.asarray([r['role'] for r in rows]))
    return rows, census


def rows_sha256(row_id, role):
    """Ordered row identities with their roles: what a census asserts about the arrays it produced."""
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(row_id, np.uint8).tobytes()); h.update(np.ascontiguousarray(role, np.int64).tobytes())
    return h.hexdigest()


@entrance
def registered_binding(census, *, pinned_roster_sha256, base_checkpoint_sha256, extractor_sha256, source_commit, store_sha256):
    """The registered run's binding: roster, manifest, dataset and row digests DERIVED from the population census.

    The roster digest must equal a value pinned before the fit (``pinned_roster_sha256``), never one the
    census supplies for itself; the store's fitting receipt supplies the dataset and manifest digests.
    """
    receipt = census['fitting_receipt']
    for value in (pinned_roster_sha256, base_checkpoint_sha256, extractor_sha256, store_sha256,
                  receipt['dataset_sha256'], receipt['manifest_sha256'], census['roster_sha256'], census['rows_sha256']):
        contract.digest(value)
    need(type(source_commit) is str and len(source_commit) == 40, 'full source commit required')
    need(census['roster_sha256'] == pinned_roster_sha256, 'validation roster differs from the pinned registered roster')
    return dict(base_checkpoint_sha256=base_checkpoint_sha256, extractor_sha256=extractor_sha256, source_commit=source_commit,
                store_sha256=store_sha256, dataset_sha256=receipt['dataset_sha256'], manifest_sha256=receipt['manifest_sha256'],
                roster_sha256=census['roster_sha256'], rows_sha256=census['rows_sha256'])


@entrance
def columns(rows):
    """Incumbent finalization on the whole control block: float32, redaction, seed-0 bench permutation, partial, band."""
    need(type(rows) is list and rows, 'nonempty corrected row block required')
    roles = np.asarray([r['role'] for r in rows])
    need((np.diff(roles) >= 0).all(), 'canonical order (train rows, then validation rows) required')
    names = tuple(rows[0])
    need(all(set(r) == set(names) for r in rows), 'corrected column inventory differs')
    arrays = {name: np.stack([np.asarray(r[name]) for r in rows]) for name in names}
    arrays['numeric_features'] = arrays['numeric_features'].astype(np.float32)
    arrays['label'] = arrays['label'].astype(np.int64)
    hr.redact_own_credit(arrays['numeric_features'])
    arrays['bench_perm'] = hr.shuffle_bench(arrays, 0)
    partial_codes = [frozen.CENSORS.index(c) for c in PARTIAL]
    partial = np.isin(arrays['censor'], partial_codes) & arrays['legal'][:, :hr.MOVES].any(1) & (arrays['label'] < 0)
    need(np.array_equal(partial, arrays.pop('partial').astype(bool)), 'partial targets differ from the three registered classes')
    arrays['partial'] = partial
    arrays['band'] = hr.band_of(arrays['rating'])
    need(np.isfinite(arrays['numeric_features']).all(), 'nonfinite control input')
    full = ~partial
    need(((arrays['label'][full] >= 0) & arrays['legal'][np.flatnonzero(full), arrays['label'][full]]).all(),
         'full label outside the corrected legal set')
    return arrays


def roster_sha256(roster):
    return hashlib.sha256(contract.canonical(sorted(roster))).hexdigest()


POPULATION_FIELDS = ('row_id', 'role', 'label', 'partial', 'censor', 'legal', 'categorical_ids', 'numeric_features',
                     'token_type_ids', 'attention_mask', 'bench_perm', 'band')


def population_sha256(arrays):
    """Every trained input and target, in order (row identities, roles, labels, masks, encoded features, bench order)."""
    h = hashlib.sha256()
    for name in POPULATION_FIELDS:
        h.update(name.encode()); h.update(np.ascontiguousarray(arrays[name]).tobytes())
    return h.hexdigest()


def census_of(arrays):
    out = {}
    for code, role in enumerate(ROLE_CODES):
        m = arrays['role'] == code
        out[role] = dict(rows=int(m.sum()), games=int(len(np.unique(arrays['game'][m]))),
                         partial={c: int((m & (arrays['censor'] == frozen.CENSORS.index(c))).sum()) for c in PARTIAL},
                         full=int((m & ~arrays['partial']).sum()))
    return out


# ---- trainer ----------------------------------------------------------------------------------------------------------------------

@entrance
def train(arrays, base, *, torch, device, out, binding, recipe=RECIPE, diagnostic=None, census=None,
          pinned_roster_sha256=None, log=print):
    """The incumbent's loop (hrs_entry.run_arm at the incumbent's commit) on the control population.

    ``binding`` (base/encoder checkpoint digests, source commit, store/dataset digests) is merged with
    the recipe and population digest; a checkpoint whose binding differs is never resumed.
    """
    check_recipe(recipe)
    diagnostic = dict(diagnostic or {})
    need(set(diagnostic) <= set(DIAGNOSTIC_KEYS), 'unknown diagnostic override')
    registered = not diagnostic
    need(isinstance(binding, dict), 'binding required')
    if registered:
        need(all(type(binding.get(k)) is str and binding[k] for k in REGISTERED_BINDING),
             'a registered control run must bind ' + ', '.join(REGISTERED_BINDING))
        # The binding must describe these arrays: compare it with the census that produced them, and the census with the arrays.
        need(isinstance(census, dict), 'a registered control run requires its population census')
        need(pinned_roster_sha256 is not None, 'a registered control run requires the roster pinned before the fit')
        # Rebuild the binding from the census and the pin; the caller's binding must equal it exactly.
        derived = registered_binding(census, pinned_roster_sha256=pinned_roster_sha256,
                                     **{k: binding[k] for k in REGISTERED_BINDING if k not in DERIVED_BINDING})
        need(derived == binding, 'binding differs from the population census, store fitting receipt or roster pin')
        need(census['rows_sha256'] == rows_sha256(arrays['row_id'], arrays['role']), 'census does not describe these arrays')
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    need(not (out/'report.json').exists(), 'control run already complete')
    rows = dict(train=np.flatnonzero(arrays['role'] == 0), val=np.flatnonzero(arrays['role'] == 1))
    need(len(rows['train']) and len(rows['val']) and len(rows['train']) + len(rows['val']) == len(arrays['role']),
         'train and validation roles only')
    need(rows['train'].max() < rows['val'].min(), 'canonical role order required')
    hr.set_exact(torch)
    # Exact resume needs a deterministic gradient: the band table's indexed backward accumulates in thread order
    # otherwise (measured: two identical CPU runs differed only in the band parameter). Summation order only.
    if str(device).startswith('cuda'):
        need(os.environ.get('CUBLAS_WORKSPACE_CONFIG') in (':4096:8', ':16:8'), 'deterministic cuBLAS workspace required')
    deterministic = diagnostic.get('deterministic', True)
    need(type(deterministic) is bool, 'boolean deterministic flag required')
    torch.use_deterministic_algorithms(deterministic)
    torch.manual_seed(recipe['seed']); rng = np.random.default_rng(recipe['seed'])
    computation = {k: v for k, v in diagnostic.items() if k != 'stop_at'}   # an operational stop is not part of the computation
    full_binding = dict(binding, schema=SCHEMA, recipe=recipe, population_sha256=population_sha256(arrays),
                        pinned_roster_sha256=pinned_roster_sha256,
                        diagnostic=computation or None, deterministic_algorithms=deterministic, device=str(device),
                        torch_version=str(torch.__version__), threads=int(torch.get_num_threads()),
                        cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
    HumanReply, embed_tokens = hr.build(torch)
    store = hr.Store(arrays, torch, device)
    probe = rows['val'][:4096]
    champion_probe = hr.predict(HumanReply(base).to(device), store, probe, torch, embed_tokens, base_only=True)
    model = HumanReply(base, bands=recipe['bands'], history=recipe['history'], events=recipe['events'],
                       ignore_gender=recipe['ignore_gender']).to(device)
    wrapped = hr.predict(model, store, probe, torch, embed_tokens); plain = hr.predict(model, store, probe, torch, embed_tokens, base_only=True)
    identity = float(np.abs(wrapped - plain).max()); gender_blind_change = float(np.abs(plain - champion_probe).max())
    need(identity <= hr.IDENTITY_TOLERANCE, f'the untrained wrapper differs from the champion by {identity}')
    new = model.new_parameters(); new_ids = {id(p) for p in new}
    groups = [dict(params=[p for p in model.parameters() if id(p) not in new_ids], lr=recipe['lr'])]
    if new:
        groups.append(dict(params=new, lr=recipe['new_lr']))
    optimizer = torch.optim.AdamW(groups, weight_decay=recipe['weight_decay'])
    batch = diagnostic.get('batch', recipe['batch'])
    spe, total, epochs = schedule(int(len(rows['train'])), recipe, diagnostic.get('max_steps'), batch)
    warmup, eval_every = recipe['warmup'], recipe['eval_every']
    ckpt_every = diagnostic.get('ckpt_every', recipe['ckpt_every'])
    need(type(ckpt_every) is int and ckpt_every > 0, 'positive checkpoint interval required')
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_factor(s, warmup, total, recipe['final_lr_fraction']))
    generator = torch.Generator(device=device); generator.manual_seed(recipe['seed'])
    cuda = str(device).startswith('cuda')

    def validate():
        p = hr.predict(model, store, rows['val'], torch, embed_tokens)
        v = arrays['partial'][rows['val']]; l = arrays['label'][rows['val']]; nl = hr.label_nll(p, l, v)
        return dict(val_nll=float(nl[~v].mean()), val_partial_nll=float(nl[v].mean()) if v.any() else None)

    cpu_state = lambda: {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    step = 0; losses = []; epoch0 = 0; lo0 = 0; order = None; resumed_from = None
    traced = {1, warmup, warmup + 1, eval_every, total}; applied_lr = {}   # the learning rates each traced update used
    checkpoints = sorted(out.glob('ckpt-*.pt'), key=lambda p: int(p.stem.split('-')[1]), reverse=True)
    state = torch.load(checkpoints[0], map_location='cpu', weights_only=False) if checkpoints else None
    if state is not None:
        need(state['binding'] == full_binding, 'checkpoint binding differs: refusing to resume')
        model.load_state_dict(state['model']); optimizer.load_state_dict(state['optimizer']); scheduler.load_state_dict(state['scheduler'])
        rng.bit_generator.state = state['numpy_rng']; torch.set_rng_state(state['torch_rng'])
        if cuda:
            torch.cuda.set_rng_state(state['cuda_rng'], device)
        generator.set_state(state['generator'])
        step, losses, epoch0, lo0, order = state['step'], list(state['losses']), state['epoch'], state['lo'], state['order']
        best, best_state, history = state['best'], state['best_state'], state['history']; resumed_from = step
        applied_lr = dict(state['applied_lr'])
        log(dict(event='RESUMED', step=step))
    else:
        best = dict(step=0, **validate()); best_state = cpu_state()   # step 0 is eligible
        history = [dict(step=0, epoch=0., **{k: best[k] for k in ('val_nll', 'val_partial_nll')})]
        log(dict(event='EVAL', **history[-1]))

    def checkpoint(epoch, lo):
        path = out/f'ckpt-{step}.pt'; tmp = out/f'ckpt-{step}.pt.tmp'
        torch.save(dict(binding=full_binding, model=cpu_state(), optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict(),
                        numpy_rng=rng.bit_generator.state, torch_rng=torch.get_rng_state(),
                        cuda_rng=torch.cuda.get_rng_state(device) if cuda else None, generator=generator.get_state(),
                        step=step, losses=losses, epoch=epoch, lo=lo, order=order, best=best, best_state=best_state,
                        history=history, applied_lr=applied_lr), tmp)
        os.replace(tmp, path)
        for stale in sorted(out.glob('ckpt-*.pt'), key=lambda p: int(p.stem.split('-')[1]), reverse=True)[2:]:
            stale.unlink()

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
            losses.append(float(loss)); step += 1
            if step % eval_every == 0 or step == total:
                v = validate(); history.append(dict(step=step, epoch=round(step / spe, 3), train_loss=float(np.mean(losses)), **v))
                losses = []; log(dict(event='EVAL', **history[-1]))
                if improves(best, v):
                    best = dict(step=step, **v); best_state = cpu_state()
            if step % ckpt_every == 0 and step < total:
                checkpoint(epoch, lo + batch)
            if diagnostic.get('stop_at') and step == diagnostic['stop_at']:
                return dict(stopped_at=step, registered=False)
            if step >= total:
                done = True; break
        lo0 = 0; order = None if not done else order
    final_sha = hashlib.sha256(b''.join(v.detach().cpu().numpy().tobytes() for v in model.state_dict().values())).hexdigest()
    model.load_state_dict(best_state)
    need(hr.gender_columns_zero(model), 'gender-blind run: the gender projection columns are not zero')
    best_sha = hashlib.sha256(b''.join(v.numpy().tobytes() for v in best_state.values())).hexdigest()
    tmp = out/'control.pt.tmp'
    torch.save(dict(schema=SCHEMA, binding=full_binding, registered=registered, state_dict=best_state,
                    wrapper=dict(bands=recipe['bands'], history=recipe['history'], events=recipe['events'],
                                 ignore_gender=recipe['ignore_gender'])), tmp)
    os.replace(tmp, out/'control.pt')
    report = dict(schema=SCHEMA, registered=registered, binding=full_binding, census=census_of(arrays), identity=identity,
                  gender_blind_change=gender_blind_change, history=history, best=best, steps_per_epoch=spe, total_steps=total,
                  resumed_from_step=resumed_from, final_train_state_sha256=final_sha, best_state_sha256=best_sha,
                  applied_lr={str(k): v for k, v in sorted(applied_lr.items())})
    tmp = out/'report.json.tmp'; tmp.write_text(json.dumps(report, sort_keys=True, indent=1)); os.replace(tmp, out/'report.json')
    return report
