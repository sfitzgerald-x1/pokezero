"""Resumable policy-only v5 reply fitting from CPU-prepared, split-bound shards."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import time

import numpy as np

from . import v5_reply_data as data_io, v5_reply_metrics as metric, v5_reply_model as model_io
from .g3rb_views import CENSORS
from . import v5_reply_augmentation as augmentation


def fit_mask(data):
    return data_io.fitting_masks(data)


def epoch_order(eligible, seed, epoch):
    """Visit every admitted combined-domain row exactly once in each epoch."""
    return np.random.default_rng(seed + epoch).permutation(eligible)


def apply_type_dropout(kinds, probability):
    import torch
    if not 0 <= probability <= 1:
        raise ValueError('type dropout must be in [0, 1]')
    dropped = torch.rand(len(kinds), device=kinds.device) < probability
    return torch.where(dropped, 0, kinds), dropped


def is_better(score, best):
    """Strict comparison leaves the earlier selected checkpoint on a tie."""
    return math.isfinite(score) and score < best


def learning_rate_scale(index, total_steps):
    """Fixed linear five-percent warm-up, then cosine to one tenth."""
    progress = index / max(1, total_steps)
    return (min(1., (index + 1) / max(1., .05 * total_steps)) if progress < .05
            else .1 + .9 * (1 + math.cos(math.pi * (progress - .05) / .95)) / 2)


def loss(logits, legal, labels, partial):
    import torch
    logp = torch.log_softmax(logits.masked_fill(~legal, -torch.inf), -1)
    full = -logp.gather(1, labels.clamp(0, 8)[:, None]).squeeze(1)
    # An ordinary label may have no legal move. Do not backpropagate through
    # logsumexp(all -inf) even when torch.where would discard that value.
    move = -torch.logsumexp(torch.where(partial[:, None], logp[:, :4], torch.zeros_like(logp[:, :4])), -1)
    return torch.where(partial, move, full).mean()


def tensor_batch(data, indices, device):
    import torch
    result = {}
    for key in ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask'):
        value = data[key][indices]
        dtype = torch.float32 if key == 'numeric_features' else torch.bool if key == 'attention_mask' else torch.long
        result[key] = torch.as_tensor(value[:, None], device=device, dtype=dtype)
    result['history_mask'] = torch.ones((len(indices), 1), device=device, dtype=torch.bool)
    from .v5_reply_store import batch as calculator_batch
    for key, value in calculator_batch(data, indices).items():
        dtype = torch.float32 if value.dtype.kind == 'f' else torch.bool if value.dtype.kind == 'b' else torch.long
        result[key] = torch.as_tensor(value, device=device, dtype=dtype)
    return result


def domain_mask(data, domain):
    foulplay = data['opponent_type'] == 5
    if domain == 'foulplay':
        return foulplay
    if domain == 'human':
        return ~foulplay
    if domain != 'unified':
        raise ValueError('unknown reply domain')
    return np.ones(len(foulplay), bool)


def validate_domains(training, validation, eligible, domain):
    for arrays in (training, validation):
        kinds = np.asarray(arrays['opponent_type'])
        if not np.isin(kinds, np.arange(len(model_io.TYPES))).all():
            raise ValueError('unknown row opponent type')
    valid = metric.decision_mask(validation) & domain_mask(validation, domain)
    if not valid.any():
        raise ValueError('empty admitted validation domain')
    if domain == 'unified':
        for flag in (False, True):
            if not ((training['opponent_type'][eligible] == 5) == flag).any():
                raise ValueError('unified training requires both domains')
            if not (((validation['opponent_type'] == 5) == flag) & valid).any():
                raise ValueError('unified validation requires both domains')


def evaluate(model, data, device, batch_size, domain='unified'):
    import torch
    model.eval()
    logits = []
    with torch.no_grad():
        for start in range(0, len(data['label']), batch_size):
            indices = np.arange(start, min(start + batch_size, len(data['label'])))
            types = torch.as_tensor(data['opponent_type'][indices], device=device, dtype=torch.long)
            logits.append(model(tensor_batch(data, indices, device), types).float().cpu().numpy())
    logits = np.concatenate(logits)
    valid = metric.decision_mask(data) & domain_mask(data, domain)
    probabilities = metric.probabilities(logits[valid], data['legal_action_mask'][valid])
    labels = data['label'][valid]
    domains = data['opponent_type'][valid] == 5
    parts = [metric.metrics(probabilities[domains == flag], labels[domains == flag])['nll']
             for flag in (False, True) if (domains == flag).any()]
    return float(np.mean(parts)), logits


def atomic_save(path, payload):
    import torch
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.partial')
    torch.save(payload, temporary)
    temporary.replace(path)


INTERRUPTED_EXIT_CODE = 75


def base_architecture(payload):
    """Original dimensions from the digest-checked checkpoint, before expansion."""
    return {key: payload['metadata']['model'][key] for key in ('width', 'layers', 'expert_width')}


def calculator_qualification(base, payload, binding, args):
    qualification = getattr(args, 'calculator_preparation', None)
    expected = getattr(args, 'calculator_preparation_sha256', None)
    if hasattr(base, 'v5_calc'):
        from .v5_reply_calculator import require_qualified
        return require_qualified(binding, payload, qualification=qualification, expected_sha256=expected)
    if (qualification is not None or expected is not None
            or binding.get('calculator_preparation') is not None or binding.get('calculator') is not None):
        raise ValueError('calculator qualification supplied for calculator-off checkpoint')
    return None


def train(args, *, store_validator=None, store_validator_identity=None):
    """Fit with an optional pinned store validator at reads/publication boundaries.

    The caller supplies a zero-argument validator returning a JSON-compatible
    dict with ``store_sha256``. Its identity binds the implementation and input
    contract across resume. No storage-specific mechanism is selected here.
    """
    if (store_validator is None) != (store_validator_identity is None):
        raise ValueError('store validator and identity must be supplied together')
    if store_validator is not None and (not callable(store_validator)
            or not isinstance(store_validator_identity, str) or not store_validator_identity
            or not getattr(args, 'store', None)):
        raise ValueError('store validator requires a prepared store and a nonempty identity')
    import torch
    torch.set_num_threads(args.cpu_threads)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    torch.manual_seed(args.seed)
    torch.use_deterministic_algorithms(True)
    digest = hashlib.sha256(Path(args.manifest).read_bytes()).hexdigest()
    store_sha256 = None

    def validate_store(phase):
        if not getattr(args, 'store', None):
            return None
        failure = Path(args.out) / 'STORE_VALIDATION_FAILED.json'
        if failure.exists():
            raise ValueError('a previous store validation refusal requires a new output directory')
        try:
            checked = check_store(args.store, manifest_sha256=digest,
                verification=verification, expected_sha256=verification_sha)
            if store_sha256 is not None and checked != store_sha256:
                raise ValueError('prepared store changed after loading')
            extra = None
            if store_validator is not None:
                extra = store_validator()
                if not isinstance(extra, dict) or extra.get('store_sha256') != checked:
                    raise ValueError('store validator returned a different declaration')
                extra = json.loads(json.dumps(extra, allow_nan=False))
            return dict(phase=phase, store_sha256=checked,
                        validator_identity=store_validator_identity, details=extra)
        except Exception as error:
            failure.parent.mkdir(parents=True, exist_ok=True)
            temporary = failure.with_suffix('.json.partial')
            temporary.write_text(json.dumps(dict(phase=phase, error=repr(error)), indent=2))
            temporary.replace(failure)
            raise

    if getattr(args, 'store', None):
        from .v5_reply_store_verify import check as check_store
        verification = getattr(args, 'store_verification', None)
        verification_sha = getattr(args, 'store_verification_sha256', None)
        if not verification or not verification_sha:
            raise ValueError('CPU store verification receipt and expected digest required')
        store_sha256 = validate_store('before_load')['store_sha256']
        sets, binding = data_io.load_store(args.store, manifest_sha256=digest)
        validate_store('after_load')
    else:
        sets, binding = data_io.load_manifest(args.manifest)
    if binding.get('checkpoint_sha256') != args.checkpoint_sha256:
        raise ValueError('prepared views name a different base checkpoint')
    if binding.get('fit_only') and binding.get('fitting_population') != data_io.FITTING_POPULATION:
        raise ValueError('prepared fitting population differs')
    base, payload = model_io.load_base(args.checkpoint, expected_sha256=args.checkpoint_sha256,
                                      layers=args.layers, expert_width=args.expert_width)
    calculator_qualification_sha256 = calculator_qualification(base, payload, binding, args)
    if hasattr(base, 'v5_calc') and not any(k.startswith('v5_calc.') for k in sets['train']):
        raise ValueError('calculator preparation must finish before fitting')
    model = model_io.build(base, typed=True).to(args.device)
    frozen = {name: value.detach().clone() for name, value in model.named_parameters() if not value.requires_grad}
    optimizer = torch.optim.AdamW([
        dict(params=[p for p in model.base.parameters() if p.requires_grad], lr=args.lr),
        dict(params=[model.type_embedding], lr=args.type_lr)], weight_decay=.01)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    data = sets['train']
    admitted, partial = fit_mask(data)
    domain = getattr(args, 'domain', 'unified')
    eligible = np.flatnonzero(admitted & domain_mask(data, domain))
    validate_domains(data, sets['validation'], eligible, domain)
    if not len(eligible):
        raise ValueError('empty admitted training data')
    per_epoch = math.ceil(len(eligible) / args.batch_size)
    total_steps = per_epoch * args.epochs
    signature = dict(manifest_sha256=digest, store_sha256=store_sha256,
                     store_validator_identity=store_validator_identity,
                     calculator_qualification_sha256=calculator_qualification_sha256,
                     binding=binding, checkpoint_sha256=args.checkpoint_sha256,
                     base_architecture=base_architecture(payload),
                     seed=args.seed, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
                     type_lr=args.type_lr, type_dropout=args.type_dropout, width=base.config.width, layers=base.config.layers,
                     expert_width=base.config.expert_width, domain=domain, validate_every=args.validate_every,
                     fitting_population=data_io.FITTING_POPULATION, bench_augmentation=augmentation.POLICY,
                     optimizer='AdamW', weight_decay=.01, clip_grad_norm=1., dtype='float32', tf32=False,
                     schedule='linear-five-percent-then-cosine-to-tenth',
                     trainer_sha256=data_io.file_digest(__file__),
                     model_sha256=data_io.file_digest(model_io.__file__),
                     augmentation_sha256=data_io.file_digest(augmentation.__file__),
                     eligible_training_rows=len(eligible),
                     eligible_human_rows=int(np.count_nonzero(admitted & domain_mask(data, domain) & (data['opponent_type'] != 5))),
                     eligible_foulplay_rows=int(np.count_nonzero(admitted & domain_mask(data, domain) & (data['opponent_type'] == 5))),
                     validation_selection='equal-domain-mean-full-label-nll-earliest-tie')
    step, best = 0, float('inf')
    visits = [0] * args.epochs
    type_counts = torch.zeros(13, dtype=torch.long, device=args.device)
    if args.resume:
        previous = torch.load(out / 'resume.pt', map_location='cpu', weights_only=False)
        if previous['signature'] != signature:
            raise ValueError('resume recipe/data differs')
        model.load_state_dict(previous['model'])
        optimizer.load_state_dict(previous['optimizer'])
        step, best = previous['step'], previous['best']
        visits = previous['visits']
        type_counts = previous['type_counts'].to(args.device)
        torch.set_rng_state(previous['rng'])
        if args.device.startswith('cuda'):
            torch.cuda.set_rng_state_all(previous['cuda_rng'])
    elif (out / 'resume.pt').exists():
        raise ValueError('existing run requires explicit resume')

    def snapshot():
        validation = validate_store('checkpoint')
        atomic_save(out / 'resume.pt', dict(signature=signature, store_validation=validation,
            model=model.state_dict(), optimizer=optimizer.state_dict(),
            step=step, best=best, visits=visits, type_counts=type_counts,
            rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state_all() if args.device.startswith('cuda') else []))

    # Only completed optimizer boundaries may replace the durable checkpoint.
    # SIGTERM requests a stop after that boundary; abrupt failures retain the
    # last committed snapshot and replay whole steps with their saved RNG.
    import signal
    stopping = [False]
    previous_handler = signal.signal(signal.SIGTERM, lambda *_: stopping.__setitem__(0, True))
    if not args.resume:
        snapshot()
    started = time.monotonic()
    try:
        for epoch in range(step // per_epoch, args.epochs):
            order = epoch_order(eligible, args.seed, epoch)
            for batch in range(per_epoch):
                index = epoch * per_epoch + batch
                if index < step:
                    continue
                selected = order[batch*args.batch_size:(batch+1)*args.batch_size]
                model.train()
                kinds = torch.as_tensor(data['opponent_type'][selected], device=args.device, dtype=torch.long)
                original_kinds = kinds
                kinds, dropped = apply_type_dropout(kinds, args.type_dropout)
                scale = learning_rate_scale(index, total_steps)
                for group, rate in zip(optimizer.param_groups, (args.lr, args.type_lr)):
                    group['lr'] = rate * scale
                inputs, legal, labels = augmentation.shuffle_bench(
                    tensor_batch(data, selected, args.device),
                    torch.as_tensor(data['legal_action_mask'][selected], device=args.device, dtype=torch.bool),
                    torch.as_tensor(data['label'][selected], device=args.device, dtype=torch.long))
                logits = model(inputs, kinds)
                objective = loss(logits, legal, labels, torch.as_tensor(partial[selected], device=args.device))
                if not torch.isfinite(objective):
                    raise FloatingPointError('nonfinite reply loss')
                optimizer.zero_grad(set_to_none=True)
                objective.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                optimizer.step(); step = index + 1
                visits[epoch] += len(selected)
                type_counts[:6] += torch.bincount(original_kinds, minlength=6)
                type_counts[6:12] += torch.bincount(kinds, minlength=6)
                type_counts[12] += dropped.sum()
                if step % args.validate_every == 0 or step == total_steps:
                    score, predictions = evaluate(model, sets['validation'], args.device, args.batch_size, domain=domain)
                    if is_better(score, best):
                        validation = validate_store('selected_checkpoint')
                        best = score
                        atomic_save(out / 'best.pt', dict(model=model.state_dict(), step=step, score=score,
                            signature=signature, store_validation=validation))
                        np.save(out / 'validation-logits.npy', predictions)
                    snapshot()
                    with (out / 'progress.jsonl').open('a') as f:
                        f.write(json.dumps(dict(step=step, loss=float(objective.detach()), grad_norm=float(norm), validation_nll=score,
                                                best=best, elapsed_seconds=time.monotonic()-started)) + '\n')
                elif step % args.checkpoint_every == 0 or stopping[0]:
                    snapshot()
                if stopping[0]:
                    raise SystemExit(INTERRUPTED_EXIT_CODE)
    finally:
        signal.signal(signal.SIGTERM, previous_handler)
    # Archive conversion is CPU work. End an accelerator lease at the final
    # training boundary and export the selected checkpoint in a separate job.
    if visits != [len(eligible)] * args.epochs:
        raise ValueError('training did not visit each admitted row once per epoch')
    for name, value in model.named_parameters():
        if name in frozen and not torch.equal(value.detach(), frozen[name]):
            raise ValueError('frozen auxiliary parameter changed: ' + name)
    validation = validate_store('end_of_fit')
    counts = type_counts.cpu().tolist()
    fitting = dict(signature=signature, store_validation=validation,
                   steps=step, bench_shuffle_updates=step, best_validation_nll=best,
                   rows_visited_per_epoch=visits, original_type_counts=counts[:6], effective_type_counts=counts[6:12],
                   type_dropout_rows=counts[12], frozen_auxiliary_parameters_unchanged=True,
                   frozen_auxiliary_parameter_names=sorted(frozen),
                   best_checkpoint_sha256=data_io.file_digest(out / 'best.pt'))
    temporary = out / 'TRAINING_DONE.json.partial'
    temporary.write_text(json.dumps(fitting, indent=2)); temporary.replace(out / 'TRAINING_DONE.json')
    if args.device.startswith('cuda') or getattr(args, 'defer_export', False):
        return
    export_selected(args)


def export_selected(args):
    """Export a completed, digest-bound best checkpoint without loading data."""
    import torch
    torch.set_num_threads(args.cpu_threads)
    out = Path(args.out)
    fitting = json.loads((out / 'TRAINING_DONE.json').read_text())
    signature = fitting['signature']
    if signature.get('store_sha256') is not None:
        validation = fitting.get('store_validation')
        if (not isinstance(validation, dict) or validation.get('phase') != 'end_of_fit'
                or validation.get('store_sha256') != signature['store_sha256']
                or validation.get('validator_identity') != signature.get('store_validator_identity')):
            raise ValueError('completed training lacks its final store validation')
    if (signature.get('bench_augmentation') != augmentation.POLICY
            or fitting.get('bench_shuffle_updates') != fitting['steps'] or fitting['steps'] <= 0
            or signature.get('model_sha256') != data_io.file_digest(model_io.__file__)
            or signature.get('augmentation_sha256') != data_io.file_digest(augmentation.__file__)):
        raise ValueError('completed training augmentation or model declaration differs')
    if (data_io.file_digest(out / 'best.pt') != fitting['best_checkpoint_sha256']
            or args.checkpoint_sha256 != signature['checkpoint_sha256']
            or data_io.file_digest(args.manifest) != signature['manifest_sha256']):
        raise ValueError('selected fitting checkpoint or declaration differs')
    selected = torch.load(out / 'best.pt', map_location='cpu', weights_only=False)
    if selected['signature'] != signature:
        raise ValueError('selected fitting recipe differs')
    base, payload = model_io.load_base(args.checkpoint, expected_sha256=args.checkpoint_sha256,
        layers=signature['layers'], expert_width=signature['expert_width'])
    if signature.get('base_architecture') != base_architecture(payload):
        raise ValueError('export base architecture differs from fitting')
    qualified = calculator_qualification(base, payload, signature['binding'], args)
    if qualified != signature.get('calculator_qualification_sha256'):
        raise ValueError('export calculator qualification differs from fitting')
    model = model_io.build(base, typed=True).eval()
    model.load_state_dict(selected['model'])
    exports = {name: model_io.export(model, payload, out / 'exports' / name, opponent_type=i, training_receipt=fitting)
               for i, name in enumerate(model_io.TYPES)}
    temporary = out / 'DONE.json.partial'
    temporary.write_text(json.dumps(dict(fitting, exports=exports), indent=2)); temporary.replace(out / 'DONE.json')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'checkpoint', 'checkpoint-sha256', 'out'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--store', help='CPU-materialized mmap store; required for accelerator training')
    p.add_argument('--store-verification', help='fresh CPU byte-verification receipt for the store')
    p.add_argument('--store-verification-sha256', help='caller-selected digest of that receipt')
    p.add_argument('--calculator-preparation', help='independently qualified calculator preparation contract')
    p.add_argument('--calculator-preparation-sha256', help='caller-selected digest of the qualified contract')
    p.add_argument('--device', default='cuda:0')
    p.add_argument('--domain', choices=('human', 'foulplay', 'unified'), default='unified')
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--batch-size', type=int, default=512)
    p.add_argument('--lr', type=float, default=6e-5)
    p.add_argument('--type-lr', type=float, default=3e-4)
    p.add_argument('--type-dropout', type=float, default=.15)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--layers', type=int)
    p.add_argument('--expert-width', type=int)
    p.add_argument('--cpu-threads', type=int, default=2)
    p.add_argument('--validate-every', type=int, default=300)
    p.add_argument('--checkpoint-every', type=int, default=100)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--defer-export', action='store_true', help='end after fitting; automatic for accelerator jobs')
    p.add_argument('--export-only', action='store_true', help='CPU-export an already completed selected checkpoint')
    args = p.parse_args()
    if args.export_only:
        export_selected(args)
    else:
        if args.device.startswith('cuda') and not args.store:
            p.error('accelerator fitting requires a CPU-materialized --store')
        train(args)


if __name__ == '__main__':
    main()
