"""Rebuild human reply observations in the v5 public-peer root contract.

Input JSONL rows carry explicit replay group and split, chosen before feature
construction. Unsupported own-team seat/imputations follow the legacy skip;
a replay is written only after all remaining seat/imputations finish. Every
other failure rejects the replay and is recorded separately.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

from . import g3rb_views as legacy, v5_reply_data as packing, v5_reply_model, v5_reply_views


def input_identity(args, input_sha256, binding):
    return dict(input_sha256=input_sha256, binding=binding, shard=args.shard,
                shards=args.shards, imputations=args.imputations,
                human_admission_policy=v5_reply_views.HUMAN_ADMISSION_POLICY)


def build(args):
    import jax
    from pokezero import v5_calc_model
    from pokezero.dex import load_showdown_dex_cached
    from pokezero.randbat import load_gen3_randbat_source_cached
    from pokezero.category_vocab import CategoryVocabulary
    jax.config.update('jax_enable_x64', False)
    jax.config.update('jax_default_matmul_precision', 'highest')
    base, payload = v5_reply_model.load_base(args.checkpoint, expected_sha256=args.checkpoint_sha256)
    source = load_gen3_randbat_source_cached(args.showdown_root)
    dex = load_showdown_dex_cached(args.showdown_root)
    document = json.loads(Path(args.vocabulary).read_text())
    vocabulary = CategoryVocabulary(tuple(document['tokens']), document.get('oov_buckets', 16), document.get('aliases', {}))
    factory = v5_reply_views.Factory(source=source, dex=dex, vocabulary=vocabulary, config=base.config,
                                    checkpoint_sha256=args.checkpoint_sha256,
                                    self_moves=payload['metadata']['self_moves'], law=payload['metadata']['set_posterior_law'])
    tables = legacy.Tables(args.showdown_root, args.node_binary)
    calc_tables = v5_calc_model.tables_from_payload(payload) if hasattr(base, 'v5_calc') else None
    from .v5_reply_calculator import Calculator
    calculator = Calculator(calc_tables, chunk=args.calc_chunk, platform='cpu') if calc_tables is not None else None
    binding = dict(schema=v5_reply_views.SCHEMA, checkpoint_sha256=args.checkpoint_sha256,
                   category_vocabulary_sha256=base.config.category_vocabulary_sha256,
                   label_vocabulary_sha256=base.config.label_vocabulary.sha256,
                   self_moves=payload['metadata']['self_moves'], set_posterior_law=payload['metadata']['set_posterior_law'],
                   view='b', law_evidence='protocol-root-peer', gender_blind=True, bench_order='reconstructed-request',
                   calculator=payload['metadata'].get(v5_calc_model.METADATA_KEY),
                   calculator_preparation=calculator.binding if calculator is not None else None,
                   fit_only=bool(getattr(args, 'fit_only', False)), fitting_population=packing.FITTING_POPULATION)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    records, counts, groups = [], collections.Counter(), {}
    input_sha256 = packing.file_digest(args.input)
    identity = input_identity(args, input_sha256, binding)
    identity_path = out / 'input.json'
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError('resumed input/binding differs')
    else:
        if (out / 'manifest.jsonl').exists() or any(out.glob('replay-*.npz')):
            raise ValueError('existing replay output has no input identity')
        identity_path.write_text(json.dumps(identity, sort_keys=True))
    completed = packing.recover_manifest(out)
    if any(record['binding'] != binding for record in completed.values()):
        raise ValueError('completed replay shard binding changed')
    for index, line in enumerate(Path(args.input).open()):
        if index % args.shards != args.shard or not line.strip():
            continue
        row = json.loads(line)
        group, split = str(row['group']), row['split']
        if split not in ('train', 'validation', 'holdout') or groups.setdefault(group, split) != split:
            raise ValueError('input split overlap or invalid split')
        if binding['fit_only'] and split == 'holdout':
            raise ValueError('hold-out rows cannot use fitting-only preparation')
        name = f'replay-{index:08d}.npz'
        if name in completed:
            records.append(completed[name]); counts['resumed'] += 1
            counts.update(completed[name].get('census', dict(decisions=completed[name]['rows'])))
            continue
        admission = collections.Counter()
        try:
            rows = v5_reply_views.human_rows(tables, factory, row, imputations=args.imputations, admission=admission)
            raw = packing.columns(rows)
            arrays = packing.select_fitting_rows(raw) if binding['fit_only'] else raw
            census = dict(packing.replay_census(raw, len(arrays['label'])), **admission)
        except (ValueError, KeyError, IndexError, TypeError) as error:
            counts['rejected'] += 1
            counts.update({f'rejected:{key}': value for key, value in admission.items()})
            with (out / 'rejections.jsonl').open('a') as f:
                f.write(json.dumps(dict(index=index, group=group, error=type(error).__name__, detail=str(error),
                    human_admission_policy=v5_reply_views.HUMAN_ADMISSION_POLICY, admission=dict(admission))) + '\n')
            if counts['rejected'] >= args.max_errors:
                raise RuntimeError('replay failure budget exhausted; diagnose before continuing') from error
            continue
        # Calculator/configuration and publication failures are fatal, not
        # evidence that a human replay belongs in the rejected population.
        if calculator is not None and len(arrays['label']):
            arrays = calculator(arrays)
        record = packing.save_shard(out / name, arrays, split=split,
                                    groups=[group] * len(arrays['label']), binding=binding,
                                    census=census, source_groups=[group])
        records.append(record); counts.update(record['census'])
        with (out / 'manifest.jsonl').open('a') as f:
            f.write(json.dumps(record, sort_keys=True) + '\n')
    if not records:
        raise ValueError('no complete replays admitted')
    (out / 'DONE.json').write_text(json.dumps(dict(counts=counts, binding=binding,
        input_sha256=input_sha256, human_admission_policy=v5_reply_views.HUMAN_ADMISSION_POLICY), indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('input', 'out', 'checkpoint', 'checkpoint-sha256', 'showdown-root', 'vocabulary'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--node-binary', default='node')
    p.add_argument('--imputations', type=int, default=1)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--calc-chunk', type=int, default=64)
    p.add_argument('--max-errors', type=int, default=10)
    p.add_argument('--fit-only', action='store_true', help='store only exact fitting-population rows; forbidden for hold-outs')
    build(p.parse_args())


if __name__ == '__main__':
    main()
