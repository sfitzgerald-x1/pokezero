"""Rebuild human reply observations in the v5 public-peer root contract.

Input JSONL rows carry explicit replay group and split, chosen before feature
construction. A replay is written only after both seats and every imputation
finish. Failures are recorded separately and never silently made training data.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path

from . import g3rb_views as legacy, v5_reply_data as packing, v5_reply_model, v5_reply_views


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
    binding = dict(schema=v5_reply_views.SCHEMA, checkpoint_sha256=args.checkpoint_sha256,
                   category_vocabulary_sha256=base.config.category_vocabulary_sha256,
                   label_vocabulary_sha256=base.config.label_vocabulary.sha256,
                   self_moves=payload['metadata']['self_moves'], set_posterior_law=payload['metadata']['set_posterior_law'],
                   view='b', law_evidence='protocol-root-peer', gender_blind=True, human_bench_shuffled=True,
                   calculator=payload['metadata'].get(v5_calc_model.METADATA_KEY),
                   fit_only=bool(getattr(args, 'fit_only', False)))
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    records, counts, groups = [], collections.Counter(), {}
    input_sha256 = packing.file_digest(args.input)
    identity = dict(input_sha256=input_sha256, binding=binding, shard=args.shard,
                    shards=args.shards, imputations=args.imputations)
    identity_path = out / 'input.json'
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError('resumed input/binding differs')
    else:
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
            counts['decisions'] += completed[name]['rows']
            continue
        try:
            rows = v5_reply_views.human_rows(tables, factory, row, imputations=args.imputations)
            arrays = packing.columns(rows)
            counts['raw_decisions'] += len(rows)
            if binding['fit_only']:
                arrays = packing.select_fitting_rows(arrays)
            if not len(arrays['label']):
                counts['no_fitting_decisions'] += 1
                continue
            if calc_tables is not None:
                arrays = packing.prepare_calculator(arrays, calc_tables, chunk=args.calc_chunk)
            record = packing.save_shard(out / name, arrays, split=split,
                                        groups=[group] * len(arrays['label']), binding=binding)
        except (ValueError, KeyError, IndexError, TypeError) as error:
            counts['rejected'] += 1
            with (out / 'rejections.jsonl').open('a') as f:
                f.write(json.dumps(dict(index=index, group=group, error=type(error).__name__, detail=str(error))) + '\n')
            if counts['rejected'] >= args.max_errors:
                raise RuntimeError('replay failure budget exhausted; diagnose before continuing') from error
            continue
        records.append(record); counts['accepted'] += 1; counts['decisions'] += len(arrays['label'])
        counts.update('censor:' + legacy.CENSORS[r['censor']] for r in rows)
        with (out / 'manifest.jsonl').open('a') as f:
            f.write(json.dumps(record, sort_keys=True) + '\n')
    if not records:
        raise ValueError('no complete replays admitted')
    (out / 'DONE.json').write_text(json.dumps(dict(counts=counts, binding=binding,
        input_sha256=input_sha256), indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('input', 'out', 'checkpoint', 'checkpoint-sha256', 'showdown-root', 'vocabulary'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--node-binary', default='node')
    p.add_argument('--imputations', type=int, default=1)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--calc-chunk', type=int, default=16)
    p.add_argument('--max-errors', type=int, default=10)
    p.add_argument('--fit-only', action='store_true', help='store only exact fitting-population rows; forbidden for hold-outs')
    build(p.parse_args())


if __name__ == '__main__':
    main()
