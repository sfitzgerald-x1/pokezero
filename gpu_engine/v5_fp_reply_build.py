"""CPU-only v5 reply view builder for a frozen, integrity-checked FP manifest.

A whole game must pass exact request, action, schedule and terminal replay before
any of its rows are published. Seed-cluster split checks precede game execution.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
from pathlib import Path


def build(args):
    import jax
    from . import fp_journal_archive as archive, v5_fp_archive_views as replay
    from . import v5_reply_data as packing, v5_reply_model as models, v5_reply_views as views
    from pokezero import v5_calc_model
    from pokezero.category_vocab import CategoryVocabulary
    from pokezero.dex import load_showdown_dex_cached
    from pokezero.randbat import load_gen3_randbat_source_cached
    jax.config.update('jax_enable_x64', False)
    jax.config.update('jax_default_matmul_precision', 'highest')
    digest = packing.file_digest(args.manifest)
    if digest != args.manifest_sha256:
        raise ValueError('frozen archive manifest digest differs')
    base, payload = models.load_base(args.checkpoint, expected_sha256=args.checkpoint_sha256)
    doc = json.loads(Path(args.vocabulary).read_text())
    vocabulary = CategoryVocabulary(tuple(doc['tokens']), doc.get('oov_buckets', 16), doc.get('aliases', {}))
    tables = v5_calc_model.tables_from_payload(payload) if hasattr(base, 'v5_calc') else None
    from .v5_reply_calculator import Calculator
    calculator = Calculator(tables, chunk=args.calc_chunk, platform='cpu') if tables is not None else None
    binding = dict(schema=views.SCHEMA, checkpoint_sha256=args.checkpoint_sha256,
        category_vocabulary_sha256=base.config.category_vocabulary_sha256,
        label_vocabulary_sha256=base.config.label_vocabulary.sha256,
        self_moves=payload['metadata']['self_moves'], set_posterior_law=payload['metadata']['set_posterior_law'],
        view='b', law_evidence='protocol-root-peer', gender_blind=True, bench_order='reconstructed-request',
        calculator=payload['metadata'].get(v5_calc_model.METADATA_KEY),
        calculator_preparation=calculator.binding if calculator is not None else None,
        fit_only=bool(getattr(args, 'fit_only', False)), fitting_population=packing.FITTING_POPULATION)
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    identity = dict(manifest_sha256=digest, binding=binding, shard=args.shard, shards=args.shards,
                    bridge_sha256=packing.file_digest(args.bridge))
    identity_path = out / 'input.json'
    if identity_path.exists():
        if json.loads(identity_path.read_text()) != identity:
            raise ValueError('resumed archive recipe differs')
    else:
        identity_path.write_text(json.dumps(identity, sort_keys=True))
    completed = packing.recover_manifest(out)
    if any(record['binding'] != binding for record in completed.values()):
        raise ValueError('completed reply shard binding changed')
    factories, counts = {}, collections.Counter()
    # load_manifest validates the entire split/seed namespace before yielding
    # the selected split; it is not safe to feed an appending inventory here.
    for index, row in enumerate(archive.load_manifest(args.manifest)):
        if index % args.shards != args.shard or row['split'] not in ('train', 'validation'):
            continue
        name = 'game-' + hashlib.sha256(row['game_id'].encode()).hexdigest() + '.npz'
        if name in completed:
            counts['resumed'] += 1
            for key, value in completed[name].get('census', dict(decisions=completed[name]['rows'])).items():
                counts[key] = counts.get(key, 0) + value
            continue
        bundle = archive.load_replay_bundle(row)
        config = dict(bundle['base_config'], bridge=args.bridge)
        runtime = config['showdown_root']
        if runtime not in factories:
            factories[runtime] = views.Factory(source=load_gen3_randbat_source_cached(runtime),
                dex=load_showdown_dex_cached(runtime), vocabulary=vocabulary, config=base.config,
                checkpoint_sha256=args.checkpoint_sha256, self_moves=binding['self_moves'],
                law=binding['set_posterior_law'])
        env = replay.make_env(config, category_vocab=vocabulary)
        try:
            rows = replay.replay_bundle(env, bundle, factories[runtime])
        except (replay.Mismatch, ValueError, KeyError, IndexError, TypeError) as error:
            counts['rejected'] += 1
            code = 'non_captured_submission' if str(error) == 'non_captured_submission' else 'replay_mismatch'
            counts[code] += 1
            if code == 'non_captured_submission':
                counts['non_captured_entries'] += sum(entry.get('label_provenance') != 'captured_submission'
                    for entry in bundle['opponent_moves'])
            with (out / 'rejections.jsonl').open('a') as f:
                f.write(json.dumps(dict(game_id=row['game_id'], code=code, error=type(error).__name__, detail=str(error))) + '\n')
            if counts['rejected'] >= args.max_errors:
                raise RuntimeError('exact replay failure budget exhausted') from error
            continue
        finally:
            env.close()
        if not rows:
            counts['no_supervised_decisions'] = counts.get('no_supervised_decisions', 0) + 1
            continue
        raw = packing.columns(rows, foulplay=True)
        arrays = packing.select_fitting_rows(raw) if binding['fit_only'] else raw
        census = packing.replay_census(raw, len(arrays['label']))
        if calculator is not None and len(arrays['label']):
            arrays = calculator(arrays)
        # Cluster identity, not path/arm/seat, is the unit that prevents leakage.
        group = 'foulplay:' + str(row['cluster_index'])
        groups = [group] * len(arrays['label'])
        record = packing.save_shard(out / name, arrays, split=row['split'], groups=groups, binding=binding,
                                    census=census, source_groups=[group])
        record['archive_game_id'] = row['game_id']
        with (out / 'manifest.jsonl').open('a') as f:
            f.write(json.dumps(record, sort_keys=True) + '\n')
        for key, value in record['census'].items():
            counts[key] = counts.get(key, 0) + value
        (out / 'progress.json').write_text(json.dumps(dict(counts=counts), sort_keys=True))
    if not counts['decisions']:
        raise ValueError('no exact archive decisions admitted')
    if packing.file_digest(args.manifest) != digest:
        raise ValueError('archive manifest changed during view build')
    (out / 'DONE.json').write_text(json.dumps(dict(counts=counts, identity=identity), indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ('manifest', 'manifest-sha256', 'checkpoint', 'checkpoint-sha256', 'vocabulary', 'bridge', 'out'):
        p.add_argument('--' + name, required=True)
    p.add_argument('--shard', type=int, default=0)
    p.add_argument('--shards', type=int, default=1)
    p.add_argument('--calc-chunk', type=int, default=64)
    p.add_argument('--max-errors', type=int, default=3)
    p.add_argument('--fit-only', action='store_true', help='store only exact fitting-population rows')
    args = p.parse_args()
    if not 0 <= args.shard < args.shards:
        p.error('valid shard index and positive shard count required')
    build(args)


if __name__ == '__main__':
    main()
