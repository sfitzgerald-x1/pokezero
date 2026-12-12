"""The isolated archive replay child (B6). Started only by ``v5_reply_prepare``; never imported by it.

The parent starts this file with a fixed argv ``[<python>, -I, <this file>, <spec>]``, cwd inside the private
snapshot, and an explicit allow-listed environment (``v5_reply_prepare.CHILD_ENVIRONMENT``) with a fresh HOME,
so no cache, PYTHON*, NODE_PATH or pokezero setting is inherited. Every root is derived here from the spec's
staging copy sources and checked against the binding; this process measures what it actually loaded (the
snapshot files, the materialised set universe and dex, the interpreter, the node it resolves) and writes a
START and an END record beside the per-game results. The parent commits only when both records equal the
binding. Only this process classifies the exact trapped-switch rejection, and it reports it as a typed record.
"""
import hashlib
import io
import json
import os
import shutil
import sys
import time
from pathlib import Path


def _atomic(path, data):
    tmp = Path(str(path) + '.tmp'); tmp.write_bytes(data); os.replace(tmp, path)


def _environment_checks(spec):
    """Only the allow-listed environment, a fresh empty HOME, the named interpreter and the bound node."""
    allowed = set(spec['environment'])
    present = set(os.environ)
    if present != allowed: raise SystemExit(f'child environment differs from the allow-list: {sorted(present ^ allowed)}')
    if any(os.environ[k] != v for k, v in spec['environment'].items()): raise SystemExit('child environment values differ')
    home = Path(os.environ['HOME'])
    if not home.is_dir() or any(home.iterdir()): raise SystemExit('child HOME must be fresh and empty')
    if sys.executable != spec['python'] or os.path.realpath(sys.executable) != spec['python_realpath']:
        raise SystemExit('child interpreter differs from its argv')
    if os.path.realpath(shutil.which('node') or '') != spec['node']: raise SystemExit('bare node does not resolve to the bound node')
    if os.getcwd() != spec['cwd']: raise SystemExit('child cwd differs')


def main(spec_path):
    started = time.monotonic()
    spec = json.loads(Path(spec_path).read_bytes())
    _environment_checks(spec)
    environment_at_start = sorted(os.environ)   # importing JAX later adds its own variables
    out = Path(spec['out'])
    sys.path[:0] = [str(Path(spec['source_root'])/'src'), spec['source_root']]
    import jax
    jax.config.update('jax_enable_x64', False); jax.config.update('jax_default_matmul_precision', 'highest')
    import numpy as np
    from gpu_engine import g3rb_views, v5_reply_contract as c, v5_reply_data as data, v5_reply_prepare as prep
    from gpu_engine import v5_reply_views as views
    prep._CHILD_STATE['active'] = True
    session = prep.SourceSession(spec['source_archive'], spec['source_archive_sha256']) if spec['source_archive'] else None
    environment = prep.ReplayEnvironment(spec['bridge'], spec['showdown_root'], spec['node'])
    launch = environment.launch()   # snapshot copy/verify, node identity, Node load check (once per child)
    tables = g3rb_views.Tables(launch.showdown_root, spec['node'])

    def materialized():
        return dict(set_universe_sha256=hashlib.sha256(json.dumps(tables.source.to_payload(), sort_keys=True,
                        separators=(',', ':'), default=str).encode()).hexdigest(),
                    dex_sha256=c.sha(prep._resource_value(tables.dex)))
    prep._CHILD_STATE['materialized'] = materialized()

    def record(binding=None):
        prep._CHILD_STATE['materialized'] = materialized()
        return dict(replay_environment=environment.identity(), snapshot=prep._verify_copy(launch),
                    python=sys.executable, python_realpath=os.path.realpath(sys.executable), python_version=sys.version,
                    node=os.path.realpath(shutil.which('node')), environment=environment_at_start,
                    source_archive_sha256=session.verify() if session else None, binding=binding)

    if spec['mode'] == 'measure':
        _atomic(out/'START.json', c.canonical(record()))
        _atomic(out/'END.json', c.canonical(record()))
        return
    import torch
    from pokezero.category_vocab import CategoryVocabulary
    from pokezero.v5_model import V5ModelConfig
    torch.set_num_threads(1)
    raw = c.read_bytes(Path(spec['dataset']), limit=c.MAX_INVENTORY)
    dataset = data.Dataset(raw, spec['dataset_sha256'], spec['binding'])
    binding = dataset._declared['binding']
    checkpoint = Path(spec['checkpoint'])
    c.require(prep._file_sha256(checkpoint) == binding['checkpoint_sha256'], 'staged checkpoint differs from the binding')
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False)
    vocab_raw = Path(spec['vocabulary']).read_bytes(); doc = json.loads(vocab_raw)
    vocab = CategoryVocabulary(tuple(doc['tokens']), doc.get('oov_buckets', 16), doc.get('aliases', {}))
    factory = views.Factory(source=tables.source, dex=tables.dex, vocabulary=vocab,
        config=V5ModelConfig.from_metadata(payload['metadata']['model']), checkpoint_sha256=binding['checkpoint_sha256'],
        self_moves=payload['metadata']['self_moves'], law=payload['metadata']['set_posterior_law'])

    def observed():
        return prep.view_binding(factory, tables=tables, session=session, calculator=binding['calculator'],
                                 preparation=binding['preparation'], replay=environment)
    start = record(observed()); _atomic(out/'START.json', c.canonical(start))
    expected = binding['resources']['replay_environment']
    c.require(start['binding'] == binding and start['replay_environment'] == expected
              and start['source_archive_sha256'] == binding['source_archive_sha256'],
              'replay child loaded something other than the binding')
    games = out/'games'; games.mkdir(); bound = []
    for done, game in enumerate(spec['games']):
        ordinal = game['ordinal']; declared = dataset._declared['games'][ordinal]
        source = c.document(game['source_raw'].encode(), max_string=16*1024*1024)
        rows, ledger, status, refusal, guarded, codes = prep.replay_archive_game(environment, source=source, game=declared,
            factory=factory, vocab=vocab, expected=expected, set_source=tables.source)
        arrays, keep = data.columns(rows, dataset=dataset, ordinal=ordinal)
        buffer = io.BytesIO(); np.savez(buffer, __keep__=np.asarray(keep, dtype=bool), **arrays); blob = buffer.getvalue()
        _atomic(games/f'{ordinal:08d}.npz', blob)
        result = dict(ordinal=ordinal, status=status, refusal=refusal, ledger=ledger, encoded=len(rows), guarded_commands=guarded,
                      annotation=(columns := prep.annotation_columns([code for code, kept in zip(codes, keep) if kept])),
                      inconsistent=columns['availability'].count('i'),
                      result_sha256=prep.result_digest(ordinal, declared['game_id'], arrays, columns),
                      npz_sha256=hashlib.sha256(blob).hexdigest())
        _atomic(games/f'{ordinal:08d}.json', c.canonical(result))
        bound.append(dict(ordinal=ordinal, result_sha256=result['result_sha256']))
        _atomic(out/'heartbeat.json', json.dumps(dict(games_replayed=done + 1, games=len(spec['games']),
                                                      pid=os.getpid(), t=time.time())).encode())
    end = record(observed()); end['games'] = [g['ordinal'] for g in spec['games']]; end['results'] = bound
    end['seconds'] = time.monotonic() - started
    _atomic(out/'END.json', c.canonical(end))


if __name__ == '__main__':
    try:
        main(sys.argv[1])
    except BaseException as error:   # a typed failure record: the parent stops (no retry); a kill leaves none
        spec = json.loads(Path(sys.argv[1]).read_bytes())
        _atomic(Path(spec['out'])/'ERROR.json', json.dumps(dict(type=type(error).__name__, message=str(error)[:2000])).encode())
        raise
