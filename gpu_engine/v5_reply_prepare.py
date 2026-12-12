"""Pinned source ingestion through the frozen views, then one record publisher.

No labels are reconstructed here. Human rows use human_rows; archive rows go
through the archive reader and complete replay. Excluded sources produce only
an accounting record, never a verification ledger promoted to fitting evidence.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np

from . import v5_reply_contract as c, v5_reply_data as data, v5_reply_views as views


def builder_identity():
    from . import v5_reply_prefix, g3rb_views, public_active, engine_request_source, v5_fp_archive_views, fp_journal_archive
    from pokezero import own_moves, belief, dex
    modules = (views, v5_reply_prefix, g3rb_views, public_active, engine_request_source,
               v5_fp_archive_views, fp_journal_archive, own_moves, belief, dex)
    hashes = {m.__name__: hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for m in (*modules, c, data)}
    hashes[__name__] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return c.sha(hashes)


@c.entrance
def view_binding(factory, *, calculator=None, preparation=None):
    from pokezero.posterior_law_flag import run_declaration
    config = factory.config; actor = factory.contract
    prior = np.asarray(factory.tail.tables.law_prior)
    result = dict(schema=views.SCHEMA, view='b', builder_sha256=builder_identity(),
        checkpoint_sha256=actor.checkpoint_sha256,
        category_vocabulary_sha256=config.category_vocabulary_sha256,
        category_vocab_size=config.category_vocab_size,
        label_vocabulary_sha256=config.label_vocabulary.sha256,
        self_moves=actor.self_moves, set_posterior_law=actor.set_posterior_law,
        law_sha256=run_declaration(actor.set_posterior_law)[1],
        law_prior_sha256=hashlib.sha256(c.canonical([prior.dtype.str, list(prior.shape)]) + prior.tobytes()).hexdigest(),
        law_evidence='protocol-root-peer', gender_blind=True, bench_order='reconstructed-request',
        calculator=calculator, preparation=preparation, fitting_population=c.FITTING_POPULATION,
        censors=list(views.CENSORS))
    return c.binding(result, expected=result)


@c.entrance
def prepare_source(directory, *, dataset, ordinal, source_raw, factory, tables=None,
                   calculator=None, env=None):
    """Commit one entire source or counted refusal; operational failures propagate.

    ``source_raw`` is the independently pinned input row, not a path to reopen.
    The declaration separately pins replay content and metadata bytes, so changing
    a rating, source index or seed cannot silently preserve a source's identity.
    """
    declared = dataset._declared; c.integer(ordinal, high=len(declared['games'])-1)
    game = declared['games'][ordinal]; binding = declared['binding']
    c.require(type(source_raw) is bytes and hashlib.sha256(source_raw).hexdigest() == game['input_sha256'],
              'consumed source metadata differs from declaration')
    source = c.document(source_raw, max_string=16*1024*1024)
    observed = view_binding(factory, calculator=binding['calculator'], preparation=binding['preparation'])
    c.binding(observed, expected=binding)
    if binding['preparation'] is None:
        c.require(calculator is None, 'unexpected calculator')
    else:
        from .v5_reply_calculator import Calculator
        c.require(type(calculator) is Calculator and calculator.target == binding['preparation'],
                  'explicit matching calculator required')
    if game['origin'] == 'human':
        c.require(source['id'] == game['native_id'] and source['index'] == game['source_index']
            and type(source['log']) is str
            and hashlib.sha256(source['log'].encode()).hexdigest() == game['source_sha256'],
            'human replay content or identity differs')
    else:
        c.require(source['game_id'] == game['native_id'] and source['cluster_index'] == game['source_index']
            and source['split'] == game['role'] and [source['battle_seed'], source['fp_seed']] == game['seed']
            and source['journal_file_sha256'] == game['source_sha256'], 'archive content or seed differs')
    status = 'accepted'
    if game['role'] in ('excluded', 'retired', 'unused'):
        rows = []
        ledger = dict(decision_attempted=0, decision_encoded=0, decision_discarded=0,
                      decision_count_known=False, **{'censor:role_not_materialized': 0})
        status = 'excluded'
    else:
        try:
            if game['origin'] == 'human':
                rows = views.human_rows(tables, factory, source, imputations=game['imputations'])
            else:
                from . import fp_journal_archive as archive, v5_fp_archive_views as replay
                c.require(env is not None and game['imputations'] == 1, 'archive environment and one exact reconstruction required')
                try:
                    bundle = archive.load_replay_bundle(source)
                except archive.ArchiveError as error:
                    if error.code == 'io_error':
                        raise OSError('archive source is operationally unavailable') from error
                    attempted = c.integer(source['decision_count'], high=100000)
                    refusal = views.ViewError('archive_' + error.code)
                    views.reject_game(refusal, {}, attempted=attempted, count_known=True)
                    raise refusal from error
                rows = replay.replay_bundle(env, bundle, factory)
            ledger = rows.admission
        except views.ViewError as error:
            c.require(type(error.admission) is dict, 'refused view lacks admission accounting')
            rows, ledger, status = [], error.admission, 'refused'
    arrays, keep = data.columns(rows, dataset=dataset, ordinal=ordinal)
    if binding['calculator'] is not None:
        if len(arrays['label']):
            arrays = calculator(arrays)
        else:
            arrays.update({k: np.empty((0,)+shape, dtype) for k, (shape, dtype) in c.row_layout(binding).items()
                           if k.startswith('v5_calc.')})
    _, partial = c.rows(arrays, dataset=declared, source_ordinals=[ordinal], role=game['role'])
    stats = dict(attempted=ledger['decision_attempted'], encoded=len(rows),
        discarded=ledger['decision_discarded'], filtered=len(rows)-int(keep.sum()),
        fitting=len(arrays['label']), full=int((~partial).sum()), partial=int(partial.sum()),
        count_known=ledger['decision_count_known'],
        causes={k[7:]: v for k, v in ledger.items() if k.startswith('censor:') and not k.endswith((':p1', ':p2'))})
    return data.save_shard(directory, arrays, dataset=dataset, ordinal=ordinal, census=stats, status=status)
