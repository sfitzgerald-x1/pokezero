"""The independent consumed-object check (gpu_engine/a2_consumed_check.py): a positive control on the real declared
objects, and refusal controls, each refusing BY NAME: a swapped index row, an alias redirection, a wrong dex root, a
substituted dex cache entry, a wrong Node, a table mutated after the check, a wrong prior, an incomplete count.

Needs the verified December set-source checkout and Node v22.22.2 (the held runner): A2CC_ROOT (default the verified
root), A2CC_MECHANICS_ROOT (default A2CC_ROOT), A2CC_WRONG_ROOT (default the April root), A_NODE.
"""
import copy
import hashlib
import json
import os
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gpu_engine import a2_consumed_check as CC

ROOT = os.environ.get('A2CC_ROOT', '/shared/v2p/sd-dec-verified/root-24c80eefdadc02bbcac1d3a3e69c9f89dad244f7')
MECHANICS = os.environ.get('A2CC_MECHANICS_ROOT', ROOT)
WRONG_ROOT = os.environ.get('A2CC_WRONG_ROOT', '/shared/showdown-play')
NODE = os.environ.get('A_NODE') or shutil.which('node')
ARCHIVES = ('a2' * 32, 'a3' * 32)

pytestmark = pytest.mark.skipif(not (Path(ROOT).is_dir() and NODE), reason='needs the verified checkout and Node')


@pytest.fixture(scope='module')
def real():
    """The declared route's real objects: set_source.load (the tables declared_tables returns), the mechanics dex from
    the process cache, a registration measured from the same checkout and Node."""
    from pokezero import dex as D, set_source as SS
    from gpu_engine import public_belief
    tables = SS.load('sets-24c80eef', set_source_root=ROOT, mechanics_root=MECHANICS)
    root = str(Path(MECHANICS).resolve())
    registration = CC.measure_registration(root, NODE, archives=ARCHIVES)
    return SimpleNamespace(tables=tables, source=tables.world.source, vocabulary=tables.category_vocabulary,
                           labels=tables.label_vocabulary, prior=tables.world.k1_prior, root=root,
                           compiled=public_belief.compile_source(tables.world.source),
                           dex=D.load_showdown_dex_cached(root), registration=registration)


@pytest.fixture
def env(monkeypatch, real, tmp_path):
    """Root variables at the checkout, the source registered by hash (as prepare_readers does), and the measured
    registration written and bound as the registered one."""
    from gpu_engine import device_set_posterior as DSP
    for name in CC.ROOT_VARIABLES:
        monkeypatch.setenv(name, real.root)
    monkeypatch.setitem(DSP._SOURCES, real.source.metadata.source_hash, real.source)
    path = tmp_path / 'registration.json'
    blob = (json.dumps(real.registration, sort_keys=True) + '\n').encode()
    path.write_bytes(blob)
    digest = hashlib.sha256(blob).hexdigest()
    monkeypatch.setattr(CC, 'REGISTERED_REGISTRATION_SHA256', digest)
    document, sha = CC.load_registration(path, digest)
    return SimpleNamespace(document=document, sha=sha)


def consumed(real, *, vocabulary=None, law=None, belief_tables=None, **overrides):
    from gpu_engine.v5_device_rollout import Bindings
    v = vocabulary if vocabulary is not None else real.vocabulary
    binding = CC.binding_sha256(v.tokens, v.oov_buckets, v.aliases)
    model_config = SimpleNamespace(category_vocab_size=v.size, category_vocabulary_sha256=binding,
                                   label_vocabulary=real.labels)
    contract = SimpleNamespace(belief_set_source_hash=real.source.metadata.source_hash,
                               category_vocab_sha256=CC.tokens_sha256(v.tokens), categorical_vocab_size=v.size,
                               set_posterior_law=law)
    bindings = Bindings(binding, real.labels, 'ab' * 32, ARCHIVES, (True, True), 'a4' * 32)
    fields = dict(mode='declared', vocabulary=v, vocabularies=dict(python_config=v), source=real.source,
                  compiled_source=real.compiled, dex=real.dex, showdown_root=real.root,
                  node_paths=dict(runner=NODE, python_config=NODE), contract=contract, model_config=model_config,
                  bindings=bindings, labels_vocabulary=real.labels, law=law, belief_tables=belief_tables,
                  recipe_learner_sides=(True, True))
    fields.update(overrides)
    return CC.Consumed(**fields)


def fresh_vocabulary(real, *, aliases=None):
    from pokezero.category_vocab import CategoryVocabulary
    v = real.vocabulary
    return CategoryVocabulary(tuple(v.tokens), v.oov_buckets, dict(v.aliases) if aliases is None else aliases)


def refuses(code, item, fn):
    with pytest.raises(CC.ConsumedRefusal) as raised:
        fn()
    assert (raised.value.code, raised.value.item) == (code, item), str(raised.value)
    return raised.value


# ----------------------------------------------------------------------------------------------------- positive

def test_positive_control_counts_every_stated_item(real, env):
    seal = CC.check_consumed(consumed(real), env.document, env.sha)
    seal.recheck('unit-0')
    record = seal.final(p_owners_expected=0)
    assert record['complete'], record['reasons']
    assert record['checked_count'] == record['expected_count'] == len(CC.EXPECTED_ITEMS['declared'])
    assert record['missing'] == [] and record['extra'] == []
    print(json.dumps(dict(expected=record['expected_count'], checked=record['checked_count'],
                          index_entries=record['items']['binding.index']['entries'],
                          encoded=record['items']['binding.encode']['strings'],
                          dex=record['items']['dex.content']['sha256'], node=record['items']['node.sha256']['sha256'])))


def test_lineage_copy_is_the_registered_record():
    from pokezero import set_source as SS
    record = SS.LINEAGES['sets-24c80eef']
    assert dict(zip(type(record)._fields, record)) == dict(CC.REGISTERED_LINEAGE)


def test_independent_digests_agree_with_the_reader_definitions(real):
    from pokezero.live_protocol_actor import _vocab_sha
    from pokezero.v5_phasec import category_binding
    from pokezero.set_source import expected_lookup
    v = real.vocabulary
    assert CC.tokens_sha256(v.tokens) == _vocab_sha(v)
    assert CC.binding_sha256(v.tokens, v.oov_buckets, v.aliases) == category_binding(v)
    assert CC.independent_lookup(v.tokens, v.aliases) == expected_lookup(v.tokens, v.aliases) == v._index


# ----------------------------------------------------------------------------------------------------- refusals

def test_refuses_swapped_index_row(real, env):
    v = fresh_vocabulary(real)
    a, b = sorted(v.tokens)[10], sorted(v.tokens)[20]
    v._index[a], v._index[b] = v._index[b], v._index[a]
    refuses('REFUSE_CONSUMED_BINDING', 'binding.index', lambda: CC.check_consumed(
        consumed(real, vocabulary=v, vocabularies=dict(python_config=v)), env.document, env.sha))


def test_refuses_alias_redirection_in_the_alias_table(real, env):
    aliases = dict(real.vocabulary.aliases)
    alias = sorted(aliases)[0]
    aliases[alias] = next(t for t in real.vocabulary.tokens if t != aliases[alias] and t.split(':')[0] ==
                          aliases[alias].split(':')[0])
    v = fresh_vocabulary(real, aliases=aliases)
    refuses('REFUSE_CONSUMED_BINDING', 'binding.aliases', lambda: CC.check_consumed(
        consumed(real, vocabulary=v, vocabularies=dict(python_config=v)), env.document, env.sha))


def test_refuses_alias_redirection_in_the_live_lookup(real, env):
    v = fresh_vocabulary(real)
    alias = CC._normalize(sorted(v.aliases)[0])
    v._index[alias] = v._index[alias] % len(v.tokens) + 1
    refuses('REFUSE_CONSUMED_BINDING', 'binding.index', lambda: CC.check_consumed(
        consumed(real, vocabulary=v, vocabularies=dict(python_config=v)), env.document, env.sha))


def test_refuses_a_reader_holding_another_vocabulary_object(real, env):
    other = fresh_vocabulary(real)
    refuses('REFUSE_CONSUMED_BINDING', 'binding.shared', lambda: CC.check_consumed(
        consumed(real, vocabularies=dict(python_config=other)), env.document, env.sha))


def test_refuses_wrong_dex_root(real, env, monkeypatch):
    from pokezero import dex as D
    if not Path(WRONG_ROOT).is_dir():
        pytest.skip('no second checkout')
    wrong = str(Path(WRONG_ROOT).resolve())
    for name in CC.ROOT_VARIABLES:
        monkeypatch.setenv(name, wrong)
    refuses('REFUSE_CONSUMED_DEX', 'dex.root', lambda: CC.check_consumed(
        consumed(real, showdown_root=wrong, dex=D.load_showdown_dex_cached(wrong)), env.document, env.sha))


def test_refuses_dex_cache_substitution(real, env, monkeypatch):
    from pokezero import dex as D
    monkeypatch.setitem(D._DEX_CACHE, Path(real.root), copy.deepcopy(real.dex))
    refuses('REFUSE_CONSUMED_DEX', 'dex.object', lambda: CC.check_consumed(consumed(real), env.document, env.sha))


def test_refuses_wrong_node(real, env, tmp_path):
    other = tmp_path / 'node'
    shutil.copy2(NODE, other)
    with open(other, 'ab') as handle:
        handle.write(b'\0')                     # a different binary at another path
    refuses('REFUSE_CONSUMED_NODE', 'node.path', lambda: CC.check_consumed(
        consumed(real, node_paths=dict(runner=NODE, python_config=str(other))), env.document, env.sha))


def test_refuses_registered_node_with_another_sha(real, env, tmp_path, monkeypatch):
    document = copy.deepcopy(env.document)
    document['node']['sha256'] = '0' * 64
    refuses('REFUSE_CONSUMED_NODE', 'node.sha256', lambda: CC.check_consumed(consumed(real), document, env.sha))


def test_refuses_table_mutated_after_the_check(real, env):
    v = fresh_vocabulary(real)
    seal = CC.check_consumed(consumed(real, vocabulary=v, vocabularies=dict(python_config=v)), env.document, env.sha)
    key = sorted(v._index)[5]
    v._index[key] = v._index[key] % len(v.tokens) + 1
    refuses('REFUSE_CONSUMED_MUTATED', 'vocabulary', lambda: seal.recheck('unit-1'))
    record = seal.final(p_owners_expected=0)
    assert not record['complete'] and 'REFUSE_CONSUMED_MUTATED' in record['reasons']


def test_refuses_dex_cache_entry_replaced_after_the_check(real, env, monkeypatch):
    from pokezero import dex as D
    seal = CC.check_consumed(consumed(real), env.document, env.sha)
    monkeypatch.setitem(D._DEX_CACHE, Path(real.root), copy.deepcopy(real.dex))
    refuses('REFUSE_CONSUMED_MUTATED', 'dex.cache_slot', lambda: seal.recheck('unit-1'))


def test_refuses_source_registry_substituted_after_the_check(real, env, monkeypatch):
    from gpu_engine import device_set_posterior as DSP
    seal = CC.check_consumed(consumed(real), env.document, env.sha)
    monkeypatch.setitem(DSP._SOURCES, real.source.metadata.source_hash, copy.deepcopy(real.source))
    refuses('REFUSE_CONSUMED_MUTATED', 'source.registry_slot', lambda: seal.recheck('unit-1'))


def test_incomplete_when_an_item_or_a_p_owner_is_unchecked(real, env, monkeypatch):
    seal = CC.check_consumed(consumed(real), env.document, env.sha)
    record = seal.final(p_owners_expected=2)
    assert not record['complete'] and record['reasons'] == ['REFUSE_CONSUMED_INCOMPLETE']
    stated = CC.EXPECTED_ITEMS['declared']
    monkeypatch.setattr(CC, 'EXPECTED_ITEMS', {'declared': stated + ('dex.unlisted',)})
    record = seal.final(p_owners_expected=0)
    assert not record['complete'] and record['missing'] == ['dex.unlisted']
    assert record['checked_count'] == len(stated) == record['expected_count'] - 1


def test_refuses_unregistered_registration(real, env, monkeypatch):
    monkeypatch.setattr(CC, 'REGISTERED_REGISTRATION_SHA256', None)
    refuses('REFUSE_CONSUMED_REGISTRATION', 'registration.bound',
            lambda: CC.check_consumed(consumed(real), env.document, env.sha))


# ----------------------------------------------------------------------------------------------------- prior

def _law_tables(real, prior):
    from gpu_engine import engine_device_belief as EDB
    valid, logp, p1, count = EDB.law_source_tables(real.compiled, prior=prior)
    return SimpleNamespace(law_valid=valid, law_logp=logp, law_p1=p1, law_count=count)


def test_prior_passes_when_w_and_d_read_the_lineage_k1(real, env, monkeypatch):
    from pokezero import recorded_encoder_runner as RER, set_posterior_tables as T
    monkeypatch.setitem(RER._K1_PRIORS, (real.source.metadata.source_hash, T.k1_prior), real.prior)
    seal = CC.check_consumed(consumed(real, law=3, belief_tables=_law_tables(real, real.prior)), env.document, env.sha)
    assert seal.final(p_owners_expected=0)['complete']


def test_refuses_d_law_tables_of_another_prior(real, env, monkeypatch):
    from fractions import Fraction
    from pokezero import recorded_encoder_runner as RER, set_posterior_tables as T
    monkeypatch.setitem(RER._K1_PRIORS, (real.source.metadata.source_hash, T.k1_prior), real.prior)
    other = {k: tuple(Fraction(1, len(row)) for _ in row) for k, row in real.prior.items()}
    refuses('REFUSE_CONSUMED_PRIOR', 'prior.d_tables', lambda: CC.check_consumed(
        consumed(real, law=3, belief_tables=_law_tables(real, other)), env.document, env.sha))


def test_law_prior_this_tree_resolves(real, env):
    """FINDING RECEIPT: with nothing seeded, the prior W's host fold resolves for the declared source on this tree.
    Either it is the lineage's K1 (pass) or the check refuses REFUSE_CONSUMED_PRIOR; the observed outcome is printed."""
    try:
        CC.check_consumed(consumed(real, law=3, belief_tables=_law_tables(real, real.prior)), env.document, env.sha)
        outcome = 'lineage K1'
    except CC.ConsumedRefusal as refusal:
        assert (refusal.code, refusal.item) == ('REFUSE_CONSUMED_PRIOR', 'prior.w_fold')
        outcome = refusal.detail
    print(json.dumps(dict(w_fold_prior=outcome)))


# ----------------------------------------------------------------------------------------------------- P owners

def _p_owner(real, config):
    from pokezero.local_showdown import LocalShowdownEnv
    return SimpleNamespace(backend=SimpleNamespace(env=LocalShowdownEnv(config)), owner='p1', case='t',
                           contract=None)


def test_p_owner_on_the_declared_config_passes_and_a_plain_config_refuses(real, env):
    from pokezero.local_showdown import DeclaredSourceConfig, LocalShowdownConfig
    c = consumed(real)
    seal = CC.check_consumed(c, env.document, env.sha)
    common = dict(showdown_root=real.root, node_binary=NODE, category_vocab=real.vocabulary, set_belief_source=True)
    owner = _p_owner(real, DeclaredSourceConfig(set_source='sets-24c80eef', set_source_tables=real.tables, **common))
    owner.contract = c.contract
    seal.check_p_owner(owner)
    seal.check_p_owner(owner)
    assert seal.final(p_owners_expected=2)['complete']
    plain = _p_owner(real, LocalShowdownConfig(**common))
    plain.contract = c.contract
    refuses('REFUSE_CONSUMED_SOURCE', 'p.belief_source', lambda: seal.check_p_owner(plain))


def test_observed_prior_of_the_wire_fold_and_the_device_law_tables(real):
    """The OBSERVED digests on this tree, with nothing seeded: the prior W's host fold reads (recorded_encoder_runner.
    _k1_prior through device_set_posterior.bound_source) and D's law tables as the trainer's compile builds them
    (engine_device_belief.law_source_tables with no prior), against the lineage's K1 (50831535...)."""
    from gpu_engine import device_set_posterior as DSP, engine_device_belief as EDB
    from pokezero import recorded_encoder_runner as RER
    DSP.register_source(real.source)
    w_prior = RER._k1_prior(DSP.bound_source(real.source.metadata.source_hash))
    d_tables = EDB.law_source_tables(real.compiled)                       # no prior: the trainer's call
    lineage_tables = EDB.law_source_tables(real.compiled, prior=real.prior)
    observed = dict(w_fold_prior_sha256=CC.prior_sha256(w_prior), lineage_prior_sha256=CC.prior_sha256(real.prior),
                    d_tables_equal_lineage_k1=all(np.array_equal(a, b) for a, b in zip(d_tables, lineage_tables)),
                    d_tables_sha256=CC._law_tables_digest(SimpleNamespace(**dict(zip(
                        ('law_valid', 'law_logp', 'law_p1', 'law_count'), d_tables)))))
    print(json.dumps(observed))
    assert observed['w_fold_prior_sha256'] == CC.REGISTERED_LINEAGE['k1_prior_sha256'] == observed['lineage_prior_sha256']
    assert observed['d_tables_equal_lineage_k1']
