"""The independent consumed-object check (gpu_engine/a2_consumed_check.py): a positive control on the real declared
objects, and refusal controls, each refusing BY NAME: a swapped index row, an alias redirection, a wrong dex root, a
substituted dex cache entry, a wrong Node, a table mutated after the check, a wrong prior, an incomplete count.

Needs the verified December set-source checkout and Node v22.22.2, located by environment variables only: A2CC_ROOT
(the verified checkout), A2CC_MECHANICS_ROOT (default A2CC_ROOT), A2CC_WRONG_ROOT (the April checkout, for the
wrong-root control), A_NODE. Without A2CC_ROOT and a Node the module skips, with that reason.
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

ROOT = os.environ.get('A2CC_ROOT', '')
MECHANICS = os.environ.get('A2CC_MECHANICS_ROOT', ROOT)
WRONG_ROOT = os.environ.get('A2CC_WRONG_ROOT', '')
NODE = os.environ.get('A_NODE') or shutil.which('node')
ARCHIVES = ('a2' * 32, 'a3' * 32)

pytestmark = pytest.mark.skipif(not (ROOT and Path(ROOT).is_dir() and NODE),
                                reason='needs A2CC_ROOT (the verified checkout) and a Node (A_NODE or on PATH)')


@pytest.fixture(scope='module')
def real():
    """The declared route's real objects: set_source.load (the tables declared_tables returns), the mechanics dex from
    the process cache, a registration measured from the same checkout and Node."""
    from pokezero import dex as D, set_source as SS
    from gpu_engine import public_belief
    tables = SS.load('sets-24c80eef', set_source_root=ROOT, mechanics_root=MECHANICS)
    root = str(Path(MECHANICS).resolve())
    registration = CC.measure_registration(root, NODE, cluster='test', archives=ARCHIVES)
    return SimpleNamespace(tables=tables, source=tables.world.source, vocabulary=tables.category_vocabulary,
                           labels=tables.label_vocabulary, prior=tables.world.k1_prior, root=root,
                           compiled=public_belief.compile_source(tables.world.source),
                           dex=D.load_showdown_dex_cached(root), registration=registration)


def registration_of(document, monkeypatch):
    """A registration file of ``document``, bound as THE registered one."""
    reg = CC.Registration((json.dumps(document, sort_keys=True) + '\n').encode())
    monkeypatch.setattr(CC, 'REGISTERED_REGISTRATION_SHA256', reg.sha256)
    return reg


def spawn_node(binary, **environ):
    """A live Node child of this process (as the P bridge and the simulators are), with the root variables of this
    process's environment unless overridden."""
    import subprocess
    return subprocess.Popen([str(binary), '-e', 'setInterval(() => {}, 1e6)'], env=dict(os.environ, **environ))


@pytest.fixture
def env(monkeypatch, real, tmp_path):
    """Root variables at the checkout, the source registered by hash (as prepare_readers does), and the measured
    registration written, loaded from its file and bound as the registered one."""
    from gpu_engine import device_set_posterior as DSP
    for name in CC.ROOT_VARIABLES:
        monkeypatch.setenv(name, real.root)
    monkeypatch.setitem(DSP._SOURCES, real.source.metadata.source_hash, real.source)
    path = tmp_path / 'registration.json'
    path.write_bytes(registration_of(real.registration, monkeypatch).blob)
    reg = CC.load_registration(path, hashlib.sha256(path.read_bytes()).hexdigest())
    child = spawn_node(NODE)
    yield SimpleNamespace(reg=reg, document=reg.document, child=child)
    child.kill()
    child.wait()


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
    seal = CC.check_consumed(consumed(real), env.reg)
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
        consumed(real, vocabulary=v, vocabularies=dict(python_config=v)), env.reg))


def test_refuses_alias_redirection_in_the_alias_table(real, env):
    aliases = dict(real.vocabulary.aliases)
    alias = sorted(aliases)[0]
    aliases[alias] = next(t for t in real.vocabulary.tokens if t != aliases[alias] and t.split(':')[0] ==
                          aliases[alias].split(':')[0])
    v = fresh_vocabulary(real, aliases=aliases)
    refuses('REFUSE_CONSUMED_BINDING', 'binding.aliases', lambda: CC.check_consumed(
        consumed(real, vocabulary=v, vocabularies=dict(python_config=v)), env.reg))


def test_refuses_alias_redirection_in_the_live_lookup(real, env):
    v = fresh_vocabulary(real)
    alias = CC._normalize(sorted(v.aliases)[0])
    v._index[alias] = v._index[alias] % len(v.tokens) + 1
    refuses('REFUSE_CONSUMED_BINDING', 'binding.index', lambda: CC.check_consumed(
        consumed(real, vocabulary=v, vocabularies=dict(python_config=v)), env.reg))


def test_refuses_a_reader_holding_another_vocabulary_object(real, env):
    other = fresh_vocabulary(real)
    refuses('REFUSE_CONSUMED_BINDING', 'binding.shared', lambda: CC.check_consumed(
        consumed(real, vocabularies=dict(python_config=other)), env.reg))


def test_refuses_wrong_dex_root(real, env, monkeypatch):
    from pokezero import dex as D
    if not WRONG_ROOT or not Path(WRONG_ROOT).is_dir():
        pytest.skip('needs A2CC_WRONG_ROOT (a second checkout)')
    wrong = str(Path(WRONG_ROOT).resolve())
    for name in CC.ROOT_VARIABLES:
        monkeypatch.setenv(name, wrong)
    refuses('REFUSE_CONSUMED_DEX', 'dex.root', lambda: CC.check_consumed(
        consumed(real, showdown_root=wrong, dex=D.load_showdown_dex_cached(wrong)), env.reg))


def test_refuses_dex_cache_substitution(real, env, monkeypatch):
    from pokezero import dex as D
    monkeypatch.setitem(D._DEX_CACHE, Path(real.root), copy.deepcopy(real.dex))
    refuses('REFUSE_CONSUMED_DEX', 'dex.object', lambda: CC.check_consumed(consumed(real), env.reg))


def test_refuses_wrong_node(real, env, tmp_path):
    other = tmp_path / 'node'
    shutil.copy2(NODE, other)
    with open(other, 'ab') as handle:
        handle.write(b'\0')                     # a different binary at another path
    refuses('REFUSE_CONSUMED_NODE', 'node.path', lambda: CC.check_consumed(
        consumed(real, node_paths=dict(runner=NODE, python_config=str(other))), env.reg))


def test_refuses_registered_node_with_another_sha(real, env, monkeypatch):
    document = copy.deepcopy(env.document)
    for entry in document['node']['arch'].values():
        entry['sha256'] = '0' * 64
    reg = registration_of(document, monkeypatch)
    refuses('REFUSE_CONSUMED_NODE', 'node.sha256', lambda: CC.check_consumed(consumed(real), reg))


def test_refuses_a_root_registered_for_no_cluster(real, env, monkeypatch):
    document = copy.deepcopy(env.document)
    document['dex']['roots'] = {'elsewhere': '/nonexistent/root'}
    reg = registration_of(document, monkeypatch)
    refuses('REFUSE_CONSUMED_DEX', 'dex.root', lambda: CC.check_consumed(consumed(real), reg))


def test_refuses_a_registration_file_other_than_the_registered_one(real, env, monkeypatch):
    monkeypatch.setattr(CC, 'REGISTERED_REGISTRATION_SHA256', 'f' * 64)
    refuses('REFUSE_CONSUMED_REGISTRATION', 'registration.bound', lambda: CC.check_consumed(consumed(real), env.reg))


def test_refuses_table_mutated_after_the_check(real, env):
    v = fresh_vocabulary(real)
    seal = CC.check_consumed(consumed(real, vocabulary=v, vocabularies=dict(python_config=v)), env.reg)
    key = sorted(v._index)[5]
    v._index[key] = v._index[key] % len(v.tokens) + 1
    refuses('REFUSE_CONSUMED_MUTATED', 'vocabulary', lambda: seal.recheck('unit-1'))
    record = seal.final(p_owners_expected=0)
    assert not record['complete'] and 'REFUSE_CONSUMED_MUTATED' in record['reasons']


def test_refuses_dex_cache_entry_replaced_after_the_check(real, env, monkeypatch):
    from pokezero import dex as D
    seal = CC.check_consumed(consumed(real), env.reg)
    monkeypatch.setitem(D._DEX_CACHE, Path(real.root), copy.deepcopy(real.dex))
    refuses('REFUSE_CONSUMED_MUTATED', 'dex.cache_slot', lambda: seal.recheck('unit-1'))


def test_refuses_source_registry_substituted_after_the_check(real, env, monkeypatch):
    from gpu_engine import device_set_posterior as DSP
    seal = CC.check_consumed(consumed(real), env.reg)
    monkeypatch.setitem(DSP._SOURCES, real.source.metadata.source_hash, copy.deepcopy(real.source))
    refuses('REFUSE_CONSUMED_MUTATED', 'source.registry_slot', lambda: seal.recheck('unit-1'))


def test_incomplete_when_an_item_or_a_p_owner_is_unchecked(real, env, monkeypatch):
    seal = CC.check_consumed(consumed(real), env.reg)
    record = seal.final(p_owners_expected=2)
    assert not record['complete'] and record['reasons'] == ['REFUSE_CONSUMED_INCOMPLETE']
    stated = CC.EXPECTED_ITEMS['declared']
    monkeypatch.setattr(CC, 'EXPECTED_ITEMS', {'declared': stated + ('dex.unlisted',)})
    record = seal.final(p_owners_expected=0)
    assert not record['complete'] and record['missing'] == ['dex.unlisted']
    assert record['checked_count'] == len(stated) == record['expected_count'] - 1


def test_unregistered_registration_runs_every_item_but_is_never_complete(real, env, monkeypatch):
    monkeypatch.setattr(CC, 'REGISTERED_REGISTRATION_SHA256', None)
    record = CC.check_consumed(consumed(real), env.reg).final(p_owners_expected=0)
    assert not record['complete'] and record['missing'] == ['registration.bound']
    assert record['checked_count'] == record['expected_count'] - 1


# ----------------------------------------------------------------------------------------------------- prior

def _law_tables(real, prior):
    from gpu_engine import engine_device_belief as EDB
    valid, logp, p1, count = EDB.law_source_tables(real.compiled, prior=prior)
    return SimpleNamespace(law_valid=valid, law_logp=logp, law_p1=p1, law_count=count)


def test_prior_passes_when_w_and_d_read_the_lineage_k1(real, env, monkeypatch):
    from pokezero import recorded_encoder_runner as RER, set_posterior_tables as T
    monkeypatch.setitem(RER._K1_PRIORS, (real.source.metadata.source_hash, T.k1_prior), real.prior)
    seal = CC.check_consumed(consumed(real, law=3, belief_tables=_law_tables(real, real.prior)), env.reg)
    assert seal.final(p_owners_expected=0)['complete']


def test_refuses_d_law_tables_of_another_prior(real, env, monkeypatch):
    from fractions import Fraction
    from pokezero import recorded_encoder_runner as RER, set_posterior_tables as T
    monkeypatch.setitem(RER._K1_PRIORS, (real.source.metadata.source_hash, T.k1_prior), real.prior)
    other = {k: tuple(Fraction(1, len(row)) for _ in row) for k, row in real.prior.items()}
    refuses('REFUSE_CONSUMED_PRIOR', 'prior.d_tables', lambda: CC.check_consumed(
        consumed(real, law=3, belief_tables=_law_tables(real, other)), env.reg))


def test_law_prior_this_tree_resolves(real, env):
    """FINDING RECEIPT: with nothing seeded, the prior W's host fold resolves for the declared source on this tree.
    Either it is the lineage's K1 (pass) or the check refuses REFUSE_CONSUMED_PRIOR; the observed outcome is printed."""
    try:
        CC.check_consumed(consumed(real, law=3, belief_tables=_law_tables(real, real.prior)), env.reg)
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
    seal = CC.check_consumed(c, env.reg)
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


# ----------------------------------------------------------------------------------------------------- actor pairing

def test_actor_pairing_reads_the_loaded_archive(real, env):
    v = real.vocabulary
    good = {'category_embedding.weight': np.zeros((v.size, 4), np.float32),
            'hidden_species_head.weight': np.zeros((len(real.labels.species), 4), np.float32)}
    seal = CC.check_consumed(consumed(real, actor_params=good, actor_metadata=dict(
        category_vocabulary_sha256=CC.binding_sha256(v.tokens, v.oov_buckets, v.aliases))), env.reg)
    assert seal.items['actor.pairing']['category_rows'] == 917
    wrong = dict(good, **{'category_embedding.weight': np.zeros((v.size - 16, 4), np.float32)})
    refuses('REFUSE_CONSUMED_ACTOR', 'actor.pairing', lambda: CC.check_consumed(
        consumed(real, actor_params=wrong), env.reg))


def test_refuses_an_unregistered_forced_actor(real, env, monkeypatch):
    document = copy.deepcopy(env.document)
    document['actor']['forced'] = False
    reg = registration_of(document, monkeypatch)
    refuses('REFUSE_CONSUMED_ACTOR', 'actor.pairing', lambda: CC.check_consumed(consumed(real), reg))


def test_refuses_another_actor_pairing(real, env):
    from gpu_engine.v5_device_rollout import Bindings
    c = consumed(real)
    c.bindings = Bindings(c.bindings.category_sha256, real.labels, 'ab' * 32, ARCHIVES[::-1], (True, True), 'a4' * 32)
    refuses('REFUSE_CONSUMED_ACTOR', 'actor.pairing', lambda: CC.check_consumed(c, env.reg))


# ----------------------------------------------------------------------------------------------------- witness mode

def _uniform(source):
    from fractions import Fraction
    from pokezero.randbat import canonical_gen3_randbat_species_id
    return {canonical_gen3_randbat_species_id(getattr(u, 'species', k)): tuple(Fraction(1, len(u.variants))
                                                                             for _ in u.variants)
            for k, u in source.universes.items()}


@pytest.fixture
def witness(real, env, monkeypatch):
    """A literal source (the real one under another hash, as a custom-set run's literal source is) in a process where
    the declared source was never registered."""
    import dataclasses
    from gpu_engine import device_set_posterior as DSP, engine_device_belief as EDB, public_belief
    literal = dataclasses.replace(real.source, metadata=dataclasses.replace(real.source.metadata,
                                                                            source_hash='0123456789abcdef'))
    monkeypatch.delitem(DSP._SOURCES, real.source.metadata.source_hash)
    from pokezero import recorded_encoder_runner as RER
    for key in [k for k in RER._K1_PRIORS if k[0] == real.source.metadata.source_hash]:
        monkeypatch.delitem(RER._K1_PRIORS, key)     # earlier tests in this process resolved the declared K1
    monkeypatch.setitem(DSP._SOURCES, '0123456789abcdef', literal)
    prior = _uniform(literal)
    monkeypatch.setitem(EDB._LAW_PRIORS, '0123456789abcdef', prior)
    compiled = public_belief.compile_source(literal)
    sub = SimpleNamespace(compiled=compiled)
    c = consumed(real, mode='witness', law=3, law_prior=prior, source=literal, compiled_source=compiled,
                 belief_tables=_law_tables(sub, prior))
    c.contract.belief_set_source_hash = '0123456789abcdef'
    return SimpleNamespace(c=c, literal=literal, prior=prior, DSP=DSP, EDB=EDB)


def test_witness_mode_counts_its_list_and_seals_the_literal_prior(real, env, witness, monkeypatch):
    seal = CC.check_consumed(witness.c, env.reg)
    record = seal.final(p_owners_expected=0)
    assert record['complete'], record['reasons']
    assert record['checked_count'] == len(CC.EXPECTED_ITEMS['witness'])
    monkeypatch.setitem(witness.EDB._LAW_PRIORS, '0123456789abcdef', dict(witness.prior))
    refuses('REFUSE_CONSUMED_MUTATED', 'prior.witness_slot', lambda: seal.recheck('case-1'))


def test_witness_refuses_a_process_that_registered_the_declared_source(real, env, witness, monkeypatch):
    monkeypatch.setitem(witness.DSP._SOURCES, real.source.metadata.source_hash, real.source)
    refuses('REFUSE_CONSUMED_ISOLATION', 'process.isolation', lambda: CC.check_consumed(witness.c, env.reg))


def test_witness_refuses_the_declared_source_registered_after_the_check(real, env, witness, monkeypatch):
    seal = CC.check_consumed(witness.c, env.reg)
    monkeypatch.setitem(witness.DSP._SOURCES, real.source.metadata.source_hash, real.source)
    refuses('REFUSE_CONSUMED_MUTATED', 'process.device_set_posterior._SOURCES', lambda: seal.recheck('case-1'))


# ----------------------------------------------------------------------------------------------------- every slot

@pytest.fixture
def sealed(real, env, monkeypatch, tmp_path, request):
    """A full declared seal with the law on and two P owners, over private copies where a slot is mutated in place."""
    from pokezero import dex as D, recorded_encoder_runner as RER, set_posterior_tables as T
    from pokezero.local_showdown import DeclaredSourceConfig
    from gpu_engine import device_set_posterior as DSP
    node = tmp_path / 'node'
    shutil.copy2(NODE, node)
    env.child.kill()
    env.child.wait()
    child = spawn_node(node)
    request.addfinalizer(lambda: (child.kill(), child.wait()))
    document = copy.deepcopy(env.document)
    document['node']['paths'] = {'test': str(node.resolve())}
    reg = registration_of(document, monkeypatch)
    dex = copy.deepcopy(real.dex)
    monkeypatch.setitem(D._DEX_CACHE, Path(real.root), dex)
    monkeypatch.setitem(RER._K1_PRIORS, (real.source.metadata.source_hash, T.k1_prior), real.prior)
    v = fresh_vocabulary(real)
    tables = _law_tables(real, real.prior)
    c = consumed(real, vocabulary=v, vocabularies=dict(python_config=v), dex=dex, law=3, belief_tables=tables,
                 node_paths=dict(runner=str(node), python_config=str(node)))
    seal = CC.check_consumed(c, reg)
    config = DeclaredSourceConfig(showdown_root=real.root, node_binary=str(node), category_vocab=v,
                                  set_belief_source=True, set_source='sets-24c80eef', set_source_tables=real.tables)
    owner = _p_owner(real, config)
    owner.contract = c.contract
    seal.consumed.vocabulary = v
    return SimpleNamespace(seal=seal, c=c, v=v, dex=dex, node=node, child=child, tables=tables, owner=owner,
                           key=(real.source.metadata.source_hash, T.k1_prior), DSP=DSP, D=D, RER=RER)


def _pop_one(mapping):
    if not isinstance(mapping, dict):
        pytest.skip(f'a {type(mapping).__name__} cannot be mutated in place')
    key = next(iter(mapping))
    return key, mapping.pop(key)


def test_mutated_after_seal_vocabulary(sealed):
    key = sorted(sealed.v._index)[3]
    sealed.v._index[key] = sealed.v._index[key] % len(sealed.v.tokens) + 1
    refuses('REFUSE_CONSUMED_MUTATED', 'vocabulary', lambda: sealed.seal.recheck('u'))


def test_mutated_after_seal_reader_vocabulary_slot(sealed, real):
    sealed.c.vocabularies['python_config'] = fresh_vocabulary(real)
    refuses('REFUSE_CONSUMED_MUTATED', 'vocabulary.python_config', lambda: sealed.seal.recheck('u'))


def test_mutated_after_seal_source(sealed, real):
    universes = real.source.universes
    if not isinstance(universes, dict):
        pytest.skip(f'a {type(universes).__name__} cannot be mutated in place')
    saved = list(universes.items())
    universes.pop(saved[0][0])
    try:
        refuses('REFUSE_CONSUMED_MUTATED', 'source', lambda: sealed.seal.recheck('u'))
    finally:
        universes.clear()
        universes.update(saved)             # the payload is ordered: restore the exact order
    assert CC._source_payload_sha256(real.source) == CC.REGISTERED_LINEAGE['source_payload_sha256']


def test_mutated_after_seal_source_registry_slot(sealed, real, monkeypatch):
    monkeypatch.setitem(sealed.DSP._SOURCES, real.source.metadata.source_hash, copy.deepcopy(real.source))
    refuses('REFUSE_CONSUMED_MUTATED', 'source.registry_slot', lambda: sealed.seal.recheck('u'))


def test_mutated_after_seal_dex(sealed):
    _pop_one(sealed.dex.moves)
    refuses('REFUSE_CONSUMED_MUTATED', 'dex', lambda: sealed.seal.recheck('u'))


def test_mutated_after_seal_dex_cache_slot(sealed, real, monkeypatch):
    monkeypatch.setitem(sealed.D._DEX_CACHE, Path(real.root), copy.deepcopy(sealed.dex))
    refuses('REFUSE_CONSUMED_MUTATED', 'dex.cache_slot', lambda: sealed.seal.recheck('u'))


def test_mutated_after_seal_node_binary(sealed):
    sealed.child.kill()
    sealed.child.wait()                     # a running image cannot be written
    with open(sealed.node, 'ab') as handle:
        handle.write(b'\0')
    refuses('REFUSE_CONSUMED_MUTATED', 'node.binary', lambda: sealed.seal.recheck('u'))


def test_mutated_after_seal_device_law_tables(sealed):
    sealed.tables.law_logp[1, 0] += 1
    refuses('REFUSE_CONSUMED_MUTATED', 'prior.d_tables', lambda: sealed.seal.recheck('u'))


def test_mutated_after_seal_wire_prior_slot(sealed, real, monkeypatch):
    monkeypatch.setitem(sealed.RER._K1_PRIORS, sealed.key, dict(real.prior))
    refuses('REFUSE_CONSUMED_MUTATED', 'prior.w_slot', lambda: sealed.seal.recheck('u'))


def test_mutated_after_seal_p_belief_source(sealed, real):
    sealed.seal.check_p_owner(sealed.owner)
    sealed.owner.backend.env._belief_set_source = copy.deepcopy(real.source)
    refuses('REFUSE_CONSUMED_MUTATED', 'p0.belief_source', lambda: sealed.seal.recheck('u'))


def test_mutated_after_seal_p_dex_slot(sealed, real, monkeypatch):
    sealed.seal.check_p_owner(sealed.owner)
    monkeypatch.setitem(sealed.D._DEX_CACHE, Path(real.root), copy.deepcopy(sealed.dex))
    # P reaches the dex through the same path-keyed slot as W: the first slot rechecked names it.
    error = refuses_any('REFUSE_CONSUMED_MUTATED', ('dex.cache_slot', 'p0.dex_slot'), lambda: sealed.seal.recheck('u'))
    assert error


def test_full_seal_with_p_owners_is_complete(sealed):
    sealed.seal.check_p_owner(sealed.owner)
    sealed.seal.check_p_owner(sealed.owner)
    sealed.seal.recheck('u')
    record = sealed.seal.final(p_owners_expected=2)
    assert record['complete'], record['reasons']
    assert record['items']['prior.w_fold']['sha256'] == CC.REGISTERED_LINEAGE['k1_prior_sha256']


def refuses_any(code, items, fn):
    with pytest.raises(CC.ConsumedRefusal) as raised:
        fn()
    assert raised.value.code == code and raised.value.item in items, str(raised.value)
    return raised.value


def test_a_p_owner_refused_at_construction_leaves_the_count_short(real, env):
    seal = CC.check_consumed(consumed(real), env.reg)
    seal.check_p_owner(SimpleNamespace(backend=None, refusal=dict(reason='x'), owner='p1', case='t'))
    record = seal.final(p_owners_expected=1)
    assert not record['complete'] and record['p_owners_checked'] == 0


def test_consumed_from_readers_reaches_the_readers_objects(real, env):
    """The extraction the runner uses: every object comes from the readers themselves (catalog, factory and adapter
    catalogs, the P config), and a factory holding another vocabulary refuses."""
    from gpu_engine.observation_parity_gate import Readers
    base = consumed(real)
    catalog = SimpleNamespace(vocabulary=real.vocabulary, source=real.compiled, dex=real.dex,
                              masks=SimpleNamespace(set_posterior_law=None))
    python_config = SimpleNamespace(category_vocab=real.vocabulary, showdown_root=real.root, node_binary=NODE)
    readers = Readers(catalog=catalog, contract=base.contract, source=real.source, metadata={}, engine=None,
                      tables=SimpleNamespace(belief=None), adapter=SimpleNamespace(catalog=catalog),
                      model_config=base.model_config, labels=None, bindings=base.bindings,
                      factory=SimpleNamespace(catalog=catalog), python_config=python_config, observe=None,
                      recipe={'learner': 'selfplay'}, source_binding='DECLARED')
    c = CC.consumed_from_readers(readers, node_paths=dict(runner=NODE, python_config=NODE))
    assert c.mode == 'declared' and sorted(c.vocabularies) == ['python_config', 'w_adapter', 'w_factory']
    assert CC.check_consumed(c, env.reg).final(p_owners_expected=0)['complete']
    readers = readers._replace(factory=SimpleNamespace(catalog=SimpleNamespace(vocabulary=fresh_vocabulary(real))))
    c = CC.consumed_from_readers(readers, node_paths=dict(runner=NODE))
    refuses('REFUSE_CONSUMED_BINDING', 'binding.shared', lambda: CC.check_consumed(c, env.reg))


# ----------------------------------------------------------------------------------------------------- child processes

def test_node_process_reads_the_running_image(real, env):
    seal = CC.check_consumed(consumed(real), env.reg)
    record = seal.items['node.process']
    assert record['ok'] and record['verified'] >= 1
    assert any(v['sha256'] == env.document['node']['arch'][next(iter(env.document['node']['arch']))]['sha256']
               for v in seal.node_processes.values())


def test_refuses_a_child_running_another_node_image(real, env, tmp_path):
    seal = CC.check_consumed(consumed(real), env.reg)
    other = tmp_path / 'node-other'
    shutil.copy2(NODE, other)
    with open(other, 'ab') as handle:
        handle.write(b'\0')
    child = spawn_node(other)
    try:
        refuses('REFUSE_CONSUMED_NODE', 'node.process', lambda: seal.recheck('unit-1'))
    finally:
        child.kill()
        child.wait()


def test_refuses_a_child_launched_against_another_root(real, env):
    seal = CC.check_consumed(consumed(real), env.reg)
    child = spawn_node(NODE, **{name: WRONG_ROOT for name in CC.ROOT_VARIABLES})
    try:
        refuses('REFUSE_CONSUMED_NODE', 'node.process', lambda: seal.recheck('unit-1'))
    finally:
        child.kill()
        child.wait()


def test_no_node_child_leaves_node_process_unchecked(real, env):
    env.child.kill()
    env.child.wait()
    record = CC.check_consumed(consumed(real), env.reg).final(p_owners_expected=0)
    assert not record['complete'] and 'node.process' in record['missing']


def test_node_children_agree_with_the_runner_record(real, env):
    seal = CC.check_consumed(consumed(real), env.reg)
    sha = next(v['sha256'] for v in seal.node_processes.values())
    same = dict(children=[dict(pid=env.child.pid, sha256=sha)])
    record = seal.final(p_owners_expected=0, runner_node_children=same)
    assert record['complete'] and record['node_agreement']['matched'] == 1
    other = dict(children=[dict(pid=env.child.pid, sha256='0' * 64)])
    record = seal.final(p_owners_expected=0, runner_node_children=other)
    assert not record['complete'] and 'REFUSE_CONSUMED_NODE' in record['reasons']


def test_refuses_a_p_owner_holding_another_vocabulary_object(sealed, real):
    from pokezero.local_showdown import DeclaredSourceConfig
    config = DeclaredSourceConfig(showdown_root=real.root, node_binary=str(sealed.node),
                                  category_vocab=fresh_vocabulary(real), set_belief_source=True,
                                  set_source='sets-24c80eef', set_source_tables=real.tables)
    owner = _p_owner(real, config)
    owner.contract = sealed.c.contract
    refuses('REFUSE_CONSUMED_BINDING', 'p.vocabulary', lambda: sealed.seal.check_p_owner(owner))


def test_p_recorded_dex_reads_are_rechecked(sealed, real, monkeypatch):
    """The Python reader's own record of every dex it read (a2_python_constructed.dex_consumption): each read must be
    the sealed dex of the registered root; another object refuses at the recheck."""
    from gpu_engine import a2_python_constructed as PC
    sealed.seal.check_p_owner(sealed.owner)
    good = dict(site='t:1', key=real.root, resolved=real.root, id=id(sealed.dex))
    monkeypatch.setitem(PC._RECORDS, id(sealed.owner), [good])
    sealed.seal.recheck('u0')
    sealed.seal.check_p_owner(sealed.owner)
    monkeypatch.setitem(PC._RECORDS, id(sealed.owner), [good, dict(good, id=id(copy.deepcopy(sealed.dex)))])
    refuses('REFUSE_CONSUMED_DEX', 'p.dex', lambda: sealed.seal.recheck('u1'))
