"""Tests for the counted-standard consumed-object check (gpu_engine/a2_consumed_check.py) and its
production-path mutations (gpu_engine/a2_consumed_mutations.py).

Needs the verified December checkout and Node v22.22.2 via environment variables only:
  A2CC_ROOT            verified December checkout
  A2CC_MECHANICS_ROOT  default A2CC_ROOT
  A2CC_WRONG_ROOT      second checkout (for wrong-root negative)
  A_NODE               Node v22.22.2 binary (or on PATH)
"""
import copy
import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from gpu_engine import a2_consumed_check as CC
from gpu_engine import a2_consumed_mutations as CM
from gpu_engine import a2_evaluate as E
from gpu_engine import a2_schema as S

ROOT = os.environ.get('A2CC_ROOT', '')
MECHANICS = os.environ.get('A2CC_MECHANICS_ROOT', ROOT)
WRONG_ROOT = os.environ.get('A2CC_WRONG_ROOT', '')
NODE = os.environ.get('A_NODE') or shutil.which('node')
ARCHIVES = ('a2' * 32, 'a3' * 32)

pytestmark = pytest.mark.skipif(not (ROOT and Path(ROOT).is_dir() and NODE),
                                reason='needs A2CC_ROOT (verified checkout) and Node (A_NODE or PATH)')


@pytest.fixture(scope='module')
def real():
    from pokezero import dex as D, set_source as SS
    from gpu_engine import public_belief
    tables = SS.load('sets-24c80eef', set_source_root=ROOT, mechanics_root=MECHANICS)
    root = str(Path(MECHANICS).resolve())
    registration = CC.measure_registration(root, NODE, cluster='test', archives=ARCHIVES)
    return SimpleNamespace(
        tables=tables, source=tables.world.source, vocabulary=tables.category_vocabulary,
        labels=tables.label_vocabulary, prior=tables.world.k1_prior, root=root,
        compiled=public_belief.compile_source(tables.world.source),
        dex=D.load_showdown_dex_cached(root), registration=registration,
    )


def registration_of(document, monkeypatch):
    reg = CC.Registration((json.dumps(document, sort_keys=True) + '\n').encode())
    monkeypatch.setattr(CC, 'REGISTERED_REGISTRATION_SHA256', reg.sha256)
    return reg


def spawn_node(binary, **environ):
    return subprocess.Popen([str(binary), '-e', 'setInterval(() => {}, 1e6)'], env=dict(os.environ, **environ))


@pytest.fixture
def env(monkeypatch, real, tmp_path):
    from gpu_engine import device_set_posterior as DSP
    from pokezero import recorded_encoder_runner as RER, set_posterior_tables as T
    for name in CC.ROOT_VARIABLES:
        monkeypatch.setenv(name, real.root)
    monkeypatch.setitem(DSP._SOURCES, real.source.metadata.source_hash, real.source)
    monkeypatch.setitem(RER._K1_PRIORS, (real.source.metadata.source_hash, T.k1_prior), real.prior)
    path = tmp_path / 'registration.json'
    path.write_bytes(registration_of(real.registration, monkeypatch).blob)
    reg = CC.load_registration(path, hashlib.sha256(path.read_bytes()).hexdigest())
    child = spawn_node(NODE)
    yield SimpleNamespace(reg=reg, document=reg.document, child=child)
    child.kill()
    child.wait()


def _law_tables(source, compiled, prior):
    arrays = CC._independent_law_tables(source, compiled, prior)
    return SimpleNamespace(**arrays)


def _catalog(real, *, source=None, compiled=None, vocabulary=None, dex=None, law=3, tag='main'):
    v = vocabulary if vocabulary is not None else real.vocabulary
    cs = compiled if compiled is not None else real.compiled
    dx = dex if dex is not None else real.dex
    return SimpleNamespace(
        source=cs, vocabulary=v, dex=dx,
        masks=SimpleNamespace(set_posterior_law=law),
        checkpoint_sha256='ab' * 32,
        tag=tag,
    )


def _consumed(real, *, route='declared', vocabulary=None, law=3, belief_tables='DEFAULT',
              catalog='DEFAULT', w_factory='DEFAULT', w_adapter='DEFAULT',
              source=None, compiled_source='DEFAULT', dex='DEFAULT', **overrides):
    from gpu_engine.v5_device_rollout import Bindings
    v = vocabulary if vocabulary is not None else real.vocabulary
    src = source if source is not None else real.source
    cs = (None if route == 'custom_P' else real.compiled) if compiled_source == 'DEFAULT' else compiled_source
    dx = real.dex if dex == 'DEFAULT' else dex
    binding = CC.binding_sha256(v.tokens, v.oov_buckets, v.aliases)
    model_config = SimpleNamespace(category_vocab_size=v.size, category_vocabulary_sha256=binding,
                                   label_vocabulary=real.labels)
    contract = SimpleNamespace(belief_set_source_hash=src.metadata.source_hash,
                               category_vocab_sha256=CC.tokens_sha256(v.tokens), categorical_vocab_size=v.size,
                               set_posterior_law=law)
    bindings = Bindings(binding, real.labels, 'ab' * 32, ARCHIVES, (True, True), 'a4' * 32)
    cat = (None if route == 'custom_P' else _catalog(real, source=src, compiled=cs, vocabulary=v, dex=dx, law=law)) \
        if catalog == 'DEFAULT' else catalog
    if belief_tables == 'DEFAULT':
        bt = None if route == 'custom_P' else _law_tables(src, cs, overrides.get('law_prior') or real.prior)
    else:
        bt = belief_tables
    if w_factory == 'DEFAULT':
        fac = SimpleNamespace(catalog=cat, functions=SimpleNamespace(catalog=cat),
                              adapter=SimpleNamespace(catalog=cat)) if CC.ROUTE_W_REQUIRED[route] else None
    else:
        fac = w_factory
    if w_adapter == 'DEFAULT':
        adap = SimpleNamespace(catalog=cat) if CC.ROUTE_W_REQUIRED[route] else None
    else:
        adap = w_adapter
    vocabs = dict(python_config=v)
    if fac is not None and getattr(fac, 'catalog', None) is not None:
        vocabs['w_factory'] = fac.catalog.vocabulary
    if adap is not None and getattr(adap, 'catalog', None) is not None:
        vocabs['w_adapter'] = adap.catalog.vocabulary
    fields = dict(
        route=route, vocabulary=v, vocabularies=vocabs, source=src, compiled_source=cs, dex=dx,
        catalog=cat, w_factory=fac, w_adapter=adap,
        showdown_root=real.root, node_paths=dict(runner=NODE, python_config=NODE),
        contract=contract, model_config=model_config, bindings=bindings, labels_vocabulary=real.labels,
        law=law, belief_tables=bt, recipe_learner_sides=(True, True), exec_id='test-exec',
    )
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


def _make_w_stream(cat, contract, owner_side, *, law_prior=None):
    adapter = SimpleNamespace(catalog=cat, law_prior=law_prior, encode=lambda *a, **k: 'encoded')
    backend = SimpleNamespace(catalog=cat, contract=contract, owner=f'p{owner_side + 1}', adapter=adapter)
    capture = SimpleNamespace(catalog=cat)
    return SimpleNamespace(adapter=adapter, backend=backend, capture=capture, owner_side=owner_side)


def _make_p_owner(real, config, contract, owner_name, case):
    from pokezero.local_showdown import LocalShowdownEnv
    env_obj = LocalShowdownEnv(config)
    backend = SimpleNamespace(env=env_obj, encode=lambda *a, **k: ('obs', ()))
    return SimpleNamespace(backend=backend, owner=owner_name, case=case, contract=contract)


def _assert_no_self_reported_booleans(obj, path='$'):
    """Recursively verify NO 'ok', 'complete', or 'ownership_verified' key exists anywhere in sealed records."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert k not in ('ok', 'complete', 'ownership_verified'), f'forbidden boolean key {k!r} at {path}'
            _assert_no_self_reported_booleans(v, f'{path}.{k}')
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            _assert_no_self_reported_booleans(item, f'{path}[{i}]')


def _seal_complete_unit(seal, real, c, unit, *, node=NODE, monkeypatch=None):
    """Exercise real W, P, and D owners + consumer use events for ``unit`` according to ``c.route``."""
    from pokezero.local_showdown import DeclaredSourceConfig
    from gpu_engine import a2_python_constructed as PC
    if CC.ROUTE_W_REQUIRED[c.route]:
        for side in (0, 1):
            st = _make_w_stream(c.catalog, c.contract, side, law_prior=c.law_prior)
            seal.check_w_owner(st, unit=unit, owner=f'p{side + 1}')
            st.adapter.encode('req', owner_side=side)
    if CC.ROUTE_P_REQUIRED[c.route]:
        cfg = DeclaredSourceConfig(showdown_root=real.root, node_binary=str(node),
                                   category_vocab=c.vocabulary, set_belief_source=True,
                                   set_source='sets-24c80eef', set_source_tables=real.tables)
        for owner_name in CC.OWNERS:
            po = _make_p_owner(real, cfg, c.contract, owner_name, unit)
            seal.check_p_owner(po, unit=unit)
            po.backend.encode('snapshot')
            dex_call = dict(site='local_showdown.py:_load:1', key=real.root, resolved=real.root, id=id(c.dex))
            if monkeypatch is not None:
                monkeypatch.setitem(PC._RECORDS, id(po), [dex_call])
            else:
                PC._RECORDS[id(po)] = [dex_call]
    if CC.ROUTE_D_REQUIRED[c.route]:
        seal.record_d_use(unit, steps=2)
    return seal.recheck(unit)


# ----------------------------------------------------------------------------------------------------- lineage & digests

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


def test_independent_law_tables_match_registered_k1_digest(real):
    from gpu_engine import engine_device_belief as EDB
    indep = CC._independent_law_tables(real.source, real.compiled, real.prior)
    indep_sha = CC._law_tables_digest(SimpleNamespace(**indep))
    edb = EDB.law_source_tables(real.compiled, prior=real.prior)
    for k, arr in zip(CC.LAW_TABLE_ARRAYS, edb):
        assert np.array_equal(indep[k], arr)
    assert indep_sha == CC.REGISTERED_K1_DEVICE_TABLES_SHA256


# ----------------------------------------------------------------------------------------------------- all four routes

def test_declared_route_full_seal_and_offline_verify(real, env, tmp_path, monkeypatch):
    from gpu_engine.observation_parity_gate import seal_run
    c = _consumed(real, route='declared')
    seal = CC.check_consumed(c, env.reg)
    seal.register_simulator_child(env.child.pid, role='simulator', unit='pair:3')
    unit_rec = _seal_complete_unit(seal, real, c, 'pair:3', monkeypatch=monkeypatch)
    run_rec = seal.final(expected_units=['pair:3'])
    _assert_no_self_reported_booleans(run_rec)
    _assert_no_self_reported_booleans(unit_rec)
    assert run_rec['named_limits'] == list(CC.NAMED_LIMITS)
    assert run_rec['reasons'] == [] and run_rec['refusal'] is None

    run_dir = tmp_path / 'declared_run'
    run_dir.mkdir()
    CC.write_consumed(run_dir, run_rec, [unit_rec])
    seal_run(run_dir)

    f = E.Findings()
    stats = CC.verify_consumed(run_dir, units=['pair:3'], route='declared', registration=env.reg, findings=f)
    assert not f.items, f.items
    assert stats['w_owners_verified'] == 2 and stats['p_owners_verified'] == 2

    # Run the entire production-path mutation suite on this sealed run!
    ok, mut = CM.run_mutations(run_dir, units=['pair:3'], route='declared', registration=env.reg)
    assert ok, json.dumps(mut, indent=2)


def _literal_fixture(real, monkeypatch):
    from gpu_engine import device_set_posterior as DSP, engine_device_belief as EDB, public_belief
    from pokezero import recorded_encoder_runner as RER
    literal = dataclasses.replace(real.source, metadata=dataclasses.replace(real.source.metadata,
                                                                            source_hash='0123456789abcdef'))
    monkeypatch.delitem(DSP._SOURCES, real.source.metadata.source_hash, raising=False)
    for k in [k for k in RER._K1_PRIORS if k[0] == real.source.metadata.source_hash]:
        monkeypatch.delitem(RER._K1_PRIORS, k)
    monkeypatch.setitem(DSP._SOURCES, '0123456789abcdef', literal)
    prior = CC._uniform_literal_prior(literal)
    monkeypatch.setitem(EDB._LAW_PRIORS, '0123456789abcdef', prior)
    compiled = public_belief.compile_source(literal)
    return literal, prior, compiled


def test_literal_l3_and_custom_p_paired_routes_round_trip(real, env, tmp_path, monkeypatch):
    """Custom witness modeled as TWO routes sharing unit id 'w:custom-1':
      - literal_L3: literal W + D, uniform literal prior, mandatory D law tables, process isolation;
      - custom_P:   declared P (DeclaredSourceConfig, sets-24c80eef), consumed law prior strictly NULL."""
    from gpu_engine.observation_parity_gate import seal_run
    shared_unit = 'w:custom-1'

    # 1) literal_L3 subleg
    literal, prior, compiled = _literal_fixture(real, monkeypatch)
    lit_payload = CC._source_payload_sha256(literal)
    c_l3 = _consumed(real, route='literal_L3', source=literal, compiled_source=compiled,
                     law_prior=prior, expected_literal_source_sha256=lit_payload)
    seal_l3 = CC.check_consumed(c_l3, env.reg)
    u_l3 = _seal_complete_unit(seal_l3, real, c_l3, shared_unit, monkeypatch=monkeypatch)
    r_l3 = seal_l3.final(expected_units=[shared_unit])
    _assert_no_self_reported_booleans(r_l3)
    _assert_no_self_reported_booleans(u_l3)
    dir_l3 = tmp_path / 'l3'
    dir_l3.mkdir()
    CC.write_consumed(dir_l3, r_l3, [u_l3])
    seal_run(dir_l3)

    f_l3 = E.Findings()
    CC.verify_consumed(dir_l3, units=[shared_unit], route='literal_L3', registration=env.reg, findings=f_l3,
                       expected_literal_source_sha256=lit_payload)
    assert not f_l3.items, f_l3.items
    ok_l3, mut_l3 = CM.run_mutations(dir_l3, units=[shared_unit], route='literal_L3', registration=env.reg)
    assert ok_l3, json.dumps(mut_l3, indent=2)

    # 2) custom_P subleg (shared unit id, declared P, honest NULL law prior)
    c_cp = _consumed(real, route='custom_P', p_law_prior=None)
    seal_cp = CC.check_consumed(c_cp, env.reg)
    u_cp = _seal_complete_unit(seal_cp, real, c_cp, shared_unit, monkeypatch=monkeypatch)
    r_cp = seal_cp.final(expected_units=[shared_unit])
    _assert_no_self_reported_booleans(r_cp)
    _assert_no_self_reported_booleans(u_cp)
    assert r_cp['items']['prior.p_null']['evidence']['law_prior_sha256'] is None
    assert all(po['law_prior_sha256'] is None for po in u_cp['p_owners'])
    dir_cp = tmp_path / 'custom_p'
    dir_cp.mkdir()
    CC.write_consumed(dir_cp, r_cp, [u_cp])
    seal_run(dir_cp)

    f_cp = E.Findings()
    CC.verify_consumed(dir_cp, units=[shared_unit], route='custom_P', registration=env.reg, findings=f_cp)
    assert not f_cp.items, f_cp.items
    ok_cp, mut_cp = CM.run_mutations(dir_cp, units=[shared_unit], route='custom_P', registration=env.reg)
    assert ok_cp, json.dumps(mut_cp, indent=2)


def test_guard_d_only_route_round_trip(real, env, tmp_path, monkeypatch):
    from gpu_engine.observation_parity_gate import seal_run
    c = _consumed(real, route='guard_d_only')
    seal = CC.check_consumed(c, env.reg)
    u = _seal_complete_unit(seal, real, c, 'guard:1', monkeypatch=monkeypatch)
    r = seal.final(expected_units=['guard:1'])
    _assert_no_self_reported_booleans(r)
    _assert_no_self_reported_booleans(u)
    d = tmp_path / 'guard'
    d.mkdir()
    CC.write_consumed(d, r, [u])
    seal_run(d)
    f = E.Findings()
    CC.verify_consumed(d, units=['guard:1'], route='guard_d_only', registration=env.reg, findings=f)
    assert not f.items, f.items


# ----------------------------------------------------------------------------------------------------- pin & registration

def test_refuses_mutated_pin_and_lineage(real, env, monkeypatch):
    from pokezero import search_tables as ST, set_source as SS
    bad_pin = SimpleNamespace(sha256='0' * 64, source_hash=real.source.metadata.source_hash,
                              k1_prior_sha256=CC.REGISTERED_LINEAGE['k1_prior_sha256'])
    monkeypatch.setattr(ST, 'search_table_pin', lambda _name: bad_pin)
    refuses('REFUSE_CONSUMED_PIN', 'pin.record', lambda: CC.check_consumed(_consumed(real), env.reg))

    monkeypatch.setattr(SS, 'LINEAGES', {})
    refuses('REFUSE_CONSUMED_PIN', 'lineage.record', lambda: CC.check_consumed(_consumed(real), env.reg))


def test_refuses_wrong_registration_sha256(real, env, monkeypatch):
    monkeypatch.setattr(CC, 'REGISTERED_REGISTRATION_SHA256', 'f' * 64)
    refuses('REFUSE_CONSUMED_REGISTRATION', 'registration.bound',
            lambda: CC.check_consumed(_consumed(real), env.reg))


# ----------------------------------------------------------------------------------------------------- vocabulary & dex

def test_refuses_vocabulary_tampering(real, env):
    v = fresh_vocabulary(real)
    a, b = sorted(v.tokens)[10], sorted(v.tokens)[20]
    v._index[a], v._index[b] = v._index[b], v._index[a]
    refuses('REFUSE_CONSUMED_BINDING', 'binding.index', lambda: CC.check_consumed(
        _consumed(real, vocabulary=v), env.reg))

    aliases = dict(real.vocabulary.aliases)
    alias = sorted(aliases)[0]
    aliases[alias] = next(t for t in real.vocabulary.tokens if t != aliases[alias]
                          and t.split(':')[0] == aliases[alias].split(':')[0])
    v2 = fresh_vocabulary(real, aliases=aliases)
    refuses('REFUSE_CONSUMED_BINDING', 'binding.aliases', lambda: CC.check_consumed(
        _consumed(real, vocabulary=v2), env.reg))

    other = fresh_vocabulary(real)
    refuses('REFUSE_CONSUMED_BINDING', 'binding.shared', lambda: CC.check_consumed(
        _consumed(real, vocabularies=dict(python_config=other)), env.reg))


def test_refuses_wrong_dex_root_and_cache_substitution(real, env, monkeypatch):
    from pokezero import dex as D
    monkeypatch.setitem(D._DEX_CACHE, Path(real.root), copy.deepcopy(real.dex))
    refuses('REFUSE_CONSUMED_DEX', 'dex.object', lambda: CC.check_consumed(_consumed(real), env.reg))

    if WRONG_ROOT and Path(WRONG_ROOT).is_dir():
        wrong = str(Path(WRONG_ROOT).resolve())
        for name in CC.ROOT_VARIABLES:
            monkeypatch.setenv(name, wrong)
        refuses('REFUSE_CONSUMED_DEX', 'dex.root', lambda: CC.check_consumed(
            _consumed(real, showdown_root=wrong, dex=D.load_showdown_dex_cached(wrong)), env.reg))


# ----------------------------------------------------------------------------------------------------- wire catalog & live slots

def test_refuses_substituted_wire_catalog_with_same_vocabulary(real, env):
    """Same vocabulary object, DIFFERENT catalog object in factory or adapter -> REFUSE_CONSUMED_WIRE_CATALOG."""
    other_cat = _catalog(real, tag='substituted')
    bad_factory = SimpleNamespace(catalog=other_cat, functions=SimpleNamespace(catalog=other_cat),
                                  adapter=SimpleNamespace(catalog=other_cat))
    refuses('REFUSE_CONSUMED_WIRE_CATALOG', 'catalog.w_factory',
            lambda: CC.check_consumed(_consumed(real, w_factory=bad_factory), env.reg))

    bad_adapter = SimpleNamespace(catalog=other_cat)
    refuses('REFUSE_CONSUMED_WIRE_CATALOG', 'catalog.w_adapter',
            lambda: CC.check_consumed(_consumed(real, w_adapter=bad_adapter), env.reg))


def test_live_reader_slot_substitution_caught_at_recheck_and_at_use(real, env):
    """Mutating the ACTUAL factory.catalog / python_config.category_vocab / per-game W adapter.catalog
    (NOT a copied snapshot) is caught at recheck AND at live W encode."""
    from gpu_engine.observation_parity_gate import Readers
    base = _consumed(real)
    cat = base.catalog
    py_cfg = SimpleNamespace(category_vocab=real.vocabulary, showdown_root=real.root, node_binary=NODE)
    factory = SimpleNamespace(catalog=cat, functions=SimpleNamespace(catalog=cat),
                              adapter=SimpleNamespace(catalog=cat))
    adapter = SimpleNamespace(catalog=cat)
    readers = Readers(catalog=cat, contract=base.contract, source=real.source, metadata={}, engine=None,
                      tables=SimpleNamespace(belief=base.belief_tables), adapter=adapter,
                      model_config=base.model_config, labels=None, bindings=base.bindings,
                      factory=factory, python_config=py_cfg, observe=None,
                      recipe={'learner': 'selfplay'}, source_binding='DECLARED')
    c = CC.consumed_from_readers(readers, node_paths=dict(runner=NODE, python_config=NODE))
    seal = CC.check_consumed(c, env.reg)

    # 1) Substitute factory's LIVE catalog slot after startup check -> REFUSE_CONSUMED_MUTATED
    factory.catalog = _catalog(real, tag='evil-swap')
    refuses('REFUSE_CONSUMED_MUTATED', 'catalog.w_factory', lambda: seal.recheck('u0'))
    factory.catalog = cat
    seal.refusal = None

    # 2) Substitute per-game W adapter's LIVE catalog slot BEFORE encode -> REFUSE_CONSUMED_WIRE_CATALOG AT USE!
    st = _make_w_stream(cat, base.contract, 0)
    seal.check_w_owner(st, unit='u1', owner='p1')
    st.adapter.catalog = _catalog(real, tag='at-use-swap')
    refuses('REFUSE_CONSUMED_WIRE_CATALOG', 'w.catalog', lambda: st.adapter.encode('req', owner_side=0))


# ----------------------------------------------------------------------------------------------------- law tables & P NULL prior

def test_refuses_missing_law_tables_on_declared_and_literal_l3(real, env, monkeypatch):
    # Declared with belief_tables=None -> REFUSE_CONSUMED_PRIOR
    refuses('REFUSE_CONSUMED_PRIOR', 'prior.d_tables',
            lambda: CC.check_consumed(_consumed(real, route='declared', belief_tables=None), env.reg))

    # Wrong D law tables on declared (uniform instead of K1)
    other = {k: tuple(Fraction(1, len(row)) for _ in row) for k, row in real.prior.items()}
    refuses('REFUSE_CONSUMED_PRIOR', 'prior.d_tables', lambda: CC.check_consumed(
        _consumed(real, route='declared', belief_tables=_law_tables(real.source, real.compiled, other)), env.reg))

    # literal_L3 with belief_tables=None or law_valid=None -> MUST FAIL (old bug had tables_ok=True!)
    literal, prior, compiled = _literal_fixture(real, monkeypatch)
    refuses('REFUSE_CONSUMED_PRIOR', 'prior.d_tables', lambda: CC.check_consumed(
        _consumed(real, route='literal_L3', source=literal, compiled_source=compiled,
                  law_prior=prior, belief_tables=None), env.reg))
    partial = SimpleNamespace(law_valid=None, law_logp=None, law_p1=None, law_count=None)
    refuses('REFUSE_CONSUMED_PRIOR', 'prior.d_tables', lambda: CC.check_consumed(
        _consumed(real, route='literal_L3', source=literal, compiled_source=compiled,
                  law_prior=prior, belief_tables=partial), env.reg))


def test_refuses_nonnull_p_law_prior_and_undeclared_p_config(real, env):
    from pokezero.local_showdown import DeclaredSourceConfig, LocalShowdownConfig
    # custom_P startup with non-null p_law_prior (claiming K1) -> REFUSE_CONSUMED_PRIOR
    refuses('REFUSE_CONSUMED_PRIOR', 'prior.p_null',
            lambda: CC.check_consumed(_consumed(real, route='custom_P', p_law_prior=real.prior), env.reg))

    # custom_P per-owner with plain LocalShowdownConfig -> REFUSE_CONSUMED_SOURCE
    c = _consumed(real, route='custom_P')
    seal = CC.check_consumed(c, env.reg)
    common = dict(showdown_root=real.root, node_binary=NODE, category_vocab=real.vocabulary, set_belief_source=True)
    plain = _make_p_owner(real, LocalShowdownConfig(**common), c.contract, 'p1', 'w:1')
    refuses('REFUSE_CONSUMED_SOURCE', 'p.belief_source', lambda: seal.check_p_owner(plain, unit='w:1'))

    # custom_P per-owner with DeclaredSourceConfig but non-null env._set_posterior_law_prior -> REFUSE_CONSUMED_PRIOR
    seal2 = CC.check_consumed(c, env.reg)
    decl_cfg = DeclaredSourceConfig(set_source='sets-24c80eef', set_source_tables=real.tables, **common)
    po = _make_p_owner(real, decl_cfg, c.contract, 'p1', 'w:1')
    po.backend.env._set_posterior_law_prior = real.prior
    refuses('REFUSE_CONSUMED_PRIOR', 'p.law_prior', lambda: seal2.check_p_owner(po, unit='w:1'))


# ----------------------------------------------------------------------------------------------------- duplicate owner & verifier use event

def test_refuses_duplicate_owner_and_verifier_use_event_and_missing_use_event(real, env, monkeypatch):
    from pokezero.local_showdown import DeclaredSourceConfig
    from gpu_engine import a2_python_constructed as PC
    c = _consumed(real, route='declared')
    seal = CC.check_consumed(c, env.reg)
    cfg = DeclaredSourceConfig(showdown_root=real.root, node_binary=NODE, category_vocab=real.vocabulary,
                               set_belief_source=True, set_source='sets-24c80eef', set_source_tables=real.tables)

    # Duplicate P owner (unit, 'p1') twice -> REFUSE_CONSUMED_DUPLICATE_OWNER
    p1a = _make_p_owner(real, cfg, c.contract, 'p1', 'u0')
    p1b = _make_p_owner(real, cfg, c.contract, 'p1', 'u0')
    seal.check_p_owner(p1a, unit='u0')
    refuses('REFUSE_CONSUMED_DUPLICATE_OWNER', 'p.owner', lambda: seal.check_p_owner(p1b, unit='u0'))

    # Duplicate W owner (unit, 'p1') twice -> REFUSE_CONSUMED_DUPLICATE_OWNER
    seal_w = CC.check_consumed(c, env.reg)
    st1 = _make_w_stream(c.catalog, c.contract, 0)
    st2 = _make_w_stream(c.catalog, c.contract, 0)
    seal_w.check_w_owner(st1, unit='u0', owner='p1')
    refuses('REFUSE_CONSUMED_DUPLICATE_OWNER', 'w.owner', lambda: seal_w.check_w_owner(st2, unit='u0', owner='p1'))

    # Verifier-origin use event -> REFUSE_CONSUMED_VERIFIER_USE_EVENT
    seal_v = CC.check_consumed(c, env.reg)
    refuses('REFUSE_CONSUMED_VERIFIER_USE_EVENT', 'use_event', lambda: seal_v.record_use_event(
        reader='P', unit='u0', owner='p1', origin='verifier', kind='p_encode',
        site='a2_consumed_check.py:check_p_owner:1', live_slot_bound=True, evidence={}))
    refuses('REFUSE_CONSUMED_VERIFIER_USE_EVENT', 'use_event', lambda: seal_v.record_use_event(
        reader='P', unit='u0', owner='p1', origin='consumer', kind='p_encode',
        site='a2_consumed_check.py:check_p_owner:1', live_slot_bound=True, evidence={}))

    # Empty dex_consumption on built P owner -> REFUSE_CONSUMED_USE_EVENT (no silent pass!)
    seal_e = CC.check_consumed(c, env.reg)
    po = _make_p_owner(real, cfg, c.contract, 'p1', 'u0')
    seal_e.check_p_owner(po, unit='u0')
    monkeypatch.setitem(PC._RECORDS, id(po), [])
    refuses('REFUSE_CONSUMED_USE_EVENT', 'p.dex', lambda: seal_e.recheck('u0'))


# ----------------------------------------------------------------------------------------------------- isolation, actor, child processes

def test_literal_l3_isolation_before_and_after_check(real, env, monkeypatch):
    from gpu_engine import device_set_posterior as DSP
    literal, prior, compiled = _literal_fixture(real, monkeypatch)
    c = _consumed(real, route='literal_L3', source=literal, compiled_source=compiled, law_prior=prior)

    # Declared source present before check -> REFUSE_CONSUMED_ISOLATION
    monkeypatch.setitem(DSP._SOURCES, real.source.metadata.source_hash, real.source)
    refuses('REFUSE_CONSUMED_ISOLATION', 'process.isolation', lambda: CC.check_consumed(c, env.reg))
    monkeypatch.delitem(DSP._SOURCES, real.source.metadata.source_hash)

    # Declared source registered AFTER check -> REFUSE_CONSUMED_MUTATED
    seal = CC.check_consumed(c, env.reg)
    monkeypatch.setitem(DSP._SOURCES, real.source.metadata.source_hash, real.source)
    refuses('REFUSE_CONSUMED_MUTATED', 'process.device_set_posterior._SOURCES', lambda: seal.recheck('u0'))


def test_actor_loaded_checks_and_forced_limit(real, env, monkeypatch):
    v = real.vocabulary
    full_params = {
        'category_embedding.weight': np.zeros((v.size, 4), np.float32),
        'opponent_semantic_head.weight': np.zeros((len(real.labels.opponent_classes), 4), np.float32),
        'hidden_species_head.weight': np.zeros((len(real.labels.species), 4), np.float32),
        'hidden_variant_head.weight': np.zeros((64, 4), np.float32),
    }
    full_meta = dict(category_vocabulary_sha256=CC.binding_sha256(v.tokens, v.oov_buckets, v.aliases),
                     label_vocabulary_sha256=real.labels.sha256)
    CC.check_consumed(_consumed(real, actor_params=full_params, actor_metadata=full_meta), env.reg)

    # Missing required head tensor -> refused (no silent skip!)
    partial = {k: val for k, val in full_params.items() if k != 'hidden_variant_head.weight'}
    refuses('REFUSE_CONSUMED_ACTOR', 'actor.pairing',
            lambda: CC.check_consumed(_consumed(real, actor_params=partial, actor_metadata=full_meta), env.reg))

    # Missing metadata key -> refused
    refuses('REFUSE_CONSUMED_ACTOR', 'actor.pairing',
            lambda: CC.check_consumed(_consumed(real, actor_params=full_params, actor_metadata={}), env.reg))

    # Unregistered forced actor -> refused
    doc = copy.deepcopy(env.document)
    doc['actor']['forced'] = False
    reg = registration_of(doc, monkeypatch)
    refuses('REFUSE_CONSUMED_ACTOR', 'actor.pairing', lambda: CC.check_consumed(_consumed(real), reg))


def test_child_process_launch_ownership_and_env_root_checks(real, env, tmp_path):
    seal = CC.check_consumed(_consumed(real), env.reg)
    # Observed ancestor chain traces back to producing process (no boolean field!)
    children = list(seal.node_processes.values())
    assert children and all(CC._chain_owned_by(ch, seal.process) for ch in children)
    assert all('ownership_verified' not in ch for ch in children)

    # Child running another Node binary -> REFUSE_CONSUMED_NODE
    other = tmp_path / 'node-other'
    shutil.copy2(NODE, other)
    with open(other, 'ab') as fh:
        fh.write(b'\0')
    bad_child = spawn_node(other)
    try:
        refuses('REFUSE_CONSUMED_NODE', 'node.process', lambda: seal.recheck('u0'))
    finally:
        bad_child.kill()
        bad_child.wait()

    # Child missing all ROOT_VARIABLES -> REFUSE_CONSUMED_NODE (no silent skip of missing env!)
    seal2 = CC.check_consumed(_consumed(real), env.reg)
    stripped_env = {k: v for k, v in os.environ.items() if k not in CC.ROOT_VARIABLES}
    missing_env_child = subprocess.Popen([str(NODE), '-e', 'setInterval(() => {}, 1e6)'], env=stripped_env)
    try:
        refuses('REFUSE_CONSUMED_NODE', 'node.process', lambda: seal2.recheck('u0'))
    finally:
        missing_env_child.kill()
        missing_env_child.wait()
