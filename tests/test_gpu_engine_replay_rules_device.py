"""The compiled replay rules and catalog admission: generated form, specialisation, forged and mixed catalogs."""
from __future__ import annotations

import copy
from dataclasses import dataclass
import os
import pickle
import tempfile
import unittest
import weakref

import jax
import jax.numpy as jnp

from gpu_engine import replay_rules_device as rd
from pokezero import replay_rules as rr
from pokezero.live_protocol_actor import ActorContract
from pokezero.replay_rules import ReplayRuleError

CHAMPION, SUCCESSOR = rr.DESCRIBED_REVISIONS


# ---- a catalog shaped like the encoder's: three aliases of one rules object ----------------------------

@dataclass(frozen=True, eq=False)
class _Tables:
    rules: object


@dataclass(frozen=True, eq=False)
class _Moves:
    device: _Tables


@dataclass(frozen=True, eq=False)
class _Context:
    moves: _Tables


@dataclass(frozen=True, eq=False)
class _Features:
    move_tables: _Tables


@dataclass(frozen=True, eq=False)
class _Catalog:
    moves: _Moves
    context: _Context
    features: _Features


_ORIGINALS = weakref.WeakKeyDictionary()


def _snapshot(catalog):
    return (catalog.moves, catalog.moves.device, catalog.context, catalog.context.moves,
            catalog.features, catalog.features.move_tables)


def _check(catalog):
    """Like the encoder's check_catalog: the original object with its original edges."""
    snapshot = _ORIGINALS.get(catalog)
    if snapshot is None or any(a is not b for a, b in zip(snapshot, _snapshot(catalog))):
        raise ValueError('original catalog required')
    return catalog


rd._register_catalog_type(_Catalog, _check, (('moves', 'device', 'rules'), ('context', 'moves', 'rules'),
                                             ('features', 'move_tables', 'rules')))


def _compile(revision):
    rules = rd.compiled_for_revision(revision)
    tables = _Tables(rules)
    catalog = _Catalog(_Moves(tables), _Context(tables), _Features(tables))
    _ORIGINALS[catalog] = _snapshot(catalog)
    return catalog


def _mixed(device_revision, fold_revision):
    """A catalog whose admission alias and fold alias carry different revisions, registered as original."""
    catalog = _Catalog(_Moves(_Tables(rd.compiled_for_revision(device_revision))),
                       _Context(_Tables(rd.compiled_for_revision(fold_revision))),
                       _Features(_Tables(rd.compiled_for_revision(device_revision))))
    _ORIGINALS[catalog] = _snapshot(catalog)
    return catalog


class CompiledFormTests(unittest.TestCase):
    def test_generated_from_the_registry_field_by_field(self):
        for revision in rr.DESCRIBED_REVISIONS:
            rules = rr.described_rules(revision)
            value = rd.compiled(rules)
            self.assertIs(value, rd.compiled_for_revision(revision))
            self.assertIs(value.rules, rules)
            self.assertEqual(value.digest, rules.digest)
            for name in rr.FIELD_NAMES:
                self.assertIs(type(getattr(value, name)), str)
                self.assertEqual(getattr(value, name), getattr(rules, name))

    def test_static_pytree_node_with_no_leaves(self):
        value = rd.compiled_for_revision(CHAMPION)
        leaves, treedef = jax.tree_util.tree_flatten(value)
        self.assertEqual(leaves, [])
        self.assertIs(jax.tree_util.tree_unflatten(treedef, []), value)
        self.assertIs(jax.tree.map(lambda x: x, {'r': value})['r'], value)
        self.assertNotEqual(treedef, jax.tree_util.tree_structure(rd.compiled_for_revision(SUCCESSOR)))

    def test_interned_immutable_and_unforgeable(self):
        value = rd.compiled_for_revision(SUCCESSOR)
        self.assertIs(copy.deepcopy(value), value)
        self.assertIs(pickle.loads(pickle.dumps(value)), value)
        with self.assertRaises(TypeError):
            value.extra = 1
        with self.assertRaises(TypeError):
            rd.CompiledRules()
        with self.assertRaises(TypeError):
            class Sub(rd.CompiledRules):
                pass
        forged = object.__new__(rd.CompiledRules)
        with self.assertRaises(ReplayRuleError):
            rd.require_compiled(forged)
        object.__setattr__(forged, '_rules', rr.described_rules(SUCCESSOR))
        with self.assertRaises(ReplayRuleError):
            rd.require_compiled(forged)
        with self.assertRaises(ReplayRuleError):
            hash(forged)
        for bad in (rr.described_rules(CHAMPION), CHAMPION, (CHAMPION,), None):
            with self.assertRaises(ReplayRuleError):
                rd.require_compiled(bad)

    def test_rule_identity_specialises_and_the_cache_is_reused_per_revision(self):
        traces = []

        def body(x, rules):
            traces.append(rules.revision)
            return x + (1 if rules.pressure_extra_pp == 'charged_to_pp_bearing_caller' else 0)

        fn = jax.jit(body)
        a, s = rd.compiled_for_revision(CHAMPION), rd.compiled_for_revision(SUCCESSOR)
        x = jnp.zeros((), jnp.int32)
        self.assertEqual(int(fn(x, a)), 0)
        self.assertEqual(int(fn(x, s)), 1)
        self.assertEqual(int(fn(x, a)), 0)
        self.assertEqual(traces, [CHAMPION, SUCCESSOR])     # the second champion call reused its trace

    def test_persistent_cache_never_serves_another_revisions_executable(self):
        from jax._src import compilation_cache as cc
        keys = []
        original = cc.get_cache_key

        def recording(*args, **kwargs):
            key = original(*args, **kwargs)
            if key.startswith(('jit_reads', 'jit_ignores')):
                keys.append(key)
            return key

        def reads(x, rules):
            return x + (1 if rules.truant_state == 'clock_and_volatile' else 2)

        def ignores(x, rules):
            return x + 3

        with tempfile.TemporaryDirectory() as cache:
            saved = {name: getattr(jax.config, name) for name in (
                'jax_compilation_cache_dir', 'jax_persistent_cache_min_compile_time_secs',
                'jax_persistent_cache_min_entry_size_bytes')}
            jax.config.update('jax_compilation_cache_dir', cache)
            jax.config.update('jax_persistent_cache_min_compile_time_secs', 0)
            jax.config.update('jax_persistent_cache_min_entry_size_bytes', 0)
            cc.reset_cache()
            cc.get_cache_key = recording
            try:
                x = jnp.zeros((), jnp.int32)
                a, s = rd.compiled_for_revision(CHAMPION), rd.compiled_for_revision(SUCCESSOR)
                results = []
                for rules in (a, s, a):
                    jax.clear_caches()
                    results.append(int(jax.jit(reads)(x, rules)))
                self.assertEqual(results, [2, 1, 2])
                self.assertEqual(len(keys), 3)
                self.assertNotEqual(keys[0], keys[1])     # rule-dependent lowering: distinct executables
                self.assertEqual(keys[0], keys[2])        # warm reuse for the same revision
                del keys[:]
                for rules in (a, s):
                    jax.clear_caches()
                    jax.jit(ignores)(x, rules)
                self.assertEqual(keys[0], keys[1])        # identical lowering may share one executable
            finally:
                cc.get_cache_key = original
                for name, value in saved.items():
                    jax.config.update(name, value)
                cc.reset_cache()


class AdmissionTests(unittest.TestCase):
    def test_engine_admission_binds_the_engine_revision(self):
        catalog = _compile(rr.ENGINE_REVISION)
        token = rd.admit_engine(catalog)
        self.assertIs(rd.check(token, catalog), rd.compiled(rr.engine_rules()))
        self.assertEqual(rd.identity(token, catalog), dict(
            binding='engine', revision=rr.ENGINE_REVISION, replay_rules_sha256=rr.engine_rules().digest))
        with self.assertRaises(TypeError):
            rd.admit_engine(catalog, CHAMPION)

    def test_wrong_engine_catalog_is_refused(self):
        other = next(r for r in rr.DESCRIBED_REVISIONS if r != rr.ENGINE_REVISION)
        with self.assertRaises(ReplayRuleError):
            rd.admit_engine(_compile(other))

    def test_world_admission_reads_the_contract(self):
        contract = ActorContract.champion()
        catalog = _compile(contract.showdown_revision)
        token = rd.admit_world(catalog, contract)
        self.assertIs(rd.check(token, catalog), rd.compiled(rr.world_rules(contract)))
        self.assertEqual(rd.binding(token), 'world')
        with self.assertRaises(ReplayRuleError):
            rd.admit_world(_compile(SUCCESSOR), contract)
        with self.assertRaises(ReplayRuleError):
            rd.admit_world(catalog, contract.showdown_revision)

    def test_mixed_catalogs_are_refused_in_both_directions(self):
        contract = ActorContract.champion()
        for device, fold in ((CHAMPION, SUCCESSOR), (SUCCESSOR, CHAMPION)):
            catalog = _mixed(device, fold)
            with self.assertRaises(ReplayRuleError):
                rd.admit_world(catalog, contract)
            with self.assertRaises(ReplayRuleError):
                rd.admit_engine(catalog)

    def test_mutation_after_admission_is_refused_at_the_next_dispatch(self):
        engine, other = rr.ENGINE_REVISION, next(r for r in rr.DESCRIBED_REVISIONS if r != rr.ENGINE_REVISION)
        catalog = _compile(engine)
        token = rd.admit_engine(catalog)
        object.__setattr__(catalog.context, 'moves', _Tables(rd.compiled_for_revision(other)))
        with self.assertRaises(ValueError):
            rd.check(token, catalog)
        catalog = _compile(engine)
        token = rd.admit_engine(catalog)
        object.__setattr__(catalog.context.moves, 'rules', rd.compiled_for_revision(other))
        with self.assertRaises(ReplayRuleError):
            rd.check(token, catalog)

    def test_tokens_cannot_be_forged_copied_or_moved(self):
        catalog, other = _compile(rr.ENGINE_REVISION), _compile(rr.ENGINE_REVISION)
        token = rd.admit_engine(catalog)
        with self.assertRaises(TypeError):
            rd.Admitted()
        with self.assertRaises(ReplayRuleError):
            rd.check(object.__new__(rd.Admitted), catalog)
        with self.assertRaises(ReplayRuleError):
            rd.check(token, other)
        with self.assertRaises(ReplayRuleError):
            pickle.dumps(token)
        self.assertIs(copy.deepcopy(token), token)
        with self.assertRaises(TypeError):
            token.catalog = other
        with self.assertRaises(ReplayRuleError):
            rd.check((catalog,), catalog)

    def test_unregistered_catalog_types_are_not_admitted(self):
        tables = _Tables(rd.compiled_for_revision(CHAMPION))

        @dataclass(frozen=True, eq=False)
        class Lookalike:
            moves: _Moves
            context: _Context
            features: _Features
        with self.assertRaises(ReplayRuleError):
            rd.admit_engine(Lookalike(_Moves(tables), _Context(tables), _Features(tables)))
        from gpu_engine import v4_encoder
        self.assertEqual(rd.rule_paths(v4_encoder.Catalog), (('moves', 'device', 'rules'),
                                                            ('tendency', 'moves', 'device', 'rules'),
                                                            ('context', 'moves', 'rules'),
                                                            ('features', 'move_tables', 'rules'),
                                                            ('sleep', 'rules'),
                                                            ('context', 'sleep', 'rules')))
        with self.assertRaises(ReplayRuleError):
            rd._register_catalog_type(_Catalog, _check, (('moves',),))

    def test_check_runs_outside_traces_on_every_dispatch_including_cache_hits(self):
        catalog = _compile(rr.ENGINE_REVISION)
        other = next(r for r in rr.DESCRIBED_REVISIONS if r != rr.ENGINE_REVISION)
        expected = int(rr.engine_rules().truant_state == 'clock_only')
        token = rd.admit_engine(catalog)
        fn = jax.jit(lambda x, rules: x + (rules.truant_state == 'clock_only'))

        def dispatch(x):
            return fn(x, rd.check(token, catalog))
        x = jnp.zeros((), jnp.int32)
        self.assertEqual(int(dispatch(x)), expected)
        self.assertEqual(int(dispatch(x)), expected)   # a cache hit, still checked
        object.__setattr__(catalog.features.move_tables, 'rules', rd.compiled_for_revision(other))
        with self.assertRaises(ReplayRuleError):
            dispatch(x)                                # the warm executable is not admission
        with self.assertRaises(ReplayRuleError):
            jax.jit(lambda x: (rd.check(token, catalog), x)[1])(x)


if __name__ == '__main__':
    unittest.main()
