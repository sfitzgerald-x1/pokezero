"""Catalog replay-rule admission across live actor, recorded adapter, and device belief boundaries.

A compiled v4_encoder.Catalog aliases its CompiledRules record in multiple subtables
(moves.device.rules, tendency.moves.device.rules, context.moves.rules, features.move_tables.rules,
and self_moves.moves.device.rules when self_moves is enabled). Every entry point authenticates
the compiled catalog, requires all consumed rule aliases to hold one interned CompiledRules record,
and rechecks retained admissions on every dispatch.
"""
from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
import importlib.util
import json
import os
from pathlib import Path
import random
import unittest

from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from pokezero.live_protocol_actor import CHAMPION_SHOWDOWN_REVISION

APRIL, DECEMBER = CHAMPION_SHOWDOWN_REVISION, ENGINE_MECHANICS_REVISION


def _walk_rule_paths(root):
    """Return every attribute/container path in root reaching a CompiledRules or ReplayRules object.

    Tracks only current DFS ancestors (not a global visited set) so shared subtable aliases are all
    discovered.
    """
    import jax
    from gpu_engine import replay_rules_device
    from pokezero import replay_rules

    found = []

    def visit(obj, path, ancestors):
        if type(obj) is replay_rules_device.CompiledRules or type(obj) is replay_rules.ReplayRules:
            found.append((path, obj))
            return
        oid = id(obj)
        if oid in ancestors or isinstance(obj, (str, bytes, int, float, bool, type(None), jax.Array)):
            return
        next_anc = ancestors | {oid}
        if is_dataclass(obj) and not isinstance(obj, type):
            fnames = set()
            for field in fields(obj):
                fnames.add(field.name)
                visit(getattr(obj, field.name), path + (field.name,), next_anc)
            if hasattr(obj, '__dict__'):
                for key, value in obj.__dict__.items():
                    if key not in fnames:
                        visit(value, path + (key,), next_anc)
        elif isinstance(obj, tuple) and hasattr(obj, '_fields'):
            for name in obj._fields:
                visit(getattr(obj, name), path + (name,), next_anc)
        elif isinstance(obj, Mapping):
            for key, value in obj.items():
                visit(value, path + (f'[{key!r}]',), next_anc)
        elif isinstance(obj, (tuple, list)):
            for index, value in enumerate(obj):
                visit(value, path + (f'[{index}]',), next_anc)
        elif hasattr(obj, '__dict__'):
            for key, value in obj.__dict__.items():
                visit(value, path + (key,), next_anc)

    visit(root, (), frozenset())
    return found


@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires isolated JAX')
class MixedCatalogAdmissionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax
        import test_gpu_engine_device_observation as observation
        import test_gpu_engine_v4_encoder as fixture
        from gpu_engine import engine_device_belief, replay_rules_device, v4_encoder
        from pokezero.live_protocol_actor import ActorContract, JaxBackend, LiveProtocolActor, MASK_NAMES, RawPolicy, _vocab_sha
        from pokezero.live_protocol_runtime import CompiledEncoderFunctions
        from pokezero.policy import PolicyDecision
        from pokezero.recorded_encoder_runner import JaxRecordedAdapter

        fixture.V4EncoderTests.setUpClass()
        observation.DeviceObservationTests.setUpClass()
        cls.jax = jax
        cls.f = fixture.V4EncoderTests()
        cls.metadata = observation.DeviceObservationTests.metadata
        cls.v4_encoder = v4_encoder
        cls.rd = replay_rules_device
        cls.belief = engine_device_belief
        cls.ActorContract = ActorContract
        cls.JaxBackend = JaxBackend
        cls.LiveProtocolActor = LiveProtocolActor
        cls.MASK_NAMES = MASK_NAMES
        cls.RawPolicy = RawPolicy
        cls.PolicyDecision = PolicyDecision
        cls.CompiledEncoderFunctions = CompiledEncoderFunctions
        cls.JaxRecordedAdapter = JaxRecordedAdapter
        cls._vocab_sha = staticmethod(_vocab_sha)

    def _compile(self, revision, *, self_moves=False, extra_masks=None):
        masks = dict(self.f.masks, self_moves=self_moves)
        if extra_masks:
            masks.update(extra_masks)
        return self.v4_encoder.compile_encoder(
            self.f.source,
            self.f.inputdex,
            self.f.vocab,
            checkpoint_sha256='a' * 64,
            feature_masks=masks,
            simulator_revision=revision,
        )

    def _contract_for(self, catalog, revision):
        return self.ActorContract(
            catalog.checkpoint_sha256,
            self._vocab_sha(catalog.vocabulary),
            catalog.source.source_hash,
            'd' * 64,
            tuple((k, getattr(catalog.masks, k)) for k in self.MASK_NAMES),
            revision,
            categorical_vocab_size=catalog.vocabulary.size,
            self_moves=bool(catalog.masks.self_moves),
        )

    def _mixed_variants(self, base_revision, donor_revision, attr, *, self_moves=False):
        """Build a mixed catalog both by in-place mutation of a genuine catalog and by dataclasses.replace."""
        donor = self._compile(donor_revision, self_moves=self_moves)
        mutated = self._compile(base_revision, self_moves=self_moves)
        object.__setattr__(mutated, attr, getattr(donor, attr))
        copied = replace(self._compile(base_revision, self_moves=self_moves), **{attr: getattr(donor, attr)})
        return (('object.__setattr__', mutated), ('dataclasses.replace', copied))

    def _assert_refused_everywhere(self, catalog, *, contract_revisions):
        with self.assertRaises(ValueError):
            self.v4_encoder.catalog_rules(catalog)
        with self.assertRaises(ValueError):
            self.rd.admit_engine(catalog)
        with self.assertRaises(ValueError):
            self.belief.compile_tables(self.metadata, catalog)
        with self.assertRaises(ValueError):
            self.JaxRecordedAdapter(catalog, owner_side=0)
        with self.jax.default_matmul_precision('highest'), self.jax.enable_x64(False):
            # The compiled-function seam admits its catalog through the same whole-catalog accessor (its identity reads
            # the one admitted rules record), so a mixed catalog is refused before any adapter can be built on it.
            with self.assertRaises(ValueError):
                self.CompiledEncoderFunctions(catalog)
            for revision in contract_revisions:
                contract = self._contract_for(catalog, revision)
                with self.assertRaises(ValueError):
                    self.rd.admit_world(catalog, contract)
                with self.assertRaises(ValueError):
                    self.JaxBackend(contract, catalog=catalog, battle_id=f'mixed-{revision[:8]}', owner='p1', stream_id=1)
                # precompiled functions of the genuine catalog at that revision do not admit the mixed catalog either
                functions = self.CompiledEncoderFunctions(self._compile(revision, self_moves=bool(catalog.masks.self_moves)))
                with self.assertRaises(ValueError):
                    self.JaxBackend(contract, catalog=catalog, battle_id=f'mixed-fn-{revision[:8]}',
                                    owner='p1', stream_id=2, compiled_functions=functions)

    def test_compiled_catalog_rule_paths_equal_registered_paths(self):
        registered = self.rd.rule_paths(self.v4_encoder.Catalog)
        self.assertTrue(registered)
        for revision in (APRIL, DECEMBER):
            expected_rules = self.rd.compiled_for_revision(revision)
            for self_moves in (False, True):
                for extra in ({}, {'set_posterior_law': 3}):
                    with self.subTest(revision=revision[:8], self_moves=self_moves, extra=extra):
                        catalog = self._compile(revision, self_moves=self_moves, extra_masks=extra)
                        found = _walk_rule_paths(catalog)
                        paths = {path for path, _ in found}
                        expected = set(registered) | ({('self_moves', 'moves', 'device', 'rules')} if self_moves else set())
                        self.assertEqual(paths, expected)
                        for path, record in found:
                            self.assertIs(record, expected_rules, path)

    def test_catalog_rules_admits_genuine_catalogs_and_refuses_traced_or_lookalike(self):
        from pokezero.replay_rules import ReplayRuleError

        for revision in (APRIL, DECEMBER):
            expected = self.rd.compiled_for_revision(revision)
            for self_moves in (False, True):
                with self.subTest(revision=revision[:8], self_moves=self_moves):
                    catalog = self._compile(revision, self_moves=self_moves)
                    rules = self.v4_encoder.catalog_rules(catalog)
                    self.assertIs(rules, expected)
                    self.assertEqual(rules.revision, revision)
        april = self._compile(APRIL)
        with self.assertRaises(ReplayRuleError):
            self.jax.jit(lambda x: (self.v4_encoder.catalog_rules(april), x)[1])(self.jax.numpy.zeros((), self.jax.numpy.int32))
        with self.assertRaises(ValueError):
            self.v4_encoder.catalog_rules(object())

    def test_april_catalog_with_december_context_refused_at_actor_adapter_and_compile_tables(self):
        for kind, catalog in self._mixed_variants(APRIL, DECEMBER, 'context'):
            with self.subTest(kind=kind):
                self.assertEqual(catalog.moves.device.rules.revision, APRIL)
                self.assertEqual(catalog.context.moves.rules.revision, DECEMBER)
                self._assert_refused_everywhere(catalog, contract_revisions=(APRIL,))

    def test_december_catalog_with_april_context_refused_at_actor_adapter_and_compile_tables(self):
        for kind, catalog in self._mixed_variants(DECEMBER, APRIL, 'context'):
            with self.subTest(kind=kind):
                self.assertEqual(catalog.moves.device.rules.revision, DECEMBER)
                self.assertEqual(catalog.context.moves.rules.revision, APRIL)
                self._assert_refused_everywhere(catalog, contract_revisions=(APRIL,))

    def test_mixed_features_tendency_and_self_moves_aliases_refused(self):
        for base, donor, attr, self_moves in (
            (DECEMBER, APRIL, 'features', False),
            (APRIL, DECEMBER, 'features', False),
            (DECEMBER, APRIL, 'tendency', False),
            (APRIL, DECEMBER, 'tendency', False),
            (DECEMBER, APRIL, 'sleep', False),
            (APRIL, DECEMBER, 'sleep', False),
            (DECEMBER, APRIL, 'self_moves', True),
            (APRIL, DECEMBER, 'self_moves', True),
        ):
            for kind, catalog in self._mixed_variants(base, donor, attr, self_moves=self_moves):
                with self.subTest(base=base[:8], donor=donor[:8], attr=attr, kind=kind):
                    self._assert_refused_everywhere(catalog, contract_revisions=(APRIL,))

        # Nested frozen-dataclass mutations (swapping moves/device on an inner catalog holder) are also refused.
        for base, donor in ((APRIL, DECEMBER), (DECEMBER, APRIL)):
            donor_cat = self._compile(donor, self_moves=True)
            for label, mutate in (
                ('moves.device', lambda c, d: object.__setattr__(c.moves, 'device', d.moves.device)),
                ('tendency.moves', lambda c, d: object.__setattr__(c.tendency, 'moves', d.moves)),
                ('self_moves.moves', lambda c, d: object.__setattr__(c.self_moves, 'moves', d.moves)),
            ):
                with self.subTest(nested=label, base=base[:8], donor=donor[:8]):
                    cat = self._compile(base, self_moves=True)
                    mutate(cat, donor_cat)
                    self._assert_refused_everywhere(cat, contract_revisions=(APRIL,))

    def test_genuine_april_and_december_catalogs_admitted_at_all_boundaries(self):
        prefix = tuple(self.f.public.prefix) + ('|turn|1',)
        request = self.f.request(0)
        request_line = '|request|' + json.dumps(request)

        with self.jax.default_matmul_precision('highest'), self.jax.enable_x64(False):
            for revision in (APRIL, DECEMBER):
                with self.subTest(revision=revision[:8]):
                    catalog = self._compile(revision)

                    # Direct recorded adapter accepts both revisions and derives its revision from the catalog.
                    adapter = self.JaxRecordedAdapter(catalog, owner_side=0)
                    self.assertEqual(adapter.simulator_revision, revision)
                    adapter.reset(stream_id=1, battle_id=f'recorded-{revision[:8]}')
                    adapter.feed(prefix)
                    encoded = adapter.encode(request, owner_side=0)
                    self.assertEqual(encoded['legal_action_mask'].shape, (9,))

            # Live actor JAX backend admits a genuine April catalog matching its April contract and refuses December.
            april_catalog = self._compile(APRIL)
            april_contract = self._contract_for(april_catalog, APRIL)
            backend = self.JaxBackend(april_contract, catalog=april_catalog, battle_id='actor-april', owner='p1', stream_id=1)
            backend.ingest(prefix + (request_line,))
            self.assertEqual(backend.adapter.simulator_revision, APRIL)
            with self.assertRaises(ValueError) as caught:
                self.JaxBackend(april_contract, catalog=self._compile(DECEMBER), battle_id='actor-mismatch', owner='p1', stream_id=2)
            self.assertEqual(type(caught.exception).__name__, 'SimulatorRevisionMismatch')
            self.assertIn(repr(DECEMBER), str(caught.exception))

            # Device belief tables admit December (with self_moves off and on) and refuse genuine April by name.
            for self_moves in (False, True):
                tables = self.belief.compile_tables(self.metadata, self._compile(DECEMBER, self_moves=self_moves))
                self.assertEqual(tables.public_move.ndim, 1)
                self.assertEqual(tables.self_moves is not None, self_moves)
            with self.assertRaises(ValueError) as caught:
                self.belief.compile_tables(self.metadata, self._compile(APRIL))
            self.assertEqual(type(caught.exception).__name__, 'SimulatorRevisionMismatch')
            self.assertIn(repr(APRIL), str(caught.exception))

    def test_retained_admission_refuses_mutation_after_admission_on_next_dispatch(self):
        prefix = tuple(self.f.public.prefix)
        turn = ('|turn|1',)
        request = self.f.request(0)
        request_line = '|request|' + json.dumps(request)

        with self.jax.default_matmul_precision('highest'), self.jax.enable_x64(False):
            # 1. Recorded adapter: admit genuine April catalog, feed + encode once, mutate alias, next dispatch refuses.
            for attr, self_moves in (('context', False), ('features', False), ('tendency', False), ('self_moves', True)):
                with self.subTest(boundary='recorded_adapter', attr=attr):
                    catalog = self._compile(APRIL, self_moves=self_moves)
                    donor = self._compile(DECEMBER, self_moves=self_moves)
                    adapter = self.JaxRecordedAdapter(catalog, owner_side=0)
                    adapter.reset(stream_id=1, battle_id=f'retain-rec-{attr}')
                    adapter.feed(prefix)
                    if not self_moves:
                        adapter.encode(request, owner_side=0)
                    object.__setattr__(catalog, attr, getattr(donor, attr))
                    with self.assertRaises(ValueError):
                        adapter.feed(turn)
                    with self.assertRaises(ValueError):
                        adapter.encode(request, owner_side=0)
                    with self.assertRaises(ValueError):
                        adapter.reset(stream_id=2, battle_id=f'retain-rec-reset-{attr}')

            # Recorded adapter: swapping catalog or simulator_revision after admission also refuses.
            catalog = self._compile(APRIL)
            december = self._compile(DECEMBER)
            adapter = self.JaxRecordedAdapter(catalog, owner_side=0)
            adapter.reset(stream_id=1, battle_id='retain-rec-swap')
            adapter.feed(prefix)
            adapter.catalog = december
            with self.assertRaises(ValueError):
                adapter.feed(turn)
            adapter.catalog = catalog
            adapter.simulator_revision = DECEMBER
            with self.assertRaises(ValueError):
                adapter.encode(request, owner_side=0)

            # 2. Live protocol actor (JaxBackend inside LiveProtocolActor): admit, ingest/decide, mutate, next dispatch refuses.
            for attr, self_moves in (('context', False), ('features', False), ('tendency', False), ('self_moves', True)):
                with self.subTest(boundary='live_actor', attr=attr):
                    catalog = self._compile(APRIL, self_moves=self_moves)
                    donor = self._compile(DECEMBER, self_moves=self_moves)
                    contract = self._contract_for(catalog, APRIL)
                    actor = self.LiveProtocolActor(
                        contract,
                        backend_factory=lambda c, **kw: self.JaxBackend(c, catalog=catalog, **kw),
                        policy_factory=lambda c: self.RawPolicy(
                            c, lambda o, **kw: self.PolicyDecision(4, 'test-switch'), lambda: None),
                    )
                    actor.begin_game(battle_id=f'retain-actor-{attr}', owner='p1', seed=3, stream_id=1)
                    actor.accept_owner_stream(
                        battle_id=actor.battle_id, owner='p1', generation=actor.generation,
                        prefix_sha256=actor.prefix_sha256, lines=prefix + turn + (request_line,),
                    )
                    snap = actor.snapshot_boundary()
                    if not self_moves:
                        actor.decide(snap, rng=random.Random(3))
                    object.__setattr__(catalog, attr, getattr(donor, attr))
                    with self.assertRaises(ValueError):
                        actor.accept_owner_stream(
                            battle_id=actor.battle_id, owner='p1', generation=actor.generation,
                            prefix_sha256=actor.prefix_sha256, lines=('|turn|2',),
                        )
                    self.assertEqual(actor.status, 'POISONED')

            # Live actor: mutate between ingest and encode -> encode refuses and poisons the actor.
            catalog = self._compile(APRIL)
            donor = self._compile(DECEMBER)
            contract = self._contract_for(catalog, APRIL)
            actor = self.LiveProtocolActor(
                contract,
                backend_factory=lambda c, **kw: self.JaxBackend(c, catalog=catalog, **kw),
                policy_factory=lambda c: self.RawPolicy(
                    c, lambda o, **kw: self.PolicyDecision(4, 'test-switch'), lambda: None),
            )
            actor.begin_game(battle_id='retain-actor-encode', owner='p1', seed=3, stream_id=1)
            actor.accept_owner_stream(
                battle_id=actor.battle_id, owner='p1', generation=actor.generation,
                prefix_sha256=actor.prefix_sha256, lines=prefix + turn + (request_line,),
            )
            snap = actor.snapshot_boundary()
            object.__setattr__(catalog, 'context', donor.context)
            with self.assertRaises(ValueError):
                actor.decide(snap, rng=random.Random(3))
            self.assertEqual(actor.status, 'POISONED')


@unittest.skipUnless(
    importlib.util.find_spec('jax') and os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT'),
    'requires isolated JAX and verified December Showdown root',
)
class DeclaredDecemberActorAdmissionTests(unittest.TestCase):
    """Genuine declared December ActorContract (sets-24c80eef + 24c80eef) at JaxBackend."""

    @classmethod
    def setUpClass(cls):
        import jax
        from gpu_engine import public_belief, replay_rules_device, v4_encoder
        from pokezero import dex as dex_mod, set_source
        from pokezero.live_protocol_actor import ActorContract, JaxBackend

        root = Path(os.environ['POKEZERO_ENGINE_SHOWDOWN_ROOT']).resolve(strict=True)
        cls.jax = jax
        cls.v4_encoder = v4_encoder
        cls.rd = replay_rules_device
        cls.JaxBackend = JaxBackend
        cls.contract = ActorContract.for_set_source('sets-24c80eef', DECEMBER)
        tables = set_source.load('sets-24c80eef', set_source_root=root, mechanics_root=root)
        cls.source = public_belief.compile_source(tables.world.source)
        cls.dex = dex_mod.load_showdown_dex(root)
        cls.vocab = tables.category_vocabulary

    def _compile(self, revision):
        return self.v4_encoder.compile_encoder(
            self.source,
            self.dex,
            self.vocab,
            checkpoint_sha256=self.contract.checkpoint_sha256,
            feature_masks=self.contract.encoder_masks(),
            simulator_revision=revision,
        )

    def test_declared_december_actor_admits_genuine_december_and_refuses_mixed_or_mutated(self):
        december = self._compile(DECEMBER)
        april = self._compile(APRIL)
        with self.jax.default_matmul_precision('highest'), self.jax.enable_x64(False):
            # Genuine December catalog admitted against declared December contract.
            backend = self.JaxBackend(self.contract, catalog=december, battle_id='dec-ok', owner='p1', stream_id=1)
            self.assertEqual(backend.adapter.simulator_revision, DECEMBER)

            # Genuine April catalog refused by name against declared December contract.
            with self.assertRaises(ValueError) as caught:
                self.JaxBackend(self.contract, catalog=april, battle_id='dec-wrong', owner='p1', stream_id=2)
            self.assertEqual(type(caught.exception).__name__, 'SimulatorRevisionMismatch')
            self.assertIn(repr(APRIL), str(caught.exception))

            # Mixed December+April-context and April+December-context (both swap mechanisms) refused.
            for base, donor in ((DECEMBER, APRIL), (APRIL, DECEMBER)):
                donor_cat = self._compile(donor)
                mutated = self._compile(base)
                object.__setattr__(mutated, 'context', donor_cat.context)
                copied = replace(self._compile(base), context=donor_cat.context)
                for kind, cat in (('object.__setattr__', mutated), ('dataclasses.replace', copied)):
                    with self.subTest(base=base[:8], donor=donor[:8], kind=kind):
                        with self.assertRaises(ValueError):
                            self.JaxBackend(self.contract, catalog=cat, battle_id=f'dec-mix-{base[:4]}-{kind}',
                                            owner='p1', stream_id=3)

            # Post-admission mutation of a genuine December catalog refuses on the next dispatch.
            object.__setattr__(december, 'context', april.context)
            with self.assertRaises(ValueError):
                backend.ingest(('|turn|1',))


if __name__ == '__main__':
    unittest.main()
