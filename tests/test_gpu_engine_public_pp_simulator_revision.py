"""The public PP ledger is bound to the simulator revision of the world it replays.

Gen 3 Pressure + Sleep Talk differs between the two registered revisions: at f76228a1 (the champion's
simulator) a foe-targeted move called by Sleep Talk against Pressure charges Sleep Talk nothing extra; from
24c80eef (the engine's mechanics) it charges Sleep Talk +1 PP. The same wire events must give each world its
own count, a missing or unknown revision must refuse, and the engine-world device tables must refuse a
catalog bound to another revision.
"""
import importlib.util
import inspect
import unittest

from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from pokezero.live_protocol_actor import CHAMPION_SHOWDOWN_REVISION

APRIL, DECEMBER = CHAMPION_SHOWDOWN_REVISION, ENGINE_MECHANICS_REVISION
# (line, opposing Pressure, wire target side, April charge, December charge, December doubled-despite-wire)
SEQUENCE = (
    ("|move|p1a: Snorlax|Sleep Talk|p1a: Snorlax", True, 0, 1, 1, False),
    ("|move|p1a: Snorlax|Body Slam|p2a: Absol|[from] move: Sleep Talk", True, 1, 0, 1, False),
    ("|move|p1a: Snorlax|Sleep Talk|p1a: Snorlax", True, 0, 1, 1, False),
    ("|move|p1a: Snorlax|Body Slam||[from] move: Sleep Talk|[still]", True, -1, 0, 1, True),
    ("|move|p1a: Snorlax|Sleep Talk|p1a: Snorlax", True, 0, 1, 1, False),
    ("|move|p1a: Snorlax|Rest|p1a: Snorlax|[from] move: Sleep Talk", True, 0, 0, 0, False),
)
EXPECTED_SLEEP_TALK_USES = {APRIL: 3, DECEMBER: 5}


def _accepts_revision(function):
    return 'simulator_revision' in inspect.signature(function).parameters


@unittest.skipUnless(importlib.util.find_spec("jax"), "requires isolated JAX")
class PublicPpSimulatorRevisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        import test_gpu_engine_public_moves as fixture
        from gpu_engine import public_moves as p, public_belief as b, public_mon_state as m
        cls.j, cls.p, cls.b, cls.m = j, p, b, m
        fixture.PublicMovesTests.setUpClass()
        f = fixture.PublicMovesTests
        cls.host, cls.dex, cls.vocab = f.host, f.dex, f.vocab
        cls.catalogs = {revision: cls.compile(revision) for revision in (APRIL, DECEMBER)}

    @classmethod
    def compile(cls, revision):
        # A tree without the revision parameter compiles its one unconditional rule (the behaviour under test).
        if _accepts_revision(cls.p.compile_moves):
            return cls.p.compile_moves(cls.host, cls.dex, cls.vocab, simulator_revision=revision)
        return cls.p.compile_moves(cls.host, cls.dex, cls.vocab)

    def initial(self, tables):
        j, p, b, m = self.j, self.p, self.b, self.m
        mons = m.initialize(1)
        for side, species in [(0, "Snorlax"), (1, "Absol")]:
            mons, admitted = m.arrive(mons, side=side, slot=0, encounter=1, species=10 + side,
                source_species=self.host.species_id(species), level=80, gender=0,
                hp_numerator=100, hp_denominator=100, status=m.NONE)
            self.assertTrue(bool(admitted.all()))
        species = j.zeros((1, 2, 6), j.int32).at[:, 0, 0].set(self.host.species_id("Absol")).at[:, 1, 0].set(
            self.host.species_id("Snorlax"))
        beliefs, moves = b.initialize(species, self.host.device), p.initialize(1, tables)
        for side in [0, 1]:
            moves, _ = p.arrive(moves, tables, side=side)
        return moves, beliefs, mons

    def replay(self, revision):
        catalog = self.catalogs[revision]; tables = catalog.device
        state, beliefs, mons = self.initial(tables)
        charges, doubled = [], []
        for line, pressure, wire, *_ in SEQUENCE:
            caller, has_from = self.p.lexical_move_tags(line)
            result = self.p.record_move(state, beliefs, mons, tables, self.host.device, side=0, slot=0, encounter=1,
                move_id=catalog.move_id(line.split("|")[3]), caller=caller, has_from=has_from,
                opposing_pressure=pressure, wire_target_side=wire)
            self.assertTrue(bool(result.admitted[0]), line)
            charges.append(int(result.charge[0])); doubled.append(bool(result.doubled_despite_wire[0]))
            state, beliefs = result.state, result.beliefs
        ids = state.move_ids[0, 0, 0].tolist(); uses = state.uses[0, 0, 0].tolist()
        return (charges, doubled, uses[ids.index(catalog.move_id("sleeptalk"))],
                uses[ids.index(catalog.move_id("bodyslam"))])

    def test_april_world_charges_sleep_talk_nothing_extra(self):
        charges, doubled, sleep_talk, body_slam = self.replay(APRIL)
        self.assertEqual(charges, [row[3] for row in SEQUENCE])
        self.assertEqual(doubled, [False] * len(SEQUENCE))
        self.assertEqual(sleep_talk, EXPECTED_SLEEP_TALK_USES[APRIL])
        self.assertEqual(body_slam, 0)

    def test_december_world_charges_sleep_talk_the_pressure_extra(self):
        charges, doubled, sleep_talk, body_slam = self.replay(DECEMBER)
        self.assertEqual(charges, [row[4] for row in SEQUENCE])
        self.assertEqual(doubled, [row[5] for row in SEQUENCE])
        self.assertEqual(sleep_talk, EXPECTED_SLEEP_TALK_USES[DECEMBER])
        self.assertEqual(body_slam, 0)

    def test_rule_is_bound_static_and_outside_the_leaves_and_binding(self):
        import jax
        april, december = (self.catalogs[r].device for r in (APRIL, DECEMBER))
        from gpu_engine import replay_rules_device
        from pokezero import replay_rules
        self.assertIs(type(april.rules), replay_rules_device.CompiledRules)
        self.assertIs(april.rules, replay_rules_device.compiled(replay_rules.described_rules(APRIL)))
        self.assertIs(december.rules, replay_rules_device.compiled(replay_rules.described_rules(DECEMBER)))
        self.assertEqual(len(jax.tree.leaves(april)), len(jax.tree.leaves(december)))
        self.assertEqual(self.j.asarray(april.binding).tolist(), self.j.asarray(december.binding).tolist())
        self.assertNotEqual(jax.tree.structure(april), jax.tree.structure(december))
        self.assertIs(jax.tree.map(lambda x: x, april).rules, april.rules)

    def assert_refused(self, revision):
        with self.assertRaises(ValueError) as caught:
            if _accepts_revision(self.p.compile_moves):
                self.p.compile_moves(self.host, self.dex, self.vocab, simulator_revision=revision)
            else:
                self.p.compile_moves(self.host, self.dex, self.vocab)
        self.assertEqual(type(caught.exception).__name__, 'UnregisteredSimulatorRevision')
        self.assertIn(repr(revision), str(caught.exception))

    def test_missing_and_unknown_revisions_refuse(self):
        class Lookalike(str):
            pass
        for revision in (None, '', 'f76228a1', APRIL.upper(), '0' * 40, Lookalike(APRIL), Lookalike(DECEMBER),
                         APRIL.encode(), (APRIL,)):
            with self.subTest(revision=revision):
                self.assert_refused(revision)

    def test_omitted_revision_is_not_defaulted(self):
        if not _accepts_revision(self.p.compile_moves):
            self.fail('compile_moves takes no simulator revision: its rule is a silent default')
        parameter = inspect.signature(self.p.compile_moves).parameters['simulator_revision']
        self.assertIs(parameter.default, inspect.Parameter.empty)
        self.assertIs(parameter.kind, inspect.Parameter.KEYWORD_ONLY)

    def test_record_move_rederives_and_refuses_a_forged_rule(self):
        tables = self.catalogs[APRIL].device
        state, beliefs, mons = self.initial(tables)
        forged_rules = _forged_rules()
        for index, rule in enumerate(forged_rules):
            with self.subTest(forged=index):
                with self.assertRaises(ValueError) as caught:
                    self.p.record_move(state, beliefs, mons, tables._replace(rules=rule), self.host.device,
                        side=0, slot=0, encounter=1, move_id=self.catalogs[APRIL].move_id("sleeptalk"))
                self.assertEqual(type(caught.exception).__name__, 'UnregisteredSimulatorRevision')

    def test_immutable_holder_checks_admit_only_an_exact_registered_rule(self):
        from gpu_engine import engine_lifecycle_event_device as lifecycle
        tables = self.catalogs[APRIL].device
        for revision in (APRIL, DECEMBER):
            with self.subTest(admitted=revision):
                self.assertIs(self.p.is_ledger_rules(self.catalogs[revision].device.rules), True)
                self.assertIs(lifecycle._immutable(self.catalogs[revision].device), True)
        for index, value in enumerate(_forged_rules()):
            if value is None:
                continue   # None is an ordinary immutable leaf for the holder check; record_move refuses it
            with self.subTest(forged=index):
                self.assertIs(self.p.is_ledger_rules(value), False)
                self.assertIs(lifecycle._immutable(tables._replace(rules=value)), False)

    def test_registered_revisions_are_the_registrys(self):
        from pokezero import replay_rules
        self.assertEqual(self.p.REGISTERED_SIMULATOR_REVISIONS, replay_rules.DESCRIBED_REVISIONS)
        self.assertEqual(self.p.REGISTERED_SIMULATOR_REVISIONS, (APRIL, DECEMBER))
        self.assertEqual(replay_rules.CHAMPION_REVISION, CHAMPION_SHOWDOWN_REVISION)
        self.assertFalse(hasattr(self.p, 'CHAMPION_SHOWDOWN_REVISION'))

    def test_rule_record_is_immutable(self):
        rules = self.catalogs[APRIL].device.rules
        with self.assertRaises(TypeError):
            rules.pressure_extra_pp = 'charged_to_pp_bearing_caller'
        with self.assertRaises(TypeError):
            rules._rules = None
        self.assertEqual(rules.revision, APRIL)


@unittest.skipUnless(importlib.util.find_spec("jax"), "requires isolated JAX")
class EncoderSimulatorRevisionTests(unittest.TestCase):
    """compile_encoder threads the revision to the ledger and refuses without one."""

    @classmethod
    def setUpClass(cls):
        import test_gpu_engine_v4_encoder as fixture
        fixture.V4EncoderTests.setUpClass()
        cls.f = fixture.V4EncoderTests
        from gpu_engine import v4_encoder
        cls.e = v4_encoder

    def compile(self, **revision):
        # A tree without the revision parameter compiles its one unconditional rule (the behaviour under test).
        f = self.f
        if not _accepts_revision(self.e.compile_encoder):
            revision = {}
        return self.e.compile_encoder(f.source, f.inputdex, f.vocab, checkpoint_sha256='a' * 64,
                                      feature_masks=f.masks, **revision)

    def test_each_registered_revision_reaches_the_move_ledger(self):
        for revision in (APRIL, DECEMBER):
            with self.subTest(revision=revision):
                catalog = self.compile(simulator_revision=revision)
                self.assertEqual(catalog.moves.device.rules.revision, revision)

    def test_missing_and_unknown_revisions_refuse(self):
        with self.assertRaises(TypeError):
            self.e.compile_encoder(self.f.source, self.f.inputdex, self.f.vocab, checkpoint_sha256='a' * 64,
                                   feature_masks=self.f.masks)
        for revision in (None, '0' * 40):
            with self.subTest(revision=revision):
                with self.assertRaises(ValueError) as caught:
                    self.compile(simulator_revision=revision)
                self.assertEqual(type(caught.exception).__name__, 'UnregisteredSimulatorRevision')

    def test_engine_world_device_tables_accept_only_the_engine_revision(self):
        import test_gpu_engine_device_observation as observation
        from gpu_engine import engine_device_belief
        observation.DeviceObservationTests.setUpClass()
        metadata = observation.DeviceObservationTests.metadata
        tables = engine_device_belief.compile_tables(metadata, self.compile(simulator_revision=DECEMBER))
        self.assertEqual(tables.public_move.ndim, 1)
        with self.assertRaises(ValueError) as caught:
            engine_device_belief.compile_tables(metadata, self.compile(simulator_revision=APRIL))
        self.assertEqual(type(caught.exception).__name__, 'SimulatorRevisionMismatch')
        self.assertIn(repr(APRIL), str(caught.exception))
        self.assertIn("device belief tables mirror the engine's December world", str(caught.exception))

    def test_recorded_adapter_derives_its_revision_from_the_catalog(self):
        from pokezero.recorded_encoder_runner import JaxRecordedAdapter
        for revision in (APRIL, DECEMBER):
            with self.subTest(revision=revision):
                adapter = JaxRecordedAdapter(self.compile(simulator_revision=revision), owner_side=0)
                self.assertIs(type(adapter.simulator_revision), str)
                self.assertEqual(adapter.simulator_revision, revision)
        with self.assertRaises(TypeError):
            JaxRecordedAdapter(self.compile(simulator_revision=APRIL), owner_side=0, simulator_revision=DECEMBER)

    def test_live_backend_refuses_a_catalog_bound_to_another_revision(self):
        import jax
        from dataclasses import replace
        from pokezero.live_protocol_actor import ActorContract, JaxBackend, _mask_values, _vocab_sha
        catalogs = {revision: self.compile(simulator_revision=revision) for revision in (APRIL, DECEMBER)}
        april = catalogs[APRIL]
        contract = replace(ActorContract.champion(), checkpoint_sha256=april.checkpoint_sha256,
                           belief_set_source_hash=april.source.source_hash,
                           category_vocab_sha256=_vocab_sha(april.vocabulary),
                           categorical_vocab_size=april.vocabulary.size, feature_masks=_mask_values(april.masks))
        self.assertEqual(contract.showdown_revision, APRIL)
        with jax.default_matmul_precision('highest'), jax.enable_x64(False):
            with self.assertRaises(ValueError) as caught:
                JaxBackend(contract, catalog=catalogs[DECEMBER], battle_id='revision-mismatch', owner='p1', stream_id=1)
            self.assertEqual(type(caught.exception).__name__, 'SimulatorRevisionMismatch')
            self.assertIn(repr(DECEMBER), str(caught.exception))
            backend = JaxBackend(contract, catalog=april, battle_id='revision-match', owner='p1', stream_id=1)
            self.assertEqual(backend.adapter.simulator_revision, APRIL)

    def test_device_and_python_ledgers_read_the_same_registry_record(self):
        from pokezero import belief, replay_rules
        from gpu_engine import public_moves, replay_rules_device
        self.assertEqual(public_moves.REGISTERED_SIMULATOR_REVISIONS, belief.REGISTERED_SIMULATOR_REVISIONS)
        self.assertEqual(public_moves.REGISTERED_SIMULATOR_REVISIONS, (APRIL, DECEMBER))
        for revision in replay_rules.DESCRIBED_REVISIONS:
            record = belief.replay_rules_of(revision, needed_for='t')
            self.assertIs(record, replay_rules.described_rules(revision))
            self.assertIs(public_moves.ledger_rules(revision), replay_rules_device.compiled(record))
        self.assertFalse(hasattr(belief, '_SIMULATOR_RULES'))
        self.assertFalse(hasattr(public_moves, 'sleep_talk_caller_extra'))
        self.assertTrue(issubclass(public_moves.UnregisteredSimulatorRevision, belief.SimulatorRevisionError))


def _forged_rules():
    """Values that are not exactly one of the registry's interned compiled records."""
    from gpu_engine import replay_rules_device
    from pokezero import replay_rules

    class Lookalike(str):
        pass
    forged = object.__new__(replay_rules_device.CompiledRules)   # no record inside
    return [None, (APRIL,), APRIL, Lookalike(APRIL), replay_rules.described_rules(APRIL), forged]


if __name__ == "__main__":
    unittest.main()
