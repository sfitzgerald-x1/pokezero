"""CPU integration of the real V2 owning factory with a synthetic policy head and transport."""
from contextlib import nullcontext
import json
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

from tests.test_depthn_fp_first_client import answer, make_client, packet, unpack
from pokezero import foulplay_oracle as oracle
from pokezero import v2_foulplay_arms as arms
from pokezero import v5_foulplay


class V5ClientTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from dataclasses import replace
        from types import MappingProxyType
        import jax
        from gpu_engine import public_belief, v4_encoder, v5_live_protocol as p
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero import mechanics_revision, set_source, v5_contract
        from test_gpu_engine_v5_live_protocol import V5LiveProtocolTests

        cls.jax = jax
        V5LiveProtocolTests.setUpClass()
        cls.addClassCleanup(V5LiveProtocolTests.doClassCleanups)
        cls.fixture = V5LiveProtocolTests()
        c = cls.fixture.contract
        base_lin = set_source.LINEAGES["sets-24c80eef"]
        raw_src = cls.fixture.f.fixture.public.source
        dec_raw_source = replace(raw_src, metadata=replace(raw_src.metadata, source_hash=base_lin.source_hash))
        dec_source = public_belief.compile_source(dec_raw_source)
        dec_rows_sha = v5_contract.source_variant_census(dec_raw_source)["source_rows_sha256"]
        dec_labels = replace(cls.fixture.config.label_vocabulary, source_binding_sha256=dec_rows_sha)
        dec_config = replace(cls.fixture.config, label_vocabulary=dec_labels)
        record_lin = base_lin._replace(
            source_rows_sha256=dec_rows_sha,
            category_vocabulary_sha256=c.category_vocab_sha256,
            category_vocab_size=c.categorical_vocab_size,
            label_vocabulary_sha256=dec_labels.sha256,
        )
        lin_patch = patch.object(set_source, "LINEAGES", MappingProxyType({"sets-24c80eef": record_lin}))
        lin_patch.start()
        cls.addClassCleanup(lin_patch.stop)
        dec_contract = replace(
            c, belief_set_source_hash=record_lin.source_hash,
            model_config_sha256=v5_contract._sha(dec_config.metadata()),
            set_source="sets-24c80eef", mechanics_revision=ENGINE_MECHANICS_REVISION,
            showdown_revision=ENGINE_MECHANICS_REVISION, switch_legality="request",
        )
        dec_catalog = v4_encoder.compile_encoder(
            dec_source, cls.fixture.catalog.dex, cls.fixture.catalog.vocabulary,
            checkpoint_sha256="a" * 64, feature_masks=dec_contract.encoder_masks(),
            simulator_revision=ENGINE_MECHANICS_REVISION,
        )
        meta = {"weights_archive_sha256": "b" * 64}
        set_source.write_declaration(meta, "sets-24c80eef")
        mechanics_revision.write_declaration(meta, ENGINE_MECHANICS_REVISION)
        with jax.default_matmul_precision("highest"):
            with patch.object(p.model, "load", return_value=({}, dec_config, meta)), \
                    patch.object(p, "_issued_catalog"):
                cls.raw = p.load_factory(
                    "/synthetic-only", catalog=dec_catalog, contract=dec_contract,
                    expected_archive_sha256="b" * 64, expected_checkpoint_sha256="a" * 64,
                    expected_category_vocabulary_sha256=dec_config.category_vocabulary_sha256,
                    expected_label_vocabulary_sha256=dec_labels.sha256,
                    expected_set_source="sets-24c80eef", expected_mechanics_revision=ENGINE_MECHANICS_REVISION,
                    expected_set_posterior_law=None, deterministic=True, enable_v5=True,
                )
        # Compile the owning ingest, encode and forward once outside the learner budget (as
        # v5_live_protocol.prime_evaluation does), so a cold CPU compile is not charged to the first timed decision.
        import math
        with jax.default_matmul_precision("highest"), jax.enable_x64(False):
            actor = cls.fixture.actor(factory=cls.raw)
            try:
                cls.fixture.feed(actor, request=cls.fixture.f.fixture.request(0))
                backend = actor._backend
                backend.deadline = math.inf
                backend.encode(actor.snapshot_boundary())
                jax.block_until_ready(cls.raw.forward(backend.pending[2]))
            finally:
                actor.close_game()

    def run_cell(self, directory, arm, *, forced=False, alter=None):
        from types import SimpleNamespace as NS

        client = None if arm == "R" else make_client(arm)
        mode = oracle.ARM_MODES[arm]
        factory = self.raw
        path = directory / (arm + ".jsonl")
        requests = []
        if client is not None:
            def exchange(blob, sent, timeout):
                req = unpack(blob)
                requests.append(req)
                response = answer(req)
                response["archive_sha256"] = "b" * 64
                return alter(response) if alter else response

            client._exchange = exchange
            factory = arms.search_factory(self.raw, client=client, telemetry_path=path, cell={"arm": arm})
        callback = client.oracle_scope if mode else None
        v5_foulplay.check_fp_first_transport(NS(fp_first_arm=arm), factory, callback)
        actor = self.fixture.actor(factory=factory)
        self.addCleanup(actor.close_game)
        owner_packet = self.fixture.f.fixture.request(0)
        if forced:
            active = owner_packet["active"][0]
            active["trapped"] = True
            for i, move in enumerate(active["moves"]):
                move["disabled"] = i != 0
        self.fixture.feed(actor, request=owner_packet)
        snapshot = actor.snapshot_boundary()
        # X's lambda; D with a captured distribution (the bridge builds none yet: capture refuses D; here the transport alone)
        options = dict(lam=.5) if mode == "X" else dict(distribution=[("move hiddenpowerice70", 1.)]) if mode in ("D", "P") else {}
        fields = {"oracle": oracle.payload(mode, packet("p2"), "move hiddenpowerice70", **options)} if mode and not forced else {}
        def project(**_):
            self.assertFalse(forced, "a forced decision projected an oracle")
            return fields["oracle"]
        # The synthetic socket is instantaneous. CPU compilation is outside this transport test.
        with patch("gpu_engine.v5_live_search.clock", return_value=10.), \
                patch("pokezero.depthn_live_actor.clock", return_value=10.), \
                (callback(snapshot, project) if mode else nullcontext()):
            decision = actor.decide(snapshot, rng=random.Random(7))
        if client is None:
            self.assertFalse(path.exists())
            return decision, None, requests
        rows = [json.loads(text) for text in path.read_text().splitlines()]
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row.get("oracle"), fields.get("oracle"))
        self.assertEqual("oracle" in row, bool(fields))
        self.assertEqual(row["played_action_index"], decision.action_index)
        self.assertEqual((row["search_depth"], row["reply_model"]), (2, "FP"))
        self.assertNotIn("oracle", decision.metadata)
        if requests:
            self.assertEqual(requests[0]["lines"], list(snapshot.lines))
            self.assertEqual(requests[0]["own_request_line"], snapshot.own_request_line)
            self.assertEqual("oracle" in requests[0], bool(mode))
            if mode:
                self.assertEqual(requests[0]["oracle"], fields["oracle"])
        return decision, row, requests

    def test_written_rows_match_exact_wire_and_raw_stays_local(self):
        with tempfile.TemporaryDirectory() as tmp, self.jax.default_matmul_precision("highest"):
            for arm, mode in oracle.ARM_MODES.items():
                with self.subTest(arm=arm):
                    _, row, requests = self.run_cell(Path(tmp), arm)
                    if arm == "R":
                        self.assertEqual((row, requests), (None, []))
                        continue
                    self.assertEqual(len(requests), 1)
                    self.assertFalse(row["search"]["client_refused"])
                    self.assertEqual(row["source"], "search")
                    self.assertEqual("oracle" in row["search"], bool(mode))
                    if mode:
                        self.assertEqual(row["oracle"], row["search"]["oracle"])

    def test_single_legal_and_untrusted_echo(self):
        with tempfile.TemporaryDirectory() as tmp, self.jax.default_matmul_precision("highest"):
            _, row, requests = self.run_cell(Path(tmp), "S+M+T", forced=True)
            self.assertEqual((row["source"], row["search"], requests), ("single_legal", None, []))
            _, row, _ = self.run_cell(Path(tmp), "S", alter=lambda r: dict(r, oracle={"mode": "M"}))
            self.assertEqual((row["source"], row["cause"]), ("greedy_fallback", "server_error"))
            self.assertEqual(row["played_action_index"], row["greedy"]["action_index"])
            self.assertTrue(row["search"]["oracle_echo_mismatch"])
            self.assertNotIn("oracle", row)
            self.assertNotIn("oracle", row["search"])


if __name__ == "__main__":
    unittest.main()
