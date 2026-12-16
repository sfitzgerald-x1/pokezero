import hashlib
import json
from types import SimpleNamespace
import zipfile

import numpy as np
import pytest

from pokezero import s0_transfer_recompute as scorer
from pokezero.s0_transfer_roster import (
    FP, H2H, SCHEMA, canonical, cell_key, digest, dry_run_clusters, expected_cells, read_terminals,
)


def test_staged_bridge_contains_the_witness_port(tmp_path, monkeypatch, capsys):
    from pokezero import s0_transfer_harness as harness

    bundle = tmp_path / "bridge.zip"
    staged = tmp_path / "staged.zip"
    harness.main(["pack-bridge", str(bundle), "--worker-path", str(staged)])
    bridge, path, sha_option, expected_sha = json.loads(capsys.readouterr().out)
    assert (bridge, path, sha_option) == ("--bridge", str(staged), "--bridge-sha")
    assert expected_sha == hashlib.sha256(bundle.read_bytes()).hexdigest()

    staged.write_bytes(bundle.read_bytes())
    installed_root = tmp_path / "installed"
    installed_root.mkdir()
    monkeypatch.setattr(harness, "__file__", str(installed_root / "src/pokezero/s0_transfer_harness.py"))
    harness.install_bridge(staged, expected_sha)
    bridge = installed_root / "scripts/battle_bridge.mjs"
    witness = installed_root / "scripts/battle_bridge_witness_port.mjs"
    assert f"./{witness.name}" in bridge.read_text()
    assert "export function setNativeWitness" in witness.read_text()

    incomplete = tmp_path / "incomplete.zip"
    with zipfile.ZipFile(bundle) as source, zipfile.ZipFile(incomplete, "x") as archive:
        for name in source.namelist():
            if name != witness.name:
                archive.writestr(name, source.read(name))
    with pytest.raises(ValueError, match="unexpected bridge source inventory"):
        harness.install_bridge(incomplete, hashlib.sha256(incomplete.read_bytes()).hexdigest())


@pytest.mark.parametrize("role", ["H", "T"])
def test_foulplay_round_cap_is_unknown_for_both_actor_paths(role):
    from pokezero.s0_transfer_harness import foulplay_failure

    cell = {"role": role}
    reason = "RuntimeError: owning game round cap without actual owner terminal"
    assert foulplay_failure(cell, "FAILED", reason) == (cell, "CAPPED", {"reason": reason})
    other = "RuntimeError: Foul Play exited early"
    assert foulplay_failure(cell, "FAILED", other) == (cell, "FAILED", {"reason": other})


def scratch_rows():
    banks = {"scratch": dry_run_clusters()}
    cells = expected_cells(banks, dry_run=True)
    starts = {str(c["cluster"]): {"engine_birth": [], "showdown_birth": []} for c in cells.values()}
    manifest = dict(schema=SCHEMA, dry_run=True, banks=banks, starts=starts, bootstrap_seed=917)
    results = []
    for cell in cells.values():
        winner = cell["seat"] if cell["environment"] == "engine" and cell["role"] == "T" else 2
        witness = dict(status="COMPLETE", winner=winner, players=["p0", "p1"], marker="|tie",
                       birth=[], seed=cell["chance"], fp_seed=cell["action"])
        results.append(dict(cell, status="COMPLETE", evidence=witness))
    return manifest, results


def test_banks_preserve_physical_seats_and_explicit_rng_domains():
    banks = {"scratch": dry_run_clusters()}
    roster = expected_cells(banks, dry_run=True)
    assert len(roster) == 280
    c = banks["scratch"][H2H][0]
    engine = [r for r in roster.values() if r["environment"] == "engine" and r["cluster"] == c]
    showdown = [r for r in roster.values() if r["environment"] == "showdown" and r["cluster"] == c]
    assert {(r["role"], r["seat"]) for r in engine} == {("T", 0), ("T", 1), ("C", 0), ("C", 1)}
    assert len({(r["action"], r["chance"]) for r in engine}) == 1
    assert len({engine[0]["action"], engine[0]["chance"], showdown[0]["action"], showdown[0]["chance"]}) == 4
    assert not any(r["environment"] == "engine" for r in roster.values() if r["assay"] == FP)
    with pytest.raises(ValueError, match="scratch band"):
        expected_cells({"scratch": {H2H: [1600000000], FP: [1500000000]}}, dry_run=True)


def test_scratch_labels_bind_public_source_without_a_training_plan():
    from pokezero.randbat import Gen3RandbatSource, Gen3RandbatSpeciesUniverse, Gen3RandbatVariant, RandbatSourceMetadata
    from pokezero.s0_transfer_harness import scratch_label_vocabulary
    from pokezero.v5_contract import source_variant_census

    binding = "f5a5265143d423af"
    metadata = RandbatSourceMetadata("gen3randombattle", 3, None, None, None, binding)
    variant = Gen3RandbatVariant("variant-1", "set", "Swalot", "role", 80,
                               ("Hidden Power Ice", "Hidden Power Fire", "Toxic"), "Sticky Hold", "Leftovers")
    source = Gen3RandbatSource(metadata, {"swalot": Gen3RandbatSpeciesUniverse("Swalot", 80, (variant,))})
    labels = scratch_label_vocabulary(source, binding)
    assert labels.moves == ("hiddenpower", "struggle", "toxic")
    assert labels.species_variants == (("swalot", 1),)
    assert labels.source_binding_sha256 == source_variant_census(source)["source_rows_sha256"]
    with pytest.raises(ValueError, match="source hash differs"):
        scratch_label_vocabulary(source, "b" * 16)


def test_recompute_retains_unknown_cells_and_does_not_issue_dry_verdict():
    manifest, rows = scratch_rows()
    report = scorer.recompute(manifest, rows)
    assert report["primitive_cells"] == report["complete_cells"] == 280
    assert report["verdict"] is None and report["status"] == "UNSCORED"
    assert report["contrasts"]["G"]["identification_bounds_pp"] == [50.0, 50.0]
    assert report["contrasts"]["J"]["identification_bounds_pp"] == [50.0, 50.0]
    assert report["contrasts"]["G"]["gap_pp"] == 50.0
    assert report["contrasts"]["G"]["paired_ci90_pp"] == [50.0, 50.0]
    assert report["contrasts"]["G"]["threshold_pp"] == 3
    assert not report["contrasts"]["G"]["bounded_ci90_within_threshold"]
    missing = next(r for r in rows if r["role"] == "T" and r["environment"] == "engine")
    missing.update(status="CAPPED", evidence={"reason": "request cap"})
    report = scorer.recompute(manifest, rows)
    assert report["contrasts"]["G"]["identification_bounds_pp"] == [47.5, 50.0]
    assert report["contrasts"]["G"]["by_replica"]["scratch"]["known_clusters"] == 19
    assert report["contrasts"]["Q_H2H"]["by_replica"]["scratch"]["known_clusters"] == 20
    bounded = report["contrasts"]["G"]["missingness_bounded_ci90_pp"]
    assert bounded[0] < 50.0 == bounded[1]
    assert scorer.recompute(manifest, rows[:-1])["missing_cells"] == 2
    damaged = scorer.recompute(manifest, rows + [rows[-1]])
    assert damaged["invalid_rows"] == damaged["integrity_errors"] == 1
    assert damaged["missing_cells"] == 2


def test_recompute_uses_literal_winner_and_rejects_wrong_seat_or_roster():
    manifest, rows = scratch_rows()
    cell = next(r for r in rows if r["environment"] == "showdown" and r["assay"] == H2H and r["seat"] == 1)
    cell["evidence"]["marker"] = "|win|p1"
    assert scorer.collect_scores(manifest, rows)[cell_key(cell)] == 1.
    cell["evidence"]["marker"] = "|win|unrecognized"
    with pytest.raises(ValueError, match="literal Showdown terminal"):
        scorer.collect_scores(manifest, rows)
    cell["evidence"].update(marker="|tie", birth=["changed"])
    with pytest.raises(ValueError, match="declared physical start"):
        scorer.collect_scores(manifest, rows)
    cell["chance"] += 1
    with pytest.raises(ValueError, match="changed roster cell"):
        scorer.collect_scores(manifest, rows)


def test_rejection_boundaries_are_strict_and_directional():
    assert scorer.rejection("G", np.array([[3.0, 3.0], [4., 4.]])) == (False, False)
    assert scorer.rejection("G", np.array([[2.0, 3.1], [3.1, 4.]])) == (False, True)
    assert scorer.rejection("D", np.array([[-4., -3.], [-3.2, -2.1]])) == (True, True)
    assert scorer.rejection("D", np.array([[20., 20.], [20., 20.]])) == (False, False)


def test_interrupted_worker_retains_raw_terminals(tmp_path):
    manifest, rows = scratch_rows()
    raw = tmp_path / "showdown.jsonl"
    completed = [r for r in rows if r["environment"] == "showdown"][:4]
    header = dict(manifest_sha256=digest(manifest))
    raw.write_bytes(b"".join(canonical(row) + b"\n" for row in [header, *completed]) + b'{"incomplete":')
    with pytest.raises(ValueError, match="different run manifest"):
        list(read_terminals(raw, manifest_sha256="0" * 64))
    assert list(read_terminals(raw, **header)) == completed
    score = scorer.recompute(manifest, read_terminals(raw, **header))
    assert score["dispositions"] == {"COMPLETE": 4, "NOT_ATTEMPTED": 276}
    assert score["missing_cells"] == 276


def test_engine_publishes_terminal_lanes_incrementally():
    pytest.importorskip("jax")
    from gpu_engine import s0_transfer_engine, v2_collector, v5_device_rollout

    class Collector:
        def run(self, params, *, observe_book):
            book = SimpleNamespace(
                status=np.array([v5_device_rollout.COMPLETE, v2_collector.NOT_ENDED]),
                winner=np.array([1, -1]), terminal_frame=np.array([4, 0]),
                terminal_hp=np.zeros((2, 2, 6), dtype=int),
                terminal_max_hp=np.ones((2, 2, 6), dtype=int),
            )
            observe_book(book)
            assert len(finished) == 1
            book.status[1] = v5_device_rollout.CAPPED
            observe_book(book)

    cells = [dict(cluster=91, seat=1), dict(cluster=92, seat=1)]
    finished = []
    s0_transfer_engine.play_batch(
        Collector(), (), SimpleNamespace(streams=[91, 92]), cells, ["birth-91", "birth-92"],
        publish=finished.append,
    )
    assert [(cell["cluster"], status) for cell, status, _ in finished] == [(91, "COMPLETE"), (92, "CAPPED")]


def test_evaluation_draw_uses_exact_engine_key_and_masked_law():
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from gpu_engine.v2_collector import sample_keys
    from gpu_engine.v5_evaluation_sampling import EvaluationDraw

    logits = jnp.array([.2, 9, .2, -1, 2, 3, -.4, -.5, .4], dtype=jnp.float32)
    legal = jnp.array([True, False, True, False, False, True, False, True, False])
    for frame in (0, 1, 81):
        for seat in (0, 1):
            keys = sample_keys(jnp.array([2080000000]), jnp.array([frame]), jnp.array([2**32 - 1], jnp.uint32))
            masked = jnp.where(legal, logits, -jnp.inf)
            expected = int(jax.random.categorical(keys[0, seat], masked))
            actual, p = EvaluationDraw(2**32 - 1, 2080000000, frame, seat).choose(logits, legal)
            assert actual == expected
            np.testing.assert_allclose(p, jax.nn.softmax(masked), rtol=0, atol=0)
    with pytest.raises(ValueError, match="nonempty"):
        EvaluationDraw(1, 2, 3, 0).choose(logits, np.zeros(9, dtype=bool))
    with pytest.raises(ValueError, match="finite"):
        EvaluationDraw(1, 2, 3, 0).choose(logits.at[1].set(jnp.nan), legal)


def test_control_reloads_final_actor_with_the_same_policy(monkeypatch, tmp_path):
    pytest.importorskip("jax")
    pytest.importorskip("torch")
    from types import MappingProxyType
    from gpu_engine import v5_model
    from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
    from pokezero import mechanics_revision, set_source, v5_training
    from pokezero.s0_transfer_control import shadow, write_actor
    from pokezero.s0_transfer_harness import fixed_fixture
    from pokezero.v5_loss import V5LossConfig
    from pokezero.v5_model import V5ModelConfig
    from test_v5_contract import vocabulary

    labels = vocabulary()
    record_lin = set_source.LINEAGES["sets-24c80eef"]._replace(
        category_vocabulary_binding="b" * 64,
        category_vocab_size=128,
        label_vocabulary_sha256=labels.sha256,
    )
    monkeypatch.setattr(set_source, "LINEAGES", MappingProxyType({"sets-24c80eef": record_lin}))
    original_metadata = v5_training._metadata

    def declared_metadata(runtime):
        doc = original_metadata(runtime)
        set_source.write_declaration(doc, "sets-24c80eef")
        mechanics_revision.write_declaration(doc, ENGINE_MECHANICS_REVISION)
        return doc

    original_export = v5_model.export

    def declared_export(*args, **kwargs):
        kwargs.setdefault("expected_set_source", "sets-24c80eef")
        kwargs.setdefault("expected_mechanics_revision", ENGINE_MECHANICS_REVISION)
        if kwargs.get("expected_set_posterior_law", v5_model.UNSTATED) is v5_model.UNSTATED:
            kwargs["expected_set_posterior_law"] = None
        return original_export(*args, **kwargs)

    monkeypatch.setattr(v5_training, "_metadata", declared_metadata)
    monkeypatch.setattr(v5_model, "export", declared_export)
    model = V5ModelConfig(128, "b"*64, labels, width=8, layers=1, attention_heads=2,
                          expert_width=8, value_hidden=(8, 8), value_bins=5)
    initial = v5_training.create(model, V5LossConfig(), v5_training.TrainConfig(71), enable_v5=True)
    baseline = write_actor(tmp_path / "B", initial)
    dec_fixture = lambda actor, cfg: fixed_fixture(dict(actor, set_source="sets-24c80eef"), cfg)
    control = shadow(tmp_path / "C", baseline, 2, fixture=dec_fixture)
    assert baseline["tensor_sha256"] == control["tensor_sha256"]
    assert baseline["archive"] != control["archive"]
    assert set(path.name for path in (tmp_path / "C").iterdir()) == {"checkpoint.pt", "actor.npz", "checkpoint.pt.encoding.json"}


def test_control_of_an_undeclared_v5_actor_is_refused_by_name(tmp_path):
    """The no-update control saves through the v5 trainer's checkpoint, which declares no set source or mechanics
    revision. The GPU-engine load refuses such an actor by name before any forward pass, rather than serving it."""
    pytest.importorskip("jax")
    pytest.importorskip("torch")
    from gpu_engine.mechanics_guard import EngineMechanicsMismatch
    from pokezero import v5_training
    from pokezero.s0_transfer_control import shadow, write_actor
    from pokezero.s0_transfer_harness import fixed_fixture
    from pokezero.v5_loss import V5LossConfig
    from pokezero.v5_model import V5ModelConfig
    from test_v5_contract import vocabulary

    model = V5ModelConfig(128, "b"*64, vocabulary(), width=8, layers=1, attention_heads=2,
                          expert_width=8, value_hidden=(8, 8), value_bins=5)
    initial = v5_training.create(model, V5LossConfig(), v5_training.TrainConfig(71), enable_v5=True)
    baseline = write_actor(tmp_path / "B", initial)
    with pytest.raises(EngineMechanicsMismatch, match="s0_transfer_harness.load_actor"):
        shadow(tmp_path / "C", baseline, 2, fixture=fixed_fixture)
    assert not (tmp_path / "C").exists()

def test_sampled_showdown_keeps_playing_until_its_terminal(monkeypatch):
    from gpu_engine import v5_live_protocol
    from pokezero import s0_transfer_showdown

    class Actor:
        generation = 0
        prefix_sha256 = "initial"

        def begin_game(self, *, owner, **_):
            self.owner = owner

        def accept_owner_stream(self, **_):
            pass

        def snapshot_boundary(self):
            return None

        def decide(self, boundary, *, rng):
            return SimpleNamespace(action_index=0)

        def choice(self, boundary):
            return "move 1"

        def close_game(self):
            return {"status": "COMPLETE"}

    class Factory:
        deterministic = False
        compute_dtype = "bfloat16"
        config = "same v5 config"

        def create_actor(self):
            return Actor()

    class Env:
        def __init__(self, config):
            self.owner_lines = {
                seat: ["|player|p1|alice", "|player|p2|bob"] for seat in ("p1", "p2")
            }
            self.frames = 0

        def reset_with_start_override(self, **_):
            pass

        def snapshot(self):
            return SimpleNamespace(bridge_snapshot="physical start")

        def terminal(self):
            return SimpleNamespace(capped=False) if self.frames == 210 else None

        def requested_players(self):
            return ("p1", "p2")

        def _choices_for_actions(self, actions):
            return {seat: "move 1" for seat in actions}

        def step(self, actions):
            self.frames += 1
            if self.terminal():
                for lines in self.owner_lines.values():
                    lines.append("|win|bob")

        def close(self):
            pass

    monkeypatch.setattr(v5_live_protocol, "check_factory", lambda _: None)
    monkeypatch.setattr(s0_transfer_showdown, "OwningEnv", Env)
    monkeypatch.setattr(s0_transfer_showdown, "_terminal_winner", lambda *_: 1)

    cell = dict(role="T", cluster=10, chance=11, action=12, seat=1)
    status, terminal = s0_transfer_showdown.evaluate_game(
        None, cell, factories=(Factory(), Factory()), packed_start=None,
        check_start=lambda start: start, max_requests=250,
    )
    assert status == "COMPLETE"
    assert terminal["frames"] == 210
    assert scorer.terminal_score(dict(cell, environment="showdown", status=status, evidence=terminal)) == 1.


def test_prepare_roster_independent_of_actor_self_moves(monkeypatch):
    from pokezero import v5_python_backend, v5_worker
    from pokezero.live_protocol_actor import ActorContract
    from pokezero.local_showdown import LocalShowdownConfig
    from pokezero.s0_transfer_harness import prepare_showdown

    inputs = v5_worker.Inputs(SimpleNamespace(pool_sha256="pool", self_moves=True), None, "{}", "{}", "null", "")
    prepared = v5_python_backend.Prepared(None, None, "pool", None, None, None, None, ActorContract.champion(),
                                          LocalShowdownConfig(), None)

    def prepare(static_inputs):
        assert not getattr(static_inputs.plan, "self_moves", False)
        assert static_inputs.plan.pool_sha256 == inputs.plan.pool_sha256
        return prepared

    monkeypatch.setattr(v5_python_backend, "prepare", prepare)
    configured = prepare_showdown(inputs)
    assert configured.contract.self_moves is True
    assert configured.public_config.feature_masks.self_moves is True


def test_supervisor_scores_durable_rows_after_timeouts(monkeypatch, tmp_path):
    import sys
    from pokezero import s0_transfer_harness as harness, s0_transfer_supervise as supervisor
    from pokezero.s0_transfer_roster import panel_lock

    (tmp_path / "manifest.json").write_text("{}")
    done = tmp_path / "showdown.done.json"
    done.write_text('{"exit_code":124}')
    (tmp_path / "engine.done.json").write_text('{"exit_code":124}')
    monkeypatch.setattr(sys, "argv", ["supervisor", "showdown", str(tmp_path), "--resume", "--publish-stop"])

    participants = []
    def worker(root, side, args, **kwargs):
        participants.append(side)
        assert args[args.index("--attempt") + 1] == "1"
        assert not (root / f"{side}.done.json").exists()
        with pytest.raises(BlockingIOError), panel_lock(tmp_path, scoring=True):
            pytest.fail("scoring overlapped live worker")
        return 124

    def late_peer(seconds):
        # Called by the real join only once it has read the stale attempt-zero receipt.
        assert participants == ["showdown"]
        assert supervisor.main(["engine", str(tmp_path), "--resume"]) == 124

    def score(command, *, check, timeout):
        assert participants == ["showdown", "engine"]
        assert json.loads((tmp_path / "engine.done.json").read_bytes())["attempt"] == 1
        assert "--publish-stop" in command and "--lock-seconds" in command and timeout == 300
        assert not done.exists()
        with panel_lock(tmp_path, scoring=True):
            return SimpleNamespace(returncode=0)

    monkeypatch.setattr(harness.time, "sleep", late_peer)
    monkeypatch.setattr(supervisor, "run_worker", worker)
    monkeypatch.setattr(supervisor.subprocess, "run", score)
    assert supervisor.main() == 124
    assert json.loads(done.read_text())["score_exit_code"] == 0


def test_engine_resume_reuses_only_matching_batch_shapes(monkeypatch):
    pytest.importorskip("jax")
    from typing import NamedTuple
    from unittest.mock import patch
    from gpu_engine import s0_transfer_engine as engine, v5_device_backend
    from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
    from pokezero import mechanics_revision, set_source

    class _Eng(NamedTuple):
        tag: int

    class _Features(NamedTuple):
        switch_legality: str = "request"

    class _Obs(NamedTuple):
        belief: object
        features: object = _Features()

    compiled = []
    played = []
    class Collector:
        def __init__(self, *args, lanes, max_requests):
            self.count = len(args[-1])
            assert lanes == self.count

        def compile(self, params, threads):
            compiled.append(self.count)

        def rebind(self, roster):
            assert self.count == len(roster)

    monkeypatch.setattr(engine.rollout, "compile_labels", lambda *args: None)
    monkeypatch.setattr(engine.rollout, "Bindings", lambda *args: None)
    monkeypatch.setattr(engine.v2_collector, "RefillCollector", Collector)
    monkeypatch.setattr(engine, "make_roster", lambda init, pool, bindings, cells, *rest: (cells, None))
    monkeypatch.setattr(engine, "play_batch", lambda collector, *args, **kwargs: played.append(collector.count))
    groups = [[dict(role="T", seat=0) for _ in range(n)] for n in (20, 19, 20, 1)]
    from test_engine_mechanics_guard import _real_december_sources
    dec_meta = {"source_commit_label": ENGINE_MECHANICS_REVISION}
    set_source.write_declaration(dec_meta, "sets-24c80eef")
    mechanics_revision.write_declaration(dec_meta, ENGINE_MECHANICS_REVISION)
    src_obj, compiled_src = _real_december_sources()
    cat_obj = SimpleNamespace(source=compiled_src, vocabulary=SimpleNamespace(size=16),
                              masks=SimpleNamespace(self_moves=False, switch_legality="request"))
    with (patch.object(v5_device_backend.source_provenance, "_pool", return_value={"pool_sha256": "p" * 64}),
          patch.object(v5_device_backend.transition, "tables_from_metadata", return_value=_Eng(1)),
          patch.object(v5_device_backend.encoder, "compile_tables", return_value=_Obs(None)),
          patch("pokezero.v5_phasec.category_binding", return_value="c" * 64)):
        prepared = v5_device_backend.prepare(cat_obj, src_obj, SimpleNamespace(metadata=lambda: dict(dec_meta)),
                                             source_commit="a" * 40, mechanics_revision=ENGINE_MECHANICS_REVISION)
    engine.evaluate(prepared,
                    SimpleNamespace(metadata=lambda: dict(dec_meta)), SimpleNamespace(category_vocabulary_sha256="labels",
                    label_vocabulary=None), groups, {}, {"T": ("t", object()), "B": ("b", object())},
                    run_sha="run", lanes=20, max_requests=100, publish=None)
    assert compiled == [20, 19, 1] and played == [20, 19, 20, 1]


def test_engine_resume_prepare_refuses_catalog_missing_switch_legality_before_compilation():
    from types import SimpleNamespace
    from typing import NamedTuple
    from unittest.mock import patch
    from gpu_engine import v5_device_backend
    from gpu_engine.mechanics_guard import EngineMechanicsMismatch
    from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
    from pokezero import mechanics_revision, set_source
    from test_engine_mechanics_guard import _real_december_sources

    dec_meta = {"source_commit_label": ENGINE_MECHANICS_REVISION}
    set_source.write_declaration(dec_meta, "sets-24c80eef")
    mechanics_revision.write_declaration(dec_meta, ENGINE_MECHANICS_REVISION)
    src_obj, compiled_src = _real_december_sources()
    cat_missing = SimpleNamespace(source=compiled_src, vocabulary=SimpleNamespace(size=16),
                                  masks=SimpleNamespace(self_moves=False))
    with (patch.object(v5_device_backend.source_provenance, "_pool", return_value={"pool_sha256": "p" * 64}),
          patch.object(v5_device_backend.transition, "tables_from_metadata",
                       side_effect=AssertionError("must refuse before engine table compilation")),
          patch.object(v5_device_backend.encoder, "compile_tables",
                       side_effect=AssertionError("must refuse before observation table compilation")),
          patch("pokezero.v5_phasec.category_binding", return_value="c" * 64)):
        with pytest.raises(EngineMechanicsMismatch) as exc_info:
            v5_device_backend.prepare(cat_missing, src_obj, SimpleNamespace(metadata=lambda: dict(dec_meta)),
                                      source_commit="a" * 40, mechanics_revision=ENGINE_MECHANICS_REVISION)
    msg = str(exc_info.value)
    assert "v5_device_backend.prepare" in msg
    assert "catalog.masks is missing switch_legality" in msg
    assert "requires exact switch_legality='request'" in msg


def test_engine_resume_prepare_refuses_execution_observation_features():
    from types import SimpleNamespace
    from typing import NamedTuple
    from unittest.mock import patch
    from gpu_engine import v5_device_backend
    from gpu_engine.mechanics_guard import EngineMechanicsMismatch
    from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
    from pokezero import mechanics_revision, set_source
    from test_engine_mechanics_guard import _real_december_sources

    class _Eng(NamedTuple):
        tag: int

    class _Features(NamedTuple):
        switch_legality: str = "request"

    class _Obs(NamedTuple):
        belief: object
        features: object = _Features()

    dec_meta = {"source_commit_label": ENGINE_MECHANICS_REVISION}
    set_source.write_declaration(dec_meta, "sets-24c80eef")
    mechanics_revision.write_declaration(dec_meta, ENGINE_MECHANICS_REVISION)
    src_obj, compiled_src = _real_december_sources()
    cat_obj = SimpleNamespace(source=compiled_src, vocabulary=SimpleNamespace(size=16),
                              masks=SimpleNamespace(self_moves=False, switch_legality="request"))
    with (patch.object(v5_device_backend.source_provenance, "_pool", return_value={"pool_sha256": "p" * 64}),
          patch.object(v5_device_backend.transition, "tables_from_metadata", return_value=_Eng(1)),
          patch.object(v5_device_backend.encoder, "compile_tables",
                       return_value=_Obs(None, _Features("execution"))),
          patch("pokezero.v5_phasec.category_binding", return_value="c" * 64)):
        with pytest.raises(EngineMechanicsMismatch) as exc_info:
            v5_device_backend.prepare(cat_obj, src_obj, SimpleNamespace(metadata=lambda: dict(dec_meta)),
                                      source_commit="a" * 40, mechanics_revision=ENGINE_MECHANICS_REVISION)
    msg = str(exc_info.value)
    assert "v5_device_backend.prepare" in msg
    assert "observation_tables.features declares switch_legality='execution'" in msg
    assert "requires switch_legality='request'" in msg


def test_resume_two_shards_preserves_280_original_attempts(tmp_path):
    from pokezero.s0_transfer_roster import Shard, terminal_writer, raw_paths

    manifest, rows = scratch_rows()
    sha = digest(manifest)
    expected = expected_cells(manifest["banks"], dry_run=True)
    by_key = {cell_key(row): row for row in rows}
    for side, count in (("engine", 1), ("showdown", 2)):
        for i in range(count):
            shard = Shard(i, count)
            cells = {k: c for k, c in expected.items() if c["environment"] == side and shard.owns(c)}
            for resume in (False, True):
                with terminal_writer(tmp_path, side, shard, cells, sha, resume=resume) as (pending, publish):
                    for cell in pending if resume else pending[:5]:
                        row = by_key[cell_key(cell)]
                        publish((cell, row["status"], row["evidence"]))
                if not resume:
                    with (tmp_path/(shard.stem(side)+".jsonl")).open("ab") as stream:
                        stream.write(b'{"uncommitted"')
    merged = [row for side in ("engine", "showdown") for path in raw_paths(tmp_path, side, sha)
              for row in read_terminals(path, manifest_sha256=sha)]
    assert len(merged) == 280 and scorer.recompute(manifest, merged)["missing_cells"] == 0
