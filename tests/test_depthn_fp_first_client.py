"""FP-first bridge, owning stream isolation and framed search requests with synthetic CPU peers."""
import asyncio
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import struct
import subprocess
import sys
import os
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import AsyncMock, patch

from pokezero import depthn_live_actor as live
from pokezero import depthn_live_panel as panel
from pokezero import foulplay_bridge as bridge
from pokezero import foulplay_oracle as oracle
from pokezero import live_protocol_actor as owning
from pokezero import live_protocol_bridge
from pokezero import v5_foulplay
from pokezero.live_protocol_actor import OwnerSnapshot
from pokezero.policy import PolicyDecision
from tests.test_phase_d_prerequisites import Backend as InertEncoder


def packet(seat, *, fp=True):
    names = (["Starmie", "Metagross", "Smeargle", "Umbreon", "Mantine", "Piloswine"] if fp else
             ["Tauros", "Blissey", "Miltank", "Gengar", "Golem", "Venusaur"])
    team = [dict(ident=f"{seat}: {name}", details=f"{name}, L81", condition="111/123", active=i == 0,
                 stats=dict(atk=110, spa=112, spe=120, spd=113, **{"def": 100}),
                 moves=["hiddenpowerice", "recover"], baseAbility="pressure", item="leftovers",
                 pokeball="pokeball") for i, name in enumerate(names)]
    return dict(side=dict(id=seat, pokemon=team),
                active=[dict(moves=[dict(id="recover", move="Recover"),
                                    dict(id="hiddenpower", move="Hidden Power Ice 70")])])


def line(value):
    return "|request|" + json.dumps(value, separators=(",", ":"))


LAMBDA = .5   # the X arm's mixture weight in these fixtures


def make_client(arm, *, timed=False):
    return live.Client("127.0.0.1", 1, rung="DN2W32", deadline_seconds=6., reserve_seconds=.15,
                       retry_on_timeout=True, search_depth=2, reply_model="FP", battle_tag=arm + ".a0", ladder_timer=timed,
                       oracle_mode=oracle.ARM_MODES[arm], oracle_lambda=LAMBDA if oracle.ARM_MODES[arm] == "X" else None)


def answer(request):
    result = dict(schema=live.wire.SCHEMA, request_id=request["request_id"], rung=request["rung"],
                  status="COMPLETE", cause=None, effect_guard={"tripped": False}, action_index=0,
                  q_values=[.1] * 9, search_depth=2, reply_model="FP")
    sent = request.get("oracle", {})
    result["reply_prior"] = {"operator": oracle.root_operator(sent.get("mode"), request["reply_model"], sent.get("lambda"))}
    if "oracle" in request:
        result["oracle"] = deepcopy(request["oracle"])
    if sent.get('mode') == 'P':
        count = live.CLIENT_WORLD_COUNTS[request['rung']]
        result.update(requested_worlds=count, constructed_worlds=count)
        result['oracle_distribution_support'] = oracle.distribution_support([0.] * count, sent.get('unsupported_mass_limit', 0.))
    return result


def unpack(blob):
    assert struct.unpack("!I", blob[:4])[0] == len(blob) - 4
    return json.loads(blob[4:])


class InertRawBackend(InertEncoder):
    """Only the device encode and greedy forward are synthetic."""
    def __init__(self, factory, contract, *, owner, **game):
        super().__init__(contract)
        self.factory, self.owner = factory, owner

    def encode(self, snapshot):
        self.factory.order.append("owner")
        return super().encode(snapshot)

    def select_action(self, routing, *, rng):
        return PolicyDecision(1 if routing.legal_action_mask[1] else 0, "synthetic-greedy")

    def reselect(self, original, observation, *, rng):
        self.factory.order.append("retry")
        return PolicyDecision(0, "synthetic-greedy")


def model_free_search():
    # Load the production backend against a model-free raw base without importing JAX or
    # replacing the production module in sys.modules for other tests.
    import gpu_engine
    spec = importlib.util.find_spec("gpu_engine.v5_live_search")
    module = importlib.util.module_from_spec(spec)
    protocol = NS(_Backend=InertRawBackend,
                  with_backend=lambda factory, backend: NS(**vars(factory), backend=backend))
    with patch.object(gpu_engine, "v5_live_protocol", protocol, create=True):
        spec.loader.exec_module(module)
    return module


def fixture_factory(search, client, arm, path, owner, order, trapped=False):
    from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
    contract = owning.ActorContract.for_set_source("sets-24c80eef", mechanics_revision=ENGINE_MECHANICS_REVISION)
    factory = NS(encoder_kind="jax-owning", order=order, allow_maybe_trapped_switches=trapped,
                 contract=contract, catalog=NS(vocabulary=None, dex=None),
                 config=NS(category_vocabulary_sha256="c"*64, label_vocabulary=NS(sha256="d"*64)),
                 metadata=json.dumps({"weights_archive_sha256": "b" * 64}))
    if client:
        factory = search.search_factory(factory, client=client, telemetry_path=path, cell={"arm": arm})
    backend = getattr(factory, "backend", InertRawBackend)(factory, factory.contract, owner=owner)

    def policy(contract):
        value = owning.RawPolicy(contract, backend.select_action, lambda: None)
        value.reselect = backend.reselect
        return value

    actor = owning.LiveProtocolActor(backend.contract, backend_factory=lambda *a, **k: backend,
                                     policy_factory=policy, allow_maybe_trapped_switches=trapped)
    factory.actor = lambda _: actor
    return factory


class BarrierTests(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        cls.search = model_free_search()
        cls.addClassCleanup(lambda: [pool.shutdown() for pool in cls.search._SEARCHER])

    async def play(self, arm, *, owner="p1", peer_requests=None, owner_wait=False, fp_choice="/choose move hiddenpowerice70",
                   stale_id=False, trapped=False, forced=False, alter=None, journal="off",
                   independent=False, journal_events=None, separate_process=False, accept_switch=False, finalize_error=False,
                   timed=False):
        fp = "p2" if owner == "p1" else "p1"
        client = make_client(arm, timed=timed) if arm and arm != "R" else None
        order, requests, submissions, fp_wire = [], [], [], []
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "decisions.jsonl"
        factory = fixture_factory(self.search, client, arm, path, owner, order, trapped)
        config = NS(fp_first_arm=arm, encoder_kind="jax-owning", pokezero_player=owner, foulplay_player=fp,
                    owning_public_single_line=False, owning_allow_maybe_trapped_switches=trapped,
                    owning_decision_timeout_seconds=None, opponent_journal=journal, seed_start=13)
        callback = client.oracle_scope if client and client.oracle_mode else None
        v5_foulplay.check_fp_first_transport(config, factory, callback)
        with patch.object(live_protocol_bridge, "require_actor_factory", return_value=factory):
            session = live_protocol_bridge.OwningWireSession(config, factory, factory, seed=13, battle_id="battle",
                                                           start_seed=(1, 2, 3, 4), actor_version="v5")
        session.begin()
        self.addCleanup(lambda: session.actor.close_game() if session.actor.status in ('ACTIVE', 'POISONED') else None)
        session.started = True
        state = bridge._ControlledBattleState("battle", 13, "gen3randombattle", trajectory=[])
        server = bridge._FoulPlayWebsocketServer(username="bot", host="localhost")
        peer_requests = [packet(fp)] if peer_requests is None else peer_requests
        own = packet(owner, fp=False)
        if forced:
            own["active"][0].update(trapped=True)
            own["active"][0]["moves"][1]["disabled"] = True
        if trapped:
            own["active"][0]["maybeTrapped"] = True
        if owner_wait:
            own.pop("active")
            own["wait"] = True

        async def send_fp(battle_id, lines):
            self.assertEqual(battle_id, "battle")
            fp_wire.extend(lines)

        server.send_room_lines = send_fp
        for who, contents in [(owner, [line(own)]), (fp, [line(req) for req in peer_requests]),
                              ("omniscient", ["|debug|OMNISCIENT_ONLY"])]:
            await bridge._handle_stream_event(state, server, dict(type="stream", battleId="battle", stream=who, lines=contents),
                                              config=config, owning_session=session)
        peer_acts = not peer_requests[-1].get("wait")
        if peer_acts:
            rqid = json.loads(fp_wire[-1][9:])["rqid"]
            await server._handle_message(f"battle|{fp_choice}|{rqid - int(stale_id)}")
        read_choice = server.wait_for_choice

        async def observed_choice(**kwargs):
            value = await read_choice(**kwargs)
            order.append("fp")
            return value

        server.wait_for_choice = observed_choice

        journal_path = Path(directory.name) / 'bridge-journal.json'
        original_journal, original_capture = bridge._record_fp_journal, oracle.capture

        def record_journal(config, state, decision_round, choice, *args):
            if journal_events is not None:
                self.assertFalse(submissions)
                self.assertTrue(state.decisions or owner_wait, 'owner selection must be final')
                order.append('journal')
                journal_events.append(choice)
                journal_path.write_text(json.dumps(dict(choice=choice)))
            return original_journal(config, state, decision_round, choice, *args)

        def capture(mode, history, seat, choice, **options):
            if independent:
                self.assertIsNone(choice, 'P capture must not even receive the held commitment')
                self.assertFalse(state.opponent_journal)
                options['distribution'] = [(0, 1)]  # independent synthetic law: never the held choice
            return original_capture(mode, history, seat, choice, **options)

        def exchange(data, sent, timeout):
            self.assertFalse(submissions, "Showdown saw a choice before search")
            if journal_events is not None:
                self.assertFalse(state.opponent_journal)
                self.assertFalse(journal_path.exists())
            req = unpack(data)
            requests.append(req)
            order.append("search")
            if separate_process:
                # The peer gets only the serialized owning frame, no bridge state, journal
                # path, inherited descriptors or output directory. No file reads are needed.
                peer_dir = Path(directory.name) / 'peer';peer_dir.mkdir(exist_ok=True)
                code = '''import builtins, json, os, sys
request = json.load(sys.stdin)
assert 'hiddenpowerice70' not in json.dumps(request)
assert set(request['oracle']) == {'mode', 'distribution'}
assert os.listdir('.') == []
def no_file(*a, **k): raise AssertionError('peer attempted a file read')
builtins.open = no_file
count = {'DN2W8':8, 'DN2W16':16, 'DN2W32':32}[request['rung']]
out = dict(schema=request['schema'], request_id=request['request_id'], rung=request['rung'],
           requested_worlds=count, constructed_worlds=count, status='COMPLETE', cause=None, effect_guard={'tripped':False}, action_index=0,
           q_values=[.1]*9, search_depth=2, reply_model='FP', oracle=request['oracle'],
           reply_prior={'operator':'oracle_distribution'}, server_pid=os.getpid(),
           oracle_distribution_support=dict(unsupported_mass_limit=0., world_count=count,
               worlds=[dict(world=i, unsupported_mass=0., empty_support=False) for i in range(count)],
               mean_unsupported_mass=0., max_unsupported_mass=0., unsupported_worlds=0, over_limit_worlds=0,
               empty_support_worlds=0))
json.dump(out, sys.stdout)
'''
                result = subprocess.run([sys.executable, '-I', '-S', '-c', code], input=json.dumps(req),
                                        capture_output=True, text=True, check=True, timeout=10,
                                        cwd=peer_dir, env={}, close_fds=True)
                response = json.loads(result.stdout)
                self.assertNotEqual(response['server_pid'], os.getpid())
            else:
                response = answer(req)
            if trapped:
                response["action_index"] = 4
            return alter(response) if alter else response

        if client:
            client._exchange = exchange

        guarded = []

        async def submit(event):
            if event["type"] == "attempt_maybe_trapped_switch":
                order.append("attempt")
                self.assertEqual(event["player"], owner)
                self.assertNotIn("choices", event)
                guarded.append({k: v for k, v in event.items() if k != "type"})
                return
            if journal_events is not None:
                self.assertTrue(journal_path.exists())
                self.assertEqual(json.loads(journal_path.read_text())['choice'], bridge._choice_body_from_outgoing_message(fp_choice))
            order.append("submit")
            submissions.append(event)

        async def trap_reply():
            if journal_events is not None:
                self.assertFalse(state.opponent_journal)
                self.assertFalse(journal_path.exists())
            if finalize_error:
                raise TimeoutError('guarded selection did not finalize')
            if accept_switch:
                return dict(type='choice_ack', **guarded[0])
            return dict(type="choice_rejected", reason="trapped", **guarded[0])

        requested = tuple(p for p in ("p1", "p2") if (p == owner and not owner_wait) or (p == fp and peer_acts))
        # Legacy invocation uses the existing FP player-state builder after the owner.
        legacy_view = oracle.choice_view(peer_requests[-1]) if arm is None else None
        with patch.object(bridge, "_player_state", side_effect=lambda *a, **k: legacy_view) as mixed, \
             patch.object(bridge, "_resolved_belief_set_source", return_value=None), \
             patch.object(bridge, "_foulplay_think_observation", AsyncMock(return_value={})), \
             patch.object(bridge, '_record_fp_journal', side_effect=record_journal), \
             patch.object(oracle, 'capture', side_effect=capture):
            await bridge._handle_decision_boundary(
                config=config, bridge=NS(send=submit, next_event=trap_reply), server=server, state=state, owning_session=session,
                policy=None, vocab=None, dex=None, observation_spec=None,
                decision_round=0, requested_players=requested, foulplay_process=NS(returncode=None, wait=asyncio.Event().wait),
                foulplay_logs=None, phase_progress=None, oracle_callback=callback)
            self.assertEqual(mixed.call_count, int(arm is None and peer_acts))
        self.assertEqual(session.owner_lines, (line(own),))
        self.assertTrue(all("Tauros" not in msg and "OMNISCIENT_ONLY" not in msg for msg in fp_wire))
        self.assertEqual(len(submissions), 1)
        self.assertEqual(set(submissions[0]["choices"]), set(requested) - ({owner} if accept_switch else set()))
        if peer_acts:
            self.assertEqual(submissions[0]["choices"][fp], bridge._choice_body_from_outgoing_message(fp_choice))
        for req in requests:
            self.assertEqual(req["lines"], [line(own)])
            self.assertEqual(req["own_request_line"], line(own))
            self.assertNotIn("OMNISCIENT_ONLY", json.dumps(req))
        if timed:
            self.assertTrue(session.actor.close_game()['telemetry_complete'])
        rows = [json.loads(row) for row in path.read_text().splitlines()] if client else [
            {"source": "raw"} for decision in state.decisions]
        decisions = [row for row in rows if row.get("schema") != "v2f.trapped-switch.v1"]
        if decisions and client and not trapped:
            self.assertEqual(decisions[0]["played_action_index"], state.decisions[0].action_index)
            self.assertEqual(submissions[0]["choices"][owner], f"move {state.decisions[0].action_index + 1}")
        if journal != "off" and peer_acts:
            self.assertEqual(len(state.opponent_journal) + state.opponent_journal_failures, 1)
        return order, requests, decisions

    async def test_all_five_arms_both_seats_share_barrier_and_only_declared_fields(self):
        for owner in ("p1", "p2"):
            fp = "p2" if owner == "p1" else "p1"
            for arm, mode in oracle.ARM_MODES.items():
                with self.subTest(arm=arm, owner=owner):
                    order, requests, rows = await self.play(arm, owner=owner)
                    if mode in ("D", "P"):   # neither distribution mode searches without an independent distribution source
                        self.assertEqual((order, requests, len(rows)), (["fp", "owner", "submit"], [], 1))
                        self.assertEqual(rows[0]["oracle_capture_failure"], "oracle_capture_failed")
                        self.assertNotIn("oracle", rows[0])
                        continue
                    self.assertEqual(order, ["fp", "owner"] + ([] if arm == "R" else ["search"]) + ["submit"])
                    self.assertEqual(len(requests), int(arm != "R"))
                    self.assertEqual(len(rows), 1)
                    if arm == "R":
                        self.assertEqual(rows, [dict(source="raw")])
                        continue
                    req, row = requests[0], rows[0]
                    self.assertEqual((req["rung"], req["search_depth"], req["reply_model"]), ("DN2W32", 2, "FP"))
                    self.assertEqual(req["battle_id"], "battle~" + arm + ".a0")
                    self.assertFalse(row["search"]["client_refused"])
                    if mode is None:
                        self.assertNotIn("oracle", req)
                        self.assertNotIn("oracle", row)
                        self.assertNotIn("oracle", row["search"])
                        self.assertNotIn("Metagross", json.dumps(req))
                        continue
                    wanted = {"mode": mode, **({"lambda": LAMBDA} if mode == "X" else {})}
                    if "action" in oracle.MODE_KEYS[mode]:
                        wanted["action"] = {"kind": "move", "id": "hiddenpower", "type": "ice", "power": 70}
                    if "team" in oracle.MODE_KEYS[mode]:
                        wanted["team"] = packet(fp)["side"]["pokemon"]
                    self.assertEqual(req["oracle"], wanted)
                    self.assertEqual(row["oracle"], wanted)
                    self.assertEqual(row["search"]["oracle"], wanted)
                    if "team" not in oracle.MODE_KEYS[mode]:
                        self.assertNotIn("Metagross", json.dumps(req))

    async def test_distribution_capture_failures_are_counted_by_panel(self):
        for owner in ('p1', 'p2'):
            for arm, mode in oracle.ARM_MODES.items():
                if mode not in ('D', 'P'):
                    continue
                for timed in (False, True):
                    with self.subTest(owner=owner, arm=arm, timed=timed):
                        _, requests, (row,) = await self.play(arm, owner=owner, timed=timed)
                        self.assertEqual(requests, [])
                        self.assertEqual((row['source'], row['cause'], row['oracle_capture_failure']),
                                         ('greedy_fallback', 'oracle_capture_failed', 'oracle_capture_failed'))
                        self.assertIsNone(row['search'])
                        self.assertEqual('timer' in row, timed)
                        summary = panel.decisions([row], deadline=6.)
                        self.assertEqual((summary['decisions'], summary['eligible_decisions']), (1, 1))
                        self.assertEqual(summary['fallback_by_cause'], {'oracle_capture_failed': dict(count=1, share=1.)})
                        self.assertEqual(summary['by_server'], {})

    async def test_local_oracle_failures_are_read_from_actual_timed_and_legacy_rows(self):
        for owner in ('p1', 'p2'):
            peer = 'p2' if owner == 'p1' else 'p1'
            invalid = packet(peer)
            invalid['side']['pokemon'][1]['ident'] = f'{peer}: Starmie'
            cases = [('S+T', invalid, '/choose move recover', 'oracle_capture_failed'),
                     ('S+M', packet(peer), '/choose move hiddenpowerfire70', 'oracle_projection_failed'),
                     ('S+M+T', packet(peer), '/choose move hiddenpowerice59', 'oracle_projection_failed')]
            for arm, request, choice, cause in cases:
                for timed in (False, True):
                    with self.subTest(owner=owner, arm=arm, timed=timed):
                        _, requests, (row,) = await self.play(arm, owner=owner, peer_requests=[request],
                                                             fp_choice=choice, journal='full', timed=timed)
                        self.assertEqual(requests, [])
                        self.assertEqual((row['source'], row['cause'], row['oracle_capture_failure']),
                                         ('greedy_fallback', cause, cause))
                        self.assertIsNone(row['search'])
                        self.assertEqual('timer' in row, timed)
                        summary = panel.decisions([row], deadline=6.)
                        self.assertEqual(summary['fallback_by_cause'], {cause: dict(count=1, share=1.)})
                        self.assertEqual(summary['fallback_share'], 1.)
                        self.assertEqual(summary['searched_share'], 0.)
                        self.assertEqual(summary['by_server'], {})

    async def test_p_journal_is_post_final_selection_and_separate_from_transport(self):
        for trapped, accepted, tail in ((False, False, []), (True, False, ['attempt', 'retry']),
                                        (True, True, ['attempt'])):
            events = []
            order, requests, rows = await self.play('S+P', independent=True, journal='full',
                journal_events=events, separate_process=True, trapped=trapped, accept_switch=accepted)
            self.assertEqual(order, ['fp', 'owner', 'search', *tail, 'journal', 'submit'])
            self.assertEqual(events, ['move hiddenpowerice70'])
            self.assertEqual(len(requests), 1)
            self.assertNotIn('hiddenpowerice70', json.dumps(requests))
            self.assertNotIn('bridge-journal', json.dumps(requests))
            self.assertFalse(rows[0]['search']['client_refused'], rows[0]['search'])
        events = []
        with self.assertRaisesRegex(TimeoutError, 'did not finalize'):
            await self.play('S+P', independent=True, journal='full', journal_events=events,
                            trapped=True, finalize_error=True)
        self.assertEqual(events, [])

    async def test_p_unsupported_mass_is_counted_in_fallback_telemetry(self):
        support = oracle.distribution_support([0., .5] * 16, 0.)
        _, requests, (row,) = await self.play('S+P', independent=True, alter=lambda r: dict(r,
            status='REFUSED', cause='oracle_unsupported_mass', action_index=None, q_values=None,
            oracle_distribution_support=support))
        self.assertEqual(row['cause'], 'oracle_unsupported_mass')
        self.assertEqual(row['source'], 'greedy_fallback')
        self.assertEqual(row['search']['oracle_distribution_support'], support)
        self.assertFalse(row['search']['client_refused'])
        self.assertEqual(len(requests), 1)

    async def test_default_order_and_owner_wait(self):
        self.assertEqual((await self.play(None))[0], ["owner", "fp", "submit"])
        self.assertEqual(await self.play("S+M+T", owner_wait=True), (["fp", "submit"], [], []))

    async def test_trapped_retry_keeps_fp_choice_held_and_uses_the_same_owner_observation(self):
        order, requests, rows = await self.play("S+M+T", trapped=True)
        self.assertEqual(order, ["fp", "owner", "search", "attempt", "retry", "submit"])
        self.assertEqual(len(requests), 1)
        self.assertEqual(len(rows), 1)

    async def test_fp_wait_pass_and_sparse_force_switch_preserve_private_roster(self):
        full = packet("p2")
        wait = {"wait": True, "side": {"id": "p2"}, "rng": "PRIVATE_RNG"}
        order, requests, _ = await self.play("S+M+T", peer_requests=[full, wait])
        self.assertEqual(order, ["owner", "search", "submit"])
        self.assertEqual(requests[0]["oracle"], dict(mode="MT", team=full["side"]["pokemon"], action={"kind": "pass"}))
        self.assertNotIn("PRIVATE_RNG", json.dumps(requests))
        partial = {"forceSwitch": [True], "side": {"id": "p2", "pokemon": [
            {"ident": "p2: Starmie", "condition": "0 fnt"}, {"ident": "p2: Metagross", "item": "", "stats": {"atk": 99}}]}}
        _, requests, _ = await self.play("S+M+T", peer_requests=[full, partial], fp_choice="/switch 2")
        expected = deepcopy(full["side"]["pokemon"])
        expected[0]["condition"] = "0 fnt"
        expected[1]["item"] = ""
        expected[1]["stats"]["atk"] = 99
        self.assertEqual(requests[0]["oracle"], dict(mode="MT", action=dict(kind="switch", id="p2: Metagross", species="metagross"), team=expected))

    async def test_initial_wait_without_roster_only_needs_one_for_team_modes(self):
        wait = dict(wait=True, side=dict(id="p2"))
        _, requests, _ = await self.play("S+M", peer_requests=[wait])
        self.assertEqual(requests[0]["oracle"], {"mode": "M", "action": {"kind": "pass"}})
        _, requests, rows = await self.play("S+M+T", peer_requests=[wait])
        self.assertEqual((requests, rows[0]["cause"]), ([], "oracle_projection_failed"))

    async def test_switch_id_uses_current_private_order_and_literal_nickname(self):
        original = packet("p2")
        original["side"]["pokemon"][0]["ident"] = "p2: A Star!"
        team = deepcopy(original["side"]["pokemon"])
        team[0], team[1] = team[1], team[0]
        team[0]["active"], team[1]["active"] = True, False
        replacement = dict(forceSwitch=[True], side=dict(id="p2", pokemon=team))
        _, requests, _ = await self.play("S+M+T", peer_requests=[original, replacement], fp_choice="/switch 2")
        self.assertEqual(requests[0]["oracle"], dict(mode="MT", team=team, action=dict(kind="switch", id="p2: A Star!", species="starmie")))
        replacement["side"]["pokemon"] = team[:2]
        _, requests, rows = await self.play("S+M+T", peer_requests=[original, replacement], fp_choice="/switch 2")
        self.assertEqual((requests, rows[0]["cause"]), ([], "oracle_capture_failed"))

    async def test_stale_choice_and_actionable_pass_are_rejected_before_search(self):
        with self.assertRaisesRegex(ValueError, "different request ID"):
            await self.play("S+M", stale_id=True)
        with self.assertRaisesRegex(RuntimeError, "unable to decode"):
            await self.play("S+M", fp_choice="/choose pass")

    async def test_raw_and_single_legal_never_capture_even_a_broken_oracle(self):
        for arm in oracle.ARM_MODES:
            with self.subTest(arm=arm), patch.object(oracle, "capture", side_effect=AssertionError) as capture:
                order, requests, rows = await self.play(arm, forced=True, journal="full")
                capture.assert_not_called()
                self.assertEqual((order, requests), (["fp", "owner", "submit"], []))
                self.assertNotIn("oracle", json.dumps(rows))
                if arm != "R":
                    self.assertEqual((rows[0]["source"], rows[0]["search"]), ("single_legal", None))
        with patch.object(oracle, "capture", side_effect=AssertionError) as capture:
            await self.play("R", journal="full")
            await self.play("S", journal="full")
            capture.assert_not_called()

    async def test_capture_and_projection_failures_submit_greedy_without_a_request(self):
        invalid = packet("p2")
        invalid["side"]["pokemon"][1]["ident"] = "p2: Starmie"  # ambiguous roster
        for arm, peer, choice, cause in [
                ("S+T", invalid, "/choose move recover", "oracle_capture_failed"),
                ("S+M", packet("p2"), "/choose move hiddenpowerfire70", "oracle_projection_failed"),
                ("S+M+T", packet("p2"), "/choose move hiddenpowerice59", "oracle_projection_failed")]:
            with self.subTest(arm=arm):
                order, requests, (row,) = await self.play(arm, peer_requests=[peer], fp_choice=choice, journal="full")
                self.assertEqual((order, requests), (["fp", "owner", "submit"], []))
                self.assertEqual((row["source"], row["cause"], row["oracle_capture_failure"]),
                                 ("greedy_fallback", cause, cause))
                self.assertEqual(row["played_action_index"], row["greedy"]["action_index"])
                self.assertIsNone(row["search"])
                self.assertNotIn("oracle", row)
                self.assertNotIn("Metagross", json.dumps(row))

    async def test_selected_forme_and_explicit_hidden_power_attributes_only(self):
        peer = packet("p2")
        peer["side"]["pokemon"][2].update(ident="p2: Deoxys", details="Deoxys-Defense, L76")
        for arm, target in (("S+M", "3"), ("S+M", "Deoxys"), ("S+M+T", "Deoxys-Defense")):
            _, (request,), _ = await self.play(arm, peer_requests=[peer], fp_choice="/switch " + target)
            value = request["oracle"]
            self.assertEqual(value["action"], dict(kind="switch", id="p2: Deoxys", species="deoxysdefense"))
            if arm == "S+M":
                self.assertEqual(set(value), {"action", "mode"})
                self.assertNotIn("Starmie", json.dumps(request))
                self.assertNotIn("L76", json.dumps(request))
        for name, attrs in [("2", {}), ("Hidden Power", {}), ("hiddenpowerice", {"type": "ice"}),
                            ("Hidden Power Ice 70", {"type": "ice", "power": 70})]:
            with self.subTest(name=name):
                _, (request,), _ = await self.play("S+M", fp_choice="/choose move " + name)
                self.assertEqual(request["oracle"]["action"], dict(kind="move", id="hiddenpower", **attrs))

    async def test_incorrect_root_operator_or_coverage_never_plays_and_is_sanitized(self):
        for arm in ("S", "S+T", "S+M", "S+M+T"):
            wrong = "br_fp" if "M" in arm else "oracle_point_mass"
            patches = [dict(reply_prior=dict(operator=wrong)), dict(reply_prior=None), dict(reply_prior={})]
            if "M" not in arm:
                patches += [dict(oracle_coverage={"private": "discard-me"}),
                            dict(status="REFUSED", cause="depthn_refused", oracle_coverage=None)]
            for fields in patches:
                with self.subTest(arm=arm, fields=fields):
                    _, requests, (row,) = await self.play(arm, alter=lambda r: dict(r, **fields))
                    self.assertEqual(len(requests), 1)
                    self.assertEqual((row["source"], row["cause"]), ("greedy_fallback", "server_error"))
                    self.assertEqual(row["played_action_index"], row["greedy"]["action_index"])
                    self.assertTrue(row["search"]["oracle_operator_mismatch"])
                    self.assertNotIn("reply_prior", row["search"])
                    self.assertNotIn("oracle_coverage", row["search"])
                    self.assertNotIn("discard-me", json.dumps(row))

    async def test_full_panel_reaches_terminal_after_a_local_projection_failure(self):
        # Three rounds through run_panel, the normal FP game loop, real acknowledgements
        # and terminal publication. Only the model, external processes and socket I/O are inert.
        from _showdown_root import APRIL_SHOWDOWN_REVISION, revision_showdown_root
        arm = "S+M+T"
        config = bridge.ControlledFoulPlayConfig(
            checkpoint=Path("fixture"), showdown_root=Path("."), fp_first_arm=arm, encoder_kind="jax-owning",
            policy_mode="raw", device="cpu", belief_set_source=True, allow_search_fallback=False,
            opponent_crash_retries=0, owning_decision_timeout_seconds=60., seed_start=13, foulplay_random_seed=10)
        client = make_client(arm)
        battle = f"{bridge.DEFAULT_BATTLE_ID_PREFIX}-13"
        events, submissions, requests = [], [], []
        def stream(seat, *lines):
            return dict(type="stream", battleId=battle, stream=seat, lines=list(lines))
        for i in range(3):
            owner, peer = packet("p1", fp=False), packet("p2")
            if i == 0:
                owner["active"][0].update(trapped=True)
                owner["active"][0]["moves"][1]["disabled"] = True
            if i < 2:
                del peer["side"]["pokemon"][2]["item"]
            events.extend([stream("p1", f"|turn|{i+1}", line(owner)), stream("p2", line(peer))])
            if i == 0:
                events.append(dict(type="started", battleId=battle, formatid=config.format_id,
                                   seed=bridge.showdown_seed_from_int(13)))
            events.append(dict(type="ready", battleId=battle, requested=["p1", "p2"]))
        win = "|win|" + config.pokezero_username
        events.extend([stream("omniscient", win), dict(type="terminal", battleId=battle), stream("p2", win), stream("p1", win)])

        async def submit(event):
            if event["type"] == "choices":
                submissions.append(event["choices"])
                events[:0] = [dict(type="choice_ack", battleId=battle, player=seat, choice=choice,
                                   submissionId=event["submissionId"]) for seat, choice in event["choices"].items()]
        server = bridge._FoulPlayWebsocketServer(username="bot", host="localhost")
        server.port = 1
        server.start = server.close = AsyncMock()
        async def fp_reply(room, lines):
            for value in lines:
                if value.startswith("|request|"):
                    rqid = json.loads(value[9:])["rqid"]
                    await server._handle_message(f"{room}|/choose move hiddenpowerice70|{rqid}")
        server.send_room_lines = fp_reply
        def exchange(data, *_):
            requests.append(unpack(data))
            self.assertEqual(len(submissions), 2)
            return answer(requests[-1])
        client._exchange = exchange
        memory = NS(start=AsyncMock(), close=AsyncMock(), send=submit, next_event=AsyncMock(side_effect=lambda: events.pop(0)))
        process = NS(stdout=None, stderr=None, returncode=None, wait=asyncio.Event().wait)
        with tempfile.TemporaryDirectory() as directory, revision_showdown_root(APRIL_SHOWDOWN_REVISION) as showdown_root, ExitStack() as stack:
            config = replace(config, showdown_root=showdown_root)
            path = Path(directory) / "decisions.jsonl"
            factory = fixture_factory(self.search, client, arm, path, "p1", [])
            for module, name, value in [
                    (bridge, "_BattleBridge", memory), (bridge, "_FoulPlayWebsocketServer", server),
                    (bridge, "require_actor_factory", factory), (live_protocol_bridge, "require_actor_factory", factory),
                    (v5_foulplay, "_recipe", {"archive_sha256": "b"*64})]:
                stack.enter_context(patch.object(module, name, return_value=value))
            stack.enter_context(patch("pokezero.owning_worker_runtime.compilation_snapshot", return_value={}))
            for name in ("_probe_foulplay_start_method", "_wait_for_foulplay_challenge_or_exit", "_stop_foulplay_process",
                         "_drain_process_stream", "_foulplay_think_observation"):
                stack.enter_context(patch.object(bridge, name, AsyncMock(return_value={})))
            stack.enter_context(patch.object(bridge, "_spawn_foulplay", AsyncMock(return_value=process)))
            result = await v5_foulplay.run_panel(config, factory, enable_v5=True, oracle_callback=client.oracle_scope)
            game, = result["rows"]
            self.assertEqual(game["status"], "COMPLETE", game["reason"])
            self.assertEqual(game["source_game"]["terminal_witness"]["public_terminal_line"], win)
            forced, fallback, searched = [json.loads(r) for r in path.read_text().splitlines()]
        self.assertEqual([r["source"] for r in (forced, fallback, searched)], ["single_legal", "greedy_fallback", "search"])
        self.assertEqual(fallback["cause"], "oracle_projection_failed")
        self.assertEqual([r["p1"] for r in submissions], ["move 1", "move 2", "move 1"])
        self.assertEqual([r["p2"] for r in submissions], ["move hiddenpowerice70"] * 3)
        for row in (forced, fallback):
            self.assertIsNone(row["search"])
            self.assertNotIn("oracle", row)
        self.assertEqual(len(requests), 1)
        self.assertEqual((requests[0]["decision_index"], requests[0]["oracle"]), (2, searched["oracle"]))


class TransportTests(unittest.TestCase):
    def setUp(self):
        self.root = OwnerSnapshot("namespace", "battle", "p1", 13, 14, 0, (), "0" * 64, 0, None)
        self.m = dict(mode="M", action=dict(kind="move", id="recover"))
        self.t = dict(mode="T", team=packet("p2")["side"]["pokemon"])

    def test_scope_never_crosses_clients_snapshots_or_errors(self):
        client = make_client("S+M")
        for snapshot in [self.root, replace(self.root, generation=91)]:
            with self.assertRaisesRegex(ValueError, "missing FP oracle"):
                client.request(snapshot, decision_index=0, started=live.clock())
        with self.assertRaisesRegex(RuntimeError, "abort"):
            with client.oracle_scope(self.root, self.m):
                with self.assertRaises(ValueError):
                    client.oracle_fields(replace(self.root))
                with self.assertRaises(ValueError):
                    with client.oracle_scope(self.root, self.m):
                        pass
                self.m["action"]["id"] = "surf"
                self.assertEqual(client.oracle_fields(self.root)["oracle"]["action"]["id"], "recover")
                raise RuntimeError("abort")
        with self.assertRaises(ValueError):
            client.oracle_fields(self.root)

    def test_wire_rejects_ambiguous_species_and_invalid_hidden_power_attributes(self):
        for action in [dict(kind="switch", id="p2: Deoxys"),
                       dict(kind="switch", id="p2: Deoxys", species="Deoxys-Defense"),
                       dict(kind="switch", id="p2: Deoxys", species="deoxysdefense", item="leftovers"),
                       dict(kind="move", id="hiddenpowerice70"), dict(kind="move", id="surf", type="water"),
                       dict(kind="move", id="hiddenpower", type="fairy"),
                       *(dict(kind="move", id="hiddenpower", power=p) for p in (29, 71, True, 70.0, "70"))]:
            with self.subTest(action=action), self.assertRaises(ValueError):
                oracle.validate(dict(mode="M", action=action), "M", "p2")
        value = deepcopy(self.t)
        value.update(mode="MT", action=dict(kind="switch", id="p2: Metagross", species="deoxysdefense"))
        with self.assertRaises(ValueError):
            oracle.validate(value, "MT", "p2")

    def test_leak_wrong_mode_party_owner_and_action_shape_all_fail_before_transport(self):
        baseline, m, t, mt = (make_client(a) for a in ("S", "S+M", "S+T", "S+M+T"))
        foreign = deepcopy(self.t)
        foreign["team"][1]["ident"] = "p1: WrongSeat"
        leaked = deepcopy(self.t)
        leaked["team"][0]["rng"] = "secret"
        for client, value in [(baseline, self.m), (m, self.t), (t, self.m), (m, dict(self.m, team=self.t["team"])),
                              (t, dict(self.t, action=self.m["action"])), (m, dict(self.m, rng=0)), (t, foreign),
                              (t, leaked), (mt, {"mode": "MT", "team": self.t["team"]}),
                              (m, dict(mode="M", action={"kind": "pass", "id": ""})),
                              (m, dict(mode="M", action={"kind": "switch", "id": "p1: Metagross"})),
                              (m, dict(mode="M", action={"kind": "move", "id": "Hidden Power Ice"}))]:
            with self.subTest(mode=client.oracle_mode, keys=set(value)), self.assertRaises(ValueError):
                with client.oracle_scope(self.root, value):
                    self.fail("invalid oracle accepted")
        with self.assertRaisesRegex(ValueError, "cannot pass"):
            oracle.payload("M", packet("p2"), None)

    def test_wire_echo_mismatch_uses_greedy_refusal_and_never_logs_untrusted_data(self):
        def changed_type(response):
            response["oracle"]["team"][0]["active"] = 1  # Python True == 1
            return response

        cases = [("S", None, lambda r: dict(r, oracle=None)),
                 ("S", None, lambda r: dict(r, nested=[dict(oracle=self.t)])),
                 ("S", None, lambda r: dict(r, request_id="different", oracle=self.t)),
                 ("S+M", self.m, lambda r: {k: v for k, v in r.items() if k != "oracle"}),
                 ("S+M", self.m, lambda r: dict(r, oracle=dict(self.m, team=self.t["team"]))),
                 ("S+M", self.m, lambda r: dict(r, oracle=float("nan"))),
                 ("S+T", self.t, changed_type)]
        from contextlib import nullcontext
        for arm, value, alter in cases:
            client = make_client(arm)
            client._exchange = lambda blob, *args: alter(answer(unpack(blob)))
            with self.subTest(arm=arm), (client.oracle_scope(self.root, value) if value else nullcontext()):
                response = client.request(self.root, decision_index=0, started=live.clock())
                self.assertTrue(response["client_refused"])
                self.assertTrue(response["oracle_echo_mismatch"])
                self.assertEqual(live.searched_action(response, NS()), (None, "server_error"))
                self.assertNotIn("oracle", response)
                self.assertNotIn("Metagross", json.dumps(response))
                self.assertEqual(len(response["attempts"]), 1)

    def test_verified_server_refusal_and_retry_preserve_original_oracle_and_mode(self):
        client = make_client("S+M")
        requests = []

        def exchange(blob, *_):
            req = unpack(blob)
            requests.append(req)
            if len(requests) == 1:
                raise TimeoutError("synthetic")
            return dict(answer(req), status="REFUSED", cause="depthn_refused", action_index=None, q_values=None)
        client._exchange = exchange
        with client.oracle_scope(self.root, self.m):
            response = client.request(self.root, decision_index=0, started=live.clock())
        self.assertFalse(response["client_refused"])
        self.assertEqual(response["oracle"], self.m)
        self.assertEqual(len(requests), 2)
        self.assertNotEqual(requests[0]["request_id"], requests[1]["request_id"])
        self.assertEqual({k: v for k, v in requests[0].items() if k != "request_id"},
                         {k: v for k, v in requests[1].items() if k != "request_id"})
        self.assertEqual([a["cause"] for a in response["attempts"]], ["timeout", "depthn_refused"])

    def test_explicit_fp_mode_requires_literal_depth_and_reply_echo(self):
        client = make_client("S+M")
        with client.oracle_scope(self.root, self.m):
            for changes in [dict(search_depth=2.0), dict(search_depth=True), dict(reply_model="fp"),
                            dict(reply_model={"secret": "discard-me"})]:
                client._exchange = lambda blob, *_: dict(answer(unpack(blob)), **changes)
                with self.subTest(changes=changes):
                    response = client.request(self.root, decision_index=0, started=live.clock())
                    self.assertEqual((response["client_refused"], response["cause"]), (True, "server_error"))
                    self.assertIn("differs from the request", response["refusal"])
                    self.assertNotIn("discard-me", json.dumps(response))

    def test_telemetry_detects_mismatched_or_injected_echo(self):
        expected = dict(oracle=self.m)
        served = dict(client_refused=False, **expected)
        live.check_decision_oracle(expected, dict(search=served, **expected))
        for fields, row in [(expected, dict(search=served)), (expected, dict(search={}, **expected)),
                            (expected, dict(search=dict(client_refused=False), **expected)),
                            (expected, dict(source="single_legal", search=None, **expected)),
                            ({}, dict(source="raw", search=None, oracle_coverage={})),
                            ({}, dict(search=None, cell=dict(hidden=[self.m], oracle=None))),
                            ({}, dict(search=dict(client_refused=True, **expected)))]:
            with self.subTest(fields=fields), self.assertRaises((ValueError, KeyError)):
                live.check_decision_oracle(fields, row)

    def test_raw_and_oracle_factory_bindings_cannot_be_interchanged(self):
        config = NS(fp_first_arm="R")
        m, second, s = (make_client(a) for a in ("S+M", "S+M", "S"))
        for arm, client, callback in [("R", m, None), ("R", None, m.oracle_scope), ("S", m, None),
                                      ("S+M", s, m.oracle_scope), ("S+M", m, second.oracle_scope),
                                      ("S+M", m, None), (None, m, None), ("S", s, m.oracle_scope)]:
            config.fp_first_arm = arm
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                v5_foulplay.check_fp_first_transport(config, NS(backend=NS(client=client)), callback)
        with self.assertRaises(ValueError):
            bridge.ControlledFoulPlayConfig(checkpoint=None, showdown_root=Path("."), fp_first_arm="R")


if __name__ == "__main__":
    unittest.main()
