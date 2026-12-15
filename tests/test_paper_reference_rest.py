"""Public Rest timers, including real pinned-server wake and switch refunds."""
import json
from pathlib import Path
import subprocess
import unittest

from _showdown_root import requires_showdown, showdown_root
from pokezero.env import BattleStartOverride
from pokezero.local_showdown import LocalShowdownConfig, LocalShowdownEnv, LocalShowdownError
from pokezero.showdown_fixture import FixturePokemon, pack_team

HELPER = Path(__file__).resolve().parents[1] / "scripts/battle_bridge_reference_rest.mjs"


def rest_state(row, ability="Pressure"):
    program = """
const {referenceRestState} = await import(process.argv[1]);
const [row, ability] = JSON.parse(process.argv[2]);
try {process.stdout.write(JSON.stringify({state: referenceRestState(row, ability)}));}
catch (e) {process.stdout.write(JSON.stringify({error: e.message}));}
"""
    result = subprocess.run(["node", "--input-type=module", "--eval", program,
        str(HELPER), json.dumps([row, ability])], check=True, capture_output=True,
        text=True, timeout=10)
    return json.loads(result.stdout)


APRIL = "f76228a1354b5d0f307ca2d16101294ad3a2308b"
DECEMBER = "24c80eefdadc02bbcac1d3a3e69c9f89dad244f7"


class ReferenceSleepRevisionAdmissionTests(unittest.TestCase):
    """The reference Rest/joint sleep reconstructions store a benched sleeper's Sleep Talk/Snore run
    for its next switch-in: the f76228a1 rule. They are admitted only when the server and the source
    world both refund at re-entry; 24c80eef (refund at departure) and unnamed revisions refuse."""

    def materialize(self, server, source, **kwargs):
        from types import SimpleNamespace as NS
        env = NS(_simulator_revision=server, _reads_declared_source=lambda: False)
        state = NS(belief_engine=NS(simulator_revision=source), observation_format_id="gen9randombattle")
        LocalShowdownEnv.materialize_public_world(env, state=state, start_override=None, seed=1, **kwargs)

    def test_reference_sleep_routes_refuse_every_world_on_the_departure_rule(self):
        for server, source in ((DECEMBER, APRIL), (APRIL, DECEMBER), (DECEMBER, DECEMBER),
                               (None, APRIL), (APRIL, None), ("24c80eef", APRIL)):
            for kwargs in (dict(reference_rest_sleep=True), dict(reference_joint_sleep=[])):
                with self.subTest(server=server, source=source, route=tuple(kwargs)):
                    with self.assertRaisesRegex(LocalShowdownError, "REFERENCE_SLEEP_REFUND_AT_REENTRY_ONLY"):
                        self.materialize(server, source, **kwargs)

    def test_reentry_worlds_pass_the_admission_and_plain_materialization_is_unaffected(self):
        # Past the admission, the next (format) check is reached.
        with self.assertRaisesRegex(LocalShowdownError, "Gen 3 public ledger"):
            self.materialize(APRIL, APRIL, reference_rest_sleep=True)
        with self.assertRaisesRegex(LocalShowdownError, "exclusive Gen 3"):
            self.materialize(APRIL, APRIL, reference_joint_sleep=[])
        # Without a reference opt-in no sleep revision is required.
        with self.assertRaisesRegex(LocalShowdownError, "matching source observation format"):
            from types import SimpleNamespace as NS
            LocalShowdownEnv.materialize_public_world(
                NS(_simulator_revision=DECEMBER, _reads_declared_source=lambda: False),
                state=NS(belief_engine=NS(simulator_revision=DECEMBER), observation_format_id="a", format_id="b"),
                start_override=None, seed=1)


class ReferenceRestCounterTests(unittest.TestCase):
    # The helper's f76228a1 form (refund at the next switch-in); it is admitted only for f76228a1
    # worlds (ReferenceSleepRevisionAdmissionTests).
    def test_active_skipped_time_is_not_refunded_until_switch_in(self):
        result = rest_state(dict(active=True, restSleepAttempts=1,
            restSleepSkippedTime=1, restSleepActiveRefundPending=True, restSleepRefundPending=True))
        self.assertEqual(result["state"], dict(id="slp", effectOrder=0,
            startTime=3, time=2, skippedTime=1))

    def test_prior_refund_and_early_bird_are_accounted_for_separately(self):
        self.assertEqual(rest_state(dict(restSleepAttempts=3, restSleepRefundedTime=1))["state"]["time"], 1)
        self.assertEqual(rest_state(dict(restSleepAttempts=1), "Early Bird")["state"]["time"], 1)
        self.assertEqual(rest_state(dict(active=False, restSleepAttempts=1,
            restSleepSkippedTime=1))["state"]["time"], 2)

    def test_unknown_induced_unsettled_and_malformed_states_refuse(self):
        rows = [{}, {"restSleepAttempts": True}, {"restSleepAttempts": -1},
            {"restSleepAttempts": 1, "restSleepRefundedTime": 2},
            {"restSleepAttempts": 3}, {"restSleepAttempts": 0, "restSleepSkippedTime": 1},
            {"restSleepAttempts": 1, "restSleepAttemptUnsettled": True},
            {"restSleepAttempts": 1, "restSleepProvenanceUnrepresentable": True},
            {"restSleepAttempts": 1, "restSleepRefundPending": True},
            {"restSleepAttempts": 1, "restSleepActiveRefundPending": True}]
        for row in rows:
            with self.subTest(row=row):
                self.assertIn("error", rest_state(row))


@requires_showdown()
class ReferenceRestServerTests(unittest.TestCase):
    def test_custom_nickname_species_collision_refuses_instead_of_swapping_timers(self):
        config = LocalShowdownConfig(showdown_root=showdown_root())
        team = pack_team((FixturePokemon(species="Articuno", ability="Pressure", moves=("Rest",)),
            FixturePokemon(species="Skarmory", ability="Keen Eye", moves=("Rest",))))
        first, second = team.split("]")
        nicknamed = "Skarmory|Articuno" + first[len("Articuno|"):] + "]" + \
            "Articuno|Skarmory" + second[len("Skarmory|"):]
        override = BattleStartOverride(player_teams={"p1": nicknamed,
            "p2": pack_team((FixturePokemon(species="Wailord", ability="Water Veil", moves=("Splash",)),))})
        with LocalShowdownEnv(config) as live, LocalShowdownEnv(config) as restored:
            live.reset_with_start_override(seed=17, start_override=override)
            state = live.public_materialization_state("p1")
            with self.assertRaisesRegex(LocalShowdownError, "nicknames"):
                restored.materialize_public_world(state=state, start_override=override,
                    seed=19, reference_rest_sleep=True)

    def test_public_bridge_restoration_matches_wake_and_benched_refund_for_both_seats(self):
        config = LocalShowdownConfig(showdown_root=showdown_root(), set_belief_source=True)
        override = BattleStartOverride(player_teams={
            "p1": pack_team((FixturePokemon(species="Articuno", ability="Pressure",
                moves=("Rest", "Sleep Talk", "Splash")),
                FixturePokemon(species="Skarmory", ability="Keen Eye", moves=("Splash",)))),
            "p2": pack_team((FixturePokemon(species="Wailord", ability="Water Veil",
                moves=("Night Shade", "Splash")),))})
        with LocalShowdownEnv(config) as live, LocalShowdownEnv(config) as restored:
            live.reset_with_start_override(seed=17, start_override=override)
            live.step({"p1": 2, "p2": 0})  # Public damage allows Rest to succeed.
            live.step({"p1": 0, "p2": 1})  # Rest fixes the timer to 3.
            live.step({"p1": 1, "p2": 1})  # Sleep Talk: time 2, skippedTime 1.
            for actor in ("p1", "p2"):
                with self.subTest(actor=actor):
                    state = live.public_materialization_state(actor)
                    with self.assertRaisesRegex(LocalShowdownError, "sleep counters"):
                        restored.materialize_public_world(state=state, start_override=override, seed=19)
                    restored.materialize_public_world(state=state, start_override=override, seed=19,
                        reference_rest_sleep=True)
                    timer = restored.snapshot().bridge_snapshot["battle"]["sides"][0]["pokemon"][0]["statusState"]
                    self.assertEqual((timer["time"], timer["skippedTime"], timer["startTime"]), (2, 1, 3))
                    self.assertEqual(timer["source"], timer["target"])
                    # Keep sleeping one more attempt, then wake on the next.
                    restored.step({"p1": 2, "p2": 1})
                    self.assertEqual(restored.snapshot().bridge_snapshot["battle"]["sides"][0]["pokemon"][0]["status"], "slp")
                    restored.step({"p1": 2, "p2": 1})
                    self.assertEqual(restored.snapshot().bridge_snapshot["battle"]["sides"][0]["pokemon"][0]["status"], "")
            live.step({"p1": 4, "p2": 1})  # Dense first bench candidate: Skarmory.
            state = live.public_materialization_state("p1")
            restored.materialize_public_world(state=state, start_override=override, seed=19,
                reference_rest_sleep=True)
            side = restored.snapshot().bridge_snapshot["battle"]["sides"][0]
            sleeper = next(p for p in side["pokemon"] if p["status"] == "slp")
            self.assertEqual(sleeper["statusState"]["source"], f"[Pokemon:p1{'abcdef'[sleeper['position']]}]")
            live.step({"p1": 4, "p2": 1})
            restored.step({"p1": 4, "p2": 1})
            for env in (live, restored):
                timer = env.snapshot().bridge_snapshot["battle"]["sides"][0]["pokemon"][0]["statusState"]
                self.assertEqual((timer["time"], timer["skippedTime"]), (3, 0))

    def test_real_server_early_bird_and_sleep_clause_self_source(self):
        program = """
import {createRequire} from 'node:module';
const require = createRequire(import.meta.url);
const {Battle} = require(process.argv[1] + '/dist/sim');
const {State} = require(process.argv[1] + '/dist/sim/state');
const {referenceRestState, bindReferenceRestSources} = await import(process.argv[2]);
const outcomes = [];
for (const ability of ['Pressure', 'Early Bird']) {
  const b = new Battle({formatid:'gen3randombattle', seed:[1,2,3,4]});
  b.setPlayer('p1', {team:[{species:'Articuno', ability, moves:['Rest','Splash']},
    {species:'Skarmory',ability:'Keen Eye',moves:['Splash']}]});
  b.setPlayer('p2', {team:[{species:'Wailord',ability:'Water Veil',moves:['Splash','Spore']}]});
  b.p1.active[0].hp--;
  b.makeChoices('move rest','move splash');
  b.makeChoices('move splash','move splash');
  const snapshot = State.serializeBattle(b);
  const p = snapshot.sides[0].pokemon[0];
  const expected = [p.statusState.time, p.statusState.skippedTime];
  p.statusState = referenceRestState({restSleepAttempts:1}, ability);
  bindReferenceRestSources(snapshot.sides[0], 'p1');
  const restored = State.deserializeBattle(snapshot);
  restored.restart(() => {});
  restored.makeChoices('move splash','move splash');
  outcomes.push({ability, expected, status:restored.p1.active[0].status});
  // Rest on the bench must not block the opponent inducing a DIFFERENT sleeper.
  if (ability === 'Pressure') {
    const clause = State.deserializeBattle(snapshot); clause.restart(() => {});
    clause.makeChoices('switch 2','move spore');
    outcomes.push({clauseStatus:clause.p1.active[0].status,
      sameSource:clause.p1.pokemon[1].statusState.source === clause.p1.pokemon[1]});
  }
}
process.stdout.write(JSON.stringify(outcomes));
"""
        result = subprocess.run(["node", "--input-type=module", "--eval", program,
            str(showdown_root()), str(HELPER)], check=True, capture_output=True, text=True, timeout=10)
        self.assertEqual(json.loads(result.stdout), [
            dict(ability="Pressure", expected=[2, 0], status="slp"),
            dict(clauseStatus="slp", sameSource=True),
            dict(ability="Early Bird", expected=[1, 0], status="")])


if __name__ == "__main__":
    unittest.main()
