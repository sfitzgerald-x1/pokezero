"""Gen 3 closure interactions through step_with_chance. No simulator required."""
import json
from pathlib import Path
import unittest


class AdmissionTests(unittest.TestCase):
    def test_complete_roster_with_negative_controls(self):
        from gpu_engine import ported
        p = ported.load()
        self.assertEqual((len(p.moves), len(p.abilities), len(p.items), len(p.noop_items), p.rules),
                         (370, 76, 115, 54, ()))
        self.assertEqual(p.noop_items, ported.GEN3_NOEFFECT_ITEMS)
        self.assertTrue({"assist", "metronome", "mirrormove"} <= p.moves)
        vocab = dict(moves=["_none", "syntheticunported"], items=["_none", "berryjuice"],
                     abilities=["_none"], types=["_none", "normal"], species=["_none", "a"])
        member = ported.Member(0, 0, 1, (1, 0), (1, 0, 0, 0), 1, 0)
        self.assertEqual({(x.id, x.rule) for x in ported.unported([member], vocab, ported=p)},
                         {("syntheticunported", "unported"), ("berryjuice", "unported")})


class ClosureStepTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax
        import jax.numpy as j
        from gpu_engine import callers, copy_moves, mechanics, ported, state, transition
        cls.j, cls.state, cls.m, cls.t = j, state, mechanics, transition
        cls.ups = staticmethod(copy_moves.constructor_pp_ups)
        cls.rank = staticmethod(callers.GEN3_METRONOME_ORDER.index)
        md = json.loads((Path(__file__).parent / "fixtures/kernel_witness/part1_pool_metadata.json").read_text())
        # Remove CAP rows without Gen 3 targets. Exercise production flag-only Metronome metadata.
        md["moves"] = [r for r in md["moves"] if r is None or r["id"] in ported.MOVES]
        cls.v = md["vocabulary"]
        cls.v["moves"] = ["_none" if r is None else r["id"] for r in md["moves"]]
        cls.move = staticmethod(cls.v["moves"].index)
        cls.item = staticmethod(cls.v["items"].index)
        cls.table = transition.tables_from_metadata(md)
        cls.step = staticmethod(jax.jit(transition.step_with_chance))

    def setup_turn(self, names):
        j, n = self.j, len(names)
        s = self.state.empty_state(n, seed=4303)
        moves = j.zeros_like(s.moves).at[:, :, :, 0].set(self.move("splash"))
        moves = moves.at[:, 0, 0, 0].set(j.asarray(list(map(self.move, names))))
        types = s.types.at[..., 0].set(self.v["types"].index("normal"))
        s = s._replace(hp=j.full_like(s.hp, 320), max_hp=j.full_like(s.max_hp, 320),
                       stats=j.full_like(s.stats, 200).at[..., 0].set(320).at[:, 0, :, 5].set(301),
                       level=j.full_like(s.level, 100), types=types, base_types=types,
                       species=j.broadcast_to(j.arange(1, 7), (n, 2, 6)).astype(j.int32),
                       moves=moves, pp=j.where(moves > 0, 10, 0), pp_ups=self.ups(self.table.copy, moves),
                       done=j.zeros(n, bool))
        z = j.zeros((n, 2), j.int32)
        draws = j.zeros((n, 2, 12), j.int32).at[:, :, 1:3].set(99).at[:, :, 4:6].set(15)
        chance = self.t.ChanceInputs(draws=draws, phazing=z, secondary=z + 99, sleep_talk=z,
                                     entry_ties=z, initial_tie=z[:, 0], caller_pick=z, metronome=z,
                                     held_extra=j.zeros((n, 2, 15), j.int32))
        return s, chance

    def play(self, s, c, slot=0):
        actions = self.j.zeros_like(s.active).at[:, 0].set(slot)
        result = self.step(s, actions, self.table, c)
        self.assertFalse(bool(result.invalid_actions.any()))
        return result.state

    def test_caller_data_requirements_before_sampling(self):
        s, _ = self.setup_turn(["metronome", "assist", "mirrormove", "splash"])
        moves = s.moves.at[1, 0, 1, 0].set(self.move("lowkick")).at[2, 1, 0, 1].set(self.move("beatup"))
        table = self.table._replace(special_damage=self.table.special_damage._replace(species_ready=False))
        actions = self.j.zeros_like(s.active)
        refused = self.t._w17_refused(s._replace(moves=moves), table, actions, actions == 0, s.done)
        self.assertEqual(refused.tolist(), [True, True, True, False])

    def test_slower_encore_overrides_uproar_with_metronome_calling_rollout(self):
        from gpu_engine import locked_moves
        s, c = self.setup_turn(["metronome"])
        s = s._replace(moves=s.moves.at[0, 1, 0, 0].set(self.move("encore")))
        c = c._replace(draws=c.draws.at[0, 0, 7].set(3))
        first = self.play(s, c._replace(metronome=c.metronome.at[0, 0].set(self.rank("uproar"))))
        self.assertEqual(int(first.encore_move[0, 0, 0]), self.move("metronome"))
        self.assertEqual(int(self.state.get_locked_move(first).move[0, 0]), self.move("uproar"))
        second = self.play(first, c._replace(metronome=c.metronome.at[0, 0].set(self.rank("rollout"))))
        self.assertEqual(int(second.last_move[0, 0, 0]), self.move("metronome"))
        self.assertEqual(int(second.last_used_move[0, 0, 0]), self.move("rollout"))
        self.assertEqual(int(second.locked_move[0, 0, 0, locked_moves.SLOT_ROLLOUT]), self.move("rollout"))
        self.assertEqual(int(self.state.get_locked_move(second).move[0, 0]), self.move("uproar"))
        self.assertEqual(int(second.pp[0, 0, 0, 0]), 9)

    def test_unknown_fly_release_cannot_encore_transport_slot(self):
        # Both lanes release Fly into a slower Encore. Only the second user actually knows Fly.
        s, c = self.setup_turn(["assist", "fly"])
        moves = s.moves.at[0, 0, 1, 0].set(self.move("fly")).at[:, 1, 0, 1].set(self.move("encore"))
        s = s._replace(moves=moves, pp=s.pp.at[:, 1, 0, 1].set(10))
        first = self.play(s, c)
        self.assertEqual(first.charge_move[:, 0, 0].tolist(), [self.move("fly")] * 2)
        result = self.step(first, self.j.asarray([[0, 1]] * 2), self.table, c)
        self.assertFalse(bool(result.invalid_actions.any()))
        end = result.state
        self.assertEqual(end.charge_move[:, 0, 0].tolist(), [0, 0])
        self.assertEqual(end.last_move[:, 0, 0].tolist(), [self.move("fly")] * 2)
        self.assertEqual(end.pp[:, 1, 0, 1].tolist(), [9, 9])
        self.assertEqual(end.last_action_index[:, 0].tolist(), [-1, 0])
        self.assertEqual(end.encore_move[:, 0, 0].tolist(), [0, self.move("fly")])
        self.assertEqual((end.encore_counter[:, 0, 0] > 0).tolist(), [False, True])

    def test_assist_refuses_poison_before_mutating_any_leaf(self):
        s, c = self.setup_turn(["assist", "assist"])
        s = s._replace(moves=s.moves.at[:, 0, 1, 0].set(self.move("tackle")),
                       party_order=s.party_order.at[0, 0].set(-1).at[1, 0, 2].set(1))
        actions = self.j.zeros_like(s.active)
        no_beat_up = self.table._replace(special_damage=None)
        refused = self.t._w17_refused(s, no_beat_up, actions, actions == 0, s.done)
        self.assertEqual(refused.tolist(), [True, True])
        result = self.step(s, actions, self.table, c)
        self.assertEqual(result.invalid_actions.tolist(), [True, True])
        for field in s._fields:
            self.assertTrue(bool(self.j.array_equal(getattr(s, field), getattr(result.state, field))), field)

    def test_glare_against_ghost(self):
        s, c = self.setup_turn(["foresight", "odorsleuth", "splash"])
        types = s.types.at[:, 1, 0, 0].set(self.v["types"].index("ghost"))
        s = s._replace(types=types, base_types=types, moves=s.moves.at[:, 0, 0, 1].set(self.move("glare")),
                       pp=s.pp.at[:, 0, 0, 1].set(10))
        out = self.play(self.play(s, c), c, 1)
        self.assertEqual(out.status[:, 1, 0].tolist(), [self.m.PAR, self.m.PAR, self.m.NONE])
        self.assertEqual(out.last_attacked_move[:, 1, 0].tolist(), [self.move("glare")] * 2 + [0])

    def test_raw_evaluation_pool_gets_constructor_ups_before_entry(self):
        import numpy as np
        s, _ = self.setup_turn(["transform"])
        s = s._replace(moves=s.moves.at[0, 0, 0, 1].set(self.move("sketch"))
                       .at[0, 0, 0, 2].set(self.move("eruption")),
                       item=s.item.at[0, 0, 0].set(self.item("leppaberry")),
                       pp=s.pp.at[0, 0, 0, 1].set(1))
        fields = ("species", "level", "types", "stats", "moves", "pp", "item", "ability",
                  "hidden_power_type", "hidden_power_power")
        pool = {key: np.asarray(getattr(s, key)[0]) for key in fields}
        raw = self.t.state_from_pool(pool, [[0, 1]])
        initialized = self.t.initialize(raw, self.table)
        self.assertEqual(initialized.pp_ups[0, 0, 0].tolist(), [3, 0, 3, 0])
        self.assertEqual(int(initialized.pp[0, 0, 0, 2]), 8)

    def test_copied_slots_and_recycle(self):
        s, c = self.setup_turn(["transform", "mimic", "sketch"])
        copied = self.move("eruption")
        s = s._replace(last_move=s.last_move.at[:, 1, 0].set(copied),
                       moves=s.moves.at[:, 1, 0, 0].set(copied).at[:, 1, 0, 1].set(self.move("splash")),
                       pp=s.pp.at[:, 1, 0, 1].set(10))
        # Keep the donor alive and idle while the faster user copies its five-PP move.
        result = self.step(s, self.j.asarray([[0, 1]] * 3, self.j.int32), self.table, c)
        self.assertFalse(bool(result.invalid_actions.any()))
        s = result.state
        self.assertEqual(s.moves[:, 0, 0, 0].tolist(), [copied] * 3)
        berry = self.item("leppaberry")
        s = s._replace(item=s.item.at[:, 0, 0].set(berry), pp=s.pp.at[:, 0, 0, 0].set(0))
        eaten = self.t._w09_update(s, self.table, self.j.ones(3, bool))
        self.assertEqual(eaten.pp[:, 0, 0, 0].tolist(), [8, 8, 5])
        self.assertEqual(eaten.item[:, 0, 0].tolist(), [0] * 3)
        self.assertEqual(eaten.last_item[:, 0].tolist(), [berry] * 3)
        s, c = self.setup_turn(["recycle"])
        s = s._replace(item=s.item.at[:, 0, 0].set(berry), moves=s.moves.at[:, 0, 0, 1].set(copied))
        eaten = self.t._w09_update(s, self.table, self.j.ones(1, bool))
        restored = self.play(eaten, c)
        self.assertEqual(int(restored.item[0, 0, 0]), berry)
        self.assertEqual(int(restored.last_item[0, 0]), 0)

    def test_called_setters(self):
        names = ["reflect", "lightscreen", "mist", "safeguard", "stockpile", "swallow", "focusenergy"]
        j = self.j
        for caller in ("metronome", "sleeptalk"):
            s, c = self.setup_turn([caller] * 7)
            s = s._replace(stockpile_layers=s.stockpile_layers.at[5, 0, 0].set(1), hp=s.hp.at[5, 0, 0].set(100))
            if caller == "sleeptalk":
                s = s._replace(status=s.status.at[:, 0, 0].set(self.m.SLP),
                               status_counter=s.status_counter.at[:, 0, 0].set(4),
                               moves=s.moves.at[:, 0, 0, 1].set(j.asarray(list(map(self.move, names)))),
                               pp=s.pp.at[:, 0, 0, 1].set(10))
            else:
                c = c._replace(metronome=c.metronome.at[:, 0].set(j.asarray(list(map(self.rank, names)))))
            out = self.play(s, c)
            for i, key in enumerate(("reflect", "light_screen", "mist", "safeguard")):
                self.assertEqual(getattr(out, key + "_counter")[i].tolist(), [4, 0])
            self.assertEqual(out.stockpile_layers[4:6, :, 0].tolist(), [[1, 0], [0, 0]])
            self.assertEqual(out.hp[5, :, 0].tolist(), [180, 320])
            self.assertEqual((out.volatile[6, :, 0] & self.state.FOCUS_ENERGY).tolist(), [self.state.FOCUS_ENERGY, 0])

    def test_unknown_charge_release_items_and_pp(self):
        names = ["fly", "dig", "dive", "bounce", "skullbash", "razorwind", "skyattack"]
        j = self.j
        ids = j.asarray(list(map(self.move, names)))
        for caller in ("assist", "mirrormove", "metronome"):
            s, c = self.setup_turn([caller] * 7)
            # Exercise both an exhausted caller and one with PP left to detect a second debit.
            initial_pp = 1 if caller == "assist" else 10
            # Only the bench knows the Assist candidate. Mirror Move has a live source and matching record.
            moves = s.moves.at[:, 0, 1, 0].set(ids).at[:, 1, 0, 1].set(ids)
            s = s._replace(moves=moves, last_move=s.last_move.at[:, 1, 0].set(ids),
                           last_attacked_move=s.last_attacked_move.at[:, 0, 0].set(ids),
                           last_attacker=s.last_attacker.at[:, 0, 0].set(0),
                           item=s.item.at[:, 0, 0].set(self.item("kingsrock")).at[:, 1, 0].set(self.item("focusband")),
                           hp=s.hp.at[:, 1, 0].set(2), pp=s.pp.at[:, 0, 0, 0].set(initial_pp))
            c = c._replace(metronome=c.metronome.at[:, 0].set(j.asarray(list(map(self.rank, names)))))
            start = self.play(s, c)
            self.assertEqual(start.charge_move[:, 0, 0].tolist(), ids.tolist())
            self.assertEqual(start.hp[:, 1, 0].tolist(), [2] * 7)
            self.assertEqual(self.state.usable_moves(start)[:, 0].tolist(), [[True, False, False, False]] * 7)
            self.assertEqual(start.pp[:, 0, 0, 0].tolist(), [initial_pp - 1] * 7)
            end = self.play(start, c)
            self.assertEqual(end.charge_move[:, 0, 0].tolist(), [0] * 7)
            self.assertEqual(end.pp[:, 0, 0].tolist(), start.pp[:, 0, 0].tolist())
            self.assertEqual(end.hp[:, 1, 0].tolist(), [1] * 7)  # Focus Band
            self.assertEqual(end.pp[:, 1, 0, 0].tolist(), [9] * 7)  # flinch on release only
            control = self.play(start, c._replace(held_extra=c.held_extra.at[:, 0, 0].set(99)))
            self.assertEqual(control.pp[:, 1, 0, 0].tolist(), [8] * 7)
            no_band = self.play(start, c._replace(held_extra=c.held_extra.at[:, 0, 6].set(9)))
            self.assertEqual(no_band.hp[:, 1, 0].tolist(), [0] * 7)


class EvaluationRetryTests(unittest.TestCase):
    def test_imprison_retry_reencodes_only_the_rejected_seat(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch
        import jax
        import jax.numpy as j
        from gpu_engine import mechanics_guard, mixture_evaluation, mixture_evaluation_device as mixture
        from gpu_engine import restrictions, state, v2_engine_eval_runner, v2_engine_evaluation_device as device

        with patch.object(sys, "path", [str(Path(__file__).parent), *sys.path]):
            from test_gpu_engine_device_observation import DeviceObservationTests
            DeviceObservationTests.setUpClass()
            facts, public, seats, _ = DeviceObservationTests().facts()
        # Both policies choose Surf. Only seat zero faces Imprison, and it can retry Body Slam.
        raw = state.empty_state(2)._replace(**facts._asdict())
        raw = raw._replace(volatile=raw.volatile.at[:, 1, 1].set(restrictions.IMPRISON),
                           moves=raw.moves.at[:, 1, 1, 1].set(0), pp=raw.pp.at[:, 1, 1, 1].set(0),
                           party_order=raw.party_order.at[:, :, :2].set(j.asarray([1, 0])))
        rules = restrictions.RestrictionTable(j.zeros(4, j.int32), j.zeros(4, bool),
                                              j.arange(4, dtype=j.int32), j.asarray(3, j.int32))
        engine = SimpleNamespace(combat=None, restrictions=rules)
        tables = DeviceObservationTests.tables._replace(restrictions=rules)
        seen = []

        def forward(params, inputs, config, *, compute_dtype):
            features = inputs["numeric_features"][:, 0, 13]
            seen.append((config, features[:, device.encoder._index("LEGAL")].tolist(),
                         features[:, device.encoder._index("ACTIVE")].tolist()))
            return SimpleNamespace(policy_logits=j.zeros((2, 9)), value=j.zeros(2), valid=j.ones(2, bool))

        def step(before, actions, engine, public, **kwargs):
            return SimpleNamespace(step=SimpleNamespace(state=before, invalid_actions=j.zeros(2, bool)), trackers=public)

        # Keep both evaluation loops, the request law, refusal, encoder and action mapping real.
        with (jax.disable_jit(), patch.object(mechanics_guard, "require_admitted_tables"),
              patch.object(device.request_view, "switch_legality_of", return_value=device.request_view.REQUEST),
              patch.object(device.transition, "initialize_with_public", return_value=(raw, public)),
              patch.object(device.trackers, "readout", side_effect=lambda view, owners: view),
              patch.object(device.transition, "sample_chance_inputs", return_value=None),
              patch.object(device.transition, "step_with_public", side_effect=step),
              patch.object(device.v5_model, "forward", side_effect=forward)):
            for factory, rival, options in (
                    (device.make_batch, v2_engine_eval_runner._v5_opponent("foe", tables), {}),
                    (mixture.make_conditioned_batch, mixture_evaluation.policy_opponent("foe", tables, 22),
                     dict(format_row=20))):
                with self.subTest(factory=factory.__name__):
                    seen.clear()
                    play = factory(engine, tables, "own", rival, max_requests=2, **options)
                    status, _, requests = play(raw, seats, seats, j.ones(2, bool), None, None)
                    self.assertEqual(status.tolist(), [device.CAPPED] * 2)
                    self.assertEqual(requests.tolist(), [2, 2])
                    self.assertEqual(seen, [("own", [1, 1], [1, 1]), ("foe", [1, 1], [1, 1]),
                                            ("own", [0, 1], [0, 1]), ("foe", [1, 0], [1, 0])])
