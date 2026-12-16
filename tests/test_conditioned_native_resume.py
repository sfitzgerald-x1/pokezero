"""Authored suspension correspondence, not fresh-root or pool fidelity credit.

Requires an isolated `conditioned-oracle` search wheel and full-PP binding.
Ordinary mapping and every historical panel's admission remain unchanged.
"""
from copy import deepcopy
import importlib.util
import json
import unittest
from unittest import mock

from tests.native_oracle_revision_helper import (
    assert_native_oracle_refused,
    native_oracle_matches_engine,
)

AVAILABLE = all(importlib.util.find_spec(m) for m in ("jax", "poke_engine", "pokezero_search"))
if AVAILABLE:
    import pokezero_search
    AVAILABLE = bool(getattr(pokezero_search, "CONDITIONED_ORACLE_ENABLED", False))


@unittest.skipUnless(AVAILABLE, "requires isolated conditioned-oracle native wheels and JAX")
class ConditionedResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import jax
        import jax.numpy as j
        import poke_engine
        from gpu_engine import baton, entry, future_state as f, items, secondary, transition as t
        from gpu_engine.state import empty_state
        cls.jax, cls.j, cls.engine, cls.f, cls.t = jax, j, poke_engine, f, t
        names = ["_none", "batonpass", "thunderbolt", "splash", "struggle", "bodyslam"]
        types = ["_none", "normal", "fighting", "flying", "poison", "ground", "rock", "bug", "ghost",
            "steel", "fire", "water", "grass", "electric", "psychic", "ice", "dragon", "dark"]
        cls.meta = {"vocabulary": {"moves": names, "types": types,
            "species": ["_none", "ditto"], "abilities": ["_none", "static"],
            "items": ["_none", "leftovers"]},
            "moves": [None] + [{"id": name, "source_type": "Electric" if name == "thunderbolt" else "Normal",
                "category": "Special" if name == "thunderbolt" else "Physical" if name == "bodyslam" else "Status",
                "flags": {"protect": 1, "contact": int(name == "bodyslam")}} for name in names[1:]]}
        cls.table = t.MoveTable(j.array([0, 0, 95, 0, 50, 85]), j.array([0, 1, 13, 1, 1, 1]),
            j.array([False, False, False, False, True, True]), j.full(6, 100),
            j.array([True, True, False, True, False, False]), j.zeros(6, j.int32),
            j.ones((18, 18), j.int32).at[13, 5].set(0).at[1, 8].set(0),
            j.ones((18, 18), j.int32).at[13, 12].set(2), j.array(4),
            baton=baton.from_metadata(cls.meta), entry=entry.from_metadata(cls.meta), items=items.from_metadata(cls.meta),
            secondary=secondary.from_metadata(cls.meta))
        cls.empty = staticmethod(empty_state)
        cls.step = staticmethod(jax.jit(t.step_with_chance))

    def fixture(self, replacing, secondary_roll, boundary=None, *, contact_roll=59, queued_move="thunderbolt", static_at=None, poison=True, queued_slot=0, hazard_layers=0, chain_poison=False, recipient_flying=False, hazard_chain=False, terminal_chain=False):
        j = self.j
        state = self.empty(1, seed=771)._replace(
            hp=j.full((1, 2, 6), 1000), max_hp=j.full((1, 2, 6), 1000),
            stats=j.full((1, 2, 6, 6), 200).at[..., 0].set(1000),
            species=j.ones((1, 2, 6), j.int32), level=j.full((1, 2, 6), 100),
            types=j.zeros((1, 2, 6, 2), j.int32).at[..., 0].set(1),
            moves=j.full((1, 2, 6, 4), 3), pp=j.full((1, 2, 6, 4), 10),
            done=j.array([False]))
        queued = 1 - replacing
        state = state._replace(
            stats=state.stats.at[:, replacing, :, 5].set(300)
                .at[:, replacing, 1, 5].set(200).at[:, queued, :, 5].set(101),
            moves=state.moves.at[:, replacing, 0, 0].set(1).at[:, queued, 0, queued_slot].set(self.meta["vocabulary"]["moves"].index(queued_move)),
            status=state.status.at[:, queued, 0].set(3 if poison else 0),
            hp=state.hp.at[:, replacing, 1].set(800),
            item=state.item.at[:, replacing, 1].set(1))
        draws = j.zeros((1, 2, 12), j.int32).at[:, :, 4].set(15).at[:, :, 5].set(7)
        chance = self.t.ChanceInputs(draws, j.full((1, 2), contact_roll),
            j.full((1, 2), secondary_roll), j.full((1, 2), 59),
            j.array([[0, 1]]), j.array([0]))
        if boundary == "terminal_poison":
            state = state._replace(hp=state.hp.at[:, queued, :].set(0).at[:, queued, 0].set(100))
        elif boundary == "post_residual_poison":
            state = state._replace(hp=state.hp.at[:, queued, 0].set(100))
        elif boundary in ("minimum_damage", "immunity"):
            state = state._replace(
                stats=state.stats.at[:, queued, 0, 3].set(1)
                    .at[:, replacing, 1, 4].set(30000),
                types=state.types.at[:, replacing, 1, 0].set(12 if boundary == "minimum_damage" else 5),
                item=state.item.at[:, replacing, 1].set(0))
            chance = chance._replace(draws=chance.draws.at[:, :, 5].set(0))
        if static_at is not None:
            state = state._replace(ability=state.ability.at[:, replacing, static_at].set(1))
        if boundary == "ghost_contact":
            state = state._replace(types=state.types.at[:, replacing, 1, 0].set(8))
        if queued_move == "splash":
            state = state._replace(stats=state.stats.at[:, queued, :, 5].set(501))
        if hazard_layers:
            damage=(0,125,166,250)[hazard_layers]
            state=state._replace(spikes=state.spikes.at[:,replacing].set(hazard_layers),
                hp=state.hp.at[:,replacing,1].set(damage),
                status=state.status.at[:,replacing,1].set(3 if chain_poison else 0))
            if hazard_chain:
                state=state._replace(hp=state.hp.at[:,replacing,2].set(damage).at[:,replacing,3].set(800),
                    stats=state.stats.at[:,replacing,2:4,5].set(200),
                    status=state.status.at[:,replacing,2].set(3 if chain_poison else 0),
                    item=state.item.at[:,replacing,2:4].set(1))
            if recipient_flying:
                state=state._replace(types=state.types.at[:,replacing,1,0].set(3))
            if terminal_chain:
                state=state._replace(hp=state.hp.at[:,replacing,2:].set(0).at[:,replacing,0].set(damage))
        state=state._replace(base_ability=state.ability,base_types=state.types)
        native = self.f.native_input_from_jax(state, 0, self.meta, module=self.engine)
        self.assertIsInstance(native, self.f.NativeInput, native)
        branches = self.engine.generate_instructions(native.state, "batonpass" if replacing == 0 else queued_move,
            queued_move if replacing == 0 else "batonpass")
        self.assertEqual(len(branches), 1)
        paused_native = native.state.apply_instructions(branches[0])
        initial_actions=j.array([[0,queued_slot] if replacing==0 else [queued_slot,0]])
        paused = self.step(state, initial_actions, self.table, chance).state
        self.assertTrue(bool(paused.pending_residual[0]))
        self.assertEqual(int(paused.pp[0, queued, 0, queued_slot]), 9 if queued_move == "splash" else 10)
        self.assertEqual(int(paused.hp[0, queued, 0]), int(state.hp[0, queued, 0]),
            "poison must not tick before replacement")
        # The general mapper must still refuse this unqualified domain.
        refused = self.f.native_input_from_jax(paused, 0, self.meta, module=self.engine)
        self.assertIsInstance(refused, self.f.Refused)
        self.assertIn("LIVE_SUSPENSION_INTERFACE", {g.code for g in refused.gaps})
        data = self.f._sample(paused, 0)
        capsule = {k: data[k] for k in ("pending_residual", "forced_switch", "baton_pass", "queued_actor",
            "queued_actions", "queued_stall", "residual_draws", "phazing_draws", "secondary_draws",
            "sleep_talk_draws", "replacement_count", "turn", "keys")}
        capsule.update(version=1, schema="pokezero.suspended-turn")
        return paused, paused_native, native.certificate, capsule, chance

    def test_full_successors_both_seats_saved_secondary_and_no_redraw(self):
        j = self.j
        for replacing in (0, 1):
            outcomes = []
            for roll in (9, 10):
                paused, native, certificate, capsule, chance = self.fixture(replacing, roll)
                before_native, before_capsule = native.to_string(), deepcopy(capsule)
                report = json.loads(pokezero_search.conditioned_resume(before_native, json.dumps(capsule), 1, [0, 1]))
                self.assertEqual(len(report["branches"]), 1, "no fresh secondary or damage mixture")
                branch = report["branches"][0]
                self.assertEqual(branch["percentage"], 100)
                # Ignored foe action is deliberately slot 3, not queued slot 0.
                actions = j.array([[4, 3] if replacing == 0 else [3, 4]])
                expected = None
                for new_roll in (0, 99):
                    new_chance = chance._replace(
                        draws=j.zeros_like(chance.draws).at[:, :, 4].set(0)
                            .at[:, :, 5].set(15).at[:, :, 6].set(new_roll),
                        secondary=j.full_like(chance.secondary, new_roll))
                    result = self.step(paused, actions, self.table, new_chance)
                    self.assertFalse(bool(result.invalid_actions[0]))
                    actual = self.f.canonical_jax_future(result.state, 0, self.meta, certificate=certificate)
                    self.assertIsInstance(actual, self.f.CanonicalFuture, actual)
                    oracle = self.f.canonical_native_future(branch["state"], certificate)
                    self.assertIsInstance(oracle, self.f.CanonicalFuture, oracle)
                    self.assertEqual(self.f.field_differences(actual.key, oracle.key), ())
                    if expected is not None:
                        for a, b in zip(self.jax.tree.leaves(expected), self.jax.tree.leaves(result.state)):
                            self.assertTrue(bool(j.array_equal(a, b)), "new ordinary draws changed resume")
                    expected = result.state
                    out_data = self.f._sample(result.state, 0)
                    for name in capsule.keys() - {"version", "schema"}:
                        self.assertEqual(json.loads(json.dumps(out_data[name])), branch["capsule"][name], name)
                outcomes.append(int(expected.status[0, replacing, 1]))
                self.assertEqual(int(expected.pp[0, 1-replacing, 0, 0]), 9)
                self.assertEqual(int(expected.hp[0, 1-replacing, 0]), 875, "exactly one poison tick")
                self.assertEqual(native.to_string(), before_native)
                self.assertEqual(capsule, before_capsule)
            self.assertEqual(outcomes, [1, 0], "saved 9/10 boundary must cause paralysis/no paralysis")

    def test_bad_capsules_and_unsupported_context_refuse_without_fallback(self):
        _, native, _, capsule, _ = self.fixture(0, 9)
        for mutation in (lambda c: c.update(secondary_draws=[100, 9]),
                         lambda c: c.update(queued_actions=[0, 3]),
                         lambda c: c.update(replacement_count=1),
                         lambda c: c.update(new_draws=[0, 0])):
            bad = deepcopy(capsule); mutation(bad)
            with self.assertRaises(ValueError):
                pokezero_search.conditioned_resume(native.to_string(), json.dumps(bad), 1, [0, 1])

    def test_terminal_poison_and_minimum_damage_full_successors(self):
        for replacing in (0, 1):
            for boundary in ("terminal_poison", "minimum_damage", "immunity"):
                with self.subTest(replacing=replacing, boundary=boundary):
                    paused, native, certificate, capsule, chance = self.fixture(replacing, 99, boundary)
                    actions = self.j.array([[4, 3] if replacing == 0 else [3, 4]])
                    expected = self.step(paused, actions, self.table, chance).state
                    report = json.loads(pokezero_search.conditioned_resume(
                        native.to_string(), json.dumps(capsule), 1, [0, 1]))
                    self.assertEqual(len(report["branches"]), 1)
                    branch = report["branches"][0]
                    actual = self.f.canonical_jax_future(expected, 0, self.meta, certificate=certificate)
                    oracle = self.f.canonical_native_future(branch["state"], certificate)
                    self.assertIsInstance(actual, self.f.CanonicalFuture, actual)
                    self.assertIsInstance(oracle, self.f.CanonicalFuture, oracle)
                    self.assertEqual(self.f.field_differences(actual, oracle), ())
                    out_data = self.f._sample(expected, 0)
                    for name in capsule.keys() - {"version", "schema"}:
                        self.assertEqual(json.loads(json.dumps(out_data[name])), branch["capsule"][name], name)
                    if boundary == "terminal_poison":
                        self.assertTrue(bool(expected.done[0]))
                        self.assertEqual(branch["capsule"]["forced_switch"], [False, False])
                    else:
                        self.assertEqual(int(expected.hp[0, replacing, 1]),
                            799 if boundary == "minimum_damage" else 800)

    def test_saved_static_and_target_secondary_coordinates_are_independent(self):
        for replacing in (0, 1):
            cases = [(r, s, 1, False, None) for r in (19, 20) for s in (29, 30)]
            cases += [(19, 29, None, False, None), (19, 29, 0, False, None),
                      (19, 29, 1, True, None), (19, 29, 1, False, "ghost_contact")]
            for contact, secondary, static_at, poison, boundary in cases:
                with self.subTest(replacing=replacing, contact=contact, secondary=secondary,
                                 static_at=static_at, poison=poison, boundary=boundary):
                    paused, native, certificate, capsule, chance = self.fixture(replacing, secondary,
                        boundary, contact_roll=contact, queued_move="bodyslam", static_at=static_at, poison=poison)
                    # Saved actor coordinate differs from the holder's, too.
                    queued = 1-replacing
                    capsule["phazing_draws"] = list(capsule["phazing_draws"])
                    capsule["phazing_draws"][replacing] = 59-contact
                    paused = paused._replace(phazing_draws=paused.phazing_draws.at[:, replacing].set(59-contact))
                    actions = self.j.array([[4,3] if replacing == 0 else [3,4]])
                    branches = json.loads(pokezero_search.conditioned_resume(native.to_string(),
                        json.dumps(capsule),1,[0,1]))["branches"]
                    self.assertEqual(len(branches),1)
                    branch = branches[0]
                    results = []
                    for fresh in (0,59):
                        new = chance._replace(phazing=self.j.full_like(chance.phazing,fresh),
                            secondary=self.j.full_like(chance.secondary,0 if fresh else 99),
                            draws=self.j.zeros_like(chance.draws).at[:,:,4].set(0).at[:,:,5].set(15))
                        expected = self.step(paused,actions,self.table,new).state
                        actual = self.f.canonical_jax_future(expected,0,self.meta,certificate=certificate)
                        oracle = self.f.canonical_native_future(branch["state"],certificate)
                        self.assertIsInstance(actual,self.f.CanonicalFuture,actual)
                        self.assertIsInstance(oracle,self.f.CanonicalFuture,oracle)
                        self.assertEqual(self.f.field_differences(actual,oracle),())
                        out = self.f._sample(expected,0)
                        for name in capsule.keys()-{"version","schema"}:
                            self.assertEqual(json.loads(json.dumps(out[name])),branch["capsule"][name],name)
                        self.assertEqual(int(expected.pp[0,queued,0,0]),9)
                        ghost = boundary == "ghost_contact"
                        self.assertEqual(int(expected.status[0,replacing,1]),int(secondary<30 and not ghost))
                        self.assertEqual(int(expected.status[0,queued,0]),3 if poison else int(contact<20 and static_at==1 and not ghost))
                        if ghost:self.assertEqual(int(expected.hp[0,replacing,1]),862)
                        results.append(expected)
                    for a,b in zip(self.jax.tree.leaves(results[0]),self.jax.tree.leaves(results[1])):
                        self.assertTrue(bool(self.j.array_equal(a,b)))

    def test_second_action_baton_runs_only_deferred_residual(self):
        for replacing in (0,1):
            paused,native,certificate,capsule,chance=self.fixture(replacing,9,queued_move="splash")
            self.assertEqual(int(paused.queued_actor[0]),-1)
            self.assertEqual(paused.queued_actions.tolist(),[[0,0]])
            before=native.to_string()
            branches=json.loads(pokezero_search.conditioned_resume(before,json.dumps(capsule),1,[0,1]))["branches"]
            self.assertEqual(len(branches),1)
            branch=branches[0]
            self.assertEqual(branch["percentage"],100)
            for ignored in (0,3):
                for fresh in (0,59):
                    actions=self.j.array([[4,ignored] if replacing==0 else [ignored,4]])
                    new=chance._replace(phazing=self.j.full_like(chance.phazing,fresh),
                        secondary=self.j.full_like(chance.secondary,fresh),
                        draws=self.j.zeros_like(chance.draws).at[:,:,4].set(0).at[:,:,5].set(15))
                    result=self.step(paused,actions,self.table,new)
                    self.assertFalse(bool(result.invalid_actions[0]))
                    actual=self.f.canonical_jax_future(result.state,0,self.meta,certificate=certificate)
                    oracle=self.f.canonical_native_future(branch["state"],certificate)
                    self.assertIsInstance(actual,self.f.CanonicalFuture,actual)
                    self.assertIsInstance(oracle,self.f.CanonicalFuture,oracle)
                    self.assertEqual(self.f.field_differences(actual,oracle),())
                    out=self.f._sample(result.state,0)
                    for name in capsule.keys()-{"version","schema"}:
                        self.assertEqual(json.loads(json.dumps(out[name])),branch["capsule"][name],name)
                    self.assertEqual(result.state.pp[0,1-replacing,0].tolist(),[9,10,10,10])
                    self.assertEqual(int(result.state.hp[0,1-replacing,0]),875)
                    self.assertEqual(int(result.state.hp[0,replacing,1]),862)
            self.assertEqual(native.to_string(),before)
            # Do not repair a contradictory parent by erasing its real saved move.
            _,first_native,_,first_capsule,_=self.fixture(replacing,9)
            first_capsule["queued_actor"]=-1
            with self.assertRaisesRegex(ValueError,"UNSUPPORTED_EMPTY_QUEUE_CONTEXT"):
                pokezero_search.conditioned_resume(first_native.to_string(),json.dumps(first_capsule),1,[0,1])

    def test_bridge_constructs_real_paused_state_and_complete_successor(self):
        from gpu_engine import conditioned_future as c
        for replacing in (0, 1):
            for move, contact, secondary, slot in (("thunderbolt",59,9,0), ("thunderbolt",59,10,3),
                    ("bodyslam",19,29,2), ("bodyslam",20,30,0), ("splash",59,9,0)):
                with self.subTest(replacing=replacing,move=move,contact=contact,secondary=secondary):
                    paused,native,certificate,capsule,chance=self.fixture(replacing,secondary,
                        queued_move=move,contact_roll=contact,static_at=1 if move=="bodyslam" else None,
                        poison=move!="bodyslam",queued_slot=slot)
                    before=self.f._sample(paused,0)
                    bound=c.suspended_input_from_jax(paused,0,self.meta,
                        certificate=certificate,module=self.engine)
                    if not native_oracle_matches_engine():
                        assert_native_oracle_refused(self,bound)
                        self.assertEqual(before,self.f._sample(paused,0))
                        continue
                    self.assertIsInstance(bound,c.SuspendedNativeInput,bound)
                    self.assertEqual(bound.raw_native,native.to_string())
                    self.assertEqual(bound.certificate.inactive_addresses,())
                    self.assertEqual(dict(bound.capsule),{k:before[k] for k in c.CAPSULE_FIELDS})
                    self.assertEqual(bound.certificate.static_native,certificate.static_native)
                    self.assertEqual(before,self.f._sample(paused,0))
                    branches=c.native_successors(bound,1,[0,1])
                    self.assertIsInstance(branches,tuple,branches)
                    self.assertEqual(len(branches),1)
                    self.assertEqual(branches[0][0],1)
                    actions=self.j.array([[4,3] if replacing==0 else [3,4]])
                    expected=self.step(paused,actions,self.table,chance).state
                    actual=c.canonical_resumed_jax(expected,0,self.meta,native_input=bound)
                    self.assertIsInstance(actual,self.f.CanonicalFuture,actual)
                    self.assertEqual(self.f.field_differences(actual,branches[0][1]),())

    def test_bridge_refuses_missing_provenance_gaps_and_unsupported_native_domain(self):
        from dataclasses import replace
        from gpu_engine import conditioned_future as c
        paused,_,certificate,_,_=self.fixture(0,9)
        for cert in (None,replace(certificate,static_native=())):
            value=c.suspended_input_from_jax(paused,0,self.meta,certificate=cert,module=self.engine)
            self.assertIsInstance(value,self.f.Refused,value)
        for state in (paused._replace(secondary_draws=paused.secondary_draws.at[:,1].set(100)),
                      paused._replace(wish_counter=paused.wish_counter.at[:,0].set(128))):
            value=c.suspended_input_from_jax(state,0,self.meta,certificate=certificate,module=self.engine)
            self.assertIsInstance(value,self.f.Refused,value)
        # Full construction preserves weather, but the native continuation
        # domain still refuses it before executing any transition.
        unsupported=paused._replace(weather=self.j.array([2]))
        bound=c.suspended_input_from_jax(unsupported,0,self.meta,certificate=certificate,module=self.engine)
        if not native_oracle_matches_engine():
            assert_native_oracle_refused(self,bound)
            for counter,amount in ((1,0),(0,150)):
                unsupported=paused._replace(wish_counter=paused.wish_counter.at[:,0].set(counter),
                    wish_amount=paused.wish_amount.at[:,0].set(amount))
                wish_bound=c.suspended_input_from_jax(unsupported,0,self.meta,
                    certificate=certificate,module=self.engine)
                assert_native_oracle_refused(self,wish_bound)
            bound=c.suspended_input_from_jax(paused,0,self.meta,certificate=certificate,module=self.engine)
            assert_native_oracle_refused(self,bound)
            with self.subTest(contract="saved Shed Skin cure bank"):
                missing=paused._asdict();del missing['shed_skin_draws']
                refused=c.suspended_input_from_jax(missing,0,self.meta,certificate=certificate,module=self.engine)
                self.assertIsInstance(refused,self.f.Refused,refused)
                self.assertIn('MISSING_SAVED_SHED_SKIN_BLOCK',repr(refused.gaps))
                self.assertEqual(c._saved_cure({'pending_residual':False}),(0,0))
            return
        self.assertIsInstance(bound,c.SuspendedNativeInput,bound)
        value=c.native_successors(bound,1,[0,1])
        self.assertIsInstance(value,self.f.Refused,value)
        self.assertIn("UNSUPPORTED_FIELD_CONTEXT",repr(value.gaps))
        # Explicit Wish history can now be represented without guessing, just
        # like weather above. Native execution still refuses this context.
        for counter,amount in ((1,0),(0,150)):
            unsupported=paused._replace(wish_counter=paused.wish_counter.at[:,0].set(counter),
                wish_amount=paused.wish_amount.at[:,0].set(amount))
            wish_bound=c.suspended_input_from_jax(unsupported,0,self.meta,
                certificate=certificate,module=self.engine)
            self.assertIsInstance(wish_bound,c.SuspendedNativeInput,wish_bound)
            value=c.native_successors(wish_bound,1,[0,1])
            self.assertIsInstance(value,self.f.Refused,value)
            self.assertIn("UNSUPPORTED_SIDE_CONTEXT",repr(value.gaps))
        # The general mapper still refuses, and no capsule can be rebound to
        # another JAX root by retaining its old correspondence certificate.
        bound=c.suspended_input_from_jax(paused,0,self.meta,certificate=certificate,module=self.engine)
        wrong=replace(bound,capsule=tuple((k, (99,99) if k=="secondary_draws" else v) for k,v in bound.capsule))
        self.assertIsInstance(c.native_successors(wrong,1,[0,1]),self.f.Refused)
        # The construction seal covers physical bytes and both provenance
        # certificates. Every mutation refuses before the native API is called.
        from types import SimpleNamespace
        calls=[]
        never=SimpleNamespace(CONDITIONED_ORACLE_ENABLED=True,
            conditioned_resume=lambda *args:calls.append(args))
        parts=bound.raw_native.split("/")
        hp_side=parts[0].split("=");hp_mon=hp_side[0].split(",");hp_mon[6]="999"
        hp_side[0]=",".join(hp_mon);hp_parts=list(parts);hp_parts[0]="=".join(hp_side)
        pp_side=parts[1].split("=");pp_mon=pp_side[0].split(",")
        pp_move=pp_mon[22].split(";");pp_move[2]="7";pp_mon[22]=";".join(pp_move)
        pp_side[0]=",".join(pp_mon);pp_parts=list(parts);pp_parts[1]="=".join(pp_side)
        mutations=(replace(bound,raw_native="/".join(hp_parts)),
            replace(bound,raw_native="/".join(pp_parts)),
            replace(bound,certificate=replace(bound.certificate,static_native=())),
            replace(bound,source_certificate=replace(bound.source_certificate,static_native=())))
        for changed in mutations:
            refused=c.native_successors(changed,1,[0,1],module=never)
            self.assertIsInstance(refused,self.f.Refused,refused)
            self.assertIn("SUSPENSION_BINDING_CHANGED",repr(refused.gaps))
            self.assertIsInstance(c.canonical_resumed_jax(paused,0,self.meta,native_input=changed),self.f.Refused)
        self.assertEqual(calls,[])

        with self.subTest(contract="saved Shed Skin cure bank"):
            self.assertIsInstance(bound,c.SuspendedNativeInput,bound)
            missing=paused._asdict();del missing['shed_skin_draws']
            refused=c.suspended_input_from_jax(missing,0,self.meta,certificate=certificate,module=self.engine)
            self.assertIsInstance(refused,self.f.Refused,refused)
            self.assertIn('MISSING_SAVED_SHED_SKIN_BLOCK',repr(refused.gaps))
            refused=c.canonical_resumed_jax(missing,0,self.meta,native_input=bound)
            self.assertIsInstance(refused,self.f.Refused,refused)
            self.assertIn('MISSING_SAVED_SHED_SKIN_BLOCK',repr(refused.gaps))
            explicit=c.canonical_resumed_jax(paused._replace(shed_skin_draws=self.j.zeros((1,2),self.j.int32)),
                0,self.meta,native_input=bound)
            self.assertIsInstance(explicit,c.ConditionedFuture,explicit)
            # Even a consistently sealed legacy input must refuse before native execution.
            raw=tuple((k,v) for k,v in bound.raw_jax if k!='shed_skin_draws')
            legacy=replace(bound,raw_jax=raw,certificate=replace(bound.certificate,input_fields=raw))
            legacy=replace(legacy,integrity_sha256=c._binding_digest(legacy.raw_native,raw,
                legacy.capsule,legacy.certificate,legacy.source_certificate))
            refused=c.native_successors(legacy,1,[0,1],module=never)
            self.assertIsInstance(refused,self.f.Refused,refused)
            self.assertIn('MISSING_SAVED_SHED_SKIN_BLOCK',repr(refused.gaps))
            self.assertEqual(calls,[])
            self.assertEqual(c._saved_cure({'pending_residual':False}),(0,0))

        # A later unsupported positive branch invalidates the entire result;
        # an earlier supported prefix must never escape as a partial law.
        from types import SimpleNamespace
        payload=json.loads(pokezero_search.conditioned_resume(bound.raw_native,
            json.dumps(dict(bound.capsule,version=1,schema="pokezero.suspended-turn")),1,[0,1]))
        good=payload["branches"][0];good["percentage"]=50
        bad=deepcopy(good);bad["capsule"]["pending_residual"]=True
        payload["branches"]=[good,bad]
        mocked=SimpleNamespace(CONDITIONED_ORACLE_ENABLED=True,
            conditioned_resume=lambda *args:json.dumps(payload))
        refused=c.native_successors(bound,1,[0,1],module=mocked)
        self.assertIsInstance(refused,self.f.Refused,refused)
        self.assertEqual(refused.gaps[0].code,"UNSUPPORTED_POSITIVE_SUCCESSOR")
        self.assertEqual(dict(refused.raw_actions),dict(replacement_index=1,entry_ties=(0,1)))
        self.assertIn("offending_successor",refused.gaps[0].detail)

    def test_spikes_chain_cancels_move_keeps_chance_and_residual_waits(self):
        from gpu_engine import conditioned_future as c
        for replacing in (0,1):
            for layers in (1,2,3):
                for move in ("thunderbolt","bodyslam","splash"):
                    for poisoned in (False,True):
                        with self.subTest(replacing=replacing,layers=layers,move=move,poisoned=poisoned):
                            paused,native,certificate,capsule,chance=self.fixture(replacing,9,
                                queued_move=move,static_at=1,contact_roll=0,
                                hazard_layers=layers,hazard_chain=True,chain_poison=poisoned)
                            bound=c.suspended_input_from_jax(paused,0,self.meta,certificate=certificate,module=self.engine)
                            oracle_ok=native_oracle_matches_engine()
                            if oracle_ok:
                                self.assertIsInstance(bound,c.SuspendedNativeInput,bound)
                            else:
                                assert_native_oracle_refused(self,bound)
                            for count,target in enumerate((1,2,3),1):
                                actions=self.j.array([[target+3,3] if replacing==0 else [3,target+3]])
                                result=self.step(paused,actions,self.table,chance).state
                                if oracle_ok:
                                    branches=c.native_successors(bound,target,[0,1])
                                    self.assertIsInstance(branches,tuple,branches)
                                    self.assertEqual(len(branches),1)
                                    self.assertEqual(branches[0][0],1)
                                    actual=c.canonical_resumed_jax(result,0,self.meta,native_input=bound)
                                    self.assertIsInstance(actual,self.f.CanonicalFuture,actual)
                                    self.assertEqual(self.f.field_differences(actual,branches[0][1]),())
                                self.assertEqual(int(result.pp[0,1-replacing,0,0]),9 if move=="splash" else 10)
                                self.assertEqual(int(result.queued_actor[0]),-1)
                                self.assertEqual(int(result.hp[0,1-replacing,0]),1000 if count<3 else 875)
                                self.assertEqual(result.keys.tolist(),paused.keys.tolist())
                                self.assertEqual(int(result.turn[0]),int(paused.turn[0]))
                                self.assertEqual(bool(result.pending_residual[0]),count<3)
                                if count<3:
                                    self.assertEqual(int(result.replacement_count[0]),count)
                                    for field in ("residual_draws","phazing_draws","secondary_draws","sleep_talk_draws"):
                                        self.assertEqual(getattr(result,field).tolist(),getattr(paused,field).tolist())
                                    if oracle_ok:
                                        # The actual native successor is retained and sealed;
                                        # constructing a neutralized pending clone is forbidden.
                                        bound=c.suspended_input_from_jax(result,0,self.meta,certificate=certificate,
                                            module=self.engine,native_successor=branches[0][1])
                                        self.assertIsInstance(bound,c.SuspendedNativeInput,bound)
                                        self.assertEqual(bound.raw_native,branches[0][1].raw_native)
                                    else:
                                        bound=c.suspended_input_from_jax(result,0,self.meta,certificate=certificate,
                                            module=self.engine)
                                        assert_native_oracle_refused(self,bound)
                                paused=result

    def test_spikes_survival_immunity_and_terminal_exhaustion_controls(self):
        from gpu_engine import conditioned_future as c
        for replacing in (0,1):
            for layers in (1,2,3):
                for control in ("one_hp","flying","terminal"):
                    with self.subTest(replacing=replacing,layers=layers,control=control):
                        paused,native,certificate,_,chance=self.fixture(replacing,9,
                            queued_move="bodyslam" if control=="flying" else "thunderbolt",
                            static_at=1,contact_roll=0,poison=control!="flying",
                            hazard_layers=layers,recipient_flying=control=="flying",
                            terminal_chain=control=="terminal")
                        if control=="one_hp":
                            # Survive Spikes at precisely one HP; Ground immunity
                            # keeps the queued Thunderbolt from obscuring it.
                            paused=paused._replace(hp=paused.hp.at[:,replacing,1].add(1),
                                types=paused.types.at[:,replacing,1,0].set(5))
                            # This authored root's retained original base type
                            # is normal; current Ground typing is represented
                            # separately by both constructors, without erasure.
                        bound=c.suspended_input_from_jax(paused,0,self.meta,certificate=certificate,module=self.engine)
                        oracle_ok=native_oracle_matches_engine()
                        if oracle_ok:
                            self.assertIsInstance(bound,c.SuspendedNativeInput,bound)
                        else:
                            assert_native_oracle_refused(self,bound)
                        for target in ((1,0) if control=="terminal" else (1,)):
                            bench=[p for p in range(6) if p!=int(paused.active[0,replacing])]
                            action=4+bench.index(target)
                            actions=self.j.array([[action,3] if replacing==0 else [3,action]])
                            result=self.step(paused,actions,self.table,chance).state
                            if oracle_ok:
                                branches=c.native_successors(bound,target,[1,0])
                                self.assertIsInstance(branches,tuple,branches)
                                self.assertEqual(len(branches),1)
                                actual=c.canonical_resumed_jax(result,0,self.meta,native_input=bound)
                                self.assertIsInstance(actual,self.f.CanonicalFuture,actual)
                                self.assertEqual(self.f.field_differences(actual,branches[0][1]),())
                            if control=="terminal":
                                self.assertEqual(int(result.pp[0,1-replacing,0,0]),10)
                                self.assertEqual(int(result.hp[0,1-replacing,0]),1000)
                                self.assertEqual(bool(result.pending_residual[0]),target==1)
                                if target==1:
                                    if oracle_ok:
                                        bound=c.suspended_input_from_jax(result,0,self.meta,certificate=certificate,
                                            module=self.engine,native_successor=branches[0][1])
                                        self.assertIsInstance(bound,c.SuspendedNativeInput,bound)
                                    else:
                                        bound=c.suspended_input_from_jax(result,0,self.meta,certificate=certificate,
                                            module=self.engine)
                                        assert_native_oracle_refused(self,bound)
                                else:
                                    self.assertTrue(bool(result.done[0]))
                                    self.assertEqual(int(result.winner[0]),1-replacing)
                            else:
                                self.assertFalse(bool(result.pending_residual[0]))
                                self.assertEqual(int(result.pp[0,1-replacing,0,0]),9)
                                if control=="one_hp":self.assertEqual(int(result.hp[0,replacing,1]),63)
                                else:
                                    self.assertEqual(int(result.status[0,replacing,1]),1)
                                    self.assertEqual(int(result.status[0,1-replacing,0]),1)
                            paused=result

    def test_queued_attack_ko_spends_pp_once_then_residual_replacement(self):
        from dataclasses import replace
        from gpu_engine import conditioned_future as c
        for replacing in (0,1):
            for layers in (0,1):
                with self.subTest(replacing=replacing,layers=layers):
                    paused,_,certificate,_,chance=self.fixture(replacing,99,hazard_layers=layers)
                    paused=paused._replace(hp=paused.hp.at[:,replacing,1].set(1+(125 if layers else 0)))
                    bound=c.suspended_input_from_jax(paused,0,self.meta,certificate=certificate,module=self.engine)
                    oracle_ok=native_oracle_matches_engine()
                    if oracle_ok:
                        self.assertIsInstance(bound,c.SuspendedNativeInput,bound)
                    else:
                        assert_native_oracle_refused(self,bound)
                    for target in (1,2):
                        actions=self.j.array([[target+3,3] if replacing==0 else [3,target+3]])
                        result=self.step(paused,actions,self.table,chance).state
                        if oracle_ok:
                            branches=c.native_successors(bound,target,[0,1])
                            self.assertIsInstance(branches,tuple,branches)
                            actual=c.canonical_resumed_jax(result,0,self.meta,native_input=bound)
                            self.assertEqual(self.f.field_differences(actual,branches[0][1]),())
                        self.assertEqual(int(result.pp[0,1-replacing,0,0]),9)
                        self.assertEqual(int(result.hp[0,1-replacing,0]),1000 if target==1 else 875)
                        self.assertEqual(bool(result.pending_residual[0]),target==1)
                        if target==1:
                            self.assertEqual(int(result.replacement_count[0]),1)
                            self.assertEqual(int(result.queued_actor[0]),-1)
                            if oracle_ok:
                                # A native carry mismatch cannot be overwritten by JAX
                                # while binding an otherwise identical physical wire.
                                bad=replace(branches[0][1],capsule=tuple((k,(123,456) if k=="keys" else v)
                                    for k,v in branches[0][1].capsule))
                                self.assertIsInstance(c.suspended_input_from_jax(result,0,self.meta,
                                    certificate=certificate,module=self.engine,native_successor=bad),self.f.Refused)
                                bound=c.suspended_input_from_jax(result,0,self.meta,certificate=certificate,
                                    module=self.engine,native_successor=branches[0][1])
                                self.assertIsInstance(bound,c.SuspendedNativeInput,bound)
                                self.assertEqual(bound.capsule,branches[0][1].capsule)
                            else:
                                bound=c.suspended_input_from_jax(result,0,self.meta,certificate=certificate,
                                    module=self.engine)
                                assert_native_oracle_refused(self,bound)
                        paused=result

    def test_post_residual_faint_is_a_request_without_deferred_carry(self):
        from gpu_engine import conditioned_future as c
        for replacing in (0,1):
            paused,_,certificate,_,chance=self.fixture(replacing,99,"post_residual_poison")
            bound=c.suspended_input_from_jax(paused,0,self.meta,certificate=certificate,module=self.engine)
            if not native_oracle_matches_engine():
                assert_native_oracle_refused(self,bound)
                result=self.step(paused,self.j.array([[4,3] if replacing==0 else [3,4]]),self.table,chance).state
                self.assertFalse(bool(result.pending_residual[0]))
                self.assertTrue(bool(result.forced_switch[0,1-replacing]))
                self.assertFalse(bool(result.done[0]))
                continue
            self.assertIsInstance(bound,c.SuspendedNativeInput,bound)
            branches=c.native_successors(bound,1,[0,1])
            self.assertIsInstance(branches,tuple,branches)
            result=self.step(paused,self.j.array([[4,3] if replacing==0 else [3,4]]),self.table,chance).state
            actual=c.canonical_resumed_jax(result,0,self.meta,native_input=bound)
            self.assertEqual(self.f.field_differences(actual,branches[0][1]),())
            self.assertFalse(bool(result.pending_residual[0]))
            self.assertTrue(bool(result.forced_switch[0,1-replacing]))
            self.assertFalse(bool(result.done[0]))
            self.assertFalse(any(dict(branches[0][1].capsule)["residual_draws"][0]))
            self.assertIsInstance(c.suspended_input_from_jax(result,0,self.meta,certificate=certificate,
                module=self.engine,native_successor=branches[0][1]),self.f.Refused)

    def test_conditional_law_enumerates_four_native_cases_and_complete_unit_mass(self):
        from types import SimpleNamespace
        from gpu_engine import conditional_law as law, fidelity_panel as panel
        for replacing in (0,1):
            for move,hazard in (("thunderbolt",0),("splash",0),("bodyslam",1)):
                with self.subTest(replacing=replacing,move=move,hazard=hazard):
                    paused,_,certificate,_,_=self.fixture(replacing,9,queued_move=move,hazard_layers=hazard)
                    actions=(4,3) if replacing==0 else (3,4)
                    calls=[]
                    def counted(*args):
                        calls.append(args)
                        return pokezero_search.conditioned_resume(*args)
                    native=SimpleNamespace(CONDITIONED_ORACLE_ENABLED=True,conditioned_resume=counted)
                    plan=law.plan_for_suspension(paused,0,actions,self.table,self.meta,
                        certificate=certificate,cap=4,native_module=self.engine,search_module=native)
                    if not native_oracle_matches_engine():
                        assert_native_oracle_refused(self,plan)
                        self.assertEqual(calls,[])
                        continue
                    self.assertIsInstance(plan,law.ConditionalConsumerPlan,plan)
                    self.assertEqual(plan.cardinality,4)
                    self.assertEqual(len(calls),4)
                    self.assertEqual({tuple(call[3]) for call in calls},{(0,0),(0,1),(1,0),(1,1)})
                    self.assertEqual(len(plan.native_evidence()),4)
                    execute=panel.JaxCaseExecutor(paused,actions,self.table,plan,batch_size=4)
                    result=panel.compare_slot(plan,execute,plan.native_results,batch_size=4,
                        mass_tolerance=1e-6,probability_tolerance=1e-6)
                    self.assertEqual(result["status"],"AGREE",result)
                    self.assertEqual(result["exact_cases"],4)
                    self.assertEqual(len(result["outcomes"]),1)
                    self.assertEqual(result["outcomes"][0]["jax_probability"],"1")
                    self.assertEqual(result["native_mass"],1)
                    self.assertEqual(len(calls),4,"cached native cases must not execute again")

    def test_conditional_law_cap_and_fourth_native_refusal_never_execute_jax(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from gpu_engine import conditional_law as law, fidelity_panel as panel
        paused,_,certificate,_,_=self.fixture(0,9)
        calls=[]
        def forbidden(*args):
            self.fail("engine ran before the fixed-case cap was admitted")
        no_native=SimpleNamespace(CONDITIONED_ORACLE_ENABLED=True,conditioned_resume=forbidden)
        with patch.object(self.t,'action_mask',forbidden):
            small=law.plan_for_suspension(paused,0,(4,3),self.table,self.meta,
                certificate=certificate,cap=3,native_module=no_native,search_module=no_native)
        self.assertIsInstance(small,self.f.Refused,small)
        self.assertEqual(small.gaps[0].code,"CHANCE_CARDINALITY_CAP")
        def fourth(*args):
            calls.append(args)
            if len(calls)==4:raise ValueError("AUTHORED_LAST_CASE_REFUSAL")
            return pokezero_search.conditioned_resume(*args)
        native=SimpleNamespace(CONDITIONED_ORACLE_ENABLED=True,conditioned_resume=fourth)
        with patch.object(self.t,'step_with_chance',forbidden):
            refusal=law.plan_for_suspension(paused,0,(4,3),self.table,self.meta,
                certificate=certificate,cap=4,native_module=self.engine,search_module=native)
            result=panel.compare_slot(refusal,forbidden,forbidden,batch_size=4,
                mass_tolerance=1e-6,probability_tolerance=1e-6)
        if not native_oracle_matches_engine():
            assert_native_oracle_refused(self,refusal)
            self.assertEqual(calls,[])
            self.assertEqual(result['status'],'UNKNOWN')
            self.assertEqual(result['unknown_mass'],'1')
            self.assertNotIn('outcomes',result)
            return
        self.assertEqual(len(calls),4)
        self.assertIsInstance(refusal,self.f.Refused,refusal)
        evidence=json.loads(refusal.gaps[0].detail)
        self.assertEqual(evidence['completed_native_cases'],3)
        self.assertEqual(len(evidence['native_case_evidence']),3)
        self.assertEqual(result['status'],'UNKNOWN')
        self.assertEqual(result['unknown_mass'],'1')
        self.assertNotIn('outcomes',result)

    def test_conditional_law_binding_checks_root_actions_table_and_provenance(self):
        from dataclasses import replace
        from gpu_engine import conditional_law as law, fidelity_panel as panel
        paused,_,certificate,_,_=self.fixture(0,9)
        if not native_oracle_matches_engine():
            with mock.patch('gpu_engine.conditioned_future.native_successors',
                    side_effect=AssertionError('native_successors reached after revision refusal')), \
                 mock.patch('gpu_engine.fidelity_panel.compare_slot',
                    side_effect=AssertionError('compare_slot reached after revision refusal')):
                plan=law.plan_for_suspension(paused,0,(4,3),self.table,self.meta,
                    certificate=certificate,cap=4,native_module=self.engine)
            assert_native_oracle_refused(self,plan)
            invalid=law.plan_for_suspension(paused,0,(0,3),self.table,self.meta,
                certificate=certificate,cap=4,native_module=self.engine)
            self.assertIsInstance(invalid,self.f.Refused,invalid)
            self.assertEqual(invalid.gaps[0].code,'ILLEGAL_REPLACEMENT_REQUEST')
            return
        plan=law.plan_for_suspension(paused,0,(4,3),self.table,self.meta,
            certificate=certificate,cap=4,native_module=self.engine)
        self.assertIsInstance(plan,law.ConditionalConsumerPlan,plan)
        changed=paused._replace(hp=paused.hp.at[:,0,1].add(1))
        with self.assertRaisesRegex(ValueError,"root differs"):
            panel.JaxCaseExecutor(changed,(4,3),self.table,plan,batch_size=4)
        with self.assertRaisesRegex(ValueError,"actions differ"):
            panel.JaxCaseExecutor(paused,(4,0),self.table,plan,batch_size=4)
        changed_table=self.table._replace(power=self.table.power.at[2].set(0))
        with self.assertRaisesRegex(ValueError,"table differs"):
            panel.JaxCaseExecutor(paused,(4,3),changed_table,plan,batch_size=4)
        mutated=replace(plan,native_input=replace(plan.native_input,
            source_certificate=replace(certificate,static_native=())))
        with self.assertRaises(panel.WholeSlotUnknown):
            mutated.native_results()
        invalid=law.plan_for_suspension(paused,0,(0,3),self.table,self.meta,
            certificate=certificate,cap=4,native_module=self.engine)
        self.assertIsInstance(invalid,self.f.Refused,invalid)
        self.assertEqual(invalid.gaps[0].code,'ILLEGAL_REPLACEMENT_REQUEST')

    def test_changed_deterministic_table_is_compared_and_reported_as_divergent(self):
        from gpu_engine import conditional_law as law, fidelity_panel as panel
        paused,_,certificate,_,_=self.fixture(0,99)
        changed_table=self.table._replace(power=self.table.power.at[2].set(0))
        if not native_oracle_matches_engine():
            with mock.patch('gpu_engine.conditioned_future.native_successors',
                    side_effect=AssertionError('native_successors reached after revision refusal')), \
                 mock.patch('gpu_engine.fidelity_panel.compare_slot',
                    side_effect=AssertionError('compare_slot reached after revision refusal')):
                plan=law.plan_for_suspension(paused,0,(4,3),changed_table,self.meta,
                    certificate=certificate,cap=4,native_module=self.engine)
            assert_native_oracle_refused(self,plan)
            return
        plan=law.plan_for_suspension(paused,0,(4,3),changed_table,self.meta,
            certificate=certificate,cap=4,native_module=self.engine)
        self.assertIsInstance(plan,law.ConditionalConsumerPlan,plan)
        execute=panel.JaxCaseExecutor(paused,(4,3),changed_table,plan,batch_size=4)
        result=panel.compare_slot(plan,execute,plan.native_results,batch_size=4,
            mass_tolerance=1e-6,probability_tolerance=1e-6)
        self.assertEqual(result['status'],'DIVERGE',result)
        self.assertEqual(result['identified_mass'],'1')
        self.assertFalse(result['support_equal'])

    def test_conditional_law_missing_source_and_implicit_sample_refuse_before_engines(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from gpu_engine import conditional_law as law
        paused,_,certificate,_,_=self.fixture(0,99)
        def forbidden(*args):self.fail('engine executed after source/sample admission refusal')
        native=SimpleNamespace(CONDITIONED_ORACLE_ENABLED=True,conditioned_resume=forbidden)
        with patch.object(self.t,'action_mask',forbidden):
            value=law.plan_for_suspension(paused,None,(4,3),self.table,self.meta,
                certificate=certificate,cap=4,native_module=native,search_module=native)
            self.assertIsInstance(value,self.f.Refused,value)
            self.assertEqual(value.gaps[0].code,'INVALID_EXPLICIT_SAMPLE_INDEX')
            with patch.object(law,'_source_certificate',side_effect=FileNotFoundError('authored missing source')):
                value=law.plan_for_suspension(paused,0,(4,3),self.table,self.meta,
                    certificate=certificate,cap=4,native_module=native,search_module=native)
                self.assertIsInstance(value,self.f.Refused,value)
                self.assertEqual(value.gaps[0].code,'CONSUMER_SOURCE_REFUSED')


if __name__ == "__main__":
    unittest.main()
