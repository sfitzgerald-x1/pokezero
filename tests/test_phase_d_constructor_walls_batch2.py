"""Focused exactness controls for the second bounded constructor batch: a live public retype and Pressure's PP floor."""
from dataclasses import replace
from types import SimpleNamespace as NS
import random
import unittest
import numpy as np
from gpu_engine import phase_d_protocol_world as protocol, state, v5_hypothetical_state as mapping
from pokezero.dex import load_showdown_dex_cached
from _showdown_root import showdown_root
import test_gpu_engine_v5_public_world as mapping_tests


class LiveTypesTests(unittest.TestCase):
    def test_opt_in_preserves_original_base_and_default_refusal(self):
        spec, metadata = mapping_tests.TypedMappingTests().fixture()
        dex = load_showdown_dex_cached(showdown_root())
        for base in (None, ('normal',)):
            changed = replace(spec, side_one=replace(spec.side_one,pokemon=(replace(spec.side_one.pokemon[0],types=('ice',),base_types=base),)))
            args = dict(metadata=metadata,dex=dex,seed=1,turn=1,active_turns=(0,0),happiness=((7,),(255,)))
            refused = mapping.map_spec(changed,**args)
            self.assertIsNone(refused.state)
            self.assertIn('changed-types-base-unavailable' if base is None else 'transformed-types:0:0',refused.refusals)
            admitted = mapping.map_spec(changed,**args,live_types=True)
            self.assertFalse(admitted.refusals)
            self.assertEqual(admitted.state.types[0,0,0].tolist(),[2,0])
            self.assertEqual(admitted.state.base_types[0,0,0].tolist(),[1,0])
            # The protocol route builds its worlds on the host (HOST_WORLDS); the mapping is the same there.
            host = mapping.map_spec(changed,**args,live_types=True,arrays=lambda:protocol._host_arrays(1,None))
            self.assertFalse(host.refusals)
            for name in ('types','base_types'):
                np.testing.assert_array_equal(np.asarray(getattr(host.state,name)),np.asarray(getattr(admitted.state,name)))
            forged = replace(changed,side_one=replace(changed.side_one,pokemon=(replace(changed.side_one.pokemon[0],base_types=('ice',)),)))
            self.assertIn('base-types-differ-original-species',mapping.map_spec(forged,**args,live_types=True).refusals)
            # Without a dex there is no original base to keep: the opt-in does not admit it.
            self.assertIsNone(mapping.map_spec(changed,**dict(args,dex=None),live_types=True).state)


class OriginalRouteRetypeTests(unittest.TestCase):
    """The live-type opt-in belongs to the protocol route. phase_d_search.Search calls from_b2 without protocol_facts and
    its materializer writes species types, so that route keeps the refusal of a live public retype.

    Guard-level only: the forced overridden flag has no type categories behind it, so this shows which route from_b2
    refuses, not a materialized world (the retained Kecleon and Castform fixtures cover that)."""
    def test_from_b2_refuses_live_retype_only_without_protocol_facts(self):
        from unittest.mock import patch
        from gpu_engine import phase_d_live_worlds as live, public_context
        from pokezero.v5_contract import DecisionAddress
        from test_phase_d_device_worlds import WorldsTests
        WorldsTests.setUpClass();helper=WorldsTests()
        copy=public_context.observation_boundary_copy
        facts=dict(replacement=None,fresh_substitutes={},substitute_origins={},wish_set_turns={},turn=1)
        for owner in (0,1):
            adapter=helper.adapter(owner);packet=helper.request(owner)
            def call(**kw):
                return live.from_b2(adapter,packet,helper.source,helper.metadata,address=DecisionAddress(1,0,owner),**kw)
            self.assertIsNotNone(call());self.assertIsNotNone(call(defer_sleep=True,protocol_facts=facts))
            for side in (owner,1-owner):  # our retyped active (Forecast) and theirs (Color Change)
                def retyped(*args,**kwargs):
                    ctx,beliefs,ok=copy(*args,**kwargs)
                    return ctx._replace(types=ctx.types._replace(overridden=ctx.types.overridden.at[0,side].set(True))),beliefs,ok
                with self.subTest(owner=owner,side=side),patch.object(public_context,'observation_boundary_copy',side_effect=retyped):
                    with self.assertRaisesRegex(live.Refusal,'PUBLIC_LIVE_RETYPE_NOT_MATERIALIZED'):call()
                    self.assertIsNotNone(call(defer_sleep=True,protocol_facts=facts))


class PressureTests(unittest.TestCase):
    METADATA = {'vocabulary':{'species':['_none','luvdisc'],'moves':['_none','surf','tackle']}}

    def carry(self,charge,pressure,lines=(),*,transformed=False):
        physical=state.empty_state(1)
        physical=physical._replace(moves=physical.moves.at[0,1,0,0].set(1),pp=physical.pp.at[0,1,0,0].set(24),max_hp=physical.max_hp.at[0,1,0].set(100))
        if transformed:
            # Transformed: the slot holds the copy (Tackle at 5 PP), the original Surf and its 24 PP are the saved ledger.
            physical=physical._replace(transformed=physical.transformed.at[0,1].set(True),active=physical.active.at[0,1].set(0),
                moves=physical.moves.at[0,1,0,0].set(2),pp=physical.pp.at[0,1,0,0].set(5),
                transform_moves=physical.transform_moves.at[0,1,0].set(1),transform_pp=physical.transform_pp.at[0,1,0].set(24))
        view={'present':np.array([[1,0,0,0,0,0]]),'species':np.array([[1,0,0,0,0,0]]),
              'hp_percent':np.array([[100,0,0,0,0,0]]),'revealed_moves':np.zeros((1,6,4),int),
              'move_pp_used':np.zeros((1,6,4),int),'mon_features':{'stall_counter':np.zeros((1,6))}}
        view['revealed_moves'][0,0,0]=1;view['move_pp_used'][0,0,0]=charge
        checks=[]
        result=protocol._carry_public_foe(physical,NS(view=view),self.METADATA,NS(party_species={'p2':('luvdisc',)}),1,
            random.Random(1),checks,pressure=pressure,leppa=protocol._leppa_side(lines,1))
        return result,checks

    def test_exactly_one_extra_charge_requires_pressure_and_no_consumed_leppa(self):
        result,checks=self.carry(25,True)
        self.assertFalse(result[3]);self.assertEqual(int(result[0].pp[0,1,0,0]),0)
        self.assertTrue(any(x.get('pressure_floor') for x in checks))
        for charge,pressure,lines in ((26,True,()),(25,False,()),
            (25,True,('|-activate|p2a: Luvdisc|item: Leppa Berry|Surf|[consumed]',)),
            (25,True,('|-enditem|p2a: Luvdisc|Leppa Berry|[eat]',))):
            with self.subTest(charge=charge,pressure=pressure,lines=lines):
                result,checks=self.carry(charge,pressure,lines)
                self.assertIn('public-opponent-PP-charge-exceeds-source-max',result[3])
                self.assertFalse(any(x.get('pressure_floor') for x in checks))
        # A Leppa Berry shown (|-item|) but never eaten restored nothing.
        result,_=self.carry(25,True,('|-item|p2a: Luvdisc|Leppa Berry',))
        self.assertFalse(result[3])
        # An ordinary charge within the ledger is unchanged by the floor.
        result,checks=self.carry(10,True)
        self.assertFalse(result[3]);self.assertEqual(int(result[0].pp[0,1,0,0]),14)
        self.assertFalse(any(x.get('pressure_floor') for x in checks))

    def test_transformed_foe_floors_its_saved_original_ledger(self):
        result,checks=self.carry(25,True,transformed=True)
        self.assertFalse(result[3]);self.assertTrue(any(x.get('pressure_floor') for x in checks))
        self.assertEqual(int(result[0].transform_pp[0,1,0]),0)
        self.assertEqual(int(result[0].pp[0,1,0,0]),5)   # the copy's PP is not the charged ledger
        for charge,pressure in ((26,True),(25,False)):
            with self.subTest(charge=charge,pressure=pressure):
                result,_=self.carry(charge,pressure,transformed=True)
                self.assertIn('public-opponent-PP-charge-exceeds-source-max',result[3])


if __name__ == '__main__': unittest.main()
