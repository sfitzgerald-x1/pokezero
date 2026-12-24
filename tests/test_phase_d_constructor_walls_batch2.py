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
            args = dict(metadata=metadata,dex=dex,seed=1,turn=1,active_turns=(0,0),happiness=((7,),(255,)),party_order=(tuple(range(6)),)*2)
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
            # A base that is not the dex row refuses under the opt-in: equal to the live type, or a third type (which only the
            # opt-in lets past the spec pre-check).
            for forged_base in (('ice',),('fire',)):
                forged = replace(changed,side_one=replace(changed.side_one,pokemon=(replace(changed.side_one.pokemon[0],base_types=forged_base),)))
                self.assertIn('base-types-differ-original-species',mapping.map_spec(forged,**args,live_types=True).refusals)
            forged = replace(changed,side_one=replace(changed.side_one,pokemon=(replace(changed.side_one.pokemon[0],base_types=('fire',)),)))
            self.assertIn('transformed-types:0:0',mapping.map_spec(forged,**args).refusals)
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


class RetypeRouteRuleTests(unittest.TestCase):
    """live_retype_unmaterialized: the original route refuses every retype; the protocol route only a side whose active is
    both transformed and retyped (a Color Change after the copy)."""
    def context(self,retyped,transformed=(),active=(0,0)):
        flags=np.zeros((1,2,6),bool)
        for side,slot in transformed:flags[0,side,slot]=True
        return NS(types=NS(overridden=np.array([retyped],bool)),abilities=NS(transformed=flags)),NS(active=np.array([active],np.int32))

    def test_routes(self):
        from gpu_engine.phase_d_live_worlds import live_retype_unmaterialized as rule
        for retyped,transformed,active,original,protocol_route in (
                ((False,False),(),(0,0),False,False),
                ((True,False),(),(0,0),True,False),
                ((False,True),(),(2,3),True,False),
                ((False,True),((1,3),),(2,3),True,True),     # the retyped side's active is transformed
                ((False,True),((1,0),),(2,3),True,False),    # a benched slot's flag is not the active's
                ((True,False),((1,3),),(2,3),True,False),    # transformed and retyped on different sides
                ((False,True),((1,3),),(2,-1),True,False)):  # no public active on the retyped side
            ctx,mons=self.context(retyped,transformed,active)
            with self.subTest(retyped=retyped,transformed=transformed,active=active):
                self.assertIs(rule(ctx,mons,protocol=False),original)
                self.assertIs(rule(ctx,mons,protocol=True),protocol_route)


class OwnLiveTypesTests(unittest.TestCase):
    """The own update keeps our active's live type (the mapper's) over B2's species types only when the bases agree."""
    def physical(self,types,base):
        t=np.zeros((1,2,6,2),np.int32);b=np.zeros((1,2,6,2),np.int32)
        t[0,0,1]=types;b[0,0,1]=base
        return NS(types=t,base_types=b)

    def own(self,types,base):
        t=np.zeros((6,2),np.int32);b=np.zeros((6,2),np.int32)
        t[1]=types;b[1]=base
        return {'active':np.int32(1),'types':t,'base_types':b}

    def test_live_type_kept_only_over_an_agreeing_base(self):
        own=self.own([1,0],[1,0]);before=own['types'].copy()
        out=protocol._own_live_types(own,self.physical([2,0],[1,0]),0)
        self.assertEqual(out['types'][1].tolist(),[2,0])
        np.testing.assert_array_equal(own['types'],before)   # the detached root's array is not written
        self.assertIs(out['base_types'],own['base_types'])
        for physical in (self.physical([2,0],[3,0]),self.physical([1,0],[1,0])):   # bases differ; no retype
            with self.subTest(physical=physical):self.assertIs(protocol._own_live_types(own,physical,0),own)


class OwnPressureTests(unittest.TestCase):
    def test_base_or_running_ability(self):
        metadata={'vocabulary':{'abilities':['_none','pressure','intimidate']}}
        def own(ability,base):
            return NS(own={'ability':np.array([ability,0,0,0,0,0]),'base_ability':np.array([base,0,0,0,0,0])})
        self.assertTrue(protocol._own_pressure(own(1,1),metadata))
        self.assertTrue(protocol._own_pressure(own(1,2),metadata))    # running Pressure (a copied ability)
        self.assertTrue(protocol._own_pressure(own(2,1),metadata))    # base Pressure
        self.assertFalse(protocol._own_pressure(own(2,2),metadata))
        self.assertFalse(protocol._own_pressure(own(0,0),metadata))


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
