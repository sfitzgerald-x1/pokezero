"""Public Flash Fire presence, not an inferred ability or hidden clock."""
from dataclasses import replace
import unittest
from unittest.mock import patch
import numpy as np

from gpu_engine import phase_d_live_worlds as live
from gpu_engine.absorption import FLASH_FIRE
from gpu_engine.v5_hypothetical_state import map_spec, PERISH
from gpu_engine import engine_device_public_hooks as hooks
from pokezero.poke_engine_adapter import PokemonSpec,MoveSpec,SideSpec,BattleSpec
from pokezero.v5_contract import DecisionAddress
import test_gpu_engine_device_public_worlds as source_fixture
import test_phase_d_device_worlds as fixtures


class PublicFacts(unittest.TestCase):
    request=fixtures.WorldsTests.request
    adapter=fixtures.WorldsTests.adapter

    @classmethod
    def setUpClass(cls):
        original=source_fixture.source_fixture
        def flash_source():
            source,metadata=original()
            universes={key:replace(universe,variants=tuple(replace(v,ability='flashfire') if v.ability=='insomnia' else v
                       for v in universe.variants)) for key,universe in source.universes.items()}
            metadata['vocabulary']['abilities'][1]='flashfire'
            return replace(source,universes=universes),metadata
        with patch.object(source_fixture,'source_fixture',flash_source):
            fixtures.WorldsTests.setUpClass.__func__(cls)

    def root(self,adapter,request,owner=0):
        return live.from_b2(adapter,request,self.source,self.metadata,address=DecisionAddress(1,0,owner))

    def test_ability_alone_does_not_activate_but_public_start_does_both_owners(self):
        for owner in (0,1):
            actor=self.adapter(owner);request=self.request(owner)
            root=self.root(actor,request,owner)
            self.assertFalse(int(root.own['volatile'][0])&FLASH_FIRE)
            actor.feed((f'|-start|p{owner+1}a: Alpha|ability: Flash Fire',))
            root=self.root(actor,request,owner)
            self.assertTrue(int(root.own['volatile'][0])&FLASH_FIRE)
            self.assertEqual(int(root.own['level'][0]),80)

    def test_switch_clears_presence_even_for_another_flash_fire_holder(self):
        actor=self.adapter();request=self.request()
        actor.feed(('|-start|p1a: Alpha|ability: Flash Fire',))
        self.assertTrue(int(self.root(actor,request).own['volatile'][0])&FLASH_FIRE)
        actor.feed(('|switch|p1a: Gamma|Gamma, L80|291/291',))
        for i,row in enumerate(request['side']['pokemon']):row['active']=i==2
        root=self.root(actor,request)
        self.assertFalse(np.any(np.asarray(root.own['volatile'])&FLASH_FIRE))

    def test_activation_end_and_faint_clear_constructor_and_mapping(self):
        for owner in (0,1):
            for event in ('end','faint'):
                with self.subTest(owner=owner,event=event):
                    actor=self.adapter(owner);request=self.request(owner);side=f'p{owner+1}'
                    actor.feed((f'|-start|{side}a: Alpha|ability: Flash Fire',))
                    self.assertTrue(int(self.root(actor,request,owner).own['volatile'][0])&FLASH_FIRE)
                    if event=='end':
                        actor.feed((f'|-end|{side}a: Alpha|ability: Flash Fire',))
                    else:
                        actor.feed((f'|faint|{side}a: Alpha',))
                        self.assertFalse(np.any(np.asarray(actor.state.context.public_volatiles)[0,owner,:,hooks.VOLATILE_NAMES.index('flashfire')]))
                        # Ordinary typed roots require a live active; check the next
                        # legal replacement root, with the faint kept in private HP.
                        actor.feed((f'|switch|{side}a: Gamma|Gamma, L80|291/291',))
                        request['side']['pokemon'][0]['condition']='0 fnt'
                        for i,row in enumerate(request['side']['pokemon']):row['active']=i==2
                    root=self.root(actor,request,owner)
                    self.assertFalse(np.any(np.asarray(root.own['volatile'])&FLASH_FIRE))
                    active=int(np.asarray(actor.state.mons.active)[0,owner])
                    bag=np.asarray(actor.state.context.public_volatiles)[0,owner,active]
                    names=tuple(hooks.VOLATILE_NAMES[i] for i in np.flatnonzero(bag))
                    mapped=TypedMapping().build(names)
                    self.assertFalse(mapped.refusals,mapped.refusals)
                    self.assertFalse(np.any(np.asarray(mapped.state.volatile)&FLASH_FIRE))

    def test_hidden_confusion_duration_still_refuses(self):
        actor=self.adapter();actor.feed(('|-start|p1a: Alpha|confusion',))
        with self.assertRaisesRegex(ValueError,'LATENT_CLOCK'):
            self.root(actor,self.request())


class TypedMapping(unittest.TestCase):
    def build(self,volatiles=(),durations=(),held=True,ability='flashfire',seat=None,active=0):
        mon=PokemonSpec(id='alpha',level=80,types=('normal',),base_types=('normal',),hp=200,maxhp=200,
                        attack=100,defense=100,special_attack=100,special_defense=100,speed=100,
                        ability=ability,moves=(MoveSpec('tackle',16),))
        side=SideSpec((mon,mon,mon),active_index=active,volatile_statuses=volatiles,volatile_status_durations=durations,
                      last_used_move='move:0' if 'encore' in volatiles else '')
        plain=replace(side,volatile_statuses=(),volatile_status_durations=())
        spec=BattleSpec(side if seat in (None,0) else plain,side if seat in (None,1) else plain)
        meta=dict(vocabulary=dict(species=('','alpha'),types=('','normal'),abilities=('','flashfire'),items=('',),moves=('','tackle')))
        return map_spec(spec,metadata=meta,seed=7,turn=2,active_turns=(0,0),happiness=((255,255,255),(255,255,255)),held_volatiles=held)

    def test_presence_seeds_both_sides_and_never_spreads_to_bench(self):
        result=self.build(('flashfire',))
        self.assertFalse(result.refusals,result.refusals)
        state=result.state
        self.assertTrue(np.all(np.asarray(state.volatile)[0,:,0]&FLASH_FIRE))
        self.assertFalse(np.any(np.asarray(state.volatile)[0,:,1:]&FLASH_FIRE))
        plain=self.build()
        self.assertFalse(np.any(np.asarray(plain.state.volatile)&FLASH_FIRE))

    def test_asymmetric_activation_maps_only_the_selected_active(self):
        for seat in (0,1):
            for active in (0,2):
                with self.subTest(seat=seat,active=active):
                    result=self.build(('flashfire',),seat=seat,active=active)
                    self.assertFalse(result.refusals,result.refusals)
                    expected=np.zeros((1,2,6),bool);expected[0,seat,active]=True
                    np.testing.assert_array_equal(np.asarray(result.state.volatile)&FLASH_FIRE!=0,expected)

    def test_all_other_volatile_admission_boundaries_stay_closed(self):
        previously_allowed={'leechseed','substitute','truant','destinybond','encore','attract',*PERISH}
        for name in sorted(set(hooks.VOLATILE_NAMES)-{'','flashfire'}-previously_allowed):
            with self.subTest(unsupported=name):
                result=self.build((name,))
                self.assertIsNone(result.state)
                self.assertIn('volatile:0',result.refusals)
        unknown=self.build(('syntheticneverregisteredvolatile',))
        self.assertIsNone(unknown.state);self.assertIn('volatile:0',unknown.refusals)
        for name in sorted(previously_allowed):
            with self.subTest(previously_allowed=name):
                result=self.build((name,))
                self.assertFalse(result.refusals,result.refusals)
                self.assertFalse(np.any(np.asarray(result.state.volatile)&FLASH_FIRE))

    def test_unknown_clock_and_disabled_held_route_fail_closed(self):
        for result in (self.build(('flashfire',),held=False),
                       self.build(('flashfire',),(('flashfire',2),)),
                       self.build(('confusion',))):
            self.assertIsNone(result.state)
            self.assertTrue(result.refusals)


if __name__=='__main__':unittest.main()
