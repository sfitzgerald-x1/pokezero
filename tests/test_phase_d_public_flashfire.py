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

    def test_real_live_worlds_materialize_owner_and_opponent_activation(self):
        for owner in (0,1):
            for holder in (owner,1-owner):
                with self.subTest(owner=owner,holder=holder):
                    actor=self.adapter(owner);request=self.request(owner)
                    # Own private slot 2 and the foe's sampled slot are distinct.
                    actor.feed((f'|switch|p{owner+1}a: Gamma|Gamma, L80|291/291',))
                    for i,row in enumerate(request['side']['pokemon']):row['active']=i==2
                    name='Gamma' if holder==owner else 'Beta'
                    actor.feed((f'|-start|p{holder+1}a: {name}|ability: Flash Fire',))
                    root=self.root(actor,request,owner)
                    made=live.sample_worlds(root,self.source,self.tables,count=16,seed=7)
                    self.assertTrue(made.fully_constructed,[w.refusals for w in made.worlds])
                    for world in made.worlds:
                        active=np.asarray(world.state.active)[0]
                        self.assertNotEqual(active[owner],active[1-owner])
                        expected=np.zeros((1,2,6),bool);expected[0,holder,active[holder]]=True
                        np.testing.assert_array_equal(np.asarray(world.state.volatile)&FLASH_FIRE!=0,expected)
                        for field in ('level','stats','hp','max_hp','moves','pp','item','ability'):
                            np.testing.assert_array_equal(np.asarray(getattr(world.state,field))[0,owner],root.own[field])

    def test_only_canonical_ability_events_can_produce_activation_facts(self):
        from gpu_engine import public_active
        for owner in (0,1):
            for kind,value in (('-start','move: Flash Fire'),('-start','item: Flash Fire'),
                               ('-start','Flash Fire'),('-singlemove','Flash Fire'),
                               ('-singlemove','ability: Flash Fire'),('-singleturn','ability: Flash Fire')):
                with self.subTest(owner=owner,kind=kind,value=value):
                    actor=self.adapter(owner)
                    line=f'|{kind}|p{owner+1}a: Alpha|{value}'
                    with self.assertRaisesRegex(ValueError,'canonical Flash Fire'):
                        public_active.project_line(line,catalog=self.catalog.active)
                    with self.assertRaises(ValueError):actor.feed((line,))
                    self.assertFalse(np.asarray(actor.state.context.active.volatiles)[...,hooks.VOLATILE_NAMES.index('flashfire')].any())
                    self.assertFalse(np.any(np.asarray(self.root(actor,self.request(owner),owner).own['volatile'])&FLASH_FIRE))

    def test_termination_prevents_reuse_and_next_game_has_no_activation(self):
        import json,random,jax
        from pokezero.live_protocol_actor import ActorContract,JaxBackend,LiveProtocolActor,RawPolicy,NoAction,_vocab_sha,_mask_values
        from pokezero.policy import PolicyDecision
        contract=ActorContract('a'*64,_vocab_sha(self.catalog.vocabulary),self.catalog.source.source_hash,
                               'd'*64,_mask_values(self.catalog.masks),'e'*40,
                               categorical_vocab_size=self.catalog.vocabulary.size)
        for owner in (0,1):
            for terminal in ('|win|A','|tie|'):
                with self.subTest(owner=owner,terminal=terminal),jax.default_matmul_precision('highest'),jax.enable_x64(False):
                    backends=[]
                    def backend(c,**identity):
                        b=JaxBackend(c,catalog=self.catalog,**identity);backends.append(b);return b
                    actor=LiveProtocolActor(contract,backend_factory=backend,
                        policy_factory=lambda c:RawPolicy(c,lambda obs,**kw:PolicyDecision(0,'authored'),lambda:None))
                    side=f'p{owner+1}';peer=f'p{2-owner}'
                    def feed(lines):
                        actor.accept_owner_stream(battle_id=actor.battle_id,owner=actor.owner,generation=actor.generation,
                                                  prefix_sha256=actor.prefix_sha256,lines=lines)
                    def begin(stream):
                        actor.begin_game(battle_id='lifecycle-'+str(stream),owner=side,seed=3,stream_id=stream)
                        feed((f'|switch|{side}a: Alpha|Alpha, L80|291/291',f'|switch|{peer}a: Beta|Beta, L80|100/100',
                              '|turn|1','|request|'+json.dumps(self.request(owner))))
                    begin(1)
                    feed((f'|-start|{side}a: Alpha|ability: Flash Fire',))
                    self.assertTrue(int(self.root(backends[-1].adapter,self.request(owner),owner).own['volatile'][0])&FLASH_FIRE)
                    feed((terminal,))
                    with self.assertRaises(NoAction):actor.decide(actor.snapshot_boundary(),rng=random.Random(4))
                    with self.assertRaisesRegex(ValueError,'terminal'):backends[-1].encode(None)
                    actor.close_game();begin(2)
                    self.assertFalse(np.any(np.asarray(self.root(backends[-1].adapter,self.request(owner),owner).own['volatile'])&FLASH_FIRE))
                    actor.close_game()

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
                        self.assertFalse(np.any(np.asarray(actor.state.context.active.volatiles)[0,owner,hooks.VOLATILE_NAMES.index('flashfire')]))
                        # Ordinary typed roots require a live active; check the next
                        # legal replacement root, with the faint kept in private HP.
                        actor.feed((f'|switch|{side}a: Gamma|Gamma, L80|291/291',))
                        request['side']['pokemon'][0]['condition']='0 fnt'
                        for i,row in enumerate(request['side']['pokemon']):row['active']=i==2
                    root=self.root(actor,request,owner)
                    self.assertFalse(np.any(np.asarray(root.own['volatile'])&FLASH_FIRE))
                    bag=np.asarray(actor.state.context.active.volatiles)[0,owner]
                    names=tuple(hooks.VOLATILE_NAMES[i] for i in np.flatnonzero(bag))
                    mapped=TypedMapping().build(names)
                    self.assertFalse(mapped.refusals,mapped.refusals)
                    self.assertFalse(np.any(np.asarray(mapped.state.volatile)&FLASH_FIRE))

    def test_hidden_confusion_duration_still_refuses(self):
        actor=self.adapter();actor.feed(('|-start|p1a: Alpha|confusion',))
        with self.assertRaisesRegex(ValueError,'LATENT_CLOCK'):
            self.root(actor,self.request())


class TypedMapping(unittest.TestCase):
    def build(self,volatiles=(),durations=(),held=True,ability='flashfire',seat=None,active=0,other_active=1,hp=200):
        mon=PokemonSpec(id='alpha',level=80,types=('normal',),base_types=('normal',),hp=hp,maxhp=200,
                        attack=100,defense=100,special_attack=100,special_defense=100,speed=100,
                        ability=ability,moves=(MoveSpec('tackle',16),))
        side=SideSpec((mon,mon,mon),active_index=active,volatile_statuses=volatiles,volatile_status_durations=durations,
                      last_used_move='move:0' if 'encore' in volatiles else '')
        plain=replace(side,active_index=other_active,volatile_statuses=(),volatile_status_durations=())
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
                    self.assertEqual(int(result.state.active[0,1-seat]),1)
                    self.assertNotEqual(int(result.state.active[0,seat]),int(result.state.active[0,1-seat]))
                    expected=np.zeros((1,2,6),bool);expected[0,seat,active]=True
                    np.testing.assert_array_equal(np.asarray(result.state.volatile)&FLASH_FIRE!=0,expected)

    def test_malformed_active_hp_returns_structured_refusal(self):
        for hp in (None,'200',True,1.5):
            with self.subTest(hp=hp):
                result=self.build(('flashfire',),hp=hp)
                self.assertIsNone(result.state)
                self.assertIn('noninteger-mon-field',result.refusals)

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
