"""Final-tail authored public facts/storage fixtures; no game/native oracle."""
import copy
from dataclasses import replace
from types import SimpleNamespace as NS
import unittest
import jax.numpy as j
import numpy as np
from gpu_engine import phase_d_tail as tail
from gpu_engine.phase_d_guard_diagnostic import payload_checks
from gpu_engine.phase_d_constructor_rules import own_pp_carry
from gpu_engine.v5_hypothetical_state import map_spec
from gpu_engine.state import legal_actions
from gpu_engine.transition import sample_chance_inputs
from gpu_engine.sustain import wish_residual
from pokezero.poke_engine_adapter import PokemonSpec,MoveSpec,SideSpec,BattleSpec


# Both sides' current party order while the lead is still in (the replacement's actual cursor is the fainted lead, member 0).
LEADS=(tuple(range(6)),)*2


def fixture(owner='p1',paid=False):
    party=[dict(ident=owner+': '+n,details=n+', L100',condition='0 fnt' if i==0 else '100/100',active=i==0,moves=['tackle']) for i,n in enumerate('abcdef')]
    request=dict(forceSwitch=[True],side=dict(id=owner,pokemon=party))
    foe='p2' if owner=='p1' else 'p1'
    payload=dict(turn=4,selfPlayer=owner,selfRequestKind='force-switch',pendingBatonPassSides=[],wishSetTurns={},
        sides={owner:dict(pokemon=[dict(species='a',active=True,condition='0 fnt')],volatiles=[]),
               foe:dict(pokemon=[dict(species='g',active=True,condition='55/100')],volatiles=[])})
    lines=('|start',f'|switch|{owner}a: a|a, L100|100/100',f'|switch|{foe}a: g|g, L100|100/100',
        '|turn|3','|upkeep','|turn|4',f'|move|{foe}a: g|Tackle|{owner}a: a',f'|-damage|{owner}a: a|0 fnt',f'|faint|{owner}a: a')
    if paid:lines+=('|upkeep',)
    return request,payload,lines


def storage():
    def side(names,dead=False):
        return SideSpec(tuple(PokemonSpec(id=n,level=100,types=('normal',),base_types=('normal',),hp=0 if dead and i==0 else 100,
            maxhp=101 if i==0 else 303,attack=100,defense=100,special_attack=100,special_defense=100,speed=100,moves=(MoveSpec('tackle',16),)) for i,n in enumerate(names)),force_switch=dead)
    spec=BattleSpec(side('abcdef',True),side('ghijkl'))
    meta=dict(vocabulary=dict(species=('',)+tuple('abcdefghijkl'),types=('','normal'),abilities=('',),items=('',),moves=('','tackle')))
    return spec,meta


class ReplacementFacts(unittest.TestCase):
    def test_public_consumed_queue_both_seats_and_paid_residual(self):
        for owner in ('p1','p2'):
            for paid in (False,True):
                request,payload,lines=fixture(owner,paid);original=copy.deepcopy(payload)
                phase=tail.replacement_phase(request,payload,lines)
                self.assertEqual(phase['queued_actor'],-1);self.assertEqual(phase['pending_residual'],not paid)
                self.assertEqual(phase['ages'],(2,2));self.assertEqual(payload,original)
                checks=payload_checks(request,payload,lines,owner=int(owner[1])-1).rows
                self.assertFalse(any(row['status']=='TRIGGERED' for row in checks),checks)

    def test_missing_queue_living_pivot_partial_residual_and_turn_refuse(self):
        request,payload,lines=fixture()
        for modified,expected in ((tuple(x for x in lines if not x.startswith('|move|')),'QUEUE_UNAVAILABLE'),
                (lines[:-1]+('|-damage|p1a: a|0 fnt|[from] psn',),'PARTIAL_RESIDUAL'),
                (tuple(x for x in lines if not x.startswith('|turn|')),'TURN_UNAVAILABLE'),
                (lines+('|drag|p2a: h|h, L100|55/100',),'QUEUE_UNAVAILABLE')):
            with self.assertRaisesRegex(ValueError,expected):tail.replacement_phase(request,payload,modified)
        living=copy.deepcopy(request);living['side']['pokemon'][0]['condition']='100/100'
        with self.assertRaisesRegex(ValueError,'PHASE_UNAVAILABLE'):tail.replacement_phase(living,payload,lines)
        payload['pendingBatonPassSides']=['p1']
        with self.assertRaisesRegex(ValueError,'PIVOT_UNSUPPORTED'):tail.replacement_phase(request,payload,lines)

    def test_actual_storage_cursor_hp_status_flags_and_frozen_capsule_restored(self):
        request,payload,lines=fixture();phase=tail.replacement_phase(request,payload,lines);spec,meta=storage()
        spec=replace(spec,side_one=replace(spec.side_one,last_used_move='move:0'))
        projected,cursors=tail.mapping_spec(spec,phase)
        self.assertEqual(projected.side_one.active_index,1);self.assertEqual(spec.side_one.active_index,0)
        self.assertEqual([mon.hp for mon in projected.side_one.pokemon],[mon.hp for mon in spec.side_one.pokemon])
        mapped=map_spec(projected,metadata=meta,seed=71,turn=4,active_turns=(1,1),happiness=((255,)*6,)*2,party_order=LEADS,cursors=cursors)
        self.assertIsNotNone(mapped.state,mapped.refusals);keys=np.asarray(mapped.state.keys).copy();checks=[]
        facts=dict(replacement=phase,fresh_substitutes={},wish_set_turns={},turn=4)
        state=tail.restore(mapped.state,spec,cursors,facts,metadata=meta,checks=checks)
        self.assertEqual(np.asarray(state.active).tolist(),[[0,0]]);self.assertEqual(int(state.hp[0,0,0]),0)
        self.assertEqual(np.asarray(state.forced_switch).tolist(),[[True,False]])
        self.assertEqual(int(state.last_move[0,0,0]),1);self.assertEqual(int(state.last_move[0,0,1]),0)
        self.assertTrue(bool(state.pending_residual[0]));self.assertEqual(int(state.queued_actor[0]),-1)
        self.assertEqual(int(state.turn[0]),4);self.assertEqual(np.asarray(state.active_turns).tolist(),[[2,2]])
        np.testing.assert_array_equal(state.keys,keys);np.testing.assert_array_equal(state.residual_draws,sample_chance_inputs(state).draws)
        self.assertFalse(np.asarray(legal_actions(state))[0,0,:4].any());self.assertTrue(np.asarray(legal_actions(state))[0,0,4:].all())
        self.assertIn('SAMPLED_HYPOTHETICAL_FUTURE',checks[0]['randomness'])
        self.assertFalse(np.asarray(state.queued_actions).any());self.assertFalse(np.asarray(state.queued_stall).any())
        # The fainted cursor's effects were cleared by Showdown's faintMessages: cleared, never moved to storage.
        bad=replace(spec,side_one=replace(spec.side_one,boosts={'attack':1}))
        self.assertEqual(tail.mapping_spec(bad,phase)[0].side_one.boosts,{'attack':0})
        bad=replace(spec,side_two=replace(spec.side_two,slow_uturn_move=True))
        with self.assertRaisesRegex(ValueError,'QUEUE_UNAVAILABLE'):tail.mapping_spec(bad,phase)

    def test_current_damage_preserves_shown_exact_own_and_unknown_halves(self):
        from gpu_engine.engine_device_damage_history import History
        for owner in (0,1):
            zero=j.zeros((1,2,2,2),j.float32);history=History(j.zeros((1,2),j.int32),j.ones((1,2),j.int32),zero,zero)
            dealt=j.array([[[.1,.001],[.2,.002]]],j.float32);taken=j.array([[[.3,.003],[.4,.004]]],j.float32)
            result=tail.carry_current_damage(history,dealt,taken,owner);foe=1-owner
            np.testing.assert_array_equal(result.dealt[0,owner,0],dealt[0,owner])
            np.testing.assert_array_equal(result.dealt[0,foe,1],dealt[0,foe])
            np.testing.assert_array_equal(result.taken[0,owner,1],taken[0,owner])
            np.testing.assert_array_equal(result.taken[0,foe,0],taken[0,foe])
            self.assertFalse(np.asarray(result.dealt[0,owner,1]).any());self.assertFalse(np.asarray(result.taken[0,foe,1]).any())



class FreshSubstituteAndWish(unittest.TestCase):
    def fixture(self):
        _,payload,lines=fixture();payload['selfRequestKind']='move'
        payload['sides']['p1']['pokemon'][0]['condition']='100/100'
        data=payload['sides']['p1'];data.update(volatiles=['substitute'],substituteHealthState='full',substituteOriginSpecies='a',substituteDepletion=0,substituteMinDepletion=0)
        lines+=('|move|p1a: a|Substitute|p1a: a','|-start|p1a: a|Substitute')
        return payload,lines

    def test_fresh_positive_provenance_only_value_projection_and_exact_health(self):
        payload,lines=self.fixture();before=copy.deepcopy(payload);fresh=tail.fresh_substitutes(payload,lines)
        self.assertEqual(fresh,{'p1':'a'});projected=tail.defer_substitutes(payload,fresh)
        self.assertEqual(projected['sides']['p1']['volatiles'],[]);self.assertEqual(payload,before)
        spec,meta=storage();living=replace(spec.side_one,pokemon=(replace(spec.side_one.pokemon[0],hp=100),)+spec.side_one.pokemon[1:],force_switch=False)
        mapped=map_spec(replace(spec,side_one=living),metadata=meta,seed=71,turn=4,active_turns=(1,1),happiness=((255,)*6,)*2,party_order=LEADS)
        state=tail.restore(mapped.state,spec,(),dict(replacement=None,fresh_substitutes=fresh,wish_set_turns={},turn=4),metadata=meta,checks=[])
        self.assertEqual(int(state.substitute_hp[0,0,0]),101//4)
        for event in ('|-activate|p1a: a|Substitute|[damage]','|move|p1a: a|Baton Pass|p1a: a','|switch|p1a: b|b, L100|100/100'):
            with self.assertRaisesRegex(ValueError,'NOT_FRESH_OR_PASSED'):tail.fresh_substitutes(payload,lines+(event,))
        for field,value in (('substituteHealthState','unknown'),('substituteHealthState','exact'),('substituteDepletion',1),('substituteOriginSpecies','b'),('substituteMinDepletion',True)):
            bad=copy.deepcopy(payload);bad['sides']['p1'][field]=value
            with self.assertRaisesRegex(ValueError,'NOT_FRESH_OR_PASSED'):tail.fresh_substitutes(bad,lines)

    def test_wish_recipient_half_and_public_timing_no_caster_size_input(self):
        spec,meta=storage();living=replace(spec.side_one,pokemon=(replace(spec.side_one.pokemon[0],hp=10),)+spec.side_one.pokemon[1:],force_switch=False)
        mapped=map_spec(replace(spec,side_one=living),metadata=meta,seed=71,turn=4,active_turns=(1,1),happiness=((255,)*6,)*2,party_order=LEADS)
        state=tail.restore(mapped.state,spec,(),dict(replacement=None,fresh_substitutes={},wish_set_turns={'p1':3},turn=4),metadata=meta,checks=[])
        self.assertEqual(int(state.wish_counter[0,0]),1);self.assertEqual(int(state.wish_amount[0,0]),50)
        # The frozen residual reads the eventual recipient, not stored caster/amount.
        healed=wish_residual(j.array([10]),j.array([303]),state.wish_counter[:,0],eligible=True)
        self.assertEqual(int(healed.hp[0]),161);self.assertEqual(int(healed.counter[0]),0)
        self.assertEqual(tail.wish_facts({'turn':4,'wishSetTurns':{'p1':3}}),{'p1':3})
        for start in (True,1,5):
            with self.assertRaisesRegex(ValueError,'TIMING_UNAVAILABLE'):tail.wish_facts({'turn':4,'wishSetTurns':{'p1':start}})

class FullProtocolTail(unittest.TestCase):
    def test_final_phase_substitute_and_wish_exist_before_any_public_carry_escape(self):
        made=self._made()
        self.assertIsNotNone(made.state,made.refusals);self.assertEqual(made.public,'literal-restored-carry')
        self.assertEqual(np.asarray(made.state.attract_source).tolist(),[[[-1]*6]*2])

    def test_foe_infatuation_facing_our_fainted_cursor_refuses(self):
        # The source side's replacement request: the holder's source (our fainted active, or a teammate that left
        # before an entrant fainted to Spikes) is not identifiable from this root, so the world refuses.
        from gpu_engine.state import ATTRACT
        from gpu_engine.attract_world_source import AMBIGUOUS
        made=self._made(lambda physical:physical._replace(volatile=physical.volatile.at[0,1,int(physical.active[0,1])].set(ATTRACT)))
        self.assertIsNone(made.state);self.assertEqual(made.refusals,(AMBIGUOUS,))

    def _made(self,edit=lambda physical:physical):
        import hashlib,json
        from unittest.mock import patch
        from test_phase_d_batch2_facts import ProductionTransport,packet,request
        from gpu_engine import phase_d_protocol_world as protocol
        public,start,inputs,physical,world=ProductionTransport().fixture()
        payload=copy.deepcopy(public.materialization_payload);payload.update(turn=3,selfPlayer='p1',selfRequestKind='force-switch',wishSetTurns={'p1':2})
        for seat,data in payload['sides'].items():
            for k,row in enumerate(data['pokemon']):row.update(active=k==(1 if seat=='p1' else 0),condition='0 fnt' if seat=='p1' and k==1 else '100/100')
        payload['sides']['p2'].update(volatiles=['substitute'],substituteHealthState='full',substituteOriginSpecies='g',substituteDepletion=0,substituteMinDepletion=0)
        forced=packet(active=1);forced.pop('active');forced['forceSwitch']=[True];forced['side']['pokemon'][1]['condition']='0 fnt'
        lines=tuple(line for line in inputs.lines if not line.startswith('|-status|'))+(
            '|move|p2a: g|Substitute|p2a: g','|-start|p2a: g|Substitute','|turn|3','|move|p2a: g|Tackle|p1a: b','|-damage|p1a: b|0 fnt','|faint|p1a: b',request(forced))
        own=copy.deepcopy(inputs.root.own);own['status'][:]=0;own['hp'][1]=0;own['forced_switch'][()]=True
        own['active_turns'][()]=1;own['wish_counter'][()]=1;own['wish_amount'][()]=50
        # Member 1 replaced the lead once, and is the fainted active at this request.
        own['party_order'][:]=[1,0,2,3,4,5]
        carry=inputs.root.public;carry.status[:]=0
        detached=replace(inputs.root,own=own);state=NS(self_request=forced,belief_engine=public.context.public_materialization_state.belief_engine)
        public=replace(public,context=NS(public_materialization_state=state),materialization_payload=payload,
            owner_lines_sha256=hashlib.sha256(''.join(x+'\n' for x in lines).encode()).hexdigest())
        inputs=replace(inputs,root=detached,lines=lines)
        # A live game, as map_spec builds it (the transport fixture's stub state keeps empty_state's done=True).
        physical=physical._replace(party_order=physical.party_order.at[0,0].set(j.array([1,0,2,3,4,5],j.int32)),hp=physical.hp.at[0,0,1].set(0),active=physical.active.at[0,0].set(0),done=physical.done.at[0].set(False))
        physical=edit(physical)
        def member(name,dead=False):
            return PokemonSpec(id=name,level=100,types=('normal',),base_types=('normal',),hp=0 if dead else 100,maxhp=100,
                attack=1,defense=1,special_attack=1,special_defense=1,speed=1,moves=(MoveSpec('tackle',16),))
        spec=BattleSpec(SideSpec(tuple(member(n,n=='b') for n in 'abcdef'),active_index=1,force_switch=True),SideSpec(tuple(member(n) for n in 'ghijkl')))
        world=NS(spec=spec,party_species=world.party_species)
        def mapper(projected,**kwargs):
            self.assertEqual(projected.side_one.active_index,0);self.assertEqual(projected.side_one.pokemon[1].hp,0)
            return NS(state=physical)
        def rebase(*args,state,**kwargs):
            self.assertEqual(int(state.active[0,0]),1);self.assertEqual(int(state.hp[0,0,1]),0)
            self.assertTrue(bool(state.forced_switch[0,0]));self.assertTrue(bool(state.pending_residual[0]))
            self.assertEqual(int(state.turn[0]),3);self.assertEqual(np.asarray(state.active_turns).tolist(),[[1,1]])
            self.assertEqual(int(state.substitute_hp[0,1,0]),25);self.assertEqual(int(state.wish_counter[0,0]),1)
            self.assertEqual(np.asarray(state.pp)[0,0,:,0].tolist(),[4,5,16,16,16,16])
            self.assertFalse(np.asarray(legal_actions(state))[0,0,:4].any())
            # The request law on the production root: the owner replaces, the other seat waits, nothing is suspended.
            from gpu_engine.request_law import seat_requests
            law=seat_requests(state,done=state.done)
            self.assertEqual(np.asarray(law.forced).tolist(),[[True,False]]);self.assertEqual(np.asarray(law.waiting).tolist(),[[False,True]])
            self.assertFalse(np.asarray(law.suspended).any());self.assertFalse(np.asarray(law.refused).any())
            return 'literal-restored-carry'
        unpack=lambda team:tuple(NS(species=part.split('|')[0],ability='',item='') for part in team.split(']'))
        with patch.object(protocol,'battle_spec_from_payload',return_value=world),patch.object(protocol,'map_spec',side_effect=mapper), \
                patch.object(protocol,'unpack_team',side_effect=unpack),patch.object(protocol.public_worlds,'_revealed',return_value=()),patch.object(protocol,'_set_posteriors',return_value={}), \
                patch.object(protocol.states,'_rebase',side_effect=rebase):
            made=protocol.materialize_protocol(public,start,inputs=inputs,seed=17)
        return made

class B2ReplacementTransport(unittest.TestCase):
    def test_original_b2_faint_request_exact_own_and_current_damage_both_seats(self):
        import json
        from test_phase_d_device_worlds import WorldsTests
        from pokezero.v5_contract import DecisionAddress
        from gpu_engine import phase_d_live_worlds as live
        WorldsTests.setUpClass();helper=WorldsTests()
        for owner in (0,1):
            adapter=helper.adapter(owner);packet=helper.request(owner);own='p'+str(owner+1);foe='p'+str(2-owner)
            wire=(f'|move|{foe}a: Beta|Tackle|{own}a: Alpha',f'|-damage|{own}a: Alpha|0 fnt',f'|faint|{own}a: Alpha')
            adapter.feed(wire);packet.pop('active');packet['forceSwitch']=[True];packet['side']['pokemon'][0]['condition']='0 fnt'
            payload=dict(turn=1,selfPlayer=own,selfRequestKind='force-switch',pendingBatonPassSides=[],wishSetTurns={},
                sides={own:dict(pokemon=[dict(species='Alpha',condition='0 fnt',active=True)],volatiles=[]),
                       foe:dict(pokemon=[dict(species='Beta',condition='100/100',active=True)],volatiles=[])})
            lines=('|start',f'|switch|{own}a: Alpha|Alpha, L80|291/291',f'|switch|{foe}a: Beta|Beta, L80|100/100','|turn|1')+wire+('|request|'+json.dumps(packet),)
            facts=tail.facts(NS(materialization_payload=payload),packet,lines)
            with self.assertRaisesRegex(ValueError,'OWN_COMPLETE_ORDINARY'):
                live.from_b2(adapter,packet,helper.source,helper.metadata,address=DecisionAddress(1,0,owner))
            root=live.from_b2(adapter,packet,helper.source,helper.metadata,address=DecisionAddress(1,0,owner),defer_sleep=True,protocol_facts=facts)
            self.assertEqual(int(root.own['hp'][0]),0);self.assertTrue(bool(root.own['forced_switch']))
            self.assertEqual(int(root.own['active']),0);self.assertEqual(int(root.own['active_turns']),1)
            np.testing.assert_array_equal(root.public.damage_history.taken[0,owner,1],adapter.state.context.damage.current_taken[0,owner])
            self.assertFalse(np.asarray(root.public.damage_history.taken[0,1-owner,1]).any())
            for wrong,kind in (({**facts,'fresh_substitutes':{own:'alpha'}},'PUBLIC_SUBSTITUTE_B2_PRESENCE_DISAGREEMENT'),
                    ({**facts,'wish_set_turns':{own:0}},'PUBLIC_WISH_PUBLIC_HISTORY_DISAGREEMENT'),
                    ({**facts,'turn':2},'PUBLIC_TAIL_TURN_DISAGREEMENT')):
                with self.assertRaisesRegex(ValueError,kind):
                    live.from_b2(adapter,packet,helper.source,helper.metadata,address=DecisionAddress(1,0,owner),defer_sleep=True,protocol_facts=wrong)


APRIL='f76228a1354b5d0f307ca2d16101294ad3a2308b'
DECEMBER='24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'


def spikes_ko(owner='p1',peer_installed=False,peer_after=False):
    """A double faint, then the owner's replacement entrant faints to Spikes: the second request of one replacement
    phase. peer_installed: the peer's replacement installed before the owner's (its runSwitch still queued at 24c80eef);
    otherwise the peer's switch shows no line (suspended at 24c80eef). peer_after: an inconsistent window whose peer
    replacement installs after the owner's Spikes KO."""
    foe='p2' if owner=='p1' else 'p1'
    party=[dict(ident=owner+': '+n,details=n+', L100',condition='0 fnt' if i<2 else '100/100',active=i==1,moves=['tackle']) for i,n in enumerate('abcdef')]
    request=dict(forceSwitch=[True],side=dict(id=owner,pokemon=party))
    peer=[dict(species='g',active=not peer_installed,condition='0 fnt')]+([dict(species='h',active=True,condition='100/100')] if peer_installed else [])
    payload=dict(turn=4,selfPlayer=owner,selfRequestKind='force-switch',pendingBatonPassSides=[],wishSetTurns={},
        sides={owner:dict(pokemon=[dict(species='a',active=False,condition='0 fnt'),dict(species='b',active=True,condition='0 fnt')],volatiles=[]),
               foe:dict(pokemon=peer,volatiles=[])})
    lines=('|start',f'|switch|{owner}a: a|a, L100|100/100',f'|switch|{foe}a: g|g, L100|100/100','|turn|3','|upkeep','|turn|4',
        f'|move|{owner}a: a|Tackle|{foe}a: g',f'|move|{foe}a: g|Explosion|{owner}a: a',f'|-damage|{owner}a: a|0 fnt',f'|faint|{owner}a: a',f'|faint|{foe}a: g','|upkeep')
    peer_line=(f'|switch|{foe}a: h|h, L100|100/100',)
    if peer_installed and not peer_after:lines+=peer_line
    lines+=(f'|switch|{owner}a: b|b, L100|100/100',f'|-damage|{owner}a: b|0 fnt|[from] Spikes',f'|faint|{owner}a: b')
    if peer_installed and peer_after:lines+=peer_line
    return request,payload,lines


class SpikesKoReplacementQueue(unittest.TestCase):
    """A Spikes KO inside a simultaneous replacement (24c80eef data/mods/gen3/scripts.ts:16-33 checkFainted,
    sim/battle-actions.ts:195-206 switchIn, sim/battle.ts:3080-3095 commitChoices)."""

    def test_the_rule_is_read_from_the_replay_rule_registry_for_both_described_revisions(self):
        from pokezero import replay_rules
        self.assertEqual((APRIL,DECEMBER),replay_rules.DESCRIBED_REVISIONS)
        for revision in replay_rules.DESCRIBED_REVISIONS:
            self.assertIs(tail.replay_rules_of(revision),replay_rules.described_rules(revision))
        self.assertEqual(tail.replay_rules_of(DECEMBER).spikes_ko_replacement,'replacement_queued_behind_entry')
        self.assertEqual(tail.replay_rules_of(APRIL).spikes_ko_replacement,'other_entry_skipped')
        class Text(str):pass
        for bad in (None,DECEMBER[:8],DECEMBER.upper(),Text(DECEMBER),DECEMBER.encode(),1):
            with self.subTest(bad=bad),self.assertRaisesRegex(ValueError,'PUBLIC_REPLACEMENT_SIMULATOR_REVISION_REQUIRED'):
                tail.replay_rules_of(bad)

    def test_a_suspended_peer_switch_refuses_by_name_at_december(self):
        for owner in ('p1','p2'):
            request,payload,lines=spikes_ko(owner)
            with self.subTest(owner=owner):
                with self.assertRaisesRegex(ValueError,'^PUBLIC_REPLACEMENT_SUSPENDED_SWITCH_UNAVAILABLE$'):
                    tail.replacement_phase(request,payload,lines,simulator_revision=DECEMBER)
                checks,result=tail.inspect_facts(request,payload,lines,simulator_revision=DECEMBER)
                self.assertIsNone(result['replacement'])
                self.assertIn(dict(kind='PUBLIC_REPLACEMENT_SUSPENDED_SWITCH_UNAVAILABLE',status='TRIGGERED',fatal=True),checks)
                # Without a revision the rule cannot be read: refused by name, never guessed.
                with self.assertRaisesRegex(ValueError,'^PUBLIC_REPLACEMENT_SIMULATOR_REVISION_REQUIRED$'):
                    tail.replacement_phase(request,payload,lines)
                # April: unchanged (both leaves at their defaults).
                self.assertEqual(tail.replacement_phase(request,payload,lines,simulator_revision=APRIL)['queued_run_switch'],(False,False))

    def test_an_installed_peers_queued_run_switch_is_carried_at_december_only(self):
        for owner in ('p1','p2'):
            request,payload,lines=spikes_ko(owner,peer_installed=True)
            peer=2-int(owner[1])
            with self.subTest(owner=owner):
                phase=tail.replacement_phase(request,payload,lines,simulator_revision=DECEMBER)
                expected=[False,False];expected[peer]=True
                self.assertEqual(phase['queued_run_switch'],tuple(expected))
                self.assertEqual(tail.replacement_phase(request,payload,lines,simulator_revision=APRIL)['queued_run_switch'],(False,False))
                with self.assertRaisesRegex(ValueError,'^PUBLIC_REPLACEMENT_SIMULATOR_REVISION_REQUIRED$'):
                    tail.replacement_phase(request,payload,lines)
                request,payload,lines=spikes_ko(owner,peer_installed=True,peer_after=True)
                with self.assertRaisesRegex(ValueError,'^PUBLIC_REPLACEMENT_QUEUE_UNAVAILABLE$'):
                    tail.replacement_phase(request,payload,lines,simulator_revision=DECEMBER)

    def test_an_ordinary_replacement_needs_no_revision_and_carries_no_queue(self):
        for owner in ('p1','p2'):
            for paid in (False,True):
                request,payload,lines=fixture(owner,paid)
                for revision in (None,APRIL,DECEMBER):
                    with self.subTest(owner=owner,paid=paid,revision=revision):
                        self.assertEqual(tail.replacement_phase(request,payload,lines,simulator_revision=revision)['queued_run_switch'],(False,False))

    def test_restore_writes_the_queue_leaves_from_the_facts_and_refuses_a_malformed_value(self):
        request,payload,lines=fixture();spec,meta=storage()
        phase=dict(tail.replacement_phase(request,payload,lines),queued_run_switch=(False,True))
        projected,cursors=tail.mapping_spec(spec,phase)
        mapped=map_spec(projected,metadata=meta,seed=71,turn=4,active_turns=(1,1),happiness=((255,)*6,)*2,party_order=LEADS,cursors=cursors)
        facts=dict(replacement=phase,fresh_substitutes={},wish_set_turns={},turn=4)
        state=tail.restore(mapped.state,spec,cursors,facts,metadata=meta,checks=[])
        self.assertEqual(np.asarray(state.queued_run_switch).tolist(),[[False,True]])
        self.assertEqual(np.asarray(state.queued_switch_target).tolist(),[[-1,-1]])
        self.assertEqual(np.asarray(state.forced_switch).tolist(),[[True,False]])
        from gpu_engine.state import forced_seats
        self.assertEqual(np.asarray(forced_seats(state)).tolist(),[[True,False]])
        plain=tail.restore(mapped.state,spec,cursors,dict(facts,replacement=dict(phase,queued_run_switch=(False,False))),metadata=meta,checks=[])
        self.assertEqual(np.asarray(plain.queued_run_switch).tolist(),[[False,False]])
        for bad in ((0,1),(False,),[False,True],(False,True,False),(None,True)):
            with self.subTest(bad=bad),self.assertRaisesRegex(ValueError,'PUBLIC_REPLACEMENT_QUEUE_UNAVAILABLE'):
                tail.restore(mapped.state,spec,cursors,dict(facts,replacement=dict(phase,queued_run_switch=bad)),metadata=meta,checks=[])
        with self.assertRaises(KeyError):
            stale=dict(phase);del stale['queued_run_switch']
            tail.restore(mapped.state,spec,cursors,dict(facts,replacement=stale),metadata=meta,checks=[])

    def test_restore_reads_the_request_law_and_refuses_a_boundary_it_does_not_reproduce(self):
        from gpu_engine.request_law import seat_requests
        request,payload,lines=fixture();spec,meta=storage()
        phase=tail.replacement_phase(request,payload,lines)
        self.assertEqual(phase['forced_seats'],(True,False))
        projected,cursors=tail.mapping_spec(spec,phase)
        mapped=map_spec(projected,metadata=meta,seed=71,turn=4,active_turns=(1,1),happiness=((255,)*6,)*2,party_order=LEADS,cursors=cursors)
        facts=dict(replacement=phase,fresh_substitutes={},wish_set_turns={},turn=4)
        state=tail.restore(mapped.state,spec,cursors,facts,metadata=meta,checks=[])
        law=seat_requests(state,done=state.done)
        self.assertEqual(np.asarray(law.forced).tolist(),[[True,False]]);self.assertEqual(np.asarray(law.waiting).tolist(),[[False,True]])
        self.assertFalse(np.asarray(law.suspended).any());self.assertFalse(np.asarray(law.refused).any())
        for bad in ((True,True),(False,True),(False,False),(1,0),(True,),[True,False]):
            with self.subTest(forced_seats=bad),self.assertRaisesRegex(ValueError,'^PUBLIC_REPLACEMENT_REQUEST_LAW_DISAGREEMENT$'):
                tail.restore(mapped.state,spec,cursors,dict(facts,replacement=dict(phase,forced_seats=bad)),metadata=meta,checks=[])
        # A restored world whose other seat is suspended (queued behind the owner's entrant) is not this boundary.
        from unittest.mock import patch
        real=tail._check_requests
        def suspend(state,phase,j):
            return real(state._replace(queued_switch_target=j.asarray([[-1,2]],j.int32)),phase,j)
        with patch.object(tail,'_check_requests',suspend),self.assertRaisesRegex(ValueError,'^PUBLIC_REPLACEMENT_REQUEST_LAW_DISAGREEMENT$'):
            tail.restore(mapped.state,spec,cursors,facts,metadata=meta,checks=[])

    def test_the_owners_forced_leaf_is_the_request_laws_verdict(self):
        from gpu_engine import phase_d_live_worlds as live
        for owner in (0,1):
            with self.subTest(owner=owner):
                self.assertIs(live._own_forced(dict(condition='0 fnt'),owner,True),True)
                self.assertIs(live._own_forced(dict(condition='100/100'),owner,False),False)
                for member,replacement in ((dict(condition='0 fnt'),False),(dict(condition='100/100'),True)):
                    with self.assertRaisesRegex(live.Refusal,'OWN_REQUEST_LAW_DISAGREEMENT'):
                        live._own_forced(member,owner,replacement)

    def test_the_forced_seats_are_the_public_boundary(self):
        request,payload,lines=spikes_ko('p2',peer_installed=True)
        self.assertEqual(tail.replacement_phase(request,payload,lines,simulator_revision=DECEMBER)['forced_seats'],(False,True))
        request,payload,lines=fixture('p2')
        self.assertEqual(tail.replacement_phase(request,payload,lines)['forced_seats'],(False,True))
        payload['sides']['p1']['pokemon'][0]['condition']='0 fnt'
        self.assertEqual(tail.replacement_phase(request,payload,lines)['forced_seats'],(True,True))
        for probe,revision,expected in (('pin_n14_df_faster_intimidate_vs_slower_spikes_ko',DECEMBER,(False,True)),
                                        ('pin_n28_spikes_ko_suspended_request',APRIL,(True,False))):
            request,payload,lines,_=self.captured(probe,revision)
            self.assertEqual(tail.replacement_phase(request,payload,lines,simulator_revision=revision)['forced_seats'],expected)

    def test_facts_reads_the_revision_from_the_public_roots_belief_engine(self):
        request,payload,lines=spikes_ko('p1',peer_installed=True)
        def public(revision):
            return NS(materialization_payload=payload,context=NS(public_materialization_state=NS(belief_engine=NS(simulator_revision=revision))))
        def queued(revision):
            try:return tail.facts(public(revision),request,lines)['replacement']['queued_run_switch']
            except ValueError as error:self.fail(f'the root carrying {revision[:8]} was refused: {error}')
        self.assertEqual(queued(DECEMBER),(False,True))
        self.assertEqual(queued(APRIL),(False,False))
        with self.assertRaisesRegex(ValueError,'PUBLIC_REPLACEMENT_SIMULATOR_REVISION_REQUIRED'):
            tail.facts(NS(materialization_payload=payload),request,lines)
        request,payload,lines=spikes_ko('p1')
        with self.assertRaisesRegex(ValueError,'PUBLIC_REPLACEMENT_SUSPENDED_SWITCH_UNAVAILABLE'):
            tail.facts(public(DECEMBER),request,lines)


    @staticmethod
    def captured(probe,revision):
        """The owner's channel and request captured from the simulator by playing the named effect probe."""
        import json
        from pathlib import Path
        path=Path(__file__).resolve().parent/'fixtures'/'spikes_ko_replacement'/f'{probe}.{revision[:8]}.json'
        doc=json.loads(path.read_text())
        assert doc['simulator_revision']==revision and doc['probe']==probe and doc['other_request_wait'] is True
        return doc['request'],doc['payload'],tuple(doc['lines']),doc

    def test_the_simulators_own_suspended_request_refuses_by_name(self):
        # pin_n28_spikes_ko_suspended_request: faster p1 Electrode and p2 Forretress (Explosion) faint together; p1's
        # Shedinja faints to Spikes and the simulator asks p1 alone while p2's Snorlax stays queued, unseen.
        request,payload,lines,doc=self.captured('pin_n28_spikes_ko_suspended_request',DECEMBER)
        self.assertFalse(any(line.startswith('|switch|p2a:') for line in lines[lines.index('|turn|2'):]))
        self.assertIn('|switch|p2a: Snorlax|Snorlax, M|482/482',doc['continuation'])   # it installs only after p1's next choice
        with self.assertRaisesRegex(ValueError,'^PUBLIC_REPLACEMENT_SUSPENDED_SWITCH_UNAVAILABLE$'):
            tail.replacement_phase(request,payload,lines,simulator_revision=DECEMBER)
        checks,result=tail.inspect_facts(request,payload,lines,simulator_revision=DECEMBER)
        self.assertIsNone(result['replacement'])
        self.assertEqual([c['kind'] for c in checks if c['status']=='TRIGGERED'],['PUBLIC_REPLACEMENT_SUSPENDED_SWITCH_UNAVAILABLE'])
        # The same probe on the April simulator installs Snorlax before Spikes: an ordinary root, unchanged.
        request,payload,lines,_=self.captured('pin_n28_spikes_ko_suspended_request',APRIL)
        self.assertEqual(tail.replacement_phase(request,payload,lines,simulator_revision=APRIL)['queued_run_switch'],(False,False))

    def test_the_simulators_own_installed_peer_request_queues_its_run_switch(self):
        # pin_n14_df_faster_intimidate_vs_slower_spikes_ko: faster p1 Gyarados installs, slower p2 Pineco faints to Spikes.
        # December defers Gyarados' runSwitch (its Intimidate prints after p2's next replacement); April runs it first.
        request,payload,lines,doc=self.captured('pin_n14_df_faster_intimidate_vs_slower_spikes_ko',DECEMBER)
        self.assertFalse(any('Intimidate' in line for line in lines[lines.index('|turn|5'):]))
        self.assertIn('|-ability|p1a: Gyarados|Intimidate|boost',doc['continuation'])
        phase=tail.replacement_phase(request,payload,lines,simulator_revision=DECEMBER)
        self.assertEqual(phase['queued_run_switch'],(True,False))
        request,payload,lines,_=self.captured('pin_n14_df_faster_intimidate_vs_slower_spikes_ko',APRIL)
        self.assertTrue(any('Intimidate' in line for line in lines[lines.index('|turn|5'):]))
        self.assertEqual(tail.replacement_phase(request,payload,lines,simulator_revision=APRIL)['queued_run_switch'],(False,False))

    @staticmethod
    def _residual_after_double_replacement(owner,*,foe_first,intimidate=True,post_upkeep_spikes_ko=False):
        """Explosion double faint -> both sides replace and survive entry (runSwitch drains) -> poison kills
        owner's entrant during residuals -> |upkeep| -> owner gets a replacement request (optionally followed
        by owner's next entrant fainting to Spikes after |upkeep| while foe stayed alive across |upkeep|)."""
        foe='p2' if owner=='p1' else 'p1'
        dead_count=3 if post_upkeep_spikes_ko else 2
        party=[dict(ident=owner+': '+n,details=n+', L100',condition='0 fnt' if i<dead_count else '100/100',
                    active=i==dead_count-1,moves=['tackle']) for i,n in enumerate('abcdef')]
        request=dict(forceSwitch=[True],side=dict(id=owner,pokemon=party))
        own_mons=[dict(species='a',active=False,condition='0 fnt'),
                  dict(species='b',active=not post_upkeep_spikes_ko,condition='0 fnt')]
        if post_upkeep_spikes_ko:own_mons.append(dict(species='c',active=True,condition='0 fnt'))
        payload=dict(turn=4,selfPlayer=owner,selfRequestKind='force-switch',pendingBatonPassSides=[],wishSetTurns={},
            sides={owner:dict(pokemon=own_mons,volatiles=[]),
                   foe:dict(pokemon=[dict(species='g',active=False,condition='0 fnt'),
                                     dict(species='h',active=True,condition='100/100')],volatiles=[])})
        foe_sw=f'|switch|{foe}a: h|h, L100|100/100'
        own_sw=f'|switch|{owner}a: b|b, L100|10/100 psn'
        pair=(foe_sw,own_sw) if foe_first else (own_sw,foe_sw)
        ability=(f'|-ability|{foe}a: h|Intimidate|boost',f'|-unboost|{owner}a: b|atk|1') if intimidate else ()
        lines=('|start',f'|switch|{owner}a: a|a, L100|100/100',f'|switch|{foe}a: g|g, L100|100/100',
            '|turn|3','|upkeep','|turn|4',
            f'|move|{owner}a: a|Tackle|{foe}a: g',f'|move|{foe}a: g|Explosion|{owner}a: a',
            f'|-damage|{owner}a: a|0 fnt',f'|faint|{owner}a: a',f'|faint|{foe}a: g','|',
            *pair,*ability,'|',
            f'|-damage|{owner}a: b|0 fnt|[from] psn',f'|faint|{owner}a: b','|upkeep')
        if post_upkeep_spikes_ko:
            lines+=(f'|switch|{owner}a: c|c, L100|10/100',f'|-damage|{owner}a: c|0 fnt|[from] Spikes',f'|faint|{owner}a: c')
        return request,payload,lines

    def test_residual_faint_after_completed_double_replacement_foe_first_has_no_queued_run_switch(self):
        for owner,expected_forced in (('p1',(True,False)),('p2',(False,True))):
            for intimidate in (True,False):
                for post_ko in (False,True):
                    request,payload,lines=self._residual_after_double_replacement(
                        owner,foe_first=True,intimidate=intimidate,post_upkeep_spikes_ko=post_ko)
                    for revision in (None,APRIL,DECEMBER):
                        with self.subTest(owner=owner,intimidate=intimidate,post_ko=post_ko,revision=revision):
                            phase=tail.replacement_phase(request,payload,lines,simulator_revision=revision)
                            self.assertEqual(phase['queued_run_switch'],(False,False))
                            self.assertFalse(phase['pending_residual'])
                            self.assertEqual(phase['forced_seats'],expected_forced)
                            checks,result=tail.inspect_facts(request,payload,lines,simulator_revision=revision)
                            self.assertIsNotNone(result['replacement'])
                            self.assertFalse(any(row['status']=='TRIGGERED' for row in checks),checks)

    def test_residual_faint_after_completed_double_replacement_owner_first_is_not_refused(self):
        for owner,expected_forced in (('p1',(True,False)),('p2',(False,True))):
            for intimidate in (True,False):
                for post_ko in (False,True):
                    request,payload,lines=self._residual_after_double_replacement(
                        owner,foe_first=False,intimidate=intimidate,post_upkeep_spikes_ko=post_ko)
                    for revision in (None,APRIL,DECEMBER):
                        with self.subTest(owner=owner,intimidate=intimidate,post_ko=post_ko,revision=revision):
                            phase=tail.replacement_phase(request,payload,lines,simulator_revision=revision)
                            self.assertEqual(phase['queued_run_switch'],(False,False))
                            self.assertFalse(phase['pending_residual'])
                            self.assertEqual(phase['forced_seats'],expected_forced)
                            checks,result=tail.inspect_facts(request,payload,lines,simulator_revision=revision)
                            self.assertIsNotNone(result['replacement'])
                            self.assertFalse(any(row['status']=='TRIGGERED' for row in checks),checks)

    def test_chained_post_upkeep_spikes_ko_keeps_peer_run_switch_queued(self):
        for owner,expected_queued,expected_forced in (('p1',(False,True),(True,False)),('p2',(True,False),(False,True))):
            foe='p2' if owner=='p1' else 'p1'
            # Direct residual double faint -> |upkeep| -> peer installs -> owner suffers two consecutive Spikes KOs.
            party=[dict(ident=owner+': '+n,details=n+', L100',condition='0 fnt' if i<3 else '100/100',
                        active=i==2,moves=['tackle']) for i,n in enumerate('abcdef')]
            request=dict(forceSwitch=[True],side=dict(id=owner,pokemon=party))
            payload=dict(turn=4,selfPlayer=owner,selfRequestKind='force-switch',pendingBatonPassSides=[],wishSetTurns={},
                sides={owner:dict(pokemon=[dict(species='a',active=False,condition='0 fnt'),
                                           dict(species='b',active=False,condition='0 fnt'),
                                           dict(species='c',active=True,condition='0 fnt')],volatiles=[]),
                       foe:dict(pokemon=[dict(species='g',active=False,condition='0 fnt'),
                                         dict(species='h',active=True,condition='100/100')],volatiles=[])})
            lines=('|start',f'|switch|{owner}a: a|a, L100|100/100',f'|switch|{foe}a: g|g, L100|100/100',
                '|turn|3','|upkeep','|turn|4',
                f'|move|{owner}a: a|Tackle|{foe}a: g',f'|move|{foe}a: g|Tackle|{owner}a: a','|',
                f'|-damage|{owner}a: a|0 fnt|[from] psn',f'|faint|{owner}a: a',
                f'|-damage|{foe}a: g|0 fnt|[from] Sandstorm',f'|faint|{foe}a: g','|upkeep',
                f'|switch|{foe}a: h|h, L100|100/100',
                f'|switch|{owner}a: b|b, L100|10/100',f'|-damage|{owner}a: b|0 fnt|[from] Spikes',f'|faint|{owner}a: b',
                f'|switch|{owner}a: c|c, L100|10/100',f'|-damage|{owner}a: c|0 fnt|[from] Spikes',f'|faint|{owner}a: c')
            with self.subTest(case='residual_double_faint_chain',owner=owner):
                phase=tail.replacement_phase(request,payload,lines,simulator_revision=DECEMBER)
                self.assertEqual(phase['queued_run_switch'],expected_queued)
                self.assertFalse(phase['pending_residual'])
                self.assertEqual(phase['forced_seats'],expected_forced)
                self.assertEqual(tail.replacement_phase(request,payload,lines,simulator_revision=APRIL)['queued_run_switch'],(False,False))
                with self.assertRaisesRegex(ValueError,'^PUBLIC_REPLACEMENT_SIMULATOR_REVISION_REQUIRED$'):
                    tail.replacement_phase(request,payload,lines)

            # Completed pre-upkeep double replacement -> residual kills BOTH entrants -> |upkeep| -> post-upkeep chain.
            party2=[dict(ident=owner+': '+n,details=n+', L100',condition='0 fnt' if i<4 else '100/100',
                         active=i==3,moves=['tackle']) for i,n in enumerate('abcdef')]
            request2=dict(forceSwitch=[True],side=dict(id=owner,pokemon=party2))
            payload2=dict(turn=4,selfPlayer=owner,selfRequestKind='force-switch',pendingBatonPassSides=[],wishSetTurns={},
                sides={owner:dict(pokemon=[dict(species='a',active=False,condition='0 fnt'),
                                           dict(species='b',active=False,condition='0 fnt'),
                                           dict(species='c',active=False,condition='0 fnt'),
                                           dict(species='d',active=True,condition='0 fnt')],volatiles=[]),
                       foe:dict(pokemon=[dict(species='g',active=False,condition='0 fnt'),
                                         dict(species='h',active=False,condition='0 fnt'),
                                         dict(species='i',active=True,condition='100/100')],volatiles=[])})
            lines2=('|start',f'|switch|{owner}a: a|a, L100|100/100',f'|switch|{foe}a: g|g, L100|100/100',
                '|turn|3','|upkeep','|turn|4',
                f'|move|{owner}a: a|Tackle|{foe}a: g',f'|move|{foe}a: g|Explosion|{owner}a: a',
                f'|-damage|{owner}a: a|0 fnt',f'|faint|{owner}a: a',f'|faint|{foe}a: g','|',
                f'|switch|{foe}a: h|h, L100|10/100 psn',f'|switch|{owner}a: b|b, L100|10/100 psn',
                f'|-ability|{foe}a: h|Intimidate|boost',f'|-unboost|{owner}a: b|atk|1','|',
                f'|-damage|{foe}a: h|0 fnt|[from] psn',f'|faint|{foe}a: h',
                f'|-damage|{owner}a: b|0 fnt|[from] psn',f'|faint|{owner}a: b','|upkeep',
                f'|switch|{foe}a: i|i, L100|100/100',
                f'|switch|{owner}a: c|c, L100|10/100',f'|-damage|{owner}a: c|0 fnt|[from] Spikes',f'|faint|{owner}a: c',
                f'|switch|{owner}a: d|d, L100|10/100',f'|-damage|{owner}a: d|0 fnt|[from] Spikes',f'|faint|{owner}a: d')
            with self.subTest(case='pre_upkeep_then_residual_double_faint_chain',owner=owner):
                phase=tail.replacement_phase(request2,payload2,lines2,simulator_revision=DECEMBER)
                self.assertEqual(phase['queued_run_switch'],expected_queued)
                self.assertFalse(phase['pending_residual'])
                self.assertEqual(phase['forced_seats'],expected_forced)
                self.assertEqual(tail.replacement_phase(request2,payload2,lines2,simulator_revision=APRIL)['queued_run_switch'],(False,False))

            # Chained post-upkeep Spikes KOs while foe's replacement stays suspended: still refused at December.
            payload_susp=copy.deepcopy(payload)
            payload_susp['sides'][foe]['pokemon']=[dict(species='g',active=True,condition='0 fnt')]
            lines_susp=tuple(line for line in lines if line!=f'|switch|{foe}a: h|h, L100|100/100')
            with self.subTest(case='residual_double_faint_chain_suspended',owner=owner):
                with self.assertRaisesRegex(ValueError,'^PUBLIC_REPLACEMENT_SUSPENDED_SWITCH_UNAVAILABLE$'):
                    tail.replacement_phase(request,payload_susp,lines_susp,simulator_revision=DECEMBER)
                self.assertEqual(tail.replacement_phase(request,payload_susp,lines_susp,simulator_revision=APRIL)['queued_run_switch'],(False,False))

    def test_suspended_peer_switches_unchanged_in_both_mirrors(self):
        # Both mirrors (owner='p1' and owner='p2'), both pre-upkeep (Explosion) and post-upkeep (residual double faint).
        for owner in ('p1','p2'):
            foe='p2' if owner=='p1' else 'p1'
            for paid in (False,True):
                request,payload,lines=spikes_ko(owner,peer_installed=False)
                if not paid:
                    t4=lines.index('|turn|4')
                    lines=lines[:t4]+tuple(line for line in lines[t4:] if line!='|upkeep')
                with self.subTest(owner=owner,paid=paid):
                    with self.assertRaisesRegex(ValueError,'^PUBLIC_REPLACEMENT_SUSPENDED_SWITCH_UNAVAILABLE$'):
                        tail.replacement_phase(request,payload,lines,simulator_revision=DECEMBER)
                    checks,result=tail.inspect_facts(request,payload,lines,simulator_revision=DECEMBER)
                    self.assertIsNone(result['replacement'])
                    self.assertIn(dict(kind='PUBLIC_REPLACEMENT_SUSPENDED_SWITCH_UNAVAILABLE',status='TRIGGERED',fatal=True),checks)
                    with self.assertRaisesRegex(ValueError,'^PUBLIC_REPLACEMENT_SIMULATOR_REVISION_REQUIRED$'):
                        tail.replacement_phase(request,payload,lines)
                    self.assertEqual(tail.replacement_phase(request,payload,lines,simulator_revision=APRIL)['queued_run_switch'],(False,False))
        # Captured December suspended fixture mirrored from p1-owned to p2-owned.
        request,payload,lines,_=self.captured('pin_n28_spikes_ko_suspended_request',DECEMBER)
        swap=lambda s:s.replace('p1','__P__').replace('p2','p1').replace('__P__','p2')
        m_lines=tuple(swap(line) for line in lines)
        m_request=copy.deepcopy(request);m_request['side']['id']='p2';m_request['side']['name']='p2'
        for mon in m_request['side']['pokemon']:mon['ident']=swap(mon['ident'])
        m_payload=dict(payload,selfPlayer='p2',sides=dict(p1=payload['sides']['p2'],p2=payload['sides']['p1']))
        with self.assertRaisesRegex(ValueError,'^PUBLIC_REPLACEMENT_SUSPENDED_SWITCH_UNAVAILABLE$'):
            tail.replacement_phase(m_request,m_payload,m_lines,simulator_revision=DECEMBER)
        with self.assertRaisesRegex(ValueError,'^PUBLIC_REPLACEMENT_SIMULATOR_REVISION_REQUIRED$'):
            tail.replacement_phase(m_request,m_payload,m_lines)
        self.assertEqual(tail.replacement_phase(m_request,m_payload,m_lines,simulator_revision=APRIL)['queued_run_switch'],(False,False))

    def test_completed_midturn_single_replacement_before_move_is_not_resurrected(self):
        # Pre-upkeep: foe voluntarily switches into a Spikes KO and finishes replacing before owner's move KOs
        # owner alone, then owner's replacement faints to Spikes. No simultaneous episode existed.
        for owner,expected_forced in (('p1',(True,False)),('p2',(False,True))):
            foe='p2' if owner=='p1' else 'p1'
            party=[dict(ident=owner+': '+n,details=n+', L100',condition='0 fnt' if i<2 else '100/100',
                        active=i==1,moves=['tackle']) for i,n in enumerate('abcdef')]
            request=dict(forceSwitch=[True],side=dict(id=owner,pokemon=party))
            payload=dict(turn=4,selfPlayer=owner,selfRequestKind='force-switch',pendingBatonPassSides=[],wishSetTurns={},
                sides={owner:dict(pokemon=[dict(species='a',active=False,condition='0 fnt'),
                                           dict(species='b',active=True,condition='0 fnt')],volatiles=[]),
                       foe:dict(pokemon=[dict(species='g',active=False,condition='100/100'),
                                         dict(species='h',active=False,condition='0 fnt'),
                                         dict(species='i',active=True,condition='100/100')],volatiles=[])})
            lines=('|start',f'|switch|{owner}a: a|a, L100|100/100',f'|switch|{foe}a: g|g, L100|100/100',
                '|turn|3','|upkeep','|turn|4',
                f'|switch|{foe}a: h|h, L100|10/100',f'|-damage|{foe}a: h|0 fnt|[from] Spikes',f'|faint|{foe}a: h',
                f'|switch|{foe}a: i|i, L100|100/100',
                f'|move|{owner}a: a|Explosion|{foe}a: i',f'|-immune|{foe}a: i',f'|faint|{owner}a: a',
                f'|switch|{owner}a: b|b, L100|10/100',f'|-damage|{owner}a: b|0 fnt|[from] Spikes',f'|faint|{owner}a: b')
            for revision in (None,APRIL,DECEMBER):
                with self.subTest(owner=owner,revision=revision):
                    phase=tail.replacement_phase(request,payload,lines,simulator_revision=revision)
                    self.assertEqual(phase['queued_run_switch'],(False,False))
                    self.assertTrue(phase['pending_residual'])
                    self.assertEqual(phase['forced_seats'],expected_forced)


if __name__=='__main__':unittest.main()
