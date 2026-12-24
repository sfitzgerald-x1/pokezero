"""Saved-packet decoding only; native collector and all real inputs replaced."""
import copy
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from gpu_engine import finite_stream_comparison_saved as saved


class SavedConstructorComparisonTests(unittest.TestCase):
    def test_actual_checkpoint_mask_names_build_exact_public_encoder_masks(self):
        from pokezero.recorded_mirror_roots import CHAMPION_CONTRACT
        masks = CHAMPION_CONTRACT['feature_masks']
        actual = saved.champion_feature_masks(masks)
        for name, value in masks.items():
            self.assertEqual(getattr(actual,
                'opponent_tendency_stats_block' if name == 'stats_block' else name), value)

    def test_reference_config_explicitly_uses_champion_v4_layout_and_original_vocabulary(self):
        from pokezero.recorded_mirror_roots import CHAMPION_CONTRACT
        vocabulary=object()
        config=saved.champion_env_config(showdown_root='/not-opened',node='not-run',vocabulary=vocabulary,
            masks=CHAMPION_CONTRACT['feature_masks'])
        spec=config.observation_spec
        self.assertEqual((spec.schema_version,spec.token_count,spec.numeric_feature_count,spec.categorical_feature_count),
            ('pokezero.observation.v4',23,132,41))
        self.assertEqual(spec.transition_token_count,0)
        self.assertIs(config.category_vocab,vocabulary)
        self.assertEqual(config.feature_masks.transition_token_budget,0)

    def original_pool(self, path, *, corrupt=None):
        from gpu_engine import source_provenance
        arrays={name:np.ones((2,6),np.int32) for name in source_provenance._POOL_STATE_FIELDS}
        arrays.update(level=np.tile([[73],[81]],(1,6)), moves=np.tile([1,2,0,0],(2,6,1)),
            pp=np.ones((2,6,4),np.int32),types=np.ones((2,6,2),np.int32),
            stats=np.ones((2,6,6),np.int32),nature=np.tile([1,2,1,2,1,2],(2,1)),
            evs=np.tile([4,8,12,16,20,24],(2,6,1)),ivs=np.arange(72).reshape(2,6,6)%32)
        if corrupt is not None:arrays['ivs']=corrupt
        vocabulary=dict(species=['_none','mew'],moves=['_none','tackle','hiddenpowerfire'],
            items=['_none','leftovers'],abilities=['_none','synchronize'],natures=['_none','jolly','serious'])
        arrays['metadata_utf8']=np.frombuffer(json.dumps(dict(vocabulary=vocabulary)).encode(),np.uint8)
        np.savez_compressed(path,**arrays)
        return source_provenance.load_constructor_pool(path),hashlib.sha256(path.read_bytes()).hexdigest()

    def test_real_production_loader_and_original_IV_snapshot_supply_exact_packed_parties(self):
        comparison=saved.comparison
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'original.npz';pool,sha=self.original_pool(path)
            self.assertNotIn('ivs',pool.arrays)  # Exercise the actual production omission.
            identity=(pool.receipt_json,pool.receipt_sha256,set(pool.arrays))
            sidecar=comparison.load_original_ivs(path,pool,expected_pool_sha256=sha)
            genders=np.array([[2,1,0,2,1,0],[1,0,2,1,0,2]],np.int32)
            happiness=np.arange(12,dtype=np.int32).reshape(2,6)+117
            parties=comparison.pool_sets(pool,[1,0],genders,happiness,original_ivs=sidecar)
            stats=('hp','atk','def','spa','spd','spe')
            expected=[]
            for side,team in enumerate((1,0)):
                expected.append([dict(species='mew',level=(73,81)[team],moves=['tackle','hiddenpowerfire'],
                    item='leftovers',ability='synchronize',nature=('jolly','serious')[slot%2],
                    ivs=dict(zip(stats,((team*36+slot*6+column)%32 for column in range(6)))),
                    evs=dict(zip(stats,(4,8,12,16,20,24))),
                    gender={0:'N',1:'M',2:'F'}[int(genders[side,slot])],happiness=117+side*6+slot)
                    for slot in range(6)])
            self.assertEqual(parties,expected)
            self.assertEqual(list(parties[0][0]['ivs'].values()),[4,5,6,7,8,9])
            with patch.object(comparison.subprocess,'check_output',return_value='["party1","party2"]') as pack:
                comparison.pack_sets(parties,showdown_root='/not-opened',node='not-run')
            self.assertEqual(json.loads(pack.call_args.kwargs['input']),expected)
            self.assertIn('Teams.pack',pack.call_args.args[0][2])
            self.assertNotIn('Teams.generate',pack.call_args.args[0][2])
            self.assertEqual((pool.receipt_json,pool.receipt_sha256,set(pool.arrays)),identity)
            with self.assertRaises(ValueError):sidecar.values(pool).setflags(write=True)
            with self.assertRaisesRegex(ValueError,'SNAPSHOT_REQUIRED'):
                comparison.pool_sets(pool,[1,0],genders,happiness)
            with self.assertRaisesRegex(ValueError,'BINDING_CHANGED'):
                replace(sidecar,archive_bytes=sidecar.archive_bytes+b'corrupt').values(pool)
            other,other_sha=self.original_pool(Path(tmp)/'foreign.npz',corrupt=np.full((2,6,6),7))
            with self.assertRaisesRegex(ValueError,'ARCHIVE_CHANGED'):
                comparison.load_original_ivs(Path(tmp)/'foreign.npz',other,expected_pool_sha256=sha)
            with self.assertRaisesRegex(ValueError,'BINDING_CHANGED'):
                comparison.load_original_ivs(Path(tmp)/'foreign.npz',pool,expected_pool_sha256=other_sha)
            with self.assertRaisesRegex(ValueError,'original pool binding differs'):
                saved.compare_saved(dict(pool_receipt=dict(pool_sha256=other_sha)),pool,None,
                    showdown_root='/not-opened',node='not-run',native_seed_start=700,original_ivs=sidecar)

    def test_corrupt_original_IV_dtype_shape_or_range_never_defaults_to31(self):
        with tempfile.TemporaryDirectory() as tmp:
            for index,ivs in enumerate((np.full((2,6,6),32),np.full((2,6,6),-1),
                    np.full((2,6,6),30.5),np.full((2,6,5),30))):
                path=Path(tmp)/f'bad-{index}.npz';pool,sha=self.original_pool(path,corrupt=ivs)
                with self.subTest(index=index),self.assertRaisesRegex(ValueError,'LITERAL_ORIGINAL_POOL_IVS'):
                    saved.comparison.load_original_ivs(path,pool,expected_pool_sha256=sha)

    # Gen 3 W05 current layout: the saved multihit copy is [B,2,20] int32 with each column inside its bound (column 0
    # below 8, column 19 below 4). Columns 7 and 8 carry Beat Up's sixth critical and damage rolls.
    MULTIHIT_DRAWS=[[[5]+[0]*6+[14,15]+[0]*11,[0]*20],[[0]*20,[0]*19+[3]]]
    # Gen 3 wave 3: W08's four slot leaves and saved landing rolls, then W12's action count, each [B,2]. Root 0 has one
    # pending delayed attack on seat 1; every empty slot is exactly 0 / 0 / 0 / -1.
    WAVE3=dict(future_counter=[[0,2],[0,0]],future_move=[[0,7],[0,0]],future_damage=[[0,91],[0,0]],
        future_source=[[-1,3],[-1,-1]],delayed_accuracy_draws=[[0,99],[0,0]],active_move_actions=[[1,0],[0,4]])

    # Gen 3 W06's ten lock leaves (per-lane shapes), restated from the frozen layout.
    LOCK_LEAVES=dict(locked_move=(2,6,5),locked_counter=(2,6,5),locked_aux=(2,6,5),bide_damage=(2,6),bide_source=(2,6),
        locked_stamp=(2,6,5),lock_clock=(2,6),charge_stamp=(2,6),recharge_stamp=(2,6),lock_fatigue_draws=(2,))
    # Gen 3 W18 current layout: the saved crit_third copy is [B,2,6] int32, each cell below 3; nonzero, different per root.
    CRIT_THIRD_DRAWS=[[[2]+[0]*5,[0]*6],[[0]*6,[0]*5+[1]]]

    # Gen 3 wave 7: W10's three restriction leaves, then W11's Lock-On pair, each [B,2,6], with their neutral values.
    WAVE7=dict(taunt_counter=0,disable_counter=0,disable_move=0,lock_on_counter=0,lock_on_target=-1)
    W25 = ('last_attacked_move','last_attacker','prev_attacked_move','prev_attacker','caller_pick_draws','metronome_draws')
    W26 = ('mimic_restore','pp_ups','last_used_move','last_used_type','conversion_type_draws')
    W21=('quick_claw_draw','held_extra_draws')
    W17=('fury_cutter_mult','fury_cutter_turns','party_order')

    def assertNeutralWave7(self,state,names=None):
        for name in self.WAVE7 if names is None else names:
            np.testing.assert_array_equal(getattr(state,name),np.full((1,2,6),self.WAVE7[name],np.int32),err_msg=name)

    def packet(self):
        actual={name:[[0],[0]] for name in saved.BattleState._fields}
        for name,shape in self.LOCK_LEAVES.items():
            actual[name]=np.full((2,*shape),-1 if name=='bide_source' else 0,np.int32).tolist()
        for name,neutral in self.WAVE7.items():
            actual[name]=np.full((2,2,6),neutral,np.int32).tolist()
        actual['hp']=[[[341]*6,[287]*6],[[193]*6,[211]*6]]
        actual['multihit_draws']=copy.deepcopy(self.MULTIHIT_DRAWS)
        actual.update(copy.deepcopy(self.WAVE3))
        # Gen 3 W17 current layout: the saved party order is validated against the roster and active it describes.
        actual['species']=[[[1]*6,[1]*6]]*2
        actual['active']=[[0,0],[0,0]]
        actual['party_order']=[[list(range(6)),list(range(6))]]*2
        for name in self.W17[:2]:
            actual[name]=np.zeros((2,2,6),np.int32).tolist()
        # Gen 3 W21 current layout: the kept Quick Claw draw ([B], -1 = no roll) and the saved held_extra copy.
        actual['quick_claw_draw']=[-1,4]
        actual['held_extra_draws']=np.zeros((2,2,15),np.int32).tolist()
        actual['crit_third_draws']=copy.deepcopy(self.CRIT_THIRD_DRAWS)
        actual['last_item']=[[0,1],[2,0]]
        actual['entry_pending']=[[True,True]]*2
        for name in self.W25:
            shape=(2,2) if name.endswith('_draws') else (2,2,6)
            actual[name]=np.full(shape,-1 if name.endswith('_attacker') else 0,np.int32).tolist()
        actual['bounce_accuracy_draws']=[[0,0],[0,0]]   # Gen 3 batch W27: [B,2]
        observations=[]
        for side in (0,1):
            value={name:np.zeros((2,*shape),np.float32 if name=='numeric_features' else
                bool if name.endswith('mask') else np.int32).tolist()
                for name,shape in saved.comparison.SHAPES.items()}
            value['admitted']=[side==0,side==1]
            observations.append(value)
        return dict(original_denominator=2,cohort=[dict(stream_id=101,team_indices=[0,1]),
            dict(stream_id=102,team_indices=[2,3])],initial_engine_state=actual,
            initial_frame_input_witness=dict(owner_full_words=np.zeros((2,2,1,64,16),np.int32).tolist(),
                owner_full_valid=np.zeros((2,2,1,64),bool).tolist(),owner_full_more=np.zeros((2,2,1),bool).tolist()),
            initial_owner_observations=observations)

    def test_missing_actual_constructor_packets_stay_unknown_without_native_call(self):
        packet=self.packet();packet.pop('initial_engine_state')
        with patch.object(saved.comparison,'collect_constructors') as collect:
            result=saved.compare_saved(packet,None,None,showdown_root='/not-read',node='not-run',native_seed_start=700)
            collect.assert_not_called()
        self.assertEqual(result['summary']['original_owner_views'],4)
        self.assertEqual(result['summary']['state_counts'],{'UNKNOWN':2})
        self.assertTrue(all(row['error']['type']=='MISSING_ACTUAL_CONSTRUCTOR_CAPTURE' for row in result['rows']))

    def test_direct_state_decode_and_per_owner_admission_preserve_fixed_seed_ordinal(self):
        packet=self.packet();original=copy.deepcopy(packet)
        calls=[]
        def collect(pool,teams,state,captured,catalog,**kwargs):
            index=len(calls);calls.append((teams,state,captured,kwargs))
            self.assertEqual(kwargs['native_seed_start'],700+index)
            self.assertEqual(kwargs['root_ids'],[101+index])
            self.assertEqual(teams,[packet['cohort'][index]['team_indices']])
            np.testing.assert_array_equal(state.hp,np.asarray(packet['initial_engine_state']['hp'])[index:index+1])
            for name in self.W17+self.W21:
                np.testing.assert_array_equal(getattr(state,name),np.asarray(packet['initial_engine_state'][name])[index:index+1])
            np.testing.assert_array_equal(state.multihit_draws,np.asarray(self.MULTIHIT_DRAWS)[index:index+1])
            for name,value in self.WAVE3.items():
                np.testing.assert_array_equal(getattr(state,name),np.asarray(value)[index:index+1],err_msg=name)
            np.testing.assert_array_equal(state.quick_claw_draw,[(-1,4)[index]])
            np.testing.assert_array_equal(state.last_item,[[0,1],[2,0]][index:index+1])
            np.testing.assert_array_equal(state.crit_third_draws,np.asarray(self.CRIT_THIRD_DRAWS)[index:index+1])
            owners=kwargs['engine_observations']
            self.assertIsNone(owners[1-index])
            self.assertEqual(owners[index]['numeric_features'].dtype,np.float32)
            self.assertEqual(owners[index]['categorical_ids'].dtype,np.int32)
            self.assertEqual(owners[index]['attention_mask'].dtype,np.bool_)
            self.assertEqual(owners[index]['numeric_features'].shape,(1,23,132))
            return dict(rows=[dict(root_id=101+index,state_status='UNKNOWN',owners=[])])
        with patch.object(saved.comparison,'collect_constructors',side_effect=collect):
            result=saved.compare_saved(packet,None,None,showdown_root='/not-read',node='not-run',native_seed_start=700)
        self.assertEqual(len(calls),2)
        self.assertEqual(result['summary']['original_roots'],2)
        self.assertEqual(packet,original)

    def test_k_layout_without_multihit_copy_decodes_with_zero_bank_and_malformed_current_copy_refuses(self):
        # K's complete 83-field layout (before Gen 3 W05's saved multihit copy) with K's literal [B] bool pending flags.
        # Wave 3 (self.WAVE3), Wave 4 (W16's stockpile_layers), Wave 5 (self.LOCK_LEAVES), Wave 6 (W19), Wave 7 (W10 + W11),
        # W17, W21, W18, W24, W26, W27 and W25 postdate K too.
        packet=self.packet()
        for name in ('multihit_draws',*self.WAVE3,'stockpile_layers',*self.LOCK_LEAVES,'nature','item_pick_draws',
                     *self.WAVE7,*self.W17,*self.W21,'crit_third_draws','last_item',*self.W26,'bounce_accuracy_draws',*self.W25):
            packet['initial_engine_state'].pop(name)
        packet['initial_engine_state']['pending_residual']=[False,False]
        packet['initial_engine_state']['entry_pending']=[[True,True],[True,True]]
        self.assertEqual(len(packet['initial_engine_state']),83)
        self.assertIn('residual_tie_draws',packet['initial_engine_state'])
        original=copy.deepcopy(packet);calls=[]
        def collect(pool,teams,state,captured,catalog,**kwargs):
            index=len(calls);calls.append(index)
            self.assertEqual(kwargs['native_seed_start'],700+index)
            self.assertEqual(kwargs['root_ids'],[101+index])
            np.testing.assert_array_equal(state.hp,np.asarray(packet['initial_engine_state']['hp'])[index:index+1])
            np.testing.assert_array_equal(state.multihit_draws,np.zeros((1,2,20),np.int32))
            np.testing.assert_array_equal(state.stockpile_layers,np.zeros((1,2,6),np.int32))
            np.testing.assert_array_equal(state.nature,np.zeros((1,2,6),np.int32))
            np.testing.assert_array_equal(state.item_pick_draws,np.zeros((1,2),np.int32))
            self.assertNeutralWave7(state)
            np.testing.assert_array_equal(state.party_order,[[list(range(6))]*2])   # a constructor capture: no installs
            np.testing.assert_array_equal(state.quick_claw_draw,np.full((1,),-1,np.int32))
            np.testing.assert_array_equal(state.held_extra_draws,np.zeros((1,2,15),np.int32))
            np.testing.assert_array_equal(state.crit_third_draws,np.zeros((1,2,6),np.int32))
            np.testing.assert_array_equal(state.last_item,np.zeros((1,2),np.int32))
            np.testing.assert_array_equal(state.mimic_restore,np.full((1,2,6,4),-1,np.int8))      # W26's neutral values
            np.testing.assert_array_equal(state.conversion_type_draws,np.zeros((1,2),np.int32))
            for name in self.W25:
                shape=(1,2) if name.endswith('_draws') else (1,2,6)
                np.testing.assert_array_equal(getattr(state,name),np.full(shape,-1 if name.endswith('_attacker') else 0,np.int32))
            np.testing.assert_array_equal(state.bounce_accuracy_draws,np.zeros((1,2),np.int32))
            return dict(rows=[dict(root_id=101+index,state_status='UNKNOWN',owners=[])])
        with patch.object(saved.comparison,'collect_constructors',side_effect=collect):
            result=saved.compare_saved(packet,None,None,showdown_root='/not-read',node='not-run',native_seed_start=700)
        self.assertEqual(calls,[0,1])
        self.assertEqual([row['root_id'] for row in result['rows']],[101,102])
        self.assertEqual(packet,original)
        # A current packet whose multihit copy is not [B,2,20] in-bound integers refuses before any native work; it is
        # never decoded as the K layout.
        for bad in ([[0],[0]],np.zeros((2,2,19),np.int32).tolist(),np.full((2,2,20),0.0).tolist(),
                [[[True]+[0]*19,[0]*20],[[0]*20,[0]*20]],[[[8]+[0]*19,[0]*20],[[0]*20,[0]*20]]):
            packet=self.packet();packet['initial_engine_state']['multihit_draws']=bad
            with self.subTest(bad=np.asarray(bad).shape),patch.object(saved.comparison,'collect_constructors') as collect:
                with self.assertRaisesRegex(ValueError,'multihit_draws'):
                    saved.compare_saved(packet,None,None,showdown_root='/not-read',node='not-run',native_seed_start=700)
                collect.assert_not_called()
        # Gen 3 W17: a poisoned, active-mismatched or wrongly shaped current order refuses the same way.
        good=[list(range(6))]*2
        for bad in ([good,[[-1]*6,list(range(6))]],[good,[[1,0,2,3,4,5],list(range(6))]],[good],[[0],[0]]):
            packet=self.packet();packet['initial_engine_state']['party_order']=bad
            with self.subTest(order=bad),patch.object(saved.comparison,'collect_constructors') as collect:
                with self.assertRaises(ValueError):
                    saved.compare_saved(packet,None,None,showdown_root='/not-read',node='not-run',native_seed_start=700)
                collect.assert_not_called()

    def test_wave4_layout_decodes_with_neutral_lock_leaves_and_refuses_an_unordered_lock_pair(self):
        # Gen 3 W06: the complete Wave 4 layout (91 fields) keeps its multihit/wave3/wave4 leaves and gains the ten lock
        # leaves as neutral. A mon with a live charge_move and a live recharge_counter has two locks whose order Wave 4
        # never recorded: refused.
        packet=self.packet()
        for name in (*self.LOCK_LEAVES,'nature','item_pick_draws',*self.WAVE7,*self.W17,*self.W21,'crit_third_draws','last_item',*self.W26,'bounce_accuracy_draws',*self.W25):packet['initial_engine_state'].pop(name)
        packet['initial_engine_state']['pending_residual']=[False,False]
        packet['initial_engine_state']['entry_pending']=[[True,True],[True,True]]
        self.assertEqual(len(packet['initial_engine_state']),91)
        original=copy.deepcopy(packet);calls=[]
        def collect(pool,teams,state,captured,catalog,**kwargs):
            index=len(calls);calls.append(index)
            np.testing.assert_array_equal(state.multihit_draws,np.asarray(self.MULTIHIT_DRAWS)[index:index+1])
            for name,shape in self.LOCK_LEAVES.items():
                np.testing.assert_array_equal(getattr(state,name),
                    np.full((1,*shape),-1 if name=='bide_source' else 0,np.int32),err_msg=name)
            self.assertNeutralWave7(state)
            return dict(rows=[dict(root_id=101+index,state_status='UNKNOWN',owners=[])])
        with patch.object(saved.comparison,'collect_constructors',side_effect=collect):
            result=saved.compare_saved(packet,None,None,showdown_root='/not-read',node='not-run',native_seed_start=700)
        self.assertEqual(calls,[0,1])
        self.assertEqual([row['root_id'] for row in result['rows']],[101,102])
        self.assertEqual(packet,original)
        for name in ('charge_move','recharge_counter'):packet['initial_engine_state'][name]=[[1],[0]]
        with patch.object(saved.comparison,'collect_constructors') as collect:
            with self.assertRaisesRegex(ValueError,'ambiguous historical lock order'):
                saved.compare_saved(packet,None,None,showdown_root='/not-read',node='not-run',native_seed_start=700)
            collect.assert_not_called()
        # Nine of the ten leaves are no layout: UNKNOWN for every root, no native work.
        packet=self.packet();packet['initial_engine_state'].pop('locked_stamp')
        with patch.object(saved.comparison,'collect_constructors') as collect:
            result=saved.compare_saved(packet,None,None,showdown_root='/not-read',node='not-run',native_seed_start=700)
            collect.assert_not_called()
        self.assertEqual(result['summary']['state_counts'],{'UNKNOWN':2})

    def test_wave3_intermediate_layouts_decode_neutral_and_partial_or_malformed_ones_refuse(self):
        neutral={name:-1 if name=='future_source' else 0 for name in self.WAVE3}
        w08=tuple(self.WAVE3)[:5]
        later=('stockpile_layers',*self.LOCK_LEAVES,'nature','item_pick_draws',*self.WAVE7,*self.W17,*self.W21,'crit_third_draws','last_item',*self.W26,'bounce_accuracy_draws',*self.W25)
        for dropped,count in (((*self.WAVE3,*later),84),(('active_move_actions',*later),89)):
            packet=self.packet();state_packet=packet['initial_engine_state']
            for name in dropped:state_packet.pop(name)
            state_packet['pending_residual']=[False,False]
            state_packet['entry_pending']=[[True,True],[True,True]]
            self.assertEqual(len(state_packet),count)
            calls=[]
            def collect(pool,teams,state,captured,catalog,**kwargs):
                index=len(calls);calls.append(index)
                np.testing.assert_array_equal(state.multihit_draws,np.asarray(self.MULTIHIT_DRAWS)[index:index+1])
                for name,value in self.WAVE3.items():
                    expected=np.full((1,2),neutral[name]) if name in dropped else np.asarray(value)[index:index+1]
                    np.testing.assert_array_equal(getattr(state,name),expected,err_msg=name)
                self.assertNeutralWave7(state)
                return dict(rows=[dict(root_id=101+index,state_status='UNKNOWN',owners=[])])
            with self.subTest(fields=count),patch.object(saved.comparison,'collect_constructors',side_effect=collect):
                saved.compare_saved(packet,None,None,showdown_root='/not-read',node='not-run',native_seed_start=700)
                self.assertEqual(calls,[0,1])
        # Any partial wave-3 layout is not an accepted schema: every root stays UNKNOWN and nothing is decoded.
        for dropped in (*((name,) for name in w08),*((name,'active_move_actions') for name in w08),w08):
            packet=self.packet()
            for name in dropped:packet['initial_engine_state'].pop(name)
            with self.subTest(partial=dropped),patch.object(saved.comparison,'collect_constructors') as collect:
                result=saved.compare_saved(packet,None,None,showdown_root='/not-read',node='not-run',native_seed_start=700)
                self.assertEqual(result['summary']['state_counts'],{'UNKNOWN':2});collect.assert_not_called()
        # A malformed leaf, or slot leaves that contradict each other, refuse before any native work.
        for name,bad,message in ((
                'delayed_accuracy_draws',[[100,0],[0,0]],'delayed_accuracy_draws'),
                ('future_counter',[[0,True],[0,0]],'future_counter'),('future_source',[[-1,6],[-1,-1]],'future_source'),
                ('active_move_actions',[[0],[0]],'active_move_actions'),
                ('future_source',[[0,3],[-1,-1]],'contradictory saved delayed-attack slot'),
                ('future_move',[[0,0],[0,0]],'contradictory saved delayed-attack slot')):
            packet=self.packet();packet['initial_engine_state'][name]=bad
            with self.subTest(name=name,bad=bad),patch.object(saved.comparison,'collect_constructors') as collect:
                with self.assertRaisesRegex(ValueError,message):
                    saved.compare_saved(packet,None,None,showdown_root='/not-read',node='not-run',native_seed_start=700)
                collect.assert_not_called()

    def test_wave5_wave6_and_w10_layouts_decode_with_neutral_wave7_leaves_and_partial_ones_refuse(self):
        # The complete layouts between Wave 5 and the current one keep every leaf they store and gain the later ones as
        # neutral. No I2 berry is held here, so the unset natures decode.
        w10=('taunt_counter','disable_counter','disable_move');w11=('lock_on_counter','lock_on_target')
        for dropped,count in ((('nature','item_pick_draws',*self.WAVE7),101),(tuple(self.WAVE7),103),(w11,106),((),108),((),111),((),113),((),114)):
            dropped+=('last_item',*self.W26,'bounce_accuracy_draws',*self.W25)
            if count<114:dropped+=('crit_third_draws',)
            if count<113:dropped+=self.W21
            if count<111:dropped+=self.W17
            packet=self.packet();state_packet=packet['initial_engine_state']
            state_packet['item_pick_draws']=[[3,59],[0,1]]
            state_packet['taunt_counter']=np.full((2,2,6),1,np.int32).tolist()
            for name in dropped:state_packet.pop(name)
            state_packet['pending_residual']=[False,False]
            self.assertEqual(len(state_packet),count)
            calls=[]
            def collect(pool,teams,state,captured,catalog,**kwargs):
                index=len(calls);calls.append(index)
                self.assertNeutralWave7(state,[name for name in self.WAVE7 if name in dropped])
                np.testing.assert_array_equal(state.party_order,[[list(range(6))]*2])
                expected = self.CRIT_THIRD_DRAWS[index:index+1] if count == 114 else np.zeros((1,2,6),np.int32)
                np.testing.assert_array_equal(state.crit_third_draws,expected)
                np.testing.assert_array_equal(state.last_item,np.zeros((1,2),np.int32))
                for name in self.W21:
                    neutral=[-1] if name=='quick_claw_draw' else np.zeros((1,2,15),np.int32)
                    np.testing.assert_array_equal(getattr(state,name),neutral if name in dropped else state_packet[name][index:index+1])
                for name in self.W17[:2]:
                    np.testing.assert_array_equal(getattr(state,name),np.zeros((1,2,6),np.int32))
                if 'taunt_counter' not in dropped:
                    np.testing.assert_array_equal(state.taunt_counter,np.ones((1,2,6),np.int32))
                np.testing.assert_array_equal(state.item_pick_draws,
                    np.zeros((1,2)) if 'item_pick_draws' in dropped else np.asarray([[3,59],[0,1]])[index:index+1])
                return dict(rows=[dict(root_id=101+index,state_status='UNKNOWN',owners=[])])
            with self.subTest(fields=count),patch.object(saved.comparison,'collect_constructors',side_effect=collect):
                saved.compare_saved(packet,None,None,showdown_root='/not-read',node='not-run',native_seed_start=700)
                self.assertEqual(calls,[0,1])
        # One leaf of either group missing, or W11's pair without W10's three, is no layout.
        for dropped in (*((name,*self.W17,*self.W21,'crit_third_draws','last_item',*self.W26,'bounce_accuracy_draws',*self.W25) for name in self.WAVE7),(*w10,*self.W17,*self.W21,'crit_third_draws','last_item',*self.W26,'bounce_accuracy_draws',*self.W25),
                        *((name,*self.W21,'crit_third_draws','last_item',*self.W26,'bounce_accuracy_draws',*self.W25) for name in self.W17),*((name,) for name in self.W21)):
            packet=self.packet()
            for name in dropped:packet['initial_engine_state'].pop(name)
            with self.subTest(partial=dropped),patch.object(saved.comparison,'collect_constructors') as collect:
                result=saved.compare_saved(packet,None,None,showdown_root='/not-read',node='not-run',native_seed_start=700)
                self.assertEqual(result['summary']['state_counts'],{'UNKNOWN':2});collect.assert_not_called()

    def test_duplicate_or_dropped_original_roster_rejected_before_any_native_work(self):
        packet=self.packet();packet['original_denominator']=3
        with patch.object(saved.comparison,'collect_constructors') as collect:
            with self.assertRaisesRegex(ValueError,'original finite cohort'):
                saved.compare_saved(packet,None,None,showdown_root='/not-read',node='not-run',native_seed_start=700)
            collect.assert_not_called()

    def test_legacy_constructor_capture_preserves_roots_and_refuses_only_missing_pending_bank(self):
        fixture=json.loads((Path(__file__).parent/'fixtures/state_schemas/pre_shed_skin_6caf071b.json').read_text())
        packet=self.packet()
        packet['initial_engine_state']={name:np.repeat(np.asarray(value),2,axis=0).tolist()
            for name,value in fixture['packet'].items()}
        self.assertNotIn('shed_skin_draws',packet['initial_engine_state'])
        for pending in ([False,False],[True,False],[False,True],[True,True]):
            packet['initial_engine_state']['pending_residual']=pending
            original=copy.deepcopy(packet);calls=[]
            def collect(pool,teams,state,captured,catalog,**kwargs):
                index=kwargs['root_ids'][0]-101;calls.append(index)
                self.assertFalse(pending[index])
                self.assertEqual(kwargs['native_seed_start'],700+index)
                self.assertEqual(state.hp.shape,(1,2,6))
                np.testing.assert_array_equal(state.shed_skin_draws,np.zeros((1,2),np.int32))
                np.testing.assert_array_equal(state.queued_switch_target,np.full((1,2),-1,np.int32))
                np.testing.assert_array_equal(state.queued_run_switch,np.zeros((1,2),np.bool_))
                for name,value in packet['initial_engine_state'].items():
                    actual = getattr(state, name)
                    if name == 'effect_draws':
                        np.testing.assert_array_equal(actual[..., 4], np.zeros((1, 2), np.int32))
                        actual = actual[..., :4]
                    np.testing.assert_array_equal(actual,np.asarray(value)[index:index+1])
                return dict(rows=[dict(root_id=101+index,state_status='UNKNOWN',owners=[])])
            with patch.object(saved.comparison,'collect_constructors',side_effect=collect):
                result=saved.compare_saved(packet,None,None,showdown_root='/not-read',node='not-run',native_seed_start=700)
            self.assertEqual(calls,[i for i,p in enumerate(pending) if not p])
            self.assertEqual([row['root_id'] for row in result['rows']],[101,102])
            for index,row in enumerate(result['rows']):
                if pending[index]:self.assertEqual(row['error']['type'],'MISSING_SAVED_SHED_SKIN_BLOCK')
            self.assertEqual(packet,original)


if __name__=='__main__':
    unittest.main()
