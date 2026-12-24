"""Measured dead-slot stage correction, tiny original default components only."""
from _showdown_root import engine_showdown_root_str
import ast
from functools import partial
import hashlib
from pathlib import Path
import subprocess
import sys
import types
import unittest

import jax
import jax.numpy as j
import numpy as np
from gpu_engine import transition as tr,state,mechanics,multihit,held_extra,party_order,request_law
from gen3_w21_delta import before_w21_transition
from gpu_engine_transition_certification import CURRENT_TRANSITION
from test_gpu_engine_runswitch_speed_transition_delta import CURRENT_TRANSITION_SHA256,GEN3_TRANSITION_DELTA,PART3_TRANSITION_DELTA,SPEED_DELTA,PREVIOUS_TRANSITION_SHA256,undo as undo_transition_delta
import test_gpu_engine_self_destruct as destruct
import test_gpu_engine_weather as weather
import test_gpu_engine_entry as entry

BASE='5461516a5e80b4c97ff9ea4f7c7ac8a536457a82'


class FaintBoostResetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_source=subprocess.check_output(['git','show',BASE+':gpu_engine/transition.py'],text=True)
        cls.old=types.ModuleType('gpu_engine._original_faint_boost_fixture')
        cls.old.__package__='gpu_engine';sys.modules[cls.old.__name__]=cls.old
        exec(compile(cls.old_source,'<original546-transition>','exec'),vars(cls.old))
        # Only the historical transition omits W22's required transformed flag.
        held = cls.old.held
        cls.old.held = types.SimpleNamespace(**vars(held))
        cls.old.held.defense_modifier = partial(held.defense_modifier, transformed=False)
        # This transition predates the Toxic SwitchIn callback and still calls
        # the sleep-only helper. Restore it only in the historical fixture.
        old_entry = subprocess.check_output(['git', 'show', BASE + ':gpu_engine/entry.py'], text=True)
        restore_sleep = next(node for node in ast.parse(old_entry).body
                             if isinstance(node, ast.FunctionDef) and node.name == 'restore_sleep')
        arrival = dict(vars(cls.old.arrival))
        exec(compile(ast.Module(body=[restore_sleep], type_ignores=[]), '<original546-entry>', 'exec'), arrival)
        cls.old.arrival = types.SimpleNamespace(**arrival)

    def chance(self,b):
        z=j.zeros((b,2),j.int32)
        return tr.ChanceInputs(draws=j.zeros((b,2,12),j.int32),phazing=z,secondary=z,sleep_talk=z,entry_ties=z,initial_tie=j.zeros(b,j.int32),
            shed_skin=j.broadcast_to(j.array([32,99],j.int32),(b,2)),
            # Explicit nonzero W03b random_power, W13 residual_ties and W05 multihit draws, so each saved bank is checked on
            # real values (multihit: each column's largest in-bound value, bound-1, from multihit.MULTIHIT_BOUNDS).
            random_power=j.broadcast_to(j.array([1234,29999],j.int32),(b,2)),
            residual_ties=j.broadcast_to(j.array([1,0,1,0,1,0,1,0],j.int32),(b,8)),
            multihit=j.broadcast_to(j.array(multihit.MULTIHIT_BOUNDS,j.int32)-1,(b,2,multihit.MULTIHIT_WIDTH)),
            delayed_accuracy=j.broadcast_to(j.array([99,7],j.int32),(b,2)),   # W08, likewise nonzero
            # W06 lock_fatigue: nonzero in-bound draws ([0,4)), for the same reason.
            lock_fatigue=j.broadcast_to(j.array([1,3],j.int32),(b,2)),
            # W19 item_pick: an explicit nonzero pair in [0,60), checked on its own saved copy below.
            item_pick=j.broadcast_to(j.array([17,59],j.int32),(b,2)),
            # Gen 3 batch W21: explicit quick_claw 3 and held_extra at each column's largest in-bound value.
            quick_claw=j.full(b,3,j.int32),
            held_extra=j.broadcast_to(j.array(held_extra.HELD_EXTRA_BOUNDS,j.int32)-1,(b,2,held_extra.HELD_EXTRA_WIDTH)),
            # W18 crit_third: nonzero in every cell (and never a ratio-4 critical, which these roots cannot reach).
            crit_third=j.broadcast_to(j.array([[1,2,1,2,1,2],[2,1,2,1,2,1]],j.int32),(b,2,6)),
            conversion_type=j.broadcast_to(j.array([7,12252239],j.int32),(b,2)),   # Gen 3 batch W26
            bounce_accuracy=j.broadcast_to(j.array([98,99],j.int32),(b,2)),   # Gen 3 batch W27: likewise nonzero
            caller_pick=j.broadcast_to(j.array([232792559,1],j.int32),(b,2)),metronome=j.broadcast_to(j.array([335,1],j.int32),(b,2)))

    def compare_original(self,before,table,actions):
        chance=self.chance(len(actions))
        actual=tr.step_with_chance(before,actions,table,chance)
        # The original uses six-field ChanceInputs and predates the saved effect/cure banks.
        # Preserve the existing effect exclusion; verify the cure bank save rule separately.
        old=self.old.step_with_chance(before,actions,table,self.old.ChanceInputs(*chance[:6]))
        locks=(*state.LOCK_SLOT_LEAVES,*state.LOCK_MON_LEAVES)
        for name in actual.state._fields:
            if name not in ('boosts','effect_draws','shed_skin_draws','queued_switch_target','queued_run_switch','attract_source','random_power_draws','residual_tie_draws','multihit_draws',
                            'delayed_accuracy_draws','active_move_actions','stockpile_layers','lock_fatigue_draws','item_pick_draws',*locks,'party_order','quick_claw_draw','held_extra_draws','crit_third_draws','last_item',
                            'mimic_restore','pp_ups','last_used_move','last_used_type','conversion_type_draws','bounce_accuracy_draws',
                            'last_attacked_move','last_attacker','prev_attacked_move','prev_attacker','caller_pick_draws','metronome_draws'):
                np.testing.assert_array_equal(getattr(actual.state,name),getattr(old.state,name),err_msg=name)
        np.testing.assert_array_equal(actual.state.shed_skin_draws,
            j.where(actual.state.pending_residual[:,None],chance.shed_skin,0))
        # The original also predates the W03b, W13, W05 and W06 saved banks; each is checked on its own against the
        # suspension mask. W06's nine lock leaves stay neutral: no move here is a lock, a charge or a recharge.
        np.testing.assert_array_equal(actual.state.lock_fatigue_draws,
            j.where(actual.state.pending_residual[:,None],chance.lock_fatigue,0),err_msg='lock_fatigue_draws')
        for name in locks:
            value=getattr(actual.state,name)
            np.testing.assert_array_equal(value,j.full_like(value,-1 if name=='bide_source' else 0),err_msg=name)
        np.testing.assert_array_equal(actual.state.random_power_draws,
            j.where(actual.state.pending_residual[:,None],chance.random_power,0),err_msg='random_power_draws')
        np.testing.assert_array_equal(actual.state.residual_tie_draws,
            j.where(actual.state.pending_residual[:,None],chance.residual_ties,0),err_msg='residual_tie_draws')
        np.testing.assert_array_equal(actual.state.multihit_draws,
            j.where(actual.state.pending_residual[:,None,None],chance.multihit,0),err_msg='multihit_draws')
        # Wave 3: W08's saved bank likewise. The original never counts W12's executed actions: in one turn each side's count
        # goes up by at most one, or an entrant resets it.
        np.testing.assert_array_equal(actual.state.delayed_accuracy_draws,
            j.where(actual.state.pending_residual[:,None],chance.delayed_accuracy,0),err_msg='delayed_accuracy_draws')
        count,start=np.asarray(actual.state.active_move_actions),np.asarray(before.active_move_actions)
        self.assertTrue(((count==0)|(count==start)|(count==start+1)).all(),count.tolist())
        # The original also predates W16's Stockpile layers: no mon here ever uses Stockpile, so every layer count stays 0.
        np.testing.assert_array_equal(actual.state.stockpile_layers,j.zeros((len(actions),2,6),j.int32),err_msg='stockpile_layers')
        np.testing.assert_array_equal(actual.state.item_pick_draws,
            j.where(actual.state.pending_residual[:,None],chance.item_pick,0),err_msg='item_pick_draws')
        # The original also predates W17's party order (gate G1): one swap per installation (at most one a side in these
        # steps), nothing else. Fury Cutter's two leaves, which neither engine writes here, stay in the comparison above.
        np.testing.assert_array_equal(actual.state.party_order,party_order.install(before.party_order,before.active,
            actual.state.active,before.species>0,eligible=actual.state.active!=before.active),err_msg='party_order')
        # W21: held_extra follows the same rule; the Quick Claw roll is the fresh one only on a lane that answered a move
        # request (request_law: valid, not done, not a replacement), else the state's own value is kept.
        np.testing.assert_array_equal(actual.state.held_extra_draws,
            j.where(actual.state.pending_residual[:,None,None],chance.held_extra,0),err_msg='held_extra_draws')
        moved=~before.done & ~actual.invalid_actions & ~request_law.seat_requests(before).replacement
        np.testing.assert_array_equal(actual.state.quick_claw_draw,
            j.where(moved,chance.quick_claw,before.quick_claw_draw),err_msg='quick_claw_draw')
        np.testing.assert_array_equal(actual.state.crit_third_draws,
            j.where(actual.state.pending_residual[:,None,None],chance.crit_third,0),err_msg='crit_third_draws')
        np.testing.assert_array_equal(actual.state.last_item,before.last_item,err_msg='last_item')
        # Gen 3 batch W26: the saved conversion_type copy by the same rule; no M13 member acts here, so the Mimic record and
        # the constructor PP Ups are the input's; lastMoveUsed is clear on every fainted member.
        np.testing.assert_array_equal(actual.state.conversion_type_draws,
            j.where(actual.state.pending_residual[:,None],chance.conversion_type,0),err_msg='conversion_type_draws')
        for name in ('mimic_restore','pp_ups'):
            np.testing.assert_array_equal(getattr(actual.state,name),getattr(before,name),err_msg=name)
        for name in ('last_used_move','last_used_type'):
            self.assertFalse(bool(np.asarray(getattr(actual.state,name))[np.asarray(actual.state.hp)<=0].any()),name)
        np.testing.assert_array_equal(actual.state.bounce_accuracy_draws,
            j.where(actual.state.pending_residual[:,None],chance.bounce_accuracy,0),err_msg='bounce_accuracy_draws')
        # Batch W25's two caller copies follow the same rule; its attackedBy record has no predecessor to compare with here
        # (tests/test_gpu_engine_gen3_w25.py covers it).
        for leaf,stream in (('caller_pick_draws','caller_pick'),('metronome_draws','metronome')):
            np.testing.assert_array_equal(getattr(actual.state,leaf),
                j.where(actual.state.pending_residual[:,None],getattr(chance,stream),0),err_msg=leaf)
        np.testing.assert_array_equal(actual.state.queued_switch_target,j.full((len(actions),2),-1,j.int32))
        np.testing.assert_array_equal(actual.state.queued_run_switch,j.zeros((len(actions),2),j.bool_))
        np.testing.assert_array_equal(actual.state.attract_source,j.full((len(actions),2,6),-1,j.int32))
        np.testing.assert_array_equal(actual.invalid_actions,old.invalid_actions)
        return actual.state,old.state

    def test_newly_dead_all_seven_only_preserves_live_bench_prior_dead_and_ineligible(self):
        s=state.empty_state(8);boosts=j.broadcast_to(j.array([-3,-2,-1,1,2,3,4]),s.boosts.shape)
        old_hp=j.full_like(s.hp,100).at[1,1,4].set(0)
        hp=old_hp.at[0,1,3].set(0).at[1,1,4].set(0).at[2,0,0].set(0).at[3,1,5].set(0)
        s=s._replace(boosts=boosts,hp=hp);eligible=j.ones(8,bool).at[2].set(False)
        result=jax.jit(tr._clear_fainted_boosts)(s,old_hp,eligible=eligible)
        expected=np.asarray(boosts).copy();expected[0,1,3]=0;expected[3,1,5]=0
        np.testing.assert_array_equal(result.boosts,expected)
        for name in s._fields:
            if name!='boosts':np.testing.assert_array_equal(getattr(result,name),getattr(s,name),err_msg=name)

    def test_original_default_target_ko_and_explosion_self_ko(self):
        f=destruct.SelfDestructTests();f.setUp();s=f.live(2)
        s=s._replace(moves=s.moves.at[0,0,0,0].set(6),hp=s.hp.at[0,1,0].set(1),
            boosts=s.boosts.at[0,1,0,2:4].set(1).at[1,0,0,0].set(2).at[:,:,2,:].set(3))
        result,old=self.compare_original(s,f.table,j.zeros((2,2),j.int32))
        # Not vacuous: this suspended turn saves the explicit nonzero draws in all four new banks.
        self.assertTrue(bool(result.lock_fatigue_draws.any()))
        self.assertTrue(bool(result.crit_third_draws.any()))
        self.assertTrue(bool(result.random_power_draws.any()));self.assertTrue(bool(result.residual_tie_draws.any()))
        self.assertTrue(bool(result.multihit_draws.any()))
        self.assertEqual(int(result.hp[0,1,0]),0);self.assertEqual(int(result.hp[1,0,0]),0)
        self.assertEqual(result.boosts[0,1,0].tolist(),[0]*7)
        self.assertEqual(result.boosts[1,0,0].tolist(),[0]*7)
        self.assertEqual(old.boosts[0,1,0,2:4].tolist(),[1,1]);self.assertEqual(int(old.boosts[1,0,0,0]),2)
        np.testing.assert_array_equal(result.boosts[:,:,2],s.boosts[:,:,2])

    def test_status_and_weather_handler_faints(self):
        f=destruct.SelfDestructTests();f.setUp();s=f.live()._replace(moves=j.full((1,2,6,4),3,j.int32))
        s=s._replace(hp=s.hp.at[0,1,0].set(1),status=s.status.at[0,1,0].set(mechanics.PSN),
            boosts=s.boosts.at[0,1,0].set(j.array([1,2,3,4,0,-1,-2])))
        result,old=self.compare_original(s,f.table,j.zeros((1,2),j.int32))
        self.assertEqual(int(result.hp[0,1,0]),0);self.assertEqual(result.boosts[0,1,0].tolist(),[0]*7)
        self.assertNotEqual(old.boosts[0,1,0].tolist(),[0]*7)
        w=weather.WeatherTests();w.setUp();s=w.live()._replace(weather=j.array([w.w.SAND]),weather_counter=j.array([5]))
        s=s._replace(hp=s.hp.at[:,:,0].set(1),boosts=s.boosts.at[:,:,0,:].set(2))
        result,_=self.compare_original(s,w.table,j.zeros((1,2),j.int32))
        self.assertEqual(result.hp[0,:,0].tolist(),[0,0]);self.assertEqual(result.boosts[0,:,0].tolist(),[[0]*7]*2)

    def test_original_replacement_entry_hazard_ko_and_invalid_identity(self):
        f=entry.EntryTests();f.setUp();s=f.live()
        s=s._replace(hp=s.hp.at[0,0,0].set(0).at[0,0,1].set(1),spikes=s.spikes.at[0,0].set(3),
            boosts=s.boosts.at[0,0,1,:].set(2),entry_pending=j.zeros((1,2),bool))
        result,old=self.compare_original(s,f.table,j.array([[4,0]],j.int32))
        self.assertEqual(int(result.active[0,0]),1);self.assertEqual(int(result.hp[0,0,1]),0)
        self.assertEqual(result.boosts[0,0,1].tolist(),[0]*7);self.assertEqual(old.boosts[0,0,1].tolist(),[2]*7)
        invalid=s._replace(hp=s.hp.at[0,0,0].set(100),boosts=j.ones_like(s.boosts)*2)
        result,_=self.compare_original(invalid,f.table,j.array([[99,0]],j.int32))
        np.testing.assert_array_equal(result.boosts,invalid.boosts)

    def test_default_delta_is_exact_boundary_calls_only_and_mutants_remain_visible(self):
        source=Path(tr.__file__).read_text()
        # The reviewed Gen 3 batches after CURRENT_TRANSITION are undone first by their exact declared text deltas (the
        # accepted GEN3_TRANSITION_DELTA, as the Seismic Toss and direct-KO controls do); the original whole-program
        # comparison, normalisation and HP / RNG mutation controls then run on the restored program. Its identity: the
        # remaining declared reversals reach the anchor.
        self.assertEqual(hashlib.sha256(source.encode()).hexdigest(),CURRENT_TRANSITION_SHA256)
        restored=undo_transition_delta(before_w21_transition(),GEN3_TRANSITION_DELTA)
        self.assertEqual(hashlib.sha256(undo_transition_delta(restored,PART3_TRANSITION_DELTA+SPEED_DELTA).encode()).hexdigest(),PREVIOUS_TRANSITION_SHA256)
        certified=subprocess.check_output(['git','show',CURRENT_TRANSITION+':gpu_engine/transition.py'])
        self.assertEqual(restored.encode(),certified)
        current=ast.parse(restored);original=ast.parse(certified)
        # Re-certify the complete program at the reviewed CURRENT_TRANSITION before the feature erasure.
        self.assertEqual(ast.dump(current),ast.dump(original))
        # Not vacuous: with the delta NOT reversed, the same comparison differs.
        self.assertNotEqual(ast.dump(ast.parse(source)),ast.dump(original))
        expected_eligibility=['used','do_switch','live & move_context','ordinary','eligible','_perish_continues']
        # The live Wave 3 source keeps the six pre-Wave-3 boundaries (with Perish gated by _perish_gate for W08's
        # queued delayed KOs) plus W08's two queued-KO flush boundaries (_resolve_queued_faints's `flush` and the
        # post-Perish `jnp.any(_w08_pending, axis=1)` flush). The restored pre-Gen-3 source keeps the exact six.
        live_expected=['flush','used','do_switch','live & move_context','ordinary','eligible','_perish_gate',
                       'jnp.any(_w08_pending, axis=1)']
        live_calls=[x for x in ast.walk(ast.parse(source)) if isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=='_clear_fainted_boosts']
        live_calls.sort(key=lambda x:x.lineno)
        self.assertEqual([ast.unparse(x.keywords[0].value) for x in live_calls],live_expected)
        calls=[x for x in ast.walk(current) if isinstance(x,ast.Call) and isinstance(x.func,ast.Name) and x.func.id=='_clear_fainted_boosts']
        calls.sort(key=lambda x:x.lineno)
        self.assertEqual([ast.unparse(x.keywords[0].value) for x in calls],expected_eligibility)
        class Normalize(ast.NodeTransformer):
            def visit_FunctionDef(self,node):
                if node.name=='_clear_fainted_boosts':return None
                return self.generic_visit(node)
            def visit_Assign(self,node):
                if len(node.targets)==1 and isinstance(node.targets[0],ast.Name) and node.targets[0].id=='_faint_before_hp':
                    if ast.unparse(node.value)!='work.hp':raise AssertionError('changed original HP boundary')
                    return None
                if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Name) and node.value.func.id=='_clear_fainted_boosts':return None
                return self.generic_visit(node)
        normalized=Normalize().visit(current);original=Normalize().visit(original)
        self.assertEqual(ast.dump(normalized),ast.dump(original))
        from gpu_engine_default_observer_ast import dump_default_program,assert_hp_rng_mutations_detected
        baseline=dump_default_program(original)
        self.assertEqual(dump_default_program(normalized),baseline)
        assert_hp_rng_mutations_detected(self,normalized,baseline)

    def test_pinned_original_faint_clear_source_and_minimal_call_order(self):
        source=Path(engine_showdown_root_str())
        battle=(source/'sim/battle.ts').read_text();pokemon=(source/'sim/pokemon.ts').read_text()
        faint=battle[battle.index('\tresolveFaints('):battle.index('\tcheckWin(',battle.index('\tresolveFaints('))]
        self.assertIn('pokemon.clearVolatile(false);',faint)
        clear=pokemon[pokemon.index('\tclearVolatile('):pokemon.index('\thasType(',pokemon.index('\tclearVolatile('))]
        self.assertIn('this.boosts = {',clear)
        for name in ('atk','def','spa','spd','spe','accuracy','evasion'):self.assertIn(name+': 0,',clear)
        # End-of-move faint processing follows all contact/Lum/recoil writes.
        code=Path(tr.__file__).read_text()
        begin=code.index('for order in range(2):\n        _faint_before_hp=work.hp')
        finish=code.index('work=_clear_fainted_boosts(work,_faint_before_hp,eligible=live & move_context)',begin)
        for marker in ('secondaries.apply_contact','_lum_update','-recoil','dragging.drag'):
            self.assertIn(marker,code[begin:finish])


if __name__=='__main__':unittest.main()
