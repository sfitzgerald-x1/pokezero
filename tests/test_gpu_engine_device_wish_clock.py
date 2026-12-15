"""Actual public Wish clock algebra, no engine turn, model or replay run."""
import os
from pathlib import Path
import shutil
import subprocess
import unittest
import jax
import jax.numpy as j
import numpy as np
from gpu_engine import engine_device_public_hooks as h,engine_device_trackers as tr
from gpu_engine.state import empty_state
from pokezero import showdown as reference

NODE=os.environ.get('NODE') or shutil.which('node')
from _showdown_root import engine_showdown_root_str

def initial(batch=1):
    shape=(batch,2,6)
    s=empty_state(batch)._replace(species=j.ones(shape,j.int32),level=j.full(shape,80,j.int32),
        hp=j.full(shape,100,j.int32),max_hp=j.full(shape,100,j.int32),done=j.zeros(batch,bool))
    return s,h.initialize(s)


def clock(c,owner=0):
    v=tr.readout(c.trackers,j.full(len(c.trackers.error),owner,j.int32)).field_features
    return tuple(v[k] for k in ('self_wish_turns','opp_wish_turns','self_wish_pending','opp_wish_pending'))


def source(lines,slot='p1'):
    # Original public parser only: these literal facts are synthetic UNIT
    # observations, not a scientific simulator replay or new game.
    state=reference.parse_showdown_replay(lines)
    return reference._wish_turns_remaining(state,slot),reference._wish_pending(state,slot)


class DeviceWishClockTests(unittest.TestCase):
    @unittest.skipUnless(NODE,'requires pinned Showdown')
    def test_native_tied_wish_and_counter_pair(self):
        subprocess.run([NODE,str(Path(__file__).with_name('gpu_residual_tie_oracle.cjs')),engine_showdown_root_str()],check=True)

    def test_wish_heals_commute_in_device_and_python_carry(self):
        def finish(order):
            s,_=initial()
            s=s._replace(hp=s.hp.at[0,:,0].set(j.array([13,31])))
            c=h.initialize(s)
            for side in (0,1):
                h.wish(c,side,True,start=True)
            h.public_turn(c,s,j.ones(1,bool),j.array([2]))
            for side in order:
                s=s._replace(hp=s.hp.at[0,side,0].add(50))
                h.wish(c,side,True,resolved=True)
                h.hp_line(c,s,side,j.ones(1,bool),source_class=h.HP_PRE_ITEM)
            h.public_turn(c,s,j.ones(1,bool),j.array([3]))
            return c.trackers

        first,second=finish((0,1)),finish((1,0))
        for a,b in zip(jax.tree.leaves(first),jax.tree.leaves(second),strict=True):
            np.testing.assert_array_equal(a,b)

        casts=['|turn|1','|move|p1a: Fixture|Wish|p1a: Fixture','|move|p2a: Other|Wish|p2a: Other','|turn|2']
        heals=['|-heal|p1a: Fixture|63/100|[from] move: Wish','|-heal|p2a: Other|81/100|[from] move: Wish']
        for seat in ('p1','p2'):
            self.assertEqual(source(casts+heals+['|turn|3'],seat),(0,False))
            self.assertEqual(source(casts+heals[::-1]+['|turn|3'],seat),(0,False))

    def test_declaration_and_expired_clock_match_original_public_turns(self):
        s,c=initial();lines=['|turn|1','|move|p1a: Fixture|Wish|p1a: Fixture']
        h.wish(c,0,j.ones(1,bool),start=True)
        turns,pending=source(lines)
        self.assertEqual(int(clock(c)[0][0]),turns)
        self.assertEqual(bool(clock(c)[2][0]),pending)
        h.wish(c,0,j.ones(1,bool));h.public_turn(c,s,j.ones(1,bool),j.asarray([2]))
        lines+=['|turn|2']
        self.assertEqual(int(clock(c)[0][0]),source(lines)[0])
        # A full-HP silent landing has no public heal clear: it expires only
        # at TURN3, not at the private residual cut while TURN2 is still open.
        h.wish(c,0,j.ones(1,bool))
        self.assertEqual(int(clock(c)[0][0]),source(lines)[0])
        h.public_turn(c,s,j.ones(1,bool),j.asarray([3]));lines+=['|turn|3']
        self.assertEqual(int(clock(c)[0][0]),source(lines)[0])
        self.assertFalse(bool(clock(c)[2][0]))

    def test_rearm_guard_actual_heal_and_wish_pass_preserve_side_clock(self):
        s,c=initial();lines=['|turn|1','|move|p1a: Fixture|Wish|p1a: Fixture']
        h.wish(c,0,True,start=True);h.wish(c,0,True)
        h.public_turn(c,s,j.ones(1,bool),j.asarray([2]));lines+=['|turn|2']
        # Even an observed second declaration cannot extend a pending Wish.
        h.wish(c,0,True,start=True);lines+=['|move|p1a: Fixture|Wish|p1a: Fixture']
        self.assertEqual(int(clock(c)[0][0]),source(lines)[0])
        switched=s._replace(active=s.active.at[0,0].set(3));h.install(c,switched,0,j.ones(1,bool))
        lines+=['|switch|p1a: Other|Other, L80|100/100']
        self.assertEqual(int(clock(c)[0][0]),source(lines)[0])
        h.wish(c,0,True,resolved=j.ones(1,bool));lines+=['|-heal|p1a: Other|100/100|[from] move: Wish']
        self.assertEqual(int(clock(c)[0][0]),source(lines)[0]);self.assertFalse(bool(clock(c)[2][0]))
        h.public_turn(c,switched,j.ones(1,bool),j.asarray([3]));lines+=['|turn|3']
        h.wish(c,0,True,start=True);lines+=['|move|p1a: Other|Wish|p1a: Other']
        self.assertEqual(int(clock(c)[0][0]),source(lines)[0]);self.assertTrue(bool(clock(c)[2][0]))

    def test_jit_mixed_seats_masks_silent_vs_healed_and_both_owner_readouts(self):
        s,_=initial(4);seats=j.asarray([0,1,0,1],j.int32)
        @jax.jit
        def run(s):
            c=h.initialize(s)
            h.wish(c,seats,j.asarray([True,True,True,False]),start=True)
            h.wish(c,seats,j.ones(4,bool))
            h.public_turn(c,s,j.ones(4,bool),j.full(4,2,j.int32))
            h.wish(c,seats,j.ones(4,bool),resolved=j.asarray([True,False,False,False]))
            return tuple(tr.readout(c.trackers,j.full(4,owner,j.int32)) for owner in (0,1))
        own0,own1=run(s)
        np.testing.assert_array_equal(own0.field_features['self_wish_turns'],[0,0,1,0])
        np.testing.assert_array_equal(own0.field_features['opp_wish_turns'],[0,1,0,0])
        np.testing.assert_array_equal(own0.field_features['self_wish_turns'],own1.field_features['opp_wish_turns'])
        np.testing.assert_array_equal(own0.field_features['self_wish_pending'],own0.field_features['self_wish_turns']>0)

    def test_actual_column_names(self):
        self.assertEqual(reference.v4_numeric_index(reference.NUMERIC_SELF_WISH_TURNS),113)
        self.assertEqual(reference.v4_numeric_index(reference.NUMERIC_OPP_WISH_TURNS),114)
        self.assertEqual(reference.v4_numeric_index(reference.NUMERIC_SELF_HAZARD_EXPECTED),117)
        self.assertEqual(reference.v4_numeric_index(reference.NUMERIC_OPP_HAZARD_EXPECTED),118)


if __name__=='__main__':unittest.main()
