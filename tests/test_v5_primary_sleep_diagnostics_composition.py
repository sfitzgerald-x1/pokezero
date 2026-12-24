"""Exact reviewed source composition and pure B8 diagnostic transport only."""
import ast
from pathlib import Path
import subprocess
import unittest
import jax.numpy as j
import numpy as np
from gpu_engine import engine_outcome_diagnostics as diag,v5_hypothetical_batch as batch

from gpu_engine_pin_move_deltas import apply_declared  # declared pin-move deltas over the reviewed anchor
# The accepted _chance declaration (SHED_SKIN_CHANCE, then CHANCE_DELTAS in their one accepted order).
from test_v5_54pin_composition import CALLER_CHANCE,CHANCE_DELTAS,_apply_chance_deltas,_with_declared_chance

# The inherited Shed Skin, W03b, W13, W05, W08, W06, W19, W21, W18, W26, W27 and W25 drifts inside v5_hypothetical_batch._chance,
# at BYTE strength over 6caf071b plus the fifth-coordinate extension: (old bytes, new bytes), each occurring exactly once
# and only inside _chance. The new bytes carry the reviewed comment lines and formatting; their program is CALLER_CHANCE.
CHANCE_BYTE_DELTA=(
    (b"    shapes=((1,2,12),(1,2),(1,2),(1,2),(1,2),(1,),(1,2,len(transition.EFFECT_BOUNDS)))\n",
     b"    # Gen 3 batch W03b: the ninth field, random_power [B,2] in [0, 30300) (X10; random_power.RANDOM_POWER_BOUND).\n"
     b"    # Gen 3 batch W13 (wave-1 integration): the tenth field, residual_ties [B,8], each column in [0, 2)\n"
     b"    # (transition.RESIDUAL_TIES_COLUMNS / RESIDUAL_TIES_BOUND).\n"
     b"    # Gen 3 batch W05 (wave 2): the eleventh field, multihit [B,2,20], column c in [0, MULTIHIT_BOUNDS[c]) compared per\n"
     b"    # column (transition.multihit_rules, i.e. multihit.MULTIHIT_WIDTH / MULTIHIT_BOUNDS). A ten-field block (multihit None)\n"
     b"    # is K's historical block: the step derives the stream from the keys.\n"
     b"    # Gen 3 batch W08 (wave 3): the twelfth field, delayed_accuracy [B,2] in [0, 100) (transition.DELAYED_ACCURACY_BOUND),\n"
     b"    # with the same None rule.\n"
     b"    # Gen 3 batch W06 (wave 5): the thirteenth field, lock_fatigue [B,2] in [0, 4) (transition.LOCK_FATIGUE_BOUND).\n"
     b"    # Gen 3 batch W19 (wave 6): the fourteenth field, item_pick [B,2] in [0, 60) (transition.ITEM_PICK_BOUND).\n"
     b"    # Gen 3 batch W21: fields fifteen and sixteen, quick_claw [B] in [0, 5) and held_extra [B,2,15] with per-column bounds\n"
     b"    # (transition.held_rules, i.e. held_extra.QUICK_CLAW_BOUND / HELD_EXTRA_BOUNDS).\n"
     b"    # Gen 3 batch W18 (F-CRIT): the seventeenth field, crit_third [B,2,6], each value in [0, 3) (transition.crits, i.e.\n"
     b"    # critical.CRIT_THIRD_HITS / CRIT_THIRD_BOUND), key-derived when None alike.\n"
     b"    # Gen 3 batch W26 (M13): the eighteenth field, conversion_type [B,2] in [0, 12252240) (transition.CONVERSION_TYPE_BOUND).\n"
     b"    # Gen 3 batch W27 (M15): the nineteenth field, bounce_accuracy [B,2] in [0, 100) (transition.BOUNCE_ACCURACY_BOUND).\n"
     b"    shapes=((1,2,12),(1,2),(1,2),(1,2),(1,2),(1,),(1,2,len(transition.EFFECT_BOUNDS)),(1,2),(1,2),\n"
     b"            (1,transition.RESIDUAL_TIES_COLUMNS),(1,2,transition.multihit_rules.MULTIHIT_WIDTH),(1,2),(1,2),(1,2),\n"
     b"            (1,),(1,2,transition.held_rules.HELD_EXTRA_WIDTH),(1,2,transition.crits.CRIT_THIRD_HITS),(1,2),(1,2),\n"
     b"            (1,2),(1,2))\n"),
    (b"    limits=(np.array([2,100,100,100,16,16,100,4,8,2,2,2]),60,100,60,2,2,np.array(transition.EFFECT_BOUNDS))\n",
     b"    limits=(np.array([2,100,100,100,16,16,100,4,8,2,2,2]),60,100,60,2,2,np.array(transition.EFFECT_BOUNDS),100,30300,\n"
     b"            transition.RESIDUAL_TIES_BOUND,np.array(transition.multihit_rules.MULTIHIT_BOUNDS),\n"
     b"            transition.DELAYED_ACCURACY_BOUND,transition.LOCK_FATIGUE_BOUND,transition.ITEM_PICK_BOUND,\n"
     b"            transition.held_rules.QUICK_CLAW_BOUND,np.array(transition.held_rules.HELD_EXTRA_BOUNDS),\n"
     b"            transition.crits.CRIT_THIRD_BOUND,transition.CONVERSION_TYPE_BOUND,transition.BOUNCE_ACCURACY_BOUND,\n"
     b"            transition.caller_rules.CALLER_PICK_BOUND,transition.caller_wire.METRONOME_BOUND)\n"),
    (b"    for x,shape,limit in zip(value,shapes,limits,strict=True):\n",
     b"    for name,x,shape,limit in zip(transition.ChanceInputs._fields,value,shapes,limits,strict=True):\n"),
    (b"        if x is None and shape==(1,2,len(transition.EFFECT_BOUNDS)):continue   # the appended effect stream (fidelity R) may be omitted\n",
     b"        if x is None and name in ('effect','shed_skin','random_power','residual_ties','multihit','delayed_accuracy','lock_fatigue','item_pick','quick_claw','held_extra','crit_third','conversion_type','bounce_accuracy','caller_pick','metronome'):continue   # appended streams may be key-derived\n"))

# The inherited engine_weather_speed_profile drift, from one commit of the branch base, at BYTE strength over 6caf071b:
# exactly two (old bytes, new bytes) pairs of whole lines, each old and each new sequence occurring exactly once.
# Pair 1: the historical generator-item comment and SOURCE_ITEMS declaration -> the new comment, the same SOURCE_ITEMS
# (its thirteen members unchanged and in the same order; only the line layout changes) and the separate speed-math
# extension SPEED_MATH_ITEMS = SOURCE_ITEMS + Apicot and Ganlon Berry. Pair 2: the compile_profile allowlist line
# reading set(SOURCE_ITEMS) -> the same line reading set(SPEED_MATH_ITEMS).
SPEED_PROFILE_BYTE_DELTA=(
    (b"# Complete positive item union of pinned original gen3 randbat getItem, not\n"
     b"# the much larger metadata vocabulary. None is a separate explicit math scope.\n"
     b"SOURCE_ITEMS = ('choiceband', 'leftovers', 'liechiberry', 'lightball', 'lumberry',\n"
     b"    'petayaberry', 'salacberry', 'silkscarf', 'souldew', 'stick', 'thickclub',\n"
     b"    'twistedspoon', 'whiteherb')\n",
     b"# Historical complete positive item union of pinned original gen3 randbat getItem (generator scope).\n"
     b"SOURCE_ITEMS = ('choiceband', 'leftovers', 'liechiberry', 'lightball', 'lumberry', 'petayaberry', 'salacberry',\n"
     b"    'silkscarf', 'souldew', 'stick', 'thickclub', 'twistedspoon', 'whiteherb')\n"
     b"# Speed-math allowlist, NOT generator membership: + R4 Apicot/Ganlon (Def/SpD onEat only). None is separate.\n"
     b"SPEED_MATH_ITEMS = SOURCE_ITEMS + ('apicotberry', 'ganlonberry')\n"),
    (b"    if (not items <= set(SOURCE_ITEMS) | ({''} if allow_none_at_birth else set())\n",
     b"    if (not items <= set(SPEED_MATH_ITEMS) | ({''} if allow_none_at_birth else set())\n"))


def _chance_split(raw):
    """(bytes before, bytes of, bytes after) the one top-level _chance of module source raw."""
    at=[n for n in ast.parse(raw).body if isinstance(n,ast.FunctionDef) and n.name=='_chance']
    if len(at)!=1:raise AssertionError(f'expected one top-level _chance, found {len(at)}')
    lines=raw.splitlines(True)
    return b''.join(lines[:at[0].lineno-1]),b''.join(lines[at[0].lineno-1:at[0].end_lineno]),b''.join(lines[at[0].end_lineno:])

class PrimarySleepCompositionTests(unittest.TestCase):
    def test_reviewed_ordinary_components_and_distinct_private_origins_unchanged(self):
        from gpu_engine import transition
        self.assertEqual(transition.EFFECT_BOUNDS,(16,16,4,2,2))
        groups=(('2b0ec76a',('engine_sleep_powder_callbacks.py','engine_outcome_diagnostics.py','engine_kernel_frame_risk.py','benchmark_retained_games.py')),
            ('c3166bdc',('v5_hypothetical_profile.py','v5_public_branch.py','v5_hypothetical_batch.py','engine_weather_speed_profile.py',
                'engine_leftovers_callbacks.py','engine_leftovers_no_output.py','engine_status_residual_callbacks.py','engine_weather_hp_segment.py')))
        for original,names in groups:
            for name in names:
                path='gpu_engine/'+name
                # Keep the original composition proof at its assembly commit.
                self.assertEqual(subprocess.check_output(['git','show','40228424:'+path]),
                    subprocess.check_output(['git','show',original+':'+path]))
                expected=subprocess.check_output(['git','show','6caf071b:'+path])
                if name=='v5_hypothetical_batch.py':
                    # Only the reviewed fifth-coordinate extension may differ
                    # from this branch's base; every other byte stays bound.
                    for before,after,count in ((b'(1,2,4)',b'(1,2,len(transition.EFFECT_BOUNDS))',2),
                            (b'np.array([16,16,4,2])',b'np.array(transition.EFFECT_BOUNDS)',1)):
                        self.assertEqual(expected.count(before),count)
                        expected=expected.replace(before,after)
                    # Then the inherited _chance drifts (CHANCE_BYTE_DELTA), inside _chance only; the bytes outside
                    # _chance stay those of the extended anchor, and the final comparison binds the whole file.
                    self.assertEqual([label for label,_ in CHANCE_DELTAS],['W03b','W13','W05','W08','W06','W19','W21','W18','W26','W27','W25'])
                    self.assertEqual(_apply_chance_deltas(CHANCE_DELTAS),CALLER_CHANCE)
                    head,chance,tail=_chance_split(expected)
                    for before,after in CHANCE_BYTE_DELTA:
                        self.assertEqual((expected.count(before),chance.count(before)),(1,1))
                        chance=chance.replace(before,after,1)
                    for before,after in CHANCE_BYTE_DELTA:self.assertEqual(chance.count(after),1)
                    shape=lambda raw:ast.dump(ast.parse(raw),include_attributes=False)
                    declared=_with_declared_chance(expected,CALLER_CHANCE)
                    self.assertNotEqual(declared,shape(expected))   # the declared drift is real
                    extended,expected=expected,head+chance+tail
                    self.assertEqual(shape(expected),declared)
                    self.assertEqual(shape(Path(path).read_bytes()),declared)
                    self.assertEqual(_chance_split(Path(path).read_bytes()),(head,chance,tail))
                    self.assertNotEqual(Path(path).read_bytes(),extended)
                if name=='engine_status_residual_callbacks.py':
                    # The pin move's declared deltas (the faintMessages -> resolveFaints rename, the recomputed
                    # callback-source hashes, the reader's origin check and its exact-type descriptor comparison),
                    # applied to the reviewed bytes; every other byte stays bound to the original.
                    expected=apply_declared(path,expected)
                    self.assertNotEqual(Path(path).read_bytes().replace(b'resolveFaints:',b'faintMessages:',1),expected)
                if name=='benchmark_retained_games.py':
                    # Reviewed mechanics-guard exception in prepare(), applied at byte strength to 6caf071b.
                    for before,after in (
                        (
                            b'    kernel-risk tracking; it confers no global or scientific qualification.\n'
                            b'    """\n'
                            b'    if enable_unqualified is not True:\n',
                            b'    kernel-risk tracking; it confers no global or scientific qualification.\n'
                            b'    """\n'
                            b'    from .mechanics_guard import refuse_regression_fixture_world, require_metadata_engine_mechanics\n'
                            b'    refuse_regression_fixture_world(request_compiled, own_compiled, weights_path,\n'
                            b"        context='benchmark_retained_games.prepare')\n"
                            b'    if enable_unqualified is not True:\n',
                        ),
                        (
                            b'    with jax.default_device(device):\n'
                            b'        params, config, metadata = champion.load(weights_path)\n',
                            b'    with jax.default_device(device):\n'
                            b'        params, config, metadata = champion.load(weights_path)\n'
                            b"    require_metadata_engine_mechanics(metadata, context='benchmark_retained_games.prepare')\n",
                        ),
                    ):
                        self.assertEqual(expected.count(before),1)
                        expected=expected.replace(before,after,1)
                if name=='engine_weather_speed_profile.py':
                    # The inherited speed-math allowlist (SPEED_PROFILE_BYTE_DELTA), applied at byte strength to
                    # 6caf071b; the final comparison binds every other byte.
                    self.assertEqual(len(SPEED_PROFILE_BYTE_DELTA),2)
                    historical=expected
                    for before,after in SPEED_PROFILE_BYTE_DELTA:self.assertEqual(historical.count(before),1)
                    for before,after in SPEED_PROFILE_BYTE_DELTA:expected=expected.replace(before,after,1)
                    for before,after in SPEED_PROFILE_BYTE_DELTA:self.assertEqual(expected.count(after),1)
                    self.assertNotEqual(SPEED_PROFILE_BYTE_DELTA[0][1],SPEED_PROFILE_BYTE_DELTA[1][1])
                    self.assertNotEqual(historical,expected)   # the declared drift is real
                    for omitted in range(len(SPEED_PROFILE_BYTE_DELTA)):   # omitting either pair fails
                        partial=historical
                        for kept,(before,after) in enumerate(SPEED_PROFILE_BYTE_DELTA):
                            if kept!=omitted:partial=partial.replace(before,after,1)
                        self.assertNotEqual(Path(path).read_bytes(),partial)
                self.assertEqual(Path(path).read_bytes(),expected)

    def test_two_literal_outcome_slots_stack_and_take_as_rows_at_b8(self):
        rows=[]
        for n in range(8):
            value=diag.empty(1)
            value=value._replace(words=value.words.at[0,0].set(j.arange(len(diag.FIELDS),dtype=j.int32)+n*100),
                valid=value.valid.at[0,0].set(True),count=j.ones(1,j.int32),overflow=j.array([n==7]))
            rows.append(value)
        stacked,layout=batch._stack(rows)
        self.assertEqual(stacked.words.shape,(8,2,len(diag.FIELDS)))
        self.assertEqual(stacked.count.tolist(),[1]*8)
        for row,original in enumerate(rows):
            result=batch._take(stacked,layout,row,8)
            for before,after in zip(original,result,strict=True):np.testing.assert_array_equal(before,after)
        refused=diag.refused_rows(stacked,np.array([False,True,False,True,False,False,False,True]))
        self.assertEqual([r['row']for r in refused['rows']],[1,3,7])
        self.assertEqual([r['overflow']for r in refused['rows']],[False,False,True])
