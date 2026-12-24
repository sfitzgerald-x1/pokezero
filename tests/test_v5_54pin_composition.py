"""Host/source/fake compiler joins only; no engine/model/Native invocation."""
import ast
from contextlib import ExitStack
import hashlib
import itertools
from pathlib import Path
import subprocess
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np
from gpu_engine_pin_move_deltas import anchored  # declared pin-move deltas over the historical anchor

ASSEMBLY='40228424'  # original 59-pin composition, retained as a historical control
BASE='6caf071b'  # reviewed ordinary source inherited by this branch

CONTEXTS=('direct_hit','substitute','toxic','recoil','calm_mind','swords_dance','spikes','thunder_wave','sleep_powder')

# Declared W17 drift in v5_public_branch.py: imports party_order and refuses any hypothetical root whose state.party_order
# disagrees with its replayed public permutation history; every other statement of v5_public_branch.py stays bound.
W17_PUBLIC_BRANCH_EDITS=(
    ("from . import v5_owning_history as capture\n",
     "from . import v5_owning_history as capture, party_order\n"),
    ("    if any(permutations[side][0]!=int(state.active[0,side]) for side in (0,1)):\n"
     "        raise ValueError('current-hypothetical-active-history')\n",
     "    if any(permutations[side][0]!=int(state.active[0,side]) for side in (0,1)):\n"
     "        raise ValueError('current-hypothetical-active-history')\n"
     "    if np.asarray(state.party_order)[0].tolist()!=permutations:   # the state's order and this replay are one history\n"
     "        raise party_order.PartyOrderError(party_order.INVALID,'the state order differs from its public history')\n"),
)


def _with_declared_public_branch_w17(text):
    for before,after in W17_PUBLIC_BRANCH_EDITS:
        if text.count(before)!=1:raise AssertionError(f'W17 v5_public_branch delta site not unique: {before!r}')
        text=text.replace(before,after)
    return text

# Inherited Shed Skin drift in v5_hypothetical_batch._chance, declared separately from the fifth-coordinate extension
# below: transition.ChanceInputs gained the appended shed_skin stream ([B,2], uniform [0,100)), so the original-chance
# check takes its shape (1,2) and limit 100, and lets it be None (key-derived) as it already let effect be. The
# declaration is the whole current function, which replaces the anchor's _chance; every other statement of the file
# stays bound to the anchor.
SHED_SKIN_CHANCE=(
    "def _chance(value):\n"
    "    if type(value) is not transition.ChanceInputs:raise ValueError('original finite ChanceInputs required')\n"
    "    shapes=((1,2,12),(1,2),(1,2),(1,2),(1,2),(1,),(1,2,len(transition.EFFECT_BOUNDS)),(1,2))\n"
    "    limits=(np.array([2,100,100,100,16,16,100,4,8,2,2,2]),60,100,60,2,2,np.array(transition.EFFECT_BOUNDS),100)\n"
    "    for name,x,shape,limit in zip(transition.ChanceInputs._fields,value,shapes,limits,strict=True):\n"
    "        if x is None and name in ('effect','shed_skin'):continue\n"
    "        if x.shape!=shape or x.dtype!=j.int32 or np.any(np.asarray(x)<0) or np.any(np.asarray(x)>=limit):\n"
    "            raise ValueError('original lawful B1 finite chance block required')\n")

# Inherited W03b constructor drift, declared separately AFTER the Shed Skin one and applied over it: transition.ChanceInputs
# gained random_power as its NINTH field (after draws, phazing, secondary, sleep_talk, entry_ties, initial_tie, effect,
# shed_skin), a [B,2] integral stream in [0,30300) (random_power.RANDOM_POWER_BOUND) that may be None (key-derived) like
# effect and shed_skin. Each edit is (before, after) on SHED_SKIN_CHANCE and must match exactly once.
RANDOM_POWER_EDITS=(
    (",(1,2,len(transition.EFFECT_BOUNDS)),(1,2))",",(1,2,len(transition.EFFECT_BOUNDS)),(1,2),(1,2))"),
    ("np.array(transition.EFFECT_BOUNDS),100)","np.array(transition.EFFECT_BOUNDS),100,30300)"),
    ("name in ('effect','shed_skin')","name in ('effect','shed_skin','random_power')"))


def _random_power_chance():
    text=SHED_SKIN_CHANCE
    for before,after in RANDOM_POWER_EDITS:
        if text.count(before)!=1:raise AssertionError(f'W03b delta site not unique in SHED_SKIN_CHANCE: {before}')
        text=text.replace(before,after)
    return text


RANDOM_POWER_CHANCE=_random_power_chance()

# Inherited W13 constructor drift (wave-1 integration), declared separately AFTER the W03b one and applied over it:
# transition.ChanceInputs gained residual_ties as its TENTH field (after random_power), a [B,8] integral stream, each
# column in [0,2) (transition.RESIDUAL_TIES_COLUMNS = 8, transition.RESIDUAL_TIES_BOUND = 2, both read symbolically),
# that may be None (key-derived) like effect, shed_skin and random_power. Each edit is (before, after) on
# RANDOM_POWER_CHANCE and must match exactly once. (The three comment lines W03b/W13 placed in _chance are not
# statements, so they are outside the declared AST.)
RESIDUAL_TIES_EDITS=(
    (",(1,2,len(transition.EFFECT_BOUNDS)),(1,2),(1,2))",",(1,2,len(transition.EFFECT_BOUNDS)),(1,2),(1,2),(1,transition.RESIDUAL_TIES_COLUMNS))"),
    ("np.array(transition.EFFECT_BOUNDS),100,30300)","np.array(transition.EFFECT_BOUNDS),100,30300,transition.RESIDUAL_TIES_BOUND)"),
    ("name in ('effect','shed_skin','random_power')","name in ('effect','shed_skin','random_power','residual_ties')"))


def _residual_ties_chance():
    text=RANDOM_POWER_CHANCE
    for before,after in RESIDUAL_TIES_EDITS:
        if text.count(before)!=1:raise AssertionError(f'W13 delta site not unique in RANDOM_POWER_CHANCE: {before}')
        text=text.replace(before,after)
    return text


RESIDUAL_TIES_CHANCE=_residual_ties_chance()

# Gen 3 batch W05 constructor drift (wave-2 refit on K, VERDICT-W05-DESIGN section 3), declared separately AFTER the W13
# one and applied over it (the FOURTH declared drift): transition.ChanceInputs gained multihit as its ELEVENTH field
# (position 10, after residual_ties), a [B,2,20] integral stream, column c in [0, MULTIHIT_BOUNDS[c]) compared per column
# (transition.multihit_rules.MULTIHIT_WIDTH = 20 and transition.multihit_rules.MULTIHIT_BOUNDS, both read symbolically),
# that may be None (key-derived) like the four appended streams before it. Each edit is (before, after) on
# RESIDUAL_TIES_CHANCE (K's exact ten-field declaration) and must match exactly once. (The comment lines W05 placed in
# _chance are not statements, so they are outside the declared AST.)
MULTIHIT_EDITS=(
    (",(1,transition.RESIDUAL_TIES_COLUMNS))",",(1,transition.RESIDUAL_TIES_COLUMNS),(1,2,transition.multihit_rules.MULTIHIT_WIDTH))"),
    (",30300,transition.RESIDUAL_TIES_BOUND)",",30300,transition.RESIDUAL_TIES_BOUND,np.array(transition.multihit_rules.MULTIHIT_BOUNDS))"),
    ("name in ('effect','shed_skin','random_power','residual_ties')","name in ('effect','shed_skin','random_power','residual_ties','multihit')"))


def _multihit_chance():
    text=RESIDUAL_TIES_CHANCE
    for before,after in MULTIHIT_EDITS:
        if text.count(before)!=1:raise AssertionError(f'W05 delta site not unique in RESIDUAL_TIES_CHANCE: {before}')
        text=text.replace(before,after)
    return text


MULTIHIT_CHANCE=_multihit_chance()

# Gen 3 batch W08 constructor drift (wave 3), the FIFTH declared drift, applied over W05's: transition.ChanceInputs gained
# delayed_accuracy as its TWELFTH field (position 11, after multihit), a [B,2] integral stream in
# [0, transition.DELAYED_ACCURACY_BOUND) = [0, 100), key-derived when None. Each edit must match exactly once.
DELAYED_ACCURACY_EDITS=(
    (",(1,2,transition.multihit_rules.MULTIHIT_WIDTH))",",(1,2,transition.multihit_rules.MULTIHIT_WIDTH),(1,2))"),
    (",np.array(transition.multihit_rules.MULTIHIT_BOUNDS))",",np.array(transition.multihit_rules.MULTIHIT_BOUNDS),transition.DELAYED_ACCURACY_BOUND)"),
    ("name in ('effect','shed_skin','random_power','residual_ties','multihit')","name in ('effect','shed_skin','random_power','residual_ties','multihit','delayed_accuracy')"))

# Gen 3 batch W06 constructor drift (wave 5), the SIXTH declared drift, applied over W08's: transition.ChanceInputs gained
# lock_fatigue as its THIRTEENTH field (position 12, after delayed_accuracy), a [B,2] integral stream in
# [0, transition.LOCK_FATIGUE_BOUND) = [0, 4), key-derived when None. Each edit must match exactly once.
LOCK_FATIGUE_EDITS=(
    (",(1,2,transition.multihit_rules.MULTIHIT_WIDTH),(1,2))",",(1,2,transition.multihit_rules.MULTIHIT_WIDTH),(1,2),(1,2))"),
    (",transition.DELAYED_ACCURACY_BOUND)",",transition.DELAYED_ACCURACY_BOUND,transition.LOCK_FATIGUE_BOUND)"),
    ("'residual_ties','multihit','delayed_accuracy')","'residual_ties','multihit','delayed_accuracy','lock_fatigue')"))

# Gen 3 batch W19 constructor drift (wave 6), the SEVENTH declared drift, applied over W06's: transition.ChanceInputs
# gained item_pick as its FOURTEENTH field (position 13, after lock_fatigue), a [B,2] integral stream in
# [0, transition.ITEM_PICK_BOUND) = [0, 60), key-derived when None. Each edit must match exactly once.
ITEM_PICK_EDITS=(
    (",(1,2,transition.multihit_rules.MULTIHIT_WIDTH),(1,2),(1,2))",",(1,2,transition.multihit_rules.MULTIHIT_WIDTH),(1,2),(1,2),(1,2))"),
    (",transition.LOCK_FATIGUE_BOUND)",",transition.LOCK_FATIGUE_BOUND,transition.ITEM_PICK_BOUND)"),
    ("'multihit','delayed_accuracy','lock_fatigue')","'multihit','delayed_accuracy','lock_fatigue','item_pick')"))

# Gen 3 batch W21 constructor drift (WIRE-RULINGS I4, P8, P9), applied over W19's: transition.ChanceInputs gained
# quick_claw (field 15, [B], [0, 5)) and held_extra (field 16, [B,2,15], per-column HELD_EXTRA_BOUNDS), both optional.
HELD_EXTRA_EDITS=(
    (",(1,2,transition.multihit_rules.MULTIHIT_WIDTH),(1,2),(1,2),(1,2))",
     ",(1,2,transition.multihit_rules.MULTIHIT_WIDTH),(1,2),(1,2),(1,2),(1,),(1,2,transition.held_rules.HELD_EXTRA_WIDTH))"),
    (",transition.ITEM_PICK_BOUND)",
     ",transition.ITEM_PICK_BOUND,transition.held_rules.QUICK_CLAW_BOUND,np.array(transition.held_rules.HELD_EXTRA_BOUNDS))"),
    ("'delayed_accuracy','lock_fatigue','item_pick')","'delayed_accuracy','lock_fatigue','item_pick','quick_claw','held_extra')"))

# Gen 3 batch W18 constructor drift (F-CRIT), applied over W21's: transition.ChanceInputs gained crit_third as its
# SEVENTEENTH field (position 16, after held_extra), a [B,2,6] integral stream in [0,3), optional key-derived.
CRIT_THIRD_EDITS=(
    (",(1,),(1,2,transition.held_rules.HELD_EXTRA_WIDTH))",
     ",(1,),(1,2,transition.held_rules.HELD_EXTRA_WIDTH),(1,2,transition.crits.CRIT_THIRD_HITS))"),
    (",np.array(transition.held_rules.HELD_EXTRA_BOUNDS))",
     ",np.array(transition.held_rules.HELD_EXTRA_BOUNDS),transition.crits.CRIT_THIRD_BOUND)"),
    ("'quick_claw','held_extra')","'quick_claw','held_extra','crit_third')"))

# Gen 3 batch W26 constructor drift (M13, P7b), applied over W18's: transition.ChanceInputs gained conversion_type as
# its EIGHTEENTH field (position 17, after crit_third), a [B,2] integral stream in [0, transition.CONVERSION_TYPE_BOUND)
# = [0, 12252240), optional key-derived.
CONVERSION_TYPE_EDITS=(
    (",(1,2,transition.crits.CRIT_THIRD_HITS))",",(1,2,transition.crits.CRIT_THIRD_HITS),(1,2))"),
    (",transition.crits.CRIT_THIRD_BOUND)",",transition.crits.CRIT_THIRD_BOUND,transition.CONVERSION_TYPE_BOUND)"),
    ("'held_extra','crit_third')","'held_extra','crit_third','conversion_type')"))

# Gen 3 batch W27 constructor drift (M15, G9), applied over W26's: transition.ChanceInputs gained bounce_accuracy as its
# NINETEENTH field (position 18, after conversion_type), a [B,2] integral stream in [0, transition.BOUNCE_ACCURACY_BOUND)
# = [0, 100), optional key-derived.
BOUNCE_ACCURACY_EDITS=(
    (",(1,2,transition.crits.CRIT_THIRD_HITS),(1,2))",",(1,2,transition.crits.CRIT_THIRD_HITS),(1,2),(1,2))"),
    (",transition.CONVERSION_TYPE_BOUND)",",transition.CONVERSION_TYPE_BOUND,transition.BOUNCE_ACCURACY_BOUND)"),
    ("'crit_third','conversion_type')","'crit_third','conversion_type','bounce_accuracy')"))

# Gen 3 batch W25 constructor drift (M12, wave 13), applied over W27's: caller_pick and metronome, the twentieth and
# twenty-first fields (positions 19, 20), [B,2] integral streams in [0,CALLER_PICK_BOUND) and [0,METRONOME_BOUND).
CALLER_EDITS=(
    (",(1,2,transition.crits.CRIT_THIRD_HITS),(1,2),(1,2))",",(1,2,transition.crits.CRIT_THIRD_HITS),(1,2),(1,2),(1,2),(1,2))"),
    (",transition.BOUNCE_ACCURACY_BOUND)",",transition.BOUNCE_ACCURACY_BOUND,transition.caller_rules.CALLER_PICK_BOUND,transition.caller_wire.METRONOME_BOUND)"),
    ("'conversion_type','bounce_accuracy')","'conversion_type','bounce_accuracy','caller_pick','metronome')"))

# The declared _chance deltas over SHED_SKIN_CHANCE, in their one accepted order (W25 appended last).
CHANCE_DELTAS=(('W03b',RANDOM_POWER_EDITS),('W13',RESIDUAL_TIES_EDITS),('W05',MULTIHIT_EDITS),
               ('W08',DELAYED_ACCURACY_EDITS),('W06',LOCK_FATIGUE_EDITS),('W19',ITEM_PICK_EDITS),
               ('W21',HELD_EXTRA_EDITS),('W18',CRIT_THIRD_EDITS),('W26',CONVERSION_TYPE_EDITS),
               ('W27',BOUNCE_ACCURACY_EDITS),('W25',CALLER_EDITS))


def _apply_chance_deltas(deltas,text=SHED_SKIN_CHANCE):
    """SHED_SKIN_CHANCE with the given (label, edits) applied in order; a site that is not unique raises AssertionError."""
    for label,edits in deltas:
        for before,after in edits:
            if text.count(before)!=1:raise AssertionError(f'{label} delta site not unique: {before}')
            text=text.replace(before,after)
    return text


DELAYED_ACCURACY_CHANCE=_apply_chance_deltas(CHANCE_DELTAS[:4])
LOCK_FATIGUE_CHANCE=_apply_chance_deltas(CHANCE_DELTAS[:5])
ITEM_PICK_CHANCE=_apply_chance_deltas(CHANCE_DELTAS[:6])
HELD_EXTRA_CHANCE=_apply_chance_deltas(CHANCE_DELTAS[:7])
CRIT_THIRD_CHANCE=_apply_chance_deltas(CHANCE_DELTAS[:8])
CONVERSION_TYPE_CHANCE=_apply_chance_deltas(CHANCE_DELTAS[:9])
BOUNCE_ACCURACY_CHANCE=_apply_chance_deltas(CHANCE_DELTAS[:10])
CALLER_CHANCE=_apply_chance_deltas(CHANCE_DELTAS)   # the current twenty-one-field declaration


def _with_declared_chance(text,declaration=SHED_SKIN_CHANCE):
    """ast.dump of module text with its one top-level _chance replaced by the declared function (default SHED_SKIN_CHANCE)."""
    tree=ast.parse(text)
    at=[i for i,n in enumerate(tree.body) if isinstance(n,ast.FunctionDef) and n.name=='_chance']
    if len(at)!=1:raise AssertionError(f'expected one top-level _chance, found {len(at)}')
    tree.body[at[0]]=ast.parse(declaration).body[0]
    return ast.dump(tree,include_attributes=False)


class CompositionTests(unittest.TestCase):
    def runtime(self):
        result={name:object() for name in ('request_fast','installations','encode_fast','frame_witness_compiled','catalog')}
        result.update(public=NS(causal=NS(projector=NS(device=object()))),request={'engine_table':object()},
            execution_compiled=NS(device=object()),kernel_risk_compiled=NS(device=object()),
            speed_profile=NS(device=object()),no_output_compiled=None,leftovers_context=None,status_residual_context=None,
            direct_hit_mode='kernel-event')
        result.update({name+'_context':object() for name in CONTEXTS})
        return result

    def test_exact_ordinary_inventory_plus_existing_hypothesis_and_matching_schema(self):
        from gpu_engine import engine_source_frame_witness as witness
        witness._source()
        old=subprocess.check_output(['git','show','2b0ec76a:gpu_engine/engine_source_frame_witness.py'],text=True)
        inventory=next(ast.literal_eval(n.value) for n in ast.parse(old).body if isinstance(n,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id=='SOURCE_PINS' for t in n.targets))
        historical=subprocess.check_output(['git','show',ASSEMBLY+':gpu_engine/engine_source_frame_witness.py'],text=True)
        assembled=next(ast.literal_eval(n.value) for n in ast.parse(historical).body if isinstance(n,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id=='SOURCE_PINS' for t in n.targets))
        self.assertEqual(set(assembled)-set(inventory),{'v5_hypothetical_profile.py'})
        baseline=subprocess.check_output(['git','show',BASE+':gpu_engine/engine_source_frame_witness.py'],text=True)
        inherited=next(ast.literal_eval(n.value) for n in ast.parse(baseline).body if isinstance(n,ast.Assign)
            and any(isinstance(t,ast.Name) and t.id=='SOURCE_PINS' for t in n.targets))
        # Part 2 (217e75def) added request_law.py to SOURCE_PINS (89 -> 92 on main -> 93 with Part 2; Part 3 adds none).
        # Gen 3: the OHKO enrolment added ohko.py (94); the W03 formula enrolment (section 0.3) adds formula_moves.py (95);
        # the W04 side-condition enrolment adds side_conditions.py (96); the W03b random-power enrolment adds random_power.py;
        # the wave-1 integration (W13) enrols residual_volatiles.py; wave 2 (W05) enrols held_extra.py, markers.py and multihit.py;
        # RL / wave 4 enrols berries.py, power_markers.py and stockpile.py; wave 3 enrols future_attack.py (W08) and gated_moves.py (W12); wave 5 (W06) enrols locked_moves.py; wave 6 (W07) enrols two_turn.py; wave 7 (W10) enrols restrictions.py; W17 enrols party_order.py, special_damage.py; wave 10 (W24) enrols item_transfer.py; wave 11 (W26) enrols copy_moves.py; wave 12 (W27) enrols reflect_steal.py.
        self.assertEqual(set(witness.SOURCE_PINS)-set(inherited),{'infatuation.py','transform.py','forecast.py','request_law.py',
            'ohko.py','formula_moves.py','side_conditions.py','random_power.py','residual_volatiles.py',
            'held_extra.py','markers.py','multihit.py',
            'berries.py','power_markers.py','future_attack.py','gated_moves.py','stockpile.py','locked_moves.py','two_turn.py',
            'restrictions.py','party_order.py','special_damage.py','item_transfer.py','copy_moves.py','reflect_steal.py',
            'caller_wire.py','callers.py'})
        self.assertEqual(set(inherited)-set(witness.SOURCE_PINS),set())
        from test_gpu_engine_direct_hit_span_diagnostics import _apply_inherited
        for file,expected,historical_count in [('engine_full_v4_event_device.py',62,34),('engine_lifecycle_event_device.py',53,41),('engine_kernel_frame_risk.py',107,28)]:
            original=subprocess.check_output(['git','show','2b0ec76a:gpu_engine/'+file],text=True)
            original_table=next(n for n in ast.parse(original).body if isinstance(n,ast.ClassDef) and n.name=='Tables')
            self.assertEqual(sum(isinstance(n,ast.AnnAssign) for n in original_table.body),historical_count)
            expected_bytes=anchored(BASE,'gpu_engine/'+file)
            # Inherited main Focus Punch reveal-only MOVE delta (447dc0735), kept distinct from the mechanics-pin delta.
            if file=='engine_full_v4_event_device.py':
                expected_bytes=_apply_inherited('gpu_engine/'+file,expected_bytes)
            self.assertEqual(Path('gpu_engine',file).read_bytes(),expected_bytes)
            tree=ast.parse(Path('gpu_engine',file).read_text());table=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Tables')
            self.assertEqual(sum(isinstance(n,ast.AnnAssign) for n in table.body),expected)
            for call in ast.walk(tree):
                if isinstance(call,ast.Call) and isinstance(call.func,ast.Name) and call.func.id=='Tables':self.assertEqual(len(call.args),expected)
        for file in ['v5_hypothetical_profile.py','engine_calm_mind_callbacks.py','engine_swords_dance_callbacks.py','engine_spikes_callbacks.py']:
            parent='f99a51c3' if file=='v5_hypothetical_profile.py' else 'e5d38e3c'
            self.assertEqual(Path('gpu_engine',file).read_bytes(),subprocess.check_output(['git','show',parent+':gpu_engine/'+file]))

    def test_batched_original_kernel_seam_forwards_all_contexts_and_seals_edges(self):
        from gpu_engine import v5_hypothetical_batch as batch
        r=self.runtime();prepared,adapter=object(),object();captured={};leech=object()
        class AtKernel(RuntimeError):pass
        def frame(*args,**kwargs):captured.update(kwargs);raise AtKernel
        with ExitStack() as stack:
            stack.enter_context(patch.object(batch.driver,'_checked',return_value=r))
            stack.enter_context(patch.object(batch.driver,'_checked_witness'))
            history=stack.enter_context(patch.object(batch.driver,'_leech_history',return_value=leech))
            stack.enter_context(patch.object(batch.v5_observation,'check_adapter',return_value=r['catalog']))
            stack.enter_context(patch.object(batch.jax,'jit',side_effect=lambda function:function))
            stack.enter_context(patch.object(batch.driver,'_frame',side_effect=frame))
            executor=batch._Executor(prepared,adapter)
            core=NS(admitted=np.ones(1,bool))
            publics=(object(),object())
            with self.assertRaises(AtKernel):executor.run(core,publics,(),object(),object(),object(),np.ones(1,bool))
            history.assert_called_once_with(r,core,publics,core.admitted)
            self.assertIs(captured['leech_history'],leech)
            for name in CONTEXTS:self.assertIs(captured[name+'_context'],r[name+'_context'])
            self.assertIsInstance(captured['hypothetical_profile'],batch.hypothesis.Context)
            self.assertIs(captured['hypothetical_profile'].data,r['speed_profile'].device)
            executor.check()
            for name in CONTEXTS:
                original=r[name+'_context']
                for replacement in (None,object()):
                    r[name+'_context']=replacement
                    with self.subTest(name=name,cleared=replacement is None),self.assertRaisesRegex(ValueError,'edges changed'):executor.check()
                r[name+'_context']=original
            original=r['direct_hit_mode']
            for replacement in (None,'changed-mode'):
                r['direct_hit_mode']=replacement
                with self.assertRaisesRegex(ValueError,'edges changed'):executor.check()
            r['direct_hit_mode']=original
            executor.check()

    def test_scalar_original_kernel_seam_forwards_all_contexts_without_enabling_profiles(self):
        from gpu_engine import v5_public_branch as branch
        r=self.runtime();captured={};leech=object();opponent=object();root=NS(prepared=object(),public=object(),history=NS(owner=0))
        current=NS(requests=(NS(actions=object()),NS(actions=object())),orders=(object(),object()),cursor=object(),admitted=np.ones(1,bool))
        class AtKernel(RuntimeError):pass
        def frame(*args,**kwargs):captured.update(kwargs);raise AtKernel
        with ExitStack() as stack:
            stack.enter_context(patch.object(branch.driver,'_checked',return_value=r))
            stack.enter_context(patch.object(branch,'core',return_value=current))
            stack.enter_context(patch.object(branch.actions,'route_choice',return_value=NS(admitted=np.ones(1,bool),engine_action=np.zeros(1,np.int32))))
            stack.enter_context(patch.object(branch,'_opponent_public',return_value=opponent))
            history=stack.enter_context(patch.object(branch.driver,'_leech_history',return_value=leech))
            stack.enter_context(patch.object(branch,'_stream',return_value=object()))
            stack.enter_context(patch.object(branch.driver,'_frame',side_effect=frame))
            with self.assertRaises(AtKernel):branch.step(root,(0,0),chance_inputs=object())
            history.assert_called_once_with(r,current,(root.public,opponent),current.admitted)
            self.assertIs(captured['leech_history'],leech)
        for name in CONTEXTS:self.assertIs(captured[name+'_context'],r[name+'_context'])
        self.assertIsNone(captured['hypothetical_profile'])


    def test_whole_ordinary_driver_and_exact_private_adapter_extension(self):
        class Driver(ast.NodeTransformer):
            def visit_FunctionDef(self,n):
                if n.name=='_frame':
                    pairs=list(zip(n.args.kwonlyargs,n.args.kw_defaults))
                    extra=[d for a,d in pairs if a.arg=='hypothetical_profile']
                    if extra:self_case.assertEqual(ast.dump(extra[0]),'Constant(value=None)')
                    pairs=[(a,d)for a,d in pairs if a.arg!='hypothetical_profile']
                    n.args.kwonlyargs=[a for a,d in pairs];n.args.kw_defaults=[d for a,d in pairs]
                return self.generic_visit(n)
            def visit_Call(self,n):
                n=self.generic_visit(n)
                for k in n.keywords:
                    if k.arg=='_hypothetical_profile':self_case.assertEqual(ast.unparse(k.value),'hypothetical_profile')
                n.keywords=[k for k in n.keywords if k.arg!='_hypothetical_profile'];return n
            def visit_BoolOp(self,n):
                if ast.unparse(n)=='weather_profile_data is None and hypothetical_profile is None':return n.values[0]
                return self.generic_visit(n)
        self_case=self
        old=subprocess.check_output(['git','show','2b0ec76a:gpu_engine/engine_retained_encoder_driver.py'],text=True)
        new=subprocess.check_output(['git','show',ASSEMBLY+':gpu_engine/engine_retained_encoder_driver.py'],text=True)
        normalize=lambda s:ast.dump(Driver().visit(ast.parse(s)),include_attributes=False)
        self.assertEqual(normalize(old),normalize(new))
        original='engine = _rows(source_ready, core.engine, result.step.state)'
        self.assertEqual(new.count(original),1)
        changed=new.replace(original,'engine = _rows(~source_ready, core.engine, result.step.state)')
        self.assertNotEqual(normalize(old),normalize(changed))
        class Adapter(ast.NodeTransformer):
            def visit_Call(self,n):
                n=self.generic_visit(n)
                for k in n.keywords:
                    if k.arg=='sleep_powder_context':self_case.assertIn(ast.unparse(k.value),("r['sleep_powder_context']","runtime['sleep_powder_context']"))
                n.keywords=[k for k in n.keywords if k.arg!='sleep_powder_context'];return n
            def visit_Assign(self,n):
                if any(isinstance(t,ast.Name)and t.id=='names'for t in n.targets)and isinstance(n.value,ast.Tuple):
                    n.value.elts=[x for x in n.value.elts if not(isinstance(x,ast.Constant)and x.value=='sleep_powder_context')]
                return self.generic_visit(n)
        for file in ('v5_public_branch.py','v5_hypothetical_batch.py'):
            old=subprocess.check_output(['git','show','dc981dd8:gpu_engine/'+file],text=True)
            new=subprocess.check_output(['git','show',ASSEMBLY+':gpu_engine/'+file],text=True)
            normalize=lambda s:ast.dump(Adapter().visit(ast.parse(s)),include_attributes=False)
            self.assertEqual(normalize(old),normalize(new))


    def test_current_assembly_preserves_the_reviewed_driver_and_only_extends_chance_width(self):
        from gpu_engine import transition
        self.assertEqual(transition.EFFECT_BOUNDS,(16,16,4,2,2))
        self.assertEqual(Path('gpu_engine/engine_retained_encoder_driver.py').read_bytes(),
            subprocess.check_output(['git','show',BASE+':gpu_engine/engine_retained_encoder_driver.py']))
        old_branch=subprocess.check_output(['git','show',BASE+':gpu_engine/v5_public_branch.py'],text=True)
        cur_branch=Path('gpu_engine/v5_public_branch.py').read_text()
        self.assertNotEqual(cur_branch,old_branch)
        self.assertEqual(cur_branch,_with_declared_public_branch_w17(old_branch))
        old=subprocess.check_output(['git','show',BASE+':gpu_engine/v5_hypothetical_batch.py'],text=True)
        functions=[n for n in ast.parse(old).body if isinstance(n,ast.FunctionDef) and n.name=='_chance']
        self.assertEqual(len(functions),1)
        function=functions[0];lines=old.splitlines(True)
        chance=''.join(lines[function.lineno-1:function.end_lineno])
        replacements=(('(1,2,4)','(1,2,len(transition.EFFECT_BOUNDS))',2),
            ('np.array([16,16,4,2])','np.array(transition.EFFECT_BOUNDS)',1))
        for before,after,count in replacements:
            self.assertEqual(chance.count(before),count)
            chance=chance.replace(before,after)
        lines[function.lineno-1:function.end_lineno]=[chance]
        expected=''.join(lines)
        current=Path('gpu_engine/v5_hypothetical_batch.py').read_text()
        shape=lambda text:ast.dump(ast.parse(text),include_attributes=False)
        # The inherited Shed Skin drift (SHED_SKIN_CHANCE), declared separately over the fifth-coordinate extension: it
        # keeps the effect stream's full width and is a real change to the extended anchor.
        self.assertEqual(SHED_SKIN_CHANCE.count('(1,2,len(transition.EFFECT_BOUNDS))'),1)
        self.assertEqual(SHED_SKIN_CHANCE.count('np.array(transition.EFFECT_BOUNDS)'),1)
        shed_skin=_with_declared_chance(expected)
        self.assertNotEqual(shape(expected),shed_skin)
        # The inherited W03b constructor drift (RANDOM_POWER_CHANCE), declared separately after Shed Skin: random_power is
        # the ninth ChanceInputs field, shape (1,2), integral [0,30300), optional key-derived. It is a real change to the
        # Shed Skin declaration.
        self.assertEqual(transition.ChanceInputs._fields.index('random_power'),8)
        for before,after in RANDOM_POWER_EDITS:self.assertEqual(RANDOM_POWER_CHANCE.count(after),1)
        random_power=_with_declared_chance(expected,RANDOM_POWER_CHANCE)
        self.assertNotEqual(shed_skin,random_power)
        # The inherited W13 constructor drift (RESIDUAL_TIES_CHANCE), declared separately after W03b: residual_ties is
        # the tenth ChanceInputs field, shape (1,RESIDUAL_TIES_COLUMNS) = (1,8), integral [0,RESIDUAL_TIES_BOUND) = [0,2),
        # optional key-derived. It is a real change to the W03b declaration, and K's ten-field declaration is exactly the
        # first three declared drifts over the extended anchor.
        self.assertEqual(transition.ChanceInputs._fields.index('residual_ties'),9)
        self.assertEqual((transition.RESIDUAL_TIES_COLUMNS,transition.RESIDUAL_TIES_BOUND),(8,2))
        for before,after in RESIDUAL_TIES_EDITS:self.assertEqual(RESIDUAL_TIES_CHANCE.count(after),1)
        self.assertEqual(_apply_chance_deltas(CHANCE_DELTAS[:2]),RESIDUAL_TIES_CHANCE)
        k_declared=_with_declared_chance(expected,RESIDUAL_TIES_CHANCE)
        self.assertNotEqual(random_power,k_declared)
        # The W05 constructor drift (MULTIHIT_CHANCE), declared separately after K's W13 one: multihit is the eleventh
        # ChanceInputs field (position 10), shape (1,2,MULTIHIT_WIDTH) = (1,2,20), column c integral in
        # [0,MULTIHIT_BOUNDS[c]) per column, optional key-derived. It is a real change to K's ten-field declaration (which
        # no longer reaches the current source).
        self.assertEqual(transition.ChanceInputs._fields.index('multihit'),10)
        self.assertEqual(transition.multihit_rules.MULTIHIT_WIDTH,20)
        self.assertEqual(tuple(transition.multihit_rules.MULTIHIT_BOUNDS),(8,)+(16,)*8+(100,)*3+(60,)*4+(4,)*4)   # Q2
        for before,after in MULTIHIT_EDITS:self.assertEqual(MULTIHIT_CHANCE.count(after),1)
        self.assertEqual(_apply_chance_deltas(CHANCE_DELTAS[:3]),MULTIHIT_CHANCE)
        w05_declared=_with_declared_chance(expected,MULTIHIT_CHANCE)
        self.assertNotEqual(k_declared,w05_declared)
        self.assertNotEqual(k_declared,shape(current))
        # The W08 constructor drift (DELAYED_ACCURACY_CHANCE): delayed_accuracy is the twelfth field (position 11),
        # shape (1,2), integral [0,100), optional key-derived.
        self.assertEqual(transition.ChanceInputs._fields.index('delayed_accuracy'),11)
        self.assertEqual(transition.DELAYED_ACCURACY_BOUND,100)
        for before,after in DELAYED_ACCURACY_EDITS:self.assertEqual(DELAYED_ACCURACY_CHANCE.count(after),1)
        w08_declared=_with_declared_chance(expected,DELAYED_ACCURACY_CHANCE)
        self.assertNotEqual(w05_declared,w08_declared)
        self.assertNotEqual(w08_declared,shape(current))
        # The W06 constructor drift (LOCK_FATIGUE_CHANCE): lock_fatigue is the thirteenth field (position 12),
        # shape (1,2), integral [0,LOCK_FATIGUE_BOUND) = [0,4), optional key-derived.
        self.assertEqual(transition.ChanceInputs._fields.index('lock_fatigue'),12)
        self.assertEqual(transition.LOCK_FATIGUE_BOUND,4)
        for before,after in LOCK_FATIGUE_EDITS:self.assertEqual(LOCK_FATIGUE_CHANCE.count(after),1)
        w06_declared=_with_declared_chance(expected,LOCK_FATIGUE_CHANCE)
        self.assertNotEqual(w08_declared,w06_declared)
        self.assertNotEqual(w06_declared,shape(current))
        # The W19 constructor drift (ITEM_PICK_CHANCE): item_pick is the fourteenth field (position 13),
        # shape (1,2), integral [0,ITEM_PICK_BOUND) = [0,60), optional key-derived.
        self.assertEqual(transition.ChanceInputs._fields.index('item_pick'),13)
        self.assertEqual(transition.ITEM_PICK_BOUND,60)
        for before,after in ITEM_PICK_EDITS:self.assertEqual(ITEM_PICK_CHANCE.count(after),1)
        w19_declared=_with_declared_chance(expected,ITEM_PICK_CHANCE)
        self.assertNotEqual(w06_declared,w19_declared)
        self.assertNotEqual(w19_declared,shape(current))
        # The W21 constructor drift (HELD_EXTRA_CHANCE): quick_claw (14) and held_extra (15).
        self.assertEqual(transition.ChanceInputs._fields[14:16],('quick_claw','held_extra'))
        self.assertEqual((transition.held_rules.QUICK_CLAW_BOUND,transition.held_rules.HELD_EXTRA_WIDTH),(5,15))
        self.assertEqual(tuple(transition.held_rules.HELD_EXTRA_BOUNDS),(100,)*6+(10,)*9)
        for before,after in HELD_EXTRA_EDITS:self.assertEqual(HELD_EXTRA_CHANCE.count(after),1)
        w21_declared=_with_declared_chance(expected,HELD_EXTRA_CHANCE)
        self.assertNotEqual(w19_declared,w21_declared)
        self.assertNotEqual(w21_declared,shape(current))
        # The W18 constructor drift (CRIT_THIRD_CHANCE): crit_third (16).
        self.assertEqual(transition.ChanceInputs._fields.index('crit_third'),16)
        self.assertEqual((transition.crits.CRIT_THIRD_HITS,transition.crits.CRIT_THIRD_BOUND),(6,3))
        for before,after in CRIT_THIRD_EDITS:self.assertEqual(CRIT_THIRD_CHANCE.count(after),1)
        w18_declared=_with_declared_chance(expected,CRIT_THIRD_CHANCE)
        self.assertNotEqual(w21_declared,w18_declared)
        self.assertNotEqual(w18_declared,shape(current))
        # The W26 constructor drift (CONVERSION_TYPE_CHANCE): conversion_type (17).
        self.assertEqual(transition.ChanceInputs._fields.index('conversion_type'),17)
        self.assertEqual(transition.CONVERSION_TYPE_BOUND,12252240)
        for before,after in CONVERSION_TYPE_EDITS:self.assertEqual(CONVERSION_TYPE_CHANCE.count(after),1)
        self.assertEqual(_apply_chance_deltas(CHANCE_DELTAS[:9]),CONVERSION_TYPE_CHANCE)
        w26_declared=_with_declared_chance(expected,CONVERSION_TYPE_CHANCE)
        self.assertNotEqual(w18_declared,w26_declared)
        self.assertNotEqual(w26_declared,shape(current))
        # The W27 constructor drift (BOUNCE_ACCURACY_CHANCE): bounce_accuracy (18).
        self.assertEqual(transition.ChanceInputs._fields.index('bounce_accuracy'),18)
        self.assertEqual(transition.BOUNCE_ACCURACY_BOUND,100)
        for before,after in BOUNCE_ACCURACY_EDITS:self.assertEqual(BOUNCE_ACCURACY_CHANCE.count(after),1)
        self.assertEqual(_apply_chance_deltas(CHANCE_DELTAS[:10]),BOUNCE_ACCURACY_CHANCE)
        w27_declared=_with_declared_chance(expected,BOUNCE_ACCURACY_CHANCE)
        self.assertNotEqual(w26_declared,w27_declared)
        self.assertNotEqual(w27_declared,shape(current))
        # The W25 constructor drift (CALLER_CHANCE): caller_pick (19) and metronome (20), twentieth and twenty-first fields.
        self.assertEqual(transition.ChanceInputs._fields[19:],('caller_pick','metronome'))
        self.assertEqual((transition.caller_rules.CALLER_PICK_BOUND,transition.caller_wire.METRONOME_BOUND),(232792560,336))
        self.assertEqual(len(transition.ChanceInputs._fields),21)
        for before,after in CALLER_EDITS:self.assertEqual(CALLER_CHANCE.count(after),1)
        self.assertEqual(_apply_chance_deltas(CHANCE_DELTAS),CALLER_CHANCE)
        declared=_with_declared_chance(expected,CALLER_CHANCE)
        self.assertNotEqual(w27_declared,declared)
        self.assertNotEqual(w05_declared,shape(current))
        self.assertEqual(declared,shape(current))
        # Reconstruction is order- and membership-exact: dropping any declared delta, or swapping any pair,
        # either fails at a non-unique site or does not reach the current source.
        wrong_orders=([CHANCE_DELTAS[:i] for i in range(len(CHANCE_DELTAS))]
                      +[CHANCE_DELTAS[:i]+CHANCE_DELTAS[i+1:] for i in range(len(CHANCE_DELTAS))]
                      +[CHANCE_DELTAS[:i]+(CHANCE_DELTAS[i+1],CHANCE_DELTAS[i])+CHANCE_DELTAS[i+2:]
                        for i in range(len(CHANCE_DELTAS)-1)]
                      +[CHANCE_DELTAS[::-1]])
        for deltas in wrong_orders:
            with self.subTest(deltas=[label for label,_ in deltas]):
                try:text=_apply_chance_deltas(deltas)
                except AssertionError:continue
                self.assertNotEqual(_with_declared_chance(expected,text),shape(current))
        names="name in ('effect','shed_skin','random_power','residual_ties','multihit','delayed_accuracy','lock_fatigue','item_pick','quick_claw','held_extra','crit_third','conversion_type','bounce_accuracy','caller_pick','metronome')"
        for before,after,count in (
                ('(1,2,len(transition.EFFECT_BOUNDS))','(1,2,4)',1),
                ('np.array(transition.EFFECT_BOUNDS)','np.array(transition.EFFECT_BOUNDS[:-1])',1),
                ('np.asarray(x)>=limit','np.asarray(x)>limit',1),
                ("direct_hit_context=r['direct_hit_context']",'direct_hit_context=None',1),
                # Shed Skin: the None pass, its shape and its limit (same mutations, on the current twenty-one-field text).
                (names,names.replace("'shed_skin',",''),1),
                (',(1,2,len(transition.EFFECT_BOUNDS)),(1,2),(1,2),',',(1,2,len(transition.EFFECT_BOUNDS)),(1,),(1,2),',1),
                ('np.array(transition.EFFECT_BOUNDS),100,30300,','np.array(transition.EFFECT_BOUNDS),101,30300,',1),
                # W03b random_power: the None pass, a wrong shape, an out-of-bound limit and a non-integral admission.
                (names,names.replace("'random_power',",''),1),
                (',(1,2,len(transition.EFFECT_BOUNDS)),(1,2),(1,2),',',(1,2,len(transition.EFFECT_BOUNDS)),(1,2),(1,),',1),
                (',(1,2,len(transition.EFFECT_BOUNDS)),(1,2),(1,2),',',(1,2,len(transition.EFFECT_BOUNDS)),(1,2),(1,2,1),',1),
                ('np.array(transition.EFFECT_BOUNDS),100,30300,','np.array(transition.EFFECT_BOUNDS),100,30301,',1),
                ('np.array(transition.EFFECT_BOUNDS),100,30300,','np.array(transition.EFFECT_BOUNDS),100,30300.5,',1),
                ('x.dtype!=j.int32',"(x.dtype!=j.int32 and name!='random_power')",1),
                # W13 residual_ties: the None pass, two wrong shapes, an out-of-bound limit and a non-integral admission.
                (names,names.replace("'residual_ties',",''),1),
                ('(1,transition.RESIDUAL_TIES_COLUMNS),','(1,2),',1),
                ('(1,transition.RESIDUAL_TIES_COLUMNS),','(1,transition.RESIDUAL_TIES_COLUMNS,1),',1),
                ('transition.RESIDUAL_TIES_BOUND,np.array(','transition.RESIDUAL_TIES_BOUND+1,np.array(',1),
                ('x.dtype!=j.int32',"(x.dtype!=j.int32 and name!='residual_ties')",1),
                # W05 multihit: the None pass, two wrong shapes, an out-of-bound and a scalar (not per-column) limit, and a
                # non-integral admission.
                (names,names.replace("'multihit',",''),1),
                ('(1,2,transition.multihit_rules.MULTIHIT_WIDTH),','(1,2,transition.multihit_rules.MULTIHIT_WIDTH-1),',1),
                ('(1,2,transition.multihit_rules.MULTIHIT_WIDTH),','(1,transition.multihit_rules.MULTIHIT_WIDTH),',1),
                ('np.array(transition.multihit_rules.MULTIHIT_BOUNDS),','np.array(transition.multihit_rules.MULTIHIT_BOUNDS)+1,',1),
                ('np.array(transition.multihit_rules.MULTIHIT_BOUNDS),','max(transition.multihit_rules.MULTIHIT_BOUNDS),',1),
                ('x.dtype!=j.int32',"(x.dtype!=j.int32 and name!='multihit')",1),
                # W08 delayed_accuracy: the None pass, a wrong shape, an out-of-bound limit and a non-integral admission.
                (names,names.replace("'delayed_accuracy',",''),1),
                ('MULTIHIT_WIDTH),(1,2),(1,2),(1,2),','MULTIHIT_WIDTH),(1,),(1,2),(1,2),',1),
                ('transition.DELAYED_ACCURACY_BOUND,','transition.DELAYED_ACCURACY_BOUND+1,',1),
                ('x.dtype!=j.int32',"(x.dtype!=j.int32 and name!='delayed_accuracy')",1),
                # W06 lock_fatigue: the None pass, two wrong shapes, an out-of-bound limit and a non-integral admission.
                (names,names.replace("'lock_fatigue',",''),1),
                ('MULTIHIT_WIDTH),(1,2),(1,2),(1,2),','MULTIHIT_WIDTH),(1,2),(1,),(1,2),',1),
                ('MULTIHIT_WIDTH),(1,2),(1,2),(1,2),','MULTIHIT_WIDTH),(1,2),(1,2,1),(1,2),',1),
                ('transition.LOCK_FATIGUE_BOUND,','transition.LOCK_FATIGUE_BOUND+1,',1),
                ('x.dtype!=j.int32',"(x.dtype!=j.int32 and name!='lock_fatigue')",1),
                # W19 item_pick: the None pass, two wrong shapes, an out-of-bound limit and a non-integral admission.
                (names,names.replace("'item_pick',",''),1),
                ('MULTIHIT_WIDTH),(1,2),(1,2),(1,2),','MULTIHIT_WIDTH),(1,2),(1,2),(1,),',1),
                ('MULTIHIT_WIDTH),(1,2),(1,2),(1,2),','MULTIHIT_WIDTH),(1,2),(1,2),(1,2,1),',1),
                ('transition.ITEM_PICK_BOUND,','transition.ITEM_PICK_BOUND+1,',1),
                ('x.dtype!=j.int32',"(x.dtype!=j.int32 and name!='item_pick')",1),
                # W21 quick_claw and held_extra: each None pass, wrong shapes, an out-of-bound and a scalar limit.
                (names,names.replace("'quick_claw',",''),1),
                (names,names.replace("'held_extra',",''),1),
                ('(1,),(1,2,transition.held_rules.HELD_EXTRA_WIDTH)','(1,2),(1,2,transition.held_rules.HELD_EXTRA_WIDTH)',1),
                ('(1,2,transition.held_rules.HELD_EXTRA_WIDTH)','(1,2,transition.held_rules.HELD_EXTRA_WIDTH-1)',1),
                ('transition.held_rules.QUICK_CLAW_BOUND','transition.held_rules.QUICK_CLAW_BOUND+1',1),
                ('np.array(transition.held_rules.HELD_EXTRA_BOUNDS)','max(transition.held_rules.HELD_EXTRA_BOUNDS)',1),
                ('x.dtype!=j.int32',"(x.dtype!=j.int32 and name!='held_extra')",1),
                # W18 crit_third: the None pass, two wrong shapes, an out-of-bound limit and a non-integral admission.
                (names,names.replace("'crit_third',",''),1),
                ('(1,2,transition.crits.CRIT_THIRD_HITS),','(1,2,transition.crits.CRIT_THIRD_HITS-1),',1),
                ('(1,2,transition.crits.CRIT_THIRD_HITS),','(1,transition.crits.CRIT_THIRD_HITS),',1),
                ('transition.crits.CRIT_THIRD_BOUND,','transition.crits.CRIT_THIRD_BOUND+1,',1),
                ('x.dtype!=j.int32',"(x.dtype!=j.int32 and name!='crit_third')",1),
                # W26 conversion_type: the None pass, two wrong shapes, an out-of-bound and a non-integral limit, and a
                # non-integral admission.
                (names,names.replace("'conversion_type',",''),1),
                ('transition.crits.CRIT_THIRD_HITS),(1,2),(1,2),','transition.crits.CRIT_THIRD_HITS),(1,),(1,2),',1),
                ('transition.crits.CRIT_THIRD_HITS),(1,2),(1,2),','transition.crits.CRIT_THIRD_HITS),(1,2,1),(1,2),',1),
                (',transition.CONVERSION_TYPE_BOUND,',',transition.CONVERSION_TYPE_BOUND+1,',1),
                (',transition.CONVERSION_TYPE_BOUND,',',transition.CONVERSION_TYPE_BOUND+.5,',1),
                ('x.dtype!=j.int32',"(x.dtype!=j.int32 and name!='conversion_type')",1),
                # W27 bounce_accuracy: the None pass, a wrong shape, an out-of-bound limit and a non-integral admission.
                (names,names.replace("'bounce_accuracy',",''),1),
                ('transition.crits.CRIT_THIRD_HITS),(1,2),(1,2),','transition.crits.CRIT_THIRD_HITS),(1,2),(1,),',1),
                (',transition.BOUNCE_ACCURACY_BOUND,',',transition.BOUNCE_ACCURACY_BOUND+1,',1),
                ('x.dtype!=j.int32',"(x.dtype!=j.int32 and name!='bounce_accuracy')",1),
                # W25 caller_pick and metronome: each None pass, a wrong shape and an out-of-bound limit.
                (names,names.replace("'caller_pick',",''),1),
                (names,names.replace(",'metronome'",''),1),
                ('(1,2),(1,2))','(1,),(1,2))',1),
                ('(1,2),(1,2))','(1,2),(1,))',1),
                ('transition.caller_rules.CALLER_PICK_BOUND','transition.caller_rules.CALLER_PICK_BOUND+1',1),
                ('transition.caller_wire.METRONOME_BOUND','transition.caller_wire.METRONOME_BOUND+1',1)):
            self.assertEqual(current.count(before),count)
            changed=current.replace(before,after)
            self.assertNotEqual(declared,shape(changed))


    def test_forecast_keeps_complete_integrated_private_sources(self):
        normalize=lambda s:ast.dump(ast.parse(s),include_attributes=False)
        for file in ('engine_retained_encoder_driver.py','v5_public_branch.py','v5_hypothetical_batch.py'):
            old=subprocess.check_output(['git','show','766833fc8e6f40d2ffa80aa95a19fd940a519f33:gpu_engine/'+file],text=True)
            if file=='v5_hypothetical_batch.py':
                # The inherited Shed Skin _chance drift and, after it, the W03b random_power drift, the W13 residual_ties
                # drift, W05, W08, W06, W19, W21, W18, W26 and then W27 bounce_accuracy drift, each declared separately;
                # all else stays bound. No earlier declaration reaches the source any longer.
                current=normalize(Path('gpu_engine',file).read_text())
                for earlier in (RANDOM_POWER_CHANCE,RESIDUAL_TIES_CHANCE,MULTIHIT_CHANCE,DELAYED_ACCURACY_CHANCE,LOCK_FATIGUE_CHANCE,ITEM_PICK_CHANCE,HELD_EXTRA_CHANCE,CRIT_THIRD_CHANCE,CONVERSION_TYPE_CHANCE,BOUNCE_ACCURACY_CHANCE):
                    self.assertNotEqual(_with_declared_chance(old,earlier),current)
                self.assertEqual(_with_declared_chance(old,CALLER_CHANCE),current)
                continue
            if file=='v5_public_branch.py':
                current=normalize(Path('gpu_engine',file).read_text())
                self.assertNotEqual(normalize(old),current)
                self.assertEqual(normalize(_with_declared_public_branch_w17(old)),current)
                continue
            self.assertEqual(normalize(old),normalize(Path('gpu_engine',file).read_text()))

if __name__=='__main__':unittest.main()
