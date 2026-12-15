"""Ordinary (mid-battle) Intimidate entry through both FULL owners; no step kernel, game or model.

Light replacement coverage for ordinary_intimidate_owning, with the same fixtures and assertions. The full
consumer is compiled once (ledger, frame, stream, public and the active mask as arguments) instead of being
called eagerly six times, and the B=8 guard test builds its pre-entry tape without consumers: a fresh
accounting frame over the real initialized cursor and risk carry (the guards read neither prior consumption).
The FULL words are checked against Showdown's lines exactly as before.
"""
import ast
from pathlib import Path
import subprocess
import unittest
from types import SimpleNamespace
import jax
import jax.numpy as j
import numpy as np
from gpu_engine import entry,engine_lifecycle_callbacks as life,engine_public_events as events
from gpu_engine import engine_intimidate_callbacks as intimidate,engine_execution_completeness as ex
from gpu_engine import engine_kernel_frame_risk as risks,engine_full_v4_event_device as full,v4_encoder as v4,public_wire
from gpu_engine import engine_source_frame_witness as witness
from gpu_engine_default_observer_ast import dump_default_program
import test_gpu_engine_intimidate_owning_event as initial_fixture


# Fidelity M1's approved entry physics change: switchOut's clearVolatile ends mustrecharge (entry.depart). The block
# is removed only when it is exactly this code, once; any other edit of entry's default program still fails.
M1_RECHARGE_DEPART=ast.parse("""if hasattr(state,'recharge_counter'):
    state=state._replace(recharge_counter=state.recharge_counter.at[rows,side,active].set(
        jnp.where(eligible,0,state.recharge_counter[rows,side,active])))""").body[0]


def strip_m1_recharge(depart,*,required=False):
 """entry.depart (a FunctionDef, edited in place) without M1's approved recharge clear."""
 test=ast.dump(M1_RECHARGE_DEPART.test)
 found=[n for n in depart.body if isinstance(n,ast.If)and ast.dump(n.test)==test]
 assert len(found)<=1 and (found or not required),'entry.depart: the M1 recharge clear is missing or repeated'
 for n in found:
  assert ast.dump(n)==ast.dump(M1_RECHARGE_DEPART),'entry.depart: the M1 recharge clear differs from the approved code'
  depart.body.remove(n)
 return depart


# Fidelity M2's approved entry physics change, a second block beside M1's: switchOut's clearVolatile also ends
# perishsong, yawn and the departing mon's own partiallytrapped. Removed only when it is exactly this code, once.
M2_VOLATILES_DEPART=ast.parse("""if hasattr(state,'perish_counter'):
    state=state._replace(**{name:getattr(state,name).at[rows,side,active].set(jnp.where(eligible,
        -1 if name=='partial_trap_source' else 0,getattr(state,name)[rows,side,active]))
        for name in ('perish_counter','yawn_counter','partial_trap_counter','partial_trap_source')})""").body[0]


def strip_m2_volatiles(depart,*,required=False):
 """entry.depart (a FunctionDef, edited in place) without M2's approved perish/yawn/partial-trap clear."""
 test=ast.dump(M2_VOLATILES_DEPART.test)
 found=[n for n in depart.body if isinstance(n,ast.If)and ast.dump(n.test)==test]
 assert len(found)<=1 and (found or not required),'entry.depart: the M2 volatile clear is missing or repeated'
 for n in found:
  assert ast.dump(n)==ast.dump(M2_VOLATILES_DEPART),'entry.depart: the M2 volatile clear differs from the approved code'
  depart.body.remove(n)
 return depart


# PR 3's approved entry change: the departing mon's own infatuation source resets with its volatiles, and a SOURCE's
# departure no longer ends the opposing holder's relation (the attract condition's onUpdate does, at the next Update
# that actually runs: infatuation.update). Removed only when it is exactly this block, once.
INFATUATION_DEPART=ast.parse("""if hasattr(state,'attract_source'):
    state=state._replace(attract_source=state.attract_source.at[rows,side,active].set(
        jnp.where(eligible,-1,state.attract_source[rows,side,active])))""").body[0]


def strip_infatuation_departure(depart,*,required=False):
 """entry.depart without PR 3's holder-source reset. A source-departure cleanup call (the removed
 infatuation.source_departed, or any infatuation call) is refused outright: the substantive change itself."""
 calls=[n for n in ast.walk(depart)if isinstance(n,ast.Call)and isinstance(n.func,ast.Attribute)
  and isinstance(n.func.value,ast.Name)and n.func.value.id=='infatuation']
 assert not calls,'entry.depart: a source departure must not end the opposing infatuation'
 assert not [n for n in ast.walk(depart)if isinstance(n,ast.ImportFrom)and any(a.name=='infatuation'for a in n.names)],\
  'entry.depart: no infatuation import'
 test=ast.dump(INFATUATION_DEPART.test)
 found=[n for n in depart.body if isinstance(n,ast.If)and ast.dump(n.test)==test]
 assert len(found)<=1 and (found or not required),'entry.depart: the holder-source reset is missing or repeated'
 for n in found:
  assert ast.dump(n)==ast.dump(INFATUATION_DEPART),'entry.depart: the holder-source reset differs from the approved code'
  prev=depart.body[depart.body.index(n)-1]
  assert isinstance(prev,ast.For)and 'volatile' in [getattr(e,'value',None)for e in getattr(prev.iter,'elts',())],\
   'entry.depart: the holder-source reset moved (it follows the clearVolatile loop)'
  depart.body.remove(n)
 return depart


# Transform's approved entry physics change (gpu_engine/transform.py): the module imports transform, departure reverts a
# transformed active (after the Natural Cure read) and keeps its Truant clock (Showdown's truantTurn is a Pokemon field),
# and entry writes the clock only for a Truant holder. Each piece is removed or restored only when it is exactly this code.
TRANSFORM_IMPORT=ast.parse("from . import transform as shift").body[0]
TRANSFORM_DEPART=ast.parse("""keep_clock=jnp.zeros_like(eligible)
if hasattr(state,'transformed'):
    keep_clock=state.transformed[rows,side]
    state,_=shift.revert(state,side,eligible)""").body
TRANSFORM_DEPART_CLOCK=(ast.parse("eligible & ~keep_clock",mode='eval').body,ast.parse("eligible",mode='eval').body)
TRANSFORM_ENTER_CLOCK=(ast.parse("eligible & table.truant[ability]",mode='eval').body,ast.parse("eligible",mode='eval').body)


def _restore_once(node,pair,required):
 """Replace the one occurrence of pair[0] (by AST) with pair[1] in node, in place."""
 want=ast.dump(pair[0]);count=[0]
 class Restore(ast.NodeTransformer):
  def visit(self,n):
   if isinstance(n,ast.expr)and ast.dump(n)==want:count[0]+=1;return ast.parse(ast.unparse(pair[1]),mode='eval').body
   return super().visit(n)
 Restore().visit(node)
 assert count[0]<=1 and (count[0] or not required),'entry: the Transform clock gate is missing or repeated'
 return node


def strip_transform_depart(depart,*,required=False):
 """entry.depart (edited in place) without Transform's approved revert and Truant-clock keep."""
 dumps=[ast.dump(n)for n in TRANSFORM_DEPART];body=[ast.dump(n)for n in depart.body]
 found=[i for i in range(len(body))if body[i:i+len(dumps)]==dumps]
 assert len(found)<=1 and (found or not required),'entry.depart: the Transform revert is missing or repeated'
 for i in found:del depart.body[i:i+len(dumps)]
 return _restore_once(depart,TRANSFORM_DEPART_CLOCK,required)


def strip_transform_enter(enter,*,required=False):
 """entry.enter (edited in place) with the Truant clock written for every entrant again (Transform's approved gate removed)."""
 return _restore_once(enter,TRANSFORM_ENTER_CLOCK,required)


def strip_transform_module(tree,*,required=False):
 """An entry module tree (edited in place) without every Transform piece."""
 found=[n for n in tree.body if ast.dump(n)==ast.dump(TRANSFORM_IMPORT)]
 assert len(found)<=1 and (found or not required),'entry: the transform import is missing or repeated'
 for n in found:tree.body.remove(n)
 strip_transform_depart(next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='depart'),required=required)
 strip_transform_enter(next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='enter'),required=required)
 return tree


def default_entry_program(text,*,require_infatuation=False):
 tree=ast.parse(text)
 strip_infatuation_departure(next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='depart'),required=require_infatuation)
 strip_transform_module(tree)
 strip_m1_recharge(next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='depart'))
 strip_m2_volatiles(next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='depart'))
 fields=('spikes_type_count','spikes_item_count','spikes_boots_item','shed_skin')
 table=next(n for n in tree.body if isinstance(n,ast.ClassDef)and n.name=='EntryTable')
 added=[n for n in table.body if isinstance(n,ast.AnnAssign)and n.target.id in fields]
 if added:
  assert tuple(n.target.id for n in added)==fields
  expected=ast.parse("x: jax.Array | None = None").body[0]
  assert all(ast.dump(n.annotation)==ast.dump(expected.annotation)and ast.dump(n.value)==ast.dump(expected.value)for n in added)
  table.body=[n for n in table.body if n not in added]
  factory=next(n for n in tree.body if isinstance(n,ast.FunctionDef)and n.name=='from_metadata')
  arguments=factory.body[-1].value.args
  approved=ast.parse("x(jnp.asarray(len(vocab['types']),jnp.int32),jnp.asarray(len(vocab.get('items',[])),jnp.int32),jnp.asarray(next((i for i,name in enumerate(vocab.get('items',[])) if name=='heavydutyboots'),0),jnp.int32),flag({'shedskin'}))").body[0].value.args
  assert [ast.dump(n)for n in arguments[-4:]]==[ast.dump(n)for n in approved]
  del arguments[-4:]
 return dump_default_program(tree)


class OrdinaryIntimidateEntryTests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  initial_fixture.InitialIntimidateOwningTests.setUpClass();f=initial_fixture.InitialIntimidateOwningTests
  for name in ('f','metadata','catalog','table','producer','adapter','account','risk','kw'):setattr(cls,name,getattr(f,name))
  # One compiled full consumer for the module: every input is an argument, the tables are the module's.
  cls.consume=staticmethod(jax.jit(lambda ledger,frame,stream,public,active:ex.consume_frame_device(ledger,frame,stream,public,
   active=active,tables=cls.account.device,adapter_tables=cls.adapter.device,catalog=cls.catalog)))
 state=initial_fixture.InitialIntimidateOwningTests.state
 initial=initial_fixture.InitialIntimidateOwningTests.initial
 same=initial_fixture.InitialIntimidateOwningTests.same
 def initialized(self,b):
  s=self.state(b);species=j.full_like(s.species,2).at[:,:,3].set(1)
  ability=j.full_like(s.ability,2).at[:,:,3].set(1)
  return self.initial(s._replace(species=species,ability=ability,base_ability=ability))
 def before(self,b=2):
  frame=self.initialized(b);closed=[];observers=[]
  for owner in(0,1):
   stream=full.register(frame.cursor.stream_id,j.full(b,owner,j.int32),compiled=self.adapter)
   public=v4.initialize(self.catalog,stream_ids=frame.cursor.stream_id,owner_sides=j.full(b,owner,j.int32))
   ledger,result=self.consume(frame.callbacks.execution.ledger,frame,stream,public,j.ones(b,bool))
   self.assertEqual(result.projection.error.tolist(),[0]*b);closed.append(ledger);observers.append(result)
  ledger,good=ex.join_consumed_owners(*closed,tables=self.account.device);self.assertTrue(bool(good.all()))
  tape=life._tape(frame.cursor,self.producer,64)
  tape=ex.begin_on_tape(tape,ledger,self.account.device,active=j.ones(b,bool))
  carry=risks.begin_frame_device(frame.callbacks.execution.risks.carry,tape,self.risk.device,active=j.ones(b,bool))
  tape=tape._replace(execution=tape.execution._replace(risks=risks.Context(carry,self.risk.device)))
  return frame.state,tape,observers
 def before_tape(self,b):
  # The same pre-entry tape without the owner consumers: the real initialized state, cursor and risk
  # carry, with a fresh accounting ledger placed at the birth ledger's frame, so the entry opens frame 2
  # exactly as after the consumed birth and the risk carry opens with it. The entry guards then decide
  # each row on their own (a closed carry would refuse every row whatever the guards do).
  frame=self.initialized(b)
  tape=life._tape(frame.cursor,self.producer,64)
  ledger=ex.initialize(frame.cursor.stream_id,compiled=self.account)._replace(frame=frame.callbacks.execution.ledger.frame)
  tape=ex.begin_on_tape(tape,ledger,self.account.device,active=j.ones(b,bool))
  carry=risks.begin_frame_device(frame.callbacks.execution.risks.carry,tape,self.risk.device,active=j.ones(b,bool))
  self.assertEqual(carry.opened.tolist(),[True]*b);self.assertEqual(carry.risk.tolist(),[0]*b)
  self.assertEqual(tape.execution.ledger.frame.tolist(),[2]*b)
  tape=tape._replace(execution=tape.execution._replace(risks=risks.Context(carry,self.risk.device)))
  return frame.state,tape
 def install(self,state,tape,side,*,active=None):
  b=len(tape.count);mask=j.ones(b,bool)if active is None else active;rows=j.arange(b)
  state=entry.depart(state,side,self.table.entry,eligible=mask)
  outgoing=state.active[rows,side];incoming=j.full(b,3,j.int32)
  state=state._replace(active=state.active.at[rows,side].set(j.where(mask,incoming,outgoing)))
  tape=life.installed(tape,state,side,outgoing,incoming,eligible=mask,replacement=j.zeros(b,bool),baton=j.zeros(b,bool))
  return state,tape
 def test_actual_mirrored_entry_write_both_full_exact_words_and_numeric_identity(self):
  # Both source/target seats; nonzero incoming physical and public slot.
  state,tape,observers=self.before();side=j.array([0,1],j.int32)
  state,tape=self.install(state,tape,side)
  actual,ko,out=entry.enter(state,side,self.table.entry,eligible=j.ones(2,bool),hazards=False,_weather_trace=tape)
  plain,plain_ko=entry.enter(state,side,self.table.entry,eligible=j.ones(2,bool),hazards=False)
  self.same(actual,plain);self.same(ko,plain_ko)
  self.assertEqual(out.count.tolist(),[2,2]);self.assertEqual(out.execution.ledger.site[:,0].tolist(),[9,9])
  self.assertEqual(out.execution.ledger.stage[:,0].tolist(),[2,2]);self.assertEqual(out.refusal.tolist(),[1,1])
  # Actual source-witness raw/site routing with the SAME original static risk
  # tables. This is its pure mapping component, not full-frame geometry proof.
  source_tables=SimpleNamespace(risk=self.risk.device,secondary_weather=j.zeros(len(self.table.power),bool),
    direct_hit_binding=j.zeros(8,j.uint32),substitute_binding=j.zeros(8,j.uint32),toxic_binding=j.zeros(8,j.uint32))
  self.assertEqual(witness._raw_complete(out,source_tables).tolist(),[True,True])
  wrong=out._replace(execution=out.execution._replace(ledger=out.execution.ledger._replace(
    site=out.execution.ledger.site.at[:,0].set(int(ex.Site.INTIMIDATE_INITIAL)))))
  self.assertEqual(witness._raw_complete(wrong,source_tables).tolist(),[False,False])
  frame=life.LifecycleResult(actual,out.cursor,out,life.snapshot(tape.cursor),life.snapshot(out.cursor),j.zeros(2,bool),j.zeros(2,j.int32))
  # BEFORE registry must precede the actual installation.
  frame=frame._replace(before_registry=life.snapshot(observers[0].projection.state.causal.cursor))
  closed=[]
  for owner,prior in enumerate(observers):
   ledger,result=self.consume(out.execution.ledger,frame,prior.projection.state,prior.public,j.ones(2,bool))
   self.assertEqual(result.projection.error.tolist(),[0,0]);self.assertEqual(ledger.stage[:,0].tolist(),[3,3]);closed.append(ledger)
   for row,actor in enumerate((0,1)):
    lines=['|switch|p1a: Celebi|Celebi, L80, M|100/100','|switch|p2a: Celebi|Celebi, L80, M|100/100','|turn|1']
    wire,_=public_wire.project_lines(public_wire.WireState(),lines,**v4.wire_kwargs(self.catalog))
    _,packets=public_wire.project_lines(wire,[f'|switch|p{actor+1}a: Arbok|Arbok, L80, M|100/100',f'|-ability|p{actor+1}a: Arbok|Intimidate|boost',f'|-unboost|p{2-actor}a: Celebi|atk|1'],**v4.wire_kwargs(self.catalog))
    expected=np.array([event.words()for packet in packets for event in packet.events],np.int32)
    got=self.f.words(result.projection,row)
    np.testing.assert_array_equal(got,expected)
    self.assertEqual(int(result.public.mons.boosts[row,1-actor,0]),-1)
  _,good=ex.join_consumed_owners(*closed,tables=self.account.device);self.assertTrue(bool(good.all()))
 def test_b8_current_prefix_and_write_guards_keep_requested_unknowns(self):
  state,tape=self.before_tape(8);side=j.zeros(8,j.int32);state,tape=self.install(state,tape,side)
  # cap, immune, Substitute, absent foe, stale install stamp, foreign actor,
  # prior sticky refusal, inactive row. No empty-span exemption.
  state=state._replace(boosts=state.boosts.at[0,1,0,0].set(-6),ability=state.ability.at[1,1,0].set(3),
    substitute_hp=state.substitute_hp.at[2,1,0].set(10),hp=state.hp.at[3,1,0].set(0))
  tape=tape._replace(event_generation=tape.event_generation.at[4,0,0].add(1),
    words=tape.words.at[5,0,1].set(1),refusal=tape.refusal.at[6].set(257))
  mask=j.arange(8)<7
  plain,ko=entry.enter(state,side,self.table.entry,eligible=mask,hazards=False)
  actual,actual_ko,out=entry.enter(state,side,self.table.entry,eligible=mask,hazards=False,_weather_trace=tape)
  self.same(plain,actual);self.same(ko,actual_ko)
  self.assertEqual(out.execution.ledger.stage[:7,0].tolist(),[1]*7)
  self.assertTrue(bool((out.refusal[:7]&512).all()));self.assertEqual(out.count.tolist(),[1]*8)
  self.assertEqual(int(out.refusal[6])&257,257);self.assertEqual(int(out.execution.ledger.count[7]),0)
  self.same(tape.cursor.generation,out.cursor.generation)
  # Positive control on the same consumer-free tape: with no guard triggered every active row captures its
  # exact emission (stage 2) and the inactive row enters nothing, so each refusal above is its own guard's.
  clean_state,clean_tape=self.before_tape(8);clean_state,clean_tape=self.install(clean_state,clean_tape,side)
  _,_,clean=entry.enter(clean_state,side,self.table.entry,eligible=mask,hazards=False,_weather_trace=clean_tape)
  self.assertEqual(clean.execution.ledger.stage[:7,0].tolist(),[2]*7);self.assertEqual(int(clean.execution.ledger.count[7]),0)
  # ... and neither unknown bit the guard rows above require appears without a guard (bit 1, UNINSTRUMENTED, is the tape's baseline).
  self.assertFalse(bool((clean.refusal[:7]&512).any()));self.assertFalse(bool((clean.refusal[:7]&256).any()))
 def test_original_default_ast_constructor_api_and_source_callback(self):
  from gpu_engine_transition_certification import CURRENT_TRANSITION
  path=Path('gpu_engine/entry.py');old=subprocess.check_output(['git','show',CURRENT_TRANSITION+':'+str(path)],text=True)
  expected=default_entry_program(old,require_infatuation=True)
  self.assertEqual(expected,default_entry_program(path.read_text(),require_infatuation=True))
  for old_numeric,new_numeric in [('jnp.maximum(-6,old-1)','jnp.maximum(-5,old-1)'),
      ('jnp.maximum(-6,old-1)','jnp.maximum(-6,old-2)')]:
   self.assertIn(old_numeric,path.read_text())
   self.assertNotEqual(expected,
    default_entry_program(path.read_text().replace(old_numeric,new_numeric),require_infatuation=True))
  original=ast.parse(subprocess.check_output(['git','show','f3c9dbea:gpu_engine/engine_intimidate_callbacks.py'],text=True))
  current=ast.parse(Path('gpu_engine/engine_intimidate_callbacks.py').read_text())
  for name in('_constructor','record_device'):
   self.assertEqual(ast.dump(next(n for n in original.body if isinstance(n,ast.FunctionDef)and n.name==name)),ast.dump(next(n for n in current.body if isinstance(n,ast.FunctionDef)and n.name==name)))
  initial_fixture.InitialIntimidateOwningTests.test_default_entry_ast_unchanged_and_original_gen3_callback_pair(self)
 def test_infatuation_departure_normalization_rejects_missing_changed_and_source_cleanup(self):
  source=Path('gpu_engine/entry.py').read_text()
  block=("    if hasattr(state,'attract_source'):\n"
   "        state=state._replace(attract_source=state.attract_source.at[rows,side,active].set(\n"
   "            jnp.where(eligible,-1,state.attract_source[rows,side,active])))\n")
  self.assertEqual(source.count(block),1)
  self.assertNotIn('source_departed',source)
  default_entry_program(source,require_infatuation=True)
  restored=source.replace(block,block+"    from . import infatuation\n    state=infatuation.source_departed(state,1-side,eligible=eligible)\n")
  mutants=[source.replace(block,''),source.replace(block,block+block),
   source.replace(block,block.replace('jnp.where(eligible,-1','jnp.where(~eligible,-1')),
   source.replace(block,block.replace('jnp.where(eligible,-1','jnp.where(eligible,0')),
   source.replace(block,block.replace('at[rows,side,active].set','at[rows,1-side,active].set')),
   restored,
   source.replace(block,'').replace('    for name in ("boosts",',block+'    for name in ("boosts",',1)]
  for index,changed in enumerate(mutants):
   with self.subTest(mutation=index):
    self.assertNotEqual(changed,source)
    with self.assertRaises(AssertionError):default_entry_program(changed,require_infatuation=True)
 def test_all_four_global_namespaces_require_exact_uint32_eight_before_context(self):
  names=('engine_binding','source_binding','move_binding','producer_binding')
  fields={name:j.arange(8,dtype=j.uint32)for name in names}
  fields['count']=j.zeros(8,j.int32)
  tape=SimpleNamespace(**fields);vector=j.zeros(8,j.int32)
  write=intimidate.Write(*(vector for _ in range(6)))
  def emit(value):
   return intimidate.record_ordinary_device(value,None,vector,vector,vector,write,
    self.table.entry,requested=j.ones(8,bool))
  self.assertIs(emit(tape),tape) # No original context: no receipt/admission.
  for name in names:
   for malformed in (j.zeros((1,8),j.uint32),j.zeros((8,8),j.uint32),
       j.zeros((0,),j.uint32),j.zeros((8,),j.int32),j.zeros((8,),j.float32)):
    with self.subTest(name=name,shape=malformed.shape,dtype=malformed.dtype):
     with self.assertRaises(ValueError):emit(SimpleNamespace(**dict(fields,**{name:malformed})))


if __name__=='__main__':unittest.main()
