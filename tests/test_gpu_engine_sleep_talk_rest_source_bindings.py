"""Pure source/pin and default numerical mutation controls."""
import ast,hashlib,subprocess,unittest
from pathlib import Path
from gpu_engine_default_observer_ast import dump_default_program,assert_hp_rng_mutations_detected
ROOT=Path('gpu_engine')
def val(path,name):
 tree=ast.parse((ROOT/path).read_text());node=next(n for n in tree.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id==name for t in n.targets));return ast.literal_eval(node.value)
class SleepTalkRestSourceTests(unittest.TestCase):
 def test_all_actual_pins_and_domains(self):
  for file,key in [('engine_source_frame_witness.py','SOURCE_PINS'),('chance_consumers_pins.py','SOURCE_PINS'),('ordinary_law.py','MAPPING_PINS'),('conditional_law.py','MAPPING_PINS')]:
   for name,digest in val(file,key).items():self.assertEqual(hashlib.sha256((ROOT/name).read_bytes()).hexdigest(),digest,(file,name))
  # The module list is read from its one production definition (chance_consumers.DOMAIN_MODULES), not restated here: a
  # restated copy missed every enrolment after request_law. It must equal each table's own list, the reviewed literal
  # (test_gpu_engine_transition_observer_wiring.REVIEWED_DOMAIN_MODULES) and the reviewed count (tests/_source_pins.py).
  from tests._source_pins import DOMAIN_TABLES,PIN_COUNTS,modules as module_list
  from test_gpu_engine_transition_observer_wiring import REVIEWED_DOMAIN_MODULES
  modules=tuple(module_list('chance_consumers.py','DOMAIN_MODULES'))
  self.assertEqual(modules,REVIEWED_DOMAIN_MODULES)
  for file,key in [('conditional_law.py','KERNEL_PINS'),('chance_consumers_pins.py','DOMAIN_PINS'),('ordinary_law.py','DOMAIN_PINS')]:
   self.assertEqual(tuple(module_list(*DOMAIN_TABLES[(file,key)])),modules,(file,key))
   self.assertEqual(len(modules),PIN_COUNTS[(file,key)],(file,key))
  # the per-module domain pins (they replaced one KERNEL_SHA256 / DOMAIN_SHA256 over these modules): every module, in order, at its bytes
  current=[(n+'.py',hashlib.sha256((ROOT/(n+'.py')).read_bytes()).hexdigest())for n in modules]
  for file,key in [('conditional_law.py','KERNEL_PINS'),('chance_consumers_pins.py','DOMAIN_PINS'),('ordinary_law.py','DOMAIN_PINS')]:self.assertEqual(list(val(file,key).items()),current,(file,key))
 def test_default_numerics_and_detect_real_mutations(self):
  old=subprocess.check_output(['git','show','3a1655ad73da6f61fa5cbe5961c40600587162dc:gpu_engine/transition.py'],text=True)
  historical=ast.parse(subprocess.check_output(['git','show','76ef9e6b:gpu_engine/transition.py'],text=True))
  baseline=dump_default_program(ast.parse(old));self.assertEqual(dump_default_program(historical),baseline);assert_hp_rng_mutations_detected(self,historical,baseline)
  # transition.py is certified against CURRENT_TRANSITION (full AST plus mutations) by terminal_closeout and seismic_toss_components; mechanics, sleep_talk, state, sustain and effects: byte-exact against reviewed SOURCE_PINS in transition_observer_wiring's source-binding subtests.
  for name in ('mechanics','sleep_talk','state','sustain','effects'):
   historical=subprocess.check_output(['git','show','76ef9e6b:gpu_engine/'+name+'.py'])
   self.assertEqual(historical,subprocess.check_output(['git','show','3a1655ad73da6f61fa5cbe5961c40600587162dc:gpu_engine/'+name+'.py']))
if __name__=='__main__':unittest.main()
