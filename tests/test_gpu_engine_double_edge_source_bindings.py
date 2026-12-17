"""Pure source maintenance checks; no runtime, device or gameplay imports."""
import ast,hashlib,json,subprocess,unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
BASE='4557de220d2fe51d0b5408577ac350a5bfd89fa9'
REPAIR='77288c9d88030754cdc1164a4f29ffeb69473d3d'
def constant(file,key):
 tree=ast.parse((ROOT/'gpu_engine'/file).read_text())
 return ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign)and any(isinstance(t,ast.Name)and t.id==key for t in n.targets)))
class DoubleEdgeSourceBindingTests(unittest.TestCase):
 def test_device_port_recertification_keeps_guards_and_inventory(self):
  # Re-certify the already integrated device/driver source, without changing
  # the consumer inventory, partition math, mapper or source-drift rejection.
  # Baseline: the integration commit main (#1819) merged into. Main certified b8092a85; after it, the
  # reviewed Fidelity R and B batches changed the chance_consumers.py and phase_d_chance.py bodies.
  # The other three files have the same body and mappings at both commits.
  baseline='0a3711dc9a833790a7b54547dda61cb4547cc88b'
  # Fidelity M2 (#1930, covered by its Opus review) re-certifies three bodies at its own reviewed commits; their
  # mappings are unchanged. 7cc1d9f6 changed chance_consumers.py's and phase_d_chance.py's CONSUMERS rows (Wrap's
  # duration on draws.{s}.7, Yawn's sleep on effect column 2, the Wrap and Perish pair ties on effect column 3) and
  # plan_for_state's draws[s][7] for a selected Wrap. 7476bce7 changed engine_source_frame_witness.py's Encore cutpoint
  # geometry (12 to 16, one per residual event). No later commit (M2's R1 included) changes these bodies.
  # §6 (the effect-coordinate chance proof) re-certifies four bodies and the pinned-file inventories at its own commits:
  # 72670171 and 3b0cc40e (plan_for_state's effect axes and SUSPENDED_ROOT_SAVED_BLOCKS, conditional_law's saved
  # effect block, residual_order.py in SOURCE_PINS and the domain lists) and 53dc3add (ordinary_law's effect bank).
  # Certify the integrated gate bodies and pin inventories at the merge commit.
  # The pin move's part 2 changes chance_consumers.py's and phase_d_chance.py's entry-tie declarations
  # (entry_ties.0 active on a non-resuming double voluntary switch; the drag and draws.1.10 reasons, their inactive
  # reasons worded neutrally) at b43ece52.
  # Its request law then joins the domain (DOMAIN_MODULES and every pinned-file inventory gain request_law.py) and the
  # host oracles' requested seats read it, changing chance_consumers.py's, phase_d_chance.py's and conditional_law.py's
  # bodies; all six files are certified at that commit, eae8a9b0.
  # Python-version-independent content sha256 pins of (body UTF-8 source text excluding constant assigns,
  # mapping-keys JSON) for each certified file vs working tree.
  certified_pins={
             'chance_consumers.py':('15021fb148d2a52a77ed4f4d98f12f1e4ea2926841c2d045ed0e203a96a817dc','44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a'),
             'chance_consumers_pins.py':('73a50c7e1460c113d8e301fc9eb37c303b13aace52ec5d170907385cadccba69','599a80f2ad9b394df38aad2121d6ee48f761412119e0523777a835949a1be7b9'),
             'phase_d_chance.py':('c7e35b5286d7caba2aae21fdab95ce4dd02e0a2dfb08d35f32515dadbe24f00d','599a80f2ad9b394df38aad2121d6ee48f761412119e0523777a835949a1be7b9'),
             'conditional_law.py':('2058172422a814d27726d356cbdf481f033c09f0da865886cf7453ee78ab4b76','9991db50f025f662b47e60baf128794e8b02e1c9ef22d3915dc6d0b3181dd561'),
             'engine_source_frame_witness.py':('70c3126ea94b45ba5b6d21f94fc8856e4455011333d78c10e0ecfd1c818a9be1','903730bb83aba800020917a624d34f6ebcf62405d9040f6747b16fe333230c53'),
             'ordinary_law.py':('a6e9ed31d7b96d7b608c7bcabd5e7897a99176f9af9b862e9a7cb92ad1442a71','91f9b82c08e15a2cdc7c08d46d9dbee5280cd118e67b0da83f0e3293f5f373cf'),
  }
  constants={'SOURCE_PINS','MAPPING_PINS','DOMAIN_PINS','KERNEL_PINS','DOMAIN_SHA256','KERNEL_SHA256'}
  for file in ('chance_consumers.py','chance_consumers_pins.py','ordinary_law.py','conditional_law.py',
               'engine_source_frame_witness.py','phase_d_chance.py'):
   path=ROOT/'gpu_engine'/file
   if not path.is_file():
    self.fail(f'missing certified source file: {path}')
   text=path.read_text()
   lines=text.splitlines(keepends=True)
   current=ast.parse(text)
   skip=set()
   mappings={}
   for node in current.body:
    if isinstance(node,ast.Assign):
     for target in node.targets:
      if isinstance(target,ast.Name):
       if target.id in constants:
        skip.update(range(node.lineno,node.end_lineno+1))
       if target.id in ('SOURCE_PINS','MAPPING_PINS','DOMAIN_PINS','KERNEL_PINS'):
        mappings[target.id]=list(ast.literal_eval(node.value))
   body_text=''.join(line for idx,line in enumerate(lines,1) if idx not in skip)
   want_body,want_mappings=certified_pins[file]
   self.assertEqual(hashlib.sha256(body_text.encode()).hexdigest(),want_body,file)
   self.assertEqual(hashlib.sha256(json.dumps(mappings,sort_keys=True,separators=(',',':')).encode()).hexdigest(),want_mappings,file)
 def test_all_three_domain_guards_and_every_owned_mapping_pin(self):
  # Gen 3 enrolments, each in its sorted position: formula_moves (W03), ohko (OHKO enrolment), side_conditions (W04),
  # random_power (W03b).
  modules='absorption action_history baton combat critical damage_moves effects encore entry focus_punch forecast formula_moves infatuation items linked_traps mechanics ohko phazing pressure pursuit random_power request_law residual_order secondary self_destruct side_conditions sleep_talk solar_beam state sustain transform transition variable_moves weather'.split()
  self.assertEqual(modules,sorted(modules))
  self.assertEqual(len(modules),len(set(modules)))
  # the per-module domain pins (they replaced one KERNEL_SHA256 / DOMAIN_SHA256 over these modules): every module, in order
  domain=[(n+'.py',hashlib.sha256((ROOT/'gpu_engine'/(n+'.py')).read_bytes()).hexdigest())for n in modules]
  for file,key in [('conditional_law.py','KERNEL_PINS'),('chance_consumers_pins.py','DOMAIN_PINS'),('ordinary_law.py','DOMAIN_PINS'),('phase_d_chance.py','DOMAIN_PINS')]:self.assertEqual(list(constant(file,key).items()),domain,(file,key))
  for file,key in [('engine_source_frame_witness.py','SOURCE_PINS'),('chance_consumers_pins.py','SOURCE_PINS'),('conditional_law.py','MAPPING_PINS'),('ordinary_law.py','MAPPING_PINS')]:
   for name,want in constant(file,key).items():self.assertEqual(hashlib.sha256((ROOT/'gpu_engine'/name).read_bytes()).hexdigest(),want,(file,name))
 def test_literal_only_repair_leaves_all_guard_and_helper_bodies_exact(self):
  # This regression binds the historical repair, not later reviewed source batches.
  # Current source pins/domains are independently checked above.
  for file in ('chance_consumers.py','ordinary_law.py'):
   old=ast.parse(subprocess.check_output(['git','show',BASE+':gpu_engine/'+file],cwd=ROOT,text=True));new=ast.parse(subprocess.check_output(['git','show',REPAIR+':gpu_engine/'+file],cwd=ROOT,text=True))
   def body(t):return [ast.dump(n)for n in t.body if not(isinstance(n,ast.Assign)and any(isinstance(x,ast.Name)and x.id in ('DOMAIN_SHA256','MAPPING_PINS')for x in n.targets))]
   self.assertEqual(body(old),body(new),file)
  for file in ('engine_no_damage_callbacks.py','engine_recoil_callbacks.py','engine_kernel_frame_risk.py','engine_source_frame_witness.py','transition.py','conditional_law.py','engine_full_v4_event_device.py','engine_lifecycle_event_device.py','engine_execution_completeness.py','engine_retained_encoder_driver.py','state.py'):
   self.assertEqual(subprocess.check_output(['git','show',REPAIR+':gpu_engine/'+file],cwd=ROOT),subprocess.check_output(['git','show',BASE+':gpu_engine/'+file],cwd=ROOT),file)
if __name__=='__main__':unittest.main()
