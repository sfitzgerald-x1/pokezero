"""The December observation parity shared reader faults (gpu_engine/a2_faults.py, test-only).

Each fault runs in its own child process (tests/a2_faults_child.py), because install() patches module attributes for the
whole process. Under a fault, the three readers must AGREE with one another and DIFFER from the clean tree, so that only
independent expectations can catch it.
"""
import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
CHILD = ROOT / 'tests' / 'a2_faults_child.py'


def child(name):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / 'src'), str(ROOT / 'tests')]),
               JAX_PLATFORMS='cpu')
    p = subprocess.run([sys.executable, '-B', str(CHILD), name], capture_output=True, text=True, env=env, timeout=1200)
    if p.returncode:raise AssertionError(f'child {name} failed:\n{p.stderr[-4000:]}')
    return json.loads(p.stdout.strip().splitlines()[-1])


class StaticTests(unittest.TestCase):
    def test_no_production_module_imports_the_faults(self):
        for top in ('gpu_engine', 'src', 'scripts'):
            for path in (ROOT / top).rglob('*.py'):
                if path.name == 'a2_faults.py':continue
                tree = ast.parse(path.read_text(), str(path))
                for node in ast.walk(tree):
                    names = [a.name for a in node.names] if isinstance(node, (ast.Import, ast.ImportFrom)) else []
                    module = node.module or '' if isinstance(node, ast.ImportFrom) else ''
                    self.assertFalse(any('a2_faults' in n for n in names + [module]), str(path))

    def test_declared_faults_and_targets(self):
        from gpu_engine import a2_faults as f
        self.assertEqual(f.FAULTS, ('pp_shared', 'item_shared', 'sleep_shared'))
        self.assertEqual(set(f.TARGETS), set(f.FAULTS))
        for name in f.FAULTS:self.assertEqual(set(f.TARGETS[name]), {'D', 'W', 'P'}, name)


@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires isolated JAX')
class InstallTests(unittest.TestCase):
    def run_py(self, code):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / 'src')]), JAX_PLATFORMS='cpu')
        p = subprocess.run([sys.executable, '-B', '-c', code], capture_output=True, text=True, env=env, timeout=600)
        return p.returncode, p.stdout, p.stderr

    def test_install_is_idempotent_patches_only_its_targets_and_refuses_a_second_fault(self):
        rc, out, err = self.run_py('''
import json, importlib
from gpu_engine import a2_faults as f
mods = ['gpu_engine.engine_device_public_hooks', 'gpu_engine.public_moves', 'pokezero.belief']
before = {m: dict(vars(importlib.import_module(m))) for m in mods}
cls_before = dict(vars(importlib.import_module('pokezero.belief').PublicBattleBeliefEngine))
a = f.install('pp_shared'); b = f.install('pp_shared')
changed = sorted(m + '.' + k for m in mods for k, v in vars(importlib.import_module(m)).items() if before[m].get(k, None) is not v)
cls = importlib.import_module('pokezero.belief').PublicBattleBeliefEngine
changed += sorted('pokezero.belief.PublicBattleBeliefEngine.' + k for k, v in vars(cls).items() if cls_before.get(k) is not v)
try:
    f.install('sleep_shared'); second = 'installed'
except f.FaultRefused as e:
    second = str(e)
try:
    f.install('nope'); unknown = 'installed'
except f.FaultRefused as e:
    unknown = str(e)
print(json.dumps(dict(a=a, b=b, changed=changed, second=second, unknown=unknown, installed=f.installed())))
''')
        self.assertEqual(rc, 0, err)
        r = json.loads(out.strip().splitlines()[-1])
        self.assertEqual(r['a'], r['b']);self.assertEqual(r['installed'], r['a'])
        self.assertEqual(r['a']['patched'], sorted(['gpu_engine.engine_device_public_hooks.move', 'gpu_engine.public_moves.record_move',
                                                     'pokezero.belief.PublicBattleBeliefEngine._charge_called_pressure_pp']))
        self.assertEqual(r['changed'], r['a']['patched'])
        self.assertIn('already installed', r['second']);self.assertIn('unknown fault', r['unknown'])
        self.assertRegex(r['a']['sha256'], '^[0-9a-f]{64}$')

    def test_faults_without_their_fixed_code_refuse_by_target(self):
        for name in ('item_shared', 'sleep_shared'):
            with self.subTest(name=name):
                rc, out, err = self.run_py(f'''
from gpu_engine import a2_faults as f
try:
    f.install({name!r}); print('installed')
except f.FaultRefused as e:
    print('REFUSED', e)
''')
                self.assertEqual(rc, 0, err)
                # Until the fixed reader code exists in this tree, install refuses, naming it.
                self.assertTrue(out.startswith('REFUSED'), out)


@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires isolated JAX')
class PressureSharedTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clean, cls.fault = child('none'), child('pp_shared')

    def test_clean_tree_charges_the_caller_in_all_three_readers(self):
        wd = self.clean['wire_device']
        # slot 0 = Sleep Talk, slot 1 = the called move. Lane 0: Pressure + foe-targeted; 1: no Pressure; 2: self-target.
        self.assertEqual(wd['D'], [[2, 0], [1, 0], [1, 0]]);self.assertEqual(wd['W'], wd['D'])
        self.assertEqual(self.clean['python'].get('sleeptalk'), 2)

    def test_fault_removes_the_caller_charge_identically_in_all_three_readers(self):
        self.assertEqual(self.fault['record']['fault'], 'pp_shared')
        wd = self.fault['wire_device']
        self.assertEqual(wd['D'], [[1, 0], [1, 0], [1, 0]]);self.assertEqual(wd['W'], wd['D'])   # D and W agree
        self.assertEqual(wd['W_charge'], [0, 0, 0]);self.assertEqual(wd['W_doubled'], [False, False, False])
        self.assertEqual(self.fault['python'].get('sleeptalk'), 1)                                 # P agrees
        # Everything else is unchanged.
        clean_p = dict(self.clean['python']);fault_p = dict(self.fault['python'])
        clean_p.pop('sleeptalk');fault_p.pop('sleeptalk');self.assertEqual(fault_p, clean_p)
        self.assertEqual(self.clean['python'].get('icebeam'), 4)


if __name__ == '__main__':
    unittest.main()
