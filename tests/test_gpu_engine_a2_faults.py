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
        self.assertEqual(f.FAULTS, ('pp_shared', 'item_shared', 'sleep_shared', 'prior_shared', 'pin_disjoint'))
        self.assertEqual(set(f.TARGETS), set(f.FAULTS))
        for name in f.FAULTS[:3]:self.assertEqual(set(f.TARGETS[name]), {'D', 'W', 'P'}, name)
        self.assertEqual(set(f.TARGETS['prior_shared']), {'law_source_tables', 'law_tables'})
        self.assertEqual(set(f.TARGETS['pin_disjoint']), {'narrow_pin'})

    def test_literal_prior_corruption_keeps_support_and_moves_weights(self):
        from fractions import Fraction as F
        from gpu_engine import a2_faults as f
        prior = {'a': (F(1, 3), F(1, 3), F(1, 3)), 'b': (F(1),), 'c': (F(1, 2), F(0), F(1, 2))}
        bad = f.corrupt_literal_prior(prior)
        self.assertEqual(bad['a'], (F(4, 7), F(2, 7), F(1, 7)));self.assertEqual(bad['b'], (F(1),))
        self.assertEqual(bad['c'], (F(4, 5), F(0), F(1, 5)))
        for k in prior:
            self.assertEqual(sum(bad[k]), 1);self.assertEqual([w > 0 for w in bad[k]], [w > 0 for w in prior[k]])


@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires isolated JAX')
class InstallTests(unittest.TestCase):
    def run_py(self, code, **extra):
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / 'src')]), JAX_PLATFORMS='cpu', **extra)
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

    def test_prior_fault_corrupts_literal_priors_only(self):
        rc, out, err = self.run_py('''
import json
from fractions import Fraction as F
from gpu_engine import a2_faults as f, engine_device_belief as b, v5_observation as o
seen = []
class S: source_hash = 'h'
show = lambda prior: None if prior is None else {k: [str(w) for w in v] for k, v in prior.items()}
def spy_s(source_tables, *, source=None, prior=None):seen.append(['s', show(prior)])
def spy_l(source_tables, source=None, prior=None):seen.append(['l', show(prior)])
b.law_source_tables, o.law_tables = spy_s, spy_l
rec = f.install('prior_shared')
lit = {'a': (F(1, 2), F(1, 2))}
b.law_source_tables(S(), prior=lit); o.law_tables(S(), prior=lit); b.law_source_tables(S()); o.law_tables(S())
b.register_law_prior('h', lit); b.law_source_tables(S())
print(json.dumps(dict(rec=rec, seen=seen)))
''')
        self.assertEqual(rc, 0, err)
        r = json.loads(out.strip().splitlines()[-1])
        corrupted = {'a': ['4/5', '1/5']}
        self.assertEqual(r['seen'], [['s', corrupted], ['l', corrupted], ['s', None], ['l', None], ['s', corrupted]])
        self.assertEqual(r['rec']['patched'], ['gpu_engine.engine_device_belief.law_source_tables',
                                               'gpu_engine.v5_observation.law_tables'])

    def test_prior_fault_refuses_a_warm_logp_cache(self):
        rc, out, err = self.run_py('''
from gpu_engine import a2_faults as f, set_posterior_features as sp
sp._LAW_LOGP[('h', 1)] = 'warm'
try:
    f.install('prior_shared'); print('installed')
except f.FaultRefused as e:
    print('REFUSED', e)
''')
        self.assertEqual(rc, 0, err);self.assertTrue(out.startswith('REFUSED'), out);self.assertIn('_LAW_LOGP', out)

    AT = json.dumps({'case': 'a2_witnesses/a2_belief_strike/base', 'step': 2, 'side': 1, 'physical': 0})

    def test_pin_disjoint_needs_its_named_boundary(self):
        rc, out, err = self.run_py('''
from gpu_engine import a2_faults as f
try:
    f.install('pin_disjoint'); print('installed')
except f.FaultRefused as e:
    print('REFUSED', e)
''')
        self.assertEqual(rc, 0, err);self.assertIn('A2_PIN_DISJOINT_AT', out)

    def test_pre_tick_injects_only_at_the_named_boundary(self):
        rc, out, err = self.run_py('''
import json
import jax.numpy as jnp
from gpu_engine import a2_faults as f
class St:
    def __init__(s, **k):s.__dict__.update(k)
    def _replace(s, **k):return St(**{**s.__dict__, **k})
carry = {'b': St(pin=jnp.array([[1, 0]], jnp.uint32), pin_active=jnp.array([True]), conflicts=jnp.array([0], jnp.int32))}
calls = []
def get(value, role, side, physical):calls.append([role, side, physical]);return value['b'], jnp.array([[3, 0]], jnp.uint32)
def put(value, role, side, physical, state):return {**value, 'b': state}
assert f.pre_tick('D', 'a2_witnesses/a2_belief_strike/base', 2, carry, get_belief=get, put_belief=put) is None
rec = f.install('pin_disjoint')
miss = f.pre_tick('D', 'a2_witnesses/a2_belief_strike/base', 1, carry, get_belief=get, put_belief=put)
hit = f.pre_tick('W1', 'a2_witnesses/a2_belief_strike/base', 2, carry, get_belief=get, put_belief=put)
print(json.dumps(dict(at=rec['at'], miss=miss, calls=calls, pin=hit['b'].pin.tolist(), conflicts=hit['b'].conflicts.tolist(),
                      untouched=carry['b'].conflicts.tolist())))
''', A2_PIN_DISJOINT_AT=self.AT)
        self.assertEqual(rc, 0, err)
        r = json.loads(out.strip().splitlines()[-1])
        self.assertEqual(r['at'], json.loads(self.AT));self.assertIsNone(r['miss'])
        self.assertEqual(r['calls'], [['W1', 1, 0]]);self.assertEqual(r['pin'], [[1, 0]])
        self.assertEqual(r['conflicts'], [1]);self.assertEqual(r['untouched'], [0])

    def test_disjoint_pin_injection_preserves_the_pin_and_counts_one_conflict(self):
        rc, out, err = self.run_py('''
import json
import jax.numpy as jnp
from gpu_engine import a2_faults as f, public_belief as b
class St:
    def __init__(s, **k):s.__dict__.update(k)
    def _replace(s, **k):return St(**{**s.__dict__, **k})
pin = jnp.array([[0b0011, 0]], jnp.uint32);pool = jnp.array([[0b1111, 0]], jnp.uint32)
state = St(pin=pin, pin_active=jnp.array([True]), conflicts=jnp.array([0], jnp.int32))
try:
    f.inject_disjoint_pin(state, pool);armed = 'no refusal'
except f.FaultRefused as e:
    armed = 'refused'
rec = f.install('pin_disjoint')
after = f.inject_disjoint_pin(state, pool)
inactive = state._replace(pin_active=jnp.array([False]))
try:
    f.inject_disjoint_pin(inactive, pool);bad = 'no refusal'
except f.FaultRefused:
    bad = 'refused'
print(json.dumps(dict(armed=armed, rec=rec, pin=after.pin.tolist(), active=after.pin_active.tolist(),
                      conflicts=after.conflicts.tolist(), incoming=f.disjoint_incoming(pin, pool).tolist(), bad=bad)))
''', A2_PIN_DISJOINT_AT=self.AT)
        self.assertEqual(rc, 0, err)
        r = json.loads(out.strip().splitlines()[-1])
        self.assertEqual(r['armed'], 'refused');self.assertEqual(r['rec']['patched'], [])
        self.assertEqual(r['incoming'], [[0b1100, 0]]);self.assertEqual(r['pin'], [[0b0011, 0]])
        self.assertEqual(r['active'], [True]);self.assertEqual(r['conflicts'], [1]);self.assertEqual(r['bad'], 'refused')

    def test_python_disjoint_candidates_keep_the_pin_and_count_one_conflict(self):
        rc, out, err = self.run_py('''
import json
from gpu_engine import a2_faults as f
from pokezero.belief import PublicBattleBeliefEngine, variant_identity
variants = [dict(moves=('a', 'b'), ability='x', item='i', level=80), dict(moves=('c', 'd'), ability='x', item='i', level=80),
            dict(moves=('e', 'f'), ability='y', item='j', level=80)]
engine = PublicBattleBeliefEngine()
engine.narrow_candidate_variants('k', variants[:1])
before = dict(engine._variant_pins)
try:
    f.inject_disjoint_candidates(engine, 'k', variants);armed = 'no refusal'
except f.FaultRefused:
    armed = 'refused'
f.install('pin_disjoint')
changed = f.inject_disjoint_candidates(engine, 'k', variants)
try:
    f.inject_disjoint_candidates(engine, 'other', variants);nopin = 'no refusal'
except f.FaultRefused:
    nopin = 'refused'
print(json.dumps(dict(armed=armed, changed=changed, same=engine._variant_pins == before,
                      conflicts=dict(engine.variant_pin_conflicts), nopin=nopin)))
''', A2_PIN_DISJOINT_AT=self.AT)
        self.assertEqual(rc, 0, err)
        r = json.loads(out.strip().splitlines()[-1])
        self.assertEqual(r, dict(armed='refused', changed=False, same=True, conflicts={'k': 1}, nopin='refused'))

    def test_faults_without_their_fixed_code_refuse_by_target(self):
        for name, fixed in (('item_shared', _has_item_fix), ('sleep_shared', _has_sleep_fix)):
            with self.subTest(name=name):
                if fixed():continue   # the fixed code is in this tree: the agreement tests below cover the fault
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


def _has_item_fix():
    try:
        from gpu_engine import public_items
    except Exception:
        return False
    return hasattr(public_items, 'knocked_item_lost_on_switch_in')


@unittest.skipUnless(importlib.util.find_spec('jax') and _has_item_fix(), 'requires JAX and the knocked-off strip fix')
class ItemSharedTests(unittest.TestCase):
    """Under item_shared all three readers keep the received item at re-entry (April); clean, all three strip it."""
    @classmethod
    def setUpClass(cls):
        run = lambda name: subprocess.run([sys.executable, '-B', str(ROOT / 'tests' / 'a2_faults_item_child.py'), name],
            capture_output=True, text=True, timeout=1500, env=dict(os.environ, JAX_PLATFORMS='cpu',
            PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / 'src'), str(ROOT / 'tests')])))
        cls.out = {}
        for name in ('none', 'item_shared'):
            p = run(name)
            if p.returncode:raise AssertionError(f'{name}: {p.stderr[-3000:]}')
            cls.out[name] = json.loads(p.stdout.strip().splitlines()[-1])

    def test_clean_readers_strip_at_re_entry(self):
        r = self.out['none']
        for back in ('switch', 'drag'):
            with self.subTest(back=back):
                self.assertEqual(r['W'][back], [True, '', 'choiceband'])
                self.assertEqual(r['P'][back], [True, '', 'choiceband'])
                self.assertIs(r['D'][back], True)
                self.assertEqual(r['W']['bench'], [False, 'choiceband', 'choiceband'])

    def test_fault_keeps_the_item_identically_in_all_three_readers(self):
        r = self.out['item_shared']
        for back in ('switch', 'drag'):
            with self.subTest(back=back):
                self.assertEqual(r['W'][back], [False, 'choiceband', 'choiceband'])
                self.assertEqual(r['P'][back], [False, 'choiceband', 'choiceband'])
                self.assertIs(r['D'][back], False)


def _has_sleep_fix():
    try:
        from gpu_engine import public_sleep
    except Exception:
        return False
    return hasattr(public_sleep, 'refund_at_departure')


@unittest.skipUnless(importlib.util.find_spec('jax') and _has_sleep_fix(), 'requires JAX and the departure refund fix')
class SleepSharedTests(unittest.TestCase):
    """Under sleep_shared all three readers show the April form on the departure-refund witness; clean, the December."""
    @classmethod
    def setUpClass(cls):
        run = lambda name: subprocess.run([sys.executable, '-B', str(ROOT / 'tests' / 'a2_faults_sleep_child.py'), name],
            capture_output=True, text=True, timeout=1200, env=dict(os.environ, JAX_PLATFORMS='cpu',
            PYTHONPATH=os.pathsep.join([str(ROOT), str(ROOT / 'src'), str(ROOT / 'tests')])))
        cls.out = {}
        for name in ('none', 'sleep_shared'):
            p = run(name)
            if p.returncode:raise AssertionError(f'{name}: {p.stderr[-3000:]}')
            cls.out[name] = json.loads(p.stdout.strip().splitlines()[-1])

    def test_clean_readers_refund_at_departure(self):
        r = self.out['none']
        self.assertEqual(r['D'], r['december']);self.assertEqual(r['W'], r['december']);self.assertEqual(r['P'], r['december'])

    def test_fault_gives_the_april_form_identically_in_all_three_readers(self):
        r = self.out['sleep_shared']
        self.assertEqual(r['D'], r['april']);self.assertEqual(r['W'], r['april']);self.assertEqual(r['P'], r['april'])
        self.assertNotEqual(r['april'], r['december'])


if __name__ == '__main__':
    unittest.main()
