"""The reviewed delta of transition.py and state.py from their previous certification (12d20550) to the request law.

The step and both request masks read gpu_engine.request_law instead of their own copies. This test declares that
change exactly: undoing the declared edits on the current sources must give the previously certified programs, AST
for AST. Any other edit to either file, or any edit inside the declared statements, fails here. Mutants of the declared
statements (each a plausible wrong migration) are shown to be caught, both by this declaration and by the step's
behaviour on a suspended boundary.
"""
from __future__ import annotations

import ast
import hashlib
from pathlib import Path
import subprocess
import unittest

from tests.test_gpu_engine_runswitch_speed_transition_delta import undo as undo_stored_speeds

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS = '12d20550c3bc0996a6ccbccf273afcdb67561c58'     # the certification before the request law
PREVIOUS_STATE_SHA256 = 'f99b8b335b604aaeeb63936b05061cf8f26abe5ff5f9478b810bb0a491d606ec'

# (current text, previous text): every edit the request law made, in file order.
TRANSITION_DELTA = (
    ("from . import forecast as forecasting\nfrom . import request_law\n", "from . import forecast as forecasting\n"),
    ("""    # gpu_engine.request_law: a boundary whose only forced seats are suspended requests nothing and is refused.
    _requests = request_law.seat_requests(state, hp=active_hp)
    has_queued_sw, forced, replacement, requested = (_requests.suspended, _requests.forced,
        _requests.replacement, _requests.requested)
    valid = jnp.take_along_axis(action_mask(state,table), jnp.clip(actions, 0, 8)[..., None], axis=2)[..., 0]
    invalid = ~state.done & (jnp.any(requested & (~valid | (actions < 0) | (actions > 8)), axis=1) | _requests.refused)
""", """    has_queued_sw = state.queued_switch_target >= 0
    forced = (state.forced_switch | (active_hp <= 0)) & ~has_queued_sw
    replacement = jnp.any(forced, axis=1)
    requested = ~replacement[:, None] | forced
    valid = jnp.take_along_axis(action_mask(state,table), jnp.clip(actions, 0, 8)[..., None], axis=2)[..., 0]
    invalid = ~state.done & jnp.any(requested & (~valid | (actions < 0) | (actions > 8)), axis=1)
"""),
)
STATE_DELTA = (
    ("import jax\nimport jax.numpy as jnp\n\nfrom . import request_law\n", "import jax\nimport jax.numpy as jnp\n"),
    ('''    """[B,2] seats currently requested for a forced switch (gpu_engine.request_law: suspended seats excluded)."""
    active_hp = jnp.take_along_axis(state.hp, state.active[..., None], axis=2)[..., 0]
    return request_law.seat_requests(state, hp=active_hp).forced
''', '''    """[B,2] seats currently requested for a forced switch (excludes suspended queued instaswitches)."""
    active_hp = jnp.take_along_axis(state.hp, state.active[..., None], axis=2)[..., 0]
    queued = getattr(state, 'queued_switch_target', None)
    suspended = jnp.zeros(state.active.shape, jnp.bool_) if queued is None else (queued >= 0)
    return (state.forced_switch | (active_hp <= 0)) & ~suspended
'''),
)

# Plausible wrong migrations of the declared statements.
MUTANTS = {
    'suspension dropped': ('(_requests.suspended,', '(jnp.zeros_like(state.forced_switch),'),
    'no refusal': (' | _requests.refused)', ')'),
    'requested from raw forced': ('_requests.replacement, _requests.requested)', '_requests.replacement, ~_requests.replacement[:, None] | _requests.raw_forced)'),
}


def undo(text, delta):
    for current, previous in delta:
        if text.count(current) != 1:
            raise AssertionError(f'declared edit not found exactly once: {current[:60]!r}')
        text = text.replace(current, previous)
    return text


def previous(path):
    return subprocess.check_output(['git', 'show', f'{PREVIOUS}:{path}'], cwd=ROOT, text=True)


class DeclaredDeltaTests(unittest.TestCase):
    def test_transition_differs_from_its_previous_certification_only_by_the_declared_edits(self):
        # the later, separately declared stored-speed delta is undone first (its own test declares it)
        current = undo_stored_speeds((ROOT / 'gpu_engine/transition.py').read_text())
        self.assertEqual(ast.dump(ast.parse(undo(current, TRANSITION_DELTA))), ast.dump(ast.parse(previous('gpu_engine/transition.py'))))

    def test_state_differs_from_its_previous_pin_only_by_the_declared_edits(self):
        current = (ROOT / 'gpu_engine/state.py').read_text()
        restored = undo(current, STATE_DELTA)
        self.assertEqual(hashlib.sha256(restored.encode()).hexdigest(), PREVIOUS_STATE_SHA256)

    def test_mutants_of_the_declared_statements_are_caught_by_the_declaration(self):
        # the later, separately declared stored-speed delta is undone first (its own test declares it)
        current = undo_stored_speeds((ROOT / 'gpu_engine/transition.py').read_text())
        for name, (good, bad) in MUTANTS.items():
            with self.subTest(mutant=name):
                self.assertEqual(current.count(good), 1)
                with self.assertRaises(AssertionError):
                    undo(current.replace(good, bad), TRANSITION_DELTA)


class MutantBehaviourTests(unittest.TestCase):
    """Each mutant, executed, changes the step on a boundary the suspension tests use (so behaviour catches it too)."""

    def test_each_mutant_changes_the_step(self):
        import importlib.util
        if not importlib.util.find_spec('jax'):
            self.skipTest('requires JAX')
        import jax
        import numpy as np
        from tests.test_gpu_engine_request_law_suspension import SuspendedBoundaryRegression, _Refused
        source = (ROOT / 'gpu_engine/transition.py').read_text()
        suspended_case = SuspendedBoundaryRegression('test_the_step_reads_only_the_forced_side')
        suspended_case.setUpClass()
        boundary, forced, suspended = suspended_case.suspended()
        refused = _Refused.refused_state(suspended_case)        # the same injected state, on the set-up engine
        actions = np.zeros((1, 2), np.int32)
        actions[0, forced] = 5
        probe = actions.copy()
        probe[0, suspended] = 99
        queued = int(np.asarray(boundary.queued_switch_target)[0, suspended])
        for name, (good, bad) in MUTANTS.items():
            with self.subTest(mutant=name):
                mutant = _load_transition(source.replace(good, bad))
                jitted = jax.jit(lambda s, a, mutant=mutant: mutant.step(s, a, suspended_case.table))
                step = lambda s, a: jitted(s, np.asarray(a, np.int32))
                after = step(boundary, actions).state
                caught = (bool(np.asarray(step(boundary, probe).invalid_actions)[0])          # reads the suspended seat
                          or not bool(np.asarray(step(refused, [[0, 0]]).invalid_actions)[0])   # runs a refused boundary
                          or int(np.asarray(after.active)[0, suspended]) != queued)            # loses the queued switch
                self.assertTrue(caught, name)
        # The unmutated step passes all three.
        self.assertFalse(bool(np.asarray(suspended_case.step(boundary, probe).invalid_actions)[0]))
        self.assertTrue(bool(np.asarray(suspended_case.step(refused, [[0, 0]]).invalid_actions)[0]))
        self.assertEqual(int(np.asarray(suspended_case.step(boundary, actions).state.active)[0, suspended]), queued)


def _load_transition(text):
    """A module object executing `text` as gpu_engine.transition (its relative imports resolve in the package)."""
    import importlib.util
    import types
    import gpu_engine
    module = types.ModuleType('gpu_engine._transition_mutant')
    module.__package__ = 'gpu_engine'
    module.__file__ = str(Path(gpu_engine.__file__).parent / 'transition.py')
    exec(compile(text, module.__file__, 'exec'), module.__dict__)
    return module


if __name__ == '__main__':
    unittest.main()
