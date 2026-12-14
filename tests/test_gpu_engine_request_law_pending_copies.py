"""The four request copies left to part 2 agree with the request law on this tree.

Each copy is read from its module's own source (the exact statements, found by assignment target),
evaluated on every reachable row of the request truth table, and compared with
gpu_engine.request_law. A copy whose statements change no longer matches what this test reads, so it
fails until the copy is moved onto the law.
"""
from __future__ import annotations

import ast
import inspect
import textwrap
from types import SimpleNamespace
import unittest

import numpy as np

from gpu_engine import request_law as law

# (active HP per side, forced_switch per side, done); benches are eligible.
ROWS = dict(ordinary=((100, 100), (False, False), False), double_ko=((0, 0), (False, False), False),
            one_sided=((0, 100), (False, False), False), baton=((100, 100), (False, True), False),
            terminal=((0, 100), (False, False), True))
# The fifth row of the truth table (a replacement suspended behind a hazard knock-out) needs a state
# this engine does not have: suspended_replacement is None here, so it is unreachable on this tree.


def _state():
    names = list(ROWS)
    hp = np.full((len(names), 2, 6), 50, np.int32)
    for row, name in enumerate(names):
        hp[row, :, 0] = ROWS[name][0]
    return names, SimpleNamespace(hp=hp, active=np.zeros((len(names), 2), np.int32),
                                  forced_switch=np.asarray([ROWS[n][1] for n in names], bool),
                                  done=np.asarray([ROWS[n][2] for n in names], bool))


class _NumpyJax:
    """The jax.numpy calls the copies use, on host arrays."""
    int32, bool_ = np.int32, np.bool_
    take_along_axis, any, where, clip, arange, asarray = (np.take_along_axis, np.any, np.where, np.clip,
                                                         np.arange, np.asarray)


def _statements(function, targets):
    """The source of the assignments to `targets` in `function`, in source order, dedented."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    body = tree.body[0]
    first = {}
    for node in sorted((n for n in ast.walk(body) if isinstance(n, ast.Assign)), key=lambda n: n.lineno):
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in targets and target.id not in first:
                first[target.id] = node        # the first assignment: the request derivation itself
    found = sorted({id(n): n for n in first.values()}.values(), key=lambda node: node.lineno)
    got = list(first)
    if sorted(got) != sorted(targets):
        raise AssertionError(f'{function.__qualname__}: expected assignments to {targets}, found {got}')
    return '\n'.join(ast.unparse(node) for node in found)


def _run(code, namespace):
    exec(compile(code, '<request copy>', 'exec'), namespace)
    return namespace


def _law(state):
    return law.seat_requests(state, done=state.done, xp=np)


class PendingCopyTests(unittest.TestCase):
    def setUp(self):
        self.names, self.state = _state()
        self.law = _law(self.state)
        self.live = ~self.state.done

    def test_engine_request_source_mode(self):
        from gpu_engine import engine_request_source as source
        code = _statements(source._produce, ['all_active_hp', 'forced', 'replacement', 'own_forced', 'mode'])
        rows = np.arange(len(self.names))
        for own in (0, 1):
            ns = _run(code, dict(jnp=_NumpyJax, state=self.state, rows=rows, own=np.full(len(rows), own),
                                 actions=source.actions))
            mode = ns['mode']
            live = self.live
            np.testing.assert_array_equal((mode == source.actions.FORCE_SWITCH) & live, self.law.forced[:, own])
            np.testing.assert_array_equal((mode == source.actions.WAIT) & live, self.law.waiting[:, own])
            np.testing.assert_array_equal((mode == source.actions.ORDINARY) & live,
                                          self.law.requested[:, own] & ~self.law.replacement)

    def test_engine_device_observation_request_kind(self):
        from gpu_engine import engine_device_observation as observation
        code = _statements(observation.encode, ['actor', 'forced', 'request_kind'])
        rows = np.arange(len(self.names))
        # The callers pass the legal mask already restricted to requested seats.
        mask = np.zeros((len(rows), 2, 9), bool)
        mask[..., 4:] = True
        mask &= self.law.requested[..., None]
        for owner in (0, 1):
            own = {name: getattr(self.state, name)[rows, owner] for name in ('hp', 'active')}
            ns = _run(code, dict(j=_NumpyJax, state=self.state, rows=rows, owner=np.full(len(rows), owner), own=own,
                                 alive=own['hp'] > 0, legal_action_mask=mask[:, owner]))
            kind = ns['request_kind']
            np.testing.assert_array_equal(kind == 2, self.law.forced[:, owner])
            np.testing.assert_array_equal(kind == 1, self.law.waiting[:, owner])
            np.testing.assert_array_equal(kind == 3, self.law.requested[:, owner] & ~self.law.replacement)
            np.testing.assert_array_equal(kind == 0, self.state.done)

    def test_engine_lifecycle_callbacks_replacing(self):
        from gpu_engine import engine_lifecycle_callbacks as lifecycle
        code = _statements(lifecycle.begin, ['hp', 'replacing'])
        ns = _run(code, dict(jnp=_NumpyJax, state=self.state))
        np.testing.assert_array_equal(ns['replacing'] & self.live, self.law.replacement)

    def test_species_diagnostic_requested(self):
        from gpu_engine import species_diagnostic
        source = inspect.getsource(species_diagnostic.driver)
        tree = ast.parse(textwrap.dedent(source))
        advance = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == 'advance')
        wanted = {'hp', 'forced', 'requested'}
        code = '\n'.join(ast.unparse(node) for node in advance.body
                         if isinstance(node, ast.Assign) and {t.id for t in node.targets if isinstance(t, ast.Name)} & wanted)
        ns = _run(code, dict(j=_NumpyJax, state=self.state))
        np.testing.assert_array_equal(ns['requested'] & self.live[:, None], self.law.requested)


if __name__ == '__main__':
    unittest.main()
