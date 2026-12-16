"""The engine's own request copies, held against the request law on their actual production inputs.

The step, both request masks, the request source, the device observation's request kind, the lifecycle
clock, the species diagnostic and the capture-gap census still derive their own forced, replacement and request seats. They move
onto the request law with the suspended-replacement change, and the enrolment table marks them pending
on that part. Until then, each copy's own statements are read from its source (by assignment target) and
evaluated on the engine's states at each boundary of the truth table. Every input is what production
passes; in particular execution callers pass transition.action_mask and player-view collectors pass request_view.shown_mask (never one masked by the law).

One behaviour is recorded here rather than hidden. The device observation's request kind reports MOVE (3)
for the waiting seat at a one-sided replacement or a Baton pause, because the raw mask gives that live,
non-forced seat its moves. The agreed design keeps that: the suspended-replacement part encodes WAIT (1)
only for a seat suspended behind a queued replacement, and an ordinary waiting seat keeps MOVE.

The fifth row of the truth table, a replacement suspended behind a hazard knock-out, has no state on this
engine (suspended_replacement is None), so it is unreachable here.
"""
from __future__ import annotations

import ast
import importlib.util
import inspect
import textwrap
import unittest

import numpy as np

from gpu_engine import request_law as law


class _NumpyJax:
    """The jax.numpy calls the copies use, on host arrays."""
    int32, bool_ = np.int32, np.bool_
    take_along_axis, any, where, clip, arange, asarray = (np.take_along_axis, np.any, np.where, np.clip,
                                                         np.arange, np.asarray)


def _statements(function, targets):
    """The source of the FIRST assignment to each of `targets` in `function`, in source order."""
    body = ast.parse(textwrap.dedent(inspect.getsource(function))).body[0]
    first = {}
    for node in sorted((n for n in ast.walk(body) if isinstance(n, ast.Assign)), key=lambda n: n.lineno):
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in targets and target.id not in first:
                first[target.id] = node
    if sorted(first) != sorted(targets):
        raise AssertionError(f'{function.__qualname__}: expected assignments to {targets}, found {sorted(first)}')
    return '\n'.join(ast.unparse(n) for n in sorted({id(n): n for n in first.values()}.values(), key=lambda n: n.lineno))


def _run(code, namespace):
    exec(compile(code, '<request copy>', 'exec'), namespace)
    return namespace


@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires JAX')
class PendingCopyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests.gpu_engine_request_law_engine import Engine, host
        cls.engine = Engine()
        cls.rows = {}
        for name, s in cls.engine.boundaries().items():
            h = host(s)
            cls.rows[name] = (s, h, law.seat_requests(h, done=h.done, xp=np), cls.engine.mask(s))

    def migrated(self, *paths):
        """Read from the tree: True when every listed module's request row says it reads the request law (the part
        that migrated it named its test there). A landed replacement change with a copy still pending is refused by
        name, before any old expression is evaluated."""
        from tests import replay_rule_enrolment as table
        from tests.test_gpu_engine_replay_rule_enrolment import READS, _test_exists, landed_parts
        rows = {path: table.HAND.get(('request', path)) for path in paths}
        if all(row is not None and row[0] == READS for row in rows.values()):
            for path, row in rows.items():
                self.assertTrue(len(row) == 3 and _test_exists(row[2]), f'{path}: its migration names no existing test: {row}')
            return True
        if 'part 2' in landed_parts():
            pending = sorted(path for path, row in rows.items() if row is None or row[0] != READS)
            self.fail(f'the replacement change has landed, but these request copies are still pending: {pending}')
        return False

    def each(self):
        for name, row in self.rows.items():
            with self.subTest(boundary=name):
                yield name, row

    def test_the_boundaries_cover_the_reachable_truth_table(self):
        expected = dict(ordinary=([True, True], [False, False]), double_ko=([True, True], [False, False]),
                        one_sided_ko=([True, False], [False, True]), baton_pivot=([True, False], [False, True]),
                        terminal=([False, False], [False, False]))
        for name, (_, _, r, _) in self.each():
            self.assertEqual((r.requested[0].tolist(), r.waiting[0].tolist()), expected[name])

    def test_step_request_expression(self):
        if self.migrated(*('gpu_engine/transition.py',)):
            return
        from gpu_engine import transition
        code = _statements(transition.step_with_chance, ['active_hp', 'forced', 'replacement', 'requested'])
        for name, (_, h, r, _) in self.each():
            ns = _run(code, dict(jnp=_NumpyJax, state=h))
            live = ~h.done
            np.testing.assert_array_equal(ns['forced'] & live[:, None], r.forced)
            np.testing.assert_array_equal(ns['replacement'] & live, r.replacement)
            np.testing.assert_array_equal(ns['requested'] & live[:, None], r.requested)

    def test_action_mask_and_legal_actions_forced_flag(self):
        if self.migrated(*('gpu_engine/transition.py', 'gpu_engine/state.py')):
            return
        from gpu_engine import state as state_module, transition
        mask_code = _statements(transition.action_mask, ['hp', 'forced'])
        legal_code = _statements(state_module.legal_actions, ['active_hp', 'forced'])
        for name, (_, h, r, _) in self.each():
            ns = _run(mask_code, dict(jnp=_NumpyJax, state=h, rows=np.arange(1)[:, None], sides=np.arange(2)[None, :]))
            np.testing.assert_array_equal(ns['forced'], r.raw_forced)
            ns = _run(legal_code, dict(jnp=_NumpyJax, state=h))
            np.testing.assert_array_equal(ns['forced'], r.raw_forced)

    def test_request_source_mode(self):
        if self.migrated(*('gpu_engine/engine_request_source.py',)):
            return
        from gpu_engine import engine_request_source as source
        code = _statements(source._produce, ['all_active_hp', 'forced', 'replacement', 'own_forced', 'mode'])
        for name, (_, h, r, _) in self.each():
            live = ~h.done
            for own in (0, 1):
                ns = _run(code, dict(jnp=_NumpyJax, state=h, rows=np.arange(1), own=np.full(1, own),
                                     actions=source.actions))
                mode = ns['mode']
                np.testing.assert_array_equal((mode == source.actions.FORCE_SWITCH) & live, r.forced[:, own])
                np.testing.assert_array_equal((mode == source.actions.WAIT) & live, r.waiting[:, own])
                np.testing.assert_array_equal((mode == source.actions.ORDINARY) & live,
                                              r.requested[:, own] & ~r.replacement)

    def _observation_kind(self, h, mask, owner):
        from gpu_engine import engine_device_observation as observation
        code = _statements(observation.encode, ['actor', 'forced', 'request_kind'])
        rows = np.arange(1)
        own = {name: getattr(h, name)[rows, owner] for name in ('hp', 'active')}
        ns = _run(code, dict(j=_NumpyJax, state=h, rows=rows, owner=np.full(1, owner), own=own,
                             alive=own['hp'] > 0, legal_action_mask=mask[:, owner]))
        return int(ns['request_kind'][0])

    def test_device_observation_request_kind_on_the_raw_production_mask(self):
        """Forced seats encode FORCE_SWITCH, ordinary seats MOVE and finished games NONE, as the law says."""
        if self.migrated(*('gpu_engine/engine_device_observation.py',)):
            return
        for name, (_, h, r, mask) in self.each():
            for owner in (0, 1):
                kind = self._observation_kind(h, mask, owner)
                if bool(h.done[0]):
                    self.assertEqual(kind, 0)
                elif r.forced[0, owner]:
                    self.assertEqual(kind, 2)
                elif r.requested[0, owner]:
                    self.assertEqual(kind, 3)

    def test_device_observation_reports_move_for_a_waiting_seat_today(self):
        """An ordinary waiting seat encodes MOVE (3), today and under the agreed design.

        The raw production mask gives a live, non-forced seat its moves. The suspended-replacement part encodes
        WAIT (1) only for a seat suspended behind a queued replacement; an ordinary waiting seat keeps MOVE.
        """
        if self.migrated(*('gpu_engine/engine_device_observation.py',)):
            return
        waiting = 0
        for name, (_, h, r, mask) in self.each():
            for owner in (0, 1):
                if r.waiting[0, owner]:
                    waiting += 1
                    self.assertTrue(mask[0, owner].any(), 'the raw mask offers the waiting seat actions')
                    self.assertEqual(self._observation_kind(h, mask, owner), 3)
        self.assertEqual(waiting, 2)        # one-sided knock-out and Baton pause

    def test_capture_gap_census_requested(self):
        """The census runtime's host request copy (a byte-pinned file, so it moves with part 2)."""
        if self.migrated(*('gpu_engine/benchmark_capture_gap_census.py',)):
            return
        from gpu_engine import benchmark_capture_gap_census as census
        for name, (s, h, r, _) in self.each():
            runtime = object.__new__(census._Runtime)
            runtime.engine = s
            requested = census._Runtime.requested(runtime)
            np.testing.assert_array_equal(requested & ~h.done[:, None], r.requested)

    def test_lifecycle_clock_replacing(self):
        if self.migrated(*('gpu_engine/engine_lifecycle_callbacks.py',)):
            return
        from gpu_engine import engine_lifecycle_callbacks as lifecycle
        code = _statements(lifecycle.begin, ['hp', 'replacing'])
        for name, (_, h, r, _) in self.each():
            ns = _run(code, dict(jnp=_NumpyJax, state=h))
            np.testing.assert_array_equal(ns['replacing'] & ~h.done, r.replacement)

    def test_species_diagnostic_requested(self):
        if self.migrated(*('gpu_engine/species_diagnostic.py',)):
            return
        from gpu_engine import species_diagnostic
        tree = ast.parse(textwrap.dedent(inspect.getsource(species_diagnostic.driver)))
        advance = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'advance')
        wanted = {'hp', 'forced', 'requested'}
        code = '\n'.join(ast.unparse(n) for n in advance.body
                         if isinstance(n, ast.Assign) and {t.id for t in n.targets if isinstance(t, ast.Name)} & wanted)
        for name, (_, h, r, _) in self.each():
            ns = _run(code, dict(j=_NumpyJax, state=h))
            np.testing.assert_array_equal(ns['requested'] & ~h.done[:, None], r.requested)


if __name__ == '__main__':
    unittest.main()
