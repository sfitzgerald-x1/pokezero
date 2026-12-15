"""The device-side request copies agree with the step's own ownership at every kind of boundary.

The request source, the device observation, the lifecycle callbacks, the species diagnostic and the capture-gap
census each take their seats from the request law. This test reads each one's own request statements from its
source (found by assignment target; the census's requested method is called as it is) and evaluates them on
boundaries the engine itself stepped to: an ordinary turn, a double knock-out, a one-sided knock-out, a Baton Pass
pause, a replacement suspended behind a Spikes knock-out, and a finished game. Each copy gets its production input: the stepped state, and for the observation the
table-backed action mask the collectors pass it, unfiltered.

The expected values come from the step's behaviour, not from the request law: a seat is owned when an
out-of-range action on it alone makes the step invalid, and the boundary is a replacement when a valid step
does not advance the turn.
"""
from __future__ import annotations

import ast
import inspect
import textwrap
import unittest

import numpy as np

from tests.test_gpu_engine_request_law_suspension import HAS_JAX, OUT_OF_RANGE, _Engine


def _statements(function, targets):
    """The source of the first assignment to each of `targets` in `function`, in source order, dedented."""
    tree = ast.parse(textwrap.dedent(inspect.getsource(function)))
    first = {}
    for node in sorted((n for n in ast.walk(tree.body[0]) if isinstance(n, ast.Assign)), key=lambda n: n.lineno):
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id in targets and target.id not in first:
                first[target.id] = node
    if sorted(first) != sorted(targets):
        raise AssertionError(f'{function.__qualname__}: expected assignments to {targets}, found {sorted(first)}')
    return '\n'.join(ast.unparse(node) for node in sorted(first.values(), key=lambda n: n.lineno))


def _run(code, namespace):
    exec(compile(code, '<request copy>', 'exec'), namespace)
    return namespace


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RequestCopyTests(_Engine):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        case = cls('run')
        cls.boundaries = case.boundaries()

    def boundaries(self):
        """{name: (state, owned [2] or None, replacement or None)}: stepped by the engine."""
        j = self.j
        out = {}
        out['ordinary'] = self.fresh()
        out['double_ko'] = self.double_knock_out(self.fresh(), entrant_hp=(1000, 1000), spikes=(0, 0))
        one = self.fresh()
        one = one._replace(hp=one.hp.at[:, 0, 0].set(1), stats=one.stats.at[:, 1, :, 5].set(400))
        out['one_sided'] = self.step(one, [[0, 0]]).state             # the faster foe knocks the active out
        baton = self.fresh()
        baton = baton._replace(moves=baton.moves.at[:, 0, 0, 0].set(self.NAMES.index('batonpass'))
                               .at[:, 1, 0, 0].set(self.NAMES.index('pursuit')))
        out['baton'] = self.step(baton, [[0, 0]]).state
        out['suspended'] = self.suspended()[0]
        last = self.fresh()
        last = last._replace(hp=last.hp.at[:, 0, :].set(0).at[:, 0, 1].set(1), spikes=last.spikes.at[:, 0].set(1))
        out['terminal'] = self.step(last, [[4, 0]]).state             # the last Pokemon faints to Spikes
        self.assertTrue(bool(np.asarray(out['terminal'].done)[0]))
        self.assertEqual(int((np.asarray(out['suspended'].queued_switch_target) >= 0).sum()), 1)
        result = {}
        for name, s in out.items():
            if bool(np.asarray(s.done)[0]):
                result[name] = (s, None, None)
                continue
            mask = np.asarray(self.tr.action_mask(s, self.table))
            actions = np.argmax(mask, axis=-1).astype(np.int32)      # each seat's first legal action
            owned = self.owned(s, actions)
            stepped = self.step(s, actions).state
            replacement = int(np.asarray(stepped.turn)[0]) == int(np.asarray(s.turn)[0])
            result[name] = (s, owned, replacement)
        return result

    def expected(self, name):
        s, owned, replacement = self.boundaries[name]
        return s, owned, replacement

    def test_the_boundaries_cover_each_kind(self):
        kinds = {name: (owned, replacement) for name, (_, owned, replacement) in self.boundaries.items()}
        self.assertEqual(kinds['ordinary'], ([True, True], False))
        self.assertEqual(kinds['double_ko'], ([True, True], True))
        self.assertEqual(kinds['one_sided'], ([True, False], True))
        self.assertEqual(kinds['baton'], ([True, False], True))
        self.assertTrue(kinds['suspended'][1])
        self.assertEqual(sum(kinds['suspended'][0]), 1)
        self.assertEqual(kinds['terminal'], (None, None))

    def test_engine_request_source_mode(self):
        import jax.numpy as jnp
        from gpu_engine import engine_request_source as source, request_law
        code = _statements(source._produce, ['all_active_hp', 'requests', 'forced', 'replacement', 'own_forced',
                                              'refused', 'mode'])
        for name, (s, owned, replacement) in self.boundaries.items():
            for own in (0, 1):
                ns = _run(code, dict(jnp=jnp, state=s, rows=jnp.arange(1), own=jnp.full(1, own), b=1,
                                     actions=source.actions, request_law=request_law))
                mode, refused = int(np.asarray(ns['mode'])[0]), bool(np.asarray(ns['refused'])[0])
                self.assertFalse(refused, name)
                if owned is None:
                    continue
                want = (source.actions.ORDINARY if not replacement
                        else source.actions.FORCE_SWITCH if owned[own] else source.actions.WAIT)
                self.assertEqual(mode, want, (name, own))

    def test_engine_device_observation_request_kind(self):
        # The encoder's own statements (the owner's view, its alive and actor, the suspension, forced, request kind) on
        # the stepped state and the collectors' unfiltered action mask. Expected from the step's behaviour: a seat the
        # step does not read whose active has fainted is the suspended replacement and shows WAIT; every other seat
        # keeps the unconditional expression (forced replacement 2, a seat with a legal action 3, none 1).
        import jax.numpy as j
        from gpu_engine import engine_device_observation as observation, request_law
        code = _statements(observation.encode, ['own', 'alive', 'actor', 'queued', 'suspended', 'forced', 'request_kind'])
        seen = set()
        for name, (s, owned, replacement) in self.boundaries.items():
            mask = self.tr.action_mask(s, self.table)                # the collectors' production input, unfiltered
            active_hp = np.take_along_axis(np.asarray(s.hp), np.asarray(s.active)[..., None], axis=2)[0, :, 0]
            for owner in (0, 1):
                ns = _run(code, dict(j=j, state=s, rows=j.arange(1), owner=j.full(1, owner),
                                     legal_action_mask=mask[:, owner], request_law=request_law))
                kind = int(np.asarray(ns['request_kind'])[0])
                if owned is None:
                    want = 0
                elif not owned[owner] and active_hp[owner] <= 0:
                    want = 1; seen.add('suspended')                  # WAIT: the suspended replacement
                elif owned[owner]:
                    want = 2 if replacement else 3
                else:
                    want = 3 if bool(np.asarray(mask)[0, owner].any()) else 1
                    seen.add('waiting')                              # the ordinary waiting seat: unconditional view
                self.assertEqual(kind, want, (name, owner))
        self.assertEqual(seen, {'suspended', 'waiting'})

    def test_engine_lifecycle_callbacks_replacing(self):
        import jax.numpy as jnp
        from gpu_engine import engine_lifecycle_callbacks as lifecycle, request_law
        code = _statements(lifecycle.begin, ['hp', 'replacing'])
        for name, (s, owned, replacement) in self.boundaries.items():
            if owned is None:
                continue
            ns = _run(code, dict(jnp=jnp, state=s, request_law=request_law))
            self.assertEqual(bool(np.asarray(ns['replacing'])[0]), replacement, name)

    def test_capture_gap_census_requested(self):
        from types import SimpleNamespace
        from gpu_engine import benchmark_capture_gap_census as census
        for name, (s, owned, replacement) in self.boundaries.items():
            if owned is None:
                continue
            requested = census._Runtime.requested(SimpleNamespace(engine=s))   # the real method on the stepped state
            self.assertEqual(np.asarray(requested)[0].tolist(), owned, name)

    def test_host_oracles_read_the_law(self):
        from gpu_engine import chance_consumers, conditional_law, phase_d_chance
        for name, (s, owned, replacement) in self.boundaries.items():
            if owned is None:
                continue
            data = {n: np.asarray(v)[0].tolist() for n, v in s._asdict().items() if n != 'keys'}   # one sampled host game
            for module in (chance_consumers, phase_d_chance, conditional_law):
                requests = module._seat_requests(data)
                self.assertEqual(bool(requests.replacement[0]), replacement, (module.__name__, name))
                want = owned if replacement else [False, False]
                self.assertEqual([bool(x) for x in requests.forced[0]], want, (module.__name__, name))

    def test_public_hooks_turn_end_sees_no_end_at_a_suspended_boundary(self):
        # The hooks' turn-end check reads the step's output forced-switch leaf, a raw input of the law and not a request
        # derivation (a knock-out is carried by the fainted active's hp, not by this leaf). At every stepped boundary the
        # leaf holds no suspended seat and is set only where the step itself pauses for a replacement.
        from gpu_engine import request_law
        for name, (s, owned, replacement) in self.boundaries.items():
            if owned is None:
                continue
            leaf = np.asarray(s.forced_switch)[0]
            requests = request_law.seat_requests(s, hp=np.take_along_axis(np.asarray(s.hp), np.asarray(s.active)[..., None], axis=2)[..., 0], xp=np)
            suspended = np.zeros(2, bool) if requests.suspended is None else np.asarray(requests.suspended)[0]
            self.assertEqual(bool(suspended.any()), name == 'suspended', name)
            self.assertFalse((leaf & suspended).any(), name)
            if leaf.any():
                self.assertTrue(replacement, name)

    def test_species_diagnostic_requested(self):
        import jax.numpy as j
        from gpu_engine import species_diagnostic, request_law
        tree = ast.parse(textwrap.dedent(inspect.getsource(species_diagnostic.driver)))
        advance = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef) and node.name == 'advance')
        code = '\n'.join(ast.unparse(node) for node in advance.body if isinstance(node, ast.Assign)
                         and {t.id for t in node.targets if isinstance(t, ast.Name)} & {'hp', 'requested'})
        for name, (s, owned, replacement) in self.boundaries.items():
            if owned is None:
                continue
            ns = _run(code, dict(j=j, state=s, request_law=request_law))
            self.assertEqual(np.asarray(ns['requested'])[0].tolist(), owned, name)


del _Engine

if __name__ == '__main__':
    unittest.main()
