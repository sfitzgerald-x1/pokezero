"""The reviewed delta of transition.py and state.py from their previous certification (42909825) to the request law.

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
import unittest

from tests.test_gpu_engine_runswitch_speed_transition_delta import undo as undo_stored_speeds

ROOT = Path(__file__).resolve().parents[1]
PREVIOUS_TRANSITION_SHA256 = '565b242dfba91176d539d908d7340e8dfc6f6d29fdfc46c6c59748413aa2cb8a'  # sha256 of transition.py source text before request law
PREVIOUS_STATE_SHA256 = 'a4e8b505c4ee5e1a0df143c392f5a9f2897bc0f71176ee413e4140c6dc0bf33c'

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
# (current text, previous text): reviewed Part-3 state.py edits (eae8a9b08: Truant bit, attract_source field,
# and empty_state initializer), undone before STATE_DELTA.
PART3_STATE_DELTA = (
    ("ATTRACT = 128  # noCopy; source is the opposing active, cleared on its departure\n"
     "# Showdown 24c80eef (commit 477b52cd0, data/mods/gen3/abilities.ts:248-264, data/abilities.ts:5207):\n"
     "# volatiles['truant'] mirrors truantTurn on native Truant SwitchIn and order-27 Residual, is cleared by\n"
     "# clearVolatile on switch-out/faint (unlike truantTurn), is copied by Baton Pass (no noCopy), and is\n"
     "# what Gen 3 onBeforeMove (inherited from gen4/abilities.ts:570) and Pursuit (gen3/moves.ts:491) check.\n"
     "TRUANT = 256  # volatile bit 8\n",
     "ATTRACT = 128  # noCopy; source is the opposing active, cleared on its departure\n"),
    ("    queued_run_switch: jax.Array       # [B,2] bool, installed entrant whose runSwitch awaits a Spikes-KO replacement\n"
     "    # Infatuation: volatiles.attract.effectState.source as an opposing party index, written atomically with ATTRACT on a\n"
     "    # successful Attract or Cute Charm; -1 when ATTRACT is clear. A historical state that predates the leaf carries -1\n"
     "    # with the bit; its decoder binds the then-opposing living active once, or refuses (never the step).\n"
     "    attract_source: jax.Array          # [B,2,6] int32, opposing party index 0..5 while ATTRACT is set; -1 otherwise\n",
     "    queued_run_switch: jax.Array       # [B,2] bool, installed entrant whose runSwitch awaits a Spikes-KO replacement\n"),
    ("        queued_switch_target=jnp.full((b,2),-1,jnp.int32),\n"
     "        queued_run_switch=jnp.zeros((b,2),jnp.bool_),\n"
     "        attract_source=jnp.full((b,2,6),-1,jnp.int32))\n",
     "        queued_switch_target=jnp.full((b,2),-1,jnp.int32),\n"
     "        queued_run_switch=jnp.zeros((b,2),jnp.bool_))\n"),
)
# (current text, previous text): Gen 3 batch W04's state.py edits (M05.R5: four [B,2] int32 side-condition counters
# appended after attract_source, in the order reflect, light_screen, safeguard, mist, each zero in empty_state), undone
# before PART3_STATE_DELTA. Each previous text is the corresponding current text of PART3_STATE_DELTA above.
GEN3_W04_STATE_DELTA = (
    ("    attract_source: jax.Array          # [B,2,6] int32, opposing party index 0..5 while ATTRACT is set; -1 otherwise\n"
     "    # Gen 3 batch W04 (M05.R5; g04_side_conditions.md section 2): side conditions, each the sideConditions[id].duration on\n"
     "    # side s (5 when set, -1 at its side residual, removed at 0). Kept across switch-out and faint; reset only by expiry\n"
     "    # or, for the two screens, Brick Break. No chance stream. side_conditions.from_state/to_state map them by name.\n"
     "    reflect_counter: jax.Array         # [B,2] int32, Reflect turns left (side residual order 1)\n"
     "    light_screen_counter: jax.Array    # [B,2] int32, Light Screen turns left (side residual order 2)\n"
     "    safeguard_counter: jax.Array       # [B,2] int32, Safeguard turns left (side residual order 4)\n"
     "    mist_counter: jax.Array            # [B,2] int32, Mist turns left (side residual order 3)\n",
     "    attract_source: jax.Array          # [B,2,6] int32, opposing party index 0..5 while ATTRACT is set; -1 otherwise\n"),
    ("        attract_source=jnp.full((b,2,6),-1,jnp.int32),\n"
     "        reflect_counter=side(),light_screen_counter=side(),safeguard_counter=side(),mist_counter=side())\n",
     "        attract_source=jnp.full((b,2,6),-1,jnp.int32))\n"),
)
GEN3_W04_STATE_FIELDS = ('reflect_counter', 'light_screen_counter', 'safeguard_counter', 'mist_counter')
# (current text, previous text): Gen 3 batch W03b's state.py edits (WIRE-RULINGS X10: the one saved suspended-turn copy
# of the random_power stream, a [B,2] int32 leaf appended after mist_counter, zero in empty_state), undone before
# GEN3_W04_STATE_DELTA. Its empty_state pair's previous text is the current text of W04's empty_state pair above.
GEN3_W03B_STATE_DELTA = (
    ("    mist_counter: jax.Array            # [B,2] int32, Mist turns left (side residual order 3)\n"
     "    # Gen 3 batch W03b (WIRE-RULINGS X10, W03b condition 2; g01_multi_hit.md 3.3): the one saved suspended-turn copy of\n"
     "    # the random_power stream ([B,2], bound 30300, salt 2828427). Saved with the other blocks when a turn is suspended, zero\n"
     "    # otherwise; a resumed step replays it, so a queued actor's Psywave reads the value it would have read unsuspended.\n"
     "    random_power_draws: jax.Array      # [B,2] int32, saved ChanceInputs.random_power while suspended; 0 otherwise\n",
     "    mist_counter: jax.Array            # [B,2] int32, Mist turns left (side residual order 3)\n"),
    ("        reflect_counter=side(),light_screen_counter=side(),safeguard_counter=side(),mist_counter=side(),\n"
     "        random_power_draws=side())\n",
     "        reflect_counter=side(),light_screen_counter=side(),safeguard_counter=side(),mist_counter=side())\n"),
)
GEN3_W03B_STATE_FIELD = 'random_power_draws'
# Plausible wrong W04 layouts (good text in the current state.py, bad replacement): field order, dtype, initial value.
GEN3_W04_STATE_MUTANTS = {
    'safeguard and mist swapped (field order)': (
        "    safeguard_counter: jax.Array       # [B,2] int32, Safeguard turns left (side residual order 4)\n"
        "    mist_counter: jax.Array            # [B,2] int32, Mist turns left (side residual order 3)\n",
        "    mist_counter: jax.Array            # [B,2] int32, Mist turns left (side residual order 3)\n"
        "    safeguard_counter: jax.Array       # [B,2] int32, Safeguard turns left (side residual order 4)\n"),
    'reflect moved before attract_source (field order)': (
        GEN3_W04_STATE_DELTA[0][0].split('    light_screen_counter')[0],
        "    reflect_counter: jax.Array         # [B,2] int32, Reflect turns left (side residual order 1)\n"
        + GEN3_W04_STATE_DELTA[0][0].split('    reflect_counter')[0]),
    'light screen allocated bool (dtype)': (
        "light_screen_counter=side(),", "light_screen_counter=jnp.zeros((b,2),jnp.bool_),"),
    # W03b appended random_power_draws after mist_counter in empty_state, so the good text ends at mist_counter's comma.
    'mist allocated per mon (shape)': ("mist_counter=side(),", "mist_counter=mon(),"),
    'reflect initialised to five (initial value)': (
        "        reflect_counter=side(),", "        reflect_counter=jnp.full((b,2),5,jnp.int32),"),
    'safeguard initialised to minus one (initial value)': (
        "safeguard_counter=side(),", "safeguard_counter=jnp.full((b,2),-1,jnp.int32),"),
}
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


def _w04_layout(text):
    """(BattleState field names in order, empty_state's `side` allocator, the W04 leaves' empty_state initialisers)."""
    tree = ast.parse(text)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'BattleState')
    fields = [s.target.id for s in cls.body if isinstance(s, ast.AnnAssign)]
    function = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'empty_state')
    side = next(s.value for s in function.body if isinstance(s, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == 'side' for t in s.targets))
    call = next(s.value for s in function.body if isinstance(s, ast.Return))
    initial = {k.arg: ast.unparse(k.value) for k in call.keywords if k.arg in GEN3_W04_STATE_FIELDS}
    return fields, ast.unparse(side), initial


class DeclaredDeltaTests(unittest.TestCase):
    def test_transition_differs_from_its_previous_certification_only_by_the_declared_edits(self):
        # The later, separately declared Gen 3 W02 and W01, Part-3 and stored-speed deltas are undone first, latest first
        # (declared once in runswitch_speed_transition_delta).
        current = undo_stored_speeds((ROOT / 'gpu_engine/transition.py').read_text())
        restored = undo(current, TRANSITION_DELTA)
        self.assertEqual(hashlib.sha256(restored.encode()).hexdigest(), PREVIOUS_TRANSITION_SHA256)

    def test_state_differs_from_its_previous_pin_only_by_the_declared_edits(self):
        # The later, separately declared Gen 3 W03b and W04 state edits are undone first (latest first), then Part 3,
        # then the request law.
        current = (ROOT / 'gpu_engine/state.py').read_text()
        restored = undo(undo(undo(undo(current, GEN3_W03B_STATE_DELTA), GEN3_W04_STATE_DELTA), PART3_STATE_DELTA),
                        STATE_DELTA)
        self.assertEqual(hashlib.sha256(restored.encode()).hexdigest(), PREVIOUS_STATE_SHA256)

    def test_state_deltas_must_be_undone_latest_first(self):
        # Part 3's empty_state pair names the attract_source line as the call's last keyword, which W04 changed, so
        # undoing Part 3 before W04 cannot find it.
        current = (ROOT / 'gpu_engine/state.py').read_text()
        undone_w03b = undo(current, GEN3_W03B_STATE_DELTA)
        with self.assertRaises(AssertionError):
            undo(undone_w03b, PART3_STATE_DELTA)
        # W04's empty_state pair names mist_counter as the call's last keyword, which W03b changed, so undoing W04
        # before W03b cannot find it.
        with self.assertRaises(AssertionError):
            undo(current, GEN3_W04_STATE_DELTA)
        # Undoing W04 (or W03b) twice also fails: their edits are present exactly once.
        with self.assertRaises(AssertionError):
            undo(undo(undone_w03b, GEN3_W04_STATE_DELTA), GEN3_W04_STATE_DELTA)
        with self.assertRaises(AssertionError):
            undo(undone_w03b, GEN3_W03B_STATE_DELTA)

    def test_current_state_has_the_accepted_w04_layout(self):
        # W03b appends random_power_draws after the four W04 counters, zero-initialised by the same `side` allocator.
        text = (ROOT / 'gpu_engine/state.py').read_text()
        fields, side, initial = _w04_layout(text)
        # Fixed positions (state.BattleState AnnAssign order): attract_source 76, the four W04 counters 77-80, W03b's
        # random_power_draws 81; then exactly the later suffix the wave-1 integration appended: residual_tie_draws (W13) 82.
        # (Layout only: this is not a declared edit; the W13 state.py edits are not declared in this module.)
        self.assertEqual(fields[76:82], ['attract_source', *GEN3_W04_STATE_FIELDS, GEN3_W03B_STATE_FIELD])
        self.assertEqual(fields[82:], ['residual_tie_draws'])
        self.assertEqual(side, 'lambda: jnp.zeros((b, 2), dtype=jnp.int32)')
        self.assertEqual(initial, {name: 'side()' for name in GEN3_W04_STATE_FIELDS})
        call = next(s.value for s in next(n for n in ast.parse(text).body if isinstance(n, ast.FunctionDef)
                                          and n.name == 'empty_state').body if isinstance(s, ast.Return))
        self.assertEqual({k.arg: ast.unparse(k.value) for k in call.keywords if k.arg == GEN3_W03B_STATE_FIELD},
                         {GEN3_W03B_STATE_FIELD: 'side()'})

    def test_w04_state_mutants_are_caught_by_the_declaration_and_the_layout(self):
        current = (ROOT / 'gpu_engine/state.py').read_text()
        accepted = _w04_layout(current)
        for name, (good, bad) in GEN3_W04_STATE_MUTANTS.items():
            with self.subTest(mutant=name):
                self.assertEqual(current.count(good), 1)
                changed = current.replace(good, bad)
                with self.assertRaises(AssertionError):
                    undo(undo(undo(undo(changed, GEN3_W03B_STATE_DELTA), GEN3_W04_STATE_DELTA), PART3_STATE_DELTA),
                         STATE_DELTA)
                self.assertNotEqual(_w04_layout(changed), accepted)

    def test_mutants_of_the_declared_statements_are_caught_by_the_declaration(self):
        # The later, separately declared Gen 3 W02 and W01, Part-3 and stored-speed deltas are undone first, latest first
        # (declared once in runswitch_speed_transition_delta).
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
