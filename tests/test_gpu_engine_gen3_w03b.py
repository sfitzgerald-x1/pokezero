"""Gen 3 batch W03b (Psywave alone; completes M11a) through the real step.

Binding rulings: docs/gen3/WIRE-RULINGS.md "W03b: Psywave" (six conditions), X10 (the random_power stream), X23 (the
truncate rule against a Substitute, named difference G3-PSYWAVE-INTEGER-SUBSTITUTE), X24 (the literal list delta).

Engine changes under test:
- gpu_engine/transition.py: ChanceInputs.random_power (appended, default None; [B,2] uniform [0,30300), salt 2828427,
  formula_moves.random_power_chance); Psywave (formula_moves.psywave) deals max(1, floor(level * r / 100)) with
  r = 50 + v % 101, from the EXECUTING user's level, 0 on a type immunity or Wonder Guard, never crits and reads no
  ordinary damage roll; against a Substitute it removes min(substitute HP, floor(level * r / 100)) with no minimum of 1;
  the stream is saved as state.random_power_draws when the turn is suspended and replayed by the resuming step;
- gpu_engine/state.py / future_state.py: BattleState.random_power_draws [B,2] (the one saved copy) and its policy;
- W03b amendment: gpu_engine/finite_law.py appends the random_power.{s} axes (bound 30300) and chance_fields carries the
  stream; gpu_engine/chance_consumers.py and phase_d_chance.py DECLARE random_power.{s} with the one observation
  v % 101 exactly when a Psywave is in seat s's closed selected-move set (Sleep Talk callables and Encore included),
  replacing the W03b refusal RANDOM_POWER_COORDINATE_UNREGISTERED; conditioned_future.py binds random_power_draws into
  every suspended key (SAVED_RANDOM_POWER), and conditional_law.py retires SAVED_RANDOM_POWER_UNBOUND, refusing only a
  queued actor whose active knows Psywave (W03b's SAVED_RANDOM_POWER_QUEUED_PSYWAVE, renamed SAVED_RANDOM_POWER_QUEUED_MOVE
  by the W15 amendment when W15 widened it to Magnitude, Present and Tri Attack; no alias); the constructor mirrors
  (device_recorded_reencoding, v5_hypothetical_batch, effect_probe) carry the stream.
- W03b amendment part 3: gpu_engine/random_power.py itself is enrolled in both planner domain lists, KERNEL_MODULES, the
  four per-module pin tables and the witness SOURCE_PINS (seed '0'); the queued-Psywave refusal is kept because the native
  resume wire (CAPSULE_FIELDS / conditioned_resume.rs) cannot carry the saved copy; Sleep Talk's controls (called move on
  both sides, the user's level, the acting seat's draw, Pressure PP) are source / table level.
- Gen 3 batch W05 (wave-2 refit on K): conditioned_future._complete_key gained a second required keyword-only saved bank,
  saved_multihit (the saved multihit copy, [2][20]), after W13's saved_residual_ties. SavedCopyBindingTests' key test
  supplies the original bound value of both banks on its positive reconstructions (a closed root's all-zero banks), so
  only the random_power copy differs, and adds an independent multihit-only negative.

Simulator (Showdown 24c80eef, Gen 3 view):
- Psywave data/moves.ts:14297-14313: basePower 0 (:14300), damageCallback (this.random(50, 151) * pokemon.level) / 100
  (:14301-14303), Special (:14304), pp 15 (:14307), flags protect / mirror / metronome (:14309, no contact), Psychic
  (:14311); accuracy 80 in the Gen 5 and earlier view (data/mods/gen5/moves.ts:651-654);
- the damageCallback value is floored by getDamage's integer handling and at least 1 against a Pokemon (X23); it returns
  at sim/battle-actions.ts:1665, after the immunity check :1660-1662 and before the crit roll :1682-1701;
- a Substitute takes getDamage's value capped at its HP (data/mods/gen4/moves.ts:1313-1320); X23 fixes the integer rule.
"""
import ast
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w03 as w03  # noqa: E402
from test_gpu_engine_gen3_w03 import (  # noqa: E402
    HAS_JAX, NORMAL, PSYCHIC, SPLASH, TACKLE, ENDEAVOR, PROTECT, PSYWAVE, WONDERGUARD, hp)

DARK = w03.TYPES.index('dark')
BATONPASS = len(w03.TRANSITION_MOVES)          # appended after the W03 vocabulary (id 13)
MOVES = [*w03.TRANSITION_MOVES, 'batonpass']
N = 8
# X10: the random_power stream (gpu_engine/random_power.py).
RANDOM_POWER_BOUND, RANDOM_POWER_SALT = 30300, 2828427

# Fixed historical generations (wave-1 round-2 verdict, inherited guard omissions). W03b's additions are checked at their
# FIXED position after the layout that predated W03b, never as "the last entries of today's tree": the wave-1 integration
# appended W13's residual_ties generation after them, and later waves may append more. Each pre-W03b prefix below is
# written out locally from the pre-W03b tree (gpu_engine/transition.py ChanceInputs, finite_law.COORDINATES and
# engine_baton_pass_callbacks.SUSPENSION_FIELDS as they stood before random_power existed), not read from the module
# under test.
PRE_W03B_CHANCE_FIELDS = ('draws', 'phazing', 'secondary', 'sleep_talk', 'entry_ties', 'initial_tie', 'effect',
                          'shed_skin')
W03B_CHANCE_FIELDS = ('random_power',)
W13_CHANCE_FIELDS = ('residual_ties',)
_PRE_W03B_DRAW_BOUNDS = (2, 100, 100, 100, 16, 16, 100, 4, 8, 2, 2, 2)
_PRE_W03B_EFFECT_BOUNDS = (16, 16, 4, 2, 2)
PRE_W03B_COORDINATES = tuple(
    [(f'draws.{side}.{column}', bound) for side in range(2) for column, bound in enumerate(_PRE_W03B_DRAW_BOUNDS)]
    + [(f'{field}.{side}', bound) for field, bound in (('phazing', 60), ('secondary', 100), ('sleep_talk', 60),
                                                       ('entry_ties', 2)) for side in range(2)]
    + [('initial_tie', 2)]
    + [(f'effect.{side}.{column}', bound) for side in range(2) for column, bound in enumerate(_PRE_W03B_EFFECT_BOUNDS[:4])]
    + [(f'effect.{side}.4', 2) for side in range(2)]
    + [(f'shed_skin.{side}', 100) for side in range(2)])
W03B_COORDINATES = (('random_power.0', RANDOM_POWER_BOUND), ('random_power.1', RANDOM_POWER_BOUND))
W13_COORDINATES = tuple((f'residual_ties.{column}', 2) for column in range(8))
PRE_W03B_SUSPENSION_FIELDS = ('turn', 'pending_residual', 'baton_pass', 'forced_switch', 'queued_actor', 'queued_actions',
                              'queued_stall', 'residual_draws', 'phazing_draws', 'secondary_draws', 'sleep_talk_draws',
                              'replacement_count', 'keys', 'effect_draws', 'shed_skin_draws', 'queued_switch_target',
                              'queued_run_switch')
W03B_SUSPENSION_FIELDS = ('random_power_draws',)
W13_SUSPENSION_FIELDS = ('residual_tie_draws',)
# The original bound saved residual bank of a closed (not suspended) root: conditioned_future._NO_RESIDUAL_TIES, eight
# zero columns (the W13 saved copy, [8] in {0, 1}).
NO_RESIDUAL_TIES = (0,) * 8
# Gen 3 batch W05 (wave-2 refit, design ruling Q3): the original bound saved multihit bank of a closed root:
# conditioned_future._NO_MULTIHIT, both seats' twenty zero columns (the W05 saved copy, [2][20]).
NO_MULTIHIT = ((0,) * 20,) * 2


def psywave(level, draw):
    """X23 against a Pokemon: max(1, floor(level * (50 + draw % 101) / 100))."""
    return max(1, level * (50 + draw % 101) // 100)


def psywave_substitute(level, draw, substitute_hp):
    """X23 truncate rule against a Substitute: min(substitute HP, floor(level * r / 100)), no minimum of 1."""
    return min(substitute_hp, level * (50 + draw % 101) // 100)


def transition_metadata():
    """The W03 metadata (Psywave row: Psychic, Special, accuracy 80, base power 0, pp 15, protect / mirror) plus Baton
    Pass (the W04 row, for the suspended-turn replay) and Psychic's immunity on Dark (the Gen 3 chart)."""
    meta = w03.transition_metadata()
    meta['vocabulary'] = dict(meta['vocabulary'], moves=MOVES)
    meta['moves'] = [*meta['moves'], dict(id='batonpass', base_power=0, type=NORMAL, source_type='Normal',
                                          category='Status', pp=40, accuracy=True, priority=0, flags={'metronome': 1})]
    chart = np.asarray(meta['type_chart'])
    chart[PSYCHIC - 1, DARK - 1] = 0
    meta['type_chart'] = chart.tolist()
    return meta


def level(user=None, target=None):
    writes = []
    if user is not None:writes.append(((0, 0), user))
    if target is not None:writes.append(((1, 0), target))
    return {'level': writes}


def merge(*edits):
    out = {}
    for edit in edits:
        for field, writes in edit.items():
            out.setdefault(field, []).extend(writes)
    return out


SUB = lambda h:{'substitute_hp': [((1, 0), h)]}
DARKNESS = {'types': [((1, 0, 0), DARK)]}
WONDER = {'ability': [((1, 0), WONDERGUARD)]}
PROTECTS = {'moves': [((1, 0, 0), PROTECT)]}


class W03bHarness(w03.StepHarness):
    """The W03 step harness over this batch's table; chance() also carries the random_power stream explicitly."""
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.table = cls.t.tables_from_metadata(transition_metadata())

    def chance(self, n, accuracy=0, crit=15, roll=15, power=0):
        """`power`: side 0's random_power draw per lane (int or list), or an [n, 2] array for both sides."""
        import jax.numpy as j
        base = super().chance(n, accuracy=accuracy, crit=crit, roll=roll)
        p = np.asarray(power, np.int32)
        if p.ndim < 2:
            p = np.stack([np.broadcast_to(p, (n,)), np.zeros(n, np.int32)], axis=1)
        return base._replace(random_power=j.asarray(p, j.int32))

    def play(self, s, chance, table=None, actions=None):
        import jax.numpy as j
        a = j.zeros((s.hp.shape[0], 2), j.int32) if actions is None else j.asarray(actions, j.int32)
        out = self.step(s, a, self.table if table is None else table, chance)
        self.assertFalse(bool(np.asarray(out.invalid_actions).any()), np.asarray(out.invalid_actions))
        return out.state


class FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m11a_psywave.json (batch W03b): Psywave admitted with the two refusals; m11a.json is W03's five
    (no JAX)."""
    def test_psywave_entry_and_refusals(self):
        doc = w03.fragment_doc('m11a_psywave.json')
        self.assertEqual(doc['batch'], 'W03b')
        moves = {e['id']: e for e in doc['moves']}
        self.assertEqual(set(moves), {'psywave'})
        self.assertEqual((moves['psywave']['family'], moves['psywave']['source'], moves['psywave']['test']),
                         ('single', 'data/moves.ts:14297', 'tests/test_gpu_engine_gen3_w03b.py'))
        conditional = {c['id']: (c['kind'], c['invalid_with']) for c in doc['conditional']}
        self.assertEqual(conditional, {'psywave': ('move', {'items': ['focusband', 'kingsrock']})})
        self.assertEqual((doc['abilities'], doc['items'], doc['retires']), ([], [], []))
        self.assertEqual(doc['noop'], {'moves': [], 'abilities': [], 'items': []})
        # W03's own fragment holds its five moves only (W03b verdict TOP 5).
        self.assertEqual({e['id'] for e in w03.fragment_doc('m11a.json')['moves']}, set(w03.BATCH_MOVES))
        # No caller is admitted by this batch (W03b condition 1).
        for caller in ('metronome', 'mirrormove', 'assist', 'sleeptalk'):
            self.assertNotIn(caller, moves)


class SourceEnrolmentTests(unittest.TestCase):
    """W03b verdict section 1, correction 2: gpu_engine/random_power.py itself (the sampler and its constants) is enrolled in
    both planner domain lists, conditional_law.KERNEL_MODULES, the four per-module pin tables and the frame witness's
    SOURCE_PINS, each in its own order convention (alphabetical: between pursuit and request_law). The seeds are '0' until
    the runner refreshes them (tests/_source_pins.py reads the tables from text; no engine import, no JAX)."""
    def test_random_power_is_enrolled_in_every_list_and_table(self):
        import _source_pins as pins
        for file, listing in (('chance_consumers.py', 'DOMAIN_MODULES'), ('phase_d_chance.py', 'DOMAIN_MODULES'),
                              ('conditional_law.py', 'KERNEL_MODULES')):
            with self.subTest(listing=f'{file}:{listing}'):
                names = pins.modules(file, listing)
                self.assertEqual(names, sorted(names))
                self.assertEqual(names.count('random_power'), 1)
                i = names.index('random_power')
                # Gen 3 batch W27 enrols reflect_steal in the next sorted position (before request_law).
                self.assertEqual(names[i-1:i+3], ['pursuit', 'random_power', 'reflect_steal', 'request_law'])
                self.assertEqual(len(names), pins.PIN_COUNTS[('chance_consumers_pins.py', 'DOMAIN_PINS')])
        for (file, var), (holder, listing) in pins.DOMAIN_TABLES.items():
            with self.subTest(table=f'{file}:{var}'):
                self.assertEqual(list(pins.table(file, var)), [n + '.py' for n in pins.modules(holder, listing)])
                self.assertIn('random_power.py', pins.table(file, var))
                self.assertEqual(len(pins.table(file, var)), pins.PIN_COUNTS[(file, var)])
        witness = pins.table('engine_source_frame_witness.py', 'SOURCE_PINS')
        self.assertIn('random_power.py', witness)
        self.assertEqual(list(witness), sorted(witness))
        self.assertEqual(len(witness), pins.PIN_COUNTS[('engine_source_frame_witness.py', 'SOURCE_PINS')])

    def test_the_enrolled_file_is_the_sampler(self):
        """Negative control on what is pinned: the constants and the sampler are defined in random_power.py, and
        formula_moves.py only re-exports them, so pinning formula_moves.py alone would not cover them."""
        tree = ast.parse((ROOT / 'gpu_engine' / 'random_power.py').read_text(encoding='utf-8'))
        defined = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)} | {
            t.id for n in tree.body if isinstance(n, ast.Assign) for t in n.targets if isinstance(t, ast.Name)}
        self.assertTrue({'random_power_chance', 'RANDOM_POWER_BOUND', 'RANDOM_POWER_SALT'} <= defined, defined)
        formula = ast.parse((ROOT / 'gpu_engine' / 'formula_moves.py').read_text(encoding='utf-8'))
        self.assertNotIn('random_power_chance', {n.name for n in formula.body if isinstance(n, ast.FunctionDef)})


class CapsuleWireTests(unittest.TestCase):
    """W03b verdict section 3, first qualification, and why the queued-reader refusal is KEPT (W03b's
    SAVED_RANDOM_POWER_QUEUED_PSYWAVE, renamed SAVED_RANDOM_POWER_QUEUED_MOVE by the W15 amendment): the native resume
    wire cannot carry the saved copy. conditioned_future.CAPSULE_FIELDS is that wire's schema, and the Rust boundary
    (rust/pokezero-search/src/conditioned_resume.rs) accepts exactly its fields plus version 1 / schema. When both sides
    carry random_power_draws, this test fails and the refusal must be retired with it (source-level, no JAX, no build)."""
    def test_the_wire_has_no_saved_random_power_and_the_refusal_stays(self):
        tree = ast.parse((ROOT / 'gpu_engine' / 'conditioned_future.py').read_text(encoding='utf-8'))
        fields = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'CAPSULE_FIELDS' for t in n.targets))
        self.assertNotIn('random_power_draws', fields)
        self.assertEqual(len(fields), 13)
        rust = (ROOT / 'rust' / 'pokezero-search' / 'src' / 'conditioned_resume.rs').read_text(encoding='utf-8')
        self.assertIn('const FIELDS: [&str; 15] = [', rust)      # the 13 capsule fields + version + schema
        self.assertNotIn('random_power', rust)
        self.assertIn('value["version"] != json!(1)', rust)
        law = (ROOT / 'gpu_engine' / 'conditional_law.py').read_text(encoding='utf-8')
        self.assertIn('refuse("SAVED_RANDOM_POWER_QUEUED_MOVE"', law)
        # The W15 amendment's rename leaves no refusal under the old code (no compatibility alias).
        self.assertNotIn('refuse("SAVED_RANDOM_POWER_QUEUED_PSYWAVE"', law)

    def test_the_saved_copy_is_still_bound_in_identity(self):
        """The JAX-side binding stays complete: the saved copy is validated in _check_binding, in the native input's
        construction and in every suspended key (the third and fifth call sites below)."""
        source = (ROOT / 'gpu_engine' / 'conditioned_future.py').read_text(encoding='utf-8')
        self.assertEqual(source.count('_saved_random_power(dict(value.raw_jax))'), 1)      # _check_binding
        self.assertIn('resumed_random_power if dict(carry)["pending_residual"] else (0, 0)', source)
        self.assertIn('SAVED_RANDOM_POWER: saved_random_power', source)


class SleepTalkControlTests(unittest.TestCase):
    """W03b verdict TOP 7: Sleep Talk stays eligible to call Psywave, conditioned on these controls (source / table level;
    nothing compiled, no JAX). The engine's numerical dispatch replaces the executing move with the called one
    (transition.py: move=jnp.where(sleep_usable,called,move)) BEFORE Psywave's row, level and draw are read; Pressure
    charges the called move's extra PP to Sleep Talk's slot (data/mods/gen3/scripts.ts:196-210). Simulator: Gen 3 Sleep
    Talk calls this.actions.useMove(randomMove.move, pokemon) (data/mods/gen3/moves.ts:557-578, flags nosleeptalk / charge
    excluded :565), and useMoveInner sets activeMove / activePokemon to the called move and the sleeping user
    (data/mods/gen3/scripts.ts:161; sim/battle.ts:385-388), so Psywave's damageCallback reads the user's level and the
    adapter's seat(this) is the user's side."""
    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')
        cls.tree = ast.parse(cls.source)

    def assigns(self, name):
        return sorted((n for n in ast.walk(self.tree) if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)), key=lambda n:n.lineno)

    def segment(self, node):
        return ''.join(ast.get_source_segment(self.source, node).split())

    def test_the_called_move_is_the_executing_move_when_psywave_is_read(self):
        moves = self.assigns('move')
        # Gen 3 batch W06 (M03.R4) adds exactly one third assignment, named separately: an opposing-source Bide release
        # enters tryMoveHit from inside BeforeMove as the Bide move. It is a pure select on _w06_release, whose lanes already
        # had acts cleared by Bide's BeforeMove stop, so no lane where the Sleep Talk dispatch executes is changed by it.
        w06_release = 'move=jnp.where(_w06_release,_w06_bide_move,move)'
        self.assertEqual([self.segment(n) for n in moves],
                         ['move=moves[rows,side]', 'move=jnp.where(sleep_usable,called,move)', w06_release])
        dispatch, release = moves[1], moves[2]
        row, = self.assigns('_w03b_psywave')
        hit, = self.assigns('_w03b_psywave_hit')
        self.assertEqual(self.segment(row), '_w03b_psywave=table.formula_moves.psywave[move]')
        # Order: the Sleep Talk dispatch, then (W06) the release select, then Psywave's row, then its damage; no other
        # reassignment of `move` after the dispatch.
        self.assertLess(dispatch.lineno, release.lineno)
        self.assertLess(release.lineno, row.lineno)
        self.assertLess(row.lineno, hit.lineno)
        self.assertFalse(any(dispatch.lineno < n.lineno <= hit.lineno for n in moves if n is not release and n is not dispatch))
        self.assertTrue(any(self.segment(n) == 'acts&=~_w06_bide_stop' for n in ast.walk(self.tree)
                            if isinstance(n, ast.AugAssign) and n.lineno < dispatch.lineno))
        # The called move comes from the executing user's own active moves and its own Sleep Talk draw.
        called, = [n for n in ast.walk(self.tree) if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Tuple) and [getattr(e, 'id', None) for e in t.elts] == ['called', 'usable']
                           for t in n.targets)]
        self.assertEqual(self.segment(called), 'called,usable=talking.choose(table.sleep_talk,_active(work.moves,work,side),'
                                               '_active(work.pp,work,side),sleep_talk_draws[rows,side])')
        self.assertLess(called.lineno, dispatch.lineno)

    def test_proper_level_and_the_acting_seats_draw_on_both_sides(self):
        """The executing user's level (_active(work.level, work, side)) and the acting seat's random_power column
        (random_power_draws[rows, side]); `side` is the acting seat of the two-iteration action loop
        (for order in range(2): side = jnp.where(order == 0, first, 1 - first)), so both seats run the same line.
        Negative controls: neither the foe's level nor the foe's column is read."""
        hit, = self.assigns('_w03b_psywave_hit')
        text = self.segment(hit)
        self.assertEqual(text, '_w03b_psywave_hit=formula_rules.psywave_exact(_active(work.level,work,side),'
                               'random_power_draws[rows,side])')
        self.assertNotIn('foe', text)
        loops = [n for n in ast.walk(self.tree) if isinstance(n, ast.For) and isinstance(n.target, ast.Name)
                 and n.target.id == 'order' and n.lineno < hit.lineno <= n.end_lineno]
        self.assertEqual(len(loops), 1, 'Psywave must be read inside the one per-seat action loop')
        seats = [self.segment(n) for n in loops[0].body if isinstance(n, ast.Assign)
                 and any(isinstance(t, ast.Name) and t.id == 'side' for t in n.targets)]
        self.assertEqual(seats, ['side=jnp.where(order==0,first,1-first)'])
        # The resumed step's draw is the saved copy (both seats' columns), never another axis.
        self.assertIn('random_power_draws=jnp.where(resuming[:,None],state.random_power_draws,random_power_draws)',
                      self.source.replace(' ', ''))

    def test_pressure_charges_the_called_psywave_to_sleep_talk(self):
        """Pressure: Psywave targets the foe (not in pressure.NON_FOE_MOVES), so a Sleep-Talk-called Psywave into a living
        Pressure foe costs Sleep Talk's slot one extra PP; the cost is computed on the CALLED move after the dispatch."""
        pressure = ast.parse((ROOT / 'gpu_engine' / 'pressure.py').read_text(encoding='utf-8'))
        node = next(n for n in pressure.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'NON_FOE_MOVES' for t in n.targets))
        non_foe = set(node.value.args[0].func.value.value.split())    # frozenset("""...""".split())
        self.assertNotIn('psywave', non_foe)
        self.assertIn('sleeptalk', non_foe)                       # control: the caller itself is not foe-targeting
        extra, = self.assigns('called_extra')
        self.assertEqual(self.segment(extra), 'called_extra=pp_cost.cost(table.pressure,move,_active(work.types,work,side),'
                                              '_active(work.ability,work,foe),_active(work.hp,work,foe))-1')
        # After the Sleep Talk dispatch (the CALLED move). Gen 3 batch W06 adds one later assignment, the Bide release select
        # (moves[2], named separately): it comes after this charge, and its lanes are not charged here (acts was cleared by
        # Bide's BeforeMove stop, so acts & sleep_usable is false on them; a release pays no PP).
        moves = self.assigns('move')
        dispatch, release = moves[1], moves[2]
        self.assertEqual(self.segment(dispatch), 'move=jnp.where(sleep_usable,called,move)')
        self.assertEqual(self.segment(release), 'move=jnp.where(_w06_release,_w06_bide_move,move)')
        self.assertGreater(extra.lineno, dispatch.lineno)
        self.assertGreater(release.lineno, extra.lineno)
        caller, = self.assigns('caller_pp')
        self.assertEqual(self.segment(caller), 'caller_pp=work.pp[rows,side,active,chosen_slot]')
        # The W03b charge, unchanged except for one named W06 term (M03.R3: no PP while getLockedMove() is set), inserted
        # between ~charge_locked and ~struggle exactly as at the selected move's own PP write.
        w06_term = '~_w06_exempt&'
        self.assertIn('jnp.where(acts&sleep_usable&~charge_locked&' + w06_term + '~struggle[rows,side],'
                      'jnp.maximum(0,caller_pp-called_extra),caller_pp)', self.source.replace(' ', '').replace('\n', ''))

    def test_psywave_is_callable_by_sleep_talk(self):
        """Table level: Psywave's row carries neither nosleeptalk nor charge (the Gen 3 Sleep Talk exclusions, which
        sleep_talk.from_metadata restates), so it is a callable slot; the planners' closure adds callable slots."""
        row = next(r for r in transition_metadata()['moves'] if r and r.get('id') == 'psywave')
        flags = row.get('flags', {})
        self.assertFalse(flags.get('nosleeptalk') or flags.get('charge'), flags)
        rule = (ROOT / 'gpu_engine' / 'sleep_talk.py').read_text(encoding='utf-8')
        self.assertIn('and not flags.get("nosleeptalk") and not flags.get("charge"))', rule)
        for name in ('chance_consumers.py', 'phase_d_chance.py'):
            with self.subTest(planner=name):
                text = (ROOT / 'gpu_engine' / name).read_text(encoding='utf-8')
                self.assertIn('if _at(t, "sleep_talk", "callable", move))', text)

    def test_planner_predicate_on_both_seats_through_sleep_talk(self):
        """Planner, host table: a closed set that holds Sleep Talk (id 4) and its callable Psywave (id 2) declares the
        acting seat's random_power axis, for seat 0 and for seat 1; the other seat stays undeclared."""
        from gpu_engine import chance_consumers, phase_d_chance
        t = {'formula_moves': {'psywave': [False, False, True, False, False]}}
        for planner in (chance_consumers, phase_d_chance):
            with self.subTest(planner=planner.__name__):
                self.assertEqual(planner._random_power_seats(t, [{4, 2}, {1}]), (True, False))
                self.assertEqual(planner._random_power_seats(t, [{1}, {4, 2}]), (False, True))
                self.assertEqual(planner._random_power_seats(t, [{4}, {4}]), (False, False))   # closure missing

    def test_adapter_reads_the_users_seat_whoever_called_psywave(self):
        """Adapter: seat(this) is the active Pokemon's side, the Psywave branch keys on the ACTIVE move (the called one
        under Sleep Talk) and reads only random_power[s]; it supplies r alone, so the level is the simulator's own
        pokemon.level (the user). Negative control: the branch reads no sleep_talk column and names no foe."""
        source = (ROOT / 'gpu_engine' / 'chance_hooks.cjs').read_text(encoding='utf-8')
        self.assertIn('const seat=b=>b.activePokemon?.side?.n;', source)
        start = source.index("if(m===PSYWAVE_MIN&&n===PSYWAVE_MIN+PSYWAVE_SPAN&&this.activeMove?.id==='psywave'")
        branch = source[start:source.index('}', source.index("take(c,'random_power',s,", start))]
        self.assertIn("take(c,'random_power',s,c.random_power[s])", branch)
        for absent in ('sleep_talk', 'level', '1-s', 'foe'):
            self.assertNotIn(absent, branch)


class StepSourceTests(unittest.TestCase):
    """The ChanceInputs field and the saved copy on transition.py's code (no JAX)."""
    @classmethod
    def setUpClass(cls):
        cls.tree = ast.parse((ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8'))

    def test_random_power_is_appended_after_the_pre_w03b_prefix_with_default_none(self):
        """W03b appended random_power directly after the fixed pre-W03b eight-field prefix (so positional six-field
        constructors still work); the wave-1 integration later appended W13's residual_ties after it. The check is
        positional against those fixed generations, not "random_power is last"."""
        chance = next(n for n in ast.walk(self.tree) if isinstance(n, ast.ClassDef) and n.name == 'ChanceInputs')
        fields = [s for s in chance.body if isinstance(s, ast.AnnAssign)]
        names = [f.target.id for f in fields]
        k = len(PRE_W03B_CHANCE_FIELDS)
        self.assertEqual(tuple(names[:k]), PRE_W03B_CHANCE_FIELDS)
        self.assertEqual(tuple(names[k:k + 1]), W03B_CHANCE_FIELDS)
        self.assertEqual(names.count('random_power'), 1)
        rp = fields[k]
        self.assertIsInstance(rp.value, ast.Constant);self.assertIsNone(rp.value.value)
        # The next fixed generation (W13, bound at the wave-1 integration) follows W03b's field, never precedes it.
        self.assertEqual(tuple(names[k + 1:k + 2]), W13_CHANCE_FIELDS)
        # Omission negatives: the pre-W03b prefix does not carry the stream, and the W03b layout is not the pre-W03b one.
        self.assertNotIn('random_power', PRE_W03B_CHANCE_FIELDS)
        self.assertNotEqual(tuple(names[:k + 1]), PRE_W03B_CHANCE_FIELDS)

    def test_the_stream_is_the_registered_one(self):
        from gpu_engine import formula_moves, random_power
        self.assertEqual((random_power.RANDOM_POWER_BOUND, random_power.RANDOM_POWER_SALT),
                         (RANDOM_POWER_BOUND, RANDOM_POWER_SALT))
        self.assertIs(formula_moves.random_power_chance, random_power.random_power_chance)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TableRowTests(W03bHarness, unittest.TestCase):
    def test_psywave_row(self):
        f = self.table.formula_moves
        self.assertEqual(np.asarray(f.psywave).tolist(), [n == 'psywave' for n in MOVES])
        self.assertEqual(int(np.asarray(self.table.accuracy)[PSYWAVE]), 80)
        self.assertFalse(bool(np.asarray(self.table.always_hit)[PSYWAVE]))
        self.assertEqual(int(np.asarray(self.table.power)[PSYWAVE]), 0)
        self.assertEqual(int(np.asarray(self.table.type)[PSYWAVE]), PSYCHIC)
        self.assertFalse(bool(np.asarray(self.table.physical)[PSYWAVE]))
        self.assertTrue(bool(np.asarray(self.table.effects.protectable)[PSYWAVE]))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DamageTests(W03bHarness, unittest.TestCase):
    def test_callback_damage_from_the_users_level_and_its_own_draw(self):
        """Side 0 (level L, its bench at 100) Psywaves side 1 (320 HP) with random_power v:
        0 L100 v0 -> r50 50; 1 L100 v100 -> r150 150; 2 L100 v101 -> r50 50 (v % 101); 3 L100 v30299 (the last value
        below the bound) -> r150 150; 4 L50 v1 -> r51 25; 5 L1 v0 -> 0.5 floored to 0, minimum 1; 6 L37 v57 -> r107 39;
        7 L1 v100 -> 1.5 -> 1, with the TARGET at level 1 (the target's level is not read)."""
        users = [100, 100, 100, 100, 50, 1, 37, 1]
        draws = [0, 100, 101, 30299, 1, 0, 57, 100]
        want = [50, 150, 50, 150, 25, 1, 39, 1]
        self.assertEqual([psywave(u, v) for u, v in zip(users, draws)], want)
        lanes = [(PSYWAVE, level(user=u, target=1 if i == 7 else None)) for i, u in enumerate(users)]
        s = self.play(self.build(lanes), self.chance(N, power=draws))
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320 - w for w in want])
        self.assertEqual(np.asarray(s.pp)[:, 0, 0, 0].tolist(), [9] * N)

    def test_side_ones_column_is_not_read_by_side_zero(self):
        """The acting side reads its own column: side 1's column differs, side 0's damage does not."""
        import jax.numpy as j
        lanes = [(PSYWAVE, {})] * N
        state = self.build(lanes)
        a = np.zeros((N, 2), np.int32);a[:, 0] = 100
        b = a.copy();b[:, 1] = np.arange(N) * 1000
        sa = self.play(state, self.chance(N)._replace(random_power=j.asarray(a)))
        sb = self.play(state, self.chance(N)._replace(random_power=j.asarray(b)))
        self.assertEqual(self.at(sa, 'hp', 1).tolist(), [170] * N)
        np.testing.assert_array_equal(np.asarray(sa.hp), np.asarray(sb.hp))

    def test_immunity_wonder_guard_protect_and_accuracy(self):
        """0 a Dark target is immune (Psychic on Dark, sim/battle-actions.ts:1660-1662); 1 Wonder Guard on a Normal
        target blocks (Psychic is neutral); 2 Protect; 3 roll 79 hits and 4 roll 80 misses (accuracy 80 at the declared
        threshold); 5 a Dark target behind a Substitute keeps it; 6 a miss behind a Substitute keeps it; 7 Tackle into
        Wonder Guard (control)."""
        threshold = self.m.accuracy_count(80, 0, 0)
        self.assertEqual(threshold, 80)
        lanes = [(PSYWAVE, DARKNESS), (PSYWAVE, WONDER), (PSYWAVE, PROTECTS), (PSYWAVE, {}), (PSYWAVE, {}),
                 (PSYWAVE, merge(DARKNESS, SUB(80))), (PSYWAVE, SUB(80)), (TACKLE, WONDER)]
        s = self.play(self.build(lanes), self.chance(N, accuracy=[0, 0, 0, 79, 80, 0, 80, 0], power=100))
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320, 320, 320, 170, 320, 320, 320, 320])
        self.assertEqual(self.at(s, 'substitute_hp', 1).tolist(), [0, 0, 0, 0, 0, 80, 80, 0])

    def test_accuracy_partitions_at_the_declared_threshold(self):
        s = self.play(self.build([(PSYWAVE, {})] * 100), self.chance(100, accuracy=list(range(100)), power=0))
        self.assertEqual((self.at(s, 'hp', 1) < 320).tolist(), [r < 80 for r in range(100)])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SubstituteTruncateTests(W03bHarness, unittest.TestCase):
    def test_truncate_rule(self):
        """X23 against an 80-HP Substitute (the holder keeps 320 in every lane: no spillover):
        0 L50 v1: floor(25.5) = 25 -> 55; 1 L1 v0: floor(0.5) = 0, NO minimum of 1 -> the Substitute keeps 80 (a
        successful absorbed hit that changes nothing); 2 L1 v100: floor(1.5) = 1 -> 79; 3 L100 v100: 150 breaks it, 0
        left and nothing spills; 4 L100 v0 on a 50-HP Substitute: exactly 50 breaks it; 5 L3 v16: floor(1.98) = 1 -> 79;
        6 L1 v50: floor(1.0) = 1 -> 79; 7 control without a Substitute, L1 v0: the minimum 1 applies to the Pokemon."""
        cases = [(50, 1, 80), (1, 0, 80), (1, 100, 80), (100, 100, 80), (100, 0, 50), (3, 16, 80), (1, 50, 80)]
        self.assertEqual([psywave_substitute(*c) for c in cases], [25, 0, 1, 80, 50, 1, 1])
        lanes = [(PSYWAVE, merge(level(user=u), SUB(h))) for u, _, h in cases] + [(PSYWAVE, level(user=1))]
        s = self.play(self.build(lanes), self.chance(N, power=[v for _, v, _ in cases] + [0]))
        self.assertEqual(self.at(s, 'substitute_hp', 1).tolist(), [55, 80, 79, 0, 0, 79, 79, 0])
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320] * 7 + [319])

    def test_certified_minimum_against_a_substitute_is_floor_level_over_two(self):
        """The lowest roll (r = 50, v = 0) removes floor(level / 2) from a large Substitute, 0 at level 1."""
        levels = [1, 2, 3, 37, 50, 51, 99, 100]
        self.assertEqual([psywave_substitute(L, 0, 200) for L in levels], [L // 2 for L in levels])
        lanes = [(PSYWAVE, merge(level(user=L), SUB(200))) for L in levels]
        s = self.play(self.build(lanes), self.chance(N, power=0))
        self.assertEqual(self.at(s, 'substitute_hp', 1).tolist(), [200 - L // 2 for L in levels])
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320] * N)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ChanceReadTests(W03bHarness, unittest.TestCase):
    def test_psywave_reads_neither_the_crit_nor_the_damage_roll(self):
        """The same Psywave lanes under different crit / damage-roll columns are bitwise the same state, except the saved
        INPUT draws on the one lane a KO pauses (checked against the inputs, as in tests/test_gpu_engine_gen3_w03.py)."""
        lanes = [(PSYWAVE, {}), (PSYWAVE, level(user=50)), (PSYWAVE, SUB(80)), (PSYWAVE, hp(target=1)),
                 (PSYWAVE, level(user=1)), (PSYWAVE, merge(level(user=1), SUB(80))), (PSYWAVE, DARKNESS),
                 (PSYWAVE, level(user=37))]
        draws = [100, 1, 0, 5, 0, 0, 100, 57]
        state = self.build(lanes)
        base_chance = self.chance(N, crit=15, roll=15, power=draws)
        base = self.play(state, base_chance)
        paused = np.asarray(base.pending_residual)
        self.assertEqual(paused.tolist(), [False, False, False, True, False, False, False, False])
        for crit, roll in ((0, 0), (0, 15), (15, 0), (7, 9)):
            chance = self.chance(N, crit=crit, roll=roll, power=draws)
            other = self.play(state, chance)
            for field in base._fields:
                if field == 'residual_draws':
                    continue
                with self.subTest(crit=crit, roll=roll, field=field):
                    np.testing.assert_array_equal(np.asarray(getattr(base, field)), np.asarray(getattr(other, field)))
            for out, inputs in ((base, base_chance), (other, chance)):
                np.testing.assert_array_equal(np.asarray(out.residual_draws),
                                              np.where(paused[:, None, None], np.asarray(inputs.draws), 0))

    def test_the_draw_changes_psywave_and_nothing_else(self):
        """Negative control: a different random_power column changes Psywave's damage; Tackle, Endeavor and Splash lanes
        are bitwise the same state under any random_power (no lane pauses, so the saved copy stays 0)."""
        import jax.numpy as j
        psy = self.build([(PSYWAVE, {})] * N)
        a = self.at(self.play(psy, self.chance(N, power=0)), 'hp', 1)
        b = self.at(self.play(psy, self.chance(N, power=100)), 'hp', 1)
        self.assertEqual((a.tolist(), b.tolist()), ([270] * N, [170] * N))
        others = self.build([(TACKLE, {}), (ENDEAVOR, hp(100, 320)), (SPLASH, {}), (TACKLE, SUB(30))] * 2)
        x = self.play(others, self.chance(N, power=0))
        y = self.play(others, self.chance(N)._replace(random_power=j.asarray(
            np.arange(2 * N, dtype=np.int32).reshape(N, 2) * 1777 % RANDOM_POWER_BOUND)))
        self.assertFalse(np.asarray(x.pending_residual).any())
        for field in x._fields:
            with self.subTest(field=field):
                np.testing.assert_array_equal(np.asarray(getattr(x, field)), np.asarray(getattr(y, field)))
        np.testing.assert_array_equal(np.asarray(x.random_power_draws), np.zeros((N, 2), np.int32))

    def test_a_caller_without_the_stream_gets_the_sampled_one(self):
        """ChanceInputs.random_power None: the step draws formula_moves.random_power_chance from its split keys, the value
        sample_chance_inputs would supply, in [0, 30300)."""
        import jax
        import jax.numpy as j
        from gpu_engine import formula_moves
        state = self.build([(PSYWAVE, {})] * N)
        keys = jax.vmap(lambda key:jax.random.split(key, 2))(state.keys)[:, 1]
        sampled = np.asarray(formula_moves.random_power_chance(keys))
        self.assertEqual(sampled.shape, (N, 2))
        self.assertTrue(((sampled >= 0) & (sampled < RANDOM_POWER_BOUND)).all())
        full = self.t.sample_chance_inputs(state)
        np.testing.assert_array_equal(np.asarray(full.random_power), sampled)
        # The step with random_power None equals the step given that sampled value explicitly.
        explicit = self.chance(N)._replace(random_power=j.asarray(sampled))
        implicit = self.chance(N)._replace(random_power=None)
        a, b = self.play(state, explicit), self.play(state, implicit)
        np.testing.assert_array_equal(np.asarray(a.hp), np.asarray(b.hp))
        self.assertEqual(self.at(a, 'hp', 1).tolist(), [320 - psywave(100, int(v)) for v in sampled[:, 0]])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SuspendedReplayTests(W03bHarness, unittest.TestCase):
    """X10 / g01_multi_hit.md 3.3: the one saved suspended-turn copy. Lanes 0-3: side 0 (faster) uses Baton Pass, side
    1's Psywave (level 40) stays queued, the turn pauses; side 0 passes to bench slot 1 (action 4) and the resuming step
    runs the queued Psywave into the entrant. Lane 4 (control): side 0 Splash, no pause."""
    LANES = [(BATONPASS, {'moves': [((1, 0, 0), PSYWAVE)], 'level': [((1, 0), 40)]})] * 4 \
        + [(SPLASH, {'moves': [((1, 0, 0), PSYWAVE)], 'level': [((1, 0), 40)]})]
    A = np.asarray([[0, 0], [0, 100], [0, 57], [0, 30299], [0, 7]], np.int32)
    B = np.asarray([[0, 100], [0, 0], [0, 3], [0, 1], [0, 9]], np.int32)

    def pause(self):
        import jax.numpy as j
        chance = self.chance(5)._replace(random_power=j.asarray(self.A))
        return self.play(self.build(self.LANES), chance)

    def test_the_saved_copy_is_the_input_on_paused_lanes_only(self):
        paused = self.pause()
        self.assertEqual(np.asarray(paused.pending_residual).tolist(), [True] * 4 + [False])
        self.assertEqual(np.asarray(paused.random_power_draws).dtype, np.int32)
        np.testing.assert_array_equal(np.asarray(paused.random_power_draws),
                                      np.where(np.asarray([True] * 4 + [False])[:, None], self.A, 0))
        # The control lane's Psywave already ran on the first step: 40 * 57 // 100 = 22.
        self.assertEqual(self.at(paused, 'hp', 0)[4], 320 - psywave(40, 7))

    def test_the_resumed_psywave_reads_the_saved_copy_not_the_fresh_draw(self):
        import jax.numpy as j
        paused = self.pause()
        actions = [[4, 0]] * 4 + [[0, 0]]
        fresh = self.chance(5)._replace(random_power=j.asarray(self.B))
        resumed = self.play(paused, fresh, actions=actions)
        self.assertFalse(np.asarray(resumed.pending_residual).any())
        self.assertEqual(np.asarray(resumed.active)[:4, 0].tolist(), [1] * 4)
        want = [320 - psywave(40, int(v)) for v in self.A[:4, 1]]
        self.assertEqual(want, [300, 260, 278, 260])
        self.assertEqual(np.asarray(resumed.hp)[:4, 0, 1].tolist(), want)
        # Negative control: replacing the saved copy with B (fresh input A) makes the queued Psywave follow B.
        swapped = self.play(paused._replace(random_power_draws=j.asarray(np.where(
            np.asarray([True] * 4 + [False])[:, None], self.B, 0))), self.chance(5)._replace(random_power=j.asarray(self.A)),
            actions=actions)
        self.assertEqual(np.asarray(swapped.hp)[:4, 0, 1].tolist(), [320 - psywave(40, int(v)) for v in self.B[:4, 1]])
        self.assertEqual(np.asarray(resumed.random_power_draws).tolist(), [[0, 0]] * 5)


class StateLayoutTests(unittest.TestCase):
    """The saved copy's state field and its future_state policy (no JAX for the policy tables)."""
    def test_state_field_and_policy(self):
        tree = ast.parse((ROOT / 'gpu_engine' / 'state.py').read_text(encoding='utf-8'))
        state = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == 'BattleState')
        fields = [s.target.id for s in state.body if isinstance(s, ast.AnnAssign)]
        # Fixed generations, not "last": W03b's copy follows W04's four counters (the complete W04 layout's tail) and
        # precedes W13's saved residual_ties copy, appended later by the wave-1 integration. The complete pre-W04
        # prefix itself is pinned in tests/test_gpu_engine_gen3_w04_storage.py (PRE_W04_ORDER).
        self.assertEqual(fields.count('random_power_draws'), 1)
        i = fields.index('random_power_draws')
        self.assertEqual(fields[i - 4:i], ['reflect_counter', 'light_screen_counter', 'safeguard_counter', 'mist_counter'])
        self.assertEqual(tuple(fields[i + 1:i + 2]), W13_SUSPENSION_FIELDS)
        source = (ROOT / 'gpu_engine' / 'future_state.py').read_text(encoding='utf-8')
        self.assertIn('RANDOM_POWER_FIELD = "random_power_draws"', source)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_future_state_classifies_the_field(self):
        from gpu_engine import future_state
        self.assertEqual(future_state.RANDOM_POWER_FIELD, 'random_power_draws')
        self.assertIn('random_power', future_state.FIELD_POLICY['random_power_draws'])
        self.assertIn('random_power', future_state.NATIVE_PATHS['random_power_draws'][0])


class PlannerPredicateTests(unittest.TestCase):
    """The planners' per-seat Psywave predicate and conditional_law's suspended-root predicates on host tables (no pins)."""
    def test_selected_closure_predicate_is_per_seat(self):
        from gpu_engine import chance_consumers, phase_d_chance
        from gpu_engine.finite_law import Observation
        t = {'formula_moves': {'psywave': [False, False, True, False]}}
        for planner in (chance_consumers, phase_d_chance):
            with self.subTest(planner=planner.__name__):
                self.assertEqual(planner._random_power_seats(t, [{2}, set()]), (True, False))
                self.assertEqual(planner._random_power_seats(t, [{1}, {3, 2}]), (False, True))
                self.assertEqual(planner._random_power_seats(t, [{2, 1}, {2}]), (True, True))
                self.assertEqual(planner._random_power_seats(t, [{1, 3}, {0}]), (False, False))
                # Wrong-seat mutant (negative control): a seat's own Psywave never marks the other seat.
                self.assertNotEqual(planner._random_power_seats(t, [{2}, set()]), (False, True))
                self.assertEqual(planner._random_power_seats({}, [{2}, {2}]), (False, False))
                self.assertEqual(planner._random_power_seats({'formula_moves': {}}, [{2}, set()]), (False, False))
                self.assertTrue(planner._random_power_reachable(t, [set(), {2}]))
                self.assertFalse(planner._random_power_reachable(t, [{1}, {3}]))
                self.assertEqual(planner.RANDOM_POWER_OBSERVATION, Observation('modulo', 101))
                # The W03b refusal is retired from both planners.
                self.assertFalse(hasattr(planner, '_RANDOM_POWER_REFUSAL'))
                source = Path(planner.__file__).read_text(encoding='utf-8')
                self.assertNotIn('RANDOM_POWER_COORDINATE_UNREGISTERED', source)

    def test_the_predicate_needs_the_closed_set(self):
        """Missing-Sleep-Talk-closure negative control: before the closure adds the callable slots, a seat choosing Sleep
        Talk (id 4) with Psywave (id 2) in another slot is NOT marked; with the callable slot added it is. The planners
        compute the predicate after their monotone closure (plan_for_state), which PlannerDeclarationTests exercises."""
        from gpu_engine import chance_consumers, phase_d_chance
        t = {'formula_moves': {'psywave': [False, False, True, False, False]}}
        for planner in (chance_consumers, phase_d_chance):
            with self.subTest(planner=planner.__name__):
                self.assertEqual(planner._random_power_seats(t, [{4}, set()]), (False, False))
                self.assertEqual(planner._random_power_seats(t, [{4, 2}, set()]), (True, False))
                source = Path(planner.__file__).read_text(encoding='utf-8')
                closure_end = source.index('changed = before != tuple(tuple(sorted(x)) for x in selected)')
                predicate = source.index('random_power_seats = _random_power_seats(t, selected)')
                self.assertGreater(predicate, closure_end)

    def test_suspended_root_predicates(self):
        from gpu_engine import conditional_law
        party = lambda move:[[move, 0, 0, 0]] + [[1, 0, 0, 0]] * 5
        t = {'formula_moves': {'psywave': [False, False, True]}}
        self.assertTrue(conditional_law._saved_random_power_reachable(t, {'moves': [party(1), party(2)]}))
        self.assertFalse(conditional_law._saved_random_power_reachable(t, {'moves': [party(1), party(1)]}))
        self.assertFalse(conditional_law._saved_random_power_reachable({}, {'moves': [party(2), party(2)]}))
        queued = lambda actor, active, moves:{'queued_actor': actor, 'active': active, 'moves': moves}
        bench = [[1, 0, 0, 0]] * 2 + [[1, 1, 1, 2]] + [[1, 0, 0, 0]] * 3     # Psywave on party member 2, slot 3
        # The queued actor's active knows Psywave: refused (SAVED_RANDOM_POWER_QUEUED_MOVE; W03b's ..._QUEUED_PSYWAVE).
        self.assertTrue(conditional_law._queued_random_power_reachable(t, queued(1, [0, 2], [party(1), bench])))
        # Negative controls: no queued actor (a replacement chain), the Psywave on the replacing side (wrong seat), on
        # a bench member of the queued side, or a table without formula_moves.
        self.assertFalse(conditional_law._queued_random_power_reachable(t, queued(-1, [0, 2], [party(1), bench])))
        self.assertFalse(conditional_law._queued_random_power_reachable(t, queued(0, [0, 2], [party(1), bench])))
        self.assertFalse(conditional_law._queued_random_power_reachable(t, queued(1, [0, 0], [party(1), bench])))
        self.assertFalse(conditional_law._queued_random_power_reachable({}, queued(1, [0, 2], [party(1), bench])))

    def test_saved_random_power_unbound_is_retired(self):
        source = (ROOT / 'gpu_engine' / 'conditional_law.py').read_text(encoding='utf-8')
        self.assertNotIn('refuse("SAVED_RANDOM_POWER_UNBOUND"', source)
        self.assertIn('refuse("SAVED_RANDOM_POWER_QUEUED_MOVE"', source)
        self.assertNotIn('refuse("SAVED_RANDOM_POWER_QUEUED_PSYWAVE"', source)


class AxisLawTests(unittest.TestCase):
    """finite_law's random_power axes and the exactness of the 101-cell partition (no pins, no JAX)."""
    def test_coordinates_are_appended_after_the_pre_w03b_prefix_with_the_registered_bound(self):
        """The pair sits at its fixed position: directly after the complete pre-W03b coordinate list (every earlier
        coordinate keeps its position), and directly before W13's residual_ties generation (appended later by the
        wave-1 integration). Not "the last two coordinates of today's tree"."""
        from gpu_engine import finite_law
        k = len(PRE_W03B_COORDINATES)
        self.assertEqual(finite_law.COORDINATES[:k], PRE_W03B_COORDINATES)
        self.assertEqual(finite_law.COORDINATES[k:k + 2], W03B_COORDINATES)
        self.assertEqual(finite_law.COORDINATES[k + 2:k + 2 + len(W13_COORDINATES)], W13_COORDINATES)
        self.assertEqual(finite_law.RANDOM_POWER_COORDINATES, ('random_power.0', 'random_power.1'))
        self.assertEqual((finite_law.RANDOM_POWER_BOUND, finite_law.PSYWAVE_MODULUS), (30300, 101))
        # Every earlier coordinate keeps its position: shed_skin stays just before the new pair.
        self.assertEqual(finite_law.COORDINATES[k - 2:k], (('shed_skin.0', 100), ('shed_skin.1', 100)))
        # Omission negatives: the pre-W03b list has no random_power axis, and each name occurs exactly once.
        self.assertFalse(any(name.startswith('random_power.') for name, _ in PRE_W03B_COORDINATES))
        names = [name for name, _ in finite_law.COORDINATES]
        for name, _ in W03B_COORDINATES:
            self.assertEqual(names.count(name), 1, name)

    def test_the_bound_matches_the_stream(self):
        from gpu_engine import finite_law, formula_moves, random_power
        self.assertEqual(finite_law.RANDOM_POWER_BOUND, random_power.RANDOM_POWER_BOUND)
        self.assertEqual(finite_law.PSYWAVE_MODULUS, formula_moves.PSYWAVE_SPAN)

    def test_psywave_partition_is_exact(self):
        """101 cells of mass 1/101, representatives 0..100, and every member of a cell gives the same r = 50 + v % 101."""
        from fractions import Fraction
        from gpu_engine.finite_law import Observation, partition
        cells = partition(RANDOM_POWER_BOUND, (Observation('modulo', 101),))
        self.assertEqual(len(cells), 101)
        self.assertEqual({c.mass for c in cells}, {Fraction(1, 101)})
        self.assertEqual(sorted(c.representative for c in cells), list(range(101)))
        for cell in cells:
            self.assertEqual({50 + v % 101 for v in cell.members}, {50 + cell.representative})

    def test_wrong_bound_and_wrong_modulus_mutants_are_not_exact(self):
        """Negative controls: a bound 101 does not divide (30000) gives unequal cell masses; modulus 100 merges cells
        whose Psywave percent differs (v = 0 gives 50, v = 100 gives 150)."""
        from gpu_engine.finite_law import Observation, partition
        wrong_bound = partition(30000, (Observation('modulo', 101),))
        self.assertGreater(len({c.mass for c in wrong_bound}), 1)
        wrong_modulus = partition(RANDOM_POWER_BOUND, (Observation('modulo', 100),))
        self.assertTrue(any(len({50 + v % 101 for v in c.members}) > 1 for c in wrong_modulus))

    def test_chance_fields_carry_the_stream(self):
        from gpu_engine.finite_law import COORDINATES, chance_fields
        values = {name: 0 for name, _ in COORDINATES}
        values.update({'random_power.0': 57, 'random_power.1': 30299})
        self.assertEqual(chance_fields(values)['random_power'], [57, 30299])
        del values['random_power.1']
        with self.assertRaisesRegex(ValueError, 'CASE_COORDINATE_MISSING: random_power.1'):
            chance_fields(values)


class SavedCopyBindingTests(unittest.TestCase):
    """conditioned_future binds the saved copy (SAVED_RANDOM_POWER) and the Baton history carries it (no pins)."""
    def test_saved_copy_validation(self):
        from gpu_engine import conditioned_future as c
        self.assertEqual(c.SAVED_RANDOM_POWER, 'random_power_draws')
        self.assertEqual(c._saved_random_power({'pending_residual': False}), (0, 0))
        self.assertEqual(c._saved_random_power({'pending_residual': True, 'random_power_draws': [0, 30299]}), (0, 30299))
        with self.assertRaisesRegex(ValueError, 'MISSING_SAVED_RANDOM_POWER_BLOCK'):
            c._saved_random_power({'pending_residual': True})
        for bad in ([0, 30300], [-1, 0], [0, 0, 0]):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'INVALID_SAVED_RANDOM_POWER_BLOCK'):
                c._saved_random_power({'pending_residual': True, 'random_power_draws': bad})
        # A float leaf is refused earlier, by the shape check _saved_random_power calls before its own type/range check:
        # gpu_engine/future_state.py:312 (_shape, a non-tuple leaf that is not int/bool) raises this ValueError.
        with self.assertRaisesRegex(ValueError, '^JAX state fields must be integral/boolean arrays$'):
            c._saved_random_power({'pending_residual': True, 'random_power_draws': [0.0, 1]})

    def test_the_copy_joins_the_suspended_key(self):
        from types import SimpleNamespace
        from gpu_engine import conditioned_future as c
        # Gen 3 batch W17 (gate G1): a complete key needs both sides' twelve party_order cells in the physical key.
        order = tuple((f'party_order[{side}][{place}]', place) for side in range(2) for place in range(6))
        physical = SimpleNamespace(key=(('hp', 1), *order), certificate=None, raw_jax=(), raw_native=None)
        block, cure = c._NO_BLOCK, (0, 0)
        # The positive reconstructions supply the original bound saved residual bank (W13's required keyword-only
        # saved_residual_ties; here a closed root's eight zero columns) and, since Gen 3 batch W05 (wave-2 refit, design
        # ruling Q3), the original bound saved multihit bank (W05's required keyword-only saved_multihit; a closed root's
        # forty zero cells) and, since Gen 3 batch W06 (CHANGED EXPECTATION), W06's required keyword-only
        # saved_lock_fatigue bank (a closed root's (0, 0)), so only the random_power copy differs. Each negative below also
        # supplies the W06 bank, so it fails for the omission it names.
        fatigue = (0, 0)
        self.assertEqual(c._NO_RESIDUAL_TIES, NO_RESIDUAL_TIES)
        self.assertEqual(c._NO_MULTIHIT, NO_MULTIHIT)
        # Gen 3 batch W08..W27: the required keyword-only banks.
        self.assertEqual(c._NO_DELAYED_ACCURACY, (0, 0))
        self.assertEqual(c._NO_LOCK_FATIGUE, fatigue)
        self.assertEqual(c._NO_ITEM_PICK, (0, 0))
        w21 = dict(saved_quick_claw=-1, saved_held_extra=((0,) * 15,) * 2)
        self.assertEqual(c._NO_HELD_EXTRA, w21['saved_held_extra'])
        self.assertEqual(c._NO_CRIT_THIRD, ((0,) * 6,) * 2)
        self.assertEqual(c._NO_CONVERSION_TYPE, (0, 0))
        self.assertEqual(c._NO_BOUNCE_ACCURACY, (0, 0))
        third = dict(saved_crit_third=c._NO_CRIT_THIRD, last_item=(0, 0), saved_conversion_type=(0, 0),
                     saved_bounce_accuracy=(0, 0))
        a = c._complete_key(physical, (), block, cure, (0, 57), saved_residual_ties=NO_RESIDUAL_TIES,
                            saved_multihit=NO_MULTIHIT, saved_delayed_accuracy=(0, 0), saved_lock_fatigue=fatigue,
                            saved_item_pick=(0, 0), **w21, **third)
        b = c._complete_key(physical, (), block, cure, (0, 58), saved_residual_ties=NO_RESIDUAL_TIES,
                            saved_multihit=NO_MULTIHIT, saved_delayed_accuracy=(0, 0), saved_lock_fatigue=fatigue,
                            saved_item_pick=(0, 0), **w21, **third)
        self.assertNotEqual(a.key, b.key)
        self.assertIn(('saved.random_power_draws[1]', 57), a.key)
        with self.assertRaises(TypeError):     # W19: the item_pick copy is required too
            c._complete_key(physical, (), block, cure, (0, 57), saved_residual_ties=NO_RESIDUAL_TIES,
                            saved_multihit=NO_MULTIHIT, saved_delayed_accuracy=(0, 0), saved_lock_fatigue=fatigue,
                            **w21, **third)
        with self.assertRaisesRegex(ValueError, '^INVALID_SAVED_ITEM_PICK_BLOCK$'):
            c._complete_key(physical, (), block, cure, (0, 57), saved_residual_ties=NO_RESIDUAL_TIES,
                            saved_multihit=NO_MULTIHIT, saved_delayed_accuracy=(0, 0), saved_lock_fatigue=fatigue,
                            saved_item_pick=(0, 60), **w21, **third)
        e = c._complete_key(physical, (), block, cure, (0, 57), saved_residual_ties=NO_RESIDUAL_TIES,
                            saved_multihit=NO_MULTIHIT, saved_delayed_accuracy=(0, 0), saved_lock_fatigue=fatigue,
                            saved_item_pick=(0, 59), **w21, **third)
        self.assertNotEqual(a.key, e.key)
        self.assertIn(('saved.item_pick_draws[1]', 59), e.key)
        with self.assertRaises(TypeError):     # a caller predating the copy fails loudly
            c._complete_key(physical, (), block, cure, **w21, **third)
        with self.assertRaises(TypeError):     # ... even when it supplies all keyword banks
            c._complete_key(physical, (), block, cure, saved_residual_ties=NO_RESIDUAL_TIES, saved_multihit=NO_MULTIHIT,
                            saved_delayed_accuracy=(0, 0), saved_lock_fatigue=fatigue, saved_item_pick=(0, 0), **w21, **third)
        with self.assertRaises(TypeError):     # W26 only: no conversion_type bank
            c._complete_key(physical, (), block, cure, (0, 57), saved_residual_ties=NO_RESIDUAL_TIES,
                            saved_multihit=NO_MULTIHIT, saved_delayed_accuracy=(0, 0), saved_lock_fatigue=fatigue,
                            saved_item_pick=(0, 0), **w21, saved_crit_third=c._NO_CRIT_THIRD, last_item=(0, 0),
                            saved_bounce_accuracy=(0, 0))
        with self.assertRaises(TypeError):     # W27 only: no bounce_accuracy bank
            c._complete_key(physical, (), block, cure, (0, 57), saved_residual_ties=NO_RESIDUAL_TIES,
                            saved_multihit=NO_MULTIHIT, saved_delayed_accuracy=(0, 0), saved_lock_fatigue=fatigue,
                            saved_item_pick=(0, 0), **w21, saved_crit_third=c._NO_CRIT_THIRD, last_item=(0, 0),
                            saved_conversion_type=(0, 0))
        # A caller predating the W13 binding (five positional arguments, no bank) also fails loudly: the bank is
        # keyword-only and has no default, so it is never silently zero.
        with self.assertRaises(TypeError):
            c._complete_key(physical, (), block, cure, (0, 57), **w21, **third)
        with self.assertRaises(TypeError):     # ... also when only the residual bank is missing
            c._complete_key(physical, (), block, cure, (0, 57), saved_multihit=NO_MULTIHIT, saved_delayed_accuracy=(0, 0),
                            saved_lock_fatigue=fatigue, saved_item_pick=(0, 0), **w21, **third)
        with self.assertRaises(TypeError):     # nor can the bank be passed positionally
            c._complete_key(physical, (), block, cure, (0, 57), NO_RESIDUAL_TIES, saved_multihit=NO_MULTIHIT,
                            saved_delayed_accuracy=(0, 0), saved_lock_fatigue=fatigue, saved_item_pick=(0, 0), **w21, **third)
        # Gen 3 batch W05 (design ruling Q3), the independent multihit-only negatives. A caller predating the W05 binding
        # (the K call shape: five positional arguments and the residual bank, no multihit bank) fails loudly: the bank
        # is keyword-only with no default, so it is never silently zero; nor can it be passed positionally.
        with self.assertRaises(TypeError):
            c._complete_key(physical, (), block, cure, (0, 57), saved_residual_ties=NO_RESIDUAL_TIES,
                            saved_delayed_accuracy=(0, 0), saved_lock_fatigue=fatigue, saved_item_pick=(0, 0), **w21, **third)
        with self.assertRaises(TypeError):
            c._complete_key(physical, (), block, cure, (0, 57), NO_RESIDUAL_TIES, NO_MULTIHIT,
                            saved_delayed_accuracy=(0, 0), saved_lock_fatigue=fatigue, saved_item_pick=(0, 0), **w21, **third)
        # Gen 3 batch W08 and W06: omitting either delayed_accuracy or lock_fatigue fails loudly, and neither is positional.
        with self.assertRaises(TypeError):
            c._complete_key(physical, (), block, cure, (0, 57), saved_residual_ties=NO_RESIDUAL_TIES,
                            saved_multihit=NO_MULTIHIT, saved_lock_fatigue=fatigue, saved_item_pick=(0, 0), **w21, **third)
        with self.assertRaises(TypeError):
            c._complete_key(physical, (), block, cure, (0, 57), saved_residual_ties=NO_RESIDUAL_TIES,
                            saved_multihit=NO_MULTIHIT, saved_delayed_accuracy=(0, 0), saved_item_pick=(0, 0), **w21, **third)
        with self.assertRaises(TypeError):
            c._complete_key(physical, (), block, cure, (0, 57), (0, 0), saved_residual_ties=NO_RESIDUAL_TIES,
                            saved_multihit=NO_MULTIHIT, saved_lock_fatigue=fatigue, saved_item_pick=(0, 0), **w21, **third)
        # Gen 3 batch W18, the crit_third-only negative: omitting just saved_crit_third fails loudly.
        with self.assertRaises(TypeError):
            c._complete_key(physical, (), block, cure, (0, 57), saved_residual_ties=NO_RESIDUAL_TIES,
                            saved_multihit=NO_MULTIHIT, saved_delayed_accuracy=(0, 0), saved_lock_fatigue=fatigue,
                            saved_item_pick=(0, 0), **w21, last_item=(0, 0), saved_conversion_type=(0, 0),
                            saved_bounce_accuracy=(0, 0))
        # Only the multihit bank differs (one cell, seat 1 column 11, bound 100): the key changes, and the cell is keyed
        # by its own path in both keys.
        cell = [list(row) for row in NO_MULTIHIT];cell[1][11] = 57
        d = c._complete_key(physical, (), block, cure, (0, 57), saved_residual_ties=NO_RESIDUAL_TIES,
                            saved_multihit=cell, saved_delayed_accuracy=(0, 0), saved_lock_fatigue=fatigue,
                            saved_item_pick=(0, 0), **w21, **third)
        self.assertNotEqual(a.key, d.key)
        self.assertIn(('saved.multihit_draws[1][11]', 0), a.key)
        self.assertIn(('saved.multihit_draws[1][11]', 57), d.key)
        # A malformed or partial multihit bank is refused by name, never padded, truncated or cast: one seat only, a
        # short row, a bool cell, a float cell, column 0 at its bound 8.
        bool_cell = [list(row) for row in NO_MULTIHIT];bool_cell[0][3] = True
        float_cell = [list(row) for row in NO_MULTIHIT];float_cell[0][3] = 0.0
        at_bound = [list(row) for row in NO_MULTIHIT];at_bound[0][0] = 8
        for label, bad in (('one seat', NO_MULTIHIT[:1]), ('short row', (NO_MULTIHIT[0], NO_MULTIHIT[1][:19])),
                           ('bool cell', bool_cell), ('float cell', float_cell), ('column 0 at bound', at_bound)):
            with self.subTest(bad=label), self.assertRaisesRegex(ValueError, '^INVALID_SAVED_MULTIHIT_BLOCK$'):
                c._complete_key(physical, (), block, cure, (0, 57), saved_residual_ties=NO_RESIDUAL_TIES,
                                saved_multihit=bad, saved_delayed_accuracy=(0, 0), saved_lock_fatigue=fatigue,
                                saved_item_pick=(0, 0), **w21, **third)
        # Only one landing roll differs: the key changes at its own path. A malformed copy is refused by name.
        e = c._complete_key(physical, (), block, cure, (0, 57), saved_residual_ties=NO_RESIDUAL_TIES,
                            saved_multihit=NO_MULTIHIT, saved_delayed_accuracy=(0, 99), saved_lock_fatigue=fatigue,
                            saved_item_pick=(0, 0), **w21, **third)
        self.assertNotEqual(a.key, e.key)
        self.assertIn(('saved.delayed_accuracy_draws[1]', 0), a.key)
        self.assertIn(('saved.delayed_accuracy_draws[1]', 99), e.key)
        for bad in ((0,), (0, 100), (-1, 0), (0, 0, 0), (0, True)):
            with self.subTest(delayed=bad), self.assertRaisesRegex(ValueError, '^INVALID_SAVED_DELAYED_ACCURACY_BLOCK$'):
                c._complete_key(physical, (), block, cure, (0, 57), saved_residual_ties=NO_RESIDUAL_TIES,
                                saved_multihit=NO_MULTIHIT, saved_delayed_accuracy=bad, saved_lock_fatigue=fatigue,
                                saved_item_pick=(0, 0), **w21, **third)

    def test_baton_suspension_fields_carry_the_copy(self):
        """W03b appended random_power_draws directly after the fixed pre-W03b seventeen-field Baton suspension capture;
        the wave-1 integration later appended W13's residual_tie_draws after it. Positional against those fixed
        generations, not "random_power_draws is last" (the dynamic every-field mutation check is
        tests/test_gpu_engine_baton_pass_transaction.py's)."""
        source = (ROOT / 'gpu_engine' / 'engine_baton_pass_callbacks.py').read_text(encoding='utf-8')
        tree = ast.parse(source)
        fields = next(ast.literal_eval(n.value) for n in ast.walk(tree) if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == 'SUSPENSION_FIELDS' for t in n.targets))
        k = len(PRE_W03B_SUSPENSION_FIELDS)
        self.assertEqual(tuple(fields[:k]), PRE_W03B_SUSPENSION_FIELDS)
        self.assertEqual(tuple(fields[k:k + 1]), W03B_SUSPENSION_FIELDS)
        self.assertEqual(fields.count('random_power_draws'), 1)
        self.assertEqual(tuple(fields[k + 1:k + 2]), W13_SUSPENSION_FIELDS)
        # Omission negative: the pre-W03b capture did not carry the copy.
        self.assertNotIn('random_power_draws', PRE_W03B_SUSPENSION_FIELDS)


class AdapterTests(unittest.TestCase):
    """The simulator adapter's mapping (effect_probe helpers) and the chance hook's Psywave branch (no Node run)."""
    def test_mapping_and_inverse(self):
        from gpu_engine import effect_probe as e
        self.assertEqual([e.psywave_percent(v) for v in (0, 100, 101, 57, 30299)], [50, 150, 50, 107, 150])
        for r in range(50, 151):
            v = e.psywave_draw(r)
            self.assertEqual(e.psywave_percent(v), r)
            self.assertEqual({e.psywave_percent(v + 101 * k) for k in range(300)}, {r})
        for bad in (-1, 30300):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                e.psywave_percent(bad)
        for bad in (49, 151):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                e.psywave_draw(bad)
        self.assertEqual(e.DEFAULT_TAPE['random_power'], [0, 0])
        self.assertEqual(e.BOUNDS['random_power'], RANDOM_POWER_BOUND)
        e._check_value('random_power.1', 30299)
        with self.assertRaises(ValueError):
            e._check_value('random_power.1', 30300)

    def test_hook_source_reads_the_acting_sides_column(self):
        source = (ROOT / 'gpu_engine' / 'chance_hooks.cjs').read_text(encoding='utf-8')
        self.assertIn("const RANDOM_POWER_BOUND=30300,PSYWAVE_MIN=50,PSYWAVE_SPAN=101;", source)
        self.assertIn("(c.random_power===undefined||row(c.random_power,[RANDOM_POWER_BOUND,RANDOM_POWER_BOUND]))", source)
        self.assertIn("this.activeMove?.id==='psywave'&&from.includes('damageCallback')", source)
        self.assertIn("return PSYWAVE_MIN+take(c,'random_power',s,c.random_power[s])%PSYWAVE_SPAN;", source)
        self.assertIn("unknown('RANDOM_POWER_STREAM_ABSENT'", source)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ConstructorMirrorTests(unittest.TestCase):
    """The saved-packet decoders accept the ninth ChanceInputs field and old packets without it."""
    @staticmethod
    def packet(**extra):
        out = dict(draws=[[[0] * 12] * 2], phazing=[[0, 0]], secondary=[[0, 0]], sleep_talk=[[0, 0]],
                   entry_ties=[[0, 0]], initial_tie=[0])
        out.update(extra)
        return out

    def test_recorded_reencoding_keeps_old_packets_loadable(self):
        from gpu_engine import device_recorded_reencoding as r
        self.assertIsNone(r.decode_chance(self.packet()).random_power)
        decoded = r.decode_chance(self.packet(random_power=[[0, 30299]]))
        self.assertEqual(np.asarray(decoded.random_power).tolist(), [[0, 30299]])
        with self.assertRaisesRegex(ValueError, 'random_power'):
            r.decode_chance(self.packet(random_power=[[0, 30300]]))

    def test_fidelity_tape_matches_the_sampled_stream_and_replays_the_saved_copy(self):
        """fidelity.chance_tape restates the stream independently (salt 2828427, bound 30300); it must equal
        sample_chance_inputs, and a suspended turn's tape carries the saved copy instead."""
        import jax.numpy as j
        from gpu_engine import fidelity, transition
        from gpu_engine.state import empty_state
        self.assertEqual((fidelity.RANDOM_POWER_SALT, fidelity.RANDOM_POWER_BOUND), (RANDOM_POWER_SALT, RANDOM_POWER_BOUND))
        state = empty_state(1, seed=11)
        sampled = np.asarray(transition.sample_chance_inputs(state).random_power)[0].tolist()
        self.assertEqual(fidelity.chance_tape(state, 0, 0)['random_power'], sampled)
        paused = state._replace(pending_residual=j.ones(1, bool), random_power_draws=j.asarray([[5, 30299]], j.int32))
        self.assertEqual(fidelity.chance_tape(paused, 0, 1)['random_power'], [5, 30299])

    def test_hypothetical_batch_zip_covers_the_ninth_field(self):
        import jax.numpy as j
        from gpu_engine import transition, v5_hypothetical_batch as v5
        z = lambda *shape:j.zeros(shape, j.int32)
        base = transition.ChanceInputs(z(1, 2, 12), z(1, 2), z(1, 2), z(1, 2), z(1, 2), z(1), effect=z(1, 2, 5),
                                       shed_skin=z(1, 2))
        v5._chance(base)                                                   # random_power None: key-derived, allowed
        v5._chance(base._replace(random_power=j.asarray([[0, 30299]], j.int32)))
        with self.assertRaises(ValueError):
            v5._chance(base._replace(random_power=j.asarray([[0, 30300]], j.int32)))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PlannerDeclarationTests(unittest.TestCase):
    """Through the real planners (the W03 FormulaPlannerTests construction), replacing W03b's PlannerRefusalTests: a
    reachable Psywave DECLARES random_power.{executing seat} with the one observation v % 101 (101 cells of 1/101), the
    other seat's axis stays inactive, and Sleep Talk with a callable Psywave declares it through the closure.

    Like the W03 planner tests, these return CONSUMER_SOURCE_DRIFT / CONSUMER_DOMAIN_DRIFT until the runner refreshes the
    planners' source and domain pins for W03b's transition.py / state.py edits and this amendment's chance_consumers.py."""
    @classmethod
    def setUpClass(cls):
        from functools import partial
        from gpu_engine import chance_consumers, formula_moves, future_state, phase_d_chance
        from gpu_engine.finite_law import COORDINATES, Observation, partition
        from test_gpu_engine_chance_consumers import fixture, table
        from test_gpu_engine_future_state import FAKE
        cls.planners = (chance_consumers, phase_d_chance)
        cls.formula, cls.mapping = formula_moves, future_state
        # finite_law.partition(bound, observations) is a plain function: stored unwrapped it would bind as a method and
        # self.partition(bound, observations) would pass three arguments.
        cls.COORDINATES, cls.Observation, cls.partition = COORDINATES, Observation, staticmethod(partition)
        cls.fixture, cls.table = staticmethod(fixture), staticmethod(table)
        cls.construct = staticmethod(partial(future_state.native_input_from_jax, module=FAKE))

    def plan(self, planner, side0, side1='splash', *, slot1_0=None, slot1_1=None, callable_psywave=True):
        """side0 / side1: the move each seat's active uses; slot1_0 / slot1_1 put a second move in seat 0's / seat 1's
        slot 1 (the Sleep Talk callable). Every fixture active holds tackle / splash / growl / recover
        (tests/test_gpu_engine_future_state.py action_fixture), and future_state's DUPLICATE_MOVE_ID guard refuses an
        action whose public move string names more than one slot. So, as W03's FormulaPlannerTests does, a move the
        active already holds (seat 0's Tackle in slot 0, seat 1's Splash in slot 1) is selected from that slot; any other
        move is written into slot 0 and selected there. Each selected move is asserted to occupy exactly one slot."""
        from unittest.mock import patch
        data, meta = self.fixture()
        names = meta['vocabulary']['moves']
        if 'psywave' not in names:
            names += ['psywave']
        actions = []
        for seat, move, second in ((0, side0, slot1_0), (1, side1, slot1_1)):
            slots = data['moves'][seat][0]
            if second is not None:
                slots[1] = names.index(second)
            held = [names[m] for m in slots]
            if move in held:
                actions.append(held.index(move))
            else:
                slots[0] = names.index(move)
                actions.append(0)
            held = [names[m] for m in slots]
            self.assertEqual(held.count(move), 1, (seat, held))
        t = self.table(meta)
        psy = names.index('psywave')
        t['accuracy'][psy] = 80
        t['power'][psy] = 0
        t['sleep_talk']['callable'][psy] = callable_psywave
        real = self.formula.from_metadata({'vocabulary': dict(moves=names)})
        t['formula_moves'] = {field: np.asarray(getattr(real, field)).tolist() for field in real._fields}
        with patch.object(self.mapping, 'native_input_from_jax', side_effect=self.construct):
            return planner.plan_for_state(data, None, tuple(actions), t, meta, cap=100_000_000)

    def axis(self, plan, name):
        return next(a for a in plan.axes if a.coordinate == name)

    def cells(self, plan, name):
        return self.partition(dict(self.COORDINATES)[name], self.axis(plan, name).observations)

    def assert_declared(self, plan, seat):
        from fractions import Fraction
        axis = self.axis(plan, f'random_power.{seat}')
        self.assertEqual(axis.observations, (self.Observation('modulo', 101),))
        self.assertIn('Psywave', axis.source_uses[0])
        cells = self.cells(plan, f'random_power.{seat}')
        self.assertEqual((len(cells), {c.mass for c in cells}), (101, {Fraction(1, 101)}))

    def assert_inactive(self, plan, seat):
        axis = self.axis(plan, f'random_power.{seat}')
        self.assertEqual(axis.observations, ())
        self.assertIn('No Psywave', axis.inactive_reason)

    def test_psywave_declares_its_own_seat_and_tackle_declares_nothing(self):
        for planner in self.planners:
            with self.subTest(planner=planner.__name__):
                plan = self.plan(planner, 'psywave')
                self.assertIsInstance(plan, planner.ConsumerPlan, plan)
                self.assert_declared(plan, 0)
                self.assert_inactive(plan, 1)
                control = self.plan(planner, 'tackle')
                self.assertIsInstance(control, planner.ConsumerPlan, control)
                self.assert_inactive(control, 0)
                self.assert_inactive(control, 1)
                # The declared axis contributes a factor of exactly 101 to the plan's cardinality.
                others = 1
                for axis, cells in zip(plan.axes, plan.law.cells(), strict=True):
                    if axis.coordinate != 'random_power.0':
                        others *= len(cells)
                self.assertEqual(plan.cardinality, 101 * others)

    def test_wrong_seat_negative_control(self):
        """Seat 1's Psywave declares random_power.1 and leaves random_power.0 inactive."""
        for planner in self.planners:
            with self.subTest(planner=planner.__name__):
                plan = self.plan(planner, 'tackle', 'psywave')
                self.assertIsInstance(plan, planner.ConsumerPlan, plan)
                self.assert_declared(plan, 1)
                self.assert_inactive(plan, 0)
                both = self.plan(planner, 'psywave', 'psywave')
                self.assertIsInstance(both, planner.ConsumerPlan, both)
                self.assert_declared(both, 0)
                self.assert_declared(both, 1)

    def test_sleep_talk_closure_and_its_negative_control(self):
        for planner in self.planners:
            with self.subTest(planner=planner.__name__):
                called = self.plan(planner, 'sleeptalk', slot1_0='psywave')
                self.assertIsInstance(called, planner.ConsumerPlan, called)
                self.assert_declared(called, 0)
                self.assert_inactive(called, 1)
                # Missing closure: the same root with Psywave not callable declares nothing.
                uncalled = self.plan(planner, 'sleeptalk', slot1_0='psywave', callable_psywave=False)
                self.assertIsInstance(uncalled, planner.ConsumerPlan, uncalled)
                self.assert_inactive(uncalled, 0)

    def test_sleep_talk_on_the_other_executing_side(self):
        """W03b verdict TOP 7, both executing sides: seat 1's Sleep Talk with a callable Psywave declares random_power.1
        (the acting seat's draw) and leaves random_power.0 inactive; both seats calling it declare both."""
        for planner in self.planners:
            with self.subTest(planner=planner.__name__):
                called = self.plan(planner, 'tackle', 'sleeptalk', slot1_1='psywave')
                self.assertIsInstance(called, planner.ConsumerPlan, called)
                self.assert_declared(called, 1)
                self.assert_inactive(called, 0)
                both = self.plan(planner, 'sleeptalk', 'sleeptalk', slot1_0='psywave', slot1_1='psywave')
                self.assertIsInstance(both, planner.ConsumerPlan, both)
                self.assert_declared(both, 0)
                self.assert_declared(both, 1)
                uncalled = self.plan(planner, 'tackle', 'sleeptalk', slot1_1='psywave', callable_psywave=False)
                self.assertIsInstance(uncalled, planner.ConsumerPlan, uncalled)
                self.assert_inactive(uncalled, 1)

    def test_no_refusal_code_remains(self):
        for planner in self.planners:
            with self.subTest(planner=planner.__name__):
                plan = self.plan(planner, 'psywave')
                self.assertNotIsInstance(plan, self.mapping.Refused,
                                         getattr(plan, 'gaps', None))


if __name__ == '__main__':
    unittest.main()
