"""Gen 3 batch W06 part b (M03), storage / stream / planner wiring for the lock leaves and the lock_fatigue stream.

The engine side (state.py's ten lock leaves, transition.py's lock_fatigue sampler and saved policy) is part a's
(tests/test_gpu_engine_gen3_w06.py). This file checks the consumers part b wires, on top of Wave 2's complete W05 layout:
- finite_law.COORDINATES `lock_fatigue.{s}` (bound 4), appended after `multihit.*`; the W13 and W05 positions unchanged;
- the sampler mirrors (fidelity.py, v2e_regress.py) restate transition.LOCK_FATIGUE_SALT / BOUND;
- ordinary_law.JAX_ONLY_CHANCE gains `lock_fatigue` (the six-field native request is unchanged);
- engine_baton_pass_callbacks.SUSPENSION_FIELDS gains `lock_fatigue_draws` (a suspension field);
- conditioned_future: the saved copy validator and `_complete_key`'s keyword-only `saved_lock_fatigue` (no default);
- future_state._lock_gaps: all-or-none layout, the -1 Bide-source neutral, live locks refused by name;
- finite_gameplay_comparison: a new complete storage generation prepended (newest first), the historical decode;
- both planners' `_uproar_holders` / `_lock_fatigue_seats` (host records), refusal order, and plan_for_state;
- conditional_law's SAVED_LOCK_FATIGUE_QUEUED_MEMBER;
- the wave checks: distinct salt (G01 3.3), reference samples, old streams bit-identical, a mixed suspension with
  different fresh and saved values, a single-field restore mutation that fails it, a repeated suspension keeping the
  original draw.

Expected failures until the pin step (scripts/refresh_source_pins.py) runs: every plan_for_state call refuses first with
CONSUMER_SOURCE_DRIFT / CONSUMER_DOMAIN_DRIFT until chance_consumers_pins.py and phase_d_chance's SOURCE_PINS /
DOMAIN_PINS are advanced (PlannerTests below names this in its docstring, as W13's PlannerTests does).
"""
import ast
import importlib.util
import re
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
ROOT = HERE.parent
HAS_JAX = bool(importlib.util.find_spec('jax'))

import test_gpu_engine_gen3_w06 as w06  # noqa: E402
from test_gpu_engine_gen3_w06 import (  # noqa: E402
    MOVES, NORMAL, OWNTEMPO, PROTECT, SPLASH, TACKLE, THRASH, UPROAR, lock, merge)

LOCK_SLOT_FIELDS = ('locked_move', 'locked_counter', 'locked_aux', 'locked_stamp')
LOCK_MON_FIELDS = ('bide_damage', 'bide_source', 'lock_clock', 'charge_stamp', 'recharge_stamp')
LOCK_FIELDS = ('locked_move', 'locked_counter', 'locked_aux', 'bide_damage', 'bide_source', 'locked_stamp', 'lock_clock',
               'charge_stamp', 'recharge_stamp', 'lock_fatigue_draws')
W19_FIELDS = ('nature', 'item_pick_draws')      # wave 6's generation, right after W06's
WAVE7_FIELDS = ('taunt_counter', 'disable_counter', 'disable_move', 'lock_on_counter', 'lock_on_target')
SALT, BOUND = 4358898, 4
FASTER_FOE = {'stats': [((1, 0, 5), 400)]}


def module_constants(name):
    """Top-level NAME = literal (and NAME, NAME = literal, literal) assignments of gpu_engine/<name>, without importing."""
    tree = ast.parse((ROOT / 'gpu_engine' / name).read_text(encoding='utf-8'))
    out = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            try:
                value = ast.literal_eval(node.value)
            except ValueError:
                continue
            if isinstance(target, ast.Name):
                out[target.id] = value
            elif isinstance(target, ast.Tuple) and isinstance(value, tuple) and len(value) == len(target.elts):
                out.update({t.id: v for t, v in zip(target.elts, value) if isinstance(t, ast.Name)})
    return out


def source(name):
    return (ROOT / 'gpu_engine' / name).read_text(encoding='utf-8')


# ---------------------------------------------------------------------------------------------------------- registration

class RegistrationTests(unittest.TestCase):
    """Step 2: lock_fatigue registered once in each structure (no JAX)."""

    def test_finite_law_coordinates(self):
        from gpu_engine import finite_law
        names = [name for name, _ in finite_law.COORDINATES]
        self.assertEqual(finite_law.LOCK_FATIGUE_COORDINATES, ('lock_fatigue.0', 'lock_fatigue.1'))
        self.assertEqual(finite_law.LOCK_FATIGUE_BOUND, BOUND)
        self.assertEqual({b for n, b in finite_law.COORDINATES if n.startswith('lock_fatigue.')}, {BOUND})
        # Positions are checked by name: residual_ties.* sit directly after random_power.1, W05's forty multihit.*
        # directly after residual_ties.7, and lock_fatigue after delayed_accuracy.1.
        at = names.index('residual_ties.0')
        self.assertEqual(names[at - 1], 'random_power.1')
        self.assertEqual(names[at:at + 8], [f'residual_ties.{c}' for c in range(8)])
        self.assertEqual(names[at + 8:at + 48], [f'multihit.{s}.{c}' for s in range(2) for c in range(20)])
        self.assertEqual(names[at + 48:at + 50], ['delayed_accuracy.0', 'delayed_accuracy.1'])
        self.assertEqual(names[at + 50:at + 55], ['lock_fatigue.0', 'lock_fatigue.1', 'item_pick.0', 'item_pick.1',
                                                  'quick_claw'])
        self.assertEqual(names[at + 55:at + 85], [f'held_extra.{s}.{c}' for s in range(2) for c in range(15)])
        self.assertEqual(names[at + 85:at + 97], [f'crit_third.{s}.{h}' for s in range(2) for h in range(1, 7)])
        self.assertEqual(names[at + 97:], ['conversion_type.0', 'conversion_type.1', 'bounce_accuracy.0', 'bounce_accuracy.1'])
        for name in names:
            self.assertEqual(names.count(name), 1, name)

    def test_chance_fields_carry_the_stream(self):
        text = source('finite_law.py')
        self.assertIn('lock_fatigue=[values[name] for name in LOCK_FATIGUE_COORDINATES]', text)

    def test_sampler_mirrors(self):
        transition = module_constants('transition.py')
        for name in ('fidelity.py', 'v2e_regress.py'):
            with self.subTest(mirror=name):
                consts = module_constants(name)
                self.assertEqual(consts['LOCK_FATIGUE_SALT'], transition['LOCK_FATIGUE_SALT'])
                self.assertEqual(consts['LOCK_FATIGUE_BOUND'], transition['LOCK_FATIGUE_BOUND'])
                self.assertEqual((consts['LOCK_FATIGUE_SALT'], consts['LOCK_FATIGUE_BOUND']), (SALT, BOUND))
        v2e = module_constants('v2e_regress.py')
        self.assertEqual(v2e['LOCK_FATIGUE_DRAWS'], 'state.lock_fatigue_draws')
        self.assertIn("'lock_fatigue_integrity_failures'", source('v2e_regress.py'))
        # The tape key is written beside the other appended streams (fidelity's chance tape).
        self.assertIn('lock_fatigue=', source('fidelity.py'))

    def test_ordinary_law_jax_only(self):
        consts = module_constants('ordinary_law.py')
        self.assertEqual(consts['NATIVE_STEP_CHANCE'], ('draws', 'phazing', 'secondary', 'sleep_talk', 'entry_ties',
                                                        'initial_tie'))
        self.assertEqual(consts['JAX_ONLY_CHANCE'], ('effect', 'shed_skin', 'random_power', 'residual_ties', 'multihit',
                                                     'delayed_accuracy', 'lock_fatigue', 'item_pick', 'quick_claw',
                                                     'held_extra', 'crit_third', 'conversion_type', 'bounce_accuracy', 'caller_pick', 'metronome'))
        self.assertEqual(consts['LOCK_FATIGUE_REFUSAL'], 'ORDINARY_NATIVE_LOCK_FATIGUE_CONSUMER')
        text = source('ordinary_law.py')
        self.assertIn("(f'{conditioned_future.SAVED_LOCK_FATIGUE}.{s}',coordinate,LOCK_FATIGUE_BOUND)", text)   # bank rows
        # BANK_FIELDS (a set) and CAPSULE (a tuple) each hold the saved copy after W13's, W05's and W08's, before W19's.
        flat = re.sub(r'\s+', '', text)
        tail = ('conditioned_future.SAVED_RESIDUAL_TIES,conditioned_future.SAVED_MULTIHIT,'
                'conditioned_future.SAVED_DELAYED_ACCURACY,conditioned_future.SAVED_LOCK_FATIGUE,'
                'conditioned_future.SAVED_ITEM_PICK,conditioned_future.SAVED_QUICK_CLAW,'
                'conditioned_future.SAVED_HELD_EXTRA,conditioned_future.SAVED_CRIT_THIRD,'
                'conditioned_future.SAVED_CONVERSION_TYPE,conditioned_future.SAVED_BOUNCE_ACCURACY')
        self.assertIn(tail + '}', flat)
        self.assertIn(tail + ')', flat)

    def test_suspension_fields(self):
        consts = module_constants('engine_baton_pass_callbacks.py')
        fields = consts['SUSPENSION_FIELDS']
        self.assertEqual(fields[-13:], ('random_power_draws', 'residual_tie_draws', 'multihit_draws',
                                        'delayed_accuracy_draws', 'lock_fatigue_draws', 'item_pick_draws',
                                        'quick_claw_draw', 'held_extra_draws', 'crit_third_draws', 'conversion_type_draws', 'bounce_accuracy_draws',
                                        'caller_pick_draws', 'metronome_draws'))
        self.assertEqual(fields.count('lock_fatigue_draws'), 1)
        # Captured with the (2,) per-lane tail like the other saved [B,2] banks.
        text = source('engine_baton_pass_callbacks.py')
        self.assertIn("'random_power_draws','delayed_accuracy_draws','lock_fatigue_draws','item_pick_draws',"
                      "'conversion_type_draws','bounce_accuracy_draws','caller_pick_draws','metronome_draws')else()", text)


# ------------------------------------------------------------------------------------------------------- conditioned key

class ConditionedBankTests(unittest.TestCase):
    """conditioned_future._saved_lock_fatigue and _complete_key's required keyword-only bank (no JAX)."""

    def test_validator(self):
        from gpu_engine import conditioned_future as cf
        self.assertEqual(cf.SAVED_LOCK_FATIGUE, 'lock_fatigue_draws')
        self.assertEqual(cf._saved_lock_fatigue({}), (0, 0))
        self.assertEqual(cf._saved_lock_fatigue({'pending_residual': True, cf.SAVED_LOCK_FATIGUE: (3, 1)}), (3, 1))
        with self.assertRaisesRegex(ValueError, 'MISSING_SAVED_LOCK_FATIGUE_BLOCK'):
            cf._saved_lock_fatigue({'pending_residual': True})
        for bad in ((4, 0), (0, -1), (True, 0), (0.0, 0), (0,), (0, 0, 0), ((0, 0), (0, 0))):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, 'INVALID_SAVED_LOCK_FATIGUE_BLOCK'):
                cf._saved_lock_fatigue({'pending_residual': True, cf.SAVED_LOCK_FATIGUE: bad})

    def test_complete_key_requires_the_keyword(self):
        from gpu_engine import conditioned_future as cf, future_state as mapping
        order = tuple((f'party_order[{side}][{place}]', place) for side in range(2) for place in range(6))
        physical = mapping.CanonicalFuture(key=order, certificate=None)
        args = (physical, (), cf._NO_BLOCK, (0, 0), (0, 0))
        ties, hits, delayed = (0,) * 8, ((0,) * 20,) * 2, (0, 0)
        later = dict(saved_item_pick=(0, 0), saved_quick_claw=-1, saved_held_extra=((0,) * 15,) * 2,
                     saved_crit_third=cf._NO_CRIT_THIRD, last_item=(0, 0), saved_conversion_type=(0, 0), saved_bounce_accuracy=(0, 0))
        with self.assertRaisesRegex(TypeError, 'saved_lock_fatigue'):                           # missing
            cf._complete_key(*args, saved_residual_ties=ties, saved_multihit=hits, saved_delayed_accuracy=delayed, **later)
        with self.assertRaisesRegex(TypeError, 'saved_multihit'):                               # W05's bank missing
            cf._complete_key(*args, saved_residual_ties=ties, saved_delayed_accuracy=delayed, saved_lock_fatigue=(0, 0), **later)
        with self.assertRaises(TypeError):
            cf._complete_key(*args, ties, hits, delayed, (0, 0), **later)                            # positional
        with self.assertRaises(TypeError):                                                          # positional
            cf._complete_key(*args, (0, 0), saved_residual_ties=ties, saved_multihit=hits, saved_delayed_accuracy=delayed, **later)
        key = lambda fatigue, bank=hits: cf._complete_key(*args, saved_residual_ties=ties, saved_multihit=bank,
                                                          saved_delayed_accuracy=delayed, saved_lock_fatigue=fatigue, **later)
        a, b = key((0, 0)), key((0, 3))
        self.assertNotEqual(a.key, b.key)
        self.assertIn(('saved.lock_fatigue_draws[1]', 3), b.key)
        # The two banks are separate parts of the key: a multihit difference is not a fatigue difference.
        c = key((0, 0), ((0,) * 19 + (3,), (0,) * 20))
        self.assertEqual(len({a.key, b.key, c.key}), 3)
        for bad in ((0,), (0, 4), (True, 0)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                key(bad)
        self.assertNotIn(cf.SAVED_LOCK_FATIGUE, cf.CAPSULE_FIELDS)                      # the native wire is unchanged

    def test_signature(self):
        tree = ast.parse(source('conditioned_future.py'))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == '_complete_key')
        self.assertEqual([a.arg for a in fn.args.args],
                         ['physical', 'capsule', 'saved_block', 'saved_cure', 'saved_random_power'])
        self.assertEqual([a.arg for a in fn.args.kwonlyargs],
                         ['saved_residual_ties', 'saved_multihit', 'saved_delayed_accuracy', 'saved_lock_fatigue',
                          'saved_item_pick', 'saved_quick_claw', 'saved_held_extra', 'saved_crit_third', 'last_item', 'saved_conversion_type', 'saved_bounce_accuracy'])
        self.assertEqual(fn.args.kw_defaults, [None] * 11)                            # no default for any


# ------------------------------------------------------------------------------------------------------- future_state

def lock_record(**edits):
    """A host record (future_state._sample's per-lane shape) with all ten lock leaves neutral, then `edits`:
    name -> [((side, mon[, slot]), value)]. charge_move / recharge_counter neutral too."""
    data = {name: [[[0] * 5 for _ in range(6)] for _ in range(2)] for name in LOCK_SLOT_FIELDS}
    data.update({name: [[-1 if name == 'bide_source' else 0] * 6 for _ in range(2)] for name in LOCK_MON_FIELDS})
    data['lock_fatigue_draws'] = [0, 0]
    data['charge_move'] = [[0] * 6 for _ in range(2)]
    data['recharge_counter'] = [[0] * 6 for _ in range(2)]
    for name, writes in edits.items():
        for index, value in writes:
            if len(index) == 1:
                data[name][index[0]] = value
            elif len(index) == 2:
                data[name][index[0]][index[1]] = value
            else:
                data[name][index[0]][index[1]][index[2]] = value
    freeze = lambda v: tuple(freeze(x) for x in v) if isinstance(v, list) else v
    return {name: freeze(value) for name, value in data.items()}


class LockGapTests(unittest.TestCase):
    """future_state._lock_gaps on host records (step 1: decode and refusal of partial or ambiguous layouts; no JAX)."""

    def codes(self, data):
        from gpu_engine import future_state
        out = []
        future_state._lock_gaps(data, lambda path, code, detail: out.append(code))
        return out

    def test_policy_and_shapes(self):
        from gpu_engine import future_state as f
        self.assertEqual(f.LOCK_FIELDS, LOCK_FIELDS)
        self.assertEqual(f.LOCK_NEUTRAL, {'bide_source': -1})
        for name in LOCK_SLOT_FIELDS:
            self.assertEqual(f.SHAPES[name], (2, 6, 5), name)
        for name in LOCK_MON_FIELDS:
            self.assertEqual(f.SHAPES[name], (2, 6), name)
        self.assertEqual(f.SHAPES['lock_fatigue_draws'], (2,))
        for name in LOCK_FIELDS:
            self.assertIn(name, f.FIELD_POLICY, name)
        self.assertIn('_lock_gaps(data, add)', source('future_state.py'))

    def test_historical_and_neutral_layouts_pass(self):
        self.assertEqual(self.codes({'charge_move': ((0,) * 6,) * 2}), [])
        self.assertEqual(self.codes(lock_record()), [])
        # lock_clock outlives the locks it stamped; a charge stamp sits beside a live Solar Beam charge.
        self.assertEqual(self.codes(lock_record(lock_clock=[((0, 0), 3)])), [])
        self.assertEqual(self.codes(lock_record(lock_clock=[((0, 0), 2)], charge_stamp=[((0, 0), 2)],
                                                charge_move=[((0, 0), 7)])), [])
        self.assertEqual(self.codes(lock_record(lock_fatigue_draws=[((1,), 3)])), [])

    def test_partial_layout_refused(self):
        full = lock_record()
        for drop in LOCK_FIELDS:
            with self.subTest(drop=drop):
                self.assertEqual(self.codes({k: v for k, v in full.items() if k != drop}), ['PARTIAL_LOCK_LAYOUT'])
        self.assertEqual(self.codes({'locked_move': full['locked_move'], 'charge_move': full['charge_move']}),
                         ['PARTIAL_LOCK_LAYOUT'])

    def test_bide_source_neutral_is_minus_one(self):
        codes = self.codes(lock_record(bide_source=[((0, 2), 0)]))
        self.assertEqual(codes, ['BIDE_SOURCE_NEUTRAL_ZERO'])
        # A layout that decodes every neutral as 0 is refused on every mon.
        zeros = lock_record(**{'bide_source': [((s, p), 0) for s in range(2) for p in range(6)]})
        self.assertEqual(self.codes(zeros), ['BIDE_SOURCE_NEUTRAL_ZERO'] * 12)
        # A nonzero stale source without Bide is a stale payload, out-of-domain sources are invalid.
        self.assertEqual(self.codes(lock_record(bide_source=[((0, 0), 3)])), ['INVALID_LOCK_LEAF'])
        for bad in (-2, 7):
            with self.subTest(bad=bad):
                self.assertEqual(self.codes(lock_record(bide_source=[((0, 0), bad)])), ['INVALID_LOCK_LEAF'])

    def test_live_lock_refused_by_name(self):
        for slot in range(5):
            with self.subTest(slot=slot):
                data = lock_record(locked_move=[((0, 0, slot), 4)], locked_counter=[((0, 0, slot), 1)],
                                   locked_stamp=[((0, 0, slot), 1)], lock_clock=[((0, 0), 1)])
                self.assertEqual(self.codes(data), ['LOCK_UNREPRESENTED'])

    def test_stale_payloads_refused(self):
        cases = [dict(locked_counter=[((1, 3, 0), 1)]), dict(locked_aux=[((0, 0, 1), 2)]),
                 dict(locked_stamp=[((0, 0, 2), 1)], lock_clock=[((0, 0), 1)]), dict(bide_damage=[((0, 0), 50)]),
                 dict(charge_stamp=[((0, 0), 1)], lock_clock=[((0, 0), 1)]),
                 dict(recharge_stamp=[((0, 0), 1)], lock_clock=[((0, 0), 1)]),
                 dict(charge_stamp=[((0, 0), 2)], lock_clock=[((0, 0), 1)], charge_move=[((0, 0), 7)]),
                 dict(locked_counter=[((0, 0, 0), -1)]), dict(locked_move=[((0, 0, 0), True)])]
        for k, edits in enumerate(cases):
            with self.subTest(case=k):
                self.assertEqual(self.codes(lock_record(**edits)), ['INVALID_LOCK_LEAF'])

    def test_fatigue_draw_domain(self):
        for bad in (4, -1, True, 1.0):
            with self.subTest(bad=bad):
                self.assertEqual(self.codes(lock_record(lock_fatigue_draws=[((0,), bad)])), ['INVALID_LOCK_FATIGUE_DRAW'])


# ------------------------------------------------------------------------------------------------ storage generation

@unittest.skipUnless(HAS_JAX, 'requires JAX (finite_gameplay_comparison imports gpu_engine.state)')
class StorageGenerationTests(unittest.TestCase):
    """finite_gameplay_comparison: the complete W06 layout prepended (newest first), the complete W05, W13 and W03b
    layouts decoding as historical."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import finite_gameplay_comparison as fgc
        from gpu_engine.state import BattleState, empty_state
        cls.fgc, cls.State, cls.empty = fgc, BattleState, staticmethod(empty_state)

    def packet(self, state, drop=()):
        values = {k: np.asarray(v) for k, v in state._asdict().items() if k not in drop}
        layout = {k: {'shape': list(v.shape[1:]), 'dtype': str(v.dtype)} for k, v in values.items()}
        return values, layout

    def test_generations_newest_first(self):
        f = self.fgc
        self.assertEqual(f.LOCK_FIELDS, LOCK_FIELDS)
        self.assertEqual(f.STATE_SCHEMAS[:17], (f.STATE_FIELDS, f.PRE_CALLER_FIELDS, f.PRE_BOUNCE_ACCURACY_FIELDS,
                                                f.PRE_COPY_FIELDS, f.PRE_LAST_ITEM_FIELDS, f.PRE_CRIT_THIRD_FIELDS,
                                                f.PRE_HELD_EXTRA_FIELDS, f.PRE_PARTY_ORDER_FIELDS, f.PRE_LOCK_ON_FIELDS,
                                                f.PRE_RESTRICTION_FIELDS, f.PRE_ITEM_PICK_FIELDS, f.PRE_LOCK_FIELDS,
                                                f.PRE_STOCKPILE_FIELDS, f.PRE_ACTIVE_MOVE_ACTIONS_FIELDS,
                                                f.PRE_FUTURE_ATTACK_FIELDS, f.PRE_MULTIHIT_FIELDS,
                                                f.PRE_RESIDUAL_TIES_FIELDS))
        self.assertEqual(f.PRE_RESTRICTION_FIELDS - f.PRE_ITEM_PICK_FIELDS, frozenset(W19_FIELDS))
        self.assertEqual(f.PRE_ITEM_PICK_FIELDS - f.PRE_LOCK_FIELDS, frozenset(LOCK_FIELDS))
        self.assertEqual(f.PRE_LOCK_FIELDS - f.PRE_STOCKPILE_FIELDS, frozenset({'stockpile_layers'}))
        self.assertEqual(f.PRE_FUTURE_ATTACK_FIELDS - f.PRE_MULTIHIT_FIELDS, frozenset({'multihit_draws'}))
        self.assertEqual(f.PRE_MULTIHIT_FIELDS - f.PRE_RESIDUAL_TIES_FIELDS, frozenset({'residual_tie_draws'}))
        self.assertEqual(f.STATE_FIELDS, frozenset(self.State._fields))
        self.assertEqual(len(set(f.STATE_SCHEMAS)), len(f.STATE_SCHEMAS))

    def test_current_root_round_trip(self):
        state = self.empty(1, seed=606)
        state = state._replace(bide_source=state.bide_source.at[0, 1, 2].set(-1),
                               lock_clock=state.lock_clock.at[0, 0, 0].set(3),
                               lock_fatigue_draws=state.lock_fatigue_draws.at[0, 1].set(2))
        values, layout = self.packet(state)
        out = self.fgc.decode_state(values, layout)
        for name in self.State._fields:
            with self.subTest(field=name):
                np.testing.assert_array_equal(np.asarray(getattr(out, name)), np.asarray(getattr(state, name)))

    def test_historical_layouts_decode_neutral(self):
        """Wave 4 (no lock leaf), Wave 3 W12/W08, W05, W13 and W03b: each gains the neutral lock leaves."""
        wave34 = ('stockpile_layers', 'active_move_actions', 'future_counter', 'future_move', 'future_damage',
                  'future_source', 'delayed_accuracy_draws')
        later = (W19_FIELDS + WAVE7_FIELDS + self.fgc.W17_FIELDS + self.fgc.HELD_EXTRA_FIELDS + self.fgc.CRIT_THIRD_FIELDS
                 + self.fgc.LAST_ITEM_FIELDS + self.fgc.COPY_FIELDS + self.fgc.BOUNCE_ACCURACY_FIELDS + self.fgc.CALLER_FIELDS)
        post_wave4 = LOCK_FIELDS + later
        generations = [(post_wave4, 'PRE_LOCK_FIELDS'),
                       (post_wave4 + ('stockpile_layers',), 'PRE_STOCKPILE_FIELDS'),
                       (post_wave4 + wave34, 'PRE_FUTURE_ATTACK_FIELDS'),
                       (post_wave4 + wave34 + ('multihit_draws',), 'PRE_MULTIHIT_FIELDS'),
                       (post_wave4 + wave34 + ('multihit_draws', 'residual_tie_draws'), 'PRE_RESIDUAL_TIES_FIELDS')]
        for drop, schema in generations:
            with self.subTest(schema=schema):
                values, layout = self.packet(self.empty(1, seed=606), drop=drop)
                self.assertEqual(set(values), set(getattr(self.fgc, schema)))
                out = self.fgc.decode_state(values, layout, installations=self.fgc.FRESH_CONSTRUCTION)
                self.assertTrue((np.asarray(out.bide_source) == -1).all())
                self.assertEqual(np.asarray(out.bide_source).shape, (1, 2, 6))
                for name in drop:
                    if name == 'quick_claw_draw':
                        self.assertEqual(np.asarray(out.quick_claw_draw).tolist(), [-1])
                    elif name in ('mimic_restore', 'last_attacker', 'prev_attacker'):
                        self.assertTrue((np.asarray(getattr(out, name)) == -1).all(), name)
                    elif name not in ('bide_source', 'future_source', 'lock_on_target', 'party_order'):
                        self.assertFalse(np.asarray(getattr(out, name)).any(), name)
                    dtype = np.int8 if name in ('mimic_restore', 'pp_ups', 'last_used_type') else np.int32
                    self.assertEqual(np.asarray(getattr(out, name)).dtype, dtype, name)

    def test_partial_and_ambiguous_layouts_refused(self):
        # Each is refused on the current layout and on wave 5's (without later leaves). The last three are intermediate
        # layouts no complete commit wrote: locks without W05's or W13's copy.
        later = (W19_FIELDS + WAVE7_FIELDS + self.fgc.W17_FIELDS + self.fgc.HELD_EXTRA_FIELDS + self.fgc.CRIT_THIRD_FIELDS
                 + self.fgc.LAST_ITEM_FIELDS + self.fgc.COPY_FIELDS + self.fgc.BOUNCE_ACCURACY_FIELDS + self.fgc.CALLER_FIELDS)
        partial = (('lock_fatigue_draws',), ('bide_source',), LOCK_FIELDS[:5], ('multihit_draws',),
                   ('residual_tie_draws',), LOCK_FIELDS + ('residual_tie_draws',))
        for drop in (*partial, *(drop + later for drop in partial), LOCK_FIELDS):
            with self.subTest(drop=drop), self.assertRaises(ValueError):
                self.fgc.decode_state(*self.packet(self.empty(1, seed=606), drop=drop))
        state = self.empty(1, seed=606)
        state = state._replace(charge_move=state.charge_move.at[0, 0, 0].set(5),
                               recharge_counter=state.recharge_counter.at[0, 0, 0].set(1))
        with self.assertRaisesRegex(ValueError, 'ambiguous historical lock order'):
            self.fgc.decode_state(*self.packet(state, drop=LOCK_FIELDS + later),
                                  installations=self.fgc.FRESH_CONSTRUCTION)
        # A malformed layout entry for a lock leaf refuses even when the packet matches it.
        values, layout = self.packet(self.empty(1, seed=606))
        layout['lock_fatigue_draws'] = {'shape': [3], 'dtype': 'int32'}
        values['lock_fatigue_draws'] = np.zeros((1, 3), np.int32)
        with self.assertRaises(ValueError):
            self.fgc.decode_state(values, layout)

    def control(self, state, fresh):
        """ChanceControl.begin on a captured turn (no bridge: the instance is built without __init__)."""
        import tempfile
        values, layout = self.packet(state)
        z = lambda *shape: np.zeros(shape, np.int32)
        raw = dict(draws=z(1, 2, 12), phazing=z(1, 2), secondary=z(1, 2), sleep_talk=z(1, 2), entry_ties=z(1, 2),
                   initial_tie=z(1), lock_fatigue=np.asarray([fresh], np.int32))
        control = object.__new__(self.fgc.ChanceControl)
        with tempfile.TemporaryDirectory() as folder:
            control.control = Path(folder) / 'chance.json'
            return control.begin({'before': {'state': values}, 'chance': raw, 'stream_id': 's', 'request': 0}, layout)

    def test_mixed_suspension_saved_and_fresh_differ(self):
        """Wave check: a suspended turn's tape replays the SAVED copy (3, 1), never the fresh input (0, 2); a closed turn
        takes the fresh input. Single-field restore mutation: the same suspended capture whose state's lock_fatigue_draws
        alone is replaced by the fresh value gives a different tape, so the saved-copy assertion fails under it."""
        state = self.empty(1, seed=606)
        saved, fresh = [3, 1], [0, 2]
        paused = state._replace(pending_residual=state.pending_residual.at[0].set(True),
                                lock_fatigue_draws=state.lock_fatigue_draws.at[0].set(np.asarray(saved, np.int32)))
        self.assertEqual(self.control(paused, fresh)['lock_fatigue'], saved)
        self.assertEqual(self.control(state, fresh)['lock_fatigue'], fresh)
        mutated = paused._replace(lock_fatigue_draws=paused.lock_fatigue_draws.at[0].set(np.asarray(fresh, np.int32)))
        self.assertNotEqual(self.control(mutated, fresh)['lock_fatigue'], saved)
        with self.assertRaises(ValueError):
            self.control(state, [4, 0])


# ------------------------------------------------------------------------------------------------------------ planners

class PlannerPredicateTests(unittest.TestCase):
    """Both planners' W06 predicates on host records (no pins, no JAX)."""
    META = w06.transition_metadata()
    OWN_TEMPO_TABLE = {'secondary': {'own_tempo': [False, True]}}       # ability 1 (OWNTEMPO) blocks the Start

    @staticmethod
    def planners():
        from gpu_engine import chance_consumers, phase_d_chance
        return chance_consumers, phase_d_chance

    def test_uproar_holders(self):
        """(seat 0, seat 1): an existing uproar slot on any party member, or Uproar in the seat's own closed selected set.
        The column is reachable only when BOTH hold (the Uproar tie needs both Uproar events)."""
        none = lock_record()
        cases = [((none, [UPROAR], [UPROAR]), (True, True)),
                 ((none, [UPROAR], [SPLASH]), (True, False)),
                 ((none, [SPLASH], [UPROAR]), (False, True)),
                 ((none, [SPLASH], [SPLASH]), (False, False)),
                 ((lock_record(locked_move=[((1, 3, 3), UPROAR)]), [UPROAR], [SPLASH]), (True, True)),   # benched holder
                 ((lock_record(locked_move=[((0, 0, 0), THRASH)]), [SPLASH], [SPLASH]), (False, False))]  # other slot
        for planner in self.planners():
            for k, ((data, a, b), want) in enumerate(cases):
                with self.subTest(planner=planner.__name__, case=k):
                    self.assertEqual(planner._uproar_holders(self.META, data, [set(a), set(b)]), want)
            # A historical record without the leaves holds nothing.
            self.assertEqual(planner._uproar_holders(self.META, {}, [{SPLASH}, {UPROAR}]), (False, True))

    def test_lock_fatigue_seats(self):
        """Reachable only for a held lockedmove with counter <= 1 and trueDuration <= 1; failure controls (counter 2, aux
        2, another slot); the Own Tempo control (every reachable ability Own Tempo); a mixed ability set stays reachable."""
        def held(side=0, counter=1, aux=1, slot=0, mon=0):
            return lock_record(locked_move=[((side, mon, slot), THRASH)], locked_counter=[((side, mon, slot), counter)],
                               locked_aux=[((side, mon, slot), aux)])
        plain = [{0}, {0}]
        cases = [((held(), plain), (True, False)), ((held(side=1), plain), (False, True)),
                 ((held(mon=4), plain), (True, False)),
                 ((held(counter=2), plain), (False, False)), ((held(aux=2), plain), (False, False)),
                 ((held(slot=3), plain), (False, False)), ((lock_record(), plain), (False, False)),
                 ((held(), [{OWNTEMPO}, {0}]), (False, False)), ((held(), [{OWNTEMPO, 0}, {0}]), (True, False)),
                 (({}, plain), (False, False))]
        for planner in self.planners():
            for k, ((data, abilities), want) in enumerate(cases):
                with self.subTest(planner=planner.__name__, case=k):
                    self.assertEqual(planner._lock_fatigue_seats(self.OWN_TEMPO_TABLE, data, abilities), want)

    def test_constants_and_refusal_order(self):
        """Amended, not deleted: W13's residual_ties loop and its refusal stay; the Uproar column and the fatigue refusal
        follow it; the reserved-column loop skips column 3 only."""
        for planner in self.planners():
            with self.subTest(planner=planner.__name__):
                self.assertEqual(planner.UPROAR_RESIDUAL_TIES_COLUMN, 3)
                self.assertEqual(planner.LOCK_FATIGUE_REFUSAL, 'LOCK_FATIGUE_NATIVE_UNSUPPORTED')
                self.assertEqual(planner.RESIDUAL_TIES_KINDS, (('ingrain', 0), ('nightmare', 1), ('curse', 2)))
                self.assertEqual(planner.RESIDUAL_TIES_REFUSAL, 'RESIDUAL_TIES_NATIVE_ORDER_UNSUPPORTED')
                for name in ('lock_fatigue.0', 'lock_fatigue.1', 'residual_ties.3'):
                    self.assertIn(name, planner.CONSUMERS, name)
                text = Path(planner.__file__).read_text(encoding='utf-8')
                order = [text.index('holders = _residual_tie_holders(metadata, data, selected, participants, abilities)'),
                         text.index('return refuse(RESIDUAL_TIES_REFUSAL,'),
                         text.index('if replacement or not all(_uproar_holders(metadata, data, selected)):'),
                         text.index('fatigue_seats = _lock_fatigue_seats(t, data, abilities)'),
                         text.index('return refuse(LOCK_FATIGUE_REFUSAL,'),
                         text.index('if column in (UPROAR_RESIDUAL_TIES_COLUMN, RESIDUAL_TIES_TAUNT_COLUMN):')]
                self.assertEqual(order, sorted(order))
                self.assertEqual(text.count('return refuse(LOCK_FATIGUE_REFUSAL,'), 1)


class ConditionalLawTests(unittest.TestCase):
    """Step 5: the saved lock_fatigue copy refuses by name where the resumed residual can read it (no JAX)."""

    def test_reachable_sides(self):
        from gpu_engine import conditional_law as law
        self.assertEqual(law.SAVED_LOCK_FATIGUE_QUEUED_MEMBER, 'SAVED_LOCK_FATIGUE_QUEUED_MEMBER')
        def held(side, counter=1, aux=1, slot=0):
            return lock_record(locked_move=[((side, 2, slot), THRASH)], locked_counter=[((side, 2, slot), counter)],
                               locked_aux=[((side, 2, slot), aux)])
        self.assertEqual(law._saved_lock_fatigue_reachable({}), ())
        self.assertEqual(law._saved_lock_fatigue_reachable(lock_record()), ())
        self.assertEqual(law._saved_lock_fatigue_reachable(held(0)), (0,))
        self.assertEqual(law._saved_lock_fatigue_reachable(held(1)), (1,))
        self.assertEqual(law._saved_lock_fatigue_reachable(held(0, counter=2)), ())
        self.assertEqual(law._saved_lock_fatigue_reachable(held(0, aux=3)), ())
        self.assertEqual(law._saved_lock_fatigue_reachable(held(0, slot=3)), ())

    def test_refused_before_legality_and_law_replays_the_copy(self):
        text = source('conditional_law.py')
        self.assertLess(text.index('order_kinds = _saved_residual_ties_native_order(metadata, data)'),
                        text.index('fatigue_sides = _saved_lock_fatigue_reachable(data)'))
        self.assertLess(text.index('return refuse(SAVED_LOCK_FATIGUE_QUEUED_MEMBER,'),
                        text.index('from .transition import action_mask'))
        self.assertIn('elif name.startswith("lock_fatigue."):', text)


# --------------------------------------------------------------------------------------------------------- wave checks

class SaltTests(unittest.TestCase):
    def test_distinct_from_g01_3_3(self):
        """The salt is registered once in G01 section 3.3's allocation table and differs from every other registered
        salt there and from the base list (docs/gen3/g01_multi_hit.md)."""
        doc = (ROOT / 'docs' / 'gen3' / 'g01_multi_hit.md').read_text(encoding='utf-8')
        section = doc[doc.index('### 3.3 Allocation'):]
        section = section[:section.index('\n## ', 1) if '\n## ' in section[1:] else len(section)]
        table = [int(v) for v in re.findall(r'\*\*(\d{6,})\*\*', section)]
        self.assertEqual(table.count(SALT), 1)
        base = [271828, 1618033, 1414213, 314159, 1732050, 2236067, 2449489]
        others = [v for v in table if v != SALT] + base
        self.assertNotIn(SALT, others)
        self.assertFalse(982451653 <= SALT < 982451653 + 64)        # the per-field 982451653 + n family
        consts = module_constants('transition.py')
        self.assertEqual(consts['LOCK_FATIGUE_SALT'], SALT)
        used = {v for k, v in consts.items() if k.endswith('_SALT') and k != 'LOCK_FATIGUE_SALT'}
        used.add(module_constants('multihit.py')['MULTIHIT_SALT'])
        self.assertNotIn(SALT, used)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class StreamTests(unittest.TestCase):
    """Reference samples for fixed keys; old streams bit-identical; the sampled stream equals the None path."""

    def keys(self):
        import jax
        import jax.numpy as j
        from gpu_engine.state import empty_state
        state = empty_state(4, seed=1313)
        state = state._replace(replacement_count=j.arange(4, dtype=state.replacement_count.dtype))
        return state, jax.vmap(lambda key: jax.random.split(key, 2))(state.keys)[:, 1]

    def test_reference_law_for_fixed_keys(self):
        """The stream is fold_in(split key, 4358898), randint [0, 4) of shape (2,), restated here from G01 3.3."""
        import jax
        from gpu_engine import transition
        state, keys = self.keys()
        want = np.asarray(jax.vmap(lambda k: jax.random.randint(jax.random.fold_in(k, SALT), (2,), 0, BOUND))(keys))
        got = np.asarray(transition.sample_chance_inputs(state).lock_fatigue)
        self.assertEqual(got.shape, (4, 2))
        np.testing.assert_array_equal(got, want)
        np.testing.assert_array_equal(np.asarray(transition.lock_fatigue_chance(keys)), want)
        self.assertTrue(((got >= 0) & (got < BOUND)).all())

    def test_stream_determinism_and_full_domain_support(self):
        """Deterministic for fixed keys and attains every value in [0, 4) across a 64-lane batch."""
        from gpu_engine import transition
        from gpu_engine.state import empty_state
        state, _ = self.keys()
        first = np.asarray(transition.sample_chance_inputs(state).lock_fatigue)
        second = np.asarray(transition.sample_chance_inputs(state).lock_fatigue)
        np.testing.assert_array_equal(first, second)
        wide = np.asarray(transition.sample_chance_inputs(empty_state(64, seed=1313)).lock_fatigue)
        self.assertEqual(set(wide.reshape(-1).tolist()), {0, 1, 2, 3})

    def test_old_streams_bit_identical(self):
        """Every pre-W13 stream equals W13's predecessor reference (its own literal values); residual_ties and multihit
        are unchanged by the append."""
        import test_gpu_engine_gen3_w13 as w13
        from gpu_engine import multihit, transition
        state, keys = self.keys()
        ref = w13.PREDECESSOR_STREAM_REFERENCE
        np.testing.assert_array_equal(np.asarray(state.keys), np.asarray(ref['keys'], dtype=np.asarray(state.keys).dtype))
        sampled = transition.sample_chance_inputs(state)
        for field in w13.PREDECESSOR_STREAM_FIELDS:
            with self.subTest(field=field):
                got = np.asarray(getattr(sampled, field))
                np.testing.assert_array_equal(got, np.asarray(ref[field]).astype(got.dtype))
        np.testing.assert_array_equal(np.asarray(sampled.residual_ties), np.asarray(transition.residual_ties_chance(keys)))
        np.testing.assert_array_equal(np.asarray(sampled.multihit), np.asarray(multihit.multihit_chance(keys)))


# ------------------------------------------------------------------------------------ step-level suspension (wave checks)

BATONPASS = len(MOVES)


def baton_metadata():
    """Part a's metadata plus Baton Pass (appended, so every part-a move id is unchanged)."""
    meta = w06.transition_metadata()
    meta['vocabulary'] = dict(meta['vocabulary'], moves=list(MOVES) + ['batonpass'])
    meta['moves'] = list(meta['moves']) + [dict(id='batonpass', base_power=0, type=NORMAL, source_type='Normal',
                                                category='Status', pp=40, accuracy=True, priority=0,
                                                flags={'metronome': 1})]
    return meta


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SuspensionTests(w06.StepHarness, unittest.TestCase):
    """Side 0 (Speed 301) Baton Passes; side 1 (Speed 200) holds lockedmove Thrash with counter 1 and trueDuration 1 and
    stays queued; the turn pauses before the residual. Resuming, side 0 passes to bench slot 1 (action 4); side 1's
    locked Thrash runs; the residual ends the lock and starts fatigue confusion 2 + v from the SAVED copy."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.table = cls.t.tables_from_metadata(baton_metadata())

    A = np.asarray([[2, 0], [1, 3]], np.int32)          # step-1 input (saved on pause)
    B = 3 - A                                          # every later fresh input: different on every cell
    HOLDER = lock(1, 0, THRASH, 1, aux=1)

    def fatigue(self, values):
        import jax.numpy as j
        return self.chance(len(values))._replace(lock_fatigue=j.asarray(values, j.int32))

    def pause(self, edits=None):
        lanes = [(BATONPASS, merge(self.HOLDER, edits or {}))] * 2
        paused = self.play(self.build(lanes, foe_move=THRASH), self.fatigue(self.A))
        self.assertEqual(np.asarray(paused.pending_residual).tolist(), [True, True])
        np.testing.assert_array_equal(np.asarray(paused.lock_fatigue_draws), self.A)
        self.assertEqual(self.slot(paused, 'locked_counter', 1, 0).tolist(), [1, 1])     # no residual yet
        return paused

    def test_mixed_suspension_replays_the_saved_draw(self):
        paused = self.pause()
        resumed = self.play(paused, self.fatigue(self.B), actions=[[4, 0], [4, 0]])
        self.assertEqual(np.asarray(resumed.active)[:, 0].tolist(), [1, 1])
        self.assertEqual(np.asarray(resumed.pending_residual).tolist(), [False, False])
        self.assertFalse(self.slot(resumed, 'locked_move', 1, 0).any())
        self.assertEqual(self.at(resumed, 'confusion_counter', 1).tolist(), (2 + self.A[:, 1]).tolist())
        self.assertFalse(np.asarray(resumed.lock_fatigue_draws).any())                   # zeroed on completion

    def test_single_field_restore_mutation_fails_it(self):
        """Mutation "lock_fatigue_draws not restored on resume": the paused state's copy alone replaced by the fresh
        value gives 2 + B, so the assertion of the test above fails under it."""
        import jax.numpy as j
        paused = self.pause()
        mutated = self.play(paused._replace(lock_fatigue_draws=j.asarray(self.B, j.int32)), self.fatigue(self.A),
                            actions=[[4, 0], [4, 0]])
        got = self.at(mutated, 'confusion_counter', 1).tolist()
        self.assertEqual(got, (2 + self.B[:, 1]).tolist())
        self.assertNotEqual(got, (2 + self.A[:, 1]).tolist())

    def test_repeated_suspension_keeps_the_original_draw(self):
        """The recipient has 1 HP: the queued Thrash KOs it, a second pause of the same turn (replacement_count 1). The
        saved copy is still A, not resume 1's fresh B. Resume 2 (fresh B again; bench slot 2, action 5) completes the
        turn: confusion 2 + A, the copy zeroed. Negative control: a copy B saved at pause 1 survives pause 2."""
        import jax.numpy as j
        paused = self.pause({'hp': [((0, 1), 1)]})
        second = self.play(paused, self.fatigue(self.B), actions=[[4, 0], [4, 0]])
        self.assertEqual(np.asarray(second.hp)[:, 0, 1].tolist(), [0, 0])
        self.assertEqual(np.asarray(second.pending_residual).tolist(), [True, True])
        self.assertEqual(np.asarray(second.replacement_count).tolist(), [1, 1])
        np.testing.assert_array_equal(np.asarray(second.lock_fatigue_draws), self.A)
        swapped = self.play(paused._replace(lock_fatigue_draws=j.asarray(self.B, j.int32)), self.fatigue(self.A),
                            actions=[[4, 0], [4, 0]])
        np.testing.assert_array_equal(np.asarray(swapped.lock_fatigue_draws), self.B)
        third = self.play(second, self.fatigue(self.B), actions=[[5, 0], [5, 0]])
        self.assertEqual(np.asarray(third.pending_residual).tolist(), [False, False])
        self.assertEqual(self.at(third, 'confusion_counter', 1).tolist(), (2 + self.A[:, 1]).tolist())
        self.assertFalse(np.asarray(third.lock_fatigue_draws).any())

    def test_closed_turn_reads_the_fresh_draw_and_none_path(self):
        """No pause: the fresh input is read; the sampled stream and the None path give the same state."""
        import jax
        lanes = [(TACKLE, lock(0, 0, THRASH, 1, aux=1))] * 4
        state = self.build(lanes)
        out = self.play(state, self.fatigue([[3, 0], [0, 0], [1, 0], [2, 0]]))
        self.assertEqual(self.at(out, 'confusion_counter', 0).tolist(), [5, 2, 3, 4])
        keys = jax.vmap(lambda key: jax.random.split(key, 2))(state.keys)[:, 1]
        sampled = np.asarray(self.t.lock_fatigue_chance(keys))
        a = self.play(state, self.fatigue(sampled))
        b = self.play(state, self.chance(4)._replace(lock_fatigue=None))
        for field in a._fields:
            with self.subTest(field=field):
                np.testing.assert_array_equal(np.asarray(getattr(a, field)), np.asarray(getattr(b, field)))


# ------------------------------------------------------------------------------------------- plan_for_state (both planners)

PLANNER_ACTIONS = (0, 1)
PLANNER_CAP = 100_000_000


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PlannerTests(w06.StepHarness, unittest.TestCase):
    """Both planners through the real plan_for_state, both Speed orders. EXPECTED TO FAIL until the source / domain pins
    (chance_consumers_pins.py, phase_d_chance.SOURCE_PINS / DOMAIN_PINS) are advanced for this batch's files: every plan
    then refuses first with CONSUMER_SOURCE_DRIFT / CONSUMER_DOMAIN_DRIFT (named in the failure message). Side 0 uses
    slot 0, side 1 slot 1 (PLANNER_ACTIONS).

    A root holding a live lock is refused by the input mapper (future_state's LOCK_UNREPRESENTED) before any planner
    predicate runs, so the planners' LOCK_FATIGUE_NATIVE_UNSUPPORTED is defence in depth (checked on host records in
    PlannerPredicateTests); through plan_for_state the fatigue lane, its failure control (counter 2) and its Own Tempo
    control are all refused by name, never planned."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from gpu_engine import chance_consumers, future_state, phase_d_chance
        from test_gpu_engine_chance_consumers import table
        from test_gpu_engine_future_state import FAKE
        cls.planners = (chance_consumers, phase_d_chance)
        cls.mapping, cls.fake = future_state, FAKE
        cls.host_rows = staticmethod(table)
        cls.meta = w06.transition_metadata()

    def root(self, lanes, foe_moves=None):
        import jax.numpy as j
        s = self.build(lanes)
        moves = np.array(s.moves)
        fill = (SPLASH, TACKLE, PROTECT, w06.REST, w06.DEFENSECURL)
        for lane in range(len(lanes)):
            m0 = int(moves[lane, 0, 0, 0])
            moves[lane, 0, :, 1:] = [m for m in fill if m != m0][:3]
            m1 = int(foe_moves[lane]) if (foe_moves and lane < len(foe_moves) and foe_moves[lane] is not None) else SPLASH
            other = [m for m in (TACKLE, PROTECT, w06.REST, w06.DEFENSECURL, SPLASH) if m != m1][:3]
            moves[lane, 1, :, 0] = other[0]
            moves[lane, 1, :, 1] = m1
            moves[lane, 1, :, 2] = other[1]
            moves[lane, 1, :, 3] = other[2]
        return s._replace(moves=j.asarray(moves, dtype=s.moves.dtype))

    def plan(self, planner, state, lane, native=True):
        native_input = None
        if native:
            native_input = self.mapping.native_input_from_jax(state, lane, self.meta, module=self.fake)
            self.assertIsInstance(native_input, self.mapping.NativeInput, getattr(native_input, 'gaps', native_input))
        return planner.plan_for_state(state, lane, PLANNER_ACTIONS, self.host_rows(self.meta), self.meta, cap=PLANNER_CAP,
                                      native_input=native_input)

    def test_uproar_column_and_fatigue_both_speed_orders(self):
        """'axis' = residual_ties.3 active (both seats use Uproar), lock_fatigue inactive; 'inactive' = residual_ties.3 and
        lock_fatigue inactive (one-seat Uproar, Thrash started this step on both seats: it cannot end at this residual)."""
        members = [(UPROAR, UPROAR, 'axis'), (UPROAR, None, 'inactive'), (SPLASH, UPROAR, 'inactive'),
                   (THRASH, THRASH, 'inactive'), (TACKLE, None, 'inactive')]
        for faster in (False, True):
            lanes = [(move, FASTER_FOE if faster else {}) for move, _, _ in members]
            state = self.root(lanes, [foe for _, foe, _ in members])
            for planner in self.planners:
                for lane, (move, foe, want) in enumerate(members):
                    with self.subTest(planner=planner.__name__, lane=lane, move=MOVES[move], foe_faster=faster):
                        out = self.plan(planner, state, lane)
                        codes = [g.code for g in getattr(out, 'gaps', ())]
                        self.assertNotIn('LOCK_FATIGUE_NATIVE_UNSUPPORTED', codes)
                        self.assertIsInstance(out, planner.ConsumerPlan, codes)
                        axes = {axis.coordinate: axis for axis in out.law.axes}
                        self.assertEqual(axes['residual_ties.3'].inactive_reason is None, want == 'axis')
                        for s in range(2):
                            self.assertIsNotNone(axes[f'lock_fatigue.{s}'].inactive_reason)

    def test_live_lock_roots_are_refused_by_name(self):
        """The fatigue lane (counter 1, trueDuration 1), its failure control (counter 2) and Own Tempo control, and a held
        Uproar: refused (the mapper's LOCK_UNREPRESENTED), never a ConsumerPlan, in both Speed orders."""
        held = lock(0, 0, THRASH, 1, aux=1)
        members = [held, lock(0, 0, THRASH, 2, aux=2), merge(held, {'ability': [((0, 0), OWNTEMPO)]}),
                   lock(0, 3, UPROAR, 2)]
        for faster in (False, True):
            state = self.root([(TACKLE, merge(edit, FASTER_FOE) if faster else edit) for edit in members])
            for planner in self.planners:
                for lane in range(len(members)):
                    with self.subTest(planner=planner.__name__, lane=lane, foe_faster=faster):
                        out = self.plan(planner, state, lane, native=False)
                        self.assertIsInstance(out, self.mapping.Refused, type(out).__name__)
                        self.assertIn('LOCK_UNREPRESENTED', [g.code for g in out.gaps])


if __name__ == '__main__':
    unittest.main()
