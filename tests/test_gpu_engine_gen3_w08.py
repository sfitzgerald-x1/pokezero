"""Gen 3 batch W08 (M07: Future Sight, Doom Desire) through the real step.

Binding rulings: docs/gen3/WIRE-RULINGS.md "M07: delayed attacks" (rules 1-4 and the Proof list), X11 (item-aware
accuracy), X12 (order 11, slot subOrder 3, own tie coordinate), X14 (the delayed hit's Update and victory check before the
next handler), X23 (whole-number Substitute). Module: gpu_engine/future_attack.py (frozen; its WIRE CONTRACT).

Engine changes under test:
- gpu_engine/state.py: future_counter / future_move / future_damage / future_source ([B,2], the TARGET side's slot,
  future_source -1 when empty) and delayed_accuracy_draws (the one saved suspended-turn copy), appended after W05's
  multihit_draws (positions 84-88);
- gpu_engine/transition.py: ChanceInputs.delayed_accuracy ([B,2], bound 100, salt 3741657, indexed by the landing target's
  side); the use site (future_attack.use_damage / start, after the TryMove gates and before accuracy / Protect, the user's
  85 + draws[s][5] roll, no crit, the target side's slot; a busy slot fails and keeps it); the order-11 pass (after the
  order-10 list, before Perish; Speed order with residual_ties column 6 on a tie; future_attack.residual with the real
  Substitute, item, stages, Compound Eyes and Sand Veil; no Endure / Protect / Wonder Guard / immunity; the HP write; its
  own Update point (_lum_update on the landed lanes); a delayed KO QUEUED until the next Residual handler that is not an
  expiry, as the Perish pass's queue: verdict W08 AMEND, sim/battle.ts:530-537 against 578-583);
- gpu_engine/chance_consumers.py, phase_d_chance.py, conditional_law.py: whole-root refusals on named predicates;
- gpu_engine/future_state.py: FIELD_POLICY / NATIVE_PATHS / SHAPES rows and the live-slot refusal.

Harness: tests/test_gpu_engine_gen3_w03.py's StepHarness (320-HP level-100 lanes, every stat 200, side 0 faster at Speed
301, both Normal, slot-0 moves, side 1 Splash unless stated; damage-roll draw 15 = x100/100, no crit). Stored damage at that
harness (sim/battle-actions.ts:1776 base, data/mods/gen3/scripts.ts:82 +2, :130 randomizer, '???' no STAB / neutral):
Future Sight floor(floor(42*80*200/200)/50)+2 = 69; Doom Desire floor(42*120*200/200/50)+2 = 102; at roll 85 (draw 0)
floor(69*85/100) = 58.

Mutation negatives (each names the test that fails on it):
- impact at order < 10 (before Leftovers): ImpactOrderTests.test_leftovers_at_order_ten_runs_before_the_impact;
- impact after Perish (order > 12): QueuedFaintTests.test_both_last_members_and_perish (lane 4: winner 2, not 1);
- tie from the ordinary / effect draws, or a column other than 6: TieTests (both) and
  tests/test_gpu_engine_residual_order.py OrderElevenTests.test_the_tie_is_column_six_of_residual_ties_and_never_an_ordinary_draw;
- a use-time failure that reads draws[s][5] or replaces the slot: UseTests.test_a_busy_slot_fails_keeps_it_and_reads_no_roll;
- damage recalculated at impact: ImpactTests.test_stored_damage_is_not_recalculated;
- delayed_accuracy indexed by the source side: ImpactTests.test_accuracy_reads_the_target_sides_column;
- Endure (or Protect) applied to the impact: ImpactTests.test_endure_and_protect_do_not_apply;
- a fainted slot hit: ImpactOrderTests.test_a_fainted_slot_is_not_hit and SourceTests.test_the_pass_reads_the_current_hp;
- the post-impact Update point omitted: UpdatePointTests.test_the_impact_has_its_own_update_point;
- delayed_accuracy_draws not restored on resume: SuspendedReplayTests;
- a planner that neither refuses nor declares: PlannerTests;
- future_source defaulting to 0: StateLayoutTests.test_empty_state_defaults and UseTests.test_source_is_the_users_party_index.
Reviewer amendments (verdict W08):
- the impact's HP line as HP_ACTION: NegativeItemTimingSourceTests and tests/test_gpu_engine_gen3_w08_public.py
  NegativeItemTimingTests;
- no Forecast after a delayed KO: ForecastOnDelayedKoTests (state) and the public file's ForecastPublicTests;
Verdict W08 AMEND (the delayed KO is queued; Forecast and boost clearing at the actual faint resolution):
- the battle-ended gate re-taken per order-11 callback, or the Perish pass skipping a queued KO's battle:
  QueuedFaintTests.test_both_last_members_and_perish (lanes 0, 1, 3) and ImpactOrderTests.test_a_lethal_impact_stays_queued_through_perish;
- a Perish tick that does not end NOT resolving the queue (no checkWin before the next holder):
  QueuedFaintTests.test_both_last_members_and_perish (lane 4);
- a non-expiring order-11 visit NOT resolving the queue: QueuedFaintTests (lane 2) and TieTests;
- the queued KO's suppression ended at the hit (hp > 0 as the suppression test): QueuedFaintTests.test_a_queued_suppressor_still_suppresses;
- the queued source's copied ability or accuracy stage dropped at the hit: QueuedFaintTests.test_a_queued_source_keeps_its_ability_and_stage;
- Forecast run at the hit (before the resolution boundary): the public file's ForecastPublicTests.test_the_forecast_folds_at_the_faint_resolution.
- a fainted / switched-out source's Compound Eyes dropped, read from a stale copy, or its stage retained:
  CompoundEyesSourceTests and SuspendedSlotTests;
- the slot not kept across a suspended turn: SuspendedSlotTests;
- a planner declaring delayed coordinates without certification, or dropping its refusal: CertificationGateTests.

Wave 3 integration refits (onto W13 and W05): the layout assertions name the integrated positions, the order-11 tie is
always W13's resolved residual_ties column 6 (the interim no-residual_ties branch is gone), and CertificationGateTests
reads the registered delayed_accuracy coordinates.
"""
import ast
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w03 as w03  # noqa: E402
from test_gpu_engine_gen3_w03 import HAS_JAX, NORMAL, PSYCHIC, SPLASH, TACKLE, PROTECT, ENDURE, hp  # noqa: E402

STEEL = w03.TYPES.index('steel')
DARK = w03.TYPES.index('dark')
BATONPASS = len(w03.TRANSITION_MOVES)            # 13
FUTURESIGHT = BATONPASS + 1                      # 14
DOOMDESIRE = BATONPASS + 2                       # 15
MOVES = [*w03.TRANSITION_MOVES, 'batonpass', 'futuresight', 'doomdesire']
ABILITIES = [*w03.T_ABILITIES, 'compoundeyes']
COMPOUNDEYES = ABILITIES.index('compoundeyes')
ITEMS = ['_none', 'leftovers', 'brightpowder']
LEFTOVERS, BRIGHTPOWDER = 1, 2
FS_DAMAGE, DD_DAMAGE, FS_DAMAGE_ROLL85 = 69, 102, 58
DELAYED_ACCURACY_SALT, DELAYED_ACCURACY_BOUND = 3741657, 100
TEST = 'tests/test_gpu_engine_gen3_w08.py'


def transition_metadata():
    """The W03 metadata plus Baton Pass, Future Sight (data/mods/gen4/moves.ts:553-588: Psychic, Special, accuracy 90,
    base power 80, pp 15, flags metronome / futuremove) and Doom Desire (data/mods/gen3/moves.ts:218-250 over
    data/mods/gen4/moves.ts:331-334: Steel, Physical in Gen 3, accuracy 85, base power 120, pp 5); Compound Eyes; Bright
    Powder; Psychic's immunity on Dark (the Gen 3 chart)."""
    meta = w03.transition_metadata()
    row = lambda name, power, typ, category, accuracy, flags, pp: dict(
        id=name, base_power=power, type=typ, source_type=w03.TYPES[typ].title(), category=category, pp=pp,
        accuracy=accuracy, priority=0, flags=flags)
    future = {'metronome': 1, 'futuremove': 1}
    meta['moves'] = [*meta['moves'], row('batonpass', 0, NORMAL, 'Status', True, {'metronome': 1}, 40),
                     row('futuresight', 80, PSYCHIC, 'Special', 90, future, 15),
                     row('doomdesire', 120, STEEL, 'Physical', 85, future, 5)]
    meta['vocabulary'] = dict(meta['vocabulary'], moves=MOVES, abilities=ABILITIES, items=ITEMS)
    chart = np.asarray(meta['type_chart'])
    chart[PSYCHIC - 1, DARK - 1] = 0
    meta['type_chart'] = chart.tolist()
    return meta


FORECAST = len(ABILITIES)                        # appended by forecast_metadata
CLOUDNINE = len(ABILITIES) + 1
CASTFORM = len(w03.transition_metadata()['vocabulary']['species'])
WATER = w03.TYPES.index('water')
RAIN = 1                                         # gpu_engine/weather.py: NONE, RAIN, SUN, SAND, HAIL = range(5)


def forecast_metadata():
    """transition_metadata() plus Forecast, Cloud Nine and Castform (appended, so every other id is unchanged). The
    weather table reads Cloud Nine as a suppressor and the forecast table finds Castform (gpu_engine/weather.py
    from_metadata, gpu_engine/forecast.py from_metadata)."""
    meta = transition_metadata()
    vocab = meta['vocabulary']
    meta['vocabulary'] = dict(vocab, abilities=[*vocab['abilities'], 'forecast', 'cloudnine'],
                              species=[*vocab['species'], 'castform'])
    assert meta['vocabulary']['abilities'].index('forecast') == FORECAST
    assert meta['vocabulary']['species'].index('castform') == CASTFORM
    return meta


SANDVEIL = len(ABILITIES) + 2                    # appended by queue_metadata
SAND = 3                                         # gpu_engine/weather.py: NONE, RAIN, SUN, SAND, HAIL = range(5)


def queue_metadata():
    """forecast_metadata() plus Sand Veil (appended, so every other id is unchanged); the weather table reads it
    (gpu_engine/weather.py from_metadata: sand_veil)."""
    meta = forecast_metadata()
    vocab = meta['vocabulary']
    meta['vocabulary'] = dict(vocab, abilities=[*vocab['abilities'], 'sandveil'])
    assert meta['vocabulary']['abilities'].index('sandveil') == SANDVEIL
    return meta


def forecast_lanes():
    """Shared with tests/test_gpu_engine_gen3_w08_public.py. Side 0's active is a Forecast Castform (Normal, the
    suppressed forme) in permanent rain (weather_counter 0); side 1's active is a Cloud Nine holder. Both slots due
    (side 0's source is side 1's party 0 and vice versa). Both visits expire, so a delayed KO stays queued through both
    and resolves after the order-11 pass (verdict W08 AMEND): Castform re-forms there, after both hits.
    0: side 0 faster: callback 1 hits Castform (69), callback 2 faints the 50-HP Cloud Nine holder -> Castform-Rainy;
    1: side 1 faster: callback 1 faints Cloud Nine (queued: it still suppresses), callback 2 hits the still-Normal
       Castform (the stored 69), then the faint resolves -> Castform-Rainy;
    2: control, the Cloud Nine holder survives (320 -> 251): no forme change;
    3: control, no weather: Cloud Nine faints, Castform stays Normal."""
    castform = {'species': [((0, 0), CASTFORM)], 'ability': [((0, 0), FORECAST)], 'base_ability': [((0, 0), FORECAST)]}
    nine = lambda h: {'ability': [((1, 0), CLOUDNINE)], 'base_ability': [((1, 0), CLOUDNINE)], 'hp': [((1, 0), h)]}
    rain = {'weather': [((), RAIN)], 'weather_counter': [((), 0)]}
    both = merge(slot(0), slot(1), castform)
    return [(SPLASH, merge(both, nine(50), rain)),
            (SPLASH, merge(both, nine(50), rain, {'stats': [((1, 0, 5), 400)]})),
            (SPLASH, merge(both, nine(320), rain)),
            (SPLASH, merge(both, nine(50)))]


def merge(*edits):
    out = {}
    for edit in edits:
        for field, writes in edit.items():
            out.setdefault(field, []).extend(writes)
    return out


def slot(side, move=FUTURESIGHT, damage=FS_DAMAGE, counter=1, source=0):
    """A futuremove slot condition on `side` (the landing target's side); `source` is the user's party index on the
    other side. counter 1: the impact is due at this step's residual."""
    return {'future_counter': [((side,), counter)], 'future_move': [((side,), move)],
            'future_damage': [((side,), damage)], 'future_source': [((side,), source)]}


SUB = lambda h, side=1: {'substitute_hp': [((side, 0), h)]}
DARKNESS = {'types': [((1, 0, 0), DARK)]}
LAST_MON = lambda side: {'hp': [((side, k), 0) for k in range(1, 6)]}


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class W08Harness(w03.StepHarness):
    """The W03 step harness over this batch's table; chance() carries the delayed_accuracy stream explicitly."""
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.table = cls.t.tables_from_metadata(transition_metadata())

    def chance(self, n, accuracy=0, crit=15, roll=15, delayed=0):
        """`delayed`: side 1's delayed_accuracy column per lane (int or list; side 0's is 0), or an [n, 2] array."""
        import jax.numpy as j
        base = super().chance(n, accuracy=accuracy, crit=crit, roll=roll)
        d = np.asarray(delayed, np.int32)
        if d.ndim < 2:
            d = np.stack([np.zeros(n, np.int32), np.broadcast_to(d, (n,))], axis=1)
        return base._replace(delayed_accuracy=j.asarray(d, j.int32))

    def play(self, s, chance, table=None, actions=None):
        import jax.numpy as j
        a = j.zeros((s.hp.shape[0], 2), j.int32) if actions is None else j.asarray(actions, j.int32)
        out = self.step(s, a, self.table if table is None else table, chance)
        self.assertFalse(bool(np.asarray(out.invalid_actions).any()), np.asarray(out.invalid_actions))
        return out.state

    def leaves(self, s, side):
        return [np.asarray(getattr(s, name))[:, side].tolist()
                for name in ('future_counter', 'future_move', 'future_damage', 'future_source')]


class FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m07.json: batch W08 admits exactly the two moves, retires nothing, and refuses Focus Band and
    King's Rock against each MOVE subject (W21 retires W08:futuresight / W08:doomdesire with column 12)."""
    def test_fragment(self):
        import json
        doc = json.loads((ROOT / 'gpu_engine' / 'ported' / 'm07.json').read_text(encoding='utf-8'))
        self.assertEqual((doc['schema'], doc['batch']), ('pokezero.ported.fragment.v1', 'W08'))
        self.assertEqual([r['id'] for r in doc['moves']], ['doomdesire', 'futuresight'])
        self.assertEqual({r['test'] for r in doc['moves']}, {TEST})
        self.assertEqual((doc['abilities'], doc['items'], doc['retires']), ([], [], []))
        self.assertEqual(doc['noop'], {'moves': [], 'abilities': [], 'items': []})
        self.assertEqual({r['id']: (r['kind'], r['invalid_with']) for r in doc['conditional']},
                         {m: ('move', {'items': ['focusband', 'kingsrock']}) for m in ('doomdesire', 'futuresight')})
        for rule in doc['conditional']:
            self.assertIn('W21', rule['reason']);self.assertIn('column 12', rule['reason'])


class StateLayoutTests(unittest.TestCase):
    """The five leaves, appended after W05's multihit_draws in row order (84-88); the stream appended after multihit (11)."""
    def test_state_fields_are_appended_in_row_order(self):
        tree = ast.parse((ROOT / 'gpu_engine' / 'state.py').read_text(encoding='utf-8'))
        state = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == 'BattleState')
        fields = [s.target.id for s in state.body if isinstance(s, ast.AnnAssign)]
        self.assertEqual(fields[83:89], ['multihit_draws', 'future_counter', 'future_move', 'future_damage',
                                         'future_source', 'delayed_accuracy_draws'])
        source = (ROOT / 'gpu_engine' / 'state.py').read_text(encoding='utf-8')
        self.assertIn('future_source=jnp.full((b,2),-1,jnp.int32)', source)

    def test_chance_stream_is_appended_last_with_default_none(self):
        tree = ast.parse((ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8'))
        chance = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == 'ChanceInputs')
        fields = [s for s in chance.body if isinstance(s, ast.AnnAssign)]
        self.assertEqual([f.target.id for f in fields][10:], ['multihit', 'delayed_accuracy', 'lock_fatigue', 'item_pick'])
        self.assertIsNone(fields[11].value.value)
        self.assertIsNone(fields[12].value.value)
        consts = {t.id: ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                  for t in n.targets if isinstance(t, ast.Name) and t.id.startswith('DELAYED_ACCURACY_')}
        self.assertEqual(consts, {'DELAYED_ACCURACY_SALT': DELAYED_ACCURACY_SALT,
                                  'DELAYED_ACCURACY_BOUND': DELAYED_ACCURACY_BOUND})

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_empty_state_defaults(self):
        from gpu_engine.state import empty_state
        s = empty_state(3)
        for name in ('future_counter', 'future_move', 'future_damage', 'delayed_accuracy_draws'):
            self.assertEqual(np.asarray(getattr(s, name)).tolist(), [[0, 0]] * 3, name)
            self.assertEqual(np.asarray(getattr(s, name)).dtype, np.int32, name)
        self.assertEqual(np.asarray(s.future_source).tolist(), [[-1, -1]] * 3)
        self.assertEqual(np.asarray(s.future_source).dtype, np.int32)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_future_state_policy_rows(self):
        from gpu_engine import future_state as fs
        self.assertEqual(fs.FUTURE_SLOT_FIELDS, ('future_counter', 'future_move', 'future_damage', 'future_source'))
        for name in (*fs.FUTURE_SLOT_FIELDS, fs.DELAYED_ACCURACY_FIELD):
            self.assertIn(name, fs.FIELD_POLICY);self.assertIn(name, fs.NATIVE_PATHS)
            self.assertEqual(fs.SHAPES[name], (2,))
        self.assertIn('Refuse any nonzero future_counter', fs.FIELD_POLICY['future_counter'])
        self.assertEqual(fs.FUTURE_SLOT_DEFAULTS['future_source'], -1)
        source = (ROOT / 'gpu_engine' / 'future_state.py').read_text(encoding='utf-8')
        self.assertIn('"FUTURE_SLOT_UNREPRESENTED", FUTURE_SLOT_REASON', source)


class SourceTests(unittest.TestCase):
    """transition.py's two W08 sites on its AST (no JAX)."""
    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')
        tree = ast.parse(cls.source)
        cls.fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'step_with_chance')
        cls.block = next(n for n in cls.fn.body if isinstance(n, ast.If)
                         and ast.unparse(n.test) == 'table.future_attack is not None')
        cls.text = ast.unparse(cls.block)

    def test_the_use_site_writes_the_target_sides_slot(self):
        for leaf in ('future_counter', 'future_move', 'future_damage', 'future_source'):
            self.assertIn(f'{leaf}=work.{leaf}.at[rows,foe].set(', self.source)
        self.assertIn('counter=work.future_counter[rows,foe]', self.source)
        self.assertIn('acts=acts & ~_w08_future', self.source)
        self.assertIn('roll=85+chance[:,5])', self.source)

    def test_the_pass_reads_the_current_hp(self):
        self.assertIn('target_hp=_active(work.hp, work, side)', self.text)
        self.assertIn('delayed.residual(_w08_table, delayed_accuracy_draws[rows, side]', self.text)
        # W07 supplies the occupant's semi-invulnerability; W11 the stored source's Lock-On (its bypass and sure hit).
        self.assertIn('invulnerable=_w08_invulnerable', self.text)
        self.assertIn('_w08_invulnerable = _w08_invulnerable & ~_w11_delayed_sure', self.text)
        self.assertIn('sure_hit=_w11_delayed_sure', self.text)
        self.assertIn('held_table=table.held_extra', self.text)
        self.assertNotIn('endur', self.text.lower())
        self.assertNotIn('focus_band', self.text)

    def test_save_and_resume_follow_the_random_power_pattern(self):
        self.assertIn('delayed_accuracy_draws=jnp.where(resuming[:,None],state.delayed_accuracy_draws,'
                      'delayed_accuracy_draws)', self.source)
        self.assertIn('delayed_accuracy_draws=jnp.where(defer_residual[:,None],delayed_accuracy_draws,0)', self.source)
        # Repeated suspension saves the replayed (original) value: the saved local is the resumed one, never re-drawn.
        resumed = self.source.index('delayed_accuracy_draws=jnp.where(resuming')
        saved = self.source.index('delayed_accuracy_draws=jnp.where(defer_residual')
        between = self.source[resumed + 10:saved]
        self.assertNotIn('delayed_accuracy_draws=', between.replace('_w08_', ''))


class UseTests(W08Harness, unittest.TestCase):
    def test_use_stores_damage_in_the_target_sides_slot_and_hits_nothing(self):
        """Lanes: 0 Future Sight; 1 Doom Desire; 2 Future Sight into a Dark target (Psychic-immune; '???' at use, so it
        sets up: Try precedes immunity, data/mods/gen3/scripts.ts:302, :333); 3 into Protect (Try precedes TryHit, :391);
        4 into an 80-HP Substitute; 5 at roll 85. After the step the slot has ticked once (3 -> 2), nothing was hit."""
        import jax.numpy as j
        lanes = [(FUTURESIGHT, {}), (DOOMDESIRE, {}), (FUTURESIGHT, DARKNESS),
                 (FUTURESIGHT, {'moves': [((1, 0, 0), PROTECT)]}), (FUTURESIGHT, SUB(80)), (FUTURESIGHT, {})]
        state = self.build(lanes)
        chance = self.chance(6)
        d = np.asarray(chance.draws).copy();d[5, 0, 5] = 0
        out = self.play(state, chance._replace(draws=j.asarray(d)))
        self.assertEqual(self.leaves(out, 1), [[2] * 6, [FUTURESIGHT, DOOMDESIRE] + [FUTURESIGHT] * 4,
                                               [FS_DAMAGE, DD_DAMAGE, FS_DAMAGE, FS_DAMAGE, FS_DAMAGE, FS_DAMAGE_ROLL85],
                                               [0] * 6])
        self.assertEqual(self.leaves(out, 0), [[0] * 6, [0] * 6, [0] * 6, [-1] * 6])
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [320] * 6)
        self.assertEqual(self.at(out, 'substitute_hp', 1).tolist(), [0, 0, 0, 0, 80, 0])

    def test_stored_damage_equals_the_module_law(self):
        """The stored value is future_attack.use_damage at the use-time stats (the module's law, unit-tested there)."""
        import jax.numpy as j
        from gpu_engine import future_attack
        meta = transition_metadata()
        t = future_attack.from_metadata(meta)
        user = j.asarray([[320, 200, 200, 200, 200, 301]] * 2, j.int32)
        target = j.asarray([[320, 200, 200, 200, 200, 200]] * 2, j.int32)
        zero = j.zeros((2, 7), j.int32)
        want = future_attack.use_damage(t, j.asarray([FUTURESIGHT, DOOMDESIRE]), level=j.asarray([100, 100]),
                                        attacker_stats=user, defender_stats=target, attacker_boosts=zero,
                                        defender_boosts=zero, roll=100)
        self.assertEqual(np.asarray(want).tolist(), [FS_DAMAGE, DD_DAMAGE])

    def test_a_busy_slot_fails_keeps_it_and_reads_no_roll(self):
        """gen4/moves.ts:559: a busy slot fails before getDamage (:568), so the existing condition stays and no damage
        roll is read: the same lanes under damage-roll draws 0 and 15 give bitwise the same state. Positive control: a
        free slot stores 58 at draw 0 and 69 at draw 15."""
        busy = slot(1, move=DOOMDESIRE, damage=7, counter=3, source=2)
        state = self.build([(FUTURESIGHT, busy), (DOOMDESIRE, busy), (FUTURESIGHT, {}), (FUTURESIGHT, {})])
        outs = []
        for roll in (0, 15):
            outs.append(self.play(state, self.chance(4, roll=roll)))
        a, b = outs
        self.assertEqual(self.leaves(a, 1)[:4], [[2, 2, 2, 2], [DOOMDESIRE, DOOMDESIRE, FUTURESIGHT, FUTURESIGHT],
                                                 [7, 7, FS_DAMAGE_ROLL85, FS_DAMAGE_ROLL85], [2, 2, 0, 0]])
        self.assertEqual(self.leaves(b, 1)[2], [7, 7, FS_DAMAGE, FS_DAMAGE])
        for field in a._fields:
            with self.subTest(field=field):
                np.testing.assert_array_equal(np.asarray(getattr(a, field))[:2], np.asarray(getattr(b, field))[:2])

    def test_source_is_the_users_party_index(self):
        """future_source is a party identity (M07 rule 3): a user at party index 2 stores 2."""
        state = self.build([(FUTURESIGHT, {'active': [((0,), 2)]}), (FUTURESIGHT, {})])
        out = self.play(state, self.chance(2))
        self.assertEqual(np.asarray(out.future_source)[:, 1].tolist(), [2, 0])

    def test_the_impact_lands_at_the_end_of_turn_t_plus_2(self):
        """3 -> 2 -> 1 -> 0 (sim/battle.ts:530-537): used in turn 1, hits at the end of turn 3; the repeated uses in turns
        2 and 3 fail on the busy slot. The slot is then empty (move 0, damage 0, source -1)."""
        s = self.build([(FUTURESIGHT, {})] * 2)
        counters, hps = [], []
        for _ in range(3):
            s = self.play(s, self.chance(2))
            counters.append(np.asarray(s.future_counter)[:, 1].tolist());hps.append(self.at(s, 'hp', 1).tolist())
        self.assertEqual(counters, [[2, 2], [1, 1], [0, 0]])
        self.assertEqual(hps, [[320, 320], [320, 320], [320 - FS_DAMAGE] * 2])
        self.assertEqual(self.leaves(s, 1), [[0, 0], [0, 0], [0, 0], [-1, -1]])


class ImpactTests(W08Harness, unittest.TestCase):
    def test_accuracy_reads_the_target_sides_column(self):
        """delayed_accuracy[target side] < stored accuracy (gen4/scripts.ts:169). Lanes 0-5 target side 1: [99, 0] hits
        (the source side's 99 is not read), [0, 99] misses, 89 hits / 90 misses (Future Sight), 84 hits / 85 misses
        (Doom Desire). Lanes 6-7 target side 0 (source side 1): [0, 99] hits, [99, 0] misses."""
        lanes = [(SPLASH, slot(1))] * 4 + [(SPLASH, slot(1, DOOMDESIRE, DD_DAMAGE))] * 2 + [(SPLASH, slot(0))] * 2
        delayed = np.asarray([[99, 0], [0, 99], [0, 89], [0, 90], [0, 84], [0, 85], [0, 99], [99, 0]], np.int32)
        out = self.play(self.build(lanes), self.chance(8, delayed=delayed))
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [251, 320, 251, 320, 218, 320, 320, 320])
        self.assertEqual(self.at(out, 'hp', 0).tolist(), [320] * 6 + [251, 320])
        self.assertEqual(np.asarray(out.future_counter).tolist(), [[0, 0]] * 8)
        self.assertEqual(np.asarray(out.future_source).tolist(), [[-1, -1]] * 8)

    def test_item_stages_and_abilities_at_impact(self):
        """X11 at impact: Bright Powder on the occupant (90 x 0.9 = 81: roll 80 hits, 81 misses); the source's CURRENT
        accuracy -1 (67 hits, 68 misses); the source's Compound Eyes from the bench (party 2; roll 99 hits; control 99
        misses without it). A benched member's ability equals its base ability (entry.depart restores it), so both are
        written."""
        powder = {'item': [((1, 0), BRIGHTPOWDER)]}
        blind = {'boosts': [((0, 0, 5), -1)]}
        eyes = merge(slot(1, source=2), {'ability': [((0, 2), COMPOUNDEYES)], 'base_ability': [((0, 2), COMPOUNDEYES)]})
        lanes = [(SPLASH, merge(slot(1), powder))] * 2 + [(SPLASH, merge(slot(1), blind))] * 2 \
            + [(SPLASH, eyes), (SPLASH, slot(1, source=2))]
        out = self.play(self.build(lanes), self.chance(6, delayed=[80, 81, 67, 68, 99, 99]))
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [251, 320, 251, 320, 251, 320])

    def test_stored_damage_is_not_recalculated(self):
        """Stats changed after the use (target SpD / Def 400, source SpA 50) and a replacement occupant (party 1 at 200 HP)
        take the stored 69 (M07 rule 3)."""
        changed = {'stats': [((1, 0, 4), 400), ((1, 0, 2), 400), ((0, 0, 3), 50)]}
        replaced = {'active': [((1,), 1)], 'hp': [((1, 1), 200)]}
        out = self.play(self.build([(SPLASH, slot(1)), (SPLASH, merge(slot(1), changed)), (SPLASH, merge(slot(1), replaced)),
                                    (SPLASH, merge(slot(1), DARKNESS))]), self.chance(4))
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [251, 251, 320, 251])
        self.assertEqual(self.at(out, 'hp', 1, mon=1).tolist(), [320, 320, 131, 320])

    def test_substitute_takes_the_whole_number(self):
        """X23: min(substitute, damage), no spill: 80 -> 11; 69 -> 0; 50 -> 0; the Pokemon keeps 320."""
        out = self.play(self.build([(SPLASH, merge(slot(1), SUB(80))), (SPLASH, merge(slot(1), SUB(69))),
                                    (SPLASH, merge(slot(1), SUB(50)))]), self.chance(3))
        self.assertEqual(self.at(out, 'substitute_hp', 1).tolist(), [11, 0, 0])
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [320, 320, 320])

    def test_endure_and_protect_do_not_apply(self):
        """gen4/moves.ts:434-438 (Endure skips futuremove) and :580 (no protect flag): an enduring 50-HP occupant faints;
        a protecting one takes 69."""
        endure = merge(slot(1), hp(target=50), {'moves': [((1, 0, 0), ENDURE)]})
        protect = merge(slot(1), {'moves': [((1, 0, 0), PROTECT)]})
        out = self.play(self.build([(SPLASH, endure), (SPLASH, protect)]), self.chance(2))
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [0, 251])


class ImpactOrderTests(W08Harness, unittest.TestCase):
    def test_leftovers_at_order_ten_runs_before_the_impact(self):
        """A full-HP Leftovers holder heals nothing at order 10, then takes 69 at order 11: 251 (an impact before order 10
        would leave 271)."""
        out = self.play(self.build([(SPLASH, merge(slot(1), {'item': [((1, 0), LEFTOVERS)]}))]), self.chance(1))
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [251])

    def test_a_fainted_slot_is_not_hit(self):
        """Poison at order 10 (40) faints a 1-HP occupant: the impact is wasted and the slot cleared
        (data/conditions.ts:404-407). Control: a 200-HP poisoned occupant takes 40 then 69 (91)."""
        poisoned = lambda h: merge(slot(1), hp(target=h), {'status': [((1, 0), self.m.PSN)]})
        out = self.play(self.build([(SPLASH, poisoned(1)), (SPLASH, poisoned(200))]), self.chance(2))
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [0, 91])
        self.assertEqual(self.leaves(out, 1), [[0, 0], [0, 0], [0, 0], [-1, -1]])

    def test_a_lethal_impact_stays_queued_through_perish(self):
        """Verdict W08 AMEND (corrects the earlier "checkWin ends the battle before Perish"): side 1's last Pokemon
        (50 HP) takes a lethal delayed hit at order 11. The expiry continues past resolveFaints (sim/battle.ts:530-537)
        and the end handler's checkWin (data/conditions.ts:425) sees pokemonLeft unchanged (sim/battle.ts:2617,
        2676-2686), so the battle has not ended: the Perish pass (order 12) runs and side 0's perish-1 active takes
        its end path too (queued). Both resolve after |upkeep: side 1 is empty, side 0 still has five members; winner 0,
        and side 0's active is down. Control (no slot): Perish faints side 0's active and the battle goes on."""
        perish = {'perish_counter': [((0, 0), 1)]}
        lethal = merge(slot(1), hp(target=50), LAST_MON(1), perish)
        control = merge(hp(target=50), LAST_MON(1), perish)
        out = self.play(self.build([(SPLASH, lethal), (SPLASH, control)]), self.chance(2))
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [0, 50])
        self.assertEqual(self.at(out, 'hp', 0).tolist(), [0, 0])
        self.assertEqual(np.asarray(out.done).tolist(), [True, False])
        self.assertEqual(np.asarray(out.winner).tolist(), [0, -1])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TieTests(W08Harness, unittest.TestCase):
    """Equal Speed, both last Pokemon. Side 0's slot is due and lethal (50 HP); side 1's slot does not expire this turn
    (counter 2); side 1's active has perish 1. Verdict W08 AMEND: the order is observable only through the queue.
    Side 0's slot first: its KO is queued, then side 1's non-expiring visit reaches resolveFaints (sim/battle.ts:582),
    checkWin ends the battle before Perish: winner 1. Side 1's slot first: that visit resolves nothing, side 0's KO stays
    queued into the Perish pass, side 1 perishes too: a tie (winner 2). (Two lethal due hits on both last members are a
    tie in either order: QueuedFaintTests.)"""
    def lanes(self):
        both = merge(slot(0), slot(1, counter=2), hp(50, 320), LAST_MON(0), LAST_MON(1), {'stats': [((0, 0, 5), 200)]},
                     {'perish_counter': [((1, 0), 1)]})
        return self.build([(SPLASH, both)] * 2)

    def test_the_ordinary_and_effect_tie_draws_are_not_read(self):
        """Every tie-bearing ordinary column (draws[*][0, 9, 10, 11]) and effect column 3 set to 0 or 1 gives the same
        outcome under one fixed residual_ties row; the order-11 tie is residual_ties column 6 only."""
        import jax.numpy as j
        state = self.lanes()
        delayed = np.zeros((2, 2), np.int32)
        ties = j.zeros((2, 8), j.int32)
        results = []
        for bit in (0, 1):
            chance = self.chance(2, delayed=delayed)
            d = np.asarray(chance.draws).copy();d[:, :, [0, 9, 10, 11]] = bit
            e = np.asarray(chance.effect).copy();e[:, :, 3] = bit
            out = self.play(state, chance._replace(draws=j.asarray(d), effect=j.asarray(e), residual_ties=ties))
            results.append((np.asarray(out.winner).tolist(), np.asarray(out.hp)[:, :, 0].tolist()))
        self.assertEqual(results[0], results[1])

    def test_the_tie_follows_column_six(self):
        """W13's residual_ties column 6 = 0 runs side 0's slot first (winner 1), 1 side 1's (winner 2, a tie); the other
        seven columns do not matter."""
        import jax.numpy as j
        state = self.lanes()
        for bit, winner in ((0, 1), (1, 2)):
            for others in (0, 1):
                ties = np.full((2, 8), others, np.int32);ties[:, 6] = bit
                out = self.play(state, self.chance(2)._replace(residual_ties=j.asarray(ties)))
                self.assertEqual(np.asarray(out.winner).tolist(), [winner] * 2, (bit, others))


class UpdatePointTests(W08Harness, unittest.TestCase):
    def test_the_impact_has_its_own_update_point(self):
        """X14: after a landed delayed hit (the Substitute included: HIT_SUBSTITUTE is not false,
        sim/battle-actions.ts:1019-1030) the step runs its Update handlers (_lum_update) on exactly the landed lanes.
        Lanes: hit, miss, Substitute hit, no slot. Run eagerly with the helper spied."""
        import jax
        import jax.numpy as j
        state = self.build([(SPLASH, slot(1)), (SPLASH, slot(1)), (SPLASH, merge(slot(1), SUB(80))), (SPLASH, {})])
        original = self.t._lum_update
        seen = []

        def spy(state, table, eligible, *args, **kw):
            seen.append(np.asarray(eligible).tolist())
            return original(state, table, eligible, *args, **kw)

        with jax.disable_jit(), mock.patch.object(self.t, '_lum_update', spy):
            out = self.t.step_with_chance(state, j.zeros((4, 2), j.int32), self.table, self.chance(4, delayed=[0, 99, 0, 0]))
        self.assertEqual(self.at(out.state, 'hp', 1).tolist(), [251, 320, 320, 320])
        self.assertIn([True, False, True, False], seen)


class SuspendedReplayTests(W08Harness, unittest.TestCase):
    """Lanes 0-3: side 0 (faster) Baton Passes, the turn pauses before the residual; side 1's slot is due. The resuming
    step (side 0 passes to party 1) runs the residual and the impact reads the SAVED copy (A), not the fresh input (B).
    Lane 4 (control): Splash, no pause, the impact reads A at once."""
    LANES = [(BATONPASS, slot(1))] * 4 + [(SPLASH, slot(1))]
    A = np.asarray([[0, 0], [0, 99], [99, 0], [0, 99], [0, 0]], np.int32)
    B = np.asarray([[0, 99], [0, 0], [0, 99], [0, 0], [0, 99]], np.int32)
    PAUSED = np.asarray([True] * 4 + [False])

    def pause(self):
        return self.play(self.build(self.LANES), self.chance(5, delayed=self.A))

    def test_the_saved_copy_is_the_input_on_paused_lanes_only(self):
        paused = self.pause()
        self.assertEqual(np.asarray(paused.pending_residual).tolist(), self.PAUSED.tolist())
        np.testing.assert_array_equal(np.asarray(paused.delayed_accuracy_draws), np.where(self.PAUSED[:, None], self.A, 0))
        self.assertEqual(np.asarray(paused.future_counter)[:, 1].tolist(), [1, 1, 1, 1, 0])
        self.assertEqual(self.at(paused, 'hp', 1).tolist(), [320] * 4 + [251])

    def test_the_resumed_impact_reads_the_saved_copy_not_the_fresh_draw(self):
        import jax.numpy as j
        paused = self.pause()
        actions = [[4, 0]] * 4 + [[0, 0]]
        resumed = self.play(paused, self.chance(5, delayed=self.B), actions=actions)
        self.assertFalse(np.asarray(resumed.pending_residual).any())
        self.assertEqual(self.at(resumed, 'hp', 1)[:4].tolist(), [251, 320, 251, 320])
        self.assertEqual(np.asarray(resumed.delayed_accuracy_draws).tolist(), [[0, 0]] * 5)
        # Negative control: the saved copy replaced by B (fresh input A) makes the impact follow B.
        swapped = self.play(paused._replace(delayed_accuracy_draws=j.asarray(np.where(self.PAUSED[:, None], self.B, 0))),
                            self.chance(5, delayed=self.A), actions=actions)
        self.assertEqual(self.at(swapped, 'hp', 1)[:4].tolist(), [320, 251, 320, 251])


class PlannerTests(unittest.TestCase):
    """The named predicates and the real plan_for_state / plan_for_suspension refusals on host states (no pins read:
    the W08 refusal precedes the pin checks)."""
    META = {'vocabulary': {'moves': MOVES}}

    @staticmethod
    def party(*moves):
        return [[m, 0, 0, 0] for m in moves] + [[SPLASH, 0, 0, 0]] * (6 - len(moves))

    def host(self, side0, side1, counter=(0, 0), speed=(301, 200), **extra):
        stats = [[[320, 200, 200, 200, 200, speed[s]]] * 6 for s in range(2)]
        return dict({'moves': [side0, side1], 'future_counter': list(counter), 'stats': stats,
                     'pending_residual': False, 'queued_actor': -1, 'active': [0, 0]}, **extra)

    def code(self, refused):
        return refused.gaps[0].code if hasattr(refused, 'gaps') else None

    def test_plan_for_state_refuses_a_reachable_impact_both_speed_orders(self):
        from gpu_engine import chance_consumers, phase_d_chance
        for planner in (chance_consumers, phase_d_chance):
            for speed in ((301, 200), (200, 301)):
                with self.subTest(planner=planner.__name__, speed=speed):
                    for data in (self.host(self.party(TACKLE, FUTURESIGHT), self.party(), speed=speed),
                                 self.host(self.party(), [[SPLASH, 0, 0, 0]] * 5 + [[DOOMDESIRE, 0, 0, 0]], speed=speed),
                                 self.host(self.party(), self.party(), counter=(0, 2), speed=speed)):
                        self.assertTrue(planner._delayed_impact_reachable(data, self.META))
                        got = planner.plan_for_state(data, None, (0, 0), {}, self.META, cap=8)
                        self.assertEqual(self.code(got), 'DELAYED_IMPACT_UNPLANNED')
                    # Failure control: no future move known and no live slot.
                    control = self.host(self.party(TACKLE), self.party(), speed=speed)
                    self.assertFalse(planner._delayed_impact_reachable(control, self.META))
                    self.assertNotEqual(self.code(planner.plan_for_state(control, None, (0, 0), {}, self.META, cap=8)),
                                        'DELAYED_IMPACT_UNPLANNED')

    def test_plan_for_suspension_refuses_a_replayed_delayed_accuracy(self):
        from gpu_engine import conditional_law
        batch = lambda d: {k: [v] for k, v in d.items()}
        live = self.host(self.party(), self.party(), counter=(0, 1), pending_residual=True)
        queued = self.host(self.party(), self.party(FUTURESIGHT), pending_residual=True, queued_actor=1)
        for data in (live, queued):
            self.assertTrue(conditional_law._resumed_delayed_impact_reachable(data, self.META))
            got = conditional_law.plan_for_suspension(batch(data), 0, (4, 0), {}, self.META, certificate=None, cap=8)
            self.assertEqual(self.code(got), 'SAVED_DELAYED_ACCURACY_UNBOUND')
        # Controls: the future move on the replacing (non-queued) side, or on a bench member; no live slot.
        for data in (self.host(self.party(FUTURESIGHT), self.party(), pending_residual=True, queued_actor=1),
                     self.host(self.party(), [[SPLASH, 0, 0, 0]] + [[FUTURESIGHT, 0, 0, 0]] * 5,
                               pending_residual=True, queued_actor=1)):
            self.assertFalse(conditional_law._resumed_delayed_impact_reachable(data, self.META))
            got = conditional_law.plan_for_suspension(batch(data), 0, (4, 0), {}, self.META, certificate=None, cap=8)
            self.assertNotEqual(self.code(got), 'SAVED_DELAYED_ACCURACY_UNBOUND')


class PlannerStateTests(W08Harness, unittest.TestCase):
    def test_real_batched_states_both_seat_orders(self):
        """plan_for_state (both planners) on the step's own BattleState: a Future Sight / Doom Desire user on either seat,
        either Speed order, and a live slot, are refused; a lane with neither is not refused by W08's code.

        The control lane goes past the W08 refusal to the native root construction, which imports the optional
        poke_engine extension unless a module is given. As in the W01-W15 planner tests it gets the pure-Python FAKE
        module; everything else in the mapper is the real code. The W08 refusal precedes the construction, so a refused
        lane constructs nothing and the control lane constructs exactly one admitted root."""
        from gpu_engine import chance_consumers, future_state, phase_d_chance
        from test_gpu_engine_future_state import FAKE
        real, built = future_state.native_input_from_jax, []

        def construct(*args, **kwargs):
            built.append(real(*args, **dict(kwargs, module=FAKE)))
            return built[-1]

        swap = {'stats': [((0, 0, 5), 100)]}
        state = self.build([(FUTURESIGHT, {}), (FUTURESIGHT, swap), (SPLASH, {'moves': [((1, 0, 0), DOOMDESIRE)]}),
                            (SPLASH, merge(swap, {'moves': [((1, 0, 0), DOOMDESIRE)]})), (SPLASH, slot(1, counter=2)),
                            (SPLASH, {})])
        meta = transition_metadata()
        for planner in (chance_consumers, phase_d_chance):
            for lane, refused in enumerate((True, True, True, True, True, False)):
                with self.subTest(planner=planner.__name__, lane=lane):
                    built.clear()
                    with mock.patch.object(planner.mapping, 'native_input_from_jax', side_effect=construct):
                        got = planner.plan_for_state(state, lane, (0, 0), self.table, meta, cap=8)
                    code = got.gaps[0].code if hasattr(got, 'gaps') else None
                    self.assertEqual(code == 'DELAYED_IMPACT_UNPLANNED', refused)
                    self.assertEqual([type(b) for b in built], [] if refused else [future_state.NativeInput], built)


class CompoundEyesSourceTests(W08Harness, unittest.TestCase):
    """Verdict W08 (Fainted Compound Eyes: YES): the source's Compound Eyes is retained off the field and after a faint
    (sim/battle.ts:1091-1092 collects source handlers explicitly; Gen 3 ignoringAbility has no inactive test,
    sim/pokemon.ts:879-885). Its identity is the CURRENT one: clearVolatile at a switch-out or a faint restores
    this.ability = this.baseAbility (sim/pokemon.ts:1545), so a previously copied ability no longer counts. Departed or
    fainted accuracy STAGES are not retained (clearVolatile resets boosts, sim/pokemon.ts:1531-1539). Future Sight's 90:
    Compound Eyes x1.3 makes roll 99 hit; a retained -1 stage would make roll 80 miss (90 x 3/4 = 67)."""
    CE_BOTH = lambda self, side, mon: {'ability': [((side, mon), COMPOUNDEYES)], 'base_ability': [((side, mon), COMPOUNDEYES)]}

    def test_a_switched_out_source(self):
        """Source = side 0's benched party 2. 0: ability and base Compound Eyes -> hit; 1: a stale copied Compound Eyes
        over a base without it -> miss (the copy reverted at the switch-out); 2: a stale copy of Thick Fat over a base
        Compound Eyes -> hit; 3: neither -> miss (control); 4: the benched source's -1 accuracy stage at roll 80 -> hit
        (not retained); 5: control, the same -1 on the living active source (party 0) at roll 80 -> miss."""
        src = lambda **kw: slot(1, source=2)
        lanes = [(SPLASH, merge(src(), self.CE_BOTH(0, 2))),
                 (SPLASH, merge(src(), {'ability': [((0, 2), COMPOUNDEYES)]})),
                 (SPLASH, merge(src(), {'ability': [((0, 2), w03.THICKFAT)], 'base_ability': [((0, 2), COMPOUNDEYES)]})),
                 (SPLASH, src()),
                 (SPLASH, merge(src(), {'boosts': [((0, 2, 5), -1)]})),
                 (SPLASH, merge(slot(1, source=0), {'boosts': [((0, 0, 5), -1)]}))]
        out = self.play(self.build(lanes), self.chance(6, delayed=[99, 99, 99, 99, 80, 80]))
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [251, 320, 251, 320, 251, 320])
        self.assertEqual(self.leaves(out, 1)[0], [0] * 6)

    def test_a_fainted_source(self):
        """Source = side 0's ACTIVE party 0, poisoned at 1 HP: it faints at order 10 (40) and stays the active token
        until its replacement, so the order-11 impact runs with a fainted source. 0: Compound Eyes (ability and base) ->
        hit at 99 (retained); 1: a copied Compound Eyes over a base without it -> miss (faintMessages' clearVolatile
        reverted it); 2: a copied Thick Fat over a base Compound Eyes -> hit; 3: neither -> miss (control); 4: its -1
        accuracy stage at roll 80 -> hit (not retained); 5: control, the same source alive (poisoned at 320 -> 280) with
        -1 at roll 80 -> miss."""
        dying = lambda h=1: merge(slot(1, source=0), hp(user=h), {'status': [((0, 0), self.m.PSN)]})
        lanes = [(SPLASH, merge(dying(), self.CE_BOTH(0, 0))),
                 (SPLASH, merge(dying(), {'ability': [((0, 0), COMPOUNDEYES)]})),
                 (SPLASH, merge(dying(), {'ability': [((0, 0), w03.THICKFAT)], 'base_ability': [((0, 0), COMPOUNDEYES)]})),
                 (SPLASH, dying()),
                 (SPLASH, merge(dying(), {'boosts': [((0, 0, 5), -1)]})),
                 (SPLASH, merge(dying(320), {'boosts': [((0, 0, 5), -1)]}))]
        out = self.play(self.build(lanes), self.chance(6, delayed=[99, 99, 99, 99, 80, 80]))
        self.assertEqual(self.at(out, 'hp', 0).tolist(), [0, 0, 0, 0, 0, 280])
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [251, 320, 251, 320, 251, 320])
        self.assertEqual(self.leaves(out, 1)[0], [0] * 6)

    def test_actual_trace_lifecycle_departure_and_faint_trajectories(self):
        """WIRE-RULINGS: real entry.py Trace -> schedule -> stay / switch-out / faint -> delayed impact.
        0: Tracer switches in on Compound Eyes foe, copies it, schedules Future Sight, stays -> hit at roll 99;
        1: same real Trace copy, then switches out (clearVolatile reverts ability -> Trace) -> miss at roll 99;
        2: same real Trace copy, then faints at turn-4 order-10 poison (reverts ability -> Trace) -> miss at roll 99;
        3: genuine base Compound Eyes control switches out -> hit at roll 99."""
        meta = transition_metadata()
        trace_abilities = [*ABILITIES, 'trace']
        TRACE = trace_abilities.index('trace')
        meta['vocabulary'] = dict(meta['vocabulary'], abilities=trace_abilities)
        table = self.t.tables_from_metadata(meta)
        # Side 0 party 0 starts active, party 1 is the Tracer (lanes 0-2) or genuine Compound Eyes (lane 3) carrying
        # Future Sight in slot 0 and Splash in slot 1. Side 1 active holds Compound Eyes so Trace copies it on entry.
        # Lane 2 starts at 121 HP poisoned: 3x40 ticks (steps 1,2,3) -> 1 HP, then step 4 order-10 poison KOs it right
        # before step 4 order-11 delayed impact so all 4 lanes impact simultaneously!
        base_lane = lambda a1, b1, psn=False: (SPLASH, {
            'ability': [((0, 1), a1), ((1, 0), COMPOUNDEYES)],
            'base_ability': [((0, 1), b1), ((1, 0), COMPOUNDEYES)],
            'moves': [((0, 1, 0), FUTURESIGHT), ((0, 1, 1), SPLASH)],
            **({'hp': [((0, 1), 121)], 'status': [((0, 1), self.m.PSN)]} if psn else {}),
        })
        state = self.build([base_lane(TRACE, TRACE), base_lane(TRACE, TRACE),
                            base_lane(TRACE, TRACE, psn=True), base_lane(COMPOUNDEYES, COMPOUNDEYES)])
        t1 = self.play(state, self.chance(4), actions=[[4, 0]] * 4, table=table)
        self.assertEqual(np.asarray(t1.active)[:, 0].tolist(), [1, 1, 1, 1])
        self.assertEqual(np.asarray(t1.ability)[:, 0, 1].tolist(), [COMPOUNDEYES] * 4)
        self.assertEqual(np.asarray(t1.base_ability)[:, 0, 1].tolist(), [TRACE, TRACE, TRACE, COMPOUNDEYES])
        t2 = self.play(t1, self.chance(4), actions=[[0, 0]] * 4, table=table)
        self.assertEqual(self.leaves(t2, 1)[0], [2, 2, 2, 2])
        self.assertEqual(self.leaves(t2, 1)[3], [1, 1, 1, 1])
        t3 = self.play(t2, self.chance(4), actions=[[1, 0], [4, 0], [1, 0], [4, 0]], table=table)
        self.assertEqual(np.asarray(t3.active)[:, 0].tolist(), [1, 0, 1, 0])
        self.assertEqual(int(t3.hp[2, 0, 1]), 1)
        self.assertEqual(int(t3.ability[1, 0, 1]), TRACE)
        self.assertEqual(self.leaves(t3, 1)[0], [1, 1, 1, 1])
        # Step 4: discriminating roll 99 (90 base misses; 90 * 1.3 = 117 Compound Eyes hits).
        t4 = self.play(t3, self.chance(4, delayed=[99, 99, 99, 99]), actions=[[1, 0]] * 4, table=table)
        self.assertEqual(int(t4.hp[2, 0, 1]), 0)
        self.assertEqual(self.leaves(t4, 1)[0], [0, 0, 0, 0])
        hp_after = self.at(t4, 'hp', 1).tolist()
        self.assertLess(hp_after[0], 320)      # active Tracer kept copied Compound Eyes -> HIT
        self.assertEqual(hp_after[1], 320)     # departed Tracer reverted to base Trace -> MISS
        self.assertEqual(hp_after[2], 320)     # fainted Tracer reverted to base Trace -> MISS
        self.assertLess(hp_after[3], 320)      # departed genuine base Compound Eyes -> HIT


class ForecastOnDelayedKoTests(W08Harness, unittest.TestCase):
    """A Cloud Nine holder fainted by a delayed hit ends its suppression at its faint's resolution (its End fires
    WeatherChange, sim/battle.ts:2622, data/abilities.ts cloudnine onEnd), and a living Castform re-forms (Water).
    Verdict W08 AMEND: that resolution is not at the hit. The expiry continues past fieldEvent's resolveFaints
    (sim/battle.ts:530-537 against 578-583), so the faint resolves at the next handler that is not an expiry, or after
    |upkeep (sim/battle.ts:2874, 2909). Lanes: forecast_lanes()."""
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.forecast_table = cls.t.tables_from_metadata(forecast_metadata())

    def test_the_second_callbacks_state(self):
        out = self.play(self.build(forecast_lanes()), self.chance(4), table=self.forecast_table)
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [0, 0, 251, 0])
        self.assertEqual(self.at(out, 'hp', 0).tolist(), [251] * 4)
        types = np.asarray(out.types)[:, 0, 0].tolist()
        self.assertEqual(types, [[WATER, 0], [WATER, 0], [NORMAL, 0], [NORMAL, 0]])
        # Both slots resolved on every lane.
        self.assertEqual(np.asarray(out.future_counter).tolist(), [[0, 0]] * 4)
        self.assertEqual(np.asarray(out.done).tolist(), [False] * 4)

    def test_a_single_delayed_ko_reforms_a_surviving_castform(self):
        """Item 3(d), state. Castform (side 0) in permanent rain, the 50-HP Cloud Nine holder (side 1) is the only slot's
        target. 0: no later handler: the faint resolves after the Perish pass (Showdown: after |upkeep) -> Water;
        1: side 1 faster and side 0's slot not expiring (counter 2): side 0's visit after the KO reaches resolveFaints
        (sim/battle.ts:582) -> Water there, Castform not hit, its slot ticks to 1; 2: control, the holder survives
        (320 -> 251) -> Normal; 3: control, no weather -> Normal."""
        castform = {'species': [((0, 0), CASTFORM)], 'ability': [((0, 0), FORECAST)], 'base_ability': [((0, 0), FORECAST)]}
        nine = lambda h: {'ability': [((1, 0), CLOUDNINE)], 'base_ability': [((1, 0), CLOUDNINE)], 'hp': [((1, 0), h)]}
        rain = {'weather': [((), RAIN)], 'weather_counter': [((), 0)]}
        lanes = [(SPLASH, merge(slot(1), castform, nine(50), rain)),
                 (SPLASH, merge(slot(1), slot(0, counter=2), castform, nine(50), rain, {'stats': [((1, 0, 5), 400)]})),
                 (SPLASH, merge(slot(1), castform, nine(320), rain)),
                 (SPLASH, merge(slot(1), castform, nine(50)))]
        out = self.play(self.build(lanes), self.chance(4), table=self.forecast_table)
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [0, 0, 251, 0])
        self.assertEqual(self.at(out, 'hp', 0).tolist(), [320] * 4)
        self.assertEqual(np.asarray(out.types)[:, 0, 0].tolist(), [[WATER, 0], [WATER, 0], [NORMAL, 0], [NORMAL, 0]])
        self.assertEqual(np.asarray(out.future_counter).tolist(), [[0, 0], [1, 0], [0, 0], [0, 0]])
        self.assertEqual(np.asarray(out.done).tolist(), [False] * 4)

    def test_the_order_eleven_pass_resolves_faints_only_at_a_non_expiring_visit(self):
        """Replaces the earlier per-callback Forecast assertion (verdict W08 AMEND). In the order-11 loop: no direct
        Forecast or boost clear (an expiry continues past resolveFaints); the one faint-resolution call is
        _resolve_queued_faints, after the Update point, flushed only by a live visit that did not expire. The
        battle-ended gate is taken once, before the loop (checkWin cannot end the battle between two expiries)."""
        tree = ast.parse((ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8'))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'step_with_chance')
        block = next(n for n in fn.body if isinstance(n, ast.If) and ast.unparse(n.test) == 'table.future_attack is not None')
        loop = next(n for n in block.body if isinstance(n, ast.For))
        called = [ast.unparse(n.func) for n in ast.walk(loop) if isinstance(n, ast.Call)]
        self.assertNotIn('_forecast', called)
        self.assertNotIn('_clear_fainted_boosts', called)
        resolve = [n for n in ast.walk(loop) if isinstance(n, ast.Call) and ast.unparse(n.func) == '_resolve_queued_faints']
        self.assertEqual(len(resolve), 1)
        self.assertEqual(ast.unparse(resolve[0].args[5]), '_w08_live & ~_w08_r.due')
        stmts = [ast.unparse(s) for s in loop.body]
        at = next(i for i, s in enumerate(stmts) if '_resolve_queued_faints(' in s)
        self.assertTrue(any('_lum_update' in s for s in stmts[:at]))
        gate = lambda body: [s for s in body if isinstance(s, ast.Assign) and ast.unparse(s.targets[0]) == '_w08_continues']
        self.assertEqual(len(gate(loop.body)), 0)
        self.assertEqual(len(gate(block.body)), 1)
        self.assertLess(block.body.index(gate(block.body)[0]), block.body.index(loop))


class QueuedFaintTests(W08Harness, unittest.TestCase):
    """Verdict W08 AMEND, items 3(a)-(c). The simulator order at a due futuremove slot (READ in the pinned checkout):
    fieldEvent lowers the duration; at 0 it calls the end handler and `continue`s (sim/battle.ts:530-537), skipping the
    loop's resolveFaints (:582). The end handler hits through trySpreadMoveHit, whose hit loop runs eachEvent('Update')
    (sim/battle-actions.ts:1030) and, in Gen 3, no resolveFaints (:1039 is gen >= 5); then checkWin
    (data/conditions.ts:425), which reads pokemonLeft, lowered only in faintMessages (sim/battle.ts:2617, 2676-2686), so
    it ends nothing. The KO is only queued (Pokemon.faint), the holder still active, not `.fainted`, with its ability,
    boosts and suppression. The actual faint (|faint|, the ability End, clearVolatile, pokemonLeft--, checkWin) happens
    at the next Residual handler that is not an expiry (:578-583), or after |upkeep (:2874, 2909). Stored damage 69,
    Future Sight accuracy 90."""
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.queue_table = cls.t.tables_from_metadata(queue_metadata())

    def test_a_queued_suppressor_still_suppresses(self):
        """3(a): both slots due in permanent sandstorm; side 0's active has Sand Veil (x3277/4096 under an EFFECTIVE
        sandstorm, data/abilities.ts sandveil; 90 -> 72); side 1's 50-HP active has Cloud Nine. sim/field.ts
        suppressingWeather skips only a `.fainted` active. Delayed roll on side 0: 75.
        0: side 1 faster: its slot KOs Cloud Nine first (queued), side 0's hit lands before the suppression ends:
           no Sand Veil, 75 < 90 hits -> 251;
        1: side 0 faster: side 0's slot first, Cloud Nine alive -> 251; then the KO;
        2: control, no suppressor (side 1 plain, 320; sand chips it 20 at the weather residual): Sand Veil applies,
           75 >= 72 misses -> 320; side 1 300 - 69 = 231;
        3: lane 0 at roll 95 (>= 90): a miss either way -> 320."""
        sand = {'weather': [((), SAND)], 'weather_counter': [((), 0)]}
        veil = {'ability': [((0, 0), SANDVEIL)], 'base_ability': [((0, 0), SANDVEIL)]}
        nine = {'ability': [((1, 0), CLOUDNINE)], 'base_ability': [((1, 0), CLOUDNINE)], 'hp': [((1, 0), 50)]}
        fast1 = {'stats': [((1, 0, 5), 400)]}
        both = merge(slot(0), slot(1), sand, veil)
        lanes = [(SPLASH, merge(both, nine, fast1)), (SPLASH, merge(both, nine)), (SPLASH, merge(both, fast1)),
                 (SPLASH, merge(both, nine, fast1))]
        delayed = np.asarray([[75, 0], [75, 0], [75, 0], [95, 0]], np.int32)
        out = self.play(self.build(lanes), self.chance(4, delayed=delayed), table=self.queue_table)
        self.assertEqual(self.at(out, 'hp', 0).tolist(), [251, 251, 320, 320])
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [0, 0, 231, 0])
        self.assertEqual(np.asarray(out.future_counter).tolist(), [[0, 0]] * 4)

    def test_a_queued_source_keeps_its_ability_and_stage(self):
        """3(b): both slots due; side 1's 50-HP active is KO'd by side 1's slot and is the SOURCE of side 0's slot.
        Side 1 faster, so the KO runs first and side 0's hit runs while the source's faint is still queued (its
        clearVolatile, sim/battle.ts:2629, has not run: the copied ability and the stage still count).
        0: a copied Compound Eyes (ability Compound Eyes over base Thick Fat) at roll 99: x1.3 -> hit, 251;
        1: the source's accuracy -1 at roll 80: 90 x 3/4 = 67 -> miss, 320;
        2: control, lane 0 with side 0 faster (the source alive at the hit) -> 251;
        3: control, lane 0 without the copy (Thick Fat over Thick Fat) -> miss, 320.
        After the step every source has fainted and its boosts are reset (the faint's clearVolatile)."""
        fast1 = {'stats': [((1, 0, 5), 400)]}
        dying = merge(slot(0), slot(1), hp(target=50))
        copied = {'ability': [((1, 0), COMPOUNDEYES)], 'base_ability': [((1, 0), w03.THICKFAT)]}
        plain = {'ability': [((1, 0), w03.THICKFAT)], 'base_ability': [((1, 0), w03.THICKFAT)]}
        blind = {'boosts': [((1, 0, 5), -1)]}
        lanes = [(SPLASH, merge(dying, copied, fast1)), (SPLASH, merge(dying, blind, fast1)), (SPLASH, merge(dying, copied)),
                 (SPLASH, merge(dying, plain, fast1))]
        delayed = np.asarray([[99, 0], [80, 0], [99, 0], [99, 0]], np.int32)
        out = self.play(self.build(lanes), self.chance(4, delayed=delayed))
        self.assertEqual(self.at(out, 'hp', 0).tolist(), [251, 320, 251, 320])
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [0] * 4)
        self.assertEqual(np.asarray(out.boosts)[:, 1, 0].tolist(), [[0] * 7] * 4)
        self.assertEqual(np.asarray(out.future_counter).tolist(), [[0, 0]] * 4)

    def test_both_last_members_and_perish(self):
        """3(c). 0: both last members (50 HP), both slots due, side 0 faster: both hits land (the first KO is queued, the
        battle has not ended), both faints resolve after |upkeep: Gen 3 checkWin with both sides empty is a tie
        (sim/battle.ts:2677-2679): winner 2; 1: the same with side 1 faster: winner 2; 2: control, side 1's slot not
        expiring (counter 2): its visit after side 0's KO reaches resolveFaints and checkWin ends the battle: winner 1,
        side 1 keeps 50 and its slot ticks to 1; 3: side 1's last member (50) takes a lethal delayed hit and side 0's
        last member has perish 1: Perish's end path queues side 0 too (the battle had not ended), both resolve after
        |upkeep: winner 2; 4: side 0's last member (50) takes the lethal delayed hit and has perish 2, side 1's last
        member perish 1, side 0 faster: side 0's Perish handler still runs (not `.fainted`), does not end, so its
        resolveFaints resolves the queued KO and checkWin ends the battle before side 1's tick: winner 1, side 1 keeps
        320 and perish 1; 5: control, lane 3 without the slot: side 0 perishes, side 1 lives: winner 1."""
        last = merge(LAST_MON(0), LAST_MON(1))
        lanes = [(SPLASH, merge(last, slot(0), slot(1), hp(50, 50))),
                 (SPLASH, merge(last, slot(0), slot(1), hp(50, 50), {'stats': [((1, 0, 5), 400)]})),
                 (SPLASH, merge(last, slot(0), slot(1, counter=2), hp(50, 50))),
                 (SPLASH, merge(last, slot(1), hp(320, 50), {'perish_counter': [((0, 0), 1)]})),
                 (SPLASH, merge(last, slot(0), hp(50, 320), {'perish_counter': [((0, 0), 2), ((1, 0), 1)]})),
                 (SPLASH, merge(last, hp(320, 50), {'perish_counter': [((0, 0), 1)]}))]
        out = self.play(self.build(lanes), self.chance(6))
        self.assertEqual(self.at(out, 'hp', 0).tolist(), [0, 0, 0, 0, 0, 0])
        self.assertEqual(self.at(out, 'hp', 1).tolist(), [0, 0, 50, 0, 320, 50])
        self.assertEqual(np.asarray(out.done).tolist(), [True] * 6)
        self.assertEqual(np.asarray(out.winner).tolist(), [2, 2, 1, 2, 1, 1])
        self.assertEqual(np.asarray(out.future_counter)[:, 1].tolist(), [0, 0, 1, 0, 0, 0])
        self.assertEqual(np.asarray(out.perish_counter)[4, 1, 0].tolist(), 1)


class NegativeItemTimingSourceTests(unittest.TestCase):
    """Verdict W08 correction 1 on the AST: the delayed impact's HP line is HP_UNKNOWN (the residual-phase discard),
    never HP_ACTION. The behavioural tests are in tests/test_gpu_engine_gen3_w08_public.py NegativeItemTimingTests."""
    def test_the_impact_hp_line_is_unknown_class(self):
        tree = ast.parse((ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8'))
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'step_with_chance')
        block = next(n for n in fn.body if isinstance(n, ast.If) and ast.unparse(n.test) == 'table.future_attack is not None')
        lines = [n for n in ast.walk(block) if isinstance(n, ast.Call) and ast.unparse(n.func) == 'device_public.hp_line']
        self.assertEqual(len(lines), 1)
        self.assertEqual({k.arg: ast.unparse(k.value) for k in lines[0].keywords}['source_class'],
                         'device_public.HP_UNKNOWN')
        self.assertNotIn('HP_ACTION', ast.unparse(block))


class SuspendedSlotTests(W08Harness, unittest.TestCase):
    """Verdict W08 save / resume control: the delayed SLOT (counter, move, damage, source) survives a suspended turn
    untouched, and the resumed residual lands it with the saved delayed_accuracy. Side 0 (faster) Baton Passes and the
    turn pauses; the resuming step passes to party 1, so the SOURCE (side 0 party 0) has switched out mid-turn by the
    time the impact runs. 0: source with Compound Eyes, saved 99 -> hit (retained off the field); 1: no Compound Eyes,
    saved 99 -> miss; 2: the source's -1 accuracy passed to the entrant, saved 80 -> hit (the source's departed stage
    is not read, and the entrant is not the source). Fresh draws at resume are all 0 (would hit every lane)."""
    LANES = [(BATONPASS, merge(slot(1), {'ability': [((0, 0), COMPOUNDEYES)], 'base_ability': [((0, 0), COMPOUNDEYES)]})),
             (BATONPASS, slot(1)),
             (BATONPASS, merge(slot(1), {'boosts': [((0, 0, 5), -1)]}))]
    SAVED = np.asarray([[0, 99], [0, 99], [0, 80]], np.int32)

    def test_the_slot_is_kept_across_the_pause_and_lands_on_resume(self):
        paused = self.play(self.build(self.LANES), self.chance(3, delayed=self.SAVED))
        self.assertEqual(np.asarray(paused.pending_residual).tolist(), [True] * 3)
        self.assertEqual(self.leaves(paused, 1), [[1] * 3, [FUTURESIGHT] * 3, [FS_DAMAGE] * 3, [0] * 3])
        self.assertEqual(self.leaves(paused, 0), [[0] * 3, [0] * 3, [0] * 3, [-1] * 3])
        np.testing.assert_array_equal(np.asarray(paused.delayed_accuracy_draws), self.SAVED)
        resumed = self.play(paused, self.chance(3, delayed=np.zeros((3, 2), np.int32)), actions=[[4, 0]] * 3)
        self.assertFalse(np.asarray(resumed.pending_residual).any())
        self.assertEqual(np.asarray(resumed.active)[:, 0].tolist(), [1] * 3)
        self.assertEqual(self.at(resumed, 'hp', 1).tolist(), [251, 320, 251])
        self.assertEqual(self.leaves(resumed, 1), [[0] * 3, [0] * 3, [0] * 3, [-1] * 3])
        self.assertEqual(np.asarray(resumed.delayed_accuracy_draws).tolist(), [[0, 0]] * 3)


class CertificationGateTests(unittest.TestCase):
    """Verdict W08: the planners' whole-root refusal stays until delayed-coordinate coverage is certified. The wave-3
    integration registers the two delayed_accuracy coordinates in finite_law (so every ChanceInputs carries the stream)
    but no planner declares a partition for them: each keeps its named whole-root refusal and states the coordinates
    inactive because of it. Certifying the coverage replaces this test with the declaration's own controls."""
    def test_the_coordinates_are_registered_and_every_planner_still_refuses(self):
        from gpu_engine import finite_law
        self.assertEqual([(name, bound) for name, bound in finite_law.COORDINATES if name.startswith('delayed_accuracy')],
                         [('delayed_accuracy.0', DELAYED_ACCURACY_BOUND), ('delayed_accuracy.1', DELAYED_ACCURACY_BOUND)])
        for module, predicate, code in (('chance_consumers', '_delayed_impact_reachable', 'DELAYED_IMPACT_UNPLANNED'),
                                        ('phase_d_chance', '_delayed_impact_reachable', 'DELAYED_IMPACT_UNPLANNED'),
                                        ('conditional_law', '_resumed_delayed_impact_reachable',
                                         'SAVED_DELAYED_ACCURACY_UNBOUND')):
            with self.subTest(module=module):
                source = (ROOT / 'gpu_engine' / f'{module}.py').read_text(encoding='utf-8')
                tree = ast.parse(source)
                self.assertIn(predicate, {n.name for n in tree.body if isinstance(n, ast.FunctionDef)})
                calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call) and ast.unparse(n.func) == predicate]
                self.assertTrue(calls, f'{module} no longer calls {predicate}')
                self.assertIn(repr(code), source.replace('"', "'"))


if __name__ == '__main__':
    unittest.main()
