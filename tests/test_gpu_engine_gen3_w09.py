"""Gen 3 batch W09 (WIRE-RULINGS I1; PROVISIONAL, written ahead under the Captain's P6 decision option (ii)): the
status-cure berries (Cheri, Chesto, Pecha, Rawst, Aspear), Persim and Leppa through the real step.

Engine changes under test:
- gpu_engine/transition.py: MoveTable.berries (berries.BerryTable, appended after W05's held_extra at the wave-4
  integration, default None), built by tables_from_metadata only when the item vocabulary names one of the seven (its
  refusals propagate); transition._w09_update, one eachEvent('Update') for the I1 berries, called at the wired Update
  sites: initialize's runSwitch Update, the beforeTurn Update, the Pursuit intercept's post-hit Update, the ordinary
  switch's and the switch phase's runSwitch Updates, the per-hit Update of a multi-hit move (W05's _w05_update,
  data/mods/gen3/scripts.ts:472), the post-hit Update AFTER recoil (data/mods/gen3/scripts.ts:492; never the pre-recoil
  Lum site), a dragging move's closing Update, each move action's closing Update (sim/battle.ts:2988-2990), and the
  residual action's closing Update (new; Lum and infatuation run there too).
- Owed by a later batch (PENDING-REFIT): the delayed-impact Update (W08).
- The per-hit site is played in tests/test_gpu_engine_gen3_int_wave4.py (W09 x W05).

Simulator (Showdown 24c80eef): data/items.ts Cheri :848-868, Chesto :889-909, Pecha :4523-4543, Rawst :5094-5114,
Aspear :292-312, Persim :4544-4562, Leppa :3372-3396; eatItem sim/pokemon.ts:1791-1832; cureStatus :1697-1705;
eachEvent sim/battle.ts:480-486; the action-end Update :2981-2990.

Harness: tests/test_gpu_engine_gen3_w15.py's step harness (side 0 faster, uses its slot-0 move; side 1 Splash), with
this batch's items, Rest, Double-Edge, Static and Pressure appended.

Nothing in this file has been run by its author.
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
import test_gpu_engine_gen3_w15 as w15  # noqa: E402
from test_gpu_engine_gen3_w03 import HAS_JAX, NORMAL, PSYCHIC, SPLASH, TACKLE, ERUPTION  # noqa: E402

MOVES = [*w15.MOVES, 'rest', 'doubleedge']
REST, DOUBLEEDGE = MOVES.index('rest'), MOVES.index('doubleedge')
ABILITIES = [*w15.ABILITIES, 'static', 'pressure']
STATIC, PRESSURE = ABILITIES.index('static'), ABILITIES.index('pressure')
BERRIES = ('cheriberry', 'chestoberry', 'pechaberry', 'rawstberry', 'aspearberry', 'persimberry', 'leppaberry')
ITEMS = ['_none', 'leftovers', *BERRIES]
LEFTOVERS = ITEMS.index('leftovers')
CHERI, CHESTO, PECHA, RAWST, ASPEAR, PERSIM, LEPPA = (ITEMS.index(b) for b in BERRIES)
# gpu_engine/mechanics.py:16.
NONE_, PAR, BRN, PSN, TOX, SLP, FRZ = range(7)
CURES = {CHERI: (PAR,), CHESTO: (SLP,), PECHA: (PSN, TOX), RAWST: (BRN,), ASPEAR: (FRZ,)}
NIGHTMARE = 1 << 18
TEST = 'tests/test_gpu_engine_gen3_w09.py'

# The integrated layouts, written out as literals. W09 adds no ChanceInputs field and no BattleState field: after the A2
# (3acb1b27cc) names come W05's multihit stream and saved copy (wave 2), then W16's Stockpile layers (wave 4, after W09).
CHANCE_INPUTS = ('draws', 'phazing', 'secondary', 'sleep_talk', 'entry_ties', 'initial_tie', 'effect', 'shed_skin',
                 'random_power', 'residual_ties', 'multihit', 'delayed_accuracy', 'lock_fatigue', 'item_pick',
                 'quick_claw', 'held_extra', 'crit_third')
BATTLE_STATE = (
    'species', 'level', 'hidden_power_type', 'hidden_power_power', 'happiness', 'gender', 'types', 'base_types', 'stats',
    'hp', 'max_hp', 'status', 'status_counter', 'sleep_skipped', 'rest_origin', 'moves', 'pp', 'disabled', 'choice_move',
    'last_move', 'last_action_kind', 'last_action_index', 'encore_move', 'encore_counter', 'charge_move', 'charge_counter',
    'item', 'ability', 'base_ability', 'boosts', 'volatile', 'confusion_counter', 'protect_counter', 'substitute_hp',
    'active', 'entry_pending', 'active_turns', 'trapped', 'trap_source', 'forced_switch', 'baton_pass', 'queued_actor',
    'queued_actions', 'queued_stall', 'pending_residual', 'residual_draws', 'phazing_draws', 'secondary_draws',
    'sleep_talk_draws', 'replacement_count', 'spikes', 'wish_counter', 'wish_amount', 'weather', 'weather_counter', 'turn',
    'keys', 'done', 'winner', 'truant_loaf', 'item_knocked', 'effect_draws', 'recharge_counter', 'perish_counter',
    'yawn_counter', 'partial_trap_counter', 'partial_trap_source', 'transformed', 'transform_species', 'transform_stats',
    'transform_moves', 'transform_pp', 'transform_hidden_power', 'shed_skin_draws', 'queued_switch_target',
    'queued_run_switch', 'attract_source', 'reflect_counter', 'light_screen_counter', 'safeguard_counter', 'mist_counter',
    'random_power_draws', 'residual_tie_draws', 'multihit_draws', 'future_counter', 'future_move', 'future_damage',
    'future_source', 'delayed_accuracy_draws', 'active_move_actions', 'stockpile_layers',
    'locked_move', 'locked_counter', 'locked_aux', 'bide_damage', 'bide_source', 'locked_stamp', 'lock_clock',
    'charge_stamp', 'recharge_stamp', 'lock_fatigue_draws', 'nature', 'item_pick_draws',
    'taunt_counter', 'disable_counter', 'disable_move', 'lock_on_counter', 'lock_on_target',
    'fury_cutter_mult', 'fury_cutter_turns', 'party_order', 'quick_claw_draw', 'held_extra_draws', 'crit_third_draws',
    'last_item')
# gpu_engine/transition.py MoveTable from W03 through W05's held_extra; W09 appends berries directly after it.
MOVE_TABLE_BEFORE_W09 = ('formula_moves', 'side_conditions', 'residual_volatiles', 'random_power', 'multihit', 'held_extra')


def transition_metadata(items=ITEMS):
    """W15's metadata plus Rest (Psychic Status, accuracy true, pp 10, data/moves.ts rest) and Double-Edge (Normal
    Physical 120, accuracy 100, pp 15, contact, recoil 1/3: damage_moves.py:33), Static and Pressure, and this batch's
    items."""
    meta = w15.transition_metadata()
    meta['vocabulary'] = dict(meta['vocabulary'], moves=MOVES, abilities=ABILITIES, items=list(items))
    meta['moves'] = [*meta['moves'],
                     dict(id='rest', base_power=0, type=PSYCHIC, source_type='Psychic', category='Status', pp=10,
                          accuracy=True, priority=0, flags={'snatch': 1}),
                     dict(id='doubleedge', base_power=120, type=NORMAL, source_type='Normal', category='Physical', pp=15,
                          accuracy=100, priority=0, flags={'protect': 1, 'mirror': 1, 'contact': 1})]
    return meta


def own(**fields):
    """Edits on side 0's active (mon 0)."""
    return {name: [((0, 0), value)] for name, value in fields.items()}


def own_slots(name, values):
    return {name: [((0, 0, k), v) for k, v in enumerate(values)]}


foe = w15.foe
merge = w15.merge


class W09Harness(w15.W15Harness):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.meta = transition_metadata()
        cls.table = cls.t.tables_from_metadata(cls.meta)


class SourceTests(unittest.TestCase):
    """transition.py's code, no JAX."""
    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')
        cls.tree = ast.parse(cls.source)
        cls.lines = cls.source.splitlines()

    def calls(self, name):
        return sorted((n for n in ast.walk(self.tree) if isinstance(n, ast.Call)
                       and isinstance(n.func, ast.Name) and n.func.id == name), key=lambda n: n.lineno)

    def line_of(self, needle):
        hits = [i for i, line in enumerate(self.lines, 1) if needle in line]
        self.assertEqual(len(hits), 1, (needle, hits))
        return hits[0]

    def test_slot_max_pp_takes_four_positional_transform_aware_arguments(self):
        """PR #2152 extended Leppa's slot_max_pp to take (table.berries, moves, transformed, transform_moves) positionally."""
        found = [n for n in ast.walk(self.tree) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                 and n.func.attr == 'slot_max_pp']
        self.assertTrue(found)
        for node in found:
            self.assertEqual(ast.unparse(node.func.value), 'berries')
            self.assertEqual(len(node.args), 4, ast.unparse(node))
            self.assertEqual(node.keywords, [], ast.unparse(node))
            self.assertEqual(ast.unparse(node.args[0]), 'table.berries')
            self.assertIn('.transformed', ast.unparse(node.args[2]))
            self.assertIn('.transform_moves', ast.unparse(node.args[3]))
        keywords = {k.arg for n in ast.walk(self.tree) if isinstance(n, ast.Call) for k in n.keywords}
        self.assertNotIn('transformed', keywords)
        self.assertNotIn('own_moves', keywords)

    def test_move_table_appends_berries_after_held_extra(self):
        """Wave-4 integration on origin/main: RL appended power_markers (41) and berries (42) after W05's held_extra (40)."""
        table = next(n for n in ast.walk(self.tree) if isinstance(n, ast.ClassDef) and n.name == 'MoveTable')
        fields = [s for s in table.body if isinstance(s, ast.AnnAssign)]
        names = [f.target.id for f in fields]
        at = names.index('held_extra')
        self.assertEqual(tuple(names[at - 5:at + 1]), MOVE_TABLE_BEFORE_W09)
        self.assertEqual((at + 2, names[at + 2]), (42, 'berries'))
        self.assertEqual(names.count('berries'), 1)
        self.assertIsInstance(fields[at + 2].value, ast.Constant)
        self.assertIsNone(fields[at + 2].value.value)

    def test_no_update_at_the_pre_recoil_lum_site(self):
        """I1 rule 1: the post-hit call follows recoil; nothing calls _w09_update between the pre-recoil Lum and recoil."""
        pre = self.line_of('else:work = _lum_update(work,table,live & move_context,_device_public=_device_public,'
                           '_infatuation_update=False)')
        recoil = self.line_of('hp = jnp.maximum(0,_active(work.hp,work,side)-recoil)')
        post = self.line_of('_w09_post_hit=live & move_context & acts & hit & ~immune & ~hits_sub')
        self.assertLess(pre, recoil)
        self.assertLess(recoil, post)
        between = [n.lineno for n in self.calls('_w09_update') if pre < n.lineno < post]
        self.assertEqual(between, [])

    def test_end_of_action_and_post_residual_masks(self):
        """X7.16: the action's closing Update excludes cancelled / switch actions (_move_action_ran), a drag (already run),
        a Baton Pass switch request and any fainted active (replacement request first); the residual's closing Update
        runs only on residual_ready lanes whose battle continues with both actives alive, Lum before the I1 berries."""
        end = next(n for n in ast.walk(self.tree) if isinstance(n, ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == '_w09_end' for t in n.targets))
        text = ''.join(ast.unparse(end.value).split())
        for part in ('_move_action_ran', '~_w09_dragged', '~_w09_passed', 'work.hp[rows[:,None],sides,work.active]>0'):
            self.assertIn(part, text)
        residual = next(n for n in ast.walk(self.tree) if isinstance(n, ast.Assign)
                        and any(isinstance(t, ast.Name) and t.id == '_w09_post_residual' for t in n.targets))
        text = ''.join(ast.unparse(residual.value).split())
        for part in ('residual_ready', '~work.done', 'work.hp[rows[:,None],sides,work.active]>0'):
            self.assertIn(part, text)
        lum = [n.lineno for n in self.calls('_lum_update') if len(n.args) > 2
               and ast.unparse(n.args[2]) == '_w09_post_residual']
        mine = [n.lineno for n in self.calls('_w09_update') if len(n.args) > 2 and ast.unparse(n.args[2]) == '_w09_post_residual']
        self.assertEqual((len(lum), len(mine)), (2, 2))
        self.assertTrue(all(a < b for a, b in zip(lum, mine)))

    def test_every_update_site_calls_w09(self):
        """Each traced / untraced pair, initialize's two, and the one call inside _w05_update (`eligible`: the hit that ran)."""
        masks = sorted(ast.unparse(n.args[2]) for n in self.calls('_w09_update') if len(n.args) > 2)
        expected = sorted(2 * ['_turn_start_update', '_w09_pursuit', 'ord_survived', '_switch_update', '_w09_post_hit',
                               '_drag_update', '_w09_end', '_w08_r.lands', '_w09_post_residual'] + 2 * ['pending_battle'] + ['eligible'])
        self.assertEqual(masks, expected)

    def test_the_per_hit_update_runs_lum_then_the_berries(self):
        """I1.R2 on W05: _w05_update is Lum / infatuation, then the I1 berries, under the hit's own mask; _w05_update is
        called only inside the hit loop (by _w05_after_hit), so an ordinary single hit gets no extra Update."""
        fn = next(n for n in ast.walk(self.tree) if isinstance(n, ast.FunctionDef) and n.name == '_w05_update')
        text = ast.unparse(fn)
        self.assertLess(text.index('_lum_update(state, table, eligible'), text.index('return _w09_update(state, table, eligible'))
        after = next(n for n in ast.walk(self.tree) if isinstance(n, ast.FunctionDef) and n.name == '_w05_after_hit')
        self.assertEqual([n.lineno for n in self.calls('_w05_update')],
                         [n.lineno for n in ast.walk(after) if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
                          and n.func.id == '_w05_update'])

    def test_no_new_stream_state_field_or_sampler(self):
        chance = next(n for n in ast.walk(self.tree) if isinstance(n, ast.ClassDef) and n.name == 'ChanceInputs')
        self.assertEqual(tuple(s.target.id for s in chance.body if isinstance(s, ast.AnnAssign)), CHANCE_INPUTS)
        state = ast.parse((ROOT / 'gpu_engine' / 'state.py').read_text(encoding='utf-8'))
        battle = next(n for n in ast.walk(state) if isinstance(n, ast.ClassDef) and n.name == 'BattleState')
        self.assertEqual(tuple(s.target.id for s in battle.body if isinstance(s, ast.AnnAssign)), BATTLE_STATE)
        names = {n.id for n in ast.walk(self.tree) if isinstance(n, ast.Name)} | {
            n.attr for n in ast.walk(self.tree) if isinstance(n, ast.Attribute)} | {
            k.arg for n in ast.walk(self.tree) if isinstance(n, ast.Call) for k in n.keywords}
        self.assertIn('last_item', names)      # W24 landed (writes pokemon.lastItem)
        self.assertNotIn('pp_ups', names)      # W26 allocates it, not W09
        self.assertFalse({n for n in names if n and 'berr' in n.lower() and n.endswith('_chance')})


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BuilderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import transition
        cls.t = transition

    def test_any_member_builds_the_table(self):
        for name in BERRIES:
            with self.subTest(name=name):
                table = self.t.tables_from_metadata(transition_metadata(['_none', 'leftovers', name]))
                self.assertIsNotNone(table.berries)
        self.assertIsNone(self.t.MoveTable._field_defaults['berries'])

    def test_none_of_the_seven_gives_none(self):
        self.assertIsNone(self.t.tables_from_metadata(transition_metadata(['_none', 'leftovers'])).berries)
        self.assertIsNone(self.t.tables_from_metadata(w15.transition_metadata()).berries)

    def test_builder_refusals_are_not_caught(self):
        """A Leppa pool whose move row has no valid pp raises (berries.from_metadata); without a member it builds."""
        meta = transition_metadata()
        endure = MOVES.index('endure')
        meta['moves'][endure] = dict(meta['moves'][endure], pp=0)
        with self.assertRaisesRegex(ValueError, 'no valid pp'):
            self.t.tables_from_metadata(meta)
        meta['vocabulary'] = dict(meta['vocabulary'], items=['_none', 'leftovers'])
        self.assertIsNone(self.t.tables_from_metadata(meta).berries)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class StatusBerryStepTests(W09Harness, unittest.TestCase):
    def test_each_status_berry_cures_its_own_status_only(self):
        lanes, want = [], []
        for item, cured in CURES.items():
            for status in (PAR, BRN, PSN, TOX, SLP, FRZ):
                lanes.append((SPLASH, own(item=item, status=status, status_counter=3)))
                want.append((item, status, status in cured))
        s = self.play(self.build(lanes), self.chance(len(lanes)))
        items, statuses = self.at(s, 'item', 0), self.at(s, 'status', 0)
        for lane, (item, status, cured) in enumerate(want):
            with self.subTest(item=ITEMS[item], status=status):
                if cured:
                    self.assertEqual((int(items[lane]), int(statuses[lane])), (0, NONE_))
                else:
                    self.assertEqual((int(items[lane]), int(statuses[lane])), (item, status))

    def test_pecha_cures_toxic_and_its_counter(self):
        lanes = [(SPLASH, own(item=PECHA, status=TOX, status_counter=3)),
                 (SPLASH, own(item=LEFTOVERS, status=TOX, status_counter=3))]
        s = self.play(self.build(lanes), self.chance(2))
        self.assertEqual(self.at(s, 'status', 0).tolist(), [NONE_, TOX])
        self.assertEqual(int(self.at(s, 'status_counter', 0)[0]), 0)
        self.assertEqual(self.at(s, 'item', 0).tolist(), [0, LEFTOVERS])

    def test_rest_then_chesto(self):
        lanes = [(REST, own(item=CHESTO, hp=100)), (REST, own(item=LEFTOVERS, hp=100))]
        s = self.play(self.build(lanes), self.chance(2))
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [320, 320])
        self.assertEqual(self.at(s, 'status', 0).tolist(), [NONE_, SLP])
        self.assertEqual(self.at(s, 'item', 0).tolist(), [0, LEFTOVERS])
        self.assertEqual(self.at(s, 'rest_origin', 0).tolist(), [False, True])
        self.assertEqual(int(self.at(s, 'status_counter', 0)[0]), 0)

    def test_yawn_then_chesto_the_same_turn(self):
        """The residual's closing Update (new): a Yawn sleep at the residual is cured before the next request."""
        lanes = [(SPLASH, own(item=CHESTO, yawn_counter=1)), (SPLASH, own(item=LEFTOVERS, yawn_counter=1))]
        s = self.play(self.build(lanes), self.chance(2))
        self.assertEqual(self.at(s, 'status', 0).tolist(), [NONE_, SLP])
        self.assertEqual(self.at(s, 'item', 0).tolist(), [0, LEFTOVERS])
        self.assertEqual(self.at(s, 'yawn_counter', 0).tolist(), [0, 0])

    def test_post_residual_update_skipped_when_a_replacement_intervenes(self):
        """The foe faints to poison at the residual: the replacement request returns before the Update
        (sim/battle.ts:2981-2986), so the Chesto stays held this step."""
        lanes = [(SPLASH, merge(own(item=CHESTO, yawn_counter=1), foe(hp=1, status=PSN))),
                 (SPLASH, merge(own(item=CHESTO, yawn_counter=1), foe(status=PSN)))]
        s = self.play(self.build(lanes), self.chance(2))
        self.assertEqual(int(self.at(s, 'hp', 1)[0]), 0)
        self.assertEqual(int(self.at(s, 'item', 0)[0]), CHESTO)
        self.assertEqual((int(self.at(s, 'item', 0)[1]), int(self.at(s, 'status', 0)[1])), (0, NONE_))

    def test_chesto_ends_nightmare(self):
        lanes = [(SPLASH, own(item=CHESTO, status=SLP, status_counter=3, volatile=NIGHTMARE)),
                 (SPLASH, own(item=LEFTOVERS, status=SLP, status_counter=3, volatile=NIGHTMARE))]
        s = self.play(self.build(lanes), self.chance(2))
        volatile = self.at(s, 'volatile', 0).astype(np.int64)
        self.assertEqual(int(volatile[0]) & NIGHTMARE, 0)
        self.assertEqual(int(volatile[1]) & NIGHTMARE, NIGHTMARE)
        self.assertEqual(self.at(s, 'status', 0).tolist(), [NONE_, SLP])

    def test_persim_cures_confusion_and_keeps_a_major_status(self):
        lanes = [(SPLASH, own(item=PERSIM, status=PAR, confusion_counter=3)),
                 (SPLASH, own(item=CHERI, status=PAR, confusion_counter=3))]
        s = self.play(self.build(lanes), self.chance(2))
        self.assertEqual((int(self.at(s, 'item', 0)[0]), int(self.at(s, 'status', 0)[0]),
                          int(self.at(s, 'confusion_counter', 0)[0])), (0, PAR, 0))
        self.assertEqual((int(self.at(s, 'item', 0)[1]), int(self.at(s, 'status', 0)[1])), (0, NONE_))
        self.assertGreater(int(self.at(s, 'confusion_counter', 0)[1]), 0)

    def test_recoil_ko_leaves_the_berry_and_a_pre_recoil_status_is_eaten_after_recoil(self):
        """Static paralyses the Double-Edge user at its DamagingHit (before recoil). A recoil KO leaves Cheri uneaten (no
        Update reaches a 0-HP holder; the pre-recoil Lum site never offers it); a survivor eats it at the post-hit Update."""
        lanes = [(DOUBLEEDGE, merge(own(item=CHERI, hp=1), foe(ability=STATIC))),
                 (DOUBLEEDGE, merge(own(item=CHERI), foe(ability=STATIC))),
                 (DOUBLEEDGE, merge(own(item=LEFTOVERS), foe(ability=STATIC)))]
        s = self.play(self.build(lanes), self.chance(3))
        self.assertEqual(int(self.at(s, 'hp', 0)[0]), 0)
        self.assertEqual(int(self.at(s, 'item', 0)[0]), CHERI)
        self.assertEqual((int(self.at(s, 'item', 0)[1]), int(self.at(s, 'status', 0)[1])), (0, NONE_))
        self.assertEqual(int(self.at(s, 'status', 0)[2]), PAR)   # control: Static landed


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LeppaStepTests(W09Harness, unittest.TestCase):
    def pp(self, s):
        return np.asarray(s.pp)[:, 0, 0]

    def test_first_empty_slot_of_several(self):
        lanes = [(TACKLE, merge(own(item=LEPPA), own_slots('moves', (TACKLE, SPLASH, ERUPTION, TACKLE)),
                                own_slots('pp', (5, 0, 0, 3))))]
        s = self.play(self.build(lanes), self.chance(1))
        self.assertEqual(int(self.at(s, 'item', 0)[0]), 0)
        self.assertEqual(self.pp(s)[0].tolist(), [4, 10, 0, 3])

    def test_a_five_pp_move_restores_to_eight(self):
        lanes = [(TACKLE, merge(own(item=LEPPA), own_slots('moves', (TACKLE, ERUPTION, SPLASH, SPLASH)),
                                own_slots('pp', (5, 0, 7, 7))))]
        s = self.play(self.build(lanes), self.chance(1))
        self.assertEqual(self.pp(s)[0].tolist(), [4, 8, 7, 7])

    def test_no_slot_at_zero_no_eat_and_padding_ignored(self):
        lanes = [(TACKLE, merge(own(item=LEPPA), own_slots('pp', (5, 3, 16, 2)))),
                 (TACKLE, merge(own(item=LEPPA), own_slots('moves', (TACKLE, 0, 0, 0)), own_slots('pp', (5, 0, 0, 0))))]
        s = self.play(self.build(lanes), self.chance(2))
        self.assertEqual(self.at(s, 'item', 0).tolist(), [LEPPA, LEPPA])
        self.assertEqual(self.pp(s)[0].tolist(), [4, 3, 16, 2])
        self.assertEqual(self.pp(s)[1].tolist(), [4, 0, 0, 0])

    def test_pressure_depletion_eats_at_the_next_update(self):
        lanes = [(TACKLE, merge(own(item=LEPPA), own_slots('pp', (2, 7, 7, 7)), foe(ability=PRESSURE))),
                 (TACKLE, merge(own(item=LEPPA), own_slots('pp', (2, 7, 7, 7))))]
        s = self.play(self.build(lanes), self.chance(2))
        self.assertEqual(self.at(s, 'item', 0).tolist(), [0, LEPPA])
        self.assertEqual(self.pp(s)[:, 0].tolist(), [10, 1])

    def test_a_miss_with_the_last_pp_eats_at_the_action_end(self):
        """No post-hit Update on a miss (scripts.ts:490 path); the action's closing Update eats (sim/battle.ts:2989)."""
        lanes = [(TACKLE, merge(own(item=LEPPA), own_slots('pp', (1, 7, 7, 7))))] * 2
        s = self.play(self.build(lanes), self.chance(2, accuracy=[99, 0]))
        self.assertEqual(int(self.at(s, 'hp', 1)[0]), 320)          # the miss
        self.assertEqual(self.at(s, 'item', 0).tolist(), [0, 0])
        self.assertEqual(self.pp(s)[:, 0].tolist(), [10, 10])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class StandaloneUpdateTests(W09Harness, unittest.TestCase):
    """transition._w09_update executed directly under an explicit eligible mask."""
    STANDALONE_ITEMS = ['_none', '#noeffect', 'mail', *BERRIES]

    def table_with(self, items):
        from gpu_engine import berries
        return self.table._replace(berries=berries.from_metadata(transition_metadata(items)))

    def test_eligible_lanes_only_both_sides(self):
        s = self.build([(SPLASH, merge(own(item=CHESTO, status=SLP, status_counter=3, sleep_skipped=1,
                                           rest_origin=True), foe(item=RAWST, status=BRN)))] * 2)
        out = self.t._w09_update(s, self.table, np.asarray([True, False]))
        self.assertEqual(self.at(out, 'item', 0).tolist(), [0, CHESTO])
        self.assertEqual(self.at(out, 'item', 1).tolist(), [0, RAWST])
        self.assertEqual(self.at(out, 'status', 0).tolist(), [NONE_, SLP])
        self.assertEqual(self.at(out, 'status', 1).tolist(), [NONE_, BRN])
        self.assertEqual(self.at(out, 'sleep_skipped', 0).tolist(), [0, 1])
        self.assertEqual(self.at(out, 'rest_origin', 0).tolist(), [False, True])
        self.assertEqual(self.at(out, 'status_counter', 0).tolist(), [0, 3])

    def test_no_table_is_identity(self):
        s = self.build([(SPLASH, own(item=CHERI, status=PAR))])
        out = self.t._w09_update(s, self.table._replace(berries=None), True)
        self.assertIs(out, s)

    def test_shared_id_and_mail_are_never_eaten(self):
        items = self.STANDALONE_ITEMS
        table = self.table_with(items)
        lanes = [(SPLASH, own(item=items.index(name), status=status, confusion_counter=3))
                 for name in ('#noeffect', 'mail') for status in (PAR, BRN, PSN, TOX, SLP, FRZ)]
        s = self.build(lanes)
        out = self.t._w09_update(s, table, True)
        for name in ('item', 'status', 'confusion_counter', 'pp'):
            self.assertTrue(np.array_equal(np.asarray(getattr(out, name)), np.asarray(getattr(s, name))), name)

    def test_holder_without_hp_is_not_offered(self):
        s = self.build([(SPLASH, own(item=CHERI, status=PAR, hp=0))])
        out = self.t._w09_update(s, self.table, True)
        self.assertEqual(int(self.at(out, 'item', 0)[0]), CHERI)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class UnchangedTrajectoryTests(W09Harness, unittest.TestCase):
    def test_no_holder_means_the_table_changes_nothing(self):
        lanes = [(TACKLE, own(item=LEFTOVERS, status=PAR)), (REST, own(hp=100)), (SPLASH, own(yawn_counter=1)),
                 (DOUBLEEDGE, foe(ability=STATIC)), (TACKLE, own(status=TOX, status_counter=2))]
        s = self.build(lanes)
        a = self.play(s, self.chance(len(lanes)))
        b = self.play(s, self.chance(len(lanes)), table=self.table._replace(berries=None))
        for name in a._fields:
            self.assertTrue(np.array_equal(np.asarray(getattr(a, name)), np.asarray(getattr(b, name))), name)


class PendingRefitTests(unittest.TestCase):
    """Both multi-hit (W05) and delayed-impact (W08) per-hit Updates are now wired on main."""
    def test_delayed_impact_update_is_wired_after_w08_lum_update(self):
        src = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8').splitlines()
        lum_hits = [i for i, line in enumerate(src, 1) if '_lum_update(work,table,_w08_r.lands' in line]
        w09_hits = [i for i, line in enumerate(src, 1) if '_w09_update(work,table,_w08_r.lands' in line]
        self.assertEqual(len(lum_hits), 2, lum_hits)
        self.assertEqual(w09_hits, [i + 1 for i in lum_hits], (lum_hits, w09_hits))


if __name__ == '__main__':
    unittest.main()
