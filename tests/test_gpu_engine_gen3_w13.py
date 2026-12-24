"""Gen 3 batch W13 (M09b wire): Ingrain, Nightmare, Ghost Curse and Memento through the real step.

Engine changes under test (the module gpu_engine/residual_volatiles.py is batch M09b-mod's, frozen, tested by its own
module tests):
- gpu_engine/residual_order.py: three order-10 kinds appended as events 14-19 (Ingrain subOrder 1, Nightmare 7, Curse 8),
  one event per side, each pair on its own tie (TIE_PAIR 7, 8, 9);
- gpu_engine/transition.py: ChanceInputs.residual_ties ([B,8], bound 2, salt 3872983; columns 0 Ingrain, 1 Nightmare,
  2 Curse, 3-7 later waves), sampled by sample_chance_inputs and resumed from BattleState.residual_tie_draws; the move-use
  site of the four members; the three residual handlers; Nightmare's clear at every status-writing site
  (_nightmare_sync); the faint block's FAINT_CLEAR; the device public writes;
- gpu_engine/state.py: BattleState.residual_tie_draws ([B,8] int32, last leaf, 0 in empty_state);
- gpu_engine/baton.py: BATON_VOLATILE_COPY = LEECH_SEED | TRUANT | residual_volatiles.BATON_COPY (ROOTED, CURSED);
- gpu_engine/chance_consumers.py / phase_d_chance.py / conditional_law.py: since the wave-1 integration, the registered
  residual_ties coordinate (finite_law.RESIDUAL_TIES_COORDINATES): a both-seat Ingrain pair declares residual_ties.0; a
  both-seat Nightmare / Curse pair keeps a named whole-root refusal (RESIDUAL_TIES_NATIVE_ORDER_UNSUPPORTED, and
  SAVED_RESIDUAL_TIES_NATIVE_ORDER_UNSUPPORTED on a resumed root); RESIDUAL_TIES_COORDINATE_UNREGISTERED and
  SAVED_RESIDUAL_TIES_UNBOUND are retired;
- gpu_engine/future_state.py: the residual_tie_draws FIELD_POLICY row;
- gpu_engine/ported/m09b.json: Ingrain, Memento, Nightmare admitted; B00:curse retired.

Simulator (Showdown 24c80eef, Gen 3 view):
- Ingrain data/moves.ts:9614-9645 (accuracy true :9616, volatileStatus :9623, -start move: Ingrain :9626, heal
  baseMaxhp/16 :9629-9631, trap :9632-9634, drag-out :9636-9639); data/mods/gen4/moves.ts:699-706 (10/1 :703-704);
  battle.heal at full HP returns false with no line (sim/battle.ts:2308; sim/pokemon.ts:1668);
- Nightmare data/moves.ts:12706-12734 (flags protect :12715, noCopy :12718, slp only :12719-12722, -start :12723,
  baseMaxhp/4 :12725-12728); data/mods/gen3/moves.ts:458-461 (accuracy true); data/mods/gen4/moves.ts:987-994 (10/7);
  data/mods/gen3/conditions.ts:16-18 (a new sleep removes it); sim/pokemon.ts:1697-1703, 1778-1783 (cureStatus /
  clearStatus remove it, -end ... Nightmare [silent]);
- Curse data/moves.ts:3269-3311 (cursed target fails :3291-3293, directDamage(maxhp/2) :3295-3297, -start ... Curse
  [of] :3300, residual baseMaxhp/4 :3303-3305); data/mods/gen4/moves.ts:268-288 (flags metronome only :270, non-Ghost
  boosts :272-276, Substitute deletes volatileStatus and onHit :277-280, 10/8 :284-285); sim/battle.ts:2241-2292
  (directDamage: no Damage event, -damage with no [from]);
- Memento data/moves.ts:11630-11648 (flags protect :11638, boosts atk -2 spa -2 :11639-11642, selfdestruct ifHit
  :11643); data/mods/gen3/moves.ts:395-398 (accuracy true); sim/battle-actions.ts:1346-1348 (ifHit faint);
  WIRE-RULINGS M09b.R2 (capped first, ability before Mist at ordinary Speed).

Harness: tests/test_gpu_engine_gen3_w04.py's (320-HP level-100 lanes, every stat 200, side 0 faster at Speed 301 uses
its slot-0 move, side 1 Splash unless stated; no crit, maximum damage roll), with this batch's metadata and an explicit
residual_ties stream. Nothing here imports or assumes the sibling W15 (Magnitude / Present / Tri Attack).

W13 second amendment (the clearance verdict, section 1): NightmareClearTests' Lum lane 3 also asserts the berry is eaten
(item 5); RepeatedPauseTests (item 3: a second pause of one turn keeps the original saved block);
PredecessorStreamInvarianceTests (item 5: the independent predecessor reference values, produced at 34576d9e8c, are
pasted into PREDECESSOR_STREAM_REFERENCE at the wave-1 integration).

Gen 3 batch W05 (wave-2 refit on K, the frozen layout): W05 appends ChanceInputs.multihit at position 10, the state leaf
multihit_draws after residual_tie_draws, the MoveTable fields multihit and held_extra after random_power, and the forty
finite-law coordinates multihit.{seat}.{column} after the eight residual_ties.* coordinates. W13's names keep their frozen
positions (residual_ties at ChanceInputs position 9, no longer last); the W13 expectations below are restated against
those positions, followed by an exact W05 suffix. W05's per-hit loop adds two status-writing sites with their own
Nightmare snapshot and sync (design ruling Q5, sites a and b), so the snapshot / sync census is (14, 14): the twelve W13
anchors are all kept and the two new ones are checked where they sit.

Gen 3 batch W06 (M03) appends lock_fatigue (ChanceInputs position 11), the ten lock leaves, MoveTable.locked_moves and the
coordinates lock_fatigue.{seat}, and one more snapshot / sync pair (Uproar's wake): the census is (15, 15).
"""
import ast
import importlib.util
import json
from pathlib import Path
import re
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
TEST = 'tests/test_gpu_engine_gen3_w13.py'
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
NORMAL, GRASS, PSYCHIC, GHOST, DARK = 1, 5, 11, 14, 16

# Bits (g07_volatile_bits.md table 1.1): ROOTED 3, NIGHTMARE 18, CURSED 19; LEECH_SEED and TRUANT from state.py.
ROOTED, NIGHTMARE, CURSED = 1 << 3, 1 << 18, 1 << 19
SLP = 5

# The simulator literals of the four members (file:line in the module docstring above).
SIMULATOR = {
    'ingrain': dict(order=10, suborder=1, heal_den=16, accuracy=True, protect=False),   # gen4 :703-704; :9630
    'nightmare': dict(order=10, suborder=7, damage_den=4, accuracy=True, protect=True),  # gen4 :991-992; :12727; :12715
    'curse': dict(order=10, suborder=8, damage_den=4, cost_den=2, accuracy=True, protect=False),  # gen4 :284-285, :270
    'memento': dict(boosts=(-2, 0, -2, 0, 0, 0, 0), accuracy=True, protect=True),       # :11639-11642; gen3 :395-398
}

TRANSITION_MOVES = ['_none', 'struggle', 'splash', 'tackle', 'ingrain', 'nightmare', 'curse', 'memento', 'spore', 'rest',
                    'protect', 'batonpass', 'whirlwind', 'growl']
(STRUGGLE, SPLASH, TACKLE, INGRAIN, NIGHTMARE_MOVE, CURSE, MEMENTO, SPORE, REST, PROTECT, BATONPASS, WHIRLWIND,
 GROWL) = range(1, 14)
T_ABILITIES = ['_none', 'thickfat', 'clearbody', 'whitesmoke', 'hypercutter', 'shedskin']
THICKFAT, CLEARBODY, WHITESMOKE, HYPERCUTTER, SHEDSKIN = range(1, 6)
T_ITEMS = ['_none', 'leftovers', 'lumberry']
LUM = 2


def fragment_doc():
    return json.loads((ROOT / 'gpu_engine' / 'ported' / 'm09b.json').read_text(encoding='utf-8'))


def transition_metadata():
    def row(name, power, typ, category, accuracy, flags, priority=0, pp=10):
        return dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].title(), category=category, pp=pp,
                    accuracy=accuracy, priority=priority, flags=flags)
    pm = {'protect': 1, 'mirror': 1}
    rows = [None, row('struggle', 50, NORMAL, 'Physical', True, {'contact': 1}),
            row('splash', 0, NORMAL, 'Status', True, {}),
            row('tackle', 35, NORMAL, 'Physical', 95, dict(pm, contact=1)),
            row('ingrain', 0, GRASS, 'Status', True, {'snatch': 1, 'metronome': 1}, pp=20),     # data/moves.ts:9614-9622
            row('nightmare', 0, GHOST, 'Status', True, dict(pm, metronome=1), pp=15),           # :12706-12715; gen3 :458-461
            row('curse', 0, GHOST, 'Status', True, {'metronome': 1}),                           # gen4 :268-270
            row('memento', 0, DARK, 'Status', True, dict(pm, metronome=1)),                     # :11630-11638; gen3 :395-398
            row('spore', 0, GRASS, 'Status', 100, dict(pm, powder=1), pp=15),
            row('rest', 0, PSYCHIC, 'Status', True, {}),
            row('protect', 0, NORMAL, 'Status', True, {}, priority=3),
            row('batonpass', 0, NORMAL, 'Status', True, {'metronome': 1}, pp=40),
            row('whirlwind', 0, NORMAL, 'Status', 100, {'mirror': 1}, priority=-6, pp=20),
            row('growl', 0, NORMAL, 'Status', 100, pm)]
    chart = np.ones((17, 17))
    chart[NORMAL - 1, GHOST - 1] = 0   # Status moves ignore immunity (sim/battle-actions.ts ignoreImmunity default); no
    # Ghost -> Normal row is authored, so no member's test depends on the step's treatment of a typed Status move.
    return {'vocabulary': dict(moves=TRANSITION_MOVES, abilities=T_ABILITIES, items=T_ITEMS,
                               species=['_none', 'a', 'b', 'c', 'd', 'e', 'f'], types=TYPES), 'moves': rows,
            'type_chart': chart.tolist()}


# The frozen layouts W13 appends to (wave-1 integration: W13's additions are not required to be LAST, only to sit where the
# frozen layout puts them, after everything that predates W13, with that prefix unchanged).
# gpu_engine/state.py:33-127: BattleState through Gen 3 batch W03b's random_power_draws (:124-127), in declaration order;
# W13's residual_tie_draws follows it (:128-132). The same set is finite_gameplay_comparison.PRE_RESIDUAL_TIES_FIELDS
# ("the complete W03b layout: the current layout before Gen 3 batch W13's saved residual_ties copy", :65-66).
PRE_W13_BATTLE_STATE = (
    'species', 'level', 'hidden_power_type', 'hidden_power_power', 'happiness', 'gender', 'types', 'base_types', 'stats',
    'hp', 'max_hp', 'status', 'status_counter', 'sleep_skipped', 'rest_origin', 'moves', 'pp', 'disabled', 'choice_move',
    'last_move', 'last_action_kind', 'last_action_index', 'encore_move', 'encore_counter', 'charge_move', 'charge_counter',
    'item', 'ability', 'base_ability', 'boosts', 'volatile', 'confusion_counter', 'protect_counter', 'substitute_hp',
    'active', 'entry_pending', 'active_turns', 'trapped', 'trap_source', 'forced_switch', 'baton_pass', 'queued_actor',
    'queued_actions', 'queued_stall', 'pending_residual', 'residual_draws', 'phazing_draws', 'secondary_draws',
    'sleep_talk_draws', 'replacement_count', 'spikes', 'wish_counter', 'wish_amount', 'weather', 'weather_counter', 'turn',
    'keys', 'done', 'winner', 'truant_loaf', 'item_knocked', 'effect_draws', 'recharge_counter', 'perish_counter',
    'yawn_counter', 'partial_trap_counter', 'partial_trap_source',
    'transformed', 'transform_species', 'transform_stats', 'transform_moves', 'transform_pp', 'transform_hidden_power',
    'shed_skin_draws', 'queued_switch_target', 'queued_run_switch', 'attract_source',
    'reflect_counter', 'light_screen_counter', 'safeguard_counter', 'mist_counter',
    'random_power_draws')
W13_STATE_LEAVES = ('residual_tie_draws',)          # state.py:128-132
# Gen 3 batch W05 (wave-2 refit, frozen layout): W05's saved multihit copy is the one later leaf declared after W13's
# (BattleState position 83, after residual_tie_draws at 82). Before W05 this was () ("no later wave's leaf is declared in
# state.py at this head").
# Gen 3 wave 3..13 (W26 leaves 115-119, W27 leaf 120, W25 leaves 121-126).
LATER_STATE_LEAVES = ('multihit_draws', 'future_counter', 'future_move', 'future_damage', 'future_source',
                      'delayed_accuracy_draws', 'active_move_actions', 'stockpile_layers',
                      'locked_move', 'locked_counter', 'locked_aux', 'bide_damage', 'bide_source',
                      'locked_stamp', 'lock_clock', 'charge_stamp', 'recharge_stamp', 'lock_fatigue_draws',
                      'nature', 'item_pick_draws',
                      'taunt_counter', 'disable_counter', 'disable_move', 'lock_on_counter', 'lock_on_target',
                      'fury_cutter_mult', 'fury_cutter_turns', 'party_order',
                      'quick_claw_draw', 'held_extra_draws', 'crit_third_draws', 'last_item',
                      'mimic_restore', 'pp_ups', 'last_used_move', 'last_used_type', 'conversion_type_draws',
                      'bounce_accuracy_draws',
                      'last_attacked_move', 'last_attacker', 'prev_attacked_move', 'prev_attacker',
                      'caller_pick_draws', 'metronome_draws')
# gpu_engine/transition.py:58-94: MoveTable through Gen 3 batch W04's side_conditions, in declaration order; W13's
# residual_volatiles follows it (:95-96); W15's random_power is declared after it, "appended last" (:97-98).
PRE_W13_MOVE_TABLE = (
    'power', 'type', 'physical', 'accuracy', 'always_hit', 'priority', 'type_num', 'type_den', 'struggle',
    'effects', 'items', 'weather', 'entry', 'absorption', 'combat', 'pressure', 'sustain', 'damage_moves',
    'variable_moves', 'pursuit', 'baton', 'phazing', 'linked_traps', 'critical', 'secondary', 'sleep_talk',
    'self_destruct', 'encore', 'focus_punch', 'solar_beam', 'public_port', 'infatuation', 'transform', 'forecast', 'ohko',
    'formula_moves', 'side_conditions')
W13_TABLE_FIELDS = ('residual_volatiles',)          # transition.py:95-96
# W15, declared after W13; then Gen 3 batch W05's multihit and held_extra (wave-2 refit, frozen layout: MoveTable
# positions 39 and 40). Before W05 this was ('random_power',). Rage / Leppa batch through W26 (copy 52) and W27 (reflect_steal 53).
LATER_TABLE_FIELDS = ('random_power', 'multihit', 'held_extra', 'power_markers', 'berries', 'future_attack',
                      'gated_moves', 'stockpile', 'locked_moves', 'two_turn', 'move_targets', 'restrictions', 'markers',
                      'special_damage', 'copy', 'reflect_steal')


def appended_layout_problems(names, prefix, own, later=()):
    """What W13 guarantees in ANY later tree, as a list of violations (empty when it holds): the pre-W13 prefix is
    unchanged and first; W13's own names sit exactly at the positions the frozen layout gives them (directly after the
    prefix, in their order, each once); everything after them is a later append (no prefix or W13 name repeated there);
    and any later wave's declared names that are present keep their declared order after W13's. The total length is not
    fixed: later waves may append."""
    names, prefix, own = list(names), list(prefix), list(own)
    problems = []
    if names[:len(prefix)] != prefix:
        problems.append('pre-W13 layout changed: %r' % (names[:len(prefix)],))
    at = len(prefix)
    if names[at:at + len(own)] != own:
        problems.append('W13 names not at %d..%d: %r' % (at, at + len(own) - 1, names[at:at + len(own)]))
    for name in own:
        if names.count(name) != 1:
            problems.append('%s present %d times' % (name, names.count(name)))
    tail = names[at + len(own):]
    repeated = [n for n in tail if n in prefix or n in own]
    if repeated:
        problems.append('earlier names after the W13 append: %r' % (repeated,))
    present = [n for n in later if n in names]
    positions = [names.index(n) for n in present]
    if positions != sorted(positions) or any(p < at + len(own) for p in positions):
        problems.append('later-wave names out of the declared order: %r' % (list(zip(present, positions)),))
    return problems


def merge(*edits):
    out = {}
    for edit in edits:
        for field, writes in edit.items():
            out.setdefault(field, []).extend(writes)
    return out


def bits(side, value, mon=0):
    return {'volatile': [((side, mon), value)]}


FOE = lambda move: {'moves': [((1, 0, 0), move)]}
FASTER_FOE = {'stats': [((1, 0, 5), 400)]}
EQUAL_SPEED = {'stats': [((0, 0, 5), 200)]}
GHOST_USER = {'types': [((0, 0, 0), GHOST)]}
ASLEEP = lambda side, counter=5: {'status': [((side, 0), SLP)], 'status_counter': [((side, 0), counter)]}
SUB = lambda side, hp: {'substitute_hp': [((side, 0), hp)]}
HP = lambda side, hp, max_hp=None: merge({'hp': [((side, 0), hp)]}, {} if max_hp is None else {'max_hp': [((side, 0), max_hp)]})
ABILITY = lambda side, ability: {'ability': [((side, 0), ability)]}
LAST_MON = lambda side: {'hp': [((side, p), 0) for p in range(1, 6)]}   # only the active is alive


class FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m09b.json (no JAX)."""

    def test_schema_members_and_the_retirement(self):
        d = fragment_doc()
        self.assertEqual((d['schema'], d['batch']), ('pokezero.ported.fragment.v1', 'W13'))
        self.assertEqual({e['id']: e['source'] for e in d['moves']},
                         {'ingrain': 'data/moves.ts:9614', 'memento': 'data/moves.ts:11630',
                          'nightmare': 'data/moves.ts:12706'})
        for e in d['moves']:
            self.assertEqual(e['test'], TEST)
        self.assertEqual((d['abilities'], d['items'], d['conditional']), ([], [], []))
        self.assertEqual(d['retires'], ['B00:curse'])
        # Mutation negative "fragment admitting curse in moves": Curse is B00's id; this fragment only retires its rule.
        self.assertNotIn('curse', {e['id'] for e in d['moves']} | set(d['noop']['moves']))


class SourceTests(unittest.TestCase):
    """Appended fields and the saved leaf (AST; no JAX)."""

    @classmethod
    def setUpClass(cls):
        cls.transition = ast.parse((ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8'))
        cls.state = ast.parse((ROOT / 'gpu_engine' / 'state.py').read_text(encoding='utf-8'))
        cls.source = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')

    @staticmethod
    def fields(tree, name):
        node = next(n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == name)
        return [s for s in node.body if isinstance(s, ast.AnnAssign)]

    def test_chance_inputs_append_residual_ties_after_random_power(self):
        """Gen 3 batch W05 (wave-2 refit, frozen layout): residual_ties keeps ChanceInputs position 9, directly after
        random_power at 8, with a None default; it is no longer last. W05's multihit follows it at position 10 (None
        default), checked as a separate exact suffix. Before W05 this test read names[-2:] == ['random_power',
        'residual_ties'] and the LAST field's default."""
        fields = self.fields(self.transition, 'ChanceInputs')
        names = [f.target.id for f in fields]
        self.assertEqual(names[8:10], ['random_power', 'residual_ties'])
        self.assertEqual(names.index('residual_ties'), 9)
        self.assertEqual(names.count('residual_ties'), 1)
        self.assertIsNone(fields[9].value.value)
        self.assertEqual(names[10:], ['multihit', 'delayed_accuracy', 'lock_fatigue', 'item_pick', 'quick_claw', 'held_extra', 'crit_third', 'conversion_type', 'bounce_accuracy'])
        for i in range(10, 19):
            self.assertIsNone(fields[i].value.value)

    def test_the_state_leaf_is_last_and_the_table_field_appended(self):
        """Wave-1 integration: the name is historical. W13's leaf and table field need not be last (W15's random_power is
        declared after residual_volatiles, transition.py:97-98); they must sit at the frozen positions directly after the
        unchanged pre-W13 layout (PRE_W13_BATTLE_STATE / PRE_W13_MOVE_TABLE above), each once, with later waves only
        appended after them in their declared order."""
        names = [f.target.id for f in self.fields(self.state, 'BattleState')]
        self.assertEqual(appended_layout_problems(names, PRE_W13_BATTLE_STATE, W13_STATE_LEAVES, LATER_STATE_LEAVES), [])
        self.assertEqual(names.index('residual_tie_draws'), len(PRE_W13_BATTLE_STATE))
        self.assertEqual(names[len(PRE_W13_BATTLE_STATE) - 1:len(PRE_W13_BATTLE_STATE) + 1],
                         ['random_power_draws', 'residual_tie_draws'])
        table = [f.target.id for f in self.fields(self.transition, 'MoveTable')]
        self.assertEqual(appended_layout_problems(table, PRE_W13_MOVE_TABLE, W13_TABLE_FIELDS, LATER_TABLE_FIELDS), [])
        self.assertEqual(table.index('residual_volatiles'), len(PRE_W13_MOVE_TABLE))
        self.assertEqual(table[len(PRE_W13_MOVE_TABLE) - 1:len(PRE_W13_MOVE_TABLE) + 1],
                         ['side_conditions', 'residual_volatiles'])

    def test_a_reordered_or_missing_w13_field_is_caught(self):
        """The negative half of the test above: the same check refuses every mutated layout."""
        state = list(PRE_W13_BATTLE_STATE) + list(W13_STATE_LEAVES)
        table = list(PRE_W13_MOVE_TABLE) + list(W13_TABLE_FIELDS) + list(LATER_TABLE_FIELDS)
        self.assertEqual(appended_layout_problems(state, PRE_W13_BATTLE_STATE, W13_STATE_LEAVES), [])
        self.assertEqual(appended_layout_problems(state + ['a_later_leaf'], PRE_W13_BATTLE_STATE, W13_STATE_LEAVES), [])
        self.assertEqual(appended_layout_problems(table, PRE_W13_MOVE_TABLE, W13_TABLE_FIELDS, LATER_TABLE_FIELDS), [])
        mutants = {
            'state leaf missing': (state[:-1], PRE_W13_BATTLE_STATE, W13_STATE_LEAVES, ()),
            'state leaf before random_power_draws': (state[:-2] + [state[-1], state[-2]], PRE_W13_BATTLE_STATE,
                                                     W13_STATE_LEAVES, ()),
            'state leaf moved to the front': ([state[-1]] + state[:-1], PRE_W13_BATTLE_STATE, W13_STATE_LEAVES, ()),
            'a leaf inserted before the state leaf': (state[:-1] + ['a_later_leaf', state[-1]], PRE_W13_BATTLE_STATE,
                                                      W13_STATE_LEAVES, ()),
            'state leaf duplicated': (state + ['residual_tie_draws'], PRE_W13_BATTLE_STATE, W13_STATE_LEAVES, ()),
            'pre-W13 leaf dropped': ([n for n in state if n != 'mist_counter'], PRE_W13_BATTLE_STATE,
                                     W13_STATE_LEAVES, ()),
            'table field missing': ([n for n in table if n != 'residual_volatiles'], PRE_W13_MOVE_TABLE,
                                    W13_TABLE_FIELDS, LATER_TABLE_FIELDS),
            'W15 field before the W13 field': (list(PRE_W13_MOVE_TABLE) + ['random_power', 'residual_volatiles'],
                                               PRE_W13_MOVE_TABLE, W13_TABLE_FIELDS, LATER_TABLE_FIELDS),
            'table field before side_conditions': (list(PRE_W13_MOVE_TABLE[:-1]) + ['residual_volatiles', 'side_conditions',
                                                   'random_power'], PRE_W13_MOVE_TABLE, W13_TABLE_FIELDS,
                                                   LATER_TABLE_FIELDS),
            'pre-W13 field repeated after the append': (table + ['side_conditions'], PRE_W13_MOVE_TABLE,
                                                        W13_TABLE_FIELDS, LATER_TABLE_FIELDS),
        }
        for label, (names, prefix, own, later) in mutants.items():
            with self.subTest(mutant=label):
                self.assertNotEqual(appended_layout_problems(names, prefix, own, later), [])

    def test_salt_and_save_resume_lines(self):
        self.assertIn('RESIDUAL_TIES_SALT = 3872983', self.source)
        self.assertIn('residual_tie_draws=jnp.where(resuming[:,None],state.residual_tie_draws,residual_tie_draws)',
                      self.source)
        # Mutation negative "residual_tie_draws not restored on resume" (also SuspendedReplayTests behaviourally).
        self.assertIn('work = work._replace(residual_tie_draws=jnp.where(defer_residual[:,None],residual_tie_draws,0))',
                      self.source)

    def test_every_named_sleep_site_is_followed_by_the_nightmare_sync(self):
        """W13 condition 5: each status-writing site keeps a `_nightmare_before` snapshot and calls _nightmare_sync after
        it (_lum_update covers every Lum call). Mutation negatives "omitting the clear at Lum / Rest" fail here and in
        NightmareClearTests.

        Gen 3 batch W05 (wave-2 refit, design ruling Q5): W05's per-hit loop (_w05_after_hit) adds two status-writing
        sites, each with its own snapshot and sync: (a) Twineedle's per-hit secondaries.apply and (b) the per-hit
        secondaries.apply_contact. The census is (14, 14) (before W05: (12, 12)); the twelve W13 anchors are all kept, and
        the two new anchors are checked site-locally: inside _w05_after_hit, in order, each anchor on its own snapshot line,
        followed by its call and then its own sync with no other snapshot or secondaries call between."""
        lum = next(n for n in self.transition.body if isinstance(n, ast.FunctionDef) and n.name == '_lum_update')
        self.assertIn('_nightmare_sync(_nightmare_before,state', ast.unparse(lum).replace(' ', ''))
        sync = '_nightmare_sync(_nightmare_before,work,_device_public=_device_public)'
        snapshots = self.source.count('_nightmare_before=work')
        syncs = self.source.count(sync)
        self.assertEqual(snapshots, syncs)
        # The fourteen above plus exactly one added by Gen 3 batch W06: Uproar's onTryHit wake clears SLP on every sleeping
        # active and syncs Nightmare after it. Pinned at its place, third in source order (after the natural wake, before
        # W05's per-hit sites and Rest's sleep), with its snapshot before the cure loop and its sync after it.
        self.assertEqual((snapshots, syncs), (14 + 1, 14 + 1))
        snaps = [x.start() for x in re.finditer(re.escape('_nightmare_before=work'), self.source)]
        sync_starts = [x.start() for x in re.finditer(re.escape(sync), self.source)]
        w06 = self.source.index('_w06_wakes=locks.uproar_wakes(')
        w06_snap = self.source.index('_nightmare_before=work', w06)
        w06_cure = self.source.index("for name in ('status','status_counter','sleep_skipped','rest_origin')", w06_snap)
        w06_sync = self.source.index(sync, w06_cure)
        self.assertEqual((snaps.index(w06_snap), sync_starts.index(w06_sync)), (2, 2))
        self.assertLess(self.source.index('# Gen 3 batch W13: the natural wake'), w06)
        self.assertLess(w06_sync, self.source.index('def _w05_after_hit('))
        self.assertLess(w06_sync, self.source.index("# Gen 3 batch W13: Rest's new sleep"))
        for anchor in ("# Gen 3 batch W13: Rest's new sleep", '# Gen 3 batch W13: the natural wake',
                       "# Gen 3 batch W13: Heal Bell's cureStatus", "# Gen 3 batch W13: and Aromatherapy's",
                       '# Gen 3 batch W13: a primary sleep', '# Gen 3 batch W13: Synchronize',
                       '# Gen 3 batch W13: an Effect Spore sleep on the attacker', '# Gen 3 batch W13: secondary statuses',
                       "# Gen 3 batch W13: the intercept's Effect Spore", '# Gen 3 batch W13: a copied Insomnia',
                       '# W13: a Shed Skin sleep cure', '# W13: the Yawn sleep'):
            self.assertIn(anchor, self.source, anchor)
        # The two W05 sites (design ruling Q5), site-local.
        helper = self.source.index('def _w05_after_hit(')
        helper_end = self.source.index('return _w05_update(', helper)
        self.assertEqual(self.source[helper:helper_end].count('_nightmare_before=work'), 2)
        self.assertEqual(self.source[helper:helper_end].count('work=' + sync), 2)
        previous = helper
        for anchor, call in (('# Gen 3 batch W05 (Q5 site a)', 'work=secondaries.apply(work,side,move,_ev.roll'),
                             ('# Gen 3 batch W05 (Q5 site b)', 'work=secondaries.apply_contact(work,side,move,_ce.roll')):
            with self.subTest(anchor=anchor):
                self.assertEqual(self.source.count(anchor), 1, anchor)
                at = self.source.index(anchor)
                self.assertLess(previous, at)
                self.assertLess(at, helper_end)
                line_start = self.source.rindex('\n', 0, at) + 1
                self.assertEqual(self.source[line_start:at].strip(), '_nightmare_before=work')
                call_at = self.source.index(call, at)
                sync_at = self.source.index('work=' + sync, call_at)
                self.assertLess(sync_at, helper_end)
                between = self.source[at:sync_at]
                self.assertNotIn('_nightmare_before=', between)
                self.assertEqual(between.count('secondaries.'), 1, between)
                previous = sync_at

    def test_the_faint_block_clears_faint_clear(self):
        # Mutation negative "faint block not clearing CURSED" (also FaintClearTests). The whole mask, exactly once:
        # W18 appended FOCUS_ENERGY (bit 9) and W27 appended interception.TURN_LOCAL (bits 23-24), keeping every earlier term.
        mask = '~(DESTINY_BOND|TRUANT|residual_volatiles.FAINT_CLEAR|FOCUS_ENERGY|interception.TURN_LOCAL)&0xffffffff)'
        self.assertEqual(self.source.count(mask), 1)


class ModuleLiteralTests(unittest.TestCase):
    def test_frozen_constants_against_the_simulator(self):
        from gpu_engine import residual_volatiles as rv
        self.assertEqual(rv.RESIDUAL_SUBORDER, {k: SIMULATOR[k]['suborder'] for k in ('ingrain', 'nightmare', 'curse')})
        self.assertEqual((rv.INGRAIN_HEAL_DEN, rv.NIGHTMARE_DEN, rv.CURSE_DEN, rv.CURSE_COST_DEN), (16, 4, 4, 2))
        self.assertEqual(rv.MEMENTO_BOOSTS, SIMULATOR['memento']['boosts'])
        self.assertEqual((rv.ROOTED, rv.NIGHTMARE, rv.CURSED), (ROOTED, NIGHTMARE, CURSED))
        self.assertEqual(rv.BATON_COPY, ROOTED | CURSED)
        self.assertEqual(rv.FAINT_CLEAR, ROOTED | NIGHTMARE | CURSED)
        from gpu_engine import residual_order as ro
        for kind in ('ingrain', 'nightmare', 'curse'):
            first, _ = ro.kind_events(kind)
            self.assertEqual(ro.EVENT_SUBORDER[first], rv.RESIDUAL_SUBORDER[kind], kind)

    def test_baton_mask(self):
        from gpu_engine import baton, power_markers
        from gpu_engine.state import FOCUS_ENERGY, LEECH_SEED, TRUANT
        # Gen 3 batch W14 (M09c) adds its own copied markers; wave 7 adds Grudge (bit 22, W10) and Lock-On (bit 13, W11);
        # wave 9 (W18) adds FOCUS_ENERGY (bit 9); W13's part of the mask is unchanged.
        self.assertEqual(baton.BATON_VOLATILE_COPY,
                         LEECH_SEED | TRUANT | ROOTED | CURSED | power_markers.ALL_BITS | (1 << 22) | (1 << 13) | FOCUS_ENERGY)
        self.assertFalse(baton.BATON_VOLATILE_COPY & NIGHTMARE)   # mutation negative "Baton copying NIGHTMARE"


class AmendSourceTests(unittest.TestCase):
    """W13 amend (reviewer dispatch), as source text: no JAX. The behaviour is in tests/test_gpu_engine_gen3_w13_public.py
    (CurseCostTakenTests, BatonCopyHookTests, BatonCarryPublicTests, DevicePressureTargetTests)."""

    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')
        cls.hooks = ast.parse((ROOT / 'gpu_engine' / 'engine_device_public_hooks.py').read_text(encoding='utf-8'))

    def test_the_curse_cost_line_records_damage_taken(self):
        """Item 1: the cost's hp_line keeps the default record_damage=True; the Memento faint's observe keeps False."""
        cost = 'device_public.hp_line(_device_public,work,side,_w13_curse.cost>0,source_class=device_public.HP_ACTION)'
        self.assertIn(cost, self.source)
        self.assertEqual(self.source.count(cost), 1)
        self.assertIn('device_public.observe(_device_public,work,_w13_memento.lands,record_damage=False)', self.source)
        at = self.source.index(cost)
        self.assertNotIn('record_damage', self.source[at:at + len(cost) + 40].split('\n')[0])

    def test_one_baton_mechanism(self):
        """Item 2: the batch's call-site patch is gone; baton_copy's name set carries ingrain and curse, never nightmare."""
        self.assertNotIn('_w13_name', self.source)
        self.assertNotIn("('curse',residual_volatiles.CURSED)", self.source)
        fn = next(n for n in ast.walk(self.hooks) if isinstance(n, ast.FunctionDef) and n.name == 'baton_copy')
        names = next(n.value for n in ast.walk(fn) if isinstance(n, ast.Assign)
                     and any(isinstance(t, ast.Name) and t.id == 'names' for t in n.targets))
        literal = {e.value for e in names.elts if isinstance(e, ast.Constant)}
        self.assertTrue({'ingrain', 'curse'} <= literal, literal)
        self.assertNotIn('nightmare', literal)

    def test_the_pp_charging_move_hooks_get_the_pressure_table(self):
        """Item 3: the selected move's line and the called child's line both pass table.pressure (Curse by current type)."""
        # Gen 3 batch W06 (M03.R3, locked_moves contract C2): runMove deducts no PP while getLockedMove() is set, so the
        # selected move's public line also says no PP under a lock: one named term inserted in the W13 line.
        self.assertIn('pp_use=~charge_locked & ~_w06_exempt & ~struggle[rows,side],original=not False,'
                      'pressure_table=table.pressure)', self.source)
        self.assertIn('caller_move=caller_move,\n                pressure_table=table.pressure)', self.source)
        fn = next(n for n in ast.walk(self.hooks) if isinstance(n, ast.FunctionDef) and n.name == 'move')
        self.assertIn('pressure_table', [a.arg for a in fn.args.kwonlyargs])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TableRowTests(unittest.TestCase):
    def test_rows(self):
        from gpu_engine import transition
        table = transition.tables_from_metadata(transition_metadata())
        # Wave-1 integration: not "last" (W15's random_power follows it, transition.py:97-98) but at its frozen position
        # directly after the unchanged pre-W13 table, with later waves appended in their declared order.
        self.assertEqual(appended_layout_problems(transition.MoveTable._fields, PRE_W13_MOVE_TABLE, W13_TABLE_FIELDS,
                                                  LATER_TABLE_FIELDS), [])
        self.assertEqual(transition.MoveTable._fields.index('residual_volatiles'), len(PRE_W13_MOVE_TABLE))
        self.assertIsNone(transition.MoveTable._field_defaults['residual_volatiles'])
        rv = table.residual_volatiles
        for name in ('ingrain', 'nightmare', 'curse', 'memento'):
            self.assertEqual(np.asarray(getattr(rv, name)).tolist(), [n == name for n in TRANSITION_MOVES], name)
        self.assertEqual(int(rv.ghost_type), GHOST)
        self.assertEqual(np.asarray(rv.memento_boosts)[MEMENTO].tolist(), list(SIMULATOR['memento']['boosts']))
        always = np.asarray(table.always_hit)
        for name in SIMULATOR:
            self.assertTrue(bool(always[TRANSITION_MOVES.index(name)]), name)
        protectable = np.asarray(table.effects.protectable)
        for name, want in SIMULATOR.items():
            self.assertEqual(bool(protectable[TRANSITION_MOVES.index(name)]), want['protect'], name)


class StepHarness:
    """step_with_chance on authored states (the W04 harness with this batch's table and the residual_ties stream)."""

    @classmethod
    def setUpClass(cls):
        import jax
        from gpu_engine import mechanics, transition
        from gpu_engine.state import BattleState, empty_state
        cls.t, cls.m, cls.State, cls.empty = transition, mechanics, BattleState, staticmethod(empty_state)
        cls.table = transition.tables_from_metadata(transition_metadata())
        cls.step = staticmethod(jax.jit(transition.step_with_chance))

    def build(self, lanes):
        import jax.numpy as j
        n = len(lanes)
        s = self.empty(n, seed=1313)
        s = s._replace(hp=j.full_like(s.hp, 320), max_hp=j.full_like(s.max_hp, 320),
            stats=j.full_like(s.stats, 200).at[..., 0].set(320).at[:, 0, :, 5].set(301),
            level=j.full_like(s.level, 100), types=s.types.at[..., 0].set(NORMAL), base_types=s.base_types.at[..., 0].set(NORMAL),
            ability=j.full_like(s.ability, THICKFAT), base_ability=j.full_like(s.base_ability, THICKFAT),
            species=j.broadcast_to(j.arange(1, 7, dtype=j.int32), (n, 2, 6)),
            moves=j.full_like(s.moves, SPLASH), pp=j.full_like(s.pp, 10), done=j.zeros(n, bool))
        arrays = {k: np.array(v) for k, v in s._asdict().items()}
        for lane, (move, edits) in enumerate(lanes):
            arrays['moves'][lane, 0, :, 0] = move
            for field, writes in edits.items():
                for index, value in writes:arrays[field][(lane,) + tuple(index)] = value
        arrays['base_types'] = arrays['types'].copy();arrays['base_ability'] = arrays['ability'].copy()
        return self.State(**{k: j.asarray(v, dtype=getattr(s, k).dtype) for k, v in arrays.items()})

    def chance(self, n, accuracy=0, crit=15, roll=15, ties=None):
        import jax.numpy as j
        d = np.zeros((n, 2, 12), np.int32);d[:, :, 1:3] = 99;d[:, :, 4] = crit;d[:, :, 5] = roll
        d[:, 0, 6] = accuracy
        e = np.zeros((n, 2, 4), np.int32);e[:, :, 0] = 15
        z = j.zeros((n, 2), j.int32)
        t = np.zeros((n, 8), np.int32) if ties is None else np.asarray(ties, np.int32).reshape(n, 8)
        return self.t.ChanceInputs(draws=j.asarray(d), phazing=z, secondary=j.full((n, 2), 99, j.int32), sleep_talk=z,
                                   entry_ties=z, initial_tie=j.zeros(n, j.int32), effect=j.asarray(e),
                                   shed_skin=z, random_power=z, residual_ties=j.asarray(t))

    def play(self, s, chance, table=None, actions=None):
        import jax.numpy as j
        n = s.hp.shape[0]
        acts = j.zeros((n, 2), j.int32) if actions is None else j.asarray(actions, j.int32)
        out = self.step(s, acts, self.table if table is None else table, chance)
        self.assertFalse(bool(np.asarray(out.invalid_actions).any()), np.asarray(out.invalid_actions))
        return out.state

    @staticmethod
    def at(s, name, side, mon=0):
        return np.asarray(getattr(s, name))[:, side, mon]


def has(volatile, bit):
    return ((np.asarray(volatile).astype(np.uint64) & bit) != 0).tolist()


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IngrainTests(StepHarness, unittest.TestCase):
    def test_use_duplicate_and_the_residual_heal(self):
        """0 Ingrain at 100 HP: ROOTED, +20 at this residual. 1 a second Ingrain (ROOTED preset): fails, the bit stays, the
        residual still heals (+20). 2 ROOTED at full HP: no heal (mutation negative "Ingrain healing at full HP").
        3 max HP 15, HP 10: max(1, 15 // 16) = 1. 4 HP 310: capped at 320. 5 control: no heal."""
        lanes = [(INGRAIN, HP(0, 100)), (INGRAIN, merge(HP(0, 100), bits(0, ROOTED))), (SPLASH, bits(0, ROOTED)),
                 (SPLASH, merge(HP(0, 10, 15), bits(0, ROOTED))), (SPLASH, merge(HP(0, 310), bits(0, ROOTED))),
                 (SPLASH, HP(0, 100))]
        s = self.play(self.build(lanes), self.chance(len(lanes)))
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [120, 120, 320, 11, 320, 100])
        self.assertEqual(has(self.at(s, 'volatile', 0), ROOTED), [True] * 5 + [False])
        self.assertEqual(np.asarray(s.pp)[:2, 0, 0, 0].tolist(), [9, 9])

    def test_rooted_blocks_switching_and_drag_and_does_not_ground(self):
        """state.legal_actions' ROOTED trap and phazing.py:59's drag gate are unchanged (data/moves.ts:9632-9639)."""
        lanes = [(SPLASH, merge(bits(0, ROOTED), FOE(WHIRLWIND))), (SPLASH, FOE(WHIRLWIND))]
        state = self.build(lanes)
        mask = np.asarray(self.t.action_mask(state, self.table))
        self.assertFalse(mask[0, 0, 4:].any());self.assertTrue(mask[1, 0, 4:].any())
        s = self.play(state, self.chance(2))
        self.assertEqual(np.asarray(s.active)[:, 0].tolist()[0], 0)    # rooted: not dragged
        self.assertNotEqual(np.asarray(s.active)[1, 0], 0)            # control: dragged out


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class NightmareTests(StepHarness, unittest.TestCase):
    def test_use_failures_and_the_residual(self):
        """Side 1 asleep (counter 5) unless stated. 0 Nightmare: NIGHTMARE, -80 at the residual. 1 awake: fails. 2 behind
        an 80-HP Substitute: fails. 3 already set: fails, one tick. 4 at 50 HP: the residual KOs it (capped at the HP) and
        the faint clears the bit. 5 max HP 3: max(1, 0) = 1."""
        lanes = [(NIGHTMARE_MOVE, ASLEEP(1)), (NIGHTMARE_MOVE, {}), (NIGHTMARE_MOVE, merge(ASLEEP(1), SUB(1, 80))),
                 (NIGHTMARE_MOVE, merge(ASLEEP(1), bits(1, NIGHTMARE))), (NIGHTMARE_MOVE, merge(ASLEEP(1), HP(1, 50))),
                 (NIGHTMARE_MOVE, merge(ASLEEP(1), HP(1, 3, 3)))]
        s = self.play(self.build(lanes), self.chance(len(lanes)))
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [240, 320, 320, 240, 0, 2])
        self.assertEqual(has(self.at(s, 'volatile', 1), NIGHTMARE), [True, False, False, True, False, True])
        self.assertEqual(self.at(s, 'substitute_hp', 1).tolist()[2], 80)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class NightmareClearTests(StepHarness, unittest.TestCase):
    def test_every_sleep_end_and_new_sleep_clears_it(self):
        """Side 1 holds NIGHTMARE in every lane. 0 natural wake (counter 1): cleared, no damage. 1 control, still asleep:
        kept, -80. 2 Rest from 100 HP (status none, the bit authored): a new sleep, cleared, 320 (mutation negative
        "omitting the clear at Rest"). 3 Lum Berry while asleep: cured at the turn-start Update, cleared, no damage
        (mutation negative "omitting the clear at Lum"). 4 Spore into a non-sleeping holder: a new sleep, cleared. 5 Shed
        Skin (draw 0 < 33) cures at subOrder 3, before Nightmare's 7: cleared, no damage."""
        nm = bits(1, NIGHTMARE)
        lanes = [(SPLASH, merge(nm, ASLEEP(1, 1))), (SPLASH, merge(nm, ASLEEP(1))),
                 (SPLASH, merge(nm, FOE(REST), HP(1, 100))), (SPLASH, merge(nm, ASLEEP(1), {'item': [((1, 0), LUM)]})),
                 (SPORE, nm), (SPLASH, merge(nm, ASLEEP(1), ABILITY(1, SHEDSKIN)))]
        s = self.play(self.build(lanes), self.chance(len(lanes)))
        self.assertEqual(has(self.at(s, 'volatile', 1), NIGHTMARE), [False, True, False, False, False, False])
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320, 240, 320, 320, 320, 320])
        self.assertEqual(self.at(s, 'status', 1).tolist(), [0, SLP, SLP, 0, SLP, 0])
        # Lane 3 executes the Lum path (W13 second amendment, item 5): nothing skips it but the class's JAX gate.
        # tables_from_metadata always builds table.items (transition.py, held.from_metadata), whose lum row is True for
        # 'lumberry' (items.py:82); _lum_update then runs held.consume_lum for each active at the turn start
        # (transition.py:204-223, called at :810-812), and its _nightmare_sync clears the bit. The berry is eaten:
        self.assertEqual(int(np.asarray(self.build(lanes).item)[3, 1, 0]), LUM)
        self.assertEqual(self.at(s, 'item', 1).tolist()[3], 0)
        self.assertTrue(bool(np.asarray(self.table.items.lum)[LUM]))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class GhostCurseTests(StepHarness, unittest.TestCase):
    def test_placement_cost_failures_and_the_non_ghost_form(self):
        """Side 0 Ghost unless stated. 0 Curse: CURSED, the user pays 160, the foe -80 at the residual. 1 already cursed:
        fails, no cost. 2 Substitute: nothing, no cost (mutation negative "Ghost Curse paying HP vs Substitute"). 3 the foe's
        Protect: bypassed. 4 user at 100 HP: pays 100 and faints after the placement (the turn pauses; no residual). 5 max
        HP 15: pays 7. 6 a Normal user: +1 Atk, +1 Def, -1 Spe, no volatile, no cost."""
        lanes = [(CURSE, GHOST_USER), (CURSE, merge(GHOST_USER, bits(1, CURSED))), (CURSE, merge(GHOST_USER, SUB(1, 80))),
                 (CURSE, merge(GHOST_USER, FOE(PROTECT))), (CURSE, merge(GHOST_USER, HP(0, 100))),
                 (CURSE, merge(GHOST_USER, HP(0, 15, 15))), (CURSE, {})]
        s = self.play(self.build(lanes), self.chance(len(lanes)))
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [160, 320, 320, 160, 0, 8, 320])
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [240, 240, 320, 240, 320, 240, 320])
        self.assertEqual(has(self.at(s, 'volatile', 1), CURSED), [True, True, False, True, True, True, False])
        self.assertEqual(np.asarray(s.pending_residual).tolist(), [False] * 4 + [True, False, False])
        self.assertEqual(np.asarray(s.boosts)[:, 0, 0, :5].tolist()[6], [1, 1, 0, 0, -1])
        self.assertEqual(np.asarray(s.boosts)[:6, 0, 0].tolist(), [[0] * 7] * 6)
        self.assertEqual(self.at(s, 'substitute_hp', 1).tolist()[2], 80)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MementoTests(StepHarness, unittest.TestCase):
    def test_drop_ability_mist_and_the_faint(self):
        """0 plain: -2 / -2, the user faints. 1 the foe at -6 / -6: capped, the user still faints (mutation negative
        "Memento not fainting the user at -6"). 2 Clear Body, 3 White Smoke: no drop, the user faints. 4 Hyper Cutter: Atk
        kept, SpA -2. 5 Hyper Cutter beside Mist: the ability takes Atk, Mist SpA. 6 Mist: none. 7 Protect, 8 Substitute:
        the move fails, no drop and no faint."""
        mist = {'mist_counter': [((1,), 3)]}
        at6 = {'boosts': [((1, 0, 0), -6), ((1, 0, 2), -6)]}
        lanes = [(MEMENTO, {}), (MEMENTO, at6), (MEMENTO, ABILITY(1, CLEARBODY)), (MEMENTO, ABILITY(1, WHITESMOKE)),
                 (MEMENTO, ABILITY(1, HYPERCUTTER)), (MEMENTO, merge(ABILITY(1, HYPERCUTTER), mist)), (MEMENTO, mist),
                 (MEMENTO, FOE(PROTECT)), (MEMENTO, SUB(1, 80))]
        s = self.play(self.build(lanes), self.chance(len(lanes)))
        b = np.asarray(s.boosts)[:, 1, 0]
        self.assertEqual(b[:, [0, 2]].tolist(), [[-2, -2], [-6, -6], [0, 0], [0, 0], [0, -2], [0, 0], [0, 0], [0, 0], [0, 0]])
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [0] * 7 + [320, 320])
        self.assertEqual(np.asarray(s.pending_residual).tolist(), [True] * 7 + [False, False])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BatonAndFaintTests(StepHarness, unittest.TestCase):
    def test_copy_to_recipient_masks(self):
        """baton.copy_to_recipient directly: LEECH_SEED, TRUANT, ROOTED and CURSED pass; NIGHTMARE does not."""
        import jax.numpy as j
        from gpu_engine import baton
        from gpu_engine.state import LEECH_SEED, TRUANT
        source = LEECH_SEED | TRUANT | ROOTED | CURSED | NIGHTMARE
        s = self.build([(SPLASH, bits(0, source))])
        out = baton.copy_to_recipient(s, 0, j.asarray([1]), eligible=j.asarray([True]))
        self.assertEqual(int(np.asarray(out.volatile)[0, 0, 1]), LEECH_SEED | TRUANT | ROOTED | CURSED)

    def test_a_real_pass_carries_ingrain_and_curse_not_nightmare(self):
        from gpu_engine.state import LEECH_SEED
        lanes = [(BATONPASS, bits(0, ROOTED | CURSED | NIGHTMARE | LEECH_SEED))]
        chance = self.chance(1)
        paused = self.play(self.build(lanes), chance)
        self.assertTrue(bool(np.asarray(paused.pending_residual)[0]))
        resumed = self.play(paused, chance, actions=[[4, 0]])
        self.assertEqual(int(np.asarray(resumed.active)[0, 0]), 1)
        got = int(np.asarray(resumed.volatile)[0, 0, 1])
        self.assertTrue(got & ROOTED and got & CURSED and got & LEECH_SEED)
        self.assertFalse(got & NIGHTMARE)                                      # noCopy
        self.assertEqual(int(np.asarray(resumed.volatile)[0, 0, 0]), 0)        # departure zeroes the passer

    def test_the_faint_clears_all_three_bits(self):
        """A KO'd holder loses ROOTED, NIGHTMARE and CURSED (clearVolatile); a surviving control keeps them."""
        held = merge(bits(1, ROOTED | NIGHTMARE | CURSED), ASLEEP(1))
        lanes = [(TACKLE, merge(held, HP(1, 1))), (SPLASH, held)]
        s = self.play(self.build(lanes), self.chance(2))
        v = self.at(s, 'volatile', 1).astype(np.uint64)
        self.assertEqual(int(v[0]) & (ROOTED | NIGHTMARE | CURSED), 0)
        self.assertEqual(int(v[1]) & (ROOTED | NIGHTMARE | CURSED), ROOTED | NIGHTMARE | CURSED)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ResidualTieTests(StepHarness, unittest.TestCase):
    """Equal Speed (200 / 200), each side's active its last living member at 50 HP. The pair's tie bit v (its own
    residual_ties column) decides who takes the lethal residual first: v = 0 puts side 0's event first (key tie 0 < 1),
    side 0 faints, the battle ends and side 1's handler never runs (winner 1); v = 1 the reverse (winner 0)."""

    def lanes(self, held, equal=True):
        base = merge(LAST_MON(0), LAST_MON(1), HP(0, 50), HP(1, 50), held(0), held(1), EQUAL_SPEED if equal else {})
        return [(SPLASH, base), (SPLASH, base)]

    def winner(self, held, column, equal=True, other=None):
        ties = np.zeros((2, 8), np.int32);ties[1, column] = 1
        if other is not None:ties[:, other] = 1
        s = self.play(self.build(self.lanes(held, equal)), self.chance(2, ties=ties))
        self.assertEqual(np.asarray(s.done).tolist(), [True, True])
        return np.asarray(s.winner).tolist()

    def test_curse_reads_column_2_both_values(self):
        cursed = lambda side: bits(side, CURSED)
        self.assertEqual(self.winner(cursed, 2), [1, 0])
        # Mutation negative "Nightmare/Curse sharing a tie column": flipping column 1 leaves Curse's order alone.
        self.assertEqual(self.winner(cursed, 2, other=1), [1, 0])

    def test_nightmare_reads_column_1_both_values(self):
        held = lambda side: merge(bits(side, NIGHTMARE), ASLEEP(side))
        self.assertEqual(self.winner(held, 1), [1, 0])
        self.assertEqual(self.winner(held, 1, other=2), [1, 0])

    def test_unequal_speed_ignores_the_tie(self):
        cursed = lambda side: bits(side, CURSED)
        self.assertEqual(self.winner(cursed, 2, equal=False), [1, 1])   # side 0 (Speed 301) always first

    def test_ingrain_column_0_orders_only_its_pair(self):
        """Each Ingrain heal touches only its holder and no earlier order-10 handler can end the battle, so column 0 is
        inert in the state (the order is visible only in the public line order): both values give the same successor.
        The event order itself flips with column 0 (the step's key function on the step's tie expression)."""
        from gpu_engine import residual_order as ro
        rooted = lambda side: merge(bits(side, ROOTED), HP(side, 100))
        a = self.play(self.build(self.lanes(rooted)), self.chance(2, ties=np.zeros((2, 8))))
        b = self.play(self.build(self.lanes(rooted)), self.chance(2, ties=np.eye(1, 8, 0).repeat(2, 0)))
        self.assertEqual(np.asarray(a.hp)[:, :, 0].tolist(), [[120, 120], [120, 120]])   # 100 + 320 // 16
        self.assertEqual(np.asarray(b.hp)[:, :, 0].tolist(), [[120, 120], [120, 120]])
        first, _ = ro.kind_events('ingrain')
        for v in (0, 1):
            keys = [ro.event_key(200, ro.EVENT_SUBORDER[first + s], v ^ s) for s in (0, 1)]
            self.assertEqual(keys[0] < keys[1], v == 0)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SuspendedReplayTests(StepHarness, unittest.TestCase):
    """Lanes 0-1: side 0 (Speed 301) Baton Passes a CURSED passer; side 1 (its last living member, CURSED, 50 HP, Speed
    200) stays queued; the turn pauses. Resuming, side 0 passes to bench slot 1 (Speed 200, 300 HP; it inherits CURSED).
    At the resumed residual the Curse pair ties at Speed 200 and reads the SAVED column 2: v = 0 hits the recipient first
    (300 -> 220, then side 1 faints), v = 1 KOs side 1 first and the battle ends (the recipient keeps 300). Lane 2
    (control): Splash, no pause; side 1 at 300 HP so the battle survives both steps."""
    BASE = merge(bits(0, CURSED), {'stats': [((0, 1, 5), 200)], 'hp': [((0, 1), 300)]}, LAST_MON(1), HP(1, 50),
                 bits(1, CURSED))
    LANES = [(BATONPASS, BASE), (BATONPASS, BASE), (SPLASH, merge(BASE, HP(1, 300)))]
    A = np.asarray([[0, 0, 0, 1, 0, 1, 1, 0], [0, 0, 1, 0, 1, 0, 0, 1], [1, 1, 1, 1, 1, 1, 1, 1]], np.int32)

    def pause(self):
        return self.play(self.build(self.LANES), self.chance(3, ties=self.A))

    def test_the_saved_copy_is_the_whole_input_on_paused_lanes_only(self):
        paused = self.pause()
        self.assertEqual(np.asarray(paused.pending_residual).tolist(), [True, True, False])
        self.assertEqual(np.asarray(paused.residual_tie_draws).dtype, np.int32)
        np.testing.assert_array_equal(np.asarray(paused.residual_tie_draws), np.where([[True], [True], [False]], self.A, 0))

    def test_the_resumed_residual_reads_the_saved_copy_not_the_fresh_one(self):
        """Mutation negative "residual_tie_draws not restored on resume": the fresh input is the complement."""
        import jax.numpy as j
        paused = self.pause()
        actions = [[4, 0], [4, 0], [0, 0]]
        resumed = self.play(paused, self.chance(3, ties=1 - self.A), actions=actions)
        self.assertEqual(np.asarray(resumed.hp)[:2, 0, 1].tolist(), [220, 300])
        self.assertEqual(np.asarray(resumed.winner)[:2].tolist(), [0, 0])
        self.assertTrue(has(np.asarray(resumed.volatile)[:2, 0, 1], CURSED)[0])
        # Negative control: replacing the saved copy with the complement flips both lanes.
        swapped = self.play(paused._replace(residual_tie_draws=j.asarray(np.where([[True], [True], [False]], 1 - self.A, 0))),
                            self.chance(3, ties=self.A), actions=actions)
        self.assertEqual(np.asarray(swapped.hp)[:2, 0, 1].tolist(), [300, 220])
        self.assertEqual(np.asarray(resumed.residual_tie_draws).tolist(), [[0] * 8] * 3)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RepeatedPauseTests(StepHarness, unittest.TestCase):
    """W13 second amendment, item 3: a REPEATED pause of one turn keeps the ORIGINAL saved residual_ties block.

    Lanes 0-1: side 0 (Speed 301, CURSED) Baton Passes; side 1's Tackle stays queued; pause 1 saves the step's input A.
    Resume 1 (fresh input 1 - A): side 0 passes to bench slot 1 (action 4, 1 HP; it takes CURSED), the queued Tackle KOs
    it: an actual faint replacement request inside the same suspended turn, pause 2 (replacement_count 1). The saved
    block must still be A, not resume 1's fresh 1 - A (transition.py: `residual_tie_draws=jnp.where(resuming[:,None],
    state.residual_tie_draws,residual_tie_draws)`, then saved where defer_residual). Resume 2 (fresh 1 - A again): the
    replacement (bench slot 2: action 5, bench_indices of active 1 being 0, 2, 3, 4, 5) completes the turn and the copy
    is zeroed. Lane 2 (control): Splash against the Tackle, no pause on any step."""

    BASE = merge(bits(0, CURSED), FOE(TACKLE), {'hp': [((0, 1), 1)]})
    LANES = [(BATONPASS, BASE), (BATONPASS, BASE), (SPLASH, FOE(TACKLE))]
    A = SuspendedReplayTests.A
    PAUSED = np.asarray([[True], [True], [False]])

    def test_the_second_pause_keeps_the_original_block(self):
        import jax.numpy as j
        first = self.play(self.build(self.LANES), self.chance(3, ties=self.A))
        self.assertEqual(np.asarray(first.pending_residual).tolist(), [True, True, False])
        np.testing.assert_array_equal(np.asarray(first.residual_tie_draws), np.where(self.PAUSED, self.A, 0))
        resume = [[4, 0], [4, 0], [0, 0]]
        second = self.play(first, self.chance(3, ties=1 - self.A), actions=resume)
        self.assertEqual(np.asarray(second.active)[:, 0].tolist(), [1, 1, 0])
        self.assertEqual(np.asarray(second.hp)[:2, 0, 1].tolist(), [0, 0])            # the recipient fainted
        self.assertEqual(np.asarray(second.pending_residual).tolist(), [True, True, False])
        self.assertEqual(np.asarray(second.replacement_count).tolist(), [1, 1, 0])
        np.testing.assert_array_equal(np.asarray(second.residual_tie_draws), np.where(self.PAUSED, self.A, 0))
        # Negative control: the block is carried from the STATE. A complement saved at pause 1 survives pause 2 against
        # a fresh A.
        swapped = self.play(first._replace(residual_tie_draws=j.asarray(np.where(self.PAUSED, 1 - self.A, 0), j.int32)),
                            self.chance(3, ties=self.A), actions=resume)
        np.testing.assert_array_equal(np.asarray(swapped.residual_tie_draws), np.where(self.PAUSED, 1 - self.A, 0))
        third = self.play(second, self.chance(3, ties=1 - self.A), actions=[[5, 0], [5, 0], [0, 0]])
        self.assertEqual(np.asarray(third.active)[:, 0].tolist(), [2, 2, 0])
        self.assertEqual(np.asarray(third.pending_residual).tolist(), [False] * 3)
        self.assertEqual(np.asarray(third.residual_tie_draws).tolist(), [[0] * 8] * 3)
        # The fainted recipient kept no residual volatile (FAINT_CLEAR); the replacement received none (not a pass).
        v = np.asarray(third.volatile)[:2, 0].astype(np.uint64)
        self.assertEqual((v[:, 1:3] & np.uint64(ROOTED | NIGHTMARE | CURSED)).tolist(), [[0, 0], [0, 0]])


# W13 second amendment, item 5: predecessor-stream invariance against INDEPENDENT reference values.
#
# The values were NOT produced by this branch's code (that would compare the code with itself). They come from the
# PREDECESSOR revision, the commit this wave branched from (the parent of the W13 wire commit e8aacd551: 34576d9e8c, the
# W03b amendment), produced there on a cluster CPU job by:
#     from gpu_engine import transition; from gpu_engine.state import empty_state; import jax.numpy as j
#     state = empty_state(4, seed=1313)
#     state = state._replace(replacement_count=j.arange(4, dtype=state.replacement_count.dtype))
#     sampled = transition.sample_chance_inputs(state)
# recording `keys` (state.keys) and each field of PREDECESSOR_STREAM_FIELDS as literal nested int lists, plus the
# producing revision's full hash under 'revision'. Pasted verbatim at the wave-1 integration from
# PREDECESSOR-STREAM-REFERENCE-34576d9e8c.json (its 'shapes' entry, a summary of the lists' own shapes, is not pasted:
# the test compares each array's shape directly). Do not regenerate it on this branch.
PREDECESSOR_STREAM_REFERENCE = {
    'revision': '34576d9e8c9ae1162b8ed4db3ff271493a3f9f70',
    'keys': [[4020834822, 2794336708], [1948680615, 3993634593], [1028563464, 2479861263], [2087090093, 3795324407]],
    'draws': [
        [[0, 78, 10, 48, 11, 4, 5, 2, 0, 0, 1, 0], [1, 18, 61, 34, 15, 7, 52, 0, 5, 0, 0, 0]],
        [[1, 86, 65, 87, 8, 15, 13, 3, 1, 1, 1, 0], [1, 11, 68, 12, 2, 1, 11, 1, 6, 1, 1, 1]],
        [[0, 87, 13, 94, 15, 6, 82, 2, 5, 0, 1, 0], [0, 31, 0, 27, 14, 0, 57, 3, 5, 0, 0, 0]],
        [[0, 88, 57, 88, 13, 4, 48, 1, 0, 1, 1, 1], [0, 58, 87, 87, 11, 0, 74, 0, 5, 1, 1, 0]]],
    'phazing': [[13, 29], [23, 20], [11, 38], [27, 21]],
    'secondary': [[40, 18], [79, 98], [58, 60], [40, 30]],
    'sleep_talk': [[53, 28], [41, 7], [32, 31], [9, 32]],
    'entry_ties': [[1, 1], [1, 0], [1, 0], [1, 0]],
    'initial_tie': [0, 1, 1, 1],
    'effect': [
        [[7, 13, 2, 0, 1], [5, 3, 3, 0, 0]],
        [[13, 10, 2, 0, 1], [12, 10, 0, 1, 0]],
        [[11, 12, 2, 0, 1], [11, 13, 2, 1, 0]],
        [[3, 12, 3, 0, 0], [5, 1, 2, 1, 0]]],
    'shed_skin': [[41, 96], [23, 74], [87, 56], [79, 47]],
    'random_power': [[27623, 29470], [18518, 3819], [12878, 21835], [27094, 9232]],
}
PREDECESSOR_COMMIT = '34576d9e8c'
PREDECESSOR_REFERENCE_FILE = 'PREDECESSOR-STREAM-REFERENCE-34576d9e8c.json'
PREDECESSOR_STREAM_FIELDS = ('draws', 'phazing', 'secondary', 'sleep_talk', 'entry_ties', 'initial_tie', 'effect',
                             'shed_skin', 'random_power')


class PredecessorStreamInvarianceTests(unittest.TestCase):
    """Every pre-W13 ChanceInputs stream is bit-identical to the predecessor's for fixed keys: appending residual_ties
    (its own fold_in, RESIDUAL_TIES_SALT) must not move any earlier stream or the key split."""

    def test_old_streams_bit_identical_to_the_predecessor(self):
        self.assertEqual(set(PREDECESSOR_STREAM_REFERENCE) - {'revision'}, {'keys', *PREDECESSOR_STREAM_FIELDS})
        self.assertTrue(str(PREDECESSOR_STREAM_REFERENCE.get('revision', '')).startswith(PREDECESSOR_COMMIT),
                        f"the reference must be produced at {PREDECESSOR_COMMIT} ({PREDECESSOR_REFERENCE_FILE}), "
                        f"not at {PREDECESSOR_STREAM_REFERENCE.get('revision')!r}")
        if not HAS_JAX:
            self.skipTest('requires JAX (the reference itself is present)')
        import jax.numpy as j
        from gpu_engine import transition
        from gpu_engine.state import empty_state
        state = empty_state(4, seed=1313)
        state = state._replace(replacement_count=j.arange(4, dtype=state.replacement_count.dtype))
        np.testing.assert_array_equal(np.asarray(state.keys), np.asarray(PREDECESSOR_STREAM_REFERENCE['keys'],
                                                                         dtype=np.asarray(state.keys).dtype))
        sampled = transition.sample_chance_inputs(state)
        for field in PREDECESSOR_STREAM_FIELDS:
            with self.subTest(field=field):
                got = np.asarray(getattr(sampled, field))
                want = np.asarray(PREDECESSOR_STREAM_REFERENCE[field])
                self.assertEqual(got.shape, want.shape)
                np.testing.assert_array_equal(got, want.astype(got.dtype))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ChanceStreamTests(StepHarness, unittest.TestCase):
    def test_sampled_stream_and_none_equivalence(self):
        import jax
        state = self.build([(SPLASH, merge(LAST_MON(0), LAST_MON(1), HP(0, 50), HP(1, 50), bits(0, CURSED),
                                           bits(1, CURSED), EQUAL_SPEED))] * 4)
        keys = jax.vmap(lambda key:jax.random.split(key, 2))(state.keys)[:, 1]
        sampled = np.asarray(self.t.residual_ties_chance(keys))
        self.assertEqual(sampled.shape, (4, 8));self.assertTrue(((sampled == 0) | (sampled == 1)).all())
        np.testing.assert_array_equal(np.asarray(self.t.sample_chance_inputs(state).residual_ties), sampled)
        a = self.play(state, self.chance(4, ties=sampled))
        b = self.play(state, self.chance(4)._replace(residual_ties=None))
        np.testing.assert_array_equal(np.asarray(a.winner), np.asarray(b.winner))
        np.testing.assert_array_equal(np.asarray(a.hp), np.asarray(b.hp))

    def test_members_read_no_ordinary_draw(self):
        """The four members are accuracy true and roll nothing: other accuracy / crit / damage-roll columns give the same
        state (residual_draws aside: a paused lane saves its own input draws)."""
        lanes = [(INGRAIN, HP(0, 100)), (NIGHTMARE_MOVE, ASLEEP(1)), (CURSE, GHOST_USER), (MEMENTO, {})]
        state = self.build(lanes)
        base = self.play(state, self.chance(4))
        for accuracy, crit, roll in ((99, 0, 0), (50, 15, 0)):
            other = self.play(state, self.chance(4, accuracy=accuracy, crit=crit, roll=roll))
            for field in base._fields:
                if field == 'residual_draws':
                    continue
                with self.subTest(field=field, accuracy=accuracy):
                    np.testing.assert_array_equal(np.asarray(getattr(base, field)), np.asarray(getattr(other, field)))

    def test_lanes_without_members_are_unchanged_by_the_table(self):
        lanes = [(TACKLE, {}), (SPLASH, {}), (SPORE, {}), (REST, HP(0, 100)), (CURSE, {})]
        state, chance = self.build(lanes), self.chance(5)
        a, b = self.play(state, chance), self.play(state, chance, self.table._replace(residual_volatiles=None))
        for field in a._fields:
            with self.subTest(field=field):
                np.testing.assert_array_equal(np.asarray(getattr(a, field)), np.asarray(getattr(b, field)))


class PlannerPredicateTests(unittest.TestCase):
    """The planners' and conditional_law's residual_ties predicates on host records (no pins, no JAX)."""
    META = transition_metadata()

    def record(self, moves=None, volatile=0, types=None, ability=0):
        party = [[SPLASH, 0, 0, 0] for _ in range(6)]
        data = {'moves': [[list(m) for m in party], [list(m) for m in party]],
                'volatile': [[0] * 6, [0] * 6], 'types': [[[NORMAL, 0]] * 6, [[NORMAL, 0]] * 6],
                'ability': [[THICKFAT] * 6, [THICKFAT] * 6]}
        if moves is not None:data['moves'][1][3][2] = moves          # a bench member of side 1 knows it
        data['volatile'][0][0] = volatile
        if types is not None:data['types'][0][4] = [types, 0]
        if ability:data['ability'][1][5] = ability
        return data

    META_X = dict(META, vocabulary=dict(META['vocabulary'], abilities=T_ABILITIES + ['colorchange', 'trace'],
                                        moves=TRANSITION_MOVES + ['transform']))
    TRANSFORM = len(TRANSITION_MOVES)
    COLORCHANGE, TRACE = len(T_ABILITIES), len(T_ABILITIES) + 1

    def test_planner_holders(self):
        """Wave-1 integration: chance_consumers / phase_d_chance._residual_tie_holders, {kind: (seat 0, seat 1)}. Ingrain
        is held by its own user, Nightmare by the user's FOE, Curse by the foe of a possibly-Ghost user; an existing bit
        on any party member counts for its seat."""
        from gpu_engine import chance_consumers, phase_d_chance
        none = (False, False)

        def holders(planner, selected, volatile=None, ghost_seat=None, ability=None):
            data = self.record()
            for s, p, value in volatile or ():
                data['volatile'][s][p] = value
            if ghost_seat is not None:
                data['types'][ghost_seat] = [[GHOST, 0]] + [[NORMAL, 0]] * 5
            abilities = [{THICKFAT}, {THICKFAT}]
            if ability is not None:
                abilities[ability[0]] = {ability[1]}
            return planner._residual_tie_holders(self.META_X, data, [set(selected[0]), set(selected[1])],
                                                 [{0}, {0}], abilities)
        cases = [
            (dict(selected=([SPLASH], [SPLASH])), dict(ingrain=none, nightmare=none, curse=none)),
            (dict(selected=([INGRAIN], [INGRAIN])), dict(ingrain=(True, True), nightmare=none, curse=none)),
            (dict(selected=([INGRAIN], [SPLASH])), dict(ingrain=(True, False), nightmare=none, curse=none)),
            (dict(selected=([NIGHTMARE_MOVE], [SPLASH])), dict(ingrain=none, nightmare=(False, True), curse=none)),
            (dict(selected=([NIGHTMARE_MOVE], [NIGHTMARE_MOVE])), dict(ingrain=none, nightmare=(True, True), curse=none)),
            (dict(selected=([CURSE], [CURSE])), dict(ingrain=none, nightmare=none, curse=none)),   # non-Ghost Curse
            (dict(selected=([CURSE], [CURSE]), ghost_seat=0), dict(ingrain=none, nightmare=none, curse=(False, True))),
            (dict(selected=([CURSE], [SPLASH]), ability=(0, self.COLORCHANGE)),
             dict(ingrain=none, nightmare=none, curse=(False, True))),
            (dict(selected=([CURSE], [SPLASH]), ability=(0, self.TRACE)),
             dict(ingrain=none, nightmare=none, curse=(False, True))),
            (dict(selected=([CURSE, self.TRANSFORM], [SPLASH])), dict(ingrain=none, nightmare=none, curse=(False, True))),
            (dict(selected=([MEMENTO], [MEMENTO])), dict(ingrain=none, nightmare=none, curse=none)),
            (dict(selected=([SPLASH], [SPLASH]), volatile=[(0, 3, CURSED)]),       # a benched (Baton-reachable) bit
             dict(ingrain=none, nightmare=none, curse=(True, False))),
            (dict(selected=([SPLASH], [SPLASH]), volatile=[(0, 0, ROOTED | NIGHTMARE), (1, 0, ROOTED | NIGHTMARE)]),
             dict(ingrain=(True, True), nightmare=(True, True), curse=none)),
            (dict(selected=([SPLASH], [SPLASH]), volatile=[(0, 0, 1 << 4), (1, 0, 1 << 4)]),
             dict(ingrain=none, nightmare=none, curse=none)),
        ]
        for planner in (chance_consumers, phase_d_chance):
            for k, (kwargs, want) in enumerate(cases):
                with self.subTest(planner=planner.__name__, case=k):
                    self.assertEqual(holders(planner, **kwargs), want)

    def test_saved_native_order_kinds(self):
        """conditional_law._saved_residual_ties_native_order: the order-deciding kinds both resumed actives may hold. In
        a resumed turn only the queued actor uses a move. Ingrain never refuses (column 0 is state-inert)."""
        from gpu_engine import conditional_law

        def kinds(actor=-1, known=(), volatile=(), ghost=False, ability=THICKFAT):
            data = self.record()
            data.update(queued_actor=actor, active=[0, 0])
            for s, p, value in volatile:
                data['volatile'][s][p] = value
            if actor in (0, 1):
                data['moves'][actor][0] = list(known) + [SPLASH] * (4 - len(known))
                if ghost:
                    data['types'][actor][0] = [GHOST, 0]
                data['ability'][actor][0] = ability
            return conditional_law._saved_residual_ties_native_order(self.META_X, data)
        self.assertEqual(kinds(), ())
        self.assertEqual(kinds(volatile=[(0, 0, NIGHTMARE), (1, 2, NIGHTMARE)]), ('nightmare',))
        self.assertEqual(kinds(volatile=[(0, 0, CURSED), (1, 0, CURSED)]), ('curse',))
        self.assertEqual(kinds(volatile=[(0, 0, NIGHTMARE | CURSED), (1, 0, NIGHTMARE | CURSED)]), ('nightmare', 'curse'))
        self.assertEqual(kinds(volatile=[(0, 0, ROOTED), (1, 0, ROOTED)]), ())
        self.assertEqual(kinds(volatile=[(0, 0, NIGHTMARE)]), ())
        self.assertEqual(kinds(actor=0, known=[NIGHTMARE_MOVE], volatile=[(0, 0, NIGHTMARE)]), ('nightmare',))
        self.assertEqual(kinds(actor=0, known=[NIGHTMARE_MOVE]), ())
        self.assertEqual(kinds(actor=1, known=[NIGHTMARE_MOVE], volatile=[(0, 0, NIGHTMARE)]), ())   # wrong placement side
        self.assertEqual(kinds(actor=0, known=[CURSE], volatile=[(0, 0, CURSED)]), ())               # non-Ghost Curse
        self.assertEqual(kinds(actor=0, known=[CURSE], volatile=[(0, 0, CURSED)], ghost=True), ('curse',))
        self.assertEqual(kinds(actor=0, known=[CURSE], volatile=[(0, 0, CURSED)], ability=self.COLORCHANGE), ('curse',))
        self.assertEqual(kinds(actor=0, known=[CURSE, self.TRANSFORM], volatile=[(0, 0, CURSED)]), ('curse',))

    def test_refusals_are_named_and_the_retired_codes_are_gone(self):
        """Mutation negative "planners not refusing reachable Nightmare / Curse": both planners refuse by the named code
        inside the residual_ties block; neither still raises the retired RESIDUAL_TIES_COORDINATE_UNREGISTERED, and
        conditional_law no longer raises SAVED_RESIDUAL_TIES_UNBOUND but refuses an order-deciding resumed pair before
        legality."""
        from gpu_engine import chance_consumers, conditional_law, phase_d_chance
        for planner in (chance_consumers, phase_d_chance):
            self.assertEqual(planner.RESIDUAL_TIES_REFUSAL, 'RESIDUAL_TIES_NATIVE_ORDER_UNSUPPORTED')
            self.assertEqual(planner.RESIDUAL_TIES_NATIVE_ORDER_COLUMNS, frozenset((1, 2)))
            self.assertEqual(planner.RESIDUAL_TIES_KINDS, (('ingrain', 0), ('nightmare', 1), ('curse', 2)))
            source = Path(planner.__file__).read_text(encoding='utf-8')
            self.assertNotIn('refuse("RESIDUAL_TIES_COORDINATE_UNREGISTERED"', source)
            self.assertNotIn('_residual_ties_reachable', source)
            table = source.index('t = _host(table._asdict() if hasattr(table, "_asdict") else table)')
            holders = source.index('holders = _residual_tie_holders(metadata, data, selected, participants, abilities)')
            refusal = source.index('return refuse(RESIDUAL_TIES_REFUSAL,')
            self.assertLess(table, holders);self.assertLess(holders, refusal)
        self.assertEqual(conditional_law.SAVED_RESIDUAL_TIES_NATIVE_ORDER, 'SAVED_RESIDUAL_TIES_NATIVE_ORDER_UNSUPPORTED')
        law = Path(conditional_law.__file__).read_text(encoding='utf-8')
        self.assertNotIn('refuse("SAVED_RESIDUAL_TIES_UNBOUND"', law)
        self.assertLess(law.index('order_kinds = _saved_residual_ties_native_order(metadata, data)'),
                        law.index('from .transition import action_mask'))

    def test_the_coordinate_is_registered(self):
        """Gen 3 batch W05 (wave-2 refit, design ruling Q2): residual_ties.* is no longer the coordinate tail. The eight
        residual_ties coordinates stay anchored directly after random_power.1, and are followed by exactly the forty W05
        coordinates multihit.{seat}.{column} (seat-major, column-minor) with the reviewed column bounds 8 | 16 x8 | 100 x3
        | 60 x4 | 4 x4 (literal here, not read from the implementation). Before W05 this test read names[-8:] == tail and
        names[-9] == 'random_power.1'."""
        from gpu_engine import finite_law
        names = [name for name, _ in finite_law.COORDINATES]
        tail = [f'residual_ties.{c}' for c in range(8)]
        self.assertEqual(names.count('residual_ties.0'), 1)
        at = names.index('residual_ties.0')
        self.assertEqual(names[at - 1], 'random_power.1')
        self.assertEqual(names[at:at + 8], tail)
        self.assertEqual(finite_law.RESIDUAL_TIES_COORDINATES, tuple(tail))
        self.assertEqual({bound for name, bound in finite_law.COORDINATES if name in tail}, {2})
        bounds = (8,) + (16,) * 8 + (100,) * 3 + (60,) * 4 + (4,) * 4
        w05 = [(f'multihit.{s}.{c}', bound) for s in range(2) for c, bound in enumerate(bounds)]
        self.assertEqual(list(finite_law.COORDINATES[at + 8:at + 48]), w05)
        # Gen 3 waves 3..12 declared suffix after W05's multihit block.
        self.assertEqual(list(finite_law.COORDINATES[at + 48:at + 54]),
                         [('delayed_accuracy.0', 100), ('delayed_accuracy.1', 100),
                          ('lock_fatigue.0', 4), ('lock_fatigue.1', 4),
                          ('item_pick.0', 60), ('item_pick.1', 60)])
        self.assertEqual(list(finite_law.COORDINATES[at + 54:at + 85]),
                         [('quick_claw', 5)] + [(f'held_extra.{s}.{c}', 100 if c < 6 else 10) for s in range(2) for c in range(15)])
        self.assertEqual(list(finite_law.COORDINATES[at + 85:at + 97]),
                         [(f'crit_third.{s}.{h}', 3) for s in range(2) for h in range(1, 7)])
        self.assertEqual(list(finite_law.COORDINATES[at + 97:at + 99]),
                         [('conversion_type.0', 12252240), ('conversion_type.1', 12252240)])
        self.assertEqual(list(finite_law.COORDINATES[at + 99:]),
                         [('bounce_accuracy.0', 100), ('bounce_accuracy.1', 100)])

    def test_future_state_policy(self):
        source = (ROOT / 'gpu_engine' / 'future_state.py').read_text(encoding='utf-8')
        self.assertIn('RESIDUAL_TIES_FIELD = "residual_tie_draws"', source)
        self.assertIn('residual_tie_draws=(8,)', source)
        # NIGHTMARE / CURSED are not native volatiles: the existing UNMAPPED_VOLATILE_BITS gap refuses them.
        self.assertIn('VOLATILES = {1: "flinch", 2: "flashfire", 4: "leechseed", 8: "ingrain"', source)
        self.assertNotIn('262144', source);self.assertNotIn('524288', source)


PLANNER_ACTIONS = (0, 1)
PLANNER_CAP = 100_000_000


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PlannerTests(StepHarness, unittest.TestCase):
    """Both planners through plan_for_state on real states, both Speed orders. EXPECTED TO FAIL until the source / domain
    pins (chance_consumers_pins.py, phase_d_chance.SOURCE_PINS / DOMAIN_PINS) are advanced for this batch's and the wave-1
    integration's files: every plan then refuses first with CONSUMER_SOURCE_DRIFT / CONSUMER_DOMAIN_DRIFT (named in the
    failure message). Side 0 uses slot 0, side 1 slot 1 (PLANNER_ACTIONS)."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from gpu_engine import chance_consumers, future_state, phase_d_chance
        from test_gpu_engine_chance_consumers import table
        from test_gpu_engine_future_state import FAKE
        cls.planners = (chance_consumers, phase_d_chance)
        cls.mapping, cls.fake = future_state, FAKE
        cls.host_rows = staticmethod(table)
        cls.meta = transition_metadata()

    def root(self, lanes, foe_moves=None):
        """foe_moves[lane], if given, is side 1's slot-1 move (the one PLANNER_ACTIONS selects) on every member."""
        import jax.numpy as j
        s = self.build(lanes)
        moves = np.array(s.moves)
        moves[..., 1:] = (SPLASH, GROWL, PROTECT)
        moves[:, 1, :, 0] = TACKLE
        for lane, move in enumerate(foe_moves or ()):
            if move is not None:
                moves[lane, 1, :, 1] = move
        return s._replace(moves=j.asarray(moves, dtype=s.moves.dtype))

    def native(self, state, index):
        out = self.mapping.native_input_from_jax(state, index, self.meta, module=self.fake)
        self.assertIsInstance(out, self.mapping.NativeInput, getattr(out, 'gaps', out))
        return out

    def run_plan(self, planner, state, lane):
        return planner.plan_for_state(state, lane, PLANNER_ACTIONS, self.host_rows(self.meta), self.meta, cap=PLANNER_CAP,
                                      native_input=self.native(state, lane))

    def test_residual_ties_columns_both_seats_both_speed_orders(self):
        """Wave-1 integration (the retired RESIDUAL_TIES_COORDINATE_UNREGISTERED's real cases). Expectation per lane:
        'axis' = a ConsumerPlan whose residual_ties.0 axis is ACTIVE (both seats use Ingrain, or both actives ROOTED) and
        every other residual_ties column inactive; 'refuse' = Refused with exactly RESIDUAL_TIES_NATIVE_ORDER_UNSUPPORTED
        (both seats use Nightmare, or both are Ghost Curse users); 'inactive' = no residual_ties gap, and if it plans every
        residual_ties column is inactive (a lone holder: one-seat Ingrain, one-seat Nightmare, non-Ghost Curse, Memento,
        Tackle). NIGHTMARE / CURSED bits are not used here: future_state refuses them before planning (UNMAPPED_VOLATILE_BITS)."""
        ghost_both = merge(GHOST_USER, {'types': [((1, 0, 0), GHOST)]})
        members = [(INGRAIN, INGRAIN, {}, 'axis'), (TACKLE, None, merge(bits(0, ROOTED), bits(1, ROOTED)), 'axis'),
                   (NIGHTMARE_MOVE, NIGHTMARE_MOVE, {}, 'refuse'), (CURSE, CURSE, ghost_both, 'refuse'),
                   (INGRAIN, None, {}, 'inactive'), (NIGHTMARE_MOVE, None, {}, 'inactive'),
                   (CURSE, CURSE, {}, 'inactive'), (CURSE, None, GHOST_USER, 'inactive'), (MEMENTO, None, {}, 'inactive'),
                   (TACKLE, None, {}, 'inactive')]
        names = [f'residual_ties.{c}' for c in range(8)]
        for faster in (False, True):
            lanes = [(move, merge(edit, FASTER_FOE) if faster else edit) for move, _, edit, _ in members]
            state = self.root(lanes, [foe for _, foe, _, _ in members])
            for planner in self.planners:
                for lane, (move, foe, _, want) in enumerate(members):
                    with self.subTest(planner=planner.__name__, lane=lane, move=TRANSITION_MOVES[move], foe_faster=faster):
                        out = self.run_plan(planner, state, lane)
                        codes = [g.code for g in getattr(out, 'gaps', ())]
                        self.assertNotIn('RESIDUAL_TIES_COORDINATE_UNREGISTERED', codes)
                        if want == 'refuse':
                            self.assertIsInstance(out, self.mapping.Refused, type(out).__name__)
                            self.assertEqual(codes, ['RESIDUAL_TIES_NATIVE_ORDER_UNSUPPORTED'])
                            continue
                        self.assertNotIn('RESIDUAL_TIES_NATIVE_ORDER_UNSUPPORTED', codes)
                        if want == 'axis':
                            self.assertIsInstance(out, planner.ConsumerPlan, codes)
                        if isinstance(out, planner.ConsumerPlan):
                            axes = {axis.coordinate: axis for axis in out.law.axes}
                            active = [n for n in names if axes[n].inactive_reason is None]
                            self.assertEqual(active, ['residual_ties.0'] if want == 'axis' else [])

    def test_over_budget_refuses_whole(self):
        """A both-seat Ingrain root under a cap below its cardinality refuses whole (CHANCE_CARDINALITY_CAP), never a
        prefix."""
        state = self.root([(INGRAIN, {})], [INGRAIN])
        for planner in self.planners:
            with self.subTest(planner=planner.__name__):
                out = planner.plan_for_state(state, 0, PLANNER_ACTIONS, self.host_rows(self.meta), self.meta, cap=1,
                                             native_input=self.native(state, 0))
                self.assertIsInstance(out, self.mapping.Refused, type(out).__name__)
                self.assertEqual([g.code for g in out.gaps], ['CHANCE_CARDINALITY_CAP'])


if __name__ == '__main__':
    unittest.main()
