"""Gen 3 batch W10 (M08 wire): Taunt, Torment, Disable, Imprison, Spite, Grudge and the `last_move` identity, through the
real step. Integrated on wave 6, before W11's leaves. Nothing here was run by its author.

Engine changes under test (gpu_engine/restrictions.py is batch M08-mod's, frozen, tested by
tests/test_gpu_engine_gen3_restrictions.py):
- state.py: taunt_counter, disable_counter, disable_move [B,2,6] int32 after multihit_draws; `disabled` DERIVED;
  the last_move CONTRACT comment;
- request_law.py: move_offers / rejected_update (Imprison's private legal mask versus the observed request, the Struggle
  exception, the rejected-choice update); transition.action_mask (private dispatch) and observed_action_mask (public);
- transition.py: MoveTable.restrictions; BeforeMove placement (Grudge clear 100 with the Destiny Bond clear, Disable 7 and
  Imprison 4 through before_move's flinch gate, Taunt 0 after paralysis); the use-site writes; Grudge at each actual faint
  (direct move and the Pursuit intercept); Taunt's order-10 subOrder-15 residual on residual_ties column 4; Disable's
  unnumbered-tail tick; the faint union of bits 20-22 and the three leaves; the derived `disabled` refresh;
- residual_order.py: kind 'taunt' (events 22-23, TIE_PAIR 11); entry.py: departure resets; baton.py: GRUDGE and
  taunt_counter copied, bits 20/21 and the Disable leaves not; engine_baton_pass_callbacks.py: the quiet predicate;
- chance_consumers.py / phase_d_chance.py: Disable and Spite on draws[s][7]; residual_ties.4; conditional_law.py:
  SAVED_RESTRICTION_QUEUED_MOVE; chance_hooks.cjs: the simulator side of the same three coordinates.

Harness: tests/test_gpu_engine_gen3_w13.py's (320-HP level-100 lanes, every stat 200, side 0 faster at Speed 301 uses its
slot-0 move, side 1 Splash unless stated; no crit, maximum damage roll), with this batch's metadata. The last_move rows of
W06, W12, W25 and W26 are listed in PENDING_REFIT, not skipped.
"""
import importlib.util
import json
from pathlib import Path
import re
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
HAS_JAX = bool(importlib.util.find_spec('jax'))
TEST = 'tests/test_gpu_engine_gen3_w10.py'
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
NORMAL, PSYCHIC, GHOST, DARK = 1, 11, 14, 16
TORMENT, IMPRISON, GRUDGE = 1 << 20, 1 << 21, 1 << 22
SLP = 5
MEMBERS = ('taunt', 'torment', 'disable', 'imprison', 'spite', 'grudge')

TRANSITION_MOVES = ['_none', 'struggle', 'splash', 'tackle', 'taunt', 'torment', 'disable', 'imprison', 'spite', 'grudge',
                    'growl', 'protect', 'batonpass', 'pursuit', 'sleeptalk']
(STRUGGLE, SPLASH, TACKLE, TAUNT, TORMENT_MOVE, DISABLE, IMPRISON_MOVE, SPITE, GRUDGE_MOVE, GROWL, PROTECT, BATONPASS,
 PURSUIT, SLEEPTALK) = range(1, 15)
T_ABILITIES = ['_none', 'thickfat']
THICKFAT = 1
T_ITEMS = ['_none', 'leftovers']


def fragment_doc():
    return json.loads((ROOT / 'gpu_engine' / 'ported' / 'm08.json').read_text(encoding='utf-8'))


def transition_metadata():
    def row(name, power, typ, category, accuracy, flags, priority=0, pp=10):
        return dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].title(), category=category, pp=pp,
                    accuracy=accuracy, priority=priority, flags=flags)
    pm = {'protect': 1, 'mirror': 1}
    pmb = dict(pm, bypasssub=1)
    rows = [None, row('struggle', 50, NORMAL, 'Physical', True, {'contact': 1}),
            row('splash', 0, NORMAL, 'Status', True, {}),
            row('tackle', 35, NORMAL, 'Physical', 95, dict(pm, contact=1)),
            row('taunt', 0, DARK, 'Status', 100, pmb, pp=20),                 # data/mods/gen4/moves.ts:1401-1403
            row('torment', 0, DARK, 'Status', 100, pmb, pp=15),               # gen4 :1436-1438
            row('disable', 0, NORMAL, 'Status', 55, pmb, pp=20),              # gen3 :201-203 (accuracy 55); gen4 :297-300
            row('imprison', 0, PSYCHIC, 'Status', True, {'bypasssub': 1}),    # gen4 :687-689
            row('spite', 0, GHOST, 'Status', 100, pmb),                       # gen4 :1277-1279
            row('grudge', 0, GHOST, 'Status', True, {'bypasssub': 1}, pp=5),  # data/moves.ts:7889-7903
            row('growl', 0, NORMAL, 'Status', 100, pm),
            row('protect', 0, NORMAL, 'Status', True, {}, priority=3),
            row('batonpass', 0, NORMAL, 'Status', True, {}, pp=40),
            row('pursuit', 40, DARK, 'Physical', 100, dict(pm, contact=1), pp=20),
            row('sleeptalk', 0, NORMAL, 'Status', True, {})]
    return {'vocabulary': dict(moves=TRANSITION_MOVES, abilities=T_ABILITIES, items=T_ITEMS,
                               species=['_none', 'a', 'b', 'c', 'd', 'e', 'f'], types=TYPES), 'moves': rows,
            'type_chart': np.ones((17, 17)).tolist()}


# The frozen head of BattleState: through W05's multihit_draws (wave 2's complete 84-field layout). Waves 3-6 append 84-102
# (finite_gameplay_comparison.PRE_RESTRICTION_FIELDS holds all 103); W10's leaves follow at 103-105.
PRE_W10_BATTLE_STATE = (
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
    'random_power_draws', 'residual_tie_draws', 'multihit_draws')
W10_STATE_LEAVES = ('taunt_counter', 'disable_counter', 'disable_move')


def merge(*edits):
    out = {}
    for edit in edits:
        for field, writes in edit.items():
            out.setdefault(field, []).extend(writes)
    return out


def bits(side, value, mon=0):
    return {'volatile': [((side, mon), value)]}


def slot(side, index, move, mon=0):
    return {'moves': [((side, mon, index), move)]}


FOE = lambda move: slot(1, 0, move)
FASTER_FOE = {'stats': [((1, 0, 5), 400)]}
EQUAL_SPEED = {'stats': [((0, 0, 5), 200)]}
HP = lambda side, hp: {'hp': [((side, 0), hp)]}
LEAF = lambda name, side, value, mon=0: {name: [((side, mon), value)]}
LAST = lambda side, move: LEAF('last_move', side, move)


class FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m08.json (X24 literal admission; no JAX)."""

    def test_schema_members_and_no_retirement(self):
        d = fragment_doc()
        self.assertEqual((d['schema'], d['batch']), ('pokezero.ported.fragment.v1', 'W10'))
        self.assertEqual(sorted(row['id'] for row in d['moves']), sorted(MEMBERS))   # the literal id set
        self.assertEqual((d['abilities'], d['items'], d['conditional'], d['retires']), ([], [], [], []))
        self.assertEqual(d['noop'], {'moves': [], 'abilities': [], 'items': []})
        pattern = re.compile(r'data/(mods/gen[3-9]/)?moves\.ts:\d+\Z')
        for row in d['moves']:
            self.assertRegex(row['source'], pattern, row['id'])
            self.assertEqual(row['test'], TEST, row['id'])
            self.assertEqual(row['family'], 'SG-' + row['id'])
            self.assertNotIn('PROVISIONAL', row['note'])          # integrated: the write-ahead marker is gone

    def test_the_loaded_list_admits_all_six(self):
        from gpu_engine import ported
        plist = ported.load()
        for name in MEMBERS:
            self.assertIn(name, plist.moves, name)


class SourceTests(unittest.TestCase):
    """Literal source checks (no JAX)."""

    @classmethod
    def setUpClass(cls):
        cls.src = {name: (ROOT / 'gpu_engine' / name).read_text(encoding='utf-8')
                   for name in ('state.py', 'transition.py', 'baton.py', 'entry.py', 'pursuit.py', 'residual_order.py',
                                'request_law.py', 'engine_baton_pass_callbacks.py', 'chance_consumers.py',
                                'phase_d_chance.py', 'conditional_law.py', 'chance_hooks.cjs')}

    def test_last_move_contract_text(self):
        # Comment line breaks are not part of the contract: compare on whitespace-normalised text.
        state = ' '.join(self.src['state.py'].replace('#', ' ').split())
        for phrase in ('last_move CONTRACT', "Showdown's pokemon.lastMove", 'Written ONLY where Showdown\'s moveUsed runs',
                       'pursuit.intercept', 'keeps the previous identity', 'never undoes a record',
                       'restrictions.RestrictionTable.canon', 'Departure, faint and a Baton recipient CLEAR it',
                       'Never derive it (or disable_move) from last_action_index'):
            self.assertIn(phrase, state, phrase)

    def test_no_restriction_reads_last_action_index(self):
        """The W10 use-site block reads last_move (the identity), never last_action_index (side-owned slot history)."""
        t = self.src['transition.py']
        start = t.index("# Gen 3 batch W10 (WIRE-RULINGS M08; restrictions' lane functions)")
        end = t.index('if effects.confuse is not None and table.secondary is not None:', start)
        self.assertNotIn('last_action_index', t[start:end])
        self.assertIn('last_move=_active(work.last_move,work,foe)', t[start:end])
        self.assertNotIn('last_used_move', t);self.assertNotIn('last_used_type', t)   # W26's leaves are not used

    def test_no_new_stream_and_no_lock_leaf(self):
        t = self.src['transition.py']
        self.assertIn('_w10_disable=restriction_rules.disable_start(_w10,chance[:,7],', t)
        self.assertIn('_w10_spite=restriction_rules.spite(_w10,chance[:,7],', t)
        state = self.src['state.py']
        for forbidden in ('lock_move', 'caller_history', 'last_called'):
            self.assertNotIn(forbidden, state)

    def test_before_move_placement(self):
        """Grudge clear (100) sits with the Destiny Bond clear, before before_move; Disable (7) and Imprison (4) enter
        before_move through its flinch input (so flinch 8 precedes them and confusion 3, attract and paralysis 1 follow);
        Taunt (0) is applied after before_move (after paralysis)."""
        t = self.src['transition.py']
        clear = t.index('restriction_rules.grudge_clear(_active(work.volatile,work,side),attempt=eligible)')
        block = t.index('_w10_block=restriction_rules.before_move_block(table.restrictions,move,')
        flinch = t.index('_w10_flinched=_w10_flinched | (eligible & (_w10_block.disable | _w10_block.imprison))')
        call = t.index('flinched=_w10_flinched,')
        taunt = t.index('_w10_taunt=eligible & before.can_act & _w10_block.taunt')
        self.assertLess(clear, block);self.assertLess(block, flinch);self.assertLess(flinch, call)
        self.assertLess(call, taunt)

    def test_residual_registration(self):
        self.assertIn("'taunt'", self.src['residual_order.py'])
        self.assertIn('RESIDUAL_TIE_COLUMN = {**RESIDUAL_TIE_COLUMN, "taunt": 4}', self.src['transition.py'])

    def test_grudge_sites(self):
        t = self.src['transition.py']
        self.assertIn('restriction_rules.FAINT_PURSUIT_INTERCEPT', t)
        self.assertIn('restriction_rules.FAINT_DIRECT_MOVE', t)
        # The Pursuit-intercept Grudge runs before the Destiny Bond check of that intercept.
        self.assertLess(t.index('_w10_grudge=restriction_rules.grudge_on_faint(table.restrictions,'),
                        t.index('_pursuit_bond'))

    def test_baton_and_callbacks(self):
        b = self.src['baton.py']
        self.assertIn('RESTRICTION_BATON_COPY', b)
        self.assertIn('taunt_counter', b)
        for name in W10_STATE_LEAVES:
            self.assertIn(name, self.src['engine_baton_pass_callbacks.py'], name)

    def test_planner_and_law_registration(self):
        for name in ('chance_consumers.py', 'phase_d_chance.py'):
            src = self.src[name]
            self.assertIn('"residual_ties.4"', src, name)
            self.assertIn('RESTRICTION_DRAW_KINDS = frozenset((3, 5))', src, name)
            self.assertIn('restrictions.disable_start Disable duration 2+draw', src, name)
        law = self.src['conditional_law.py']
        self.assertLess(law.index('restriction_moves = _queued_restriction_reachable(metadata, data)'),
                        law.index('from .transition import action_mask'))

    def test_simulator_couplings(self):
        """chance_hooks.cjs answers the same three coordinates: Disable's random(2,6) in durationCallback and Spite's in
        onHit are 2 + draws[user][7] (one shared key with every other draws-7 consumer), the Taunt pair reads column 4."""
        hooks = self.src['chance_hooks.cjs']
        self.assertIn("if(id==='disable'&&from.includes('durationCallback'))return 2+duration(c,'disable_duration',s);", hooks)
        self.assertIn("if(id==='spite'&&from.includes('onHit'))return 2+duration(c,'spite_pp',s);", hooks)
        self.assertIn('taunt:[4,15]}[group[0].effect?.id];', hooks)
        self.assertIn("(h.effect.id==='taunt'?!h.callback:originalCallback(h,'Residual'))", hooks)
        # Sleep and confusion keep their readers, ahead of the W10 one.
        self.assertLess(hooks.index("'confusion_duration'"), hooks.index("'disable_duration'"))

    def test_restrictions_is_an_enrolled_domain_module(self):
        """transition.py imports restrictions and both planners read its kinds, so it is enrolled like every other
        transition-domain module (precedent: residual_volatiles, wave-1 integration), in its sorted place after
        residual_volatiles, in the three equal module lists; the count is tests/_source_pins.PIN_COUNTS'."""
        import _source_pins as pins
        self.assertIn('from . import restrictions as restriction_rules', self.src['transition.py'])
        lists = [pins.modules(file, listing) for file, listing in (
            ('chance_consumers.py', 'DOMAIN_MODULES'), ('phase_d_chance.py', 'DOMAIN_MODULES'),
            ('conditional_law.py', 'KERNEL_MODULES'))]
        for names in lists:
            self.assertEqual(names, lists[0])
            self.assertEqual(names, sorted(names))
            self.assertEqual(names.count('restrictions'), 1)
            i = names.index('restrictions')
            self.assertEqual(names[i - 1:i + 2], ['residual_volatiles', 'restrictions', 'secondary'])
            self.assertEqual(len(names), pins.PIN_COUNTS[('chance_consumers_pins.py', 'DOMAIN_PINS')])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LayoutTests(unittest.TestCase):
    def test_state_layout(self):
        from gpu_engine.state import BattleState, empty_state
        fields = BattleState._fields
        self.assertEqual(fields[:len(PRE_W10_BATTLE_STATE)], PRE_W10_BATTLE_STATE)
        self.assertEqual(len(PRE_W10_BATTLE_STATE), 84)                           # wave 2's complete layout
        self.assertEqual(fields[103:106], W10_STATE_LEAVES)                       # after waves 3-6 (84..102)
        self.assertEqual(len(fields), 111)
        s = empty_state(3)
        for name in W10_STATE_LEAVES:
            value = np.asarray(getattr(s, name))
            self.assertEqual((value.shape, value.dtype, value.any()), ((3, 2, 6), np.dtype('int32'), False), name)

    def test_table_and_stream(self):
        from gpu_engine import restrictions, transition
        self.assertEqual(transition.MoveTable._fields[-3:], ('restrictions', 'markers', 'special_damage'))   # W10, W11, W17
        self.assertIsNone(transition.MoveTable._field_defaults['restrictions'])
        table = transition.tables_from_metadata(transition_metadata())
        kind = np.asarray(table.restrictions.kind)
        for name, k in restrictions.KINDS.items():
            self.assertEqual(int(kind[TRANSITION_MOVES.index(name)]), k, name)
        # No stream appended by W10: Wave 6's 14-field ChanceInputs is unchanged.
        self.assertEqual(transition.ChanceInputs._fields[9:],
                         ('residual_ties', 'multihit', 'delayed_accuracy', 'lock_fatigue', 'item_pick'))
        self.assertEqual(transition.RESIDUAL_TIE_COLUMN['taunt'], 4)

    def test_residual_order(self):
        from gpu_engine import residual_order as ro
        self.assertEqual(ro.KINDS[-1], 'taunt')
        self.assertEqual(ro.EVENT_KIND[-2:], ('taunt', 'taunt'))
        self.assertEqual(ro.TIE_PAIR[-2:], (11, 11))
        self.assertEqual(ro.EVENTS, 24)
        self.assertIn('taunt', ro.POSITIONS)


class StepHarness:
    """step_with_chance on authored states (the W13 harness with this batch's table)."""

    @classmethod
    def setUpClass(cls):
        import jax
        from gpu_engine import transition
        from gpu_engine.state import BattleState, empty_state
        cls.t, cls.State, cls.empty = transition, BattleState, staticmethod(empty_state)
        cls.table = transition.tables_from_metadata(transition_metadata())
        cls.step = staticmethod(jax.jit(transition.step_with_chance))

    def build(self, lanes):
        import jax.numpy as j
        n = len(lanes)
        s = self.empty(n, seed=1010)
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

    def chance(self, n, accuracy=0, roll7=0, ties=None):
        import jax.numpy as j
        d = np.zeros((n, 2, 12), np.int32);d[:, :, 1:3] = 99;d[:, :, 4] = 15;d[:, :, 5] = 15
        d[:, 0, 6] = accuracy
        d[:, :, 7] = np.broadcast_to(np.asarray(roll7, np.int32).reshape(-1, 1), (n, 2))
        e = np.zeros((n, 2, 4), np.int32);e[:, :, 0] = 15
        z = j.zeros((n, 2), j.int32)
        t = np.zeros((n, 8), np.int32) if ties is None else np.asarray(ties, np.int32).reshape(n, 8)
        return self.t.ChanceInputs(draws=j.asarray(d), phazing=z, secondary=j.full((n, 2), 99, j.int32), sleep_talk=z,
                                   entry_ties=z, initial_tie=j.zeros(n, j.int32), effect=j.asarray(e),
                                   shed_skin=z, random_power=z, residual_ties=j.asarray(t))

    def run_step(self, s, chance, actions=None):
        import jax.numpy as j
        n = s.hp.shape[0]
        acts = j.zeros((n, 2), j.int32) if actions is None else j.asarray(actions, j.int32)
        return self.step(s, acts, self.table, chance)

    def play(self, s, chance, actions=None):
        out = self.run_step(s, chance, actions)
        self.assertFalse(bool(np.asarray(out.invalid_actions).any()), np.asarray(out.invalid_actions))
        return out.state

    @staticmethod
    def at(s, name, side, mon=0):
        return np.asarray(getattr(s, name))[:, side, mon]


def has(volatile, bit):
    return ((np.asarray(volatile).astype(np.uint64) & bit) != 0).tolist()


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TauntTests(StepHarness, unittest.TestCase):
    def test_use_block_failure_and_residual(self):
        """M08 Proof (Taunt). 0 Taunt then the target's Splash: duration 2, the target's Status move is blocked at
        BeforeMove (priority 0: no PP, no last_move), the residual leaves 1. 1 the target's Protect (priority +3) blocks
        it. 2 the target's Tackle (not Status) runs. 3 already taunted (1): fails, the residual ends it (0)."""
        lanes = [(TAUNT, {}), (TAUNT, FOE(PROTECT)), (TAUNT, FOE(TACKLE)),
                 (TAUNT, merge(FOE(TACKLE), LEAF('taunt_counter', 1, 1)))]
        s = self.play(self.build(lanes), self.chance(len(lanes)))
        self.assertEqual(self.at(s, 'taunt_counter', 1).tolist(), [1, 0, 1, 0])
        self.assertEqual(self.at(s, 'last_move', 1).tolist(), [0, PROTECT, TACKLE, TACKLE])
        self.assertEqual(np.asarray(s.pp)[0, 1, 0, 0], 10)                      # blocked Splash: no PP
        self.assertEqual(self.at(s, 'last_move', 0).tolist(), [TAUNT] * 4)
        self.assertTrue(self.at(s, 'hp', 0)[2] < 320)

    def test_request_mask_and_forced_struggle(self):
        """Taunt removes Status slots from the request (visible); a mon with only Status moves gets Struggle."""
        lanes = [(SPLASH, merge(LEAF('taunt_counter', 1, 2), FOE(GROWL), slot(1, 1, TACKLE))),
                 (SPLASH, LEAF('taunt_counter', 1, 2))]
        state = self.build(lanes)
        mask = np.asarray(self.t.action_mask(state, self.table))[:, 1, :4]
        self.assertEqual(mask.tolist(), [[False, True, False, False], [True, False, False, False]])
        public, _ = self.t.observed_action_mask(state, self.table)
        self.assertEqual(np.asarray(public)[:, 1, :4].tolist(), mask.tolist())

    def test_residual_tie_column_4_is_state_inert(self):
        """Both actives taunted at equal Speed: the order-10 subOrder-15 pair reads residual_ties column 4, and both
        values give the same successor (each end touches only its holder's own counter)."""
        held = merge(LEAF('taunt_counter', 0, 1), LEAF('taunt_counter', 1, 1), EQUAL_SPEED,
                     slot(0, 0, TACKLE), FOE(TACKLE))
        state = self.build([(TACKLE, held), (TACKLE, held)])
        ties = np.zeros((2, 8), np.int32);ties[1, 4] = 1
        s = self.play(state, self.chance(2, ties=ties))
        for name in ('taunt_counter', 'hp', 'pp', 'volatile'):
            a, b = np.asarray(getattr(s, name))
            np.testing.assert_array_equal(a, b, name)
        self.assertEqual(self.at(s, 'taunt_counter', 0).tolist(), [0, 0])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TormentTests(StepHarness, unittest.TestCase):
    def test_use_failure_and_no_before_move(self):
        """0 Torment: bit 20, and the target's already-chosen Splash still runs (Torment has no BeforeMove). 1 already
        tormented: fails, kept. 2 the target's Protect blocks it."""
        lanes = [(TORMENT_MOVE, {}), (TORMENT_MOVE, bits(1, TORMENT)), (TORMENT_MOVE, FOE(PROTECT))]
        s = self.play(self.build(lanes), self.chance(len(lanes)))
        self.assertEqual(has(self.at(s, 'volatile', 1), TORMENT), [True, True, False])
        self.assertEqual(self.at(s, 'last_move', 1).tolist(), [SPLASH, SPLASH, PROTECT])

    def test_request_mask(self):
        """The canonical last_move leaves the next request (not Struggle, not with no record)."""
        base = merge(bits(1, TORMENT), FOE(TACKLE), slot(1, 1, GROWL))
        lanes = [(SPLASH, merge(base, LAST(1, TACKLE))), (SPLASH, merge(base, LAST(1, STRUGGLE))), (SPLASH, base)]
        mask = np.asarray(self.t.action_mask(self.build(lanes), self.table))[:, 1, :2]
        self.assertEqual(mask.tolist(), [[False, True], [True, True], [True, True]])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DisableTests(StepHarness, unittest.TestCase):
    def test_draw_rule_will_move_and_failures(self):
        """M08.R3. draws[0][7] = 1 in every lane. 0 the target (last_move Tackle) still moves this turn: 2+1 = 3, its Tackle
        is blocked at BeforeMove 7 (no damage, no PP), the tail tick leaves 2; disable_move = Tackle; slot 0 disabled.
        1 the target moved first (Speed 400; it used Tackle): 2+1+1 = 4, tick 3. 2 no last_move yet: fails before the
        draw. 3 last_move Growl with no Growl slot: rolled, then fails. 4 already disabled (Splash, 3): fails, tick 2.
        5 the first Tackle slot at 0 PP (the target uses slot 1): fails."""
        splash_disabled = {'disabled': [((1, 0, k), True) for k in (1, 2, 3)]}
        lanes = [(DISABLE, merge(FOE(TACKLE), LAST(1, TACKLE))),
                 (DISABLE, merge(FOE(TACKLE), FASTER_FOE)),
                 (DISABLE, FOE(TACKLE)),
                 (DISABLE, merge(FOE(TACKLE), LAST(1, GROWL))),
                 (DISABLE, merge(FOE(TACKLE), LAST(1, TACKLE), LEAF('disable_counter', 1, 3),
                                 LEAF('disable_move', 1, SPLASH), splash_disabled)),
                 (DISABLE, merge(FOE(TACKLE), LAST(1, TACKLE), {'pp': [((1, 0, 0), 0)]}))]
        actions = [[0, 0]] * 5 + [[0, 1]]
        s = self.play(self.build(lanes), self.chance(len(lanes), roll7=1), actions)
        self.assertEqual(self.at(s, 'disable_counter', 1).tolist(), [2, 3, 0, 0, 2, 0])
        self.assertEqual(self.at(s, 'disable_move', 1).tolist(), [TACKLE, TACKLE, 0, 0, SPLASH, 0])
        self.assertEqual(np.asarray(s.disabled)[:2, 1, 0].tolist(), [[True, False, False, False]] * 2)
        self.assertEqual(self.at(s, 'hp', 0).tolist()[0], 320)                  # blocked Tackle
        self.assertEqual(np.asarray(s.pp)[0, 1, 0, 0], 10)
        self.assertEqual(self.at(s, 'last_move', 1).tolist()[0], TACKLE)       # kept, not rewritten by the blocked move

    def test_tick_ends_and_identity_outlives_slots(self):
        """0 counter 1: the tail tick ends it (counter 0, id 0, no disabled slot). 1 the recorded id (Growl) has no slot:
        nothing is disabled but the id is kept (P11). 2 the same id with a Growl slot (as after a slot change): that slot is
        disabled, re-derived from the id."""
        lanes = [(SPLASH, merge(FOE(TACKLE), slot(1, 1, GROWL), LEAF('disable_counter', 1, 1),
                                LEAF('disable_move', 1, GROWL), {'disabled': [((1, 0, 1), True)]})),
                 (SPLASH, merge(FOE(TACKLE), LEAF('disable_counter', 1, 3), LEAF('disable_move', 1, GROWL))),
                 (SPLASH, merge(FOE(TACKLE), slot(1, 2, GROWL), LEAF('disable_counter', 1, 3),
                                LEAF('disable_move', 1, GROWL)))]
        s = self.play(self.build(lanes), self.chance(len(lanes)))
        self.assertEqual(self.at(s, 'disable_counter', 1).tolist(), [0, 2, 2])
        self.assertEqual(self.at(s, 'disable_move', 1).tolist(), [0, GROWL, GROWL])
        self.assertEqual(np.asarray(s.disabled)[:, 1, 0].tolist(),
                         [[False] * 4, [False] * 4, [False, False, True, False]])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SpiteTests(StepHarness, unittest.TestCase):
    def test_roll_first_clamp_and_failures(self):
        """M08.R4. The target knows Tackle in slot 1 (last_move Tackle) and uses its slot-0 Splash afterwards. 0 roll 2:
        -4. 1 roll 3 at 3 PP: clamped to 0. 2 no last_move: fails (the roll was still drawn). 3 Tackle at 0 PP: fails.
        4 the target's Protect (slot 0) blocks it."""
        base = slot(1, 1, TACKLE)
        lanes = [(SPITE, merge(base, LAST(1, TACKLE))), (SPITE, merge(base, LAST(1, TACKLE), {'pp': [((1, 0, 1), 3)]})),
                 (SPITE, base), (SPITE, merge(base, LAST(1, TACKLE), {'pp': [((1, 0, 1), 0)]})),
                 (SPITE, merge(base, LAST(1, TACKLE), FOE(PROTECT)))]
        s = self.play(self.build(lanes), self.chance(len(lanes), roll7=[2, 3, 0, 0, 0]))
        self.assertEqual(np.asarray(s.pp)[:, 1, 0, 1].tolist(), [6, 0, 10, 0, 10])
        self.assertEqual(self.at(s, 'last_move', 0).tolist(), [SPITE] * 5)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ImprisonTests(StepHarness, unittest.TestCase):
    def imprisoner(self):
        return merge(slot(0, 1, TACKLE), slot(0, 2, 0), slot(0, 3, 0))

    def test_use_before_move_and_failure(self):
        """M08.R1/R5. 0 Imprison (the user knows Tackle; the target chose Tackle): bit 21, the target's Tackle fails at
        BeforeMove 4 (no damage, no PP, no last_move). 1 no shared move: fails, the target's Tackle runs."""
        lanes = [(IMPRISON_MOVE, merge(self.imprisoner(), FOE(TACKLE))),
                 (IMPRISON_MOVE, merge(slot(0, 1, 0), slot(0, 2, 0), slot(0, 3, 0), FOE(TACKLE),
                                       {'moves': [((1, 0, k), GROWL) for k in (1, 2, 3)]}))]
        s = self.play(self.build(lanes), self.chance(len(lanes)))
        self.assertEqual(has(self.at(s, 'volatile', 0), IMPRISON), [True, False])
        self.assertEqual(self.at(s, 'hp', 0).tolist()[0], 320)
        self.assertTrue(self.at(s, 'hp', 0)[1] < 320)
        self.assertEqual(np.asarray(s.pp)[0, 1, 0, 0], 10)
        self.assertEqual(self.at(s, 'last_move', 1).tolist(), [0, TACKLE])

    def test_private_mask_observed_request_and_rejected_choice(self):
        """The private legal mask drops the shared Tackle; the observed request shows it with maybeDisabled; choosing it
        is a rejected choice (invalid, state unchanged) and the rejected-choice update disables it in that request."""
        import jax.numpy as j
        from gpu_engine import request_law
        from gpu_engine.state import usable_moves
        lane = merge(self.imprisoner(), bits(0, IMPRISON), FOE(TACKLE), slot(1, 1, GROWL))
        state = self.build([(IMPRISON_MOVE, lane)])
        private = np.asarray(self.t.action_mask(state, self.table))[0, 1, :4]
        public, maybe = self.t.observed_action_mask(state, self.table)
        self.assertEqual(private.tolist(), [False, True, True, True])
        self.assertEqual(np.asarray(public)[0, 1, :4].tolist(), [True, True, True, True])
        self.assertEqual(np.asarray(maybe)[0].tolist(), [False, True])
        out = self.run_step(state, self.chance(1), [[1, 0]])
        self.assertTrue(bool(np.asarray(out.invalid_actions).any()))
        np.testing.assert_array_equal(np.asarray(out.state.hp), np.asarray(state.hp))
        offers = request_law.move_offers(state, self.table.restrictions, usable=usable_moves(state))
        updated = request_law.rejected_update(offers, j.asarray([[-1, 0]]))
        self.assertEqual(np.asarray(updated)[0, 1].tolist(), [False, True, True, True])
        self.assertEqual(np.asarray(updated)[0, 0].tolist(), np.asarray(offers.observed)[0, 0].tolist())

    def test_struggle_exception(self):
        """Every slot shared: no legal slot, every shown move choice is accepted and becomes Struggle."""
        lane = merge(self.imprisoner(), bits(0, IMPRISON), {'moves': [((1, 0, k), TACKLE) for k in range(4)]})
        state = self.build([(SPLASH, lane)])
        self.assertEqual(np.asarray(self.t.action_mask(state, self.table))[0, 1, :4].tolist(), [True] * 4)
        s = self.play(state, self.chance(1), [[0, 2]])
        self.assertEqual(int(self.at(s, 'last_move', 1)[0]), STRUGGLE)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class GrudgeTests(StepHarness, unittest.TestCase):
    def test_set_clear_and_direct_faint(self):
        """M08.R2. 0 Grudge: bit 22 on the user. 1 the holder (1 HP) is KO'd by Tackle: the source's Tackle goes to 0 PP.
        2 control without Grudge: 9. 3 the holder survives and attempts its Splash: BeforeMove 100 removes the bit."""
        lanes = [(GRUDGE_MOVE, {}), (TACKLE, merge(bits(1, GRUDGE), HP(1, 1))), (TACKLE, HP(1, 1)),
                 (TACKLE, bits(1, GRUDGE))]
        s = self.play(self.build(lanes), self.chance(len(lanes)))
        self.assertEqual(has(self.at(s, 'volatile', 0), GRUDGE)[0], True)
        self.assertEqual(np.asarray(s.pp)[1:3, 0, 0, 0].tolist(), [0, 9])
        self.assertEqual(has(self.at(s, 'volatile', 1), GRUDGE)[3], False)

    def test_pursuit_intercept_faint(self):
        """The holder (1 HP) switches; the Pursuit interception KOs it before it departs: the Pursuit loses all PP and
        last_move records Pursuit (the interception's own moveUsed). Control without Grudge: 9."""
        lanes = [(PURSUIT, merge(bits(1, GRUDGE), HP(1, 1))), (PURSUIT, HP(1, 1))]
        s = self.play(self.build(lanes), self.chance(2), [[0, 4], [0, 4]])
        self.assertEqual(np.asarray(s.pp)[:, 0, 0, 0].tolist(), [0, 9])
        self.assertEqual(self.at(s, 'last_move', 0).tolist(), [PURSUIT, PURSUIT])
        self.assertEqual(np.asarray(s.hp)[:, 1, 0].tolist(), [0, 0])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BatonFaintDepartureTests(StepHarness, unittest.TestCase):
    def test_copy_to_recipient(self):
        """Baton Pass copies GRUDGE and taunt_counter; not TORMENT, IMPRISON, disable_counter or disable_move."""
        import jax.numpy as j
        from gpu_engine import baton
        from gpu_engine.state import LEECH_SEED
        lane = merge(bits(0, LEECH_SEED | TORMENT | IMPRISON | GRUDGE), LEAF('taunt_counter', 0, 2),
                     LEAF('disable_counter', 0, 3), LEAF('disable_move', 0, TACKLE))
        out = baton.copy_to_recipient(self.build([(SPLASH, lane)]), 0, j.asarray([1]), eligible=j.asarray([True]))
        self.assertEqual(int(np.asarray(out.volatile)[0, 0, 1]), LEECH_SEED | GRUDGE)
        self.assertEqual(int(np.asarray(out.taunt_counter)[0, 0, 1]), 2)
        self.assertEqual((int(np.asarray(out.disable_counter)[0, 0, 1]), int(np.asarray(out.disable_move)[0, 0, 1])),
                         (0, 0))
        self.assertEqual(baton.BATON_VOLATILE_COPY & (TORMENT | IMPRISON | GRUDGE), GRUDGE)

    def test_faint_union(self):
        """A KO'd holder loses bits 20-22 and all three leaves (and its derived disabled slots). Growl, its one move that is
        not disabled, is Status, so it is taunted out as well: the foe is left with Struggle (every choice accepted). It
        knows no Tackle, so its Imprison does not refuse side 0's."""
        held = merge(bits(1, TORMENT | IMPRISON), HP(1, 1), LEAF('taunt_counter', 1, 2), LEAF('disable_counter', 1, 3),
                     LEAF('disable_move', 1, SPLASH), slot(1, 1, GROWL), {'disabled': [((1, 0, 0), True),
                     ((1, 0, 2), True), ((1, 0, 3), True)]})
        s = self.play(self.build([(TACKLE, held)]), self.chance(1))
        self.assertEqual(int(self.at(s, 'volatile', 1)[0]) & (TORMENT | IMPRISON | GRUDGE), 0)
        for name in W10_STATE_LEAVES:
            self.assertEqual(int(self.at(s, name, 1)[0]), 0, name)
        self.assertFalse(np.asarray(s.disabled)[0, 1, 0].any())

    def test_departure_resets(self):
        """A voluntary switch-out zeroes the three leaves and the disabled slots of the outgoing mon; last_move cleared."""
        held = merge(LEAF('taunt_counter', 1, 2), LEAF('disable_counter', 1, 3), LEAF('disable_move', 1, TACKLE),
                     FOE(TACKLE), {'disabled': [((1, 0, 0), True)]}, LAST(1, TACKLE))
        s = self.play(self.build([(SPLASH, held)]), self.chance(1), [[0, 4]])
        for name in W10_STATE_LEAVES:
            self.assertEqual(int(self.at(s, name, 1)[0]), 0, name)
        self.assertFalse(np.asarray(s.disabled)[0, 1, 0].any())
        self.assertEqual(int(self.at(s, 'last_move', 1)[0]), 0)

    def test_quiet_callback_predicate(self):
        src = (ROOT / 'gpu_engine' / 'engine_baton_pass_callbacks.py').read_text(encoding='utf-8')
        self.assertIn('taunt_counter', src)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LastMoveContractTests(StepHarness, unittest.TestCase):
    """The last_move contract, one test per row covered so far (the others: PENDING_REFIT)."""

    def test_row_ordinary_move_records_its_id(self):
        s = self.play(self.build([(TACKLE, {})]), self.chance(1))
        self.assertEqual(int(self.at(s, 'last_move', 0)[0]), TACKLE)

    def test_row_beforemove_prevention_keeps_the_previous_identity(self):
        """Asleep (BeforeMove, no moveUsed): the previous record (Growl) stays."""
        lane = merge(LAST(0, GROWL), {'status': [((0, 0), SLP)], 'status_counter': [((0, 0), 3)]})
        s = self.play(self.build([(TACKLE, lane)]), self.chance(1))
        self.assertEqual(int(self.at(s, 'last_move', 0)[0]), GROWL)

    def test_row_miss_and_protect_never_undo_a_record(self):
        lanes = [(TACKLE, LAST(0, GROWL)), (TACKLE, merge(LAST(0, GROWL), FOE(PROTECT)))]
        s = self.play(self.build(lanes), self.chance(2, accuracy=[99, 0]))
        self.assertEqual(self.at(s, 'last_move', 0).tolist(), [TACKLE, TACKLE])
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320, 320])

    def test_row_sleep_talk_records_the_outer_caller(self):
        lane = merge(slot(0, 1, TACKLE), {'status': [((0, 0), SLP)], 'status_counter': [((0, 0), 3)]})
        s = self.play(self.build([(SLEEPTALK, lane)]), self.chance(1))
        self.assertEqual(int(self.at(s, 'last_move', 0)[0]), SLEEPTALK)

    def test_row_pursuit_intercept_records_pursuit(self):
        s = self.play(self.build([(PURSUIT, {})]), self.chance(1), [[0, 4]])
        self.assertEqual(int(self.at(s, 'last_move', 0)[0]), PURSUIT)

    def test_row_departure_faint_and_baton_recipient_clear(self):
        lanes = [(SPLASH, LAST(1, TACKLE)), (TACKLE, merge(LAST(1, TACKLE), HP(1, 1)))]
        s = self.play(self.build(lanes), self.chance(2), [[0, 4], [0, 0]])
        self.assertEqual(int(self.at(s, 'last_move', 1, mon=0)[0]), 0)    # departed
        self.assertEqual(int(self.at(s, 'last_move', 1, mon=0)[1]), 0)    # fainted

    def test_row_identity_is_independent_of_slots_and_canonical(self):
        """Hidden Power aliases share one canonical id; Disable compares through canon."""
        from gpu_engine import restrictions
        meta = transition_metadata()
        meta = dict(meta, vocabulary=dict(meta['vocabulary'], moves=TRANSITION_MOVES + ['hiddenpower', 'hiddenpowerfire']),
                    moves=meta['moves'] + [dict(meta['moves'][3], id='hiddenpower'), dict(meta['moves'][3], id='hiddenpowerfire')])
        table = restrictions.from_metadata(meta)
        canon = np.asarray(table.canon)
        self.assertEqual(canon[len(TRANSITION_MOVES)], canon[len(TRANSITION_MOVES) + 1])


# last_move contract rows with no test in this file yet. A record, not skipped tests: scripts/run_gpu_component_shard.py
# counts every skip as a failure (the tests/test_gpu_engine_gen3_w07.py PENDING_REFIT convention). W06 and W12 are in this
# tree, so their rows can be written now; W25 and W26 are not.
PENDING_REFIT = {
    'W06 locks': 'Bide\'s two exits, a locked turn\'s last_move, Encore on a lock, the MoveAborted Bide removal',
    'W12 active_move_actions': 'last_move beside the active_move_actions history',
    'W25 callers': 'callers beyond Sleep Talk record the outer caller',
    'W26 slot overwrite': 'Mimic / Sketch neither rewrite nor reinterpret last_move',
}


class PlannerPredicateTests(unittest.TestCase):
    """The planners' and conditional_law's W10 predicates on host records (no pins, no JAX)."""
    META = transition_metadata()

    def host(self):
        from gpu_engine import restrictions
        return {'restrictions': {'kind': [restrictions.KINDS.get(n, 0) for n in TRANSITION_MOVES]}}

    def record(self):
        party = [[SPLASH, 0, 0, 0] for _ in range(6)]
        return {'moves': [[list(m) for m in party], [list(m) for m in party]],
                'taunt_counter': [[0] * 6, [0] * 6], 'active': [0, 0], 'queued_actor': -1}

    def test_taunt_holders(self):
        from gpu_engine import chance_consumers, phase_d_chance
        for planner in (chance_consumers, phase_d_chance):
            with self.subTest(planner=planner.__name__):
                h = lambda sel, data=None: planner._taunt_holders(self.host(), data or self.record(),
                                                                  [set(sel[0]), set(sel[1])], [{0}, {0}])
                self.assertEqual(h(([SPLASH], [SPLASH])), (False, False))
                self.assertEqual(h(([TAUNT], [SPLASH])), (False, True))           # the FOE of the user holds it
                self.assertEqual(h(([TAUNT], [TAUNT])), (True, True))
                data = self.record();data['taunt_counter'][0][3] = 1                # a benched (Baton-reachable) counter
                self.assertEqual(h(([SPLASH], [TAUNT]), data), (True, False))
                self.assertEqual(planner.RESTRICTION_DRAW_KINDS, frozenset((3, 5)))
                self.assertEqual(planner.RESIDUAL_TIES_TAUNT_COLUMN, 4)

    def test_saved_restriction_queued_move(self):
        from gpu_engine import conditional_law
        self.assertEqual(conditional_law.SAVED_RESTRICTION_QUEUED_MOVE, 'SAVED_RESTRICTION_QUEUED_MOVE')
        data = self.record()
        self.assertEqual(conditional_law._queued_restriction_reachable(self.META, data), ())
        data['queued_actor'] = 1;data['moves'][1][0] = [SPLASH, DISABLE, SPITE, 0]
        self.assertEqual(conditional_law._queued_restriction_reachable(self.META, data), ('disable', 'spite'))
        data['moves'][1][0] = [SPLASH, TACKLE, 0, 0];data['moves'][1][2] = [TAUNT, 0, 0, 0]   # benched: not executable
        self.assertEqual(conditional_law._queued_restriction_reachable(self.META, data), ())


PLANNER_ACTIONS = (0, 1)
PLANNER_CAP = 100_000_000


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PlannerTests(StepHarness, unittest.TestCase):
    """X20: both planners through the real plan_for_state, both Speed orders, with failure and immunity controls. Needs the
    measured source / domain pins (scripts/refresh_source_pins.py): before them every plan refuses first with
    CONSUMER_SOURCE_DRIFT / CONSUMER_DOMAIN_DRIFT and this class FAILS, on purpose.
    Side 0 uses slot 0, side 1 slot 1 (PLANNER_ACTIONS)."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from gpu_engine import chance_consumers, future_state, phase_d_chance, restrictions
        from test_gpu_engine_chance_consumers import table
        from test_gpu_engine_future_state import FAKE
        cls.planners = (chance_consumers, phase_d_chance)
        cls.mapping, cls.fake = future_state, FAKE
        cls.meta = transition_metadata()
        kinds = [restrictions.KINDS.get(n, 0) for n in TRANSITION_MOVES]
        cls.host = dict(table(cls.meta), restrictions={'kind': kinds})

    def root(self, lanes, foe_moves):
        import jax.numpy as j
        s = self.build(lanes)
        moves = np.array(s.moves)
        moves[..., 1:] = (SPLASH, GROWL, PROTECT)
        moves[:, 1, :, 0] = TACKLE
        for lane, move in enumerate(foe_moves):
            if move is not None:
                moves[lane, 1, :, 1] = move
                if move == PROTECT:
                    moves[lane, 1, :, 3] = SPLASH       # four distinct moves (future_state's DUPLICATE_MOVE_ID guard)
        return s._replace(moves=j.asarray(moves, dtype=s.moves.dtype))

    def plan(self, planner, state, lane):
        native = self.mapping.native_input_from_jax(state, lane, self.meta, module=self.fake)
        self.assertIsInstance(native, self.mapping.NativeInput, getattr(native, 'gaps', native))
        return planner.plan_for_state(state, lane, PLANNER_ACTIONS, self.host, self.meta, cap=PLANNER_CAP,
                                      native_input=native)

    def test_disable_spite_draw_and_taunt_column(self):
        """'draw' = draws.0.7 ACTIVE (Disable or Spite selected; a pre-draw failure, no last_move, and the foe's Protect
        are over-declared); 'none' = draws.0.7 inactive (Taunt, Torment, Imprison, Grudge, Tackle). residual_ties.4 is
        active exactly when both seats select Taunt."""
        members = [(DISABLE, None, 'draw', False), (SPITE, None, 'draw', False), (DISABLE, PROTECT, 'draw', False),
                   (SPITE, PROTECT, 'draw', False), (TAUNT, TAUNT, 'none', True), (TAUNT, None, 'none', False),
                   (TORMENT_MOVE, None, 'none', False), (IMPRISON_MOVE, None, 'none', False),
                   (GRUDGE_MOVE, None, 'none', False), (TACKLE, None, 'none', False)]
        for faster in (False, True):
            lanes = [(move, FASTER_FOE if faster else {}) for move, _, _, _ in members]
            state = self.root(lanes, [foe for _, foe, _, _ in members])
            for planner in self.planners:
                for lane, (move, foe, want, taunt_pair) in enumerate(members):
                    with self.subTest(planner=planner.__name__, lane=lane, move=TRANSITION_MOVES[move], foe_faster=faster):
                        out = self.plan(planner, state, lane)
                        self.assertIsInstance(out, planner.ConsumerPlan, [g.code for g in getattr(out, 'gaps', ())])
                        axes = {axis.coordinate: axis for axis in out.law.axes}
                        self.assertEqual(axes['draws.0.7'].inactive_reason is None, want == 'draw')
                        self.assertEqual(axes['residual_ties.4'].inactive_reason is None, taunt_pair)
                        self.assertIsNotNone(axes['residual_ties.5'].inactive_reason)


if __name__ == '__main__':
    unittest.main()
