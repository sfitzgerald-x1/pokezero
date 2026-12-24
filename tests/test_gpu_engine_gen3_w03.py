"""Gen 3 batch W03 (M11a wire, FIVE moves; Psywave deferred): Eruption, Water Spout, Endeavor, Super Fang and False Swipe
through the real step.

These five admissions alone do NOT complete M11a (docs/gen3/WIRE-RULINGS.md, "W03 (five moves; Psywave deferred)"). W03
admitted these five moves only; W03b separately owns Psywave (gpu_engine/ported/m11a_psywave.json, batch W03b) and
completes M11a. The Psywave checks here keep W03's historical five-member scope and assert W03b's exact addition.

Engine changes under test (the module gpu_engine/formula_moves.py is batch M11a-mod's, tested in
tests/test_gpu_engine_gen3_formula_moves.py):
- gpu_engine/transition.py: MoveTable.formula_moves (appended, default None) built by tables_from_metadata; in the step,
  Eruption / Water Spout's base power scales with the user's current HP before the BasePower chain; Endeavor and Super
  Fang never crit and deal their callback damage (0 on an immunity), computed from the target Pokemon's HP and capped by
  the existing Substitute capacity; a failed Endeavor (user HP >= target HP) is removed at Try, before the accuracy roll;
  False Swipe caps the Pokemon's capacity at hp - 1 (not a Substitute's), after Endure, and a 0 relay records nothing for
  Counter / Mirror Coat;
- gpu_engine/chance_consumers.py and gpu_engine/phase_d_chance.py: Endeavor and Super Fang declare no crit or damage-roll
  coordinate; Eruption, Water Spout and False Swipe do; Endeavor keeps its ordinary accuracy thresholds (conservative).

Simulator (Showdown 24c80eef, Gen 3 view):
- Eruption data/moves.ts:4894-4911, Water Spout :20668-20685: basePowerCallback basePower * hp / maxhp (:4898-4902,
  :20672-20676); getDamage clampIntRange(basePower, 1) sim/battle-actions.ts:1679 before BasePower :1708;
- Endeavor data/moves.ts:4790-4810 damageCallback target.hp - pokemon.hp (:4794-4796); data/mods/gen4/moves.ts:421-429
  onTry `-fail` / null when pokemon.hp >= target.hp; Try at data/mods/gen3/scripts.ts:302, before Invulnerability :322,
  immunity :333, the accuracy roll :386 and TryHit :391;
- Super Fang data/moves.ts:18468-18483 damageCallback clampIntRange(target.hp / 2, 1) (:18472-18474);
- damageCallback returns at sim/battle-actions.ts:1665, after the immunity check :1660-1662, before the crit roll
  :1682-1701;
- False Swipe data/moves.ts:5145-5161 onDamagePriority -20, onDamage damage >= target.hp -> target.hp - 1 (:5154-5157);
  Endure -10 (data/mods/gen4/moves.ts:430-440); Counter -101 (data/mods/gen3/moves.ts:172-173); runEvent stops at a falsy
  relay (sim/battle.ts:929-937); a Substitute hit runs no Damage event (data/mods/gen4/moves.ts:1309-1340).

Checks:
- the ported fragment gpu_engine/ported/m11a.json (the five, the Focus Band / King's Rock refusals, no Psywave) next to
  W03b's own m11a_psywave.json (exactly Psywave), and the step source (every Psywave dispatch and random_power read is
  exactly W03b's addition);
- table rows: MoveTable.formula_moves from tables_from_metadata against literals with the simulator file:line;
- behaviour: jitted step_with_chance on authored 8-lane states (the W01 / W02 harness), side 0 (faster) uses its slot-0
  move, side 1 Splash unless stated;
- chance: the draws each member reads, against the planners' declarations.
"""
import ast
import importlib.util
import json
import os
from pathlib import Path
import shutil
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
TEST = 'tests/test_gpu_engine_gen3_w03.py'
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
NORMAL, FIRE, WATER, FIGHTING, PSYCHIC, GHOST = 1, 2, 3, 7, 11, 14

BATCH_MOVES = ('eruption', 'waterspout', 'endeavor', 'superfang', 'falseswipe')
REFUSED_ITEMS = ['focusband', 'kingsrock']
# The Gen 3 view of each member (the literals the rows and the step use). No gen3-gen8 mod entry for any of them except
# Endeavor's data/mods/gen4/moves.ts:421-429 onTry (the M11a module report's grep; READ for Endeavor here).
SIMULATOR = {
    # data/moves.ts:4894-4911: accuracy 100 (:4896), basePower 150 (:4897), pp 5 (:4905), flags protect/mirror (:4907, no
    # contact), target allAdjacentFoes (:4908), Fire (:4909).
    'eruption': dict(accuracy=100, basePower=150, type='Fire', target='allAdjacentFoes', pp=5, contact=False),
    # data/moves.ts:20668-20685: accuracy 100 (:20670), basePower 150 (:20671), pp 5 (:20679), target allAdjacentFoes
    # (:20682), Water (:20683).
    'waterspout': dict(accuracy=100, basePower=150, type='Water', target='allAdjacentFoes', pp=5, contact=False),
    # data/moves.ts:4790-4810: accuracy 100 (:4792), basePower 0 (:4793), pp 5 (:4799), contact (:4801), Normal (:4806).
    'endeavor': dict(accuracy=100, basePower=0, type='Normal', target='normal', pp=5, contact=True),
    # data/moves.ts:18468-18483: accuracy 90 (:18470), basePower 0 (:18471), pp 10 (:18477), contact (:18479), Normal.
    'superfang': dict(accuracy=90, basePower=0, type='Normal', target='normal', pp=10, contact=True),
    # data/moves.ts:5145-5161: accuracy 100 (:5147), basePower 40 (:5148), pp 40 (:5151), contact (:5153), Normal (:5159).
    'falseswipe': dict(accuracy=100, basePower=40, type='Normal', target='normal', pp=40, contact=True),
}
SCALED_BASE = 150   # data/moves.ts:4897, :20671


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


def fragment_doc(name):
    return json.loads((ROOT / 'gpu_engine' / 'ported' / name).read_text(encoding='utf-8'))


class FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m11a.json in the plan's pokezero.ported.fragment.v1 format (no JAX needed)."""
    @classmethod
    def setUpClass(cls):
        cls.doc = fragment_doc('m11a.json')

    def test_schema_members_conditionals_and_no_retires(self):
        d = self.doc
        self.assertEqual(d['schema'], 'pokezero.ported.fragment.v1')
        self.assertEqual(d['batch'], 'W03')
        self.assertEqual({e['id']: (e['family'], e['source']) for e in d['moves']},
                         {'eruption': ('S17', 'data/moves.ts:4894'), 'waterspout': ('S17', 'data/moves.ts:20668'),
                          'endeavor': ('single', 'data/mods/gen4/moves.ts:421'),
                          'superfang': ('single', 'data/moves.ts:18468'), 'falseswipe': ('single', 'data/moves.ts:5145')})
        for e in d['moves']:
            self.assertEqual(e['test'], TEST)
            self.assertIn('do NOT complete M11a', e['note'])
        self.assertEqual((d['abilities'], d['items']), ([], []))
        self.assertEqual(d['noop'], {'moves': [], 'abilities': [], 'items': []})
        self.assertEqual(d['retires'], [])
        self.assertEqual({c['id']: (c['kind'], c['invalid_with']) for c in d['conditional']},
                         {m: ('move', {'items': REFUSED_ITEMS}) for m in BATCH_MOVES})

    def test_psywave_is_no_subject_here_and_w03b_alone_admits_it(self):
        """W03's historical scope: m11a.json names no Psywave, and the list without W03b's own fragment refuses it.
        W03b's exact addition: m11a_psywave.json (batch W03b) admits exactly Psywave, under its own two item refusals."""
        from gpu_engine import ported
        named = {e['id'] for e in self.doc['moves']} | {c['id'] for c in self.doc['conditional']}
        named |= {i for c in self.doc['conditional'] for ids in c['invalid_with'].values() for i in ids}
        self.assertNotIn('psywave', named)
        # The list as it stood before W21 (i4.json retires these item conditionals; test_gpu_engine_gen3_w21.py).
        folder = ROOT / 'gpu_engine' / 'ported'
        fragments = [(p.name, ported.loads_fragment(p.read_text(encoding='utf-8')))
                     for p in sorted(folder.glob('*.json')) if p.name != 'i4.json']
        plist = ported.build(fragments)
        w03_only = ported.build([row for row in fragments if row[0] != 'm11a_psywave.json'])
        self.assertNotIn('psywave', w03_only.moves)
        self.assertEqual(plist.moves - w03_only.moves, {'psywave'})
        w03b = fragment_doc('m11a_psywave.json')
        self.assertEqual(w03b['batch'], 'W03b')
        self.assertEqual([e['id'] for e in w03b['moves']], ['psywave'])
        self.assertEqual({c['id']: (c['kind'], c['invalid_with']) for c in w03b['conditional']},
                         {'psywave': ('move', {'items': REFUSED_ITEMS})})
        self.assertEqual(w03b['retires'], [])
        self.assertLessEqual(set(BATCH_MOVES), plist.moves)
        vocabulary = dict(moves=['_none', *BATCH_MOVES, 'psywave', 'fly', 'tackle'], abilities=['_none', 'thickfat'],
                          items=['_none', *REFUSED_ITEMS], species=['_none', 'a'], types=TYPES)
        mv = vocabulary['moves'].index

        def member(team, moves, item=0):
            ids = tuple(mv(x) for x in moves) + (0,) * (4 - len(moves))
            return ported.Member(team, 0, 1, (NORMAL, 0), ids, item, 1)
        # W03 alone (historical): Psywave unported, alone and next to Endeavor.
        self.assertEqual(ported.unported([member(0, ('psywave',))], vocabulary, ported=w03_only),
                         (ported.Finding(0, 0, 'move', 'psywave', 'unported'),))
        self.assertEqual(ported.unported([member(0, ('endeavor', 'psywave'))], vocabulary, ported=w03_only),
                         (ported.Finding(0, 0, 'move', 'psywave', 'unported'),))
        # With W03b: admitted alone and next to Endeavor; refused with either item under the W03b rule id.
        self.assertEqual(ported.unported([member(0, ('psywave',))], vocabulary, ported=plist), ())
        self.assertEqual(ported.unported([member(0, ('endeavor', 'psywave'))], vocabulary, ported=plist), ())
        for item in REFUSED_ITEMS:
            found = ported.unported([member(0, ('psywave',)), member(1, ('tackle',), vocabulary['items'].index(item))],
                                    vocabulary, ported=plist)
            self.assertIn(ported.Finding(0, 0, 'move', 'psywave', f'W03b:psywave:invalid_with:item:{item}'), found)
        # A Focus Band or King's Rock anywhere in the pool refuses each of the five (condition 4).
        for move in BATCH_MOVES:
            for item in REFUSED_ITEMS:
                found = ported.unported([member(0, (move,)), member(1, ('tackle',), vocabulary['items'].index(item))],
                                        vocabulary, ported=plist)
                self.assertIn(ported.Finding(0, 0, 'move', move, f'W03:{move}:invalid_with:item:{item}'), found)
        # Semi-invulnerable targets: Fly (and Dig, Dive, Bounce) stay unported until W07, so the engine never meets an
        # Endeavor into a semi-invulnerable target. Its Try (data/mods/gen3/scripts.ts:302) precedes Invulnerability
        # (:322) and both end the move before the roll, so W07 changes only the public line (-fail vs -miss) there.
        # Historical scope: every committed fragment except W07's own m04.json (W07's admission is asserted next).
        folder = ROOT / 'gpu_engine' / 'ported'
        before_w07 = ported.build([(p.name, ported.loads_fragment(p.read_text(encoding='utf-8')))
                                   for p in sorted(folder.glob('*.json')) if p.name != 'm04.json'])
        self.assertIn(ported.Finding(0, 0, 'move', 'fly', 'unported'),
                      ported.unported([member(0, ('endeavor', 'fly'))], vocabulary, ported=before_w07))
        # W07 (gpu_engine/ported/m04.json) admits Fly: Endeavor next to Fly has no finding under the full list.
        self.assertIn('fly', plist.moves)
        self.assertNotIn('fly', before_w07.moves)
        self.assertEqual(ported.unported([member(0, ('endeavor', 'fly'))], vocabulary, ported=plist), ())


class StepSourceTests(unittest.TestCase):
    """WIRE-RULINGS W03 conditions 1 and 2 on gpu_engine/transition.py's code (comments excluded). W03 (historical
    scope) dispatched no Psywave, called none of the module's Psywave-including helpers and drew no random_power; every
    Psywave / random_power read in the step is now exactly W03b's addition (no JAX needed)."""
    @classmethod
    def setUpClass(cls):
        cls.tree = ast.parse((ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8'))

    def test_psywave_dispatch_and_random_power_are_exactly_w03bs_addition(self):
        """W03b adds exactly: one table.formula_moves.psywave read; formula_rules.psywave_exact (no other
        Psywave-including module helper) and formula_rules.PSYWAVE_DENOMINATOR; the names _w03b_psywave and
        _w03b_psywave_hit (so no W03 `_w03_` name involves Psywave); and the random_power stream (the ChanceInputs field,
        chance_inputs.random_power, formula_rules.random_power_chance, the random_power_draws local and the state's
        saved copy). No 'psywave' string constant."""
        forbidden_module = {'damage', 'critical', 'fixed_damage', 'psywave_damage', 'psywave_exact', 'psywave_percent',
                            'substitute_hit_exact', 'substitute_units', 'SHARED_RANDOM_POWER'}
        psywave_attrs, power_attrs, psywave_names, power_names, module_reads = set(), set(), set(), set(), set()
        psywave_owners = []
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Attribute):
                if 'psywave' in node.attr.lower():
                    psywave_attrs.add(node.attr)
                if node.attr == 'psywave':
                    psywave_owners.append(ast.unparse(node.value))
                if 'random_power' in node.attr:
                    power_attrs.add(node.attr)
                if isinstance(node.value, ast.Name) and node.value.id == 'formula_rules' and node.attr in forbidden_module:
                    module_reads.add(node.attr)
            if isinstance(node, ast.Name):
                if 'psywave' in node.id.lower():
                    psywave_names.add(node.id)
                if 'random_power' in node.id:
                    power_names.add(node.id)
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                self.assertNotEqual(node.value, 'psywave')
        self.assertEqual(psywave_attrs, {'psywave', 'psywave_exact', 'PSYWAVE_DENOMINATOR'})
        self.assertEqual(psywave_owners, ['table.formula_moves'])
        self.assertEqual(module_reads, {'psywave_exact'})
        self.assertEqual(psywave_names, {'_w03b_psywave', '_w03b_psywave_hit'})
        self.assertEqual(power_attrs, {'random_power', 'random_power_chance', 'random_power_draws'})
        self.assertEqual(power_names, {'random_power', 'random_power_draws'})
        chance = next(n for n in ast.walk(self.tree) if isinstance(n, ast.ClassDef) and n.name == 'ChanceInputs')
        fields = [s.target.id for s in chance.body if isinstance(s, ast.AnnAssign)]
        # W03b appends exactly one stream, random_power, at CI 8 directly after shed_skin (CI 7), with a None default.
        # Fixed positions, never "the last element": the earlier fields are pinned at their positions, and the later
        # declared suffix (W13's residual_ties at CI 9, None default) is checked separately and exactly.
        self.assertEqual(fields.count('random_power'), 1)
        self.assertEqual(fields[:9], ['draws', 'phazing', 'secondary', 'sleep_talk', 'entry_ties', 'initial_tie',
                                      'effect', 'shed_skin', 'random_power'])
        # Gen 3 batch W05 (wave-2 refit, design ruling Q8): W13's residual_ties stays at CI 9 (frozen prefix); W05's
        # multihit at CI 10 and W18's crit_third at CI 11 (wave 9), each None by default, are declared separately and exactly.
        self.assertEqual(fields[9:10], ['residual_ties'])
        # Wave 3 (W08): delayed_accuracy 11; Wave 5 (W06): lock_fatigue 12; Wave 6 (W19): item_pick 13;
        # Wave 8 (W21): quick_claw 14, held_extra 15; Wave 9 (W18): crit_third 16; Wave 11 (W26): conversion_type 17;
        # Wave 12 (W27): bounce_accuracy 18; Wave 13 (W25): caller_pick 19, metronome 20.
        self.assertEqual(fields[10:], ['multihit', 'delayed_accuracy', 'lock_fatigue', 'item_pick', 'quick_claw',
                                       'held_extra', 'crit_third', 'conversion_type', 'bounce_accuracy',
                                       'caller_pick', 'metronome'])
        assigns = [s for s in chance.body if isinstance(s, ast.AnnAssign)]
        for position in range(8, 21):
            with self.subTest(position=position, field=fields[position]):
                self.assertIsInstance(assigns[position].value, ast.Constant)
                self.assertIsNone(assigns[position].value.value)

    def test_the_formula_table_is_appended_last_with_default_none(self):
        table = next(n for n in ast.walk(self.tree) if isinstance(n, ast.ClassDef) and n.name == 'MoveTable')
        fields = [s for s in table.body if isinstance(s, ast.AnnAssign)]
        # W03 appended formula_moves (position 35) directly after ohko (34); Gen 3 W04 appended side_conditions (36) after
        # it; both optional appended fields keep a None default. Fixed positions, never "the last element": the later
        # declared suffix (W13 residual_volatiles at 37, W15 random_power at 38, each None) is checked separately and
        # exactly. (The test id keeps its historical name.)
        names = [s.target.id for s in fields]
        self.assertEqual(names[34:37], ['ohko', 'formula_moves', 'side_conditions'])
        # Gen 3 batch W05 (wave-2 refit, design ruling Q8): the wave-1 suffix stays at 37-38 (frozen prefix); W05's
        # multihit 39 and held_extra 40, then W06's locked_moves 41 (each None), are declared separately and exactly.
        self.assertEqual(names[37:39], ['residual_volatiles', 'random_power'])
        # Rage / Leppa batch: power_markers 41, berries 42. Wave 3: future_attack 43 (W08), gated_moves 44 (W12).
        # Wave 4: stockpile 45 (W16). Wave 5: locked_moves 46 (W06). Wave 6: two_turn 47, move_targets 48 (W07).
        # Wave 7: restrictions 49 (W10), markers 50 (W11). W17: special_damage 51. Wave 11: copy 52 (W26).
        # Wave 12: reflect_steal 53 (W27). Wave 13: callers 54 (W25). Each None.
        self.assertEqual(names[39:], ['multihit', 'held_extra', 'power_markers', 'berries', 'future_attack', 'gated_moves',
                                      'stockpile', 'locked_moves', 'two_turn', 'move_targets', 'restrictions', 'markers',
                                      'special_damage', 'copy', 'reflect_steal', 'callers'])
        for position in range(35, 55):
            with self.subTest(position=position, field=names[position]):
                self.assertIsInstance(fields[position].value, ast.Constant)
                self.assertIsNone(fields[position].value.value)


TRANSITION_MOVES = ['_none', 'struggle', 'splash', 'tackle', 'eruption', 'waterspout', 'endeavor', 'superfang',
                    'falseswipe', 'protect', 'endure', 'counter', 'psywave']
(STRUGGLE, SPLASH, TACKLE, ERUPTION, WATERSPOUT, ENDEAVOR, SUPERFANG, FALSESWIPE, PROTECT, ENDURE, COUNTER,
 PSYWAVE) = range(1, 13)
T_ABILITIES = ['_none', 'wonderguard', 'thickfat']
WONDERGUARD, THICKFAT = 1, 2
N = 8


def transition_metadata():
    def row(name, power, typ, category, accuracy, flags, priority=0, pp=10):
        return dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].title(), category=category, pp=pp,
                    accuracy=accuracy, priority=priority, flags=flags)
    pm = {'protect': 1, 'mirror': 1}
    # Gen 3 splits physical/special by type (generate_teams.cjs:79): Normal and Fighting Physical; Fire, Water, Psychic
    # Special. Protect / Endure get a positive priority here only so that side 1 acts first (the value is not tested).
    rows = [None, row('struggle', 50, NORMAL, 'Physical', True, {'contact': 1}), row('splash', 0, NORMAL, 'Status', True, {}),
            row('tackle', 35, NORMAL, 'Physical', 95, dict(pm, contact=1)),
            row('eruption', 150, FIRE, 'Special', 100, pm, pp=5),                         # data/moves.ts:4894-4911
            row('waterspout', 150, WATER, 'Special', 100, pm, pp=5),                      # data/moves.ts:20668-20685
            row('endeavor', 0, NORMAL, 'Physical', 100, dict(pm, contact=1), pp=5),       # data/moves.ts:4790-4810
            row('superfang', 0, NORMAL, 'Physical', 90, dict(pm, contact=1), pp=10),      # data/moves.ts:18468-18483
            row('falseswipe', 40, NORMAL, 'Physical', 100, dict(pm, contact=1), pp=40),   # data/moves.ts:5145-5161
            row('protect', 0, NORMAL, 'Status', True, {}, priority=3),
            row('endure', 0, NORMAL, 'Status', True, {}, priority=3),
            row('counter', 0, FIGHTING, 'Physical', 100, dict(pm, contact=1), priority=-5),
            row('psywave', 0, PSYCHIC, 'Special', 80, pm, pp=15)]                         # W03b's (not W03's)
    chart = np.ones((17, 17))   # [attacking type - 1][defending type - 1]
    chart[NORMAL - 1, GHOST - 1] = 0;chart[FIGHTING - 1, GHOST - 1] = 0
    return {'vocabulary': dict(moves=TRANSITION_MOVES, abilities=T_ABILITIES, items=['_none', 'leftovers'],
                               species=['_none', 'a', 'b', 'c', 'd', 'e', 'f'], types=TYPES), 'moves': rows,
            'type_chart': chart.tolist()}


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TableRowTests(unittest.TestCase):
    """MoveTable.formula_moves, built by tables_from_metadata, against the simulator literals above."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import transition
        cls.transition = transition
        cls.table = transition.tables_from_metadata(transition_metadata())

    def test_the_move_table_carries_the_formula_rows(self):
        # Fixed positions (formula_moves at 35 between ohko and side_conditions); the later declared suffix (W13, W15)
        # is checked separately and exactly.
        fields = self.transition.MoveTable._fields
        self.assertEqual(fields[34:37], ('ohko', 'formula_moves', 'side_conditions'))
        # Gen 3 batch W05 (wave-2 refit, design ruling Q8): the wave-1 suffix stays at 37-38 (frozen prefix); W05's
        # multihit 39 and held_extra 40, then W06's locked_moves 41, are declared separately and exactly.
        self.assertEqual(fields[37:39], ('residual_volatiles', 'random_power'))
        # Rage / Leppa batch: power_markers 41, berries 42. Wave 3: future_attack 43 (W08), gated_moves 44 (W12).
        # Wave 4: stockpile 45 (W16). Wave 5: locked_moves 46 (W06). Wave 6: two_turn 47, move_targets 48 (W07).
        # Wave 7: restrictions 49 (W10), markers 50 (W11). W17: special_damage 51. Wave 11: copy 52 (W26).
        # Wave 12: reflect_steal 53 (W27). Wave 13: callers 54 (W25).
        self.assertEqual(fields[39:], ('multihit', 'held_extra', 'power_markers', 'berries', 'future_attack', 'gated_moves',
                                       'stockpile', 'locked_moves', 'two_turn', 'move_targets', 'restrictions', 'markers',
                                       'special_damage', 'copy', 'reflect_steal', 'callers'))
        for name in ('formula_moves', 'side_conditions', 'residual_volatiles', 'random_power', 'multihit', 'held_extra',
                     'power_markers', 'berries', 'future_attack', 'gated_moves', 'stockpile', 'locked_moves',
                     'two_turn', 'move_targets', 'restrictions', 'markers', 'special_damage', 'copy',
                     'reflect_steal', 'callers'):
            self.assertIsNone(self.transition.MoveTable._field_defaults[name])
        f = self.table.formula_moves
        want = {'hp_scaled': {'eruption', 'waterspout'}, 'endeavor': {'endeavor'}, 'half_hp': {'superfang'},
                'false_swipe': {'falseswipe'},
                # The module's table keeps its Psywave row; only W03b's dispatch reads it (StepSourceTests).
                'psywave': {'psywave'}}
        for field, names in want.items():
            with self.subTest(field=field):
                self.assertEqual(np.asarray(getattr(f, field)).tolist(), [n in names for n in TRANSITION_MOVES])

    def test_kernel_columns_hold_the_members_literals(self):
        acc, power = np.asarray(self.table.accuracy), np.asarray(self.table.power)
        always = np.asarray(self.table.always_hit)
        for move in BATCH_MOVES:
            i = TRANSITION_MOVES.index(move)
            self.assertEqual(int(acc[i]), SIMULATOR[move]['accuracy']);self.assertFalse(bool(always[i]))
            self.assertEqual(int(power[i]), SIMULATOR[move]['basePower'])
            self.assertEqual(bool(np.asarray(self.table.effects.protectable)[i]), True)


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """The literals and the wired rows against the pinned simulator's Gen 3 data (gpu_engine/move_proof.load_facts)."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import move_proof
        cls.facts = move_proof.load_facts(shutil.which('node'), showdown_root())['moves']

    def test_literals_equal_the_simulator(self):
        for move, want in SIMULATOR.items():
            f = self.facts[move]
            for key, value in want.items():
                with self.subTest(move=move, key=key):
                    if key == 'contact':
                        self.assertEqual(bool(f['flags'].get('contact')), value)
                    else:
                        self.assertEqual(f[key], value)


class StepHarness:
    """step_with_chance on authored states (the harness of tests/test_gpu_engine_gen3_w02.py)."""
    @classmethod
    def setUpClass(cls):
        import jax
        from gpu_engine import mechanics, transition
        from gpu_engine.state import BattleState, empty_state
        cls.t, cls.m, cls.State, cls.empty = transition, mechanics, BattleState, staticmethod(empty_state)
        cls.table = transition.tables_from_metadata(transition_metadata())
        # staticmethod: a jitted function stored on the class binds like a method, so self.step(...) would pass self.
        cls.step = staticmethod(jax.jit(transition.step_with_chance))

    def build(self, lanes):
        import jax.numpy as j
        n = len(lanes)
        s = self.empty(n, seed=4303)
        s = s._replace(hp=j.full_like(s.hp, 320), max_hp=j.full_like(s.max_hp, 320),
            stats=j.full_like(s.stats, 200).at[..., 0].set(320).at[:, 0, :, 5].set(301),
            level=j.full_like(s.level, 100), types=s.types.at[..., 0].set(NORMAL), base_types=s.base_types.at[..., 0].set(NORMAL),
            species=j.broadcast_to(j.arange(1, 7, dtype=j.int32), (n, 2, 6)),
            moves=j.full_like(s.moves, SPLASH), pp=j.full_like(s.pp, 10), done=j.zeros(n, bool))
        arrays = {k: np.array(v) for k, v in s._asdict().items()}
        for lane, (move, edits) in enumerate(lanes):
            arrays['moves'][lane, 0, :, 0] = move
            for field, writes in edits.items():
                for index, value in writes:arrays[field][(lane,) + tuple(index)] = value
        arrays['base_types'] = arrays['types'].copy()
        return self.State(**{k: j.asarray(v, dtype=getattr(s, k).dtype) for k, v in arrays.items()})

    def chance(self, n, accuracy=0, crit=15, roll=15):
        """Side 0's accuracy roll per lane (an int or a per-lane list); no thaw/paralysis/self-hit; crit and damage roll as
        given (15 = no crit, maximum roll); every other column 0 (the W01 / W02 harness's values)."""
        import jax.numpy as j
        d = np.zeros((n, 2, 12), np.int32);d[:, :, 1:3] = 99;d[:, :, 4] = crit;d[:, :, 5] = roll
        d[:, 0, 6] = accuracy
        e = np.zeros((n, 2, 4), np.int32);e[:, :, 0] = 15
        z = j.zeros((n, 2), j.int32)
        return self.t.ChanceInputs(draws=j.asarray(d), phazing=z, secondary=j.full((n, 2), 99, j.int32), sleep_talk=z,
                                   entry_ties=z, initial_tie=j.zeros(n, j.int32), effect=j.asarray(e))

    def play(self, s, chance, table=None):
        import jax.numpy as j
        out = self.step(s, j.zeros((s.hp.shape[0], 2), j.int32), self.table if table is None else table, chance)
        self.assertFalse(bool(np.asarray(out.invalid_actions).any()), np.asarray(out.invalid_actions))
        return out.state

    def static_power(self, power):
        """The same table with Eruption's and Water Spout's metadata base power set to `power` and no formula rows: an
        ordinary move of that base power (the reference for the scaled power)."""
        p = self.table.power.at[ERUPTION].set(power).at[WATERSPOUT].set(power)
        return self.table._replace(power=p, formula_moves=None)

    @staticmethod
    def at(s, name, side, mon=0):
        return np.asarray(getattr(s, name))[:, side, mon]


def hp(user=None, target=None):
    writes = []
    if user is not None:writes.append(((0, 0), user))
    if target is not None:writes.append(((1, 0), target))
    return {'hp': writes}


def scaled(h, max_hp=320):
    """clampIntRange(150 * h / maxhp, 1) (data/moves.ts:4899, sim/battle-actions.ts:1679) on integers."""
    return max(1, SCALED_BASE * h // max_hp)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class HpScaledPowerTests(StepHarness, unittest.TestCase):
    def test_power_is_the_floored_scaled_base_power_with_a_minimum_of_one(self):
        """Eruption / Water Spout at user HP h (max 320) hit exactly like an ordinary move of base power
        max(1, floor(150 h / 320)): 320 -> 150, 319 -> 149 (149.53), 213 -> 99 (99.84), 1 -> 1 (0.47, the minimum),
        Water Spout 250 -> 117 (117.19), 64 -> 30 (exact); and with a Thick Fat target (BasePower chain after the callback,
        sim/battle-actions.ts:1676-1708) Eruption 160 -> 75 and 2 -> 1."""
        users = [320, 319, 213, 1, 250, 64, 160, 2]
        moves = [ERUPTION] * 4 + [WATERSPOUT] * 2 + [ERUPTION] * 2
        want = [150, 149, 99, 1, 117, 30, 75, 1]
        self.assertEqual([scaled(h) for h in users], want)
        lanes = [(mv, dict(hp(user=h), **({'ability': [((1, 0), THICKFAT)]} if i >= 6 else {})))
                 for i, (mv, h) in enumerate(zip(moves, users))]
        state, chance = self.build(lanes), self.chance(N)
        got = self.at(self.play(state, chance), 'hp', 1)
        # Lanes 0-5 have no Thick Fat: every scaled power hits. (Lane 7's base power 1 halved by Thick Fat may legitimately
        # deal nothing; the reference comparison below covers it either way.)
        self.assertTrue((got[:6] < 320).all(), got)
        self.assertLess(320 - got[3], 320 - got[0])   # base power 1 hits for less than 150
        for power in sorted(set(want)):
            reference = self.at(self.play(state, chance, self.static_power(power)), 'hp', 1)
            for lane in (i for i, w in enumerate(want) if w == power):
                with self.subTest(lane=lane, power=power):
                    self.assertEqual(got[lane], reference[lane])

    def test_power_reads_the_users_current_hp_at_execution(self):
        """Side 1 is faster and Tackles first, so Eruption reads the HP left after that hit (the callback runs at getDamage,
        data/moves.ts:4899), not the HP at the start of the turn."""
        starts = [320, 300, 200, 150, 100, 80, 60, 50]
        lanes = [(ERUPTION, {'hp': [((0, 0), h)], 'moves': [((1, 0, 0), TACKLE)], 'stats': [((1, 0, 5), 400)]})
                 for h in starts]
        state, chance = self.build(lanes), self.chance(N)
        out = self.play(state, chance)
        user = self.at(out, 'hp', 0)
        self.assertTrue((user < np.asarray(starts)).all() and (user > 0).all(), user)
        want = [scaled(int(h)) for h in user]
        self.assertNotEqual(want, [scaled(h) for h in starts])
        got = self.at(out, 'hp', 1)
        for power in sorted(set(want)):
            reference = self.at(self.play(state, chance, self.static_power(power)), 'hp', 1)
            for lane in (i for i, w in enumerate(want) if w == power):
                with self.subTest(lane=lane, power=power):
                    self.assertEqual(got[lane], reference[lane])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class EndeavorTests(StepHarness, unittest.TestCase):
    def test_damage_try_failure_substitute_ghost_and_protect(self):
        """0 user 100 vs 320: deals 220, the target keeps 100 (data/moves.ts:4795); 1 equal HP and 2 user above the target
        fail at Try (data/mods/gen4/moves.ts:424); 3 user at 1 HP brings the target to 1; 4 a Ghost is immune
        (sim/battle-actions.ts:1660-1662); 5 behind an 80-HP Substitute the 220 is capped at 80 (the Substitute breaks, the
        holder keeps 320) and 6 with the user at 300 it is 20 (computed from the Pokemon's 320, not the Substitute's 80,
        data/mods/gen4/moves.ts:1313-1322); 7 Protect blocks. PP is paid in every lane, the failures included (PP is
        deducted before useMove, sim/battle-actions.ts:328-349)."""
        sub = {'substitute_hp': [((1, 0), 80)]}
        lanes = [(ENDEAVOR, hp(100, 320)), (ENDEAVOR, hp(320, 320)), (ENDEAVOR, hp(320, 100)), (ENDEAVOR, hp(1, 320)),
                 (ENDEAVOR, dict(hp(100, 320), types=[((1, 0, 0), GHOST)])), (ENDEAVOR, dict(hp(100, 320), **sub)),
                 (ENDEAVOR, dict(hp(300, 320), **sub)), (ENDEAVOR, dict(hp(100, 320), moves=[((1, 0, 0), PROTECT)]))]
        s = self.play(self.build(lanes), self.chance(N, accuracy=0))
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [100, 320, 100, 1, 320, 320, 320, 320])
        self.assertEqual(self.at(s, 'substitute_hp', 1).tolist(), [0, 0, 0, 0, 0, 0, 60, 0])
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [100, 320, 320, 1, 100, 100, 300, 100])
        self.assertEqual(np.asarray(s.pp)[:, 0, 0, 0].tolist(), [9] * N)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SuperFangTests(StepHarness, unittest.TestCase):
    def test_halving_minimum_one_and_substitute(self):
        """max(1, floor(target hp / 2)) (data/moves.ts:18473): 0 320 -> 160; 1 101 -> 51 (50 dealt); 2 1 -> 0 (the minimum
        1 faints it); 3 2 -> 1; 4 a Ghost is immune; 5-7 behind an 80-HP Substitute the damage is computed from the
        Pokemon's HP and capped at the Substitute's: 160 breaks it, 50 leaves 30, 1 (from a 1-HP holder) leaves 79."""
        sub = {'substitute_hp': [((1, 0), 80)]}
        lanes = [(SUPERFANG, hp(target=320)), (SUPERFANG, hp(target=101)), (SUPERFANG, hp(target=1)),
                 (SUPERFANG, hp(target=2)), (SUPERFANG, {'types': [((1, 0, 0), GHOST)]}),
                 (SUPERFANG, dict(hp(target=320), **sub)), (SUPERFANG, dict(hp(target=101), **sub)),
                 (SUPERFANG, dict(hp(target=1), **sub))]
        s = self.play(self.build(lanes), self.chance(N, accuracy=0))
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [160, 51, 0, 1, 320, 320, 101, 1])
        self.assertEqual(self.at(s, 'substitute_hp', 1).tolist(), [0, 0, 0, 0, 0, 0, 30, 79])

    def test_wonder_guard_ghost_protect_and_miss(self):
        """0 Super Fang and 1 Endeavor into a non-Ghost Wonder Guard holder are blocked (gen4 wonderguard onTryHit: a typed
        non-Status move that is not super-effective; combat.wonder_guard_blocks); 2 Super Fang into Protect; 3 Super Fang
        and 4 Endeavor into a Ghost; 5 Super Fang misses at roll 95 (accuracy 90, data/moves.ts:18470); 6 a failed
        Endeavor into a Ghost (Try precedes the immunity); 7 Tackle into Wonder Guard (control)."""
        wg = {'ability': [((1, 0), WONDERGUARD)]}
        ghost = {'types': [((1, 0, 0), GHOST)]}
        lanes = [(SUPERFANG, wg), (ENDEAVOR, dict(hp(user=100), **wg)), (SUPERFANG, {'moves': [((1, 0, 0), PROTECT)]}),
                 (SUPERFANG, ghost), (ENDEAVOR, dict(hp(user=100), **ghost)), (SUPERFANG, {}),
                 (ENDEAVOR, dict(hp(320, 100), **ghost)), (TACKLE, wg)]
        s = self.play(self.build(lanes), self.chance(N, accuracy=[0, 0, 0, 0, 0, 95, 0, 0]))
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320, 320, 320, 320, 320, 320, 100, 320])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class FalseSwipeTests(StepHarness, unittest.TestCase):
    def test_one_hp_endure_and_substitute(self):
        """0 a lethal hit leaves 1 HP (data/moves.ts:5156); 1 a 1-HP target takes 0; 2 a non-lethal hit is ordinary damage;
        3 Endure first (-10) leaves 1 HP as well; 4 a 30-HP Substitute on a 10-HP holder breaks (no Damage event on a
        Substitute, so no hp - 1 cap there: the Substitute does not stop at 9 lost); 5 a Ghost is immune; 6 Tackle KOs the
        10-HP target (control); 7 Endure at 1 HP keeps 1."""
        endure = {'moves': [((1, 0, 0), ENDURE)]}
        lanes = [(FALSESWIPE, hp(target=10)), (FALSESWIPE, hp(target=1)), (FALSESWIPE, {}),
                 (FALSESWIPE, dict(hp(target=10), **endure)),
                 (FALSESWIPE, dict(hp(target=10), substitute_hp=[((1, 0), 30)])),
                 (FALSESWIPE, dict(hp(target=10), types=[((1, 0, 0), GHOST)])), (TACKLE, hp(target=10)),
                 (FALSESWIPE, dict(hp(target=1), **endure))]
        s = self.play(self.build(lanes), self.chance(N, accuracy=0))
        target = self.at(s, 'hp', 1)
        self.assertEqual(target[[0, 1, 3, 4, 5, 6, 7]].tolist(), [1, 1, 1, 10, 10, 0, 1])
        self.assertTrue(1 < target[2] < 320, target[2])
        self.assertEqual(self.at(s, 'substitute_hp', 1)[4], 0)

    def test_a_zero_relay_records_nothing_for_counter(self):
        """Side 1 answers with Counter (priority -5). 0 False Swipe into a 1-HP target: the 0 relay stops the Damage event
        before Counter's -101 handler (sim/battle.ts:929-937, data/mods/gen3/moves.ts:172-173), so Counter fails and the
        user keeps 320; 1 into a 10-HP target: 9 recorded, Counter deals 18; 2 into a Substitute: no record, Counter fails;
        3 Tackle (control): Counter hits back."""
        counter = {'moves': [((1, 0, 0), COUNTER)]}
        lanes = [(FALSESWIPE, dict(hp(target=1), **counter)), (FALSESWIPE, dict(hp(target=10), **counter)),
                 (FALSESWIPE, dict(counter, substitute_hp=[((1, 0), 30)])), (TACKLE, counter)] + [(SPLASH, {})] * 4
        s = self.play(self.build(lanes), self.chance(N, accuracy=0))
        user = self.at(s, 'hp', 0)
        self.assertEqual(user[:3].tolist(), [320, 302, 320])
        self.assertLess(user[3], 320)
        self.assertEqual(self.at(s, 'hp', 1)[:2].tolist(), [1, 1])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class UnchangedTests(StepHarness, unittest.TestCase):
    def test_psywave_is_dispatched_exactly_as_w03b_adds_it(self):
        """W03 (historical scope) did not wire Psywave's basePower-0 row. W03b's exact addition: at level 100 a hit removes
        r = 50 + v % 101 from the side's random_power draw v (data/moves.ts:14301-14303; v 0, 50, 100, 57 -> 50, 100,
        150, 107), at least 1 (a 1-HP target faints), the same at every crit and damage-roll column (no crit, no ordinary
        roll), and a miss at accuracy roll 99 (accuracy 80) deals nothing."""
        import jax.numpy as j
        lanes = [(PSYWAVE, {})] * 4 + [(PSYWAVE, {'hp': [((1, 0), 1)]})] * 4
        power = np.zeros((N, 2), np.int32);power[:, 0] = [0, 50, 100, 57] * 2
        for crit, roll in ((15, 0), (15, 15), (0, 15)):
            with self.subTest(crit=crit, roll=roll):
                chance = self.chance(N, accuracy=0, crit=crit, roll=roll)._replace(random_power=j.asarray(power))
                s = self.play(self.build(lanes), chance)
                self.assertEqual(self.at(s, 'hp', 1).tolist(), [270, 220, 170, 213] + [0] * 4)
        chance = self.chance(N, accuracy=99)._replace(random_power=j.asarray(power))
        s = self.play(self.build(lanes), chance)
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320] * 4 + [1] * 4)
        self.assertEqual(self.t.ChanceInputs._fields.count('random_power'), 1)
        # random_power at its fixed position CI 8 (None default); the later declared suffix (W13's residual_ties at
        # CI 9, None default) separately and exactly.
        self.assertEqual(self.t.ChanceInputs._fields[8], 'random_power')
        self.assertIsNone(self.t.ChanceInputs._field_defaults['random_power'])
        # Gen 3 batch W05 (wave-2 refit, design ruling Q8): W13's residual_ties stays at CI 9 (frozen prefix); W05's
        # multihit at CI 10 and W27's bounce_accuracy at CI 11 (None defaults) are declared separately and exactly.
        self.assertEqual(self.t.ChanceInputs._fields[9:10], ('residual_ties',))
        self.assertIsNone(self.t.ChanceInputs._field_defaults['residual_ties'])
        self.assertEqual(self.t.ChanceInputs._fields[10:],
                         ('multihit', 'delayed_accuracy', 'lock_fatigue', 'item_pick', 'quick_claw', 'held_extra',
                          'crit_third', 'conversion_type', 'bounce_accuracy', 'caller_pick', 'metronome'))
        for name in ('multihit', 'delayed_accuracy', 'lock_fatigue', 'item_pick', 'quick_claw', 'held_extra',
                     'crit_third', 'conversion_type', 'bounce_accuracy', 'caller_pick', 'metronome'):
            self.assertIsNone(self.t.ChanceInputs._field_defaults[name])

    def test_ordinary_moves_are_unchanged_by_the_wiring(self):
        """Without formula rows in the lanes the step is bitwise the same with and without MoveTable.formula_moves: Tackle
        into a plain foe, into Endure at 10 HP, into Wonder Guard, into a Substitute, into Protect, a Counter answer, a
        1-HP foe, and Splash."""
        lanes = [(TACKLE, {}), (TACKLE, dict(hp(target=10), moves=[((1, 0, 0), ENDURE)])),
                 (TACKLE, {'ability': [((1, 0), WONDERGUARD)]}), (TACKLE, {'substitute_hp': [((1, 0), 30)]}),
                 (TACKLE, {'moves': [((1, 0, 0), PROTECT)]}), (TACKLE, {'moves': [((1, 0, 0), COUNTER)]}),
                 (TACKLE, hp(target=1)), (SPLASH, {})]
        state, chance = self.build(lanes), self.chance(N, accuracy=[0, 0, 0, 60, 0, 0, 0, 0], crit=0, roll=3)
        a, b = self.play(state, chance), self.play(state, chance, self.table._replace(formula_moves=None))
        for field in a._fields:
            with self.subTest(field=field):
                np.testing.assert_array_equal(np.asarray(getattr(a, field)), np.asarray(getattr(b, field)))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ChanceDeclarationTests(StepHarness, unittest.TestCase):
    """The draws each member reads, against the planners' declarations (chance_consumers / phase_d_chance): Endeavor and
    Super Fang read draws[s][6] only (no crit draws[s][4], no damage roll draws[s][5]: sim/battle-actions.ts:1665), a
    failed Endeavor reads nothing (Try, data/mods/gen3/scripts.ts:302-304); Eruption, Water Spout and False Swipe read all
    three like any ordinary hit."""

    def sweep(self, move, edits):
        """One lane per roll 0..99; returns the target's HP after the step, per roll."""
        s = self.play(self.build([(move, edits)] * 100), self.chance(100, accuracy=list(range(100))))
        return self.at(s, 'hp', 1)

    def declared(self, move, evasion=0):
        """The threshold the planners declare for this move (their ordinary loop: mechanics.accuracy_count of the kernel
        accuracy at the reachable stages; no Hustle, Compound Eyes or Sand Veil here)."""
        return self.m.accuracy_count(int(np.asarray(self.table.accuracy)[move]), 0, evasion)

    def test_accuracy_partitions_at_the_declared_threshold_and_a_failed_endeavor_reads_none(self):
        evade = {'boosts': [((1, 0, 6), 1)]}
        threshold = self.declared(SUPERFANG)
        self.assertEqual((self.sweep(SUPERFANG, {}) < 320).tolist(), [r < threshold for r in range(100)])
        threshold = self.declared(ENDEAVOR, evasion=1)
        self.assertLess(threshold, 100)
        self.assertEqual((self.sweep(ENDEAVOR, dict(hp(100, 320), **evade)) < 320).tolist(),
                         [r < threshold for r in range(100)])
        # The same evasion, but the user's HP is at least the target's: the Try fails before the roll, at every roll.
        self.assertEqual(self.sweep(ENDEAVOR, dict(hp(320, 100), **evade)).tolist(), [100] * 100)

    def test_endeavor_and_super_fang_read_neither_the_crit_nor_the_damage_roll(self):
        """The same Endeavor / Super Fang lanes under different crit and damage-roll columns give bitwise the same state.

        The one exception is residual_draws: a KO pauses the turn for the forced switch, and on exactly those lanes the
        step saves the turn's INPUT draws verbatim, zero on every other lane (the lesson of W02: see
        tests/test_gpu_engine_gen3_w02.py's matching test). That saved copy differs across the sweeps because the inputs
        differ, not because the move read them, so it is checked against the inputs instead of bitwise across sweeps."""
        sub = {'substitute_hp': [((1, 0), 80)]}
        lanes = [(ENDEAVOR, hp(100, 320)), (ENDEAVOR, hp(320, 100)), (SUPERFANG, {}), (SUPERFANG, hp(target=1)),
                 (SUPERFANG, sub), (ENDEAVOR, dict(hp(100, 320), types=[((1, 0, 0), GHOST)])),
                 (SUPERFANG, hp(target=101)), (ENDEAVOR, dict(hp(300, 320), **sub))]
        state = self.build(lanes)
        base_chance = self.chance(N, accuracy=0, crit=15, roll=15)
        base = self.play(state, base_chance)
        paused = np.asarray(base.pending_residual)
        self.assertEqual(paused.tolist(), [False, False, False, True, False, False, False, False])
        self.assertEqual(self.at(base, 'hp', 1).tolist(), [100, 100, 160, 0, 320, 320, 51, 320])
        unread = np.ones(12, bool);unread[[4, 5]] = False
        for crit, roll in ((0, 0), (0, 15), (15, 0), (7, 9)):
            chance = self.chance(N, accuracy=0, crit=crit, roll=roll)
            other = self.play(state, chance)
            for field in base._fields:
                if field == 'residual_draws':
                    continue
                with self.subTest(crit=crit, roll=roll, field=field):
                    np.testing.assert_array_equal(np.asarray(getattr(base, field)), np.asarray(getattr(other, field)))
            for out, inputs in ((base, base_chance), (other, chance)):
                with self.subTest(crit=crit, roll=roll, field='residual_draws.saved_inputs'):
                    np.testing.assert_array_equal(np.asarray(out.residual_draws),
                                                  np.where(paused[:, None, None], np.asarray(inputs.draws), 0))
            with self.subTest(crit=crit, roll=roll, field='residual_draws.across_sweeps'):
                b, o = np.asarray(base.residual_draws), np.asarray(other.residual_draws)
                np.testing.assert_array_equal(b[:, :, unread], o[:, :, unread])
                np.testing.assert_array_equal(b[~paused], o[~paused])

    def test_eruption_water_spout_and_false_swipe_read_the_crit_and_the_damage_roll(self):
        """Ordinary crit and damage rolls (the ruling's table): the minimum roll (85) and a crit each change the damage."""
        lanes = [(ERUPTION, {}), (WATERSPOUT, {}), (FALSESWIPE, {}), (ERUPTION, hp(user=160))] * 2
        state = self.build(lanes)
        top = self.at(self.play(state, self.chance(N, crit=15, roll=15)), 'hp', 1)
        low = self.at(self.play(state, self.chance(N, crit=15, roll=0)), 'hp', 1)
        crit = self.at(self.play(state, self.chance(N, crit=0, roll=15)), 'hp', 1)
        self.assertTrue((low > top).all(), (low, top))
        self.assertTrue((crit < top).all(), (crit, top))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class FormulaPlannerTests(unittest.TestCase):
    """The W03 crit / damage-roll / accuracy declarations through the real planners: chance_consumers.plan_for_state and
    phase_d_chance.plan_for_state, called as tests/test_gpu_engine_gen3_w02.py's OhkoPlannerTests call them (the authored
    native input from the FAKE module of tests/test_gpu_engine_future_state.py, the host kernel table of
    tests/test_gpu_engine_chance_consumers.py, here with the real formula_moves.from_metadata rows and the members'
    kernel accuracy and base power columns from SIMULATOR).

    Simulator: Endeavor and Super Fang return from getDamage's damageCallback (sim/battle-actions.ts:1665), before the
    crit roll (:1682-1701) and the damage roll, so no draws[s][4] or draws[s][5] coordinate is required; Super Fang
    still rolls accuracy 90 (data/moves.ts:18470; data/mods/gen3/scripts.ts:386). Eruption / Water Spout (power at least
    1 at every HP, sim/battle-actions.ts:1679) and False Swipe (basePower 40) take the ordinary crit and damage rolls.
    Side 0 uses the member from slot 0; side 1 uses its fixture Splash slot (always hits, 0 power), which declares
    nothing of its own on draws.1.4 / draws.1.5.

    The planners refuse (CONSUMER_SOURCE_DRIFT / CONSUMER_DOMAIN_DRIFT) until the runner refreshes the source pins with
    formula_moves.py enrolled in DOMAIN_MODULES (its seed pin is '0')."""
    @classmethod
    def setUpClass(cls):
        from functools import partial
        from gpu_engine import chance_consumers, formula_moves, future_state, mechanics, phase_d_chance
        from test_gpu_engine_chance_consumers import fixture, table
        from test_gpu_engine_future_state import FAKE
        cls.planners = (chance_consumers, phase_d_chance)
        cls.formula, cls.mapping, cls.m = formula_moves, future_state, mechanics
        cls.fixture, cls.table = staticmethod(fixture), staticmethod(table)
        cls.construct = staticmethod(partial(future_state.native_input_from_jax, module=FAKE))

    def plan(self, planner, move, *, wired=True, power=None):
        """Side 0 uses `move` from slot 0; side 1 its fixture Splash slot. wired=False drops the formula rows from the host
        table (what the planners saw before W03); `power` overrides members' host base power column (a counterfactual
        table: the formula rows, not the static power, must decide the declaration)."""
        from unittest.mock import patch
        data, meta = self.fixture()
        names = meta['vocabulary']['moves']
        for member in BATCH_MOVES:
            self.assertNotIn(member, names)
        names += list(BATCH_MOVES)
        data['moves'][0][0][0] = names.index(move)
        slots = [names[m] for m in data['moves'][1][0]]
        self.assertEqual(slots.count('splash'), 1, slots)
        actions = (0, slots.index('splash'))
        t = self.table(meta)
        for member in BATCH_MOVES:
            t['accuracy'][names.index(member)] = SIMULATOR[member]['accuracy']
            t['power'][names.index(member)] = SIMULATOR[member]['basePower']
        for member, value in (power or {}).items():
            t['power'][names.index(member)] = value
        if wired:
            real = self.formula.from_metadata({'vocabulary': dict(moves=names)})
            t['formula_moves'] = {field: np.asarray(getattr(real, field)).tolist() for field in real._fields}
            self.assertEqual([n for n, flag in zip(names, t['formula_moves']['endeavor']) if flag], ['endeavor'])
            self.assertEqual([n for n, flag in zip(names, t['formula_moves']['half_hp']) if flag], ['superfang'])
            self.assertEqual([n for n, flag in zip(names, t['formula_moves']['hp_scaled']) if flag], ['eruption', 'waterspout'])
        with patch.object(self.mapping, 'native_input_from_jax', side_effect=self.construct):
            plan = planner.plan_for_state(data, None, actions, t, meta, cap=100_000_000)
        self.assertIsInstance(plan, planner.ConsumerPlan, getattr(plan, 'gaps', plan))
        return plan

    @staticmethod
    def declared(plan):
        return {axis.coordinate for axis in plan.axes if axis.observations}

    @staticmethod
    def arguments(plan, coordinate):
        return {o.argument for o in next(axis.observations for axis in plan.axes if axis.coordinate == coordinate)}

    def test_consumer_text_names_the_formula_reads(self):
        for planner in self.planners:
            for s in range(2):
                for c in (4, 5, 6):
                    self.assertIn('formula_moves', planner.CONSUMERS[f'draws.{s}.{c}'][0])

    def test_endeavor_and_super_fang_declare_no_crit_or_damage_roll(self):
        from fractions import Fraction
        for planner in self.planners:
            for move in ('endeavor', 'superfang'):
                with self.subTest(planner=planner.__name__, move=move):
                    declared = self.declared(self.plan(planner, move))
                    for coordinate in ('draws.0.4', 'draws.0.5', 'draws.1.4', 'draws.1.5'):
                        self.assertNotIn(coordinate, declared)
            with self.subTest(planner=planner.__name__, move='superfang', coordinate='draws.0.6'):
                plan = self.plan(planner, 'superfang')
                self.assertIn('draws.0.6', self.declared(plan))
                self.assertIn(Fraction(self.m.accuracy_count(SIMULATOR['superfang']['accuracy'], 0, 0)),
                              self.arguments(plan, 'draws.0.6'))

    def test_scaled_power_and_false_swipe_declare_crit_and_damage_roll(self):
        from fractions import Fraction
        for planner in self.planners:
            for move in ('eruption', 'waterspout', 'falseswipe'):
                with self.subTest(planner=planner.__name__, move=move):
                    plan = self.plan(planner, move)
                    self.assertLessEqual({'draws.0.4', 'draws.0.5'}, self.declared(plan))
                    self.assertEqual(self.arguments(plan, 'draws.0.4'), {Fraction(1), Fraction(2)})
                    for coordinate in ('draws.1.4', 'draws.1.5'):
                        self.assertNotIn(coordinate, self.declared(plan))

    def test_the_formula_rows_decide_the_declaration(self):
        """Counterfactual host tables isolate the rows: an Eruption / Water Spout whose static power column were 0 still
        declares the crit and damage roll with the rows (hp_scaled) and not without them; an Endeavor / Super Fang whose
        static power column were 1 declares neither with the rows (_formula_fixed) and both without them."""
        for planner in self.planners:
            for move in ('eruption', 'waterspout'):
                with self.subTest(planner=planner.__name__, move=move):
                    zero = {move: 0}
                    self.assertLessEqual({'draws.0.4', 'draws.0.5'}, self.declared(self.plan(planner, move, power=zero)))
                    unwired = self.declared(self.plan(planner, move, wired=False, power=zero))
                    self.assertNotIn('draws.0.4', unwired);self.assertNotIn('draws.0.5', unwired)
            for move in ('endeavor', 'superfang'):
                with self.subTest(planner=planner.__name__, move=move):
                    one = {move: 1}
                    wired = self.declared(self.plan(planner, move, power=one))
                    self.assertNotIn('draws.0.4', wired);self.assertNotIn('draws.0.5', wired)
                    self.assertLessEqual({'draws.0.4', 'draws.0.5'},
                                         self.declared(self.plan(planner, move, wired=False, power=one)))

    def test_damaging_control_declares_crit_damage_roll_and_accuracy(self):
        """Tackle from the same roots declares draws.0.4, draws.0.5 and draws.0.6, so the absences above are properties of
        the formula rows, not of the fixture."""
        for planner in self.planners:
            with self.subTest(planner=planner.__name__):
                self.assertLessEqual({'draws.0.4', 'draws.0.5', 'draws.0.6'}, self.declared(self.plan(planner, 'tackle')))


if __name__ == '__main__':
    unittest.main()
