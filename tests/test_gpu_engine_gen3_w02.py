"""Gen 3 batch W02 (M02 wire): Fissure, Guillotine, Horn Drill, Sheer Cold and Sturdy through the real step.

Engine changes under test (the module gpu_engine/ohko.py is batch M02-mod's, tested in tests/test_gpu_engine_gen3_ohko.py):
- gpu_engine/transition.py: MoveTable.ohko (appended, default None) built by tables_from_metadata; in the step, the OHKO
  accuracy (30 + level difference, level failure before the roll) replaces the ordinary accuracy result, the OHKO move
  never crits, its damage is the target's current HP (0 on an immunity), and Sturdy removes the hit after accuracy and
  Protect;
- gpu_engine/chance_consumers.py and gpu_engine/phase_d_chance.py: the accuracy coordinate draws[s][6] declares an OHKO
  move's thresholds 30 + user level - target level for every reachable pair that passes the level rule, and nothing for
  a pair that fails it; OHKO moves (basePower 0) declare no crit or damage-roll coordinate.

Simulator (Showdown 24c80eef, Gen 3 view):
- accuracy data/mods/gen3/scripts.ts:368-377 (30 + level difference; `-immune|[ohko]` and return before the roll when the
  user is the lower level), roll :386 randomChance(accuracy, 100), TryHit (Protect, Sturdy) only after a passed roll
  :390-397, natural immunity reported after TryHit :398-404;
- damage sim/battle-actions.ts:1664 (Gen 3: target.hp; after the immunity check :1660-1662, before any crit roll);
- Sturdy data/abilities.ts:4683-4689 onTryHit, onDamage removed by data/mods/gen4/abilities.ts:493-497;
- Sheer Cold data/mods/gen6/moves.ts:109-112 `ohko: true` (no Ice-type immunity in Gen 3).

Checks:
- the ported fragment gpu_engine/ported/m02.json (and that it retires B00's Sturdy conditional);
- table rows: MoveTable.ohko from tables_from_metadata against literals with the simulator file:line;
- behaviour: jitted step_with_chance on authored 8-lane states (the W01 / R2 harness), side 0 (faster) uses its slot-0
  move, side 1 Splash;
- chance: the step's outcome partitions draws[s][6] exactly at the thresholds the planners declare and reads neither the
  crit nor the damage-roll column for an OHKO move;
- planners: chance_consumers.plan_for_state and phase_d_chance.plan_for_state declare draws.0.6 < 30 + level difference
  (equal levels, level advantage), nothing for a lower-level user, and no crit or damage-roll coordinate;
- device public: through transition.step_with_public (eager), a passed OHKO roll into a Sturdy holder reveals Sturdy; a
  failed roll, a lower-level user and a Protect do not; Endure leaves the OHKO target at 1 HP.
"""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
TEST = 'tests/test_gpu_engine_gen3_w02.py'
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
NORMAL, ICE, GROUND, FLYING, GHOST = 1, 6, 9, 10, 14

BATCH_MOVES = ('fissure', 'guillotine', 'horndrill', 'sheercold')
# The Gen 3 view of each member (the literals the rows and the step use).
SIMULATOR = {
    # data/moves.ts:5519-5534: accuracy 30 (:5521), basePower 0 (:5522), Physical (:5523), pp 5 (:5525),
    # flags protect/mirror/nonsky/metronome (:5527, no contact), ohko true (:5528), Ground (:5530). No gen3-gen8 entry.
    'fissure': dict(ohko=True, accuracy=30, basePower=0, type='Ground', target='normal', pp=5, contact=False),
    # data/moves.ts:8007-8022: accuracy 30 (:8009), flags contact (:8015), ohko true (:8016), Normal (:8018).
    'guillotine': dict(ohko=True, accuracy=30, basePower=0, type='Normal', target='normal', pp=5, contact=True),
    # data/moves.ts:8985-9000: accuracy 30 (:8987), flags contact (:8993), ohko true (:8994), Normal (:8996).
    'horndrill': dict(ohko=True, accuracy=30, basePower=0, type='Normal', target='normal', pp=5, contact=True),
    # data/moves.ts:16202-16217: accuracy 30 (:16204), Special (:16206), ohko 'Ice' (:16211), Ice (:16213);
    # data/mods/gen6/moves.ts:109-112 `ohko: true` (Gen 3 inherits it).
    'sheercold': dict(ohko=True, accuracy=30, basePower=0, type='Ice', target='normal', pp=5, contact=False),
}
BASE_ACCURACY = 30   # data/mods/gen3/scripts.ts:370
RETIRES = ['B00:sturdy']
CONDITIONAL_WITH = {'moves': ['lockon', 'mindreader', 'fly', 'dig', 'dive', 'bounce']}


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


def fragment_doc(name):
    return json.loads((ROOT / 'gpu_engine' / 'ported' / name).read_text(encoding='utf-8'))


class FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m02.json in the plan's pokezero.ported.fragment.v1 format (no JAX needed)."""
    @classmethod
    def setUpClass(cls):
        cls.doc = fragment_doc('m02.json')

    def test_schema_members_and_retires(self):
        d = self.doc
        self.assertEqual(d['schema'], 'pokezero.ported.fragment.v1')
        self.assertEqual(d['batch'], 'W02')
        self.assertEqual({e['id']: (e['family'], e['source']) for e in d['moves']},
                         {'fissure': ('D08', 'data/moves.ts:5519'), 'guillotine': ('D08', 'data/moves.ts:8007'),
                          'horndrill': ('D08', 'data/moves.ts:8985'),
                          'sheercold': ('D08', 'data/mods/gen6/moves.ts:109')})
        self.assertEqual([(e['id'], e['source']) for e in d['abilities']],
                         [('sturdy', 'data/mods/gen4/abilities.ts:493')])
        for e in d['moves'] + d['abilities']:
            self.assertEqual(e['test'], TEST)
        self.assertEqual((d['items'], d['noop']), ([], {'moves': [], 'abilities': [], 'items': []}))
        self.assertEqual(d['retires'], RETIRES)
        self.assertEqual({c['id']: (c['kind'], c['invalid_with']) for c in d['conditional']},
                         {m: ('move', CONDITIONAL_WITH) for m in BATCH_MOVES})

    def test_with_b00_sturdy_is_unconditional_and_lock_on_still_refuses(self):
        from gpu_engine import ported
        docs = [(n, fragment_doc(n)) for n in ('b00_baseline.json', 'm02.json')]
        plist, before = ported.build(docs), ported.build(docs[:1])
        self.assertEqual(set(plist.retired), {('B00', 'sturdy')})
        self.assertIn(('B00', 'sturdy'), {(r.batch, r.id) for r in before.rules})
        self.assertLessEqual(set(BATCH_MOVES), plist.moves)
        self.assertIn('sturdy', plist.abilities)
        vocabulary = dict(moves=['_none', *BATCH_MOVES, 'lockon', 'tackle'], abilities=['_none', 'sturdy'],
                          items=['_none'], species=['_none', 'a'], types=TYPES)
        mv = vocabulary['moves'].index

        def member(team, slot, moves=(), ability=0):
            ids = tuple(mv(x) for x in moves) + (0,) * (4 - len(moves))
            return ported.Member(team, slot, 1, (1, 0), ids, 0, ability)
        pool = [member(0, 0, BATCH_MOVES), member(1, 0, ability=1)]
        self.assertEqual(ported.unported(pool, vocabulary, ported=plist), ())
        self.assertIn(ported.Finding(1, 0, 'ability', 'sturdy', 'B00:sturdy:invalid_with:move:fissure'),
                      ported.unported(pool, vocabulary, ported=before))
        found = ported.unported([member(0, 0, ('horndrill',)), member(1, 0, ('lockon',))], vocabulary, ported=plist)
        self.assertIn(ported.Finding(0, 0, 'move', 'horndrill', 'W02:horndrill:invalid_with:move:lockon'), found)


TRANSITION_MOVES = ['_none', 'struggle', 'splash', 'tackle', 'fissure', 'guillotine', 'horndrill', 'sheercold']
STRUGGLE, SPLASH, TACKLE, FISSURE, GUILLOTINE, HORNDRILL, SHEERCOLD = range(1, 8)
T_ABILITIES = ['_none', 'sturdy', 'levitate', 'wonderguard']
STURDY, LEVITATE, WONDERGUARD = 1, 2, 3
N = 8


def transition_metadata():
    def row(name, power, typ, category, accuracy, flags, priority=0, pp=10):
        return dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].title(), category=category, pp=pp,
                    accuracy=accuracy, priority=priority, flags=flags)
    pm = {'protect': 1, 'mirror': 1}
    # Gen 3 splits physical/special by type (generate_teams.cjs:79): Ground and Normal Physical, Ice Special.
    rows = [None, row('struggle', 50, NORMAL, 'Physical', True, {'contact': 1}), row('splash', 0, NORMAL, 'Status', True, {}),
            row('tackle', 35, NORMAL, 'Physical', 95, dict(pm, contact=1)),
            row('fissure', 0, GROUND, 'Physical', 30, dict(pm, nonsky=1), pp=5),       # data/moves.ts:5519-5534
            row('guillotine', 0, NORMAL, 'Physical', 30, dict(pm, contact=1), pp=5),   # data/moves.ts:8007-8022
            row('horndrill', 0, NORMAL, 'Physical', 30, dict(pm, contact=1), pp=5),    # data/moves.ts:8985-9000
            row('sheercold', 0, ICE, 'Special', 30, pm, pp=5)]                         # data/mods/gen6/moves.ts:109-112
    chart = np.ones((17, 17))   # [attacking type - 1][defending type - 1]
    chart[NORMAL - 1, GHOST - 1] = 0;chart[GROUND - 1, FLYING - 1] = 0
    return {'vocabulary': dict(moves=TRANSITION_MOVES, abilities=T_ABILITIES, items=['_none', 'leftovers'],
                               species=['_none', 'a', 'b', 'c', 'd', 'e', 'f'], types=TYPES), 'moves': rows,
            'type_chart': chart.tolist()}


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TableRowTests(unittest.TestCase):
    """MoveTable.ohko, built by tables_from_metadata, against the simulator literals above."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import transition
        cls.transition = transition
        cls.table = transition.tables_from_metadata(transition_metadata())

    def test_the_move_table_carries_the_ohko_rows(self):
        # Fixed positions (transition.MoveTable): ohko 34, formula_moves 35, side_conditions 36; then exactly the later
        # suffix the two wave-1 batches appended: residual_volatiles (W13) 37, random_power (W15) 38; then the wave-2 refit
        # (W05) appended multihit 39 and held_extra 40, the Rage / Leppa batch power_markers 41 and berries 42, wave 3
        # future_attack 43 (W08) and gated_moves 44 (W12), wave 4 stockpile 45 (W16), wave 5 locked_moves 46 (W06),
        # wave 6 two_turn 47 and move_targets 48 (W07), wave 7 restrictions 49 (W10) and markers 50 (W11), W17
        # special_damage 51, and wave 11 copy 52 (W26).
        fields = self.transition.MoveTable._fields
        self.assertEqual(fields[34:37], ('ohko', 'formula_moves', 'side_conditions'))
        self.assertEqual(fields[37:], ('residual_volatiles', 'random_power', 'multihit', 'held_extra',
                                       'power_markers', 'berries', 'future_attack', 'gated_moves', 'stockpile',
                                       'locked_moves', 'two_turn', 'move_targets', 'restrictions', 'markers',
                                       'special_damage', 'copy', 'reflect_steal', 'callers'))
        self.assertIsNone(self.transition.MoveTable._field_defaults['ohko'])
        rows = np.asarray(self.table.ohko.ohko)
        for i, move in enumerate(TRANSITION_MOVES):
            with self.subTest(move=move):
                self.assertEqual(bool(rows[i]), SIMULATOR.get(move, {}).get('ohko', False))
        self.assertEqual(np.asarray(self.table.ohko.sturdy).tolist(), [a == 'sturdy' for a in T_ABILITIES])

    def test_kernel_accuracy_column_holds_the_members_literal(self):
        acc = np.asarray(self.table.accuracy);always = np.asarray(self.table.always_hit)
        for move in BATCH_MOVES:
            i = TRANSITION_MOVES.index(move)
            self.assertEqual(int(acc[i]), SIMULATOR[move]['accuracy']);self.assertFalse(bool(always[i]))
            self.assertEqual(int(np.asarray(self.table.power)[i]), SIMULATOR[move]['basePower'])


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

    def test_the_wired_rows_are_exactly_the_gen3_ohko_moves(self):
        from gpu_engine import ohko
        names = ['_none', *sorted(self.facts)]
        table = ohko.from_metadata({'vocabulary': dict(moves=names, abilities=T_ABILITIES)})
        self.assertEqual({n for i, n in enumerate(names) if bool(np.asarray(table.ohko)[i])},
                         {n for n, f in self.facts.items() if f['ohko']})


class StepHarness:
    """step_with_chance on authored states (the harness of tests/test_gpu_engine_gen3_w01.py)."""
    @classmethod
    def setUpClass(cls):
        import jax
        from gpu_engine import transition
        from gpu_engine.state import BattleState, empty_state
        cls.t, cls.State, cls.empty = transition, BattleState, staticmethod(empty_state)
        cls.table = transition.tables_from_metadata(transition_metadata())
        # staticmethod: a jitted function stored on the class binds like a method, so self.step(...) would pass self.
        cls.step = staticmethod(jax.jit(transition.step_with_chance))

    def build(self, lanes):
        import jax.numpy as j
        n = len(lanes)
        s = self.empty(n, seed=4302)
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
        given (15 = no crit, maximum roll); every other column 0 (the W01 harness's values)."""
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

    @staticmethod
    def at(s, name, side, mon=0):
        return np.asarray(getattr(s, name))[:, side, mon]


def levels(user, target):
    return {'level': [((0, 0), user), ((1, 0), target)]}


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BehaviourTests(StepHarness, unittest.TestCase):
    def test_accuracy_level_rule_and_stages(self):
        """Horn Drill, data/mods/gen3/scripts.ts:368-386: 0 equal levels, roll 29 < 30 hits (the target faints from full
        HP); 1 roll 30 misses; 2 user 100 vs 90, roll 39 < 40 hits; 3 roll 40 misses; 4 user 90 vs 100 fails with roll 0
        (the level failure returns before the roll); 5 user accuracy +6 with roll 30 still misses and 6 target evasion
        +6 with roll 29 still hits (no stage applies); 7 Tackle control with roll 0 hits for ordinary damage."""
        lanes = [(HORNDRILL, {}), (HORNDRILL, {}), (HORNDRILL, levels(100, 90)), (HORNDRILL, levels(100, 90)),
                 (HORNDRILL, levels(90, 100)), (HORNDRILL, {'boosts': [((0, 0, 5), 6)]}),
                 (HORNDRILL, {'boosts': [((1, 0, 6), 6)]}), (TACKLE, {})]
        s = self.play(self.build(lanes), self.chance(N, accuracy=[29, 30, 39, 40, 0, 30, 29, 0]))
        hp = self.at(s, 'hp', 1)
        self.assertEqual(hp[:7].tolist(), [0, 320, 0, 320, 320, 320, 0])
        self.assertTrue(0 < hp[7] < 320)
        # The move was used in every lane, so its PP is paid, the level failure and the misses included.
        self.assertEqual(np.asarray(s.pp)[:, 0, 0, 0].tolist(), [9] * N)

    def test_immunity_sturdy_and_damage_equal_to_current_hp(self):
        """Roll 0 in every lane (the roll passes): 0 Horn Drill into a Ghost and 1 Fissure into a Flying foe do nothing (type
        immunity, battle-actions.ts:1660-1662); 2 Fissure into Levitate and 3 Horn Drill into Wonder Guard (gen4
        wonderguard onTryHit, not super-effective) do nothing; 4 Guillotine into Sturdy does nothing (data/abilities.ts:
        4684-4689); 5 Guillotine from a Sturdy user still KOs (only the target's ability blocks); 6 Sheer Cold KOs an Ice
        foe (no Gen 3 Ice immunity, data/mods/gen6/moves.ts:111); 7 Fissure on a foe at 150 HP deals exactly 150."""
        lanes = [(HORNDRILL, {'types': [((1, 0, 0), GHOST)]}), (FISSURE, {'types': [((1, 0, 0), FLYING)]}),
                 (FISSURE, {'ability': [((1, 0), LEVITATE)]}), (HORNDRILL, {'ability': [((1, 0), WONDERGUARD)]}),
                 (GUILLOTINE, {'ability': [((1, 0), STURDY)]}), (GUILLOTINE, {'ability': [((0, 0), STURDY)]}),
                 (SHEERCOLD, {'types': [((1, 0, 0), ICE)]}), (FISSURE, {'hp': [((1, 0), 150)]})]
        s = self.play(self.build(lanes), self.chance(N, accuracy=0))
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [320, 320, 320, 320, 320, 0, 0, 0])

    def test_substitute_takes_the_hit_capped_at_its_hp(self):
        """Through a Substitute the gen4 condition caps getDamage (= target HP) at the Substitute's HP
        (data/mods/gen4/moves.ts:1309-1340): 0 a Substitute of 80 breaks, the holder keeps 320; 1 a Substitute of 80 on a
        holder at 50 HP loses 50 (getDamage is the holder's HP) and keeps 30; 2 Sturdy behind a Substitute blocks first
        (TryHit precedes the Substitute); 3 a miss leaves the Substitute; 4-7 Splash controls."""
        lanes = [(HORNDRILL, {'substitute_hp': [((1, 0), 80)]}),
                 (HORNDRILL, {'substitute_hp': [((1, 0), 80)], 'hp': [((1, 0), 50)]}),
                 (HORNDRILL, {'substitute_hp': [((1, 0), 80)], 'ability': [((1, 0), STURDY)]}),
                 (HORNDRILL, {'substitute_hp': [((1, 0), 80)]})] + [(SPLASH, {})] * 4
        s = self.play(self.build(lanes), self.chance(N, accuracy=[0, 0, 0, 99, 0, 0, 0, 0]))
        self.assertEqual(self.at(s, 'substitute_hp', 1)[:4].tolist(), [0, 30, 80, 80])
        self.assertEqual(self.at(s, 'hp', 1)[:4].tolist(), [320, 50, 320, 320])

    def test_ordinary_moves_are_unchanged_by_the_wiring(self):
        """Without OHKO rows in the lanes the step is bitwise the same with and without MoveTable.ohko: Tackle into a plain
        foe, a Sturdy foe (Sturdy has no other Gen 3 effect), a Ghost (immune), with stages, and Splash."""
        lanes = [(TACKLE, {}), (TACKLE, {'ability': [((1, 0), STURDY)]}), (TACKLE, {'types': [((1, 0, 0), GHOST)]}),
                 (TACKLE, {'boosts': [((0, 0, 5), -6)]}), (TACKLE, levels(50, 100)), (TACKLE, {'hp': [((1, 0), 10)]}),
                 (SPLASH, {}), (SPLASH, {'ability': [((1, 0), STURDY)]})]
        state, chance = self.build(lanes), self.chance(N, accuracy=[0, 0, 0, 60, 0, 0, 0, 0], crit=0, roll=3)
        a, b = self.play(state, chance), self.play(state, chance, self.table._replace(ohko=None))
        for field in a._fields:
            with self.subTest(field=field):
                np.testing.assert_array_equal(np.asarray(getattr(a, field)), np.asarray(getattr(b, field)))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ChanceDeclarationTests(StepHarness, unittest.TestCase):
    """The draws an OHKO move consumes, against the planners' declarations (chance_consumers / phase_d_chance):
    draws[s][6] partitioned at exactly 30 + user level - target level for a pair that passes the level rule, no read of
    draws[s][6] for a pair that fails it (the simulator returns before randomChance, data/mods/gen3/scripts.ts:373-375),
    and no read of draws[s][4] (crit) or draws[s][5] (damage roll), as getDamage returns before them
    (sim/battle-actions.ts:1664). Sturdy reads no draw of its own; the simulator still rolls accuracy before TryHit
    (:386-391), which the planners declare for the pair like any other (Sturdy does not change the threshold)."""

    def sweep(self, user, target, move=HORNDRILL):
        """One lane per roll 0..99; returns the target's HP after the step, per roll."""
        lanes = [(move, levels(user, target))] * 100
        s = self.play(self.build(lanes), self.chance(100, accuracy=list(range(100))))
        return self.at(s, 'hp', 1)

    def test_accuracy_partitions_at_the_declared_threshold(self):
        for user, target, move in ((100, 100, HORNDRILL), (100, 90, FISSURE), (60, 50, SHEERCOLD), (100, 30, GUILLOTINE)):
            with self.subTest(user=user, target=target):
                threshold = BASE_ACCURACY + user - target      # the planners' declared less_than value
                hp = self.sweep(user, target, move)
                self.assertEqual((hp == 0).tolist(), [roll < threshold for roll in range(100)])

    def test_level_failure_reads_no_accuracy_draw(self):
        for user, target in ((99, 100), (50, 100)):
            with self.subTest(user=user, target=target):
                self.assertEqual(self.sweep(user, target).tolist(), [320] * 100)

    def test_ohko_reads_neither_the_crit_nor_the_damage_roll(self):
        """The same OHKO lanes (hits, misses, a level failure, a Substitute, an immunity, Sturdy) under different crit and
        damage-roll columns give bitwise the same state; under a different accuracy column only the rolled lanes move.

        The one exception is residual_draws: a KO pauses the turn for the forced switch (gpu_engine/transition.py:2662,
        defer_residual includes ~active_alive; :3206 stores it as pending_residual), and on exactly those lanes the step
        saves the turn's INPUT draws verbatim, zero on every other lane (:706-707 take chance_inputs.draws unchanged on a
        fresh turn, :3211 saves them). That saved copy differs across the sweeps because the inputs differ, not because
        the OHKO read them, so it is checked against the inputs instead of bitwise across sweeps."""
        lanes = [(HORNDRILL, {}), (FISSURE, levels(100, 80)), (SHEERCOLD, levels(80, 100)),
                 (GUILLOTINE, {'substitute_hp': [((1, 0), 80)]}), (HORNDRILL, {'types': [((1, 0, 0), GHOST)]}),
                 (HORNDRILL, {'ability': [((1, 0), STURDY)]}), (FISSURE, {'hp': [((1, 0), 7)]}), (HORNDRILL, {})]
        state = self.build(lanes)
        accuracy = [0, 49, 0, 0, 0, 0, 0, 99]
        base_chance = self.chance(N, accuracy=accuracy, crit=15, roll=15)
        base = self.play(state, base_chance)
        # The KO lanes (0, 1, 6: the target's HP below is 0 there) are exactly the paused ones.
        paused = np.asarray(base.pending_residual)
        self.assertEqual(paused.tolist(), [True, True, False, False, False, False, True, False])
        unread = np.ones(12, bool);unread[[4, 5]] = False     # every draws column but crit (4) and damage roll (5)
        observable = ('hp', 'substitute_hp', 'forced_switch', 'pending_residual', 'done', 'winner')
        for crit, roll in ((0, 0), (0, 15), (15, 0), (7, 9)):
            chance = self.chance(N, accuracy=accuracy, crit=crit, roll=roll)
            other = self.play(state, chance)
            for field in base._fields:
                if field == 'residual_draws':
                    continue
                with self.subTest(crit=crit, roll=roll, field=field):
                    np.testing.assert_array_equal(np.asarray(getattr(base, field)), np.asarray(getattr(other, field)))
            # residual_draws is the verbatim INPUT block on paused lanes (crit and roll columns included), zero elsewhere.
            for out, inputs in ((base, base_chance), (other, chance)):
                with self.subTest(crit=crit, roll=roll, field='residual_draws.saved_inputs'):
                    np.testing.assert_array_equal(np.asarray(out.residual_draws),
                                                  np.where(paused[:, None, None], np.asarray(inputs.draws), 0))
            with self.subTest(crit=crit, roll=roll, field='residual_draws.across_sweeps'):
                b, o = np.asarray(base.residual_draws), np.asarray(other.residual_draws)
                np.testing.assert_array_equal(b[:, :, unread], o[:, :, unread])
                np.testing.assert_array_equal(b[~paused], o[~paused])
            # The real claim: the OHKO's observable outcome does not depend on the crit or damage-roll column.
            for name in observable:
                with self.subTest(crit=crit, roll=roll, observable=name):
                    np.testing.assert_array_equal(np.asarray(getattr(base, name)), np.asarray(getattr(other, name)))
        # Lane 2 is a level failure: no accuracy value changes it. Lanes 4 (immune) and 5 (Sturdy) land nothing either way.
        flipped = self.play(state, self.chance(N, accuracy=[99, 50, 99, 99, 99, 99, 99, 0]))
        self.assertEqual(self.at(base, 'hp', 1).tolist(), [0, 0, 320, 320, 320, 320, 0, 320])
        self.assertEqual(self.at(flipped, 'hp', 1).tolist(), [320, 320, 320, 320, 320, 320, 7, 0])
        self.assertEqual(self.at(base, 'substitute_hp', 1)[3], 0);self.assertEqual(self.at(flipped, 'substitute_hp', 1)[3], 80)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class OhkoPlannerTests(unittest.TestCase):
    """The OHKO accuracy declaration through the real planners: chance_consumers.plan_for_state and
    phase_d_chance.plan_for_state, called as tests/test_gpu_engine_gen3_w01.py's ChanceInventoryPlannerTests call them
    (the authored native input from the FAKE module of tests/test_gpu_engine_future_state.py, the host kernel table of
    tests/test_gpu_engine_chance_consumers.py, here with the real ohko.from_metadata rows).

    Simulator (data/mods/gen3/scripts.ts): accuracy is 30 + (user level - target level) with no stage or ModifyAccuracy
    term (:368-372, :379 skipped for OHKO); a lower-level user prints -immune|[ohko] and returns before the roll
    (:373-375), so draws[s][6] is not read; the roll is randomChance(accuracy, 100) (:386). getDamage returns the
    target's HP before any crit or damage roll (sim/battle-actions.ts:1660-1664), so no crit (draws[s][4]) or damage
    roll (draws[s][5]) coordinate is required. Side 0 uses the OHKO move from slot 0; side 1 uses Splash (always hits,
    0 power), which declares nothing of its own on draws.1.*.

    The planners refuse (CONSUMER_SOURCE_DRIFT / CONSUMER_DOMAIN_DRIFT) until the runner refreshes the source pins with
    ohko.py enrolled in DOMAIN_MODULES."""
    @classmethod
    def setUpClass(cls):
        from functools import partial
        from gpu_engine import chance_consumers, future_state, ohko, phase_d_chance
        from gpu_engine.finite_law import COORDINATES, Observation, partition
        from test_gpu_engine_chance_consumers import fixture, table
        from test_gpu_engine_future_state import FAKE
        cls.planners = (chance_consumers, phase_d_chance)
        cls.ohko, cls.mapping = ohko, future_state
        cls.COORDINATES, cls.Observation, cls.partition = COORDINATES, Observation, staticmethod(partition)
        cls.fixture, cls.table = staticmethod(fixture), staticmethod(table)
        cls.construct = staticmethod(partial(future_state.native_input_from_jax, module=FAKE))

    def plan(self, planner, move, user, target, *, wired=True):
        """Side 0 at level `user` uses `move` from slot 0; side 1 at level `target` uses its fixture Splash slot (slots
        tackle, splash, growl, recover). wired=False drops the OHKO rows from the host table: the planners then see an
        ordinary 30-accuracy move, which is what they declared before W02."""
        from unittest.mock import patch
        data, meta = self.fixture()
        names = meta['vocabulary']['moves'];names += list(BATCH_MOVES)
        data['moves'][0][0][0] = names.index(move)
        data['level'][0][0] = user;data['level'][1][0] = target
        slots = [names[m] for m in data['moves'][1][0]]
        self.assertEqual(slots.count('splash'), 1, slots)
        actions = (0, slots.index('splash'))
        t = self.table(meta)
        for member in BATCH_MOVES:
            t['accuracy'][names.index(member)] = SIMULATOR[member]['accuracy']   # the kernel's accuracy column (30)
        if wired:
            real = self.ohko.from_metadata({'vocabulary': dict(moves=names, abilities=meta['vocabulary']['abilities'])})
            t['ohko'] = dict(ohko=np.asarray(real.ohko).tolist(), sturdy=np.asarray(real.sturdy).tolist())
            self.assertEqual([n for n, flag in zip(names, t['ohko']['ohko']) if flag], list(BATCH_MOVES))
        with patch.object(self.mapping, 'native_input_from_jax', side_effect=self.construct):
            plan = planner.plan_for_state(data, None, actions, t, meta, cap=100_000_000)
        self.assertIsInstance(plan, planner.ConsumerPlan, getattr(plan, 'gaps', plan))
        return plan

    @staticmethod
    def declared(plan):
        return {axis.coordinate for axis in plan.axes if axis.observations}

    @staticmethod
    def observations(plan, coordinate):
        return next(axis.observations for axis in plan.axes if axis.coordinate == coordinate)

    def cells(self, plan, coordinate):
        return [len(cell.members) for cell in
                self.partition(dict(self.COORDINATES)[coordinate], self.observations(plan, coordinate))]

    def assert_no_crit_or_damage_roll(self, plan):
        declared = self.declared(plan)
        for coordinate in ('draws.0.4', 'draws.0.5', 'draws.1.4', 'draws.1.5', 'draws.1.6'):
            self.assertNotIn(coordinate, declared)

    def test_consumer_text_names_the_ohko_read(self):
        for planner in self.planners:
            for s in range(2):
                self.assertIn('ohko.accuracy', planner.CONSUMERS[f'draws.{s}.6'][0])

    def test_equal_levels_declare_exactly_thirty(self):
        from fractions import Fraction
        O = self.Observation
        for planner in self.planners:
            for move in BATCH_MOVES:
                with self.subTest(planner=planner.__name__, move=move):
                    plan = self.plan(planner, move, 100, 100)
                    self.assertEqual(self.observations(plan, 'draws.0.6'), (O('less_than', Fraction(BASE_ACCURACY)),))
                    self.assertEqual(self.cells(plan, 'draws.0.6'), [30, 70])
                    self.assert_no_crit_or_damage_roll(plan)

    def test_level_advantage_adds_the_difference(self):
        from fractions import Fraction
        O = self.Observation
        for planner in self.planners:
            for move, user, target in (('horndrill', 100, 90), ('sheercold', 60, 50), ('fissure', 100, 70)):
                with self.subTest(planner=planner.__name__, move=move, user=user, target=target):
                    threshold = BASE_ACCURACY + user - target
                    plan = self.plan(planner, move, user, target)
                    self.assertEqual(self.observations(plan, 'draws.0.6'), (O('less_than', Fraction(threshold)),))
                    self.assertEqual(self.cells(plan, 'draws.0.6'), [threshold, 100 - threshold])
                    self.assert_no_crit_or_damage_roll(plan)

    def test_lower_level_user_declares_no_accuracy_read(self):
        from fractions import Fraction
        for planner in self.planners:
            for user, target in ((99, 100), (50, 100)):
                with self.subTest(planner=planner.__name__, user=user, target=target):
                    plan = self.plan(planner, 'horndrill', user, target)
                    self.assertNotIn('draws.0.6', self.declared(plan))
                    self.assert_no_crit_or_damage_roll(plan)
                    # Control: without the OHKO rows the same root declares the ordinary 30 cut, so the absence above is
                    # the OHKO level rule, not an unreachable move.
                    before = self.plan(planner, 'horndrill', user, target, wired=False)
                    self.assertEqual({o.argument for o in self.observations(before, 'draws.0.6')}, {Fraction(30)})

    def test_damaging_control_declares_crit_and_damage_roll(self):
        """Tackle (power 40) from the same roots declares draws.0.4 and draws.0.5, so their absence for the OHKO moves
        above is a property of the OHKO rows, not of the fixture."""
        for planner in self.planners:
            with self.subTest(planner=planner.__name__):
                plan = self.plan(planner, 'tackle', 100, 100)
                self.assertLessEqual({'draws.0.4', 'draws.0.5', 'draws.0.6'}, self.declared(plan))


DEVICE_MOVES = TRANSITION_MOVES + ['protect', 'endure']
PROTECT, ENDURE = 8, 9


def device_metadata():
    """transition_metadata() with Protect and Endure appended (existing move indices unchanged)."""
    meta = transition_metadata()
    meta['vocabulary'] = dict(meta['vocabulary'], moves=DEVICE_MOVES)
    meta['moves'] = meta['moves'] + [
        # data/moves.ts:13966-13976 (flags none; volatile onTryHitPriority 3, :13988); priority 3 in the Gen 3 view
        # (data/mods/gen4/moves.ts:1040-1042).
        dict(id='protect', base_power=0, type=NORMAL, source_type='Normal', category='Status', pp=10, accuracy=True,
             priority=3, flags={}),
        # data/moves.ts:4811-4845 (priority 4 :4818, no gen3-gen8 priority override; onDamage hp-1 :4834-4838, the gen4
        # condition at data/mods/gen4/moves.ts:430-441 keeps the hp-1 rule).
        dict(id='endure', base_power=0, type=NORMAL, source_type='Normal', category='Status', pp=10, accuracy=True,
             priority=4, flags={})]
    return meta


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class DevicePublicTests(StepHarness, unittest.TestCase):
    """Sturdy's public reveal on the device leg (transition.step_with_public), run eagerly under jax.disable_jit exactly as
    tests/test_gpu_engine_gen3_w01.py's `device` helper does (the compiled public step needs tens of GiB).

    Simulator: an OHKO move first passes the level rule (data/mods/gen3/scripts.ts:371-375), then the roll (:386); only a
    passed roll runs TryHit (:390-391), where Protect's volatile handler (onTryHitPriority 3, data/moves.ts:13988-14003)
    stops the event before Sturdy, and Sturdy's onTryHit prints -immune|TARGET|[from] ability: Sturdy and returns null
    (data/abilities.ts:4684-4689; Gen 3 has no other Sturdy handler, data/mods/gen4/abilities.ts:493-497 and no gen3
    entry). So the ability is revealed exactly on a passed roll into an unprotected Sturdy holder. A level failure prints
    -immune|TARGET|[ohko] and a roll miss prints -miss: neither names an ability, so neither reveals Sturdy. The device
    public carry holds no miss/immune fact for either (gpu_engine/engine_device_public_hooks.py has none; the step reads
    only ohko.accuracy(...).hit, transition.py:1521-1522), so the two failures are asserted identical here."""
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.table = cls.t.tables_from_metadata(device_metadata())

    def device(self, lanes, accuracy):
        import jax
        import jax.numpy as j
        n = len(lanes)
        with jax.disable_jit():
            init = self.t.initialize_with_public(self.build(lanes), self.table)
            self.assertFalse(np.asarray(init.trackers.shown_ability).any())
            out = self.t.step_with_public(init.state, j.zeros((n, 2), j.int32), self.table, init.trackers,
                                          chance_inputs=self.chance(n, accuracy=accuracy))
        self.assertFalse(bool(np.asarray(out.step.invalid_actions).any()))
        return out

    def test_a_passed_ohko_roll_reveals_sturdy_and_failures_do_not(self):
        """0 Horn Drill, equal levels, roll 0 into Sturdy: revealed, no damage. 1 roll 30 (>= 30, -miss): not revealed.
        2 user level 90 vs 100 (-immune [ohko], no roll): not revealed. 3 the Sturdy holder Protects (roll 0): not
        revealed. 4 Fissure, level 100 vs 90, roll 39 < 40 into Sturdy: revealed. 5 Horn Drill roll 0 into a plain foe:
        KO, nothing revealed. 6 Guillotine from a Sturdy user into a plain foe: KO, neither side revealed. 7 Tackle into
        Sturdy: damage, not revealed (Sturdy has no Gen 3 effect on an ordinary move)."""
        sturdy = {'ability': [((1, 0), STURDY)]}
        protect = {'moves': [((1, 0, 0), PROTECT)]}
        lanes = [(HORNDRILL, sturdy), (HORNDRILL, sturdy), (HORNDRILL, dict(sturdy, **levels(90, 100))),
                 (HORNDRILL, dict(sturdy, **protect)), (FISSURE, dict(sturdy, **levels(100, 90))), (HORNDRILL, {}),
                 (GUILLOTINE, {'ability': [((0, 0), STURDY)]}), (TACKLE, sturdy)]
        out = self.device(lanes, accuracy=[0, 30, 0, 0, 39, 0, 0, 0])
        shown = np.asarray(out.trackers.shown_ability)
        self.assertEqual(shown[:, 1, 0].tolist(), [STURDY, 0, 0, 0, STURDY, 0, 0, 0])
        self.assertFalse(shown[:, 0].any())
        hp = self.at(out.step.state, 'hp', 1)
        self.assertEqual(hp[:7].tolist(), [320, 320, 320, 320, 320, 0, 0])
        self.assertTrue(0 < hp[7] < 320)
        # The roll miss (lane 1) and the level failure (lane 2) leave the same device-public carry for the target.
        self.assertEqual(shown[1].tolist(), shown[2].tolist())

    def test_endure_caps_an_ohko_hit_at_one_hp(self):
        """Endure (priority 4, before the OHKO move) caps getDamage = target HP at HP - 1 (data/moves.ts:4834-4838;
        data/mods/gen4/moves.ts:434-438). 0 Horn Drill roll 0 into Endure: 1 HP left. 1 roll 30 misses: 320. 2 user
        level 90 vs 100: 320. 3 Endure + Sturdy: Sturdy's TryHit blocks first (scripts.ts:390-397, before any damage),
        revealed, 320. 4 Endure at 150 HP: 1 HP left (getDamage is the current HP, sim/battle-actions.ts:1664).
        5 Fissure into an enduring Flying foe: immune, 320. 6 Horn Drill without Endure: KO. 7 Splash into Endure: 320."""
        endure = {'moves': [((1, 0, 0), ENDURE)]}
        lanes = [(HORNDRILL, endure), (HORNDRILL, endure), (HORNDRILL, dict(endure, **levels(90, 100))),
                 (HORNDRILL, dict(endure, ability=[((1, 0), STURDY)])), (HORNDRILL, dict(endure, hp=[((1, 0), 150)])),
                 (FISSURE, dict(endure, types=[((1, 0, 0), FLYING)])), (HORNDRILL, {}), (SPLASH, endure)]
        out = self.device(lanes, accuracy=[0, 30, 0, 0, 0, 0, 0, 0])
        self.assertEqual(self.at(out.step.state, 'hp', 1).tolist(), [1, 320, 320, 320, 1, 320, 0, 320])
        self.assertEqual(np.asarray(out.trackers.shown_ability)[:, 1, 0].tolist(), [0, 0, 0, STURDY, 0, 0, 0, 0])


if __name__ == '__main__':
    unittest.main()
