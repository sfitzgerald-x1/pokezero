"""Proof lanes for the abilities with no effect in a Gen 3 singles battle (family A-singlesinert).

Stench, Illuminate, Lightning Rod, Run Away and Pickup are admitted as no-ops (gpu_engine/ported/b00_baseline.json,
noop.abilities). Each lane here is a PAIR: the holder, and a control that is the same Pokemon with the vocabulary's empty
ability, on the same initial state, chance tape and actions. Every lane runs with the holder in seat p1 and in seat p2,
in the engine (transition.step_with_public) and in the pinned December simulator (gpu_engine/effect_probe.cjs).

Action order is a separate axis from the seat (family branches S and O): every control has a lane whose holder acts first
and a lane whose holder acts second, by Speed against a slower or faster foe. The order is read from the simulator's own
action lines (|move|, |cant|, |switch|) on the steps that matter, never from the script. The one lane without a second
order is the Run Away untrapped control: a switch precedes every move, so its holder can only act first.

Pickup's lanes prove ordinary singles mechanics. They do not cover terminal Endless Battle Clause adjudication, which
reads the set's Pickup by name (sim/battle.ts:1888-1936; proof_families.json records the exception).

A pair must agree on:
- every BattleState leaf except `ability` and `base_ability` (the PRNG keys included: holder and control occupy the same
  batch row of two separate runs);
- both observers' public readouts (engine_device_trackers.readout);
- the simulator's snapshot (its two ability labels removed), its audited random draws and both players' channels;
with no ability revealed. The engine must also equal the simulator on every probe field, for holder and control alike.
Each lane then checks that its trigger really happened, so that two idle battles cannot pass as a proof.

The positive control (Volt Absorb under Thunderbolt) shows that the same comparison reports an ability that does act.

    POKEZERO_ENGINE_SHOWDOWN_ROOT=<built December checkout> JAX_PLATFORMS=cpu PYTHONPATH=src:. \
        python -B -m unittest tests.test_gpu_engine_gen3_singles_inert
"""
from __future__ import annotations

import copy
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

from _showdown_root import DECEMBER_SHOWDOWN_REVISION, engine_showdown_root
from gpu_engine import effect_probe as ep

ROOT = Path(__file__).resolve().parents[1]
NODE = os.environ.get('NODE') or shutil.which('node')
HAS_JAX = bool(importlib.util.find_spec('jax'))

ABILITY_LEAVES = ('ability', 'base_ability')
VARIANTS = ('holder', 'control')
SEATS = (0, 1)
STEPS = 3
ACCURACY, BOOST_ACCURACY, BOOST_EVASION = 6, 5, 6      # draws column; boosts columns


def mon(species, gender, moves, ability='', item='', **extra):
    return dict(species=species, gender=gender, moves=list(moves), ability=ability, item=item, level=80,
                nature='Serious', **extra)


BENCH = (mon('Chansey', 'F', ['splash'], 'Natural Cure'), mon('Blissey', 'F', ['splash'], 'Natural Cure'),
         mon('Jynx', 'F', ['splash'], 'Oblivious'), mon('Hitmontop', 'M', ['splash'], 'Intimidate'),
         mon('Tauros', 'M', ['splash'], 'Intimidate'))


def case(ability, holder, foe, script, tape=None, *, order, ordered=(0, 1, 2)):
    """script: one (holder choice, foe choice) per step, each a move slot or 'switch N' (N the 1-based party position).
    tape: {step or 'every': {(role, field, column): value}}, role 'holder' or 'foe', column None for a one-value-per-side
    field. order: whether the holder acts 'first' or 'second', which the log must show on every step of `ordered`."""
    if len(script) != STEPS:raise ValueError(f'{STEPS} steps required')
    if holder['ability']:raise ValueError('the holder ability is set by the variant')
    if order not in ORDERS:raise ValueError(f'order must be one of {ORDERS}')
    return dict(ability=ability, holder=holder, foe=foe, script=script, tape=tape or {}, order=order, ordered=ordered)


def snorlax(*moves, item=''):
    """The slow foe: base Speed 30, slower than every holder."""
    return mon('Snorlax', 'M', moves, 'Thick Fat', item)


def electrode(*moves, item=''):
    """The fast foe: base Speed 140, faster than every holder."""
    return mon('Electrode', 'N', moves, 'Soundproof', item)


def electric_foe(species, gender, ability):              # IVs all 31 but SpA 30: Hidden Power Electric, 70
    return mon(species, gender, ['thunderbolt', 'hiddenpowerelectric', 'thunderwave', 'splash'], ability,
               ivs={'spa': 30})


ORDERS = ('first', 'second')
RUNS = tuple((order, seat) for order in ORDERS for seat in SEATS)
MUK = mon('Muk', 'M', ['strength', 'splash'])            # base Speed 50
STARMIE = mon('Starmie', 'N', ['surf', 'splash'])        # 115
MANECTRIC = mon('Manectric', 'M', ['splash'])            # 105
RAPIDASH = mon('Rapidash', 'M', ['splash'])              # 105
LINOONE = mon('Linoone', 'M', ['thunderwave', 'splash'])                          # 100
FAST_ELECTRIC = electric_foe('Starmie', 'N', 'Natural Cure')                      # 115
SLOW_ELECTRIC = electric_foe('Ampharos', 'M', 'Static')                           # 55
UMBREON = mon('Umbreon', 'M', ['meanlook', 'splash'], 'Synchronize')              # 65

# Every roll a flinch or contact proc could read is at its lowest value, so a Stench flinch chance would show.
LOWEST_PROCS = {'every': {(role, field, None): 0 for role in ('holder', 'foe') for field in ('secondary', 'phazing')}}


def holder_accuracy(*rolls):
    return {step: {('holder', 'draws', ACCURACY): roll} for step, roll in enumerate(rolls)}


def electric_pair(slot):
    """The Electric move only on step 0; its paralysis may reverse the order afterwards, so only step 0 is ordered."""
    script = [(1, slot), (1, 4), (1, 4)]
    return {'first': case('Lightning Rod', MANECTRIC, SLOW_ELECTRIC, script, order='first', ordered=(0,)),
            'second': case('Lightning Rod', MANECTRIC, FAST_ELECTRIC, script, order='second', ordered=(0,))}


def both_orders(ability, holder, slow_foe, fast_foe, script, first_tape=None, second_tape=None):
    return {'first': case(ability, holder, slow_foe, script, first_tape, order='first'),
            'second': case(ability, holder, fast_foe, script, second_tape, order='second')}


# {control: {holder action order: case}}. The lane name is '<control>_<order>'.
CONTROLS = {
    # Only the first order can show a flinch (the foe has yet to act); the second still shows that no chance is drawn.
    'stench': both_orders('Stench', MUK, snorlax('strength', 'splash'), electrode('strength', 'splash'),
        [(1, 1), (1, 1), (2, 2)], LOWEST_PROCS, LOWEST_PROCS),
    'illuminate_sandattack': both_orders('Illuminate', STARMIE, snorlax('sandattack', 'splash'),
        electrode('sandattack', 'splash'), [(2, 1), (2, 2), (2, 2)]),
    # At evasion +1 roll 80 misses (count 75), where ignoring evasion (count 100) would hit, and roll 70 hits.
    # Holder first: step 0 is before Double Team lands, so its roll 80 still hits. Holder second: it is already after.
    'illuminate_evasion': both_orders('Illuminate', STARMIE, snorlax('doubleteam', 'splash'),
        electrode('doubleteam', 'splash'), [(1, 1), (1, 2), (1, 2)], holder_accuracy(80, 80, 70),
        holder_accuracy(80, 70, 80)),
    'lightningrod_thunderbolt': electric_pair(1),
    'lightningrod_hiddenpower': electric_pair(2),
    'lightningrod_thunderwave': electric_pair(3),
    'runaway_meanlook': both_orders('Run Away', RAPIDASH, UMBREON, electrode('meanlook', 'splash'),
        [(1, 1), (1, 2), (1, 2)]),
    'runaway_arenatrap': both_orders('Run Away', RAPIDASH, mon('Trapinch', 'M', ['splash'], 'Arena Trap'),
        mon('Dugtrio', 'M', ['splash'], 'Arena Trap'), [(1, 1), (1, 1), (1, 1)]),
    # The holder's own Thunder Wave makes the foe eat its Lum Berry.
    'pickup': both_orders('Pickup', LINOONE, snorlax('splash', item='Lum Berry'), electrode('splash', item='Lum Berry'),
        [(1, 1), (2, 1), (2, 1)]),
}
# runaway_meanlook_first with Umbreon's Mean Look replaced by Splash: the holder leaves for Chansey, then comes back.
UNTRAPPED = 'runaway_untrapped'
CASES = {**{f'{control}_{order}': spec for control, pair in CONTROLS.items() for order, spec in pair.items()},
         UNTRAPPED: case('Run Away', RAPIDASH, UMBREON, [(1, 2), ('switch 2', 2), ('switch 1', 2)], order='first')}
POSITIVE_CONTROL = 'voltabsorb_positive_control'
ALL_CASES = {**CASES, POSITIVE_CONTROL: case('Volt Absorb', mon('Jolteon', 'M', ['splash']), FAST_ELECTRIC,
                                             [(1, 1), (1, 4), (1, 4)], order='first')}
LANES = tuple((name, seat) for name in ALL_CASES for seat in SEATS)


def toid(name):
    return ''.join(c for c in name.lower() if c.isalnum())


def by_seat(seat, holder, foe):
    return [holder, foe] if seat == 0 else [foe, holder]


def teams(name, seat, variant):
    spec = ALL_CASES[name]
    lead = dict(spec['holder'], ability=spec['ability'] if variant == 'holder' else '')
    return [[copy.deepcopy(m) for m in (first, *BENCH)] for first in by_seat(seat, lead, spec['foe'])]


def choices(name, seat, step):
    return [c if isinstance(c, str) else f'move {c}' for c in by_seat(seat, *ALL_CASES[name]['script'][step])]


def action_sides(record):
    """The seats in the order the simulator logged their actions in one step (p1's channel; p2's has the same order)."""
    return [int(line.split('|')[2][1]) - 1 for line in record['channels'][0]
            if line.startswith(('|move|', '|cant|', '|switch|'))]


def step_tape(name, seat, step, variant):
    """The one tape both engines get. The nonce names the variant only because the chance adapter resets its
    used-role ledger when the nonce changes; no value depends on it."""
    body = copy.deepcopy(ep.DEFAULT_TAPE)
    for key in ('every', step):
        for (role, field, column), value in ALL_CASES[name]['tape'].get(key, {}).items():
            side = seat if role == 'holder' else 1 - seat
            if column is None:body[field][side] = value
            else:body[field][side][column] = value
    return dict(schema=ep.TAPE_SCHEMA, nonce=f'{name}:{seat}:{variant}:{step}', **body,
                entry_ties=list(ep.DEFAULT_AUX['entry_ties']), resuming=False)


def public_lines(channel):
    """A player's channel without wall-clock stamps and the Custom Game debug lines."""
    return [line for line in channel if line and not line.startswith(('|t:|', '|debug|'))]


def reveals(lines):
    return [line for line in lines if line.startswith('|-ability|') or 'ability:' in line.lower()]


def without_ability(snapshot):
    """The simulator snapshot without its two ability labels and its raw log (the channels are compared instead)."""
    out = copy.deepcopy(snapshot)
    del out['log_tail']
    for side in out['sides']:
        for member in side['mons']:
            del member['transform']['ability'], member['natural']['ability']
    return out


def without_nonce(audit):
    return [{k: v for k, v in row.items() if k != 'nonce'} for row in audit]


def coupled(step):
    return [(row['role'], row['side']) for row in step['audit'] if row['kind'] == 'COUPLED']


def same_bits(left, right):
    left, right = np.asarray(left), np.asarray(right)
    return left.shape == right.shape and left.dtype == right.dtype and left.tobytes() == right.tobytes()


def state_diffs(left, right, lane):
    return [name for name in left._fields if not same_bits(getattr(left, name)[lane], getattr(right, name)[lane])]


def tree_diffs(left, right, lane):
    from jax import tree_util
    (a, a_def), (b, b_def) = tree_util.tree_flatten_with_path(left), tree_util.tree_flatten_with_path(right)
    if a_def != b_def:return ['<tree structure>']
    return [tree_util.keystr(path) for (path, x), (_, y) in zip(a, b) if not same_bits(x[lane], y[lane])]


class InventoryTests(unittest.TestCase):
    def test_lanes_cover_exactly_the_admitted_noop_abilities(self):
        baseline = json.loads((ROOT / 'gpu_engine/ported/b00_baseline.json').read_text())
        family = json.loads((ROOT / 'gpu_engine/proof_families.json').read_text())
        admitted = {row['id'] for row in baseline['noop']['abilities']}
        self.assertEqual({toid(spec['ability']) for spec in CASES.values()}, admitted)

        def find(node):
            if isinstance(node, dict):
                if 'A-singlesinert' in node and 'members' in node['A-singlesinert']:return node['A-singlesinert']
                node = list(node.values())
            if isinstance(node, list):
                for child in node:
                    found = find(child)
                    if found is not None:return found
            return None
        self.assertEqual({row['key'] for row in find(family)['members']}, admitted)

    def test_every_control_has_both_holder_action_orders(self):
        for control, pair in CONTROLS.items():
            with self.subTest(control=control):
                self.assertEqual({order: spec['order'] for order, spec in pair.items()}, {o: o for o in ORDERS})
                self.assertTrue(all(spec['ordered'] for spec in pair.values()))
                first, second = (pair[order] for order in ORDERS)
                self.assertEqual((first['ability'], first['holder']), (second['ability'], second['holder']))
        self.assertEqual({toid(pair['first']['ability']) for pair in CONTROLS.values()},
                         {toid(spec['ability']) for spec in CASES.values()})
        self.assertEqual(set(CASES) - {f'{control}_{order}' for control in CONTROLS for order in ORDERS}, {UNTRAPPED})


@unittest.skipUnless(NODE and HAS_JAX, 'requires node and JAX')
class SinglesInertPairTests(unittest.TestCase):
    """Two engine runs (holder, control) of one compiled public step, and one simulator battle per lane and variant."""

    @classmethod
    def setUpClass(cls):
        from pokezero.local_showdown import checkout_simulator_revision
        from gpu_engine import team_pool
        root = engine_showdown_root()                    # raises, never skips, when unset or not built
        revision = checkout_simulator_revision(root)
        if revision != DECEMBER_SHOWDOWN_REVISION:
            raise AssertionError(f'the engine Showdown checkout is at {revision!r}, not the pinned '
                                 f'{DECEMBER_SHOWDOWN_REVISION}')
        with tempfile.TemporaryDirectory(prefix='singles-inert-') as folder:
            pool = Path(folder) / 'pool.npz'
            team_pool.generate(pool, teams=2, seed_start=650000000, node=NODE, showdown_root=root,
                               source_commit_label=DECEMBER_SHOWDOWN_REVISION)
            cls.metadata, _ = ep.load_pool(pool, None)
        cls.vocab = cls.metadata['vocabulary']
        import jax
        cls.engine = ep.Engine(cls.metadata, lanes=len(LANES))
        if jax.default_backend() == 'cpu':
            cls.engine.enable_device(None, eager=True)
        else:
            cls.engine.enable_device(None, ep.LOW_OPTIMIZATION)
        cls.sim, cls.runs, cls.rows = {}, {}, {}
        showdown = ep.Showdown(NODE, str(root))
        try:
            for variant in VARIANTS:
                prepared = [showdown.ask(cmd='prepare', teams=teams(*lane, variant)) for lane in LANES]
                if any(p['vocabulary'] != cls.vocab for p in prepared):
                    raise AssertionError('the simulator vocabulary differs from the pool metadata')
                cls.rows[variant] = [p['rows'] for p in prepared]
                cls.sim[variant] = [cls.play_simulator(showdown, lane, variant, p) for lane, p in zip(LANES, prepared)]
                cls.runs[variant] = cls.play_engine(variant, prepared)
        finally:
            showdown.close()

    @staticmethod
    def play_simulator(showdown, lane, variant, prepared):
        """[initial, step 0, ...] of one battle: snapshot, audit, channels, error."""
        started = showdown.ask(cmd='start', format=ep.SLEEP_CLAUSE_FORMAT, seed=[1, 2, 3, 4], cases=1,
                               sets=prepared['sets'], initial_ties=[0], device=True)
        out = [dict(snapshot=started['snapshots'][0], audit=started['audits'][0], error=None, ignored=[],
                    channels=[public_lines(c) for c in started['channels'][0]])]
        for step in range(STEPS):
            reply = showdown.ask(cmd='step', tapes=[step_tape(*lane, step, variant)], choices=[choices(*lane, step)],
                                 live=[True])['results'][0]
            out.append(dict(snapshot=reply['snapshot'], audit=reply['audit'], error=reply['error'],
                            ignored=reply['ignored'], channels=[public_lines(c) for c in reply['channels']]))
        return out

    @classmethod
    def play_engine(cls, variant, prepared):
        """[initial, step 0, ...] of the whole batch: state, probe arrays, request mask, both readouts, reveals."""
        import jax
        import jax.numpy as jnp
        from gpu_engine import engine_device_trackers as trackers_module
        from gpu_engine.team_pool import FIELDS
        transition, engine, count = cls.engine.transition, cls.engine, len(LANES)
        pool = {name: np.asarray([[m[name] for m in team] for p in prepared for team in p['rows']]) for name in FIELDS}
        state = transition.state_from_pool(pool, np.arange(2 * count).reshape(count, 2), seed=0)
        state = state._replace(gender=jnp.asarray([p['genders'] for p in prepared], jnp.int32))
        started = transition.initialize_with_public(state, engine.table, tie_coin=jnp.zeros(count, jnp.int32))
        state, trackers = started.state, started.trackers
        out = []

        def record(invalid):
            arrays, mask = engine.views(state)
            readouts = [trackers_module.readout(trackers, jnp.full((count,), seat, jnp.int32)) for seat in SEATS]
            shown = [getattr(trackers, name) for name in ('shown_ability', 'original_ability', 'borrowed_ability')]
            out.append(dict(state=jax.device_get(state), arrays=arrays, mask=mask, invalid=np.asarray(invalid),
                            readouts=jax.device_get(readouts), shown=[np.asarray(x) for x in shown]))
        record(np.zeros(count, bool))
        for step in range(STEPS):
            tapes = [step_tape(*lane, step, variant) for lane in LANES]
            active = np.asarray(state.active)
            actions = [[ep.engine_action(text, int(active[i, side])) for side, text in enumerate(choices(*lane, step))]
                       for i, lane in enumerate(LANES)]
            result = engine.advance_public(state, trackers, actions, tapes, [copy.deepcopy(ep.DEFAULT_AUX)] * count)
            state, trackers = result.step.state, result.trackers
            record(result.step.invalid_actions)
        return out

    # ---- the shared pair contract

    def check_sound(self, name, seat):
        """Both variants: no error, no unresolved draw, the intended ability, the holder's action order as the simulator
        logged it, and the engine equal to the simulator."""
        lane = LANES.index((name, seat))
        index = self.vocab['abilities'].index(toid(ALL_CASES[name]['ability']))
        self.assertEqual(self.vocab['abilities'][0], '_none')
        spec = ALL_CASES[name]
        expected_order = [seat, 1 - seat] if spec['order'] == 'first' else [1 - seat, seat]
        for variant in VARIANTS:
            for step in spec['ordered']:
                self.assertEqual(action_sides(self.sim[variant][lane][step + 1]), expected_order,
                                 f"{name} seat {seat} {variant} step {step}: the holder must act {spec['order']}")
            for k, (sim, run) in enumerate(zip(self.sim[variant][lane], self.runs[variant])):
                where = f'{name} seat {seat} {variant} record {k}'
                self.assertIsNone(sim['error'], where)
                self.assertEqual(sim['ignored'], [], where)
                self.assertEqual([r for r in sim['audit'] if r['kind'] in ('UNRESOLVED', 'INITIAL_RANDOM')], [], where)
                self.assertFalse(run['invalid'][lane], where)
                held = '' if variant == 'control' else toid(ALL_CASES[name]['ability'])
                lead = sim['snapshot']['sides'][seat]['mons'][0]
                self.assertEqual((lead['natural']['ability'], lead['transform']['ability']), (held, held), where)
                for leaf in ABILITY_LEAVES:
                    self.assertEqual(int(getattr(run['state'], leaf)[lane, seat, 0]), index if held else 0, where)
                self.assertEqual(ep.compare_lane(ep.lane_view(run['arrays'], lane), sim['snapshot'], self.vocab,
                    mask=run['mask'][lane], destiny_bond=self.engine.destiny_bond), [], where)
        return lane

    def check_pair(self, name, seat):
        """The full contract of an inert pair. Returns (engine records, simulator records, lane) of the holder."""
        lane = self.check_sound(name, seat)
        for k in range(STEPS + 1):
            where = f'{name} seat {seat} record {k}'
            ours, theirs = (self.runs[v][k] for v in VARIANTS)
            self.assertEqual(state_diffs(ours['state'], theirs['state'], lane), list(ABILITY_LEAVES), where)
            for leaf in ABILITY_LEAVES:                  # and those two differ only at the holder itself
                differs = np.argwhere(getattr(ours['state'], leaf)[lane] != getattr(theirs['state'], leaf)[lane])
                self.assertEqual(differs.tolist(), [[seat, 0]], where)
            self.assertTrue(np.array_equal(ours['mask'][lane], theirs['mask'][lane]), where)
            for observer in SEATS:
                self.assertEqual(tree_diffs(ours['readouts'][observer], theirs['readouts'][observer], lane), [],
                                 f'{where} observer {observer}')
            for shown in ours['shown'] + theirs['shown']:
                self.assertFalse(shown[lane].any(), f'{where}: an ability was revealed')
            ours, theirs = (self.sim[v][lane][k] for v in VARIANTS)
            self.assertEqual(without_ability(ours['snapshot']), without_ability(theirs['snapshot']), where)
            self.assertEqual(without_nonce(ours['audit']), without_nonce(theirs['audit']), where)
            for observer in SEATS:
                self.assertEqual(ours['channels'][observer], theirs['channels'][observer], where)
                self.assertEqual(reveals(ours['channels'][observer]), [], where)
        return self.runs['holder'], self.sim['holder'][lane], lane

    def lines(self, sim, k, prefix):
        """Record k's lines starting with `prefix`; p1's channel, whose move and status lines equal p2's."""
        return [line for line in sim[k]['channels'][0] if line.startswith(prefix)]

    def hp(self, runs, k, lane, side):
        return int(runs[k]['state'].hp[lane, side, 0])

    # ---- lanes

    def test_stench_holder_never_flinches_the_foe(self):
        for order, seat in RUNS:
            with self.subTest(order=order, seat=seat):
                name = f'stench_{order}'
                runs, sim, lane = self.check_pair(name, seat)
                foe, species = 1 - seat, CASES[name]['foe']['species']
                for k in (1, 2):
                    # Exactly these draws, in action order: no secondary or flinch roll, and the foe does act.
                    sides = (seat, foe) if order == 'first' else (foe, seat)
                    self.assertEqual(coupled(sim[k]), [(role, side) for side in sides
                                                       for role in ('accuracy', 'critical', 'damage')])
                    self.assertEqual(len(self.lines(sim, k, f'|move|p{foe + 1}a: {species}|Strength|')), 1)
                    self.assertEqual(self.lines(sim, k, '|cant|'), [])
                    for side in SEATS:
                        self.assertTrue(0 < self.hp(runs, k, lane, side) < self.hp(runs, k - 1, lane, side))

    def test_illuminate_does_not_block_an_accuracy_drop(self):
        for order, seat in RUNS:
            with self.subTest(order=order, seat=seat):
                runs, sim, lane = self.check_pair(f'illuminate_sandattack_{order}', seat)
                self.assertEqual(int(runs[0]['state'].boosts[lane, seat, 0, BOOST_ACCURACY]), 0)
                for k in (1, 2, 3):
                    self.assertEqual(int(runs[k]['state'].boosts[lane, seat, 0, BOOST_ACCURACY]), -1)
                self.assertEqual(self.lines(sim, 1, '|-unboost|'), [f'|-unboost|p{seat + 1}a: Starmie|accuracy|1'])
                self.assertEqual(self.lines(sim, 1, '|-fail|'), [])

    def test_illuminate_holder_does_not_ignore_evasion(self):
        # (roll, hit threshold) of the holder's three Surfs: a roll at or above its threshold misses.
        expected = {'first': ((80, 100), (80, 75), (70, 75)), 'second': ((80, 75), (70, 75), (80, 75))}
        for order, seat in RUNS:
            with self.subTest(order=order, seat=seat):
                runs, sim, lane = self.check_pair(f'illuminate_evasion_{order}', seat)
                foe = 1 - seat
                for k in (1, 2, 3):
                    self.assertEqual(int(runs[k]['state'].boosts[lane, foe, 0, BOOST_EVASION]), 1)
                hp = [self.hp(runs, k, lane, foe) for k in range(STEPS + 1)]
                self.assertGreater(hp[STEPS], 0)
                for k, (raw, threshold) in enumerate(expected[order], 1):
                    rolls = [r for r in sim[k]['audit'] if r.get('role') == 'accuracy']
                    self.assertEqual([(r['side'], r['raw']) for r in rolls], [(seat, raw)])
                    self.assertAlmostEqual(rolls[0]['threshold'], threshold, places=6)
                    missed = raw >= threshold
                    self.assertEqual(len(self.lines(sim, k, f'|-miss|p{seat + 1}a: Starmie')), int(missed))
                    self.assertEqual(hp[k] == hp[k - 1], missed, hp)

    def check_electric_hit(self, control, move):
        for order, seat in RUNS:
            with self.subTest(order=order, seat=seat):
                name = f'{control}_{order}'
                runs, sim, lane = self.check_pair(name, seat)
                species = CASES[name]['foe']['species']
                self.assertEqual(len(self.lines(sim, 1, f'|move|p{2 - seat}a: {species}|{move}')), 1)
                self.assertEqual(len(self.lines(sim, 1, f'|-resisted|p{seat + 1}a: Manectric')), 1)
                self.assertEqual(len(self.lines(sim, 1, f'|-damage|p{seat + 1}a: Manectric|')), 1)
                for prefix in ('|-immune|', '|-activate|', '|-boost|'):
                    self.assertEqual(self.lines(sim, 1, prefix), [])
                self.assertTrue(0 < self.hp(runs, 1, lane, seat) < self.hp(runs, 0, lane, seat))
                self.assertFalse(runs[STEPS]['state'].boosts[lane, seat, 0].any())

    def test_lightning_rod_takes_ordinary_thunderbolt_damage(self):
        self.check_electric_hit('lightningrod_thunderbolt', 'Thunderbolt')

    def test_lightning_rod_takes_ordinary_hidden_power_electric_damage(self):
        for order, seat in RUNS:
            foe = self.rows['holder'][LANES.index((f'lightningrod_hiddenpower_{order}', seat))][1 - seat][0]
            self.assertEqual((self.vocab['types'][foe['hidden_power_type']], foe['hidden_power_power']), ('electric', 70))
        self.check_electric_hit('lightningrod_hiddenpower', 'Hidden Power')

    def test_lightning_rod_holder_is_paralysed_by_thunder_wave(self):
        for order, seat in RUNS:
            with self.subTest(order=order, seat=seat):
                runs, sim, lane = self.check_pair(f'lightningrod_thunderwave_{order}', seat)
                self.assertEqual(ep.STATUS[int(runs[1]['state'].status[lane, seat, 0])], 'par')
                self.assertEqual(self.lines(sim, 1, '|-status|'), [f'|-status|p{seat + 1}a: Manectric|par'])
                for prefix in ('|-immune|', '|-activate|', '|-boost|'):
                    self.assertEqual(self.lines(sim, 1, prefix), [])
                self.assertFalse(runs[STEPS]['state'].boosts[lane, seat, 0].any())

    def switch_masks(self, runs, sim, lane, k, seat):
        """One seat's five switch bits in record k: the engine's action mask and the simulator's actual request."""
        return [runs[k]['mask'][lane].tolist()[seat][4:], sim[k]['snapshot']['sides'][seat]['mask'][4:]]

    def test_run_away_holder_stays_trapped(self):
        # Mean Look traps from the first turn's end, Arena Trap from the first request. The living bench is there: the
        # foe may always switch, and so may the holder until it is trapped.
        for control, trapped_from in (('runaway_meanlook', 1), ('runaway_arenatrap', 0)):
            for order, seat in RUNS:
                with self.subTest(control=control, order=order, seat=seat):
                    runs, sim, lane = self.check_pair(f'{control}_{order}', seat)
                    for k in range(STEPS + 1):
                        self.assertEqual(self.switch_masks(runs, sim, lane, k, seat), [[k < trapped_from] * 5] * 2,
                                         f'record {k}')
                        self.assertEqual(self.switch_masks(runs, sim, lane, k, 1 - seat), [[True] * 5] * 2,
                                         f'record {k}')
                        self.assertTrue(runs[k]['mask'][lane, seat, 0], f'record {k}')
                        self.assertTrue(sim[k]['snapshot']['sides'][seat]['mask'][0], f'record {k}')
                        self.assertTrue((runs[k]['state'].hp[lane, seat, 1:] > 0).all(), f'record {k}')

    def test_run_away_untrapped_holder_can_switch(self):
        """The positive control of the trapped lanes: the same holder, foe and bench as runaway_meanlook_first, but the
        foe never uses Mean Look. Every switch is offered, and the holder really leaves and comes back."""
        trapped = CASES['runaway_meanlook_first']
        self.assertEqual([CASES[UNTRAPPED][key] for key in ('holder', 'foe')], [trapped[key] for key in ('holder', 'foe')])
        for seat in SEATS:
            with self.subTest(seat=seat):
                runs, sim, lane = self.check_pair(UNTRAPPED, seat)
                for k in range(STEPS + 1):
                    self.assertEqual(self.switch_masks(runs, sim, lane, k, seat), [[True] * 5] * 2, f'record {k}')
                # Record 1 is the request the switch answers; the Mean Look lane refuses it at the same point.
                trapped_runs, trapped_sim, trapped_lane = self.check_pair('runaway_meanlook_first', seat)
                self.assertEqual(self.switch_masks(trapped_runs, trapped_sim, trapped_lane, 1, seat), [[False] * 5] * 2)
                self.assertEqual([int(run['state'].active[lane, seat]) for run in runs], [0, 0, 1, 0])
                self.assertEqual([record['snapshot']['sides'][seat]['active'] for record in sim], [0, 0, 1, 0])
                for k, species in ((2, 'Chansey'), (3, 'Rapidash')):
                    self.assertEqual(len(self.lines(sim, k, '|switch|')), 1)
                    self.assertEqual(len(self.lines(sim, k, f'|switch|p{seat + 1}a: {species}|')), 1)

    def test_pickup_holder_does_not_take_the_eaten_berry(self):
        for order, seat in RUNS:
            with self.subTest(order=order, seat=seat):
                name = f'pickup_{order}'
                runs, sim, lane = self.check_pair(name, seat)
                foe, lum = 1 - seat, self.vocab['items'].index('lumberry')
                species = CASES[name]['foe']['species']
                # The berry's turn, and each later one, runs its residual with both leads still active and alive.
                for k in range(STEPS + 1):
                    self.assertEqual(runs[k]['state'].active[lane].tolist(), [0, 0], f'record {k}')
                    self.assertTrue((runs[k]['state'].hp[lane, :, 0] > 0).all(), f'record {k}')
                    self.assertEqual(self.lines(sim, k, '|-activate|'), [], f'record {k}')
                    if k:self.assertEqual(len(self.lines(sim, k, '|upkeep')), 1, f'record {k}')
                self.assertEqual([int(run['state'].item[lane, foe, 0]) for run in runs], [lum, 0, 0, 0])
                self.assertEqual([int(run['state'].item[lane, seat, 0]) for run in runs], [0] * (STEPS + 1))
                self.assertEqual([r['snapshot']['sides'][seat]['mons'][0]['item'] for r in sim], [''] * (STEPS + 1))
                self.assertEqual(self.lines(sim, 1, '|-enditem|'),
                                 [f'|-enditem|p{foe + 1}a: {species}|Lum Berry|[eat]'])
                self.assertEqual([self.lines(sim, k, '|-item|') for k in (1, 2, 3)], [[], [], []])

    # ---- the comparison can fail

    def test_positive_control_an_active_ability_breaks_the_pair(self):
        for seat in SEATS:
            with self.subTest(seat=seat):
                lane = self.check_sound(POSITIVE_CONTROL, seat)
                ours, theirs = (self.runs[v][1] for v in VARIANTS)
                self.assertIn('hp', state_diffs(ours['state'], theirs['state'], lane))
                for observer in SEATS:
                    self.assertNotEqual(tree_diffs(ours['readouts'][observer], theirs['readouts'][observer], lane), [])
                shown = self.vocab['abilities'].index('voltabsorb')
                self.assertEqual([int(run['shown'][0][lane, seat, 0]) for run in (ours, theirs)], [shown, 0])
                ours, theirs = (self.sim[v][lane][1] for v in VARIANTS)
                self.assertNotEqual(without_ability(ours['snapshot']), without_ability(theirs['snapshot']))
                self.assertNotEqual(without_nonce(ours['audit']), without_nonce(theirs['audit']))
                for observer in SEATS:
                    self.assertNotEqual(reveals(ours['channels'][observer]), [])
                    self.assertEqual(reveals(theirs['channels'][observer]), [])


if __name__ == '__main__':
    unittest.main()
