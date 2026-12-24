"""Gen 3 batch W17 (M11d wire): Low Kick, Fury Cutter, Beat Up, High Jump Kick and Jump Kick through the real step, with the
gate G1 leaf BattleState.party_order (option (a), a completed permutation; gpu_engine/party_order.py).

Tests are named after the controls they carry: T1-T13 (the G1 proposal) and T14-T20 (the G1 verdict, section 8).

Simulator (Showdown 24c80eef, Gen 3 view): side.pokemon is reordered at every switch-in, incoming and outgoing active
swapping positions (sim/battle-actions.ts:145, :151-153). The five moves' source lines are in gpu_engine/special_damage.py
and tests/test_gpu_engine_gen3_special_damage.py.

Harness: tests/test_gpu_engine_gen3_w05.py W05Harness (320-HP level-100 lanes, stats 200, side 0 faster, Normal types) over
this file's metadata. The species rows below are authored test data passed through metadata['special_damage_species'];
five of them restate tests/test_gpu_engine_gen3_special_damage.py's cited simulator rows, 'authored' is not a species.

Planner-level tests go through the real plan_for_state and return a drift refusal until the planners' source pins are
refreshed for this batch, as the W05 planner tests do.
"""
import ast
from copy import deepcopy
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import unittest
from unittest import mock

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_special_damage as sd  # noqa: E402
import test_gpu_engine_gen3_w05 as w05  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
IDENTITY = [0, 1, 2, 3, 4, 5]
POISONED = [-1] * 6
DARK = w05.TYPES.index('dark')
NORMAL, FIGHTING, BUG, GHOST = w05.NORMAL, w05.FIGHTING, w05.BUG, w05.GHOST
SPLASH, TACKLE, BATONPASS, SLEEPTALK = w05.SPLASH, w05.TACKLE, w05.BATONPASS, w05.SLEEPTALK

SPECIES = ['_none', 'machamp', 'pikachu', 'shedinja', 'skarmory', 'snorlax', 'authored']
SPECIES_DATA = dict(sd.SPECIES_DATA, authored=(250, 60, 70))
ATTACK = [SPECIES_DATA[name][1] for name in SPECIES[1:]]      # by physical member (the harness puts species k+1 at k)
TARGET_DEFENSE = SPECIES_DATA['machamp'][2]                   # side 1's lead is member 0

NEW_MOVES = ('lowkick', 'furycutter', 'beatup', 'highjumpkick', 'jumpkick', 'roar', 'pursuit', 'encore')
MOVES = w05.MOVES + list(NEW_MOVES)
LOWKICK, FURYCUTTER, BEATUP, HIGHJUMPKICK, JUMPKICK, ROAR, PURSUIT, ENCORE = (MOVES.index(n) for n in NEW_MOVES)
ABILITIES = w05.ABILITIES + ['wonderguard', 'suctioncups']
WONDERGUARD, SUCTIONCUPS = ABILITIES.index('wonderguard'), ABILITIES.index('suctioncups')


def transition_metadata(*, species_data=SPECIES_DATA):
    meta = deepcopy(w05.transition_metadata())
    protect = {'protect': 1, 'mirror': 1}
    contact = dict(protect, contact=1)

    def row(name, power, typ, category, accuracy, flags, pp, priority=0):
        return dict(id=name, base_power=power, type=typ, source_type=w05.TYPES[typ].title(), category=category, pp=pp,
                    accuracy=accuracy, priority=priority, flags=flags)
    meta['moves'] += [
        row('lowkick', 0, FIGHTING, 'Physical', 100, contact, 20),
        row('furycutter', 10, BUG, 'Physical', 95, contact, 20),
        row('beatup', 10, DARK, 'Special', 100, protect, 10),
        row('highjumpkick', 85, FIGHTING, 'Physical', 90, contact, 20),
        row('jumpkick', 70, FIGHTING, 'Physical', 95, contact, 25),
        row('roar', 0, NORMAL, 'Status', 100, dict(protect, sound=1), 20, priority=-6),
        row('pursuit', 40, DARK, 'Special', 100, protect, 20),
        row('encore', 0, NORMAL, 'Status', 100, dict(protect), 5)]
    meta['vocabulary'].update(moves=list(MOVES), abilities=list(ABILITIES), species=list(SPECIES))
    if species_data is not None:
        meta['special_damage_species'] = species_data
    return meta


def beat_up_hit(member, *, crit=False, roll=100):
    return sd.beat_up_reference(100, ATTACK[member], TARGET_DEFENSE, crit, roll)


def order_edit(side, order):
    return {'party_order': [((side,), order)]}


def short_party(side, size):
    slots = range(size, 6)
    return {name: [((side, p), 0) for p in slots] for name in ('species', 'hp', 'max_hp')}


def list_swap(order, incoming):
    """The independent model: Python's own list of members, incoming and position 0 exchanged."""
    out = list(order)
    at = out.index(incoming)
    out[0], out[at] = out[at], out[0]
    return out


class W17Harness(w05.W05Harness):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from gpu_engine import party_order, special_damage
        cls.po, cls.sd = party_order, special_damage
        cls.table = cls.t.tables_from_metadata(transition_metadata())

    def orders(self, state, side):
        return np.asarray(state.party_order)[:, side].tolist()

    def raw(self, state, chance, actions, table=None):
        import jax.numpy as j
        return self.step(state, j.asarray(actions, j.int32), self.table if table is None else table, chance)

    def assert_same_state(self, got, want):
        for name in self.State._fields:
            np.testing.assert_array_equal(np.asarray(getattr(got, name)), np.asarray(getattr(want, name)), err_msg=name)

    def assert_refused(self, state, chance, actions, table=None):
        """The whole row is returned unchanged and the step reports it."""
        out = self.raw(state, chance, actions, table)
        self.assertTrue(np.asarray(out.invalid_actions).all(), np.asarray(out.invalid_actions))
        self.assert_same_state(out.state, state)

    def static(self, move, power):
        """The table in which `move` is an ordinary move of that power (no W17 rules)."""
        return self.table._replace(power=self.table.power.at[move].set(power), special_damage=None)


# ------------------------------------------------------------------------------------------------ the permutation
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PermutationTests(unittest.TestCase):
    def test_t1_a_fresh_state_holds_the_identity(self):
        from gpu_engine import transition
        from gpu_engine.state import empty_state
        state = empty_state(3)
        self.assertEqual((state.party_order.shape, str(state.party_order.dtype)), ((3, 2, 6), 'int32'))
        self.assertEqual(np.asarray(state.party_order).tolist(), [[IDENTITY] * 2] * 3)
        table = transition.tables_from_metadata(transition_metadata())
        self.assertEqual(np.asarray(transition.initialize(state, table).party_order).tolist(), [[IDENTITY] * 2] * 3)
        # state_from_pool builds on empty_state and names no order of its own.
        source = ast.parse((ROOT / 'gpu_engine/transition.py').read_text(encoding='utf-8'))
        node = next(n for n in source.body if isinstance(n, ast.FunctionDef) and n.name == 'state_from_pool')
        text = ast.unparse(node)
        self.assertIn('empty_state(', text)
        self.assertNotIn('party_order', text)

    def test_t7_every_party_size_against_an_independent_list(self):
        import jax.numpy as j
        from gpu_engine import party_order as po
        rng = np.random.default_rng(17)
        for size in range(1, 7):
            species = [1] * size + [0] * (6 - size)
            present = j.asarray([species]) > 0
            model, host = list(IDENTITY), tuple(IDENTITY)
            engine = po.identity((1,))
            for _ in range(20 if size > 1 else 0):
                incoming = int(rng.choice([p for p in range(size) if p != model[0]]))
                engine = po.install(engine, j.asarray([model[0]]), j.asarray([incoming]), present, eligible=j.asarray([True]))
                host = po.host_install(host, incoming, species)
                model = list_swap(model, incoming)
                self.assertEqual(np.asarray(engine)[0].tolist(), model)
                self.assertEqual(list(host), model)
                self.assertTrue(bool(po.valid(engine, j.asarray([model[0]]), j.asarray([species]))[0]))
                self.assertEqual(model[size:], IDENTITY[size:])          # absent members never move
            # An ineligible row is unchanged whatever its operands are.
            same = po.install(engine, j.asarray([9]), j.asarray([-4]), present, eligible=j.asarray([False]))
            self.assertEqual(np.asarray(same).tolist(), np.asarray(engine).tolist())

    def test_t14_invalid_orders_are_invalid_and_gather_safely(self):
        import jax.numpy as j
        from types import SimpleNamespace
        from gpu_engine import party_order as po
        three = [1, 1, 1, 0, 0, 0]
        full = [1] * 6
        cases = {'duplicate': ([0, 0, 2, 3, 4, 5], 0, full), 'out of range': ([0, 1, 2, 3, 4, 9], 0, full),
                 'negative': ([0, 1, 2, 3, 4, -3], 0, full), 'active mismatched': ([1, 0, 2, 3, 4, 5], 0, full),
                 'absent swapped': ([0, 1, 2, 4, 3, 5], 0, three), 'absent among present': ([0, 3, 2, 1, 4, 5], 0, three),
                 'absent active': ([4, 1, 2, 3, 0, 5], 4, three), 'poisoned': (POISONED, 0, full),
                 'no member': (IDENTITY, 0, [0] * 6), 'gap in the roster': (IDENTITY, 0, [1, 0, 1, 0, 0, 0])}
        for label, (order, active, species) in cases.items():
            with self.subTest(label):
                self.assertFalse(bool(po.valid(j.asarray([order]), j.asarray([active]), j.asarray([species]))[0]))
                self.assertFalse(po.host_valid(order, active, species))
                state = SimpleNamespace(party_order=j.asarray([[order, IDENTITY]]), active=j.asarray([[active, 0]]),
                                        species=j.asarray([[species, full]]))
                members = po.members(state, j.asarray([0]))
                index = np.asarray(members.index)
                self.assertTrue(((index >= 0) & (index < 6)).all())
                self.assertFalse(np.asarray(members.present).any())
                self.assertFalse(bool(members.valid[0]))
                with self.assertRaisesRegex(po.PartyOrderError, po.INVALID):
                    po.require_host([order, IDENTITY], [active, 0], [species, full])
        with self.assertRaisesRegex(po.PartyOrderError, po.UNAVAILABLE):
            po.require_host(None, [0, 0], [full, full])

    def test_t14_an_invalid_installation_poisons_the_row_for_good(self):
        import jax.numpy as j
        from gpu_engine import party_order as po
        three = j.asarray([[True] * 3 + [False] * 3])
        for label, (order, outgoing, incoming) in {
                'incoming absent': (IDENTITY, 0, 4), 'incoming already active': (IDENTITY, 0, 0),
                'incoming out of range': (IDENTITY, 0, 6), 'incoming negative': (IDENTITY, 0, -1),
                'outgoing not leading': (IDENTITY, 1, 2), 'duplicate': ([0, 0, 2, 3, 4, 5], 0, 2)}.items():
            with self.subTest(label):
                bad = po.install(j.asarray([order]), j.asarray([outgoing]), j.asarray([incoming]), three,
                                 eligible=j.asarray([True]))
                self.assertEqual(np.asarray(bad).tolist(), [POISONED])
                later = po.install(bad, j.asarray([0]), j.asarray([1]), three, eligible=j.asarray([True]))
                self.assertEqual(np.asarray(later).tolist(), [POISONED])

    def test_t13_beat_up_hitters_follow_the_order_and_never_sample_an_invalid_row(self):
        import jax.numpy as j
        from gpu_engine import special_damage
        hp, status = j.asarray([[9, 9, 0, 9, 9, 9]]), j.asarray([[0, 0, 0, 3, 0, 0]])
        got = special_damage.beat_up_hitters(j.asarray([[4, 2, 1, 3, 0, 5]]), hp, status)
        self.assertEqual((np.asarray(got.slots).tolist(), int(got.count[0])), ([[4, 1, 0, 5, -1, -1]], 4))
        none = special_damage.beat_up_hitters(j.asarray([POISONED]), hp, status)
        self.assertEqual((np.asarray(none.slots).tolist(), int(none.count[0])), ([POISONED], 0))


# ------------------------------------------------------------------------------------------------ installations
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class InstallationTests(W17Harness, unittest.TestCase):
    def play_all(self, state, actions):
        for action in actions:
            state = self.play(state, self.chance(state.hp.shape[0]), actions=[action])
        return state

    def test_t2_voluntary_switches(self):
        state = self.build([(SPLASH, {})])
        first = self.play_all(state, [[4, 0]])
        self.assertEqual(self.orders(first, 0), [[1, 0, 2, 3, 4, 5]])
        last = self.play_all(first, [[5, 0], [4, 0]])               # then C, then A again
        self.assertEqual(np.asarray(last.active)[0].tolist(), [0, 0])
        self.assertEqual(self.orders(last, 0), [[0, 2, 1, 3, 4, 5]])  # active 0 without the initial order
        self.assertEqual(self.orders(last, 1), [IDENTITY])
        self.assertEqual(self.orders(self.play_all(last, [[0, 0]]), 0), [[0, 2, 1, 3, 4, 5]])   # an ordinary turn

    def test_t3_a_faint_changes_nothing_and_the_replacement_swaps(self):
        state = self.build([(SPLASH, w05.merge(w05.hp(user=1), {'moves': [((1, 0, 0), TACKLE)]}))])
        fainted = self.play(state, self.chance(1))
        self.assertEqual(int(self.at(fainted, 'hp', 0)[0]), 0)
        self.assertEqual(self.orders(fainted, 0), [IDENTITY])
        replaced = self.play(fainted, self.chance(1), actions=[[6, 0]])
        self.assertEqual(self.orders(replaced, 0), [[3, 1, 2, 0, 4, 5]])
        self.assertEqual(self.orders(replaced, 1), [IDENTITY])

    def test_t4_baton_pass_swaps_once_and_copies_fury_cutter(self):
        """Lane 0 Baton Pass, lane 1 an ordinary switch: both swap; only Baton Pass carries the volatile."""
        volatile = {'fury_cutter_mult': [((0, 0), 4)], 'fury_cutter_turns': [((0, 0), 2)]}
        state = self.build([(BATONPASS, volatile), (SPLASH, volatile)])
        paused = self.play(state, self.chance(2), actions=[[0, 0], [0, 0]])
        self.assertEqual(self.orders(paused, 0), [IDENTITY] * 2)
        paused = paused._replace(fury_cutter_turns=paused.fury_cutter_turns.at[1, 0, 0].set(2))
        done = self.play(paused, self.chance(2), actions=[[4, 0], [4, 0]])
        self.assertEqual(self.orders(done, 0), [[1, 0, 2, 3, 4, 5]] * 2)
        self.assertEqual(np.asarray(done.fury_cutter_mult)[:, 0, :2].tolist(), [[0, 4], [0, 0]])
        self.assertEqual(np.asarray(done.fury_cutter_turns)[:, 0, :2].tolist(), [[0, 1], [0, 0]])

    def test_t5_drag_and_blocked_drag(self):
        """The selection law is unchanged (physical ranks; roll 2 of five benches is member 3)."""
        from gpu_engine.state import ROOTED
        bench_dead = {'hp': [((1, p), 0) for p in range(1, 6)]}
        lanes = [(ROAR, {}), (ROAR, w05.foe_ability(SUCTIONCUPS)), (ROAR, {'volatile': [((1, 0), ROOTED)]}),
                 (ROAR, bench_dead), (ROAR, order_edit(1, [0, 2, 1, 3, 4, 5]))]
        out = self.play(self.build(lanes), self.chance(5, phazing=2))
        self.assertEqual(np.asarray(out.active)[:, 1].tolist(), [3, 0, 0, 0, 3])
        self.assertEqual(self.orders(out, 1), [[3, 1, 2, 0, 4, 5], IDENTITY, IDENTITY, IDENTITY, [3, 2, 1, 0, 4, 5]])
        self.assertEqual(self.orders(out, 0), [IDENTITY] * 5)

    def test_t5_the_callbacks_expected_state_equals_the_real_drag(self):
        import jax.numpy as j
        from types import SimpleNamespace
        from gpu_engine import engine_whirlwind_callbacks as callbacks, phazing
        state = self.build([(ROAR, w05.merge(order_edit(1, [0, 2, 1, 3, 4, 5]), {
            'fury_cutter_mult': [((1, 0), 8)], 'fury_cutter_turns': [((1, 0), 1)]}))])
        dragged, changed, knocked_out = phazing.drag(state, j.asarray([1]), j.asarray([ROAR]), j.asarray([2]),
                                                     self.table.phazing, None, eligible=j.asarray([True]))
        self.assertEqual((bool(changed[0]), bool(knocked_out[0])), (True, False))
        expected = callbacks._departed(SimpleNamespace(before=state, side=j.asarray([0])), j.asarray([3]))
        for name in ('party_order', 'active', 'fury_cutter_mult', 'fury_cutter_turns'):
            np.testing.assert_array_equal(np.asarray(getattr(expected, name)), np.asarray(getattr(dragged, name)), name)
        self.assertEqual(self.orders(dragged, 1), [[3, 2, 1, 0, 4, 5]])

    def test_t6_several_installations_in_one_step(self):
        """0 Pursuit KOs the switcher, whose replacement still enters; 1 both sides switch; 2 a switch, then a drag; 3 a
        switch, then a drag back to the first member: two installations whose final active is the initial one."""
        lanes = [(PURSUIT, w05.hp(target=1)), (SPLASH, {}), (ROAR, {}), (ROAR, {})]
        out = self.play(self.build(lanes), self.chance(4, phazing=[0, 0, 1, 0]), actions=[[0, 4], [4, 6], [0, 4], [0, 4]])
        self.assertEqual(int(self.at(out, 'hp', 1)[0]), 0)
        self.assertEqual(np.asarray(out.active)[:, 1].tolist(), [1, 3, 2, 0])
        self.assertEqual(self.orders(out, 1), [[1, 0, 2, 3, 4, 5], [3, 1, 2, 0, 4, 5], [2, 0, 1, 3, 4, 5], IDENTITY])
        self.assertEqual(self.orders(out, 0), [IDENTITY, [1, 0, 2, 3, 4, 5], IDENTITY, IDENTITY])

    def test_t8_a_suspended_switch_installs_once_when_it_resumes(self):
        """Both actives are down. Side 0's entrant faints to Spikes, so side 1's chosen replacement stays queued."""
        state = self.build([(SPLASH, {'hp': [((0, 0), 0), ((1, 0), 0), ((0, 1), 1)], 'spikes': [((0,), 3)],
                                      'forced_switch': [((0,), True), ((1,), True)],
                                      'entry_pending': [((0,), False), ((1,), False)]})])
        paused = self.play(state, self.chance(1), actions=[[4, 6]])
        self.assertEqual(np.asarray(paused.queued_switch_target).tolist(), [[-1, 3]])
        self.assertEqual((self.orders(paused, 0), self.orders(paused, 1)), ([[1, 0, 2, 3, 4, 5]], [IDENTITY]))
        results = [self.play(paused, self.chance(1), actions=[[5, other]]) for other in (0, 4)]   # the waiter's is ignored
        for done in results:
            self.assertEqual(np.asarray(done.active).tolist(), [[2, 3]])
            self.assertEqual(self.orders(done, 0), [list(self.po.host_replay([1, 2], [1] * 6))])
            self.assertEqual(self.orders(done, 1), [list(self.po.host_replay([3], [1] * 6))])
        self.assert_same_state(results[0], results[1])

    def test_t9_and_q10_the_leaf_agrees_with_the_request_ledger(self):
        """A test-only cross-check, full and three-member parties: after initialization and every installation,
        where(position < team_size, party_order, -1) == request_to_physical, and the generation counts the swaps."""
        import jax.numpy as j
        from gpu_engine import engine_request_order as ledger
        state = self.build([(SPLASH, {}), (SPLASH, w05.merge(short_party(0, 3), short_party(1, 3)))])
        sizes = j.asarray([6, 6, 3, 3], j.int32)
        binding = j.zeros((4, 8), j.uint32)
        order = ledger.initialize_order(j.asarray([7, 7, 8, 8], j.int32), j.asarray([0, 1, 0, 1], j.int32), sizes,
                                        engine_binding=binding)

        def check(count):
            leaf = np.asarray(state.party_order).reshape(4, 6)
            np.testing.assert_array_equal(np.where(np.arange(6) < np.asarray(sizes)[:, None], leaf, -1),
                                          np.asarray(order.request_to_physical))
            self.assertTrue(np.asarray(order.admitted).all())
            self.assertEqual(np.asarray(order.generation).tolist(), count)
            self.assertTrue(np.asarray(self.po.state_valid(state)).all())
        count = [0] * 4
        check(count)
        for action in ([4, 0], [5, 4], [0, 0], [4, 5], [5, 4]):
            before = np.asarray(state.active).reshape(4)
            state = self.play(state, self.chance(2), actions=[action, action])
            after = np.asarray(state.active).reshape(4)
            self.assertEqual((before != after).tolist(), [a >= 4 for a in action] * 2)
            order = ledger.install_switch(order, ledger.SwitchInstalled(
                order.stream_id, order.owner_side, binding, order.generation, j.asarray(before != after),
                j.asarray(before, j.int32), j.asarray(after, j.int32)))
            count = [c + int(b != a) for c, b, a in zip(count, before, after)]
            check(count)


class SourceTests(unittest.TestCase):
    def test_t10_one_writer_one_rule_and_no_ledger_in_the_mechanics(self):
        """Only party_order.install_side replaces the leaf; only state construction and the validated decoder build it."""
        replaced, constructed = set(), set()
        for path in sorted((ROOT / 'gpu_engine').glob('*.py')):
            source = path.read_text(encoding='utf-8')
            if 'party_order' not in source:
                continue
            for node in ast.walk(ast.parse(source)):
                if isinstance(node, ast.Call) and any(k.arg == 'party_order' for k in node.keywords):
                    if isinstance(node.func, ast.Attribute) and node.func.attr == '_replace':
                        replaced.add(path.name)
                    elif isinstance(node.func, ast.Name) and node.func.id == 'BattleState':
                        constructed.add(path.name)
        self.assertEqual(replaced, {'party_order.py'})
        self.assertEqual(constructed, {'state.py', 'finite_gameplay_comparison.py'})
        for name in ('transition.py', 'phazing.py', 'party_order.py', 'special_damage.py'):
            tree = ast.parse((ROOT / 'gpu_engine' / name).read_text(encoding='utf-8'))
            imported = {alias.name.split('.')[-1] for node in ast.walk(tree)
                        if isinstance(node, (ast.Import, ast.ImportFrom)) for alias in node.names}
            imported |= {(node.module or '').split('.')[-1] for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)}
            self.assertNotIn('engine_request_order', imported, name)
        transition = (ROOT / 'gpu_engine/transition.py').read_text(encoding='utf-8')
        self.assertEqual(transition.count('party_order.install_side('), 1)
        self.assertEqual((ROOT / 'gpu_engine/phazing.py').read_text(encoding='utf-8').count('party_order.install_side('), 1)
        # The mechanics reader goes through the accessor and its presence mask.
        self.assertIn('party_order.members(work,side)', transition)
        self.assertIn('jnp.where(_party.present,_party.index,-1)', transition)


@unittest.skipUnless(shutil.which('node') and sd.showdown_root(), 'requires node and a built Showdown')
class SimulatorOrderTests(unittest.TestCase):
    SCRIPT = r"""
const {Battle} = require(process.argv[1] + '/dist/sim');
const mon = (name, moves) => ({name, species: 'Snorlax', ability: 'Immunity', item: '', moves, nature: 'Hardy', level: 100,
  gender: 'M', evs: {hp: 0, atk: 0, def: 0, spa: 0, spd: 0, spe: 0}, ivs: {hp: 31, atk: 31, def: 31, spa: 31, spd: 31, spe: 31}});
const names = ['Aa', 'Bb', 'Cc', 'Dd', 'Ee', 'Ff'];
const b = new Battle({formatid: 'gen3customgame', seed: [1, 2, 3, 4],
  p1: {name: 'one', team: names.map(n => mon(n, ['splash']))}, p2: {name: 'two', team: [mon('Zz', ['splash', 'roar'])]}});
if (b.requestState === 'teampreview') b.makeChoices('team 123456', 'team 1');
const rows = [];
const lines = () => { const out = []; for (let i = 0; i < b.log.length; i++) {
  if (b.log[i].startsWith('|split|')) { i++; continue; } out.push(b.log[i]); } return out; };
const row = () => rows.push({order: b.sides[0].pokemon.map(p => p.name), lines: lines()});
row();
for (const [one, two] of [['switch 2', 'move splash'], ['switch 3', 'move splash'], ['switch 2', 'move splash'],
  ['switch 5', 'move roar'], ['move splash', 'move roar']]) { b.makeChoices(one, two); row(); }
b.sides[0].active[0].faint(); b.makeChoices('move splash', 'move splash');
if (b.requestState === 'switch') { row(); b.choose('p1', 'switch 4'); }
row();
process.stdout.write(JSON.stringify(rows));
"""

    def test_t11_the_simulators_party_order_is_the_replayed_order(self):
        """side.pokemon after voluntary switches, drags and a faint replacement, against the replay of the real log's own
        |switch| / |drag| lines. The log names a member by species, so each line's ident supplies the nickname."""
        from gpu_engine import party_order as po
        done = subprocess.run([shutil.which('node'), '-e', self.SCRIPT, str(sd.showdown_root())], capture_output=True,
                              text=True, timeout=120, env=dict(os.environ))
        self.assertEqual(done.returncode, 0, done.stderr)
        rows = json.loads(done.stdout)
        party = rows[0]['order']
        drags = 0
        for row in rows:
            shown = []
            for line in row['lines']:
                parts = line.split('|')
                if len(parts) > 3 and parts[1] in ('switch', 'drag'):
                    parts[3] = parts[2].split(': ', 1)[1] + ', ' + parts[3]
                    line = '|'.join(parts)
                    drags += parts[1] == 'drag'
                shown.append(line)
            order = po.host_history_order(po.host_public_history(shown)[0], party)
            self.assertEqual([party[member] for member in order], row['order'])
        self.assertGreater(drags, 0)
        self.assertNotEqual(rows[-1]['order'], party)


# ------------------------------------------------------------------------------------------------ Beat Up
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BeatUpTests(W17Harness, unittest.TestCase):
    def test_t13_the_real_step_hits_in_the_order_the_real_switches_left(self):
        """A -> B -> C -> A leaves [0,2,1,3,4,5]; a critical second hit identifies the second hitter as member 2."""
        state = self.build([(BEATUP, {})])
        for action in ([4, 0], [5, 0], [4, 0]):
            state = self.play(state, self.chance(1), actions=[action])
        self.assertEqual(self.orders(state, 0), [[0, 2, 1, 3, 4, 5]])
        out = self.play(state, self.chance(1, effect0=0))
        self.assertEqual(self.loss(out), [sum(beat_up_hit(p, crit=p == 2) for p in range(6))])
        # Negative control: the identity order (active 0 alone would suggest it) makes member 1 second.
        wrong = sum(beat_up_hit(p, crit=p == 1) for p in range(6))
        self.assertNotEqual(self.loss(out), [wrong])
        fresh = self.play(self.build([(BEATUP, {})]), self.chance(1, effect0=0))
        self.assertEqual(self.loss(fresh), [wrong])

    def test_who_hits(self):
        """0 everyone; 1 a poisoned and a fainted ally do not; 2 a poisoned user does not hit but its allies do; 3 only the
        user; 4 nobody (no damage); 5 a three-member party."""
        poison = lambda *members: {'status': [((0, p), self.m.PSN) for p in members]}
        lanes = [(BEATUP, {}), (BEATUP, w05.merge(poison(1), {'hp': [((0, 2), 0)]})), (BEATUP, poison(0)),
                 (BEATUP, poison(1, 2, 3, 4, 5)), (BEATUP, poison(0, 1, 2, 3, 4, 5)), (BEATUP, short_party(0, 3))]
        hitters = [range(6), (0, 3, 4, 5), range(1, 6), (0,), (), range(3)]
        out = self.play(self.build(lanes), self.chance(6))
        counts = self.update_counts(6)
        self.assertEqual(self.loss(out), [sum(beat_up_hit(p) for p in who) for who in hitters])
        self.assertEqual([c for i, c in enumerate(counts) if i != 4], [len(w) for i, w in enumerate(hitters) if i != 4])
        self.assertTrue((np.asarray(out.pp)[:, 0, 0, 0] == 9).all())

    def test_a_beat_up_without_a_hitter_reads_no_critical_or_damage_draw(self):
        lanes = [(BEATUP, {'status': [((0, p), self.m.PSN) for p in range(6)]})]
        outs = [self.play(self.build(lanes), self.chance(1, crit=crit, roll=roll)) for crit, roll in ((15, 15), (0, 0))]
        self.assertEqual([self.loss(out) for out in outs], [[0], [0]])

    def test_q12_three_member_party_in_its_current_order(self):
        """[0,2,1,3,4,5] of three: absent members add no hit; a fainted present member is excluded; order kept."""
        order = order_edit(0, [0, 2, 1, 3, 4, 5])
        lanes = [(BEATUP, w05.merge(short_party(0, 3), order)),
                 (BEATUP, w05.merge(short_party(0, 3), order, {'hp': [((0, 2), 0)]}))]
        state = self.build(lanes)
        out = self.play(state, self.chance(2, effect0=0))
        self.assertEqual(self.update_counts(2), [3, 2])
        self.assertEqual(self.loss(out), [beat_up_hit(0) + beat_up_hit(2, crit=True) + beat_up_hit(1),
                                          beat_up_hit(0) + beat_up_hit(1, crit=True)])
        # W25's Assist reads the same accessor: absent positions are not members, a fainted present one still is, and the
        # move slots gathered through it keep duplicates and position order.
        import jax.numpy as j
        members = self.po.members(state, j.asarray([0, 0]))
        self.assertEqual(np.asarray(members.present).tolist(), [[True] * 3 + [False] * 3] * 2)
        self.assertEqual(np.asarray(members.index)[:, :3].tolist(), [[0, 2, 1]] * 2)

    def test_t18_six_hitters_read_columns_7_and_8(self):
        """Hit 6 crits on column 7 and rolls on column 8. No hit-6 contact exists: Rough Skin costs the user nothing."""
        cases = [({}, beat_up_hit(5)), ({7: 0}, beat_up_hit(5, crit=True)), ({8: 0}, beat_up_hit(5, roll=85)),
                 ({7: 0, 8: 0}, beat_up_hit(5, crit=True, roll=85))]
        mh = np.concatenate([w05.multihit_rows(1, cols) for cols, _ in cases])
        out = self.play(self.build([(BEATUP, w05.foe_ability(w05.ROUGHSKIN))] * 4), self.chance(4, mh=mh))
        first_five = sum(beat_up_hit(p) for p in range(5))
        self.assertEqual(self.loss(out), [first_five + last for _, last in cases])
        self.assertEqual(self.update_counts(4), [6] * 4)
        self.assertEqual(self.at(out, 'hp', 0).tolist(), [320] * 4)
        # Five hitters leave both columns unread.
        five = {'status': [((0, 5), self.m.PSN)]}
        out = self.play(self.build([(BEATUP, five)] * 4), self.chance(4, mh=mh))
        self.assertEqual(self.loss(out), [first_five] * 4)

    def test_the_hit_loop_rules_apply_to_each_hit(self):
        """0 a Substitute takes hits until it breaks, then the Pokemon does; 1 a KO stops the loop; 2 Endure holds at 1;
        3 Mirror Coat returns twice the last hit; 4 Protect blocks the move."""
        per_hit = [beat_up_hit(p) for p in range(6)]
        lanes = [(BEATUP, w05.sub(20)), (BEATUP, w05.hp(target=per_hit[0] + per_hit[1])),
                 (BEATUP, w05.merge(w05.hp(target=20), w05.ENDURES)),
                 (BEATUP, {'moves': [((1, 0, 0), w05.MIRRORCOAT)]}), (BEATUP, w05.PROTECTS)]
        out = self.play(self.build(lanes), self.chance(5))
        shield, real = 20, 0
        for damage in per_hit:
            if shield > 0:
                shield = max(0, shield - damage)
            else:
                real += damage
        target = self.at(out, 'hp', 1).tolist()
        self.assertEqual(target, [320 - real, 0, 1, 320 - sum(per_hit), 320])
        self.assertEqual(int(self.at(out, 'substitute_hp', 1)[0]), 0)
        self.assertEqual(self.at(out, 'hp', 0).tolist(), [320, 320, 320, 320 - 2 * per_hit[-1], 320])
        counts = self.update_counts(5)
        self.assertEqual((counts[0], counts[1], counts[3], counts[4]), (6, 2, 6, 0))

    def test_stages_types_and_transform_do_not_change_beat_up(self):
        """The species' base stats replace the stats: stages, a Ghost or Dark target and the user's own type do nothing, and
        a transformed user still hits with its original species."""
        lanes = [(BEATUP, {}), (BEATUP, {'boosts': [((0, 0, 2), 6), ((1, 0, 3), 6)]}),
                 (BEATUP, {'types': [((1, 0, 0), GHOST)]}), (BEATUP, {'types': [((0, 0, 0), DARK), ((1, 0, 0), DARK)]}),
                 (BEATUP, {'transformed': [((0,), True)], 'transform_species': [((0,), 5)]})]
        out = self.play(self.build(lanes), self.chance(5))
        self.assertEqual(self.loss(out), [sum(beat_up_hit(p) for p in range(6))] * 5)


# ------------------------------------------------------------------------------------------------ refusal
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RefusalTests(W17Harness, unittest.TestCase):
    INVALID = {'duplicate': ([0, 0, 2, 3, 4, 5], {}), 'out of range': ([0, 1, 2, 3, 4, 9], {}),
               'active mismatched': ([1, 0, 2, 3, 4, 5], {}), 'absent swapped': ([0, 1, 2, 4, 3, 5], short_party(0, 3)),
               'poisoned': (POISONED, {})}

    def lanes(self, move, extra=None):
        return [(move, w05.merge(order_edit(0, order), edits, extra or {})) for order, edits in self.INVALID.values()]

    def test_t14_a_selected_beat_up_refuses_and_no_later_installation_repairs_the_row(self):
        n = len(self.INVALID)
        state = self.build(self.lanes(BEATUP))
        self.assert_refused(state, self.chance(n), [[0, 0]] * n)
        self.assertTrue(np.asarray(self.raw(state, self.chance(n), [[0, 0]] * n).invalid_actions).all())
        # The other side's Beat Up reads its own, valid order; a turn without a reader runs on an invalid order.
        foe = self.play(self.build(self.lanes(SPLASH, {'moves': [((1, 0, 0), BEATUP)]})), self.chance(n))
        self.assertTrue((self.at(foe, 'hp', 0) < 320).all())
        for action in ([4, 0], [4, 0]):
            state = self.play(state, self.chance(n), actions=[action] * n)
            self.assertFalse(np.asarray(self.po.state_valid(state))[:, 0].any(), self.orders(state, 0))
        self.assert_refused(state, self.chance(n), [[0, 0]] * n)

    def test_t15_a_suspended_queued_beat_up_refuses_before_any_work(self):
        """Side 0 passes; side 1's Beat Up is queued. The resumed step refuses on side 1's invalid order, before side 0's
        replacement is installed, and runs on the valid one."""
        import jax.numpy as j
        paused = self.play(self.build([(BATONPASS, {'moves': [((1, 0, 0), BEATUP)]})]), self.chance(1))
        self.assertTrue(bool(paused.pending_residual[0]))
        for label, (order, edits) in self.INVALID.items():
            if edits:
                continue
            with self.subTest(label):
                broken = paused._replace(party_order=paused.party_order.at[0, 1].set(j.asarray(order, j.int32)))
                self.assert_refused(broken, self.chance(1), [[4, 0]])
        done = self.play(paused, self.chance(1), actions=[[4, 0]])
        self.assertEqual(np.asarray(done.active).tolist(), [[1, 0]])
        self.assertEqual(int(done.hp[0, 0, 1]),
                         320 - sum(sd.beat_up_reference(100, a, SPECIES_DATA['pikachu'][2], False, 100) for a in ATTACK))

    def test_t15_reachable_callers_refuse(self):
        """Sleep Talk with Beat Up in another slot, whatever it would pick; an Encore in force on Beat Up; and a faster
        foe's Encore this turn. Controls: the same three turns run on a valid order (so the order is what refuses), and
        Sleep Talk without Beat Up runs on the poisoned one."""
        poisoned = order_edit(0, POISONED)
        asleep = {'status': [((0, 0), self.m.SLP)], 'status_counter': [((0, 0), 3)]}
        slot1 = {'moves': [((0, 0, 1), BEATUP)]}
        last = {'last_action_kind': [((0,), 2)], 'last_action_index': [((0,), 1)], 'last_move': [((0, 0), BEATUP)]}
        locked = {'encore_move': [((0, 0), BEATUP)], 'encore_counter': [((0, 0), 3)]}
        encored = {'moves': [((1, 0, 0), ENCORE)], 'stats': [((1, 0, 5), 400)]}
        for label, move, edits, action in (('sleep talk', SLEEPTALK, w05.merge(asleep, slot1), [0, 0]),
                                           ('encore in force', SPLASH, w05.merge(slot1, last, locked), [1, 0]),
                                           ('encore this turn', SPLASH, w05.merge(slot1, last, encored), [0, 0])):
            with self.subTest(label):
                self.assert_refused(self.build([(move, w05.merge(edits, poisoned))]), self.chance(1), [action])
                self.play(self.build([(move, edits)]), self.chance(1), actions=[action])
        self.play(self.build([(SLEEPTALK, w05.merge(poisoned, asleep))]), self.chance(1))

    def test_torment_forces_struggle_without_reading_beat_up_data(self):
        from gpu_engine.restrictions import TORMENT
        table = self.t.tables_from_metadata(transition_metadata(species_data=None))
        self.assertFalse(bool(table.special_damage.species_ready))
        edits = w05.merge(order_edit(0, POISONED), {
            'pp': [((0, 0, slot), 0) for slot in (1, 2, 3)],
            'last_move': [((0, 0), BEATUP)], 'volatile': [((0, 0), TORMENT)]})
        state = self.build([(BEATUP, edits)])
        out = self.play(state, self.chance(1), table=table)
        self.assertEqual(int(out.last_move[0, 0, 0]), MOVES.index('struggle'))
        self.assertEqual(int(out.pp[0, 0, 0, 0]), 10)
        self.assertLess(int(out.hp[0, 1, 0]), 320)

    def test_production_pool_species_and_both_readers(self):
        meta = json.loads((HERE / 'fixtures/kernel_witness/part1_pool_metadata.json').read_text())
        # Unmodified production pool metadata carries no species weight/base-stat columns; wire_from_metadata binds the committed dex table directly.
        self.assertTrue(bool(self.sd.wire_from_metadata(meta).species_ready))
        # part1_pool_metadata.json predates W07 and carries three uncensused CAP moves without Showdown Gen 3 targets; fill only those three (never species data).
        meta_with_targets = dict(meta, moves=[
            (dict(row, target='normal') if isinstance(row, dict) and row.get('id') in ('paleowave', 'polarflare', 'shadowstrike') and not row.get('target') else row)
            for row in meta['moves']
        ])
        table = self.t.tables_from_metadata(meta_with_targets)
        rules = table.special_damage
        self.assertTrue(bool(rules.species_ready))
        names = meta['vocabulary']['species']
        rows = self.sd.load_species_data()
        self.assertEqual(len(rows), 419)
        self.assertEqual(set(names) - {'_none', 'missingno'}, set(rows))
        for name, expected in sd.SPECIES_DATA.items():
            self.assertEqual(tuple(rows[name]), expected)
        np.testing.assert_array_equal(np.stack([rules.weight_hg, rules.base_atk, rules.base_def], axis=1),
                                      [rows.get(name, [0, 0, 0]) for name in names])
        moves = meta['vocabulary']['moves']
        state = self.build([(moves.index(name), {}) for name in ('lowkick', 'beatup')])
        state = state._replace(moves=state.moves.at[:, 1].set(moves.index('splash')))
        out = self.play(state, self.chance(2), table=table)
        self.assertTrue((self.at(out, 'hp', 1) < 320).all())
        np.testing.assert_array_equal(out.last_move[:, 0, 0], state.moves[:, 0, 0, 0])

    def test_explicit_species_overrides_never_fall_back_to_the_dex(self):
        meta = dict(vocabulary=dict(moves=MOVES), species_names=['', 'pikachu'])
        for override in (dict(species_data={'pikachu': (123, 45, 67)}),
                         dict(species_weighthg=[0, 123], species_base_atk=[0, 45], species_base_def=[0, 67])):
            rules = self.sd.wire_from_metadata(dict(meta, **override))
            self.assertTrue(bool(rules.species_ready))
            self.assertEqual([int(col[1]) for col in (rules.weight_hg, rules.base_atk, rules.base_def)], [123, 45, 67])
        for override in (dict(species_table=None), dict(species_data={}), dict(species_weighthg=[0, 123])):
            self.assertFalse(bool(self.sd.wire_from_metadata(dict(meta, **override)).species_ready))

    def test_missing_species_rows_refuse_low_kick_and_beat_up_only(self):
        from gpu_engine import transition
        meta = transition_metadata(species_data=None)      # 'authored' is in no simulator file
        table = transition.tables_from_metadata(meta)
        self.assertFalse(bool(table.special_damage.species_ready))
        self.assert_refused(self.build([(LOWKICK, {}), (BEATUP, {})]), self.chance(2), [[0, 0]] * 2, table)
        out = self.play(self.build([(FURYCUTTER, {}), (HIGHJUMPKICK, {})]), self.chance(2), table=table)
        self.assertTrue((self.at(out, 'hp', 1) < 320).all())


# ------------------------------------------------------------------------------------------------ the other four moves
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LowKickTests(W17Harness, unittest.TestCase):
    def test_power_by_the_targets_weight(self):
        """Each target species, and a transformed target, which weighs its donor's weight."""
        lanes = [(LOWKICK, {'species': [((1, 0), k)]}) for k in range(1, 7)]
        lanes.append((LOWKICK, {'transformed': [((1,), True)], 'transform_species': [((1,), 5)]}))
        want = [sd.low_kick_reference(SPECIES_DATA[name][0]) for name in SPECIES[1:]] + [120]
        self.assertEqual(want, [100, 20, 20, 80, 120, 60, 120])
        state = self.build(lanes)
        out = self.loss(self.play(state, self.chance(7)))
        for lane, power in enumerate(want):
            with self.subTest(lane=lane, power=power):
                self.assertEqual(out[lane], self.loss(self.play(state, self.chance(7), self.static(LOWKICK, power)))[lane])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class FuryCutterTests(W17Harness, unittest.TestCase):
    def leaves(self, state, lane=0):
        return (int(state.fury_cutter_mult[lane, 0, 0]), int(state.fury_cutter_turns[lane, 0, 0]))

    def test_consecutive_hits_double_up_to_160(self):
        import jax.numpy as j
        fresh = self.build([(FURYCUTTER, {})])
        state = fresh
        for power, multiplier in ((10, 2), (20, 4), (40, 8), (80, 16), (160, 16), (160, 16)):
            state = self.play(state._replace(hp=j.full_like(state.hp, 320)), self.chance(1))
            with self.subTest(power=power):
                self.assertEqual(self.loss(state), self.loss(self.play(fresh, self.chance(1), self.static(FURYCUTTER, power))))
                self.assertEqual(self.leaves(state), (multiplier, 1))

    def test_what_ends_or_holds_the_multiplier(self):
        """From multiplier 4 with one turn left: a miss, another move and a Protect let it lapse; a Substitute hit deals
        damage without doubling and does not renew it. From nothing, a Substitute hit starts it at 1."""
        held = {'fury_cutter_mult': [((0, 0), 4)], 'fury_cutter_turns': [((0, 0), 1)]}
        lanes = [(FURYCUTTER, held), (FURYCUTTER, held), (SPLASH, held), (FURYCUTTER, w05.merge(held, w05.PROTECTS)),
                 (FURYCUTTER, w05.merge(held, w05.sub(80))), (FURYCUTTER, w05.sub(80)),
                 (FURYCUTTER, w05.hp(target=1))]
        out = self.play(self.build(lanes), self.chance(7, accuracy=[0, 99, 0, 0, 0, 0, 0]))
        self.assertEqual([self.leaves(out, i) for i in range(6)], [(8, 1), (0, 0), (0, 0), (0, 0), (0, 0), (1, 1)])
        self.assertEqual(self.leaves(out, 6)[0], 2)          # a KO still runs onHit
        self.assertTrue((self.at(out, 'substitute_hp', 1)[4:6] < 80).all())
        self.assertEqual(self.at(out, 'hp', 1)[4:6].tolist(), [320, 320])

    def test_a_faint_clears_the_leaves(self):
        held = {'fury_cutter_mult': [((0, 0), 4)], 'fury_cutter_turns': [((0, 0), 2)], 'moves': [((1, 0, 0), TACKLE)]}
        out = self.play(self.build([(SPLASH, w05.merge(held, w05.hp(user=1)))]), self.chance(1))
        self.assertEqual((int(self.at(out, 'hp', 0)[0]), self.leaves(out)), (0, (0, 0)))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class KickTests(W17Harness, unittest.TestCase):
    def test_landing_and_crashing(self):
        """The crash is half the kick's own damage, at least 1, at most half the TARGET's max HP, whenever the kick reached
        the target and did not land, unless the target is immune to Fighting (Foresight removes a Ghost's immunity)."""
        from gpu_engine import transition
        foresight = {'volatile': [((1, 0), transition._W05_FORESIGHT)]}
        ghost = {'types': [((1, 0, 0), GHOST)]}
        frail = lambda h: {'hp': [((1, 0), h)], 'max_hp': [((1, 0), h)]}
        fighting_wall = w05.merge({'types': [((1, 0, 0), FIGHTING)]}, w05.foe_ability(WONDERGUARD))
        for move, power in ((HIGHJUMPKICK, 85), (JUMPKICK, 70)):
            # A Normal target takes 2x: tr(tr(42 * BP) / 50) + 2, doubled; the neutral damage is one half of it.
            neutral = 42 * power // 50 + 2
            full = 2 * neutral
            lanes = [((move, {}), 0, full, 0), ((move, {}), 99, 0, full // 2), ((move, ghost), 99, 0, 0),
                     ((move, ghost), 0, 0, 0), ((move, w05.merge(ghost, foresight)), 99, 0, neutral // 2),
                     ((move, w05.merge(ghost, foresight)), 0, neutral, 0), ((move, w05.PROTECTS), 0, 0, full // 2),
                     ((move, frail(40)), 99, 0, 20), ((move, frail(1)), 99, 0, 0),
                     ((move, w05.sub(80)), 0, 0, 0), ((move, fighting_wall), 0, 0, neutral // 2)]
            state = self.build([lane for lane, *_ in lanes])
            start = np.asarray(state.hp)[:, 1, 0]
            out = self.play(state, self.chance(len(lanes), accuracy=[roll for _, roll, _, _ in lanes]))
            with self.subTest(move=MOVES[move]):
                self.assertEqual((start - self.at(out, 'hp', 1)).tolist(), [dealt for *_, dealt, _ in lanes])
                self.assertEqual((320 - self.at(out, 'hp', 0)).tolist(), [crash for *_, crash in lanes])

    def test_a_crash_can_ko_its_user(self):
        out = self.play(self.build([(HIGHJUMPKICK, w05.hp(user=10))]), self.chance(1, accuracy=99))
        self.assertEqual((int(self.at(out, 'hp', 0)[0]), int(self.at(out, 'hp', 1)[0])), (0, 320))
        self.assertEqual(self.orders(out, 0), [IDENTITY])

    def test_a_zero_crash_is_still_a_damage_event(self):
        """The seam contract: CrashEvent.applies, not a positive loss, is the Damage event."""
        import jax.numpy as j
        amount = self.sd.crash_damage(j.asarray([73]), j.asarray([1]))
        event = self.sd.crash_event(j.asarray([320]), amount, applies=j.asarray([True]))
        self.assertEqual((int(event.amount[0]), bool(event.applies[0]), bool(event.lethal[0])), (0, True, False))


# ------------------------------------------------------------------------------------------------ W05 unchanged
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class OldMembersUnchangedTests(W17Harness, unittest.TestCase):
    def test_t19_every_w05_row_is_the_same_with_and_without_the_w17_table(self):
        """Every member, Double Kick and Bonemerang against a contact ability, with live and with zero columns 7 / 8, and a
        KO part way: the whole successor and the number of hits run agree with the table without special_damage."""
        members = [w05.MOVES.index(n) for n in w05.W05_MOVES] + [w05.DOUBLEKICK, w05.BONEMERANG]
        lanes = [(move, w05.merge(w05.foe_ability(ability), w05.hp(target=target)))
                 for move in members for ability, target in ((w05.ROUGHSKIN, 320), (w05.EFFECTSPORE, 320), (0, 40))]
        n, state = len(lanes), self.build(lanes)
        old = self.table._replace(special_damage=None)
        for label, cols in (('columns 7/8 live', {7: 0, 8: 3, 12: 4, 13: 2}), ('columns 7/8 neutral', {12: 4, 13: 2})):
            with self.subTest(label):
                chance = self.chance(n, mh=w05.multihit_rows(n, cols))
                new_state, new_counts = self.play(state, chance), self.update_counts(n)
                old_state, old_counts = self.play(state, chance, table=old), self.update_counts(n)
                self.assert_same_state(new_state, old_state)
                self.assertEqual(new_counts, old_counts)
                self.assertLessEqual(max(new_counts), 5)


class ChanceDeclarationTests(unittest.TestCase):
    """T18 on the host planners: no JAX step."""
    TABLE = {'special_damage': {'beat_up': [False, True, False, False], 'low_kick': [False, False, False, True],
                                'species_ready': True},
             'multihit': {'hits': [0, 0, -1, 0], 'contact_per_hit': [False] * 4}, 'damage_moves': {'hits': [1, 1, -1, 1]}}

    @staticmethod
    def planners():
        from gpu_engine import chance_consumers, phase_d_chance
        return chance_consumers, phase_d_chance

    @staticmethod
    def roll_columns(planner, table, move, living=6):
        hits = planner._multihit_hits(table, move, living=living)
        return {c for hit, columns in planner.MULTIHIT_ROLL_COLUMNS.items() if hits >= hit for c in columns}

    def test_t18_hit_six_is_declared_for_beat_up_and_nothing_else(self):
        for planner in self.planners():
            with self.subTest(planner=planner.__name__):
                self.assertEqual(self.roll_columns(planner, self.TABLE, 1), set(range(1, 9)))
                self.assertEqual(self.roll_columns(planner, self.TABLE, 1, living=5), set(range(1, 7)))
                self.assertEqual(self.roll_columns(planner, self.TABLE, 2), set(range(1, 7)))
                self.assertEqual(planner._multihit_seats(self.TABLE, [{1}, {3}]), ((1,), ()))
                for columns in (planner.MULTIHIT_CONTACT_COLUMNS, planner.MULTIHIT_SLEEP_COLUMNS,
                                planner.MULTIHIT_ACCURACY_COLUMNS, planner.MULTIHIT_SECONDARY_COLUMNS):
                    self.assertNotIn(6, columns)
                # The mutant that keeps the old dormant declaration loses exactly the two columns.
                dormant = {hit: c for hit, c in planner.MULTIHIT_ROLL_COLUMNS.items() if hit != 6}
                with mock.patch.object(planner, 'MULTIHIT_ROLL_COLUMNS', dormant):
                    self.assertEqual(self.roll_columns(planner, self.TABLE, 1), set(range(1, 7)))

    def planner_fixture(self):
        class Plans(w05.PlannerTests):
            EXTRA = w05.PlannerTests.EXTRA + ('beatup',)
            POWER = dict(w05.PlannerTests.POWER, beatup=(10, 100))
        Plans.setUpClass()
        plans = Plans('plan')
        names = list(plans.fixture()[1]['vocabulary']['moves'])
        names += [name for name in Plans.EXTRA if name not in names]

        def edit(ready):
            def apply(table):
                table['special_damage'] = {'beat_up': [n == 'beatup' for n in names],
                                           'low_kick': [n == 'lowkick' for n in names], 'species_ready': ready}
            return apply
        return plans, edit

    def test_t18_the_real_plan_declares_columns_7_and_8(self):
        plans, edit = self.planner_fixture()
        for planner in self.planners():
            with self.subTest(planner=planner.__name__):
                plan = plans.plan(planner, 'beatup', edit=edit(True), cap=plans.BIG)
                self.assertIsInstance(plan, planner.ConsumerPlan, plan)
                self.assertEqual((plans.active_columns(plan, 0), plans.active_columns(plan, 1)), (set(range(1, 9)), set()))
                old = plans.plan(planner, 'armthrust', edit=edit(True), cap=plans.BIG)
                self.assertEqual(plans.active_columns(old, 0), set(range(7)))
                refused = plans.plan(planner, 'beatup', edit=edit(False), cap=plans.BIG)
                self.assertEqual(plans.codes(refused), ['SPECIAL_DAMAGE_SPECIES_UNAVAILABLE'])


# ------------------------------------------------------------------------------------------------ identity and storage
class FutureIdentityTests(unittest.TestCase):
    """T12 and T17 on the authored correspondence fixture (no native engine)."""
    def root(self, order=(2, 0, 1, 3, 4, 5), active=2):
        import test_gpu_engine_future_state as fs
        from gpu_engine import future_state as f
        data, meta = fs.action_fixture()
        data['active'][0] = active
        data['party_order'] = [list(order), list(IDENTITY)]
        native = f.native_input_from_jax(data, None, meta, module=fs.FAKE)
        self.assertIsInstance(native, f.NativeInput, native)
        return f, data, meta, native

    def test_t12_two_orders_of_one_physical_state_are_two_futures(self):
        from gpu_engine import conditioned_future as cf
        keys, complete = [], []
        saved = dict(saved_residual_ties=(0,) * 8, saved_multihit=((0,) * 20,) * 2,
                     saved_delayed_accuracy=(0, 0), saved_lock_fatigue=(0, 0), saved_item_pick=(0, 0),
                     saved_quick_claw=-1, saved_held_extra=((0,) * 15,) * 2,
                     saved_crit_third=cf._NO_CRIT_THIRD, last_item=(0, 0), saved_conversion_type=(0, 0), saved_bounce_accuracy=(0, 0))
        for order in ((2, 0, 1, 3, 4, 5), (2, 1, 0, 3, 4, 5)):
            f, data, meta, native = self.root(order)
            future = f.canonical_jax_future(data, None, meta, certificate=native.certificate)
            self.assertIsInstance(future, f.CanonicalFuture, future)
            self.assertEqual(sum(name.startswith('party_order[') for name, _ in future.key), 12)
            keys.append(dict(future.key))
            complete.append(dict(cf._complete_key(future, (), cf._NO_BLOCK, (0, 0), (0, 0), **saved).key))
            own = f.canonical_native_future(native.state, native.certificate, installations=f.no_installation())
            self.assertEqual(own.key, future.key)
        for left, right in (keys, complete):
            self.assertEqual({k for k in left if left[k] != right[k]}, {'party_order[0][1]', 'party_order[0][2]'})
        with self.assertRaisesRegex(ValueError, 'PARTY_ORDER_UNAVAILABLE'):
            cf._complete_key(f.CanonicalFuture(key=(), certificate=None), (), cf._NO_BLOCK, (0, 0), (0, 0),
                             **saved)

    def test_t12_a_missing_or_invalid_root_order_refuses_by_name(self):
        import test_gpu_engine_future_state as fs
        from gpu_engine import future_state as f
        for order, code in ((None, 'PARTY_ORDER_UNAVAILABLE'), (POISONED, 'INVALID_PARTY_ORDER'),
                            ([1, 0, 2, 3, 4, 5], 'INVALID_PARTY_ORDER')):
            data, meta = fs.action_fixture()
            data['party_order'] = [order, list(IDENTITY)]
            if order is None:
                del data['party_order']
            out = f.native_input_from_jax(data, None, meta, module=fs.FAKE)
            self.assertIsInstance(out, f.Refused, order)
            self.assertIn(code, {g.code for g in out.gaps})

    def test_t17_the_native_order_comes_from_its_own_evidence(self):
        from gpu_engine.party_order import NATIVE_SUCCESSOR_UNAVAILABLE, InstallEvidence
        f, data, meta, native = self.root()
        state = native.state
        moved = deepcopy(state)
        moved.side_one.active_index = '1' if isinstance(state.side_one.active_index, str) else 1
        switched = (InstallEvidence(switch=1), InstallEvidence())
        out = f.canonical_native_future(moved, native.certificate, installations=switched)
        self.assertIsInstance(out, f.CanonicalFuture, out)
        got = [dict(out.key)[f'party_order[0][{p}]'] for p in range(6)]
        self.assertEqual(got, list_swap([2, 0, 1, 3, 4, 5], 1))
        # A JAX successor with a wrong order cannot reach the native key: the two futures differ in the order alone.
        wrong = deepcopy(data)
        wrong['active'][0], wrong['party_order'][0] = 1, [1, 2, 0, 3, 4, 5]
        jax_key = f.canonical_jax_future(wrong, None, meta, certificate=native.certificate)
        self.assertIsInstance(jax_key, f.CanonicalFuture, jax_key)
        self.assertEqual({path for path, _, _ in f.field_differences(jax_key, out)}, {'party_order[0][1]', 'party_order[0][2]'})
        # Evidence that does not explain the native active refuses by name.
        refused = f.canonical_native_future(moved, native.certificate, installations=f.no_installation())
        self.assertIsInstance(refused, f.Refused)
        self.assertEqual({g.code for g in refused.gaps}, {NATIVE_SUCCESSOR_UNAVAILABLE})

    def test_t17_only_a_proved_installation_sequence_is_applied(self):
        from gpu_engine import party_order as po
        E = po.InstallEvidence
        for active, final, evidence, want in (
                (0, 0, E(), ()), (0, 0, E(drag=True), ()), (0, 3, E(drag=True), (3,)), (0, 1, E(switch=1), (1,)),
                (0, 3, E(switch=1, drag=True), (1, 3)), (0, 0, E(switch=1, drag=True), (1, 0)),
                (0, 0, E(switch=1, interruptible=True), ()), (0, 2, E(switch=po.UNKNOWN_SWITCH), (2,))):
            with self.subTest(active=active, final=final, evidence=evidence):
                self.assertEqual(po.host_native_sequence(active, final, evidence), want)
        for active, final, evidence in (
                (0, 1, E()), (0, 0, E(switch=1)), (0, 2, E(switch=1)), (0, 0, E(switch=0)),
                (0, 0, E(switch=po.UNKNOWN_SWITCH, drag=True)), (0, 0, E(switch=1, drag=True, interruptible=True))):
            with self.subTest(active=active, final=final, evidence=evidence):
                with self.assertRaisesRegex(po.PartyOrderError, po.NATIVE_SUCCESSOR_UNAVAILABLE):
                    po.host_native_sequence(active, final, evidence)
        # A -> B -> A by a switch and a drag is two swaps; the final active alone would call it none.
        orders = po.host_native_successor([(0, 2, 1, 3, 4, 5), IDENTITY], [0, 0], [[1] * 6] * 2, [0, 0],
                                          (E(switch=1, drag=True), E()))
        self.assertEqual(orders, ((0, 2, 1, 3, 4, 5), tuple(IDENTITY)))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class FuryCutterWorldTests(unittest.TestCase):
    def test_device_owner_counters_and_unavailable_chains(self):
        from dataclasses import replace
        from gpu_engine import device_public_world_state as mapping, device_public_worlds as plans
        from test_gpu_engine_device_public_teacher import facts, fixtures

        for owner in (0, 1):
            for foe_knows in (False, True):
                # Keep the synthetic source's fourth slot for Fury Cutter. Avoid the unrelated I2 nature gate.
                source, meta = fixtures.source_fixture()
                meta['vocabulary']['moves'][4] = 'furycutter'
                moves = tuple(meta['vocabulary']['moves'][1:5 if foe_knows else 4])
                source = replace(source, universes={
                    key: replace(u, variants=tuple(replace(v, moves=moves, item='leftovers') for v in u.variants))
                    for key, u in source.universes.items()})
                with mock.patch.object(fixtures, 'source_fixture', return_value=(source, meta)):
                    context, _, starts, tables, recipe = facts(owner)
                state = context.state
                state = state._replace(fury_cutter_mult=state.fury_cutter_mult.at[0, owner, 0].set(2),
                                       fury_cutter_turns=state.fury_cutter_turns.at[0, owner, 0].set(1),
                                       active_turns=state.active_turns.at[0, owner].set(1))
                root = plans.detach_root(context._replace(state=state), tables.source, row=0, owner=owner,
                                         enable_device_worlds=True)
                world = mapping.materialize(root, starts.starts[0], tables, recipe)
                if not foe_knows:
                    self.assertEqual(world.refusals, ())
                    self.assertEqual(int(world.state.fury_cutter_mult[0, owner, 0]), 2)
                    self.assertEqual(int(world.state.fury_cutter_turns[0, owner, 0]), 1)
                    own = dict(root.own)
                    del own['fury_cutter_turns'], own['fury_cutter_mult']
                    world = mapping.materialize(replace(root, own=own), starts.starts[0], tables, recipe)
                self.assertIsNone(world.state)
                self.assertEqual(world.refusals, ('public Fury Cutter chain not materialized',))

    def test_v5_chain_on_either_side_and_exact_zero_controls(self):
        from gpu_engine.v5_hypothetical_state import map_spec
        from pokezero.engine_world import BattleSpec, MoveSpec, PokemonSpec, SideSpec

        def side(name):
            mon = PokemonSpec(id='machamp', level=100, types=('normal',), hp=320, maxhp=320, attack=200,
                              defense=200, special_attack=200, special_defense=200, speed=200,
                              moves=(MoveSpec(id=name, pp=10, disabled=False),), status='none',
                              ability='none', item='none', gender='M', base_types=('normal',))
            return SideSpec(pokemon=(mon,))

        for carrier in (0, 1, None):
            spec = BattleSpec(*(side('furycutter' if seat == carrier else 'splash') for seat in (0, 1)))
            for turn in (1, 2):
                result = map_spec(spec, metadata=transition_metadata(), seed=1, turn=turn,
                                  active_turns=(turn-1, turn-1), happiness=((255,), (255,)),
                                  party_order=(IDENTITY, IDENTITY))
                if turn > 1 and carrier is not None:
                    self.assertIsNone(result.state)
                    self.assertEqual(result.refusals, ('fury-cutter-chain-unavailable',))
                else:
                    self.assertEqual(result.refusals, ())
                    self.assertFalse(np.asarray(result.state.fury_cutter_mult).any())
                    self.assertFalse(np.asarray(result.state.fury_cutter_turns).any())


class ProvenanceTests(unittest.TestCase):
    def test_t16_a_world_uses_its_own_installation_history(self):
        """Two histories of one party that end with the same active give two orders. A donor's order is a valid order, so
        validity alone cannot catch it: the constructed side takes the replay, and a root without one refuses."""
        from gpu_engine import device_public_worlds as plans, party_order as po
        party = ['Snorlax', 'Pikachu', 'Machamp']
        turn = ['|turn|1']
        lead = ['|switch|p1a: Snorlax|Snorlax, M|100/100', '|switch|p2a: Skarmory|Skarmory, F|100/100'] + turn
        show = lambda name, kind='switch': f'|{kind}|p1a: {name}|{name}, M|100/100'
        own = po.host_public_history(lead + [show('Pikachu'), show('Machamp', 'drag'), show('Snorlax')])[0]
        donor = po.host_public_history(lead + [show('Pikachu'), show('Snorlax')])[0]
        orders = [po.host_history_order(names, party) for names in (own, donor)]
        self.assertEqual(orders, [(0, 2, 1, 3, 4, 5), tuple(IDENTITY)])
        self.assertTrue(all(po.host_valid(order, 0, [1, 1, 1, 0, 0, 0]) for order in orders))
        for lines in ([], turn, lead[1:], turn + lead, lead + ['|replace|p1a: Pikachu|Pikachu']):
            with self.subTest(lines=lines), self.assertRaisesRegex(po.PartyOrderError, po.HISTORY_UNAVAILABLE):
                po.host_public_history(lines)
        with self.assertRaisesRegex(po.PartyOrderError, po.HISTORY_UNAVAILABLE):
            po.host_history_order(own, ['Snorlax', 'Pikachu', 'Pikachu'])
        # The device world builder: our own order is copied from our own private root; the opposing one is a public replay.
        self.assertIsNone(plans._foe_order(False, [[IDENTITY, IDENTITY]], 1))
        self.assertEqual(plans._foe_order(True, [[IDENTITY, [0, 2, 1, 3, 4, 5]]], 1), (0, 2, 1, 3, 4, 5))
        self.assertIn('party_order', plans.OWN_SIDE_FIELDS)
        source = (ROOT / 'gpu_engine/device_public_world_state.py').read_text(encoding='utf-8')
        self.assertIn("arrays['party_order'][0, foe] = root.foe_order", source)
        self.assertIn('raise party_order.PartyOrderError(party_order.UNAVAILABLE)', source)
        branch = (ROOT / 'gpu_engine/v5_public_branch.py').read_text(encoding='utf-8')
        self.assertIn('the state order differs from its public history', branch)

    @unittest.skipUnless(HAS_JAX, 'requires JAX')
    def test_q10_the_v5_seed_replay_agrees_after_every_installation(self):
        """v5_public_branch.core seeds its request ledger from its own replay of the public arrivals. After every
        installation that real replay accepts exactly the leaf's order (written out here) and refuses every other order
        of this history with the same active. It then asks for the runtime, which this test does not supply."""
        from types import SimpleNamespace
        from gpu_engine import party_order as po, v5_public_branch as branch
        from gpu_engine.public_inputs import Kind
        from gpu_engine.v5_public_world import HypotheticalRoot

        class Reached(Exception):
            pass

        class Runtime(dict):
            def __missing__(self, key):
                raise Reached(key)
        parties = (['Snorlax', 'Pikachu', 'Machamp', 'Gengar', 'Starmie', 'Zapdos'],
                   ['Skarmory', 'Blissey', 'Swampert', 'Celebi', 'Jirachi', 'Salamence'])
        names = [''] + parties[0] + parties[1]
        steps = [(None, 0, (0, 1, 2, 3, 4, 5)), (Kind.SWITCH, 1, (1, 0, 2, 3, 4, 5)), (Kind.DRAG, 2, (2, 0, 1, 3, 4, 5)),
                 (Kind.SWITCH, 0, (0, 2, 1, 3, 4, 5)), (Kind.SWITCH, 1, (1, 2, 0, 3, 4, 5))]

        def word(kind, side, slot):
            return [int(kind), 0, 0, 0, 0, 0, side, slot]
        # Members 0, 1, 2 appear in that order, so a public encounter slot is the member's own index here.
        words = [word(Kind.SWITCH, 0, 0), word(Kind.SWITCH, 1, 0)]
        leaf = tuple(range(6))
        for count, (kind, incoming, want) in enumerate(steps):
            if kind is not None:
                words.append(word(kind, 0, incoming))
                leaf = po.host_install(leaf, incoming, [1] * 6)
            self.assertEqual(leaf, want)
            shown = max(member for _, member, _ in steps[:count + 1]) + 1
            species = np.zeros((1, 2, 6), np.int32)
            species[0, 0, :shown] = np.arange(1, shown + 1)
            species[0, 1, 0] = 7

            def core(order):
                state = SimpleNamespace(active=np.asarray([[incoming, 0]], np.int32),
                                        party_order=np.asarray([[order, list(range(6))]], np.int32))
                history = SimpleNamespace(stream_id=1, owner=1, frames=[SimpleNamespace(words=[words], valid=[[True] * len(words)])],
                                          catalog=SimpleNamespace(species=SimpleNamespace(names=names)))
                public = SimpleNamespace(mons=SimpleNamespace(species=species))
                world = SimpleNamespace(party_species={'p1': parties[0], 'p2': parties[1]})
                return branch.core(HypotheticalRoot(state, public, world, None, history, None, ''), Runtime())
            with self.subTest(installations=count), self.assertRaises(Reached):
                core(want)
            rest = [member for member in range(6) if member != incoming]
            for wrong in ([incoming] + rest, [incoming] + rest[::-1], [-1] * 6):
                if tuple(wrong) != want:
                    with self.subTest(installations=count, wrong=wrong), \
                            self.assertRaisesRegex(po.PartyOrderError, po.INVALID):
                        core(wrong)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class StorageTests(unittest.TestCase):
    ROSTER = {'species': [[[1, 2, 3, 0, 0, 0], [1, 2, 3, 4, 5, 6]]]}

    def setUp(self):
        import test_gpu_engine_gen3_w04_storage as w04
        from gpu_engine import finite_gameplay_comparison as g, party_order as po
        self.g, self.po, self.packet, self.layout = g, po, w04.packet, w04.layout

    def test_t20_the_generation(self):
        from gpu_engine.state import BattleState
        self.assertEqual(BattleState._fields[108:111], ('fury_cutter_mult', 'fury_cutter_turns', 'party_order'))
        self.assertEqual((len(self.g.STATE_FIELDS), len(self.g.PRE_BOUNCE_ACCURACY_FIELDS), len(self.g.PRE_COPY_FIELDS), len(self.g.PRE_LAST_ITEM_FIELDS),
                          len(self.g.PRE_CRIT_THIRD_FIELDS), len(self.g.PRE_HELD_EXTRA_FIELDS),
                          len(self.g.PRE_PARTY_ORDER_FIELDS)),
                         (121, 120, 115, 114, 113, 111, 108))
        self.assertEqual(self.g.STATE_SCHEMAS[:7],
                         (self.g.STATE_FIELDS, self.g.PRE_BOUNCE_ACCURACY_FIELDS, self.g.PRE_COPY_FIELDS, self.g.PRE_LAST_ITEM_FIELDS,
                          self.g.PRE_CRIT_THIRD_FIELDS, self.g.PRE_HELD_EXTRA_FIELDS, self.g.PRE_PARTY_ORDER_FIELDS))
        for schema in self.g.STATE_SCHEMAS[6:]:
            self.assertFalse(set(self.g.W17_FIELDS) & schema)
            for name in self.g.W17_FIELDS:
                self.assertNotIn(schema | {name}, self.g.STATE_SCHEMAS)
        for name in self.g.W17_FIELDS:
            self.assertNotIn(self.g.STATE_FIELDS - {name}, self.g.STATE_SCHEMAS)

    def test_t20_a_current_packet_round_trips_and_an_invalid_order_refuses(self):
        order = [[[0, 2, 1, 3, 4, 5], [4, 1, 2, 3, 0, 5]]]
        fury = [[[4, 0, 0, 0, 0, 0], [0] * 6]]
        fields = self.g.STATE_FIELDS
        good = dict(self.ROSTER, active=[[0, 4]], party_order=order, fury_cutter_mult=fury, fury_cutter_turns=fury)
        state = self.g.decode_state(self.packet(fields, **good), self.layout(fields))
        self.assertEqual(np.asarray(state.party_order).tolist(), order)
        self.assertEqual(np.asarray(state.fury_cutter_mult).tolist(), fury)
        for label, bad in {'poisoned': [[POISONED, order[0][1]]], 'mismatched': [[order[0][0], IDENTITY]],
                           'absent moved': [[[0, 1, 2, 4, 3, 5], order[0][1]]],
                           'duplicate': [[[0, 0, 2, 3, 4, 5], order[0][1]]]}.items():
            with self.subTest(label), self.assertRaisesRegex(ValueError, 'INVALID_PARTY_ORDER'):
                self.g.decode_state(self.packet(fields, **dict(good, party_order=bad)), self.layout(fields))

    def test_t20_history_decides_an_older_packet(self):
        """The same W05 packet (active 0): no history refuses; a proven fresh constructor and the complete history
        A -> B -> C -> A give different orders; a history that ends elsewhere refuses."""
        fields = self.g.PRE_PARTY_ORDER_FIELDS
        packet, layout = self.packet(fields, **self.ROSTER), self.layout(fields)
        with self.assertRaisesRegex(ValueError, 'PARTY_ORDER_HISTORY_UNAVAILABLE'):
            self.g.decode_state(packet, layout)
        fresh = self.g.decode_state(packet, layout, installations=self.g.FRESH_CONSTRUCTION)
        self.assertEqual(np.asarray(fresh.party_order).tolist(), [[IDENTITY] * 2])
        self.assertEqual(np.asarray(fresh.fury_cutter_mult).tolist(), [[[0] * 6] * 2])
        later = self.g.decode_state(packet, layout, installations=((1, 2, 0), ()))
        self.assertEqual(np.asarray(later.party_order).tolist(), [[[0, 2, 1, 3, 4, 5], IDENTITY]])
        for wrong in (((1,), ()), ((4, 0), ()), ((0,), ())):      # ends at 1; an absent member; the active installed
            with self.subTest(wrong=wrong), self.assertRaisesRegex(ValueError, 'INVALID_PARTY_ORDER'):
                self.g.decode_state(packet, layout, installations=wrong)
        # The empty scaffold is not a battle, but it too needs the caller's explicit empty histories.
        scaffold = self.packet(fields)
        with self.assertRaisesRegex(ValueError, 'PARTY_ORDER_HISTORY_UNAVAILABLE'):
            self.g.decode_state(scaffold, layout)
        empty = self.g.decode_state(scaffold, layout, installations=self.g.FRESH_CONSTRUCTION)
        self.assertEqual(np.asarray(empty.party_order).tolist(), [[IDENTITY] * 2])


class FragmentTests(unittest.TestCase):
    def test_the_five_moves_and_the_generator_contract(self):
        doc = json.loads((ROOT / 'gpu_engine/ported/m11d.json').read_text(encoding='utf-8'))
        self.assertEqual({row['id'] for row in doc['moves']}, set(NEW_MOVES[:5]))
        generator = (ROOT / 'gpu_engine/generate_gen3_special_damage.cjs').read_text(encoding='utf-8')
        from_module = (ROOT / 'gpu_engine/special_damage.py').read_text(encoding='utf-8')
        for constant in ('pokezero.gen3-special-damage-species.v1', '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'):
            self.assertIn(constant, generator)
            self.assertIn(constant, from_module)


if __name__ == '__main__':
    unittest.main()
