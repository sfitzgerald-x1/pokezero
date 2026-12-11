"""CPU-only checks of the private wire contract and sampling/reduction rules."""
import copy
from dataclasses import dataclass
import random
from types import SimpleNamespace as NS
import unittest

from gpu_engine import phase_d_oracle as oracle


def roster(peer='p2'):
    names = ('Metagross', 'Starmie', 'Blissey', 'Vaporeon', 'Gengar', 'Zapdos')
    return [dict(ident=f'{peer}: {name}', details=f'{name}, L80', active=i == 0,
                 condition='120/200' if i == 0 else '200/200', moves=['tackle', 'rest'],
                 baseAbility='pressure', item='leftovers', stats=dict.fromkeys(oracle.STATS, 95))
            for i, name in enumerate(names)]


@dataclass(frozen=True)
class Prices:
    opponent_requested: bool
    opponent_legal: tuple
    joint_values: object


class OracleContract(unittest.TestCase):
    def test_mode_keys_and_verbatim_payload(self):
        action = {'kind': 'switch', 'id': 'p2: Blissey', 'species': 'blissey'}
        for value in (dict(mode='M', action=action), dict(mode='T', team=roster()),
                      dict(mode='MT', action=action, team=roster()), dict(mode='M', action=dict(kind='pass'))):
            before = copy.deepcopy(value)
            oracle.validate(value, 'p1')
            self.assertEqual(before, value)
        for bad in (None, {}, {'mode': []}, dict(mode='S'), dict(mode='M', action=action, team=roster()),
                    dict(mode='MT', action=action), dict(mode='T', team=roster('p1')),
                    dict(mode='M', action=dict(kind='pass', id='')), dict(mode='M', action=dict(kind='move', id='Ice Beam')),
                    dict(mode='M', action=dict(kind='switch', id='p2: Blissey')),
                    dict(mode='M', action=dict(kind='switch', id='metagross', species='metagross')),
                    dict(mode='MT', team=roster(), action=dict(kind='switch', id='p2: Metagross', species='metagross'))):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                oracle.validate(bad, 'p1')

    def test_true_party_rejects_missing_data_and_duplicates(self):
        for patch in (dict(stats=dict(atk=True)), dict(condition='???'), dict(active=True), dict(condition='300/200'),
                      dict(baseAbility=''), dict(ident='p2: Metagross'), dict(details='Metagross, L80')):
            rows = roster()
            rows[1].update(patch)
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                oracle.validate(dict(mode='T', team=rows), 'p1')

    def test_true_start_undoes_request_order_after_repeated_switches(self):
        original = roster()
        rows = original.copy()
        switches = ['metagross']
        for name in ('Zapdos', 'Starmie', 'Zapdos', 'Blissey'):
            i = next(i for i, mon in enumerate(rows) if oracle.species(mon) == name)
            rows[0], rows[i] = rows[i], rows[0]
            switches.append(name.lower())
        self.assertEqual(oracle.starting_team(rows, switches), original)
        with self.assertRaisesRegex(ValueError, 'ACTIVE_MISMATCH'):
            oracle.starting_team(rows, ['starmie'])

    def test_switch_forme_comes_from_the_chosen_slot_and_agrees_with_mt_roster(self):
        rows = roster()
        rows[3].update(ident='p2: Deoxys', details='Deoxys-Defense, L80')
        action = dict(kind='switch', id='p2: Deoxys', species='deoxysdefense')
        self.assertEqual(oracle.switch_species(action), 'deoxysdefense')
        self.assertEqual(oracle.switch_species(action, rows), 'deoxysdefense')
        oracle.validate(dict(mode='MT', action=action, team=rows), 'p1')
        for bad in (dict(action, species='deoxys'), dict(action, id='p2: Blissey')):
            with self.assertRaises(ValueError):
                oracle.validate(dict(mode='MT', action=bad, team=rows), 'p1')
        rows[3]['condition'] = '0 fnt'
        with self.assertRaisesRegex(ValueError, 'ROSTER_MISMATCH'):
            oracle.validate(dict(mode='MT', action=action, team=rows), 'p1')

    def test_draw_prefilter_preserves_literal_switch_forme_and_iv_derived_move(self):
        def start(name, move, ivs=''):
            row = '|'.join([name, '', '', '', move, '', '', '', ivs, '', '', ''])
            return NS(player_teams={'p2': row})
        switch = dict(kind='switch', id='p2: Deoxys', species='deoxysdefense')
        condition = oracle.draw_condition(switch, None, (), 0)
        self.assertFalse(condition.accepts(start('Deoxys', 'rest')))
        self.assertTrue(condition.accepts(start('Deoxys-Defense', 'rest')))
        # All 31 IVs imply Dark 70. All 29 imply Dark 30 (same type bits, lower power bits).
        high = start('Unown-V', 'hiddenpowerdark')
        low = start('Unown-V', 'hiddenpowerdark', '29,29,29,29,29,29')
        for attrs, expected in (({}, (True,True)), ({'type':'dark'}, (True,True)),
                                ({'type':'ice'}, (False,False)), ({'power':30}, (False,True)),
                                ({'type':'dark','power':70}, (True,False))):
            action = dict(kind='move', id='hiddenpower', **attrs)
            cond = oracle.DrawCondition('p2', action, 'Unown-V')
            self.assertEqual(tuple(cond.accepts(draw) for draw in (high,low)), expected)

    def test_exact_forme_and_hidden_power_are_world_specific_in_both_oracle_modes(self):
        at = (0, 1, 0)
        def world(index):
            state = NS(active={(0,1):0}, charge_move={at:0}, recharge_counter={at:0}, moves={at:(1,2,3,0)},
                       species={(0,1,i):i+1 for i in range(6)}, hidden_power_type={at:1}, hidden_power_power={at:70})
            return NS(index=index,state=state,public=NS(own_order={(0,1):range(6)}))
        worlds = (world(0), world(1))
        rows = roster()
        rows[1].update(ident='p2: Deoxys', details='Deoxys-Defense, L80')
        vocab = dict(species=[''] + [oracle.species(m) for m in rows] + ['Deoxys'],
                     moves=['', 'tackle', 'rest', 'hiddenpowerice'], types=['', 'ice', 'fire'])
        price = Prices(True, (True,) * 9, object())
        def resolve(action, mode):
            payload = dict(mode=mode, action=action)
            if mode == 'MT':
                payload['team'] = rows
            return oracle.root_replies([(price, price)], worlds, dict(owner='p1', oracle=payload), vocab)[0]
        switch = dict(kind='switch', id='p2: Deoxys', species='deoxysdefense')
        hp = dict(kind='move', id='hiddenpower')
        for mode in ('M', 'MT'):
            self.assertEqual([p.opponent_legal.index(True) for p in resolve(switch, mode)], [4, 4])
            worlds[1].state.species[0, 1, 1] = 7
            with self.assertRaisesRegex(ValueError, 'ORACLE_ACTION_UNAVAILABLE: world 1'):
                resolve(switch, mode)
            worlds[1].state.species[0, 1, 1] = 2
            self.assertEqual([p.opponent_legal.index(True) for p in resolve(dict(hp, type='ice', power=70), mode)], [2, 2])
            for field, wrong, original, omitted in (('hidden_power_type', 2, 1, 'type'), ('hidden_power_power', 69, 70, 'power')):
                getattr(worlds[1].state, field)[0, 1, 0] = wrong
                exact = dict(hp, type='ice', power=70)
                with self.assertRaisesRegex(ValueError, 'ORACLE_ACTION_UNAVAILABLE: world 1'):
                    resolve(exact, mode)
                with self.assertRaisesRegex(ValueError, oracle.LEGAL_INFEASIBLE):
                    oracle.check_materialized(exact, worlds[1].state, 1, vocab, (True,) * 9, False)
                del exact[omitted]
                self.assertEqual([p.opponent_legal.index(True) for p in resolve(exact, mode)], [2, 2])
                getattr(worlds[1].state, field)[0, 1, 0] = original

    def test_point_mass_matches_each_world_and_preserves_all_child_values(self):
        grid = object()
        base = Prices(True, (True,) * 9, grid)
        action = dict(kind='move', id='rest')
        for lane in (0, 2, 3):
            labels = ['tackle'] * 9
            labels[lane] = 'rest'
            played = oracle.point_mass(base, action, labels, 8)
            self.assertEqual(played.opponent_legal, tuple(i == lane for i in range(9)))
            self.assertIs(played.joint_values, grid)
        self.assertEqual(base.opponent_legal, (True,) * 9)
        for labels in (['tackle'] * 9, ['rest'] * 9):
            with self.assertRaisesRegex(ValueError, 'ORACLE_ACTION_UNAVAILABLE: world 8'):
                oracle.point_mass(base, action, labels, 8)
        waiting = Prices(False, (False,) * 9, grid)
        self.assertIs(oracle.point_mass(waiting, dict(kind='pass'), [], 1), waiting)
        with self.assertRaisesRegex(ValueError, 'PASS_MISMATCH'):
            oracle.point_mass(base, dict(kind='pass'), [], 1)
        with self.assertRaisesRegex(ValueError, 'UNAVAILABLE'):
            oracle.point_mass(waiting, action, ['rest'] * 9, 1)

    def test_sampling_counts_legal_proposals_and_preserves_unrelated_mapper_refusals(self):
        calls = []
        def draw(required):
            calls.append(required)
            return len(calls), None
        def made(state):
            return NS(state=state, refusals=() if state is not None else (oracle.LEGAL_INFEASIBLE + ': move locked',))
        cond = NS(required_species='starmie', action=dict(kind='switch', species='starmie', id='p2: X'),
                  accepts=lambda start: start == 2)
        world, reason, check = oracle.condition_draw(draw, cond, made)
        self.assertEqual((world.state, reason, check['attempts'], check['first_match']), (2, None, 2, False))
        self.assertEqual(calls, [None, 'starmie'])
        calls.clear()
        cond.required_species, cond.action, cond.accepts = None, dict(kind='move', id='recover'), lambda start: True
        world, _, check = oracle.condition_draw(draw, cond, lambda start: made(None if start == 1 else start))
        self.assertEqual((world.state, check['attempts'], check['first_match'], check['legal_rejections']), (2, 2, False, 1))
        self.assertEqual(calls, [None, None])
        for fixed, limit in ((False, oracle.MAX_MOVE_DRAWS), (True, 1)):
            world, reason, check = oracle.condition_draw(draw, cond, lambda _: made(None), fixed_team=fixed)
            self.assertIsNone(world)
            self.assertIn(oracle.LEGAL_INFEASIBLE, reason)
            self.assertEqual((check['attempts'], check['legal_rejections'], check['accepted']), (limit, limit, False))
        other = NS(state=None, refusals=('unrelated mapper refusal',))
        world, _, check = oracle.condition_draw(draw, cond, lambda _: other)
        self.assertIs(world, other)
        self.assertEqual((check['attempts'], check['accepted'], check['first_match']), (1, False, False))

    def test_hidden_switch_conditions_real_sampler_preserving_slot_set_and_gender_variation(self):
        from pokezero.determinization import _sample_hidden_backline
        names = [f'mon{i}' for i in range(150)]
        pool = {name: NS(species=name, variants=[NS(species=name, moves=(move,), ability='pressure', item='leftovers', level=80)
                                                  for move in ('tackle', 'protect')]) for name in names}
        source = NS(universes=pool, universe_for=pool.get, species_metadata={}, move_metadata={})
        cond = NS(required_species=names[-1], action=dict(kind='switch'), accepts=lambda team: any(m.species == names[-1] for m in team))
        slots, sets, genders = set(), set(), set()
        first = proposals = 0
        for seed in range(32):
            rng = random.Random(seed)
            def draw(required):
                return _sample_hidden_backline(set_source=source, used_species=set(), count=5, rng=rng, required_species=required), None
            world, refusal, check = oracle.condition_draw(draw, cond, lambda team: NS(state=team))
            team = world.state
            self.assertIsNone(refusal)
            self.assertEqual(len({m.species for m in team}), 5)
            slot = next(i for i, m in enumerate(team) if m.species == cond.required_species)
            slots.add(slot)
            sets.add(team[slot].moves)
            genders.add(team[slot].gender)
            first += check['first_match']
            proposals += check['attempts']
        self.assertLess(first, 32)
        self.assertEqual(proposals, 64 - first)
        self.assertEqual(slots, set(range(5)))
        self.assertEqual(sets, {('tackle',), ('protect',)})
        self.assertEqual(genders, {'F', 'M'})


if __name__ == '__main__':
    unittest.main()
