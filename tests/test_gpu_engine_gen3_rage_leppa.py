"""Gen 3 Rage and Leppa Berry through the real step, and paired battles against the pinned Showdown.

Engine under test: gpu_engine/transition.py (_rage_hit, _leppa_update and their call sites), over the row and lane functions
of gpu_engine/power_markers.py and gpu_engine/berries.py (tested alone in their own modules), admitted by
gpu_engine/ported/rage_leppa.json.

Simulator rules (Showdown 24c80eef; the citations are those modules' own):
- Rage (data/moves.ts:14556-14587): a hit that is not `false` gives its user the volatile (a Substitute hit included; a miss,
  Protect or an immunity not). Each hit of the foe's non-Status move that reaches the living holder gives Atk +1, at most +6.
  The volatile ends at the holder's next BeforeMove (priority 100, so a blocked move ends it too), on switching out and on
  fainting. The Atk stages stay until the holder leaves.
- Leppa Berry (data/items.ts:3372-3396): at an Update, a living active holder with a slot at 0 PP eats: the first such slot
  becomes min(pp + 10, maxpp).

Unit tests (JAX): the W05 metadata plus Rage, Fire Blast, Thunder Wave and Leppa Berry, on the W03 harness's authored states
(320 HP, side 0 faster, slot 0, 10 PP). Every play uses N lanes, so the whole module compiles one step.
Paired tests (JAX, node and a built 24c80eef checkout in POKEZERO_ENGINE_SHOWDOWN_ROOT, else SKIPPED): scripted
gen3customgame battles through gpu_engine/effect_probe.py; every compared field must match after every request. Each scenario
also pins a Showdown protocol line, so it cannot pass without the effect having happened in the simulator.
"""
import copy
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_effect_probe as probe_fixture  # noqa: E402
import test_gpu_engine_gen3_w05 as w05  # noqa: E402

ROOT = HERE.parent
HAS_JAX = bool(importlib.util.find_spec('jax'))
NODE = shutil.which('node')
ENGINE_COMMIT = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
SHOWDOWN = os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT')
HAS_SHOWDOWN = bool(NODE and SHOWDOWN and (Path(SHOWDOWN) / 'dist' / 'sim' / 'battle.js').is_file())

MOVES = list(w05.MOVES) + ['rage', 'fireblast', 'thunderwave']
(SPLASH, TACKLE, BARRAGE, DOUBLEKICK, TRIPLEKICK, TWINEEDLE, BONEMERANG, PROTECT, BATONPASS, RAGE, FIREBLAST,
 THUNDERWAVE) = (MOVES.index(n) for n in (
     'splash', 'tackle', 'barrage', 'doublekick', 'triplekick', 'twineedle', 'bonemerang', 'protect', 'batonpass', 'rage',
     'fireblast', 'thunderwave'))
ITEMS = list(w05.ITEMS) + ['leppaberry']
LEPPA = ITEMS.index('leppaberry')
RAGE_BIT = 1 << 17                    # docs/gen3/g07_volatile_bits.md section 1.1
SLP = 5
N = 8


def metadata():
    m = copy.deepcopy(w05.transition_metadata())
    pm = {'protect': 1, 'mirror': 1}

    def row(name, power, typ, category, accuracy, flags, pp):
        return dict(id=name, base_power=power, type=typ, source_type=w05.TYPES[typ].title(), category=category, pp=pp,
                    accuracy=accuracy, priority=0, flags=flags)
    m['moves'] += [row('rage', 20, w05.NORMAL, 'Physical', 100, dict(pm, contact=1), 20),      # data/moves.ts:14556-14587
                   row('fireblast', 120, w05.FIRE, 'Special', 85, pm, 5),
                   row('thunderwave', 0, w05.ELECTRIC, 'Status', 100, pm, 20)]
    m['vocabulary'] = dict(m['vocabulary'], moves=list(MOVES), items=list(ITEMS))
    return m


@functools.lru_cache(maxsize=None)
def compiled():
    """(table, jitted step): one compile for the module."""
    import jax
    from gpu_engine import transition
    return transition.tables_from_metadata(metadata()), jax.jit(lambda s, a, t, c: transition.step_with_chance(s, a, t, c))


def raging(side, mon=0):
    return {'volatile': [((side, mon), RAGE_BIT)]}


def foe_move(move):
    return {'moves': [((1, 0, 0), move)]}


def leppa(pp, side=0, slot=0):
    return {'item': [((side, 0), LEPPA)], 'pp': [((side, 0, slot), pp)]}


class Harness(w05.W05Harness):
    """The W05 harness (build / chance / play) over this file's table, without its recorders."""

    @classmethod
    def setUpClass(cls):
        from gpu_engine import mechanics, transition
        from gpu_engine.state import BattleState, empty_state
        cls.t, cls.m, cls.State, cls.empty = transition, mechanics, BattleState, staticmethod(empty_state)
        cls.table, step = compiled()
        cls.step = staticmethod(step)
        cls.updates, cls.drawn = [], []

    @classmethod
    def tearDownClass(cls):
        pass

    def lanes(self, *rows):
        """The state of `rows`, padded with inert Splash lanes to N."""
        self.assertLessEqual(len(rows), N)
        return self.build(list(rows) + [(SPLASH, {})] * (N - len(rows)))

    def atk(self, s, side, mon=0):
        return np.asarray(s.boosts)[:, side, mon, 0].tolist()

    def rage(self, s, side, mon=0):
        return ((np.asarray(s.volatile)[:, side, mon] & RAGE_BIT) != 0).tolist()

    def pp(self, s, side=0, mon=0):
        return np.asarray(s.pp)[:, side, mon].tolist()

    def items(self, s, side=0, mon=0):
        return np.asarray(s.item)[:, side, mon].tolist()


# ---------------------------------------------------------------------------------------------------- admission (no JAX)
class AdmissionTests(unittest.TestCase):
    def test_the_fragment_admits_exactly_rage_and_leppa(self):
        from gpu_engine import ported
        doc = json.loads((ROOT / 'gpu_engine' / 'ported' / 'rage_leppa.json').read_text(encoding='utf-8'))
        self.assertEqual([r['id'] for r in doc['moves']], ['rage'])
        self.assertEqual([r['id'] for r in doc['items']], ['leppaberry'])
        self.assertEqual((doc['abilities'], doc['retires']), ([], []))
        plist = ported.load()
        self.assertIn('rage', plist.admitted('move'))
        self.assertIn('leppaberry', plist.admitted('item'))
        # Wave 4 (m09c.json, i1.json) admits the siblings in its own fragments, while rage_leppa.json lists only rage/leppa.
        self.assertTrue({'charge', 'mudsport', 'watersport'} <= set(plist.admitted('move')))
        self.assertTrue({'cheriberry', 'chestoberry', 'pechaberry', 'rawstberry', 'aspearberry', 'persimberry'}
                        <= set(plist.admitted('item')))

    def test_the_conditional_refusals(self):
        """Leppa beside a move that reads lastItem or changes a slot's maxpp, and Rage beside the unwired hit items."""
        doc = json.loads((ROOT / 'gpu_engine' / 'ported' / 'rage_leppa.json').read_text(encoding='utf-8'))
        self.assertEqual({r['id']: (r['kind'], r['invalid_with']) for r in doc['conditional']},
                         {'rage': ('move', {'items': ['focusband', 'kingsrock']}),
                          'leppaberry': ('item', {'moves': ['recycle', 'sketch', 'mimic']})})

    def test_the_proof_families_are_today(self):
        doc = json.loads((ROOT / 'gpu_engine' / 'proof_families.json').read_text(encoding='utf-8'))
        for family in ('SG-rage', 'I-leppaberry'):
            entry = doc['families'][family]
            self.assertEqual((entry['status'], entry['wire_batch']), ('TODAY', None), family)

    def test_the_probe_compares_the_rage_volatile(self):
        from gpu_engine import effect_probe
        def fields(showdown, engine):
            sd, view = probe_fixture.snapshot(), probe_fixture.view()
            sd['sides'][0]['mons'][0]['volatiles']['names'] = ['rage'] if showdown else []
            view['volatile'][0, 0] = RAGE_BIT if engine else 0
            return [d['field'] for d in effect_probe.compare_lane(view, sd, probe_fixture.VOCAB, mask=probe_fixture.MASK)]
        self.assertEqual((fields(True, True), fields(False, False)), ([], []))
        self.assertEqual((fields(True, False), fields(False, True)), (['0:0:rage'], ['0:0:rage']))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TableTests(unittest.TestCase):
    def test_rows(self):
        table = compiled()[0]
        self.assertEqual(table._fields[41:43], ('power_markers', 'berries'))   # wave 3 appends after them (43, 44)
        self.assertEqual(np.flatnonzero(np.asarray(table.power_markers.rage)).tolist(), [RAGE])
        self.assertEqual(np.flatnonzero(np.asarray(table.berries.leppa)).tolist(), [LEPPA])
        self.assertEqual(np.asarray(table.berries.max_pp)[[TACKLE, FIREBLAST]].tolist(), [16, 8])

    def test_a_vocabulary_without_the_members_builds_neither_table(self):
        from gpu_engine import transition
        table = transition.tables_from_metadata(w05.transition_metadata())
        self.assertIsNone(table.power_markers)
        self.assertIsNone(table.berries)


# ----------------------------------------------------------------------------------------------------------------- Rage
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RageVolatileTests(Harness, unittest.TestCase):
    def test_when_the_user_gains_or_loses_rage(self):
        """Rage by side 0: 0 a hit sets it; 1 a repeat clears it and sets it again; 2 Protect and 3 a Ghost do not set it; 4 a
        Substitute hit does; 5 a KO does. 6 a holder that Tackles and 7 a holder asleep both lose it. (A miss: next test.)"""
        lanes = [(RAGE, {}), (RAGE, raging(0)), (RAGE, foe_move(PROTECT)), (RAGE, {'types': [((1, 0, 0), w05.GHOST)]}),
                 (RAGE, w05.sub(200)), (RAGE, w05.hp(target=1)), (TACKLE, raging(0)),
                 (RAGE, w05.merge(raging(0), {'status': [((0, 0), SLP)], 'status_counter': [((0, 0), 3)]}))]
        self.assertEqual(int(self.m.SLP), SLP)
        s = self.play(self.lanes(*lanes), self.chance(N))
        self.assertEqual(self.rage(s, 0), [True, True, False, False, True, True, False, False])
        self.assertEqual(self.atk(s, 0), [0] * N)

    def test_a_missed_rage_clears_and_does_not_set(self):
        """Rage's accuracy lowered to 50 in the table: roll 49 hits (set), roll 50 misses (the old volatile is gone)."""
        table = self.table._replace(accuracy=self.table.accuracy.at[RAGE].set(50))
        s = self.play(self.lanes((RAGE, raging(0)), (RAGE, raging(0))),
                      self.chance(N, accuracy=[49, 50] + [0] * (N - 2)), table)
        self.assertEqual(self.rage(s, 0)[:2], [True, False])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RageBoostTests(Harness, unittest.TestCase):
    def test_single_hits(self):
        """Side 1 holds Rage and is hit before it moves (Splash, which then ends it). 0 a Tackle gives +1; 1 no volatile, no
        boost; 2 a miss, 3 a Substitute and 4 a Status move give none; 5 +5 becomes +6; 6 +6 stays; 7 Rage itself, used on a
        holder, gives +1."""
        def at(stage):
            return {'boosts': [((1, 0, 0), stage)]}
        hold = raging(1)
        lanes = [(TACKLE, hold), (TACKLE, {}), (TACKLE, hold), (TACKLE, w05.merge(hold, w05.sub(200))), (THUNDERWAVE, hold),
                 (TACKLE, w05.merge(hold, at(5))), (TACKLE, w05.merge(hold, at(6))), (RAGE, hold)]
        s = self.play(self.lanes(*lanes), self.chance(N, accuracy=[0, 0, 99, 0, 0, 0, 0, 0]))
        self.assertEqual(self.atk(s, 1), [1, 0, 0, 0, 0, 6, 6, 1])
        self.assertEqual(self.rage(s, 1)[:4], [False] * 4)
        self.assertEqual(self.atk(s, 0), [0] * N)                      # the attacker is never boosted

    def test_multi_hits_raise_once_per_hit(self):
        """0-3 Barrage's 2, 3, 4 and 5 hits; 4 Twineedle and 5 Double Kick 2; 6 Triple Kick 3; 7 Bonemerang 2."""
        moves = [BARRAGE] * 4 + [TWINEEDLE, DOUBLEKICK, TRIPLEKICK, BONEMERANG]
        rows = w05.multihit_rows(N, {0: [0, 3, 6, 7, 0, 0, 0, 0]})
        s = self.play(self.lanes(*((mv, raging(1)) for mv in moves)), self.chance(N, mh=rows))
        self.assertTrue((self.at(s, 'hp', 1) > 0).all())
        self.assertEqual(self.atk(s, 1), [2, 3, 4, 5, 2, 2, 3, 2])

    def test_only_hits_past_the_substitute_and_below_the_cap_count(self):
        """0 five Barrage hits (21 each) into a 30-HP Substitute: two are absorbed, three count; 1 Bonemerang (44 each) into
        it: one is absorbed, one counts; 2 a Substitute that lasts: none; 3 five hits from +3 stop at +6."""
        lanes = [(BARRAGE, w05.merge(raging(1), w05.sub(30))), (BONEMERANG, w05.merge(raging(1), w05.sub(30))),
                 (BARRAGE, w05.merge(raging(1), w05.sub(300))),
                 (BARRAGE, w05.merge(raging(1), {'boosts': [((1, 0, 0), 3)]}))]
        s = self.play(self.lanes(*lanes), self.chance(N))
        self.assertEqual(self.atk(s, 1)[:4], [3, 1, 0, 6])
        self.assertEqual(self.at(s, 'substitute_hp', 1)[:2].tolist(), [0, 0])

    def test_a_knocked_out_holder_keeps_nothing(self):
        s = self.play(self.lanes((TACKLE, w05.merge(raging(1), w05.hp(target=1)))), self.chance(N))
        self.assertEqual(int(self.at(s, 'hp', 1)[0]), 0)
        self.assertEqual((self.rage(s, 1)[0], self.atk(s, 1)[0]), (False, 0))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RageSequenceTests(Harness, unittest.TestCase):
    def test_repeat_another_move_and_a_switch(self):
        """Turn 1: side 0 Rages, side 1 then Tackles it (+1). Turn 2, Tackled again: 0 Rage once more, +2; 1 Splash ends Rage
        before the hit, still +1; 2 a switch drops both, and the entrant is hit without a boost."""
        s = self.play(self.lanes(*[(RAGE, foe_move(TACKLE))] * 3), self.chance(N))
        self.assertEqual((self.atk(s, 0)[:3], self.rage(s, 0)[:3]), ([1, 1, 1], [True] * 3))
        actions = np.zeros((N, 2), np.int32)
        actions[1, 0], actions[2, 0] = 1, 4                            # slot 1 (Splash); the first benched mon
        s = self.play(s, self.chance(N), actions=actions)
        self.assertEqual((self.atk(s, 0)[:3], self.rage(s, 0)[:3]), ([2, 1, 0], [True, False, False]))
        self.assertEqual(int(np.asarray(s.active)[2, 0]), 1)
        self.assertLess(int(self.at(s, 'hp', 0, 1)[2]), 320)
        self.assertEqual((self.atk(s, 0, 1)[2], self.rage(s, 0, 1)[2]), (0, False))


# ---------------------------------------------------------------------------------------------------------------- Leppa
@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LeppaTests(Harness, unittest.TestCase):
    def test_reaching_zero_pp(self):
        """0 Tackle's last PP: +10; 1 Fire Blast's: capped at its max 8; 2 under Pressure 2 PP become 0; 3 the control
        without Pressure keeps 1 PP and the berry; 4 a Status move, 5 a miss and 7 a Substitute hit are fed by the Update that
        closes the action; 6 no berry, no PP."""
        lanes = [(TACKLE, leppa(1)), (FIREBLAST, leppa(1)),
                 (TACKLE, w05.merge(leppa(2), w05.foe_ability(w05.PRESSURE))), (TACKLE, leppa(2)),
                 (SPLASH, leppa(1)), (TACKLE, leppa(1)), (TACKLE, {'pp': [((0, 0, 0), 1)]}),
                 (TACKLE, w05.merge(leppa(1), w05.sub(200)))]
        s = self.play(self.lanes(*lanes), self.chance(N, accuracy=[0, 0, 0, 0, 0, 99, 0, 0]))
        self.assertEqual([row[0] for row in self.pp(s)], [10, 8, 10, 1, 10, 10, 0, 10])
        self.assertEqual(self.items(s), [0, 0, 0, LEPPA, 0, 0, 0, 0])

    def test_which_slot_and_which_holder(self):
        """0 the hit that KOs the foe still feeds the user; 1 a slot already empty is filled at the turn's first Update; 2 of
        two empty slots only the first is filled; 3 a benched holder does not eat; 4 a Baton Pass's last PP leaves the berry
        with the passer (the replacement request precedes the closing Update); 5 side 1 eats as side 0 does."""
        lanes = [(TACKLE, w05.merge(leppa(1), w05.hp(target=1))), (TACKLE, leppa(0, slot=1)),
                 (TACKLE, w05.merge(leppa(0, slot=1), {'pp': [((0, 0, 2), 0)]})),
                 (TACKLE, {'item': [((0, 1), LEPPA)], 'pp': [((0, 1, 0), 0)]}), (BATONPASS, leppa(1)),
                 (SPLASH, w05.merge(leppa(1, side=1), foe_move(TACKLE)))]
        s = self.play(self.lanes(*lanes), self.chance(N))
        own = self.pp(s)
        self.assertEqual((int(self.at(s, 'hp', 1)[0]), own[0][0], self.items(s)[0]), (0, 10, 0))
        self.assertEqual((own[1], self.items(s)[1]), ([9, 10, 10, 10], 0))
        self.assertEqual((own[2], self.items(s)[2]), ([9, 10, 0, 10], 0))
        self.assertEqual((self.pp(s, 0, 1)[3][0], self.items(s, 0, 1)[3]), (0, LEPPA))
        self.assertEqual((own[4][0], self.items(s)[4]), (0, LEPPA))
        self.assertEqual((self.pp(s, 1)[5][0], self.items(s, 1)[5]), (10, 0))

    def test_consumed_once(self):
        """Slot 0 empties on turn 1 and eats the berry; slot 1 empties on turn 2 and stays empty."""
        s = self.play(self.lanes((TACKLE, w05.merge(leppa(1), {'pp': [((0, 0, 1), 1)]}))), self.chance(N))
        self.assertEqual((self.pp(s)[0][:2], self.items(s)[0]), ([10, 1], 0))
        s = self.play(s, self.chance(N), actions=np.tile([[1, 0]], (N, 1)))
        self.assertEqual((self.pp(s)[0][:2], self.items(s)[0]), ([10, 0], 0))


# ------------------------------------------------------------------------------------------------- paired Showdown battles
def _mon(species, ability, moves, level=80, item=''):
    return {'species': species, 'level': level, 'nature': 'Hardy', 'ability': ability, 'item': item, 'moves': moves}


def _bench():
    return [_mon('Blissey', 'Serene Grace', ['splash', 'softboiled', 'protect', 'seismictoss']),
            _mon('Skarmory', 'Keen Eye', ['splash', 'protect', 'spikes', 'drillpeck']),
            _mon('Swampert', 'Torrent', ['splash', 'protect', 'surf', 'earthquake']),
            _mon('Starmie', 'Illuminate', ['splash', 'surf', 'recover', 'protect']),
            _mon('Snorlax', 'Thick Fat', ['splash', 'rest', 'protect', 'bodyslam'])]


def scenario(name, lead, foe, script, **extra):
    return {'schema': 'pokezero.effect_probe.scenario.v1', 'move': name, 'format': 'gen3customgame', 'seed': [1, 2, 3, 4],
            'teams': [[lead, *_bench()], [foe, *_bench()]], 'script': script, 'axes': [], 'expect': {'exact': True}, **extra}


BOOST_LINE = '|-boost|p1a: Kangaskhan|atk|1'
EAT_LINE = '|-enditem|p1a: Kangaskhan|Leppa Berry|[eat]'


def rage_scenarios():
    user = _mon('Kangaskhan', 'Early Bird', ['rage', 'substitute', 'tackle', 'splash'], level=100)
    miltank = _mon('Miltank', 'Thick Fat', ['tackle', 'substitute', 'splash', 'doubleslap'])
    marowak = _mon('Marowak', 'Rock Head', ['bonemerang', 'splash', 'substitute', 'earthquake'], level=70)
    hit, both = {'1': [BOOST_LINE]}, ['move 1', 'move 1']
    return [
        # Repeated Rage, then another move, then no Rage volatile left to answer the last hit.
        scenario('rl_rage_single', user, miltank, [both, both, both, ['move 3', 'move 1'], ['move 4', 'move 1']],
                 showdown_lines=hit),
        scenario('rl_rage_foe_accuracy', user, miltank, [both, both, both],
                 axes=[{'name': 'foe_accuracy', 'field': 'draws.1.6', 'values': [0, 99]}]),
        # Double Slap's 2, 3, 4 and 5 hits; the longest run passes +6. The foe must outlast three Rages at up to +6 in every
        # case, or its last scripted move meets a forced switch: a level-60 Miltank (215 HP) fainted from 3 hits a turn on.
        scenario('rl_rage_multihit', user, miltank, [['move 1', 'move 4']] * 3 + [['move 4', 'move 3']],
                 axes=[{'name': 'count', 'field': 'multihit.1.0', 'values': [0, 3, 6, 7]}], require_fields=['multihit'],
                 showdown_lines=hit),
        scenario('rl_rage_bonemerang', user, marowak, [both, both], showdown_lines=hit),
        # Both behind Substitutes: Rage still starts on a Substitute hit, and an absorbed hit gives no boost.
        scenario('rl_rage_substitute', user, dict(miltank, level=100), [['move 2', 'move 2']] + [both] * 4 + [['move 4', 'move 3']],
                 showdown_lines={'4': [BOOST_LINE]}),
        scenario('rl_rage_switch', user, miltank, [both, both, ['switch 2', 'move 1'], ['switch 1', 'move 1'],
                                                   ['move 3', 'move 1']], showdown_lines=hit),
    ]


def leppa_scenarios():
    # Level 50, so that many Fire Blasts (5 PP, maximum 8) do not faint the foe.
    user = _mon('Kangaskhan', 'Early Bird', ['fireblast', 'splash', 'softboiled', 'protect'], level=50, item='Leppa Berry')
    chansey = _mon('Chansey', 'Serene Grace', ['splash', 'protect', 'substitute', 'softboiled'], level=100)
    suicune = _mon('Suicune', 'Pressure', ['splash', 'protect', 'substitute', 'surf'], level=100)
    fire, rest = ['move 1', 'move 1'], ['move 2', 'move 1']
    return [
        # 8 uses empty the slot and eat the berry (8 PP again); 8 more empty it for good.
        scenario('rl_leppa_once', user, chansey, [fire] * 16 + [rest], showdown_lines={'7': [EAT_LINE]}),
        # Pressure takes 2 PP a use, hit or miss: empty after 4, fed, empty after 4 more.
        scenario('rl_leppa_pressure', user, suicune, [fire] * 8 + [rest], showdown_lines={'3': [EAT_LINE]},
                 axes=[{'name': 'accuracy', 'field': 'draws.0.6', 'values': [0, 99]}]),
        # A Status move (Soft-Boiled at full HP fails, and still costs PP): 16 uses, then the berry restores 10.
        scenario('rl_leppa_status', user, chansey, [['move 3', 'move 1']] * 16 + [['move 3', 'move 1'], rest],
                 showdown_lines={'15': [EAT_LINE]}),
    ]


class ScenarioTests(unittest.TestCase):
    """The authored scenarios satisfy the probe's own schema (no JAX, no node)."""

    def test_scenarios_load(self):
        from gpu_engine import effect_probe
        with tempfile.TemporaryDirectory() as folder:
            for sc in rage_scenarios() + leppa_scenarios():
                with self.subTest(scenario=sc['move']):
                    path = Path(folder) / f"{sc['move']}.json"
                    path.write_text(json.dumps(sc), encoding='utf-8')
                    self.assertEqual(effect_probe.load_scenario(path)['move'], sc['move'])
                    self.assertLessEqual(len(effect_probe.enumerate_cases(sc)), 4)


@unittest.skipUnless(HAS_JAX and HAS_SHOWDOWN, 'requires JAX, node and a built Showdown in POKEZERO_ENGINE_SHOWDOWN_ROOT')
class PairedShowdownTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from gpu_engine import effect_probe
        cls.ep = effect_probe
        cls.folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.folder.cleanup)
        pool = Path(cls.folder.name) / 'pool.npz'
        subprocess.check_call([sys.executable, '-B', '-m', 'gpu_engine.team_pool', '--showdown-root', SHOWDOWN,
                               '--source-commit-label', ENGINE_COMMIT, '--node', NODE, '--teams', '8', '--seed-start', '91',
                               '--out', str(pool)], stdout=subprocess.DEVNULL, cwd=ROOT)
        cls.pool_metadata, _ = effect_probe.load_pool(str(pool), hashlib.sha256(pool.read_bytes()).hexdigest())
        cls.engine = effect_probe.Engine(cls.pool_metadata, lanes=4)

    def check(self, scenarios):
        showdown = self.ep.Showdown(NODE, SHOWDOWN)
        try:
            for sc in scenarios:
                with self.subTest(scenario=sc['move']):
                    out = self.ep.run_scenario(sc, self.engine, showdown, self.pool_metadata)
                    first = [(r['case_id'], r['status'], r['first_mismatch_step'], r['diff_fields']) for r in out['results']]
                    self.assertEqual(out['status_counts'], {'EXACT': out['cases']}, first)
                    for record in out['results']:                      # the whole script was compared
                        self.assertEqual(len(record['steps']), len(sc['script']), record['case_id'])
        finally:
            showdown.close()

    def test_rage_battles_are_exact(self):
        self.check(rage_scenarios())

    def test_leppa_battles_are_exact(self):
        self.check(leppa_scenarios())


if __name__ == '__main__':
    unittest.main()
