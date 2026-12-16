"""Sleep Talk's Pressure charge in the protocol worlds follows the world's simulator revision.

A foe-targeted move CALLED by Sleep Talk against Pressure charges Sleep Talk one extra PP at 24c80eef
(data/mods/gen3/scripts.ts:198-210, callerMoveForPressure) and nothing at f76228a1 (data/mods/gen3/scripts.ts:176). The peer's
count of the owner's PP (constructor_worlds.fill_peer_pressure) and a transformed peer's copied PP (copied_charges,
fix_copied_pp, fill_copied_pp) take it, from the world's revision. Expected values are Showdown's own, measured at each
revision (tests/fixtures/sleep_talk_pressure), not this code's rule.
"""
import ast
from dataclasses import replace
import json
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import jax.numpy as j
import numpy as np

from gpu_engine import constructor_worlds as cw
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from gpu_engine.state import empty_state
from pokezero.belief import SimulatorRevisionError
from pokezero.live_protocol_actor import CHAMPION_SHOWDOWN_REVISION

APRIL, DECEMBER = CHAMPION_SHOWDOWN_REVISION, ENGINE_MECHANICS_REVISION
ROOT = Path(__file__).resolve().parents[1]
FIXTURES = Path(__file__).parent / 'fixtures'
SLEEP_TALK = json.loads((FIXTURES / 'sleep_talk_pressure' / 'sleep_talk_pressure_showdown.json').read_text())

# Engine ids of the measured battles: species, moves, abilities; Gen 3 max PP (base PP * 8 / 5); a copy's PP.
SPECIES = ['', 'snorlax', 'dusclops', 'ditto']
MOVES = ['', 'sleeptalk', 'bodyslam', 'swordsdance', 'spore']
FOE_TARGETED = [False, False, True, False, True]
ABILITIES = ['', 'immunity', 'pressure', 'limber']
MAX_PP = {'sleeptalk': 16, 'bodyslam': 24, 'swordsdance': 48}
SLEEP_TALK_MAX_PP = MAX_PP['sleeptalk']
COPY_PP = 5


def tables(revision):
    return cw._table(np.zeros((len(SPECIES), 2), np.int32), species_names=SPECIES, move_names=MOVES, foe_targeted=FOE_TARGETED,
                     pressure=[a == 'pressure' for a in ABILITIES], ability_names=ABILITIES, simulator_revision=revision)


def battles(revision, case):
    return SLEEP_TALK['revisions'][revision][case]


def owner_world(*, peer_ability=2):
    """(state, carry): owner p1 Snorlax (public slot 0) has shown Sleep Talk, Body Slam and Swords Dance; B2's count of its PP
    on the measured lines with Dusclops's Pressure silent (B2's public rule): Swords Dance 1 (turn 1), Sleep Talk 1 (turn 2),
    Body Slam 0 (a called move pays nothing on its own slot). The peer's Dusclops has base ability `peer_ability`."""
    import test_gpu_engine_constructor_worlds_carry as base
    state = empty_state(1)._replace(species=j.asarray([[[1, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0]]], j.int32),
                                    base_ability=j.asarray([[[1, 0, 0, 0, 0, 0], [peer_ability, 0, 0, 0, 0, 0]]], j.int32))
    t = base.carry([[1, 0, 0, 0, 0, 0], [2, 0, 0, 0, 0, 0]], [[0, -1, -1, -1, -1, -1], [0, -1, -1, -1, -1, -1]])
    observed = np.zeros((1, 2, 6, 4), np.int32);observed[0, 0, 0] = [1, 2, 3, 0]
    used = np.zeros((1, 2, 6, 4), np.int32);used[0, 0, 0] = [1, 0, 1, 0]
    return state, t._replace(observed_moves=j.asarray(observed), pp_used=j.asarray(used))


def copied_state():
    """A world whose peer p2 (Ditto) is transformed into the owner's Dusclops: copied Sleep Talk, Body Slam, Spore, Swords Dance."""
    s = empty_state(1)
    moves = np.zeros((1, 2, 6, 4), np.int32);moves[0, 1, 0] = [1, 2, 4, 3]
    pp = np.zeros((1, 2, 6, 4), np.int32);pp[0, 1, 0] = COPY_PP
    return s._replace(moves=j.asarray(moves), pp=j.asarray(pp), transformed=j.asarray([[False, True]]),
                      active=j.zeros((1, 2), j.int32))


class SleepTalkPeerPressureTests(unittest.TestCase):
    def test_line_facts_record_the_owners_sleep_talk_calls_in_either_wire_form(self):
        """f76228a1 prints [from] Sleep Talk, 24c80eef [from] move: Sleep Talk; both are a call (never an owner declaration)."""
        for revision in (APRIL, DECEMBER):
            for battle in battles(revision, 'owner'):
                with self.subTest(revision=revision[:8], called=battle['called']):
                    facts = cw.line_facts(battle['lines'], 0)
                    called = cw.normalize_id(battle['called'])
                    self.assertEqual(facts.owner_calls, (('snorlax', called, 'dusclops', True, False),))
                    self.assertEqual(facts.owner_moves, (('snorlax', 'swordsdance', 'dusclops', True, False),
                                                         ('snorlax', 'sleeptalk', 'dusclops', True, False)))
        # Another [from] line (a locked move's continuation, a Pursuit intercept) is not a Sleep Talk call.
        lines = battles(DECEMBER, 'owner')[0]['lines']
        for tag in ('[from]lockedmove', '[from] Pursuit', '[from] move: Metronome'):
            with self.subTest(tag=tag):
                other = [x.replace('[from] move: Sleep Talk', tag) for x in lines]
                self.assertEqual(cw.line_facts(other, 0).owner_calls, ())

    def test_the_peers_count_of_sleep_talk_is_showdowns_at_each_revision(self):
        """The peer's view of the owner's PP is what Showdown took: each move's max PP minus the owner's request PP after the
        call, at f76228a1 and at 24c80eef, whether the called move was foe-targeted (Body Slam) or not (Swords Dance)."""
        for revision in (APRIL, DECEMBER):
            for battle in battles(revision, 'owner'):
                with self.subTest(revision=revision[:8], called=battle['called']):
                    self.assertEqual(battle['sleep_talk']['maxpp'], SLEEP_TALK_MAX_PP)
                    state, carry = owner_world()
                    facts = cw.line_facts(battle['lines'], 0)
                    out = cw.fill_peer_pressure(state, carry, 0, facts, tables(revision), carry)
                    used = np.asarray(out.pp_used)[0, 0, 0]
                    self.assertEqual(int(used[0]), SLEEP_TALK_MAX_PP - battle['sleep_talk']['pp'])
                    self.assertEqual(used[:3].tolist(), [MAX_PP[m] - battle['request_pp'][m] for m in MOVES[1:4]])
                    self.assertIs(cw.fill_peer_pressure(state, out, 0, facts, tables(revision), carry), out)   # from the root: same
                    # The calls alone (no owner declaration on the lines) are charged the same way.
                    calls = cw.fill_peer_pressure(state, carry, 0, cw.LineFacts(('dusclops',), (), owner_calls=facts.owner_calls),
                                                  tables(revision), carry)
                    self.assertEqual(int(np.asarray(calls.pp_used)[0, 0, 0, 0]), SLEEP_TALK_MAX_PP - battle['sleep_talk']['pp'])

    def test_the_rule_is_read_only_for_a_charged_call_and_a_missing_revision_refuses_it(self):
        body_slam, self_move = battles(DECEMBER, 'owner')
        state, carry = owner_world()
        with self.assertRaises(SimulatorRevisionError) as caught:
            cw.fill_peer_pressure(state, carry, 0, cw.line_facts(body_slam['lines'], 0), tables(None), carry)
        self.assertIs(type(caught.exception), SimulatorRevisionError)
        # Nothing to charge, so no revision is needed: a self-targeted call, or a world whose Dusclops has no Pressure.
        self.assertIs(cw.fill_peer_pressure(state, carry, 0, cw.line_facts(self_move['lines'], 0), tables(None), carry), carry)
        quiet = owner_world(peer_ability=1)
        self.assertIs(cw.fill_peer_pressure(quiet[0], quiet[1], 0, cw.line_facts(body_slam['lines'], 0), tables(DECEMBER), quiet[1]),
                      quiet[1])
        # A public Pressure: B2 already charged the caller (public_moves), so nothing is added here either.
        public = body_slam['lines'][:body_slam['lines'].index('|turn|2')] + ['|-ability|p2a: Dusclops|Pressure'] + \
            body_slam['lines'][body_slam['lines'].index('|turn|2'):]
        self.assertEqual(cw.line_facts(public, 0).owner_calls, (('snorlax', 'bodyslam', 'dusclops', True, True),))
        self.assertIs(cw.fill_peer_pressure(state, carry, 0, cw.line_facts(public, 0), tables(DECEMBER), carry), carry)
        with self.assertRaises(SimulatorRevisionError):
            tables('0' * 40)   # an unregistered revision never reaches the tables


class SleepTalkCopiedPpTests(unittest.TestCase):
    def test_a_transformed_peers_copied_sleep_talk_is_showdowns_at_each_revision(self):
        """p2 Ditto transformed into the owner's Pressure Dusclops (its silent start line is on the owner's channel) and,
        asleep, used the copied Sleep Talk: the copy's Sleep Talk PP is Showdown's at each revision."""
        for revision in (APRIL, DECEMBER):
            for battle in battles(revision, 'copied'):
                with self.subTest(revision=revision[:8], called=battle['called']):
                    fact = cw.line_facts(battle['lines'], 0).transform[1]
                    self.assertEqual(fact.donor, 'dusclops')
                    self.assertEqual(dict(fact.copied_uses)['sleeptalk'], 1)   # the paid Sleep Talk line
                    want = battle['sleep_talk']['pp']
                    self.assertEqual(COPY_PP - cw.copied_charges(fact, revision)['sleeptalk'], want)
                    out = cw.fix_copied_pp(copied_state(), 0, cw.line_facts(battle['lines'], 0), NS(move_names=MOVES, simulator_revision=revision))
                    # Every copied slot is the request's: the called move's own slot pays nothing for the call.
                    self.assertEqual(np.asarray(out.pp)[0, 1, 0].tolist(), [battle['request_pp'][m] for m in ('sleeptalk', 'bodyslam', 'spore', 'swordsdance')])

    def test_the_copied_rule_is_read_only_for_a_pressured_call(self):
        body_slam, spore, self_move = battles(DECEMBER, 'copied')
        for battle in (body_slam, spore):
            fact = cw.line_facts(battle['lines'], 0).transform[1]
            self.assertEqual(fact.pressured_calls, (('sleeptalk', 1),))
            with self.assertRaises(SimulatorRevisionError):cw.copied_charges(fact, None)
            with self.assertRaises(SimulatorRevisionError):
                cw.fix_copied_pp(copied_state(), 0, cw.line_facts(battle['lines'], 0), NS(move_names=MOVES))
        fact = cw.line_facts(self_move['lines'], 0).transform[1]
        self.assertEqual(fact.pressured_calls, ())
        self.assertEqual(cw.copied_charges(fact, None), dict(fact.copied_uses))
        # Without the owner's Pressure on its channel the call is not known to be pressured: nothing to charge.
        hidden = [x for x in body_slam['lines'] if x != '|-ability|p1a: Dusclops|Pressure|[silent]']
        self.assertEqual(len(hidden), len(body_slam['lines']) - 1)
        self.assertEqual(cw.line_facts(hidden, 0).transform[1].pressured_calls, ())


class SleepTalkWiringTests(unittest.TestCase):
    """Every production reader of the copied ledger names the world's revision."""

    @staticmethod
    def calls(path, function, callee):
        tree = ast.parse((ROOT / path).read_text())
        scope = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == function)
        return [n for n in ast.walk(scope) if isinstance(n, ast.Call) and ast.unparse(n.func) == callee]

    def test_each_reader_passes_the_worlds_revision(self):
        self.assertEqual([ast.unparse(n) for n in self.calls('gpu_engine/phase_d_transform.py', 'tracker_leaves', 'copied_charges')],
                         ['copied_charges(fact, catalog_simulator_revision(catalog) if fact.pressured_calls else None)'])
        (table,) = self.calls('gpu_engine/constructor_worlds.py', 'carry_tables', '_table')
        self.assertEqual({k.arg: ast.unparse(k.value) for k in table.keywords}, {'simulator_revision': 'catalog_simulator_revision(catalog)'})
        for path, function in (('gpu_engine/phase_d_protocol_world.py', 'map_protocol_world'), ('gpu_engine/v5_public_world.py', 'materialize')):
            with self.subTest(path=path):
                found = [{k.arg: ast.unparse(k.value) for k in n.keywords} for n in self.calls(path, function, 'SimpleNamespace')
                         if 'move_names' in {k.arg for k in n.keywords}]
                self.assertEqual(found, [{'move_names': "metadata['vocabulary']['moves']",
                                          'simulator_revision': 'state.belief_engine.simulator_revision'}])
        tree = ast.parse((ROOT / 'gpu_engine/phase_d_protocol_world.py').read_text())
        wrapper = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'materialize_protocol')
        self.assertEqual(len(self.calls('gpu_engine/phase_d_protocol_world.py', 'materialize_protocol', 'map_protocol_world')), 1)
        direct_returns = [ast.unparse(n) for n in ast.walk(wrapper)
                          if isinstance(n, ast.Return) and isinstance(n.value, ast.Call)
                          and ast.unparse(n.value.func) == 'map_protocol_world']
        self.assertEqual(direct_returns, [
            'return map_protocol_world(root, start, inputs=inputs, seed=seed, key=key, diagnostics=diagnostics)',
        ])


if __name__ == '__main__':
    unittest.main()
