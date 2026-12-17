"""Batch PV3 (amended to the design review's section 2 'Independent oracle'): gpu_engine/proof_oracle.py.

Authored simulator transcripts (omniscient logs with |split| groups, and own requests in the simulator's request
shape) with hand-computed expected cells, for both observers:

- plain damage, Protect and Substitute (proof cohort T1), each with a negative control that changes the asserted cell;
- positive values AND derived absences (unrevealed tokens, rows past the request, no Substitute, no turn yet), and
  the writer invariant (every declared cell derived; nothing written outside the plan) with failing writers;
- the declaration and masks fixed before any input (data-independent, read-only, digest-bound, tampering refused);
- hidden-information perturbations (private snapshot fields used only to establish the hidden difference) that
  cannot change the oracle, with visible-change controls;
- three readers that AGREE on one WRONG value (a wrong shared HP, a leaked exact HP, a filled absence), caught by the
  oracle under the reducer's comparison rule; and, when the reducer module is present in this tree, by the reducer
  itself;
- the B07 whole-view cases preserved: the uncovered cells form a named partition, and the whole-view answer refuses
  by name;
- channel extraction (sim/battle.ts:33-66), request legality, format and every named refusal;
- the transcribed layout against the contract source TEXT (parsed with ast, never imported), with a mutated-source
  control; and the oracle's import independence (an ast check with a control, and a fresh interpreter).

The oracle tests use the stdlib and numpy only. Only RealReducerTests imports pokezero (the reducer), and only when
src/pokezero/v6_reader_parity.py exists in this tree; the oracle itself never does.
"""
import ast
import dataclasses
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from types import MappingProxyType, SimpleNamespace
import unittest
from unittest import mock

import numpy as np

from gpu_engine import proof_oracle as po


ROOT = Path(__file__).resolve().parents[1]
REDUCER = ROOT / 'src' / 'pokezero' / 'v6_reader_parity.py'
F = np.float32

# ---- authored transcripts --------------------------------------------------------------------------------------------
HEADER = [
    '|player|p1|Player 1|1|', '|player|p2|Player 2|2|', '|teamsize|p1|6', '|teamsize|p2|6', '|gametype|singles',
    '|gen|3', '|tier|[Gen 3] Random Battle', '|rule|Sleep Clause Mod: Limit one foe put to sleep', '|', '|t:|1',
    '|start',
    '|split|p1', '|switch|p1a: Tauros|Tauros, L79, M|262/262', '|switch|p1a: Tauros|Tauros, L79, M|48/48',
    '|split|p2', '|switch|p2a: Starmie|Starmie, L80|251/251', '|switch|p2a: Starmie|Starmie, L80|48/48',
    '|turn|1',
]


def damage_turn(starmie_secret, starmie_shared, tauros_secret, tauros_shared):
    """Turn 1: Tauros Body Slams Starmie, Starmie Surfs Tauros (the shared HP is floor(48 * hp / max), at least 1:
    sim/pokemon.ts:2112-2113)."""
    return [
        '|', '|t:|2', '|move|p1a: Tauros|Body Slam|p2a: Starmie',
        '|split|p2', f'|-damage|p2a: Starmie|{starmie_secret}', f'|-damage|p2a: Starmie|{starmie_shared}',
        '|move|p2a: Starmie|Surf|p1a: Tauros',
        '|split|p1', f'|-damage|p1a: Tauros|{tauros_secret}', f'|-damage|p1a: Tauros|{tauros_shared}',
        '|', '|upkeep', '|turn|2',
    ]


# Battle A: Starmie 151/251 (floor(48*151/251) = 28), Tauros 180/262 (floor(48*180/262) = 32).
LOG_A = HEADER + damage_turn('151/251', '28/48', '180/262', '32/48')
# Battle B: hidden from p1 only: Starmie's exact HP 150/251 (still 28/48 shared) and p2's bench.
LOG_B = HEADER + damage_turn('150/251', '28/48', '180/262', '32/48')
# Battle C: a change p1 CAN see: Starmie 142/251 shows 27/48 (floor(48*142/251) = 27).
LOG_C = HEADER + damage_turn('142/251', '27/48', '180/262', '32/48')
# Battle D: hidden from p2 only: Tauros's exact HP 179/262 (floor(48*179/262) = 32, still 32/48 shared).
LOG_D = HEADER + damage_turn('151/251', '28/48', '179/262', '32/48')

P1_TEAM = [('Tauros', 'Tauros, L79, M', '180/262'), ('Snorlax', 'Snorlax, L76, M', '364/364'),
           ('Gengar', 'Gengar, L76, M', '233/233'), ('Jolteon', 'Jolteon, L80, F', '251/251'),
           ('Skarmory', 'Skarmory, L78, F', '251/251'), ('Zapdos', 'Zapdos, L76', '281/281')]
P2_TEAM = [('Starmie', 'Starmie, L80', '151/251'), ('Alakazam', 'Alakazam, L78, M', '223/223'),
           ('Blissey', 'Blissey, L76, F', '617/617'), ('Swampert', 'Swampert, L76, M', '298/298'),
           ('Metagross', 'Metagross, L76', '256/256'), ('Salamence', 'Salamence, L76, F', '288/288')]
P2_TEAM_B = [('Starmie', 'Starmie, L80', '150/251'), ('Gyarados', 'Gyarados, L76, M', '290/290'),
             ('Dugtrio', 'Dugtrio, L80, M', '195/195'), ('Celebi', 'Celebi, L76', '298/298'),
             ('Heracross', 'Heracross, L78, F', '264/264'), ('Ninjask', 'Ninjask, L80, F', '219/219')]
MOVES = ('Body Slam', 'Earthquake', 'Hyper Beam', 'Shadow Ball')

# Private simulator snapshot fields of battles A and B (p2's side). Tests use them ONLY to establish that the two
# battles differ in facts hidden from p1; the oracle has no parameter through which they could arrive.
SNAPSHOT_A = dict(p2=dict(active=dict(species='Starmie', hp=151, maxhp=251, item='leftovers',
                                      moves=['surf', 'thunderbolt', 'icebeam', 'recover']),
                          bench=[name for name, _, _ in P2_TEAM[1:]]))
SNAPSHOT_B = dict(p2=dict(active=dict(species='Starmie', hp=150, maxhp=251, item='lumberry',
                                      moves=['hydropump', 'psychic', 'icebeam', 'rapidspin']),
                          bench=[name for name, _, _ in P2_TEAM_B[1:]]))


def request(side, team, *, active=0, moves=MOVES, disabled=(), force=False, trapped=False, maybe=False,
            wait=False):
    """An own request in the simulator's request shape (side rows as sim/pokemon.ts:1174-1186 builds them)."""
    rows = [dict(ident=f'{side}: {name}', details=details, condition=condition, active=index == active,
                 stats=dict(atk=200, **{'def': 200}, spa=200, spd=200, spe=200), moves=[], baseAbility='x',
                 item='leftovers')
            for index, (name, details, condition) in enumerate(team)]
    out = dict(side=dict(name=side, id=side, pokemon=rows), rqid=7)
    if wait:
        out['wait'] = True
        return out
    if force:
        out['forceSwitch'] = [True]
        return out
    move_rows = [dict(move=name, id=name.lower().replace(' ', ''), pp=8, maxpp=8, target='normal',
                      disabled=index in disabled) for index, name in enumerate(moves)]
    active_row = dict(moves=move_rows)
    if trapped:
        active_row['trapped'] = True
    if maybe:
        active_row['maybeTrapped'] = True
    out['active'] = [active_row]
    return out


def view(observer, log, req, *, groups=po.T1_GROUPS, exact_state=False):
    return po.derive(observer, po.channel_lines(log, observer), req, po.make_plan(groups, exact_state=exact_state))


def cells(answer):
    return answer.view['fields']


def bits(array):
    return array.view(np.uint32) if array.dtype == np.float32 else array


def same(test, left, right):
    test.assertEqual(set(cells(left)), set(cells(right)))
    for name in cells(left):
        for a, b in zip(cells(left)[name], cells(right)[name]):
            test.assertEqual(a.dtype, b.dtype)
            test.assertTrue(np.array_equal(bits(a), bits(b)), name)


def differing_cells(left, right, field):
    a, b = cells(left)[field][0], cells(right)[field][0]
    return [tuple(int(i) for i in index) for index in np.argwhere(a != b)]


# ---- expected cells, written by hand -------------------------------------------------------------------------------
def expected_numeric(rows):
    """rows: {token: {column: value}} over the asserted core/field/substitute columns; everything else 0."""
    out = np.zeros((29, 132), np.float32)
    for token, columns in rows.items():
        for column, value in columns.items():
            out[token, column] = value
    return out


HP, ACT, LEG, PRE, TURN, SUB = 0, 1, 2, 3, 5, 29
FULL = {HP: 1.0, ACT: 0.0, LEG: 1.0, PRE: 1.0}


class PlainDamageTests(unittest.TestCase):
    """T1 plain damage, both observers, at the turn-2 decision."""

    def test_observer_p1(self):
        answer = view(0, LOG_A, request('p1', P1_TEAM))
        got = cells(answer)
        self.assertEqual(set(got), {'numeric_features', 'token_type_ids', 'attention_mask', 'legal_action_mask'})
        expected = expected_numeric({
            0: {PRE: 1.0, TURN: F(2 / 1000)},
            1: {HP: F(180 / 262), ACT: 1.0, LEG: 1.0, PRE: 1.0},
            2: FULL, 3: FULL, 4: FULL, 5: FULL, 6: FULL,
            7: {HP: F(28 / 48), ACT: 1.0, LEG: 1.0, PRE: 1.0},
        })
        values, mask = got['numeric_features']
        self.assertTrue(np.array_equal(values.view(np.uint32), expected.view(np.uint32)))
        self.assertEqual(int(mask.sum()), 2 + 6 * 4 + 6 * 4 + 12)   # field 2, own 24, opponent 24, substitute 12
        self.assertTrue(mask[7, HP] and mask[12, HP] and mask[0, TURN] and mask[1, SUB] and not mask[0, HP])
        self.assertFalse(mask[13:].any())
        self.assertEqual(tuple(got['token_type_ids'][0].tolist()),
                         (0,) + (1,) * 6 + (2,) * 6 + (3,) * 9 + (5,) + (7,) * 6)
        self.assertTrue(got['token_type_ids'][1].all())
        attention, attention_mask = got['attention_mask']
        self.assertEqual(attention.tolist(), [True] + [True] * 6 + [True] + [False] * 5 + [True] * 9 + [False]
                         + [True] * 6)
        self.assertEqual(attention_mask.tolist(), [True] * 22 + [False] + [True] * 6)
        self.assertEqual(got['legal_action_mask'][0].tolist(), [True] * 9)
        self.assertTrue(got['legal_action_mask'][1].all())

    def test_observer_p2(self):
        got = cells(view(1, LOG_A, request('p2', P2_TEAM)))
        expected = expected_numeric({
            0: {PRE: 1.0, TURN: F(2 / 1000)},
            1: {HP: F(151 / 251), ACT: 1.0, LEG: 1.0, PRE: 1.0},
            2: FULL, 3: FULL, 4: FULL, 5: FULL, 6: FULL,
            7: {HP: F(32 / 48), ACT: 1.0, LEG: 1.0, PRE: 1.0},
        })
        self.assertTrue(np.array_equal(got['numeric_features'][0].view(np.uint32), expected.view(np.uint32)))

    def test_negative_control_damage_changes_the_asserted_cell(self):
        before = view(0, HEADER, request('p1', [('Tauros', 'Tauros, L79, M', '262/262')] + P1_TEAM[1:]))
        after = view(0, LOG_A, request('p1', P1_TEAM))
        self.assertEqual(cells(before)['numeric_features'][0][7, HP], F(1.0))
        self.assertEqual(sorted(differing_cells(before, after, 'numeric_features')),
                         [(0, TURN), (1, HP), (7, HP)])

    def test_reducer_record_shape(self):
        record = view(0, LOG_A, request('p1', P1_TEAM)).view
        self.assertEqual(set(record), {'fields', 'blocks'})
        self.assertEqual(dict(record['blocks']), {})
        for name, (values, mask) in record['fields'].items():
            shape, dtype = po.FIELDS[name]
            self.assertEqual((values.shape, values.dtype, mask.shape, mask.dtype), (shape, dtype, shape, np.bool_))
            self.assertTrue(values.flags['C_CONTIGUOUS'] and mask.flags['C_CONTIGUOUS'])
            self.assertFalse(values[~mask].any(), name)   # unasserted cells carry no value


class AbsenceTests(unittest.TestCase):
    """Expected absences are derived, not defaulted: each is named in OracleView.absent and asserted."""

    def test_absences_at_the_turn_2_decision(self):
        answer = view(0, LOG_A, request('p1', P1_TEAM), exact_state=True)
        expected = np.zeros((29, 132), bool)
        expected[2:7, ACT] = True                      # benched own Pokemon are not active
        expected[8:13, [HP, ACT, LEG, PRE]] = True     # unrevealed opponent tokens
        expected[1:13, SUB] = True                     # no live Substitute on either side
        self.assertTrue(np.array_equal(answer.absent['numeric_features'], expected))
        attention = np.zeros(29, bool)
        attention[8:13] = True
        self.assertTrue(np.array_equal(answer.absent['attention_mask'], attention))
        self.assertFalse(answer.absent['legal_action_mask'].any())
        self.assertFalse(answer.absent['token_type_ids'].any())   # role 0 is a value, not an absence
        for field, (values, mask) in cells(answer).items():
            absent = answer.absent[field]
            self.assertFalse((absent & ~mask).any(), field)
            self.assertFalse(values[absent].any(), field)

    def test_no_turn_yet_and_a_short_team(self):
        before = view(0, HEADER[:-1], request('p1', [('Tauros', 'Tauros, L79, M', '262/262')] + P1_TEAM[1:3]))
        self.assertTrue(before.absent['numeric_features'][0, TURN])
        self.assertFalse(before.absent['numeric_features'][0, PRE])
        self.assertTrue(before.absent['numeric_features'][4:7, [HP, ACT, LEG, PRE]].all())
        self.assertTrue(before.absent['attention_mask'][4:7].all())
        legal = cells(before)['legal_action_mask'][0]
        self.assertEqual(legal.tolist(), [True] * 6 + [False] * 3)
        self.assertTrue(np.array_equal(before.absent['legal_action_mask'], ~legal))

    def test_negative_control_a_reveal_removes_the_absence(self):
        switched = view(1, LOG_A + SubstituteTests.SUB + SubstituteTests.SWITCH, request('p2', P2_TEAM),
                        exact_state=True)
        self.assertFalse(switched.absent['numeric_features'][8, [HP, LEG, PRE]].any())
        self.assertTrue(switched.absent['numeric_features'][9:13, [HP, ACT, LEG, PRE]].all())
        self.assertFalse(switched.absent['attention_mask'][8])

    def test_writer_must_derive_every_declared_cell(self):
        def lazy_field_core(out, fold, own, exact_state):
            out.put('numeric_features', (po.FIELD_TOKEN, po.COLUMNS['PRESENT']), 1.0)   # turn count left undone

        writers = MappingProxyType(dict(po._WRITERS, field_core=lazy_field_core))
        with mock.patch.object(po, '_WRITERS', writers), self.assertRaises(po.OracleRefusal) as caught:
            view(0, LOG_A, request('p1', P1_TEAM))
        self.assertEqual(caught.exception.code, 'ORACLE_UNDERIVED')

    def test_writer_must_stay_inside_the_plan(self):
        original = po._WRITERS['own_core']

        def spilling_own_core(out, fold, own, exact_state):
            original(out, fold, own, exact_state)
            out.put('numeric_features', (po.FIELD_TOKEN, 7), 1.0)

        writers = MappingProxyType(dict(po._WRITERS, own_core=spilling_own_core))
        with mock.patch.object(po, '_WRITERS', writers), self.assertRaises(po.OracleRefusal) as caught:
            view(0, LOG_A, request('p1', P1_TEAM))
        self.assertEqual(caught.exception.code, 'ORACLE_WRITER_SCOPE')
        # positive control: the unpatched writers pass on the same input
        self.assertIn('numeric_features', cells(view(0, LOG_A, request('p1', P1_TEAM))))


class PlanTests(unittest.TestCase):
    """The declaration and the oracle masks are fixed before any input is read and cannot be narrowed later."""

    SCENARIOS = (
        (0, LOG_A, request('p1', P1_TEAM)),
        (0, LOG_C, request('p1', P1_TEAM)),
        (0, HEADER[:-1], request('p1', [('Tauros', 'Tauros, L79, M', '262/262')] + P1_TEAM[1:3])),
        (1, LOG_A, request('p2', P2_TEAM)),
    )

    def test_masks_do_not_depend_on_the_input(self):
        plan = po.make_plan(po.T1_GROUPS, exact_state=True)
        for observer, log, req in self.SCENARIOS + (
                (0, LOG_A + ProtectTests.PROTECT, request('p1', P1_TEAM)),
                (0, LOG_A + SubstituteTests.SUB, request('p1', SubstituteTests.TEAM)),
                (1, LOG_A + SubstituteTests.SUB + SubstituteTests.SWITCH, request('p2', P2_TEAM))):
            answer = po.derive(observer, po.channel_lines(log, observer), req, plan)
            self.assertEqual(set(cells(answer)), set(plan.masks))
            for field, mask in plan.masks.items():
                self.assertTrue(np.array_equal(cells(answer)[field][1], mask), field)
            self.assertIs(answer.plan, plan)

    def test_plan_masks_are_read_only(self):
        plan = po.make_plan(po.T1_GROUPS, exact_state=False)
        with self.assertRaises(ValueError):
            plan.masks['numeric_features'][7, HP] = False
        with self.assertRaises(TypeError):
            plan.masks['numeric_features'] = np.zeros((29, 132), bool)

    def test_a_narrowed_or_relabelled_plan_is_refused(self):
        plan = po.make_plan(po.T1_GROUPS, exact_state=False)
        narrowed = np.array(plan.masks['numeric_features'], copy=True)
        narrowed[7, HP] = False                       # drop the cell a discrepancy was seen on
        tampered = (
            po.OraclePlan(plan.groups, plan.exact_state, MappingProxyType(dict(plan.masks, numeric_features=narrowed)),
                          plan.plan_sha256),
            dataclasses.replace(plan, groups=('own_core',)),
            dataclasses.replace(plan, exact_state=True),
            dataclasses.replace(plan, plan_sha256='0' * 64),
        )
        channel = po.channel_lines(LOG_A, 0)
        for bad in tampered:
            with self.subTest(bad=bad.groups), self.assertRaises(po.OracleRefusal) as caught:
                po.derive(0, channel, request('p1', P1_TEAM), bad)
            self.assertEqual(caught.exception.code, 'ORACLE_PLAN')
        with self.assertRaises(po.OracleRefusal) as caught:
            po.derive(0, channel, request('p1', P1_TEAM), po.T1_GROUPS)
        self.assertEqual(caught.exception.code, 'ORACLE_PLAN')
        self.assertIn('numeric_features', cells(po.derive(0, channel, request('p1', P1_TEAM), plan)))   # control

    def test_declaration_refusals_happen_before_any_input(self):
        for exact_state in (None, 'yes', 1):
            with self.subTest(exact_state=exact_state), self.assertRaises(po.OracleRefusal) as caught:
                po.make_plan(po.T1_GROUPS, exact_state=exact_state)
            self.assertEqual(caught.exception.code, 'ORACLE_DECLARATION_REQUIRED')

    def test_plan_digest_binds_the_declaration(self):
        a = po.make_plan(po.T1_GROUPS, exact_state=True)
        self.assertEqual(a.plan_sha256, po.make_plan(po.T1_GROUPS, exact_state=True).plan_sha256)
        self.assertNotEqual(a.plan_sha256, po.make_plan(po.T1_GROUPS, exact_state=False).plan_sha256)
        self.assertNotEqual(a.plan_sha256, po.make_plan(('own_core',)).plan_sha256)
        self.assertNotEqual(a.plan_sha256, po.make_plan(tuple(reversed(po.T1_GROUPS)), exact_state=True).plan_sha256)
        channel, req = po.channel_lines(LOG_A, 0), request('p1', P1_TEAM)
        self.assertNotEqual(po.derive(0, channel, req, a).consumed_sha256,
                            po.derive(0, channel, req, po.make_plan(po.T1_GROUPS, exact_state=False)).consumed_sha256)


class HiddenInformationTests(unittest.TestCase):
    """Same public history for one observer, different hidden facts: identical cells. A visible change: different."""

    def test_p1_cannot_see_p2_secrets(self):
        self.assertNotEqual(LOG_A, LOG_B)
        a = view(0, LOG_A, request('p1', P1_TEAM))
        b = view(0, LOG_B, request('p1', P1_TEAM))
        same(self, a, b)
        self.assertEqual(a.consumed_sha256, b.consumed_sha256)   # the oracle read identical inputs
        # ... while p2, who can see them, gets different cells (own HP 151 vs 150).
        a2 = view(1, LOG_A, request('p2', P2_TEAM))
        b2 = view(1, LOG_B, request('p2', P2_TEAM_B))
        self.assertEqual(differing_cells(a2, b2, 'numeric_features'), [(1, HP)])

    def test_p2_cannot_see_p1_secrets(self):
        team_d = [('Tauros', 'Tauros, L79, M', '179/262')] + P1_TEAM[1:]
        same(self, view(1, LOG_A, request('p2', P2_TEAM)), view(1, LOG_D, request('p2', P2_TEAM)))
        self.assertEqual(differing_cells(view(0, LOG_A, request('p1', P1_TEAM)),
                                         view(0, LOG_D, request('p1', team_d)), 'numeric_features'), [(1, HP)])

    def test_private_snapshot_perturbation_cannot_change_the_oracle(self):
        hidden = [hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest() for s in (SNAPSHOT_A, SNAPSHOT_B)]
        self.assertNotEqual(hidden[0], hidden[1])     # the battles differ in private facts
        plan = po.make_plan(po.T1_GROUPS, exact_state=True)
        a = po.derive(0, po.channel_lines(LOG_A, 0), request('p1', P1_TEAM), plan)
        b = po.derive(0, po.channel_lines(LOG_B, 0), request('p1', P1_TEAM), plan)
        same(self, a, b)
        for field in a.absent:
            self.assertTrue(np.array_equal(a.absent[field], b.absent[field]), field)
        self.assertEqual(a.consumed_sha256, b.consumed_sha256)
        # the opponent's cell is the shared pixel fraction, never the private exact HP of either snapshot
        shown = cells(a)['numeric_features'][0][7, HP]
        self.assertEqual(shown, F(28 / 48))
        for snapshot in (SNAPSHOT_A, SNAPSHOT_B):
            active = snapshot['p2']['active']
            self.assertNotEqual(shown, F(active['hp'] / active['maxhp']))
        # no parameter could carry a snapshot or the other side's request
        self.assertEqual(list(inspect.signature(po.derive).parameters), ['observer_side', 'channel', 'request',
                                                                         'plan'])
        with self.assertRaises(po.OracleRefusal) as caught:
            po.derive(0, po.channel_lines(LOG_A, 0), request('p2', P2_TEAM), plan)
        self.assertEqual(caught.exception.code, 'ORACLE_REQUEST_OWNER')

    def test_negative_control_visible_change(self):
        a = view(0, LOG_A, request('p1', P1_TEAM))
        c = view(0, LOG_C, request('p1', P1_TEAM))
        self.assertEqual(differing_cells(a, c, 'numeric_features'), [(7, HP)])
        self.assertEqual(cells(c)['numeric_features'][0][7, HP], F(27 / 48))
        self.assertNotEqual(a.consumed_sha256, c.consumed_sha256)


# ---- three readers that agree on a wrong value ------------------------------------------------------------------------
READERS = ('training_device', 'wire_fold', 'live_python')
PAIRS = tuple((a, b) for i, a in enumerate(READERS) for b in READERS[i + 1:])


def fact_mask(field, rows, columns):
    """A fact's cells, computed here (not by the oracle), as the reducer's _fact_mask does."""
    shape = po.FIELDS[field][0]
    mask = np.zeros(shape, bool)
    rows = list(range(shape[0])) if rows is None else list(rows)
    if len(shape) == 1:
        mask[rows] = True
    else:
        columns = list(range(shape[1])) if columns is None else list(columns)
        mask[np.ix_(rows, columns)] = True
    return mask


WHOLE_VIEW_FACTS = tuple((field, None, None) for field in po.FIELDS)


def reducer_rule(readers, truth, required=()):
    """The reducer's per-step comparison, transcribed from the v6 worktree's src/pokezero/v6_reader_parity.py
    (453-455 empty oracle, 457-471 coverage, 538-555 reader pairs and reader-vs-oracle on the asserted cells).
    RealReducerTests repeats the decisive cases through the reducer itself where it is present."""
    if not any(mask.any() for _, mask in truth['fields'].values()):
        return dict(refused=['ORACLE_EMPTY'])
    refused = []
    for field, rows, columns in required:
        asserted = truth['fields'][field][1] if field in truth['fields'] else np.zeros(po.FIELDS[field][0], bool)
        if (fact_mask(field, rows, columns) & ~asserted).any():
            refused.append(f'ORACLE_COVERAGE: {field}')
    if refused:
        return dict(refused=refused)
    reader_bad, oracle_bad = {}, {}
    for left, right in PAIRS:
        for field in po.FIELDS:
            bad = bits(readers[left]['fields'][field]) != bits(readers[right]['fields'][field])
            if bad.any():
                reader_bad[(left, right, field)] = np.argwhere(bad).tolist()
    for name in READERS:
        for field, (values, mask) in truth['fields'].items():
            bad = (bits(readers[name]['fields'][field]) != bits(values)) & mask
            if bad.any():
                oracle_bad[(name, field)] = np.argwhere(bad).tolist()
    return dict(reader_bad=reader_bad, oracle_bad=oracle_bad, joint=not reader_bad and not oracle_bad)


def agreeing_readers(truth):
    """Three identical complete reader views equal to the oracle on its asserted cells and to an arbitrary common
    filler elsewhere."""
    base = {}
    for field, (shape, dtype) in po.FIELDS.items():
        filler = (np.full(shape, 3, dtype) if dtype.kind == 'i' else np.ones(shape, bool) if dtype.kind == 'b'
                  else np.full(shape, 0.5, np.float32))
        if field in truth['fields']:
            values, mask = truth['fields'][field]
            filler = np.where(mask, values, filler).astype(dtype)
        base[field] = np.ascontiguousarray(filler)
    return {name: {'fields': {f: a.copy() for f, a in base.items()}, 'blocks': {}} for name in READERS}


def set_all(readers, field, index, value):
    for name in READERS:
        readers[name]['fields'][field][index] = value


class ReaderAgreementTests(unittest.TestCase):
    """All three readers agreeing is never enough: the oracle catches one shared wrong value."""

    def setUp(self):
        self.answer = view(0, LOG_A, request('p1', P1_TEAM), exact_state=True)
        self.truth = self.answer.view

    def test_positive_control(self):
        self.assertTrue(reducer_rule(agreeing_readers(self.truth), self.truth)['joint'])

    def test_all_three_agree_on_a_wrong_shared_hp(self):
        readers = agreeing_readers(self.truth)
        set_all(readers, 'numeric_features', (7, HP), F(29 / 48))
        result = reducer_rule(readers, self.truth)
        self.assertEqual(result['reader_bad'], {})
        self.assertEqual(result['oracle_bad'], {(name, 'numeric_features'): [[7, HP]] for name in READERS})
        self.assertFalse(result['joint'])

    def test_all_three_leak_the_private_exact_hp(self):
        readers = agreeing_readers(self.truth)
        set_all(readers, 'numeric_features', (7, HP), F(151 / 251))
        result = reducer_rule(readers, self.truth)
        self.assertEqual(result['reader_bad'], {})
        self.assertEqual(set(result['oracle_bad']), {(name, 'numeric_features') for name in READERS})

    def test_all_three_fill_a_derived_absence(self):
        self.assertTrue(self.answer.absent['numeric_features'][8, PRE] and self.answer.absent['attention_mask'][8])
        readers = agreeing_readers(self.truth)
        set_all(readers, 'numeric_features', (8, PRE), 1.0)
        set_all(readers, 'attention_mask', 8, True)
        result = reducer_rule(readers, self.truth)
        self.assertEqual(result['reader_bad'], {})
        self.assertEqual(result['oracle_bad'][('live_python', 'numeric_features')], [[8, PRE]])
        self.assertEqual(result['oracle_bad'][('wire_fold', 'attention_mask')], [[8]])

    def test_an_unasserted_cell_is_why_the_whole_view_cases_stay(self):
        readers = agreeing_readers(self.truth)
        set_all(readers, 'categorical_ids', (0, 0), 99)
        self.assertTrue(reducer_rule(readers, self.truth)['joint'])   # targeted: cell not asserted
        refused = reducer_rule(readers, self.truth, WHOLE_VIEW_FACTS)['refused']
        self.assertIn('ORACLE_COVERAGE: categorical_ids', refused)
        self.assertNotIn('ORACLE_COVERAGE: token_type_ids', refused)

    def test_reader_disagreement_control(self):
        readers = agreeing_readers(self.truth)
        readers['wire_fold']['fields']['categorical_ids'][0, 0] = 99
        result = reducer_rule(readers, self.truth)
        self.assertEqual(set(result['reader_bad']), {('training_device', 'wire_fold', 'categorical_ids'),
                                                     ('wire_fold', 'live_python', 'categorical_ids')})
        self.assertEqual(result['oracle_bad'], {})


@unittest.skipUnless(REDUCER.is_file(), 'the reader-parity reducer is not in this tree yet')
class RealReducerTests(unittest.TestCase):
    """The decisive cases through the reducer itself (imports pokezero; the oracle never does)."""

    def setUp(self):
        from pokezero import v6_reader_parity as rp
        self.rp = rp

    def parity(self, cases):
        rp = self.rp
        return rp.ReaderParity(source_bindings={name: 'test:' + name for name in rp.READERS + (rp.ORACLE,)},
                               cases=cases)

    def metadata(self, case_id):
        meta = dict(step_id='step-1', lane_id='lane-1', lane_kind='scripted', step_group='group-1', owner_side=0,
                    turn=2, first_mover=None, owning_prefix_sha256='a' * 64, own_request_sha256='b' * 64,
                    contract_version='v5', table_selection_sha256='c' * 64, hidden_state_sha256='d' * 64,
                    case_ids=[case_id])
        key = self.rp.comparison_key(meta)
        meta['reader_input_keys'] = {name: key for name in self.rp.READERS}
        return meta

    def targeted_case(self):
        rp = self.rp
        return rp.ParityCase('pv3.t1_targeted', 'PV3', 'scripted', 'T1 targeted oracle facts',
                             facts=tuple(rp.OracleFact(**fact) for fact in po.parity_facts()))

    def test_three_readers_agreeing_on_a_wrong_value_fail(self):
        rp = self.rp
        truth = view(0, LOG_A, request('p1', P1_TEAM), exact_state=True).view
        control = self.parity((self.targeted_case(),))
        self.assertTrue(control.add(metadata=self.metadata('pv3.t1_targeted'), readers=agreeing_readers(truth),
                                    oracle=truth))
        readers = agreeing_readers(truth)
        set_all(readers, 'numeric_features', (7, HP), F(29 / 48))
        parity = self.parity((self.targeted_case(),))
        self.assertFalse(parity.add(metadata=self.metadata('pv3.t1_targeted'), readers=readers, oracle=truth))
        for name in rp.READERS:
            self.assertTrue(parity.bad[((name, rp.ORACLE), 'numeric_features')][7, HP])
        for pair in rp.PAIRS:
            self.assertFalse(parity.bad[(pair, 'numeric_features')].any())

    def test_b07_whole_view_cases_are_preserved_and_refuse_a_targeted_oracle(self):
        rp = self.rp
        self.assertEqual(tuple(case.case_id for case in rp.CASES[:3]), po.B07_WHOLE_VIEW_CASES)
        for case in rp.CASES[:3]:
            self.assertEqual((case.added_by, case.facts), ('B07', rp.V5_FULL_VIEW))
        self.assertEqual(dict(rp.FIELDS), dict(po.FIELDS))
        truth = view(0, LOG_A, request('p1', P1_TEAM), exact_state=True).view
        parity = self.parity(rp.CASES)
        self.assertFalse(parity.add(metadata=self.metadata('v5.scripted_lane'), readers=agreeing_readers(truth),
                                    oracle=truth))
        self.assertTrue(any(source == rp.ORACLE and reason.startswith('ORACLE_COVERAGE')
                            for source, reason in parity.refusals))


class WholeViewTests(unittest.TestCase):
    """Targeted groups extend coverage; the B07 whole-view cases stay and refuse by name while cells are uncovered."""

    def test_covered_and_uncovered_partition_every_compared_cell(self):
        covered = po.covered_masks()
        regions = po.uncovered_regions()
        self.assertTrue(regions)
        for field, (shape, dtype) in po.FIELDS.items():
            union = covered[field].copy()
            for name, (region_field, mask, reason) in regions.items():
                if region_field != field:
                    continue
                self.assertTrue(mask.any() and reason, name)
                self.assertFalse((union & mask).any(), name)   # disjoint from the covered cells and other regions
                union |= mask
            self.assertTrue(union.all(), field)
        self.assertTrue(covered['token_type_ids'].all() and covered['legal_action_mask'].all())
        self.assertEqual(regions['stats_token_attention'][1].tolist(), [i == 22 for i in range(29)])

    def test_whole_view_answer_is_a_named_refusal(self):
        with self.assertRaises(po.OracleRefusal) as caught:
            po.derive_whole_view(0, po.channel_lines(LOG_A, 0), request('p1', P1_TEAM), exact_state=True)
        self.assertEqual(caught.exception.code, 'ORACLE_WHOLE_VIEW_NOT_COVERED')
        for name in list(po.uncovered_regions()) + list(po.B07_WHOLE_VIEW_CASES):
            self.assertIn(name, caught.exception.detail)

    def test_targeted_facts_extend_and_do_not_replace(self):
        facts = po.parity_facts()
        names = {fact['name'] for fact in facts}
        self.assertFalse(names & set(po.B07_WHOLE_VIEW_CASES))
        self.assertFalse(names & set(po.FIELDS))        # B07's facts are named after the fields
        self.assertTrue(all(name.startswith('oracle.') for name in names))


class ProtectTests(unittest.TestCase):
    """T1 Protect: the protected target's HP is unchanged; the stall counter is a named refusal."""

    PROTECT = ['|', '|t:|3', '|move|p2a: Starmie|Protect|p2a: Starmie', '|-singleturn|p2a: Starmie|Protect',
               '|move|p1a: Tauros|Body Slam|p2a: Starmie', '|-activate|p2a: Starmie|move: Protect', '|', '|upkeep',
               '|turn|3']
    HIT = ['|', '|t:|3', '|move|p2a: Starmie|Recover|p2a: Starmie', '|split|p2', '|-heal|p2a: Starmie|251/251',
           '|-heal|p2a: Starmie|48/48', '|move|p1a: Tauros|Body Slam|p2a: Starmie', '|split|p2',
           '|-damage|p2a: Starmie|100/251', '|-damage|p2a: Starmie|19/48', '|', '|upkeep', '|turn|3']

    def test_both_observers(self):
        p1 = cells(view(0, LOG_A + self.PROTECT, request('p1', P1_TEAM)))['numeric_features'][0]
        self.assertEqual((p1[7, HP], p1[0, TURN]), (F(28 / 48), F(3 / 1000)))
        p2 = cells(view(1, LOG_A + self.PROTECT, request('p2', P2_TEAM)))['numeric_features'][0]
        self.assertEqual((p2[1, HP], p2[7, HP]), (F(151 / 251), F(32 / 48)))

    def test_negative_control_unprotected_hit(self):
        # floor(48 * 100 / 251) = 19
        p1 = cells(view(0, LOG_A + self.HIT, request('p1', P1_TEAM)))['numeric_features'][0]
        self.assertEqual(p1[7, HP], F(19 / 48))
        self.assertNotEqual(p1[7, HP], F(28 / 48))

    def test_stall_counter_is_a_named_refusal(self):
        with self.assertRaises(po.OracleRefusal) as caught:
            view(0, LOG_A + self.PROTECT, request('p1', P1_TEAM), groups=('own_core', 'stall_counter'))
        self.assertEqual(caught.exception.code, 'ORACLE_NOT_COVERED')
        self.assertIn('stall_counter', po.NOT_COVERED)


class SubstituteTests(unittest.TestCase):
    """T1 Substitute: the 25% cost (65 of 262: floor(262 / 4)), the sub column on both observers, break and switch."""

    SUB = ['|', '|t:|3', '|move|p1a: Tauros|Substitute|p1a: Tauros', '|-start|p1a: Tauros|Substitute',
           '|split|p1', '|-damage|p1a: Tauros|115/262', '|-damage|p1a: Tauros|21/48',
           '|move|p2a: Starmie|Surf|p1a: Tauros', '|-activate|p1a: Tauros|Substitute|[damage]', '|', '|upkeep',
           '|turn|3']
    BREAK = ['|', '|t:|4', '|move|p2a: Starmie|Surf|p1a: Tauros', '|-end|p1a: Tauros|Substitute', '|', '|upkeep',
             '|turn|4']
    SWITCH = ['|', '|t:|4', '|split|p1', '|switch|p1a: Snorlax|Snorlax, L76, M|364/364',
              '|switch|p1a: Snorlax|Snorlax, L76, M|48/48', '|move|p2a: Starmie|Surf|p1a: Snorlax', '|split|p1',
              '|-damage|p1a: Snorlax|300/364', '|-damage|p1a: Snorlax|39/48', '|', '|upkeep', '|turn|4']
    TEAM = [('Tauros', 'Tauros, L79, M', '115/262')] + P1_TEAM[1:]

    def test_both_observers_with_sub_up(self):
        p1_answer = view(0, LOG_A + self.SUB, request('p1', self.TEAM), exact_state=True)
        p1 = cells(p1_answer)['numeric_features'][0]
        self.assertEqual((p1[1, HP], p1[1, SUB]), (F(115 / 262), F(65 / 262)))
        self.assertFalse(np.delete(p1[:, SUB], 1).any())
        self.assertFalse(p1_answer.absent['numeric_features'][1, SUB])   # a positive value, not an absence
        p2 = cells(view(1, LOG_A + self.SUB, request('p2', P2_TEAM), exact_state=True))['numeric_features'][0]
        self.assertEqual((p2[7, HP], p2[7, SUB]), (F(21 / 48), F(0.25)))   # floor(48 * 115 / 262) = 21
        self.assertFalse(np.delete(p2[:, SUB], 7).any())

    def test_negative_controls_break_switch_and_mask_off(self):
        broken = cells(view(1, LOG_A + self.SUB + self.BREAK, request('p2', P2_TEAM), exact_state=True))
        self.assertEqual(broken['numeric_features'][0][7, SUB], F(0.0))
        self.assertTrue(broken['numeric_features'][1][7, SUB])
        switched = cells(view(1, LOG_A + self.SUB + self.SWITCH, request('p2', P2_TEAM), exact_state=True))
        numeric = switched['numeric_features'][0]
        self.assertFalse(numeric[:, SUB].any())
        self.assertEqual([numeric[7, ACT], numeric[7, HP], numeric[8, ACT], numeric[8, HP]],
                         [F(0.0), F(21 / 48), F(1.0), F(39 / 48)])   # floor(48 * 300 / 364) = 39
        self.assertEqual(switched['attention_mask'][0][7:13].tolist(), [True, True, False, False, False, False])
        masked_off = cells(view(0, LOG_A + self.SUB, request('p1', self.TEAM), exact_state=False))
        self.assertFalse(masked_off['numeric_features'][0][:, SUB].any())
        self.assertTrue(masked_off['numeric_features'][1][1, SUB])   # asserted zero, not skipped

    def test_undeclared_exact_state_is_a_named_refusal(self):
        with self.assertRaises(po.OracleRefusal) as caught:
            view(0, LOG_A + self.SUB, request('p1', self.TEAM), exact_state=None)
        self.assertEqual(caught.exception.code, 'ORACLE_DECLARATION_REQUIRED')
        # without the substitute group no declaration is needed
        groups = tuple(name for name in po.T1_GROUPS if name != 'substitute')
        self.assertIn('numeric_features', cells(view(0, LOG_A + self.SUB, request('p1', self.TEAM), groups=groups,
                                                     exact_state=None)))


class ChannelTests(unittest.TestCase):
    """The port of extractChannelMessages (sim/battle.ts:33-66)."""

    def test_split_secret_and_shared(self):
        p1, p2 = po.channel_lines(LOG_A, 0), po.channel_lines(LOG_A, 1)
        self.assertIn('|-damage|p1a: Tauros|180/262', p1)
        self.assertIn('|-damage|p2a: Starmie|28/48', p1)
        self.assertNotIn('|-damage|p2a: Starmie|151/251', p1)
        self.assertIn('|-damage|p2a: Starmie|151/251', p2)
        self.assertNotIn('|-damage|p1a: Tauros|180/262', p2)
        self.assertFalse(any(line.startswith('|split|') or not line for line in p1 + p2))

    def test_empty_shared_line_is_dropped_and_string_input(self):
        log = '\n'.join(['|turn|1', '|split|p1', '|-hint|only p1 sees this', '', '|upkeep'])
        self.assertEqual(po.channel_lines(log, 0), ('|turn|1', '|-hint|only p1 sees this', '|upkeep'))
        self.assertEqual(po.channel_lines(log, 1), ('|turn|1', '|upkeep'))

    def test_refusals(self):
        for log, observer, code in ((['|split|p1', '|x'], 0, 'ORACLE_SPLIT_TRUNCATED'), (LOG_A, 2, 'ORACLE_OBSERVER'),
                                    (['|a\nb'], 0, 'ORACLE_LOG'), (7, 0, 'ORACLE_LOG')):
            with self.subTest(code=code), self.assertRaises(po.OracleRefusal) as caught:
                po.channel_lines(log, observer)
            self.assertEqual(caught.exception.code, code)


class RequestLegalityTests(unittest.TestCase):

    def legal(self, req, observer=0):
        return cells(po.derive(observer, po.channel_lines(LOG_A, observer), req, po.make_plan(('legal_actions',))))[
            'legal_action_mask'][0].tolist()

    def test_disabled_fainted_trapped_forced(self):
        team = list(P1_TEAM)
        team[2] = ('Gengar', 'Gengar, L76, M', '0 fnt')
        self.assertEqual(self.legal(request('p1', team, disabled=(1,))),
                         [True, False, True, True, True, False, True, True, True])
        self.assertEqual(self.legal(request('p1', team, trapped=True)), [True] * 4 + [False] * 5)
        self.assertEqual(self.legal(request('p1', team, moves=('Struggle',))),
                         [True, False, False, False, True, False, True, True, True])
        forced = list(team)
        forced[0] = ('Tauros', 'Tauros, L79, M', '0 fnt')
        self.assertEqual(self.legal(request('p1', forced, force=True)), [False] * 4 + [True, False, True, True, True])
        # switch targets follow request order around the active row
        self.assertEqual(self.legal(request('p1', team, active=3, force=True)),
                         [False] * 4 + [True, True, False, True, True])

    def test_own_core_fainted_row(self):
        team = list(P1_TEAM)
        team[2] = ('Gengar', 'Gengar, L76, M', '0 fnt')
        team[3] = ('Jolteon', 'Jolteon, L80, F', '125/251 par')
        answer = po.derive(0, po.channel_lines(LOG_A, 0), request('p1', team), po.make_plan(('own_core',)))
        numeric = cells(answer)['numeric_features'][0]
        self.assertEqual(numeric[3, [HP, ACT, LEG, PRE]].tolist(), [0.0, 0.0, 0.0, 1.0])
        self.assertEqual(answer.absent['numeric_features'][3, [HP, ACT, LEG, PRE]].tolist(), [True, True, True, False])
        self.assertEqual(numeric[4, HP], F(125 / 251))
        self.assertEqual(numeric[4, LEG], F(1.0))

    def test_refusals(self):
        cases = (
            (request('p1', P1_TEAM, wait=True), 'ORACLE_NO_DECISION'),
            (request('p1', P1_TEAM, maybe=True), 'ORACLE_MAYBE_TRAPPED'),
            (request('p2', P2_TEAM), 'ORACLE_REQUEST_OWNER'),
            (request('p1', [('Tauros', 'Tauros, L79, M', '180/262 xyz')] + P1_TEAM[1:]), 'ORACLE_CONDITION'),
            (request('p1', [('Tauros', 'Tauros, L79, M', '0/262')] + P1_TEAM[1:]), 'ORACLE_CONDITION'),
            (request('p1', P1_TEAM, active=None), 'ORACLE_REQUEST'),
            ('{not json', 'ORACLE_REQUEST'),
        )
        for req, code in cases:
            with self.subTest(code=code), self.assertRaises(po.OracleRefusal) as caught:
                po.derive(0, po.channel_lines(LOG_A, 0), req, po.make_plan(('legal_actions',)))
            self.assertEqual(caught.exception.code, code)
        # the positive control for the same calls
        self.assertEqual(len(self.legal(json.dumps(request('p1', P1_TEAM)))), 9)


class FoldRefusalTests(unittest.TestCase):

    def refuse(self, extra, code, observer=0, channel=None):
        lines = channel if channel is not None else po.channel_lines(LOG_A, observer) + tuple(extra)
        with self.assertRaises(po.OracleRefusal) as caught:
            po.derive(observer, lines, request(f'p{observer + 1}', P1_TEAM if observer == 0 else P2_TEAM),
                      po.make_plan(('opponent_core',)))
        self.assertEqual(caught.exception.code, code)

    def test_named_refusals(self):
        self.refuse(['|-transform|p2a: Starmie|p1a: Tauros'], 'ORACLE_UNSUPPORTED_LINE')
        self.refuse(['|move|p2a: Starmie|Baton Pass|p2a: Starmie'], 'ORACLE_UNSUPPORTED_LINE')
        self.refuse(['|-zzz|p2a: Starmie'], 'ORACLE_UNSUPPORTED_LINE')
        self.refuse(['|switch|p2a: Alakazam|Alakazam, L78, M|48/48|[from] Baton Pass'], 'ORACLE_SWITCH')
        self.refuse(['|-damage|p2: Starmie|20/48'], 'ORACLE_IDENT')
        self.refuse(['|turn|x'], 'ORACLE_TURN')
        self.refuse(['|-damage|p2a: Starmie|20/48', '|faint|p2a: Starmie'], 'ORACLE_FAINTED_ACTIVE')
        self.refuse(None, 'ORACLE_UNSUPPORTED_LINE', channel=tuple(LOG_A))          # unresolved |split|
        self.refuse(None, 'ORACLE_GENERATION', channel=('|gen|4',))
        self.refuse(None, 'ORACLE_HP_LINE', channel=('|-damage|p2a: Starmie|20/48',))
        self.refuse(None, 'ORACLE_LINE_FORMAT', channel=('turn|1',))

    def test_format_refusals(self):
        base = po.channel_lines(LOG_A, 0)
        self.refuse(None, 'ORACLE_FORMAT', channel=tuple(line for line in base if not line.startswith('|gen|')))
        self.refuse(None, 'ORACLE_FORMAT', channel=tuple(line for line in base if not line.startswith('|gametype|')))
        self.refuse(None, 'ORACLE_FORMAT', channel=tuple('|gametype|doubles' if line == '|gametype|singles' else line
                                                         for line in base))
        self.assertIn('|gametype|singles', base)                                # control: the base channel folds
        self.assertIn('numeric_features', cells(po.derive(0, base, request('p1', P1_TEAM),
                                                          po.make_plan(('opponent_core',)))))

    def test_positive_controls(self):
        replaced = po.channel_lines(LOG_A, 0) + ('|-damage|p2a: Starmie|0 fnt', '|faint|p2a: Starmie',
                                                 '|switch|p2a: Alakazam|Alakazam, L78, M|48/48', '|turn|3')
        numeric = cells(po.derive(0, replaced, request('p1', P1_TEAM), po.make_plan(('opponent_core',))))[
            'numeric_features'][0]
        self.assertEqual(numeric[7, [HP, ACT, LEG, PRE]].tolist(), [0.0, 0.0, 0.0, 1.0])
        self.assertEqual(numeric[8, [HP, ACT, LEG, PRE]].tolist(), [1.0, 1.0, 1.0, 1.0])

    def test_groups(self):
        for groups, code in ((('nope',), 'ORACLE_UNKNOWN_GROUP'), (('categorical',), 'ORACLE_NOT_COVERED'),
                             ((), 'ORACLE_GROUPS'), ('own_core', 'ORACLE_GROUPS'),
                             (('own_core', 'own_core'), 'ORACLE_GROUPS')):
            with self.subTest(groups=groups), self.assertRaises(po.OracleRefusal) as caught:
                po.make_plan(groups, exact_state=False)
            self.assertEqual(caught.exception.code, code)
        self.assertFalse(set(po.GROUPS) & set(po.NOT_COVERED))
        facts = po.parity_facts()
        self.assertEqual([fact['name'] for fact in facts], ['oracle.' + name for name in po.T1_GROUPS])
        self.assertEqual(facts[3], dict(name='oracle.field_core', field='numeric_features', rows=(0,), columns=(3, 5)))


# ---- the capture producer's entry point: expected_view(ctx) -----------------------------------------------------------
def request_line(req):
    return '|request|' + json.dumps(req, sort_keys=True)


def producer_ctx(observer, log, req, *, case_ids=('proof.t1.targeted',), declaration=None, earlier_request=None):
    """The context gpu_engine/proof_capture.py Recorder._view builds: the observer's owning lines are its channel
    with its literal |request| lines in place (an earlier request mid-stream when given, the current one last)."""
    channel = po.channel_lines(log, observer)
    line = request_line(req)
    owning = list(channel)
    if earlier_request is not None:
        owning.insert(len(owning) // 2, request_line(earlier_request))
    owning.append(line)
    return dict(step_id=f'run:s1:0:0:{observer}', observer=observer, request_line=line, packet=json.loads(line[9:]),
                owning_lines=tuple(owning), declaration=declaration,
                table_selection=dict(vocabulary_sha256='a' * 64), case_ids=list(case_ids))


def record_bits_equal(test, left, right):
    test.assertEqual(set(left['fields']), set(right['fields']))
    for name in left['fields']:
        for a, b in zip(left['fields'][name], right['fields'][name]):
            test.assertEqual((a.dtype, a.shape), (b.dtype, b.shape), name)
            test.assertTrue(np.array_equal(bits(a), bits(b)), name)


class ProducerEntryPointTests(unittest.TestCase):
    """expected_view(ctx) exactly as the capture producer calls it (gpu_engine/proof_capture.py Recorder._view):
    observer 0/1 to side, the own request passed separately, |request| lines stripped, the plan fixed first."""

    def test_answer_equals_derive_on_the_stripped_channel(self):
        req = request('p1', P1_TEAM)
        ctx = producer_ctx(0, LOG_A, req, earlier_request=request('p1', [('Tauros', 'Tauros, L79, M', '262/262')]
                                                                  + P1_TEAM[1:]))
        got = po.expected_view(ctx)
        want = po.derive(0, po.channel_lines(LOG_A, 0), req, po.make_plan(po.DEFAULT_GROUPS)).view
        record_bits_equal(self, got, want)
        self.assertEqual(got['fields']['numeric_features'][0][7, HP], F(28 / 48))
        self.assertEqual(got['fields']['numeric_features'][0][1, HP], F(180 / 262))   # the CURRENT request, not the earlier
        # control: the same owning lines handed to derive unstripped are refused (requests are a separate input)
        with self.assertRaises(po.OracleRefusal) as caught:
            po.derive(0, ctx['owning_lines'], req, po.make_plan(po.DEFAULT_GROUPS))
        self.assertEqual(caught.exception.code, 'ORACLE_UNSUPPORTED_LINE')

    def test_the_capture_record_shape(self):
        got = po.expected_view(producer_ctx(0, LOG_A, request('p1', P1_TEAM)))
        self.assertIs(type(got), dict)
        self.assertEqual(set(got), {'fields', 'blocks'})
        self.assertEqual(got['blocks'], {})
        self.assertIs(type(got['fields']), dict)
        self.assertEqual(set(got['fields']), set(po.expected_view.plan.masks))
        for name, pair in got['fields'].items():
            values, mask = pair
            shape, dtype = po.FIELDS[name]
            self.assertEqual(len(pair), 2)
            self.assertEqual((values.shape, values.dtype, mask.shape, mask.dtype), (shape, dtype, shape, np.bool_))
            self.assertTrue(np.array_equal(mask, po.expected_view.plan.masks[name]))
        self.assertTrue(any(mask.any() for _, mask in got['fields'].values()))   # never an empty oracle

    def test_observer_maps_to_its_own_side(self):
        p2 = po.expected_view(producer_ctx(1, LOG_A, request('p2', P2_TEAM)))['fields']['numeric_features'][0]
        self.assertEqual((p2[1, HP], p2[7, HP]), (F(151 / 251), F(32 / 48)))
        for observer, req, code in ((1, request('p1', P1_TEAM), 'ORACLE_REQUEST_OWNER'),
                                    (0, request('p2', P2_TEAM), 'ORACLE_REQUEST_OWNER')):
            ctx = producer_ctx(observer, LOG_A, req)
            with self.subTest(observer=observer), self.assertRaises(po.OracleRefusal) as caught:
                po.expected_view(ctx)
            self.assertEqual(caught.exception.code, code)
        for bad in (2, -1, True, '0', None):
            ctx = dict(producer_ctx(0, LOG_A, request('p1', P1_TEAM)), observer=bad)
            with self.subTest(observer=bad), self.assertRaises(po.OracleRefusal) as caught:
                po.expected_view(ctx)
            self.assertEqual(caught.exception.code, 'ORACLE_OBSERVER')

    def test_the_plan_is_fixed_before_any_context(self):
        self.assertNotIn('substitute', po.DEFAULT_GROUPS)
        self.assertEqual(po.expected_view.plan.groups, po.DEFAULT_GROUPS)
        self.assertIn(po.expected_view.plan.plan_sha256, po.expected_view.identity)
        oracle = po.ExpectedView(po.T1_GROUPS, exact_state=True)
        plan = oracle.plan
        for observer, log, req in PlanTests.SCENARIOS:
            answer = oracle.answer(producer_ctx(observer, log, req))
            self.assertIs(answer.plan, plan)
            for field, mask in plan.masks.items():
                self.assertTrue(np.array_equal(answer.view['fields'][field][1], mask), field)
        self.assertIs(oracle.plan, plan)
        # the substitute group answered through the entry point once exact_state is declared at construction
        sub = oracle(producer_ctx(0, LOG_A + SubstituteTests.SUB, request('p1', SubstituteTests.TEAM)))
        self.assertEqual(sub['fields']['numeric_features'][0][1, SUB], F(65 / 262))
        # the declaration is refused when the oracle is built, before any context
        with self.assertRaises(po.OracleRefusal) as caught:
            po.ExpectedView(po.T1_GROUPS)
        self.assertEqual(caught.exception.code, 'ORACLE_DECLARATION_REQUIRED')
        with self.assertRaises(po.OracleRefusal) as caught:
            po.ExpectedView(('stall_counter',), exact_state=False)
        self.assertEqual(caught.exception.code, 'ORACLE_NOT_COVERED')

    def test_context_refusals(self):
        base = producer_ctx(0, LOG_A, request('p1', P1_TEAM))
        line = base['request_line']
        other = request_line(request('p1', P1_TEAM, disabled=(1,)))
        cases = (
            (dict(base, snapshot=SNAPSHOT_A), 'ORACLE_CONTEXT'),
            ({k: v for k, v in base.items() if k != 'case_ids'}, 'ORACLE_CONTEXT'),
            (dict(base, case_ids='proof.t1.targeted'), 'ORACLE_CONTEXT'),
            (dict(base, request_line=line[len('|request|'):]), 'ORACLE_REQUEST'),
            (dict(base, request_line='|request|{not json', owning_lines=base['owning_lines'][:-1]
                  + ('|request|{not json',)), 'ORACLE_REQUEST'),
            (dict(base, packet=json.loads(other[9:])), 'ORACLE_REQUEST_MISMATCH'),
            (dict(base, owning_lines=base['owning_lines'][:-1]), 'ORACLE_REQUEST_NOT_OWNED'),
            (dict(base, owning_lines=base['owning_lines'] + (other,)), 'ORACLE_REQUEST_NOT_OWNED'),
            (dict(base, declaration=SimpleNamespace(v6_blocks=(SimpleNamespace(v6_key='state.delayed.v1'),))),
             'ORACLE_V6_BLOCKS_NOT_COVERED'),
            (dict(base, declaration=object()), 'ORACLE_DECLARATION'),
        )
        for ctx, code in cases:
            with self.subTest(code=code), self.assertRaises(po.OracleRefusal) as caught:
                po.expected_view(ctx)
            self.assertEqual(caught.exception.code, code)
        self.assertRegex(caught.exception.code, r'^[A-Z][A-Z0-9_]*$')
        # positive controls for the same entry point
        self.assertIn('numeric_features', po.expected_view(base)['fields'])
        self.assertIn('numeric_features',
                      po.expected_view(dict(base, declaration=SimpleNamespace(v6_blocks=())))['fields'])
        self.assertIn('numeric_features', po.expected_view(dict(base, case_ids=('a', 'b')))['fields'])

    def test_whole_view_cases_refuse_by_name_through_the_entry_point(self):
        for case in po.B07_WHOLE_VIEW_CASES:
            ctx = producer_ctx(0, LOG_A, request('p1', P1_TEAM), case_ids=('proof.t1.targeted', case))
            for oracle in (po.expected_view, po.ExpectedView(po.T1_GROUPS, exact_state=True)):
                with self.subTest(case=case), self.assertRaises(po.OracleRefusal) as caught:
                    oracle(ctx)
                self.assertEqual(caught.exception.code, 'ORACLE_WHOLE_VIEW_NOT_COVERED')
        # once nothing is uncovered: the whole-view plan, which needs exact_state declared at construction
        ctx = producer_ctx(0, LOG_A, request('p1', P1_TEAM), case_ids=(po.B07_WHOLE_VIEW_CASES[0],))
        with mock.patch.object(po, 'whole_view_refusal', return_value=None):
            with self.assertRaises(po.OracleRefusal) as caught:
                po.expected_view(ctx)
            self.assertEqual(caught.exception.code, 'ORACLE_DECLARATION_REQUIRED')
            oracle = po.ExpectedView(exact_state=False)
            answer = oracle.answer(ctx)
        self.assertIs(answer.plan, oracle.whole_view_plan)
        self.assertEqual(answer.plan.groups, tuple(po.GROUPS))

    def test_hidden_information_cannot_change_the_entry_point_answer(self):
        hidden = [hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest() for s in (SNAPSHOT_A, SNAPSHOT_B)]
        self.assertNotEqual(hidden[0], hidden[1])
        ctx_a = producer_ctx(0, LOG_A, request('p1', P1_TEAM))
        ctx_b = producer_ctx(0, LOG_B, request('p1', P1_TEAM))
        self.assertEqual(ctx_a['owning_lines'], ctx_b['owning_lines'])   # p1's owning stream is the same
        a, b = po.expected_view.answer(ctx_a), po.expected_view.answer(ctx_b)
        record_bits_equal(self, a.view, b.view)
        self.assertEqual(a.consumed_sha256, b.consumed_sha256)
        shown = a.view['fields']['numeric_features'][0][7, HP]
        for snapshot in (SNAPSHOT_A, SNAPSHOT_B):
            self.assertNotEqual(shown, F(snapshot['p2']['active']['hp'] / snapshot['p2']['active']['maxhp']))
        # the snapshot has no way in: a context that carries it is refused
        with self.assertRaises(po.OracleRefusal) as caught:
            po.expected_view(dict(ctx_a, snapshot=SNAPSHOT_A))
        self.assertEqual(caught.exception.code, 'ORACLE_CONTEXT')
        # controls: a change p1 can see changes the answer; p2, who sees the hidden fact, gets a different answer
        c = po.expected_view.answer(producer_ctx(0, LOG_C, request('p1', P1_TEAM)))
        self.assertEqual(differing_cells(a, c, 'numeric_features'), [(7, HP)])
        a2 = po.expected_view.answer(producer_ctx(1, LOG_A, request('p2', P2_TEAM)))
        b2 = po.expected_view.answer(producer_ctx(1, LOG_B, request('p2', P2_TEAM_B)))
        self.assertEqual(differing_cells(a2, b2, 'numeric_features'), [(1, HP)])

    def test_three_readers_agreeing_on_a_wrong_value_fail_against_the_entry_point(self):
        truth = po.expected_view(producer_ctx(0, LOG_A, request('p1', P1_TEAM)))
        self.assertTrue(reducer_rule(agreeing_readers(truth), truth)['joint'])     # positive control
        readers = agreeing_readers(truth)
        set_all(readers, 'numeric_features', (7, HP), F(151 / 251))               # the leaked private exact HP
        result = reducer_rule(readers, truth)
        self.assertEqual(result['reader_bad'], {})
        self.assertEqual(result['oracle_bad'], {(name, 'numeric_features'): [[7, HP]] for name in READERS})


# ---- transcription of the contract layout, checked against the contract source text --------------------------------
# The review accepts sharing frozen schema constants; these checks keep the transcription honest without importing
# the reader's module.
def _assigned(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.target.id == name:
            return node.value
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name) and target.id == name:
                    return node.value
                if isinstance(target, ast.Tuple) and name in [getattr(e, 'id', None) for e in target.elts]:
                    index = [e.id for e in target.elts].index(name)
                    return node.value.elts[index]
    raise AssertionError(f'{name} is not assigned in the contract source')


def v4_layout_columns(source):
    """Physical v4 positions of the core and pokemon_state names, from the layout table text (showdown.py:840-889,
    1080-1100): v4 keeps the group order without the history group and drops the two pinned tier-2 columns."""
    tree = ast.parse(source)
    groups = _assigned(tree, '_V3_NUMERIC_LAYOUT_GROUPS').elts
    names = [g.elts[0].value for g in groups]
    if names[:2] != ['core', 'pokemon_state'] or 'history' in names[:2]:
        raise AssertionError(f'unexpected group order {names}')
    dropped_call = _assigned(tree, '_V4_DROPPED_CURRENT_STATE_NUMERIC_INDICES')
    dropped = {e.id for e in dropped_call.args[0].elts}
    ordered = [e.id for e in groups[0].elts[1].elts] + [e.id for e in groups[1].elts[1].elts if e.id not in dropped]
    return {name[len('NUMERIC_'):]: index for index, name in enumerate(ordered)}


def contract_constants(v5_source, actions_source):
    v5 = ast.parse(v5_source)
    values = {name: _assigned(v5, name).value for name in
              ('V4_TOKENS', 'V5_TOKENS', 'NUMERIC_FEATURES', 'CATEGORICAL_FEATURES', 'OPPONENT_OFFSET',
               'BELIEF_OFFSET', 'BELIEF_TYPE')}
    values['ACTION_COUNT'] = _assigned(ast.parse(actions_source), 'ACTION_COUNT').value
    values['MOVE_ACTION_COUNT'] = _assigned(ast.parse(actions_source), 'MOVE_ACTION_COUNT').value
    roles = re.search(r'self\.token_type_ids\[:V4_TOKENS\] != (\(0,\) \+ \(1,\) \* 6 \+ \(2,\) \* 6 \+ \(3,\) \* 9 '
                      r'\+ \(5,\))', v5_source)
    values['V4_ROLES'] = eval(roles.group(1), {}) if roles else None   # a literal tuple expression from the text
    return values


class TranscriptionTests(unittest.TestCase):
    SHOWDOWN = ROOT / 'src' / 'pokezero' / 'showdown.py'

    def test_numeric_columns_match_the_layout_table(self):
        columns = v4_layout_columns(self.SHOWDOWN.read_text(encoding='utf-8'))
        for name, index in po.COLUMNS.items():
            self.assertEqual(columns[name], index, name)

    def test_negative_control_mutated_layout(self):
        source = self.SHOWDOWN.read_text(encoding='utf-8')
        start = source.index('_V3_NUMERIC_LAYOUT_GROUPS: tuple')
        mutated = (source[:start] + source[start:].replace('NUMERIC_ACTIVE,\n            NUMERIC_LEGAL,',
                                                           'NUMERIC_LEGAL,\n            NUMERIC_ACTIVE,', 1))
        self.assertNotEqual(mutated, source)
        columns = v4_layout_columns(mutated)
        self.assertNotEqual((columns['ACTIVE'], columns['LEGAL']), (po.COLUMNS['ACTIVE'], po.COLUMNS['LEGAL']))

    def test_token_layout_matches_the_contract(self):
        values = contract_constants((ROOT / 'src' / 'pokezero' / 'v5_contract.py').read_text(encoding='utf-8'),
                                    (ROOT / 'src' / 'pokezero' / 'actions.py').read_text(encoding='utf-8'))
        self.assertEqual((values['V5_TOKENS'], values['NUMERIC_FEATURES'], values['CATEGORICAL_FEATURES']),
                         (po.V5_TOKENS, po.NUMERIC_FEATURES, po.CATEGORICAL_FEATURES))
        self.assertEqual((values['ACTION_COUNT'], values['MOVE_ACTION_COUNT']), (po.ACTION_COUNT,
                                                                                 po.MOVE_ACTION_COUNT))
        self.assertEqual((values['OPPONENT_OFFSET'], values['BELIEF_OFFSET']), (po.OPPONENT_OFFSET,
                                                                                po.BELIEF_OFFSET))
        self.assertEqual(values['V4_ROLES'], po.TOKEN_TYPE_IDS[:values['V4_TOKENS']])
        self.assertEqual(po.TOKEN_TYPE_IDS[values['BELIEF_OFFSET']:], (values['BELIEF_TYPE'],) * 6)
        self.assertEqual(po.TOKEN_TYPE_IDS.index(5), po.STATS_TOKEN)

    def test_substitute_convention_text(self):
        source = self.SHOWDOWN.read_text(encoding='utf-8')
        body = source[source.index('def _substitute_hp_fraction'):source.index('def _gen3_stat')]
        self.assertIn('return (max_hp // 4) / float(max_hp)', body)
        self.assertIn('return 0.25', body)


# ---- import independence ---------------------------------------------------------------------------------------------
ALLOWED_IMPORTS = frozenset({'__future__', 'collections.abc', 'dataclasses', 'hashlib', 'json', 're', 'types', 'numpy'})


def imported_modules(source):
    out = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            out.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            out.add('.' * node.level + (node.module or ''))
    return out


def forbidden_loaded(modules):
    return sorted(m for m in modules if m == 'pokezero' or m.startswith('pokezero.') or m in ('jax', 'torch')
                  or (m.startswith('gpu_engine.') and m != 'gpu_engine.proof_oracle'))


class IndependenceTests(unittest.TestCase):

    def test_static_imports(self):
        source = (ROOT / 'gpu_engine' / 'proof_oracle.py').read_text(encoding='utf-8')
        self.assertEqual(imported_modules(source) - ALLOWED_IMPORTS, set())
        self.assertNotIn('importlib', source)
        self.assertNotIn('__import__', source)
        # negative controls: the same check flags a reader import
        for bad in ('from pokezero import showdown', 'import gpu_engine.v4_encoder', 'from . import public_wire'):
            self.assertTrue(imported_modules(bad) - ALLOWED_IMPORTS, bad)

    def test_fresh_interpreter_loads_no_reader(self):
        probe = ('import json, sys; import gpu_engine.proof_oracle; '
                 'print(json.dumps(sorted(m for m in sys.modules if m.split(".")[0] in ("pokezero", "gpu_engine", '
                 '"jax", "torch"))))')
        env = dict(os.environ, JAX_PLATFORMS='cpu', PYTHONPATH=str(ROOT))
        result = subprocess.run([sys.executable, '-B', '-c', probe], cwd=str(ROOT), env=env, capture_output=True,
                                text=True, timeout=120, check=True)
        loaded = json.loads(result.stdout.strip().splitlines()[-1])
        self.assertEqual(forbidden_loaded(loaded), [])
        self.assertIn('gpu_engine.proof_oracle', loaded)
        # negative control for the detector
        self.assertEqual(forbidden_loaded(['gpu_engine.proof_oracle', 'pokezero.showdown', 'gpu_engine.public_wire']),
                         ['gpu_engine.public_wire', 'pokezero.showdown'])


if __name__ == '__main__':
    unittest.main()
