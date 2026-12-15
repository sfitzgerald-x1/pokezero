"""Simulator anchors (gpu_engine/a2_anchors.py) and their frozen applicability predicates: controls (stdlib only).

The battles here are hand-built in the December simulator's `State.serializeBattle` shape, each step written from the
simulator source it cites (statusState time/skippedTime/startTime, deductPP's clamp, the Gen 3 switch-in strip). The
reader facts are authored by hand per case; the correct values are written out, never produced by the anchor. Each
fault family has a one-side fault (one reader wrong) and a BOTH-SIDES fault (D, W and P wrong the same way, so they
agree with each other): the anchor must flag every wrong reader in both.
"""
import ast
import copy
import json
import subprocess
import sys
import unittest
from pathlib import Path

from gpu_engine import a2_anchors as anchors
from gpu_engine import a2_applicability as app
from gpu_engine.a2_records import Boundary, MonFacts, PublicFacts, READERS

ROOT = Path(__file__).resolve().parents[1]
NO_MARK = {'readers': {r: {'knocked_mark': False} for r in READERS}}
MARK_D = {'readers': {'D': {'knocked_mark': True}, 'W': {'knocked_mark': False}, 'P': {'knocked_mark': False}}}


# ---------------------------------------------------------------------------------------------------------------
# A serialized battle, built step by step.

def mon(species, moves, *, item='', ability='', types=('normal',), index=0):
    return {'set': {'species': species.title(), 'name': species.title()}, 'pzIndex': index, 'status': '',
            'statusState': {}, 'item': item, 'itemKnockedOff': False, 'ability': ability, 'baseAbility': ability,
            'isActive': False, 'hp': 100, 'maxhp': 100, 'fainted': False, 'transformed': False, 'types': list(types),
            'moveSlots': [{'id': mid, 'move': mid, 'pp': pp, 'maxpp': maxpp, 'target': target, 'used': False}
                          for mid, pp, maxpp, target in moves]}


class Battle:
    def __init__(self, team1, team2):
        self.sides = [[mon(**m, index=i) for i, m in enumerate(team)] for team in (team1, team2)]
        self.order = [list(range(len(t))) for t in self.sides]     # simulator side.pokemon order (active first)
        self.log = ['|start']
        self.step = 0

    def m(self, side, physical):
        return self.sides[side][physical]

    def name(self, side, physical):
        return f'p{side + 1}a: {self.m(side, physical)["set"]["name"]}'

    def active(self, side):
        return next(i for i, x in enumerate(self.sides[side]) if x['isActive'])

    def lines(self, *lines):
        self.log.extend(lines)

    def switch(self, side, physical, kind='switch'):
        old = [i for i, x in enumerate(self.sides[side]) if x['isActive']]
        for i in old:
            self.sides[side][i]['isActive'] = False
        self.sides[side][physical]['isActive'] = True
        self.order[side].remove(physical)
        self.order[side].insert(0, physical)
        species = self.m(side, physical)['set']['species']
        self.log += [f'|split|p{side + 1}', f'|{kind}|{self.name(side, physical)}|{species}|100/100',
                     f'|{kind}|{self.name(side, physical)}|{species}|100/100']

    def boundary(self, requests=(None, None), facts=None):
        battle = {'sides': [{'pokemon': [copy.deepcopy(self.sides[s][i]) for i in self.order[s]]} for s in range(2)],
                  'log': list(self.log)}
        b = Boundary('witness', 'test/base', self.step, battle, tuple(requests), ((), ()),
                     tuple(tuple(x['set']['species'].lower() for x in self.sides[s]) for s in range(2)),
                     (True, True), (3, 3), ((), ()), facts or {}, None)
        self.step += 1
        return b


def _mon_in(b, side, physical):
    return next(x for x in b.battle['sides'][side]['pokemon'] if x['pzIndex'] == physical)


def ledger(b, side, physical, only=None):
    """((move, maxpp - pp), ...) of a Pokemon's base slots at boundary b, optionally only the named moves."""
    m = _mon_in(b, side, physical)
    slots = m.get('baseMoveSlots') or m['moveSlots']
    return tuple((ms['id'], ms['maxpp'] - ms['pp']) for ms in slots if only is None or ms['id'] in only)


def exact_cols(b, side, physical):
    """The owner's exact PP column per base move (float32 pp/maxpp), as the encoder writes it on own tokens."""
    m = _mon_in(b, side, physical)
    slots = m.get('baseMoveSlots') or m['moveSlots']
    return [anchors.f32(ms['pp'] / ms['maxpp']) for ms in slots]


def facts_for(battle, b, declared, overrides=None):
    """{reader: (PublicFacts p1-obs, PublicFacts p2-obs)}: correct neutral facts for every own Pokemon and every
    opponent in `declared` ({(side, physical): set of declared move ids}; a key present = seen), then the per-reader
    overrides[reader][(observer, side, physical)] = MonFacts. Neutral: PP ledgers from the battle (correct while no
    clamp hides a charge), not asleep, item never named."""
    out = {}
    for reader in READERS:
        pair = []
        for observer in range(2):
            own, opp = [], []
            for side, bucket in ((observer, own), (1 - observer, opp)):
                for physical in range(len(battle.sides[side])):
                    species = battle.sides[side][physical]['set']['species'].lower()
                    spec = None
                    if side == observer:
                        own_moves = ledger(b, side, physical)
                        spec = mf(species, physical, moves=own_moves, held=None,
                                  pp_cols=exact_cols(b, side, physical), valid=[True] * len(own_moves))
                    elif (side, physical) in declared:
                        spec = mf(species, physical, moves=ledger(b, side, physical, declared[(side, physical)]), held=1.0)
                    spec = ((overrides or {}).get(reader) or {}).get((observer, side, physical), spec)
                    bucket.append(spec)
            pair.append(PublicFacts(reader, observer, tuple(opp), tuple(own), (), None))
        out[reader] = tuple(pair)
    return out


def mf(species, physical, *, moves=(), pp_cols=None, valid=None, copied=(), held=None, shown='', removed=False,
       knocked=None, sleep=(0, 0, False, 0), cols=(0.0, 0.0, 0.0), status=''):
    return MonFacts(physical, species, tuple(moves), tuple(pp_cols if pp_cols is not None else [None] * len(moves)),
                    tuple(valid if valid is not None else [None] * len(moves)), tuple(copied), held, shown, removed,
                    knocked, tuple(sleep), tuple(cols), status)


def run(battle_steps, tracker):
    rows = []
    for b in battle_steps:
        rows += tracker.observe(b)
    return rows + tracker.finish()


def fails(rows, anchor=None):
    return [r for r in rows if r['status'] == 'fail' and (anchor is None or r['anchor'] == anchor)]


def failed_readers(rows, anchor):
    return sorted({x for r in fails(rows, anchor) for x in r['failed']})


# ---------------------------------------------------------------------------------------------------------------

class ImportIndependenceTests(unittest.TestCase):
    ALLOWED = {'re', 'math', 'struct', 'json', 'typing', 'a2_records', 'a2_applicability', 'a2_applicability_v2', 'argparse', 'gzip', 'sys'}   # the last three: the offline CLI

    def test_modules_import_no_fold_hook_encoder_or_engine(self):
        for name in ('a2_anchors', 'a2_applicability', 'a2_applicability_v2'):
            tree = ast.parse((ROOT / 'gpu_engine' / f'{name}.py').read_text())
            imported = set()
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported |= {a.name.split('.')[-1] for a in node.names}
                elif isinstance(node, ast.ImportFrom):
                    imported |= ({node.module.split('.')[-1]} if node.module else {a.name for a in node.names})
            self.assertLessEqual(imported, self.ALLOWED, name)

    def test_fresh_process_loads_only_the_record_types(self):
        code = ('import sys, json; import gpu_engine.a2_anchors; '
                'print(json.dumps(sorted(m for m in sys.modules if m.startswith(("gpu_engine", "pokezero", "jax", "numpy")))))')
        out = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, check=True).stdout
        self.assertEqual(json.loads(out), ['gpu_engine', 'gpu_engine.a2_anchors', 'gpu_engine.a2_applicability',
                                           'gpu_engine.a2_applicability_v2', 'gpu_engine.a2_records'])


# ---------------------------------------------------------------------------------------------------------------
# S-SLEEP

def sleep_case(*, early_bird=False, rest=False, drag=False, faint=False):
    """p2's Snorlax B (physical 0) and bench Skarmory (physical 1) against p1's Smeargle A.
    Step 1: A's Spore puts B to sleep and B, slower, attempts a plain move in the same turn (cant slp with no move
    line: skippedTime stays 0, data/mods/gen3/conditions.ts:35-39); or B uses Rest (time 3, startTime 3).
    Step 2: B attempts Sleep Talk (cant slp, then Sleep Talk and the called Body Slam: skippedTime 1, :35-37).
    Step 3: B leaves (a voluntary switch, or A's Roar drags it): time += skippedTime, skippedTime 0 (:20-23).
    Returns (battle, boundaries, B's public count per boundary, declared moves per boundary)."""
    ability = 'earlybird' if early_bird else 'thickfat'
    bt = Battle([dict(species='smeargle', moves=[('spore', 24, 24, 'normal'), ('roar', 32, 32, 'normal')])],
                [dict(species='snorlax', moves=[('sleeptalk', 16, 16, 'self'), ('bodyslam', 24, 24, 'normal'),
                                                ('rest', 16, 16, 'self')], ability=ability),
                 dict(species='skarmory', moves=[('spikes', 32, 32, 'foeSide')])])
    bt.switch(0, 0)
    bt.switch(1, 0)
    u = 2 if early_bird else 1
    out = [bt.boundary()]
    declared = [{(0, 0): set(), (1, 0): set()}]
    B = bt.m(1, 0)
    if rest:
        B['hp'] = 50
        bt.lines(f'|move|{bt.name(1, 0)}|Rest|{bt.name(1, 0)}', f'|-status|{bt.name(1, 0)}|slp|[from] move: Rest')
        B['status'], B['statusState'] = 'slp', {'id': 'slp', 'time': 3, 'startTime': 3, 'skippedTime': 0}
        B['moveSlots'][2]['pp'] -= 1
        counts = [None, 0]
        declared.append({(0, 0): set(), (1, 0): {'rest'}})
    else:
        bt.lines(f'|move|{bt.name(0, 0)}|Spore|{bt.name(1, 0)}', f'|-status|{bt.name(1, 0)}|slp|[from] move: Spore',
                 f'|cant|{bt.name(1, 0)}|slp')
        bt.m(0, 0)['moveSlots'][0]['pp'] -= 1
        B['status'], B['statusState'] = 'slp', {'id': 'slp', 'time': 5 - u, 'skippedTime': 0}
        counts = [None, 1]
        declared.append({(0, 0): {'spore'}, (1, 0): set()})
    out.append(bt.boundary())
    bt.lines(f'|cant|{bt.name(1, 0)}|slp', f'|move|{bt.name(1, 0)}|Sleep Talk|{bt.name(1, 0)}',
             f'|move|{bt.name(1, 0)}|Body Slam|{bt.name(0, 0)}|[from]move: Sleep Talk')
    B['moveSlots'][0]['pp'] -= 1
    B['statusState']['time'] -= u
    B['statusState']['skippedTime'] = 1
    counts.append(counts[-1] + 1)
    declared.append({k: set(v) for k, v in declared[-1].items()})
    declared[-1][(1, 0)] |= {'sleeptalk', 'bodyslam'}
    out.append(bt.boundary())
    declared.append({k: set(v) for k, v in declared[-1].items()})
    if faint:
        # B faints asleep (sim/battle.ts:2610-2632 then checkFainted's status 'fnt', :2562); statusState stays stale.
        # Its sleep values hold at their pre-faint value at this and every later boundary (the fainted-member rule).
        bt.lines(f'|move|{bt.name(0, 0)}|Roar|{bt.name(1, 0)}', f'|-damage|{bt.name(1, 0)}|0 fnt', f'|faint|{bt.name(1, 0)}')
        bt.m(0, 0)['moveSlots'][1]['pp'] -= 1
        declared[-1][(0, 0)].add('roar')
        B.update(hp=0, status='fnt', fainted=True, isActive=False)
        counts.append(counts[-1])
        out.append(bt.boundary())
        declared.append({k: set(v) for k, v in declared[-1].items()})
        bt.switch(1, 1)
        declared[-1][(1, 1)] = set()
        counts.append(counts[-1])
        out.append(bt.boundary())
        return bt, out, counts, declared
    if drag:
        bt.lines(f'|move|{bt.name(0, 0)}|Roar|{bt.name(1, 0)}')
        bt.m(0, 0)['moveSlots'][1]['pp'] -= 1
        bt.switch(1, 1, kind='drag')
        declared[-1][(0, 0)].add('roar')
    else:
        bt.switch(1, 1)
    declared[-1][(1, 1)] = set()
    B['statusState']['time'] += B['statusState']['skippedTime']
    B['statusState']['skippedTime'] = 0
    counts.append(counts[-1] - 1)
    out.append(bt.boundary())
    return bt, out, counts, declared


def sleep_facts(bt, boundaries, counts, declared, *, rest, wrong=None, wrong_readers=(), revealed=False, faint=False):
    """Correct reader facts, B's sleep authored by hand: count per boundary, skipped 1 only after the Sleep Talk turn,
    REST_SLEEP for Rest, WAKE_KNOWN 1 on B's own token for Rest (and on the opponent's when `revealed`). `wrong`
    replaces the count at given boundary indexes for the named readers."""
    out = []
    for i, b in enumerate(boundaries):
        over = {}
        for reader in READERS:
            over[reader] = {}
            count = counts[i]
            if wrong is not None and reader in wrong_readers and wrong.get(i) is not None:
                count = wrong[i]
            if count is None:
                continue
            for observer in range(2):
                own = observer == 1
                wake = 1.0 if rest and (own or revealed) else 0.0
                moves = ledger(b, 1, 0) if own else ledger(b, 1, 0, declared[i][(1, 0)])
                cleared = faint and i > 2 and own      # an own fainted member's encoded status and sleep are cleared
                over[reader][(observer, 1, 0)] = mf('snorlax', 0, moves=moves, held=None if own else 1.0,
                    status='' if cleared else 'slp',
                    pp_cols=exact_cols(b, 1, 0) if own else None, valid=[True] * len(moves) if own else None,
                    sleep=(count, 1 if (i == 2 or (faint and i > 2)) else 0, rest, 0),
                    cols=(0.0, 0.0, 0.0) if cleared else (anchors.f32(min(count, 5) / 5), 1.0 if rest else 0.0, wake))
        out.append(b._replace(facts=facts_for(bt, b, declared[i], over)))
    return out


def status_case(reader_status='tox'):
    """p1's Gorebyss (0) and bench Huntail (1) against p2's Articuno. Step 1, exactly as in the real game: Huntail
    switches in at 5/100, Articuno's Toxic badly poisons it, and Toxic damage faints it before the next boundary. It
    is never alive at a boundary while poisoned. Every reader's opponent token holds `reader_status`."""
    bt = Battle([dict(species='gorebyss', moves=[('surf', 24, 24, 'normal')]),
                 dict(species='huntail', moves=[('crunch', 24, 24, 'normal')])],
                [dict(species='articuno', moves=[('toxic', 16, 16, 'normal')])])
    bt.switch(0, 0)
    bt.switch(1, 0)
    out = [bt.boundary()]
    declared = [{(0, 0): set(), (1, 0): set()}]
    bt.switch(0, 1)
    del bt.log[-3:]
    H = bt.m(0, 1)
    H['hp'] = 5
    bt.lines('|switch|p1a: Huntail|Huntail, L89, M|5/100', '|move|p2a: Articuno|Toxic|p1a: Huntail',
             '|-status|p1a: Huntail|tox', '|-damage|p1a: Huntail|0 fnt|[from] psn', '|faint|p1a: Huntail')
    bt.m(1, 0)['moveSlots'][0]['pp'] -= 1
    H.update(hp=0, status='fnt', fainted=True, isActive=False)
    out.append(bt.boundary())
    declared.append({(0, 0): set(), (0, 1): set(), (1, 0): {'toxic'}})
    facts = []
    for i, b in enumerate(out):
        over = {}
        if i == 1:
            for reader in READERS:
                over[reader] = {(1, 0, 1): mf('huntail', 1, moves=ledger(b, 0, 1, set()), held=1.0, status=reader_status)}
        facts.append(b._replace(facts=facts_for(bt, b, declared[i], over)))
    return facts


class StatusAnchorTests(unittest.TestCase):
    def _rows(self, boundaries):
        tracker = anchors.AnchorTracker('test/base', None, own_pp_readers=READERS, capabilities=NO_MARK)
        return run(boundaries, tracker)

    def test_poisoned_mid_turn_and_fainted_to_it_holds_the_poison(self):
        rows = self._rows(status_case())
        huntail = [r for r in rows if r['anchor'] == 'S-STATUS.token' and r['side'] == 0 and r['physical'] == 1
                   and r['step'] == 1]
        self.assertEqual({(r['role'], r['expected']) for r in huntail}, {('own', ''), ('opponent', 'tox')})
        self.assertEqual(fails(rows, 'S-STATUS.token'), [])

    def test_readers_that_drop_the_mid_turn_status_are_caught(self):
        rows = self._rows(status_case(reader_status=''))
        self.assertEqual(failed_readers(rows, 'S-STATUS.token'), sorted(READERS))

    def test_the_offline_replay_agrees(self):
        bs = status_case()
        tracker = anchors.AnchorTracker('test/base', None, own_pp_readers=READERS, capabilities=NO_MARK)
        fresh = anchors.AnchorTracker('test/base', None, own_pp_readers=READERS, capabilities=NO_MARK)
        last = [r for r in run(bs, tracker) if r['anchor'] == 'S-STATUS.token' and r['step'] == 1]
        only = [r for r in run(bs[1:], fresh) if r['anchor'] == 'S-STATUS.token' and r['step'] == 1]
        self.assertEqual(sorted(map(repr, last)), sorted(map(repr, only)))


class SleepAnchorTests(unittest.TestCase):
    def _rows(self, boundaries, capabilities=NO_MARK, corrupt=None):
        tracker = anchors.AnchorTracker('test/base', None, own_pp_readers=READERS, capabilities=capabilities, corrupt=corrupt)
        return run(boundaries, tracker), tracker

    def _case(self, wrong=None, wrong_readers=(), revealed=False, **kw):
        bt, bs, counts, declared = sleep_case(**kw)
        return bt, sleep_facts(bt, bs, counts, declared, rest=kw.get('rest', False), wrong=wrong,
                               wrong_readers=wrong_readers, revealed=revealed), counts

    def test_induced_sleep_same_step_attempt_sleep_talk_and_departure_refund(self):
        bt, bs, counts = self._case()
        self.assertEqual(counts, [None, 1, 2, 1])
        rows, tracker = self._rows(bs)
        self.assertEqual(tracker.identity_failures, 0)
        self.assertFalse(fails(rows), fails(rows)[:3])
        raw = [r for r in rows if r['anchor'] == 'S-SLEEP.raw' and r['side'] == 1 and r['physical'] == 0]
        self.assertEqual([r['expected']['count'] for r in raw if r['observer'] == 0], [1, 2, 1])
        # the bench value changes at the departure boundary itself, before any re-entry; timer units net of the refund
        last = [r['expected'] for r in raw if r['step'] == 3]
        self.assertEqual([(e['count'], e['skipped'], e['rest'], e['sleep.attempts'], e['sleep.units']) for e in last],
                         [(1, 0, False, 2, 1), (1, 0, False, 2, 1)])

    def test_drag_out_refund(self):
        bt, bs, _ = self._case(drag=True)
        rows, tracker = self._rows(bs)
        self.assertEqual(tracker.identity_failures, 0)
        self.assertFalse(fails(rows), fails(rows)[:3])

    def test_early_bird_two_units_per_attempt_refund_in_attempts(self):
        bt, bs, _ = self._case(early_bird=True)
        rows, tracker = self._rows(bs)
        self.assertEqual(tracker.identity_failures, 0)
        self.assertFalse(fails(rows), fails(rows)[:3])
        # a reader counting timer units (2 per attempt, refund 1 unit) instead of attempts is caught
        bt, bs, _ = self._case(early_bird=True, wrong={1: 2, 2: 4, 3: 3}, wrong_readers=('D',))
        rows, _ = self._rows(bs)
        self.assertEqual(failed_readers(rows, 'S-SLEEP.raw'), ['D'])

    def test_fainted_asleep_holds_pre_faint_values(self):
        for rest in (False, True):
            with self.subTest(rest=rest):
                bt, bs, counts, declared = sleep_case(rest=rest, faint=True)
                good = sleep_facts(bt, bs, counts, declared, rest=rest, faint=True)
                rows, tracker = self._rows(good)
                self.assertEqual(tracker.identity_failures, 0)
                self.assertFalse(fails(rows), fails(rows)[:3])
                held = [r for r in rows if r['anchor'] == 'S-SLEEP.raw' and r['side'] == 1 and r['physical'] == 0
                        and r['step'] >= 3]
                self.assertEqual({r['step'] for r in held}, {3, 4})
                self.assertTrue(all(r['expected']['count'] == counts[2] and r['expected']['skipped'] == 1 for r in held))
                turns = [r for r in rows if r['anchor'] == 'S-SLEEP.normalized' and r['key'] == 'SLEEP_TURNS'
                         and r['side'] == 1 and r['physical'] == 0 and r['step'] >= 3]
                # the opponent role holds the pre-faint value; the own role is cleared
                self.assertTrue(turns and all(r['expected'] == anchors.f32(min(counts[2], 5) / 5) for r in turns
                                              if r['role'] == 'opponent'))
                self.assertTrue(all(r['expected'] == 0.0 for r in turns if r['role'] == 'own'))
                status = [r for r in rows if r['anchor'] == 'S-STATUS.token' and r['side'] == 1 and r['physical'] == 0
                          and r['step'] >= 3]
                self.assertEqual({(r['role'], r['expected']) for r in status}, {('own', ''), ('opponent', 'slp')})
                if rest:
                    wake = [r for r in rows if r['anchor'] == 'S-SLEEP.normalized' and r['key'] == 'WAKE_KNOWN'
                            and r['side'] == 1 and r['physical'] == 0 and r['step'] >= 3]
                    self.assertTrue(all((r['status'], r['expected']) == ('ok', 0.0) for r in wake if r['role'] == 'own'))
                    self.assertTrue(all(r['status'] == 'UNANCHORED_SIMULATOR' for r in wake if r['role'] == 'opponent'))
                # an own reader that keeps the pre-faint status token is caught
                kept = sleep_facts(bt, bs, counts, declared, rest=rest, faint=True)
                for b in kept[3:]:
                    for reader in READERS:
                        own = list(b.facts[reader][1].own)
                        own[0] = own[0]._replace(status='slp')
                        b.facts[reader] = (b.facts[reader][0], b.facts[reader][1]._replace(own=tuple(own)))
                rows, _ = self._rows(kept)
                self.assertEqual(failed_readers(rows, 'S-STATUS.token'), sorted(READERS))
                # the both-sides fault: every reader zeroes the fainted member's sleep values
                zero = sleep_facts(bt, bs, counts, declared, rest=rest, faint=True, wrong={3: 0, 4: 0},
                                   wrong_readers=READERS)
                rows, _ = self._rows(zero)
                self.assertEqual(failed_readers(rows, 'S-SLEEP.raw'), sorted(READERS))
                self.assertEqual(failed_readers(rows, 'S-SLEEP.normalized'), sorted(READERS))

    def test_offline_replay_from_persisted_boundaries_equals_online_rows(self):
        from gpu_engine.a2_records import canonical_line, to_jsonable
        for kw in (dict(), dict(rest=True), dict(early_bird=True, drag=True), dict(rest=True, faint=True)):
            with self.subTest(**kw):
                bt, bs, counts, declared = sleep_case(**kw)
                good = sleep_facts(bt, bs, counts, declared, rest=kw.get('rest', False), faint=kw.get('faint', False))
                online, _ = self._rows(good)
                persisted = [json.loads(json.dumps(to_jsonable(b))) for b in reversed(good)]   # any order on disk
                offline = anchors.replay(persisted, capabilities=NO_MARK, own_pp_readers=READERS)
                self.assertEqual([canonical_line(r) for r in offline], [canonical_line(r) for r in online])
        with self.assertRaises(ValueError):
            anchors.replay(persisted[:1] + persisted[2:], capabilities=NO_MARK, own_pp_readers=READERS)

    def test_rest_origin_and_wake_known(self):
        bt, bs, counts = self._case(rest=True)
        self.assertEqual(counts, [None, 0, 1, 0])
        rows, tracker = self._rows(bs)
        self.assertEqual(tracker.identity_failures, 0)
        self.assertFalse(fails(rows), fails(rows)[:3])
        wake = [r for r in rows if r['anchor'] == 'S-SLEEP.normalized' and r['key'] == 'WAKE_KNOWN'
                and r['side'] == 1 and r['physical'] == 0 and r['step'] >= 1]
        own = [r for r in wake if r['role'] == 'own']
        opp = [r for r in wake if r['role'] == 'opponent']
        self.assertTrue(own and all(r['status'] == 'ok' and r['expected'] == 1.0 for r in own))
        self.assertTrue(opp and all(r['status'] == 'UNANCHORED_SIMULATOR' and r['reason'] == 'wake_known_candidate_set'
                                    for r in opp))

    def test_revealed_ability_rest_is_anchored(self):
        bt, bs, counts, declared = sleep_case(rest=True)
        reveal = f'|-ability|{bt.name(1, 0)}|Thick Fat'
        cut = len(bs[0].battle['log'])
        for b in bs[1:]:
            b.battle['log'].insert(cut, reveal)
        good = sleep_facts(bt, bs, counts, declared, rest=True, revealed=True)
        rows, _ = self._rows(good)
        self.assertFalse(fails(rows), fails(rows)[:3])
        opp = [r for r in rows if r['anchor'] == 'S-SLEEP.normalized' and r['key'] == 'WAKE_KNOWN'
               and r['role'] == 'opponent' and r['side'] == 1 and r['physical'] == 0 and r['step'] >= 1]
        self.assertTrue(opp and all(r['status'] == 'ok' and r['expected'] == 1.0 for r in opp))
        rows, _ = self._rows(sleep_facts(bt, bs, counts, declared, rest=True, revealed=False))
        self.assertEqual(failed_readers(rows, 'S-SLEEP.normalized'), ['D', 'P', 'W'])

    def test_one_side_and_both_sides_april_refund_fault(self):
        april = {3: 2}      # April: the bench keeps the pre-departure count until re-entry
        for wrong_readers in (('D',), ('W',), ('P',), ('D', 'W'), ('D', 'W', 'P')):
            bt, bs, _ = self._case(wrong=april, wrong_readers=wrong_readers)
            rows, _ = self._rows(bs)
            self.assertEqual(failed_readers(rows, 'S-SLEEP.raw'), sorted(wrong_readers))
            self.assertEqual(failed_readers(rows, 'S-SLEEP.normalized'), sorted(wrong_readers))

    def test_timer_delta_inconsistent_with_attempts_is_an_identity_failure(self):
        bt, bs, _ = self._case()
        snorlax = next(x for x in bs[2].battle['sides'][1]['pokemon'] if x['pzIndex'] == 0)
        snorlax['statusState']['time'] += 1      # no timer unit consumed by the attempt
        rows, tracker = self._rows(bs)
        self.assertGreater(tracker.identity_failures, 0)
        self.assertTrue([r for r in rows if r['reason'] == 'ANCHOR_IDENTITY'])

    def test_terminal_boundary_compares_carry_only(self):
        """At the terminal boundary there is no observation: no column cells; the carry is still compared."""
        bt, bs, _ = self._case()
        b = bs[3]
        b.battle['ended'] = True
        w = list(b.facts['W'])
        for o in range(2):
            pf = w[o]
            strip = lambda f: None if f is None else f._replace(sleep_cols=(None, None, None), item_held_col=None,
                                                                pp_cols=tuple(None for _ in f.pp_cols))
            w[o] = pf._replace(opponent=tuple(strip(f) for f in pf.opponent), own=tuple(strip(f) for f in pf.own))
        bs[3] = b._replace(requests=(None, None), facts={**b.facts, 'W': tuple(w)})
        rows, _ = self._rows(bs)
        self.assertFalse(fails(rows), fails(rows)[:3])
        last = [r for r in rows if r['step'] == 3]
        self.assertFalse([r for r in last if r['anchor'] == 'S-PP.own_fraction'])
        # model-column cells at the terminal boundary are listed and counted as omitted (boundary kind), never passed
        columns = [r for r in last if r['anchor'] == 'S-SLEEP.normalized'
                   or (r['anchor'] == 'S-PP.effective' and r['role'] == 'own')]
        self.assertTrue(columns and all((r['status'], r['reason']) == ('omitted', 'terminal') for r in columns))
        self.assertTrue([r for r in last if r['anchor'] == 'S-SLEEP.raw' and r['status'] == 'ok'])

    def test_holder_only_pressure_line_reveals_the_ability_to_its_own_side_only(self):
        """A Gen 3 Pressure announcement is a |split| block with an empty shared line: only the holder's channel sees
        it, so for the opponent observer the ability stays unrevealed (WAKE_KNOWN on its Rest stays unanchored)."""
        bt = Battle([dict(species='smeargle', moves=[('spore', 24, 24, 'normal')])],
                    [dict(species='suicune', moves=[('rest', 16, 16, 'self')], ability='pressure')])
        bt.switch(0, 0)
        bt.switch(1, 0)
        bt.lines('|split|p2', f'|-ability|{bt.name(1, 0)}|Pressure|[silent]', '')
        b0 = bt.boundary()
        S = bt.m(1, 0)
        S['hp'] = 50
        bt.lines(f'|move|{bt.name(1, 0)}|Rest|{bt.name(1, 0)}', f'|-status|{bt.name(1, 0)}|slp|[from] move: Rest')
        S['status'], S['statusState'] = 'slp', {'id': 'slp', 'time': 3, 'startTime': 3, 'skippedTime': 0}
        S['moveSlots'][0]['pp'] -= 1
        b1 = bt.boundary()
        history = app.History()
        for b in (b0, b1):
            history.update(b)
        self.assertIn((1, 1, 0), history.ability_revealed)
        self.assertNotIn((0, 1, 0), history.ability_revealed)
        cells = {(c['observer'], c['key']): c['classification'] for c in app.cells(history, b1, NO_MARK, READERS)
                 if c['anchor'] == 'S-SLEEP.normalized' and c['side'] == 1 and c['physical'] == 0}
        self.assertEqual(cells[(0, 'WAKE_KNOWN')], 'wake_known_candidate_set')
        self.assertEqual(cells[(1, 'WAKE_KNOWN')], app.ANCHORED)      # own Rest: 1
        self.assertEqual(app.step_lines(['|split|p2', '|-ability|p2a: X|Pressure|[silent]', ''], with_visibility=True),
                         [(['', '-ability', 'p2a: X', 'Pressure', '[silent]'], 1)])

    def test_hidden_timer_leak_check(self):
        bt, bs, _ = self._case()
        # D's SLEEP_TURNS on the opponent token at the departure boundary follows something other than the public
        # count: count 1 already showed 0.2 at step 1, now 0.4 for the same public key
        b = bs[3]
        d = list(b.facts['D'])
        opp = list(d[0].opponent)
        opp[0] = opp[0]._replace(sleep_cols=(anchors.f32(0.4), 0.0, 0.0))
        d[0] = d[0]._replace(opponent=tuple(opp))
        bs[3] = b._replace(facts={**b.facts, 'D': tuple(d)})
        rows, _ = self._rows(bs)
        self.assertTrue([r for r in rows if r['reason'] == 'HIDDEN_TIMER_LEAK' and r['failed'] == ['D']])


# ---------------------------------------------------------------------------------------------------------------
# S-PP

def pp_case(*, sleep_talk_pp=1, pressure=True, delta_override=None):
    """p1's Snorlax S (asleep, Sleep Talk at `sleep_talk_pp` of 16) against p2's Dusclops D.
    Step 1: S attempts; Sleep Talk is charged 1 (sim/battle-actions.ts runMove), then the called Body Slam's Pressure
    extra is charged to the CALLER (data/mods/gen3/scripts.ts:196-209). At 1 PP the extra is clamped
    (sim/pokemon.ts:909-922): effective 1, raw 2. Returns (battle, boundaries, declared per boundary)."""
    bt = Battle([dict(species='snorlax', moves=[('sleeptalk', sleep_talk_pp, 16, 'self'), ('bodyslam', 24, 24, 'normal')])],
                [dict(species='dusclops', moves=[('willowisp', 24, 24, 'normal')],
                      ability='pressure' if pressure else 'frisk')])
    bt.switch(0, 0)
    bt.switch(1, 0)
    S = bt.m(0, 0)
    S['status'], S['statusState'] = 'slp', {'id': 'slp', 'time': 4, 'skippedTime': 0}
    bt.lines(f'|-status|{bt.name(0, 0)}|slp')
    if pressure:
        bt.lines(f'|-ability|{bt.name(1, 0)}|Pressure')
    b0 = bt.boundary()
    bt.lines(f'|cant|{bt.name(0, 0)}|slp', f'|move|{bt.name(0, 0)}|Sleep Talk|{bt.name(0, 0)}',
             f'|move|{bt.name(0, 0)}|Body Slam|{bt.name(1, 0)}|[from]move: Sleep Talk')
    charge = 1 + (1 if pressure else 0)
    delta = min(charge, sleep_talk_pp) if delta_override is None else delta_override
    S['moveSlots'][0]['pp'] -= delta
    S['statusState']['time'] -= 1
    S['statusState']['skippedTime'] = 1
    b1 = bt.boundary()
    return bt, [b0, b1], [{(0, 0): set(), (1, 0): set()}, {(0, 0): {'sleeptalk', 'bodyslam'}, (1, 0): set()}]


def pp_facts(bt, bs, declared, raw_per_step, *, wrong=None):
    """Snorlax's raw ledger authored by hand (raw_per_step: Sleep Talk's cumulative charges), both observers;
    wrong = (readers, raw_per_step) replaces it for the named readers."""
    out = []
    for i, b in enumerate(bs):
        over = {}
        for reader in READERS:
            raw = wrong[1][i] if wrong and reader in wrong[0] else raw_per_step[i]
            frac = anchors.f32(max(0, 16 - raw) / 16)
            spec = mf('snorlax', 0, moves=(('sleeptalk', raw), ('bodyslam', 0)), pp_cols=(frac, 1.0), valid=(True, True),
                      status='slp', sleep=(1 if i else 0, 1 if i else 0, False, 0),
                      cols=(anchors.f32(0.2) if i else 0.0, 0.0, 0.0))
            opp = spec._replace(item_held_col=1.0) if i else spec._replace(item_held_col=1.0, moves=(), pp_cols=(), pp_valid_cols=())
            over[reader] = {(0, 0, 0): spec, (1, 0, 0): opp}
        out.append(b._replace(facts=facts_for(bt, b, declared[i], over)))
    return out


class PPAnchorTests(unittest.TestCase):
    def _rows(self, bs, corrupt=None):
        tracker = anchors.AnchorTracker('test/base', None, own_pp_readers=READERS, capabilities=NO_MARK, corrupt=corrupt)
        return run(bs, tracker), tracker

    def test_one_pp_caller_pressure_clamp_raw_and_effective_separately(self):
        bt, bs, dc = pp_case()
        # raw: 15 (already used at the start) + 2 (1 base + 1 Pressure extra on the caller); effective clamps at 16
        rows, tracker = self._rows(pp_facts(bt, bs, dc, [15, 17]))
        self.assertEqual(tracker.identity_failures, 0)
        raw = [r for r in rows if r['anchor'] == 'S-PP.raw' and r['key'] == 'move:sleeptalk' and r['step'] == 1]
        eff = [r for r in rows if r['anchor'] == 'S-PP.effective' and r['key'] == 'move:sleeptalk' and r['step'] == 1]
        self.assertTrue(raw and all(r['status'] == 'ok' and r['expected'] == 17 for r in raw), raw)
        self.assertTrue(eff and all(r['status'] == 'ok' and r['expected']['used'] == 16 for r in eff), eff)
        # the called move is never charged
        called = [r for r in rows if r['anchor'] == 'S-PP.raw' and r['key'] == 'move:bodyslam']
        self.assertTrue(called and all(r['expected'] == 0 and r['status'] == 'ok' for r in called))

    def test_april_rule_one_side_and_both_sides_caught_by_raw_only_at_the_clamp(self):
        for wrong in (('D',), ('W',), ('P',), ('D', 'W', 'P')):
            bt, bs, dc = pp_case()
            rows, _ = self._rows(pp_facts(bt, bs, dc, [15, 17], wrong=(wrong, [15, 16])))
            self.assertEqual(failed_readers(rows, 'S-PP.raw'), sorted(wrong))
            # at the clamp the effective expenditure and fraction agree (both 16/16): the raw anchor carries it
            self.assertEqual(failed_readers(rows, 'S-PP.effective'), [])

    def test_april_rule_unclamped_caught_by_both(self):
        good = [6, 8]
        for wrong in (('D',), ('D', 'W', 'P')):
            bt, bs, dc = pp_case(sleep_talk_pp=10)
            rows, _ = self._rows(pp_facts(bt, bs, dc, good, wrong=(wrong, [6, 7])))
            self.assertEqual(failed_readers(rows, 'S-PP.raw'), sorted(wrong))
            self.assertEqual(failed_readers(rows, 'S-PP.effective'), sorted(wrong))
        rows, _ = self._rows(pp_facts(*pp_case(sleep_talk_pp=10), good))
        self.assertFalse(fails(rows), fails(rows)[:3])
        self.assertFalse(fails(rows))

    def test_rule_self_check_on_an_unclamped_step(self):
        bt, bs, dc = pp_case(sleep_talk_pp=10, delta_override=1)     # Pressure present, but the simulator charged 1
        rows, tracker = self._rows(pp_facts(bt, bs, dc, [6, 7]))
        self.assertEqual(tracker.identity_failures, 1)
        self.assertTrue([r for r in rows if r['reason'] == 'ANCHOR_RULE_SELF_CHECK'])

    def test_no_pressure_control(self):
        bt, bs, dc = pp_case(sleep_talk_pp=1, pressure=False)
        rows, tracker = self._rows(pp_facts(bt, bs, dc, [15, 16]))
        self.assertEqual(tracker.identity_failures, 0)
        self.assertFalse(fails(rows, 'S-PP.raw'))

    def test_copied_slots_excluded_and_over_declaration_fails(self):
        bt = Battle([dict(species='ditto', moves=[('transform', 16, 16, 'normal')])],
                    [dict(species='snorlax', moves=[('bodyslam', 24, 24, 'normal')])])
        bt.switch(0, 0)
        bt.switch(1, 0)
        b0 = bt.boundary()
        D = bt.m(0, 0)
        bt.lines(f'|move|{bt.name(0, 0)}|Transform|{bt.name(1, 0)}', f'|-transform|{bt.name(0, 0)}|{bt.name(1, 0)}')
        D['moveSlots'][0]['pp'] -= 1
        D['baseMoveSlots'] = copy.deepcopy(D['moveSlots'])
        D['moveSlots'] = [{'id': 'bodyslam', 'move': 'bodyslam', 'pp': 5, 'maxpp': 5, 'target': 'normal', 'virtual': True}]
        D['transformed'] = True
        b1 = bt.boundary()
        bt.lines(f'|move|{bt.name(0, 0)}|Body Slam|{bt.name(1, 0)}')
        D['moveSlots'][0]['pp'] -= 1
        b2 = bt.boundary()
        declared = [{(0, 0): set(), (1, 0): set()}, {(0, 0): {'transform'}, (1, 0): set()},
                    {(0, 0): {'transform', 'bodyslam'}, (1, 0): set()}]
        out = []
        for i, b in enumerate((b0, b1, b2)):
            over = {}
            for reader in READERS:
                moves = (('transform', 0 if i == 0 else 1),) + ((('bodyslam', 1),) if i == 2 else ())
                over_declared = ('transform',) if (reader == 'W' and i == 2) else ()
                over[reader] = {(1, 0, 0): mf('ditto', 0, moves=moves, held=1.0,
                                              copied=(('bodyslam',) if i == 2 else ()) + over_declared)}
            out.append(b._replace(facts=facts_for(bt, b, declared[i], over)))
        rows, _ = self._rows(out)
        copied = [r for r in rows if r['key'] == 'move:bodyslam' and r['side'] == 0]
        self.assertTrue(copied and all(r['status'] == 'excluded' and r['reason'] == 'copied_slot' for r in copied))
        self.assertEqual([r['failed'] for r in rows if r['reason'] == 'READER_OVER_DECLARES_COPIED'], [['W']])
        # the Pokemon's other slot stays anchored
        self.assertTrue([r for r in rows if r['key'] == 'move:transform' and r['status'] == 'ok' and r['observer'] == 1])

    def test_restored_slots_after_transform_revert(self):
        """Ditto transforms, uses the copied Body Slam, then leaves: moveSlots are restored (baseMoveSlots no longer
        serialized). The move declared while transformed stays a copied slot by the log; Transform stays anchored."""
        bt = Battle([dict(species='ditto', moves=[('transform', 16, 16, 'normal')]),
                     dict(species='blissey', moves=[('softboiled', 16, 16, 'self')])],
                    [dict(species='snorlax', moves=[('bodyslam', 24, 24, 'normal')])])
        bt.switch(0, 0)
        bt.switch(1, 0)
        bs = [bt.boundary()]
        D = bt.m(0, 0)
        bt.lines(f'|move|{bt.name(0, 0)}|Transform|{bt.name(1, 0)}', f'|-transform|{bt.name(0, 0)}|{bt.name(1, 0)}')
        D['moveSlots'][0]['pp'] -= 1
        D['baseMoveSlots'] = copy.deepcopy(D['moveSlots'])
        D['moveSlots'] = [{'id': 'bodyslam', 'move': 'bodyslam', 'pp': 5, 'maxpp': 5, 'target': 'normal', 'virtual': True}]
        D['transformed'] = True
        bs.append(bt.boundary())
        bt.lines(f'|move|{bt.name(0, 0)}|Body Slam|{bt.name(1, 0)}')
        D['moveSlots'][0]['pp'] -= 1
        bs.append(bt.boundary())
        bt.switch(0, 1)
        D['moveSlots'] = D.pop('baseMoveSlots')
        D['transformed'] = False
        bs.append(bt.boundary())
        history = app.History()
        for b in bs:
            history.update(b)
        cells = {(c['observer'], c['anchor'], c['key']): c['classification']
                 for c in app.cells(history, bs[-1], NO_MARK, READERS) if c['side'] == 0 and c['physical'] == 0}
        self.assertEqual(cells[(1, 'S-PP.raw', 'move:bodyslam')], 'copied_slot')
        self.assertEqual(cells[(1, 'S-PP.raw', 'move:transform')], app.ANCHORED)
        self.assertEqual(app.enumerate_cells(bs[-1], NO_MARK, READERS),
                         [c for b in bs[-1:] for c in app.enumerate_cells(b, NO_MARK, READERS)])

    def test_failed_move_with_blanked_target_still_pays_pressure(self):
        """A failed Encore prints `|move|X|Encore||[still]`: the target field is blanked (sim/battle.ts:3206-3210) but
        the Pressure extra was already paid in useMove (data/mods/gen3/scripts.ts:196-209)."""
        bt = Battle([dict(species='kangaskhan', moves=[('encore', 7, 8, 'normal')])],
                    [dict(species='zapdos', moves=[('splash', 64, 64, 'self')], ability='pressure')])
        bt.switch(0, 0)
        bt.switch(1, 0)
        b0 = bt.boundary()
        bt.lines(f'|move|{bt.name(0, 0)}|Encore||[still]', f'|-fail|{bt.name(0, 0)}')
        bt.m(0, 0)['moveSlots'][0]['pp'] -= 2
        b1 = bt.boundary()
        tracker = anchors.AnchorTracker('t', None, own_pp_readers=READERS, capabilities=NO_MARK)
        rows = tracker.observe(b0) + tracker.observe(b1)
        self.assertEqual(tracker.identity_failures, 0, [r for r in rows if r['reason'] == 'ANCHOR_RULE_SELF_CHECK'])

    def test_own_move_into_hidden_gen3_pressure_is_anchored_on_the_exact_column(self):
        """Own Surf into an opposing Pressure holder: the simulator charges 2 (data/mods/gen3/scripts.ts:196-209), but
        Gen 3 Pressure is announced to the holder's side only (data/mods/gen3/abilities.ts:183-187), so the attacker's
        public ledger says 1. No own S-PP.raw cell exists; own S-PP.effective compares the exact own column (22/24)
        with the simulator; the opponent role (the holder's side, which saw Pressure) keeps raw = 2."""
        bt = Battle([dict(species='starmie', moves=[('surf', 24, 24, 'normal')])],
                    [dict(species='moltres', moves=[('fireblast', 8, 8, 'normal')], ability='pressure')])
        bt.switch(0, 0)
        bt.switch(1, 0)
        bt.lines('|split|p2', f'|-ability|{bt.name(1, 0)}|Pressure|[silent]', '')
        b0 = bt.boundary()
        bt.lines(f'|move|{bt.name(0, 0)}|Surf|{bt.name(1, 0)}')
        bt.m(0, 0)['moveSlots'][0]['pp'] -= 2
        b1 = bt.boundary()
        declared = [{(0, 0): set(), (1, 0): set()}, {(0, 0): {'surf'}, (1, 0): set()}]
        out = []
        for i, b in enumerate((b0, b1)):
            over = {}
            for reader in READERS:
                own = mf('starmie', 0, moves=(('surf', i),), pp_cols=exact_cols(b, 0, 0), valid=(True,))
                seen_by_holder = mf('starmie', 0, moves=(('surf', 2 * i),) if i else (), held=1.0,
                                    pp_cols=(anchors.f32((24 - 2 * i) / 24),) if i else (), valid=(True,) if i else ())
                over[reader] = {(0, 0, 0): own, (1, 0, 0): seen_by_holder}
            out.append(b._replace(facts=facts_for(bt, b, declared[i], over)))
        tracker = anchors.AnchorTracker('t', None, own_pp_readers=READERS, capabilities=NO_MARK)
        rows = tracker.observe(out[0]) + tracker.observe(out[1])
        self.assertEqual(tracker.identity_failures, 0)
        self.assertFalse(fails(rows), fails(rows)[:3])
        own = [r for r in rows if r['step'] == 1 and r['role'] == 'own' and r['key'] == 'move:surf']
        self.assertEqual(sorted(r['anchor'] for r in own), ['S-PP.effective'])
        self.assertEqual(own[0]['expected']['fraction'], anchors.f32(22 / 24))
        opp = [r for r in rows if r['step'] == 1 and r['role'] == 'opponent' and r['anchor'] == 'S-PP.raw']
        self.assertEqual([(r['expected'], r['status']) for r in opp], [(2, 'ok')])

    def test_own_effective_covers_fainted_members_and_requires_validity_where_written(self):
        """Every real base slot of every own member is an own S-PP.effective cell, fainted members included; where the
        manifest writes the validity column, a missing validity fails."""
        class Manifest:
            def __init__(self, valid):
                self.valid = valid

            def writes(self, role, kind, name, reader):
                return self.valid if name == 'OPP_MOVE_PP_VALID_OFFSET' else True
        bt, bs, dc = pp_case(sleep_talk_pp=10)
        # the opponent's Dusclops is fainted at the second boundary
        dus = next(x for x in bs[1].battle['sides'][1]['pokemon'] if x['pzIndex'] == 0)
        dus['hp'], dus['fainted'], dus['status'] = 0, True, 'fnt'
        bs = pp_facts(bt, bs, dc, [6, 8])
        # D drops the validity of its own column on the fainted Dusclops (observer 1, own)
        b = bs[1]
        d = list(b.facts['D'])
        own = list(d[1].own)
        own[0] = own[0]._replace(pp_valid_cols=(None,))
        d[1] = d[1]._replace(own=tuple(own))
        bs[1] = b._replace(facts={**b.facts, 'D': tuple(d)})
        for valid_written, expected_failed in ((True, ['D']), (False, [])):
            tracker = anchors.AnchorTracker('t', Manifest(valid_written), capabilities=NO_MARK)
            rows = []
            for x in bs:
                rows += tracker.observe(x)
            cell = [r for r in rows if r['step'] == 1 and r['observer'] == 1 and r['role'] == 'own'
                    and r['anchor'] == 'S-PP.effective' and r['key'] == 'move:willowisp']
            self.assertEqual(len(cell), 1)          # the fainted member's slot is a cell
            self.assertEqual(cell[0]['failed'], expected_failed, valid_written)


    def test_own_fraction_pseudo_moves_skipped_by_rule(self):
        bt, bs, dc = pp_case(sleep_talk_pp=10)
        bs = pp_facts(bt, bs, dc, [6, 8])
        req = {'active': [{'moves': [{'id': 'recharge', 'move': 'Recharge'}]}], 'side': {}}
        req2 = {'active': [{'moves': [{'id': 'sleeptalk', 'pp': 8, 'maxpp': 16}, {'id': 'bodyslam', 'pp': 24, 'maxpp': 24}]}]}
        b = bs[1]
        facts = dict(b.facts)
        for reader in READERS:
            pair = list(facts[reader])
            pair[0] = pair[0]._replace(own_move_pp_fraction=(0.5 if reader != 'D' else 0.4375, 1.0))
            pair[1] = pair[1]._replace(own_move_pp_fraction=(1.0,))
            facts[reader] = tuple(pair)
        bs[1] = b._replace(requests=(req2, req), facts=facts)
        rows, _ = self._rows(bs)
        lanes = [r for r in rows if r['anchor'] == 'S-PP.own_fraction']
        self.assertEqual([r for r in lanes if r['observer'] == 1], [])     # no PP field: not a cell
        self.assertEqual(sorted((r['key'], r['status'], tuple(r['failed'])) for r in lanes if r['observer'] == 0),
                         [('lane:0:sleeptalk', 'fail', ('D',)), ('lane:1:bodyslam', 'ok', ())])


# ---------------------------------------------------------------------------------------------------------------
# S-ITEM

def item_case(kind='switch'):
    """p2's Hypno H (physical 0, Leftovers) and bench Starmie (physical 1) against p1's Tyranitar T (Choice Band).
    Step 1: T knocks off H's Leftovers (data/mods/gen4/moves.ts knockoff: item '', itemKnockedOff true; -enditem).
    Step 2: H Tricks; T's Band goes to H (-item H), T receives nothing (-enditem T [silent]): H holds it while marked.
    Step 3: H leaves (switch): holding on the bench.
    Step 4: H re-enters by `kind` (switch, or T's Roar drags it in): the Gen 3 strip, item '' and no item line
    (sim/battle-actions.ts:162-166). Returns (battle, boundaries, declared per boundary)."""
    bt = Battle([dict(species='tyranitar', moves=[('knockoff', 32, 32, 'normal'), ('roar', 32, 32, 'normal')],
                      item='choiceband'), dict(species='blissey', moves=[('softboiled', 16, 16, 'self')])],
                [dict(species='hypno', moves=[('trick', 16, 16, 'normal')], item='leftovers'),
                 dict(species='starmie', moves=[('surf', 24, 24, 'allAdjacentFoes')], item='lumberry')])
    bt.switch(0, 0)
    bt.switch(1, 0)
    H = bt.m(1, 0)
    steps = [bt.boundary()]
    declared = [{(0, 0): set(), (1, 0): set()}]
    bt.lines(f'|move|{bt.name(0, 0)}|Knock Off|{bt.name(1, 0)}',
             f'|-enditem|{bt.name(1, 0)}|Leftovers|[from] move: Knock Off|[of] {bt.name(0, 0)}')
    bt.m(0, 0)['moveSlots'][0]['pp'] -= 1
    H['item'], H['itemKnockedOff'] = '', True
    steps.append(bt.boundary())
    declared.append({(0, 0): {'knockoff'}, (1, 0): set()})
    bt.lines(f'|move|{bt.name(1, 0)}|Trick|{bt.name(0, 0)}', f'|-activate|{bt.name(1, 0)}|move: Trick|[of] {bt.name(0, 0)}',
             f'|-item|{bt.name(1, 0)}|Choice Band|[from] move: Trick',
             f'|-enditem|{bt.name(0, 0)}|Choice Band|[silent]|[from] move: Trick')
    H['moveSlots'][0]['pp'] -= 1
    H['item'] = 'choiceband'
    bt.m(0, 0)['item'] = ''
    steps.append(bt.boundary())
    declared.append({(0, 0): {'knockoff'}, (1, 0): {'trick'}})
    bt.switch(1, 1)
    steps.append(bt.boundary())
    declared.append({(0, 0): {'knockoff'}, (1, 0): {'trick'}, (1, 1): set()})
    d = {k: set(v) for k, v in declared[-1].items()}
    if kind == 'drag':
        bt.lines(f'|move|{bt.name(0, 0)}|Roar|{bt.name(1, 1)}')
        bt.m(0, 0)['moveSlots'][1]['pp'] -= 1
        d[(0, 0)].add('roar')
    bt.switch(1, 0, kind=kind)
    H['item'] = ''
    steps.append(bt.boundary())
    declared.append(d)
    return bt, steps, declared


# correct opponent-view item facts of H per boundary: (held, shown, removed)
ITEM_TRUTH = [(True, '', False), (False, 'leftovers', True), (True, 'choiceband', False), (True, 'choiceband', False),
              (False, 'choiceband', True)]


def item_facts(bt, bs, declared, *, wrong_readers=(), knocked=None):
    """Correct opponent-view item facts of H (and of T after it lost its Band to the Trick), authored by hand;
    wrong_readers keep H's received item after the re-entry (no strip); knocked lists readers exposing a mark."""
    out = []
    for i, b in enumerate(bs):
        over = {}
        for reader in READERS:
            held, shown, removed = ITEM_TRUTH[i]
            if reader in wrong_readers and i == 4:
                held, removed = True, False
            mark = None if knocked is None or reader not in knocked else (i >= 1)
            over[reader] = {(0, 1, 0): mf('hypno', 0, moves=ledger(b, 1, 0, declared[i][(1, 0)]),
                                          held=1.0 if held else 0.0, shown=shown, removed=removed, knocked=mark)}
            if i >= 2:
                over[reader][(1, 0, 0)] = mf('tyranitar', 0, moves=ledger(b, 0, 0, declared[i][(0, 0)]), held=0.0,
                                             shown='choiceband', removed=True,
                                             knocked=None if mark is None else False)
            elif mark is not None:
                over[reader][(1, 0, 0)] = mf('tyranitar', 0, moves=ledger(b, 0, 0, declared[i][(0, 0)]), held=1.0,
                                             knocked=False)
            if mark is not None and i >= 3:
                over[reader][(0, 1, 1)] = mf('starmie', 1, moves=(), held=1.0, knocked=False)
        out.append(b._replace(facts=facts_for(bt, b, declared[i], over)))
    return out


class ItemAnchorTests(unittest.TestCase):
    def _rows(self, bs, capabilities=NO_MARK, corrupt=None):
        tracker = anchors.AnchorTracker('test/base', None, own_pp_readers=READERS, capabilities=capabilities, corrupt=corrupt)
        return run(bs, tracker), tracker

    def _h(self, rows, anchor):
        return [r for r in rows if r['anchor'] == anchor and r['observer'] == 0 and r['side'] == 1 and r['physical'] == 0]

    def test_marked_but_holding_interval_and_both_strips(self):
        for kind in ('switch', 'drag'):
            bt, bs, dc = item_case(kind)
            rows, _ = self._rows(item_facts(bt, bs, dc))
            item_fails = [r for r in fails(rows) if r['anchor'].startswith('S-ITEM')]
            self.assertFalse(item_fails, item_fails[:3])
            poss = self._h(rows, 'S-ITEM.possession')
            self.assertEqual([(r['step'], r['status'], (r['expected'] or {}).get('held')) for r in poss],
                             [(0, 'excluded', None), (1, 'ok', False), (2, 'ok', True), (3, 'ok', True), (4, 'ok', False)])
            knocked = self._h(rows, 'S-ITEM.knocked')
            self.assertTrue(all(r['status'] == 'NOT_REPRESENTED' and r['reason'] == 'reader_keeps_no_mark' for r in knocked))
            self.assertEqual([r['expected'] for r in self._h(rows, 'S-ITEM.revealed')],
                             ['', 'leftovers', 'choiceband', 'choiceband', 'choiceband'])

    def test_no_strip_fault_one_side_and_both_sides(self):
        for kind in ('switch', 'drag'):
            for wrong in (('D',), ('W',), ('P',), ('D', 'W', 'P')):
                bt, bs, dc = item_case(kind)
                rows, _ = self._rows(item_facts(bt, bs, dc, wrong_readers=wrong))
                self.assertEqual(failed_readers(rows, 'S-ITEM.possession'), sorted(wrong))
                self.assertEqual(failed_readers(rows, 'S-ITEM.removed'), sorted(wrong))

    def test_knocked_mark_only_against_readers_that_keep_it(self):
        bt, bs, dc = item_case()
        rows, _ = self._rows(item_facts(bt, bs, dc, knocked=('D',)), capabilities=MARK_D)
        knocked = self._h(rows, 'S-ITEM.knocked')
        self.assertTrue([r for r in knocked if r['status'] == 'ok' and r['readers'] == ['D']])
        self.assertTrue([r for r in knocked if r['status'] == 'NOT_REPRESENTED' and r['readers'] == ['P', 'W']])
        # a reader whose manifest says "no mark" but that exposes one is a capability mismatch
        rows, _ = self._rows(item_facts(bt, bs, dc, knocked=('D', 'W')), capabilities=MARK_D)
        self.assertTrue([r for r in rows if r['reason'] == 'CAPABILITY_MANIFEST_MISMATCH' and r['failed'] == ['W']])


# ---------------------------------------------------------------------------------------------------------------
# Corrupted anchor extraction and identity mapping (extension 2 item 1.1): each must be caught against correct
# readers (the readers agree with each other, so the corrupted anchor is the odd one out).

class CorruptedControlTests(unittest.TestCase):
    def _detected(self, bs, corrupt, anchor_prefix, capabilities=NO_MARK):
        tracker = anchors.AnchorTracker('test/base', None, own_pp_readers=READERS, capabilities=capabilities, corrupt=corrupt)
        rows = run(bs, tracker)
        return [r for r in fails(rows) if r['anchor'].startswith(anchor_prefix)]

    def test_each_corruption_is_caught(self):
        bt, bs, counts, declared = sleep_case()
        clean_sleep = sleep_facts(bt, bs, counts, declared, rest=False)
        self.assertFalse(fails(run(clean_sleep, anchors.AnchorTracker('t', None, own_pp_readers=READERS, capabilities=NO_MARK))))
        self.assertTrue(self._detected(clean_sleep, 'timer_off_by_one', 'S-SLEEP'))
        bt, bs, dc = pp_case()
        clean_pp = pp_facts(bt, bs, dc, [15, 17])
        self.assertFalse(fails(run(clean_pp, anchors.AnchorTracker('t', None, own_pp_readers=READERS, capabilities=NO_MARK))))
        self.assertTrue(self._detected(clean_pp, 'no_clamp', 'S-PP.raw'))
        bt, bs, dc = item_case()
        clean_item = item_facts(bt, bs, dc)
        self.assertFalse(fails(run(clean_item, anchors.AnchorTracker('t', None, own_pp_readers=READERS, capabilities=NO_MARK))))
        self.assertTrue(self._detected(clean_item, 'possession_from_shown', 'S-ITEM.possession'))
        self.assertTrue(self._detected(clean_item, 'swap_physical', 'S-ITEM'))
        self.assertTrue(self._detected(clean_item, 'swap_seat', ''))
        self.assertTrue(self._detected(clean_sleep, 'swap_seat', 'S-SLEEP'))


# ---------------------------------------------------------------------------------------------------------------

class ApplicabilityTests(unittest.TestCase):
    def test_an_item_lost_earlier_and_tricked_back_later_is_determined(self):
        """-enditem X in one action and -item X [from] move: Trick in a later action is an ordinary history: possession is
        determined, in an incremental and in a whole-log reading alike."""
        bt = Battle([dict(species='tyranitar', moves=[('knockoff', 32, 32, 'normal')], item='leftovers')],
                    [dict(species='hypno', moves=[('trick', 16, 16, 'normal')], item='leftovers')])
        bt.switch(0, 0)
        bt.switch(1, 0)
        bs = [bt.boundary()]
        t, h = bt.name(0, 0), bt.name(1, 0)
        bt.lines(f'|move|{t}|Knock Off|{h}', f'|-enditem|{h}|Leftovers|[from] move: Knock Off|[of] {t}')
        bt.m(1, 0)['item'], bt.m(1, 0)['itemKnockedOff'] = '', True
        bt.lines(f'|move|{h}|Trick|{t}', f'|-activate|{h}|move: Trick|[of] {t}', f'|-item|{h}|Leftovers|[from] move: Trick',
                 f'|-enditem|{t}|Leftovers|[silent]|[from] move: Trick')
        bt.m(1, 0)['item'], bt.m(0, 0)['item'] = 'leftovers', ''
        bs.append(bt.boundary())
        history = app.History()
        for b in bs:
            history.update(b)
        self.assertIsNone(history.possession_reason(history.mons[1][0]))
        self.assertEqual(app.enumerate_cells(bs[-1], NO_MARK, READERS),
                         [c for c in app.enumerate_cells(bs[-1], NO_MARK, READERS)])
        incremental = {(c['observer'], c['side'], c['physical'], c['anchor'], c['key'], c['classification'])
                       for c in app.cells(history, bs[-1], NO_MARK, READERS) if c['classification'] != app.ANCHORED}
        alone = {(c['observer'], c['side'], c['physical'], c['anchor'], c['key'], c['reason'])
                 for c in app.enumerate_cells(bs[-1], NO_MARK, READERS)}
        self.assertEqual(incremental, alone)

    def test_white_herb_received_through_trick_is_anchored_on_simulator_truth(self):
        """The received White Herb is used inside Trick's onHit, so its -enditem precedes the delivering -item; Trick
        settles synchronously, no boundary sees a prefix, and possession is anchored against the simulator's truth
        (nothing held): a reader that believes the Herb is still held fails."""
        bt = Battle([dict(species='kecleon', moves=[('trick', 16, 16, 'normal')], item='leftovers')],
                    [dict(species='deoxys', moves=[('psychic', 16, 16, 'normal')], item='whiteherb')])
        bt.switch(0, 0)
        bt.switch(1, 0)
        bs = [bt.boundary()]
        k, d = bt.name(0, 0), bt.name(1, 0)
        bt.lines(f'|move|{k}|Trick|{d}', f'|-activate|{k}|move: Trick|[of] {d}', f'|-item|{d}|Leftovers|[from] move: Trick',
                 f'|-enditem|{k}|White Herb', f'|-clearnegativeboost|{k}|[silent]', f'|-item|{k}|White Herb|[from] move: Trick')
        bt.m(0, 0)['item'], bt.m(1, 0)['item'] = '', 'leftovers'
        bs.append(bt.boundary())
        history = app.History()
        for b in bs:
            history.update(b)
        cells = {(c['observer'], c['anchor']): c['classification'] for c in app.cells(history, bs[-1], NO_MARK, READERS)
                 if c['side'] == 0 and c['physical'] == 0}
        self.assertEqual(cells[(1, 'S-ITEM.possession')], app.ANCHORED)
        tracker = anchors.AnchorTracker('t', None, own_pp_readers=READERS, capabilities=NO_MARK)
        rows = []
        for b in bs:
            rows += tracker.observe(b)
        kec = {r['anchor']: r for r in rows if r['step'] == 1 and r['observer'] == 1 and r['side'] == 0}
        self.assertEqual(kec['S-ITEM.possession']['expected']['held'], False)
        self.assertEqual(kec['S-ITEM.removed']['expected'], True)
        self.assertEqual(kec['S-ITEM.revealed']['expected'], 'whiteherb')

    def test_reported_classifications_equal_the_predicate_enumeration(self):
        bt, bs, dc = item_case('drag')
        bs = item_facts(bt, bs, dc)
        tracker = anchors.AnchorTracker('test/base', None, own_pp_readers=READERS, capabilities=NO_MARK)
        reported, expected = set(), set()
        history = app.History()
        for b in bs:
            for r in tracker.observe(b):
                if r['status'] not in ('ok', 'fail'):
                    for reader in r['readers']:
                        reported.add((b.step, r['observer'], r['side'], r['physical'], r['anchor'], r['key'], reader,
                                      r['status'], r['reason']))
            history.update(b)
            for c in app.cells(history, b, NO_MARK, READERS):
                if c['classification'] != app.ANCHORED:
                    for reader in c['readers']:
                        expected.add((b.step, c['observer'], c['side'], c['physical'], c['anchor'], c['key'], reader,
                                      app.status_of(c['classification']), c['classification']))
        self.assertTrue(expected)
        self.assertEqual(reported, expected)
        # the evaluator's entry point, one boundary at a time on the JSON form, gives the same set
        from gpu_engine.a2_records import to_jsonable
        alone = set()
        for b in bs:
            for c in app.enumerate_cells(json.loads(json.dumps(to_jsonable(b))), NO_MARK, READERS):
                alone.add((b.step, c['observer'], c['side'], c['physical'], c['anchor'], c['key'], c['reader'],
                           c['status'], c['reason']))
        self.assertEqual(alone, expected)

    def test_own_pp_cells_follow_the_recipe_manifest(self):
        """Own role: no S-PP.raw cell ever; S-PP.effective cells exist exactly for the readers whose manifest writes
        the own-token PP columns (self_moves on: the sm and sm_law3 recipes), and none with self_moves off."""
        class Manifest:
            def __init__(self, own_pp):
                self.own_pp = own_pp

            def writes(self, role, kind, name, reader):
                return self.own_pp if (role, kind, name) == ('own', 'numeric', 'OPP_MOVE_PP_OFFSET') else True
        bt, bs, dc = pp_case(sleep_talk_pp=10)
        bs = pp_facts(bt, bs, dc, [6, 8])
        for recipe, own_pp in (('sm', True), ('sm_law3', True), ('off', False)):
            tracker = anchors.AnchorTracker('t', Manifest(own_pp), capabilities=NO_MARK)
            rows = []
            for b in bs:
                rows += tracker.observe(b)
            own = [r for r in rows if r['role'] == 'own' and r['anchor'].startswith('S-PP.') and r['anchor'] != 'S-PP.own_fraction']
            self.assertFalse([r for r in own if r['anchor'] == 'S-PP.raw'], recipe)
            effective = [r for r in own if r['anchor'] == 'S-PP.effective' and r['key'].startswith('move:')]
            self.assertEqual(bool(effective), own_pp, recipe)
            if own_pp:
                self.assertTrue(all(r['readers'] == ['D', 'P', 'W'] for r in effective))
            opp = [r for r in rows if r['role'] == 'opponent' and r['anchor'] == 'S-PP.raw']
            self.assertTrue(opp, recipe)
            history = app.History()
            for b in bs:
                history.update(b)
            cells = app.cells(history, bs[-1], NO_MARK, app.own_pp_readers_from(Manifest(own_pp)))
            self.assertFalse([c for c in cells if c['role'] == 'own' and c['anchor'] == 'S-PP.raw'])
            self.assertEqual(bool([c for c in cells if c['role'] == 'own' and c['anchor'] == 'S-PP.effective']), own_pp)
        with self.assertRaises(ValueError):
            anchors.AnchorTracker('t', None, capabilities=NO_MARK)

    def test_classifications_are_only_the_registered_ones(self):
        self.assertEqual(app.CLASSIFICATIONS, {'copied_slot': 'excluded', 'undetermined_possession': 'excluded',
                                               'wake_known_candidate_set': 'UNANCHORED_SIMULATOR',
                                               'reader_keeps_no_mark': 'NOT_REPRESENTED', 'terminal': 'omitted'})

    def test_side_ident_is_not_a_pokemon(self):
        self.assertIsNone(app.ident('p1: someone'))
        self.assertEqual(app.ident('p2a: Hypno'), (1, 'Hypno'))


if __name__ == '__main__':
    unittest.main()
