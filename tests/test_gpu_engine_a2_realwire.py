"""The real-wire leg's registration: the seed mapping, the per-decision checks and the predicate (stdlib only)."""
import copy
import hashlib
import json
import unittest

from gpu_engine import a2_realwire_registration as reg


def _view(present=(0,), admitted=True):
    numeric = [[0.0] * 132 for _ in range(29)]
    categorical = [[0] * 41 for _ in range(29)]
    attention = [True] * 23 + [True] * 6
    for k in range(6):
        attention[7 + k] = k in present
        if k in present:
            categorical[7 + k][0] = 5 + k
            categorical[23 + k][0] = 5 + k
            numeric[23 + k][0] = 1.0
            numeric[23 + k][128] = 1 / 64
            numeric[23 + k][129] = 1 / 64
    types = [0] + [1] * 6 + [2] * 6 + [3] * 9 + [5] + [7] * 6
    return dict(numeric_features=numeric, categorical_ids=categorical, token_type_ids=types,
                attention_mask=attention, admitted=admitted)


def _owner_lines(terminal='|win|PokeZero p1'):
    return ['|player|p1|PokeZero p1||', '|request|{"side":{}}', '|move|p1a: X|Tackle|p2a: Y', '|', terminal, '|']


def _lifecycle(lines, **over):
    k = next(i for i, x in enumerate(lines) if reg._is_terminal(x))
    prefix = hashlib.sha256()
    for x in lines:
        prefix.update((x + '\n').encode())
    args = dict(w_prefix_sha256=prefix.hexdigest(), w_terminal_line=lines[k], w_held_line=False, w_refusal=None,
                p_history=[x for x in lines if not x.startswith('|request|')] + ['|request|{"side":{}}'],
                p_refusal=None)
    args.update(over)
    return reg.lifecycle_check(lines, ['|move|p1a: X|Tackle|p2a: Y', lines[k]], **args)


def _run(binding_ok=True):
    return dict(schema=reg.SCHEMA_RUN, kind=reg.SOURCE,
                pw_tolerance={k: (list(v) if isinstance(v, tuple) else v) for k, v in reg.PW_TOLERANCE.items()},
                source_binding=dict(ok=binding_ok, expected=reg.SET_SOURCE_HASH))


def _passing():
    games, rows, anchors = [], [], []
    for i in range(reg.GAMES):
        case = reg.case_id(i)
        games.append(dict(schema=reg.SCHEMA_GAME, case=case, team_seed=reg.team_seed(i), choice_seed=reg.choice_seed(i),
                          status='win', error=None, seed_problems=[], request_steps=2, anchor_identity_failures=0,
                          removed_line_kinds={},
                          lifecycle={'p1': dict(ok=True), 'p2': dict(ok=True)}))
        for step in range(3):
            for seat in (0, 1):
                terminal = step == 2
                requested = not terminal and not (step == 1 and seat == 1)
                rows.append(dict(schema=reg.SCHEMA_ROW, source=reg.SOURCE, case=case, step=step, seat=seat,
                                 sim_requested=requested, w_refusal=None, p_refusal=None,
                                 **{'class': 'TERMINAL_BOUNDARY' if terminal else
                                    'COMPARED' if requested else 'NOT_REQUESTED_BOTH'},
                                 pw=dict(n_diffs=0) if requested else None,
                                 tail=dict(ok=True, failures=[]) if requested else None))
        anchors.append(dict(case=case, anchor='S-PP.effective', status='ok', reason=None))
    return _run(), games, rows, anchors


class SeedMapping(unittest.TestCase):
    def test_registered_games(self):
        games = reg.registered_games()
        self.assertEqual(len(games), 20)
        self.assertEqual(games[0], (0, 81000, 82000))
        self.assertEqual(games[-1], (19, 81019, 82019))
        with self.assertRaises(ValueError):
            reg.team_seed(20)

    def test_server_seed_is_the_environment_mapping(self):
        from pokezero.local_showdown import showdown_seed_from_int
        for _, n, _ in reg.registered_games():
            self.assertEqual(reg.server_seed(n), showdown_seed_from_int(n))
            self.assertEqual(len(reg.gen5_seed_words(reg.server_seed(n))), 4)

    def test_player_seed_is_the_bridge_derivation(self):
        battle = reg.server_seed(81000)
        digest = hashlib.sha256(f'{battle}:p2'.encode()).digest()
        expected = ','.join(str(int.from_bytes(digest[k:k + 2], 'big')) for k in range(0, 8, 2))
        self.assertEqual(reg.player_team_seed(battle, 'p2'), expected)
        self.assertNotEqual(reg.player_team_seed(battle, 'p1'), expected)

    def test_bridge_derivation_source(self):
        from pathlib import Path
        text = (Path(__file__).resolve().parents[1] / 'scripts' / 'battle_bridge.mjs').read_text()
        self.assertIn('update(`${seed}:${label}`)', text)
        self.assertIn('p1.seed = deriveSeed(seed, "p1")', text)

    def test_verify_server_seeds(self):
        m = reg.seed_mapping(3)
        battle = dict(prngSeed=m['server_seed'], inputLog=[
            '>start ' + json.dumps(dict(formatid='gen3randombattle', seed=m['server_seed'])),
            '>player p1 ' + json.dumps(dict(name='PokeZero p1', seed=m['player_team_seeds']['p1'])),
            '>player p2 ' + json.dumps(dict(name='PokeZero p2', seed=m['player_team_seeds']['p2']))])
        self.assertEqual(reg.verify_server_seeds(3, battle), [])
        bad = copy.deepcopy(battle)
        bad['inputLog'][2] = '>player p2 ' + json.dumps(dict(name='x', seed='1,2,3,4', team='packed'))
        fields = {p['field'] for p in reg.verify_server_seeds(3, bad)}
        self.assertEqual(fields, {'p2.seed', 'p2.team'})

    def test_choice_is_the_gate_rule(self):
        import random
        a, b = reg.choice_rng(0), random.Random('gpu-fidelity-actions-v1:82000')
        legal = {'p1': [3, 0, 5], 'p2': [1]}
        for _ in range(5):
            self.assertEqual(reg.choose(a, {'p1', 'p2'}, legal),
                             {'p1': b.choice([0, 3, 5]), 'p2': b.choice([1])})
        self.assertEqual(reg.choose(reg.choice_rng(1), {'p2'}, legal), {'p2': 1})


class Checks(unittest.TestCase):
    def test_tail(self):
        self.assertEqual(reg.tail_check(_view()), [])
        v = _view()
        v['token_type_ids'][25] = 3
        v['numeric_features'][23][0] = 0.0
        v['numeric_features'][4][7] = float('nan')
        fails = reg.tail_check(v)
        self.assertTrue(any('token 25 type' in f for f in fails))
        self.assertTrue(any('empty posterior' in f for f in fails))
        self.assertTrue(any('non-finite numeric on token 4' in f for f in fails))
        self.assertEqual(reg.tail_check(None), ['no W view'])

    def test_tail_on_arrays(self):
        import numpy as np
        v = _view()
        arrays = dict(numeric_features=np.asarray(v['numeric_features'], np.float32),
                      categorical_ids=np.asarray(v['categorical_ids'], np.int32),
                      token_type_ids=np.asarray(v['token_type_ids'], np.int32),
                      attention_mask=np.asarray(v['attention_mask'], np.bool_), admitted=True)
        self.assertEqual(reg.tail_check(arrays), [])
        arrays['attention_mask'][24] = False
        self.assertEqual(reg.tail_check(arrays), ['token 24 not attended'])

    def test_lifecycle(self):
        ok, rec = _lifecycle(_owner_lines())
        self.assertTrue(ok, rec)
        ok, rec = _lifecycle(_owner_lines(), w_prefix_sha256='0' * 64)
        self.assertFalse(ok)
        ok, _ = _lifecycle(_owner_lines(), w_held_line=True)
        self.assertFalse(ok)
        lines = _owner_lines()[:-1] + ['|move|p1a: X|Tackle|p2a: Y']
        ok, rec = _lifecycle(lines)
        self.assertFalse(ok)
        self.assertTrue(any('post-terminal' in p for p in rec['problems']))
        ok, _ = _lifecycle(_owner_lines('|tie'))
        self.assertTrue(ok)


class Predicate(unittest.TestCase):
    def test_pass(self):
        result = reg.verdict(*_passing())
        self.assertTrue(result['pass'], json.dumps(result['terms'], indent=1))

    def test_each_term_fails(self):
        run, games, rows, anchors = _passing()
        cases = []
        g = copy.deepcopy(games); g[4]['status'] = 'request_cap'; cases.append(('G', (run, g, rows, anchors)))
        r = copy.deepcopy(rows); r[0]['w_refusal'] = dict(reason='x'); cases.append(('R', (run, games, r, anchors)))
        r = copy.deepcopy(rows); r[0]['pw']['n_diffs'] = 1; cases.append(('PW', (run, games, r, anchors)))
        r = copy.deepcopy(rows); r[0]['tail'] = dict(ok=False, failures=['x']); cases.append(('TAIL', (run, games, r, anchors)))
        a = copy.deepcopy(anchors); a[0]['status'] = 'fail'; cases.append(('S', (run, games, rows, a)))
        g = copy.deepcopy(games); g[0]['lifecycle']['p2'] = dict(ok=False); cases.append(('L', (run, g, rows, anchors)))
        cases.append(('B', (_run(False), games, rows, anchors)))
        g = copy.deepcopy(games); g[2]['removed_line_kinds'] = {'p1': {'-nothing': 1}}
        cases.append(('R', (run, g, rows, anchors)))
        r = rows[:-1]; cases.append(('PW', (run, games, r, anchors)))
        g = games[:-1]; cases.append(('G', (run, g, rows, anchors)))
        for term, args in cases:
            result = reg.verdict(*args)
            self.assertFalse(result['pass'], term)
            self.assertFalse(result['terms'][term]['ok'], term)

    def test_convention_pending_is_neither_pass_nor_plain_failure(self):
        run, games, rows, anchors = _passing()
        anchors = anchors + [dict(case=reg.case_id(1), anchor='S-SLEEP.normalized', status='fail', reason='MISMATCH',
                                  observer=1, side=0, physical=4, convention=reg.CONVENTION_FAINTED_HELD)]
        s = reg.verdict(run, games, rows, anchors)['terms']['S']
        self.assertFalse(s['ok'])
        self.assertEqual(s['failure_count'], 0)
        self.assertEqual(s['convention_pending']['cells'], 1)

    def test_diagnostic_never_passes(self):
        run, games, rows, anchors = _passing()
        run = dict(run, kind=reg.DIAGNOSTIC, law='none')
        with self.assertRaises(ValueError):
            reg.verdict(run, games, rows, anchors)
        result = reg.verdict(run, games, rows, anchors, diagnostic=True)
        self.assertFalse(result['pass'])
        self.assertFalse(result['terms']['QUALIFYING']['ok'])
        self.assertTrue(all(t['ok'] for k, t in result['terms'].items() if k != 'QUALIFYING'))

    def test_requested_row_must_be_compared(self):
        run, games, rows, anchors = _passing()
        rows = copy.deepcopy(rows)
        rows[0]['class'] = 'NOT_REQUESTED_BOTH'
        self.assertFalse(reg.verdict(run, games, rows, anchors)['terms']['PW']['ok'])


if __name__ == '__main__':
    unittest.main()
