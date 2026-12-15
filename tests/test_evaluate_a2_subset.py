"""The December observation parity pre-start evaluator (scripts/evaluate_a2_subset.py), on synthetic row files.

Stdlib only. One passing fixture, then one mutation per check (each must FAIL, exit 1) and per refusal path (each must
REFUSE, exit 2).
"""
import contextlib
import copy
import importlib.util
import io
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('evaluate_a2_subset', ROOT / 'scripts' / 'evaluate_a2_subset.py')
ev = importlib.util.module_from_spec(spec);spec.loader.exec_module(ev)
ORIGINAL_CHECK_FROZEN = ev.check_frozen

SLICE = [10 * i + 3 for i in range(40)]
WIT = 'a2_witnesses/a2_slp_x/base'
PPW = 'a2_witnesses/a2_pp_x/base'
SEAT = 'effect_probes/pin_n28_spikes_ko_suspended_request/base'
MANIFEST_STUB = '''
import json
class M:
    def __init__(s, cells):s.cells = set(cells)
    def writes_token(s, token, kind, column, reader):return f"{reader}|{token}:{kind}:{column}" in s.cells
    def writes(s, role, kind, name, reader):return f"{reader}|{role}:{kind}:{name}" in s.cells
def load(path):
    with open(path) as f:return M(json.load(f).get('written', []))
def p_setsource_cells(manifest, recipe=None):return []
'''
APPLICABILITY = '''
def own_pp_readers_from(manifest):
    return tuple(r for r in ('D', 'W', 'P') if manifest.writes('own', 'numeric', 'OPP_MOVE_PP_OFFSET', r))
def enumerate_cells(boundary, capabilities, own_pp_readers):
    out = []
    for cell in boundary.get('classified_hint', []):
        if cell['status'] != 'NOT_REPRESENTED' or not capabilities['readers'][cell['reader']]['knocked_mark']:
            out.append(dict(cell))
    return out
'''


def mon(sleep_turns=1, status='slp', knocked=False):
    return dict(physical=0, species='snorlax', moves=[['rest', 1]], pp_cols=[0.8], pp_valid_cols=[True], copied_slots=[],
                item_held_col=None, shown_item='', item_removed=False, knocked_mark=knocked,
                sleep_raw=[sleep_turns, 0, False, 0], sleep_cols=[sleep_turns / 5, 0.0, 0.0], status=status)


def facts(observer, sleep_turns=1):
    side = [mon(sleep_turns)] + [None] * 5
    return dict(reader='D', observer=observer, opponent=side if observer == 1 else [None] * 6,
                own=side if observer == 0 else [None] * 6, own_move_pp_fraction=[], refusal=None, sleep_clause=[[0, [True] + [False] * 5], [-1, [False] * 6]])


def row(source, case, step, seat, cls='COMPARED', **kw):
    r = dict(schema=ev.ROW_SCHEMA, source=source, case=case, step=step, seat=seat, fault=None, source_tree='t',
             **{'class': cls}, sim_requested=True, sim_wait=False, sim_force_switch=False, sim_kind='active',
             sim_legal=['move:rest'], dev_row=True, dev_kind=3, dev_legal=['move:rest'], parity={'numeric': None},
             unregistered_writers={'D': [], 'W': []})
    r.update(kw);return r


def anchor(case, step, name='S-SLEEP.raw', status='ok', d=1, w=1, p=1, expected=1, reason=None, **kw):
    a = dict(schema=ev.ANCHOR_SCHEMA, source='witness', case=case, step=step, observer=1, side=0, physical=0,
             anchor=name, key='slp', expected=expected, D=d, W=w, P=p, status=status, reason=reason)
    a.update(kw);return a


VOCAB = {'vocabulary_verified': True, 'vocabulary_sha256': 'a1' * 32, 'vocabulary_aliases_sha256': 'b2' * 32,
         'vocabulary_binding': {'verdict': 'ok', 'binding_sha256': 'd4' * 32, 'lineage_binding_sha256': 'd4' * 32}}
REGISTRATION = {'schema': 'pokezero.a2.consumed_registration.v1', 'lineage': 'randbat-24c80eef-1',
                'dex': {'roots': {'site-a': '/srv/showdown', 'site-b': '/srv/other'},
                        'head': '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7', 'compiled_tree_sha256': 'f' * 64,
                        'content_sha256': 'e' * 64},
                'node': {'version': 'v22.22.2', 'paths': {'site-a': '/usr/local/bin/node', 'site-b': '/opt/node/bin/node'},
                         'arch': {'x86-64': {'sha256': 'c' * 64}, 'arm64': {'sha256': 'd' * 64}}},
                'actor': {'archives': [], 'forced': True}}


SUBSET = [p for p in range(40000) if p % 10 == 3]
ADDRESS = lambda p: dict(team_ids=[2 * p, 2 * p + 1], simulator_seed=670000000 + p)
WITNESSED = {'schema': 'pokezero.acceptance_registered_roster.v1', 'first_game': 0, 'games': 40000,
             'bridge': {'rule': 'p % 10 == 3', 'pairs': len(SUBSET), 'addresses_sha256': hashlib.sha256(json.dumps(
                 [dict(pair=p, **ADDRESS(p)) for p in SUBSET], sort_keys=True, separators=(',', ':')).encode()).hexdigest()}}


def consumed(**kw):
    seg = lambda n: dict(expected_items=[f'i{k}' for k in range(n)], expected_count=n, checked_count=n, missing=[],
                         p_owners_expected=2, p_owners_checked=2, sealed={}, rechecks=1, refusal=None)
    return dict(dict(segments={'bridge': seg(30), 'witness': seg(22)}, complete=True), **kw)


CHECKER = 'ab' * 32


def legal_setup(root, tags=None, receipt_mutate=lambda r: None, pointer=f'held receipt 20261214T190000Z (tree 0123456789ab), checker {CHECKER[:8]}'):
    """The legal scenario a2_witnesses/a2_slp_x.json (optionally tagged) with its legality receipt; the extra args."""
    legal = Path(root) / 'legal' / 'a2_witnesses';legal.mkdir(parents=True, exist_ok=True)
    doc = {'a2_status': {'legality': pointer}}
    if tags is not None:doc['a2_guard_keys'] = tags
    f = legal / 'a2_slp_x.json';f.write_text(json.dumps(doc))
    receipt = dict(schema='pokezero.a2.legality_receipt.v1', checker_sha256=CHECKER, node_sha256='c' * 64, node_version='v22.22.2',
                   node_path='/usr/local/bin/node', set_root='/srv/showdown',
                   scenarios=[dict(scenario=str(f), scenario_digest=ev.scenario_digest(doc), problems=[],
                                   members=[dict(side=0, index=0, species='Snorlax', claimed='v1', matches=['v1'])])])
    receipt_mutate(receipt)
    rd = Path(root) / 'receipts';rd.mkdir(exist_ok=True);(rd / 'leg.json').write_text(json.dumps(receipt))
    return ['--legal-scenarios', str(Path(root) / 'legal'), '--legality-receipts', str(rd)]


class Fixture:
    """A passing set of runs: clean (slice + witnesses), a sleep fault, the overlay and its companion, the seat control."""

    def __init__(self, root):
        self.root = Path(root)
        self.bridge = [dict(pair=p, comparison_digest=f'd{p}', request_steps=2, status='MATCHED_TERMINAL',
                            mismatch_step=None) for p in SLICE]
        self.bridge[0].update(status='STATE_MISMATCH', mismatch_step=0)     # first post-divergence boundary: 1
        self.bridge_rest = [dict(pair=p, comparison_digest=f'd{p}', request_steps=2, status='MATCHED_TERMINAL', mismatch_step=None)
                            for p in SUBSET if p not in set(SLICE)]   # the rest of the registered subset (bound rows only)
        self.runs = {}
        self.runs['clean'] = self.clean('clean', 'clean')
        self.runs['companion'] = self.clean('companion', 'companion')
        f = self.witness_run('fault-sleep', 'fault', 'sleep', [WIT])
        f['anchors'] = [anchor(WIT, 1, status='fail', d=2, w=2, p=2, expected=1)]
        self.runs['fault-sleep'] = f
        o = self.witness_run('overlay', 'overlay', 'pp', [PPW], case=PPW)
        o['anchors'] = [anchor(PPW, 1, name='S-PP.effective', status='fail', d=9, w=9, p=9, expected=8)]
        self.runs['overlay'] = o
        s = self.witness_run('nseat', 'nseat', 'seat', [SEAT], case=SEAT)
        s['rows'][2] = row('witness', SEAT, 1, 0, cls='OWNERSHIP_DIFF', stage1={'diffs': ['dev_row', 'dev_kind']})
        self.runs['nseat'] = s
        # The historical controls' clean counterparts (identical inputs and configuration) and their bindings.
        self.runs['overlay-clean'] = self.witness_run('overlay-clean', 'counterpart', 'pp', [PPW], case=PPW)
        self.runs['nseat-clean'] = self.witness_run('nseat-clean', 'counterpart', 'seat', [SEAT], case=SEAT)
        self.allowlist = {'overlay': ['1' * 64], 'nseat': ['4' * 64], 'before_fix': ['5' * 64]}
        self.bind('overlay', 'overlay-clean', PPW, 1, '1' * 64)
        self.bind('nseat', 'nseat-clean', SEAT, 1, '4' * 64)
        self.expect = dict(schema=ev.EXPECT_SCHEMA, scenario='a2_slp_x', case_id='base', simulator='24c80eef',
                           authored_by='hand-authored from simulator source',
                           facts=[dict(step=1, seat_observer=1, side=0, physical=0, family='sleep',
                                       field='sleep_raw.sleep_turns', value=1, citation='data/mods/gen3/conditions.ts:25-34'),
                                  dict(step=1, seat_observer=1, side=None, physical=None, family='seat', field='requested',
                                       value=True, citation='sim/battle.ts:1452-1460'),
                                  dict(step=1, seat_observer=1, side=0, physical=0, family='item', field='item.knocked',
                                       value=False, citation='sim/battle-actions.ts'),
                                  dict(step=1, seat_observer=1, side=0, physical=0, family='pp', field='moves.charged',
                                       value={'rest': 1}, citation='sim/pokemon.ts:909-922'),
                                  dict(step=1, seat_observer=1, side=0, physical=0, family='pp', field='pp.remaining',
                                       value={'rest': 4}, citation='sim/pokemon.ts:909-922'),
                                  dict(step=1, seat_observer=1, side=0, physical=0, family='pp', field='pp.max',
                                       value={'rest': 5}, citation='data/moves.ts'),
                                  dict(step=1, seat_observer=1, side=0, physical=0, family='pp', field='copied',
                                       value=[], citation='data/moves.ts'),
                                  dict(step=1, seat_observer=1, side=0, physical=None, family='sleep',
                                       field='sleep_clause_holder', value=0, citation='data/rulesets.ts'),
                                  dict(step=1, seat_observer=1, side=1, physical=None, family='sleep',
                                       field='sleep_clause_victims', value=[False] * 6, citation='data/rulesets.ts')])
        # P keeps no knocked-off mark: its item.knocked cell is NOT_REPRESENTED.
        self.universe = None
        self.manifest_written = ['D|7:numeric:3']
        self.registration = copy.deepcopy(REGISTRATION)
        self.nseat_rows = [dict(step=1, seat=0, diffs=['dev_kind', 'dev_row'])]
        self.plan_sections = ev.REQUIRED_PLAN_SECTIONS
        self.capabilities = {'readers': {'D': {'knocked_mark': True}, 'W': {'knocked_mark': True},
                                         'P': {'knocked_mark': False}}}

    def bind(self, name, counterpart, case, step, patch):
        same = dict(inputs_sha256='2' * 64, config_sha256='3' * 64)
        self.runs[name]['meta']['control'] = dict(same, tree='a' * 40, patch_sha256=patch,
                                                  clean_counterpart=counterpart, fires_at=[dict(case=case, step=step)])
        self.runs[counterpart]['meta']['control'] = dict(same, tree='b' * 40)

    def witness_rows(self, case):
        rows = [row('witness', case, s, seat) for s in range(2) for seat in (0, 1)]
        rows += [row('witness', case, 2, seat, cls='TERMINAL_BOUNDARY') for seat in (0, 1)]
        return rows

    def witness_run(self, name, kind, family, witnesses, case=WIT):
        rows = self.witness_rows(case)
        fx = [dict(schema=ev.FACTS_SCHEMA, source='witness', case=case, step=s,
                   facts={r: [facts(0), facts(1)] for r in ev.READERS}) for s in range(3)]
        for f in fx:
            for obs in f['facts']['P']:
                for m in obs['own'] + obs['opponent']:
                    if m:m['knocked_mark'] = None
        bnd = [dict(schema=ev.BOUNDARY_SCHEMA, source='witness', case=case, step=s) for s in range(3)]
        return dict(meta=dict(schema=ev.RUN_SCHEMA, name=name, kind=kind, fault=None if kind != 'fault' else 'sleep_shared',
                              family=family, witnesses=witnesses, source_tree='t', prior='k1',
                              removed_line_kinds={'debug': 1}, request_law_refused_boundaries=0,
                              first_activation={'D|7:numeric:3': [case, 1]}, d_execution='compiled_gpu',
                              node_path='/usr/local/bin/node', node_sha256='c' * 64, node_version='v22.22.2', arch='x86-64',
                              dex_root=dict(path='/srv/showdown', head=ev.DEX_ROOT_HEAD, compiled_tree_sha256='f' * 64,
                                            node_path='/usr/local/bin/node', node_sha256='c' * 64),
                              dex_root_configured=dict(path='/srv/showdown', head=ev.DEX_ROOT_HEAD, compiled_tree_sha256='f' * 64),
                              w_constructed=dict(VOCAB), p_constructed=dict(VOCAB), consumed_check=consumed(),
                              lowering_id=f'lowering-{name}'),
                    rows=rows, pairs=[], anchors=[anchor(case, 1)], facts=fx, boundaries=bnd)

    def clean(self, name, kind):
        r = self.witness_run(name, kind, None, [])
        for b in self.bridge:
            p = b['pair'];counts = {}
            for s in range(3):
                for seat in (0, 1):
                    cls = 'TERMINAL_BOUNDARY' if s == 2 else 'COMPARED'
                    if b['status'] == 'STATE_MISMATCH' and s >= b['mismatch_step'] + 1:cls = 'POST_DIVERGENCE'
                    r['rows'].append(row('bridge', f'pair:{p}', s, seat, cls=cls));counts[cls] = counts.get(cls, 0) + 1
            r['pairs'].append(dict(schema=ev.PAIR_SCHEMA, pair=p, comparison_digest=f'd{p}',
                                   bridge_comparison_digest=f'd{p}', request_steps=2, game_identity='ok', counts=counts,
                                   removed_line_kinds={'debug': 0}, request_law_refused_boundaries=0))
        # One candidate-dependent WAKE_KNOWN cell (all readers), one knocked-mark cell P cannot represent, and the PP
        # anchor the authored remaining PP is cross-checked against.
        wake = dict(observer=1, side=0, physical=0, anchor='S-SLEEP.normalized', key='wake_known',
                    status='UNANCHORED_SIMULATOR', reason='wake_known_candidate_set')
        knock = dict(observer=1, side=0, physical=0, anchor='S-ITEM.knocked', key='knocked', status='NOT_REPRESENTED',
                     reason='reader_keeps_no_mark')
        r['anchors'].append(anchor(WIT, 1, name=wake['anchor'], status=wake['status'], key=wake['key'], reason=wake['reason']))
        r['anchors'].append(anchor(WIT, 1, name=knock['anchor'], status=knock['status'], key=knock['key'],
                                   reason=knock['reason'], readers=['P']))
        r['anchors'].append(anchor(WIT, 1, name='S-PP.effective', key='move:rest', expected={'pp.remaining': 4, 'pp.max': 5},
                                   d=4, w=4, p=4))
        r['boundaries'][1]['classified_hint'] = [dict(wake, reader=x) for x in ev.READERS] + \
            [dict(knock, reader=x) for x in ev.READERS]
        return r

    def write(self):
        dirs = []
        for name, r in self.runs.items():
            d = self.root / name;d.mkdir(parents=True, exist_ok=True)
            # Every counted decision reports hazard activation; every boundary's revealed opponent move has its anchor.
            n = sum(1 for x in r['rows'] if x['class'] == 'COMPARED')
            if n and 'hazard_activation' not in r['meta'] and getattr(self, 'hazard_default', True):
                r['meta']['hazard_activation'] = dict({x: dict(compared=n, nonzero_117=0, nonzero_118=0) for x in ('D', 'W', 'P')},
                                                      discriminating=dict(decisions=1, dw_differences=0))
            have = {(a['case'], a['step']) for a in r['anchors'] if a['anchor'] == 'S-PP.effective' and a['observer'] == 1 and a['side'] == 0}
            for f in r['facts']:
                if (f['case'], f['step']) not in have and getattr(self, 'revealed_default', True):
                    r['anchors'].append(anchor(f['case'], f['step'], name='S-PP.effective', key='move:rest', expected=4, d=4, w=4, p=4))
            (d / 'run.json').write_text(json.dumps(r['meta']))
            for x in r['rows']:x.setdefault('engine_state_sha256', hashlib.sha256(f"{x['case']}|{x['step']}".encode()).hexdigest())
            for f in ('rows', 'pairs', 'anchors', 'facts', 'boundaries'):
                (d / f'{f}.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in r[f]))
            dirs.append(str(d))
        rows = sorted(self.bridge + self.bridge_rest, key=lambda b: b['pair'])
        (self.root / 'bridge.jsonl').write_text(''.join(json.dumps(dict(b, address=ADDRESS(b['pair']))) + '\n' for b in rows))
        e = self.root / 'gpu_engine' / 'a2_expect';(e / 'a2_witnesses').mkdir(parents=True, exist_ok=True)
        (e / 'a2_witnesses' / 'a2_slp_x.a2_expect.json').write_text(json.dumps(self.expect))
        (self.root / 'app.py').write_text(APPLICABILITY)
        (self.root / 'caps.json').write_text(json.dumps(self.capabilities))
        (self.root / 'roster.json').write_text(json.dumps({'schema': 'pokezero.a2.run_roster.v1',
            'runs': [{'name': n, 'kind': 'witness'} for n in self.runs]}))
        (self.root / 'mm.py').write_text(MANIFEST_STUB)
        (self.root / 'mm.json').write_text(json.dumps({'written': self.manifest_written}))
        (self.root / 'nseat.json').write_text(json.dumps({'schema': 'pokezero.a2.nseat_expected.v1',
                                                          'rows': self.nseat_rows}))
        (self.root / 'plan.md').write_text(''.join(f'## {h}x)\n\ntext\n' for h in self.plan_sections))
        (self.root / 'reg.json').write_text(json.dumps(self.registration))
        (self.root / 'witnessed.json').write_text(json.dumps(WITNESSED))
        (self.root / 'allow.json').write_text(json.dumps({'schema': ev.CONTROL_ALLOWLIST_SCHEMA, 'patches': self.allowlist}))
        return ['--bridge-rows', str(self.root / 'bridge.jsonl'), '--slice-pairs', ','.join(map(str, SLICE)),
                '--expect-dir', str(e), '--applicability', str(self.root / 'app.py'),
                '--capabilities', str(self.root / 'caps.json'), '--plan', str(self.root / 'plan.md'),
                '--nseat-expected', str(self.root / 'nseat.json'), '--control-allowlist', str(self.root / 'allow.json'),
                '--consumed-registration', str(self.root / 'reg.json'), '--witnessed-roster', str(self.root / 'witnessed.json'),
                '--roster', str(self.root / 'roster.json'), '--manifest-module', str(self.root / 'mm.py'),
                '--manifest', str(self.root / 'mm.json')] + [x for d in dirs for x in ('--run', d)]


def canonical_failures(v):
    return json.dumps(v and v['failures'])


class EvaluatorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Synthetic predicates stand in for the registered file; the binding itself is tested separately.
        cls._prefix = ev.REGISTERED_APPLICABILITY_SHA256_PREFIX;ev.REGISTERED_APPLICABILITY_SHA256_PREFIX = ''
        cls._dup = ev.REGISTERED_DUP_SPECIES_SHA256;ev.REGISTERED_DUP_SPECIES_SHA256 = ''
        # The fixture's roster and manifest stand in for the registered files.
        ev.check_frozen = lambda label, got, v: None
        cls._checker = ev.REGISTERED_LEGALITY_CHECKER_SHA256;ev.REGISTERED_LEGALITY_CHECKER_SHA256 = CHECKER
        cls._dex = (ev.REGISTERED_REGISTRATION_SHA256, ev.REGISTERED_VOCABULARY_SHA256, ev.REGISTERED_VOCABULARY_ALIASES_SHA256)
        ev.REGISTERED_REGISTRATION_SHA256 = hashlib.sha256(json.dumps(REGISTRATION).encode()).hexdigest()
        ev.REGISTERED_VOCABULARY_SHA256, ev.REGISTERED_VOCABULARY_ALIASES_SHA256 = 'a1' * 32, 'b2' * 32
        cls._witnessed = ev.REGISTERED_WITNESSED_ROSTER_SHA256
        ev.REGISTERED_WITNESSED_ROSTER_SHA256 = hashlib.sha256(json.dumps(WITNESSED).encode()).hexdigest()
        cls._binding = ev.REGISTERED_VOCABULARY_BINDING_SHA256;ev.REGISTERED_VOCABULARY_BINDING_SHA256 = 'd4' * 32


    @classmethod
    def tearDownClass(cls):
        ev.REGISTERED_APPLICABILITY_SHA256_PREFIX = cls._prefix;ev.REGISTERED_DUP_SPECIES_SHA256 = cls._dup
        ev.check_frozen = ORIGINAL_CHECK_FROZEN;ev.REGISTERED_VOCABULARY_BINDING_SHA256 = cls._binding;ev.REGISTERED_WITNESSED_ROSTER_SHA256 = cls._witnessed;ev.REGISTERED_LEGALITY_CHECKER_SHA256 = cls._checker
        (ev.REGISTERED_REGISTRATION_SHA256, ev.REGISTERED_VOCABULARY_SHA256,
         ev.REGISTERED_VOCABULARY_ALIASES_SHA256) = cls._dex

    def test_refuses_unregistered_applicability(self):
        ev.REGISTERED_APPLICABILITY_SHA256_PREFIX = self._prefix
        try:
            self.assert_refuses(lambda fx: None, 'not the registered')
        finally:
            ev.REGISTERED_APPLICABILITY_SHA256_PREFIX = ''

    def run_eval(self, mutate=None, extra=()):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(d)
            if mutate:mutate(fx)
            args = fx.write() + list(extra)
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                rc = ev.main(args)
            out = Path(d) / 'v.json'
            if rc != 2 and not extra:
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    ev.main(args + ['--out', str(out)])
                verdict = json.loads(out.read_text())
            else:verdict = None
            return rc, verdict, err.getvalue()

    def assert_fails(self, check, mutate):
        rc, verdict, err = self.run_eval(mutate)
        self.assertEqual(rc, 1, err)
        self.assertIn(check, {f['check'] for f in verdict['failures']}, verdict['failures'])

    def assert_refuses(self, mutate, text=''):
        rc, _, err = self.run_eval(mutate)
        self.assertEqual(rc, 2, err);self.assertIn(text, err)

    def test_fixture_passes_and_recheck_is_byte_exact(self):
        rc, verdict, err = self.run_eval()
        self.assertEqual(rc, 0, (err, verdict and verdict['failures']))
        self.assertEqual(verdict['counts']['classified.D.opponent.UNANCHORED_SIMULATOR.wake_known_candidate_set'].split('/')[0], '1')
        self.assertEqual(verdict['counts']['classified.P.opponent.NOT_REPRESENTED.reader_keeps_no_mark'].split('/')[0], '1')
        self.assertNotIn('classified.D.opponent.NOT_REPRESENTED.reader_keeps_no_mark', verdict['counts'])
        with tempfile.TemporaryDirectory() as d:
            args = Fixture(d).write();out = Path(d) / 'v.json'
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(ev.main(args + ['--out', str(out)]), 0)
                self.assertEqual(ev.main(args + ['--recheck', str(out)]), 0)
                out.write_text(out.read_text().replace('"pass"', '"PASS"'))
                with contextlib.redirect_stderr(io.StringIO()):self.assertEqual(ev.main(args + ['--recheck', str(out)]), 1)

    # ---- failures (exit 1)
    def test_missing_seat_row_fails_accounting(self):
        self.assert_fails('accounting', lambda fx: fx.runs['clean']['rows'].pop(0))

    def test_slice_pair_missing_fails_accounting(self):
        def m(fx):
            r = fx.runs['clean'];r['rows'] = [x for x in r['rows'] if x['case'] != 'pair:3'];r['pairs'] = r['pairs'][1:]
        self.assert_fails('accounting', m)

    def test_counts_mismatch_fails_accounting(self):
        self.assert_fails('accounting', lambda fx: fx.runs['clean']['pairs'][1]['counts'].update(COMPARED=99))

    def test_digest_mismatch_fails_identity(self):
        self.assert_fails('identity', lambda fx: fx.bridge[2].update(comparison_digest='other'))

    def test_identity_refused_fails(self):
        self.assert_fails('identity', lambda fx: fx.runs['clean']['pairs'][2].update(game_identity='refused'))

    def test_divergence_from_the_runner_not_the_bound_row_fails(self):
        self.assert_fails('divergence', lambda fx: fx.bridge[0].update(mismatch_step=1))

    def test_divergence_rule_at_versus_after(self):
        # A legal-action mismatch at request 1 diverges AT 1, a state mismatch at 0 only after it: same rows, other rule.
        self.assert_fails('divergence', lambda fx: fx.bridge[0].update(status='LEGAL_ACTION_MISMATCH', mismatch_step=0))

    def test_runner_divergence_cross_check(self):
        self.assert_fails('divergence', lambda fx: fx.runs['clean']['pairs'][0].update(first_divergence_step=2))

    def test_refuses_unregistered_bound_status(self):
        self.assert_refuses(lambda fx: fx.bridge[3].update(status='SOMETHING_NEW'), 'no registered divergence rule')

    def test_terminal_class_required_at_request_steps(self):
        self.assert_fails('divergence', lambda fx: fx.runs['clean']['rows'][-1].update({'class': 'COMPARED'}))

    def test_refusal_class_fails(self):
        self.assert_fails('refusals', lambda fx: fx.runs['clean']['rows'][0].update({'class': 'W_REFUSED'}))

    def test_ownership_diff_in_clean_run_fails(self):
        self.assert_fails('ownership', lambda fx: fx.runs['clean']['rows'][0].update({'class': 'OWNERSHIP_DIFF'}))

    def test_parity_difference_fails(self):
        self.assert_fails('parity', lambda fx: fx.runs['clean']['rows'][0].update(parity={'numeric': {'col': 7}}))

    def test_anchor_fail_in_clean_run_fails(self):
        self.assert_fails('anchors', lambda fx: fx.runs['clean']['anchors'][0].update(status='fail'))

    def test_unregistered_exclusion_fails(self):
        self.assert_fails('anchors', lambda fx: fx.runs['clean']['anchors'].append(
            anchor(WIT, 1, name='S-PP.raw', status='excluded', reason='looked odd')))

    def test_authored_mismatch_fails(self):
        def m(fx):fx.runs['clean']['facts'][1]['facts']['W'][1]['opponent'][0]['sleep_raw'][0] = 2
        self.assert_fails('authored', m)

    def test_authored_seat_fact_against_stage_1(self):
        self.assert_fails('authored', lambda fx: fx.runs['clean']['rows'][3].update(sim_requested=False))

    def test_extra_classified_cell_fails(self):
        self.assert_fails('classified', lambda fx: fx.runs['clean']['anchors'].append(
            anchor(WIT, 0, name='S-SLEEP.normalized', status='UNANCHORED_SIMULATOR', key='wake_known',
                   reason='wake_known_candidate_set')))

    def test_classification_on_another_cell_fails(self):
        self.assert_fails('classified', lambda fx: fx.runs['clean']['anchors'].append(
            anchor(WIT, 0, name='S-PP.raw', status='UNANCHORED_SIMULATOR', key='move:rest', reason='wake_known_candidate_set')))

    def test_knocked_mark_skipped_only_where_the_manifest_says_none(self):
        # D keeps a mark per the manifest; returning None for it is a failure, not NOT_REPRESENTED.
        def m(fx):fx.runs['clean']['facts'][1]['facts']['D'][1]['opponent'][0]['knocked_mark'] = None
        self.assert_fails('authored', m)

    def test_pp_column_mapping_fails_on_a_wrong_fraction(self):
        def m(fx):fx.runs['clean']['facts'][1]['facts']['W'][1]['opponent'][0]['pp_cols'] = [0.6]
        self.assert_fails('authored', m)

    def test_pp_against_the_anchor(self):
        def m(fx):
            a = [x for x in fx.runs['clean']['anchors'] if x['anchor'] == 'S-PP.effective'][0]
            a['expected'] = {'pp.remaining': 3, 'pp.max': 5}
        self.assert_fails('authored', m)

    def test_copied_slots_compared(self):
        def m(fx):fx.runs['clean']['facts'][1]['facts']['P'][1]['opponent'][0]['copied_slots'] = ['rest']
        self.assert_fails('authored', m)

    def test_withdrawn_wire_order_key_refuses(self):
        self.assert_refuses(lambda fx: fx.expect['facts'].append(dict(step=1, seat_observer=1, side=0, physical=0,
            family='item', field='item.possession', value=True, possession_public='undetermined_wire_order',
            citation='Line order: x')), 'withdrawn')

    def test_excluded_possession_on_an_item_transfer_witness_fails(self):
        def m(fx):
            case = 'effect_probes/pin_n4_knockoff_trick_p1_to_p2/knock_roll=0'
            fx.runs['clean']['anchors'].append(anchor(case, 1, name='S-ITEM.possession', key='item', status='excluded',
                                                      reason='undetermined_possession'))
        self.assert_fails('anchors', m)

    def test_literal_prior_refused_on_a_run_with_slice_pairs(self):
        self.assert_refuses(lambda fx: fx.runs['clean']['meta'].update(prior='literal'), 'K1 prior')

    def test_literal_prior_accepted_on_a_witness_only_run(self):
        rc, verdict, err = self.run_eval(lambda fx: fx.runs['fault-sleep']['meta'].update(prior='literal'))
        self.assertEqual(rc, 0, (err, verdict and verdict['failures']))

    def test_refuses_unknown_prior(self):
        self.assert_refuses(lambda fx: fx.runs['overlay']['meta'].update(prior='flat'), 'prior')

    def belief(self, fx, field, value, reader_value=None, universe_ok=True):
        fx.expect['facts'].append(dict(step=1, seat_observer=1, side=0, physical=0, family='belief', field=field,
                                       value=value, citation='set_posterior_law'))
        for r in ev.READERS:
            fx.runs['clean']['facts'][1]['facts'][r][1]['opponent'][0][field] = value if reader_value is None else reader_value
            fx.runs['companion']['facts'][1]['facts'][r][1]['opponent'][0][field] = value
        fx.universe = ['a2_slp_x'] if universe_ok else ['a2_belief_strike']

    def run_belief(self, mutate):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(d);mutate(fx)
            u = Path(d) / 'u.json';u.write_text(json.dumps({'scenarios': fx.universe}))
            if getattr(fx, 'declare_universe', True):
                for run in fx.runs.values():run['meta']['belief_universe_sha256'] = hashlib.sha256(u.read_bytes()).hexdigest()
            args = fx.write()
            out = Path(d) / 'v.json'
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = ev.main(args + ['--belief-universe', str(Path(d) / 'u.json'), '--out', str(out)])
            return rc, json.loads(out.read_text()) if out.exists() else None

    def test_belief_hard_equal_passes_and_superset_fails(self):
        rc, v = self.run_belief(lambda fx: self.belief(fx, 'belief_hard', [0, 2]))
        self.assertEqual(rc, 0, v and v['failures'])
        rc, v = self.run_belief(lambda fx: self.belief(fx, 'belief_hard', [0, 2], reader_value=[0, 1, 2]))
        self.assertEqual(rc, 1);self.assertIn('authored', {f['check'] for f in v['failures']})

    def test_belief_facts_outside_their_universe_fail(self):
        rc, v = self.run_belief(lambda fx: self.belief(fx, 'visible_pin', {'active': False, 'lanes': None}, universe_ok=False))
        self.assertEqual(rc, 1)

    def test_a_run_must_declare_its_belief_universe(self):
        def m(fx):self.belief(fx, 'belief_conflicts', 0);fx.declare_universe = False
        rc, v = self.run_belief(m)
        self.assertEqual(rc, 1);self.assertIn('declares no given belief universe', canonical_failures(v))

    def test_law_conflict_bit_is_judged_apart_from_pin_conflicts(self):
        law = {'token': 23, 'support': [0, 1], 'weights': {'0': 0.5, '1': 0.5}, 'prior': {'64': 0.5, '65': 0.5},
               'prior_valid_count': 2, 'support_count': 2, 'reason': 0, 'conflict': 1}
        reader = dict(law, conflict=True, weights=[0.5, 0.5] + [0.0] * 62, prior=[0.5, 0.5] + [0.0] * 62)
        def m(fx):
            self.belief(fx, 'law_posterior', law, reader_value=reader)
            fx.expect['facts'].append(dict(step=1, seat_observer=1, side=0, physical=0, family='belief',
                                           field='belief_conflicts', value=0, citation='c'))
            for r in ev.READERS:
                for run in ('clean', 'companion'):fx.runs[run]['facts'][1]['facts'][r][1]['opponent'][0]['belief_conflicts'] = 0
        class Any:
            def __contains__(self, x):return True
        from unittest import mock
        registered = mock.patch.object(ev, 'REGISTERED_PLAN_SHA256', Any())   # the fixture's plan stands in for the registered copy
        with registered:rc, v = self.run_belief(m)
        self.assertEqual(rc, 0, v and v['failures'])            # law conflict 1 with no pin conflict passes
        def off(fx):
            m(fx)
            for r in ev.READERS:fx.runs['clean']['facts'][1]['facts'][r][1]['opponent'][0]['law_posterior'] = dict(reader, conflict=False)
        with registered:rc, v = self.run_belief(off)
        self.assertEqual(rc, 1, v)                               # a reader whose law bit is clear fails
        self.assertIn('law_posterior', canonical_failures(v))

    def test_python_candidates_are_expectation_only_on_universe_runs(self):
        rc, v = self.run_belief(lambda fx: self.belief(fx, 'belief_candidates_python', ['a-0', 'a-1']))
        self.assertEqual(rc, 0, v and v['failures'])
        self.assertEqual(v['counts'].get('authored.expectation_only'), 2)   # once per run holding the witness, never compared
        def m(fx):self.belief(fx, 'belief_candidates_python', ['a-0']);fx.declare_universe = False
        rc, v = self.run_belief(m)
        self.assertEqual(rc, 2)                                             # a run with no literal universe refuses

    def test_legal_belief_witness_on_the_declared_source(self):
        def m(fx):
            self.belief(fx, 'belief_hard', [0, 2]);fx.declare_universe = False
            for run in ('clean', 'companion'):fx.runs[run]['meta']['source_binding'] = 'DECLARED'
        rc, v = self.run_belief(m)
        self.assertEqual(rc, 0, v and v['failures'])                             # no universe file needed on the real source
        def cand(fx):m(fx);self.belief(fx, 'belief_candidates_python', ['a-0'])
        self.assertEqual(self.run_belief(cand)[0], 2)                            # expectation-only refuses on a legal run

    def test_belief_facts_need_the_universe(self):
        self.assert_refuses(lambda fx: (self.belief(fx, 'belief_conflicts', 0)), 'belief-universe')

    def test_law_posterior_within_ulps_and_exact_zero(self):
        want = {'token': 23, 'support': [0, 1], 'weights': {'0': 0.75, '1': 0.25}, 'prior': {'64': 0.5, '65': 0.5},
                'prior_valid_count': 2, 'support_count': 2, 'conflict': 0}
        near = json.loads(json.dumps(want));near['weights']['0'] = 0.75 + 2 ** -25
        self.assertTrue(ev.same_posterior(near, want))
        self.assertEqual(ev.AUTHORED_LAW_ULPS, 4)
        prior_off = json.loads(json.dumps(want));prior_off['prior']['64'] = 0.5 + 2 ** -25
        self.assertFalse(ev.same_posterior(prior_off, want))   # prior lanes are exact
        far = json.loads(json.dumps(want));far['weights']['0'] = 0.75 + 2 ** -18
        self.assertFalse(ev.same_posterior(far, want))
        listed = json.loads(json.dumps(want));listed['weights'] = [0.75, 0.25] + [0.0] * 62
        listed['prior'] = [0.5, 0.5] + [0.0] * 62;listed['reason'] = 0
        self.assertTrue(ev.same_posterior(listed, want))   # the reader record's 64-lane lists
        stray = json.loads(json.dumps(want));stray['weights']['5'] = 1e-9
        self.assertFalse(ev.same_posterior(stray, want))
        tok = json.loads(json.dumps(want));tok['token'] = 24
        self.assertFalse(ev.same_posterior(tok, want))

    def test_authored_law_posterior_refuses_without_the_registered_plan(self):
        want = {'token': 23, 'support': [0], 'weights': {'0': 1.0}, 'prior': {'64': 1.0}, 'prior_valid_count': 1,
                'support_count': 1, 'conflict': 0}
        rc, v = self.run_belief(lambda fx: self.belief(fx, 'law_posterior', want))
        self.assertEqual(rc, 2)
        self.assertIn('3a69a71f4ceb9ec7bca4ce98bb649e5bb1a07f12e1b1a6a82dd86fbda6e6945c', ev.REGISTERED_PLAN_SHA256)

    def test_posterior_ulps_reports_the_largest_difference_per_lane(self):
        want = {'token': 23, 'support': [0, 1], 'weights': {'0': 0.75, '1': 0.25}, 'prior': {'64': 0.5, '65': 0.5},
                'prior_valid_count': 2, 'support_count': 2, 'conflict': 0}
        got = json.loads(json.dumps(want));got['weights']['0'] = 0.75 + 3 * 2 ** -24
        u = ev.posterior_ulps(got, want)
        self.assertEqual(u[0], 3.0);self.assertEqual(u[1], 0.0);self.assertEqual(u[64], 0.0)
        wrong = json.loads(json.dumps(want));wrong['weights']['0'] = 0.75 + 2 ** 10 * 2 ** -24
        self.assertGreaterEqual(ev.posterior_ulps(wrong, want)[0], 2 ** 10)
        self.assertFalse(ev.same_posterior(wrong, want))

    def run_extra(self, mutate, files, legal=None):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(d);mutate(fx);args = fx.write()
            if '--branch-legal-coverage' in files:args += legal_setup(d, **(legal or {}))
            for flag, (name, text) in files.items():
                (Path(d) / name).write_text(text);args += [flag, str(Path(d) / name)]
            out = Path(d) / 'v.json'
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = ev.main(args + ['--out', str(out)])
            return rc, json.loads(out.read_text()) if out.exists() else None

    CELLS = json.dumps({'schema': 'pokezero.a2.p_setsource_cells.v1', 'cells': [
        {'role': 'opponent', 'kind': 'numeric', 'columns': [3, 4], 'reads': ['x:1']}]})
    MANIFEST_MOD = MANIFEST_STUB.replace("def p_setsource_cells(manifest, recipe=None):return []",
                                         "def p_setsource_cells(manifest, recipe=None):return sorted(manifest['cells'])")

    def cells_files(self, manifest_cells=('opponent:numeric:3', 'opponent:numeric:4')):
        return {'--p-setsource-cells': ('cells.json', self.CELLS), '--manifest-module': ('a2_manifest.py', self.MANIFEST_MOD),
                '--manifest': ('m.json', json.dumps({'cells': list(manifest_cells)}))}

    W_EQUIV = json.dumps({'schema': 'pokezero.a2.w_equivalence.v1', 'verdict': 'PASS', 'differing_coordinates': 0,
                          'coverage': {'expected': 43, 'compared': 43, 'missing': [], 'extra': []}, 'source_binding': 'DECLARED', 'legs':
        [dict(case=c, boundaries_compared=6, verdict='PASS') for c in (WIT, PPW, SEAT)] +
        [dict(pair=p, boundaries_compared=6, verdict='PASS') for p in SLICE]})

    def custom(self, fx, cells=('opponent:numeric:3', 'opponent:numeric:4'), mode='witness', isolated=True):
        m = fx.runs['fault-sleep']['meta']
        m.update(pw_skipped_cells=list(cells), process_isolation={'isolated': isolated, 'shared': []})
        m['consumed_check'] = copy.deepcopy(dict(m['consumed_check'], mode=mode))
        m['consumed_check']['segments']['witness']['mode'] = mode

    def custom_files(self):
        return dict(self.cells_files(), **{'--w-equivalence-receipt': ('weq.json', self.W_EQUIV)})

    def test_branch_legal_coverage(self):
        doc = lambda branches: json.dumps({'schema': 'pokezero.a2.branch_legal_coverage.v1', 'census_sha256': '7' * 64,
                                           'branches': branches})
        good = doc([dict(branch='SLEEP_REFUND', status='legal', cases=[WIT], census_ref='c:1'),
                    dict(branch='CURSE_GHOST', status='absent', cases=[], census_ref='c:2')])
        rc, v = self.run_extra(lambda fx: None, {'--branch-legal-coverage': ('blc.json', good)})
        self.assertEqual(rc, 1);self.assertEqual({f['check'] for f in v['failures']}, {'frozen_inputs'})   # unregistered only
        rc, v = self.run_extra(lambda fx: None, {'--branch-legal-coverage': ('blc.json', good)},
                               legal=dict(receipt_mutate=lambda r: r['scenarios'][0].update(problems=['x'])))
        self.assertEqual(rc, 2)                                                                            # receipt not exact
        from unittest import mock
        for text, want in ((doc([dict(branch='X', status='legal', cases=['a2_witnesses/a2_slp_x/other'], census_ref='c')]), 'no legal case'),
                           (doc([dict(branch='X', status='absent', cases=[])]), 'without a census_ref')):
            with mock.patch.object(ev, 'REGISTERED_BRANCH_COVERAGE_SHA256', hashlib.sha256(text.encode()).hexdigest()):
                rc, v = self.run_extra(lambda fx: None, {'--branch-legal-coverage': ('blc.json', text)})
                self.assertEqual(rc, 1);self.assertIn(want, json.dumps(v['failures']))
        custom = doc([dict(branch='X', status='custom', cases=[], census_ref='c')])
        with mock.patch.object(ev, 'REGISTERED_BRANCH_COVERAGE_SHA256', hashlib.sha256(custom.encode()).hexdigest()):
            rc, v = self.run_extra(lambda fx: None, {'--branch-legal-coverage': ('blc.json', custom)});self.assertEqual(rc, 2)

    def test_skipped_cells_equal_the_frozen_set(self):
        from unittest import mock
        with mock.patch.object(ev, 'REGISTERED_W_EQUIVALENCE_SHA256', hashlib.sha256(self.W_EQUIV.encode()).hexdigest()):
            rc, v = self.run_extra(self.custom, self.custom_files());self.assertEqual(rc, 0, v and v['failures'])
            rc, v = self.run_extra(lambda fx: self.custom(fx, cells=['opponent:numeric:3']), self.custom_files())
            self.assertEqual(rc, 1);self.assertIn('skipped_cells', {f['check'] for f in v['failures']})
            for name, m in (('mode', lambda fx: self.custom(fx, mode='declared')),
                            ('isolation', lambda fx: self.custom(fx, isolated=False))):
                with self.subTest(name):
                    rc, v = self.run_extra(m, self.custom_files());self.assertEqual(rc, 1)
                    self.assertIn('REFUSE_CUSTOM_WITNESS', json.dumps(v['failures']))
        short = json.loads(self.W_EQUIV);short['legs'].pop()
        short = json.dumps(short)
        with mock.patch.object(ev, 'REGISTERED_W_EQUIVALENCE_SHA256', hashlib.sha256(short.encode()).hexdigest()):
            rc, v = self.run_extra(self.custom, dict(self.cells_files(), **{'--w-equivalence-receipt': ('weq.json', short)}))
            self.assertEqual(rc, 1);self.assertIn('legs do not cover', json.dumps(v['failures']))   # a slice pair missing
        for key, value, want in (('differing_coordinates', 2, 'differing_coordinates'), ('source_binding', 'WITNESS_LITERAL', 'source_binding'),
                                 ('coverage', {'missing': ['x'], 'extra': []}, 'coverage')):
            bad = json.loads(self.W_EQUIV);bad[key] = value;bad = json.dumps(bad)
            with self.subTest(key), mock.patch.object(ev, 'REGISTERED_W_EQUIVALENCE_SHA256', hashlib.sha256(bad.encode()).hexdigest()):
                rc, v = self.run_extra(self.custom, dict(self.cells_files(), **{'--w-equivalence-receipt': ('weq.json', bad)}))
                self.assertEqual(rc, 1);self.assertIn(want, json.dumps(v['failures']))
        rc, v = self.run_extra(self.custom, self.cells_files())            # no W equivalence receipt
        self.assertEqual(rc, 1);self.assertIn('W equivalence', json.dumps(v['failures']))
        def qualifying(fx):self.custom(fx);fx.runs['fault-sleep']['meta']['qualifying'] = True
        rc, v = self.run_extra(qualifying, self.cells_files());self.assertEqual(rc, 2)

    def coverage_files(self, cite_case=None, default=0):
        files = self.cells_files()
        manifest = {'cells': ['opponent:numeric:3', 'opponent:numeric:4'], 'inventory': [
            {'role': 'opponent', 'kind': 'numeric', 'recipe': 'sm_law3', 'default': default,
             'evidence': {'witness': [{'case': cite_case or WIT, 'step': 1, 'reader': 'D', 'token': 7, 'column': 3}]}}]}
        files['--manifest'] = ('m.json', json.dumps(manifest))
        return files

    def cited(self, fx, value):
        for run in ('clean', 'companion'):
            for r in fx.runs[run]['rows']:
                if r['case'] == WIT and r['step'] == 1 and r['seat'] == 1:r['cited_cells'] = {'D': {'7:numeric:3': value}}

    def test_witness_coverage(self):
        rc, v = self.run_extra(lambda fx: self.cited(fx, 0.5), self.coverage_files())
        self.assertNotIn('coverage', self.checks(v), v['failures'])
        self.assertEqual(v['counts']['coverage.sm_law3.D.opponent.covered'], 1)
        rc, v = self.run_extra(lambda fx: self.cited(fx, 0.0), self.coverage_files())
        self.assertIn('coverage', self.checks(v))
        rc, v = self.run_extra(lambda fx: None, self.coverage_files())
        self.assertIn('coverage', self.checks(v))
        rc, v = self.run_extra(lambda fx: None, self.coverage_files(cite_case='realwire:81000'))
        self.assertNotIn('coverage', self.checks(v));self.assertEqual(v['counts']['coverage.sm_law3.D.opponent.outside_surface'], 1)

    def test_frozen_cells_must_equal_the_manifest_recomputation(self):
        rc, _ = self.run_extra(lambda fx: None, self.cells_files(manifest_cells=['opponent:numeric:3']));self.assertEqual(rc, 2)

    def test_slice_runs_skip_nothing(self):
        def m(fx):fx.runs['clean']['rows'][-1]['pw_skip_applied'] = True
        rc, v = self.run_extra(m, self.cells_files());self.assertEqual(rc, 1)
        self.assertIn('skipped_cells', {f['check'] for f in v['failures']})

    def expected(self, events):
        return {'--expected-dup-species': ('dup.json', json.dumps({'schema': 'pokezero.a2.expected_dup_species.v2',
                                                                   'events': events}))}

    EVENT = {'case': WIT, 'owner': 0, 'first_step': 1, 'reason': 'ambiguous_own_species', 'admitted_positive': PPW}

    def refuse_from(self, fx, step=1, reason='ambiguous_own_species', gap=False):
        for run in fx.runs.values():
            for r in run['rows']:
                if r['case'] == WIT and r['seat'] == 0 and r['step'] >= step and r['class'] != 'TERMINAL_BOUNDARY':
                    if gap and r['step'] > step:
                        r.update({'class': 'COMPARED'});r.pop('w_refusal', None);continue
                    r.update({'class': 'W_REFUSED', 'w_refusal': {'kind': 'k', 'reason': reason, 'first_step': step}})

    def checks(self, v):return {f['check'] for f in v['failures']}

    def test_expected_refusal_event_matches(self):
        rc, v = self.run_extra(lambda fx: self.refuse_from(fx), self.expected([self.EVENT]))
        self.assertNotIn('w_refusals', self.checks(v), v['failures']);self.assertNotIn('refusals', self.checks(v))

    def test_refusal_event_differences_fail(self):
        for mutate, events in ((lambda fx: self.refuse_from(fx, step=0), [self.EVENT]),
                               (lambda fx: self.refuse_from(fx, reason='ability'), [self.EVENT]),
                               (lambda fx: None, [self.EVENT]),
                               (lambda fx: self.refuse_from(fx), []),
                               (lambda fx: self.refuse_from(fx, step=0, gap=True), [dict(self.EVENT, first_step=0)])):
            rc, v = self.run_extra(mutate, self.expected(events))
            self.assertIn('w_refusals', self.checks(v))

    def test_admitted_positive_must_run_clean(self):
        rc, v = self.run_extra(lambda fx: self.refuse_from(fx), self.expected([dict(self.EVENT, admitted_positive='a2_witnesses/nowhere/base')]))
        self.assertIn('w_refusals', self.checks(v))

    def test_refuses_an_unfrozen_dup_species_file(self):
        ev.REGISTERED_DUP_SPECIES_SHA256 = self._dup
        try:
            rc, _ = self.run_extra(lambda fx: None, self.expected([self.EVENT]));self.assertEqual(rc, 2)
        finally:
            ev.REGISTERED_DUP_SPECIES_SHA256 = ''

    def test_refuses_malformed_expected_event(self):
        rc, _ = self.run_extra(lambda fx: None, self.expected([{'case': WIT}]));self.assertEqual(rc, 2)

    def test_bridge_w_refusals_never_exempt(self):
        def m(fx):fx.runs['clean']['rows'][-1].update({'class': 'W_REFUSED', 'w_refusal': {'kind': 'request', 'reason': 'x'}})
        rc, v = self.run_extra(m, self.expected([]))
        self.assertIn('refusals', self.checks(v))

    def a1(self, fx, field, value, engine=1, sim=1, bit=True, volatile=True):
        fx.expect['facts'].append(dict(step=1, seat_observer=1, side=0, physical=0, family='attract', field=field,
                                       value=value, citation='data/conditions.ts attract'))
        for run in ('clean', 'companion'):
            fx.runs[run]['a1'] = [dict(schema=ev.A1_SCHEMA, case=WIT, step=1, side=0, physical=0, engine_source=engine,
                                       sim_source=sim, bit=bit)]
            for r in ev.READERS:
                fx.runs[run]['facts'][1]['facts'][r][1]['active'] = [
                    dict(species_forme='snorlax', types=['normal', ''], volatiles=['attract'] if volatile else [],
                         encore_elapsed=None, legal=[]), None]

    def write_a1(self, fx):
        for name, r in fx.runs.items():
            if 'a1' in r:(fx.root / name / 'a1_source.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in r['a1']))

    def run_a1(self, mutate):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(d);mutate(fx);args = fx.write();self.write_a1(fx);out = Path(d) / 'v.json'
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                rc = ev.main(args + ['--out', str(out)])
            return rc, json.loads(out.read_text()) if out.exists() else None

    def test_a1_source_facts(self):
        rc, v = self.run_a1(lambda fx: (self.a1(fx, 'attract_source', 1), self.a1(fx, 'attract', True)))
        self.assertEqual(rc, 0, v and v['failures'])
        rc, v = self.run_a1(lambda fx: self.a1(fx, 'attract_source', 1, engine=2))
        self.assertEqual(rc, 1)
        rc, v = self.run_a1(lambda fx: self.a1(fx, 'attract', True, volatile=False))
        self.assertEqual(rc, 1)

    def forme(self, fx, forme='castformsunny', types=('fire',), token='castform', reader_types=('fire', '')):
        for field, value in (('forme', forme), ('types', list(types))):
            fx.expect['facts'].append(dict(step=1, seat_observer=1, side=0, physical=0, family='forme', field=field,
                                           value=value, citation='data/mods/gen3/abilities.ts forecast'))
        for run in ('clean', 'companion'):
            for r in ev.READERS:
                fx.runs[run]['facts'][1]['facts'][r][1]['active'] = [
                    dict(species_forme=token, types=list(reader_types), volatiles=[], encore_elapsed=None, legal=[]), None]

    def test_forecast_forme_facts(self):
        rc, v, err = self.run_eval(lambda fx: self.forme(fx))
        self.assertEqual(rc, 0, (err, v and v['failures']))
        self.assert_fails('authored', lambda fx: self.forme(fx, token='castformsunny'))     # a reader emitting a forme token
        self.assert_fails('authored', lambda fx: self.forme(fx, reader_types=('normal', '')))  # types not the forme's
        self.assert_refuses(lambda fx: self.forme(fx, forme='deoxysattack'), 'base species')

    def encore(self, fx, turns=2, state='default', reader_turns=2, col=None, vols=('encore',), sim_encore='default'):
        if state == 'default':state = {'move': 'splash', 'duration': 3}
        if sim_encore == 'default':sim_encore = {'id': 'encore', 'move': 'splash', 'duration': 3}
        if col is None:col = min(1.0, reader_turns / 6.0)
        for field, value in (('encore_turns', turns), ('encore_state', state)):
            fx.expect['facts'].append(dict(step=1, seat_observer=0, side=0, physical=0, family='encore', field=field,
                                           value=value, citation='data/mods/gen3/moves.ts encore'))
        for run in ('clean', 'companion'):
            for r in ev.READERS:
                fx.runs[run]['facts'][1]['facts'][r][0]['active'] = [
                    dict(species_forme='snorlax', types=['normal', ''], volatiles=list(vols),
                         encore_elapsed=reader_turns, encore_col=col, legal=[]), None]
            for b in fx.runs[run]['boundaries']:
                if b['case'] == WIT and b['step'] == 1:
                    b['physical_species'] = [['snorlax', '', '', '', '', ''], [''] * 6]
                    b['battle'] = {'sides': [{'pokemon': [{'pzIndex': 0, 'set': {'species': 'Snorlax'},
                                                           'volatiles': ({} if sim_encore is False else {'encore': sim_encore})}]},
                                             {'pokemon': []}]}

    def test_encore_facts(self):
        rc, v, err = self.run_eval(lambda fx: self.encore(fx))
        self.assertEqual(rc, 0, (err, v and v['failures']))
        rc, v, err = self.run_eval(lambda fx: self.encore(fx, turns=0, state=None, reader_turns=0, vols=(), sim_encore=False))
        self.assertEqual(rc, 0, (err, v and v['failures']))                                 # cleared Encore passes
        self.assert_fails('authored', lambda fx: self.encore(fx, reader_turns=1))           # wrong encore_elapsed
        self.assert_fails('authored', lambda fx: self.encore(fx, col=0.5))                  # wrong ENCORE_TURNS column
        self.assert_fails('authored', lambda fx: self.encore(fx, vols=()))                  # turns > 0 without volatile
        self.assert_fails('authored', lambda fx: self.encore(fx, sim_encore={'move': 'splash', 'duration': 2}))
        self.assert_refuses(lambda fx: self.encore(fx, turns=-1), 'non-negative int')
        self.assert_refuses(lambda fx: self.encore(fx, state={'move': 'splash'}), 'encore_state expects')

    def test_a1_facts_without_a1_rows_refuse(self):
        self.assert_refuses(lambda fx: fx.expect['facts'].append(dict(step=1, seat_observer=1, side=0, physical=0,
            family='attract', field='attract_source', value=-1, citation='x')), 'a1_source')

    def test_a_conflict_in_a_clean_run_fails(self):
        def m(fx):fx.runs['clean']['facts'][2]['facts']['W'][0]['own'][0]['belief_conflicts'] = 1
        self.assert_fails('conflicts', m)

    def test_pp_column_helper(self):
        self.assertEqual(ev.pp_column(4, 5), 0.8);self.assertEqual(ev.pp_column(-1, 5), 0.0)
        self.assertIsNone(ev.pp_column(3, 0))

    def test_gzip_inputs_are_read(self):
        import gzip
        with tempfile.TemporaryDirectory() as d:
            args = Fixture(d).write()
            for name in ('rows', 'boundaries'):
                plain = Path(d) / 'clean' / f'{name}.jsonl'
                with gzip.open(str(plain) + '.gz', 'wt') as h:h.write(plain.read_text())
                plain.unlink()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(ev.main(args), 0)
            plain = Path(d) / 'clean' / 'rows.jsonl';plain.write_text('')
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(ev.main(args), 2)   # both forms present

    def test_missing_unanchored_cell_fails(self):
        def m(fx):fx.runs['clean']['anchors'] = [a for a in fx.runs['clean']['anchors'] if a['status'] != 'UNANCHORED_SIMULATOR']
        self.assert_fails('classified', m)

    def test_broadened_capability_is_an_unexplained_cell(self):
        # The manifest now says W keeps no mark: the predicates enumerate a W cell nobody reported.
        self.assert_fails('classified', lambda fx: fx.capabilities['readers'].update(W={'knocked_mark': False}))

    def test_fault_with_disagreeing_readers_fails(self):
        self.assert_fails('controls', lambda fx: fx.runs['fault-sleep']['anchors'][0].update(W=1))

    def test_fault_not_caught_fails(self):
        self.assert_fails('controls', lambda fx: fx.runs['fault-sleep']['anchors'][0].update(status='ok'))

    def test_overlay_missed_by_one_reader_fails(self):
        self.assert_fails('controls', lambda fx: fx.runs['overlay']['anchors'][0].update(P=8))

    def test_overlay_without_companion_fails(self):
        self.assert_fails('controls', lambda fx: fx.runs.pop('companion'))

    def test_seat_control_must_match_the_frozen_differences_exactly(self):
        self.assert_fails('controls', lambda fx: setattr(fx, 'nseat_rows', [dict(step=1, seat=0, diffs=['dev_row'])]))
        self.assert_fails('controls', lambda fx: fx.nseat_rows.append(dict(step=1, seat=1, diffs=['opponent_mask'])))

    def test_seat_control_without_diff_fails(self):
        self.assert_fails('controls', lambda fx: fx.runs['nseat']['rows'][2].update({'class': 'COMPARED'}))

    # ---- refusals (exit 2)
    def test_refuses_malformed_row(self):
        self.assert_refuses(lambda fx: fx.runs['clean']['rows'][0].pop('parity'), 'missing')

    def test_refuses_wrong_schema(self):
        self.assert_refuses(lambda fx: fx.runs['clean']['rows'][0].update(schema='x'), 'schema')

    def test_refuses_unknown_class(self):
        self.assert_refuses(lambda fx: fx.runs['clean']['rows'][0].update({'class': 'MAYBE'}), 'unknown class')

    def test_refuses_duplicate_row(self):
        self.assert_refuses(lambda fx: fx.runs['clean']['rows'].append(copy.deepcopy(fx.runs['clean']['rows'][0])), 'duplicate')

    def test_refuses_unknown_anchor_status(self):
        self.assert_refuses(lambda fx: fx.runs['clean']['anchors'][0].update(status='meh'), 'anchor status')

    def test_refuses_bad_run_kind(self):
        self.assert_refuses(lambda fx: fx.runs['clean']['meta'].update(kind='other'), 'kind')

    def test_refuses_control_without_witnesses(self):
        self.assert_refuses(lambda fx: fx.runs['overlay']['meta'].update(witnesses=[]), 'witnesses')

    def test_refuses_missing_reader_facts(self):
        self.assert_refuses(lambda fx: fx.runs['clean']['facts'][0]['facts'].pop('P'), 'lack reader')

    def test_refuses_unmapped_authored_field(self):
        self.assert_refuses(lambda fx: fx.expect['facts'].append(dict(fx.expect['facts'][0], field='mystery')),
                            'no registered mapping')

    def test_refuses_uncited_fact(self):
        self.assert_refuses(lambda fx: fx.expect['facts'][0].update(citation=''), 'citation')

    def test_refuses_wrong_authorship(self):
        self.assert_refuses(lambda fx: fx.expect.update(authored_by='generated'), 'authored_by')

    def test_refuses_bad_slice(self):
        with tempfile.TemporaryDirectory() as d:
            args = Fixture(d).write();i = args.index('--slice-pairs');args[i + 1] = '4,' + args[i + 1].split(',', 1)[1]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(ev.main(args), 2)

    def test_refuses_duplicate_bound_pair(self):
        self.assert_refuses(lambda fx: fx.bridge.append(dict(fx.bridge[0])), 'twice')

    def test_refuses_predicates_that_import_a_reader(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(d);args = fx.write()
            (Path(d) / 'app.py').write_text('import gpu_engine.public_moves\n' + APPLICABILITY)
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                self.assertEqual(ev.main(args), 2)
            self.assertIn('must not import a reader', err.getvalue())

    def test_refuses_predicates_without_entry_point(self):
        with tempfile.TemporaryDirectory() as d:
            args = Fixture(d).write();(Path(d) / 'app.py').write_text('X = 1\n')
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(ev.main(args), 2)

    def test_refuses_applicability_without_capabilities(self):
        with tempfile.TemporaryDirectory() as d:
            args = Fixture(d).write();i = args.index('--capabilities');del args[i:i + 2]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(ev.main(args), 2)

    def test_refuses_a_plan_missing_a_registered_section(self):
        self.assert_refuses(lambda fx: setattr(fx, 'plan_sections', ev.REQUIRED_PLAN_SECTIONS[:-1]), 'registered sections')

    def test_refuses_a_case_key_without_its_directory(self):
        self.assert_refuses(lambda fx: fx.runs['clean']['rows'][0].update(case='a2_slp_x/base'), 'dir')

    def test_frozen_removal_list_per_run_kind(self):
        self.assert_fails('removed_lines', lambda fx: fx.runs['clean']['pairs'][4].update(removed_line_kinds={'-nothing': 1}))
        self.assert_fails('removed_lines', lambda fx: fx.runs['overlay']['meta'].update(removed_line_kinds={'debug': 2, 'win': 1}))
        rc, v, err = self.run_eval(lambda fx: fx.runs['overlay']['meta'].update(
            removed_line_kinds={'debug': 2, '-nothing': 3, 'bigerror_ev_limit': 1}))
        self.assertEqual(rc, 0, (err, v and v['failures']))
        self.assert_fails('removed_lines', lambda fx: fx.runs['clean']['meta'].update(removed_line_kinds={'bigerror_ev_limit': 1}))
        self.assert_fails('removed_lines', lambda fx: fx.runs['overlay']['meta'].update(real_wire=True))

    def test_request_law_refusals_must_be_zero_and_reported(self):
        self.assert_fails('request_law', lambda fx: fx.runs['clean']['pairs'][3].update(request_law_refused_boundaries=1))
        self.assert_fails('request_law', lambda fx: fx.runs['overlay']['meta'].pop('request_law_refused_boundaries'))
        rc, v, err = self.run_eval(lambda fx: fx.runs['nseat']['meta'].pop('request_law_refused_boundaries'))
        self.assertEqual(rc, 0, (err, v and v['failures']))

    def test_refuses_without_removed_line_counts(self):
        self.assert_refuses(lambda fx: fx.runs['clean']['pairs'][0].pop('removed_line_kinds'), 'removed_line_kinds')

    def test_refuses_an_expect_file_inside_a_scenario_directory(self):
        with tempfile.TemporaryDirectory() as d:
            args = Fixture(d).write();sc = Path(d) / 'gpu_engine' / 'effect_probes';sc.mkdir()
            (sc / 'x.a2_expect.json').write_text('{}')
            err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                self.assertEqual(ev.main(args), 2)
            self.assertIn('inside scenario directories', err.getvalue())

    def test_unregistered_writers_fail(self):
        self.assert_fails('unregistered_writers', lambda fx: fx.runs['clean']['rows'][0].update(
            unregistered_writers={'D': [], 'W': [[7, 'numeric', 101]]}))
        self.assert_fails('unregistered_writers', lambda fx: fx.runs['clean']['rows'][0].pop('unregistered_writers'))
        self.assert_refuses(lambda fx: fx.runs['clean']['rows'][0].update(unregistered_writers=[]), 'unregistered_writers')

    def test_activation_ledger(self):
        rc, v, err = self.run_eval(lambda fx: [r['meta'].update(first_activation={}) for r in fx.runs.values()])
        self.assertEqual(rc, 1);self.assertIn('activation', {f['check'] for f in v['failures']})

    def test_manifest_observed_coverage_check(self):
        stub = MANIFEST_STUB + ("\ndef check_observed_coverage(manifest, activations):\n"
                                "    if not any(a['token'] == 9 and a['column'] == 1 for a in activations):"
                                "raise ValueError('planned cell D|9:numeric:1 not observed')\n    return []\n")
        with tempfile.TemporaryDirectory() as d:
            args = Fixture(d).write();(Path(d) / 'mm.py').write_text(stub)
            out = Path(d) / 'v.json'
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(ev.main(args + ['--out', str(out)]), 1)
            self.assertIn('check_observed_coverage', json.loads(out.read_text())['failures'][0]['detail'])

    def test_unregistered_frozen_inputs_cannot_pass(self):
        patched = ev.check_frozen;ev.check_frozen = ORIGINAL_CHECK_FROZEN
        try:
            self.assertIsNone(ev.REGISTERED_ROSTER_SHA256);self.assertIsNone(ev.REGISTERED_MANIFEST_SHA256)
            self.assert_fails('frozen_inputs', lambda fx: None)
        finally:
            ev.check_frozen = patched

    def test_missing_pp_validity_fails_where_the_manifest_writes_it(self):
        def m(fx):
            fx.manifest_written = ['D|7:numeric:3', 'W|opponent:numeric:OPP_MOVE_PP_VALID_OFFSET']
            fx.runs['clean']['facts'][1]['facts']['W'][1]['opponent'][0]['pp_valid_cols'] = [None]
        self.assert_fails('pp_validity', m)

    def test_omitted_only_for_own_terminal_cells(self):
        self.assert_fails('classified', lambda fx: fx.runs['clean']['anchors'].append(
            anchor(WIT, 1, name='S-PP.raw', status='omitted', reason='terminal')))

    def before_after(self, fx, before_value=2, after_value=1):
        for name, kind, value in (('before', 'before_fix', before_value), ('after', 'after_fix', after_value)):
            r = fx.witness_run(name, kind, 'sleep', [WIT])
            r['meta']['extraction_commits'] = ['abc1234']
            r['anchors'].append(anchor(WIT, 1, name='S-PP.effective', key='move:rest', expected={'pp.remaining': 4, 'pp.max': 5},
                                       d=4, w=4, p=4))
            for f in r['facts']:
                for reader in ev.READERS:f['facts'][reader][1]['opponent'][0]['sleep_raw'][0] = value
            fx.runs[name] = r
        fx.bind('before', 'after', WIT, 1, '5' * 64)

    def test_before_after_extraction_control(self):
        rc, v, err = self.run_eval(lambda fx: self.before_after(fx))
        self.assertEqual(rc, 0, (err, v and v['failures']))
        self.assert_fails('controls', lambda fx: self.before_after(fx, before_value=1))
        self.assert_fails('controls', lambda fx: self.before_after(fx, after_value=2))

    def test_historical_control_bindings(self):
        rc, v, err = self.run_eval(lambda fx: None)
        self.assertEqual(rc, 0, (err, v and v['failures']))
        def cut(name, key):
            def m(fx):fx.runs[name]['meta']['control'].pop(key)
            return m
        self.assert_fails('control_binding', lambda fx: fx.runs['overlay']['meta'].pop('control'))   # hash-only refused
        self.assert_fails('control_binding', cut('overlay', 'tree'))
        self.assert_fails('control_binding', lambda fx: fx.runs['overlay-clean']['meta'].update(d_execution='eager_cpu'))
        self.assert_fails('control_binding', lambda fx: fx.runs['nseat']['meta']['control'].update(patch_sha256='9' * 64))
        self.assert_fails('control_binding', lambda fx: fx.runs['overlay-clean']['meta']['control'].update(config_sha256='8' * 64))
        self.assert_fails('control_binding', lambda fx: fx.runs['overlay']['meta']['control'].update(clean_counterpart='nope'))
        # (b) the fault must fire at its declared boundary, and not earlier
        self.assert_fails('control_binding', lambda fx: fx.runs['overlay']['meta']['control'].update(
            fires_at=[dict(case=PPW, step=0)]))
        def earlier(fx):fx.runs['overlay']['anchors'].append(anchor(PPW, 0, name='S-PP.effective', status='fail', d=9, w=9, p=9, expected=8))
        self.assert_fails('control_binding', earlier)
        # (c) no engine divergence before the boundary
        def diverged(fx):
            for x in fx.runs['nseat']['rows']:
                if x['step'] == 0:x['engine_state_sha256'] = '7' * 64
        self.assert_fails('control_binding', diverged)
        def no_digest(fx):
            for x in fx.runs['overlay']['rows']:x['engine_state_sha256'] = None
        self.assert_fails('control_binding', no_digest)

    GUARD_CASE = 'a2_witnesses/guard/PRESSURE_FOE_HOLDER_PRESSURE/base'

    def run_guard(self, mutate=lambda fx, g, t, sc: None):
        """The clean run holds a D-compared S-PP anchor in the directed witness PRESSURE_FOE_HOLDER_PRESSURE at step 1."""
        guard = {'combinations': [dict(branch='PRESSURE_FOE_HOLDER', context='pressure', status='supported'),
                                  dict(branch='PRESSURE_FOE_HOLDER', context='plain', status='absent')]}
        table = {'schema': 's', 'branches': [dict(name='PRESSURE_FOE_HOLDER', contexts=['pressure', 'plain'],
                                                  templates=['PRESSURE_FOE_HOLDER_PRESSURE', 'PRESSURE_FOE_HOLDER_PLAIN'],
                                                  consequence={'role': 'OURS', 'move': None})]}
        scen = {'PRESSURE_FOE_HOLDER_PRESSURE': {'a2_guard': dict(branch='PRESSURE_FOE_HOLDER', context='pressure',
                                                                   firing_step=1, side=0, physical=0, move='rest')},
                # The legal owner-stream scenario (the witness a2_slp_x) tagged with the same key.
                '__legal__': [dict(branch='PRESSURE_FOE_HOLDER', context='pressure', firing_step=1, side=0, physical=0, move='rest')]}
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(d)
            fx.runs['clean']['anchors'].append(anchor(WIT, 1, name='S-PP.effective', key='move:rest', expected=4,
                                                      d=4, w=4, p=4, observer=0))
            mutate(fx, guard, table, scen)
            args = fx.write()
            g = Path(d) / 'guard_scenarios';g.mkdir()
            ptr = scen.pop('__pointer__', None)
            extra = legal_setup(d, scen.pop('__legal__'), scen.pop('__receipt__', lambda r: None),
                                **({} if ptr is None else {'pointer': ptr}))
            for n, doc in scen.items():(g / f'{n}.json').write_text(json.dumps(doc))
            (Path(d) / 'guard.json').write_text(json.dumps(guard));(Path(d) / 'branches.json').write_text(json.dumps(table))
            out = Path(d) / 'v.json';err = io.StringIO()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                rc = ev.main(args + ['--guard', str(Path(d) / 'guard.json'), '--guard-branches', str(Path(d) / 'branches.json'),
                                     '--guard-scenarios', str(g), *extra, '--out', str(out)])
            return rc, err.getvalue(), json.loads(out.read_text()) if out.exists() else None

    def test_guard_coverage(self):
        rc, err, v = self.run_guard()
        self.assertEqual(rc, 0, (err, v and v['failures']));self.assertEqual(v['counts'].get('guard.covered'), 1)
        def at(**kw):
            def m(fx, g, t, sc):fx.runs['clean']['anchors'][-1].update(kw)
            return m
        for name, m in (('before the firing step', at(step=0)), ('another member', at(physical=1)),
                        ('another move', at(key='move:tackle')), ('no D value', at(D=None)), ('no W value', at(W=None)),
                        ('P differs from the simulator', at(P=5, status='fail')),
                        ('excluded', at(status='excluded')), ('not S-PP', at(anchor='S-SLEEP.raw')),
                        ("the foe's view, not ours", at(observer=1))):
            with self.subTest(name):
                rc, err, _ = self.run_guard(m)
                self.assertEqual(rc, 2);self.assertIn('REFUSE_ANCHOR_GAP PRESSURE_FOE_HOLDER/pressure', err)
        def custom_run(fx, g, t, sc):fx.runs['clean']['meta']['pw_skipped_cells'] = []   # never production evidence
        rc, err, _ = self.run_guard(custom_run);self.assertEqual(rc, 2);self.assertIn('REFUSE_ANCHOR_GAP', err)
        def incomplete(fx, g, t, sc):fx.runs['clean']['meta']['consumed_check'] = consumed(complete=False)
        rc, err, _ = self.run_guard(incomplete);self.assertEqual(rc, 2);self.assertIn('REFUSE_ANCHOR_GAP', err)
        def extra_tag(fx, g, t, sc):sc['__legal__'].append(dict(sc['__legal__'][0], firing_step=2))   # a tag nothing verifies
        rc, err, v = self.run_guard(extra_tag);self.assertEqual(rc, 1);self.assertIn('guard_tags', {f['check'] for f in v['failures']})
        for name, m, want in (
                ('checker', lambda r: r.update(checker_sha256='cd' * 32), 'names checker abababab'),
                ('node', lambda r: r.update(node_sha256='e' * 64), 'registered Node'),
                ('set root', lambda r: r.update(set_root='/elsewhere'), 'registered dex root'),
                ('member', lambda r: r['scenarios'][0]['members'][0].update(matches=['v2']), 'exact'),
                ('file changed', lambda r: r['scenarios'][0].update(scenario_digest='0' * 64), '0 receipt entries')):
            with self.subTest(name):
                rc, err, _ = self.run_guard(lambda fx, g, t, sc, m=m: sc.update(__receipt__=m))
                self.assertEqual(rc, 2);self.assertIn('REFUSE_LEGALITY_RECEIPT', err);self.assertIn(want, err)
        rc, err, _ = self.run_guard(lambda fx, g, t, sc: sc.update(__pointer__='held receipt x (tree y), checker 99999999'))
        self.assertEqual(rc, 2);self.assertIn('names checker 99999999', err)
        rc, err, _ = self.run_guard(lambda fx, g, t, sc: sc.update(__pointer__='runs/held/x/receipt.json'))
        self.assertEqual(rc, 2);self.assertIn('does not name a checker', err)
        def twice(fx, g, t, sc):sc['__receipt__'] = lambda r: r['scenarios'].append(dict(r['scenarios'][0]))
        rc, err, _ = self.run_guard(twice);self.assertEqual(rc, 2);self.assertIn('2 receipt entries', err)
        def case_ok(fx, g, t, sc):sc['__legal__'][0]['case_id'] = 'base'
        rc, err, v = self.run_guard(case_ok);self.assertEqual(rc, 0, err)
        def case_other(fx, g, t, sc):sc['__legal__'][0]['case_id'] = 'other'
        rc, err, _ = self.run_guard(case_other);self.assertEqual(rc, 2);self.assertIn('which no run holds', err)
        # The recording-shape test: the paying member requested as the active member after the firing step is not shaped.
        def requested_active(fx, g, t, sc, wait=False):
            sc['__legal__'][0]['firing_step'] = 0
            req = {'wait': True} if wait else {'active': [{}], 'side': {'pokemon': [{'details': 'Snorlax, L80', 'active': True}]}}
            for b in fx.runs['clean']['boundaries']:
                if b['case'] == WIT:b.update(requests=[req, None], physical_species=[['snorlax', '', '', '', '', ''], [''] * 6])
        rc, err, v = self.run_guard(requested_active)
        self.assertEqual(rc, 2);self.assertIn('REFUSE_ANCHOR_GAP', err)
        def at_firing_step(fx, g, t, sc):                                         # inclusive at firing_step
            requested_active(fx, g, t, sc);sc['__legal__'][0]['firing_step'] = 1
        rc, err, v = self.run_guard(at_firing_step)
        self.assertEqual(rc, 2);self.assertIn('REFUSE_ANCHOR_GAP', err)
        rc, err, v = self.run_guard(lambda fx, g, t, sc: requested_active(fx, g, t, sc, wait=True))
        self.assertEqual(rc, 0, err);self.assertEqual(v['counts'].get('guard.tags.shaped'), 1)   # a wait request: shaped
        def both(fx, g, t, sc):
            # Active-requested at step 0 only: a tag firing at 0 is non-shaped, one firing at 1 (inclusive) is shaped.
            requested_active(fx, g, t, sc);sc['__legal__'].append(dict(sc['__legal__'][0], firing_step=1))
            for b in fx.runs['clean']['boundaries']:
                if b['case'] == WIT and b['step'] >= 1:b['requests'] = [{'wait': True}, None]
        rc, err, v = self.run_guard(both)
        self.assertEqual(rc, 0, err)                                              # one shaped tag covers; the other is reported
        self.assertEqual(v['counts'].get('guard.tags.non_shaped'), 1);self.assertIn('requested active member', json.dumps(v['counts']['guard.non_shaped']))
        def stray_tag(fx, g, t, sc):sc['__legal__'].append(dict(sc['__legal__'][0], branch='NOPE'))
        rc, err, _ = self.run_guard(stray_tag);self.assertEqual(rc, 2);self.assertIn('not in the table', err)
        def any_member(fx, g, t, sc):
            sc['__legal__'][0].update(side=None, physical=None, move=None)
            fx.runs['clean']['anchors'][-1].update(physical=3, key='move:tackle')
        rc, err, v = self.run_guard(any_member)
        self.assertEqual(rc, 0, err)                                         # nothing named: any member and slot
        def refused(fx, g, t, sc):g['combinations'][0]['status'] = 'refused'
        rc, err, _ = self.run_guard(refused);self.assertEqual(rc, 2);self.assertIn("status 'refused'", err)
        def wrong_suffix(fx, g, t, sc):sc['PRESSURE_FOE_HOLDER_PRESSURE']['a2_guard']['context'] = 'plain'
        rc, err, _ = self.run_guard(wrong_suffix);self.assertEqual(rc, 2);self.assertIn('suffix', err)
        def fixed_move(fx, g, t, sc):t['branches'][0]['consequence']['move'] = 'tackle'
        rc, err, _ = self.run_guard(fixed_move);self.assertEqual(rc, 2);self.assertIn('consequence move', err)
        def unknown(fx, g, t, sc):g['combinations'][0]['branch'] = 'NOPE'
        rc, err, _ = self.run_guard(unknown);self.assertEqual(rc, 2);self.assertIn("not exactly the table's", err)
        def dropped(fx, g, t, sc):g['combinations'].pop()
        rc, err, _ = self.run_guard(dropped);self.assertEqual(rc, 2);self.assertIn("not exactly the table's", err)
        def sub_branch(fx, g, t, sc):                                         # any context string the table lists
            t['branches'].append(dict(name='INTERRUPT/BURN', contexts=['burn'], templates=['INTERRUPT_BURN'],
                                      consequence={'role': 'OURS', 'move': None}))
            g['combinations'].append(dict(branch='INTERRUPT/BURN', context='burn', status='absent'))
        rc, err, v = self.run_guard(sub_branch);self.assertEqual(rc, 0, err)
        self.assertEqual(ev.scenario_of(self.GUARD_CASE), 'PRESSURE_FOE_HOLDER_PRESSURE')

    def guard_run(self, fx, d=4, w=9, edits=(3, 0)):
        r = fx.witness_run('guard', 'guard_d_only', None, [self.GUARD_CASE], case=self.GUARD_CASE)
        r['anchors'] = [anchor(self.GUARD_CASE, 1, name='S-PP.effective', key='move:rest', status='fail', d=d, w=w, p=None, expected=4, observer=0)]
        for x in r['rows']:
            if x['class'] == 'COMPARED' and x['step'] == 1 and x['seat'] == 1:x['class'] = 'W_REFUSED'   # W does not run here
        r['meta'].update(state_edit_checks=edits[0], state_edit_failures=edits[1],
                         first_activation={'D|7:numeric:3': [self.GUARD_CASE, 1], 'W|7:numeric:3': [self.GUARD_CASE, 1]})
        fx.runs['guard'] = r

    def test_guard_d_only_runs(self):
        rc, v, err = self.run_eval(lambda fx: self.guard_run(fx))
        self.assertEqual(rc, 0, (err, v and v['failures']))
        self.assertEqual(v['counts'].get('anchor_d_only.S-PP.effective.ok'), 4)   # the guard anchor (side 0, own view) plus one revealed-move anchor per boundary
        base = self.run_eval(lambda fx: None)[1]['counts']
        for k in ('anchor.S-PP.effective.fail', 'anchor.S-PP.effective.ok'):   # W's wrong value is neither compared nor counted
            self.assertEqual(v['counts'].get(k), base.get(k), k)
        self.assert_fails('anchors', lambda fx: self.guard_run(fx, d=5))   # D is judged
        self.assert_refuses(lambda fx: self.guard_run(fx, edits=(3, 1)), 'state_edit')
        self.assert_refuses(lambda fx: self.guard_run(fx, edits=(0, 0)), 'state_edit')
        # R1-reduced: a D-only guard run alone never closes a gap (W and P are not compared there)
        def anchored(fx, g, t, sc):
            self.guard_run(fx);fx.runs['clean']['anchors'].pop()
        rc, err, v = self.run_guard(anchored)
        self.assertEqual(rc, 2);self.assertIn('REFUSE_ANCHOR_GAP', err)

    def test_node_identity(self):
        def q(fx, **kw):fx.runs['clean']['meta'].update(qualifying=True, **kw)
        self.assert_refuses(lambda fx: q(fx, node_sha256='e' * 64), 'REFUSE_NODE_IDENTITY')
        self.assert_fails('trial_deviation', lambda fx: fx.runs['clean']['meta'].update(node_sha256='e' * 64))   # TRIAL
        self.assert_refuses(lambda fx: q(fx, node_version='v20.0.0'), 'REFUSE_NODE_IDENTITY')
        self.assert_refuses(lambda fx: q(fx, node_path='node'), 'REFUSE_NODE_IDENTITY')
        self.assert_refuses(lambda fx: (q(fx), fx.runs['clean']['meta'].pop('arch')), 'REFUSE_NODE_IDENTITY')
        self.assert_refuses(lambda fx: q(fx, arch='arm64'), 'REFUSE_NODE_IDENTITY')   # an x86 binary
        def arm(fx):
            fx.runs['clean']['meta'].update(arch='arm64', node_sha256='d' * 64)
            fx.runs['clean']['meta']['dex_root']['node_sha256'] = 'd' * 64
        rc, v, err = self.run_eval(arm)
        self.assertEqual(rc, 0, (err, v and v['failures']))
        saved = ev.REGISTERED_REGISTRATION_SHA256;ev.REGISTERED_REGISTRATION_SHA256 = None
        try:
            self.assert_fails('trial_deviation', lambda fx: None)                     # unregistered: a TRIAL deviation
            self.assert_fails('frozen_inputs', lambda fx: q(fx))                      # unregistered on a qualifying run fails
        finally:ev.REGISTERED_REGISTRATION_SHA256 = saved

    def test_dex_root_and_constructed_vocabularies(self):
        def dex(**kw):
            def m(fx):fx.runs['clean']['meta']['dex_root'].update(kw)
            return m
        def q(m):
            def both(fx):fx.runs['clean']['meta']['qualifying'] = True;m(fx)
            return both
        self.assert_refuses(q(dex(compiled_tree_sha256='1' * 64)), 'REFUSE_DEX_ROOT')
        self.assert_refuses(q(dex(head='deadbeef' + '0' * 32)), 'REFUSE_DEX_ROOT')
        def other_path(fx):
            for k in ('dex_root', 'dex_root_configured'):fx.runs['clean']['meta'][k]['path'] = '/srv/other'
            fx.runs['clean']['meta']['node_path'] = fx.runs['clean']['meta']['dex_root']['node_path'] = '/opt/node/bin/node'
        rc, v, err = self.run_eval(q(other_path))                                          # any registered path
        self.assertEqual(rc, 0, (err, v and v['failures']))
        self.assert_refuses(q(dex(path='/srv/other')), 'dex_root_configured')              # consumed != configured
        def wrong_node(fx):
            for k in ('dex_root', 'dex_root_configured'):fx.runs['clean']['meta'][k]['path'] = '/srv/other'
        self.assert_refuses(q(wrong_node), 'not the registered site-b Node')                 # site-b needs its own Node
        self.assert_refuses(q(dex(node_sha256='e' * 64)), 'REFUSE_DEX_ROOT')
        self.assert_fails('trial_deviation', dex(path='/elsewhere'))                         # TRIAL: labelled, continues
        self.assert_refuses(lambda fx: fx.runs['nseat']['meta'].pop('p_constructed'), 'vocabulary_verified')
        self.assert_refuses(lambda fx: fx.runs['clean']['meta'].update(w_constructed={'vocabulary_verified': False}),
                            'vocabulary_verified')
        saved = ev.REGISTERED_REGISTRATION_SHA256;ev.REGISTERED_REGISTRATION_SHA256 = None
        try:self.assert_fails('frozen_inputs', q(lambda fx: None))
        finally:ev.REGISTERED_REGISTRATION_SHA256 = saved
        def vocab(reader, **kw):
            def m(fx):fx.runs['clean']['meta'][reader] = dict(VOCAB, **kw)
            return m
        self.assert_refuses(vocab('w_constructed', vocabulary_sha256='c3' * 32), 'not the registered')
        self.assert_refuses(vocab('p_constructed', vocabulary_aliases_sha256='c3' * 32), 'not the registered')
        self.assert_refuses(vocab('p_constructed', vocabulary_sha256=None), 'vocabulary_sha256')
        self.assert_refuses(vocab('w_constructed', vocabulary_binding={'verdict': 'REFUSE_VOCABULARY_BINDING',
                            'binding_sha256': 'd4' * 32, 'lineage_binding_sha256': 'd4' * 32}), 'REFUSE_VOCABULARY_BINDING')
        self.assert_refuses(vocab('p_constructed', vocabulary_binding={'verdict': 'ok', 'binding_sha256': 'd4' * 32,
                            'lineage_binding_sha256': 'e5' * 32}), 'REFUSE_VOCABULARY_BINDING')
        self.assert_refuses(vocab('p_constructed', vocabulary_binding=None), 'REFUSE_VOCABULARY_BINDING')

    def run_replay(self, mutate=lambda fx, leg: None, receipt_mutate=lambda doc: None):
        """A clean witness run 'online' and its offline replay 'offline', bound by a receipt."""
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(d)
            for name, src in (('online', 'online'), ('offline', 'offline_replay')):
                r = fx.witness_run(name, 'counterpart', 'pp', [PPW], case=PPW)
                for x in r['rows']:
                    x.update(w_obs_sha256='1' * 64, p_obs_sha256='2' * 64, transcript_check='pass',
                             d_row_sha256=hashlib.sha256(f"{x['case']}{x['step']}{x['seat']}".encode()).hexdigest())
                r['meta']['w_p_source'] = src
                fx.runs[name] = r
            leg = dict(run='offline', coordinates_online=6, coordinates_offline=6,
                       conditions={c: 'pass' for c in ev.REPLAY_CONDITIONS},
                       projection=dict(log_vs_online=True, log_vs_streams=True, steps=6),
                       d_row_digests_used_online=sorted({x['d_row_sha256'] for x in fx.runs['online']['rows']}))
            mutate(fx, leg)
            args = fx.write()
            for side, name in (('online', 'online'), ('offline', 'offline')):
                for stem in ('rows', 'facts'):
                    leg[f'{side}_{stem}_sha256'] = hashlib.sha256((Path(d) / name / f'{stem}.jsonl').read_bytes()).hexdigest()
            doc = dict(schema=ev.REPLAY_SCHEMA, head='h', replay_tool_sha256='9' * 64, backends={}, legs=[leg], verdict='PASS')
            receipt_mutate(doc)
            rp = Path(d) / 'replay.json';rp.write_text(json.dumps(doc))
            sha = hashlib.sha256(rp.read_bytes()).hexdigest()
            m = json.loads((Path(d) / 'offline' / 'run.json').read_text());m['replay'] = dict(online_run='online', receipt_sha256=sha)
            (Path(d) / 'offline' / 'run.json').write_text(json.dumps(m))
            out = Path(d) / 'v.json';err = io.StringIO()
            from unittest import mock
            with mock.patch.object(ev, 'REGISTERED_REPLAY_RECEIPT_SHA256', sha), \
                    contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err):
                rc = ev.main(args + ['--replay-receipt', str(rp), '--out', str(out)])
            return rc, err.getvalue(), json.loads(out.read_text()) if out.exists() else None

    def test_replay_equality(self):
        rc, err, v = self.run_replay()
        self.assertEqual(rc, 0, (err, v and v['failures']));self.assertEqual(v['counts'].get('replay_equality.offline'), 6)
        def row(field, value, i=1):
            def m(fx, leg):fx.runs['offline']['rows'][i][field] = value
            return m
        for cond, m in (('(b)', row('w_obs_sha256', '3' * 64)), ('(b)', row('p_obs_sha256', None)),
                        ('(c)', row('class', 'W_REFUSED')), ('(e)', row('transcript_check', None)),
                        ('(f)', row('d_row_sha256', '4' * 64))):
            with self.subTest(cond):
                rc, err, _ = self.run_replay(m);self.assertEqual(rc, 2);self.assertIn(f'REFUSE_REPLAY_EQUALITY offline: {cond}', err)
        rc, err, _ = self.run_replay(lambda fx, leg: fx.runs['offline']['rows'].pop());self.assertIn('(a)', err)
        def facts(fx, leg):fx.runs['offline']['facts'][1]['facts']['W'][0]['observer'] = 9
        rc, err, _ = self.run_replay(facts);self.assertIn('(d)', err)
        rc, err, _ = self.run_replay(lambda fx, leg: leg['projection'].update(steps=5));self.assertIn('(e)', err)
        rc, err, _ = self.run_replay(lambda fx, leg: leg['conditions'].update(c='fail'));self.assertIn('does not pass', err)
        rc, err, _ = self.run_replay(lambda fx, leg: leg.update(d_row_digests_used_online=[]));self.assertIn('d_row_digests_used_online', err)
        rc, err, _ = self.run_replay(lambda fx, leg: leg.update(replay_tool_sha256='8' * 64));self.assertIn('replay tool', err)
        rc, err, _ = self.run_replay(receipt_mutate=lambda doc: doc.update(verdict='FAIL'));self.assertIn('not PASS', err)

    def test_consumed_check(self):
        def q(m):
            def both(fx):fx.runs['clean']['meta']['qualifying'] = True;m(fx)
            return both
        self.assert_refuses(q(lambda fx: fx.runs['clean']['meta'].update(consumed_check=consumed(complete=False))), 'REFUSE_CONSUMED_INCOMPLETE')
        self.assert_refuses(q(lambda fx: fx.runs['clean']['meta'].update(consumed_check=consumed(development_only=True))), 'development_only')
        def short(fx):fx.runs['clean']['meta']['consumed_check']['segments']['bridge']['checked_count'] = 29
        self.assert_refuses(q(short), 'checked 29')
        def owners(fx):fx.runs['clean']['meta']['consumed_check']['segments']['witness']['p_owners_checked'] = 1
        self.assert_refuses(q(owners), 'P owners')
        def no_seg(fx):fx.runs['clean']['meta']['consumed_check']['segments'].pop('bridge')
        self.assert_refuses(q(no_seg), 'no bridge segment')
        self.assert_fails('trial_deviation', lambda fx: fx.runs['clean']['meta'].pop('consumed_check'))   # TRIAL: labelled
        self.assert_refuses(q(lambda fx: fx.runs['clean']['meta'].update(consumed_check='NOT_RUN')), 'NOT_RUN')
        self.assert_refuses(q(lambda fx: fx.runs['clean']['meta'].update(consumed_check=consumed(mode='mixed'))), 'mixed')

    def test_superseded_tree_refuses(self):
        self.assert_refuses(lambda fx: fx.runs['clean']['meta'].update(source_tree='8a494383' + '0' * 32), 'superseded')

    def test_law3_runs_need_the_prior_commit(self):
        self.assert_refuses(lambda fx: fx.runs['clean']['meta'].update(set_posterior_law=3), 'aea3a15f3')
        self.assert_refuses(lambda fx: fx.runs['clean']['meta'].update(set_posterior_law=3, contains_aea3a15f3=False), 'aea3a15f3')
        good = '50831535' + '0' * 56
        from unittest import mock
        with mock.patch.object(ev, 'REGISTERED_LAW_PRIOR_SHA256', good):
            rc, v, err = self.run_eval(lambda fx: fx.runs['clean']['meta'].update(set_posterior_law=3, contains_aea3a15f3=True,
                                                                                 law_prior_consumed_sha256=good))
            self.assertEqual(rc, 0, (err, v and v['failures']))
            self.assert_refuses(lambda fx: fx.runs['clean']['meta'].update(set_posterior_law=3, contains_aea3a15f3=True,
                                                                          law_prior_consumed_sha256='1' * 64), 'law_prior_consumed_sha256')
            self.assert_refuses(lambda fx: fx.runs['clean']['meta'].update(set_posterior_law=3, contains_aea3a15f3=True),
                                'law_prior_consumed_sha256')
            def copies_differ(fx):
                fx.runs['clean']['meta'].update(set_posterior_law=3, contains_aea3a15f3=True, law_prior_consumed_sha256=good)
                fx.runs['clean']['meta']['consumed_check']['segments']['bridge']['items'] = {'prior.w_fold': {'sha256': '2' * 64}}
            self.assert_refuses(copies_differ, "consumed check's own record")
        self.assertEqual(ev.REGISTERED_LAW_PRIOR_SHA256[:8], '50831535')                     # registered (plan 8a3e0dd2)
        self.assert_refuses(lambda fx: fx.runs['clean']['meta'].update(
            set_posterior_law=3, contains_aea3a15f3=True, law_prior_consumed_sha256=good), 'not the registered K1 prior')
        with mock.patch.object(ev, 'REGISTERED_LAW_PRIOR_SHA256', None):
            self.assert_fails('trial_deviation', lambda fx: fx.runs['clean']['meta'].update(
                set_posterior_law=3, contains_aea3a15f3=True, law_prior_consumed_sha256=good))      # unregistered: TRIAL deviation

    def test_revealed_move_pp_semantic_anchor(self):
        def dup(fx):
            for f in fx.runs['clean']['facts']:
                m = f['facts']['W'][1]['opponent'][0];m['moves'] = list(m['moves']) * 2;m['pp_valid_cols'] = [True, True]
        self.assert_fails('revealed_pp', dup)                                    # a duplicate identity
        def extra(fx):
            for f in fx.runs['clean']['facts']:
                m = f['facts']['P'][1]['opponent'][0];m['moves'] = list(m['moves']) + [['tackle', 0]];m['pp_valid_cols'] = [True, True]
        self.assert_fails('revealed_pp', extra)                                  # a valid bucket for an unrevealed move
        def missing(fx):
            for f in fx.runs['clean']['facts']:fx_m = f['facts']['D'][1]['opponent'][0];fx_m['pp_valid_cols'] = [False]
        self.assert_fails('revealed_pp', missing)                                # a revealed move with no valid bucket

    def test_hazard_activation_reported(self):
        rc, v, err = self.run_eval(lambda fx: None)
        self.assertEqual(rc, 0, err);self.assertIn('hazard.clean.W.nonzero_117', v['counts'])
        self.assert_fails('hazard_activation', lambda fx: fx.runs['clean']['meta'].update(hazard_activation={'D': {}}))
        def short(fx):fx.runs['clean']['meta']['hazard_activation'] = dict({x: dict(compared=1, nonzero_117=0, nonzero_118=0) for x in 'DWP'},
                                                                         discriminating=dict(decisions=1, dw_differences=0))
        self.assert_fails('hazard_activation', short)
        self.assertIn('hazard.discriminating_decisions_total', v['counts'])
        def differs(fx):
            fx.write_hook = None
            n = sum(1 for x in fx.runs['clean']['rows'] if x['class'] == 'COMPARED')
            fx.runs['clean']['meta']['hazard_activation'] = dict({x: dict(compared=n, nonzero_117=0, nonzero_118=0) for x in 'DWP'},
                                                                discriminating=dict(decisions=2, dw_differences=1))
        self.assert_fails('hazard_activation', differs)
        def none_qualifying(fx):
            n = sum(1 for x in fx.runs['clean']['rows'] if x['class'] == 'COMPARED')
            fx.runs['clean']['meta'].update(qualifying=True, hazard_activation=dict(
                {x: dict(compared=n, nonzero_117=0, nonzero_118=0) for x in 'DWP'}, discriminating=dict(decisions=0, dw_differences=0)))
        rc, v2, err = self.run_eval(none_qualifying)
        self.assertIn('no hazard-discriminating decision', json.dumps(v2 and v2['failures']) + err)

    def test_qualifying_bridge_replays_exactly_the_roster_subset(self):
        def q(fx):fx.runs['clean']['meta']['qualifying'] = True
        rc, v, err = self.run_eval(q);self.assertNotIn('REFUSE_ROSTER_ADDRESSES', err)
        self.assertEqual(v['counts'].get('roster.bridge_pairs'), 4000)
        self.assert_refuses(lambda fx: (q(fx), fx.bridge_rest.pop()), 'REFUSE_ROSTER_ADDRESSES')       # a pair missing
        self.assert_refuses(lambda fx: (q(fx), fx.bridge_rest.append(dict(fx.bridge_rest[0], pair=40001))), 'REFUSE_ROSTER_ADDRESSES')

    def test_witnessed_roster_required_for_qualifying(self):
        with tempfile.TemporaryDirectory() as d:
            fx = Fixture(d);fx.runs['clean']['meta']['qualifying'] = True;args = fx.write()
            i = args.index('--witnessed-roster');del args[i:i + 2]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(ev.main(args), 2)
        self.assertEqual(ev.bare_reason('feed: ValueError: JAX public fold refused boundary'), 'JAX public fold refused boundary')

    def test_p_lawdependent_cells(self):
        # The registered 51-cell list (law 3 only); law-off stays fully gated, WAKE_KNOWN (26) stays gated.
        doc = {'schema': ev.P_LAWDEP_CELLS_SCHEMA, 'recipe': 'sm_law3', 'count': 51, 'cells': [
            {'role': 'opponent', 'kind': 'numeric', 'columns': [43, 47]},
            {'role': 'opponent', 'kind': 'numeric', 'columns': [54, 55]},
            {'role': 'opponent', 'kind': 'numeric', 'columns': [57, 62]},
            {'role': 'opponent', 'kind': 'numeric', 'columns': [63, 71]},
            {'role': 'opponent', 'kind': 'numeric', 'columns': [79, 87]},
            {'role': 'opponent', 'kind': 'categorical', 'columns': [9, 15]},
            {'role': 'opponent', 'kind': 'categorical', 'columns': [17, 29]},
        ]}
        cells = sorted(ev.expand_lawdep_cells(doc))
        self.assertEqual(len(cells), 51)
        self.assertNotIn('opponent:numeric:26', cells)
        self.assertNotIn('opponent:numeric:120', cells)
        raw = json.dumps(doc);sha = hashlib.sha256(raw.encode()).hexdigest()
        from unittest import mock
        # Wrong sha (e.g. an older 44-cell candidate) refuses.
        rc, _ = self.run_extra(lambda fx: None, {'--p-lawdependent-cells': ('lawdep.json', raw)})
        self.assertEqual(rc, 2)
        prior = ev.REGISTERED_LAW_PRIOR_SHA256
        with mock.patch.object(ev, 'REGISTERED_P_LAWDEP_CELLS_SHA256', sha):
            # Law-3 run with the exact registered 51 cells passes.
            rc, v = self.run_extra(lambda fx: fx.runs['clean']['meta'].update(
                set_posterior_law=3, contains_aea3a15f3=True, law_prior_consumed_sha256=prior,
                pw_law_skipped_cells=cells), {'--p-lawdependent-cells': ('lawdep.json', raw)})
            self.assertEqual(rc, 0, v and v['failures'])
            self.assertEqual(v['counts']['lawdep_cells.clean'], 51)
            # Law-off run attempting any exclusion fails (stays fully gated).
            rc, v = self.run_extra(lambda fx: fx.runs['clean']['meta'].update(pw_law_skipped_cells=cells),
                                   {'--p-lawdependent-cells': ('lawdep.json', raw)})
            self.assertEqual(rc, 1);self.assertIn('lawdep_cells', {x['check'] for x in v['failures']})
            # Law-off run with pw_law_skip_applied on a row also fails.
            rc, v = self.run_extra(lambda fx: fx.runs['clean']['rows'][0].update(pw_law_skip_applied=True),
                                   {'--p-lawdependent-cells': ('lawdep.json', raw)})
            self.assertEqual(rc, 1);self.assertIn('lawdep_cells', {x['check'] for x in v['failures']})
            # WAKE_KNOWN (26) excluded on a law-3 run fails.
            rc, v = self.run_extra(lambda fx: fx.runs['clean']['meta'].update(
                set_posterior_law=3, contains_aea3a15f3=True, law_prior_consumed_sha256=prior,
                pw_law_skipped_cells=sorted(cells + ['opponent:numeric:26'])),
                {'--p-lawdependent-cells': ('lawdep.json', raw)})
            self.assertEqual(rc, 1);self.assertIn('lawdep_cells', {x['check'] for x in v['failures']})
            # Missing --p-lawdependent-cells when a law-3 run skips cells refuses.
            self.assert_refuses(lambda fx: fx.runs['clean']['meta'].update(
                set_posterior_law=3, contains_aea3a15f3=True, law_prior_consumed_sha256=prior,
                pw_law_skipped_cells=cells), '--p-lawdependent-cells')

    def test_device_execution_mode(self):
        self.assert_fails('execution', lambda fx: fx.runs['clean']['meta'].update(d_execution='eager_cpu'))
        self.assert_fails('execution', lambda fx: fx.runs['nseat']['meta'].pop('d_execution'))
        self.assert_fails('execution', lambda fx: fx.runs['clean']['meta'].pop('lowering_id'))
        def crosscheck(fx, inputs='2' * 64):
            r = fx.witness_run(ev.EAGER_CROSSCHECK, 'counterpart', 'pp', [PPW], case=PPW)
            r['meta'].update(d_execution='eager_cpu', control=dict(clean_counterpart='overlay-clean', inputs_sha256=inputs))
            fx.runs[ev.EAGER_CROSSCHECK] = r
        rc, v, err = self.run_eval(crosscheck)
        self.assertEqual(rc, 0, (err, v and v['failures']))
        self.assert_fails('execution', lambda fx: crosscheck(fx, inputs='6' * 64))

    def test_refuses_a_before_after_control_without_commits(self):
        def m(fx):
            self.before_after(fx);fx.runs['before']['meta'].pop('extraction_commits')
        self.assert_refuses(m, 'extraction_commits')

    def test_refuses_without_clean_run(self):
        self.assert_refuses(lambda fx: (fx.runs.pop('clean'), fx.runs['companion']['meta'].update(kind='companion')), 'no clean run')

    def test_refuses_missing_file(self):
        with tempfile.TemporaryDirectory() as d:
            args = Fixture(d).write();(Path(d) / 'clean' / 'anchors.jsonl').unlink()
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(ev.main(args), 2)

    def test_a2_bridge_amendment_rosters_and_choice(self):
        # Bound amendment, plan, branch digests, and floor constants.
        self.assertEqual(ev.REGISTERED_A2_BRIDGE_AMENDMENT_SHA256,
                         '69517dee3fe9e7558d3b845aa4967cc1f8a707b5105299845cea8a6bd176c1aa')
        self.assertEqual(ev.A2_BRIDGE_BRANCHES[4000],
                         ('p % 10 == 3', 'dddf936596c285d19c2c59204126c4f297e5dc0efdfb7cfaaf7aacb5f3cac142'))
        self.assertEqual(ev.A2_BRIDGE_BRANCHES[1600],
                         ('p % 50 in {3, 23}', '78f23f401b89bd044d8f5b241ef023879c2ab97f000571c4b7c5a0a63fd1bfcb'))
        self.assertEqual((ev.A2_BRIDGE_FLOOR_VIEWS, ev.A2_BRIDGE_FLOOR_TURN10, ev.A2_BRIDGE_FLOOR_SEAT_SHARE),
                         (250000, 20000, 0.45))
        self.assertIn('58b96dd7d17aa7a81d818fc3035d6835b03c9aaa44becba3c0d5ded75c2c92cf', ev.REGISTERED_PLAN_SHA256)

        from unittest import mock
        p4000 = sorted(ev.a2_bridge_expected_pairs(4000))
        p1600 = sorted(ev.a2_bridge_expected_pairs(1600))
        self.assertEqual((len(p4000), len(p1600)), (4000, 1600))
        self.assertTrue(set(p1600) < set(p4000))
        sha4000 = hashlib.sha256(ev.canonical_bytes([dict(pair=p, **ADDRESS(p)) for p in p4000])).hexdigest()
        sha1600 = hashlib.sha256(ev.canonical_bytes([dict(pair=p, **ADDRESS(p)) for p in p1600])).hexdigest()
        branches = {4000: ('p % 10 == 3', sha4000), 1600: ('p % 50 in {3, 23}', sha1600)}

        def make_bridge_run(fx, pairs_list, *, qualifying=True):
            by_pair = {b['pair']: b for b in fx.bridge + fx.bridge_rest}
            rows, pairs = [], []
            for p in pairs_list:
                b = by_pair[p];last = b['request_steps'];first = ev.first_divergence(b);counts = {}
                for s in range(last + 1):
                    for seat in (0, 1):
                        cls = 'POST_DIVERGENCE' if first is not None and s >= first else ('TERMINAL_BOUNDARY' if s == last else 'COMPARED')
                        rows.append(dict(row('bridge', f'pair:{p}', s, seat, cls=cls), turn=12))
                        counts[cls] = counts.get(cls, 0) + 1
                pairs.append(dict(schema=ev.PAIR_SCHEMA, pair=p, comparison_digest=b['comparison_digest'],
                                  bridge_comparison_digest=b['comparison_digest'], request_steps=last,
                                  game_identity='ok', counts=counts, removed_line_kinds={'debug': 0},
                                  request_law_refused_boundaries=0))
            meta = dict(fx.runs['clean']['meta'], name='a2-bridge', kind='a2_bridge', qualifying=qualifying,
                        witnesses=[], removed_line_kinds={'debug': 0}, request_law_refused_boundaries=0)
            n_cmp = sum(1 for r in rows if r['class'] == 'COMPARED')
            meta['hazard_activation'] = dict({x: dict(compared=n_cmp, nonzero_117=0, nonzero_118=0) for x in 'DWP'},
                                             discriminating=dict(decisions=0, dw_differences=0))
            return dict(meta=meta, rows=rows, pairs=pairs, anchors=[], facts=[], boundaries=[])

        def make_docs(n_pairs, *, rule=None, addr_sha=None, bad_amend=False, bad_parent=False,
                      before_sub=True, roster_sha_override=None):
            r_rule, r_sha = branches[n_pairs]
            if rule is None:rule = r_rule
            if addr_sha is None:addr_sha = r_sha
            amend = '0' * 64 if bad_amend else ev.REGISTERED_A2_BRIDGE_AMENDMENT_SHA256
            roster_doc = {'schema': ev.A2_BRIDGE_ROSTER_SCHEMA, 'amendment_sha256': amend,
                          'parent_roster_sha256': '0' * 64 if bad_parent else ev.REGISTERED_WITNESSED_ROSTER_SHA256,
                          'pairs': n_pairs, 'rule': rule, 'addresses_sha256': addr_sha}
            roster_raw = json.dumps(roster_doc)
            rsha = roster_sha_override or hashlib.sha256(roster_raw.encode()).hexdigest()
            choice_doc = {'schema': ev.A2_BRIDGE_CHOICE_SCHEMA, 'amendment_sha256': amend,
                          'pairs': n_pairs, 'rule': rule, 'addresses_sha256': addr_sha,
                          'a2_roster_sha256': rsha, 'rate_receipt_sha256': '7' * 64,
                          'capacity_read': {'free_gpu_nodes': 8}, 'recorded_before_submission': before_sub}
            return roster_raw, json.dumps(choice_doc)

        def setup(fx, run_pairs, *, drop_state_pair=False):
            fx.runs['clean']['meta']['qualifying'] = True
            for b in fx.bridge_rest:b['request_steps'] = 1
            fx.runs['a2-bridge'] = make_bridge_run(fx, run_pairs)
            if drop_state_pair:fx.bridge_rest.pop()

        with mock.patch.object(ev, 'A2_BRIDGE_BRANCHES', branches), \
             mock.patch.object(ev, 'A2_BRIDGE_FLOOR_VIEWS', 2000), \
             mock.patch.object(ev, 'A2_BRIDGE_FLOOR_TURN10', 1000):
            # 1,600 branch passes end-to-end with state/rebase bridge untouched at 4,000.
            r16, c16 = make_docs(1600)
            rc, v = self.run_extra(lambda fx: setup(fx, p1600),
                                   {'--a2-bridge-roster': ('a2r.json', r16), '--a2-bridge-choice': ('a2c.json', c16)})
            self.assertEqual(rc, 0, v and v['failures'])
            self.assertEqual(v['counts']['roster.bridge_pairs'], 4000)
            self.assertEqual(v['counts']['a2_bridge.chosen_pairs'], 1600)
            self.assertEqual(v['counts']['a2_bridge.rare_event_disclosure'], '1600_less_than_4000')
            self.assertGreater(v['counts']['a2_bridge.excluded_slice_views'], 0)
            # 4,000 branch passes end-to-end.
            r4, c4 = make_docs(4000)
            rc, v = self.run_extra(lambda fx: setup(fx, p4000),
                                   {'--a2-bridge-roster': ('a2r.json', r4), '--a2-bridge-choice': ('a2c.json', c4)})
            self.assertEqual(rc, 0, v and v['failures'])
            self.assertEqual(v['counts']['a2_bridge.chosen_pairs'], 4000)
            self.assertNotIn('a2_bridge.rare_event_disclosure', v['counts'])
            # State/rebase bridge leg untouched at 4,000 even under the 1,600 A2 branch.
            rc, _ = self.run_extra(lambda fx: setup(fx, p1600, drop_state_pair=True),
                                   {'--a2-bridge-roster': ('a2r.json', r16), '--a2-bridge-choice': ('a2c.json', c16)})
            self.assertEqual(rc, 2)
            # Negative control: missing choice record refuses.
            rc, _ = self.run_extra(lambda fx: setup(fx, p1600), {'--a2-bridge-roster': ('a2r.json', r16)})
            self.assertEqual(rc, 2)
            # Negative control: wrong roster (1,600 run against 4,000 choice, and 4,000 run against 1,600 choice).
            rc, _ = self.run_extra(lambda fx: setup(fx, p1600),
                                   {'--a2-bridge-roster': ('a2r.json', r4), '--a2-bridge-choice': ('a2c.json', c4)})
            self.assertEqual(rc, 2)
            rc, _ = self.run_extra(lambda fx: setup(fx, p4000),
                                   {'--a2-bridge-roster': ('a2r.json', r16), '--a2-bridge-choice': ('a2c.json', c16)})
            self.assertEqual(rc, 2)
            # Negative control: withdrawn p%25==3 rule or choice not recorded before submission refuses.
            rb, cb = make_docs(1600, rule='p % 25 == 3')
            rc, _ = self.run_extra(lambda fx: setup(fx, p1600),
                                   {'--a2-bridge-roster': ('a2r.json', rb), '--a2-bridge-choice': ('a2c.json', cb)})
            self.assertEqual(rc, 2)
            rb2, cb2 = make_docs(1600, before_sub=False)
            rc, _ = self.run_extra(lambda fx: setup(fx, p1600),
                                   {'--a2-bridge-roster': ('a2r.json', rb2), '--a2-bridge-choice': ('a2c.json', cb2)})
            self.assertEqual(rc, 2)

    def test_a2_bridge_floors_and_slice_exclusion(self):
        # Test the REAL production floors (250,000 views, 20,000 turn>=10, 45% per seat) and slice/mutant exclusion.
        from types import SimpleNamespace
        from unittest import mock
        p1600 = sorted(ev.a2_bridge_expected_pairs(1600))
        bridge = {p: {'pair': p, 'address': ADDRESS(p)} for p in ev.a2_bridge_expected_pairs(4000)}
        sha1600 = hashlib.sha256(ev.canonical_bytes([dict(pair=p, **ADDRESS(p)) for p in p1600])).hexdigest()
        branches = {4000: ev.A2_BRIDGE_BRANCHES[4000], 1600: ('p % 50 in {3, 23}', sha1600)}
        non_slice = next(p for p in p1600 if p not in set(SLICE))
        slice_p = next(p for p in p1600 if p in set(SLICE))

        def build_rows(n_s0, n_s1, n_t10_s0, n_t10_s1, *, n_slice=0, missing_turn=False):
            r_s0_hi = {'source': 'bridge', 'case': f'pair:{non_slice}', 'step': 1, 'seat': 0, 'class': 'COMPARED', 'turn': 10}
            r_s0_lo = {'source': 'bridge', 'case': f'pair:{non_slice}', 'step': 1, 'seat': 0, 'class': 'COMPARED', 'turn': 5}
            r_s1_hi = {'source': 'bridge', 'case': f'pair:{non_slice}', 'step': 1, 'seat': 1, 'class': 'COMPARED', 'turn': 10}
            r_s1_lo = {'source': 'bridge', 'case': f'pair:{non_slice}', 'step': 1, 'seat': 1, 'class': 'COMPARED', 'turn': 5}
            rows = ([r_s0_hi] * n_t10_s0 + [r_s0_lo] * (n_s0 - n_t10_s0)
                    + [r_s1_hi] * n_t10_s1 + [r_s1_lo] * (n_s1 - n_t10_s1))
            if n_slice:
                rows.extend([{'source': 'bridge', 'case': f'pair:{slice_p}', 'step': 1, 'seat': 0,
                              'class': 'COMPARED', 'turn': 12}] * n_slice)
            if missing_turn:
                rows[0] = {'source': 'bridge', 'case': f'pair:{non_slice}', 'step': 1, 'seat': 0, 'class': 'COMPARED'}
            return rows

        with tempfile.TemporaryDirectory() as d, mock.patch.object(ev, 'A2_BRIDGE_BRANCHES', branches):
            rp, cp = Path(d) / 'r.json', Path(d) / 'c.json'
            r_doc = {'schema': ev.A2_BRIDGE_ROSTER_SCHEMA, 'amendment_sha256': ev.REGISTERED_A2_BRIDGE_AMENDMENT_SHA256,
                     'parent_roster_sha256': ev.REGISTERED_WITNESSED_ROSTER_SHA256,
                     'pairs': 1600, 'rule': 'p % 50 in {3, 23}', 'addresses_sha256': sha1600}
            rp.write_text(json.dumps(r_doc))
            c_doc = {'schema': ev.A2_BRIDGE_CHOICE_SCHEMA, 'amendment_sha256': ev.REGISTERED_A2_BRIDGE_AMENDMENT_SHA256,
                     'pairs': 1600, 'rule': 'p % 50 in {3, 23}', 'addresses_sha256': sha1600,
                     'a2_roster_sha256': hashlib.sha256(rp.read_bytes()).hexdigest(),
                     'rate_receipt_sha256': '7' * 64, 'capacity_read': {'nodes': 8}, 'recorded_before_submission': True}
            cp.write_text(json.dumps(c_doc))
            pairs_list = [{'pair': p} for p in p1600]
            clean_slice = SimpleNamespace(name='clean', meta={'kind': 'clean'}, pairs=[], rows=[
                {'source': 'bridge', 'case': f'pair:{slice_p}', 'step': 1, 'seat': 0, 'class': 'COMPARED', 'turn': 12}] * 5000)
            fault_run = SimpleNamespace(name='fault-pp', meta={'kind': 'fault'}, pairs=[], rows=[
                {'source': 'bridge', 'case': f'pair:{non_slice}', 'step': 1, 'seat': 0, 'class': 'COMPARED', 'turn': 12}] * 5000)

            def check(rows, *, extra_meta=None):
                meta = {'kind': 'a2_bridge'} | (extra_meta or {})
                b_run = SimpleNamespace(name='a2-bridge', meta=meta, pairs=pairs_list, rows=rows)
                v = ev.Verdict()
                ev.check_a2_bridge([clean_slice, fault_run, b_run], SLICE, bridge, str(rp), str(cp), v, {})
                return v

            # Exact floor pass (250,000 views, 20,000 turn>=10, 50%/50% seats).
            v = check(build_rows(125000, 125000, 10000, 10000))
            self.assertEqual((v.counts['a2_bridge.compared_views'], v.counts['a2_bridge.turn_ge_10_views']), (250000, 20000))
            # Negative control: shortfall on compared views (<250,000) refuses.
            with self.assertRaisesRegex(ev.Refuse, 'REFUSE_A2_BRIDGE_FLOOR.*compared views 249999 < 250000'):
                check(build_rows(125000, 124999, 10000, 10000))
            # Negative control: shortfall on turn>=10 (<20,000) refuses.
            with self.assertRaisesRegex(ev.Refuse, 'REFUSE_A2_BRIDGE_FLOOR.*turn>=10 views 19999 < 20000'):
                check(build_rows(125000, 125000, 10000, 9999))
            # Negative control: shortfall on seat 0 share (<45%) refuses.
            with self.assertRaisesRegex(ev.Refuse, 'REFUSE_A2_BRIDGE_FLOOR.*seat 0 share'):
                check(build_rows(112499, 137501, 10000, 10000))
            # Negative control: shortfall on seat 1 share (<45%) refuses.
            with self.assertRaisesRegex(ev.Refuse, 'REFUSE_A2_BRIDGE_FLOOR.*seat 1 share'):
                check(build_rows(137501, 112499, 10000, 10000))
            # Negative control: slice rows (both in a2_bridge on slice_pairs and in clean_slice/fault_run) NEVER rescue a shortfall.
            with self.assertRaisesRegex(ev.Refuse, 'REFUSE_A2_BRIDGE_FLOOR.*compared views 249900 < 250000'):
                check(build_rows(124950, 124950, 10000, 10000, n_slice=2000))
            # Negative control: explicitly marking slice rows counted refuses immediately.
            with self.assertRaisesRegex(ev.Refuse, 'REFUSE_A2_BRIDGE_SLICE_IN_FLOORS'):
                check(build_rows(125000, 125000, 10000, 10000), extra_meta={'include_slice_in_floors': True})
            # Missing integer turn on a COMPARED bridge row refuses.
            with self.assertRaisesRegex(ev.Refuse, 'REFUSE_A2_BRIDGE_FLOOR.*integer turn'):
                check(build_rows(125000, 125000, 10000, 10000, missing_turn=True))

    def test_imports_no_reader(self):
        import ast
        tree = ast.parse((ROOT / 'scripts' / 'evaluate_a2_subset.py').read_text())
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module]
                for n in names:self.assertNotIn(n.split('.')[0], ('gpu_engine', 'pokezero', 'jax', 'numpy'), n)


if __name__ == '__main__':
    unittest.main()
