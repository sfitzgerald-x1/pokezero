"""The Encore and Forecast field anchors on the directed witnesses, against the real simulator (nightly).

Each witness case is played through the simulator with the probe's own sets, script and chance tape
(tests/a2_anchor_witness_driver.cjs). At every request boundary the anchor tracker reads the serialized battle and the
requests with no reader attached, so only its own rule self-checks can fail: the public Encore count against the
simulator's encore volatile, the request's enabled moves against the encored move, and the Forecast forme read. This
validates the anchors on the unmutated tree before any reader is compared with them. Also: the species vocabulary the
PRIMARY column encodes with has no Castform forme token, which S-FORECAST.forme's expectation relies on.

A summary (rows per anchor and status, the formes seen, any failing row) goes to $HELD_OUT/a2_anchors_more_witness.json
when HELD_OUT is set.
"""
import fnmatch
import json
import os
import pathlib
import shutil
import subprocess
import sys
import unittest
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
for p in (str(ROOT), str(ROOT / 'tests')):
    if p not in sys.path:
        sys.path.insert(0, p)

from _showdown_root import engine_showdown_root, has_showdown, showdown_root  # noqa: E402
from gpu_engine import a2_anchors_more as more  # noqa: E402
from gpu_engine import a2_records as rec  # noqa: E402
from gpu_engine import effect_probe as probe  # noqa: E402

PROBES = ROOT / 'gpu_engine' / 'effect_probes'
DRIVER = ROOT / 'tests' / 'a2_anchor_witness_driver.cjs'
FAMILIES = {
    'encore': ('pin_n2_encore_*', 'transform_encore_*', 'encore*', 'trick_encore'),
    'forecast': ('pin_n1_forecast_df_*', 'pin_n28_weatherchange_eqspeed_*', 'forecast_*'),
}
NODE = os.environ.get('A_NODE') or shutil.which('node')


def witnesses(family):
    names = sorted(p.stem for p in PROBES.glob('*.json'))
    return sorted({n for pattern in FAMILIES[family] for n in fnmatch.filter(names, pattern)})


class Driver:
    def __init__(self, root):
        self.proc = subprocess.Popen([NODE, str(DRIVER), str(root)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     text=True)

    def ask(self, **cmd):
        self.proc.stdin.write(json.dumps(cmd) + '\n')
        self.proc.stdin.flush()
        reply = json.loads(self.proc.stdout.readline())
        if not reply.get('ok'):
            raise RuntimeError(reply.get('error'))
        return reply

    def close(self):
        self.proc.stdin.close()
        self.proc.wait(timeout=60)


def play(driver, scenario, case, index):
    """Yield (step, reply) at every request boundary: the start, then after each scripted request step."""
    first = probe.step_inputs(scenario, case, 0)[1]['initial_tie']
    out = driver.ask(cmd='start', teams=scenario['teams'], format=scenario['format'], seed=scenario['seed'],
                     initial_tie=first)
    yield 0, out
    last = None
    for step, script in enumerate(scenario['script']):
        if out['ended']:
            return
        pending = out['pending']
        body, aux = probe.step_inputs(scenario, case, step)
        if pending and last is not None:
            body, aux = last[0], dict(last[1], entry_ties=aux['entry_ties'])
        else:
            last = (body, aux)
        tape = dict(schema=probe.TAPE_SCHEMA, nonce=f"{scenario['move']}:{index}:{step}", **body,
                    entry_ties=list(aux['entry_ties']), resuming=bool(pending))
        out = driver.ask(cmd='step', choices=list(script), tape=tape)
        if out['error']:
            raise RuntimeError(f"{scenario['move']} step {step}: {out['error']}")
        yield step + 1, out


def run_family(family, root):
    rows, errors, unresolved, cases = [], [], [], 0
    for name in witnesses(family):
        scenario = probe.load_scenario(PROBES / f'{name}.json')
        driver = Driver(root)
        try:
            for index, case in enumerate(probe.enumerate_cases(scenario)):
                cases += 1
                label = f"{name}/{case['case_id']}"
                tracker = more.MoreAnchorTracker(label, None, readers=())
                physical = None
                try:
                    for step, out in play(driver, scenario, case, index):
                        physical = physical or tuple(tuple(x) for x in out['physical'])
                        unresolved += [(label, step, a['kind']) for a in out['audit']
                                       if a.get('kind') in ('UNRESOLVED', 'INITIAL_RANDOM')]
                        b = rec.Boundary('witness', label, step, out['battle'], tuple(out['requests']), ((), ()),
                                         physical, (False, False), (0, 0), ((), ()), {}, None)
                        rows += tracker.observe(b)
                    rows += tracker.finish()
                except RuntimeError as exc:
                    errors.append(f'{label}: {exc}')
        finally:
            driver.close()
    return dict(cases=cases, rows=rows, errors=errors, unresolved=unresolved)


@unittest.skipUnless(NODE, 'requires node')
class WitnessAnchorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = engine_showdown_root()
        cls.results = {family: run_family(family, root) for family in FAMILIES}
        out = os.environ.get('HELD_OUT')
        if out:
            summary = {}
            for family, res in cls.results.items():
                summary[family] = dict(
                    witnesses=witnesses(family), cases=res['cases'], errors=res['errors'],
                    unresolved=res['unresolved'],
                    rows=dict(Counter(f"{r['anchor']}|{r['key']}|{r['status']}|{r.get('phase', '')}" for r in res['rows'])),
                    cases_with_rows=sorted({r['case'] for r in res['rows'] if r['anchor'] != 'S-ENCORE.elapsed.zero_checked'}),
                    max_elapsed=max([r['expected'] for r in res['rows'] if r['anchor'] == 'S-ENCORE.elapsed'
                                     and r['key'] == 'carry'] or [None], key=lambda x: -1 if x is None else x),
                    formes=sorted({r['sim_forme'] for r in res['rows'] if 'sim_forme' in r}),
                    failing=[r for r in res['rows'] if r['status'] == 'fail'][:50])
            pathlib.Path(out, 'a2_anchors_more_witness.json').write_text(json.dumps(summary, indent=1, sort_keys=True))

    def test_witnesses_play_on_their_authored_tape(self):
        for family, res in self.results.items():
            self.assertGreater(res['cases'], 0, family)
            self.assertEqual(res['errors'], [], family)
            self.assertEqual(res['unresolved'], [], family)

    def test_no_anchor_rule_self_check_fails(self):
        for family, res in self.results.items():
            failing = [r for r in res['rows'] if r['status'] == 'fail']
            self.assertEqual(failing, [], family)

    def test_encore_anchors_fire(self):
        rows = self.results['encore']['rows']
        carry = [r for r in rows if r['anchor'] == 'S-ENCORE.elapsed' and r['key'] == 'carry']
        self.assertTrue(any(r['phase'] == 'running' and r['expected'] >= 2 for r in carry))
        self.assertTrue(any(r['phase'] == 'reset' for r in carry))
        legal = [r for r in rows if r['anchor'] == 'S-ENCORE.legal' and r['key'] == 'request_moves']
        self.assertTrue(any(len(r['expected']) == 1 and not r['lock'] for r in legal))
        self.assertTrue(any(r['lock'] for r in legal))

    def test_forecast_anchors_fire_on_every_forme(self):
        rows = self.results['forecast']['rows']
        formes = {r['sim_forme'] for r in rows if r['anchor'] == 'S-FORECAST.types'}
        self.assertTrue({'castform', 'castformsunny', 'castformrainy'} <= formes, formes)
        for r in rows:
            if r['anchor'] == 'S-FORECAST.types' and r['status'] == 'ok':
                expected = {'castform': 'normal', 'castformsunny': 'fire', 'castformrainy': 'water',
                            'castformsnowy': 'ice'}[r['sim_forme']]
                self.assertEqual(r['expected'], [expected, ''], r)


class FormeVocabularyTests(unittest.TestCase):
    """S-FORECAST.forme expects PRIMARY to hold the BASE species: the species vocabulary has no Castform forme token,
    so the encoder writes species:Castform for every forme (src/pokezero/showdown.py, the PRIMARY write in the
    per-Pokemon token encoder). If a forme token ever enters these vocabularies, the expectation must be revisited."""
    FORMES = ('Castform-Sunny', 'Castform-Rainy', 'Castform-Snowy')

    def check(self, root):
        from pokezero.randbat_vocab import gen3_category_vocabulary
        for kwargs in ({}, {'include_feature_pack_v4': True}, {'include_turn_merged': True}):
            vocabulary = gen3_category_vocabulary(root, **kwargs)
            self.assertTrue(vocabulary.is_enumerated('species:Castform'), kwargs)
            for forme in self.FORMES:
                self.assertFalse(vocabulary.is_enumerated(f'species:{forme}'), (forme, kwargs))

    def test_december_vocabulary_has_no_forme_token(self):
        self.check(engine_showdown_root())

    def test_april_vocabulary_has_no_forme_token(self):
        if not has_showdown():
            self.skipTest('no April checkout')
        self.check(showdown_root())


if __name__ == '__main__':
    unittest.main()
