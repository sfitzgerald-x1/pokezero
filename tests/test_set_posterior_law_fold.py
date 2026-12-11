"""The host fold of the shared set-posterior law and X1's independent host bound (workstream P, P4)."""
from __future__ import annotations

import dataclasses
from fractions import Fraction
import json
from pathlib import Path
import unittest

from _showdown_root import requires_showdown, showdown_root_str
from pokezero import set_posterior as SP
from pokezero import set_posterior_law as LAW
from pokezero import set_posterior_law_fold as F
from pokezero import set_posterior_reference as R
from pokezero.dex import load_showdown_dex_cached
from pokezero.generator_weights import load_generator_weights
from pokezero.randbat import canonical_gen3_randbat_species_id, load_gen3_randbat_source_cached

FIXTURES = Path(__file__).parent / 'fixtures' / 'set_posterior'
NAMES = sorted(p.stem for p in FIXTURES.glob('*.json'))


class Tolerance(unittest.TestCase):
    def test_bound_grows_with_evidence_and_support(self):
        x = Fraction(1, 3)
        self.assertLess(F.tolerance(x, 0, 2), F.tolerance(x, 5, 2))
        self.assertLess(F.tolerance(x, 0, 2), F.tolerance(x, 0, 64))
        self.assertAlmostEqual(F.tolerance(Fraction(0), 9, 64), 1e-6, delta=1e-12)

    def test_admitted_strikes_count_from_the_last_restart(self):
        view = R.MonView('k', 'K', 3, (True,), (True,), (True,), (0,), False, 0, 'normal', (1.0,), (Fraction(1),), False, '',
                         (), (dict(kind='strike', admitted=True), dict(kind='strike', admitted=True),
                              dict(kind='restart', cause='growth', line=9), dict(kind='strike', admitted=True),
                              dict(kind='strike', reason='ambiguous-band')))
        self.assertEqual(F.admitted_since_restart(view), 1)


@requires_showdown('the host fold needs the pinned gen3 randbats source and dex')
class HostFold(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dex = load_showdown_dex_cached(showdown_root_str())
        cls.src = load_gen3_randbat_source_cached(showdown_root_str())
        cls.prior = R.p1_context_average(cls.src, load_generator_weights(cls.src))

    def fold(self, data, law=3):
        return F.HostFold(source=self.src, dex=self.dex, prior=self.prior, owner=data['owner'], law=law,
                          format_id=data['format_id'])

    def data(self, name):
        return json.loads((FIXTURES / (name + '.json')).read_text())

    def test_state_payload_is_the_reference_law_state(self):
        for name in NAMES:
            with self.subTest(fixture=name):
                data = self.data(name)
                lines = data['request']['lines']
                fold = self.fold(data)
                state = fold.state(lines)
                self.assertEqual(state['schema'], F.SCHEMA)
                self.assertEqual(state['law_sha256'], LAW.law_sha256(law=3, prior_sha256=LAW.prior_sha256(fold.reference.prior),
                                                                      source_binding=self.src.metadata.source_hash))
                self.assertEqual(state['game_sha256'], SP.game_lines_sha256(lines))
                views = R.Reference(source=self.src, dex=self.dex, prior=self.prior, owner=data['owner'],
                                    format_id=data['format_id']).fold(lines)
                self.assertEqual(set(state['rows']), {canonical_gen3_randbat_species_id(v.species) for v in views.values()})
                for view in views.values():
                    row = state['rows'][canonical_gen3_randbat_species_id(view.species)]
                    self.assertEqual(row['support'], list(view.support))
                    self.assertEqual(row['loglik'], list(view.loglik))
                    self.assertEqual(row['weights'], list(view.weights))
                    self.assertEqual((row['conflict'], row['reason'], row['mode']), (view.conflict, view.reason, view.mode))
                    self.assertEqual(len(row['variant_ids']), len(view.support))

    def test_incremental_fold_equals_the_refold_at_every_decision(self):
        for name in NAMES:
            data = self.data(name)
            lines = tuple(data['request']['lines'])
            for law in (2, 3):
                with self.subTest(fixture=name, law=law):
                    fold = self.fold(data, law)
                    reference = R.Reference(source=self.src, dex=self.dex, prior=self.prior, owner=data['owner'], law=law,
                                            format_id=data['format_id'])
                    points = [i for i, line in enumerate(lines) if line.startswith('|request|') and R._is_decision(line)]
                    for d in points + [len(lines) - 1]:
                        got = {k: v.to_payload() for k, v in fold.views(lines[:d + 1]).items()}
                        want = {k: v.to_payload() for k, v in reference.fold(lines[:d + 1]).items()}
                        self.assertEqual(got, want, f'{name} law {law} at {d}')

    def test_a_replaced_history_equals_a_fresh_fold(self):
        """Codex #10 (host): one fold fed history A, then a history B that does not extend A, equals a fresh fold of B
        (no strike counts of A survive)."""
        datas = [self.data(name) for name in NAMES]
        for a in datas:
            for b in datas:
                if a is b or a['owner'] != b['owner']:
                    continue
                with self.subTest(a=a['request']['lines'][0][:40], b=b['request']['lines'][0][:40]):
                    fold = self.fold(b)
                    fold.views(tuple(a['request']['lines']))
                    got = {k: v.to_payload() for k, v in fold.views(tuple(b['request']['lines'])).items()}
                    want = {k: v.to_payload() for k, v in self.fold(b).views(tuple(b['request']['lines'])).items()}
                    self.assertEqual(got, want)

    def test_law_hash_separates_laws(self):
        data = self.data(NAMES[0])
        self.assertNotEqual(self.fold(data, 2).law_sha256, self.fold(data, 3).law_sha256)

    def test_every_fixture_passes_the_host_bound(self):
        checked = 0
        for name in NAMES:
            data = self.data(name)
            for law in (2, 3):
                for key, view in self.fold(data, law).views(data['request']['lines']).items():
                    with self.subTest(fixture=name, law=law, mon=key):
                        result = F.x1_host_bound(view)
                        self.assertTrue(result['support_ok'])
                        self.assertEqual(result['violations'], 0, result)
                        checked += result['checked']
        self.assertGreater(checked, 0)

    def test_bound_catches_a_lane_moved_past_it(self):
        for name in NAMES:
            data = self.data(name)
            for view in self.fold(data).views(data['request']['lines']).values():
                lanes = [v for v, alive in enumerate(view.support) if alive]
                if view.mode != 'normal' or view.floor_binds or len(lanes) < 2:
                    continue
                v = lanes[0]
                moved = list(view.weights)
                moved[v] += 2 * F.tolerance(view.exact[v], F.admitted_since_restart(view), len(lanes))
                self.assertGreater(F.x1_host_bound(dataclasses.replace(view, weights=tuple(moved)))['violations'], 0)
                killed = list(view.weights)
                killed[v] = 0.0
                self.assertFalse(F.x1_host_bound(dataclasses.replace(view, weights=tuple(killed)))['support_ok'])
                return
        self.fail('no multi-lane normal mon in any fixture')


if __name__ == '__main__':
    unittest.main()
