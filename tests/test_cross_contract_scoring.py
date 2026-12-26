"""Standard library scheduling, CLI and reporting checks."""
import contextlib
import io
import unittest

from gpu_engine import cross_contract_evaluation as cross
from gpu_engine.v2_engine_evaluation import Terminal, schedule


class DiagnosticTests(unittest.TestCase):
    def setUp(self):
        self.cells = schedule([dict(offset=i, seed=9+i, teams=dict(p1='left', p2='right')) for i in range(2)])

    def test_mirrored_cluster_se_and_all_outcomes(self):
        outcomes = [Terminal(9, 0, 3, False, 0), Terminal(9, 1, 4, False, 2),
                    Terminal(10, 0, 250, True, None), Terminal(10, 1, 250, False, 0)]
        stats = cross.summarize(self.cells, outcomes[::-1], 250)
        self.assertEqual(stats, dict(games=4, mirrored_pairs=2, candidate_p1=2, candidate_p2=2,
                                     wins=1, ties=1, losses=1, caps=1, score=.375, paired_cluster_se=.375))
        with self.assertRaisesRegex(ValueError, 'missing'):
            cross.summarize(self.cells, outcomes[:-1], 250)
        with self.assertRaisesRegex(ValueError, 'duplicate'):
            cross.summarize(self.cells, outcomes + outcomes[:1], 250)
        self.assertIsNone(cross.summarize(self.cells[:2], outcomes[:2], 250)['paired_cluster_se'])

    def test_mirrored_physical_results(self):
        games = [Terminal(c.seed, c.seat, 1, False, c.offset) for c in self.cells]
        result = cross.summarize(self.cells, games, 250)
        self.assertEqual((result['score'], result['paired_cluster_se']), (.5, 0.))
        self.assertEqual(cross.summarize(self.cells[::-1], games[::-1], 250), result)

    def test_invalid_schedules_fail_before_loading(self):
        for options in (dict(games=3), dict(games=0), dict(seed=-1), dict(seed=2**32-1, games=4),
                        dict(batch_size=0), dict(max_requests=251), dict(set_source='other'),
                        dict(world='other'), dict(world='december', set_source=cross.APRIL)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                cross.evaluate(candidate='a', opponent='b', **options)

    def test_help_and_options(self):
        with contextlib.redirect_stdout(io.StringIO()) as out, self.assertRaises(SystemExit) as exit_code:
            cross.main(['--help'])
        self.assertEqual(exit_code.exception.code, 0)
        self.assertIn('--conditioning-token', out.getvalue())
        args = cross.parser().parse_args(['--games', '6', '--candidate', 'a', '--opponent', 'b',
                                          '--batch-size', '3', '--seed', '91', '--out', 'receipt.json'])
        self.assertEqual((args.opponent_kind, args.set_source, args.max_requests, args.conditioning_token),
                         ('auto', None, 250, 'UNKNOWN'))
        self.assertEqual(args.world, 'april')
        self.assertEqual((args.games, args.seed, args.batch_size), (6, 91, 3))

    def test_december_cli(self):
        args = cross.parser().parse_args(['--games', '2', '--candidate', 'a', '--out', 'r.json',
                                          '--world', 'december', '--engine-showdown-root', '/dec',
                                          '--conditioning-token', 'gen3-2026-12'])
        self.assertEqual((args.world, str(args.engine_root), args.conditioning_token),
                         ('december', '/dec', 'gen3-2026-12'))
        self.assertEqual(cross.SOURCES[args.world], 'sets-24c80eef')
