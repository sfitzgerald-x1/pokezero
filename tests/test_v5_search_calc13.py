"""Search-only calc13 routing and numerical differential against the R2 kernels."""
import argparse
from contextlib import redirect_stderr
import io
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from gpu_engine import champion_evaluator as evaluators
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION


class SearchCalc13Tests(unittest.TestCase):
    def test_archive_flag_and_program_key(self):
        parser = argparse.ArgumentParser()
        evaluators.add_v2_arguments(parser)
        flags = ['--v2-archive', 'actor', '--v2-archive-sha256', 'a' * 64,
                 '--v2-checkpoint-sha256', 'c' * 64, '--v2-label-vocabulary-sha256', 'd' * 64]
        self.assertFalse(evaluators.check_v2_arguments(parser, parser.parse_args(flags)).v2_search_calc13)
        on = parser.parse_args(flags + ['--v2-search-calc13'])
        self.assertTrue(evaluators.check_v2_arguments(parser, on).v2_search_calc13)
        errors = io.StringIO()
        with redirect_stderr(errors), self.assertRaises(SystemExit):
            evaluators.check_v2_arguments(parser, parser.parse_args(['--v2-search-calc13']))
        self.assertIn('--v2-search-calc13 needs --v2-archive', errors.getvalue())

        meta = dict(weights_archive_sha256='a' * 64, checkpoint_sha256='c' * 64, v5_calc={},
                    mechanics_revision=ENGINE_MECHANICS_REVISION)
        base = evaluators.V2ArchiveEvaluator({}, SimpleNamespace(), meta)
        candidate = replace(base, search_calc13=True)
        self.assertEqual(evaluators.describe(base), evaluators.describe(candidate))
        self.assertNotEqual(evaluators.program_suffix(base), evaluators.program_suffix(candidate))
        with self.assertRaisesRegex(ValueError, 'v5 calculator archive'):
            replace(candidate, meta={k: v for k, v in meta.items() if k != 'v5_calc'})

    def test_candidate_computes_features_for_the_routed_actor_and_rows(self):
        from gpu_engine import v2_search_calc13, v5_model
        meta = dict(weights_archive_sha256='a' * 64, checkpoint_sha256='c' * 64, v5_calc={},
                    mechanics_revision=ENGINE_MECHANICS_REVISION)
        base = evaluators.V2ArchiveEvaluator({}, SimpleNamespace(), meta)
        params, inputs = {'routed': object()}, {'view': object()}
        with patch.object(v2_search_calc13, 'features') as features, patch.object(v5_model, 'forward') as forward:
            self.assertIs(base(params, inputs), forward.return_value)
            features.assert_not_called()
            forward.assert_called_once_with(params, inputs, base.config, compute_dtype=base.precision)
            self.assertIs(replace(base, search_calc13=True)(params, inputs), forward.return_value)
            features.assert_called_once_with(params, inputs, base.config)
            forward.assert_called_with(params, inputs, base.config, compute_dtype=base.precision,
                                       calc_features=features.return_value)

    def test_gpu_raw_features_and_overflow(self):
        try:
            import jax
        except ImportError:
            self.skipTest('requires JAX')
        if jax.default_backend() != 'gpu' or jax.config.jax_enable_x64:
            self.skipTest('requires the search GPU configuration')
        from _showdown_root import has_showdown
        if not has_showdown():
            self.skipTest('requires the Showdown fixture')
        from gpu_engine.v2_search_calc13 import SearchCalc13Ops
        from pokezero import damage_calc as dc, v5_calc as calc
        from test_v5_calc_a3 import bitwise_report, corpus, outputs
        cats, nums, ext, classes = corpus(8, 97)
        base_ops = dc.JaxOps()
        tables, class_tables = (dc.device_tables(t, base_ops) for t in (ext, classes))

        def program(ops_type):
            def run(c, x):
                ops = ops_type()
                ops.a3_overflow = ops.xp.zeros((), ops.xp.int32)
                cols = outputs(ops, c, x, tables, class_tables, calc.A3)
                return cols, ops.a3_overflow
            return jax.jit(run)

        base, old_count = program(dc.JaxOps)(cats, nums)
        candidate, new_count = program(SearchCalc13Ops)(cats, nums)
        self.assertEqual(bitwise_report(base, candidate)[0], {})
        self.assertEqual((new_count.shape, new_count.dtype, int(new_count)),
                         (old_count.shape, old_count.dtype, int(old_count)))
