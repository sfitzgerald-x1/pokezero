"""depthn_live_server's reply scope and depth-3 flags (gpu_engine.depthn_live_search's module docstring, Reply scope): the
default (tree, or root with --reply-below-root, which refuses tree), --tree-chunk, the AOT static key's scope term (only a
reply model served under tree adds it: root's keys are the keys before the field), --search-depths 3 with --deep-widths, and
what build hands DepthNLiveSearch and header records. Stand-ins only: no model, JAX program or GPU."""
from contextlib import ExitStack, redirect_stderr
import io
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import jax

from gpu_engine import constructor_worlds as cw, depthn_live_search as live
from gpu_engine.depthn_reply_prior import TREE_CHUNK
from scripts import depthn_live_server as S

PINNED = {'JAX_DEFAULT_MATMUL_PRECISION': 'highest'}
BASE = ['--showdown-root', 's', '--node-binary', 'n', '--metadata', 'm', '--expected-metadata-sha256', 'a' * 64, '--vocabulary', 'v',
        '--expected-vocabulary-sha256', 'b' * 64, '--port', '9000', '--warmup-requests', 'w.jsonl', '--champion-archive', 'c.npz',
        '--champion-archive-sha256', 'c' * 64, '--champion-checkpoint-sha256', 'd' * 64, '--tree-commit', 't' * 40]
REPLY = ['--reply-archive', 'r.npz', '--reply-archive-sha256', 'e' * 64, '--reply-checkpoint-sha256', 'f' * 64, '--peer-view-b']
HOSTED = ['--reply-model', 'H', 'h.npz', 'e' * 64, 'f' * 64, '--peer-view-b']


class ServerFlagTests(unittest.TestCase):
    def options(self, extra):
        with patch.dict(os.environ, PINNED):return S.options(BASE + extra)

    def refused(self, extra):
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):self.options(extra)

    def test_scope_flags_and_the_aot_static_term(self):
        self.assertEqual(self.options(REPLY).reply_scope, 'tree');self.assertEqual(self.options([]).reply_scope, 'tree')
        self.assertEqual(self.options(REPLY + ['--reply-scope', 'root']).reply_scope, 'root')
        self.assertEqual(self.options(REPLY + ['--reply-below-root']).reply_scope, 'root')
        self.assertEqual(self.options(REPLY + ['--reply-below-root', '--reply-scope', 'root']).reply_scope, 'root')
        for bad in (REPLY + ['--reply-below-root', '--reply-scope', 'tree'], REPLY + ['--reply-scope', 'leaf'], REPLY + ['--tree-chunk', '0']):
            with self.subTest(bad=bad[-2:]):self.refused(bad)
        self.assertEqual(S.tree_static(self.options(REPLY)), (('reply_scope', 'tree', TREE_CHUNK),))
        self.assertEqual(S.tree_static(self.options(REPLY + ['--tree-chunk', '256'])), (('reply_scope', 'tree', 256),))
        self.assertEqual(S.tree_static(self.options(HOSTED)), (('reply_scope', 'tree', TREE_CHUNK),))
        for root in (REPLY + ['--reply-scope', 'root'], REPLY + ['--reply-below-root'], [], ['--search-depths', '1,2']):
            with self.subTest(root=root):self.assertEqual(S.tree_static(self.options(root)), ())   # the keys before the field

    def test_depth_three_flags(self):
        args = self.options(HOSTED + ['--search-depths', '1,2,3']);self.assertEqual(args.search_depths, (1, 2, 3));self.assertIsNone(args.deep_widths)
        self.assertEqual(self.options(['--search-depths', '2,3', '--deep-widths', '2,4']).deep_widths, (2, 4))
        for bad in (['--deep-widths', '3,3'], ['--search-depths', '2,3', '--deep-widths', '3'], ['--search-depths', '2,3', '--deep-widths', '0,3'],
                    ['--search-depths', '2,4']):
            with self.subTest(bad=bad):self.refused(bad)

    def test_build_refuses_undeclared_parsed_scope_flags_before_loading(self):
        """Real parser + real build_constructor via S.build: undeclared December GPU search is refused before any loader runs."""
        import re
        from gpu_engine import phase_d_protocol_constructor as pc
        from gpu_engine.mechanics_guard import EngineMechanicsMismatch
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION

        pattern = (r'^depthn_live_server\.build_constructor: GPU engine implements '
                   rf'December mechanics revision {re.escape(ENGINE_MECHANICS_REVISION)} only, '
                   r'but received an undeclared mechanics revision')
        cases = (
            ('reply_default_tree', REPLY),
            ('reply_root_chunk_64', REPLY + ['--reply-scope', 'root', '--tree-chunk', '64']),
            ('no_reply', []),
            ('reply_below_root', REPLY + ['--reply-below-root']),
            ('depth_three', ['--search-depths', '1,2,3']),
        )
        for label, extra in cases:
            with self.subTest(case=label):
                args = self.options(extra)
                with (patch.object(S, 'matmul_precision', return_value='highest'),
                      patch.object(jax, 'devices', return_value=[NS(platform='gpu')]),
                      patch.object(pc, 'load_inputs_separated') as mock_inputs,
                      patch.object(S.evaluators, 'load_v2_from_arguments') as mock_v2,
                      patch.object(S.evaluators, 'load_from_arguments') as mock_champ,
                      patch.object(S.evaluators, 'load') as mock_reply):
                    with self.assertRaisesRegex(EngineMechanicsMismatch, pattern):
                        S.build(args)
                    mock_inputs.assert_not_called()
                    mock_v2.assert_not_called()
                    mock_champ.assert_not_called()
                    mock_reply.assert_not_called()

    def test_downstream_wiring_and_header_carry_the_scope_on_stand_ins(self):
        """No operational December GPU search-server build; downstream S.build (:790-854) wiring tested on explicit
        stand-ins at S.build_constructor and cw.live_executor (mechanics guard never patched)."""
        from gpu_engine import depthn_reply_prior as rp
        made = {};pricers = []
        stand_ins = ((S, 'matmul_precision', lambda: 'highest'), (jax, 'devices', lambda: [NS(platform='gpu')]),
                     (S, 'build_constructor', lambda a: NS(catalog='catalog', source='source', metadata='metadata')),
                     (S.evaluators, 'load_from_arguments', lambda a: NS(params='champion', config=NS(heads=8), precision='bfloat16')),
                     (cw, 'live_executor', lambda metadata, catalog: 'executor'),
                     (S.live, 'make_pricers', lambda executor, forward, params, **k: pricers.append(k) or {1: NS(programs={})}),
                     (cw, 'binding', lambda *a: 'binding'), (S.live, 'DepthNLiveSearch', lambda **kw: made.update(kw) or 'search'),
                     (S.evaluators, 'load', lambda path, **kw: NS(params='reply', config=NS(heads=8), precision='bfloat16', meta=dict(extra=dict(view='b')))),
                     (rp, 'ReplyPrior', lambda executor, model, mode, identity: ('reply-prior', model.params)))
        def build(extra):
            made.clear();pricers.clear();args = self.options(extra)
            with ExitStack() as stack:
                for target, name, value in stand_ins:stack.enter_context(patch.object(target, name, side_effect=value))
                S.build(args)
            return args
        args = build(REPLY);self.assertEqual(made['reply_scope'], 'tree');self.assertNotIn('tree_chunk', made)
        search = NS(tree_commit='t', rung='DN2W16', max_requests=1, min_price_seconds=1., session_cap=256, refuse_classes=(), pricer_identity={},
                    tree_chunk=TREE_CHUNK)
        header = S.header(args, search);self.assertEqual((header['reply_scope'], header['tree_chunk']), ('tree', TREE_CHUNK))
        args = build(REPLY + ['--reply-scope', 'root', '--tree-chunk', '64'])
        self.assertEqual((made['reply_scope'], made['tree_chunk']), ('root', 64))
        header = S.header(args, search);self.assertEqual(header['reply_scope'], 'root');self.assertNotIn('tree_chunk', header)
        build([]);self.assertNotIn('reply_scope', made)   # no reply model: built exactly as before
        self.assertNotIn('reply_scope', S.header(self.options([]), search))
        build(REPLY + ['--reply-below-root']);self.assertEqual((made['reply_scope'], made['child_opponent_actor']), ('root', 1))
        build(['--search-depths', '1,2,3']);self.assertEqual(len(pricers), 2)
        self.assertEqual((pricers[1]['depth'], pricers[1]['widths'], pricers[1]['programs']), (live.DEEP, live.DEEP_WIDTHS, {}))
        self.assertEqual(set(made['deep_pricers']), {1});self.assertEqual(made['depths'], (1, 2, 3))

        # A caller that never ran check_scope_arguments (reply_scope None) builds and records root, the rule before the flag.
        def unset(extra):
            built = self.options(extra);built.reply_scope = None;return built
        for extra, child in ((REPLY, None), (REPLY + ['--reply-below-root'], 1)):
            with self.subTest(extra=extra[-1]):
                args = unset(extra);made.clear()
                with ExitStack() as stack:
                    for target, name, value in stand_ins:stack.enter_context(patch.object(target, name, side_effect=value))
                    S.build(args)
                self.assertEqual((made['reply_scope'], made.get('child_opponent_actor')), ('root', child))
                self.assertEqual(S.header(args, search)['reply_scope'], 'root');self.assertEqual(S.tree_static(args), ())

    def test_replay_tools_default_to_the_rules_before_the_flags(self):
        """rr_reprice, the bench and the view-parity capture replay old runs: root reply scope and the archived worlds unless a
        flag names another; --reply-below-root with --reply-scope tree is refused as on the server."""
        from scripts import depthn_live_bench as bench, depthn_opponent_view_parity as parity, depthn_rr_reprice as rr
        replay = ['--showdown-root', 's', '--node-binary', 'n', '--metadata', 'm', '--expected-metadata-sha256', 'x', '--vocabulary', 'v',
                  '--expected-vocabulary-sha256', 'y', '--warmup-requests', 'w.jsonl', '--arm', 'DN2W16', '--rung', 'DN2W16',
                  '--champion-archive', 'a', '--champion-archive-sha256', 'c' * 64, '--champion-checkpoint-sha256', 'd' * 64,
                  '--run-directory', 'r', '--out', 'o', '--cells', '1001']
        reply = ['--reply-archive', 'p.npz', '--reply-archive-sha256', 'e' * 64, '--reply-checkpoint-sha256', 'f' * 64]
        with patch.dict(os.environ, PINNED), patch.object(S.evaluators, 'check_arguments'):
            for extra in ([], reply, reply + ['--reply-below-root']):
                with self.subTest(extra=extra[-1:]):
                    args = rr.options(replay + extra)
                    self.assertEqual((args.reply_scope, args.world_prior), ('root', 'archived'))
            self.assertEqual(rr.options(replay + reply + ['--reply-scope', 'tree', '--world-prior', 'model']).reply_scope, 'tree')
            self.assertEqual(rr.options(replay + ['--world-prior', 'law3']).world_prior, 'law3')
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                rr.options(replay + reply + ['--reply-below-root', '--reply-scope', 'tree'])
            self.assertEqual(bench.parser().get_default('world_prior'), 'archived')
            self.assertEqual(parity.capture_parser().get_default('world_prior'), 'archived')


if __name__ == '__main__':
    unittest.main()
