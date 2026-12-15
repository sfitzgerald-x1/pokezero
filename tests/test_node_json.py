"""Showdown's Node loaders: a timeout or crash retries with long timeouts and then raises; it never substitutes
output (the randbat metadata used to fall back to empty on a 10 s timeout, silently changing the source hash)."""
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from pokezero import node_json, randbat, dex


def timeout(*args, **kwargs):
    raise subprocess.TimeoutExpired(args[0] if args else 'node', kwargs.get('timeout'))


class RunNodeJsonTests(unittest.TestCase):
    def test_timeouts_retry_with_the_declared_timeouts_then_raise(self):
        with mock.patch.object(node_json.subprocess, 'run', side_effect=timeout) as run:
            with self.assertRaises(node_json.NodeScriptError) as caught:
                node_json.run_node_json('x', 'root', what='probe', timeouts=(1.0, 2.0, 3.0))
        self.assertEqual([c.kwargs['timeout'] for c in run.call_args_list], [1.0, 2.0, 3.0])
        self.assertIn('refusing to fall back', str(caught.exception))
        self.assertEqual(str(caught.exception).count('timed out'), 3)

    def test_a_retry_after_a_cold_timeout_returns_the_real_output(self):
        ok = subprocess.CompletedProcess(['node'], 0, stdout='{"moves": {"a": 1}}', stderr='')
        with mock.patch.object(node_json.subprocess, 'run', side_effect=[subprocess.TimeoutExpired('node', 1), ok]) as run:
            self.assertEqual(node_json.run_node_json('x', what='probe', timeouts=(1.0, 2.0)), {'moves': {'a': 1}})
        self.assertEqual(run.call_count, 2)

    def test_crashes_and_bad_output_also_raise(self):
        crash = subprocess.CalledProcessError(1, ['node'], stderr='boom')
        bad = subprocess.CompletedProcess(['node'], 0, stdout='not json', stderr='')
        with mock.patch.object(node_json.subprocess, 'run', side_effect=[crash, bad, OSError('no node')]):
            with self.assertRaises(node_json.NodeScriptError) as caught:
                node_json.run_node_json('x', what='probe', timeouts=(1.0, 1.0, 1.0))
        self.assertIn('exit 1', str(caught.exception))

    def test_default_timeouts_are_long(self):
        self.assertGreaterEqual(min(node_json.NODE_TIMEOUTS_SECONDS), 120)
        self.assertGreaterEqual(len(node_json.NODE_TIMEOUTS_SECONDS), 2)


class ShowdownLoaderTests(unittest.TestCase):
    def built_root(self, directory):
        root = Path(directory)
        (root / 'dist' / 'sim').mkdir(parents=True)
        (root / 'dist' / 'sim' / 'index.js').write_text('')
        return root

    def test_randbat_metadata_raises_instead_of_empty_on_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.built_root(directory)
            with mock.patch.object(node_json.subprocess, 'run', side_effect=timeout) as run:
                with self.assertRaises(node_json.NodeScriptError):
                    randbat._load_showdown_metadata(root)
            self.assertEqual(run.call_count, len(node_json.NODE_TIMEOUTS_SECONDS))

    def test_randbat_metadata_refuses_an_empty_payload(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.built_root(directory)
            empty = subprocess.CompletedProcess(['node'], 0, stdout='{"moves": {}, "species": {}}', stderr='')
            with mock.patch.object(node_json.subprocess, 'run', return_value=empty):
                with self.assertRaises(ValueError):
                    randbat._load_showdown_metadata(root)

    def test_dex_raises_on_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.built_root(directory)
            (root / 'dist' / 'data').mkdir(parents=True)
            for name in ('moves.js', 'pokedex.js', 'typechart.js'):
                (root / 'dist' / 'data' / name).write_text('')
            with mock.patch.object(node_json.subprocess, 'run', side_effect=timeout):
                with self.assertRaises(node_json.NodeScriptError):
                    dex.load_showdown_dex(root)


class NodeExecutableTests(unittest.TestCase):
    """A declared route passes the Node executable it verified; every other caller runs ``node`` from PATH, exactly as
    before."""

    def built_root(self, directory):
        root = Path(directory)
        for name in ('sim/index.js', 'data/moves.js', 'data/pokedex.js'):
            (root / 'dist' / name).parent.mkdir(parents=True, exist_ok=True)
            (root / 'dist' / name).write_text('')
        return root

    def ok(self):
        return subprocess.CompletedProcess(['node'], 0, stdout='{"moves": {}, "species": {}, "typeChart": {}}', stderr='')

    def test_the_default_runs_node_from_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.built_root(directory)
            with mock.patch.object(node_json.subprocess, 'run', return_value=self.ok()) as run:
                node_json.run_node_json('x', 'a', what='probe')
                dex.load_showdown_dex(root)
            self.assertEqual([call.args[0][0] for call in run.call_args_list], ['node', 'node'])
            self.assertEqual(run.call_args_list[0].args[0], ['node', '-e', 'x', 'a'])

    def test_an_explicit_node_executable_is_the_one_that_runs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = self.built_root(directory)
            with mock.patch.object(node_json.subprocess, 'run', return_value=self.ok()) as run:
                node_json.run_node_json('x', 'a', what='probe', node='/declared/node')
                dex.load_showdown_dex(root, node='/declared/node')
            self.assertEqual([call.args[0][0] for call in run.call_args_list], ['/declared/node', '/declared/node'])

    def test_a_node_executable_that_is_not_a_str_is_refused(self):
        with mock.patch.object(node_json.subprocess, 'run', side_effect=AssertionError('Node ran')):
            for value in (None, b'node', Path('/declared/node'), ''):
                with self.subTest(value=value), self.assertRaises(ValueError) as caught:
                    node_json.run_node_json('x', what='probe', node=value)
                self.assertIn('probe: the Node executable is a non-empty str', str(caught.exception))


if __name__ == '__main__':
    unittest.main()
