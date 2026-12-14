"""Debug lines on the owner wire (nightly).

1. The admitted debug literals: the exact set public_annotations admits, recounted from the file.
2. Pin-bound producers: in the pinned simulator tree, the only debug emitters are Battle.debug(), gated by
   debugMode, and Battle.debugError(), which emits unconditionally but has no callers at the pin. The Gen 3 Random
   Battle format does not set debug mode (the witness format, Gen 3 Custom Game, does). Any new caller of
   debugError(), or any other unconditional debug emitter, fails this test.
3. Neutrality (heavy; runs where the simulator roots and Node are present, A2_DEBUG_NEUTRALITY=1): on every witness,
   each reader that consumes the wire builds the same decision inputs with the admitted debug literals present and
   with them removed, except where a registered adjacency rule is the stated cause.
"""
import ast
import json
import os
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]

# public_annotations.classify's admitted debug literals at this commit, with their source lines. A change to the
# admitted set must change this table (and rerun the neutrality check).
ADMITTED = (
    (69, '|debug|move failed because it did nothing'), (69, '|debug|Shield Dust prevent secondary'),
    (74, '|debug|natural status immunity'), (74, '|debug|weather immunity'),
    (75, '|debug|immune to status'), (75, '|debug|doubling secondary chance'),
    (78, '|debug|Success chance: 50%'), (78, '|debug|Sunny Day water suppress'),
    (81, '|debug|Wonder Guard immunity: hiddenpower'), (82, '|debug|Sand Veil - decreasing accuracy'),
    (83, '|debug|Negating (sp)atk boost/penalty.'), (84, '|debug|Torrent boost'),
    (117, '|debug|BP: 20'), (117, '|debug|BP: 70'), (117, '|debug|Negating (sp)def boost/penalty.'),
    (120, '|debug|rain water boost'), (120, '|debug|set status [tox] interrupted'),
    (122, '|debug|before turn callback: mirrorcoat'), (124, '|debug|rain fire suppress'),
    (126, '|debug|artificial status immunity'), (128, '|debug|compoundeyes - enhancing accuracy'),
    (130, '|debug|Wonder Guard immunity: return'), (130, '|debug|Wonder Guard immunity: dragonclaw'),
    (135, '|debug|before turn callback: focuspunch'), (135, '|debug|BP: 40'),
    (139, '|debug|damage event failed'), (139, '|debug|set status [slp] interrupted'),
)


class AdmittedLiteralTests(unittest.TestCase):
    def test_admitted_debug_literals_recounted_from_the_file(self):
        from gpu_engine.a2_debug_neutrality import admitted_debug_literals
        self.assertEqual(admitted_debug_literals(), tuple(sorted(ADMITTED)))
        self.assertEqual(len({text for _, text in ADMITTED}), 27)

    def test_each_admitted_literal_classifies_as_text(self):
        from gpu_engine import public_annotations
        for _, text in ADMITTED:
            self.assertEqual(public_annotations.classify(text), 'text', text)


# The pinned simulator's debug emitters: (file, the emitting line, the required guard on the line before, or None).
PINNED_EMITTERS = {
    'sim/battle.ts': (("this.add('debug', ...activity);", 'if (this.debugMode) {'),
                      ("this.add('debug', activity);", None)),
}
DIST_EMITTERS = {
    'dist/sim/battle.js': (('this.add("debug", ...activity);', 'if (this.debugMode) {'),
                           ('this.add("debug", activity);', None)),
}
SOURCE_DIRS = ('sim', 'data', 'config', 'server', 'lib')
EMIT = re.compile(r"""\.add\(\s*['"`]debug['"`]|['"`]\|debug\|""")
CALL = re.compile(r'\bdebugError\s*\(')
DEFINITION = re.compile(r'^\s*debugError\s*\(\s*activity\b')


def _scan(root, dirs, suffix):
    emitters, calls = [], []
    for name in dirs:
        base = root / name
        if not base.is_dir():
            continue
        for path in sorted(base.rglob('*' + suffix)):
            if 'node_modules' in path.parts:
                continue
            rel = path.relative_to(root).as_posix()
            lines = path.read_text(encoding='utf-8', errors='replace').splitlines()
            for i, line in enumerate(lines):
                if EMIT.search(line):
                    emitters.append((rel, line.strip(), lines[i - 1].strip() if i else ''))
                if CALL.search(line) and not DEFINITION.search(line):
                    calls.append((rel, i + 1, line.strip()))
    return emitters, calls


class PinnedProducerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from tests._showdown_root import engine_showdown_root   # fails closed when the root is missing
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        cls.root = engine_showdown_root()
        head = (cls.root / '.git' / 'HEAD')
        cls.head = head.read_text().strip() if head.is_file() else None
        cls.pin = ENGINE_MECHANICS_REVISION

    def test_tree_is_the_pinned_simulator(self):
        self.assertEqual(self.head, self.pin)

    def _check(self, dirs, suffix, expected):
        emitters, calls = _scan(self.root, dirs, suffix)
        self.assertEqual(calls, [], 'a caller of debugError() appeared in the pinned tree')
        allowed = {(f, line, guard) for f, rows in expected.items() for line, guard in rows}
        found = set()
        for rel, line, previous in emitters:
            match = next(((f, l, g) for f, l, g in allowed if f == rel and l == line), None)
            self.assertIsNotNone(match, 'unregistered debug emitter: %s: %s' % (rel, line))
            if match[2] is not None:
                self.assertEqual(previous, match[2], 'debug emitter lost its debugMode guard: %s' % rel)
            found.add(match)
        self.assertEqual(found, allowed)

    def test_source_has_only_the_gated_emitter_and_an_uncalled_debugError(self):
        self._check(SOURCE_DIRS, '.ts', PINNED_EMITTERS)

    def test_built_tree_has_only_the_gated_emitter_and_an_uncalled_debugError(self):
        self._check(('dist',), '.js', DIST_EMITTERS)

    def test_random_battle_format_does_not_set_debug_mode(self):
        text = (self.root / 'config' / 'formats.ts').read_text(encoding='utf-8')
        def block(name):
            start = text.index('name: "%s"' % name)
            end = text.find('\n\t},', start)
            return text[start:end]
        self.assertNotIn('debug', block('[Gen 3] Random Battle'))
        self.assertIn('debug: true', block('[Gen 3] Custom Game'))


@unittest.skipUnless(os.environ.get('A2_DEBUG_NEUTRALITY') == '1', 'heavy witness run: set A2_DEBUG_NEUTRALITY=1')
class NeutralityTests(unittest.TestCase):
    def test_admitted_debug_literals_are_neutral_on_every_witness(self):
        from gpu_engine import a2_debug_neutrality as n
        report = n.run(shard=os.environ.get('A2_DEBUG_NEUTRALITY_SHARD', '0/1'),
                       out=os.environ.get('HELD_OUT') or os.environ.get('TMPDIR', '/tmp'))
        self.assertGreater(report['compared'], 0)
        self.assertEqual(report['scenario_errors'], [])
        self.assertEqual(report['unexplained'], [], json.dumps(report['unexplained'][:5], sort_keys=True))


if __name__ == '__main__':
    unittest.main()
