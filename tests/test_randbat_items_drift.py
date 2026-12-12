"""The pinned random-battle item list is checked against what the generator source can actually assign.

Every case edits a copy of the pinned generator source and goes through the PUBLIC vocabulary builder
(gen3_randbat_category_strings), so the check must be wired into the builder for these tests to pass."""
import os
import shutil
import tempfile
import unittest
from pathlib import Path

from _showdown_root import showdown_root

ROOT = showdown_root()
TEAMS = Path('data') / 'random-battles' / 'gen3' / 'teams.ts'
ANCHOR = "\t\tif (species.id === 'farfetchd') return 'Stick';\n"


def _add(line):
    return lambda text: text.replace(ANCHOR, ANCHOR + line)


# (case, edit of the generator source, expected outcome)
CASES = (
    ('unchanged', lambda text: text, 'accept'),
    ('assignment only in a comment', _add("\t\t// if (species.id === 'snorlax') return 'Chesto Berry';\n"), 'accept'),
    ('block comment mentioning an item', _add("\t\t/* 'Quick Claw' was considered here */\n"), 'accept'),
    ('new real branch', _add("\t\tif (species.id === 'snorlax') return 'Chesto Berry';\n"), 'refuse'),
    ('escaped quote in the name', _add("\t\tif (species.id === 'snorlax') return 'King\\'s Rock';\n"), 'refuse'),
    ('double-quoted name', _add('\t\tif (species.id === "snorlax") return "Chesto Berry";\n'), 'refuse'),
    ('template literal name', _add("\t\tif (species.id === 'snorlax') return `Chesto Berry`;\n"), 'refuse'),
    ('lower-case id', _add("\t\tif (species.id === 'snorlax') return 'chestoberry';\n"), 'refuse'),
    ('new item inside a conditional', _add("\t\tif (species.id === 'snorlax') return moves.has('rest') ? 'Chesto Berry' : 'Leftovers';\n"),
     'refuse'),
    ('dynamic return', _add("\t\tif (species.id === 'snorlax') return this.sample(['Leftovers']);\n"), 'refuse'),
    ('template with a substitution', _add("\t\tif (species.id === 'snorlax') return `${species.name} Berry`;\n"), 'refuse'),
    ('literal that is not an item', _add("\t\tif (species.id === 'snorlax') return 'Not An Item';\n"), 'refuse'),
    ('removal with a lingering reference', lambda text: text.replace(
        "if (species.id === 'marowak') return 'Thick Club';",
        "if (species.id === 'marowak') return 'Leftovers'; // was 'Thick Club'"), 'refuse'),
    ('direct assignment in randomSet', lambda text: text.replace(
        "\t\tlet item = undefined;\n", "\t\tlet item = undefined;\n\t\tif (species.id === 'snorlax') item = 'Chesto Berry';\n"),
     'refuse'),
)


@unittest.skipUnless((ROOT / 'dist' / 'sim' / 'index.js').exists(), f'needs a built Showdown checkout under {ROOT}')
class RandbatItemDriftTests(unittest.TestCase):
    def _root_with(self, tmp, text):
        root = Path(tmp)
        (root / TEAMS).parent.mkdir(parents=True)
        (root / TEAMS).write_text(text, encoding='utf-8')
        shutil.copyfile(ROOT / 'data' / 'random-battles' / 'gen3' / 'sets.json', root / TEAMS.parent / 'sets.json')
        os.symlink(ROOT / 'dist', root / 'dist')
        os.symlink(ROOT / 'node_modules', root / 'node_modules')
        return root

    def test_every_case_through_the_public_builder(self):
        from pokezero.randbat_vocab import gen3_randbat_category_strings
        original = (ROOT / TEAMS).read_text(encoding='utf-8')
        self.assertIn(ANCHOR, original)
        for name, edit, expected in CASES:
            text = edit(original)
            if name != 'unchanged':
                self.assertNotEqual(text, original, name)
            with self.subTest(name), tempfile.TemporaryDirectory() as tmp:
                root = self._root_with(tmp, text)
                if expected == 'refuse':
                    with self.assertRaises(ValueError):
                        gen3_randbat_category_strings(root)
                else:
                    groups = gen3_randbat_category_strings(root)
                    self.assertIn('belief:possible_item:leftovers', groups['belief_item'])

    def test_the_pinned_generator_assigns_exactly_the_pinned_items(self):
        from pokezero.gen3_universe import load_gen3_universe
        from pokezero.randbat_generator_items import generator_items
        universe = load_gen3_universe(ROOT)
        assigned = generator_items(ROOT, {item: universe.names[item] for item in universe.items})
        # Independent expectation, written out: the 13 items of the pinned generator.
        self.assertEqual(assigned, {'choiceband', 'leftovers', 'liechiberry', 'lightball', 'lumberry', 'petayaberry',
                                    'salacberry', 'silkscarf', 'souldew', 'stick', 'thickclub', 'twistedspoon',
                                    'whiteherb'})


class GeneratorItemReaderTests(unittest.TestCase):
    """The reader on small sources; runs without a Showdown checkout."""

    def test_reader(self):
        from pokezero.randbat_generator_items import GeneratorItemsError, generator_item_literals
        source = '''
        class G {
            getItem(a, b) {
                // return 'Commented Out';
                if (a) return 'A\\'s';          /* 'Block Comment' */
                if (b === "x") return (b ? `B` : 'C');
                const re = /'not a string'/g;
                return 'Leftovers';
            }
            randomSet(s) {
                let item = undefined;
                item = this.getItem(1, 2);
                if (s) item = 'D';
                return {item, level: 1};
            }
        }'''
        self.assertEqual(generator_item_literals(source), {"A's", 'B', 'C', 'D', 'Leftovers'})
        for bad in ("return x;", "return 'A' + 'B';", "return `${x}`;"):
            with self.assertRaises(GeneratorItemsError):
                generator_item_literals(source.replace("return 'Leftovers';", bad))
        with self.assertRaises(GeneratorItemsError):
            generator_item_literals(source.replace('getItem(a, b)', 'pickItem(a, b)'))


if __name__ == '__main__':
    unittest.main()
