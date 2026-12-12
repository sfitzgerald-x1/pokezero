"""The offline generator item table: format, the invariant that the pinned vocabulary agrees with what the pinned
generator executes, and that nothing in the package reads the table."""
import copy
import json
import unittest
from pathlib import Path

import gen3_generator_items_table as table_tool
from _showdown_root import showdown_root

ROOT = showdown_root()
REPO = Path(__file__).resolve().parent.parent
PIN = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'
# Independent expectation, written out by hand: the 13 items the pinned generator assigns.
PINNED_ITEMS = ('choiceband', 'leftovers', 'liechiberry', 'lightball', 'lumberry', 'petayaberry', 'salacberry',
                'silkscarf', 'souldew', 'stick', 'thickclub', 'twistedspoon', 'whiteherb')


def _payload():
    return json.loads(table_tool.TABLE_PATH.read_text(encoding='utf-8'))


class TableTests(unittest.TestCase):
    def test_committed_table(self):
        table = table_tool.load_table()
        self.assertEqual(len(table), 21)
        counts = sorted(len(entry['items']) for entry in table.values())
        self.assertEqual(counts, [13] * 18 + [14] * 3)
        for entry in table.values():
            self.assertEqual(entry['contexts'], 16)
            self.assertEqual(entry['species'], 220)
            self.assertEqual(entry['teams_sampled'], 2000)

    def test_pinned_entry_is_the_hand_written_list(self):
        self.assertEqual(table_tool.load_table()[PIN]['items'], PINNED_ITEMS)

    def test_pinned_entry_equals_the_base_vocabulary_item_list(self):
        from pokezero.dex import normalize_id
        from pokezero.randbat_vocab import GEN3_RANDBAT_ITEMS
        change = table_tool.item_set_change(table_tool.load_table()[PIN]['items'],
                                            [normalize_id(i) for i in GEN3_RANDBAT_ITEMS])
        self.assertEqual(change, {'same': True, 'only_in_generator': [], 'only_in_vocabulary': []})

    def test_item_set_change_sees_both_directions(self):
        missing = PINNED_ITEMS[1:]
        self.assertEqual(table_tool.item_set_change(missing, PINNED_ITEMS),
                         {'same': False, 'only_in_generator': [], 'only_in_vocabulary': ['choiceband']})
        extra = tuple(sorted((*PINNED_ITEMS, 'chestoberry')))
        self.assertEqual(table_tool.item_set_change(extra, PINNED_ITEMS),
                         {'same': False, 'only_in_generator': ['chestoberry'], 'only_in_vocabulary': []})
        self.assertFalse(table_tool.item_set_change(('leftovers',), PINNED_ITEMS)['same'])

    def test_malformed_tables_refuse(self):
        good = _payload()
        table_tool.parse_table(good)
        pin = next(i for i, e in enumerate(good['entries']) if e['showdown_commit'] == PIN)

        def broken(**changes):
            payload = copy.deepcopy(good)
            payload['entries'][pin].update(changes)
            return payload

        cases = [broken(showdown_commit='?' * 40), broken(showdown_commit='F' * 40), broken(showdown_commit='a' * 39),
                 broken(items=['leftovers', 7]), broken(items=['Leftovers']), broken(items=['b', 'a']), broken(items=[]),
                 broken(sampled_items=['chestoberry']), broken(method='every-set'), broken(sets_enumerated=0),
                 broken(commit_date='April'), broken(commit_date='2026-02-31')]
        extra_key = copy.deepcopy(good)
        extra_key['entries'][pin]['digest'] = 'x'
        duplicate = copy.deepcopy(good)
        duplicate['entries'].append(copy.deepcopy(good['entries'][pin]))
        wrong_schema = dict(copy.deepcopy(good), schema='other')
        for payload in (*cases, extra_key, duplicate, wrong_schema):
            with self.assertRaises(table_tool.TableError):
                table_tool.parse_table(payload)

    def test_nothing_in_the_package_reads_the_table(self):
        for path in (REPO / 'src').rglob('*.py'):
            text = path.read_text(encoding='utf-8')
            self.assertNotIn('gen3_generator_items', text, path)
            self.assertNotIn('randbat_item_pins', text, path)


@unittest.skipUnless((ROOT / 'dist' / 'sim' / 'index.js').exists(), f'needs a built Showdown checkout under {ROOT}')
class PinnedVocabularyTests(unittest.TestCase):
    def test_pinned_entry_equals_the_vocabulary_item_rows(self):
        from pokezero.randbat_vocab import gen3_category_vocabulary
        vocabulary = gen3_category_vocabulary(ROOT)
        rows = {t[len('belief:possible_item:'):] for t in vocabulary.tokens if t.startswith('belief:possible_item:')}
        self.assertEqual(table_tool.item_set_change(table_tool.load_table()[PIN]['items'], rows)['same'], True)


class OfflineReaderTests(unittest.TestCase):
    """The static reader, an offline cross-check of the table tool; runs without a Showdown checkout."""

    def test_reader(self):
        from gen3_generator_items_reader import GeneratorItemsError, generator_item_literals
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
                s['item'] = 'E';
                return {item, level: 1};
            }
        }'''
        self.assertEqual(generator_item_literals(source), {"A's", 'B', 'C', 'D', 'E', 'Leftovers'})
        for bad in ("return x;", "return 'A' + 'B';", "return `${x}`;"):
            with self.assertRaises(GeneratorItemsError):
                generator_item_literals(source.replace("return 'Leftovers';", bad))
        for bad in ("const q = {...s};", "Object.assign(s, t);", "s.item += 'x';"):
            with self.assertRaises(GeneratorItemsError):
                generator_item_literals(source.replace("let item = undefined;", "let item = undefined; " + bad))


if __name__ == '__main__':
    unittest.main()
