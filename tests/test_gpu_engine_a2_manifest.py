"""The readout manifest helper: validation, registered-writer lookup, unregistered-writer detection and the set-source
cell recomputation. Standard library only; the helper is loaded by path, as the evaluator loads it."""
import copy
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location('a2_manifest_by_path', ROOT / 'gpu_engine' / 'a2_manifest.py')
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)

ITEM_HELD = 70     # a numeric opponent column, written only under the law in this fixture
SHARED = 5


def _document():
    def recipe(law):
        writers, cells = {}, []
        for role in m.TOKENS:
            for kind, width in m.KINDS.items():
                for column in range(width):
                    on = column == SHARED or (role == 'opponent' and kind == 'numeric' and column == ITEM_HELD and law)
                    writers[f'{role}|{kind}|{column}'] = dict(D=on, W=on, P=None if role == 'tail' else on)
        cells.append(dict(role='opponent', kind='numeric', column=ITEM_HELD, names=['ITEM_HELD', 'OPP_ITEMS_REMOVED_CREDIT']))
        cells.append(dict(role='move_lanes', kind='numeric', column=SHARED, names=['LEGAL']))
        cells.append(dict(role='switch_lanes', kind='numeric', column=SHARED, names=['LEGAL']))
        return dict(registered_writers=writers, cells=cells)
    return dict(schema=m.SCHEMA, december_recipe='law', recipes=dict(law=recipe(True), off=recipe(False)), inventory=[
        dict(recipe='law', role='opponent', kind='numeric', columns=[40, 42], reader='W', writers=['a.py:1'],
             set_source_reads=['a.py:2']),
        dict(recipe='law', role='opponent', kind='numeric', columns=[41, 43], reader='P', writers=['b.py:1'],
             set_source_reads=['b.py:9']),
        dict(recipe='law', role='opponent', kind='numeric', columns=[50, 50], reader='D', writers=['c.py:1'],
             set_source_reads=['c.py:3']),
        dict(recipe='law', role='tail', kind='numeric', columns=[0, 3], reader='W', writers=['d.py:1'],
             set_source_reads=['d.py:4']),
        dict(recipe='law', role='actions', kind='categorical', columns=[0, 0], reader='W', writers=['e.py:1'],
             set_source_reads=['e.py:5']),
        dict(recipe='off', role='own', kind='numeric', columns=[1, 1], reader='W', writers=['f.py:1'],
             set_source_reads=['f.py:6']),
        dict(recipe='law', role='field', kind='numeric', columns=[0, 0], reader='W', writers=['g.py:1'])])


class ManifestTests(unittest.TestCase):
    def setUp(self):
        self.document = _document()
        self.manifest = m.Manifest(self.document)

    def test_load_by_path_and_default_recipe(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, 'manifest.json'); path.write_text(json.dumps(self.document))
            loaded = m.load(path)
        self.assertEqual(loaded.recipe, 'law')
        self.assertTrue(loaded.writes('opponent', 'numeric', ITEM_HELD, 'D'))

    def test_recipe_scoped_writer(self):
        for reader in m.READERS:
            self.assertTrue(self.manifest.writes('opponent', 'numeric', 'ITEM_HELD', reader))
            self.assertFalse(self.manifest.writes('opponent', 'numeric', 'ITEM_HELD', reader, recipe='off'))
        self.assertFalse(self.manifest.writes('field', 'numeric', ITEM_HELD, 'W'))

    def test_actions_union_tail_and_tokens(self):
        self.assertTrue(self.manifest.writes('actions', 'numeric', 'LEGAL', 'D'))
        self.assertFalse(self.manifest.writes('tail', 'numeric', SHARED, 'P'))
        self.assertTrue(self.manifest.writes_token(8, 'numeric', ITEM_HELD, 'W'))
        self.assertFalse(self.manifest.writes_token(1, 'numeric', ITEM_HELD, 'W'))
        with self.assertRaises(m.ManifestError):
            self.manifest.writes_token(29, 'numeric', 0, 'D')

    def test_ambiguous_or_unknown_names_refuse(self):
        with self.assertRaises(m.ManifestError):
            self.manifest.writes('own', 'numeric', 'ITEM_HELD', 'D')
        for bad in (('nope', 'numeric', 0, 'D'), ('own', 'numeric', 0, 'X'), ('own', 'numeric', 132, 'D')):
            with self.assertRaises(m.ManifestError):
                self.manifest.writes(*bad)

    def test_violations_report_unregistered_nonzero_cells_only(self):
        numeric = [[0.0] * 132 for _ in range(29)]
        categorical = [[0] * 41 for _ in range(29)]
        numeric[8][ITEM_HELD] = 1.0; numeric[0][SHARED] = 0.5; numeric[3][ITEM_HELD] = 1.0
        categorical[25][7] = 4
        self.assertEqual(self.manifest.violations('D', numeric, categorical),
                         [(3, 'numeric', ITEM_HELD), (25, 'categorical', 7)])
        self.assertEqual(self.manifest.violations('D', numeric, categorical, recipe='off')[:2],
                         [(3, 'numeric', ITEM_HELD), (8, 'numeric', ITEM_HELD)])
        with self.assertRaises(m.ManifestError):
            self.manifest.violations('P', numeric, categorical)

    def test_validation_refuses_incomplete_or_malformed_documents(self):
        broken = copy.deepcopy(self.document); broken['schema'] = 'other'
        cases = [broken]
        broken = copy.deepcopy(self.document); del broken['recipes']['law']['registered_writers']['own|numeric|0']; cases.append(broken)
        broken = copy.deepcopy(self.document); broken['recipes']['law']['registered_writers']['tail|numeric|0']['P'] = True; cases.append(broken)
        broken = copy.deepcopy(self.document); broken['recipes']['law']['registered_writers']['own|numeric|0']['D'] = 1; cases.append(broken)
        broken = copy.deepcopy(self.document); broken['december_recipe'] = 'missing'; cases.append(broken)
        broken = copy.deepcopy(self.document); broken['inventory'][0]['columns'] = [5]; cases.append(broken)
        broken = copy.deepcopy(self.document); broken['inventory'][0]['set_source_reads'] = ['no citation']; cases.append(broken)
        for document in cases:
            with self.assertRaises(m.ManifestError):
                m.Manifest(document)

    def test_setsource_cells_recomputed_from_inventory_rows(self):
        expected = ['actions:categorical:0'] + [f'opponent:numeric:{c}' for c in (40, 41, 42, 43)]
        self.assertEqual(m.p_setsource_cells(self.document), sorted(expected))
        self.assertEqual(m.p_setsource_cells(self.manifest, 'off'), ['own:numeric:1'])

    def test_frozen_setsource_file_must_equal_the_recomputation(self):
        frozen = dict(schema=m.SETSOURCE_SCHEMA, recipe='law', cells=[
            dict(role='opponent', kind='numeric', columns=[40, 43], reads=['a.py:2', 'b.py:9']),
            dict(role='actions', kind='categorical', columns=[0, 0], reads=['e.py:5'])])
        self.assertEqual(len(m.check_setsource_cells(frozen, self.document)), 5)
        for change in ([40, 42], [40, 44]):
            wrong = copy.deepcopy(frozen); wrong['cells'][0]['columns'] = change
            with self.assertRaises(m.ManifestError):
                m.check_setsource_cells(wrong, self.document)
        uncited = copy.deepcopy(frozen); uncited['cells'][1]['reads'] = []
        tail = copy.deepcopy(frozen); tail['cells'][1]['role'] = 'tail'
        for wrong in (uncited, tail, dict(frozen, schema='other')):
            with self.assertRaises(m.ManifestError):
                m.check_setsource_cells(wrong, self.document)

    def test_helper_imports_only_the_standard_library(self):
        source = (ROOT / 'gpu_engine' / 'a2_manifest.py').read_text()
        imports = [line.split()[1] for line in source.splitlines() if line.startswith(('import ', 'from '))]
        self.assertEqual(imports, ['json'])


if __name__ == '__main__':
    unittest.main()
