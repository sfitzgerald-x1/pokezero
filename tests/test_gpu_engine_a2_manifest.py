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
BOUND = 90         # an opponent numeric cell whose zero rests on the bound set source
SOURCE = 'c77b19b6990ed2e5'


def _document():
    def recipe(law):
        writers, cells = {}, []
        for role in m.TOKENS:
            for kind, width in m.KINDS.items():
                for column in range(width):
                    on = column == SHARED or (role == 'opponent' and kind == 'numeric' and column == ITEM_HELD and law)
                    writers[f'{role}|{kind}|{column}'] = dict(D=on, W=on, P=None if role == 'tail' else on)
                    if role == 'opponent' and kind == 'numeric' and column == BOUND:
                        writers[f'{role}|{kind}|{column}']['source_hash'] = SOURCE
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
        self.assertEqual(self.manifest.violations('D', numeric, categorical, run_source_hash=SOURCE),
                         [(3, 'numeric', ITEM_HELD), (25, 'categorical', 7)])
        self.assertEqual(self.manifest.violations('D', numeric, categorical, recipe='off', run_source_hash=SOURCE)[:2],
                         [(3, 'numeric', ITEM_HELD), (8, 'numeric', ITEM_HELD)])
        with self.assertRaises(m.ManifestError):
            self.manifest.violations('P', numeric, categorical, run_source_hash=SOURCE)
        with self.assertRaises(m.ManifestError):
            self.manifest.violations('D', numeric, categorical, run_source_hash='')

    def test_source_bound_zeros_bind_only_on_their_source(self):
        numeric = [[0.0] * 132 for _ in range(29)]
        categorical = [[0] * 41 for _ in range(29)]
        numeric[9][BOUND] = 0.25; numeric[9][9] = 1.0
        self.assertEqual(self.manifest.source_bound('opponent', 'numeric', BOUND), SOURCE)
        self.assertIsNone(self.manifest.source_bound('opponent', 'numeric', 9))
        self.assertEqual(self.manifest.violations('W', numeric, categorical, run_source_hash=SOURCE),
                         [(9, 'numeric', 9), (9, 'numeric', BOUND)])
        self.assertEqual(self.manifest.violations('W', numeric, categorical, run_source_hash='0123456789abcdef'),
                         [(9, 'numeric', 9)])

    def test_validation_refuses_incomplete_or_malformed_documents(self):
        broken = copy.deepcopy(self.document); broken['schema'] = 'other'
        cases = [broken]
        broken = copy.deepcopy(self.document); del broken['recipes']['law']['registered_writers']['own|numeric|0']; cases.append(broken)
        broken = copy.deepcopy(self.document); broken['recipes']['law']['registered_writers']['tail|numeric|0']['P'] = True; cases.append(broken)
        broken = copy.deepcopy(self.document); broken['recipes']['law']['registered_writers']['own|numeric|0']['D'] = 1; cases.append(broken)
        broken = copy.deepcopy(self.document); broken['december_recipe'] = 'missing'; cases.append(broken)
        broken = copy.deepcopy(self.document); broken['inventory'][0]['columns'] = [5]; cases.append(broken)
        broken = copy.deepcopy(self.document); broken['inventory'][0]['set_source_reads'] = ['no citation']; cases.append(broken)
        broken = copy.deepcopy(self.document); broken['recipes']['law']['registered_writers']['own|numeric|0']['source_hash'] = 'xyz'; cases.append(broken)
        broken = copy.deepcopy(self.document); broken['recipes']['law']['registered_writers']['own|numeric|0']['extra'] = 1; cases.append(broken)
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

    def _covered(self):
        """Every (cell, reader) pair of both recipes covered exactly once: a planned witness for registered writers,
        a structural zero for the rest (a source-bound zero on BOUND, unreachable for P on the tail)."""
        document = copy.deepcopy(self.document)
        rows = []
        for recipe, entry in document['recipes'].items():
            for key, writers in entry['registered_writers'].items():
                role, kind, column = key.split('|'); column = int(column)
                for reader in m.READERS:
                    row = dict(recipe=recipe, role=role, kind=kind, columns=[column, column], reader=reader, writers=['a.py:1'])
                    if writers[reader]:
                        row['planned_witness'] = ['effect_probes/w/base/4'] if column == ITEM_HELD else [
                            dict(case='effect_probes/w/base', step=0, seat=1)]
                    elif role == 'tail' and reader == 'P':
                        row['evidence'] = dict(kind='unreachable', ref='reader scope: P has no tail tokens')
                    elif role == 'opponent' and kind == 'numeric' and column == BOUND:
                        row['evidence'] = dict(kind='zero', ref='bucket index beyond the bound source maximum')
                        row['source_hash'] = SOURCE
                    else:
                        row['evidence'] = dict(kind='zero', ref='structural not-applicable: no writer of this reader')
                    rows.append(row)
        document['inventory'] = rows
        return document

    def test_row_coverage_shapes_are_validated(self):
        document = self._covered()
        at = next(i for i, r in enumerate(document['inventory']) if r.get('planned_witness'))
        for planned in ([], ['no-step'], ['case/x'], [dict(case='c', step=-1)], [dict(case='c', step=0, seat=2)]):
            broken = copy.deepcopy(document); broken['inventory'][at]['planned_witness'] = planned
            with self.assertRaises(m.ManifestError):
                m.Manifest(broken)
        zero = next(i for i, r in enumerate(document['inventory']) if r.get('evidence'))
        for evidence in (dict(kind='witness', ref='x'), dict(kind='zero'), dict(kind='census', ref='x')):
            broken = copy.deepcopy(document); broken['inventory'][zero]['evidence'] = evidence
            with self.assertRaises(m.ManifestError):
                m.Manifest(broken)
        for change in (dict(default='zero'), dict(source_hash='xyz'), dict(outstanding='')):
            broken = copy.deepcopy(document); broken['inventory'][zero].update(change)
            with self.assertRaises(m.ManifestError):
                m.Manifest(broken)

    def test_freeze_ready_requires_exactly_one_coverage_per_pair(self):
        document = self._covered()
        self.assertTrue(m.check_freeze_ready(document))
        def at(predicate):
            return next(i for i, r in enumerate(document['inventory']) if predicate(r))
        cases = []
        broken = copy.deepcopy(document); broken['inventory'][at(lambda r: r.get('planned_witness'))]['outstanding'] = 'missing'
        cases.append(broken)
        broken = copy.deepcopy(document); del broken['inventory'][at(lambda r: r.get('planned_witness'))]
        cases.append(broken)
        broken = copy.deepcopy(document); row = broken['inventory'][at(lambda r: r.get('planned_witness'))]
        row['evidence'] = dict(kind='zero', ref='x'); cases.append(broken)
        broken = copy.deepcopy(document); row = broken['inventory'][at(lambda r: r.get('planned_witness'))]
        del row['planned_witness']; row['evidence'] = dict(kind='zero', ref='x'); cases.append(broken)
        broken = copy.deepcopy(document); row = broken['inventory'][at(lambda r: r.get('evidence', {}).get('kind') == 'zero'
                                                                         and not r.get('source_hash'))]
        del row['evidence']; row['planned_witness'] = ['w/0']; cases.append(broken)
        broken = copy.deepcopy(document)
        for entry in broken['recipes'].values():
            entry['registered_writers'][f'opponent|numeric|{BOUND}'].pop('source_hash')
        cases.append(broken)
        broken = copy.deepcopy(document); row = broken['inventory'][at(lambda r: r.get('planned_witness'))]
        row['planned_witness'] = [dict(case='a2_witnesses/guard/pp_anchor/base', step=1)]; cases.append(broken)
        for document_case in cases:
            with self.assertRaises(m.ManifestError):
                m.check_freeze_ready(document_case)

    def test_citation_index_from_planned_witnesses(self):
        document = self._covered()
        index = m.citation_index(document)
        self.assertIn(dict(reader='D', role='opponent', token_start=7, token_stop=13, kind='numeric', column=ITEM_HELD,
                           default=0), index['effect_probes/w/base|4'])
        self.assertTrue(all(e['seat'] == 1 for e in index['effect_probes/w/base|0']))
        stored = copy.deepcopy(document); stored['citations'] = index
        m.Manifest(stored)
        stored['citations']['effect_probes/w/base|4'][0]['column'] = 1
        with self.assertRaises(m.ManifestError):
            m.Manifest(stored)

    def test_observed_coverage_is_the_evaluators_post_run_check(self):
        document = self._covered()
        activations = []
        for key, writers in document['recipes']['law']['registered_writers'].items():
            role, kind, column = key.split('|')
            for reader in m.READERS:
                if writers[reader]:
                    activations.append(dict(case='effect_probes/w/base', step=0, reader=reader, token=m.TOKENS[role][0],
                                            kind=kind, column=int(column), seat=1))
        late = m.check_observed_coverage(document, activations)
        self.assertEqual({w[:2] for w in late}, {('effect_probes/w/base', 4)})
        with self.assertRaises(m.ManifestError):
            m.check_observed_coverage(document, activations[1:])
        with self.assertRaises(m.ManifestError):
            m.check_observed_coverage(document, [dict(activations[0], token=40)])

    def test_zero_on_source_registered_cell(self):
        document = self._covered()
        cell = f'opponent|numeric|{SHARED + 1}'
        for entry in document['recipes'].values():
            entry['registered_writers'][cell].update(D=True, W=True, zero_on_source=SOURCE)
        for row in document['inventory']:
            if row['role'] == 'opponent' and row['kind'] == 'numeric' and row['columns'] == [SHARED + 1] * 2 and row['reader'] in 'DW':
                row.pop('evidence', None)
                row['planned_witness'] = [dict(case='effect_probes/literal/base', step=2, seat=0)]
        with self.assertRaises(m.ManifestError):          # the boundary-kind argument must sit on the planned row
            m.check_freeze_ready(document)
        for row in document['inventory']:
            if row.get('planned_witness') == [dict(case='effect_probes/literal/base', step=2, seat=0)]:
                row['zero_on_source'] = dict(source_hash=SOURCE, ref='boundary kind: unreachable on the bound source')
        self.assertTrue(m.check_freeze_ready(document))
        manifest = m.Manifest(document)
        numeric = [[0.0] * 132 for _ in range(29)]; numeric[8][SHARED + 1] = 1.0
        categorical = [[0] * 41 for _ in range(29)]
        self.assertEqual(manifest.violations('D', numeric, categorical, run_source_hash=SOURCE), [(8, 'numeric', SHARED + 1)])
        self.assertEqual(manifest.violations('D', numeric, categorical, run_source_hash='0123456789abcdef'), [])
        broken = copy.deepcopy(document)
        broken['recipes']['law']['registered_writers'][cell]['source_hash'] = SOURCE
        with self.assertRaises(m.ManifestError):
            m.Manifest(broken)
        broken = copy.deepcopy(document)
        broken['recipes']['law']['registered_writers'][cell].update(D=False, W=False, P=False)
        with self.assertRaises(m.ManifestError):
            m.Manifest(broken)

    def test_law_dependent_cells_from_law_support(self):
        document = copy.deepcopy(self.document)
        support = dict(quantity='the abilities over the support', reads=['law.py:5'])
        document['inventory'] = [
            dict(recipe='law', role='opponent', kind='categorical', columns=[9, 10], reader='W', writers=['a.py:1'], law_support=support),
            dict(recipe='law', role='tail', kind='numeric', columns=[0, 2], reader='D', writers=['b.py:1'], law_support=support),
            dict(recipe='law', role='opponent', kind='numeric', columns=[1, 1], reader='P', writers=['c.py:1'], law_support=support),
            dict(recipe='off', role='opponent', kind='numeric', columns=[2, 2], reader='D', writers=['d.py:1'], law_support=support),
            dict(recipe='law', role='opponent', kind='numeric', columns=[70, 70], reader='W', writers=['e.py:1'],
                 law_reads=['law.py:9'])]                   # citation subtraction alone no longer counts
        self.assertEqual(m.p_lawdependent_cells(document), ['opponent:categorical:10', 'opponent:categorical:9'])
        frozen = dict(schema=m.LAWDEPENDENT_SCHEMA, recipe='law',
                      cells=[dict(role='opponent', kind='categorical', columns=[9, 10], reads=['law.py:5'])])
        self.assertEqual(len(m.check_lawdependent_cells(frozen, document)), 2)
        with self.assertRaises(m.ManifestError):
            m.check_lawdependent_cells(dict(frozen, schema=m.SETSOURCE_SCHEMA), document)
        broken = copy.deepcopy(document); broken['inventory'][0]['law_support'] = dict(quantity='', reads=['law.py:5'])
        with self.assertRaises(m.ManifestError):
            m.p_lawdependent_cells(broken)

    def test_helper_imports_only_the_standard_library(self):
        source = (ROOT / 'gpu_engine' / 'a2_manifest.py').read_text()
        imports = [line.split()[1] for line in source.splitlines() if line.startswith(('import ', 'from '))]
        self.assertEqual(imports, ['json'])


if __name__ == '__main__':
    unittest.main()
