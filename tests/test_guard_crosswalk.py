"""The guard crosswalk (tests/guard_crosswalk.json): every required guard has an entry whose lane is computed, never
trusted, and no guard outside the nightly is left undispositioned.

Pure text and JSON, standard library only: this module imports no guard, no gpu_engine and no pokezero, so it runs in
the nightly source job before any dependency is installed. It reads the crosswalk, the nightly exclusions
(tests/gpu_component_nightly_exclusions.json), the heavy and extended manifests, every .github/workflows/*.yml and the
text of tests/replay_rule_enrolment.py (parsed with ast, never imported).

What it checks:
1. schema, unique modules, tests/<module>.py exists, every protected path exists;
2. the declared lane is one of the computed lanes. A test_gpu_engine module: an exclusion list, else the heavy
   manifest, else the extended manifest, else light (scripts/run_gpu_component_shard.py partition_tier). Any other
   module: each workflow file that names it as a bare tests.<module> selector (workflow:<file>) or only with a class or
   method suffix (workflow-partial:<file>); none when no workflow names it;
3. a lane outside the nightly (heavy, which no workflow runs; excluded-*; workflow-partial:*; none) has a disposition;
4. every name in REQUIRED_GUARDS (kept here, in code, so removing a guard takes a code change) has an entry;
5. every exclusions[] entry is in its named list, its moved methods exist in the excluded module, its reason and
   runs_where are given, and its sibling is a method of a light-tier module; every module this change added to the
   manual list has an entry; every historical and manual name exists as tests/<name>.py (a stale name is otherwise a
   silent no-op in the runner);
6. no WITNESS_TESTS id in tests/replay_rule_enrolment.py lives in the component glob (tests.test_gpu_engine_*): the
   runner imports that glob under bare names, which registers a witness module twice;
7. negative controls on in-memory copies: a wrong lane, a missing reason, a stale exclusion name, a removed required
   guard, an undispositioned guard and a witness id moved back into the glob are each refused.

    python -m unittest tests.test_guard_crosswalk -v        (from the repository root; no third-party package needed)
"""
import ast
import copy
import json
from pathlib import Path
import re
import unittest


ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / 'tests'
CROSSWALK = TESTS / 'guard_crosswalk.json'
EXCLUSIONS = TESTS / 'gpu_component_nightly_exclusions.json'
HEAVY = TESTS / 'gpu_component_heavy.json'
EXTENDED = TESTS / 'gpu_component_extended.json'
WORKFLOWS = ROOT / '.github' / 'workflows'
ENROLMENT = TESTS / 'replay_rule_enrolment.py'

SCHEMA = 'guard-crosswalk.v1'
COMPONENT_PREFIX = 'test_gpu_engine'          # the component discovery pattern is test_gpu_engine*.py
GUARD_KEYS = frozenset({'module', 'protects', 'source', 'lane', 'disposition', 'qualification'})
EXCLUSION_KEYS = frozenset({'module', 'list', 'moved_from', 'reason', 'runs_where', 'sibling_that_runs'})
COMPONENT_LANES = frozenset({'light', 'extended', 'heavy', 'excluded-historical', 'excluded-manual'})
NOT_NIGHTLY = frozenset({'heavy', 'excluded-historical', 'excluded-manual', 'none'})

# The ruling's section E2 table (42 modules), the modules the nightly found failing, and every module this change
# creates. Removing a name here is a reviewed code change, never a data edit.
RULING_E2 = (
    'test_gpu_engine_encoder_lowered_identity', 'test_gpu_engine_encoder_regression', 'test_gpu_engine_v4_encoder',
    'test_gpu_engine_v4_assembly',
    'test_gpu_engine_device_visible_belief', 'test_gpu_engine_device_carry_donation', 'test_gpu_engine_trace_memo',
    'test_gpu_engine_trace_release',
    'test_gpu_engine_public_pp_simulator_revision', 'test_gpu_engine_public_moves', 'test_gpu_engine_public_context',
    'test_gpu_engine_public_context_protocol', 'test_gpu_engine_pursuit_pressure_public_pp',
    'test_gpu_engine_pursuit_pressure_recorded', 'test_gpu_engine_pressure_entry_owning',
    'test_gpu_engine_part1_reader_guard', 'test_gpu_engine_part1_guard_exception',
    'test_gpu_engine_part3_guard_exception', 'test_gpu_engine_replay_rules', 'test_gpu_engine_replay_rules_device',
    'test_gpu_engine_encore_revision', 'test_gpu_engine_sleep_talk_revision',
    'test_gpu_engine_request_view', 'test_gpu_engine_request_source', 'test_gpu_engine_request_law_copies',
    'test_live_protocol_runtime_replay_rules', 'test_mechanics_pin_split', 'test_simulator_revision_required',
    'test_gpu_engine_chance_salts', 'test_gpu_engine_gen3_r4', 'test_gpu_engine_gen3_ported_bypass',
    'test_gpu_engine_pinned_originals_drift',
    'test_recorded_encoder_inventory', 'test_recorded_encoder_parity', 'test_projected_encoder_parity',
    'test_gpu_engine_champion_evaluator', 'test_peer_view_b_golden',
    'test_gpu_engine_device_visible_refresh_wiring', 'test_gpu_engine_public_item_stream_guards',
    'test_gpu_engine_public_mudshot_stream_guards', 'test_gpu_engine_public_nonproc_stream_guards',
    'test_gpu_engine_self_heal_status_schemas',
)
NIGHTLY_FOUND = tuple('test_gpu_engine_' + name for name in (
    'effect_probe_device', 'magnet_pull_initial_tie', 'wish_tie_auth', 'faint_boost_reset', 'gen3_int_wave2_manifest',
    'gen3_copy_moves', 'effect_chance_law', 'gen3_w02', 'public_pressure_sites', 'proof_driver', 'proof_scenarios',
    'proof_scenarios_groups', 'proof_oracle', 'mechanic_proof_verify', 'proof_capture', 'gen3_w05_ordinary',
    'part1_replay_witness', 'replay_rule_enrolment', 'source_anchor', 'weather_callsite_wiring',
    'encoder_lowered_identity', 'gen3_w13_public', 'shed_skin')) + ('test_v2_distributed',)
WITNESS_STEMS = ('part1_kernel_witness', 'part1_wire_fold_witnesses', 'part1_transform_wire_fold_witness',
                 'part2_wire_fold_witnesses', 'part2_sleep_wire_fold_witnesses', 'switch_in_kernel_witnesses')
ADDED_MANUAL_EXCLUSIONS = ('test_gpu_engine_gen3_w05_executed_successor',
                           'test_gpu_engine_mechanic_proof_verify_v6_reducer',
                           'test_gpu_engine_proof_capture_v6_reducer',
                           'test_gpu_engine_proof_oracle_v6_reducer')
CREATED = (tuple('test_replay_rule_' + stem for stem in WITNESS_STEMS)
           + tuple('test_gpu_engine_' + stem + '_controls' for stem in WITNESS_STEMS
                   if stem != 'part1_transform_wire_fold_witness')
           + ADDED_MANUAL_EXCLUSIONS
           + tuple('test_gpu_engine_gen3_w13_public_' + name for name in (
               'baton', 'curse_cost', 'curse_memento', 'ingrain_nightmare', 'item_timing_device', 'replacement',
               'seat_hidden'))
           + ('test_native_w05_ordinary_admission',))
REQUIRED_GUARDS = frozenset(RULING_E2 + NIGHTLY_FOUND + CREATED)


def _manifest_modules(path, schema):
    """The module names of a tier manifest, in the shape scripts/run_gpu_component_shard.py _load_manifest reads."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if type(data) is not dict or data.get('schema') != schema or type(data.get('modules')) is not list:
        raise ValueError(f'{path} is not a {schema} manifest')
    return frozenset(entry['module'] for entry in data['modules'])


def load():
    """Everything the checks read, as plain data, so a negative control can change one copy."""
    return dict(
        crosswalk=json.loads(CROSSWALK.read_text(encoding='utf-8')),
        exclusions=json.loads(EXCLUSIONS.read_text(encoding='utf-8')),
        heavy=_manifest_modules(HEAVY, 'gpu-component-heavy.v1'),
        extended=_manifest_modules(EXTENDED, 'gpu-component-extended.v1'),
        workflows={path.name: path.read_text(encoding='utf-8') for path in sorted(WORKFLOWS.glob('*.yml'))},
        enrolment=ENROLMENT.read_text(encoding='utf-8'),
        required=REQUIRED_GUARDS,
    )


def computed_lanes(module, data):
    """Every lane the module can honestly claim, computed from the manifests, the exclusions and the workflows."""
    if module.startswith(COMPONENT_PREFIX):
        exclusions = data['exclusions']
        if module in exclusions.get('historical', ()):
            return {'excluded-historical'}
        if module in exclusions.get('manual', ()):
            return {'excluded-manual'}
        if module in data['heavy']:
            return {'heavy'}
        if module in data['extended']:
            return {'extended'}
        return {'light'}
    selector = re.compile(r'tests\.' + re.escape(module) + r'((?:\.[A-Za-z_]\w*)*)(?![\w.])')
    lanes = set()
    for name, text in data['workflows'].items():
        suffixes = [match.group(1) for match in selector.finditer(text)]
        if suffixes:
            lanes.add(('workflow:' if '' in suffixes else 'workflow-partial:') + name)
    return lanes or {'none'}


def _module_text(module):
    path = TESTS / f'{module}.py'
    return path.read_text(encoding='utf-8') if path.is_file() else None


def _defines(text, name, kind='def'):
    return text is not None and re.search(r'^\s*' + kind + r' ' + re.escape(name) + r'\b', text, re.M) is not None


def witness_ids(enrolment_text):
    """The WITNESS_TESTS tuple of tests/replay_rule_enrolment.py, read from its source text (never imported)."""
    for node in ast.parse(enrolment_text).body:
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == 'WITNESS_TESTS'):
            return tuple(ast.literal_eval(node.value))
    return None


def problems(data):
    """Every violation, each prefixed by the check that found it. An empty list is a passing crosswalk."""
    found = []
    crosswalk, exclusions = data['crosswalk'], data['exclusions']

    # 1. schema, unique modules, existence
    if type(crosswalk) is not dict or set(crosswalk) != {'schema', 'rule', 'guards', 'exclusions'}:
        return ['SCHEMA: top level must be exactly schema, rule, guards, exclusions']
    if crosswalk['schema'] != SCHEMA:
        found.append(f'SCHEMA: schema is not {SCHEMA}')
    if type(crosswalk['rule']) is not str or not crosswalk['rule'].strip():
        found.append('SCHEMA: rule must be non-empty text')
    guards = crosswalk['guards'] if type(crosswalk['guards']) is list else []
    if not guards:
        found.append('SCHEMA: guards must be a non-empty list')
    seen = set()
    for guard in guards:
        if type(guard) is not dict or set(guard) != GUARD_KEYS:
            found.append(f'SCHEMA: guard entry keys must be {sorted(GUARD_KEYS)}: {guard!r}')
            continue
        module = guard['module']
        if type(module) is not str or not module.isidentifier() or not module.startswith('test_'):
            found.append(f'SCHEMA: module must be a test module name: {module!r}')
            continue
        if module in seen:
            found.append(f'SCHEMA: {module} has more than one entry')
        seen.add(module)
        if not (TESTS / f'{module}.py').is_file():
            found.append(f'EXISTS: tests/{module}.py does not exist')
        protects = guard['protects']
        if type(protects) is not list or not protects or any(type(path) is not str or not path for path in protects):
            found.append(f'SCHEMA: {module} protects must be a non-empty list of paths')
        else:
            for path in protects:
                if Path(path).is_absolute() or '..' in Path(path).parts or not (ROOT / path).exists():
                    found.append(f'EXISTS: {module} protects {path}, which is not a repository path')
        if type(guard['source']) is not str or not guard['source'].strip():
            found.append(f'SCHEMA: {module} needs a source')
        if type(guard['disposition']) is not str:
            found.append(f'SCHEMA: {module} disposition must be text')
        if type(guard['qualification']) is not list or any(type(q) is not str for q in guard['qualification']):
            found.append(f'SCHEMA: {module} qualification must be a list of text')

        # 2. the declared lane is a computed one
        lane = guard['lane']
        if type(lane) is not str:
            found.append(f'SCHEMA: {module} lane must be text')
            continue
        computed = computed_lanes(module, data)
        if lane not in computed:
            found.append(f'LANE: {module} declares {lane!r}; computed {sorted(computed)}')

        # 3. no undispositioned guard outside the nightly
        if (lane in NOT_NIGHTLY or lane.startswith('workflow-partial:')) and not (
                type(guard['disposition']) is str and guard['disposition'].strip()):
            found.append(f'DISPOSITION: {module} is in lane {lane!r} and has no disposition')

    # 4. required guards
    for module in sorted(set(data['required']) - seen):
        found.append(f'REQUIRED: {module} has no crosswalk entry')

    # 5. exclusions
    if type(exclusions) is not dict or set(exclusions) != {'historical', 'manual'} or any(
            type(names) is not list for names in exclusions.values()):
        found.append('EXCLUSION: the exclusions file must hold exactly the historical and manual lists')
        exclusions = {'historical': [], 'manual': []}
    for list_name in ('historical', 'manual'):
        for name in exclusions[list_name]:
            if type(name) is not str or not (TESTS / f'{name}.py').is_file():
                found.append(f'EXCLUSION: {list_name} names {name!r}, which is not a module in tests/ (stale)')
    entries = crosswalk['exclusions'] if type(crosswalk['exclusions']) is list else []
    explained = set()
    for entry in entries:
        if type(entry) is not dict or set(entry) != EXCLUSION_KEYS:
            found.append(f'SCHEMA: exclusion entry keys must be {sorted(EXCLUSION_KEYS)}: {entry!r}')
            continue
        module, list_name = entry['module'], entry['list']
        explained.add((module, list_name))
        if list_name not in ('historical', 'manual') or module not in exclusions.get(list_name, ()):
            found.append(f'EXCLUSION: {module} is not in the {list_name!r} list of the exclusions file')
        for key in ('reason', 'runs_where'):
            if type(entry[key]) is not str or not entry[key].strip():
                found.append(f'EXCLUSION: {module} has no {key}')
        moved = entry['moved_from']
        text = _module_text(module) if type(module) is str else None
        if type(moved) is not list or not moved:
            found.append(f'EXCLUSION: {module} moved_from must list the moved test ids')
        else:
            for test_id in moved:
                method = str(test_id).rsplit('.', 1)[-1]
                if not _defines(text, method):
                    found.append(f'EXCLUSION: {module} does not define the moved method {method}')
        sibling = entry['sibling_that_runs']
        if sibling is not None:
            parts = str(sibling).split('.')
            if len(parts) != 3:
                found.append(f'EXCLUSION: {module} sibling_that_runs must be module.Class.method: {sibling!r}')
            else:
                owner, cls, method = parts
                owner_text = _module_text(owner)
                if computed_lanes(owner, data) != {'light'}:
                    found.append(f'EXCLUSION: {module} sibling {sibling} is not in a light-tier module')
                if not (_defines(owner_text, cls, 'class') and _defines(owner_text, method)):
                    found.append(f'EXCLUSION: {module} sibling {sibling} is not defined in tests/{owner}.py')
    for module in ADDED_MANUAL_EXCLUSIONS:
        if (module, 'manual') not in explained:
            found.append(f'EXCLUSION: {module} was added to the manual list without an exclusions[] entry')

    # 6. no listed witness inside the component glob
    ids = witness_ids(data['enrolment'])
    if not ids:
        found.append('WITNESS: WITNESS_TESTS was not found in tests/replay_rule_enrolment.py')
    else:
        for test_id in ids:
            if test_id.startswith('tests.' + COMPONENT_PREFIX):
                found.append(f'WITNESS: {test_id} lives in the component glob')
    return found


class GuardCrosswalkTests(unittest.TestCase):
    """The committed crosswalk against the committed tree."""

    @classmethod
    def setUpClass(cls):
        cls.data = load()
        cls.found = problems(cls.data)

    def of(self, kind):
        return [problem for problem in self.found if problem.startswith(kind + ':')]

    def test_schema_modules_and_protected_paths_exist(self):
        self.assertEqual(self.of('SCHEMA') + self.of('EXISTS'), [])

    def test_every_declared_lane_is_a_computed_lane(self):
        self.assertEqual(self.of('LANE'), [])

    def test_no_guard_outside_the_nightly_is_undispositioned(self):
        self.assertEqual(self.of('DISPOSITION'), [])

    def test_every_required_guard_has_an_entry(self):
        self.assertEqual(len(REQUIRED_GUARDS), len(RULING_E2) + len(NIGHTLY_FOUND) + len(CREATED) - 1)  # one in both
        self.assertEqual(self.of('REQUIRED'), [])

    def test_exclusions_are_explained_and_no_exclusion_name_is_stale(self):
        self.assertEqual(self.of('EXCLUSION'), [])

    def test_no_listed_witness_lives_in_the_component_glob(self):
        self.assertEqual(self.of('WITNESS'), [])

    def test_every_problem_is_reported_under_a_known_check(self):
        kinds = ('SCHEMA', 'EXISTS', 'LANE', 'DISPOSITION', 'REQUIRED', 'EXCLUSION', 'WITNESS')
        self.assertEqual([problem for problem in self.found if problem.split(':', 1)[0] not in kinds], [])


class LaneScanTests(unittest.TestCase):
    """The workflow scan on authored workflow text."""

    def lanes(self, module, **workflows):
        data = dict(exclusions={'historical': [], 'manual': []}, heavy=frozenset(), extended=frozenset(),
                    workflows=workflows)
        return computed_lanes(module, data)

    def test_a_bare_selector_is_a_whole_workflow_lane_and_a_dotted_one_partial(self):
        self.assertEqual(self.lanes('test_alpha', **{'a.yml': 'run: python -m unittest tests.test_alpha\n'}),
                         {'workflow:a.yml'})
        self.assertEqual(self.lanes('test_alpha', **{'b.yml': '  tests.test_alpha.AlphaTests.test_one\n'}),
                         {'workflow-partial:b.yml'})
        self.assertEqual(self.lanes('test_alpha', **{'c.yml': "names = ['tests.test_alpha', 'tests.test_alpha.X']"}),
                         {'workflow:c.yml'})

    def test_a_longer_module_name_or_a_path_is_not_a_selector(self):
        self.assertEqual(self.lanes('test_alpha', **{'a.yml': 'tests.test_alpha_launch\ntests/test_alpha.py\n'}),
                         {'none'})

    def test_component_lanes_come_from_the_lists_in_order(self):
        data = dict(exclusions={'historical': ['test_gpu_engine_h'], 'manual': ['test_gpu_engine_m']},
                    heavy=frozenset({'test_gpu_engine_x', 'test_gpu_engine_m'}), extended=frozenset({'test_gpu_engine_e'}),
                    workflows={'a.yml': 'tests.test_gpu_engine_x'})
        self.assertEqual(computed_lanes('test_gpu_engine_h', data), {'excluded-historical'})
        self.assertEqual(computed_lanes('test_gpu_engine_m', data), {'excluded-manual'})
        self.assertEqual(computed_lanes('test_gpu_engine_x', data), {'heavy'})
        self.assertEqual(computed_lanes('test_gpu_engine_e', data), {'extended'})
        self.assertEqual(computed_lanes('test_gpu_engine_l', data), {'light'})


class NegativeControlTests(unittest.TestCase):
    """Each control changes one in-memory copy and must add the named refusal (compared with the unchanged data, so a
    control does not depend on the committed crosswalk passing)."""

    @classmethod
    def setUpClass(cls):
        cls.data = load()
        cls.baseline = set(problems(cls.data))

    def added(self, data):
        return set(problems(data)) - self.baseline

    def entry(self, data, module):
        return next(guard for guard in data['crosswalk']['guards'] if guard['module'] == module)

    def test_a_wrong_lane_is_refused(self):
        data = copy.deepcopy(self.data)
        guard = self.entry(data, 'test_gpu_engine_encoder_lowered_identity')
        self.assertNotIn('heavy', computed_lanes(guard['module'], data))
        guard['lane'], guard['disposition'] = 'heavy', 'a control'
        self.assertTrue(any(p.startswith('LANE: test_gpu_engine_encoder_lowered_identity') for p in self.added(data)))

    def test_a_missing_reason_is_refused(self):
        data = copy.deepcopy(self.data)
        entry = data['crosswalk']['exclusions'][0]
        entry['reason'] = ''
        self.assertIn(f"EXCLUSION: {entry['module']} has no reason", self.added(data))

    def test_a_stale_exclusion_name_is_refused(self):
        data = copy.deepcopy(self.data)
        name = 'test_gpu_engine_no_such_module_for_the_crosswalk_control'
        self.assertFalse((TESTS / f'{name}.py').exists())
        data['exclusions']['manual'].append(name)
        self.assertIn(f"EXCLUSION: manual names {name!r}, which is not a module in tests/ (stale)", self.added(data))

    def test_a_removed_required_guard_is_refused(self):
        data = copy.deepcopy(self.data)
        data['crosswalk']['guards'] = [guard for guard in data['crosswalk']['guards']
                                       if guard['module'] != 'test_gpu_engine_source_anchor']
        self.assertIn('REQUIRED: test_gpu_engine_source_anchor has no crosswalk entry', self.added(data))

    def test_an_undispositioned_guard_is_refused(self):
        data = copy.deepcopy(self.data)
        guard = self.entry(data, 'test_gpu_engine_proof_oracle_v6_reducer')
        guard['disposition'] = ''
        self.assertIn("DISPOSITION: test_gpu_engine_proof_oracle_v6_reducer is in lane 'excluded-manual' and has no "
                      'disposition', self.added(data))

    def test_a_witness_id_moved_back_into_the_glob_is_refused(self):
        data = copy.deepcopy(self.data)
        moved = data['enrolment'].replace("'tests.test_replay_rule_part1_kernel_witness.",
                                          "'tests.test_gpu_engine_part1_kernel_witness.")
        self.assertNotEqual(moved, data['enrolment'])
        data['enrolment'] = moved
        self.assertTrue(any(p.startswith('WITNESS: tests.test_gpu_engine_part1_kernel_witness.')
                            for p in self.added(data)))


if __name__ == '__main__':
    unittest.main()
