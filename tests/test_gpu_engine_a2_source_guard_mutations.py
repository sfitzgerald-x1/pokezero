"""The source guard's QUALIFICATION PREREQUISITES: the frozen registered mutation roster and exact per-context
historical negatives, run against the frozen re-simulation checker through its diagnostic harness.

The qualifying run loads this file by path and calls ``run_prerequisites(harness, source=...)`` with
``gpu_engine.a2_source_guard_diagnostic``; it must return ``passed: True`` before any qualifying A2 parity run. It is
also an ordinary unittest module (nightly). Standard library and the repository only.

Inputs, all frozen in the repository:
- the registered mutation roster (gpu_engine/a2_source_guard_mutation_roster.json); its sha256 is bound in the result
  and the suite refuses if any row is missing, extra, duplicated, or omits a mandatory context;
- the registered allowlist, impossibility list, declarative branch specification, and registered drift witnesses
  (gpu_engine/a2_source_guard_allowlist.json, _impossible.json, _branch_spec.json, _witnesses.json);
- the parametrised branch scripts (gpu_engine/a2_source_guard_scripts.py);
- the fixture census subset with its tokens' signatures (tests/fixtures/a2_guard_negative_readers/census_subset.json);
  every token's signature must still be an allowlist entry and every pinned role and bench entry of every prerequisite
  script must be present, else the suite fails closed;
- the readers (tests/fixtures/a2_guard_negative_readers/readers.py): the integrated head's and c2950dbbb's.

THE BASELINE runs the integrated head readers on PRESSURE_FOE_HOLDER and PRESSURE_FOE_NONHOLDER over the subset and
must PASS with the independently stated expected key population, reader roster, registered witness digests, and real
adapter leg, not merely exit 0.

EACH REGISTERED MUTATION changes one input and must REFUSE with its intended refusal code(s), without any forbidden
code or earlier unrelated failure. Executed mutation row names must equal the registered roster set exactly.

EACH REGISTERED HISTORICAL NEGATIVE runs the c2950dbbb readers on the re-simulated pinned battle of its branch and
context and must REFUSE with REFUSE_READER_MISMATCH_<branch> AND exhibit its exact registered failing tuple (member,
boundary, canonical move, expected PP, observed PP and validity — including invalidity/None where c2950dbbb returns
unknown, and separate real 15 versus copied 5 -> 3 / 5 -> 4 identities on repeated Transform). The integrated head
readers must PASS the same re-simulated battles.
"""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIXTURES = HERE / 'fixtures' / 'a2_guard_negative_readers'
ALLOWLIST = ROOT / 'gpu_engine' / 'a2_source_guard_allowlist.json'
IMPOSSIBLE = ROOT / 'gpu_engine' / 'a2_source_guard_impossible.json'
BRANCH_SPEC = ROOT / 'gpu_engine' / 'a2_source_guard_branch_spec.json'
WITNESSES = ROOT / 'gpu_engine' / 'a2_source_guard_witnesses.json'
ROSTER = ROOT / 'gpu_engine' / 'a2_source_guard_mutation_roster.json'
ROSTER_SCHEMA = 'pokezero.a2.source_guard_mutation_roster.v1'
SET_SOURCE = 'sets-24c80eef'

BASELINE_BRANCHES = ('PRESSURE_FOE_HOLDER', 'PRESSURE_FOE_NONHOLDER')
NEGATIVES = (
    ('acquired-Pressure interrupt', 'ACQUIRED_PRESSURE_GAIN_TRANSFORM'),
    ('acquired-Pressure same-turn interrupt', 'ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT'),
    ('Pursuit on a switching foe', 'PURSUIT_SWITCH'),
    ('repeated Transform', 'OWN_TRANSFORM_RECOPY'),
    ('repeated Transform restoration', 'OWN_TRANSFORM_RECOPY_RESTORE'),
)
MANDATORY_NEGATIVE_BRANCH_CONTEXTS = frozenset((
    ('ACQUIRED_PRESSURE_GAIN_TRANSFORM', '-'),
    ('ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT', '-'),
    ('PURSUIT_SWITCH', 'plain'),
    ('PURSUIT_SWITCH', 'pressure'),
    ('OWN_TRANSFORM_RECOPY', '-'),
    ('OWN_TRANSFORM_RECOPY_RESTORE', '-'),
))
MUTATION_EXTRA_BRANCHES = ('MOVE_COST_TARGET', 'WAIT')

REQUIRED_MUTATION_FIELDS = frozenset(('row', 'kind', 'inject', 'expect_code', 'forbid_codes'))
REQUIRED_NEGATIVE_FIELDS = frozenset(('label', 'branch', 'context', 'member', 'boundary', 'move', 'expected_pp', 'observed_pp'))
MECHANICS = 'REFUSE_READER_MISMATCH_'


class Missing(RuntimeError):
    """A frozen input the prerequisites need is absent, malformed, or stale: the prerequisites fail."""


def _load_by_path(name, path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def fixture_readers():
    return _load_by_path('a2_guard_negative_readers_fixture', FIXTURES / 'readers.py')


def _sha(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), default=str).encode()).hexdigest()


def _file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


# ------------------------------------------------------------------------------------------------ frozen roster
def validate_roster(document: dict, B) -> dict:
    """Validate the frozen mutation roster: schema, required fields, duplicate-free names, mandatory negative contexts,
    and absence of downstream-only device-anchor mutations."""
    if not isinstance(document, dict) or document.get('schema') != ROSTER_SCHEMA:
        raise Missing(f'mutation roster schema must be {ROSTER_SCHEMA!r}')
    baseline = document.get('baseline')
    if not isinstance(baseline, dict) or not baseline.get('branches') or not baseline.get('readers'):
        raise Missing('mutation roster missing baseline specification')
    mutations = document.get('mutations')
    if not isinstance(mutations, list) or not mutations:
        raise Missing('mutation roster contains no mutation rows')
    seen_rows = set()
    for entry in mutations:
        if not isinstance(entry, dict) or not REQUIRED_MUTATION_FIELDS.issubset(entry):
            raise Missing(f'mutation roster row missing required fields: {entry!r}')
        row_name = entry['row']
        if not isinstance(row_name, str) or not row_name:
            raise Missing(f'mutation roster row name must be a non-empty string: {entry!r}')
        if row_name in seen_rows:
            raise Missing(f'mutation roster contains duplicate row {row_name!r}')
        seen_rows.add(row_name)
        if not isinstance(entry['forbid_codes'], list):
            raise Missing(f'mutation roster row {row_name!r} forbid_codes must be a list')
        if ('device_anchor' in row_name or 'device_anchor' in str(entry.get('kind', ''))
                or 'anchor' in str(entry.get('expect_code', '')).lower()):
            raise Missing(f'downstream device-anchor mutation {row_name!r} does not belong in the source guard roster')
    negatives = document.get('negatives')
    if not isinstance(negatives, list) or not negatives:
        raise Missing('mutation roster contains no historical negative rows')
    seen_labels = set()
    seen_keys = set()
    contexts_by_branch = {}
    for entry in negatives:
        if not isinstance(entry, dict) or not REQUIRED_NEGATIVE_FIELDS.issubset(entry):
            raise Missing(f'historical negative row missing required fields: {entry!r}')
        label = entry['label']
        if label in seen_labels:
            raise Missing(f'mutation roster contains duplicate negative label {label!r}')
        seen_labels.add(label)
        branch, context = entry['branch'], entry['context']
        if branch not in B.BY_NAME:
            raise Missing(f'historical negative references unknown branch {branch!r}')
        key = (branch, context, entry.get('variant_id') or entry['member'])
        if key in seen_keys:
            raise Missing(f'mutation roster contains duplicate negative {key!r}')
        seen_keys.add(key)
        contexts_by_branch.setdefault(branch, set()).add(context)
    for branch, have_contexts in contexts_by_branch.items():
        mandatory = set(B.BY_NAME[branch].contexts)
        omitted = sorted(mandatory - have_contexts)
        if omitted:
            raise Missing(f'historical negative {branch!r} omits mandatory context(s): {omitted}')
        extra = sorted(have_contexts - mandatory)
        if extra:
            raise Missing(f'historical negative {branch!r} names unregistered context(s): {extra}')
    present_pairs = {(branch, ctx) for branch, ctxs in contexts_by_branch.items() for ctx in ctxs}
    missing_mandatory = sorted(MANDATORY_NEGATIVE_BRANCH_CONTEXTS - present_pairs)
    if missing_mandatory:
        raise Missing(f'historical negative roster omits mandatory branch/context(s): {missing_mandatory}')
    return document


def load_roster(path: Path = ROSTER, B=None) -> tuple[dict, str]:
    if not path.is_file():
        raise Missing(f'mutation roster file missing: {path}')
    if B is None:
        from gpu_engine import a2_source_guard_branches as B
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    doc = json.loads(raw.decode('utf-8'))
    validate_roster(doc, B)
    return doc, sha


def check_roster_equality(roster: dict, executed_mutations: list[dict], executed_negatives: list[dict]) -> list[str]:
    """Return a list of set-equality violations between the registered roster and executed rows (empty iff exact)."""
    errors = []
    expected_m = [r['row'] for r in roster['mutations']]
    got_m = [r['row'] for r in executed_mutations]
    if len(got_m) != len(set(got_m)):
        errors.append('duplicate executed mutation row(s)')
    missing_m = sorted(set(expected_m) - set(got_m))
    extra_m = sorted(set(got_m) - set(expected_m))
    if missing_m:
        errors.append(f'missing registered mutation row(s): {missing_m}')
    if extra_m:
        errors.append(f'extra unregistered mutation row(s): {extra_m}')
    expected_n = [r['label'] for r in roster['negatives']]
    got_n = [r['negative'] for r in executed_negatives]
    if len(got_n) != len(set(got_n)):
        errors.append('duplicate executed negative row(s)')
    missing_n = sorted(set(expected_n) - set(got_n))
    extra_n = sorted(set(got_n) - set(expected_n))
    if missing_n:
        errors.append(f'missing registered negative row(s): {missing_n}')
    if extra_n:
        errors.append(f'extra unregistered negative row(s): {extra_n}')
    return errors


# ------------------------------------------------------------------------------------------------ frozen inputs
class Inputs:
    """The frozen inputs, loaded once."""

    def __init__(self, roster_path: Path = ROSTER, witnesses_path: Path = WITNESSES):
        from gpu_engine import a2_source_guard_branches as B
        from gpu_engine import a2_source_guard_scripts as S
        self.B = B
        self.S = S
        self.roster, self.roster_sha256 = load_roster(roster_path, B)
        self.census = json.loads((FIXTURES / 'census_subset.json').read_text())
        self.allowlist = json.loads(ALLOWLIST.read_text())
        self.impossible = json.loads(IMPOSSIBLE.read_text())
        self.branch_spec = json.loads(BRANCH_SPEC.read_text())
        self.witnesses_path = witnesses_path
        self.registered_witnesses = (
            json.loads(witnesses_path.read_text()) if witnesses_path.is_file() else None
        )
        by_sig = {e['signature_sha256']: e for e in self.allowlist['entries']}
        stale = [f'{g}:{t}' for g in ('moves', 'abilities', 'items') for t, e in self.census['tokens'][g].items()
                 if (e.get('signature') or {}).get('sha256') not in by_sig]
        if stale:
            raise Missing(f'census subset signatures not in the registered allowlist (stale fixture): {stale}')
        self.max_pp_table: dict[str, int] = {}
        for token, entry in self.census['tokens']['moves'].items():
            pp = int((((entry.get('signature') or {}).get('facts') or {}).get('pp')) or 0) * 8 // 5
            key = 'hiddenpower' if token.startswith('hiddenpower') else token
            self.max_pp_table[key] = max(self.max_pp_table.get(key, 0), pp)
            self.max_pp_table.setdefault(token, pp)

    def maximum_pp(self, key: str) -> int:
        return self.max_pp_table.get(key, 0)

    def template_names(self, *branches):
        out = []
        for name in branches:
            branch = self.B.BY_NAME[name]
            out += [self.B.template_name(branch, c) for c in branch.contexts]
        return out

    def scripts_for(self, *branches) -> dict:
        names = self.template_names(*branches)
        missing = [n for n in names if n not in self.S.SCRIPTS]
        if missing:
            raise Missing(f'branch scripts missing: {missing}')
        return {n: self.S.SCRIPTS[n] for n in names}

    def witnesses_for(self, *template_names, sim_cache=None) -> dict:
        """Subset of the registered witness document (gpu_engine/a2_source_guard_witnesses.json) for these scripts,
        preserving runtime identity metadata (schema, mechanics_revision, driver_sha256, node). When the frozen file's
        driver_sha256 precedes the active simulator driver (e.g., before witness regeneration after a driver schema
        bump), compute live witness digests from ``sim_cache`` bound to the active driver so diagnostic mutations
        still test real production ``witness_check`` isolation."""
        from gpu_engine import a2_source_guard as G
        from gpu_engine import a2_source_guard_run as R
        from gpu_engine import a2_source_guard_sim as SIM
        if not isinstance(self.registered_witnesses, dict) or not isinstance(self.registered_witnesses.get('witnesses'), dict):
            raise Missing(f'registered drift witnesses file missing: {self.witnesses_path}')
        reg = self.registered_witnesses['witnesses']
        missing = [t for t in template_names if t not in reg]
        if missing:
            raise Missing(f'registered drift witnesses lack script(s): {missing}')
        if (sim_cache is not None
                and self.registered_witnesses.get('driver_sha256') != SIM.DRIVER_SHA256):
            rows_by_vid = {r['variant_id']: r for r in self.census['rows']}
            facts = {m: (e.get('signature') or {}).get('facts') or {} for m, e in self.census['tokens']['moves'].items()}
            live_witnesses = {}
            for tpl in sorted(template_names):
                script = self.S.SCRIPTS[tpl]
                matched = None
                for attempt in range(self.S.SETUPS * SIM.SEED_BUDGET):
                    job = self.S.instantiate(script, (), rows_by_vid, facts, attempt=attempt)
                    job['id'] = f'witness:{tpl}:{attempt}'
                    [res] = sim_cache.simulate([job])
                    if self.S.reach(script, job, res, rows_by_vid)['reached'] and not self.S.binding(job, res, rows_by_vid):
                        matched = {
                            'setup': job['setup'],
                            'seed': list(job['seed']),
                            'recording_sha256': SIM.result_digest(res),
                        }
                        break
                if matched is None:
                    raise Missing(f'unable to reach live witness for {tpl!r}')
                live_witnesses[tpl] = matched
            node = {k: v for k, v in sim_cache.node.items() if not k.startswith('_')}
            return {
                'schema': R.WITNESS_SCHEMA,
                'mechanics_revision': G.MECHANICS_REVISION,
                'driver_sha256': SIM.DRIVER_SHA256,
                'node': node,
                'witnesses': live_witnesses,
            }
        return {
            'schema': self.registered_witnesses.get('schema'),
            'mechanics_revision': self.registered_witnesses.get('mechanics_revision'),
            'driver_sha256': self.registered_witnesses.get('driver_sha256'),
            'node': copy.deepcopy(self.registered_witnesses.get('node')),
            'witnesses': {t: copy.deepcopy(reg[t]) for t in template_names},
        }


def _mechanics_root(source=None, mechanics_root: Path | str | None = None) -> Path:
    """Locate the bound December mechanics checkout for the simulator; fail closed if unavailable.
    When ``mechanics_root`` is passed explicitly (the qualifying run's verified mechanics root), use ONLY it and
    never fall back to environment variables; env-var lookup stays only for standalone test runs."""
    if mechanics_root is not None:
        resolved = Path(mechanics_root)
        if not resolved.is_dir():
            raise Missing('explicit mechanics_root is not a readable directory')
        return resolved.resolve()
    for key in ('POKEZERO_ENGINE_SHOWDOWN_ROOT', 'POKEZERO_SHOWDOWN_ROOT'):
        value = os.environ.get(key)
        if value and Path(value).is_dir():
            return Path(value).resolve()
    for attr in ('mechanics_root', 'showdown_root', 'root'):
        value = getattr(source, attr, None)
        if value and Path(value).is_dir():
            return Path(value).resolve()
    raise Missing('re-simulation prerequisites require POKEZERO_ENGINE_SHOWDOWN_ROOT pointing to a readable mechanics checkout')


def _subset_registration(census: dict, B) -> dict:
    return {
        'schema': 'pokezero.a2.source_guard_registration.v1',
        'census_identity_sha256': (census.get('identity') or {}).get('sha256'),
        'absent': json.loads(json.dumps(B.absent_inventory(census), sort_keys=True)),
    }


def _subset_branches(B, active_names, fillers=None):
    """A branch table keeping all branch names (for allowlist validation) while restricting active execution to
    ``active_names``."""
    active = set(active_names)
    return SimpleNamespace(
        SCHEMA=B.SCHEMA,
        BRANCHES=B.BRANCHES,
        BY_NAME=B.BY_NAME,
        required=lambda branch, c: branch.name in active and B.required(branch, c),
        fillers=fillers if fillers is not None else B.fillers,
        template_name=B.template_name,
        row_id=B.row_id,
        absence_findings=B.absence_findings,
        absent_inventory=B.absent_inventory,
        affected_role=B.affected_role,
        branch_consequence=B.branch_consequence,
    )


def _pinned_only_branches(B, branch_name: str, context: str):
    """A branch table whose active population is the single pinned battle ``(template, ())`` of ``branch_name`` and
    ``context`` (used by the historical negatives to re-simulate only the pinned witness)."""
    orig = B.BY_NAME[branch_name]
    pinned_branch = B.Branch(orig.name, orig.template, (), (context,), orig.summary, orig.anchors)
    all_branches = tuple(pinned_branch if b.name == branch_name else b for b in B.BRANCHES)
    return SimpleNamespace(
        SCHEMA=B.SCHEMA,
        BRANCHES=all_branches,
        BY_NAME={b.name: b for b in all_branches},
        required=lambda branch, c: branch.name == branch_name,
        fillers=lambda branch, c: [()],
        template_name=B.template_name,
        row_id=B.row_id,
        absence_findings=B.absence_findings,
        absent_inventory=B.absent_inventory,
        affected_role=B.affected_role,
        branch_consequence=B.branch_consequence,
    )


def _subset_allowlist(inputs: Inputs, anchor_branch: str, anchor_ctx: str, anchor_tpl: str) -> dict:
    """Subset-scoped v2 allowlist preserving every registered signature_sha256 verbatim while scoping supported
    obligations to the active diagnostic branch(es) so F6 runs against real parent-verified population receipts."""
    entries = []
    for entry in inputs.allowlist['entries']:
        e = copy.deepcopy(entry)
        if e.get('verdict') != 'SUPPORTED':
            entries.append(e)
            continue
        if e['kind'] == 'ability' and e['id'] == 'pressure' and anchor_branch == 'PRESSURE_FOE_HOLDER':
            e['obligations'] = [{
                'kind': 'holder', 'branches': ['PRESSURE_FOE_HOLDER'], 'contexts': ['-'],
                'role': 'FOE', 'mechanism': 'foe_pressure_holder_charge', 'representative': None,
            }]
        else:
            e['obligations'] = [{
                'kind': 'fixed', 'template': anchor_branch, 'context': anchor_ctx, 'semantic_witness': anchor_tpl,
            }]
        entries.append(e)
    return dict(inputs.allowlist, schema='pokezero.a2.source_guard_allowlist.v2', entries=entries)


def _pinned_branch_spec(inputs: Inputs, branch_name: str, context: str) -> dict:
    """Branch spec copy marking ``branch_name`` as a fixed pinned branch on ``context`` for pinned-only negatives."""
    spec = copy.deepcopy(inputs.branch_spec)
    for b in spec['branches']:
        if b['name'] == branch_name:
            b['roles'] = []
            b['contexts'] = [context]
            break
    return spec


def _subset_expected(inputs: Inputs, census: dict, registration: dict, active_names) -> dict:
    """Independently derive expected obligations via ``a2_source_guard_expected`` and slice to ``active_names``."""
    from gpu_engine import a2_source_guard_expected as E
    obligations = E.expected_obligations(census, registration, inputs.branch_spec)
    active = set(active_names)
    filtered_impossible = []
    for entry in obligations.get('impossible') or ():
        kept = [a for a in (entry.get('assignments') or ()) if a[0] in active]
        if kept:
            updated = dict(entry)
            updated['assignments'] = kept
            filtered_impossible.append(updated)
    return {
        'assignments': [item for item in obligations['assignments'] if item[0] in active],
        'impossible': filtered_impossible,
        'absent': obligations.get('absent') or {},
        'absence_reopened': obligations.get('absence_reopened') or {},
        'refusals': list(obligations.get('refusals') or ()),
    }


class _SimCache:
    """Real batched December simulator runner with deterministic per-job caching so subset mutations reuse identical
    re-simulated battles without skipping real simulation."""

    def __init__(self, root: Path, workers: int = 2):
        from gpu_engine import a2_source_guard_sim as SIM
        self.SIM = SIM
        self.root = root
        self.node = SIM.node_identity()
        self.workers = workers
        self.cache: dict[str, dict] = {}

    @staticmethod
    def _job_key(job: dict) -> str:
        return _sha({
            'format': job.get('format'),
            'p1': job.get('p1'),
            'p2': job.get('p2'),
            'steps': job.get('steps'),
            'seed': job.get('seed'),
        })

    def simulate(self, jobs: list[dict], *, bypass_cache: bool = False) -> list[dict]:
        if bypass_cache:
            return self.SIM.simulate(jobs, self.root, self.node, workers=self.workers)
        keys = [self._job_key(j) for j in jobs]
        missing_keys = []
        missing_jobs = []
        seen_missing = set()
        for job, key in zip(jobs, keys):
            if key not in self.cache and key not in seen_missing:
                missing_keys.append(key)
                missing_jobs.append(job)
                seen_missing.add(key)
        if missing_jobs:
            fresh = self.SIM.simulate(missing_jobs, self.root, self.node, workers=self.workers)
            for key, res in zip(missing_keys, fresh):
                self.cache[key] = res
        out = []
        for job, key in zip(jobs, keys):
            res = copy.deepcopy(self.cache[key])
            res['id'] = job['id']
            out.append(res)
        return out


def _noop_adapter(units, rep_results, readers, maximum_pp, actionable):
    """Non-JAX stand-in used ONLY for non-adapter diagnostic mutations; delegates keyset and error checking to
    production R.adapter_obligations and R.check_adapter_observations without compiling JAX."""
    from gpu_engine import a2_source_guard_run as R
    expected, obl_errors, meta = R.adapter_obligations(units, rep_results, actionable)
    observed = sorted(expected) if readers else []
    return R.check_adapter_observations(
        expected, observed, obl_errors,
        units_count=len(units), rows=[], wait_boundaries=meta['wait_boundaries'],
    )


def _run_v3(harness, root: Path, inputs: Inputs, *, names=BASELINE_BRANCHES, census=None, readers=None,
            simulate=None, sim_cache=None, expected=None, registration=None, scripts=None, adapter=None,
            witnesses=None, branches=None, wrap_receipts=None, template_roster=None, allowlist=None,
            branch_spec=None, workers: int = 1) -> tuple[int, dict, list[dict]]:
    """Invoke ``harness.run_v3`` in an isolated temporary directory and return ``(code, doc, per_unit_records)``."""
    census = inputs.census if census is None else census
    reg = _subset_registration(census, inputs.B) if registration is None else registration
    b_mod = _subset_branches(inputs.B, names) if branches is None else branches
    exp = _subset_expected(inputs, census, reg, names) if expected is None else expected
    sc = inputs.scripts_for(*names) if scripts is None else scripts
    wit = inputs.witnesses_for(*sorted(sc), sim_cache=sim_cache) if witnesses is None else witnesses
    if allowlist is None:
        anchor_branch = names[0]
        anchor_ctx = b_mod.BY_NAME[anchor_branch].contexts[0]
        anchor_tpl = b_mod.template_name(b_mod.BY_NAME[anchor_branch], anchor_ctx)
        if anchor_tpl not in sc and sc:
            anchor_tpl = sorted(sc)[0]
            for bn in names:
                for cx in b_mod.BY_NAME[bn].contexts:
                    if b_mod.template_name(b_mod.BY_NAME[bn], cx) == anchor_tpl:
                        anchor_branch, anchor_ctx = bn, cx
                        break
        allowlist = _subset_allowlist(inputs, anchor_branch, anchor_ctx, anchor_tpl)
    inject = {
        'census': census,
        'registration': reg,
        'branches': b_mod,
        'expected': exp,
        'scripts': sc,
        'witnesses': wit,
        'allowlist': allowlist,
        'prerequisites': {'status': 'passed'},
        'adapter': _noop_adapter if adapter is None else adapter,
        'workers': workers,
    }
    if branch_spec is not None:
        inject['branch_spec'] = branch_spec
    if wrap_receipts is not None:
        inject['wrap_receipts'] = wrap_receipts
    if template_roster is not None:
        inject['template_roster'] = template_roster
    if readers is not None:
        inject['readers'] = readers
        inject['maximum_pp'] = inputs.maximum_pp
    if simulate is not None:
        inject['simulate'] = simulate
    elif sim_cache is not None:
        inject['simulate'] = sim_cache.simulate
    with tempfile.TemporaryDirectory() as tmp:
        out_dir = Path(tmp)
        code, doc = harness.run_v3(SET_SOURCE, str(root), out_dir, **inject)
        units = _read_jsonl(out_dir / 'guard_units.jsonl')
    return code, doc, units


# ------------------------------------------------------------------------------------------------ baseline check
def _verify_baseline(inputs: Inputs, code: int, doc: dict, units: list[dict], adapter_leg_doc: dict | None) -> dict:
    """Assert the baseline against an independently stated key population, reader roster, and real adapter leg."""
    spec = inputs.roster['baseline']
    want_branches = tuple(spec['branches'])
    want_readers = sorted(spec['readers'])
    want_assignments = {b: sorted(v) for b, v in spec['assignments'].items()}
    want_total_units = int(spec['expected_total_units'])
    want_total_keys = int(spec['expected_total_keys'])

    # Independently derive the subset's expected baseline assignments directly from census row fields.
    actual_holders = sorted(r['variant_id'] for r in inputs.census['rows'] if r['ability'] == 'pressure')
    actual_nonholders = sorted(r['variant_id'] for r in inputs.census['rows'] if r['ability'] != 'pressure')
    derived_assignments = {
        'PRESSURE_FOE_HOLDER': actual_holders,
        'PRESSURE_FOE_NONHOLDER': actual_nonholders,
    }
    assignments_match = derived_assignments == want_assignments

    by_template = Counter(u.get('template') for u in units)
    outcomes = doc.get('outcomes') or {}
    all_reached = outcomes.get('REACHED') == want_total_units and len(units) == want_total_units
    per_template_ok = all(by_template.get(b) == len(want_assignments[b]) + 1 for b in want_branches)

    expected_unit_identities = sorted(
        [f'{b}|-' for b in want_branches]
        + [f'{b}|FOE={vid}' for b in want_branches for vid in want_assignments[b]]
    )
    observed_unit_identities = sorted(str(u.get('assignment') or '') for u in units)
    unit_roster_ok = (
        len(observed_unit_identities) == len(set(observed_unit_identities))
        and observed_unit_identities == expected_unit_identities
    )

    rows_by_vid = {r['variant_id']: r for r in inputs.census['rows']}
    independent_keys = 0
    for u in units:
        tpl = u['template']
        ours_vid = inputs.S.SCRIPTS[tpl].roles['OURS']
        p1_vids = [ours_vid]
        seen_species = {rows_by_vid[ours_vid]['species']}
        for vid in inputs.S.P1_BENCH:
            if len(p1_vids) == 6:
                break
            if rows_by_vid[vid]['species'] not in seen_species:
                p1_vids.append(vid)
                seen_species.add(rows_by_vid[vid]['species'])
        p1_slots = sum(len(rows_by_vid[v]['moves']) for v in p1_vids)
        independent_keys += int(u.get('boundaries') or 0) * len(want_readers) * p1_slots

    base_refusals = list(doc.get('refusals') or [])
    rkeys = doc.get('reader_keys') or {}
    readers_exercised = sorted(doc.get('readers_exercised') or [])
    keys_ok = (
        independent_keys == want_total_keys
        and rkeys.get('expected') == independent_keys
        and rkeys.get('observed') == independent_keys
        and rkeys.get('missing', 0) == 0
        and rkeys.get('extra', 0) == 0
        and rkeys.get('duplicate', 0) == 0
        and rkeys.get('mismatches', 0) == 0
        and rkeys.get('roster', 0) == 0
        and rkeys.get('errors', 0) == 0
        and rkeys.get('effective', 0) == 0
    )
    readers_ok = readers_exercised == want_readers
    adapter_ok = (
        adapter_leg_doc is not None
        and not adapter_leg_doc.get('refusals')
        and int(adapter_leg_doc.get('expected_keys') or 0) > 0
        and adapter_leg_doc.get('expected_keys') == adapter_leg_doc.get('observed_keys')
        and adapter_leg_doc.get('difference_count') == 0
    )
    ok = (
        code == 0
        and not base_refusals
        and doc.get('qualifying') is False
        and assignments_match
        and all_reached
        and per_template_ok
        and unit_roster_ok
        and keys_ok
        and readers_ok
        and adapter_ok
    )
    return {
        'code': code,
        'refusals': base_refusals,
        'error': doc.get('error'),
        'outcomes': outcomes,
        'keys': {'expected': rkeys.get('expected'), 'observed': rkeys.get('observed')},
        'independent_expected_keys': independent_keys,
        'roster_expected_keys': want_total_keys,
        'readers_exercised': readers_exercised,
        'expected_readers': want_readers,
        'assignments_match': assignments_match,
        'all_reached': all_reached,
        'per_template_ok': per_template_ok,
        'unit_roster_ok': unit_roster_ok,
        'adapter_leg': {
            'units': (adapter_leg_doc or {}).get('units'),
            'expected_keys': (adapter_leg_doc or {}).get('expected_keys'),
            'observed_keys': (adapter_leg_doc or {}).get('observed_keys'),
            'difference_count': (adapter_leg_doc or {}).get('difference_count'),
            'refusals': (adapter_leg_doc or {}).get('refusals'),
            'ok': adapter_ok,
        },
        'qualifying': doc.get('qualifying'),
        'ok': ok,
    }


# ------------------------------------------------------------------------------------------------ mutation injectors
def _drop(branch_name, pick):
    from gpu_engine import a2_source_guard_branches as B

    def fillers(branch, census):
        out = B.fillers(branch, census)
        if branch.name != branch_name:
            return out
        hit = next((a for a in out if pick(a)), None)
        return [a for a in out if a is not hit] if hit is not None else out
    return fillers


def _matches_forbidden(refusal: str, forbid_codes: list[str]) -> bool:
    for pattern in forbid_codes:
        if pattern.endswith('_'):
            if refusal.startswith(pattern):
                return True
        elif refusal == pattern:
            return True
    return False


def _ours_ident(request) -> str:
    for row in (request.get('side') or {}).get('pokemon') or []:
        if row.get('active'):
            return str(row.get('ident', '')).split(':', 1)[-1].strip().casefold()
    rows = (request.get('side') or {}).get('pokemon') or []
    return str(rows[0].get('ident', '')).split(':', 1)[-1].strip().casefold() if rows else ''


def _run_mutation(row_spec: dict, harness, root: Path, inputs: Inputs, sim_cache: _SimCache, head: dict,
                  adapter_holder: dict, source=None) -> tuple[int | None, dict, list[dict], dict]:
    """Execute one registered mutation row through ``harness.run_v3``."""
    from gpu_engine import a2_source_guard as G
    from gpu_engine import a2_source_guard_run as R
    B = inputs.B
    census = inputs.census
    rows = {B.row_id(r): r for r in census['rows']}
    holders = [rid for rid, r in rows.items() if r['ability'] == 'pressure']
    nonholders = [rid for rid, r in rows.items() if r['ability'] != 'pressure']
    inject = row_spec['inject']
    extra = {}

    if inject == 'empty_readers':
        code, doc, units = _run_v3(harness, root, inputs, readers={}, sim_cache=sim_cache)
        return code, doc, units, extra

    if inject == 'drop_nonholder_variant':
        b_mut = _subset_branches(B, BASELINE_BRANCHES, fillers=_drop('PRESSURE_FOE_NONHOLDER', lambda a: a[0][1] in nonholders))
        code, doc, units = _run_v3(harness, root, inputs, readers=head, sim_cache=sim_cache, branches=b_mut)
        return code, doc, units, extra

    if inject == 'drop_pressure_holder':
        b_mut = _subset_branches(B, BASELINE_BRANCHES, fillers=_drop('PRESSURE_FOE_HOLDER', lambda a: a[0][1] in holders))
        code, doc, units = _run_v3(harness, root, inputs, readers=head, sim_cache=sim_cache, branches=b_mut)
        return code, doc, units, extra

    if inject == 'monkeypatch_production_filler_drop_move':
        # Common-mode mutation: monkeypatch production a2_source_guard_branches.fillers itself to drop ONE move
        # ('surf') of ONE multi-move row ('blastoise#12' / 'blastoise-3-variant-13', which keeps 'icebeam') on
        # MOVE_COST_TARGET. Independent expected_obligations still requires ('OURS', 'blastoise-3-variant-13', 'surf')
        # and refuses REFUSE_KEYSET_MISSING naming that move.
        target_rid, target_vid, target_move = 'blastoise#12', 'blastoise-3-variant-13', 'surf'
        original_fillers = B.fillers

        def patched_fillers(branch, c):
            out = original_fillers(branch, c)
            if branch.name != 'MOVE_COST_TARGET':
                return out
            return [a for a in out if not any(rid == target_rid and move == target_move for _, rid, move in a)]

        B.fillers = patched_fillers
        try:
            code, doc, units = _run_v3(
                harness, root, inputs, names=('MOVE_COST_TARGET',), readers=head, sim_cache=sim_cache,
            )
        finally:
            B.fillers = original_fillers
        diffs = (doc.get('population') or {}).get('differences') or {}
        missing_items = [m for d in diffs.values() for m in (d.get('missing') or ())]
        extra['missing_names_dropped_move'] = any(
            target_vid in str(item) and target_move in str(item) for item in missing_items
        )
        return code, doc, units, extra

    if inject == 'reader_duplicate_canonical_label':
        def dup_label_reader(reader):
            def wrapped(lines, request, maximum_pp):
                out = reader(lines, request, maximum_pp)
                ident = _ours_ident(request)
                if ident in out:
                    moves, pps = out[ident]
                    if len(moves) >= 2:
                        new_moves = [moves[0], moves[0]] + list(moves[2:])
                        new_pps = None if pps is None else (pps[0], pps[0]) + tuple(pps[2:])
                        out = dict(out)
                        out[ident] = (new_moves, new_pps)
                return out
            return wrapped

        mutated = {'own_moves': dup_label_reader(head['own_moves']), 'wire': head['wire']}
        code, doc, units = _run_v3(harness, root, inputs, readers=mutated, sim_cache=sim_cache)
        return code, doc, units, extra

    if inject == 'reader_swap_hidden_power_type':
        def swap_hp_reader(reader):
            def wrapped(lines, request, maximum_pp):
                out = reader(lines, request, maximum_pp)
                swapped = {}
                for ident, (moves, pps) in out.items():
                    new_moves = [
                        'hiddenpowerice' if m == 'hiddenpowerfire'
                        else ('hiddenpowerfire' if m == 'hiddenpowerice' else m)
                        for m in moves
                    ]
                    swapped[ident] = (new_moves, pps)
                return swapped
            return wrapped

        mutated = {'own_moves': swap_hp_reader(head['own_moves']), 'wire': head['wire']}
        code, doc, units = _run_v3(harness, root, inputs, readers=mutated, sim_cache=sim_cache)
        return code, doc, units, extra

    if inject == 'reader_same_count_wrong_roster':
        def wrong_roster_reader(reader):
            def wrapped(lines, request, maximum_pp):
                out = reader(lines, request, maximum_pp)
                ident = _ours_ident(request)
                if ident in out:
                    moves, pps = out[ident]
                    new_moves = ['tackle' if m == 'psychic' else m for m in moves]
                    if new_moves == list(moves) and moves:
                        new_moves = ['tackle'] + list(moves[1:])
                    out = dict(out)
                    out[ident] = (new_moves, pps)
                return out
            return wrapped

        mutated = {'own_moves': wrong_roster_reader(head['own_moves']), 'wire': head['wire']}
        code, doc, units = _run_v3(harness, root, inputs, readers=mutated, sim_cache=sim_cache)
        return code, doc, units, extra

    if inject == 'replace_effective_request_with_base':
        # Corrupt OWN_TRANSFORM_RECOPY boundary 1 (after first Transform): replace copied effective request slots
        # (Transform 5 PP) with base slots (Transform 15 PP). The checker must refuse REFUSE_EFFECTIVE_REQUEST
        # independently of the readers.
        def sim_corrupt_copied(jobs):
            results = sim_cache.simulate(jobs)
            for res in results:
                if len(res.get('boundaries') or []) > 1:
                    b1 = res['boundaries'][1]
                    active = (b1.get('request') or {}).get('active') or []
                    if active and active[0].get('moves'):
                        active[0]['moves'][0]['pp'] = 15
                        raw_idx = b1.get('raw_line')
                        if isinstance(raw_idx, int) and raw_idx < len(res.get('raw_lines') or ()):
                            res['raw_lines'][raw_idx] = '|request|' + json.dumps(b1['request'], separators=(',', ':'))
            return results

        code, doc, units = _run_v3(
            harness, root, inputs, names=('OWN_TRANSFORM_RECOPY',), readers=head,
            simulate=sim_corrupt_copied, sim_cache=sim_cache,
        )
        return code, doc, units, extra

    if inject == 'omit_required_script':
        scripts = {'PRESSURE_FOE_HOLDER': inputs.S.SCRIPTS['PRESSURE_FOE_HOLDER']}
        code, doc, units = _run_v3(
            harness, root, inputs, readers=head, sim_cache=sim_cache, scripts=scripts,
        )
        return code, doc, units, extra

    if inject == 'omit_adapter_decision_boundary':
        # Inject one omitted decision boundary into the REAL production R.adapter_leg observation path so the
        # production R.check_adapter_observations checker itself computes missing keys and emits
        # REFUSE_ADAPTER_KEYSET_MISSING (never fabricated by the test).
        def adapter_omit_boundary(rep_units, rep_results, readers, maximum_pp, actionable):
            if 'catalog' not in adapter_holder:
                from gpu_engine import a2_source_census as C
                bound = source if source is not None else C.bound_source(SET_SOURCE, root)[0]
                adapter_holder['catalog'] = G.compile_self_moves_catalog(bound, root, root)
            catalog = adapter_holder['catalog']
            first_name = R.assignment_key(*rep_units[0])
            target_boundary = max(
                i for i, b in enumerate(rep_results[first_name]['boundaries']) if actionable(b['request'])
            )
            extra['dropped_boundary'] = (first_name, target_boundary)

            def drop_one_boundary(observed, rows):
                observed[:] = [k for k in observed if not (k[0] == first_name and k[1] == target_boundary)]
                rows[:] = [r for r in rows if not (r['unit'] == first_name and r['boundary'] == target_boundary)]

            leg = R.adapter_leg(
                rep_units, rep_results, catalog, readers, maximum_pp, actionable,
                observe_hook=drop_one_boundary,
            )
            extra['missing_names_dropped_boundary'] = any(
                k[0] == first_name and k[1] == target_boundary for k in (leg.get('missing') or ())
            )
            return leg

        code, doc, units = _run_v3(
            harness, root, inputs, readers=head, sim_cache=sim_cache, adapter=adapter_omit_boundary,
        )
        return code, doc, units, extra

    if inject == 'reopen_curse_ghost_colorchange':
        # Reopen the registered closed CURSE_GHOST route by placing supported ability Color Change on a Curse carrier
        # (snorlax-3-variant-6, keeping species uniformity and allowlist valid).
        reopened = copy.deepcopy(census)
        cc_entry = next((e for e in inputs.allowlist['entries'] if e['kind'] == 'ability' and e['id'] == 'colorchange'), None)
        if cc_entry is None:
            raise Missing('allowlist lacks supported colorchange signature for reopened_impossibility')
        for r in reopened['rows']:
            if r['variant_id'] == 'snorlax-3-variant-6':
                r['ability'] = 'colorchange'
                break
        reopened['tokens']['abilities']['colorchange'] = {
            'rows': 1,
            'species': ['snorlax'],
            'signature': {
                'kind': 'ability',
                'id': 'colorchange',
                'sha256': cc_entry['signature_sha256'],
                'unresolved': [],
                'dynamic_calls': 0,
                'calls': [],
                'dependency_calls': [],
            },
        }
        base_reg = _subset_registration(census, B)
        code, doc, units = _run_v3(
            harness, root, inputs, census=reopened, registration=base_reg, readers=head, sim_cache=sim_cache,
        )
        return code, doc, units, extra

    if inject == 'remove_unproven_assignment_as_impossible':
        # Inject an unproven impossibility removal of a reachable assignment (zapdos-1-variant-1 on
        # PRESSURE_FOE_HOLDER) that is NOT named by any registered impossibility proof in expected_obligations.
        original_pred = G.IMPOSSIBLE_PREDICATES['IMPOSSIBLE_RECOIL_UNDER_ROCK_HEAD']
        G.IMPOSSIBLE_PREDICATES = dict(G.IMPOSSIBLE_PREDICATES)
        G.IMPOSSIBLE_PREDICATES['IMPOSSIBLE_RECOIL_UNDER_ROCK_HEAD'] = (
            lambda branch, assigned_rows, c, *rest: (
                original_pred(branch, assigned_rows, c, *rest)
                or (branch == 'PRESSURE_FOE_HOLDER' and bool(assigned_rows)
                    and assigned_rows[0].get('variant_id') == 'zapdos-1-variant-1')
            )
        )
        try:
            code, doc, units = _run_v3(harness, root, inputs, readers=head, sim_cache=sim_cache)
        finally:
            G.IMPOSSIBLE_PREDICATES['IMPOSSIBLE_RECOIL_UNDER_ROCK_HEAD'] = original_pred
        unproven = (doc.get('population') or {}).get('impossible_unproven') or {}
        extra['unproven_names_target'] = 'zapdos-1-variant-1' in str(unproven.get('PRESSURE_FOE_HOLDER') or '')
        return code, doc, units, extra

    if inject == 'one_byte_line_drift_via_production_verifier':
        # Exercise the ACTUAL v3 production drift verifier (a2_source_guard_run.witness_check) against the registered
        # witnesses: flip one hex digit of PRESSURE_FOE_HOLDER's recording_sha256 while leaving PRESSURE_FOE_NONHOLDER
        # untouched, and re-simulate via the real simulator.
        drifted_witnesses = inputs.witnesses_for(*BASELINE_BRANCHES, sim_cache=sim_cache)
        orig_sha = drifted_witnesses['witnesses']['PRESSURE_FOE_HOLDER']['recording_sha256']
        flipped = ('0' if orig_sha[0] != '0' else '1') + orig_sha[1:]
        drifted_witnesses['witnesses']['PRESSURE_FOE_HOLDER']['recording_sha256'] = flipped
        code, doc, units = _run_v3(
            harness, root, inputs, readers=head,
            simulate=lambda jobs: sim_cache.simulate(jobs, bypass_cache=True),
            witnesses=drifted_witnesses,
        )
        drift_map = (doc.get('witnesses') or {}).get('drift') or {}
        extra['drift_names_only_holder'] = (
            'PRESSURE_FOE_HOLDER' in drift_map and 'PRESSURE_FOE_NONHOLDER' not in drift_map
        )
        return code, doc, units, extra

    if inject == 'force_reachable_assignment_not_reached':
        # Make one reachable assignment (zapdos-1-variant-1 on PRESSURE_FOE_HOLDER) fail its reach predicate on every
        # attempt while keeping simulator binding and oracle valid: must end NOT_REACHED and refuse REFUSE_NOT_REACHED.
        target_vid = 'zapdos-1-variant-1'
        by_setup: dict[int, dict] = {}

        def _clear_events(res):
            res['events'] = []
            if isinstance(res.get('trace'), list):
                kept = [dict(e) for e in res['trace'] if e.get('kind') != 'event']
                for seq, e in enumerate(kept):
                    e['seq'] = seq
                res['trace'] = kept

        def sim_not_reached(jobs):
            to_run, out = [], [None] * len(jobs)
            for idx, job in enumerate(jobs):
                foe_vid = ((job.get('roles') or {}).get('FOE') or {}).get('variant_id')
                is_pop = (job.get('unit') or {}).get('role', R.ROLE_POPULATION) == R.ROLE_POPULATION
                is_target = foe_vid == target_vid and is_pop and job.get('id', '').split(':')[0] != '0'
                if is_target and job.get('setup') in by_setup:
                    res = copy.deepcopy(by_setup[job['setup']])
                    res['id'] = job['id']
                    res['seed'] = job['seed']
                    _clear_events(res)
                    out[idx] = res
                else:
                    to_run.append((idx, job, is_target))
            if to_run:
                fresh = sim_cache.simulate([j for _, j, _ in to_run])
                for (idx, job, is_target), res in zip(to_run, fresh):
                    if is_target:
                        by_setup[job['setup']] = copy.deepcopy(res)
                        _clear_events(res)
                    out[idx] = res
            return out

        code, doc, units = _run_v3(harness, root, inputs, readers=head, simulate=sim_not_reached, sim_cache=sim_cache)
        extra['not_reached_count'] = (doc.get('outcomes') or {}).get('NOT_REACHED', 0)
        return code, doc, units, extra

    if inject == 'drop_not_reached_assignment_from_expected':
        # Prove a NOT_REACHED assignment cannot be silently turned into an exclusion by omitting it from production:
        # independent expected_obligations still requires zapdos-1-variant-1 and refuses REFUSE_KEYSET_MISSING.
        b_mut = _subset_branches(B, BASELINE_BRANCHES, fillers=_drop('PRESSURE_FOE_HOLDER', lambda a: a[0][1] == 'zapdos#0'))
        code, doc, units = _run_v3(harness, root, inputs, readers=head, sim_cache=sim_cache, branches=b_mut)
        diffs = (doc.get('population') or {}).get('differences') or {}
        extra['missing_names_dropped_assignment'] = 'zapdos-1-variant-1' in str(diffs.get('PRESSURE_FOE_HOLDER') or '')
        return code, doc, units, extra

    if inject == 'corrupt_move_signature_sha256':
        unknown = copy.deepcopy(census)
        token = sorted(unknown['tokens']['moves'])[0]
        unknown['tokens']['moves'][token]['signature']['sha256'] = 'f' * 64
        code, doc, units = _run_v3(harness, root, inputs, census=unknown, readers=head, sim_cache=sim_cache)
        return code, doc, units, extra

    if inject == 'reader_return_none':
        def none_reader(lines, request, maximum_pp):
            return None
        mutated = {'own_moves': none_reader, 'wire': head['wire']}
        code, doc, units = _run_v3(harness, root, inputs, readers=mutated, sim_cache=sim_cache)
        return code, doc, units, extra

    if inject == 'reader_return_none_pp':
        def none_pp_reader(reader):
            def wrapped(lines, request, maximum_pp):
                out = reader(lines, request, maximum_pp)
                return {k: (v[0], None) for k, v in out.items()}
            return wrapped
        mutated = {'own_moves': none_pp_reader(head['own_moves']), 'wire': head['wire']}
        code, doc, units = _run_v3(harness, root, inputs, readers=mutated, sim_cache=sim_cache)
        return code, doc, units, extra

    if inject == 'reader_raise_typeerror':
        def raising_reader(lines, request, maximum_pp):
            raise TypeError("OwnMoveHistory.__init__() missing 1 required keyword-only argument: 'pressure_species'")
        mutated = {'own_moves': raising_reader, 'wire': head['wire']}
        code, doc, units = _run_v3(harness, root, inputs, readers=mutated, sim_cache=sim_cache)
        return code, doc, units, extra

    if inject == 'inject_execution_error':
        # A rejected simulator choice is an execution error (REFUSE_EXECUTION_ERROR), never NOT_REACHED or mechanics.
        target_vid = 'zapdos-1-variant-1'

        def sim_error(jobs):
            results = sim_cache.simulate(jobs)
            for job, res in zip(jobs, results):
                foe_vid = ((job.get('roles') or {}).get('FOE') or {}).get('variant_id')
                is_pop = (job.get('unit') or {}).get('role', R.ROLE_POPULATION) == R.ROLE_POPULATION
                if foe_vid == target_vid and is_pop and job.get('id', '').split(':')[0] != '0':
                    res['errors'] = ['p1 step 0 refused move 9']
            return results

        code, doc, units = _run_v3(harness, root, inputs, readers=head, simulate=sim_error, sim_cache=sim_cache)
        return code, doc, units, extra

    if inject == 'duplicate_assignment_key':
        def duplicate(branch, c):
            out = B.fillers(branch, c)
            return out + out[:1] if branch.name == 'PRESSURE_FOE_HOLDER' else out
        b_mut = _subset_branches(B, BASELINE_BRANCHES, fillers=duplicate)
        code, doc, units = _run_v3(harness, root, inputs, readers=head, sim_cache=sim_cache, branches=b_mut)
        return code, doc, units, extra

    if inject == 'substitute_assignment_row':
        def substitute(branch, c):
            out = B.fillers(branch, c)
            if branch.name != 'PRESSURE_FOE_HOLDER' or not out:
                return out
            role, _, move = out[0][0]
            return [((role, nonholders[0], move),) + tuple(out[0][1:])] + out[1:]
        b_mut = _subset_branches(B, BASELINE_BRANCHES, fillers=substitute)
        code, doc, units = _run_v3(harness, root, inputs, readers=head, sim_cache=sim_cache, branches=b_mut)
        return code, doc, units, extra

    if inject == 'drop_comparison_receipt':
        # Drop one comparison receipt after successful reach: production R.reconcile_chunk_receipts must refuse
        # REFUSE_EXECUTION_RECEIPT and REFUSE_KEYSET_MISSING (never silently skip the uncompared unit).
        code, doc, units = _run_v3(
            harness, root, inputs, names=('PRESSURE_FOE_HOLDER',), readers=head, sim_cache=sim_cache,
            wrap_receipts=lambda items, rs: rs[:-1],
        )
        acc = doc.get('accounting') or {}
        extra['compared_less_than_reached'] = (
            acc.get('compared_equals_reached') is False
            and acc.get('COMPARED') == (acc.get('REACHED') or 0) - 1
        )
        return code, doc, units, extra

    if inject == 'drop_simulator_result':
        # Drop one simulator result from a chunk: production R.execute must catch cardinality/missing-id mismatch
        # and refuse REFUSE_EXECUTION_RECEIPT.
        code, doc, units = _run_v3(
            harness, root, inputs, names=('PRESSURE_FOE_HOLDER',), readers=head,
            simulate=lambda jobs: sim_cache.simulate(jobs)[:-1], sim_cache=sim_cache,
        )
        kinds = {e.get('kind') for e in ((doc.get('accounting') or {}).get('receipt_errors') or ())}
        extra['sim_cardinality_flagged'] = 'sim_cardinality' in kinds and 'sim_missing_id' in kinds
        return code, doc, units, extra

    if inject == 'swap_receipt_unit_identities':
        # Swap UnitIdentity labels between two returned comparison receipts: production R.reconcile_chunk_receipts
        # must catch job_digest_mismatch and refuse REFUSE_EXECUTION_RECEIPT.
        from dataclasses import replace as _replace

        def swap_units(items, rs):
            return [_replace(rs[0], unit=rs[1].unit), _replace(rs[1], unit=rs[0].unit), *rs[2:]]

        code, doc, units = _run_v3(
            harness, root, inputs, names=('PRESSURE_FOE_HOLDER',), readers=head, sim_cache=sim_cache,
            wrap_receipts=swap_units,
        )
        kinds = {e.get('kind') for e in ((doc.get('accounting') or {}).get('receipt_errors') or ())}
        extra['job_digest_mismatch_flagged'] = 'job_digest_mismatch' in kinds
        return code, doc, units, extra

    if inject == 'duplicate_comparison_receipt':
        # Duplicate a returned comparison receipt: production R.reconcile_chunk_receipts must catch duplicate_receipt
        # and refuse REFUSE_EXECUTION_RECEIPT.
        code, doc, units = _run_v3(
            harness, root, inputs, names=('PRESSURE_FOE_HOLDER',), readers=head, sim_cache=sim_cache,
            wrap_receipts=lambda items, rs: list(rs) + [rs[0]],
        )
        kinds = {e.get('kind') for e in ((doc.get('accounting') or {}).get('receipt_errors') or ())}
        extra['duplicate_receipt_flagged'] = 'duplicate_receipt' in kinds
        return code, doc, units, extra

    if inject == 'unexpected_comparison_receipt':
        # Append a comparison receipt for an unscheduled UnitIdentity: production R.reconcile_chunk_receipts must
        # catch unexpected_receipt and refuse REFUSE_EXECUTION_RECEIPT.
        from dataclasses import replace as _replace

        def add_unexpected(items, rs):
            fake = R.UnitIdentity(R.ROLE_POPULATION, 'PRESSURE_FOE_HOLDER', '-', (('FOE', 'unscheduled-vid', None),))
            return list(rs) + [_replace(rs[0], unit=fake)]

        code, doc, units = _run_v3(
            harness, root, inputs, names=('PRESSURE_FOE_HOLDER',), readers=head, sim_cache=sim_cache,
            wrap_receipts=add_unexpected,
        )
        kinds = {e.get('kind') for e in ((doc.get('accounting') or {}).get('receipt_errors') or ())}
        extra['unexpected_receipt_flagged'] = 'unexpected_receipt' in kinds
        return code, doc, units, extra

    if inject == 'corrupt_receipt_observed_value':
        # Keep exact keys and a matching observed_sha256, clear worker roster/errors/effective, and corrupt one PP
        # value: parent-side value comparison in R.reconcile_chunk_receipts must refuse REFUSE_READER_MISMATCH_*.
        from dataclasses import replace as _replace

        def corrupt_one_pp(items, rs):
            r0 = rs[0]
            obs = list(r0.observed)
            k0, v0 = obs[0]
            obs[0] = (k0, R.SlotValue(move=v0.move, pp=(v0.pp or 0) + 1, valid=True))
            mutated = _replace(
                r0, observed=tuple(obs), observed_sha256=R.canonical_values_digest(obs),
                roster=(), errors=(), effective=(),
            )
            return [mutated, *rs[1:]]

        code, doc, units = _run_v3(
            harness, root, inputs, names=('PRESSURE_FOE_HOLDER',), readers=head, sim_cache=sim_cache,
            wrap_receipts=corrupt_one_pp,
        )
        rk = doc.get('reader_keys') or {}
        extra['parent_caught_value_mismatch'] = (
            rk.get('missing', 0) == 0 and rk.get('extra', 0) == 0 and (rk.get('mismatches') or 0) >= 1
        )
        return code, doc, units, extra

    if inject == 'collide_empty_assignment_witness_population':
        # Fixed branch WAIT has assignment == () for BOTH witness and population roles. Dropping the population
        # receipt (collapsing both into the witness receipt) must refuse REFUSE_EXECUTION_RECEIPT + REFUSE_KEYSET_MISSING.
        def collapse_to_witness(items, rs):
            return [r for r in rs if not (r.unit.branch == 'WAIT' and r.unit.role == R.ROLE_POPULATION)]

        code, doc, units = _run_v3(
            harness, root, inputs, names=('WAIT',), readers=head, sim_cache=sim_cache,
            wrap_receipts=collapse_to_witness,
        )
        acc = doc.get('accounting') or {}
        extra['witness_population_separated'] = (
            acc.get('A') == 1 and acc.get('W') == 1
            and acc.get('COMPARED_A') == 0 and acc.get('COMPARED_W') == 1
        )
        return code, doc, units, extra

    if inject == 'corrupt_receipt_recording_digest':
        # Tamper a receipt's recording_sha256 (computed from a battle copy with altered tweaks): production
        # R.reconcile_chunk_receipts must catch recording_digest_mismatch and refuse REFUSE_EXECUTION_RECEIPT.
        from dataclasses import replace as _replace
        from gpu_engine import a2_source_guard_sim as SIM

        def tamper_recording_sha(items, rs):
            _, _, sim_result = items[0]
            mutated_res = copy.deepcopy(sim_result)
            mutated_res['tweaks'] = [{'tampered': True}]
            tampered_digest = SIM.result_digest(mutated_res)
            return [_replace(rs[0], recording_sha256=tampered_digest), *rs[1:]]

        code, doc, units = _run_v3(
            harness, root, inputs, names=('PRESSURE_FOE_HOLDER',), readers=head, sim_cache=sim_cache,
            wrap_receipts=tamper_recording_sha,
        )
        kinds = {e.get('kind') for e in ((doc.get('accounting') or {}).get('receipt_errors') or ())}
        extra['recording_digest_mismatch_flagged'] = 'recording_digest_mismatch' in kinds
        return code, doc, units, extra

    if inject == 'drop_template_from_both_expected_and_production':
        # Drop PRESSURE_FOE_NONHOLDER from BOTH expected obligations AND production enumeration while keeping the
        # frozen template_roster intact: production R.population(..., roster=...) must refuse REFUSE_TEMPLATE_ROSTER.
        only_holder_b = _subset_branches(B, ('PRESSURE_FOE_HOLDER',))
        reg = _subset_registration(census, B)
        only_holder_exp = _subset_expected(inputs, census, reg, ('PRESSURE_FOE_HOLDER',))
        code, doc, units = _run_v3(
            harness, root, inputs, names=BASELINE_BRANCHES, readers=head, sim_cache=sim_cache,
            branches=only_holder_b, expected=only_holder_exp, registration=reg,
            template_roster=list(BASELINE_BRANCHES),
        )
        roster_missing = (doc.get('population') or {}).get('roster_missing') or ()
        extra['roster_missing_names_dropped_template'] = 'PRESSURE_FOE_NONHOLDER' in roster_missing
        return code, doc, units, extra

    raise Missing(f'unknown mutation injector {inject!r}')


INJECTORS = frozenset((
    'empty_readers',
    'drop_nonholder_variant',
    'drop_pressure_holder',
    'monkeypatch_production_filler_drop_move',
    'reader_duplicate_canonical_label',
    'reader_swap_hidden_power_type',
    'reader_same_count_wrong_roster',
    'replace_effective_request_with_base',
    'omit_required_script',
    'omit_adapter_decision_boundary',
    'reopen_curse_ghost_colorchange',
    'remove_unproven_assignment_as_impossible',
    'one_byte_line_drift_via_production_verifier',
    'force_reachable_assignment_not_reached',
    'drop_not_reached_assignment_from_expected',
    'corrupt_move_signature_sha256',
    'reader_return_none',
    'reader_return_none_pp',
    'reader_raise_typeerror',
    'inject_execution_error',
    'duplicate_assignment_key',
    'substitute_assignment_row',
    'drop_comparison_receipt',
    'drop_simulator_result',
    'swap_receipt_unit_identities',
    'duplicate_comparison_receipt',
    'unexpected_comparison_receipt',
    'corrupt_receipt_observed_value',
    'collide_empty_assignment_witness_population',
    'corrupt_receipt_recording_digest',
    'drop_template_from_both_expected_and_production',
))


def _check_mutation_detail(row_spec: dict, doc: dict, units: list[dict], extra: dict) -> tuple[bool, list[str]]:
    """Verify row-specific detail assertions so an unrelated refusal can never satisfy a break."""
    notes = []
    detail = row_spec.get('expect_detail') or {}
    inject = row_spec['inject']

    if inject == 'one_byte_line_drift_via_production_verifier':
        if not extra.get('drift_names_only_holder'):
            notes.append('production witness drift verifier did not isolate PRESSURE_FOE_HOLDER drift')

    if inject == 'monkeypatch_production_filler_drop_move':
        if not extra.get('missing_names_dropped_move'):
            notes.append(f"REFUSE_KEYSET_MISSING did not name dropped move {detail.get('missing_row')}:{detail.get('missing_move')}")

    if inject == 'omit_adapter_decision_boundary':
        if not extra.get('missing_names_dropped_boundary'):
            notes.append('production adapter checker missing keys did not name the omitted decision boundary')

    if inject == 'remove_unproven_assignment_as_impossible':
        if not extra.get('unproven_names_target'):
            notes.append('REFUSE_IMPOSSIBLE_UNPROVEN did not name unproven zapdos-1-variant-1 removal')

    if inject == 'force_reachable_assignment_not_reached':
        if int(extra.get('not_reached_count') or 0) < 1:
            notes.append('outcomes.NOT_REACHED count was not >= 1')

    if inject == 'drop_not_reached_assignment_from_expected':
        if not extra.get('missing_names_dropped_assignment'):
            notes.append('REFUSE_KEYSET_MISSING did not name omitted assignment zapdos-1-variant-1')

    if inject == 'drop_comparison_receipt' and not extra.get('compared_less_than_reached'):
        notes.append('accounting did not record COMPARED == REACHED - 1 and compared_equals_reached == False')

    if inject == 'drop_simulator_result' and not extra.get('sim_cardinality_flagged'):
        notes.append('receipt_errors did not report sim_cardinality and sim_missing_id')

    if inject == 'swap_receipt_unit_identities' and not extra.get('job_digest_mismatch_flagged'):
        notes.append('receipt_errors did not report job_digest_mismatch on swapped receipt units')

    if inject == 'duplicate_comparison_receipt' and not extra.get('duplicate_receipt_flagged'):
        notes.append('receipt_errors did not report duplicate_receipt')

    if inject == 'unexpected_comparison_receipt' and not extra.get('unexpected_receipt_flagged'):
        notes.append('receipt_errors did not report unexpected_receipt')

    if inject == 'corrupt_receipt_observed_value' and not extra.get('parent_caught_value_mismatch'):
        notes.append('parent reconciliation did not catch value mismatch with zero missing/extra keys')

    if inject == 'collide_empty_assignment_witness_population' and not extra.get('witness_population_separated'):
        notes.append('fixed-branch witness/population collision accounting did not separate COMPARED_W=1 from COMPARED_A=0')

    if inject == 'corrupt_receipt_recording_digest' and not extra.get('recording_digest_mismatch_flagged'):
        notes.append('receipt_errors did not report recording_digest_mismatch on tampered tweaks digest')

    if inject == 'drop_template_from_both_expected_and_production' and not extra.get('roster_missing_names_dropped_template'):
        notes.append('REFUSE_TEMPLATE_ROSTER did not name PRESSURE_FOE_NONHOLDER in population.roster_missing')

    if row_spec['expect_code'] == 'REFUSE_READER_ROSTER' and detail:
        roster_details = [r for u in units for r in ((u.get('compare') or {}).get('roster') or ())]
        if not roster_details:
            notes.append('no roster detail entries recorded in guard_units.jsonl')
        else:
            want_kind = detail.get('kind')
            if want_kind and not any(d.get('kind') == want_kind for d in roster_details):
                notes.append(f'REFUSE_READER_ROSTER detail did not report kind={want_kind!r}')
            want_exp = detail.get('expected_move')
            want_obs = detail.get('observed_move')
            if want_exp and not any(want_exp in (d.get('expected_ids') or ()) for d in roster_details):
                notes.append(f'REFUSE_READER_ROSTER detail did not name expected move {want_exp!r}')
            if want_obs and not any(want_obs in (d.get('observed_ids') or ()) for d in roster_details):
                notes.append(f'REFUSE_READER_ROSTER detail did not name observed move {want_obs!r}')

    return not notes, notes


# ------------------------------------------------------------------------------------------------ historical negatives
def _check_copied_sequence(sim_result: dict, copied_spec: dict, member_name: str) -> tuple[bool, dict]:
    """Verify the repeated-Transform witness preserves the real 15 and the simulator-measured copied-slot deduction
    (5 -> 3 or 5 -> 4) BEFORE the second transformInto replaces the copied slots."""
    b_idx = int(copied_spec['boundary'])
    move = copied_spec['move']
    want_real = int(copied_spec['real_pp'])
    want_copied_before = int(copied_spec['copied_pp_before'])
    want_copied_after = int(copied_spec['copied_pp_after'])
    boundaries = sim_result.get('boundaries') or []
    if b_idx + 1 >= len(boundaries):
        return False, {'error': f'missing boundary {b_idx} or {b_idx + 1}'}
    boundary = boundaries[b_idx]
    next_boundary = boundaries[b_idx + 1]
    p1 = boundary['truth']['p1']
    mon = next((v for k, v in p1.items() if k.casefold() == member_name.casefold()), None)
    if mon is None:
        return False, {'error': f'member {member_name!r} absent at boundary {b_idx}'}
    base_pp = next((pp for m, pp, _ in mon.get('base') or () if m == move), None)
    current_pp = next((pp for m, pp, _, _ in mon.get('current') or () if m == move), None)
    active_moves = ((boundary.get('request') or {}).get('active') or [{}])[0].get('moves') or []
    req_pp = next((m.get('pp') for m in active_moves if m.get('id') == move), None)

    next_p1 = next_boundary['truth']['p1']
    next_mon = next((v for k, v in next_p1.items() if k.casefold() == member_name.casefold()), None)
    next_base_pp = (
        next((pp for m, pp, _ in next_mon.get('base') or () if m == move), None)
        if next_mon is not None else None
    )

    # Locate the second Transform event (after boundary b_idx, before boundary b_idx + 1) and measure the copied-slot
    # deductPP payment(s) occurring strictly before transformInto overwrites moveSlots. Under Event Schema v2, compare
    # actors by (side, member), verify each pay event's slot >= 0, paid >= 1, pp_before - pp_after == paid, chained
    # pp_after -> pp_before (including Pressure surcharge pay events linked mutually via surcharge_of <-> surcharge_seq),
    # unchanged real base_before == base_after == want_real, and corroborate with xform2.moves_before.
    events = sim_result.get('events') or []
    events_by_seq = {e.get('seq'): e for e in events if 'seq' in e}
    sets_p1 = ((sim_result.get('sets') or {}).get('p1')) or []
    member_index = next(
        (i for i, s in enumerate(sets_p1) if isinstance(s, dict) and str(s.get('name', '')).casefold() == member_name.casefold()),
        None,
    )

    def _is_ours(e_mon):
        if not isinstance(e_mon, dict) or e_mon.get('side') != 'p1':
            return False
        if member_index is not None and 'member' in e_mon:
            return e_mon.get('member') == member_index
        return str(e_mon.get('name', '')).casefold() == member_name.casefold()

    use_tseq = ('tseq' in boundary and 'tseq' in next_boundary)
    b_pos = boundary['tseq'] if use_tseq else boundary.get('at', 0)
    next_pos = next_boundary['tseq'] if use_tseq else next_boundary.get('at', float('inf'))

    def _ev_pos(e):
        return e.get('tseq', -1) if use_tseq else e.get('at', -1)

    xform2 = next((
        e for e in events
        if e.get('k') == 'transform' and e.get('ok') is True and _is_ours(e.get('mon'))
        and b_pos <= _ev_pos(e) <= next_pos
    ), None)
    copied_pays = []
    if xform2 is not None:
        xform_seq = xform2.get('seq', float('inf'))
        xform_pos = _ev_pos(xform2)
        copied_pays = [
            e for e in events
            if e.get('k') == 'pay' and e.get('copied') is True and e.get('move') == move
            and int(e.get('slot', 0)) >= 0
            and _is_ours(e.get('mon'))
            and b_pos <= _ev_pos(e) <= xform_pos
            and e.get('seq', float('inf')) < xform_seq
        ]

    pay_chain_ok = bool(copied_pays)
    prev_after = None
    for e in copied_pays:
        paid = e.get('paid')
        if type(paid) is not int or paid < 1:
            pay_chain_ok = False
            break
        if 'pp_before' in e and 'pp_after' in e:
            if e['pp_before'] - e['pp_after'] != paid:
                pay_chain_ok = False
                break
            if prev_after is not None and e['pp_before'] != prev_after:
                pay_chain_ok = False
                break
            prev_after = e['pp_after']
        if 'base_before' in e and 'base_after' in e and int(e.get('base_slot', -1)) >= 0:
            if e['base_before'] != e['base_after'] or e['base_before'] != want_real:
                pay_chain_ok = False
                break
        surcharge_of = e.get('surcharge_of')
        if surcharge_of:
            for pseq in surcharge_of:
                pev = events_by_seq.get(pseq)
                if (pev is None or pev.get('k') != 'pressure'
                        or pev.get('surcharge_seq') != e.get('seq')
                        or int(pev.get('extra') or 0) <= 0):
                    pay_chain_ok = False
                    break
            if not pay_chain_ok:
                break

    copied_paid = sum(int(e.get('paid') or 0) for e in copied_pays) if copied_pays else None
    measured_before = (copied_pays[0].get('pp_before', current_pp) if copied_pays else None)
    measured_after = (
        copied_pays[-1].get('pp_after', current_pp - copied_paid)
        if (copied_pays and current_pp is not None and copied_paid is not None) else None
    )

    corroborated_before_replace = None
    moves_before_ok = True
    if xform2 is not None and isinstance(xform2.get('moves_before'), list) and copied_pays:
        slot_idx = int(copied_pays[-1].get('slot', -1))
        mb = xform2['moves_before']
        if 0 <= slot_idx < len(mb) and mb[slot_idx][0] == move:
            corroborated_before_replace = mb[slot_idx][1]
            moves_before_ok = (corroborated_before_replace == want_copied_after)
        else:
            moves_before_ok = False

    ok = (
        base_pp == want_real
        and next_base_pp == want_real
        and current_pp == want_copied_before
        and req_pp == want_copied_before
        and xform2 is not None
        and pay_chain_ok
        and copied_paid is not None
        and copied_paid > 0
        and measured_before == want_copied_before
        and (measured_before - copied_paid) == want_copied_after
        and measured_after == want_copied_after
        and moves_before_ok
    )
    return ok, {
        'boundary': b_idx,
        'base_pp': base_pp,
        'next_base_pp': next_base_pp,
        'current_pp': current_pp,
        'request_pp': req_pp,
        'copied_paid': copied_paid,
        'measured_copied_before': measured_before,
        'measured_copied_after': measured_after,
        'corroborated_moves_before_pp': corroborated_before_replace,
        'expected_real_pp': want_real,
        'expected_copied_pp_before': want_copied_before,
        'expected_copied_pp_after': want_copied_after,
    }


def _check_negative_reason(sim_result: dict, spec: dict, inputs: Inputs) -> tuple[bool, str | None]:
    """Verify c2950dbbb's OwnMoveState returns pp=None with the exact registered invalidity reason."""
    from gpu_engine import a2_source_guard as G
    F = fixture_readers()
    neg_mod = F.load_negative_own_moves()
    catalog = F.census_catalog(inputs.census)
    boundary = sim_result['boundaries'][int(spec['boundary'])]
    prefix = tuple(sim_result['lines'][:boundary['line'] + 1])
    history = neg_mod.OwnMoveHistory(simulator_revision=G.MECHANICS_REVISION)
    states = history.states(prefix, boundary['request'], maximum_pp=lambda k: catalog.top.get(k, 0))
    state = next((s for s in states if s.ident == spec['member'].casefold()), None)
    if state is None:
        return False, None
    return (state.pp is None and state.reason == spec['observed_reason']), state.reason


def _run_negative(spec: dict, harness, root: Path, inputs: Inputs, sim_cache: _SimCache, negative: dict, head: dict) -> dict:
    """Run one registered per-context historical negative on the pinned re-simulated battle through ``harness.run_v3``
    against both c2950dbbb and the integrated head."""
    branch = spec['branch']
    context = spec['context']
    want_refusal = f'REFUSE_READER_MISMATCH_{branch}'
    tpl_name = inputs.B.template_name(inputs.B.BY_NAME[branch], context)
    required_readers = list(spec.get('readers') or ('own_moves', 'wire'))
    required_boundaries = [int(spec['boundary'])] + [int(b) for b in (spec.get('also_boundaries') or ())]
    scripts = {tpl_name: inputs.S.SCRIPTS[tpl_name]}
    pinned_branches = _pinned_only_branches(inputs.B, branch, context)
    pinned_expected = {
        'assignments': [(branch, context, ())],
        'impossible': [],
        'absent': {},
        'absence_reopened': {},
        'refusals': [],
    }
    witnesses = inputs.witnesses_for(tpl_name, sim_cache=sim_cache)
    pinned_spec = _pinned_branch_spec(inputs, branch, context)

    captured = []

    def sim_capture(jobs):
        results = sim_cache.simulate(jobs)
        captured.extend(results)
        return results

    code, doc, neg_units = _run_v3(
        harness, root, inputs, names=(branch,), readers=negative,
        simulate=sim_capture, scripts=scripts, branches=pinned_branches,
        expected=pinned_expected, witnesses=witnesses, branch_spec=pinned_spec,
    )
    head_code, head_doc, head_units = _run_v3(
        harness, root, inputs, names=(branch,), readers=head,
        simulate=sim_cache.simulate, scripts=scripts, branches=pinned_branches,
        expected=pinned_expected, witnesses=witnesses, branch_spec=pinned_spec,
    )

    got = list(doc.get('refusals') or [])
    head_refusals = list(head_doc.get('refusals') or [])
    want_assignment = spec.get('assignment') or f'{tpl_name}|-'

    matched_units = [u for u in neg_units if u.get('template') == tpl_name and u.get('assignment') == want_assignment]
    all_mismatches = [m for u in matched_units for m in ((u.get('compare') or {}).get('mismatches') or ())]

    tuple_checks = []
    tuples_ok = bool(matched_units)
    for b_idx in required_boundaries:
        for reader_name in required_readers:
            hit = next((
                m for m in all_mismatches
                if m.get('reader') == reader_name
                and m.get('boundary') == b_idx
                and str(m.get('member') or '').casefold() == str(spec['member']).casefold()
                and m.get('move') == spec['move']
                and m.get('expected') == spec['expected_pp']
                and m.get('observed') == spec['observed_pp']
                and (m.get('observed') is not None) == bool(spec.get('observed_valid', spec['observed_pp'] is not None))
            ), None)
            tuple_checks.append({
                'reader': reader_name,
                'boundary': b_idx,
                'matched': hit is not None,
                'observed': hit,
            })
            if hit is None:
                tuples_ok = False

    sim_res = captured[-1] if captured else None

    copied_ok, copied_detail = True, None
    if spec.get('copied_sequence'):
        if sim_res is None:
            copied_ok, copied_detail = False, {'error': 'pinned battle result not captured'}
        else:
            copied_ok, copied_detail = _check_copied_sequence(sim_res, spec['copied_sequence'], spec['member'])

    reason_ok, reason_got = True, None
    if spec.get('observed_reason'):
        if sim_res is None:
            reason_ok, reason_got = False, None
        else:
            reason_ok, reason_got = _check_negative_reason(sim_res, spec, inputs)

    head_matched = [u for u in head_units if u.get('template') == tpl_name and u.get('assignment') == want_assignment]
    head_mismatches = [m for u in head_matched for m in ((u.get('compare') or {}).get('mismatches') or ())]
    head_ok = (head_code == 0 and not head_refusals and not head_mismatches and bool(head_matched))

    c2950_ok = (
        code == 2
        and want_refusal in got
        and 'REFUSE_READER_ERROR' not in got
        and tuples_ok
        and copied_ok
        and reason_ok
    )
    return {
        'negative': spec['label'],
        'branch': branch,
        'context': context,
        'template': tpl_name,
        'assignment': want_assignment,
        'variant_id': spec.get('variant_id'),
        'reader': 'c2950dbbb',
        'code': code,
        'must_refuse_with': want_refusal,
        'refusals': got,
        'error': doc.get('error'),
        'expected_tuple': {
            'member': spec['member'],
            'boundary': spec['boundary'],
            'also_boundaries': spec.get('also_boundaries') or [],
            'move': spec['move'],
            'expected_pp': spec['expected_pp'],
            'observed_pp': spec['observed_pp'],
            'expected_valid': spec.get('expected_valid', True),
            'observed_valid': spec.get('observed_valid', spec['observed_pp'] is not None),
        },
        'tuple_checks': tuple_checks,
        'copied_sequence': copied_detail,
        'observed_reason': reason_got,
        'mismatches': all_mismatches[:8],
        'c2950_ok': c2950_ok,
        'head': {
            'code': head_code,
            'refusals': head_refusals,
            'mismatches': head_mismatches[:6],
            'ok': head_ok,
        },
        'ok': c2950_ok and head_ok,
    }


# ------------------------------------------------------------------------------------------------ the entry point
def run_prerequisites(harness, source=None, *, mechanics_root: Path | str | None = None) -> dict:
    """The registered mutation roster and exact per-context historical negatives against ``harness`` (the diagnostic
    module). Returns ``{passed, baseline, mutations, negatives, error, roster_sha256}``.

    ``passed`` is True only when:
    - the frozen roster loads cleanly with no duplicates or omitted mandatory contexts;
    - the baseline passes with its independently stated expected key population, reader roster, registered witnesses,
      and real adapter leg;
    - the set of executed mutation row names equals the roster's set exactly and every row produces its intended
      refusal code(s) with no forbidden codes;
    - the set of executed historical negatives equals the roster's set exactly, every negative exhibits its exact
      failing tuple (including invalidity and separate copied/real identities) at c2950dbbb, and the integrated head
      passes the same re-simulated battles.
    """
    result = {
        'passed': False,
        'baseline': None,
        'mutations': [],
        'negatives': [],
        'error': None,
        'roster_sha256': None,
    }
    try:
        from gpu_engine import a2_source_guard as G
        from gpu_engine import a2_source_guard_run as R
        if not hasattr(harness, 'run_v3'):
            raise Missing('diagnostic harness does not expose run_v3')
        inputs = Inputs()
        result['roster_sha256'] = inputs.roster_sha256
        registered_injectors = {r['inject'] for r in inputs.roster['mutations']}
        if registered_injectors != INJECTORS:
            raise Missing(
                f'injector mismatch against roster: missing={sorted(registered_injectors - INJECTORS)} '
                f'extra={sorted(INJECTORS - registered_injectors)}'
            )
        root = _mechanics_root(source, mechanics_root=mechanics_root)
        sim_cache = _SimCache(root, workers=2)
        F = fixture_readers()
        head = F.head_readers(inputs.census, None, source)
        negative = F.negative_readers(inputs.census, None)

        baseline_adapter_inputs = {}

        def record_baseline_adapter(rep_units, rep_results, readers, maximum_pp, actionable):
            baseline_adapter_inputs.update(
                units=rep_units, results=rep_results, readers=readers, maximum_pp=maximum_pp, actionable=actionable,
            )
            return _noop_adapter(rep_units, rep_results, readers, maximum_pp, actionable)

        base_code, base_doc, base_units = _run_v3(
            harness, root, inputs, readers=head, sim_cache=sim_cache, adapter=record_baseline_adapter,
        )
        base_refusals = list(base_doc.get('refusals') or [])

        adapter_holder: dict = {}
        for row_spec in inputs.roster['mutations']:
            name = row_spec['row']
            required_codes = list(dict.fromkeys([row_spec['expect_code']] + list(row_spec.get('require_codes') or ())))
            forbid = list(row_spec['forbid_codes'])
            try:
                m_code, m_doc, m_units, extra = _run_mutation(
                    row_spec, harness, root, inputs, sim_cache, head, adapter_holder, source=source,
                )
            except Exception as error:   # noqa: BLE001 - the checker must refuse, not crash
                result['mutations'].append({
                    'row': name,
                    'kind': row_spec['kind'],
                    'inject': row_spec['inject'],
                    'code': None,
                    'expect_code': row_spec['expect_code'],
                    'must_refuse_with': required_codes,
                    'forbid_codes': forbid,
                    'refusals': [],
                    'crashed': f'{type(error).__name__}: {error}',
                    'ok': False,
                })
                continue
            got = list(m_doc.get('refusals') or [])
            forbidden = [r for r in got if _matches_forbidden(r, forbid)]
            detail_ok, detail_notes = _check_mutation_detail(row_spec, m_doc, m_units, extra)
            ok = (
                m_code == 2
                and all(c in got and c not in base_refusals for c in required_codes)
                and not forbidden
                and detail_ok
            )
            result['mutations'].append({
                'row': name,
                'kind': row_spec['kind'],
                'inject': row_spec['inject'],
                'code': m_code,
                'expect_code': row_spec['expect_code'],
                'must_refuse_with': required_codes,
                'forbid_codes': forbid,
                'refusals': got,
                'forbidden': forbidden,
                'detail_notes': detail_notes,
                'extra': extra,
                'error': m_doc.get('error'),
                'ok': ok,
            })

        for neg_spec in inputs.roster['negatives']:
            try:
                neg_row = _run_negative(neg_spec, harness, root, inputs, sim_cache, negative, head)
            except Exception as error:   # noqa: BLE001
                result['negatives'].append({
                    'negative': neg_spec['label'],
                    'branch': neg_spec['branch'],
                    'context': neg_spec['context'],
                    'crashed': f'{type(error).__name__}: {error}',
                    'ok': False,
                })
                continue
            result['negatives'].append(neg_row)

        if 'catalog' not in adapter_holder:
            from gpu_engine import a2_source_census as C
            bound = source if source is not None else C.bound_source(SET_SOURCE, root)[0]
            adapter_holder['catalog'] = G.compile_self_moves_catalog(bound, root, root)
        baseline_adapter_doc = R.adapter_leg(
            baseline_adapter_inputs['units'],
            baseline_adapter_inputs['results'],
            adapter_holder['catalog'],
            baseline_adapter_inputs['readers'],
            baseline_adapter_inputs['maximum_pp'],
            baseline_adapter_inputs['actionable'],
        )
        result['baseline'] = _verify_baseline(inputs, base_code, base_doc, base_units, baseline_adapter_doc)

        equality_errors = check_roster_equality(inputs.roster, result['mutations'], result['negatives'])
        if equality_errors:
            result['error'] = '; '.join(equality_errors)
            return result
    except Exception as error:   # noqa: BLE001 - any failure to run the prerequisites fails them
        result['error'] = f'{type(error).__name__}: {error}'
        return result

    result['passed'] = (
        result['error'] is None
        and bool(result['roster_sha256'])
        and result['baseline']['ok']
        and all(r['ok'] for r in result['mutations'])
        and all(r['ok'] for r in result['negatives'])
    )
    return result


# ------------------------------------------------------------------------------------------------ unittest view
class SourceGuardPrerequisites(unittest.TestCase):
    result = None

    @classmethod
    def setUpClass(cls):
        from gpu_engine import a2_source_guard_diagnostic as D
        cls.result = run_prerequisites(D)

    def _dump(self):
        return json.dumps(self.result, indent=1, default=str)[:8000]

    def test_runs(self):
        self.assertIsNone(self.result['error'], self._dump())
        self.assertEqual(self.result['roster_sha256'], _file_sha256(ROSTER))

    def test_baseline_passes_with_exact_coverage(self):
        self.assertTrue(self.result['baseline'] and self.result['baseline']['ok'], self._dump())

    def test_baseline_independently_asserts_key_population_and_reader_roster(self):
        base = self.result['baseline']
        self.assertIsNotNone(base)
        self.assertEqual(base['readers_exercised'], ['own_moves', 'wire'])
        self.assertEqual(base['keys']['expected'], base['independent_expected_keys'])
        self.assertEqual(base['keys']['observed'], base['independent_expected_keys'])
        self.assertEqual(base['independent_expected_keys'], base['roster_expected_keys'])
        self.assertTrue(base['assignments_match'])
        self.assertTrue(base['all_reached'])
        self.assertTrue(base['per_template_ok'])
        self.assertTrue(base['unit_roster_ok'])
        self.assertTrue(base['adapter_leg']['ok'])

    def test_every_mutation_refuses_with_its_named_code(self):
        self.assertTrue(self.result['mutations'], self._dump())
        roster, _ = load_roster()
        self.assertEqual({r['row'] for r in self.result['mutations']}, {r['row'] for r in roster['mutations']})
        for row in self.result['mutations']:
            with self.subTest(row=row['row']):
                self.assertTrue(row['ok'], json.dumps(row, default=str))

    def test_the_historical_negatives_refuse_by_branch_at_c2950dbbb(self):
        roster, _ = load_roster()
        self.assertEqual(len(self.result['negatives']), len(roster['negatives']), self._dump())
        for row in self.result['negatives']:
            with self.subTest(negative=row['negative'], context=row.get('context')):
                self.assertTrue(row['ok'], json.dumps(row, default=str))

    def test_roster_set_equality_refuses_missing_extra_duplicate_and_omitted_context(self):
        from gpu_engine import a2_source_guard_branches as B
        roster, _ = load_roster()

        missing_errors = check_roster_equality(roster, self.result['mutations'][:-1], self.result['negatives'])
        self.assertTrue(missing_errors)

        extra_errors = check_roster_equality(
            roster, self.result['mutations'] + [{'row': 'unregistered_extra_row'}], self.result['negatives']
        )
        self.assertTrue(extra_errors)

        dup_doc = copy.deepcopy(roster)
        dup_doc['mutations'].append(copy.deepcopy(dup_doc['mutations'][0]))
        with self.assertRaises(Missing):
            validate_roster(dup_doc, B)

        omitted_ctx = copy.deepcopy(roster)
        omitted_ctx['negatives'] = [n for n in omitted_ctx['negatives']
                                    if not (n['branch'] == 'PURSUIT_SWITCH' and n['context'] == 'pressure')]
        with self.assertRaises(Missing):
            validate_roster(omitted_ctx, B)

        anchor_doc = copy.deepcopy(roster)
        anchor_doc['mutations'].append({
            'row': 'missing_device_anchor',
            'kind': 'device_anchor',
            'inject': 'omit_anchor',
            'expect_code': 'REFUSE_MISSING_DEVICE_ANCHOR',
            'forbid_codes': [],
        })
        with self.assertRaises(Missing):
            validate_roster(anchor_doc, B)

    def test_the_census_subset_holds_every_role_of_every_prerequisite_template(self):
        """Fixture completeness is DERIVED: every pinned role, alternative setup row, and bench pool entry of every
        prerequisite script must be in the census subset."""
        inputs = Inputs()
        branches = BASELINE_BRANCHES + tuple(branch for _, branch in NEGATIVES) + MUTATION_EXTRA_BRANCHES
        rows = {r['variant_id'] for r in inputs.census['rows']}
        missing = {}
        for name, script in inputs.scripts_for(*branches).items():
            pinned = set(script.roles.values()) | {v for vs in (script.alts or {}).values() for v in vs}
            self.assertTrue(pinned, f'{name} pins no census rows')
            if pinned - rows:
                missing[f'script:{name}'] = sorted(pinned - rows)
        for pool_name, pool in (('P1_BENCH', inputs.S.P1_BENCH), ('P2_BENCH', inputs.S.P2_BENCH)):
            if set(pool) - rows:
                missing[pool_name] = sorted(set(pool) - rows)
        self.assertEqual(missing, {}, 'census subset lacks rows the prerequisite scripts pin')
        for row in inputs.census['rows']:
            for move in row['moves']:
                self.assertTrue((inputs.census['tokens']['moves'].get(move) or {}).get('signature'), move)
            self.assertTrue((inputs.census['tokens']['abilities'].get(row['ability']) or {}).get('signature'), row['ability'])
            self.assertTrue((inputs.census['tokens']['items'].get(row['item']) or {}).get('signature'), row['item'])
        self.assertTrue((inputs.census['tokens']['moves'].get('struggle') or {}).get('signature'), 'struggle')

    def test_the_census_subset_matches_bound_census_byte_for_byte(self):
        census_env = os.environ.get('A2_GUARD_CENSUS')
        if not census_env:
            self.skipTest('A2_GUARD_CENSUS not set to a bound source_census.json')
        census_path = Path(census_env)
        if not census_path.is_file():
            self.skipTest('A2_GUARD_CENSUS does not point to an existing file')
        from scripts import a2_source_guard_census_subset as CS
        bound = json.loads(census_path.read_text(encoding='utf-8'))
        fixture_text = CS.FIXTURE.read_text(encoding='utf-8')
        fixture = json.loads(fixture_text)
        canon = lambda v: json.dumps(v, sort_keys=True, separators=(',', ':'))
        bound_rows = {r['variant_id']: r for r in bound['rows']}
        for row in fixture['rows']:
            vid = row['variant_id']
            self.assertIn(vid, bound_rows)
            self.assertEqual(canon(row), canon(bound_rows[vid]), f'row {vid!r} differs from bound census')
        for group in ('moves', 'abilities', 'items'):
            for token, entry in fixture['tokens'][group].items():
                self.assertIn(token, bound['tokens'][group])
                self.assertEqual(
                    canon(entry.get('signature')),
                    canon(bound['tokens'][group][token].get('signature')),
                    f'{group}:{token}',
                )
        self.assertEqual(fixture_text, CS.render(CS.subset(bound, fixture['subset_of_census_sha256'])))

    def test_the_negative_reader_is_the_c2950dbbb_blob(self):
        F = fixture_readers()
        self.assertEqual(F.git_blob_sha1(F.NEGATIVE_OWN_MOVES.read_bytes()), F.NEGATIVE_BLOB)


class SourceGuardMutationRosterContractTests(unittest.TestCase):
    """Self-tests of the roster enforcement, baseline verification, and copied-slot identity checks."""

    def test_verify_baseline_refuses_exit_zero_with_wrong_keys_or_readers(self):
        inputs = Inputs()
        spec = inputs.roster['baseline']
        good_units = (
            [{'template': b, 'assignment': f'{b}|-', 'boundaries': 2} for b in spec['branches']]
            + [{'template': b, 'assignment': f'{b}|FOE={vid}', 'boundaries': 2}
               for b in spec['branches'] for vid in spec['assignments'][b]]
        )
        good_doc = {
            'qualifying': False,
            'refusals': [],
            'outcomes': {'REACHED': 27},
            'readers_exercised': ['own_moves', 'wire'],
            'reader_keys': {'expected': 2592, 'observed': 2592, 'missing': 0, 'extra': 0, 'duplicate': 0,
                            'mismatches': 0, 'roster': 0, 'errors': 0, 'effective': 0},
        }
        good_adapter = {'units': 4, 'expected_keys': 96, 'observed_keys': 96, 'difference_count': 0, 'refusals': []}
        self.assertTrue(_verify_baseline(inputs, 0, good_doc, good_units, good_adapter)['ok'])

        bad_roster = copy.deepcopy(good_units)
        bad_roster[2]['assignment'] = 'PRESSURE_FOE_HOLDER|FOE=unexpected-variant'
        self.assertFalse(_verify_baseline(inputs, 0, good_doc, bad_roster, good_adapter)['ok'])

        bad_readers = copy.deepcopy(good_doc)
        bad_readers['readers_exercised'] = ['own_moves']
        self.assertFalse(_verify_baseline(inputs, 0, bad_readers, good_units, good_adapter)['ok'])

        bad_keys = copy.deepcopy(good_doc)
        bad_keys['reader_keys']['expected'] = 2300
        bad_keys['reader_keys']['observed'] = 2300
        self.assertFalse(_verify_baseline(inputs, 0, bad_keys, good_units, good_adapter)['ok'])

        bad_qual = copy.deepcopy(good_doc)
        bad_qual['qualifying'] = True
        self.assertFalse(_verify_baseline(inputs, 0, bad_qual, good_units, good_adapter)['ok'])

        bad_adapter = dict(good_adapter, refusals=['REFUSE_ADAPTER_KEYSET_MISSING'])
        self.assertFalse(_verify_baseline(inputs, 0, good_doc, good_units, bad_adapter)['ok'])

    def test_copied_sequence_check_distinguishes_real_15_and_copied_5_and_catches_corruption(self):
        def _sim_v2(pressure: bool):
            actor = {'side': 'p1', 'member': 0, 'name': 'Ditto'}
            events = [
                {'k': 'pay', 'at': 12, 'tseq': 12, 'seq': 3, 'mon': actor, 'move': 'transform',
                 'slot': 0, 'base_slot': 0, 'paid': 1, 'pp_before': 5, 'pp_after': 4,
                 'base_before': 15, 'base_after': 15, 'copied': True, 'surcharge_of': []},
            ]
            if pressure:
                events += [
                    {'k': 'pressure', 'at': 13, 'tseq': 13, 'seq': 4, 'user': actor, 'move': 'transform',
                     'extra': 1, 'surcharge_seq': 5, 'charged_move': 'transform', 'charged_slot': 0},
                    {'k': 'pay', 'at': 13, 'tseq': 14, 'seq': 5, 'mon': actor, 'move': 'transform',
                     'slot': 0, 'base_slot': 0, 'paid': 1, 'pp_before': 4, 'pp_after': 3,
                     'base_before': 15, 'base_after': 15, 'copied': True, 'surcharge_of': [4]},
                ]
            after_pp = 3 if pressure else 4
            events.append({
                'k': 'transform', 'at': 14, 'tseq': 15, 'seq': 6, 'mon': actor, 'ok': True,
                'moves_before': [['transform', after_pp, 5]], 'moves': [['surf', 5, 24]],
            })
            return {
                'sets': {'p1': [{'name': 'Ditto'}]},
                'boundaries': [
                    {'at': 5, 'tseq': 5, 'request': {}, 'truth': {'p1': {'Ditto': {'base': [['transform', 16, 16]], 'current': [['transform', 16, 16, False]]}}}},
                    {
                        'at': 10, 'tseq': 10,
                        'request': {'active': [{'moves': [{'id': 'transform', 'pp': 5, 'maxpp': 16}]}]},
                        'truth': {'p1': {'Ditto': {'base': [['transform', 15, 16]], 'current': [['transform', 5, 16, False]]}}},
                    },
                    {
                        'at': 20, 'tseq': 20,
                        'request': {'active': [{'moves': [{'id': 'surf', 'pp': 5, 'maxpp': 24}]}]},
                        'truth': {'p1': {'Ditto': {'base': [['transform', 15, 16]], 'current': [['surf', 5, 24, False]]}}},
                    },
                ],
                'events': events,
            }

        spec_pressure = {'boundary': 1, 'move': 'transform', 'real_pp': 15, 'copied_pp_before': 5, 'copied_pp_after': 3}
        ok, detail = _check_copied_sequence(_sim_v2(True), spec_pressure, 'ditto')
        self.assertTrue(ok, detail)
        self.assertEqual(detail['base_pp'], 15)
        self.assertEqual(detail['current_pp'], 5)
        self.assertEqual(detail['request_pp'], 5)
        self.assertEqual(detail['measured_copied_after'], 3)
        self.assertEqual(detail['corroborated_moves_before_pp'], 3)

        # Changing copied_pp_after alone (3 -> 4) must fail on Pressure; plain (5 -> 4) passes and fails for 3.
        spec_plain = {'boundary': 1, 'move': 'transform', 'real_pp': 15, 'copied_pp_before': 5, 'copied_pp_after': 4}
        self.assertFalse(_check_copied_sequence(_sim_v2(True), spec_plain, 'ditto')[0])
        self.assertTrue(_check_copied_sequence(_sim_v2(False), spec_plain, 'ditto')[0])
        self.assertFalse(_check_copied_sequence(_sim_v2(False), spec_pressure, 'ditto')[0])

        # Broken mutual surcharge link (surcharge_of -> pressure.surcharge_seq) must fail.
        bad_link = _sim_v2(True)
        bad_link['events'][1]['surcharge_seq'] = None
        self.assertFalse(_check_copied_sequence(bad_link, spec_pressure, 'ditto')[0])

        # Missing copied-slot payment event before transformInto must fail even when moves_before shows 3.
        no_pay = _sim_v2(True)
        no_pay['events'] = [e for e in no_pay['events'] if e['k'] != 'pay']
        self.assertFalse(_check_copied_sequence(no_pay, spec_pressure, 'ditto')[0])

        # Corroborating moves_before mismatching the pay chain must fail.
        bad_mb = _sim_v2(True)
        bad_mb['events'][-1]['moves_before'] = [['transform', 4, 5]]
        self.assertFalse(_check_copied_sequence(bad_mb, spec_pressure, 'ditto')[0])

        corrupted = _sim_v2(True)
        corrupted['boundaries'][1]['request']['active'][0]['moves'][0]['pp'] = 15
        ok_bad, detail_bad = _check_copied_sequence(corrupted, spec_pressure, 'ditto')
        self.assertFalse(ok_bad, detail_bad)

    def test_forbidden_matcher_handles_exact_and_prefix_codes(self):
        self.assertTrue(_matches_forbidden('REFUSE_READER_MISMATCH_PRESSURE_FOE_HOLDER', ['REFUSE_READER_MISMATCH_']))
        self.assertTrue(_matches_forbidden('REFUSE_READER_ERROR', ['REFUSE_READER_ERROR']))
        self.assertFalse(_matches_forbidden('REFUSE_KEYSET_MISSING', ['REFUSE_READER_MISMATCH_', 'REFUSE_READER_ERROR']))

    def test_roster_validation_rejects_bad_schema_and_omitted_plain_context(self):
        from gpu_engine import a2_source_guard_branches as B
        roster, _ = load_roster()

        bad_schema = copy.deepcopy(roster)
        bad_schema['schema'] = 'wrong'
        with self.assertRaises(Missing):
            validate_roster(bad_schema, B)

        omitted_plain = copy.deepcopy(roster)
        omitted_plain['negatives'] = [n for n in omitted_plain['negatives']
                                      if not (n['branch'] == 'PURSUIT_SWITCH' and n['context'] == 'plain')]
        with self.assertRaises(Missing):
            validate_roster(omitted_plain, B)

        # Removing an entire historical negative family must also be refused.
        omitted_family = copy.deepcopy(roster)
        omitted_family['negatives'] = [n for n in omitted_family['negatives'] if n['branch'] != 'PURSUIT_SWITCH']
        with self.assertRaises(Missing):
            validate_roster(omitted_family, B)

        omitted_restore = copy.deepcopy(roster)
        omitted_restore['negatives'] = [n for n in omitted_restore['negatives'] if n['branch'] != 'OWN_TRANSFORM_RECOPY_RESTORE']
        with self.assertRaises(Missing):
            validate_roster(omitted_restore, B)

        dup_neg = copy.deepcopy(roster)
        dup_neg['negatives'].append(copy.deepcopy(dup_neg['negatives'][0]))
        with self.assertRaises(Missing):
            validate_roster(dup_neg, B)


if __name__ == '__main__':
    unittest.main()
