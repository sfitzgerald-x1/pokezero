"""December observation parity: replay the gate's games and compare what each reader shows the model.

For every decision of both seats, three views are built over the SAME simulator game:

- D, the integrated training path. The game is advanced by the qualified collector's own tick
  (v2_collector.RefillCollector, one lane, a one-game roster), so the D rows are collector output: requested,
  policy_valid, trainable, the opponent and hidden-target masks, the observation tensors and the compacted learner
  rows. The tick's actor is replaced by a forced actor (ForcedActor): its logits put all mass on the policy action
  whose routed engine action equals the action the gate's driver chose, so the collector plays the gate's game. The
  forced actor touches only the actor's logits and values, never an observation, mask or row selection rule.
- W, each seat's own owning stream: the seat's channel of the simulator's log (gpu_engine.a2_wire.owner_channels,
  checked against the simulator's player streams at every step) and its own request, folded by
  gpu_engine.device_protocol_reference.
- P, the Python owner encoder over the same channel and request (pokezero.showdown with pokezero.belief).

Bridge games are replayed through gpu_engine.fidelity.run_one_game with the gate's settings and address law; the
gate's own step observer (pin_gate.GameStepObserver) recomputes the pair's comparison digest, which must equal the
bound bridge row's digest, otherwise the pair is refused and nothing in it is compared.

Stage 1 (request ownership: requested, wait, forceSwitch, request kind, rows emitted, legal set) is compared first
at every boundary; an ownership difference stops tensor comparison at that coordinate.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import NamedTuple

import numpy as np

from . import a2_records as R
from . import a2_wire as wire

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_RUN = 'pokezero.observation_parity_run.v1'
# The qualifying W and P readers must be built through the production declared-source constructor (named by the
# registration); until then this runner's own construction is labelled and every run is non-qualifying.
SOURCE_BINDING = 'MISMATCH'
# The registered anchor applicability and its plan copy (prefixes as registered; full digests bind once frozen).
REGISTERED_APPLICABILITY_PREFIX = '0364a3f8'   # re-registered 19:41Z (plan 070a9b27); supersedes c96def45
REGISTERED_PLAN_PREFIX = '509b2da1'
QUALIFYING = False
SLEEP_CLAUSE_FORMAT = 'gen3customgame@@@sleepclausemod'
GATE_SETTINGS = dict(format_id=SLEEP_CLAUSE_FORMAT, turn_cap=200, request_cap=1000, full_state=True)
BRIDGE_MODULUS, BRIDGE_RESIDUE = 10, 3
FORCED_LOGIT = -1.0e30                # every policy action except the forced one; softmax gives it probability 1
FIRST_DIFF_CAP = 64                   # first differences kept per decision row (the count is always kept)
RECIPE_KEYS = ('self_moves', 'set_posterior_law', 'learner', 'category_vocabulary')
# The recipe's declared set-source pin (set_source.LINEAGES) and mechanics revision (never None on qualifying runs).
RECIPE_OPTIONAL = {'set_source': 'sets-24c80eef', 'mechanics_revision': '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7',
                   'set_source_root': None,   # the verified set-source checkout (None: the simulator root)
                   'development_source': None}   # 'from-root': development only, MISMATCH (no verified checkout)
# Fixed, non-secret placeholders for the actor archive identities a one-game roster needs (no archive is loaded).
FORCED_ARCHIVES = ('a2' * 32, 'a3' * 32)


# --------------------------------------------------------------------------------------------------------------------
# Execution: on CPU the engine step, the collector tick and the device encoder run op by op (they embed the engine
# tables and do not compile within memory); the owner readers' small fold, encode and append stay compiled.

_ENGINE = {'eager': True}


def engine_scope():
    """jax.disable_jit() around every engine-side call (initialise, observe, route, collector tick) when eager."""
    import jax
    from contextlib import nullcontext
    return jax.disable_jit() if _ENGINE['eager'] else nullcontext()


def scoped(fn):
    def call(*args, **kwargs):
        with engine_scope():
            return fn(*args, **kwargs)
    return call


# --------------------------------------------------------------------------------------------------------------------
# Recipe: the observation switches the training collector runs, compiled identically for D, W and P.

def load_recipe(path):
    """{'self_moves': bool, 'set_posterior_law': None|2|3, 'learner': 'selfplay'|'historical_p1'|'historical_p2',
    'category_vocabulary': {'path', 'sha256'}}: every key required, nothing else admitted."""
    document = json.loads(Path(path).read_text())
    if type(document) is not dict or not set(RECIPE_KEYS) <= set(document) <= set(RECIPE_KEYS) | set(RECIPE_OPTIONAL):
        raise ValueError(f'recipe needs exactly {RECIPE_KEYS} (optionally {sorted(RECIPE_OPTIONAL)})')
    document = dict(RECIPE_OPTIONAL, **document)
    if type(document['self_moves']) is not bool:
        raise ValueError('recipe self_moves must be a bool')
    if document['set_posterior_law'] not in (None, 2, 3) or type(document['set_posterior_law']) is bool:
        raise ValueError('recipe set_posterior_law must be null, 2 or 3')
    if document['learner'] not in ('selfplay', 'historical_p1', 'historical_p2'):
        raise ValueError('recipe learner must be selfplay, historical_p1 or historical_p2')
    vocab = document['category_vocabulary']
    if type(vocab) is not dict or set(vocab) != {'path', 'sha256'}:
        raise ValueError('recipe category_vocabulary must be {path, sha256}')
    blob = Path(vocab['path']).read_bytes()
    if hashlib.sha256(blob).hexdigest() != vocab['sha256']:
        raise ValueError('category vocabulary bytes differ from the recipe')
    return dict(document, recipe_sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())


def learner_mask(recipe):
    """The collector's learner seats for the recipe: both seats in SELFPLAY (train_both_seats), else the learner's."""
    return {'selfplay': (True, True), 'historical_p1': (True, False), 'historical_p2': (False, True)}[recipe['learner']]


# --------------------------------------------------------------------------------------------------------------------
# Readers: one catalog, one set of device tables, one W factory and one P configuration per run.

def a2_witness_law_prior(literal_source):
    """The witness runs' set_posterior_law prior (DISCLOSED in every receipt): uniform over each species' authored
    variants, Fraction(1, n), in source order. The hash-pinned K1 prior covers only the real public source, whose rows
    come from the generator weight table; a literal witness source has no generator rows. The witness tail is therefore
    compared under this uniform literal prior (parity of the law's code paths), and the true K1 tail is carried by the
    real-source bridge slice. Returns (prior, sha256 of its canonical form)."""
    from fractions import Fraction
    from pokezero.randbat import canonical_gen3_randbat_species_id
    prior = {}
    for key, universe in literal_source.universes.items():
        n = len(universe.variants)
        prior[canonical_gen3_randbat_species_id(universe.species if hasattr(universe, 'species') else key)] = \
            tuple(Fraction(1, n) for _ in range(n))
    canonical = {k: [f'{x.numerator}/{x.denominator}' for x in v] for k, v in sorted(prior.items())}
    return prior, hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class Readers(NamedTuple):
    catalog: object
    contract: object
    source: object
    metadata: dict
    engine: object                  # transition tables
    tables: object                  # engine_device_observation.Tables (D)
    adapter: object                 # v5_observation public29 adapter (W)
    model_config: object
    labels: object
    bindings: object
    factory: object                 # device_protocol_reference.Factory (W)
    python_config: object           # LocalShowdownConfig for the Python owner encoder (P)
    observe: object                 # jitted D view function (the collector's own callables)
    recipe: dict
    law_prior: object = None        # witness runs under set_posterior_law: the uniform literal prior (D and W)
    law_prior_sha256: object = None
    source_binding: str = 'MISMATCH'   # DECLARED (the production declared-source path) | MISMATCH | WITNESS_LITERAL
    constructors: object = None     # {reader part: 'file:line'} of each constructor used


ROOT_VARIABLES = ('POKEZERO_ENGINE_SHOWDOWN_ROOT', 'POKEZERO_SHOWDOWN_ROOT', 'SHOWDOWN_ROOT')


def dex_root_record(root, node_identity):
    """The dex root this run consumes: its path, git HEAD (None without git metadata), compiled-tree digest
    (gender_policy.cjs compiledTree, as the evaluators compute it) and the Node that computed it."""
    import subprocess
    head = subprocess.run(['git', '-C', root, 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip() or None
    code = "const p=require(process.argv[1]); console.log(JSON.stringify(p.compiledTree(process.argv[2])));"
    try:
        tree = json.loads(subprocess.check_output([node_identity['path'], '-e', code,
                                                   str(ROOT / 'gpu_engine' / 'gender_policy.cjs'), str(Path(root) / 'dist')],
                                                  text=True, timeout=600))['sha256']
    except (subprocess.SubprocessError, ValueError, KeyError):
        tree = None
    return dict(path=root, head=head, compiled_tree_sha256=tree, node_path=node_identity['path'],
                node_sha256=node_identity['sha256'])


NODE_VERSION = 'v22.22.2'
# The registered Node binary sha256 per architecture (filled at registration; None: version checked, sha recorded).
REGISTERED_NODE_SHA256 = {'x86-64': None, 'arm64': None}
ARCH_NAMES = {'x86_64': 'x86-64', 'amd64': 'x86-64', 'aarch64': 'arm64', 'arm64': 'arm64'}


def check_node_identity(node):
    """REFUSE_NODE_IDENTITY unless `node` is an absolute path to Node exactly v22.22.2 whose sha256 equals the
    registered sha for this architecture (once registered). Returns {path, sha256, version, arch}."""
    import platform
    import subprocess
    path = Path(node)
    if not path.is_absolute() or not path.is_file():
        raise SystemExit(f'REFUSE_NODE_IDENTITY: --node must be an absolute path to the binary, not {node!r}')
    version = subprocess.run([str(path), '--version'], capture_output=True, text=True, timeout=60).stdout.strip()
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    arch = ARCH_NAMES.get(platform.machine(), platform.machine())
    registered = REGISTERED_NODE_SHA256.get(arch)
    if version != NODE_VERSION or (registered is not None and sha != registered):
        raise SystemExit(f'REFUSE_NODE_IDENTITY: {path} is {version} sha256 {sha} on {arch}; required {NODE_VERSION}'
                         + (f' sha256 {registered}' if registered else ''))
    return dict(path=str(path), sha256=sha, version=version, arch=arch)


def _backend():
    import jax
    return jax.default_backend()


def control_record(a, source_tree, recipe):
    """run.json 'control' for historical controls and their counterparts: tree, lowering id, input and configuration
    digests; for the control itself also the exact patch, the clean counterpart and where the fault fires."""
    if a.run_kind not in ('overlay', 'nseat', 'before_fix', 'after_fix', 'counterpart', 'eager_crosscheck'):
        return None
    inputs = hashlib.sha256()
    for path in [a.pool] + list(a.witness) + ([a.bridge_rows] if a.bridge_rows else []):
        inputs.update(Path(path).name.encode() + b'\0' + hashlib.sha256(Path(path).read_bytes()).digest())
    config = hashlib.sha256(json.dumps(dict(recipe={k: v for k, v in recipe.items() if k != 'recipe_sha256'},
        execution=a.execution, pairs=a.pairs, witness_dir=a.witness_dir), sort_keys=True, default=str).encode()).hexdigest()
    if a.run_kind == 'eager_crosscheck':
        # Its partner is a compiled_gpu run with the identical inputs_sha256.
        return dict(clean_counterpart=a.clean_counterpart, inputs_sha256=inputs.hexdigest())
    out = dict(tree=source_tree, inputs_sha256=inputs.hexdigest(), config_sha256=config)   # lowering_id is top-level
    if a.run_kind in ('overlay', 'nseat', 'before_fix'):
        out.update(patch_sha256=_file_sha(a.control_patch), clean_counterpart=a.clean_counterpart,
                   fires_at=json.loads(a.fires_at) if a.fires_at else [])
    return out


OBS_FIELDS = ('numeric_features', 'categorical_ids', 'token_type_ids', 'attention_mask', 'legal_action_mask',
              'switch_targets')


def obs_digest(view):
    """A reader's view as the canonical digest: every token's numeric and categorical cells (the tail included),
    attention, the legal mask and the target lanes; None when the reader refused or has no view."""
    if view is None:
        return None
    return _tensor_digest({name: np.asarray(view[name]) for name in OBS_FIELDS if name in view})


def d_row_digest(item, seat):
    """The D row as the canonical digest: D tensors, the five masks and this seat's compacted rows (a no-row
    boundary digests the Stage 1 device facts it has)."""
    pending = item['pending']
    if pending is None:
        return _tensor_digest({'dev': np.asarray(json.dumps(item.get('dev'), sort_keys=True, default=str))})
    view = pending['observations'][seat]
    frames = pending['lane'].frames
    rows = [r for r in pending['lane'].rows if int(r['owners']) == seat]
    return _tensor_digest(dict(d={k: np.asarray(view[k]) for k in D_FIELDS},
                               masks={k: np.asarray(frames[k][seat]) for k in MASK_FIELDS if k in frames},
                               rows={str(i): r for i, r in enumerate(rows)}))


def transcript_status(observer):
    return 'pass' if getattr(observer, 'transcript_checked', False) and not observer.channel_mismatch else (
        'fail' if observer.channel_mismatch else 'not_applicable')


BAND_LO = 3_508_020_000      # the registered band's first team seed (pair p plays teams BAND_LO + 2p and + 2p + 1)


def game_record(key, unit_row, observer, identity):
    """games.jsonl.gz: per game, its address and seeds, the action (and witness chance) sequence the driver used,
    the gate's comparison digest, first divergence and eligibility, and the physical identity map."""
    actions = []
    by_step = {}
    for item in observer.rows:
        by_step.setdefault(int(item['index']), {})[int(item['seat'])] = item
    for step_idx in sorted(by_step):
        s0 = by_step[step_idx].get(0)
        s1 = by_step[step_idx].get(1)
        if s0 is not None and s0['pending'] is not None:
            sub0 = s0.get('submitted_action')
            sub1 = None if s1 is None else s1.get('submitted_action')
            actions.append(dict(step=step_idx, gate_actions=s0['pending'].get('gate_actions'),
                                policy=None if s0['pending'].get('policy') is None
                                else np.asarray(s0['pending']['policy']).tolist(),
                                submitted_choices=[sub0, sub1]))
    return dict(schema='pokezero.a2.game.v1', unit=key, **identity, actions=actions, inputs=observer.game_inputs,
                comparison_digest=unit_row.get('comparison_digest'),
                bridge_comparison_digest=unit_row.get('bridge_comparison_digest'),
                status=unit_row.get('status'), request_steps=unit_row.get('request_steps'),
                first_divergence_step=unit_row.get('first_divergence_step'),
                eligibility_reason=unit_row.get('eligibility_reason'),
                physical_species=[list(x) for x in (observer.physical_species or ())],
                captured_stream_chunks=getattr(observer, 'stream_chunks', []),
                w_lifecycle=[dict(x, terminal_line=getattr(observer.streams[x['seat']], 'terminal_line', None))
                             for x in getattr(observer, 'w_lifecycle', [])])


NODE_CHILDREN = dict(checked=False, record=None, verified=[], seen_pids=set())
_WARM_CACHE = dict(events=None, compiled=False, allow_cold=False)
# The hazard field cells required on every counted decision (token 0 numeric 117 / 118), with activation.
HAZARD_CELLS = {'SELF_HAZARD_EXPECTED': 117, 'OPP_HAZARD_EXPECTED': 118}
HAZARD = dict(compared=0, readers={r: {name: 0 for name in HAZARD_CELLS} for r in ('D', 'W', 'P')},
              p_compared=0, first_difference=None, discriminating={}, disc_decisions=0, disc_dw=0)


def discriminating_levitate(battle, seat, history):
    """For the observer `seat`, per hazard cell (117: own side, 118: opponent side): the side's bench members that make
    the decision DISCRIMINATING — the side has Spikes layers > 0 and a seen, live, non-Flying bench member whose TRUE
    ability (the simulator's serialized battle) is Levitate, not yet publicly revealed in this seat's lines. None when
    the cell is not discriminating at this boundary."""
    import re
    out = {}
    if not battle or not battle.get('sides'):
        return out
    for column, side in ((117, seat), (118, 1 - seat)):
        sd = battle['sides'][side]
        layers = int((((sd.get('sideConditions') or {}).get('spikes') or {}).get('layers')) or 0)
        found = []
        if layers > 0:
            tag = f'p{side + 1}'
            for m in sd.get('pokemon') or ():
                if not isinstance(m, dict) or m.get('isActive') or m.get('fainted') or (m.get('hp') or 0) <= 0:
                    continue
                if 'Flying' in (m.get('types') or ()) or m.get('ability') != 'levitate':
                    continue
                species = wire.toid(re.sub(r'^\[Species:|\]$', '', str(m.get('species') or '')))
                name = (m.get('set') or {}).get('name') or species
                seen = side == seat or any(
                    line.split('|')[1:2] and line.split('|')[1] in ('switch', 'drag', 'replace')
                    and line.split('|')[2].startswith(tag)
                    and wire.toid(line.split('|')[3].split(',')[0]) == species for line in history if line.count('|') >= 3)
                revealed = any('Levitate' in line and tag in line and (name in line or species in wire.toid(line))
                               for line in history)
                if seen and not revealed:
                    found.append(dict(species=species, layers=layers))
        out[column] = found or None
    return out


def note_hazard(row, views, diffs_dw):
    """hazard_activation: per compared D/W decision, count non-zero 117/118 per reader and keep the first D/W
    difference on either cell (first_diffs compares both exactly on every compared row)."""
    HAZARD['compared'] += 1
    disc = row.get('discriminating') or {}
    disc_cols = [c for c in HAZARD_CELLS.values() if disc.get(c) or disc.get(str(c))]
    if disc_cols:
        HAZARD['disc_decisions'] += 1
        HAZARD['disc_dw'] += int(any(d.get('field') == 'numeric_features' and d.get('token') == 0
                                     and d.get('column') in disc_cols for d in diffs_dw))
    for name, column in HAZARD_CELLS.items():
        if not disc.get(column) and not disc.get(str(column)):
            continue
        entry = HAZARD['discriminating'].setdefault(name, dict(decisions=0, dw_differences=0, first=[]))
        entry['decisions'] += 1
        differs = any(d.get('field') == 'numeric_features' and d.get('token') == 0 and d.get('column') == column
                      for d in diffs_dw)
        entry['dw_differences'] += int(differs)
        if len(entry['first']) < 5:
            entry['first'].append(dict(case=row.get('case'), step=row.get('step'), seat=row.get('seat'),
                                       members=disc.get(column) or disc.get(str(column)),
                                       values={r: (None if v is None else float(np.asarray(v['numeric_features'])[0, column]))
                                               for r, v in views.items()}))
    for reader, view in views.items():
        if view is None:
            continue
        if reader == 'P':
            HAZARD['p_compared'] += 1
        numeric = np.asarray(view['numeric_features'])
        for name, column in HAZARD_CELLS.items():
            if float(numeric[0, column]) != 0.0:
                HAZARD['readers'][reader][name] += 1
    if HAZARD['first_difference'] is None:
        for d in diffs_dw:
            if d.get('field') == 'numeric_features' and d.get('token') == 0 and d.get('column') in HAZARD_CELLS.values():
                HAZARD['first_difference'] = dict(case=row.get('case'), step=row.get('step'), seat=row.get('seat'), **d)
                break
_P_CONSTRUCTED = dict(record=None, root=None)


def _verify_live_simulator_pid(pid, *, role='simulator', event='launch', unit=None):
    """Verify one designated live Node simulator child on launch or reset (RR §5)."""
    node_id = NODE_CHILDREN.get('identity')
    if node_id is None or pid is None:
        return None
    if pid in NODE_CHILDREN['seen_pids'] and event == 'launch':
        return None
    from . import a2_runtime_identity as RI
    try:
        rec = RI.verify_designated_node_child(
            int(pid), node_id, NODE_CHILDREN.get('roots') or (), role=role, event=event, unit=unit,
        )
    except RI.RuntimeIdentityError as exc:
        raise SystemExit(f'REFUSE_NODE_CHILD: {exc}') from None
    NODE_CHILDREN['seen_pids'].add(int(pid))
    NODE_CHILDREN['verified'].append(rec)
    return rec


def verify_node_children(node_identity, roots):
    """Verify every live Node child of this process (the simulator, bridge and probe processes) is the registered
    binary and runs from the run's checkout: the child's actual executable (/proc/<pid>/exe) re-hashed against the
    registered Node sha256, and the root it was handed (argv) and its environment's root variables naming the run's
    roots. Refuses REFUSE_NODE_CHILD on any difference; returns the record for run.json."""
    me = os.getpid()
    allowed = {str(Path(r).resolve()) for r in roots if r}
    children = []
    for entry in Path('/proc').iterdir() if Path('/proc').exists() else ():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / 'stat').read_text()
            ppid = int(stat.rsplit(')', 1)[1].split()[1])
            if ppid != me:
                continue
            exe = os.readlink(entry / 'exe')
        except (OSError, ValueError, IndexError):
            continue
        if Path(exe).name != 'node':
            continue
        argv = (entry / 'cmdline').read_bytes().split(b'\0')
        argv = [x.decode(errors='replace') for x in argv if x]
        try:
            environ = dict(x.decode(errors='replace').split('=', 1) for x in (entry / 'environ').read_bytes().split(b'\0')
                           if b'=' in x)
        except OSError:
            environ = {}
        env_roots = {k: environ[k] for k in ('POKEZERO_ENGINE_SHOWDOWN_ROOT', 'POKEZERO_SHOWDOWN_ROOT') if k in environ}
        sha = hashlib.sha256(Path(exe).read_bytes()).hexdigest()
        arg_roots = [a for a in argv[1:] if Path(a).is_dir()]
        problems = []
        if node_identity and sha != node_identity.get('sha256'):
            problems.append('node binary sha256 differs from the run\'s Node')
        if node_identity and str(Path(exe).resolve()) != str(Path(node_identity.get('path', exe)).resolve()):
            problems.append('node executable path differs from the run\'s Node')
        for value in [*arg_roots, *env_roots.values()]:
            if str(Path(value).resolve()) not in allowed:
                problems.append(f'root {value} is not the run\'s checkout')
        children.append(dict(pid=int(entry.name), exe=exe, sha256=sha, argv=argv, roots=arg_roots, env_roots=env_roots,
                             problems=problems))
    NODE_CHILDREN.update(checked=True, record=dict(children=children, allowed_roots=sorted(allowed)))
    bad = [c for c in children if c['problems']]
    if bad:
        raise SystemExit(f'REFUSE_NODE_CHILD: {bad[0]["problems"]} (pid {bad[0]["pid"]}, {bad[0]["exe"]})')
    return NODE_CHILDREN['record']


LAWDEP_FILE = 'A2-P-LAWDEP-CELLS.7a830c8f.json'
LAWDEP_SHA256_PREFIX = '7a830c8f'
_LAWDEP = dict(active=False, cells=None, record=None)


def load_lawdep(recipe):
    """The registered P law-dependent cell list, applied to P/W on law-3 runs only: (role, kind, column) cells, each
    on every token of its role. Its file sha256 must match the registration. Off-law runs apply no law exclusion."""
    if recipe.get('set_posterior_law') != 3:
        _LAWDEP.update(active=False, cells=None, record=None)
        return None
    path = Path(__file__).resolve().parent / 'a2_registration' / LAWDEP_FILE
    blob = path.read_bytes()
    sha = hashlib.sha256(blob).hexdigest()
    if not sha.startswith(LAWDEP_SHA256_PREFIX):
        raise SystemExit('REFUSE_LAWDEP: the law-dependent cell list differs from its registration')
    doc = json.loads(blob)
    cells = set()
    for c in doc['cells']:
        lo, hi = c['columns']
        for column in range(lo, hi + 1):
            cells.add((c['role'], c['kind'], column))
    if len(cells) != doc['count']:
        raise SystemExit(f'REFUSE_LAWDEP: {len(cells)} cells, the list registers {doc["count"]}')
    record = sorted([dict(role=r, kind=k, column=col) for r, k, col in cells], key=lambda x: (x['role'], x['kind'], x['column']))
    _LAWDEP.update(active=True, cells=cells, record=dict(file=LAWDEP_FILE, sha256=sha, count=len(cells), cells=record))
    return _LAWDEP['record']


def lawdep_skips(diff):
    """True if a P/W difference is on a registered law-dependent cell (law-3 runs only)."""
    if not _LAWDEP['active'] or diff.get('token') is None or diff.get('column') is None:
        return False
    from .a2_facts import OPP_TOKENS, OWN_TOKENS
    token = int(diff['token'])
    role = 'opponent' if token in OPP_TOKENS else 'own' if token in OWN_TOKENS else 'field' if token == 0 else None
    kind = {'numeric_features': 'numeric', 'categorical_ids': 'categorical'}.get(diff.get('field'))
    return (role, kind, int(diff['column'])) in _LAWDEP['cells']


def note_unit(units, key, unit_row, rows):
    """Count one replayed unit and check its row accounting: 2 rows per decided request step + 2 terminal rows."""
    units['done'] += 1
    steps = int(unit_row.get('request_steps') or 0)
    if len(rows) != 2 * steps + 2:
        units['row_count_mismatches'].append(dict(unit=key, rows=len(rows), expected=2 * steps + 2))
    if unit_row.get('status') == 'STEP_LIMIT':
        units['step_limited'].append(key)
    if unit_row.get('channel_mismatch'):
        units.setdefault('transcript_failures', []).append(key)
    if unit_row.get('status') == 'HARNESS_ERROR' or unit_row.get('harness_error'):
        units.setdefault('harness_errors', []).append(dict(unit=key, error=str(unit_row.get('harness_error'))[:500]))


def completeness_verdict(units, budget_stop=None, refusal=None):
    """The run's verdict from its counts: complete only when every expected unit is done with complete rows, nothing
    was step-limited, no budget stop and no refusal, and at least one unit was expected."""
    reasons = []
    if units['expected'] == 0:
        reasons.append('NO_UNITS_EXPECTED')
    if units['done'] != units['expected']:
        reasons.append(f"UNITS_DONE_{units['done']}_OF_{units['expected']}")
    if units['row_count_mismatches']:
        reasons.append('ROW_COUNT_MISMATCH')
    if units['step_limited']:
        reasons.append('STEP_LIMITED')
    if units.get('transcript_failures'):
        reasons.append('TRANSCRIPT_CHECK_FAILED')
    if units.get('harness_errors'):
        reasons.append('HARNESS_ERROR')
    if budget_stop:
        reasons.append('BUDGET_STOP')
    if refusal:
        reasons.append('REFUSED')
    return dict(units, complete=not reasons, reasons=reasons)


def _file_sha(path):
    return None if not path else hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _add_optional(total, value):
    """Sum counters that are None (absent) on trees without them."""
    return total if value is None else (value if total is None else total + value)


class MechanicsCheckoutRefused(Exception):
    """REFUSE_MECHANICS_CHECKOUT: the declared route's verified mechanics checkout could not be built."""


def mechanics_runtime(showdown_root, node, revision):
    """runtime['showdown'] for the verified mechanics checkout: its root, the contract's revision, the compiled tree's
    digest (gender_policy.cjs compiledTree, as the evaluators compute it) and the Node binary bound by its digest."""
    import shutil
    import subprocess
    node_path = str(Path(shutil.which(node) or node).resolve())
    script = ROOT / 'gpu_engine' / 'gender_policy.cjs'
    code = "const p=require(process.argv[1]); console.log(JSON.stringify(p.compiledTree(process.argv[2])));"
    tree = json.loads(subprocess.check_output([node_path, '-e', code, str(script), str(Path(showdown_root) / 'dist')],
                                              text=True, timeout=600))
    return dict(root=str(Path(showdown_root).resolve()), commit=revision, compiled_tree_sha256=tree['sha256'],
                node=dict(path=node_path, sha256=hashlib.sha256(Path(node_path).read_bytes()).hexdigest()))


def _where(fn):
    """'module.py:line' of a callable, for the run record of each reader's constructor."""
    import inspect
    try:
        return f'{Path(inspect.getsourcefile(fn)).relative_to(ROOT)}:{inspect.getsourcelines(fn)[1]}'
    except (TypeError, OSError, ValueError):
        return getattr(fn, '__qualname__', str(fn))


_PROCESS = dict(kind=None, identity=None)


def production_precision():
    """The precision every production process sets before it builds a reader or compiles a tick (v2_fused.py:121,
    v5_worker.py:296, v5_evaluation.py:612): 32-bit JAX and the highest matmul precision. The production W backend
    refuses any other ('JAX precision drift'), and D's lowering depends on it."""
    import jax
    jax.config.update('jax_enable_x64', False)
    jax.config.update('jax_default_matmul_precision', 'highest')
    return dict(jax_enable_x64=bool(jax.config.jax_enable_x64),
                jax_default_matmul_precision=jax.config.jax_default_matmul_precision)


def _registry_sizes():
    """Sizes of the process-wide registries and caches readers fill (the source, law-prior and K1 registries, the dex
    and randbat caches)."""
    from gpu_engine import device_set_posterior, engine_device_belief
    from pokezero import recorded_encoder_runner, dex
    sizes = dict(device_set_posterior_SOURCES=len(device_set_posterior._SOURCES),
                 engine_device_belief_LAW_PRIORS=len(engine_device_belief._LAW_PRIORS),
                 recorded_encoder_runner_K1_PRIORS=len(recorded_encoder_runner._K1_PRIORS),
                 dex_DEX_CACHE=len(dex._DEX_CACHE))
    try:
        from pokezero import randbat
        cached = getattr(randbat.load_gen3_randbat_source_cached, 'cache_info', None)
        sizes['randbat_source_cache'] = cached().currsize if cached else None
    except Exception:
        sizes['randbat_source_cache'] = None
    return sizes


def isolate_process(kind):
    """Process isolation (witness-constructor ruling item 3): a process builds readers for ONE source kind only:
    'literal' (custom-set witnesses) or 'declared' (real source). Readers are built once per process, from empty
    registries and caches; a second construction, or registries already populated, refuses. Returns the process
    identity recorded in run.json."""
    import platform
    import socket
    if _PROCESS['kind'] is not None:
        raise SystemExit(f'REFUSE_PROCESS_ISOLATION: this process already built {_PROCESS["kind"]} readers; '
                         f'{kind} readers need their own process')
    before = _registry_sizes()
    populated = {k: v for k, v in before.items() if v}
    if populated:
        raise SystemExit(f'REFUSE_PROCESS_ISOLATION: process-wide registries already populated before {kind} '
                         f'readers: {populated}')
    _PROCESS['kind'] = kind
    _PROCESS['identity'] = dict(kind=kind, pid=os.getpid(), host=socket.gethostname(), python=sys.executable,
                                platform=platform.platform(), argv=list(sys.argv), started_unix=time.time(),
                                registries_at_start=before)
    return _PROCESS['identity']


def prepare_readers(showdown_root, node, metadata, recipe, *, source=None):
    """Compile the catalog the production device runtime compiles (v5_worker.prepare_device_runtime: the champion
    contract with the recipe's self_moves and set_posterior_law), the device tables from that catalog
    (v5_device_backend.prepare), the W factory and P configuration from the SAME catalog, and the D view function."""
    verified_checkout = dict(value=None)
    isolate_process('literal' if source is not None else 'declared' if recipe.get('set_source_root') else 'default')
    production_precision()
    from dataclasses import replace
    import jax
    import jax.numpy as j
    from pokezero.category_vocab import CategoryVocabulary
    from pokezero.dex import load_showdown_dex_cached
    from pokezero.live_protocol_actor import ActorContract
    from pokezero.local_showdown import LocalShowdownConfig
    from pokezero.observation import ObservationFeatureMasks
    from pokezero.showdown import V4_REPLAY_OBSERVATION_SPEC
    from pokezero.v5_contract import LabelVocabulary
    from pokezero.v5_model import V5ModelConfig
    from pokezero.v5_phasec import category_binding
    from . import public_belief, transition, v4_encoder, v5_observation, v5_device_rollout as rollout
    from . import engine_device_observation as encoder
    from .device_protocol_reference import Factory
    from pokezero.recorded_encoder_runner import JaxRecordedAdapter
    if hasattr(ActorContract, 'for_set_source') and recipe.get('mechanics_revision'):
        # Heads with declared mechanics revisions: the contract declares the run's mechanics revision through the
        # production constructor (a replaced showdown_revision is refused there).
        base_contract = ActorContract.for_set_source(recipe['set_source'], recipe['mechanics_revision'])
    else:
        base_contract = ActorContract.champion()
    contract = replace(base_contract, self_moves=recipe['self_moves'], set_posterior_law=recipe['set_posterior_law'])
    doc = json.loads(Path(recipe['category_vocabulary']['path']).read_text())
    vocabulary = CategoryVocabulary(tuple(doc['tokens']), doc['oov_buckets'], doc['aliases'])
    dex = load_showdown_dex_cached(showdown_root)
    literal_checkout = check_literal_checkout(showdown_root, dex) if source is not None else None
    # A witness run's belief source is the literal source of its authored sets (effect-probe device mode).
    # The recipe's set source. On heads with the production declared-source path (v5_worker.declared_tables, the
    # constructor the evaluators use, v5_evaluation's catalog build), the source comes from exactly that path, the
    # contract from ActorContract.for_set_source, and the run is labelled DECLARED. Otherwise the runner loads the pin
    # itself (set_source.load_source) and every run is labelled MISMATCH and non-qualifying.
    from pokezero import set_source as SS
    import pokezero.live_protocol_actor as live
    real = None
    declared_set_tables = None
    if source is not None:
        # A witness run: the literal source of its authored sets, with the recipe's masks and vocabulary; the real
        # set source is neither loaded nor verified.
        binding, constructors = 'WITNESS_LITERAL', dict(source='gpu_engine/effect_probe_device.py literal_source')
    else:
        lineage = SS.lineage(recipe['set_source'])
        constructors = {}
        try:
            from pokezero import v5_worker
            declared = getattr(v5_worker, 'declared_tables', None)
        except ImportError:
            declared = None
        if declared is not None and hasattr(ActorContract, 'for_set_source'):
            if not recipe.get('mechanics_revision'):
                raise ValueError('the declared reader path needs the recipe mechanics_revision (never None)')
            base = ActorContract.for_set_source(lineage.pin, recipe['mechanics_revision'])
            runtime = {'set_source': {'name': lineage.pin, 'root': str(recipe['set_source_root'] or showdown_root)},
                       'showdown': {'root': str(showdown_root)}}
            import inspect
            extra_declared = {}
            if 'checkout' in inspect.signature(declared).parameters:
                # The production declared route: the verified mechanics checkout (git HEAD = the contract's revision,
                # a clean tracked tree, the compiled tree re-hashed, the dex loaded fresh), as the evaluators build it.
                from pokezero import declared_binding
                try:
                    runtime['showdown'] = mechanics_runtime(showdown_root, node, base.showdown_revision)
                    checkout = declared_binding.verify_mechanics_checkout(runtime, base)
                except Exception as error:
                    # The named preflight refusal (gate-mechanics-checkout): no git, HEAD not the revision, a dirty
                    # tracked tree, or a root other than showdown.root.
                    raise MechanicsCheckoutRefused(f'{type(error).__name__}: {error}') from None
                extra_declared['checkout'] = checkout
                verified_checkout['value'] = checkout
                constructors.update(checkout=dict(root=checkout.root, head=checkout.revision,
                                                  compiled_tree_sha256=getattr(checkout, 'compiled_tree_sha256', None),
                                                  verifier=_where(declared_binding.verify_mechanics_checkout)))
            declared_set_tables = declared(runtime, doc, **extra_declared)
            real = declared_set_tables.world.source
            contract = replace(base, self_moves=recipe['self_moves'], set_posterior_law=recipe['set_posterior_law'])
            binding = 'DECLARED'
            constructors.update(source=_where(declared), contract=_where(ActorContract.for_set_source))
        elif recipe.get('development_source') == 'from-root':
            # DEVELOPMENT ONLY, where no verified set-source checkout exists: the simulator root's own randbat source and
            # the recipe's vocabulary file, with no lineage check. Labelled MISMATCH and non-qualifying.
            from pokezero.randbat import load_gen3_randbat_source_cached
            real = load_gen3_randbat_source_cached(showdown_root)
            contract = replace(contract, belief_set_source_hash=real.metadata.source_hash,
                               category_vocab_sha256=live._vocab_sha(vocabulary), categorical_vocab_size=vocabulary.size)
            binding = 'MISMATCH'
            constructors.update(source=_where(load_gen3_randbat_source_cached), contract='runner (development)')
            lineage = None
        else:
            set_root = recipe['set_source_root'] or showdown_root
            real = SS.load_source(recipe['set_source'], set_root)
            declared_vocabulary = SS.category_vocabulary(set_root, showdown_root)
            if (live._vocab_sha(declared_vocabulary) != lineage.category_vocabulary_sha256
                    or live._vocab_sha(vocabulary) != live._vocab_sha(declared_vocabulary)
                    or vocabulary.size != declared_vocabulary.size):
                raise ValueError('category vocabulary differs from the set-source lineage')
            vocabulary = declared_vocabulary
            contract = replace(contract, belief_set_source_hash=real.metadata.source_hash,
                               category_vocab_sha256=live._vocab_sha(vocabulary), categorical_vocab_size=vocabulary.size)
            binding = 'MISMATCH'
            constructors.update(source=_where(SS.load_source), contract='runner (champion contract replaced)')
        if lineage is not None and real.metadata.source_hash != lineage.source_hash:
            raise ValueError(f'set source hash {real.metadata.source_hash} differs from the pin lineage {lineage.source_hash}')
        if lineage is not None and live._vocab_sha(vocabulary) != lineage.category_vocabulary_sha256:
            raise ValueError('category vocabulary differs from the set-source lineage')
        if lineage is not None and category_binding(vocabulary) != lineage.category_vocabulary_binding:
            # The full binding: tokens, spare rows AND the alias table (v5_phasec.category_binding), not only rows.
            raise ValueError('REFUSE_VOCABULARY_BINDING: the category vocabulary binding (rows and aliases) differs '
                             'from the set-source lineage')
        if lineage is not None:
            constructors['vocabulary_binding'] = dict(binding=category_binding(vocabulary),
                                                      registered=lineage.category_vocabulary_binding, verified=True)
        from . import device_set_posterior
        device_set_posterior.register_source(real)          # the law's K1 and host fold bind sources by hash
        source = real
    import inspect
    extra = {}
    if 'simulator_revision' in inspect.signature(v4_encoder.compile_encoder).parameters:
        # Integrated heads: the fold's move ledger is bound to the simulator revision of the world it replays, the
        # run's own simulator (the pool metadata's source commit); the contract carries the same revision.
        extra['simulator_revision'] = metadata['source_commit_label']
        if hasattr(contract, 'showdown_revision') and contract.showdown_revision != metadata['source_commit_label']:
            if getattr(contract, 'mechanics_revision', None) is not None:
                raise ValueError(f"the contract declares mechanics revision {contract.showdown_revision}, but the pool's "
                                 f"simulator is {metadata['source_commit_label']}")
            contract = replace(contract, showdown_revision=metadata['source_commit_label'])
    catalog = v4_encoder.compile_encoder(public_belief.compile_source(source), dex, vocabulary,
        checkpoint_sha256=contract.checkpoint_sha256, feature_masks=contract.encoder_masks(), **extra)
    v4_encoder.check_catalog(catalog)
    if source is real:
        # The lineage's own label vocabulary (set_source.label_vocabulary; registered sets-24c80eef b655b397…), the
        # one a production model configuration carries, never one rebuilt over the catalog's whole move axis.
        from pokezero import set_source as _set_source
        labels_vocab = _set_source.label_vocabulary(real, expected_source_hash=real.metadata.source_hash)
        if _set_source.name_of_label_vocabulary(labels_vocab.sha256) is None:
            raise ValueError(f'label vocabulary {labels_vocab.sha256} is no registered lineage\'s')
    else:
        # A witness run's label namespace is its literal source's (the v5 adapter binds labels to the catalog's own
        # source); the same census the public-source constructor reads, without its 16-hex public-hash check.
        from pokezero.v5_contract import source_variant_census
        census = source_variant_census(source)
        if census['species_over_capacity']:
            raise ValueError('witness source axis exceeds 64: ' + repr(census['species_over_capacity']))
        labels_vocab = LabelVocabulary(census['source_rows_sha256'], tuple(catalog.moves.names[1:]),
                                       census['species_variants'])
    model_config = V5ModelConfig(category_vocab_size=vocabulary.size, category_vocabulary_sha256=category_binding(vocabulary),
                                 label_vocabulary=labels_vocab)
    admitted = None
    if declared_set_tables is not None:
        # The production builder of operational tables (mechanics_guard.compile_admitted_tables, as
        # v5_device_backend.prepare calls it): it verifies the December mechanics and the declared belief source,
        # compiles both tables itself and admits the pair, which RefillCollector requires.
        from .mechanics_guard import compile_admitted_tables
        admitted = compile_admitted_tables(metadata, catalog, source=source, declared=recipe['mechanics_revision'],
                                           context='observation_parity_gate.prepare_readers')
        engine = admitted[0]
        constructors['tables'] = _where(compile_admitted_tables)
    else:
        engine = transition.tables_from_metadata(metadata)
    law_prior = law_sha = None
    if source is not real:
        from . import device_set_posterior, engine_device_belief
        device_set_posterior.register_source(source)
        if recipe['set_posterior_law'] is not None:
            law_prior, law_sha = a2_witness_law_prior(source)
            # The SAME object for D (the belief tables' law lanes) and W (the host fold and the v5 tail).
            engine_device_belief.register_law_prior(catalog.source.source_hash, law_prior)
    tables = admitted[1] if admitted is not None else encoder.compile_tables(metadata, catalog=catalog)
    adapter = v5_observation.compile_adapter(catalog, model_config=model_config, law_prior=law_prior)
    labels = rollout.compile_labels(metadata, labels_vocab)
    source_sha = hashlib.sha256(json.dumps(dict(public_source_sha256=source.metadata.source_hash,
        metadata_sha256=hashlib.sha256(json.dumps(metadata, sort_keys=True).encode()).hexdigest()),
        sort_keys=True).encode()).hexdigest()
    bindings = rollout.Bindings(model_config.category_vocabulary_sha256, labels_vocab, source_sha, FORCED_ARCHIVES,
                                learner_mask(recipe) if any(learner_mask(recipe)) else (True, False), 'a4' * 32)
    if _D_ONLY['on']:
        factory = None                       # --d-only: no W reader, so no owning-backend contract is built
    else:
        # The owning backend checks its contract against the catalog; a witness catalog is over its literal source.
        import pokezero.live_protocol_actor as live_actor
        backend_contract = contract if source is real else replace(
            contract, belief_set_source_hash=catalog.source.source_hash,
            category_vocab_sha256=live_actor._vocab_sha(catalog.vocabulary), categorical_vocab_size=catalog.vocabulary.size)
        differing = [name for name, ok in (
            ('checkpoint_sha256', catalog.checkpoint_sha256 == backend_contract.checkpoint_sha256),
            ('belief_set_source_hash', catalog.source.source_hash == backend_contract.belief_set_source_hash),
            ('category_vocab_sha256', live_actor._vocab_sha(catalog.vocabulary) == backend_contract.category_vocab_sha256),
            ('categorical_vocab_size', catalog.vocabulary.size == backend_contract.categorical_vocab_size),
            ('feature_masks', live_actor._mask_values(catalog.masks) == backend_contract.feature_masks),
            ('self_moves', bool(getattr(catalog.masks, 'self_moves', False)) == backend_contract.self_moves),
            ('set_posterior_law', getattr(catalog.masks, 'set_posterior_law', None) == backend_contract.set_posterior_law))
            if not ok]
        if differing:
            raise ValueError(f'owning backend contract differs from the catalog in {differing}')
        factory = Factory(catalog, adapter, law_prior=law_prior, contract=backend_contract)
        factory.functions.require_catalog(catalog)
    if literal_checkout is not None:
        constructors['literal_source_checkout'] = literal_checkout
    masks = dict(catalog.masks.__dict__)
    masks['opponent_tendency_stats_block'] = masks.pop('stats_block')
    p_kwargs = dict(showdown_root=showdown_root, node_binary=node, observation_spec=V4_REPLAY_OBSERVATION_SPEC,
                    feature_masks=ObservationFeatureMasks(**masks), category_vocab=catalog.vocabulary, set_belief_source=True)
    if declared_set_tables is not None:
        # The registered P constructor: LocalShowdownEnv over a DeclaredSourceConfig carrying the SAME declared set
        # source object W and D are built on (never the checkout's cached default source).
        from pokezero.local_showdown import DeclaredSourceConfig
        import dataclasses
        p_extra = {}
        if 'mechanics_checkout' in {f.name for f in dataclasses.fields(DeclaredSourceConfig)}:
            # Integrated heads: the carrier holds the verified mechanics checkout itself (local_showdown
            # _checked_mechanics), the SAME object the declared tables were built with.
            if verified_checkout['value'] is None:
                raise ValueError('the declared P config needs the verified mechanics checkout, which this route lacks')
            p_extra['mechanics_checkout'] = verified_checkout['value']
        python_config = DeclaredSourceConfig(**p_kwargs, set_source=lineage.pin, set_source_tables=declared_set_tables,
                                             **p_extra)
        constructors['p_config'] = dict(type='DeclaredSourceConfig', set_source=lineage.pin,
                                        source_hash=declared_set_tables.world.source.metadata.source_hash,
                                        constructor=_where(DeclaredSourceConfig))
    else:
        python_config = LocalShowdownConfig(**p_kwargs)
        constructors['p_config'] = dict(type='LocalShowdownConfig', note='the checkout\'s cached default belief '
                                        'source (witness and development runs only)')
    observe = scoped(jax.jit(lambda state, public, live: d_view(state, public, live, engine, tables)))
    return Readers(catalog, contract, source, metadata, engine, tables, adapter, model_config, labels, bindings,
                   factory, python_config, observe, recipe, law_prior, law_sha,
                   binding,
                   dict(constructors, catalog=_where(v4_encoder.compile_encoder), device_tables=_where(encoder.compile_tables),
                        w_reference=_where(Factory), w_adapter=_where(JaxRecordedAdapter),
                        w_ingest='pokezero/live_protocol_actor.py JaxBackend.ingest',
                        host_fold='pokezero/recorded_encoder_runner.py JaxRecordedAdapter.law_fold'))


def d_view(state, public, live, engine, tables):
    """The D view at one boundary from the SAME callables, in the same order, as the collectors' advance
    (v5_device_rollout.make_collector.advance and v2_collector._make_tick.advance): request_seats & live,
    transition.action_mask, engine_device_trackers.readout into engine_device_observation.encode for both seats, and
    the physical map. Returns (requested [B,2], masks [B,2,9], (Observation p1-observer, Observation p2-observer),
    physical [B,2,12])."""
    import jax.numpy as j
    from . import benchmark_device_selfplay as sampling, transition, engine_device_trackers as trackers
    from . import engine_device_observation as encoder, v5_device_rollout as rollout
    b = state.hp.shape[0]
    state = state._replace(done=state.done | ~live)
    requested = sampling.request_seats(state) & live[:, None]
    physical = rollout._physical(public)
    masks = transition.action_mask(state, engine)
    observations = tuple(encoder.encode(state, trackers.readout(public, j.full(b, s, j.int32)), tables,
        observer_sides=j.full(b, s, j.int32), legal_action_mask=masks[:, s]) for s in range(2))
    return requested, masks, observations, physical


# --------------------------------------------------------------------------------------------------------------------
# The forced actor: the collector's actor forward returns logits that select the gate's action.

_FORCED = {'chance': None}


@contextmanager
def forced_actor():
    """Within this block the collector's actor forward (v5_model.forward) returns, for every row it is given, the
    logits carried in its parameter tree ({'a2_forced_logits': [rows, 9]}), value 0 and no value logits; the damage
    calculator layer is absent (v5_model.calc_features returns None); and transition.step_with_public takes the chance
    inputs carried in the parameter tree when one is present ({'a2_chance': ChanceInputs}: witness tapes), else draws
    them from the state's keys exactly as before. Nothing else changes."""
    from . import v5_model, transition
    original = (v5_model.forward, v5_model.calc_features, transition.step_with_public)

    def forward(params, inputs, config, *, compute_dtype='float32', calc_features=None):
        import jax.numpy as j
        logits = params['a2_forced_logits']
        _FORCED['chance'] = params.get('a2_chance')
        rows = inputs['numeric_features'].shape[0]
        if logits.shape != (rows, 9):
            raise ValueError('forced logits must cover every actor row')
        return v5_model.Output(logits, j.zeros(rows, j.float32), None, j.ones(rows, bool))

    def calc_features(params, inputs, config, *, ops=None):
        return None

    def step_with_public(state, actions, table, trackers, *, belief_tables=None, chance_inputs=None):
        chance = _FORCED['chance'] if chance_inputs is None else chance_inputs
        return original[2](state, actions, table, trackers, belief_tables=belief_tables, chance_inputs=chance)

    v5_model.forward, v5_model.calc_features, transition.step_with_public = forward, calc_features, step_with_public
    try:
        yield
    finally:
        v5_model.forward, v5_model.calc_features, transition.step_with_public = original
        _FORCED['chance'] = None


def forced_logits(policy_actions):
    """[1,2] policy actions -> the flat [2,9] logits (row 2*lane+seat): 0 on the action, FORCED_LOGIT elsewhere."""
    out = np.full((2, 9), FORCED_LOGIT, np.float32)
    for seat in range(2):
        out[seat, int(policy_actions[seat])] = 0.0
    return out


class LaneStep(NamedTuple):
    frames: dict            # this tick's collector Frames record, host numpy, lane 0 ([2,...] per seat)
    rows: list              # the compacted learner rows this tick emitted (host dicts), in emission order
    state: object           # the lane's state after the tick ([1,...]); the gate compares and digests it
    status: int             # collector disposition after the tick (RUNNING, COMPLETE, CAPPED, REFUSED, EMPTY)
    invalid_actions: object # [1] bool: the tick refused the step (input refusal or engine-invalid action)


COMPILE_THREADS = 4
_LOWERING = {'id': None}


def lowering_id(collector, lanes, book, rows, device, params):
    """An independently derived lowering identity: the sha256 of the lowered text of RefillCollector.kernel(level) (a
    chunk scan, per level) traced under the trainer's trace memo with this run's carry, rows, roster and parameter
    shapes, joined over levels, plus the jax/jaxlib versions and the backend."""
    import jax
    from . import trace_memo
    parts = []
    with forced_actor(), engine_scope():
        memo = trace_memo.Session()
        for level in range(len(collector.levels)):
            with memo:
                text = collector._jit[('kernel', level)].lower(lanes, book, rows, device, params).as_text() \
                    if ('kernel', level) in collector._jit else collector.kernel(level).lower(lanes, book, rows, device,
                                                                                             params).as_text()
            parts.append(f'level{level}:' + hashlib.sha256(text.encode()).hexdigest())
            del text
        memo.close()
    import jaxlib
    parts.append(f'jax={jax.__version__};jaxlib={jaxlib.__version__};backend={jax.default_backend()}')
    return hashlib.sha256('|'.join(parts).encode()).hexdigest()   # the trainer's compile threads (v2_fused --compile-threads); one level here, so one kernel


class CollectorLane:
    """One game on the qualified collector (v2_collector.RefillCollector) with one lane and a one-game roster:
    start() builds the roster block exactly as v5_device_backend._construct and v2_collector.roster_from_blocks do,
    step() runs one compiled collector tick (chunk_steps 1) under forced_actor()."""


    def request_law_refused_boundaries(self):
        """The collector Book's request-law refusal counter (part 2's request law), or None on trees without it."""
        value = getattr(self.book, 'refused_boundaries', None)      # the Book field (v2_collector.py:280)
        if value is None:
            value = getattr(self.book, 'request_law_refused_boundaries', None)
        return None if value is None else int(np.asarray(value))
    def __init__(self, readers, *, max_requests=1001):
        from . import v2_collector
        self.readers, self.v2 = readers, v2_collector
        self.max_requests = max_requests
        self.collector = None
        self.compiled = False
        self.compile_seconds = None
        self.lowering_id = None
        self.successor_host = None

    def start(self, initialized, truth, *, stream_id, sampling_seed=1):
        import jax
        from . import v5_device_rollout as rollout
        rd = self.readers
        learners = learner_mask(rd.recipe)
        kind = 'SELFPLAY' if all(learners) else 'HISTORICAL'
        side = 0 if learners[0] else 1
        opponent = FORCED_ARCHIVES[0] if kind == 'SELFPLAY' else FORCED_ARCHIVES[1]
        bank = rollout.actor_bank_from_assignments(rd.bindings, FORCED_ARCHIVES, current_archive=FORCED_ARCHIVES[0],
            assignments=[dict(learner_side=side, opponent=dict(archive_sha256=opponent), opponent_kind=kind,
                              stream_id=int(stream_id))], train_both_seats=True)
        carry = rollout.initialize(initialized, np.asarray([stream_id], np.int32), truth=truth)
        roster = self.v2.roster_from_blocks([(carry, bank, int(sampling_seed))])
        if os.environ.get('A2_IDENTITY_L4'):
            from . import a2_l3_identity          # identity harness at L4: before any collector is built
            self.level = None
            a2_l3_identity.capture_l4(self, roster)
        if self.collector is None:
            self.collector = self.v2.RefillCollector(rd.engine, rd.tables, rd.model_config, rd.labels, roster, lanes=1,
                max_requests=self.max_requests, chunk_steps=1, shrink_factor=2, min_lanes=1, rows_per_game=2 * self.max_requests + 8,
                emit_frames=True, donate=False)
            # One level; its sharing decision is static. The forced actor has no calculator layer.
            self.collector.calc_shared = tuple(True for _ in self.collector.levels)
        else:
            self.collector.rebind(roster)
        self.roster = roster
        self.level = self.collector.levels[0]
        with forced_actor(), engine_scope():
            self.lanes, self.book = self.collector.start()(roster.device)
        self.rows = self.v2.allocate_rows(self.collector.row_capacity())
        self.count = 0
        jax.block_until_ready((self.lanes, self.book))
        return self.lanes.carry

    @property
    def carry(self):
        return self.lanes.carry

    def params(self, policy_actions, chance=None):
        """One parameter tree per actor archive, each holding the forced logits of ITS rows (level.forward)."""
        import jax.numpy as j
        flat = forced_logits(policy_actions)
        out = []
        for actor in range(len(FORCED_ARCHIVES)):
            rows = [i for a, idx in self.level.forward if a == actor
                    for i in (range(2) if idx is None else list(np.asarray(idx)))]
            tree = {'a2_forced_logits': j.asarray(flat[rows] if rows else flat)}
            if chance is not None:
                tree['a2_chance'] = chance
            out.append(tree)
        return tuple(out)

    def lower_only(self, policy_actions, chance=None):
        """Development diagnosis (A2_LOWER_ONLY=1, with --execution eager so nothing else compiles): trace and LOWER
        the collector program exactly as RefillCollector.compile does (bind_calc, the start, every level's kernel
        under the trace memo), with NO .compile() and no execution, so a tracing or shape error surfaces with its
        traceback within host limits. Prints LOWER_OK with the lowering seconds and exits."""
        import jax
        from . import trace_memo
        params = self.params(policy_actions, chance)
        c = self.collector
        timings = {}
        with jax.disable_jit(False), forced_actor():
            c.bind_calc(params)
            device = self.roster.device
            began = time.monotonic()
            lanes, book = jax.eval_shape(c.start(), device)
            rows = jax.eval_shape(lambda: self.v2.allocate_rows(c.row_capacity()))
            c.start().lower(device)
            timings['start_lower'] = round(time.monotonic() - began, 1)
            memo = trace_memo.Session()
            for level in range(len(c.levels)):
                began = time.monotonic()
                with memo:
                    text = c.kernel(level).lower(lanes, book, rows, device, params).as_text()
                timings[f'kernel_lower_{c.levels[level].lanes}'] = round(time.monotonic() - began, 1)
                timings[f'kernel_text_sha256_{c.levels[level].lanes}'] = hashlib.sha256(text.encode()).hexdigest()
                del text
            memo.close()
        print(json.dumps(dict(LOWER_OK=True, timings=timings)), flush=True)
        sys.exit(0)

    def step(self, policy_actions, chance=None):
        import jax
        if os.environ.get('A2_LOWER_ONLY'):
            self.lower_only(policy_actions, chance)
        if os.environ.get('A2_IDENTITY_L3'):
            from . import a2_l3_identity          # identity harness: lowers tick and refill on this step's signature
            a2_l3_identity.capture_l3(self, policy_actions, chance)
        before = int(self.count)
        if not _ENGINE.get('eager') and not self.compiled:
            # Compiled execution goes through the trainer's own entry (v2_collector.RefillCollector.compile, as the
            # December launch calls it: v2_fused.py collector.compile(tree, threads=...)): explicit lower+compile of
            # the start, kernel and compactions under its trace memo; start() and kernel() then use the executables.
            # The first step's parameter tree gives the shapes (forced logits per actor archive, witness chance).
            started = time.monotonic()
            cache_events = _persistent_cache_counter()
            with forced_actor(), engine_scope():
                self.compile_seconds = self.collector.compile(self.params(policy_actions, chance), threads=COMPILE_THREADS)
            cache_events = cache_events.finish()
            self.cache_events = cache_events
            _WARM_CACHE.update(events=cache_events, compiled=True)
            from . import a2_runtime_identity as RI
            if not _WARM_CACHE.get('allow_cold'):
                wc = RI.warm_cache_record(execution='compiled', cache_events=cache_events, claimed_warm=True)
                try:
                    RI.assert_warm_cache(wc, execution='compiled')
                except RI.RuntimeIdentityError as exc:
                    raise SystemExit(f'{exc.code}: {exc.detail}') from None
            self.compiled = True
            self.lowering_id = lowering_id(self.collector, self.lanes, self.book, self.rows, self.roster.device,
                                           self.params(policy_actions, chance))
            _LOWERING['id'] = self.lowering_id
            _timing(dict(case='compile', wall_s=round(time.monotonic() - started, 1), compile_seconds=self.compile_seconds,
                         lowering_id=self.lowering_id, persistent_cache=cache_events,
                         trace_memo=getattr(self.collector, 'trace_memo_stats', None)))
        with forced_actor(), engine_scope():
            self.lanes, self.book, self.rows, out, frames = self.collector.kernel(0)(
                self.lanes, self.book, self.rows, self.roster.device, self.params(policy_actions, chance))
        live, cursor, count = jax.device_get(out)
        self.count = int(count)
        host = jax.device_get(frames)
        record = {name: (None if value is None else np.asarray(value)[0, 0]) for name, value in host._asdict().items()}
        new = jax.device_get(jax.tree.map(lambda x: x[before:self.count], self.rows))
        rows = [{name: np.asarray(getattr(new, name))[k] for name in new._fields} for k in range(self.count - before)]
        carry = self.lanes.carry
        status = int(np.asarray(carry.status)[0])
        from .v5_device_rollout import REFUSED
        refused = np.asarray([status == REFUSED])
        if _PERSIST['dir'] is not None:
            self.successor_host = jax.device_get(carry)      # the successor carry, kept for the persisted D shard
        return LaneStep(record, rows, carry.state, status, refused)


# The frozen permitted removals (extension 5 and its note on |debug| lines): whole lines only, as an ordered
# byte-preserving projection.
# - The whole |debug| KIND, on every Custom Game run: lines emitted only under the format's debugMode (at the pin,
#   sim/battle.ts:221 and 3223-3227; "[Gen 3] Custom Game" sets debug: true, "[Gen 3] Random Battle" has none).
#   a2_wire.debug_producer_check binds this to the pin: no unconditional debug producer may exist there.
# - Two exact lines that occur only with authored witness sets, never in a Random Battle game: Splash's '|-nothing'
#   message and the start-of-battle EV-limit warning for authored EVs.
# Nothing else is removed: the Custom Game tier and rule box go to the owner wire as they are (public_annotations
# admits them), and |win|/|tie| are consumed as terminal lifecycle controls by the live owning backend's own ingest
# (device_protocol_reference.BackendReference over live_protocol_actor.JaxBackend), not removed.
FROZEN_REMOVAL_KINDS = ('debug',)
FROZEN_REMOVAL_LINES = ('|-nothing', "|bigerror|Warning: One player isn't adhering to a 510 EV limit, and the other "
                        "player is.")
BRIDGE_REMOVAL_KINDS = frozenset({'debug'})      # on slice and bridge pairs, any other removal refuses the pair


def removal_key(line):
    """The removal a line falls under ('debug' for the whole kind, the exact line for the two literals), or None."""
    if line.startswith('|debug|') or line == '|debug':
        return 'debug'
    if line in FROZEN_REMOVAL_LINES:
        return '-nothing' if line == '|-nothing' else 'bigerror_ev_limit'
    return None


def _canonical_request_sha256(request):
    """One request digest across the tooling: the canonical sorted-key JSON (a2_lower_w.canonical_request_sha256)."""
    from .a2_lower_w import canonical_request_sha256
    return canonical_request_sha256(request)


def _bridge_independent(snapshot):
    """The gate bridge's per-side active requests, read directly at the boundary (key `sideActiveRequests`, from its
    reviewed evidence-only patch), or None when the bridge emits none."""
    value = (snapshot or {}).get('sideActiveRequests')
    if value is None:
        return None
    if isinstance(value, dict):
        value = [value.get('p1'), value.get('p2')]
    return dict(source='side.activeRequest', requests=list(value))


def project_channel(lines, removed):
    """The byte-preserving ordered projection of one owner channel: the input with only whole lines under a frozen
    removal taken out, order kept, every other line byte-identical. Counts removals by key into `removed`."""
    out = []
    for line in lines:
        key = removal_key(line)
        if key is None:
            out.append(line)
        else:
            removed[key] += 1
    return out


def all_routes(observation, state, seat):
    """[9] engine actions: engine_device_observation.map_actions of every policy action 0..8 for one observer seat
    (the observation and the active index repeated over the nine actions; map_actions reads nothing else)."""
    import jax
    import jax.numpy as j
    from .engine_device_observation import map_actions
    nine = jax.tree.map(lambda x: j.repeat(x, 9, axis=0), observation)
    return map_actions(nine, state._replace(active=j.repeat(state.active, 9, axis=0)), j.full((9,), seat, j.int32),
                       j.arange(9, dtype=j.int32))


def route(routes, policy_masks, gate_actions, requested):
    """Per seat, the first D-legal policy action whose routed engine action equals the gate's engine action.

    routes: [2,9] engine action of each policy action (all_routes). A requested seat with no such action is a ROUTING
    difference (the first legal action, or 0, is then forced, and the game identity check will refuse the pair if
    the engine plays differently). An unrequested seat takes the first action routing to the gate's placeholder, else
    0. Returns (policy_actions [2], routing [2]: None or the difference)."""
    chosen, routing = [], []
    for seat in range(2):
        legal = [int(a) for a in np.flatnonzero(np.asarray(policy_masks[seat]))]
        pool = legal if legal else list(range(9))
        hits = [a for a in pool if int(routes[seat][a]) == int(gate_actions[seat])]
        if hits:
            chosen.append(hits[0]);routing.append(None)
        else:
            chosen.append(pool[0] if pool else 0)
            routing.append(dict(gate_engine_action=int(gate_actions[seat]), d_legal=legal,
                                d_routes=[int(x) for x in routes[seat]]) if requested[seat] else None)
    return chosen, routing


# --------------------------------------------------------------------------------------------------------------------
# Per-decision comparison.

VIEW_FIELDS = ('numeric_features', 'categorical_ids', 'token_type_ids', 'attention_mask', 'legal_action_mask',
               'switch_targets')


def view_arrays(observation, row=0):
    """Host numpy arrays of one D observation row, keyed as device_observation_parity.SHAPES."""
    return {name: np.asarray(getattr(observation, name))[row] for name in VIEW_FIELDS}


def first_diffs(a, b, *, names=('d', 'w'), pair='DW', tokens=29, skip=('switch_targets',)):
    """Per-cell differences of two views on tokens [0, tokens): exact, except at most one float32 ULP on the four
    cumulative numeric writers (encoder_parity_policy.compare_numeric). Raw switch_targets coordinates are skipped
    (routed identities are compared separately). Returns (first FIRST_DIFF_CAP entries, total count)."""
    from .encoder_parity_policy import compare_numeric
    out, total = [], 0
    def add(field, token, column, x, y):
        nonlocal total
        total += 1
        if len(out) < FIRST_DIFF_CAP:
            out.append({'view_pair': pair, 'field': field, 'token': token, 'column': column,
                        names[0]: x, names[1]: y})
    bad, _ = compare_numeric(np.asarray(a['numeric_features'], np.float64)[:tokens],
                             np.asarray(b['numeric_features'], np.float64)[:tokens])
    for t, c in np.argwhere(bad):
        add('numeric_features', int(t), int(c), float(a['numeric_features'][t, c]), float(b['numeric_features'][t, c]))
    cat = np.asarray(a['categorical_ids'])[:tokens] != np.asarray(b['categorical_ids'])[:tokens]
    for t, c in np.argwhere(cat):
        add('categorical_ids', int(t), int(c), int(a['categorical_ids'][t, c]), int(b['categorical_ids'][t, c]))
    for field in ('token_type_ids', 'attention_mask'):
        x, y = np.asarray(a[field])[:tokens], np.asarray(b[field])[:tokens]
        for t in np.flatnonzero(x != y):
            add(field, int(t), None, x[t].item(), y[t].item())
    for field in ('legal_action_mask', 'switch_targets'):
        if field in skip:
            continue
        x, y = np.asarray(a[field]), np.asarray(b[field])
        for t in np.flatnonzero(x != y):
            add(field, int(t), None, x[t].item(), y[t].item())
    return out, total


PARITY_FAMILIES = ('numeric_features', 'categorical_ids', 'token_type_ids', 'attention_mask', 'legal_action_mask',
                   'switch_routing')


def parity_summary(diffs):
    """{family: None | its first difference} over PARITY_FAMILIES (a row's gate: every value None)."""
    out = {family: None for family in PARITY_FAMILIES}
    for d in diffs:
        family = d.get('family', d['field'])
        if family in out and out[family] is None:
            out[family] = d
    return out


def lane_identities(view, request, switch_name):
    """Sorted identities of a view's legal lanes: move lanes 0-3 by the seat's request move id in that position,
    switch lanes 4-8 by switch_name(lane target) (D: stable physical position; W: own-request party index)."""
    if request is None:
        return ()
    legal = np.asarray(view['legal_action_mask'])
    moves = ((request.get('active') or [{}])[0] or {}).get('moves', [])
    out = set()
    for lane in range(4):
        if legal[lane]:
            out.add('move:' + (wire.canonical_move(moves[lane].get('id') or moves[lane].get('move'))
                                if lane < len(moves) else f'?lane{lane}'))
    for lane in range(5):
        if legal[4 + lane]:
            out.add('switch:' + str(switch_name(int(view['switch_targets'][lane]))))
    return tuple(sorted(out))


def routed_switch_diff(d, w, request, state_host, seat, vocab):
    """The routed identity of the five switch lanes (A2.3.1): D's lane names a stable physical position, W's an index
    into the seat's own request party; both must name the same Pokemon on every lane either side allows, and an
    empty lane must be empty on both sides. Returns None, or the first differing lane as a parity entry."""
    if request is None:
        return None
    legal_d, legal_w = np.asarray(d['legal_action_mask']), np.asarray(w['legal_action_mask'])
    for lane in range(5):
        if not (legal_d[4 + lane] or legal_w[4 + lane]):
            continue
        td, tw = int(d['switch_targets'][lane]), int(w['switch_targets'][lane])
        name_d = wire.toid(vocab['species'][int(state_host['species'][0, seat, td])]) if td >= 0 else None
        name_w = wire.request_species(request, tw) if 0 <= tw < len(request['side']['pokemon']) else None
        if name_d != name_w:
            return {'view_pair': 'DW', 'family': 'switch_routing', 'field': 'switch_targets', 'token': lane,
                    'column': None, 'd': name_d, 'w': name_w}
    return None


def d_seat(observation, routes, state_host, seat, vocab, request_categories):
    """D's Stage 1 facts for one seat from the D view actually built: legal identities ('move:<engine slot move>',
    'switch:<species>'), the request kind field token category 0 encodes, and the error bitfield."""
    legal = np.asarray(observation['legal_action_mask'])
    active = int(state_host['active'][0, seat])
    identities = []
    for a in np.flatnonzero(legal):
        e = int(routes[a])
        if e < 4:
            move = int(state_host['moves'][0, seat, active, e])
            identities.append('move:' + wire.canonical_move(vocab['moves'][move]))
        else:
            lane = e - 4
            target = lane + (1 if lane >= active else 0)
            identities.append('switch:' + wire.toid(vocab['species'][int(state_host['species'][0, seat, target])]))
    category = int(np.asarray(observation['categorical_ids'])[0, 0])
    kinds = [int(x) for x in np.asarray(request_categories)]
    kind = R.DEV_KINDS[kinds.index(category)] if category in kinds else f'unknown:{category}'
    return dict(legal=sorted(set(identities)), kind=kind)


def sim_engine_legal(request, state_host, seat, vocab):
    """The simulator's legal identities named through the gate's own move mapping (fidelity.request_slot): a request
    move maps to the engine slot of the same move, and the lock pseudo-moves (Struggle, Recharge) map to slot 0, so
    both sides name moves by the engine slot's move."""
    from .fidelity import request_slot
    active = int(state_host['active'][0, seat])
    own = [wire.canonical_move(vocab['moves'][int(m)]) for m in state_host['moves'][0, seat, active]]
    out = []
    for identity in wire.sim_legal(request):
        kind, name = identity.split(':', 1)
        if kind == 'move':
            slot = request_slot(name, own)
            out.append('move:' + (own[slot] if slot >= 0 else '?' + name))
        else:
            out.append(identity)
    return sorted(set(out))


def stage1(sim, dev, seat, opponent_sim_requested):
    """Stage 1 for one seat: the simulator's request facts against what the collector actually emitted. Returns the
    list of differing field names (empty = ok)."""
    diffs = []
    if sim['requested'] != dev['requested']:
        diffs.append('requested')
    if sim['wait'] and dev['requested']:
        diffs.append('row_on_waiting_seat')
    if (sim['kind'] == 'force_switch') != (dev['kind'] == 'forced') and (sim['requested'] or dev['requested']):
        diffs.append('force_switch')
    expected_kind = {'none': ('done',), 'wait': ('done', 'no_legal', 'forced', 'ordinary'),
                     'force_switch': ('forced',), 'active': ('ordinary',)}[sim['kind']]
    if sim['requested'] and dev['kind'] not in expected_kind:
        diffs.append('request_kind')
    if not sim['requested'] and dev['trainable']:
        diffs.append('trainable_on_unrequested_seat')
    if not sim['requested'] and dev['hidden_mask_any']:
        diffs.append('hidden_target_on_unrequested_seat')
    if dev['opponent_mask'] and not (sim['requested'] and opponent_sim_requested):
        diffs.append('opponent_target_on_unrequested_seat')
    if (sim['requested'] or dev['requested']) and sim['legal_engine'] != dev['legal']:
        diffs.append('legal_set')
    if dev['rows_emitted'] and not sim['requested']:
        diffs.append('learner_row_on_unrequested_seat')
    return diffs


# --------------------------------------------------------------------------------------------------------------------
# Eligibility from the bound game record, independently of this runner's comparator.

def eligible_steps(bound, *, played_steps=None):
    """(first ineligible request step, reason) from a bound gate row, via the ONE closed eligibility table
    (`a2_runtime_identity.resolve_unit_eligibility`).

    - Unknown statuses fail closed (`UnknownUnitStatusError`, code `UNKNOWN_UNIT_STATUS`).
    - Fatal statuses (`SHOWDOWN_ERROR`, `UNRESOLVED`, `HARNESS_ERROR`, `UNRESOLVED_CHANCE_ROLE`) never shorten
      the scored prefix (`first_ineligible = request_steps`, `reason = None`).
    - `STATE_MISMATCH`, `TERMINAL_MISMATCH`, and turn-cap successor `LEGAL_ACTION_MISMATCH` at step `m` keep
      step `m` eligible (`m + 1`). Pre-action `LEGAL_ACTION_MISMATCH` and `GPU_INVALID_ACTION` cut at `m`.
    - `NO_REFERENCE_REQUEST` without `mismatch_step` keeps the played prefix (`played_steps` or `steps - 1`).
    """
    from . import a2_runtime_identity as RI
    res = RI.resolve_unit_eligibility(
        'bridge',
        bound.get('status'),
        bound.get('request_steps'),
        mismatch_step=bound.get('mismatch_step'),
        mismatch_phase=bound.get('mismatch_phase'),
        played_steps=played_steps,
        last_step=bound.get('last_step'),
    )
    return res.first_ineligible, res.mismatch_phase


# --------------------------------------------------------------------------------------------------------------------
# The bridge observer: the gate's own observer (digest, triggers, firings) plus the three views at every boundary.

def _sha(value):
    return hashlib.sha256(R.canonical_line(value).encode()).hexdigest()


def _host_state(state):
    out = {name: np.asarray(getattr(state, name)) for name in ('active', 'moves', 'species', 'done', 'turn', 'hp')}
    for name in ('volatile', 'attract_source'):          # attract_source exists on heads with the infatuation leaf
        if hasattr(state, name):
            out[name] = np.asarray(getattr(state, name))
    return out


ATTRACT_BIT = 128      # the engine's ATTRACT volatile bit (effect_probe's attract check)
POSITIONS = 'abcdef'   # sim/state.ts toRef: a Pokemon reference is '[Pokemon:<side id><position letter>]'


def _sim_attract_source(battle, side, physical):
    """The simulator's recorded infatuation source for the Pokemon at stable physical index `physical` of `side`,
    mapped to the stable physical index on the opposing side (via the reference's current position and that
    Pokemon's pzIndex), or -1."""
    mons = battle['sides'][side]['pokemon']
    mon = next((m for m in mons if int(m.get('pzIndex', -1)) == physical), None)
    attract = ((mon or {}).get('volatiles') or {}).get('attract') if mon else None
    ref = (attract or {}).get('source')
    if not isinstance(ref, str) or not ref.startswith('[Pokemon:') or not ref.endswith(']'):
        return -1
    slot = ref[len('[Pokemon:'):-1]
    other = next((s for s in battle['sides'] if s.get('id') == slot[:2]), None)
    if other is None or len(slot) != 3 or slot[2] not in POSITIONS:
        return -1
    position = POSITIONS.index(slot[2])
    return int(other['pokemon'][position].get('pzIndex', -1)) if position < len(other['pokemon']) else -1


def a1_source_rows(case, step, host, battle, lane=0):
    """Rows 'pokezero.a2.a1_source.v1' at a boundary where an infatuation bit is set on either side (engine bit or
    simulator volatile): engine_source = state.attract_source at the stable physical index (None on heads without the
    leaf), sim_source = the simulator's recorded source mapped to the stable physical index (-1: none), bit = the
    engine's ATTRACT bit."""
    if 'volatile' not in host or battle is None:
        return []
    volatile = host['volatile'][lane]
    rows = []
    for side in (0, 1):
        for physical in range(6):
            bit = bool(int(volatile[side, physical]) & ATTRACT_BIT)
            sim = _sim_attract_source(battle, side, physical)
            if bit or sim != -1:
                engine = int(host['attract_source'][lane][side, physical]) if 'attract_source' in host else None
                rows.append(dict(schema='pokezero.a2.a1_source.v1', case=case, step=int(step), side=side,
                                 physical=physical, engine_source=engine, sim_source=sim, bit=bit))
    if not rows:
        return []
    # A boundary with any bit set: every infatuated member on either side is listed above.
    return rows


# --d-only (test-scoped; changes no default path): the registered compiled-vs-eager cross-check compares D against D,
# so no W reader and no P owner is built or fed. Rows then carry no W/P view, and the run records the mode.
_D_ONLY = {'on': False}
WITNESS_BRIDGE = {'mode': None}
# Where the engine-contract guard module was (or was not) imported on this run's path, by checkpoint.
GUARD_IMPORTS = []
D_ONLY_MODE = 'D-vs-D cross-check; W/P not involved'


class _NoReader:
    """Stands in for W's owning stream under --d-only: accepts every feed, never refuses, gives no view."""
    refusal = None
    adapter = None
    request_line = None

    class backend:
        adapter = None

    def feed(self, lines):
        return None

    def view(self):
        return None, None


class PairObserver:
    """Wraps pin_gate.GameStepObserver (so the comparison digest is the gate's own code) and builds, per request
    boundary, Stage 1 and the D/W/P views. One instance per worker; begin_pair() before each pair."""

    def __init__(self, readers, lane, *, source='bridge', hooks=(), python_owner=None):
        from . import pin_gate
        self.gate = pin_gate.GameStepObserver()
        self.readers, self.lane, self.source, self.hooks = readers, lane, source, tuple(hooks)
        self.python_owner = python_owner          # callable(readers, owner_side, case) -> P owner, or None
        self.consumed_seal = None                 # a2_consumed_check.Seal: every P owner is checked when built
        self.routes_fn = None

    # ---- the gate observer's interface, forwarded -------------------------------------------------------------------
    def begin_pair(self, case, env):
        self.gate.begin_game()
        self.case, self.env = case, env
        self.rows, self.boundaries, self.pending = [], 0, None
        self.log_offsets = [len(x) for x in getattr(env, 'owner_transcripts', ([], []))]
        self.delta = [[], []]                     # owner lines not yet fed, per seat
        self.base_moves = ({}, {})                # per seat: {physical: real move ids}, from the first request
        self.pre_tick_log = []                    # the fault hook's carry changes (role, step, digests)
        self.last_request = [None, None]          # per seat: the last request seen (own facts at the terminal)
        self.channel_mismatch = []
        self.display_violations = []
        self.log_seen = 0
        self.public_history = ([], [])            # each seat's channel lines so far (seen / revealed, for Levitate)
        self.physical_species = None
        self.stream_chunks = []                   # captured player-stream chunks per boundary (bridge)
        self.game_inputs = []                     # per step: the actions (and witness chance tapes) the driver used
        self.transcript_checked = bool(getattr(env, 'owner_transcripts', None) is not None)
        self.removed_kinds = Counter()
        self.w_first_step = [None, None]
        self.streams = ([_NoReader(), _NoReader()] if _D_ONLY['on'] else
                        [self.readers.factory.backend_game(owner_side=s, stream_id=self._stream_id(),
                                                           battle_id=f'{case}/p{s+1}') for s in (0, 1)])
        self.w_lifecycle = [dict(seat=s, owner=f'p{s+1}', battle_id=f'{case}/p{s+1}',
                                 stream_id=getattr(self.streams[s].backend.adapter, 'stream_id', None),
                                 events=[dict(event='reset')]) for s in (0, 1)]
        self.p_owners = [None, None] if self.python_owner is None else [self.python_owner(self.readers, s, case)
                                                                          for s in (0, 1)]
        if self.consumed_seal is not None:
            # The consumed-object check binds each unit's live owners: the simulator child, both W owners and both P
            # owners (a2_consumed_check.Seal; refuses REFUSE_CONSUMED_* by name).
            proc = getattr(env, '_process', None) or getattr(env, '_proc', None)
            if proc is not None and getattr(proc, 'pid', None) is not None:
                self.consumed_seal.register_simulator_child(proc.pid, role='simulator', unit=case)
            for s, stream in enumerate(self.streams):
                self.consumed_seal.check_w_owner(stream, unit=case, owner=f'p{s + 1}')
            for owner in self.p_owners:
                if owner is not None:
                    self.consumed_seal.check_p_owner(owner, unit=case)
        self.p_refusal = [None, None]
        # Item 4 (design v2 section 7): W and P read each seat's CAPTURED client stream, in order, request lines as
        # received; the simulator's snapshot request is only checked against it (a2_lower_w.ledger_record).
        from .a2_lower_w import CapturedPythonOwner, OwnerIngestLedger
        self.captured = [[], []]
        self.captured_mode = False
        self.w_ledgers = [OwnerIngestLedger(s) for s in (0, 1)]
        self.p_captured = [None if o is None else CapturedPythonOwner(o) for o in self.p_owners]
        self.ledger_records = []
        self.last_snapshot = None
        self.hook_rows = []
        self.boundary_list = []
        self.a1_rows = []
        self.started = time.monotonic()

    _counter = 0

    def _stream_id(self):
        PairObserver._counter += 1
        return PairObserver._counter

    def on_initial(self, game, snapshot, initial_events, original, vocab):
        self.gate.on_initial(game, snapshot, initial_events, original, vocab)
        proc = getattr(self.env, '_process', None) or getattr(self.env, '_proc', None)
        if proc is not None and getattr(proc, 'pid', None) is not None:
            ev = 'reset' if (NODE_CHILDREN['seen_pids'] and int(proc.pid) not in NODE_CHILDREN['seen_pids']) else 'launch'
            _verify_live_simulator_pid(proc.pid, role='bridge_simulator', event=ev, unit=self.case)
        self.original, self.vocab = original, vocab
        battle = snapshot.bridge_snapshot['battle']
        if battle.get('reportPercentages') is not True:
            # The display policy needs HP Percentage Mod's percentages; without them Gen 3 shares pixels.
            self.display_violations.append(dict(boundary=0, reason='reportPercentages is not true',
                                                value=battle.get('reportPercentages')))
        self.physical_species = tuple(tuple(wire.toid(x) for x in side) for side in original)
        self._absorb(snapshot.bridge_snapshot['battle'].get('log', []), snapshot)
        self.last_snapshot = snapshot

    def on_step(self, game, index, pre_snapshot, post_snapshot, step_log, native, events, original, vocab):
        self.gate.on_step(game, index, pre_snapshot, post_snapshot, step_log, native, events, original, vocab)
        self._decide(index, pre_snapshot)
        self._absorb(step_log, post_snapshot)
        self.last_snapshot = post_snapshot

    def on_step_error(self, game, index, pre_snapshot, native, events, failure, original, vocab):
        self.gate.on_step_error(game, index, pre_snapshot, native, events, failure, original, vocab)
        self.pending = None
        self._decide(index, pre_snapshot)        # the boundary still has its rows; it is never compared

    def fill_missing(self, request_steps):
        """Rows for request steps the driver stopped at before advancing (e.g. a legal-set mismatch), from the
        last boundary's requests: complete accounting; such steps are never eligible."""
        while self.boundaries < int(request_steps or 0):
            self.pending = None
            snap = self.last_snapshot
            self.decide(self.boundaries, {} if snap is None else (snap.bridge_snapshot.get('boundaryRequests') or {}),
                        None if snap is None else snap.bridge_snapshot.get('battle'),
                        independent=None if snap is None else _bridge_independent(snap.bridge_snapshot))

    def on_compared(self, game, index, state, maps, events, checked):
        self.gate.on_compared(game, index, state, maps, events, checked)

    def attribute(self, row):
        return self.gate.attribute(row)

    def game_record(self, row):
        return self.gate.game_record(row)

    # ---- channels ---------------------------------------------------------------------------------------------------
    def _absorb(self, log_lines, snapshot):
        """Append this step's log lines to each seat's pending channel, and check the derivation against the
        simulator's own player streams captured over the same interval (request lines excluded)."""
        derived = wire.owner_channels(list(log_lines))
        transcripts = getattr(self.env, 'owner_transcripts', None)
        self.push_channels(derived)
        for seat in (0, 1):
            if transcripts is not None:
                chunk = list(transcripts[seat][self.log_offsets[seat]:])
                from .a2_lower_w import _is_own_struggle_sideupdate
                # Transport-only lines are not in the battle log: request and error packets, and the Gen 3 own
                # Struggle activation the simulator sends on the owner's side stream only (sim/side.ts:685).
                captured = [x for x in chunk if not x.startswith(('|request|', '|error|'))
                            and not _is_own_struggle_sideupdate(x, seat)]
                self.log_offsets[seat] = len(transcripts[seat])
                # The captured player stream exactly as received over this interval, chunk boundary preserved
                # (literal request lines included), for the CPU replay.
                self.stream_chunks.append(dict(boundary=self.boundaries, seat=seat, lines=chunk))
                self.captured[seat].extend(chunk)
                self.captured_mode = True
                if captured != derived[seat] and len(self.channel_mismatch) < 8:
                    self.channel_mismatch.append(dict(seat=seat, boundary=self.boundaries,
                        derived_sha256=_sha(derived[seat]), captured_sha256=_sha(captured),
                        derived_count=len(derived[seat]), captured_count=len(captured)))

    def check_transcript(self, full_log, channels):
        """The mandatory transcript check where the simulator's own per-seat channels are captured: the owner-channel
        rule over the raw battle log since the previous boundary must equal the captured channels, seat by seat."""
        seen = getattr(self, 'log_seen', 0)
        derived = wire.owner_channels(list(full_log[seen:]))
        self.log_seen = len(full_log)
        self.transcript_checked = True
        for seat in (0, 1):
            captured = [x for x in channels[seat] if not x.startswith('|request|')]
            if captured != derived[seat] and len(self.channel_mismatch) < 8:
                self.channel_mismatch.append(dict(seat=seat, boundary=self.boundaries, derived_sha256=_sha(derived[seat]),
                                                  captured_sha256=_sha(captured), source='simulator channels'))

    def push_streams(self, streams):
        """Each seat's captured client stream since the previous boundary (the witness bridge's a2 capture)."""
        for seat in (0, 1):
            self.captured[seat].extend(streams[seat])
        self.captured_mode = True

    def push_channels(self, channels):
        """Each seat's own channel lines since the previous boundary (the simulator's channel rule)."""
        for seat in (0, 1):
            self.delta[seat].extend(channels[seat])
            for line in wire.hp_display_violations(channels[seat], seat)[:2]:
                if len(self.display_violations) < 8:
                    self.display_violations.append(dict(boundary=self.boundaries, seat=seat, reason='opponent HP not '
                                                        'a percentage', line_sha256=_sha(line)))

    # ---- the D advance closure handed to the gate driver ------------------------------------------------------------
    step_limit = None
    pre_tick = None        # fn(role 'D'|'W0'|'W1', case, step, value) -> value (None or the same object: unchanged)

    def advance(self, state, actions, chance=None):
        try:
            out = self._advance(state, actions, chance)
            if self.consumed_seal is not None:
                self.consumed_seal.record_d_use(self.case, steps=self.boundaries + 1)
            return out
        except Exception:
            import traceback
            traceback.print_exc(file=sys.stderr)
            sys.stderr.flush()
            raise

    def _advance(self, state, actions, chance=None):
        """fidelity.run_one_game's advance: build the D view at this boundary, route the gate's engine actions
        through it, and run one collector tick with those actions forced."""
        if self.step_limit is not None and self.boundaries >= self.step_limit:
            raise StepLimit(self.boundaries)
        import jax
        import jax.numpy as j
        started = time.monotonic()
        carry = self.lane.carry
        if self.pre_tick is not None:
            # A fault's pre-tick carry hook (--fault pin_disjoint): applied on the host between ticks, after the
            # previous tick completed; the modified carry feeds the next tick. Hashes recorded before and after.
            changed = self.pre_tick('D', self.case, self.boundaries, carry, get_belief=self._get_belief,
                                    put_belief=self._put_belief)
            if changed is not None and changed is not carry:
                self.pre_tick_log.append(dict(role='D', step=self.boundaries, before=_tree_digest(carry),
                                              after=_tree_digest(changed)))
                self.lane.carry = carry = changed
        if self.routes_fn is None:
            self.routes_fn = scoped(jax.jit(all_routes, static_argnums=2))
        live = np.asarray(carry.status) == 0
        requested, masks, observations, physical = self.readers.observe(carry.state, carry.public, j.asarray(live))
        legal = [np.asarray(observations[s].legal_action_mask)[0] for s in (0, 1)]
        routes = [np.asarray(self.routes_fn(observations[s], carry.state, s)) for s in (0, 1)]
        gate = np.asarray(actions)[0]
        policy, routing = route(routes, legal, gate, np.asarray(requested)[0])
        out = self.lane.step(policy, chance)
        successor = None
        if os.environ.get('A2_SUCCESSOR_DIGEST') == '1':
            # The successor's observation-relevant carry, field by field (development cross-check; off in rate runs):
            # every Carry field except `truth` (the oracle record, read by no seat's observation).
            succ = self.lane.carry
            successor = {name: _tree_digest(getattr(succ, name)) for name in SUCCESSOR_FIELDS}
        views = [view_arrays(o) for o in observations]
        # The D tensors are the collector's own Frames record; the view built here for routing must equal it.
        consistent = []
        for seat in (0, 1):
            same = all(np.array_equal(np.asarray(out.frames[name][seat]), views[seat][name])
                       for name in ('numeric_features', 'categorical_ids', 'token_type_ids', 'attention_mask',
                                    'legal_action_mask'))
            consistent.append(same)
            for name in ('numeric_features', 'categorical_ids', 'token_type_ids', 'attention_mask', 'legal_action_mask'):
                views[seat][name] = np.asarray(out.frames[name][seat])
        from types import SimpleNamespace
        self.pending = dict(state=_host_state(carry.state), engine_state_sha256=_tree_digest(carry.state),
            # D's knocked-off mark lives on engine State (state.py item_knocked, by physical slot), for facts_D.
            knocked_state=SimpleNamespace(item_knocked=np.asarray(carry.state.item_knocked)),
            successor_carry_sha256=successor,
            successor=self.lane.successor_host,
            pre=jax.device_get(carry) if _PERSIST['dir'] is not None else None,
            observations=views, view_consistent=consistent,
            trackers=jax.device_get(carry.public),
            errors=[int(np.asarray(o.error)[0]) for o in observations], requested=np.asarray(requested)[0].tolist(),
            routes=routes, routing=routing, policy=policy, gate_actions=gate.tolist(), lane=out,
            turn=int(np.asarray(carry.state.turn)[0]))
        _timing(dict(case=self.case, step=self.boundaries, advance_s=round(time.monotonic() - started, 3),
                     execution='eager' if _ENGINE.get('eager') else 'compiled',
                     **_take_phases(getattr(self, '_last_advance_end', None) if self.boundaries else None),
                     started_after_last_s=None if not self.boundaries or getattr(self, '_last_advance_end', None) is None
                     else round(started - self._last_advance_end, 4)))
        self._last_advance_end = time.monotonic()
        return _Advance(out.state, out.invalid_actions)

    # ---- the Python owner view (P) ----------------------------------------------------------------------------------
    def _p_step_captured(self, seat, index, fed, requested):
        """P fed the SAME projected captured lines as W (request lines included, in order) and viewed from the
        chunk's own captured request line (a2_lower_w.CapturedPythonOwner): (arrays, None), (None, refusal), or None."""
        owner = self.p_captured[seat]
        if owner is None:
            return None
        if self.p_refusal[seat] is not None:
            return (None, self.p_refusal[seat])
        from .a2_python_view import PRefused
        try:
            owner.feed(list(fed), step=index)
            if not requested:
                return None
            return (owner.view(step=index), None)
        except PRefused as refused:
            self.p_refusal[seat] = dict(refused.reason)
            return (None, self.p_refusal[seat])

    def _p_step(self, seat, index, public, request, requested):
        """Feed P the same projected owner lines W receives (requests enter through view), and take its view when the
        seat is requested: (arrays, None), (None, refusal) once refused (sticky), or None without a P owner or view."""
        owner = self.p_owners[seat]
        if owner is None:
            return None
        if self.p_refusal[seat] is not None:
            return (None, self.p_refusal[seat])
        from .a2_python_view import PRefused
        try:
            owner.feed(list(public), step=index)
            if not requested:
                return None
            view = owner.view(request, step=index)
            if _P_CONSTRUCTED['record'] is None:
                # p_constructed once per run, after the first P view (so the dex and whitelist it consumed are
                # recorded), from the owner's own environment (gpu_engine/a2_python_constructed.p_constructed).
                try:
                    from .a2_python_constructed import p_constructed
                    _P_CONSTRUCTED['record'] = p_constructed(owner, registered_root=_P_CONSTRUCTED['root'])
                except Exception as error:
                    _P_CONSTRUCTED['record'] = dict(error=f'{type(error).__name__}: {error}'[:500])
            return (view, None)
        except PRefused as refused:
            self.p_refusal[seat] = dict(refused.reason)
            return (None, self.p_refusal[seat])

    # ---- belief access for a fault's pre-tick hook ---------------------------------------------------------------
    def _w_slot(self, state, side, physical):
        """The W fold's encounter slot of the holder at stable physical index `physical` of `side` (by species)."""
        import jax
        from . import effect_probe_device as dev
        mons = dev.b2_side(jax.device_get(state), 0, 0, side, self.readers.catalog)['mons']
        species = self.physical_species[side][physical]
        slots = [k for k, m in enumerate(mons) if m is not None and m['species'] == species]
        if len(slots) != 1:
            raise ValueError(f'pre-tick hook: holder {side}:{physical} ({species}) has no unique W encounter slot')
        return slots[0]

    def _get_belief(self, value, role, side, physical):
        """(BeliefState of one holder, [2] uint32 source pool bits of its species) from a carry: D's visible-belief
        slice at physical_to_public(side, physical), or W's fold beliefs at the holder's encounter slot."""
        import jax
        import jax.numpy as j
        if role == 'D':
            from . import engine_device_visible_belief as vb
            trackers = value.public
            r, at, species, pool, valid = vb._member(trackers, self.readers.tables.belief, side,
                                                      j.asarray([physical], j.int32), True)
            if not bool(np.asarray(valid)[0]):
                raise ValueError(f'pre-tick hook: holder {side}:{physical} is not an admitted D belief subject')
            state = vb._state(trackers, r, side, at, species)
            return jax.tree_util.tree_map(lambda x: x[0], state), pool[0]
        slot = self._w_slot(value, side, physical)
        beliefs = value.beliefs
        one = jax.tree_util.tree_map(lambda x: x[0, side, slot], beliefs)
        pool = self.readers.catalog.source.device.pool[one.species]
        return one, pool

    def _put_belief(self, value, role, side, physical, state):
        """Write back only pin, pin_active and conflicts of one holder."""
        import jax.numpy as j
        if role == 'D':
            trackers = value.public
            at = int(np.asarray(trackers.physical_to_public)[0, side, physical])
            carry = trackers.visible_belief
            carry = carry._replace(pin=carry.pin.at[0, side, at].set(state.pin),
                                   pin_active=carry.pin_active.at[0, side, at].set(state.pin_active),
                                   conflicts=carry.conflicts.at[0, side, at].set(state.conflicts))
            return value._replace(public=trackers._replace(visible_belief=carry))
        slot = self._w_slot(value, side, physical)
        b = value.beliefs
        b = b._replace(pin=b.pin.at[0, side, slot].set(state.pin),
                       pin_active=b.pin_active.at[0, side, slot].set(state.pin_active),
                       conflicts=b.conflicts.at[0, side, slot].set(state.conflicts))
        return value._replace(beliefs=b)

    # ---- one decided boundary -----------------------------------------------------------------------------------------
    def _take_submitted_choices(self):
        env = getattr(self, 'env', None)
        if env is None or not hasattr(env, 'last_submitted_choices'):
            return None
        raw = env.last_submitted_choices
        env.last_submitted_choices = None
        if not isinstance(raw, dict):
            return None
        return (raw.get('p1'), raw.get('p2'))

    def _decide(self, index, pre_snapshot):
        self.decide(index, pre_snapshot.bridge_snapshot.get('boundaryRequests') or {},
                    pre_snapshot.bridge_snapshot.get('battle'),
                    independent=_bridge_independent(pre_snapshot.bridge_snapshot),
                    submitted_actions=self._take_submitted_choices())

    def decide(self, index, requests, battle=None, independent=None, submitted_actions=None):
        """Build boundary `index` (the request decided there) from the stashed D advance and the simulator's requests
        at that boundary ({'p1': request|None, 'p2': request|None})."""
        from .engine_device_observation import ERROR_KINDS
        if not NODE_CHILDREN['checked'] and NODE_CHILDREN.get('identity') is not None:
            # Mid-unit, while the simulator, gate bridge and P owners are live: verify the actual Node children.
            verify_node_children(NODE_CHILDREN['identity'], NODE_CHILDREN['roots'])
        pending, self.pending = self.pending, None
        request = (requests.get('p1'), requests.get('p2'))
        frames = pending['lane'].frames if pending is not None else None
        sim = [wire.sim_seat_facts(request[s]) for s in (0, 1)]
        w_views = [None, None]
        lines = (list(self.delta[0]), list(self.delta[1]))
        for seat in (0, 1):
            self.public_history[seat].extend(lines[seat])
        discr = [discriminating_levitate(battle, seat, self.public_history[seat]) for seat in (0, 1)]
        p_views = [None, None]
        for seat in (0, 1):
            if self.captured_mode:
                # The captured chunk, projected (frozen whole-line removals only), request lines as received.
                fed = project_channel(self.captured[seat], self.removed_kinds)
                self.captured[seat] = []
                self.w_ledgers[seat].record(fed)
                p_views[seat] = self._p_step_captured(seat, index, fed, sim[seat]['requested'])
            else:
                public = project_channel(self.delta[seat], self.removed_kinds)
                fed = public + ([] if request[seat] is None else ['|request|' + json.dumps(request[seat])])
                p_views[seat] = self._p_step(seat, index, public, request[seat], sim[seat]['requested'])
            refusal = self.streams[seat].feed(fed)
            self.w_lifecycle[seat]['events'].append(dict(event='feed', step=index, lines=len(fed),
                                                         sha256=_sha(fed), refused=refusal is not None))
            if refusal is not None and self.w_first_step[seat] is None:
                self.w_first_step[seat] = index
            self.delta[seat] = []
            if sim[seat]['requested'] and refusal is None:
                if self.pre_tick is not None and self.streams[seat].refusal is None:
                    adapter = self.streams[seat].adapter
                    changed = self.pre_tick(f'W{seat}', self.case, self.boundaries, adapter.state,
                                            get_belief=self._get_belief, put_belief=self._put_belief)
                    if changed is not None and changed is not adapter.state:
                        self.pre_tick_log.append(dict(role=f'W{seat}', step=self.boundaries,
                                                      before=_tree_digest(adapter.state), after=_tree_digest(changed)))
                        adapter.state = changed
                arrays, refusal = self.streams[seat].view()
                if refusal is not None and self.w_first_step[seat] is None:
                    self.w_first_step[seat] = index
                w_views[seat] = (arrays, refusal)
            elif sim[seat]['requested']:
                w_views[seat] = (None, refusal)
        reconcile = None
        if self.captured_mode:
            from .a2_lower_w import ledger_record
            # The simulator's own per-side active request, read at the boundary, is the independent source; without it
            # (the gate bridge emits none before its reviewed patch) the source is named absent, never filled from the
            # stream cache (boundaryRequests).
            source = (independent or {}).get('source') or 'absent'
            given = list((independent or {}).get('requests') or (None, None))
            # P is reconciled only when the run has P owners (--no-p runs have none; absence is not a missing ingest).
            readers_in = {} if all(x is None for x in self.p_captured) else dict(P=self.p_captured)
            reconcile = ledger_record(self.w_ledgers, given, request_source=source, reader_ingests=readers_in)
            self.ledger_records.append(dict(step=index, **reconcile))
        for seat in (0, 1):
            dev = None
            if pending is not None:
                s_facts = sim_engine_legal(request[seat], pending['state'], seat, self.vocab)
                sim[seat]['legal_engine'] = s_facts
                ds = d_seat(pending['observations'][seat], pending['routes'][seat], pending['state'], seat, self.vocab,
                            self.readers.tables.request_categories)
                lane_rows = [r for r in pending['lane'].rows if int(r['owners']) == seat]
                dev = dict(requested=bool(frames['requested'][seat]), valid=bool(frames['policy_valid'][seat]),
                    trainable=bool(frames['trainable'][seat]), opponent_mask=bool(frames['semantic_mask'][seat]),
                    hidden_mask_any=bool(np.asarray(frames['hidden_mask'][seat]).any()), rows_emitted=len(lane_rows),
                    kind=ds['kind'], legal=ds['legal'], error=pending['errors'][seat],
                    error_kinds=[k for b, k in enumerate(ERROR_KINDS) if pending['errors'][seat] & (1 << b)],
                    view_requested=bool(pending['requested'][seat]),
                    # Byte digests of this seat's D tensors and compacted learner rows, for compiled-against-eager and
                    # cross-run identity checks without storing tensors.
                    tensor_sha256=_tensor_digest(pending['observations'][seat]),
                    rows_sha256=_tensor_digest({str(k): r for k, r in enumerate(lane_rows)}))
            stream_line = getattr(self.streams[seat], 'request_line', None) if getattr(self, 'streams', None) else None
            ingest = None if not self.captured_mode else dict(
                W=self.w_ledgers[seat].row_ingest(),
                P=None if self.p_captured[seat] is None else self.p_captured[seat].row_ingest(),
                codes=[] if reconcile is None else list(reconcile['seats'][seat]['codes']) + list(reconcile['codes']))
            sub_act = None
            if submitted_actions is not None and sim[seat]['requested']:
                val = submitted_actions[seat]
                sub_act = str(val) if val else None
            self.rows.append(dict(index=index, seat=seat, sim=sim[seat], dev=dev, request=request[seat], discr=discr[seat],
                                  ingest=ingest, submitted_action=sub_act, battle=battle,
                                  stream_request_sha256=None if stream_line is None else _sha(stream_line),
                                  lines=lines[seat], w=w_views[seat], p=p_views[seat], pending=pending))
        if pending is not None:
            self._boundary(index, request, battle, lines, pending, w_views, sim)
        self.boundaries += 1

    def _boundary(self, index, request, battle, lines, pending, w_views, sim):
        """The a2_records.Boundary of this decided boundary, handed to every hook (anchors, source-index check)."""
        import jax
        from . import a2_facts
        rd = self.readers
        law_on = rd.recipe['set_posterior_law'] is not None
        def d_name(o):
            return lambda t: self.physical_species[o][t] if 0 <= t < 6 else f'?{t}'
        def w_name(o):
            return lambda t: (wire.request_species(request[o], t)
                              if request[o] is not None and 0 <= t < len(request[o]['side']['pokemon']) else f'?{t}')
        for o in (0, 1):
            a2_facts.first_request_moves(self.base_moves[o], request[o], o, self.physical_species)
            if request[o] is not None:
                self.last_request[o] = request[o]
        facts_d = tuple(a2_facts.facts_D(pending['trackers'], pending['observations'][o], o, self.physical_species,
                                         self.vocab, rd.catalog, item_held_written=law_on,
                                         legal=lane_identities(pending['observations'][o], request[o], d_name(o)),
                                         request=request[o], base_moves=self.base_moves[o],
                                         state=pending['knocked_state'])
                        for o in (0, 1))
        facts_w = []
        for o in (0, 1):
            arrays, refusal = w_views[o] if w_views[o] is not None else (None, None)
            captured = self.streams[o].capture.captured
            state = None if (arrays is None or captured is None) else jax.device_get(captured[0])
            facts_w.append(a2_facts.facts_W(state, arrays, o, self.physical_species, rd.catalog,
                                            item_held_written=law_on, refusal=refusal,
                                            legal=() if arrays is None else lane_identities(arrays, request[o], w_name(o)),
                                            request=request[o], base_moves=self.base_moves[o]))
        facts_p = None
        if self.p_owners[0] is not None:
            from .a2_python_view import facts_P
            facts_p = []
            for o in (0, 1):
                row_p = next((x.get('p') for x in self.rows if x['index'] == index and x['seat'] == o), None)
                arrays, refusal = (row_p if row_p is not None else (None, self.p_refusal[o]))
                try:
                    facts_p.append(facts_P(self.p_owners[o], arrays, self.physical_species, rd.catalog,
                                           item_held_written=law_on, refusal=refusal, request=request[o],
                                           base_moves=self.base_moves[o]))
                except Exception as error:      # P facts must never stop D/W; the refusal is the fact
                    facts_p.append(R.PublicFacts('P', o, (None,) * 6, (None,) * 6, (None,) * 4,
                                                 dict(reason=f'facts_P: {type(error).__name__}: {error}'[:500])))
            facts_p = tuple(facts_p)
        frames = pending['lane'].frames
        rows = [x for x in self.rows if x['index'] == index]
        boundary = R.Boundary(self.source, self.case, int(index), battle, tuple(request),
            tuple(tuple(x) for x in lines), self.physical_species,
            tuple(bool(frames['requested'][s]) for s in (0, 1)),
            tuple(R.DEV_KINDS.index(r['dev']['kind']) if r['dev']['kind'] in R.DEV_KINDS else -1 for r in rows),
            tuple(tuple(r['dev']['legal']) for r in rows),
            dict({'D': facts_d, 'W': tuple(facts_w)}, **({} if facts_p is None else {'P': facts_p})), None)
        self.boundary_list.append(boundary)
        self.a1_rows.extend(a1_source_rows(self.case, index, pending['state'], battle))

    def run_hooks(self, first_ineligible):
        """Hand every boundary before the first post-divergence step to the hooks, in step order (the anchors replay
        the log across consecutive boundaries, so they stop at the first post-divergence boundary)."""
        for boundary in self.boundary_list:
            if boundary.step >= first_ineligible:
                break
            for hook in self.hooks:
                self.hook_rows.extend(hook.observe(boundary) or ())

    def terminal_boundary(self, step, battle, requests):
        """The Boundary after the last decided request: D facts from the final carry; W facts from each owner's
        fold state after the remaining channel lines (no request, so no view and no model-visible columns)."""
        import jax
        import jax.numpy as j
        from . import a2_facts
        rd = self.readers
        law_on = rd.recipe['set_posterior_law'] is not None
        carry = self.lane.carry
        live = np.asarray(carry.status) == 0
        requested, _, observations, _ = rd.observe(carry.state, carry.public, j.asarray(live))
        trackers = jax.device_get(carry.public)
        lines = (list(self.delta[0]), list(self.delta[1]))
        facts_d, facts_w = [], []
        for o in (0, 1):
            facts_d.append(a2_facts.facts_D(trackers, view_arrays(observations[o]), o, self.physical_species,
                                            self.vocab, rd.catalog, item_held_written=law_on,
                                            request=self.last_request[o], base_moves=self.base_moves[o],
                                            state=jax.device_get(carry.state)))
            fed_terminal = project_channel(lines[o], self.removed_kinds)
            refusal = self.streams[o].feed(fed_terminal)
            self.w_lifecycle[o]['events'].append(dict(event='feed_terminal', step=int(step), lines=len(fed_terminal),
                                                      sha256=_sha(fed_terminal), refused=refusal is not None))
            state = None if refusal is not None else jax.device_get(self.streams[o].adapter.state)
            facts_w.append(a2_facts.facts_W(state, None, o, self.physical_species, rd.catalog,
                                            item_held_written=law_on, refusal=refusal,
                                            request=self.last_request[o], base_moves=self.base_moves[o]))
        self.delta = [[], []]
        request = (requests.get('p1'), requests.get('p2'))
        boundary = R.Boundary(self.source, self.case, int(step), battle, request, lines, self.physical_species,
                              tuple(bool(x) for x in np.asarray(requested)[0]), (-1, -1), ((), ()),
                              {'D': tuple(facts_d), 'W': tuple(facts_w)}, None)
        self.boundary_list.append(boundary)
        self.a1_rows.extend(a1_source_rows(self.case, step, _host_state(carry.state), battle))
        return boundary


# The registered refusal reasons, matched from the reader's exception text (the frozen expected-refusal sets join on
# these exact strings); any other refusal keeps its full text.
REFUSAL_REASONS = (('own species must identify one request row without ambiguity', 'ambiguous own species'),)


def refusal_reason(text):
    for needle, reason in REFUSAL_REASONS:
        if text and needle in text:
            return reason
    return text


def w_constructed_record(readers, out, kind):
    """run.json's w_constructed[kind] (gpu_engine/a2_constructed.py); the leaf schema goes to its own file beside
    run.json, named in the record with its sha256."""
    from . import a2_constructed
    record, schema_doc = a2_constructed.split_schema(a2_constructed.w_constructed(readers))
    name = f'w_constructed.{kind}.schema.json'
    blob = json.dumps(schema_doc, indent=1, sort_keys=True) + '\n'
    (Path(out) / name).write_text(blob)
    record['schema_file'] = dict(path=name, sha256=hashlib.sha256(blob.encode()).hexdigest())
    return record


def open_p_lifecycle(out, p_factory):
    """With P on, open p_lifecycle.jsonl beside run.json as the Python owner's lifecycle sink (every PythonOwner event:
    init, feed, request, view, refuse, calls on a refused stream, close; keyed by case, owner and sequence)."""
    if p_factory is None:
        return None
    from . import a2_python_view
    stream = open(Path(out) / 'p_lifecycle.jsonl', 'w', encoding='utf-8')
    a2_python_view.LIFECYCLE_SINK['stream'] = stream
    return stream


def p_runtime_record(out, p_factory, p_lifecycle):
    """run.json's p_runtime: P's runtime identity from this process's import record at the end of the run (module
    origins and sha256, the P callables' origins; the full list in p_runtime_identity.json) and the lifecycle file."""
    if p_factory is None:
        return None
    from . import a2_python_view, a2_runtime_identity
    record = {}
    if p_lifecycle is not None:
        a2_python_view.LIFECYCLE_SINK['stream'] = None
        p_lifecycle.close()
        blob = (Path(out) / 'p_lifecycle.jsonl').read_bytes()
        record['lifecycle_file'] = dict(path='p_lifecycle.jsonl', sha256=hashlib.sha256(blob).hexdigest(),
                                        events=blob.count(b'\n'))
    try:
        identity = a2_runtime_identity.identity()
        text = json.dumps(identity, indent=1, sort_keys=True) + '\n'
        (Path(out) / 'p_runtime_identity.json').write_text(text)
        record.update(identity_file=dict(path='p_runtime_identity.json', sha256=hashlib.sha256(text.encode()).hexdigest()),
                      modules_sha256=identity['modules_sha256'], module_count=identity['module_count'],
                      callables_sha256=identity['callables_sha256'],
                      callable_errors=sorted(k for k, v in identity['callables'].items() if 'error' in v))
    except Exception as error:
        record['identity_error'] = f'{type(error).__name__}: {error}'[:500]
    return record


SUCCESSOR_FIELDS = ('state', 'public', 'streams', 'frames', 'status', 'winner', 'terminal_frame', 'terminal_hp',
                    'terminal_max_hp')


def _tree_digest(tree):
    from .a2_digest import tree_digest
    return tree_digest(tree)


def _tensor_digest(arrays):
    from .a2_digest import leaves_digest
    return leaves_digest(arrays)


_TIMING = {'out': None}
_PERSIST = {'dir': None, 'bytes': 0, 'units': 0}
MASK_FIELDS = ('requested', 'policy_valid', 'trainable', 'semantic_mask', 'hidden_mask')
D_FIELDS = ('numeric_features', 'categorical_ids', 'token_type_ids', 'attention_mask', 'legal_action_mask')


def _terminal_carry(worker):
    if _PERSIST['dir'] is None or getattr(worker, 'lane', None) is None or worker.lane.carry is None:
        return None
    import jax
    return jax.device_get(worker.lane.carry)


def persist_unit(unit, observer_rows, terminal=None):
    """One compressed npz shard per unit (pair or witness case) of the D side as the collector produced it, keyed by
    (step, seat): the D tensors, the five masks, the compacted learner rows, and per step the successor carry's
    leaves; plus a replay index tying each (step, seat) to its boundary record (owner lines and requests) in
    boundaries.jsonl(.gz), so W and P can be re-run on CPU against stored D."""
    import jax
    if _PERSIST['dir'] is None:
        return None
    arrays, index, carried = {}, [], set()
    if terminal is not None:
        # The terminal boundary's carry (no decision follows it), for the terminal rows' replay.
        for i, leaf in enumerate(jax.tree_util.tree_leaves(terminal)):
            arrays[f'terminal/carry/{i:05d}'] = np.asarray(leaf)
        index.append(dict(kind='terminal'))
    for item in observer_rows:
        pending = item['pending']
        if pending is None:
            # A no-row boundary (no D view at this step): its Stage 1 device facts and kind, so the replay sees
            # every boundary, not only the decided ones.
            step, seat = int(item['index']), int(item['seat'])
            arrays[f'{step}/{seat}/no_row'] = np.asarray(json.dumps(item.get('dev'), sort_keys=True, default=str))
            index.append(dict(step=step, seat=seat, kind='no_row', boundary=dict(case=item.get('case'), step=step)))
            continue
        step, seat = int(item['index']), int(item['seat'])
        view = pending['observations'][seat]
        frames = pending['lane'].frames
        for name in D_FIELDS:
            arrays[f'{step}/{seat}/d/{name}'] = np.asarray(view[name])
        for name in MASK_FIELDS:
            if name in frames:
                arrays[f'{step}/{seat}/mask/{name}'] = np.asarray(frames[name][seat])
        for k, row in enumerate(r for r in pending['lane'].rows if int(r['owners']) == seat):
            for field, value in row.items():
                arrays[f'{step}/{seat}/row{k}/{field}'] = np.asarray(value)
        arrays[f'{step}/{seat}/d/switch_targets'] = np.asarray(view['switch_targets'])
        # W and P as exact sparse deltas from this D view (a2_schema: one tensor store), bound by their view digests
        # in the row (readers.W/P.sha256); the evaluator rebuilds them and re-runs the comparators.
        from . import a2_schema
        w, p = item.get('w'), item.get('p')
        for reader, rv, tokens in (('w', None if w is None else w[0], 29), ('p', None if p is None else p[0], 23)):
            if rv is None:
                continue
            for key, value in a2_schema.encode_delta(view, rv, tokens).items():
                arrays[f'{step}/{seat}/{reader}/{key}'] = value
        arrays[f'{step}/{seat}/raw_legal_mask'] = np.asarray(view['legal_action_mask'])
        arrays[f'{step}/{seat}/routes'] = np.asarray(pending['routes'][seat])
        arrays[f'{step}/{seat}/error_bits'] = np.asarray(pending['errors'][seat])
        arrays[f'{step}/{seat}/view_requested'] = np.asarray(pending['requested'][seat])
        if step not in carried:
            if pending.get('successor') is not None:
                for i, leaf in enumerate(jax.tree_util.tree_leaves(pending['successor'])):
                    arrays[f'{step}/carry/{i:05d}'] = np.asarray(leaf)
            if pending.get('pre') is not None:
                for i, leaf in enumerate(jax.tree_util.tree_leaves(pending['pre'])):
                    arrays[f'{step}/pre_carry/{i:05d}'] = np.asarray(leaf)
            arrays[f'{step}/gate_actions'] = np.asarray(pending['gate_actions'])
            arrays[f'{step}/policy_actions'] = np.asarray(pending['policy'])
            arrays[f'{step}/routing'] = np.asarray(json.dumps(pending['routing'], sort_keys=True, default=str))
            carried.add(step)
        index.append(dict(step=step, seat=seat, boundary=dict(case=unit, step=step)))
    name = unit.replace('/', '__').replace(':', '_') + '.npz'
    path = _PERSIST['dir'] / name
    np.savez_compressed(path, **arrays)
    size = path.stat().st_size
    _PERSIST['bytes'] += size
    _PERSIST['units'] += 1
    return dict(shard=name, bytes=size, sha256=hashlib.sha256(path.read_bytes()).hexdigest(), keys=index)
_MANIFEST = {'m': None}


_ACTIVATION = {}   # run-level: '<reader>|<token>:<kind>:<column>' -> [case, step] of the first non-default value


_DEFAULTS = {}     # reader -> {'numeric': [29,132], 'categorical': [29,41]} cell defaults (manifest rows, else 0)


def manifest_defaults(manifest):
    """Per-reader default arrays from the manifest's inventory rows that carry a 'default' (the writer's own default,
    cited by the manifest), for the December recipe; every other cell defaults to 0."""
    from . import a2_manifest as M
    out = {reader: {kind: np.zeros((29, width), np.float64) for kind, width in M.KINDS.items()} for reader in M.READERS}
    if manifest is None:
        return out
    recipe = manifest.recipe
    for row in manifest.document.get('inventory', ()):
        if 'default' not in row or row.get('recipe') not in (None, recipe):
            continue
        for _, role, kind, column, reader in M._rows(row):
            start, stop = M.TOKENS[role]
            out[reader][kind][start:stop, column] = float(row['default'])
    return out


def note_activation(reader, view, case, step, seat=None):
    """Record the first (case, step) at which each cell of this reader's view differs from its default (the manifest
    row's, else 0), in view order over the whole run."""
    defaults = _DEFAULTS.get(reader)
    for kind, field in (('numeric', 'numeric_features'), ('categorical', 'categorical_ids')):
        values = np.asarray(view[field])
        base = 0 if defaults is None else defaults[kind][:values.shape[0]]
        for token, column in zip(*np.nonzero(values != base)):
            key = f'{reader}|{int(token)}:{kind}:{int(column)}'
            if key not in _ACTIVATION:
                _ACTIVATION[key] = [case, int(step)] + ([] if seat is None else [int(seat)])


def _citations(manifest, case, step):
    """The manifest's cited cells at (case, step) from its citation index ('<case>|<step>'; a planned witness's case
    may be authored without the runner's directory prefix, so '<scenario>/<case_id>' also matches), as
    (reader, token, kind, column, seat) for every token of each entry's role range [token_start, token_stop).
    A manifest without a citation index cites nothing."""
    index = (getattr(manifest, 'document', None) or {}).get('citations') or {}
    keys = [f'{case}|{step}']
    if case.count('/') >= 2:
        keys.append(f"{case.split('/', 1)[1]}|{step}")
    out = []
    for key in keys:
        for entry in index.get(key, ()):
            seat = entry.get('seat')
            if 'token_start' in entry:
                tokens = range(int(entry['token_start']), int(entry['token_stop']))
            else:
                tokens = (int(entry['token']),)
            for token in tokens:
                out.append((entry['reader'], token, entry['kind'], int(entry['column']),
                            None if seat is None else int(seat)))
    return out


def cited_cells(manifest, case, step, views, seat=None):
    """{reader: {'<token>:<kind>:<column>': value}} for the cited cells of the readers whose view exists here (a
    citation naming an observer seat applies to that seat's row only)."""
    out = {}
    for reader, token, kind, column, cited_seat in _citations(manifest, case, step):
        view = views.get(reader)
        if view is None or (cited_seat is not None and seat is not None and cited_seat != seat):
            continue
        field = 'numeric_features' if kind == 'numeric' else 'categorical_ids'
        value = np.asarray(view[field])[token, column]
        out.setdefault(reader, {})[f'{token}:{kind}:{column}'] = float(value) if kind == 'numeric' else int(value)
    return out   # the loaded readout manifest (--manifest), for the unregistered-writer check


# Per-phase wall time of the observer between two D advances (development telemetry; nested phases overlap, so
# e.g. decide includes _p_step and _boundary). Read and reset at each advance into its timing record.
_PHASES = {}
_PHASED = ('on_initial', 'on_step', 'on_compared', 'decide', '_p_step', '_boundary', 'push_channels', '_absorb',
           'check_transcript', 'run_hooks', 'terminal_boundary')


def _phase_timed(name, fn):
    import functools

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        started = time.perf_counter()
        try:
            return fn(*args, **kwargs)
        finally:
            entry = _PHASES.setdefault(name, [0.0, 0])
            entry[0] += time.perf_counter() - started
            entry[1] += 1
    return wrapper


for _name in _PHASED:
    if hasattr(PairObserver, _name):
        setattr(PairObserver, _name, _phase_timed(_name, getattr(PairObserver, _name)))


def _take_phases(since):
    """The phases accumulated since the previous advance, plus the wall time since it (the rest of that interval is
    the gate driver and the simulator); resets the accumulator."""
    out = {name: [round(v[0], 4), v[1]] for name, v in _PHASES.items()}
    _PHASES.clear()
    return dict(phases=out, since_last_advance_s=None if since is None else round(time.monotonic() - since, 4))


def _persistent_cache_counter():
    """Counts JAX persistent compilation-cache hits and misses (jax._src.compiler's own debug records) while open:
    a warm compile shows hits and no misses; a cold one shows misses."""
    import logging

    class Counter(logging.Handler):
        def __init__(self):
            super().__init__(logging.DEBUG)
            self.hits, self.misses, self.keys = 0, 0, []

        def emit(self, record):
            message = record.getMessage()
            if 'persistent compilation cache hit' in message.lower():
                self.hits += 1
                self.keys.append(('hit', message.rsplit("'", 2)[-2][-16:] if "'" in message else ''))
            elif 'persistent compilation cache miss' in message.lower():
                self.misses += 1
                self.keys.append(('miss', message.rsplit("'", 2)[-2][-16:] if "'" in message else ''))

        def finish(self):
            logger.removeHandler(self)
            logger.setLevel(self.saved_level)
            logger.propagate = self.saved_propagate
            return dict(hits=self.hits, misses=self.misses, keys=self.keys[:40])

    logger = logging.getLogger('jax._src.compiler')
    counter = Counter()
    counter.saved_level, counter.saved_propagate = logger.level, logger.propagate
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    logger.addHandler(counter)
    return counter


def _timing(record):
    """Append one timing record (with the process peak RSS) to timing.jsonl as it happens, flushed, so a run's rates
    are readable at any milestone and survive a kill."""
    out = _TIMING['out']
    if out is None:
        return
    import resource
    record = dict(record, t=round(time.time(), 1), peak_rss_gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                                                                       / 2 ** 20, 3))
    out.write(json.dumps(record, sort_keys=True) + '\n')
    out.flush()


class StepLimit(BaseException):
    """--max-steps reached (development runs only). A BaseException, so the gate driver's own `except Exception`
    (which turns any advance failure into HARNESS_ERROR) does not swallow it."""


class _Advance(NamedTuple):
    state: object
    invalid_actions: object


# --------------------------------------------------------------------------------------------------------------------
# Rows.

def classify(*, identity_ok, eligible, stage1_diffs, sim_requested, dev, w, p_refused):
    if not identity_ok:
        return 'GAME_IDENTITY_REFUSED'
    if not eligible:
        return 'POST_DIVERGENCE'
    if stage1_diffs:
        return 'OWNERSHIP_DIFF'
    if not sim_requested and not (dev and dev['requested']):
        return 'NOT_REQUESTED_BOTH'
    if dev is not None and dev['error']:
        return 'D_ERROR'
    if w is None or w[0] is None:
        return 'W_REFUSED'
    if p_refused:
        return 'P_REFUSED'
    return 'COMPARED'


def decision_rows(observer, *, identity_ok, first_ineligible, fault, source_tree, parity=None):
    """The combined rows (SCHEMA_ROW) of one pair's decided boundaries."""
    out = []
    for item in observer.rows:
        seat, index = item['seat'], item['index']
        sim, dev, w = item['sim'], item['dev'], item['w']
        other = next(x for x in observer.rows if x['index'] == index and x['seat'] == 1 - seat)
        diffs = [] if dev is None else stage1(sim, dev, seat, other['sim']['requested'])
        routing = None if item['pending'] is None else item['pending']['routing'][seat]
        if routing is not None and 'routing' not in diffs:
            diffs.append('routing')
        if item['pending'] is not None and not item['pending']['view_consistent'][seat]:
            diffs.append('d_view_differs_from_collector')
        diffs.extend(f'ingest:{c}' for c in ((item.get('ingest') or {}).get('codes') or []) if f'ingest:{c}' not in diffs)
        if item.get('submitted_action') is not None and sim['requested'] and item['pending'] is not None:
            from . import a2_runtime_identity as RI
            sub_kind, sub_eng, _, sub_err = RI.translate_submitted_action(
                item['submitted_action'], item.get('battle'), item.get('request'), seat, observer.physical_species[seat]
                if observer.physical_species is not None else None,
            )
            rec_f = item['pending']['lane'].frames
            pol_v = _seat_value(rec_f, 'actions', seat)
            eng_v = _seat_value(rec_f, 'engine_actions', seat)
            if sub_err is not None:
                if 'submitted_action_map_mismatch' not in diffs:
                    diffs.append('submitted_action_map_mismatch')
            elif sub_eng is not None and pol_v is not None and eng_v is not None:
                pol_act = int(np.asarray(pol_v).reshape(-1)[0])
                eng_act = int(np.asarray(eng_v).reshape(-1)[0])
                mapped_act = int(item['pending']['routes'][seat][pol_act])
                if (sub_kind == 'move' and pol_act >= 4) or (sub_kind == 'switch' and pol_act < 4) or sub_eng != mapped_act or sub_eng != eng_act:
                    if 'submitted_action_map_mismatch' not in diffs:
                        diffs.append('submitted_action_map_mismatch')
        eligible = index < first_ineligible
        cls = classify(identity_ok=identity_ok, eligible=eligible, stage1_diffs=diffs, sim_requested=sim['requested'],
                       dev=dev, w=w, p_refused=item.get('p') is not None and item['p'][0] is None)
        row = dict(schema=R.SCHEMA_ROW, source=observer.source, case=observer.case, step=index, seat=seat,
                   engine_state_sha256=None if item['pending'] is None else item['pending'].get('engine_state_sha256'),
                   d_row_sha256=d_row_digest(item, seat), transcript_check=transcript_status(observer),
                   successor_carry_sha256=None if item['pending'] is None else item['pending'].get('successor_carry_sha256'),
                   server_request_sha256=None if item.get('request') is None else _sha(
                       json.dumps(item['request'], sort_keys=True, separators=(',', ':'))),
                   stream_request_line_sha256=item.get('stream_request_sha256'),
                   w_obs_sha256=obs_digest(None if (item['w'] is None or item['w'][0] is None) else item['w'][0]),
                   p_obs_sha256=obs_digest(None if (item.get('p') is None or item['p'][0] is None) else item['p'][0]),
                   turn=None if item['pending'] is None else item['pending']['turn'], fault=fault, source_tree=source_tree,
                   **{'class': cls},
                   stage1=dict(status='diff' if diffs else 'ok', diffs=diffs,
                               sim={k: sim[k] for k in ('requested', 'wait', 'force_switch', 'kind', 'legal')} |
                                   dict(legal_engine=sim.get('legal_engine')),
                               dev=dev),
                   routing=routing, owner_lines_sha256=_sha(item['lines']),
                   request_sha256=_canonical_request_sha256(item['request']),
                   diffs=diffs, sim_requested=sim['requested'], sim_wait=sim['wait'],
                   sim_force_switch=sim['force_switch'], sim_kind=sim['kind'], sim_legal=sim.get('legal_engine') or [],
                   sim_legal_raw=sim['legal'], dev_row=None if dev is None else dev['requested'],
                   dev_kind=None if dev is None else dev['kind'], dev_legal=None if dev is None else dev['legal'],
                   parity={}, pw_skip_applied=False)
        if w is not None and w[1] is not None:
            row['w_refusal'] = dict(kind=w[1].get('kind'), reason=refusal_reason(w[1].get('reason')),
                                    first_step=observer.w_first_step[seat], detail=w[1])
        p = item.get('p')
        p_view = None if (p is None or p[0] is None) else p[0]
        if p is not None and p[1] is not None:
            row['p_refusal'] = dict(p[1])
        if p_view is not None and w is not None and w[0] is not None:
            # P against W on tokens 0-22: recorded beside the D/W gate (its own family; the PW gate and its
            # set-source skips are registered separately).
            from .a2_python_view import compare_PW
            pw = compare_PW(p_view, w[0])
            skipped = [d for d in pw if lawdep_skips(d)]
            pw = [d for d in pw if not lawdep_skips(d)]
            row['pw'] = dict(n_diffs=len(pw), first_diffs=pw[:64], law_skipped=len(skipped))
            row['pw_law_skip_applied'] = _LAWDEP['active']
        for reader, view in (('D', None if (dev is None or item['pending'] is None)
                              else item['pending']['observations'][seat]),
                             ('W', None if (w is None or w[0] is None) else w[0]), ('P', p_view)):
            if view is not None:
                note_activation(reader, view, observer.case, index, seat)
        if _MANIFEST['m'] is not None:
            # The bridge's REJECT check: non-zero cells a reader is not registered to write (frozen manifest).
            found = {}
            if dev is not None and item['pending'] is not None:
                d_view_ = item['pending']['observations'][seat]
                found['D'] = _MANIFEST['m'].violations('D', np.asarray(d_view_['numeric_features']).tolist(),
                                                       np.asarray(d_view_['categorical_ids']).tolist(),
                                                       run_source_hash=observer.readers.catalog.source.source_hash)
            if w is not None and w[0] is not None:
                found['W'] = _MANIFEST['m'].violations('W', np.asarray(w[0]['numeric_features']).tolist(),
                                                       np.asarray(w[0]['categorical_ids']).tolist(),
                                                       run_source_hash=observer.readers.catalog.source.source_hash)
            if p_view is not None:
                found['P'] = _MANIFEST['m'].violations('P', np.asarray(p_view['numeric_features']).tolist(),
                                                       np.asarray(p_view['categorical_ids']).tolist(),
                                                       run_source_hash=observer.readers.catalog.source.source_hash)
            row['unregistered_writers'] = {k: [list(x) for x in v] for k, v in found.items()}
            cited = cited_cells(_MANIFEST['m'], observer.case, item['index'], dict(
                D=None if (dev is None or item['pending'] is None) else item['pending']['observations'][seat],
                W=None if (w is None or w[0] is None) else w[0], P=p_view), seat=seat)
            if cited:
                row['cited_cells'] = cited
        if cls == 'COMPARED' and dev is not None and w is not None and w[0] is not None:
            d_view_ = item['pending']['observations'][seat]
            diffs_dw, n = first_diffs(d_view_, w[0])
            routed = routed_switch_diff(d_view_, w[0], item['request'], item['pending']['state'], seat, observer.vocab)
            if routed is not None:
                diffs_dw.append(routed);n += 1
            row['discriminating'] = {str(k): v for k, v in (item.get('discr') or {}).items() if v} or None
            row['parity'] = parity_summary(diffs_dw)
            row['parity_detail'] = dict(dw=dict(n_diffs=n, first_diffs=diffs_dw))
            note_hazard(row, dict(D=d_view_, W=w[0], P=p_view),
                        diffs_dw)
            if parity is not None:
                parity.add(decision_id=f'{observer.case}/{index}/{seat}', turn=row['turn'] or 0,
                           line_kinds=sorted({x.split('|', 2)[1] for x in item['lines'] if x.startswith('|')}),
                           agreement=True, reference=dict(w[0]), candidate=d_view_)
        row['_v2'] = row_v2(observer, item, row, first_ineligible=first_ineligible,
                            boundary_kind=boundary_kind_of(sim, other['sim'], index, first_ineligible))
        out.append(row)
    return out


RUN_IDENTITY = {'exec_id': 'development', 'route': 'declared'}


def _seat_value(record, name, seat):
    value = record.get(name) if record is not None else None
    if value is None:
        return None
    arr = np.asarray(value)
    return arr[seat] if arr.ndim >= 1 and arr.shape[0] == 2 else arr


def _book_record(observer):
    """The collector's Book entry of this lane's game (lanes=1: game index 0): its status (v2_collector NOT_ENDED
    while live; EMPTY is a lane status, never a disposition), bad flag and the request-law refusal counter."""
    book = getattr(getattr(observer, 'lane', None), 'book', None)
    if book is None:
        return None
    status = int(np.asarray(book.status).reshape(-1)[0])
    bad = bool(np.asarray(book.bad).reshape(-1)[0]) if getattr(book, 'bad', None) is not None else False
    refused = getattr(book, 'refused_boundaries', None)
    return dict(status={-1: 'NOT_ENDED'}.get(status, str(status)), bad=bad,
                refused_boundaries=None if refused is None else int(np.asarray(refused).reshape(-1)[0]))


def _reader_entry(view, refusal, tokens, ingest=None):
    from . import a2_schema
    return dict(present=view is not None, sha256=None if view is None else a2_schema.view_digest(view, tokens),
                refusal=None if refusal is None else json.loads(json.dumps(refusal, default=str)), ingest=ingest)


def row_v2(observer, item, row, *, boundary_kind, first_ineligible):
    """The a2_schema row (pokezero.a2.row.v2) of one decided boundary, from the evidence itself: the collector's own
    Frames record and Book entry for the seat, the routing prepass, the simulator's request facts, the readers'
    view digests (the views themselves go to the unit's shard as deltas from D) and the comparison results."""
    seat, index, pending = item['seat'], item['index'], item['pending']
    sim, dev = item['sim'], item['dev']
    frames = None
    if pending is not None:
        rec = pending['lane'].frames

        def f(name, cast):
            v = _seat_value(rec, name, seat)
            return None if v is None else cast(np.asarray(v).reshape(-1)[0])
        frames = dict(requested=f('requested', bool), policy_valid=f('policy_valid', bool),
                      actor_finite=f('actor_finite', bool), trainable=f('trainable', bool), errors=f('errors', int),
                      request_refused=f('request_refused', bool), action=f('actions', int),
                      engine_action=f('engine_actions', int), advanced=f('advanced', bool), turn=int(pending['turn']),
                      semantic_mask=f('semantic_mask', bool),
                      hidden_mask_any=bool(np.asarray(_seat_value(rec, 'hidden_mask', seat)).any()),
                      rows_emitted=sum(1 for r in pending['lane'].rows if int(r['owners']) == seat))
    w, p = item.get('w'), item.get('p')
    d_view = None if pending is None else pending['observations'][seat]
    cmp_dw = None
    if row.get('parity_detail'):
        dw = row['parity_detail']['dw']
        cmp_dw = dict(n_diffs=int(dw['n_diffs']), excluded=0, diffs=json.loads(json.dumps(dw['first_diffs'], default=str)))
    cmp_pw = None
    if row.get('pw'):
        cmp_pw = dict(n_diffs=int(row['pw']['n_diffs']), excluded=int(row['pw']['law_skipped']),
                      diffs=json.loads(json.dumps(row['pw']['first_diffs'], default=str)))
    cls = {'TERMINAL_BOUNDARY': 'TERMINAL', 'NOT_REQUESTED_BOTH': 'WAITING'}.get(row['class'], row['class'])
    if boundary_kind == 'PW' and cls == 'COMPARED':
        cls = 'WAITING'
    return dict(schema='pokezero.a2.row.v2', exec_id=RUN_IDENTITY['exec_id'], route=RUN_IDENTITY['route'],
                unit=observer.case, step=int(index), seat=int(seat), boundary_kind=boundary_kind, **{'class': cls},
                sim=dict(requested=bool(sim['requested']), wait=bool(sim['wait']),
                         force_switch=bool(sim['force_switch']), kind=sim['kind'],
                         legal=list(sim.get('legal_engine') or []),
                         request_sha256=None if item.get('request') is None else _sha(
                             json.dumps(item['request'], sort_keys=True, separators=(',', ':')))),
                frames=frames if frames is not None and None not in frames.values() else None,
                book=_book_record(observer) if pending is not None else None,
                prepass=None if pending is None or dev is None else dict(
                    routing=json.loads(json.dumps(pending['routing'][seat], default=str)),
                    view_consistent=bool(pending['view_consistent'][seat]), d_kind=str(dev['kind']),
                    d_legal=list(dev['legal'])),
                submitted_action=item.get('submitted_action'),
                stage1_diffs=list(row['diffs']),
                readers=dict(D=_reader_entry(d_view, None, 29),
                             W=_reader_entry(None if w is None else w[0], None if w is None else w[1], 29,
                                             ingest=(item.get('ingest') or {}).get('W')),
                             P=_reader_entry(None if p is None else p[0], None if p is None else p[1], 23,
                                             ingest=(item.get('ingest') or {}).get('P'))),
                dw=cmp_dw, pw=cmp_pw)


def boundary_kind_of(sim, other_sim, index, first_ineligible, ended=False, stopped=False):
    """PR / PW / NT / NS / PD of one observer seat (applicability amendment B), from the simulator and the driver."""
    if index >= first_ineligible:
        return 'PD'
    if ended:
        return 'NT'
    if stopped:
        return 'NS'
    if sim['requested']:
        return 'PR'
    return 'PW'


def terminal_rows(observer, *, identity_ok, request_steps, fault, source_tree, post_divergence=False):
    """The boundary after the last decided request (step = request_steps): Stage 1 only, as its own class."""
    import jax.numpy as j
    carry = observer.lane.carry
    snapshot = observer.last_snapshot
    requests = {} if snapshot is None else (snapshot.bridge_snapshot.get('boundaryRequests') or {})
    live = np.asarray(carry.status) == 0
    requested, _, observations, _ = observer.readers.observe(carry.state, carry.public, j.asarray(live))
    requested = np.asarray(requested)[0]
    out = []
    for seat in (0, 1):
        sim = wire.sim_seat_facts(requests.get(('p1', 'p2')[seat]))
        diffs = [] if bool(requested[seat]) == sim['requested'] else ['requested']
        out.append(dict(schema=R.SCHEMA_ROW, source=observer.source, case=observer.case, step=int(request_steps),
                        d_row_sha256=_tensor_digest({'terminal_requested': np.asarray(bool(requested[seat]))}),
                        transcript_check=transcript_status(observer), w_obs_sha256=None, p_obs_sha256=None,
            seat=seat, turn=int(np.asarray(carry.state.turn)[0]), fault=fault, source_tree=source_tree,
            **{'class': 'GAME_IDENTITY_REFUSED' if not identity_ok else 'POST_DIVERGENCE' if post_divergence
               else 'TERMINAL_BOUNDARY'},
            diffs=diffs, sim_requested=sim['requested'], sim_wait=sim['wait'], sim_force_switch=sim['force_switch'],
            sim_kind=sim['kind'], sim_legal=sim['legal'], dev_row=bool(requested[seat]), dev_kind=None, dev_legal=None,
            parity={}, pw_skip_applied=False,
            stage1=dict(status='diff' if diffs else 'ok', diffs=diffs,
                        sim={k: sim[k] for k in ('requested', 'wait', 'force_switch', 'kind', 'legal')},
                        dev=dict(view_requested=bool(requested[seat]), collector_status=int(np.asarray(carry.status)[0]),
                                 done=bool(np.asarray(carry.state.done)[0])))))
        ended = bool(((snapshot.bridge_snapshot.get('battle') or {}) if snapshot is not None else {}).get('ended'))
        kind = 'PD' if post_divergence or not identity_ok else ('NT' if ended else 'NS')
        out[-1]['_v2'] = dict(
            schema='pokezero.a2.row.v2', exec_id=RUN_IDENTITY['exec_id'], route=RUN_IDENTITY['route'],
            unit=observer.case, step=int(request_steps), seat=seat, boundary_kind=kind,
            **{'class': {'PD': 'POST_DIVERGENCE', 'NT': 'TERMINAL', 'NS': 'STOPPED'}[kind]
               if identity_ok else 'GAME_IDENTITY_REFUSED'},
            sim=dict(requested=bool(sim['requested']), wait=bool(sim['wait']), force_switch=bool(sim['force_switch']),
                     kind=sim['kind'], legal=list(sim.get('legal') or []),
                     request_sha256=None if requests.get(('p1', 'p2')[seat]) is None else _sha(json.dumps(
                         requests.get(('p1', 'p2')[seat]), sort_keys=True, separators=(',', ':')))),
            frames=None, book=_book_record(observer), prepass=None, submitted_action=None, stage1_diffs=list(diffs),
            readers=dict(D=_reader_entry(None, None, 29), W=_reader_entry(None, None, 29), P=_reader_entry(None, None, 23)),
            dw=None, pw=None)
    return out



def write_unit_v2(stream, unit, unit_kind, unit_row, rows, shard, *, seeds=None, mismatch=None):
    """units.jsonl: one a2_schema unit record per pair or witness case, after its shard is sealed."""
    from . import a2_schema
    harness = unit_row.get('harness_error')
    if mismatch is None and unit_row.get('first_divergence_step') is not None and unit_row.get('eligibility_reason') is not None:
        mismatch = dict(step=int(unit_row['first_divergence_step']), phase=str(unit_row['eligibility_reason']))
    a2_schema.write(stream, 'unit', dict(
        schema='pokezero.a2.unit.v2', exec_id=RUN_IDENTITY['exec_id'], route=RUN_IDENTITY['route'], unit=unit,
        unit_kind=unit_kind, status=str(unit_row['status']), request_steps=int(unit_row.get('request_steps') or 0),
        mismatch_step=None if mismatch is None else mismatch.get('step'),
        mismatch_phase=None if mismatch is None else mismatch.get('phase'),
        address=unit_row.get('address'), constructor_seeds=None if seeds is None else [int(x) for x in seeds],
        comparison_digest=unit_row.get('comparison_digest'),
        harness_error=None if not harness else str(harness)[:3000],
        shard=None if shard is None else shard['shard'], shard_sha256=None if shard is None else shard['sha256'],
        rows=len(rows), boundaries=int(unit_row.get('request_steps') or 0) + 1))

def _write_row_v2(stream, row):
    """rows.jsonl carries the a2_schema row only (checked on write); the in-memory v1 dict keeps feeding the run's
    own counters."""
    from . import a2_schema
    v2 = row.get('_v2')
    if v2 is None:
        raise RuntimeError(f"row without its schema record: {row.get('case')} step {row.get('step')}")
    a2_schema.write(stream, 'row', v2)


# --------------------------------------------------------------------------------------------------------------------
# Bridge pairs.

BRIDGE_COMPARED_KEYS = ('status', 'request_steps', 'comparison_digest', 'digest_steps', 'mismatch_step', 'triggers',
                        'firings', 'order_counts', 'unresolved_roles', 'attributed_cause', 'first_divergence',
                        'ordinary_turns')


def load_bridge_rows(path):
    """{pair: gate row} from an acceptance-format rows file (outer rows with a verbatim 'gate' object) or plain gate
    rows (game_id first). A pair outside p % 10 == 3, or a duplicate, refuses."""
    out = {}
    with Path(path).open() as stream:
        for number, line in enumerate(stream, 1):
            row = json.loads(line)
            gate = row.get('gate', row)
            pair = int(row.get('pair', gate.get('game_id')))
            if pair % BRIDGE_MODULUS != BRIDGE_RESIDUE:
                continue
            if pair in out:
                raise ValueError(f'duplicate bridge row for pair {pair} at line {number}')
            if gate.get('game_id') != pair:
                raise ValueError(f'bridge row {number}: game_id differs from pair')
            out[pair] = gate
    return out


def percent_hp_prelude():
    """The one harness setting this runner adds to the gate's simulator launcher (DISCLOSED in every receipt):
    Battle.reportExactHP is false for every battle, so both channels carry HP as the Gen 3 Random Battle wire does
    (sim/battle.ts reportExactHP = format.debug; sim/pokemon.ts getHealth). It changes display only: no battle state,
    request, choice or PRNG call. effect_probe.cjs device mode applies the same rule (b.reportExactHP = false)."""
    return ("import {createRequire as __a2Require} from 'node:module';\n"
            "{const r=__a2Require(import.meta.url);const at=process.argv.indexOf('--showdown-root');\n"
            " const {Battle}=r(r('node:path').join(process.argv[at+1],'dist/sim/battle.js'));\n"
            " Object.defineProperty(Battle.prototype,'reportExactHP',{configurable:true,get(){return false},set(v){}});}\n")


def open_env(folder, showdown, node, *, percent_hp=True):
    """The gate's warm simulator (pin_gate._worker_run_slice open_warm) through a launcher that, when percent_hp is
    set, makes every battle report HP as the Gen 3 Random Battle wire does (Battle.reportExactHP false: display only,
    the rule the effect-probe device mode applies), keeps each seat's own player stream
    (finite_stream_comparison.OwningShowdownEnv), and records the exact choices dict actually sent to the simulator."""
    from .finite_stream_comparison import OwningShowdownEnv
    from pokezero.local_showdown import LocalShowdownConfig
    from pokezero.observation import ObservationFeatureMasks

    class _RecordingOwningShowdownEnv(OwningShowdownEnv):
        def __init__(self, config):
            self.last_submitted_choices = None
            super().__init__(config)

        def _submit_step_choices(self, *, choices, payload, **kwargs):
            self.last_submitted_choices = {str(k): str(v) for k, v in dict(choices).items()}
            return super()._submit_step_choices(choices=choices, payload=payload, **kwargs)

    folder = Path(folder)
    bridge = folder / 'bridge.mjs'
    bridge.write_text((percent_hp_prelude() if percent_hp else '')
                      + 'await import(' + json.dumps((ROOT / 'gpu_engine/fidelity_bridge.mjs').as_uri()) + ');\n')
    control, audit, initializing = folder / 'chance.json', folder / 'chance-audit.jsonl', folder / 'initializing.json'
    env = _RecordingOwningShowdownEnv(LocalShowdownConfig(showdown_root=showdown, node_binary=node, bridge_path=bridge,
        feature_masks=ObservationFeatureMasks(transition_token_budget=0)))
    return (folder, control, audit, initializing, env)


class BridgeWorker:
    """Replays bridge pairs one by one on one warm simulator and one collector lane."""

    def __init__(self, readers, pool, pool_path, showdown, node, *, folder, constructor_source=None, fault=None,
                 source_tree=None, python_owner=None, hooks=(), step_limit=None):
        import jax
        self.step_limit = step_limit
        import jax.numpy as j
        from . import transition
        self.readers, self.pool, self.pool_path, self.showdown, self.node = readers, pool, pool_path, showdown, node
        self.metadata = readers.metadata
        self.fault, self.source_tree = fault, source_tree
        self.folder = Path(folder)
        self.warm = open_env(self.folder, showdown, node)
        self.lane = CollectorLane(readers, max_requests=GATE_SETTINGS['request_cap'] + 1)
        self.observer = PairObserver(readers, self.lane, python_owner=python_owner, hooks=hooks)
        self.init = scoped(jax.jit(lambda s: transition.initialize_with_public(s, readers.engine,
                                                                            belief_tables=readers.tables.belief)))
        self.constructor_source = constructor_source

    def construct(self, pair):
        """The gate's per-pair constructor (pin_gate._worker_run_slice with first_game 0): pool rows 2p, 2p+1, seed
        719, engine key fold_in(PRNGKey(719), p), comparison genders with root id p; then initialize_with_public, whose
        state the gate's digest binds to the plain initialize."""
        import jax
        import jax.numpy as j
        from . import fidelity as F, transition, v5_device_rollout as rollout
        F.reference_actions.table = self.readers.engine
        indices = np.asarray([[2 * pair, 2 * pair + 1]])
        base = transition.state_from_pool(self.pool, indices, seed=719)
        base = base._replace(keys=jax.vmap(lambda g: jax.random.fold_in(jax.random.PRNGKey(719), g))(j.arange(pair, pair + 1)))
        base = F.initialize_comparison_genders(base, self.metadata, self.showdown, self.node, np.arange(pair, pair + 1))
        truth = None
        if self.constructor_source is not None:
            pool_obj, source, compiled = self.constructor_source
            truth = rollout.constructor_truth(base, pool_obj, indices, source=source, compiled_source=compiled,
                                              vocabulary=self.readers.model_config.label_vocabulary)
        initialized = jax.block_until_ready(self.init(base))
        return initialized, truth

    def run_pair(self, pair, bound, parity=None):
        from . import fidelity as F
        packed, _ = F.reconstruct(self.pool, self.metadata, self.showdown, self.node, first_game=pair, games=1)
        initialized, truth = self.construct(pair)
        self.lane.start((initialized.state, initialized.trackers), truth, stream_id=pair + 1)
        obs = self.observer
        obs.begin_pair(f'pair:{pair}', self.warm[4])
        obs.step_limit = self.step_limit
        try:
            row, needs_reset = F.run_one_game(initialized.state, packed[0]['packed'], packed[1]['packed'], self.metadata,
                self.showdown, self.node, GATE_SETTINGS['format_id'], obs.advance, game=pair, seed_offset=pair,
                turn_cap=GATE_SETTINGS['turn_cap'], request_cap=GATE_SETTINGS['request_cap'],
                full_state=GATE_SETTINGS['full_state'], compact=True, step_observer=obs, warm=self.warm)
        except StepLimit:
            # DEVELOPMENT ONLY (--max-steps): the game stopped after the first steps; no comparison digest exists, so
            # the pair cannot be bound to its acceptance game (every row is GAME_IDENTITY_REFUSED; the views and
            # Stage 1 facts are still computed and recorded).
            row, needs_reset = dict(status='STEP_LIMIT', request_steps=obs.boundaries), True
        obs.step_limit = None
        played_before_fill = obs.boundaries
        obs.fill_missing(row.get('request_steps'))
        record = dict(game_id=pair, status=row['status'], ordinary_turns=row.get('gpu_ordinary_turns'),
                      request_steps=row.get('request_steps'), first_divergence=row.get('first_divergence'),
                      error=row.get('error'), close_error=row.get('close_error'),
                      last_step=row.get('last_step'),
                      **({} if row['status'] == 'STEP_LIMIT' else obs.game_record(row)))
        compared = {k: (record.get(k), None if bound is None else bound.get(k))
                    for k in BRIDGE_COMPARED_KEYS if k in record}
        mismatched = sorted(k for k, (a, b) in compared.items() if bound is None or a != b)
        adapted_outside = sorted(set(obs.removed_kinds) - BRIDGE_REMOVAL_KINDS)
        identity_ok = (bound is not None and not mismatched and not obs.channel_mismatch and not obs.display_violations
                       and not adapted_outside)
        from . import a2_runtime_identity as RI
        elig_src = bound if bound is not None else record
        elig = RI.resolve_unit_eligibility(
            'bridge',
            elig_src.get('status'),
            elig_src.get('request_steps'),
            mismatch_step=elig_src.get('mismatch_step'),
            mismatch_phase=elig_src.get('mismatch_phase'),
            played_steps=played_before_fill,
            last_step=elig_src.get('last_step'),
        )
        first_ineligible, reason = elig.first_ineligible, elig.mismatch_phase
        if elig.fatal:
            # Fatal statuses (SHOWDOWN_ERROR, UNRESOLVED, HARNESS_ERROR, UNRESOLVED_CHANCE_ROLE) never shorten the
            # scored prefix; the unit fails cleanly instead.
            identity_ok = False
        game_identity = 'ok' if identity_ok else 'refused'
        if record['status'] == 'STEP_LIMIT':
            # DEVELOPMENT ONLY: a step-limited prefix has no complete comparison digest to bind; its views, Stage 1
            # and parity are computed over the prefix and the pair is marked unverified (never qualifying).
            identity_ok = bound is not None and not obs.channel_mismatch and not obs.display_violations and not adapted_outside
            game_identity = 'prefix_unverified' if identity_ok else 'refused'
            first_ineligible, reason = record['request_steps'] or 0, None
        rows = decision_rows(obs, identity_ok=identity_ok, first_ineligible=first_ineligible, fault=self.fault,
                             source_tree=self.source_tree, parity=parity)
        diverged = first_ineligible <= (record['request_steps'] or 0) and reason is not None
        snap = obs.last_snapshot
        if getattr(obs, 'physical_species', None) is not None:
            # (A pair whose game never started — e.g. a gate HARNESS_ERROR before the first boundary — has no
            # physical order and no terminal boundary to record; its rows refuse below.)
            obs.terminal_boundary(record['request_steps'] or 0,
                                  None if snap is None else snap.bridge_snapshot.get('battle'),
                                  {} if snap is None else (snap.bridge_snapshot.get('boundaryRequests') or {}))
        if identity_ok:
            obs.run_hooks(first_ineligible if diverged else (record['request_steps'] or 0) + 1)
        rows += terminal_rows(obs, identity_ok=identity_ok, request_steps=record['request_steps'] or 0,
                              fault=self.fault, source_tree=self.source_tree, post_divergence=diverged)
        counts = Counter(r['class'] for r in rows)
        pair_row = dict(schema=R.SCHEMA_PAIR, pair=pair, address=roster_address(pair), comparison_digest=record.get('comparison_digest'),
            bridge_comparison_digest=None if bound is None else bound.get('comparison_digest'),
            request_steps=record['request_steps'], status=record['status'],
            harness_error=record.get('error') or record.get('close_error'),
            game_identity=game_identity, identity_mismatched_keys=mismatched,
            channel_mismatch=obs.channel_mismatch, display_violations=obs.display_violations,
            removed_line_kinds=dict(obs.removed_kinds), removed_outside_bridge_set=adapted_outside,
            request_law_refused_boundaries=self.lane.request_law_refused_boundaries(), pre_tick=obs.pre_tick_log,
            first_divergence_step=first_ineligible if diverged else None,
            eligibility_reason=reason,
            counts=dict(counts), fault=self.fault, source_tree=self.source_tree,
            seconds=round(time.monotonic() - obs.started, 3))
        if needs_reset:
            try:
                self.warm[4].close()
            except Exception:
                pass
            self.warm = open_env(self.folder, self.showdown, self.node)
        _timing(dict(case=f'pair:{pair}', pair_done=True, status=record['status'], request_steps=record['request_steps'],
                     seconds=pair_row['seconds']))
        return pair_row, rows

    def close(self):
        try:
            self.warm[4].close()
        except Exception:
            pass


# --------------------------------------------------------------------------------------------------------------------
# Directed witnesses (effect-probe scenarios): the same lane, observer and rows; the scenario's script fixes the
# choices and its tapes fix the chance, which the collector tick consumes through the forced actor's chance input.

class _Snapshot(NamedTuple):
    bridge_snapshot: dict


def sets_without_variant_id(scenarios):
    """(scenario, team, index) of every authored set in a witness claiming randbat legality that carries no
    `variant_id` naming its census row (the Captain's ruling, 2026-12-15 07:21Z): each such set refuses the run."""
    out = []
    for scenario in scenarios:
        for t, team in enumerate(scenario.get('teams') or ()):
            for i, mon in enumerate(team):
                vid = mon.get('variant_id') if isinstance(mon, dict) else None
                if not isinstance(vid, str) or not vid:
                    out.append((scenario.get('move') or scenario.get('name'), t, i))
    return out


def witness_sets_outside(scenarios, source):
    """(scenario, species) pairs whose authored species the declared source does not carry (a randbat-legal witness
    has none)."""
    species = {wire.toid(name) for name in getattr(source, 'universes', {}) or ()}
    out = []
    for scenario in scenarios:
        for team in scenario.get('teams') or ():
            for mon in team:
                name = wire.toid(mon.get('species', '')) if isinstance(mon, dict) else None
                if name and species and name not in species:
                    out.append((scenario.get('move') or scenario.get('name'), name))
    return out


_LITERAL_SOURCE_BUILD = {'root': None, 'dex_sha256': None}


def dex_digest(dex):
    """sha256 over a ShowdownDex's content (moves, species, type chart), order-independent."""
    content = (sorted((k, repr(v)) for k, v in dex.moves.items()), sorted((k, repr(v)) for k, v in dex.species.items()),
               sorted((k, sorted(v.items())) for k, v in dex.type_chart.items()))
    return hashlib.sha256(repr(content).encode()).hexdigest()


def check_literal_checkout(showdown_root, dex):
    """The literal source and the readers come from the SAME verified checkout and the same dex content
    (registered ruling): refuses on any mismatch, or when no literal source was built in this process."""
    built = dict(_LITERAL_SOURCE_BUILD)
    here = dict(root=str(Path(showdown_root).resolve()), dex_sha256=dex_digest(dex))
    if built['root'] is None:
        raise SystemExit('REFUSE_LITERAL_SOURCE_CHECKOUT: no literal source was built in this process')
    if built != here:
        raise SystemExit(f'REFUSE_LITERAL_SOURCE_CHECKOUT: source built from {built}, readers from {here}')
    return here


def witness_catalog_source(scenarios, showdown, showdown_root):
    """The literal belief source over the authored sets of the run's witness scenarios (effect_probe_device.
    literal_source, the effect-probe device mode's construction). The universe is the run's registered witness set,
    so a belief field depends on that fixed set only. (The effect-probe device mode's universe of every committed
    scenario exceeds the 64-variant source axis for some species at this tree.)"""
    # The UNCACHED loader (registered ruling): building the source never populates the process-wide dex cache, so
    # prepare_readers' unconditional isolation check still sees empty registries.
    from pokezero.dex import load_showdown_dex
    from . import effect_probe_device as dev
    teams = {json.dumps(s['teams'], sort_keys=True): s['teams'] for s in scenarios}
    sets = [showdown.ask(cmd='prepare', teams=t)['sets'] for _, t in sorted(teams.items())]
    if _UNIVERSE['document'] is not None:
        sets = apply_universe(sets, _UNIVERSE['document'])
    dex = load_showdown_dex(showdown_root)
    _LITERAL_SOURCE_BUILD.update(root=str(Path(showdown_root).resolve()), dex_sha256=dex_digest(dex))
    source = dev.literal_source(sets, dex)
    if _UNIVERSE['document'] is not None:
        check_universe_lanes(source, _UNIVERSE['document'])
    return source


_UNIVERSE = {'document': None, 'sha256': None}


def universe_bound_scenarios():
    """Every scenario name bound by a declared belief universe file in gpu_engine/a2_registration."""
    names = set()
    for path in sorted((ROOT / 'gpu_engine' / 'a2_registration').glob('a2_belief_universe*.json')):
        try:
            names.update(json.loads(path.read_text()).get('scenarios') or ())
        except ValueError:
            continue
    return names


def apply_universe(set_lists, universe):
    """The authored sets with each declared species' variants REPLACED by the universe file's declared_variants (the
    played set may be deliberately absent). Every other species keeps its authored sets."""
    from . import effect_probe_device as dev
    declared = {dev._norm(k): v for k, v in (universe.get('declared_variants') or {}).items()}
    template = {}
    out = []
    for sets in set_lists:
        kept = []
        for team in sets:
            row = []
            for member in team:
                key = dev._norm(member['species'])
                if key in declared:
                    template.setdefault(key, member)
                    continue
                row.append(member)
            kept.append(row)
        out.append(kept)
    for key, variants in sorted(declared.items()):
        base = template.get(key)
        if base is None:
            raise ValueError(f'universe declares {key}, which no bound scenario plays')
        out.append([[dict(base, moves=list(v['moves']), ability=v['ability'], item=v['item'], level=int(v['level']))
                     for v in variants]])
    return out


def check_universe_lanes(source, universe):
    """The compiled literal source's lanes for every species the universe file lists equal the file's lanes."""
    from . import effect_probe_device as dev
    norm = lambda x: dev._norm(x or '')
    for key, lanes in (universe.get('species') or {}).items():
        compiled = source.universes.get(dev._norm(key))
        if compiled is None:
            raise ValueError(f'universe species {key} is not in the compiled source')
        got = [(tuple(norm(m) for m in v.moves), norm(v.ability), norm(v.item), int(v.level)) for v in compiled.variants]
        want = [(tuple(norm(m) for m in x['moves']), norm(x['ability']), norm(x['item']), int(x['level']))
                for x in sorted(lanes, key=lambda x: x['lane'])]
        if got != want:
            raise ValueError(f'universe {key}: compiled lanes {got} differ from the declared lanes {want}')


WITNESS_DIRS = ('effect_probes', 'pin_gate_scenarios', 'a2_witnesses')


GENDER_CODE = {'N': 0, 'M': 1, 'F': 2}


def drawn_genders(authored, battle):
    """The engine gender leaf for a witness: each member's authored gender, and where none is authored (-1) the gender
    the simulator drew at start (the serialized battle, by the driver's stable pzIndex), as the bridge path seeds the
    engine with the simulator's genders (fidelity.initialize_comparison_genders). A public fact: the wire shows it."""
    out = []
    for s, side in enumerate(battle['sides']):
        drawn = {int(p['pzIndex']): GENDER_CODE.get(p.get('gender') or 'N', 0) for p in side['pokemon']}
        row = list(authored[s]) if authored is not None else [-1] * 6
        out.append([drawn[i] if row[i] == -1 else row[i] for i in range(6)])
    return out


def witness_key(group, scenario, case):
    """The witness case key: '<dir>/<scenario>/<case_id>' (dir: the scenario's directory basename; some scenario
    names occur in two directories with different content)."""
    return f"{group}/{scenario['move']}/{case['case_id']}"


def is_witness_scenario(path):
    """A runnable witness: a scenario JSON with teams and a script (other JSON in the directories is skipped). An
    expect file inside a scenario directory is refused: expect files live in gpu_engine/a2_expect/<dir>/."""
    if Path(path).name.endswith('.a2_expect.json'):
        raise SystemExit(f'refused: expect file {path} sits in a scenario directory (expect files go in gpu_engine/a2_expect/)')
    try:
        document = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return False
    return isinstance(document, dict) and bool(document.get('teams')) and bool(document.get('script'))


def make_witness_boundaries(*, group, scenario, case_id, step, battle, requests, channels, physical_species, dev_rows,
                            dev_kind, dev_legal, facts, divergence=None):
    """One a2_records.Boundary of a witness case, in the format bridge boundaries use (step = the request decided
    at this boundary; requests are the simulator's own per-seat request JSON or None; channels are each seat's
    owner-channel lines since the previous boundary)."""
    return R.Boundary('witness', witness_key(group, scenario, dict(case_id=case_id)), int(step), battle,
                      tuple(requests), tuple(tuple(x) for x in channels), tuple(tuple(x) for x in physical_species),
                      tuple(bool(x) for x in dev_rows), tuple(dev_kind), tuple(tuple(x) for x in dev_legal),
                      dict(facts), divergence)


class WitnessWorker:
    step_limit = None      # --max-steps (development only)

    def __init__(self, readers, showdown, metadata, *, fault=None, source_tree=None, python_owner=None, hooks=()):
        import jax
        from . import transition
        self.readers, self.showdown, self.metadata = readers, showdown, metadata
        self.fault, self.source_tree = fault, source_tree
        self.lane = CollectorLane(readers, max_requests=GATE_SETTINGS['request_cap'] + 1)
        self.observer = PairObserver(readers, self.lane, source='witness', python_owner=python_owner, hooks=hooks)
        self.init = scoped(jax.jit(lambda s, tie: transition.initialize_with_public(
            s, readers.engine, belief_tables=readers.tables.belief, tie_coin=tie)))

    def run_case(self, scenario, case, parity=None, *, group):
        import jax
        import jax.numpy as j
        from . import effect_probe as EP, v5_device_rollout as rollout
        vocab = self.metadata['vocabulary']
        sproc = getattr(self.showdown, 'process', None)
        if sproc is not None and getattr(sproc, 'pid', None) is not None:
            _verify_live_simulator_pid(sproc.pid, role='witness_simulator', event='launch',
                                       unit=witness_key(group, scenario, case))
        prepared = self.showdown.ask(cmd='prepare', teams=scenario['teams'])
        if prepared['vocabulary'] != vocab:
            raise ValueError('probe vocabulary differs from the pool metadata')
        engine = EP.Engine(self.metadata, 1)
        engine.explicit_genders = prepared.get('genders')
        tie = EP.step_inputs(scenario, case, 0)[1]['initial_tie']
        started = self.showdown.ask(cmd='start', format=scenario['format'], seed=scenario['seed'], cases=1,
                                    sets=prepared['sets'], initial_ties=[tie], device=True, a2=True)
        # A bridge without the observation-parity fields (an older stack tree's effect_probe.cjs): only under --d-only,
        # with the engine's genders as authored (the bridge's own prepare reply), and no per-seat requests or battle.
        a2_bridge = 'battles' in started
        if not a2_bridge and not _D_ONLY['on']:
            raise SystemExit('REFUSE_WITNESS_BRIDGE: the simulator bridge lacks per-seat requests and the serialized battle')
        WITNESS_BRIDGE['mode'] = 'observation-parity fields' if a2_bridge else 'legacy bridge: genders as authored; D only'
        engine.explicit_genders = (drawn_genders(prepared.get('genders'), started['battles'][0]) if a2_bridge
                                   else prepared.get('genders'))
        raw = engine._raw(prepared['rows'])
        initialized = jax.block_until_ready(self.init(raw, j.asarray([tie], j.int32)))
        b = 1
        truth = rollout.ConstructorTruth(j.zeros((b, 2, 6, 64), j.float32), j.full((b, 2, 6), -1, j.int32),
                                         j.zeros((b, 2, 6), bool))
        self.lane.start((initialized.state, initialized.trackers), truth, stream_id=1)
        GUARD_IMPORTS.append(dict(point='D constructed (witness lane started)', case=str(case),
                                  imported='gpu_engine.mechanics_guard' in sys.modules))
        obs = self.observer
        case_name = witness_key(group, scenario, case)
        obs.begin_pair(case_name, None)
        obs.original = None
        obs.vocab = vocab
        obs.push_channels(started['channels'][0])
        if started.get('streams') is not None:
            obs.push_streams(started['streams'][0])
        if a2_bridge:
            obs.check_transcript(started['battles'][0].get('log') or [], started['channels'][0])
        obs.physical_species = tuple(tuple(wire.toid(m['species']) for m in team) for team in prepared['sets'])
        requests = started['requests'][0] if a2_bridge else (None, None)
        battle = started['battles'][0] if a2_bridge else None
        if a2_bridge and battle.get('reportPercentages') is not True:
            obs.display_violations.append(dict(boundary=0, reason='reportPercentages is not true',
                                               value=battle.get('reportPercentages')))
        snapshot = started['snapshots'][0]
        initial_random = [e for e in started['audit'] if e['kind'] in ('INITIAL_RANDOM', 'UNRESOLVED')]
        state = self.lane.carry.state
        with engine_scope():
            arrays, mask = engine.views(state)
        first_divergence = None
        diffs = EP.compare_lane(EP.lane_view(arrays, 0), snapshot, vocab, mask=mask[0], destiny_bond=engine.destiny_bond)
        last_tape = last_aux = None
        steps = 0
        status = 'INITIAL_RANDOM' if initial_random else 'SCRIPT_END'
        if not initial_random and diffs:
            first_divergence = 0
        for step, script in enumerate(scenario['script']):
            if initial_random:
                break
            if snapshot['ended'] or bool(np.asarray(state.done)[0]):
                status = 'TERMINAL';break
            if self.step_limit is not None and step >= self.step_limit:
                status = 'STEP_LIMIT';break        # development only (--max-steps); never a counted ending
            pending = bool(np.asarray(state.pending_residual)[0])
            body, aux = EP.step_inputs(scenario, case, step)
            if pending and last_tape is not None:
                body, aux = last_tape, dict(last_aux, entry_ties=aux['entry_ties'])
            else:
                last_tape, last_aux = body, aux
            tape = dict(schema=EP.TAPE_SCHEMA, nonce=f"{scenario['move']}:0:{step}", **body,
                        entry_ties=list(aux['entry_ties']), resuming=pending)
            active = np.asarray(state.active)[0]
            actions = [EP.engine_action(script[s], int(active[s])) for s in range(2)]
            if min(actions) < 0:
                status = 'SCRIPT_INVALID_FOR_ENGINE'
                actions = [max(0, a) for a in actions]
            chance = engine.chance([tape], [aux])
            obs.game_inputs.append(dict(step=step, choices=list(script), engine_actions=list(actions), tape=tape,
                                        aux={k: (list(v) if isinstance(v, tuple) else v) for k, v in aux.items()}))
            clock = time.monotonic()
            obs.advance(state, np.asarray([actions], np.int32), chance)
            advanced = time.monotonic()
            # The witness bridge's per-seat requests are the simulator's own side.activeRequest (a2 mode): the
            # independent source the captured stream is reconciled against.
            obs.decide(step, {'p1': requests[0], 'p2': requests[1]}, battle,
                       independent=dict(source='side.activeRequest', requests=list(requests)) if a2_bridge else None)
            print(json.dumps(dict(case=case_name, step=step, advance_s=round(advanced - clock, 1),
                                  decide_s=round(time.monotonic() - advanced, 1))), file=sys.stderr, flush=True)
            reply = self.showdown.ask(cmd='step', tapes=[tape], choices=[list(script)], live=[True])['results'][0]
            # Record the literal choice actually sent to b.makeChoices(...) on each requested seat (effect_probe.cjs
            # a2 mode emits submitted_choices; legacy bridge falls back to the script choice).
            made = reply.get('submitted_choices')
            submitted_step = list(made) if (isinstance(made, list) and len(made) == 2) else list(script)
            obs.game_inputs[-1]['submitted_choices'] = list(submitted_step)
            for row_item in obs.rows[-2:]:
                if row_item['index'] == step and row_item['sim']['requested']:
                    choice_text = submitted_step[row_item['seat']]
                    row_item['submitted_action'] = str(choice_text) if choice_text else None
            steps = step + 1
            state = self.lane.carry.state
            obs.push_channels(reply['channels'])
            if reply.get('streams') is not None:
                obs.push_streams(reply['streams'])
            if a2_bridge:
                obs.check_transcript(reply['battle'].get('log') or [], reply['channels'])
                requests = reply['requests']
                battle = reply['battle']
            snapshot = reply['snapshot']
            obs.last_snapshot = _Snapshot({'boundaryRequests': {'p1': requests[0], 'p2': requests[1]}, 'battle': battle})
            unresolved = [e for e in reply['audit'] if e['kind'] == 'UNRESOLVED']
            if reply['error'] or unresolved:
                # Fatal statuses (SHOWDOWN_ERROR, UNRESOLVED) NEVER shorten the scored prefix.
                status = 'SHOWDOWN_ERROR' if reply['error'] else 'UNRESOLVED'
                break
            if status == 'SCRIPT_INVALID_FOR_ENGINE':
                break
            with engine_scope():
                arrays, mask = engine.views(state)
            diffs = EP.compare_lane(EP.lane_view(arrays, 0), snapshot, vocab, mask=mask[0],
                                    destiny_bond=engine.destiny_bond)
            if diffs and first_divergence is None:
                first_divergence = step + 1
        if status == 'SCRIPT_END' and (snapshot['ended'] or bool(np.asarray(state.done)[0])):
            status = 'TERMINAL'
        obs.last_snapshot = _Snapshot({'boundaryRequests': {'p1': requests[0], 'p2': requests[1]}, 'battle': battle})
        from . import a2_runtime_identity as RI
        elig = RI.resolve_unit_eligibility(
            'witness', status, steps, script_len=len(scenario['script']), ended=bool(snapshot['ended']),
        )
        # Fatal statuses and early script end NEVER shorten the scored prefix.
        first_ineligible = elig.first_ineligible
        if elig.fatal or elig.early_script_end:
            first_divergence = None
        display_ok = (not obs.display_violations) and (not elig.fatal)
        obs.terminal_boundary(steps, battle, {'p1': requests[0], 'p2': requests[1]})
        if display_ok:
            obs.run_hooks(first_ineligible if first_divergence is not None else steps + 1)
        rows = decision_rows(obs, identity_ok=display_ok, first_ineligible=first_ineligible, fault=self.fault,
                             source_tree=self.source_tree, parity=parity)
        rows += terminal_rows(obs, identity_ok=display_ok, request_steps=steps, fault=self.fault,
                              source_tree=self.source_tree)
        case_row = dict(schema=R.SCHEMA_PAIR, case=case_name, request_steps=steps, status=status,
                        game_identity='ok' if display_ok else 'refused',
                        display_violations=obs.display_violations, removed_line_kinds=dict(obs.removed_kinds),
                        channel_mismatch=obs.channel_mismatch, transcript_check=transcript_status(obs),
                        request_law_refused_boundaries=self.lane.request_law_refused_boundaries(), pre_tick=obs.pre_tick_log,
            first_divergence_step=first_divergence,
                        counts=dict(Counter(r['class'] for r in rows)), fault=self.fault, source_tree=self.source_tree,
                        seconds=round(time.monotonic() - obs.started, 3))
        return case_row, rows


# --------------------------------------------------------------------------------------------------------------------
# Command line.

def start_memory_guard(out, fraction, period=5.0):
    """Sample this process's RSS and the container's memory use every `period` s into out/memory.jsonl; above
    `fraction` of the container limit, record out/memory_stop.json and exit 86, so a surprise kill becomes a
    recorded measurement."""
    import threading
    def read(path):
        try:
            return Path(path).read_text().strip()
        except OSError:
            return None
    limit = read('/sys/fs/cgroup/memory.max')
    limit = int(limit) if limit and limit.isdigit() else None
    def loop():
        peak = 0
        with (Path(out) / 'memory.jsonl').open('a') as log:
            while True:
                rss = 0
                for line in (read('/proc/self/status') or '').splitlines():
                    if line.startswith('VmRSS:'):
                        rss = int(line.split()[1]) * 1024
                current = read('/sys/fs/cgroup/memory.current')
                current = int(current) if current and current.isdigit() else rss
                peak = max(peak, current)
                log.write(json.dumps(dict(t=round(time.time(), 1), rss=rss, cgroup=current, limit=limit)) + '\n')
                log.flush()
                if limit and current > fraction * limit:
                    (Path(out) / 'memory_stop.json').write_text(json.dumps(dict(
                        t=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), cgroup=current, rss=rss, limit=limit,
                        fraction=fraction, peak=peak)) + '\n')
                    os._exit(86)
                time.sleep(period)
    threading.Thread(target=loop, daemon=True).start()


def probe_wire_lines(readers, lines):
    """Each line through the owner wire's own line projector (public_wire.project_line) on a fresh wire state with
    the run's catalog: [{'line', 'admitted', 'error'}]. A diagnostic of which literal lines the owner wire admits."""
    from . import public_wire, v4_encoder
    out = []
    for line in lines:
        try:
            public_wire.project_line(public_wire.WireState(), line, **v4_encoder.wire_kwargs(readers.catalog))
            out.append(dict(line=line, admitted=True, error=None))
        except ValueError as error:
            out.append(dict(line=line, admitted=False, error=str(error)[:300]))
    return out


ROSTER = dict(record=None, pairs=None)


def _canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode()


def roster_address(p):
    """The registered acceptance roster's address law for pair p (acc_common.address, verbatim)."""
    return dict(team_ids=[2 * p, 2 * p + 1], constructor_seeds=[3_508_020_000 + 2 * p, 3_508_020_000 + 2 * p + 1],
                simulator_seed=670_000_000 + p, action_rng=f'gpu-fidelity-actions-v1:{p}', engine_key=[719, p])


def roster_addresses_sha256(pairs):
    """Computed exactly as the roster's addresses_sha256 (make_roster.addresses_sha256)."""
    return hashlib.sha256(_canonical([dict(pair=p, **roster_address(p)) for p in pairs])).hexdigest()


def load_roster(path, sha256):
    """The registered acceptance roster: its file sha256 must equal the registered one, and its bridge subset's
    addresses_sha256 must recompute from the address law; the bridge pairs are taken from it (never recomputed seeds)."""
    blob = Path(path).read_bytes()
    if hashlib.sha256(blob).hexdigest() != sha256:
        raise SystemExit('REFUSE_ROSTER: the roster file differs from its registered sha256')
    doc = json.loads(blob)
    bridge = doc['bridge']
    if bridge.get('rule') != 'p % 10 == 3':
        raise SystemExit(f'REFUSE_ROSTER: unknown bridge rule {bridge.get("rule")!r}')
    subset = [p for p in range(doc['first_game'], doc['first_game'] + doc['games']) if p % 10 == 3]
    if len(subset) != bridge['pairs'] or roster_addresses_sha256(subset) != bridge['addresses_sha256']:
        raise SystemExit('REFUSE_ROSTER: the bridge subset does not recompute to the roster\'s addresses_sha256')
    ROSTER.update(record=dict(path=str(path), sha256=sha256, bridge_addresses_sha256=bridge['addresses_sha256'],
                              bridge_pairs=bridge['pairs']), pairs=set(subset))
    return subset


def _bridge_pairs(text):
    """'FIRST:LAST' (the admitted addresses in that range), a comma list of addresses (each must be admitted), or
    'roster' (the registered roster's whole bridge subset). With --roster, every pair must be in its bridge subset."""
    if text == 'roster':
        if ROSTER['pairs'] is None:
            raise SystemExit('refused: --pairs roster needs --roster')
        return sorted(ROSTER['pairs'])
    if ':' in text:
        lo, hi = (int(x) for x in text.split(':'))
        pairs = [p for p in range(lo, hi + 1) if p % BRIDGE_MODULUS == BRIDGE_RESIDUE]
    else:
        pairs = [int(x) for x in text.split(',') if x]
        if any(p % BRIDGE_MODULUS != BRIDGE_RESIDUE for p in pairs):
            raise SystemExit(f'refused: only p % {BRIDGE_MODULUS} == {BRIDGE_RESIDUE} is admitted')
    if ROSTER['pairs'] is not None and any(p not in ROSTER['pairs'] for p in pairs):
        raise SystemExit('REFUSE_ROSTER: a requested pair is outside the registered bridge subset')
    return pairs


def _source_tree():
    import subprocess
    head = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    return head or os.environ.get('A2_SOURCE_COMMIT') or os.environ.get('A2_COMMIT') or None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--pool', required=True, help='pool .npz (bridge: the band pool; witnesses: any pool whose '
                   'metadata defines the vocabulary and tables)')
    p.add_argument('--showdown-root', required=True)
    p.add_argument('--node', required=True, help='Node binary by ABSOLUTE path, exactly v22.22.2 (REFUSE_NODE_IDENTITY)')
    p.add_argument('--bridge-rows', help='bound bridge rows (acceptance outer rows or plain gate rows)')
    p.add_argument('--roster', default=None, help='the registered acceptance roster file (its bridge subset is replayed)')
    p.add_argument('--roster-sha256', default=None)
    p.add_argument('--pairs', help='FIRST:LAST global pair addresses; only p %% 10 == 3 is admitted')
    p.add_argument('--witness', action='append', default=[], help='effect-probe scenario JSON (repeatable)')
    p.add_argument('--witness-dir', action='append', default=[], help='directory of scenario JSON (repeatable)')
    p.add_argument('--recipe', required=True)
    p.add_argument('--manifest', default=None)
    p.add_argument('--fault', default=None)
    p.add_argument('--d-only', action='store_true',
                   help='test-scoped: D only (no W reader, no P owner) for the registered D compiled-vs-eager '
                        'cross-check; requires --trial; recorded in run.json')
    p.add_argument('--out', required=True)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--anchors', action='store_true', help='run the simulator-truth anchors on every boundary')
    p.add_argument('--capabilities', default=None, help='reader capability manifest (JSON) the anchors require')
    p.add_argument('--anchor-corrupt', default=None, help='a deliberately corrupted anchor extraction (control run; '
                   'one per process, names in a2_anchors.CORRUPTIONS)')
    p.add_argument('--execution', default='eager', choices=('eager', 'compiled'),
                   help='eager (default; CPU): every jitted function op by op; compiled: on an accelerator')
    p.add_argument('--allow-cold-cache', action='store_true',
                   help='DEVELOPMENT ONLY: allow a compiled run to miss the persistent compilation cache')
    p.add_argument('--memory-stop', type=float, default=0.85, help='stop at this fraction of the container limit')
    p.add_argument('--expect-w-refusals', type=int, default=None,
                   help='the W refusal count on the witnesses stated before the run; the run fails unless it is met exactly')
    p.add_argument('--probe-lines', default=None, help='diagnostic: a JSON list of literal lines to pass through the '
                   'owner wire with the witness catalog; the result goes to probe_lines.json')
    p.add_argument('--max-steps', type=int, default=None,
                   help='DEVELOPMENT ONLY: stop each bridge pair after this many request steps (rows GAME_IDENTITY_REFUSED)')
    p.add_argument('--budget-seconds', type=float, default=None,
                   help='start no new pair or case after this many seconds; the stop is recorded in the receipt')
    p.add_argument('--actor-archive', default=None, help='QUALIFYING W: the December actor archive load_factory is '
                   'called with (its weights never reach an observation)')
    p.add_argument('--actor-archive-sha256', default=None)
    p.add_argument('--no-p', action='store_true', help='run without the Python owner view (P)')
    p.add_argument('--no-persist-d', action='store_true', help='do not persist the D shards (development only)')
    p.add_argument('--registered-root', default=None, help='the registered December checkout; REFUSE_DEX_ROOT otherwise')
    p.add_argument('--consumed-registration', default=None, help='the registered runtime document of the independent '
                   'consumed-object check (a2_consumed_check); required unless --no-consumed-check')
    p.add_argument('--consumed-registration-sha256', default=None)
    p.add_argument('--no-consumed-check', action='store_true', help='skip the consumed-object check: DEVELOPMENT ONLY, '
                   'recorded in run.json, and the run can never be complete')
    p.add_argument('--trial', action='store_true', help='a TRIAL run (non-qualifying): recorded in run.json')
    p.add_argument('--witness-source', default='literal', choices=('literal', 'declared'),
                   help='literal (default): the witnesses\' own authored sets; declared: randbat-legal witnesses on the '
                        'recipe\'s declared set source and K1 prior (production W), refused for any set outside it')
    p.add_argument('--universe', default=None, help='a declared belief universe file: the witness literal source is '
                   'compiled from exactly it; the run\'s witnesses must equal its bound scenarios')
    p.add_argument('--run-name', default=None, help="the roster entry's name")
    p.add_argument('--applicability', default=None, help='the frozen applicability file (its sha256 is recorded)')
    p.add_argument('--run-kind', default='clean', choices=('clean', 'fault', 'overlay', 'nseat', 'companion',
                                                            'before_fix', 'after_fix', 'counterpart', 'eager_crosscheck'))
    p.add_argument('--control-patch', default=None, help='historical control: the exact patch or shim file (sha256 bound)')
    p.add_argument('--clean-counterpart', default=None, help="historical control: the counterpart run's name")
    p.add_argument('--fires-at', default=None, help='historical control: JSON list of {case, step} where the fault fires')
    p.add_argument('--tree', default='integrated', choices=('integrated', 'pre-fix'),
                   help="'pre-fix': the historical N-seat control, run from the runner on the pre-fix engine tree "
                        "(scott/a2-runner at its base); recorded, never qualifying")
    p.add_argument('--family', default=None, choices=('pp', 'item', 'sleep', 'seat'))
    a = p.parse_args(argv)
    import jax
    # The live encoder pin (live_protocol_runtime refuses anything else): float32 and highest matmul precision.
    jax.config.update('jax_enable_x64', False)
    jax.config.update('jax_default_matmul_precision', 'highest')
    # CPU runs never compile the engine step, the collector tick or the device encoder (one CPU compile of
    # step_with_public does not fit in 80 GiB): they run op by op, the same program, as the effect-probe light tier
    # does (engine_scope). The owner readers' fold, encode and append stay compiled.
    _ENGINE['eager'] = a.execution == 'eager'
    _WARM_CACHE.update(events=None, compiled=False, allow_cold=bool(a.allow_cold_cache))
    NODE_CHILDREN.update(checked=False, record=None, verified=[], seen_pids=set())
    fault_record = None
    pre_tick_hook = None
    p_factory = None
    if a.d_only:
        if not a.trial:
            raise SystemExit('--d-only is test-scoped: it requires --trial')
        _D_ONLY['on'] = True
    if not a.no_p and not a.d_only:
        from .a2_python_view import PythonOwner as p_factory
    if a.fault:
        from . import a2_faults            # test-only; installed before anything compiles
        fault_record = a2_faults.install(a.fault)
        pre_tick_hook = getattr(a2_faults, 'pre_tick', None)   # a fault that edits the carry between ticks
    if a.roster:
        load_roster(a.roster, a.roster_sha256)
    node_identity = check_node_identity(a.node)
    _P_CONSTRUCTED['root'] = a.registered_root or a.showdown_root
    # Every process this run spawns (workers, the bridge, the P owner) reads the simulator root from the environment:
    # set every root variable to the run's checkout explicitly, and record the dex root actually consumed.
    root = str(Path(a.showdown_root).resolve())
    for name in ROOT_VARIABLES:
        os.environ[name] = root
    dex_root = dex_root_record(root, node_identity)
    if a.registered_root and str(Path(a.registered_root).resolve()) != root:
        raise SystemExit(f'REFUSE_DEX_ROOT: the run reads {root}, not the registered checkout {a.registered_root}')
    recipe = load_recipe(a.recipe)
    load_lawdep(recipe)
    NODE_CHILDREN.update(identity=node_identity, roots=(a.showdown_root, recipe.get('set_source_root')))
    applicability_sha = _file_sha(a.applicability)
    if QUALIFYING and not (applicability_sha or '').startswith(REGISTERED_APPLICABILITY_PREFIX):
        raise SystemExit(f'refused: a qualifying run needs the registered applicability {REGISTERED_APPLICABILITY_PREFIX}…')
    if a.actor_archive or a.actor_archive_sha256:
        if not (a.actor_archive and a.actor_archive_sha256):
            p.error('--actor-archive and --actor-archive-sha256 go together')
        if hashlib.sha256(Path(a.actor_archive).read_bytes()).hexdigest() != a.actor_archive_sha256:
            raise SystemExit('refused: the actor archive differs from --actor-archive-sha256')
        # The literal load_factory construction (the qualifying W) is wired once the archive exists; until then a
        # qualifying run cannot be made, and the runner refuses rather than fall back to the reduced path.
        raise SystemExit('refused: the qualifying load_factory construction is not wired yet (development runs '
                         'use the reduced path, labelled non-qualifying)')
    if a.pairs and not a.bridge_rows:
        p.error('--pairs needs --bridge-rows (the game binding)')
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    if os.environ.get('A2_EXIT_AFTER_OUT_DIR'):
        # Setup-only check of a job's entry script (no compile, no game): the output folder was created fresh.
        print(json.dumps(dict(out_dir_ok=str(out))), flush=True)
        return 0
    if a.memory_stop:
        start_memory_guard(out, a.memory_stop)
    source_tree = _source_tree()
    with np.load(a.pool, allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata_utf8'].tobytes())
        pool = {k: archive[k] for k in archive.files if k != 'metadata_utf8'}
    header = dict(schema=SCHEMA_RUN, source_tree=source_tree, recipe=recipe, fault=fault_record,
                  mode=D_ONLY_MODE if a.d_only else None, guard_imports=GUARD_IMPORTS, witness_bridge=WITNESS_BRIDGE,
                  pool_sha256=hashlib.sha256(Path(a.pool).read_bytes()).hexdigest(), gate_settings=GATE_SETTINGS,
                  forced_actor='the collector tick runs with its actor forward replaced by forced logits that select '
                               "the gate driver's action; observation tensors, masks and row selection are unchanged",
                  harness_disclosures=[percent_hp_prelude.__doc__.strip(),
                      'owner readers are fed the byte-preserving ordered projection of each channel '
                      '(observation_parity_gate.project_channel: whole |debug| lines on Custom Game runs, plus two '
                      'authored-set literals on witnesses; on bridge pairs only |debug| may be removed); |win|/|tie| '
                      'are consumed as terminal lifecycle controls'],
                  frozen_removals=dict(kinds=list(FROZEN_REMOVAL_KINDS), lines=list(FROZEN_REMOVAL_LINES)),
                  execution=a.execution, source_binding=SOURCE_BINDING, qualifying=QUALIFYING, started=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()))
    from .device_observation_parity import AgreementParity
    parity = AgreementParity(source_bindings=dict(source_tree=source_tree, recipe_sha256=recipe['recipe_sha256']),
                             comparison_mode='source_routing_coordinates')
    rows_out = (out / 'rows.jsonl').open('x')
    units_out = (out / 'units.jsonl').open('x')
    ledgers_out = (out / 'ledgers.jsonl').open('x')
    pairs_out = (out / 'pairs.jsonl').open('x')
    cases_out = (out / 'cases.jsonl').open('x')
    anchors_out = (out / 'anchors.jsonl').open('x')
    facts_out = (out / 'facts.jsonl').open('x')
    a1_out = (out / 'a1_source.jsonl').open('x')
    _TIMING['out'] = (out / 'timing.jsonl').open('x')
    if not a.no_persist_d:
        _PERSIST['dir'] = out / 'd_shards'
        _PERSIST['dir'].mkdir()
    replay_out = (out / 'replay.jsonl').open('x')
    games_out = gzip.open(out / 'games.jsonl.gz', 'xt')
    boundaries_out = gzip.open(out / 'boundaries.jsonl.gz', 'xt') if a.pairs else (out / 'boundaries.jsonl').open('x')
    witnesses_run = []
    manifest = None
    manifest_sha256 = None
    if a.manifest:
        from . import a2_manifest
        manifest = a2_manifest.load(a.manifest)
        _MANIFEST['m'] = manifest
        _DEFAULTS.update(manifest_defaults(manifest))
        manifest_sha256 = hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest()

    def tracker_hooks(case):
        """The anchor trackers of one case, in a fixed order: the simulator-truth anchors (PP, item, sleep) and the
        field anchors (Encore, Forecast); each reads only the Boundary."""
        if not a.anchors:
            return []
        from . import a2_anchors
        try:
            from . import a2_anchors_more
        except ImportError:
            a2_anchors_more = None
        source = 'bridge' if case.startswith('pair:') else 'witness'
        capabilities = json.loads(Path(a.capabilities).read_text()) if a.capabilities else None
        extra = {} if a.anchor_corrupt is None else dict(corrupt=a.anchor_corrupt)
        hooks = [a2_anchors.AnchorTracker(case, manifest, capabilities=capabilities, source=source, fault=a.fault,
                                          source_tree=source_tree, **extra)]
        if a2_anchors_more is not None:
            hooks.append(a2_anchors_more.MoreAnchorTracker(case, manifest, fault=a.fault, source_tree=source_tree))
        return hooks


    def flush_boundaries(observer):
        for row in observer.a1_rows:
            a1_out.write(R.canonical_line(row))
        observer.a1_rows = []
        a1_out.flush()
        for b in observer.boundary_list:
            facts_out.write(R.canonical_line(dict(schema='pokezero.a2.boundary_facts.v1', source=b.source, case=b.case,
                                                  step=b.step, facts=R.to_jsonable(b.facts))))
            boundaries_out.write(R.canonical_line(dict(R.to_jsonable(b), schema=R.SCHEMA_BOUNDARY)))
        observer.boundary_list = []
        facts_out.flush()
        for record in getattr(observer, 'ledger_records', ()):
            ledgers_out.write(json.dumps(dict(unit=observer.case, **record), sort_keys=True, default=str) + '\n')
        observer.ledger_records = []
        ledgers_out.flush()

    def flush_hooks(observer, trackers):
        rows = list(observer.hook_rows)
        for tracker in trackers:
            rows.extend(tracker.finish() or ())
        for row in rows:
            anchors_out.write(R.canonical_line(R.to_jsonable(row)))
        observer.hook_rows = []
        anchors_out.flush()
    # The independent consumed-object check (a2_consumed_check): after W is built, per P owner, after every unit and
    # at the end. A refusal stops the run; run.json always records the count of checked items against the stated list.
    consumed = dict(seals={}, done={}, units=[], refusal=None, record=None, registration=None)
    if not a.no_consumed_check:
        from . import a2_consumed_check as CC
        if not a.consumed_registration:
            p.error('--consumed-registration is required (or --no-consumed-check, development only)')
        consumed['registration'] = CC.load_registration(a.consumed_registration, a.consumed_registration_sha256)

    def consumed_begin(segment, readers, worker):
        if a.no_consumed_check:
            return
        node_paths = dict(runner=node_identity['path'], python_config=readers.python_config.node_binary,
                          worker=getattr(worker, 'node', None) or a.node)
        try:
            seal = CC.check_consumed(CC.consumed_from_readers(readers, node_paths=node_paths,
                                                              route=RUN_IDENTITY['route'],
                                                              exec_id=RUN_IDENTITY['exec_id']),
                                     consumed['registration'])
        except CC.ConsumedRefusal as refusal:
            consumed['refusal'] = dict(segment=segment, code=refusal.code, item=refusal.item, detail=refusal.detail)
            if getattr(refusal, 'seal', None) is not None:
                consumed['seals'][segment] = refusal.seal
            header['refusal'] = dict(code=refusal.code, gate='consumed-object-check', reason=str(refusal)[:2000])
            raise
        consumed['seals'][segment], consumed['done'][segment] = seal, []
        worker.observer.consumed_seal = seal

    def consumed_unit(segment, unit):
        seal = consumed['seals'].get(segment)
        if seal is not None:
            consumed['units'].append(seal.recheck(unit))
            consumed['done'][segment].append(unit)

    def consumed_final():
        if consumed['record'] is not None:
            return consumed['record']
        if a.no_consumed_check:
            record = dict(complete=False, development_only=True, reasons=['NOT_RUN'])
        else:
            if len(consumed['seals']) > 1:
                raise SystemExit('refused: one consumed-object route per run (bridge and witness segments together)')
            if not consumed['seals']:
                record = dict(refusal=consumed['refusal'], reasons=['NO_SEGMENT_CHECKED'])
            else:
                (name, seal), = consumed['seals'].items()
                record = seal.final(expected_units=list(consumed['done'].get(name, [])),
                                    runner_node_children=NODE_CHILDREN['record'])
                CC.write_consumed(out, record, consumed['units'])
        consumed['record'] = record
        return record

    summary = Counter()
    run_started = time.monotonic()
    witness_w_refusals = 0
    run_removed = Counter()
    run_law_refused = None
    units = dict(expected=0, done=0, row_count_mismatches=[], step_limited=[])
    source_hashes = {}
    run_binding, run_constructors = SOURCE_BINDING, {}
    run_constructed = {}      # w_constructed per reader set ('bridge', 'witness'): what W's constructor produced
    p_lifecycle = open_p_lifecycle(out, p_factory)     # P's ordered per-stream lifecycle, as it happens
    try:
        if a.pairs:
            bound = load_bridge_rows(a.bridge_rows)
            try:
                readers = prepare_readers(a.showdown_root, a.node, metadata, recipe)
            except MechanicsCheckoutRefused as refused:
                header['refusal'] = dict(code='REFUSE_MECHANICS_CHECKOUT', gate='gate-mechanics-checkout',
                                         reason=str(refused)[:2000])
                (out / 'run.json').write_text(json.dumps(dict(schema='pokezero.a2.run.v1', name=a.run_name or out.name,
                    refusal=header['refusal'], source_tree=source_tree, trial=bool(a.trial)), indent=1) + '\n')
                print('REFUSE_MECHANICS_CHECKOUT: ' + str(refused)[:500], file=sys.stderr)
                raise SystemExit(4)
            source_hashes['real'] = readers.source.metadata.source_hash
            run_binding, run_constructors['bridge'] = readers.source_binding, readers.constructors
            run_constructed['bridge'] = w_constructed_record(readers, out, 'bridge')
            if readers.law_prior is not None or readers.law_prior_sha256 is not None:
                raise SystemExit('refused: a bridge or slice run uses the real public source and its hash-pinned K1 '
                                 'law prior; the uniform literal prior is for witnesses only')
            with tempfile.TemporaryDirectory(prefix='a2-bridge-') as folder:
                from . import source_provenance
                constructor = (source_provenance.load_constructor_pool(a.pool), readers.source, readers.catalog.source)
                worker = BridgeWorker(readers, pool, a.pool, a.showdown_root, a.node, folder=folder, fault=a.fault,
                                      source_tree=source_tree, constructor_source=constructor, step_limit=a.max_steps,
                                      python_owner=p_factory)
                worker.observer.pre_tick = pre_tick_hook
                consumed_begin('bridge', readers, worker)   # W built: the independent consumed-object check
                units['expected'] += len(list(_bridge_pairs(a.pairs)))
                try:
                    for pair in _bridge_pairs(a.pairs):
                        if a.budget_seconds is not None and time.monotonic() - run_started > a.budget_seconds:
                            header['budget_stop'] = dict(before_pair=pair, seconds=round(time.monotonic() - run_started, 1))
                            break
                        trackers = tracker_hooks(f'pair:{pair}')
                        worker.observer.hooks = tuple(trackers)
                        pair_row, rows = worker.run_pair(pair, bound.get(pair), parity)
                        flush_hooks(worker.observer, trackers)
                        flush_boundaries(worker.observer)
                        for row in rows:
                            _write_row_v2(rows_out, row)
                        pairs_out.write(R.canonical_line(R.to_jsonable(pair_row)))
                        rows_out.flush();pairs_out.flush()
                        note_unit(units, f'pair:{pair}', pair_row, rows)
                        if not NODE_CHILDREN['checked']:
                            verify_node_children(node_identity, (a.showdown_root, recipe.get('set_source_root')))
                        games_out.write(json.dumps(game_record(f'pair:{pair}', pair_row, worker.observer, dict(
                            pair=pair, seed_offset=pair, action_rng=f'gpu-fidelity-actions-v1:{pair}',
                            band_seeds=[BAND_LO + 2 * pair, BAND_LO + 2 * pair + 1])), sort_keys=True, default=str) + '\n')
                        consumed_unit('bridge', f'pair:{pair}')
                        shard = persist_unit(f'pair:{pair}', worker.observer.rows,
                                             terminal=_terminal_carry(worker))
                        if shard is not None:
                            replay_out.write(json.dumps(dict(unit=f'pair:{pair}', **shard), sort_keys=True) + '\n')
                            replay_out.flush()
                        # constructor_seeds: the pool's ACTUAL seeds are bound by the registration check (not
                        # copied from the address law); None until then.
                        write_unit_v2(units_out, f'pair:{pair}', 'a2_bridge', pair_row, rows, shard)
                        units_out.flush()
                        summary.update(pair_row['counts'])
                        run_removed.update(pair_row['removed_line_kinds'])
                        run_law_refused = _add_optional(run_law_refused, pair_row['request_law_refused_boundaries'])
                        print(json.dumps(dict(pair=pair, identity=pair_row['game_identity'], status=pair_row['status'],
                                              counts=pair_row['counts'], seconds=pair_row['seconds'],
                                              harness_error=(str(pair_row.get('harness_error'))[:3000]
                                                             if pair_row.get('harness_error') else None))), flush=True)
                finally:
                    worker.close()
        for d in a.witness_dir:
            if Path(d).name not in WITNESS_DIRS:
                raise SystemExit(f'refused: witness directories are exactly {WITNESS_DIRS}')
        scenario_paths = [Path(x) for x in a.witness] + [q for d in a.witness_dir for q in sorted(Path(d).glob('*.json'))
                                                         if is_witness_scenario(q)]
        if not a.universe:
            # Scenarios bound to a declared universe never run pooled: each runs in its own --universe run.
            bound = universe_bound_scenarios()
            pooled_out = sorted(q.stem for q in scenario_paths if q.stem in bound)
            if pooled_out and a.witness:
                named = sorted(Path(x).stem for x in a.witness if Path(x).stem in bound)
                if named:
                    raise SystemExit(f'refused: {named} are bound to a declared universe; run them with --universe')
            scenario_paths = [q for q in scenario_paths if q.stem not in bound]
            header['universe_bound_excluded'] = pooled_out
        if scenario_paths:
            from . import effect_probe as EP
            scenarios = [EP.load_scenario(q) for q in scenario_paths]
            if a.universe:
                # A declared universe binds exactly its scenarios: a run never pools another scenario's sets into it.
                universe = json.loads(Path(a.universe).read_text())
                names = sorted({q.stem for q in scenario_paths})
                if universe.get('schema') != 'pokezero.a2.belief_universe.v1' or names != sorted(universe['scenarios']):
                    raise SystemExit(f'refused: --universe binds {sorted(universe.get("scenarios") or [])}, '
                                     f'the run has {names}')
                _UNIVERSE.update(document=universe, sha256=_file_sha(a.universe))
            showdown = EP.Showdown(a.node, a.showdown_root)
            try:
                if a.witness_source == 'declared':
                    # Randbat-legal witnesses on the DECLARED source and its K1 prior: the bridge-style readers
                    # (production W through JaxBackend), never a literal subset. Every authored set must belong to
                    # the declared namespace; a witness outside it refuses here.
                    if a.universe:
                        raise SystemExit('refused: --universe binds a literal source; not with --witness-source declared')
                    if not recipe.get('set_source_root'):
                        raise SystemExit('refused: --witness-source declared needs the recipe set_source_root')
                    missing = sets_without_variant_id(scenarios)
                    if missing:
                        raise SystemExit(f'refused: REFUSE_LEGAL_NO_VARIANT_ID: {len(missing)} randbat-legal set(s) '
                                         f'name no census row, first {missing[:3]}')
                    readers = prepare_readers(a.showdown_root, a.node, metadata, recipe)
                    outside = witness_sets_outside(scenarios, readers.source)
                    if outside:
                        raise SystemExit(f'refused: witness sets outside the declared source: {outside[:5]}')
                    source_hashes['witness_declared'] = readers.source.metadata.source_hash
                    if run_binding not in (SOURCE_BINDING, readers.source_binding):
                        raise SystemExit(f'refused: one run, two source bindings ({run_binding}, {readers.source_binding})')
                    run_binding, run_constructors['witness'] = readers.source_binding, readers.constructors
                else:
                    source = witness_catalog_source(scenarios, showdown, a.showdown_root)
                    readers = prepare_readers(a.showdown_root, a.node, metadata, recipe, source=source)
                    GUARD_IMPORTS.append(dict(point='literal readers built',
                                              imported='gpu_engine.mechanics_guard' in sys.modules))
                    source_hashes['witness_literal'] = readers.source.metadata.source_hash
                run_constructors['witness'] = readers.constructors
                run_constructed['witness'] = w_constructed_record(readers, out, 'witness')
                if a.probe_lines:
                    (out / 'probe_lines.json').write_text(json.dumps(probe_wire_lines(
                        readers, json.loads(Path(a.probe_lines).read_text())), indent=1) + '\n')
                if readers.law_prior is not None:
                    header['witness_law_prior_sha256'] = readers.law_prior_sha256
                    header['harness_disclosures'].append('witness tail under a uniform literal prior; the true K1 '
                                                         'tail is carried by the 40-pair real-source slice')
                worker = WitnessWorker(readers, showdown, metadata, fault=a.fault, source_tree=source_tree,
                                       python_owner=p_factory)
                worker.step_limit = a.max_steps
                worker.observer.pre_tick = pre_tick_hook
                consumed_begin('witness', readers, worker)  # W built: the independent consumed-object check
                units['expected'] += sum(len(list(EP.enumerate_cases(sc))) for sc in scenarios)
                for path, scenario in zip(scenario_paths, scenarios):
                    for case in EP.enumerate_cases(scenario):
                        if a.budget_seconds is not None and time.monotonic() - run_started > a.budget_seconds:
                            header['budget_stop'] = dict(before_case=witness_key(path.parent.name, scenario, case),
                                                         seconds=round(time.monotonic() - run_started, 1))
                            break
                        trackers = tracker_hooks(witness_key(path.parent.name, scenario, case))
                        worker.observer.hooks = tuple(trackers)
                        case_row, rows = worker.run_case(scenario, case, parity, group=path.parent.name)
                        flush_hooks(worker.observer, trackers)
                        flush_boundaries(worker.observer)
                        witnesses_run.append(case_row['case'])
                        flush_boundaries(worker.observer)
                        for row in rows:
                            _write_row_v2(rows_out, row)
                        cases_out.write(R.canonical_line(R.to_jsonable(dict(case_row, scenario_path=str(path)))))
                        rows_out.flush();cases_out.flush()
                        note_unit(units, case_row['case'], case_row, rows)
                        if not NODE_CHILDREN['checked']:
                            verify_node_children(node_identity, (a.showdown_root, recipe.get('set_source_root')))
                        games_out.write(json.dumps(game_record(case_row['case'], case_row, worker.observer, dict(
                            scenario_path=str(path), scenario_sha256=_file_sha(path), seed=scenario.get('seed'),
                            teams=scenario.get('teams'))), sort_keys=True, default=str) + '\n')
                        consumed_unit('witness', case_row['case'])
                        shard = persist_unit(case_row['case'], worker.observer.rows,
                                             terminal=_terminal_carry(worker))
                        write_unit_v2(units_out, case_row['case'], 'witness', case_row, rows, shard)
                        if shard is not None:
                            replay_out.write(json.dumps(dict(unit=case_row['case'], **shard), sort_keys=True) + '\n')
                            replay_out.flush()
                        summary.update(case_row['counts'])
                        run_removed.update(case_row['removed_line_kinds'])
                        run_law_refused = _add_optional(run_law_refused, case_row['request_law_refused_boundaries'])
                        witness_w_refusals += sum(1 for r in rows if r['class'] == 'W_REFUSED')
                        print(json.dumps(dict(case=case_row['case'], status=case_row['status'],
                            counts=case_row['counts'], ownership_diffs=sorted({d for r in rows
                                for d in r['stage1']['diffs']}))), flush=True)
            finally:
                showdown.close()
    finally:
        rows_out.close();pairs_out.close();cases_out.close();anchors_out.close();facts_out.close();boundaries_out.close()
        games_out.close();units_out.close();ledgers_out.close();replay_out.close();a1_out.close()
        verdict = completeness_verdict(units, header.get('budget_stop'), header.get('refusal'))
        (out / 'coverage.json').write_text(json.dumps(dict(schema='pokezero.a2.coverage.v1', activations=[
            dict(case=v[0], step=v[1], reader=k.split('|')[0], token=int(k.split('|')[1].split(':')[0]),
                 kind=k.split('|')[1].split(':')[1], column=int(k.split('|')[1].split(':')[2]),
                 **({} if len(v) < 3 else {'seat': v[2]}))
            for k, v in sorted(_ACTIVATION.items())]), indent=1, sort_keys=True) + '\n')
        p_rt = p_runtime_record(out, p_factory, p_lifecycle)
        from . import a2_runtime_identity as RI
        rt_record = RI.build_runtime_record(
            exec_id=RUN_IDENTITY['exec_id'],
            route=RUN_IDENTITY['route'],
            execution=a.execution,
            node_identity=node_identity,
            simulator=dex_root,
            process_info=dict(_PROCESS['identity'] or {}, isolated=_PROCESS['kind'] is not None),
            warm_cache=RI.warm_cache_record(
                execution=a.execution,
                cache_events=_WARM_CACHE['events'],
                claimed_warm=(a.execution == 'compiled' and not a.allow_cold_cache),
            ),
            code_identity=(
                None if not isinstance(p_rt, dict) or 'modules_sha256' not in p_rt
                else dict(modules_sha256=p_rt['modules_sha256'], module_count=p_rt['module_count'],
                          callables_sha256=p_rt['callables_sha256'],
                          callable_errors=list(p_rt.get('callable_errors') or ()))
            ),
            verified_children=list(NODE_CHILDREN.get('verified') or ()),
            lowering_id=_LOWERING['id'],
            compile_threads=COMPILE_THREADS,
        )
        rt_ref = RI.write_runtime_record(out, rt_record)
        (out / 'run.json').write_text(json.dumps(dict(schema='pokezero.a2.run.v1', name=a.run_name or out.name,
            kind=a.run_kind, fault=a.fault, family=a.family, witnesses=witnesses_run, source_tree=source_tree,
            corrupt=a.anchor_corrupt, set_source=recipe['set_source'], set_source_root=recipe['set_source_root'],
            mechanics_root=str(a.showdown_root), tree=a.tree,
            real_wire=False, max_steps=a.max_steps, manifest_sha256=manifest_sha256, trial=bool(a.trial),
            d_shards=dict(dir='d_shards', units=_PERSIST['units'], bytes=_PERSIST['bytes'], index='replay.jsonl')
                     if _PERSIST['dir'] is not None else None,
            node_path=node_identity['path'], node_sha256=node_identity['sha256'], node_version=node_identity['version'],
            arch=node_identity['arch'], dex_root_configured=dex_root,
            consumed_check=consumed_final(),
            law_prior_consumed_sha256=consumed_final().get('law_prior_consumed_sha256'),
            w_p_source='online', process_identity=_PROCESS['identity'], roster=ROSTER['record'],
            run_addresses_sha256=roster_addresses_sha256(_bridge_pairs(a.pairs)) if a.pairs else None,
            hazard_activation=dict(cells=HAZARD_CELLS, compared_decisions=HAZARD['compared'],
                                   p_compared_decisions=HAZARD['p_compared'], nonzero=HAZARD['readers'],
                                   first_difference=HAZARD['first_difference'],
                                   discriminating=dict(decisions=HAZARD['disc_decisions'], dw_differences=HAZARD['disc_dw'],
                                                       cells=HAZARD['discriminating'])), p_constructed=_P_CONSTRUCTED['record'],
            dex_root=(_P_CONSTRUCTED['record'] or {}).get('dex_root'), node_children=NODE_CHILDREN['record'], precision=production_precision(), witness_source=a.witness_source,
            process_isolation=dict(isolated=_PROCESS['kind'] is not None,
                                   shared=sorted(k for k, v in ((_PROCESS['identity'] or {}).get('registries_at_start')
                                                               or {}).items() if v)),
            d_execution=('eager_cpu' if a.execution == 'eager' else 'compiled_gpu' if _backend() == 'gpu' else 'compiled_cpu'),
            lowering_id=_LOWERING['id'], control=control_record(a, source_tree, recipe),
            refusal=header.get('refusal'),
            universe=a.universe, universe_sha256=_UNIVERSE['sha256'],
            collector_shape=dict(lanes=1, chunk_steps=1, entry='v2_collector start()/kernel(0) under forced_actor'),   # this runner drives the Custom Game witnesses and bridge pairs; real-wire runs are N85's
            mechanics_revision=recipe['mechanics_revision'], source_hashes=source_hashes,
            source_binding=run_binding, qualifying=QUALIFYING, constructors=run_constructors,
            w_constructed=run_constructed or None,
            p_runtime=p_rt,
            runtime_identity=rt_ref,
            pw_skipped_cells=[],
            pw_law_skip_applied=_LAWDEP['active'],
            pw_law_skipped_cells=None if not _LAWDEP['active'] else _LAWDEP['record'],   # P/W skips apply only to custom-set witnesses once P is integrated
            first_activation=dict(sorted(_ACTIVATION.items())), defaults_manifest_sha256=manifest_sha256,
            coverage_file='coverage.json',
            roster_name=a.run_name, applicability_sha256=applicability_sha,
            applicability_registered=REGISTERED_APPLICABILITY_PREFIX, plan_registered=REGISTERED_PLAN_PREFIX,
            applicability_matches=(applicability_sha or '').startswith(REGISTERED_APPLICABILITY_PREFIX),
            completeness=verdict, exec_id=RUN_IDENTITY['exec_id'], route=RUN_IDENTITY['route']),
            indent=1, sort_keys=True) + '\n')
    header.update(first_activation=dict(sorted(_ACTIVATION.items())), removed_line_kinds=dict(run_removed), request_law_refused_boundaries=run_law_refused, source_binding=run_binding, constructors=run_constructors,
                  finished=time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), class_counts=dict(summary),
                  parity=parity.report(),
                  files={name: hashlib.sha256((out / name).read_bytes()).hexdigest() for name in ('rows.jsonl', 'pairs.jsonl', 'cases.jsonl', 'anchors.jsonl', 'facts.jsonl',
                                                                       'run.json')})
    # EARLY-EXIT RULE: the run succeeds only if every expected unit (pair or witness case) was replayed and wrote its
    # complete rows (two per decided request step plus the two terminal rows), with no budget or step-limit stop.
    header['completeness'] = verdict
    status = 0 if verdict['complete'] else 5
    # The independent consumed-object check: complete only when every stated item was checked (never from the
    # absence of a failure); otherwise the run exits non-zero.
    consumed = consumed_final()
    header['consumed_check'] = consumed
    # The record carries no self-reported verdict: the runner exits non-zero on any stated reason, missing item,
    # refusal or development-only run; the evaluator recomputes the check from consumed.json/.jsonl.
    if status == 0 and (consumed.get('development_only') or consumed.get('reasons') or consumed.get('missing')
                        or consumed.get('refusal')):
        status = 6
    if a.expect_w_refusals is not None:
        header['witness_w_refusals'] = dict(expected=a.expect_w_refusals, observed=witness_w_refusals,
                                            met=witness_w_refusals == a.expect_w_refusals)
        status = status if witness_w_refusals == a.expect_w_refusals else 1
    (out / 'receipt.json').write_text(json.dumps(R.to_jsonable(header), indent=1, sort_keys=True, default=str) + '\n')
    seal_run(out)
    return status


# Sealing (design v2 section 4): every file the run wrote, except the logs still appended to while it runs (timing,
# memory, the P lifecycle sink); the evaluator requires its own required inventory to be a subset and refuses any file
# on disk that the seal does not list.
UNSEALED_LOGS = ('timing.jsonl', 'memory.jsonl', 'p_lifecycle.jsonl', 'seal.json')


def seal_run(out):
    """seal.json, written last: every sealed file's sha256, bytes and record count (JSONL), shards included. Any
    failure propagates."""
    from . import a2_schema
    out = Path(out)
    names = sorted(str(p.relative_to(out)) for p in out.rglob('*') if p.is_file()
                   and str(p.relative_to(out)) not in UNSEALED_LOGS)
    files = {}
    for name in names:
        blob = (out / name).read_bytes()
        records = None
        if name.endswith('.jsonl'):
            records = sum(1 for line in blob.splitlines() if line.strip())
        elif name.endswith('.jsonl.gz'):
            records = sum(1 for line in gzip.decompress(blob).splitlines() if line.strip())
        files[name] = dict(sha256=hashlib.sha256(blob).hexdigest(), bytes=len(blob), records=records)
    with (out / 'seal.json').open('x') as stream:
        a2_schema.write(stream, 'seal', dict(schema='pokezero.a2.seal.v2', exec_id=RUN_IDENTITY['exec_id'],
                                               files=files))


if __name__ == '__main__':
    sys.exit(main())
