"""Gen 3 wave-1 integration manifest: reversibility evidence (docs/gen3/INTEGRATION-WAVE1.md).

The wave-1 closure verdict's gate "Integration manifest and reversibility" asks for: the frozen allocation, the standalone
verdicts and the ACTUAL integration order; consecutive predecessor digests; latest-first reconstruction; reversed-order
and dropped-edit negatives; per-step planner partitions and conditioned identities; refusal-retirement reconciliation;
complete intermediate layouts with round-trip and rejection evidence. What each term means on this branch is set out in
the manifest. In short:

- "The allocation" is a set of named, ordered STRUCTURES read from the tree by AST/constant evaluation (no JAX import):
  BattleState / ChanceInputs / MoveTable field order, finite_law.COORDINATES, the Baton suspension fields, the storage
  generations (finite_gameplay_comparison.STATE_SCHEMAS), the conditioned key's saved banks and _complete_key signature,
  ordinary_law's JAX-only chance banks, and the planners' random_power readers and residual_ties kinds.
- Each integration step is a DECLARED DELTA (appends only, per structure). The checker applies them forward from the
  frozen base and removes them latest-first from the current tree. A delta may only remove names that are the tail of
  their structure, so a reversed order or a dropped edit is REJECTED by the same checker that accepts the real one.
- The step order is the ACTUAL first-parent order of gen3/int-wave1: the W13 merge, the W15 merge, then the integration
  commit that bound W13's residual_ties (5277e85e4). Those three are the only first-parent commits that change any of
  the structures above (INFERRED from the package's commit list and the session reports; the git test checks it per commit).
- Each step's record carries its predecessor's digest (sha256 of canonical JSON); the frozen digests were produced by
  `python -B -m tests.test_gpu_engine_gen3_int_wave1_manifest --print-digests` and accepted by name in the wave-1
  round-2 review (section 3), together with the frozen commits. That review accepted the actual three-step chain plus
  the reconstructed logical layouts as a pilot-wave exception (no re-cut). The W13 and W15 merges are INCOMPLETE
  historical steps, not executable closure points. The residual evidence it required (actual planner declarations per
  boundary, logical-complete identities, later commits through the candidate, the positional-consumer audit) is in
  tests/test_gpu_engine_gen3_int_wave1_manifest_supplement.py, outside these frozen records.

Nothing in this file has been run by its author.

First execution (11 errors, one message "expected one saved-bank mapping in _complete_key, found 2"): the reader had
counted the one-bank validator input inside _complete_key (the re-validation of saved_residual_ties) as a second key
mapping. complete_key_layout now models both kinds and still refuses a duplicated key mapping (CompleteKeyReaderTests).
The repaired reader has not been run either.
"""
import ast
from fractions import Fraction
import functools
import hashlib
import importlib.util
import json
import os
import re
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _path in (str(ROOT), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)
from types import SimpleNamespace

# Read only the frozen declarations. Importing the W13 runtime harness would require NumPy.
w13 = SimpleNamespace(**{
    node.targets[0].id: ast.literal_eval(node.value)
    for node in ast.parse((HERE / 'test_gpu_engine_gen3_w13.py').read_text()).body
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    and node.targets[0].id in {'PRE_W13_BATTLE_STATE', 'PREDECESSOR_STREAM_FIELDS', 'PRE_W13_MOVE_TABLE'}
})
from gpu_engine import finite_law  # noqa: E402  (pure Python: no JAX)

HAS_JAX = bool(importlib.util.find_spec('jax'))
DIGEST_COMMAND = 'python -B -m tests.test_gpu_engine_gen3_int_wave1_manifest --print-digests'

STATE = 'gpu_engine/state.py'
TRANSITION = 'gpu_engine/transition.py'
FINITE_LAW = 'gpu_engine/finite_law.py'
STORAGE = 'gpu_engine/finite_gameplay_comparison.py'
BATON = 'gpu_engine/engine_baton_pass_callbacks.py'
CONDITIONED = 'gpu_engine/conditioned_future.py'
ORDINARY = 'gpu_engine/ordinary_law.py'
PLANNER = 'gpu_engine/chance_consumers.py'
PLANNER_D = 'gpu_engine/phase_d_chance.py'
RANDOM_POWER = 'gpu_engine/random_power.py'
RESIDUAL_VOLATILES = 'gpu_engine/residual_volatiles.py'


# ---------------------------------------------------------------------------------------------------------------------
# Reading the structures from source text (the working tree, or `git show <rev>:<path>` for the per-commit check).

class LayoutError(ValueError):
    pass


SAFE_BUILTINS = {'frozenset': frozenset, 'tuple': tuple, 'list': list, 'set': set, 'dict': dict, 'range': range,
                 'enumerate': enumerate, 'len': len, 'zip': zip, 'sorted': sorted, 'str': str, 'int': int}


def module_constants(text, extra=None):
    """Top-level `NAME = expr` (and `A, B = expr`) values of a module's source, evaluated in order with restricted
    builtins and no imports; a statement that needs anything else (an import, a function defined in the module) is
    skipped. Nothing is imported, so no JAX module is loaded."""
    scope = {'__builtins__': SAFE_BUILTINS, **(extra or {})}
    out = {}
    for node in ast.parse(text).body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if not (isinstance(target, ast.Name)
                or (isinstance(target, ast.Tuple) and all(isinstance(t, ast.Name) for t in target.elts))):
            continue
        try:
            value = eval(compile(ast.Expression(body=node.value), '<constant>', 'eval'), scope)  # noqa: S307
        except Exception:  # noqa: BLE001 (a statement outside the restricted scope is simply not a constant here)
            continue
        if isinstance(target, ast.Name):
            pairs = [(target.id, value)]
        elif (isinstance(target, ast.Tuple) and all(isinstance(t, ast.Name) for t in target.elts)
              and isinstance(value, tuple) and len(value) == len(target.elts)):
            pairs = [(t.id, v) for t, v in zip(target.elts, value)]
        else:
            continue
        for name, item in pairs:
            scope[name] = item
            out[name] = item
    return out


def class_fields(text, name):
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.ClassDef) and node.name == name:
            return tuple(s.target.id for s in node.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name))
    raise LayoutError(f'class {name} not found')


def top_level(text, kind, name):
    for node in ast.parse(text).body:
        if kind is ast.FunctionDef and isinstance(node, ast.FunctionDef) and node.name == name:
            return node
        if (kind is ast.Assign and isinstance(node, ast.Assign) and len(node.targets) == 1
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id == name):
            return node.value
    raise LayoutError(f'top-level {name} not found')


def storage_layout(text):
    """(the oldest accepted storage field set, the names each later generation adds, oldest first), from STATE_SCHEMAS
    (newest first, finite_gameplay_comparison.py). Each generation must strictly extend the one before it."""
    schemas = module_constants(text).get('STATE_SCHEMAS')
    if not isinstance(schemas, tuple) or not schemas:
        raise LayoutError('STATE_SCHEMAS not found')
    oldest_first = list(reversed(schemas))
    generations = []
    for older, newer in zip(oldest_first, oldest_first[1:]):
        if not older < newer:
            raise LayoutError('a storage generation does not strictly extend its predecessor')
        generations.append('+'.join(sorted(newer - older)))
    return frozenset(oldest_first[0]), tuple(generations)


def _saved_keyed_dict(node):
    """A dict display whose every key is a SAVED_* module constant (e.g. {SAVED_BLOCK: saved_block, ...})."""
    return (isinstance(node, ast.Dict) and bool(node.keys)
            and all(isinstance(k, ast.Name) and k.id.startswith('SAVED_') for k in node.keys))


def complete_key_layout(text):
    """conditioned_future._complete_key: (positional parameters, keyword-only parameters, saved banks keyed in order).

    The body holds TWO kinds of SAVED_*-keyed dict display, and only one of them is the key composition:
    - the saved-bank KEY MAPPING, exactly one, whose keys in order are the banks joined into the suspended key
      (conditioned_future.py, the "saved" entry passed to mapping._flat); and
    - zero or more VALIDATOR INPUTS: a one-bank dict passed as the sole argument to a _saved_* validator, because those
      validators take a data mapping (e.g. _saved_residual_ties({SAVED_RESIDUAL_TIES: saved_residual_ties}), added with
      the W13 binding's keyword-only argument and re-validated inside _complete_key). A validator input is not a second
      key composition; it must name exactly one bank, and that bank must be one the key mapping keys.
    Anything else (a second key mapping, a multi-bank or unkeyed validator input, a bank keyed twice) is refused, so a
    duplicated mapping is never accepted."""
    function = top_level(text, ast.FunctionDef, '_complete_key')
    positional = tuple(a.arg for a in (*function.args.posonlyargs, *function.args.args))
    keyword_only = tuple(a.arg for a in function.args.kwonlyargs)
    constants = module_constants(text)
    validator_inputs = {}
    for node in ast.walk(function):
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id.startswith('_saved_')
                and len(node.args) == 1 and not node.keywords and _saved_keyed_dict(node.args[0])):
            validator_inputs[id(node.args[0])] = (node.func.id, node.args[0])
    for validator, node in validator_inputs.values():
        if len(node.keys) != 1:
            raise LayoutError(f'the {validator} input in _complete_key names {len(node.keys)} banks, not one')
    banks = [node for node in ast.walk(function) if _saved_keyed_dict(node) and id(node) not in validator_inputs]
    if len(banks) != 1:
        raise LayoutError(f'expected one saved-bank key mapping in _complete_key (besides {len(validator_inputs)} '
                          f'validator input(s)), found {len(banks)}')
    keyed = tuple(k.id for k in banks[0].keys)
    if len(set(keyed)) != len(keyed):
        raise LayoutError(f'the saved-bank key mapping in _complete_key keys a bank twice: {keyed!r}')
    for validator, node in validator_inputs.values():
        if node.keys[0].id not in keyed:
            raise LayoutError(f'{validator} validates {node.keys[0].id}, which the saved-bank key mapping does not key')
    return positional, keyword_only, tuple(constants[name] for name in keyed)


def planner_layout(text):
    """A chance planner's (random_power readers as 'family.field:kind:argument', residual_ties kinds as 'kind:column',
    the residual_ties columns kept as a named whole-root refusal)."""
    constants = module_constants(text, {'Observation': finite_law.Observation,
                                        'PSYWAVE_MODULUS': finite_law.PSYWAVE_MODULUS})
    readers = []
    for element in top_level(text, ast.Assign, '_RANDOM_POWER_READERS').elts:
        family, field = (c.value for c in element.elts[0].elts)
        observation = constants[element.elts[1].id]
        readers.append(f'{family}.{field}:{observation.kind}:{observation.argument}')
    kinds = tuple(f'{kind}:{column}' for kind, column in constants['RESIDUAL_TIES_KINDS'])
    refused = tuple(str(c) for c in sorted(constants['RESIDUAL_TIES_NATIVE_ORDER_COLUMNS']))
    return tuple(readers), kinds, refused


EXTRACT = {
    'battle_state': lambda read: class_fields(read(STATE), 'BattleState'),
    'chance_inputs': lambda read: class_fields(read(TRANSITION), 'ChanceInputs'),
    'move_table': lambda read: class_fields(read(TRANSITION), 'MoveTable'),
    'coordinates': lambda read: tuple(f'{n}:{b}' for n, b in module_constants(read(FINITE_LAW))['COORDINATES']),
    'suspension_fields': lambda read: tuple(module_constants(read(BATON))['SUSPENSION_FIELDS']),
    'storage_generations': lambda read: storage_layout(read(STORAGE))[1],
    'key_banks': lambda read: complete_key_layout(read(CONDITIONED))[2],
    'complete_key_kwonly': lambda read: complete_key_layout(read(CONDITIONED))[1],
    'jax_only_chance': lambda read: tuple(module_constants(read(ORDINARY))['JAX_ONLY_CHANCE']),
    'random_power_readers': lambda read: planner_layout(read(PLANNER))[0],
    'residual_tie_kinds': lambda read: planner_layout(read(PLANNER))[1],
    'residual_ties_refused_columns': lambda read: planner_layout(read(PLANNER))[2],
    # Invariants of the wave (never in a delta): the native wire and the ordinary six-field request are not widened.
    'complete_key_positional': lambda read: complete_key_layout(read(CONDITIONED))[0],
    'capsule_fields': lambda read: tuple(module_constants(read(CONDITIONED))['CAPSULE_FIELDS']),
    'native_step_chance': lambda read: tuple(module_constants(read(ORDINARY))['NATIVE_STEP_CHANCE']),
}
STRUCTURES = tuple(EXTRACT)
INVARIANT = ('complete_key_positional', 'capsule_fields', 'native_step_chance')
PLANNER_STRUCTURES = ('random_power_readers', 'residual_tie_kinds', 'residual_ties_refused_columns')
# The per-commit git check covers every structure except the planners' (their pre-integration source shape is not
# known to this author; see the manifest, "What this does not cover").
GIT_STRUCTURES = tuple(s for s in STRUCTURES if s not in PLANNER_STRUCTURES)


def read_tree(path):
    return (ROOT / path).read_text(encoding='utf-8')


def extract(read, structures=STRUCTURES, *, tolerant=False):
    cache = {}

    def cached(path):
        if path not in cache:
            cache[path] = read(path)
        return cache[path]
    out = {}
    for name in structures:
        try:
            out[name] = tuple(EXTRACT[name](cached))
        except (LayoutError, LookupError, SyntaxError, subprocess.CalledProcessError, AttributeError, TypeError):
            if not tolerant:
                raise
            out[name] = None
    return out


def current_layout():
    return extract(read_tree)


# Gen 3 wave 2 (VERDICT-W05-DESIGN section 2 (b)): the live-tree checks of this file verify the UNCHANGED PREFIX through
# K (WAVE1_PREFIX_END below), not the whole tree. Names appended after K (the W05 step) and the immobility after that
# boundary are established by tests/test_gpu_engine_gen3_int_wave2_manifest.py. Neither function enters a digest body.
def prefix_layout(current, final=None):
    """The wave-1 part of a live layout. Each appendable structure must BEGIN with exactly its wave-1 composition (`final`,
    by default the forward composition of the declared deltas) and is cut to that length; an invariant must be equal
    whole. An edit inside the prefix raises LayoutError (it is never cut away)."""
    final = forward(BASE, ORDER, DELTAS)[-1] if final is None else final
    out = {}
    for key in STRUCTURES:
        present, want = tuple(current[key]), tuple(final[key])
        if (present != want) if key in INVARIANT else (present[:len(want)] != want):
            raise LayoutError(f'{key}: the tree does not keep the wave-1 composition {want!r} as its prefix')
        out[key] = present[:len(want)]
    return out


def wave1_layout():
    """The live tree's unchanged prefix through K: prefix_layout(current_layout())."""
    return prefix_layout(current_layout())


# ---------------------------------------------------------------------------------------------------------------------
# The frozen base and the declared deltas.

# The wave's base (the first parent of the W13 merge): W03b's amended interfaces. The field orders are the frozen
# literals another session wrote from the tree (tests/test_gpu_engine_gen3_w13.py PRE_W13_BATTLE_STATE, 82 names;
# PRE_W13_MOVE_TABLE, 37 names; PREDECESSOR_STREAM_FIELDS, 9 names, the predecessor stream reference's fields); the rest
# is restated here independently of the current tree.
BASE_COORDINATES = tuple(
    [f'draws.{s}.{c}:{b}' for s in range(2) for c, b in enumerate((2, 100, 100, 100, 16, 16, 100, 4, 8, 2, 2, 2))]
    + [f'{field}.{s}:{b}' for field, b in (('phazing', 60), ('secondary', 100), ('sleep_talk', 60), ('entry_ties', 2))
       for s in range(2)]
    + ['initial_tie:2']
    + [f'effect.{s}.{c}:{b}' for s in range(2) for c, b in enumerate((16, 16, 4, 2))]
    + [f'effect.{s}.4:2' for s in range(2)]
    + [f'shed_skin.{s}:100' for s in range(2)]
    + [f'random_power.{s}:30300' for s in range(2)])
BASE = {
    'battle_state': tuple(w13.PRE_W13_BATTLE_STATE),
    'chance_inputs': tuple(w13.PREDECESSOR_STREAM_FIELDS),
    'move_table': tuple(w13.PRE_W13_MOVE_TABLE),
    'coordinates': BASE_COORDINATES,
    'suspension_fields': ('turn', 'pending_residual', 'baton_pass', 'forced_switch', 'queued_actor', 'queued_actions',
                          'queued_stall', 'residual_draws', 'phazing_draws', 'secondary_draws', 'sleep_talk_draws',
                          'replacement_count', 'keys', 'effect_draws', 'shed_skin_draws', 'queued_switch_target',
                          'queued_run_switch', 'random_power_draws'),
    'storage_generations': ('transform_hidden_power+transform_moves+transform_pp+transform_species+transform_stats+transformed',
                            'shed_skin_draws',
                            'attract_source+queued_run_switch+queued_switch_target',
                            'light_screen_counter+mist_counter+reflect_counter+safeguard_counter',
                            'random_power_draws'),
    'key_banks': ('effect_draws', 'shed_skin_draws', 'random_power_draws'),
    'complete_key_kwonly': (),
    'jax_only_chance': ('effect', 'shed_skin', 'random_power'),
    'random_power_readers': ('formula_moves.psywave:modulo:101',),
    'residual_tie_kinds': (),
    'residual_ties_refused_columns': (),
    'complete_key_positional': ('physical', 'capsule', 'saved_block', 'saved_cure', 'saved_random_power'),
    'capsule_fields': ('pending_residual', 'forced_switch', 'baton_pass', 'queued_actor', 'queued_actions',
                       'queued_stall', 'residual_draws', 'phazing_draws', 'secondary_draws', 'sleep_talk_draws',
                       'replacement_count', 'turn', 'keys'),
    'native_step_chance': ('draws', 'phazing', 'secondary', 'sleep_talk', 'entry_ties', 'initial_tie'),
}

# Declared deltas, appends only, one per actual first-parent integration step that changes a structure.
DELTAS = {
    # 2effffe5c, "Merge gen3/wave-W13 (M09b: Curse, Nightmare, Ingrain)": W13's appended field, stream and table row.
    'W13': {
        'battle_state': ('residual_tie_draws',),
        'chance_inputs': ('residual_ties',),
        'move_table': ('residual_volatiles',),
    },
    # 4bda9fbbb, "Merge W15": the MoveTable row (appended after W13's) and the three new readers of W03b's random_power.
    'W15': {
        'move_table': ('random_power',),
        'random_power_readers': ('random_power.magnitude:modulo:100', 'random_power.present:modulo:10',
                                 'random_power.tri_attack:modulo:3'),
    },
    # 5277e85e4, "Integrate Wave-1 chance streams, mirrors, ..." (subject abbreviated): W13's binding.
    'W13-binding': {
        'coordinates': tuple(f'residual_ties.{c}:2' for c in range(8)),
        'suspension_fields': ('residual_tie_draws',),
        'storage_generations': ('residual_tie_draws',),
        'key_banks': ('residual_tie_draws',),
        'complete_key_kwonly': ('saved_residual_ties',),
        'jax_only_chance': ('residual_ties',),
        'residual_tie_kinds': ('ingrain:0', 'nightmare:1', 'curse:2'),
        'residual_ties_refused_columns': ('1', '2'),
    },
}
ORDER = ('W13', 'W15', 'W13-binding')                 # the ACTUAL first-parent order
LOGICAL_ORDER = ('W13', 'W13-binding', 'W15')         # the frozen allocation's order with W13 complete before W15
STEP_COMMITS = {
    'base': '2effffe5cd99ba4044d620488d910ceb45c6f0b4^1',
    'W13': '2effffe5cd99ba4044d620488d910ceb45c6f0b4',
    'W15': '4bda9fbbb7507555d3c64f54840c79109b1d0c87',
    'W13-binding': '5277e85e4780e087e54e31def975906c67a36fe3',
}
# The package's first-parent commit list of gen3/int-wave1 through the reviewed head, in order.
FIRST_PARENT_ORDER = (
    '2effffe5cd99ba4044d620488d910ceb45c6f0b4', '4bda9fbbb7507555d3c64f54840c79109b1d0c87',
    '5277e85e4780e087e54e31def975906c67a36fe3', '05aeeff47ff1f7fbca96fe33e4cc69be1931baee',
    '7d00aaaf38fb8735333dc0de463ec5a7e1007897', 'b6be25e933f4b079972025b52033d3f2d8e65614',
    'd8f7df7d0093391fa725c1cea570a30bc087c50d', '844af0da33dce03fe9188469ba198dca58ae6b08',
    '20f664e683338bf145df240dbb6df06f7775f0f6', '57b7f0f18a11b57047cd49a441421a10a4819ec7',
    'fdd738cba108dc447f805c627ae748b9e710d8a8', '4a18aec9e89744d7e6c0a49c1344dc9d5bd619d4',
    'eddbfb4585d077f0ad41acfb0d1432f6cbaa54f4')
REVIEWED_HEAD = FIRST_PARENT_ORDER[-1]

# The frozen per-step digests (step_records below), produced by DIGEST_COMMAND on unmodified source and accepted by name
# in the wave-1 round-2 review (section 3, FROZEN_STEP_DIGESTS). Never produced inside an assertion.
FROZEN_STEP_DIGESTS = {
    'base': '0d9dba4f119669d88db47b40aa2a352afbdf26efec1f00790b843a42b9c9892b',
    'W13': 'bf3dd3d791a66363497adfcae5f4afa58f7952a9324f039ff8a0e6a6d84f0d4e',
    'W15': '0c9deada74dba8060b04a73683e1ec4ef9c3fda3350ef088656a50495ef63502',
    'W13-binding': 'c44060ee51e3e26a1da1c3f9af5e4d765dafa85161ab5a1bff945a0f56e4dee3',
}
# `git rev-parse 2effffe5c^1 2effffe5c^2 4bda9fbbb^2` (the integration base and the two standalone batch heads that were
# merged), accepted by name in the wave-1 round-2 review (section 3, FROZEN_COMMITS).
FROZEN_COMMITS = {
    'base': 'a9d9c3e766ba2421c2d8dbb122357cc9b3ab19ea',
    'W13 head': '6bb2b6777c4807e61815b3af45d3da95e5e5f226',
    'W15 head': '186e709476d4e9124964676e91696cd1dd42ef8b',
}
FROZEN_COMMIT_REVS = {'base': '2effffe5cd99ba4044d620488d910ceb45c6f0b4^1',
                      'W13 head': '2effffe5cd99ba4044d620488d910ceb45c6f0b4^2',
                      'W15 head': '4bda9fbbb7507555d3c64f54840c79109b1d0c87^2'}
# Gen 3 wave 2: K, the wave-1 closure commit (VERDICT-W05-DESIGN line 3), where this wave's unchanged prefix ends. The
# supplement checks every first-parent commit from the W13 binding through K; the wave-2 manifest takes over after K.
WAVE1_PREFIX_END = 'a99c37495ed8df401b11d1c0c3711fcbe4a6b1fc'


# ---------------------------------------------------------------------------------------------------------------------
# The checker: one function accepts the real chain and rejects reversed orders and dropped edits.

class DeltaRefused(ValueError):
    pass


def apply_delta(layout, step, delta):
    out = dict(layout)
    for key, names in delta.items():
        names = tuple(names)
        if key not in layout or key in INVARIANT:
            raise DeltaRefused(f'{step}: {key} is not an appendable structure')
        if not names or len(set(names)) != len(names) or set(names) & set(layout[key]):
            raise DeltaRefused(f'{step}: {key} append {names!r} is empty or repeats a name')
        out[key] = tuple(layout[key]) + names
    return out


def revert_delta(layout, step, delta):
    """Latest-first: a step's names must be the TAIL of each structure it appended to."""
    out = dict(layout)
    for key, names in delta.items():
        names = tuple(names)
        present = tuple(layout.get(key) or ())
        if key not in layout or not names or len(present) < len(names) or present[len(present) - len(names):] != names:
            raise DeltaRefused(f'{step}: {key} does not end with {names!r}')
        out[key] = present[:len(present) - len(names)]
    return out


def forward(base, order, deltas):
    layouts = [dict(base)]
    for step in order:
        layouts.append(apply_delta(layouts[-1], step, deltas[step]))
    return layouts


def latest_first(current, order, deltas):
    """[base, after step 1, ...], reconstructed from the current layout by removing the steps latest first."""
    layouts = [dict(current)]
    for step in reversed(order):
        layouts.append(revert_delta(layouts[-1], step, deltas[step]))
    return layouts[::-1]


def layout_diff(a, b):
    return sorted(k for k in set(a) | set(b) if tuple(a.get(k) or ()) != tuple(b.get(k) or ()))


def chain_problems(base, current, order, deltas):
    problems = []
    try:
        built = forward(base, order, deltas)
    except DeltaRefused as error:
        problems.append(f'forward refused: {error}')
        built = None
    try:
        rebuilt = latest_first(current, order, deltas)
    except DeltaRefused as error:
        problems.append(f'latest-first refused: {error}')
        rebuilt = None
    if built is not None and built[-1] != current:
        problems.append(f'forward composition differs from the tree in {layout_diff(built[-1], current)}')
    if rebuilt is not None and rebuilt[0] != base:
        problems.append(f'latest-first reconstruction differs from the frozen base in {layout_diff(rebuilt[0], base)}')
    if built is not None and rebuilt is not None and not problems:
        for step, a, b in zip(('base', *order), built, rebuilt):
            if a != b:
                problems.append(f'{step}: forward and latest-first layouts differ in {layout_diff(a, b)}')
    return problems


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


@functools.lru_cache(maxsize=None)
def _cells(bound, observations):
    return len(finite_law.partition(bound, observations))


def partition_summary(layout):
    """The per-step planner partition: for random_power, the cell count of every reader's observation and of all of them
    together (finite_law.partition over the coordinate's bound); for each residual_ties column, 'absent' (no coordinate),
    'refused' (a named whole-root refusal), or the cell count of its declared ('identity') or inactive (no) observation."""
    bounds = dict(entry.rsplit(':', 1) for entry in layout['coordinates'])
    power = None
    if 'random_power.0' in bounds:
        bound = int(bounds['random_power.0'])
        readers = []
        for entry in layout['random_power_readers']:
            name, kind, argument = entry.split(':')
            readers.append((name, finite_law.Observation(kind, int(argument))))
        power = {'all': _cells(bound, tuple(o for _, o in readers))}
        power.update({name: _cells(bound, (o,)) for name, o in readers})
    columns = {entry.split(':')[1] for entry in layout['residual_tie_kinds']}
    refused = set(layout['residual_ties_refused_columns'])
    ties = {}
    for column in range(8):
        name, key = f'residual_ties.{column}', str(column)
        if name not in bounds:
            ties[key] = 'absent'
        elif key in refused:
            ties[key] = 'refused'
        elif key in columns:
            ties[key] = _cells(int(bounds[name]), (finite_law.Observation('identity'),))
        else:
            ties[key] = _cells(int(bounds[name]), ())
    return {'random_power': power, 'residual_ties': ties}


def conditioned_identity(layout):
    return {'positional': list(layout['complete_key_positional']), 'keyword_only': list(layout['complete_key_kwonly']),
            'saved_banks': list(layout['key_banks']), 'capsule_fields': list(layout['capsule_fields'])}


def step_records(base=BASE, order=ORDER, deltas=DELTAS):
    records, previous = [], None
    for step, layout in zip(('base', *order), forward(base, order, deltas)):
        body = {'step': step, 'commit': STEP_COMMITS.get(step), 'predecessor': previous,
                'layout': {k: list(v) for k, v in layout.items()}, 'partitions': partition_summary(layout),
                'conditioned_identity': conditioned_identity(layout)}
        previous = digest(body)
        records.append({**body, 'digest': previous})
    return records


def link_problems(records):
    problems = []
    for i, record in enumerate(records):
        body = {k: v for k, v in record.items() if k != 'digest'}
        if digest(body) != record['digest']:
            problems.append(f'{record["step"]}: digest does not match its body')
        expected = None if i == 0 else records[i - 1]['digest']
        if record['predecessor'] != expected:
            problems.append(f'{record["step"]}: predecessor digest is not the previous step\'s digest')
    return problems


def storage_complete(layout, oldest):
    names = set(oldest)
    for generation in layout['storage_generations']:
        names |= set(generation.split('+'))
    return names == set(layout['battle_state'])


def accepted_storage_sets(text):
    oldest, generations = storage_layout(text)
    sets, names = [frozenset(oldest)], set(oldest)
    for generation in generations:
        names |= set(generation.split('+'))
        sets.append(frozenset(names))
    return sets


# Refusal codes per step: added, retired (named codes that leave the tree), renamed (old, new) with no alias.
REFUSALS = {
    'W13': {'add': ('RESIDUAL_TIES_COORDINATE_UNREGISTERED', 'SAVED_RESIDUAL_TIES_UNBOUND'), 'retire': (), 'rename': ()},
    'W15': {'add': (), 'retire': (),
            'rename': (('SAVED_RANDOM_POWER_QUEUED_PSYWAVE', 'SAVED_RANDOM_POWER_QUEUED_MOVE'),)},
    'W13-binding': {'add': ('RESIDUAL_TIES_NATIVE_ORDER_UNSUPPORTED', 'SAVED_RESIDUAL_TIES_NATIVE_ORDER_UNSUPPORTED',
                            'ORDINARY_NATIVE_RESIDUAL_TIES_CONSUMER', 'MISSING_SAVED_RESIDUAL_TIES_BLOCK',
                            'INVALID_SAVED_RESIDUAL_TIES_BLOCK', 'RESIDUAL_TIES_STREAM_ABSENT'),
                    'retire': ('RESIDUAL_TIES_COORDINATE_UNREGISTERED', 'SAVED_RESIDUAL_TIES_UNBOUND'), 'rename': ()},
}
# Every exact code in the tree containing one of these must be declared live above (the wave's new stream, and the
# queued-reader refusal W15 renamed).
WAVE_CODE_FAMILIES = ('RESIDUAL_TIES', 'RANDOM_POWER_QUEUED')


@functools.lru_cache(maxsize=None)
def tree_codes():
    """Every exact upper-case string constant in gpu_engine/*.py (AST; comments and longer docstrings do not count) and
    every quoted upper-case string in gpu_engine/*.cjs."""
    codes = set()
    for path in sorted((ROOT / 'gpu_engine').glob('*.py')):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if isinstance(node, ast.Constant) and type(node.value) is str and re.fullmatch(r'[A-Z][A-Z0-9_]{3,}', node.value):
                codes.add(node.value)
    for path in sorted((ROOT / 'gpu_engine').glob('*.cjs')):
        codes.update(re.findall(r"""['"]([A-Z][A-Z0-9_]{3,})['"]""", path.read_text(encoding='utf-8')))
    return frozenset(codes)


def live_codes_by_step(order, refusals):
    """[(step, codes added by the wave and live after it, codes retired or renamed away so far)], plus problems."""
    live, gone, out, problems = set(), set(), [], []
    for step in order:
        rules = refusals[step]
        for code in rules['add']:
            if code in live or code in gone:
                problems.append(f'{step}: {code} added twice or re-added after retirement')
            live.add(code)
        for code in rules['retire']:
            if code not in live:
                problems.append(f'{step}: {code} retired before it was added in this wave')
            live.discard(code)
            gone.add(code)
        for old, new in rules['rename']:
            if old in live or new in live or new in gone:
                problems.append(f'{step}: rename {old} -> {new} collides')
            gone.add(old)
            live.add(new)
        out.append((step, frozenset(live), frozenset(gone)))
    return out, problems


def reconciliation_problems(order, refusals, codes):
    steps, problems = live_codes_by_step(order, refusals)
    live, gone = (steps[-1][1], steps[-1][2]) if steps else (frozenset(), frozenset())
    problems += [f'{c} is live by the declaration but absent from the tree' for c in sorted(live - codes)]
    problems += [f'{c} is retired by the declaration but still in the tree' for c in sorted(gone & codes)]
    family = {c for c in codes if any(word in c for word in WAVE_CODE_FAMILIES)}
    problems += [f'{c} is in the tree but no step declares it' for c in sorted(family - live)]
    return problems


# ---------------------------------------------------------------------------------------------------------------------
# Tests (pure Python unless marked).

class FrozenAllocationTests(unittest.TestCase):
    """Wave plan v3.1 section 4, wave 1, against the tree."""

    def test_wave1_rows(self):
        layout = current_layout()
        self.assertEqual(layout['chance_inputs'].index('random_power'), 8)          # existing CI 8 (W03b)
        self.assertEqual(layout['chance_inputs'].index('residual_ties'), 9)         # W13, CI 9
        self.assertEqual(layout['battle_state'].index('random_power_draws'), 81)
        self.assertEqual(layout['battle_state'].index('residual_tie_draws'), 82)    # W13, BS 82
        transition = module_constants(read_tree(TRANSITION))
        self.assertEqual((transition['RESIDUAL_TIES_SALT'], transition['RESIDUAL_TIES_COLUMNS'],
                          transition['RESIDUAL_TIES_BOUND']), (3872983, 8, 2))
        # W13's three readers, unchanged; wave 7 (W10) adds Taunt on the reserved column 4 by a later rebinding (X12).
        self.assertEqual(transition['RESIDUAL_TIE_COLUMN'], {'ingrain': 0, 'nightmare': 1, 'curse': 2, 'taunt': 4})
        power = module_constants(read_tree(RANDOM_POWER))
        self.assertEqual((power['RANDOM_POWER_SALT'], power['RANDOM_POWER_BOUND']), (2828427, 30300))
        self.assertEqual(30300 % 100 + 30300 % 10 + 30300 % 101 + 30300 % 3, 0)   # every W15 / W03b modulus divides it
        state = module_constants(read_tree(STATE))
        bits = module_constants(read_tree(RESIDUAL_VOLATILES), {'ROOTED': state['ROOTED']})
        self.assertEqual((state['ROOTED'], bits['NIGHTMARE'], bits['CURSED']), (1 << 3, 1 << 18, 1 << 19))
        self.assertEqual(bits['BATON_COPY'], (1 << 3) | (1 << 19))                 # Baton copies 3, 19, never 18
        self.assertEqual(bits['FAINT_CLEAR'], (1 << 3) | (1 << 18) | (1 << 19))    # faint clears 3, 18, 19
        # The frozen columns 0-2 are W13's readers; 3-7 are reserved (inactive in the planners, see the partitions).
        self.assertEqual(layout['residual_tie_kinds'], ('ingrain:0', 'nightmare:1', 'curse:2'))

    def test_both_planners_hold_the_same_structures(self):
        self.assertEqual(planner_layout(read_tree(PLANNER)), planner_layout(read_tree(PLANNER_D)))


def _key_source(*body):
    return '\n'.join(('SAVED_A = "a_draws"', 'SAVED_B = "b_draws"',
                      'def _complete_key(physical, capsule, saved_a, *, saved_b):', *('    ' + line for line in body), ''))


class CompleteKeyReaderTests(unittest.TestCase):
    """The _complete_key reader: one saved-bank key mapping plus one-bank validator inputs is what the tree holds
    (conditioned_future.py: the re-validation of saved_residual_ties, then the "saved" mapping); a duplicated key mapping
    or any other SAVED_*-keyed dict is refused, never accepted."""

    def test_the_tree(self):
        # Gen 3 wave 2: the tree keeps the wave-1 composition as its unchanged prefix through K (positional parameters
        # whole; keyword-only parameters and keyed banks as a prefix); what follows them is the wave-2 manifest's.
        composed = forward(BASE, ORDER, DELTAS)[-1]
        positional, keyword_only, banks = complete_key_layout(read_tree(CONDITIONED))
        self.assertEqual(positional, composed['complete_key_positional'])
        self.assertEqual(keyword_only[:len(composed['complete_key_kwonly'])], composed['complete_key_kwonly'])
        self.assertEqual(banks[:len(composed['key_banks'])], composed['key_banks'])

    def test_one_mapping_and_a_validator_input(self):
        text = _key_source('saved_b = _saved_b({SAVED_B: saved_b})',
                           'return f({"capsule": capsule, "saved": {SAVED_A: saved_a, SAVED_B: saved_b}})')
        self.assertEqual(complete_key_layout(text),
                         (('physical', 'capsule', 'saved_a'), ('saved_b',), ('a_draws', 'b_draws')))
        no_validator = _key_source('return f({"capsule": capsule, "saved": {SAVED_A: saved_a, SAVED_B: saved_b}})')
        self.assertEqual(complete_key_layout(no_validator)[2], ('a_draws', 'b_draws'))

    def test_a_duplicate_or_unexplained_saved_dict_is_refused(self):
        mapping = 'return f({"capsule": capsule, "saved": {SAVED_A: saved_a, SAVED_B: saved_b}})'
        cases = {
            'a duplicated key mapping': (
                'g({"saved": {SAVED_A: saved_a, SAVED_B: saved_b}})', mapping),
            'a one-bank dict not passed to a _saved_ validator': ('h({SAVED_B: saved_b})', mapping),
            'a multi-bank validator input': ('_saved_b({SAVED_A: saved_a, SAVED_B: saved_b})', mapping),
            'a validated bank the mapping does not key': (
                'saved_b = _saved_b({SAVED_B: saved_b})', 'return f({"saved": {SAVED_A: saved_a}})'),
            'a bank keyed twice': ('return f({"saved": {SAVED_A: saved_a, SAVED_A: saved_b}})',),
            'no key mapping': ('saved_b = _saved_b({SAVED_B: saved_b})', 'return f(saved_a, saved_b)'),
        }
        for name, body in cases.items():
            with self.subTest(case=name), self.assertRaises(LayoutError):
                complete_key_layout(_key_source(*body))


class ChainTests(unittest.TestCase):
    """Forward composition, latest-first reconstruction and the negatives, all through chain_problems."""

    def test_base_literals_are_self_consistent(self):
        self.assertEqual(len(BASE['battle_state']), 82)
        self.assertEqual(len(BASE['chance_inputs']), 9)
        self.assertEqual(len(BASE['move_table']), 37)
        self.assertEqual(BASE['battle_state'][-1], 'random_power_draws')
        self.assertEqual(BASE['chance_inputs'][-1], 'random_power')
        self.assertEqual(BASE['move_table'][-1], 'side_conditions')
        oldest = storage_layout(read_tree(STORAGE))[0]
        self.assertEqual(set(BASE['battle_state'][:len(oldest)]), set(oldest))
        self.assertTrue(storage_complete(BASE, oldest))
        self.assertEqual(set(BASE), set(STRUCTURES))

    def test_the_actual_chain_composes_and_reconstructs_latest_first(self):
        current = wave1_layout()
        self.assertEqual(chain_problems(BASE, current, ORDER, DELTAS), [])
        rebuilt = latest_first(current, ORDER, DELTAS)
        # The W13-only layout (after the W13 merge, before W15) and the base, reconstructed from the merged tree.
        w13_only = rebuilt[1]
        self.assertEqual(w13_only['move_table'], (*w13.PRE_W13_MOVE_TABLE, 'residual_volatiles'))
        self.assertEqual(w13_only['battle_state'], (*w13.PRE_W13_BATTLE_STATE, 'residual_tie_draws'))
        self.assertEqual(w13_only['chance_inputs'], (*w13.PREDECESSOR_STREAM_FIELDS, 'residual_ties'))
        self.assertEqual(rebuilt[0], BASE)

    def test_the_logical_order_reaches_the_same_tree(self):
        """W13 complete (merge + binding) then W15: the frozen allocation's order. W15 and the binding touch disjoint
        structures, so both orders reach the tree; positions of every W13 name are the same in both."""
        current = wave1_layout()
        self.assertEqual(chain_problems(BASE, current, LOGICAL_ORDER, DELTAS), [])

    def test_reversed_orders_are_rejected(self):
        """Every order that puts W15's MoveTable row before W13's is rejected by the layout checker itself."""
        current = wave1_layout()
        for order in (tuple(reversed(ORDER)), ('W15', 'W13', 'W13-binding'), ('W15', 'W13-binding', 'W13')):
            with self.subTest(order=order):
                self.assertNotEqual(chain_problems(BASE, current, order, DELTAS), [])

    def test_commuted_disjoint_steps_are_told_apart_only_by_the_step_digests(self):
        """W13-binding touches no structure W13 or W15 touches, so moving it earlier reaches the same tree and the layout
        checker cannot see it. The intermediate step digests differ, so the frozen digests (and the per-commit git test)
        are what pin the ACTUAL order."""
        current = wave1_layout()
        commuted = ('W13-binding', 'W13', 'W15')
        self.assertEqual(chain_problems(BASE, current, commuted, DELTAS), [])
        actual = [r['digest'] for r in step_records()]
        moved = [r['digest'] for r in step_records(order=commuted)]
        self.assertNotEqual(actual[1:], moved[1:])

    def test_every_dropped_edit_is_rejected(self):
        current = wave1_layout()
        cases = 0
        for step in ORDER:
            for key, names in DELTAS[step].items():
                for drop in [None, *range(len(names))]:     # the whole edit, then each single name of it
                    kept = tuple(n for i, n in enumerate(names) if drop is not None and i != drop)
                    delta = {k: v for k, v in DELTAS[step].items() if k != key}
                    if kept:
                        delta[key] = kept
                    deltas = {**DELTAS, step: delta}
                    order = ORDER if delta else tuple(s for s in ORDER if s != step)
                    with self.subTest(step=step, key=key, drop=drop):
                        self.assertNotEqual(chain_problems(BASE, current, order, deltas), [])
                    cases += 1
        self.assertGreater(cases, len(ORDER))
        for step in ORDER:      # a whole step dropped
            with self.subTest(dropped_step=step):
                self.assertNotEqual(chain_problems(BASE, current, tuple(s for s in ORDER if s != step), DELTAS), [])

    def test_an_undeclared_change_in_the_tree_is_rejected(self):
        current = wave1_layout()
        for key in STRUCTURES:
            mutated = dict(current)
            mutated[key] = tuple(current[key]) + ('an_undeclared_append',)
            with self.subTest(key=key):
                self.assertNotEqual(chain_problems(BASE, mutated, ORDER, DELTAS), [])
        swapped = dict(current)
        swapped['battle_state'] = (*current['battle_state'][:-2], current['battle_state'][-1], current['battle_state'][-2])
        self.assertNotEqual(chain_problems(BASE, swapped, ORDER, DELTAS), [])

    def test_invariants_are_never_in_a_delta(self):
        for step, delta in DELTAS.items():
            self.assertEqual(set(delta) & set(INVARIANT), set(), step)
            with self.subTest(step=step), self.assertRaises(DeltaRefused):
                apply_delta(BASE, step, {**delta, 'capsule_fields': ('residual_tie_draws',)})

    def test_dropping_a_sibling_regenerates_positions(self):
        """Wave plan v3.1 section 5: dropping a sibling is a mechanical regeneration. Without W15, W13's positions are
        unchanged; without W13, W15's MoveTable row moves to index 37 (W13's slot)."""
        without_w15 = forward(BASE, ('W13', 'W13-binding'), DELTAS)[-1]
        current = wave1_layout()
        for key in ('battle_state', 'chance_inputs'):
            self.assertEqual(without_w15[key], current[key])
        self.assertEqual(without_w15['move_table'].index('residual_volatiles'), 37)
        without_w13 = forward(BASE, ('W15',), DELTAS)[-1]
        self.assertEqual(without_w13['move_table'].index('random_power'), 37)
        self.assertEqual(current['move_table'].index('random_power'), 38)


class PredecessorDigestTests(unittest.TestCase):
    def test_consecutive_predecessor_digests_link(self):
        records = step_records()
        self.assertEqual([r['step'] for r in records], ['base', *ORDER])
        self.assertEqual(link_problems(records), [])
        self.assertIsNone(records[0]['predecessor'])
        self.assertEqual(len({r['digest'] for r in records}), len(records))
        self.assertEqual(records[-1]['layout'], {k: list(v) for k, v in wave1_layout().items()})

    def test_a_broken_link_or_edited_record_is_rejected(self):
        records = step_records()
        relinked = [dict(r) for r in records]
        relinked[2]['predecessor'] = records[0]['digest']
        self.assertNotEqual(link_problems(relinked), [])
        edited = [dict(r) for r in records]
        edited[1]['layout'] = {**edited[1]['layout'], 'move_table': edited[1]['layout']['move_table'][:-1]}
        self.assertNotEqual(link_problems(edited), [])
        swapped = [records[0], records[2], records[1], records[3]]
        self.assertNotEqual(link_problems(swapped), [])

    def test_reversed_order_digests_differ(self):
        self.assertNotEqual(step_records(order=LOGICAL_ORDER)[-1]['digest'], step_records()[-1]['digest'])

    def test_frozen_step_digests(self):
        """REFERENCE NEEDED until the reviewer accepts the values printed by DIGEST_COMMAND on unmodified source."""
        missing = [step for step, value in FROZEN_STEP_DIGESTS.items() if value is None]
        if missing:
            self.fail(f'REFERENCE NEEDED: {DIGEST_COMMAND} (steps {missing})')
        self.assertEqual({r['step']: r['digest'] for r in step_records()}, FROZEN_STEP_DIGESTS)


EXPECTED_PARTITIONS = {
    'base': {'random_power': {'all': 101, 'formula_moves.psywave': 101},
             'residual_ties': {str(c): 'absent' for c in range(8)}},
    'W15': {'random_power': {'all': 30300, 'formula_moves.psywave': 101, 'random_power.magnitude': 100,
                             'random_power.present': 10, 'random_power.tri_attack': 3},
            'residual_ties': {str(c): 'absent' for c in range(8)}},
    'W13-binding': {'random_power': {'all': 30300, 'formula_moves.psywave': 101, 'random_power.magnitude': 100,
                                     'random_power.present': 10, 'random_power.tri_attack': 3},
                    'residual_ties': {'0': 2, '1': 'refused', '2': 'refused', **{str(c): 1 for c in range(3, 8)}}},
}
EXPECTED_PARTITIONS['W13'] = EXPECTED_PARTITIONS['base']

EXPECTED_IDENTITIES = {
    'base': ((), ('effect_draws', 'shed_skin_draws', 'random_power_draws')),
    'W13': ((), ('effect_draws', 'shed_skin_draws', 'random_power_draws')),
    'W15': ((), ('effect_draws', 'shed_skin_draws', 'random_power_draws')),
    'W13-binding': (('saved_residual_ties',), ('effect_draws', 'shed_skin_draws', 'random_power_draws',
                                               'residual_tie_draws')),
}


class PerStepPlannerAndIdentityTests(unittest.TestCase):
    def test_planner_partitions_per_step(self):
        for record in step_records():
            with self.subTest(step=record['step']):
                self.assertEqual(record['partitions'], EXPECTED_PARTITIONS[record['step']])

    def test_each_step_refines_its_predecessor_with_equal_masses(self):
        layouts = dict(zip(('base', *ORDER), forward(BASE, ORDER, DELTAS)))
        for earlier, later in zip(('base', *ORDER), ORDER):
            old = [finite_law.Observation(e.split(':')[1], int(e.split(':')[2])) for e in layouts[earlier]['random_power_readers']]
            new = [finite_law.Observation(e.split(':')[1], int(e.split(':')[2])) for e in layouts[later]['random_power_readers']]
            with self.subTest(step=later):
                self.assertTrue(set(old) <= set(new))
                cells = finite_law.partition(30300, tuple(new))
                self.assertEqual(sum(c.mass for c in cells), 1)
                self.assertEqual({c.mass for c in cells}, {Fraction(1, len(cells))})
                for cell in cells:     # every later cell lies inside one earlier cell
                    self.assertEqual(len({tuple(o.value(v) for o in old) for v in cell.members}), 1)

    def test_conditioned_identities_per_step(self):
        for record in step_records():
            identity = record['conditioned_identity']
            with self.subTest(step=record['step']):
                self.assertEqual((tuple(identity['keyword_only']), tuple(identity['saved_banks'])),
                                 EXPECTED_IDENTITIES[record['step']])
                self.assertEqual(tuple(identity['positional']), BASE['complete_key_positional'])
                self.assertEqual(tuple(identity['capsule_fields']), BASE['capsule_fields'])   # Rust v1 wire unchanged
                for bank in identity['saved_banks']:
                    self.assertIn(bank, record['layout']['battle_state'])

    def test_each_step_binds_or_refuses_every_new_saved_bank_and_stream(self):
        """At every step a new saved leaf is in the conditioned key or its unbound refusal is live, and a new stream
        has registered coordinates or its unregistered refusal is live (W13's own codes, retired by the binding)."""
        live = dict((step, codes) for step, codes, _ in live_codes_by_step(ORDER, REFUSALS)[0])
        for record in step_records()[1:]:
            step, layout = record['step'], record['layout']
            with self.subTest(step=step):
                if 'residual_tie_draws' in layout['battle_state']:
                    self.assertTrue('residual_tie_draws' in layout['key_banks']
                                    or 'SAVED_RESIDUAL_TIES_UNBOUND' in live[step])
                if 'residual_ties' in layout['chance_inputs']:
                    self.assertTrue(any(c.startswith('residual_ties.') for c in layout['coordinates'])
                                    or 'RESIDUAL_TIES_COORDINATE_UNREGISTERED' in live[step])


class RefusalReconciliationTests(unittest.TestCase):
    def test_declared_codes_reconcile_with_the_tree(self):
        self.assertEqual(reconciliation_problems(ORDER, REFUSALS, tree_codes()), [])

    def test_reversed_order_and_dropped_retirements_are_rejected(self):
        codes = tree_codes()
        self.assertNotEqual(reconciliation_problems(tuple(reversed(ORDER)), REFUSALS, codes), [])
        for code in REFUSALS['W13-binding']['retire']:
            dropped = {**REFUSALS, 'W13-binding': {**REFUSALS['W13-binding'],
                                                   'retire': tuple(c for c in REFUSALS['W13-binding']['retire'] if c != code)}}
            with self.subTest(dropped_retirement=code):
                self.assertNotEqual(reconciliation_problems(ORDER, dropped, codes), [])
        for code in REFUSALS['W13-binding']['add']:
            dropped = {**REFUSALS, 'W13-binding': {**REFUSALS['W13-binding'],
                                                   'add': tuple(c for c in REFUSALS['W13-binding']['add'] if c != code)}}
            with self.subTest(dropped_addition=code):
                self.assertNotEqual(reconciliation_problems(ORDER, dropped, codes), [])
        no_rename = {**REFUSALS, 'W15': {**REFUSALS['W15'], 'rename': ()}}
        self.assertNotEqual(reconciliation_problems(ORDER, no_rename, codes | {'SAVED_RANDOM_POWER_QUEUED_PSYWAVE'}), [])
        self.assertNotEqual(reconciliation_problems(ORDER, REFUSALS, codes | {'SAVED_RESIDUAL_TIES_UNBOUND'}), [])

    def test_ported_fragment_retirements(self):
        def fragment(name):
            return json.loads((ROOT / 'gpu_engine' / 'ported' / name).read_text(encoding='utf-8'))
        m09b, m11c, b00 = fragment('m09b.json'), fragment('m11c.json'), fragment('b00_baseline.json')
        self.assertEqual((m09b['batch'], m09b['retires'], m09b['conditional']), ('W13', ['B00:curse'], []))
        self.assertIn('curse', {e.get('id') for e in b00['conditional'] if e.get('kind') == 'move'})
        self.assertEqual((m11c['batch'], m11c['retires']), ('W15', []))
        self.assertEqual({e['id'] for e in m11c['conditional']}, {'magnitude', 'present', 'triattack'})
        retired = [r for path in sorted((ROOT / 'gpu_engine' / 'ported').glob('*.json'))
                   for r in json.loads(path.read_text(encoding='utf-8')).get('retires', [])]
        self.assertEqual(retired.count('B00:curse'), 1)
        # W15's conditionals stood until I4: W21's own fragment (i4.json) retires each exactly once.
        self.assertEqual(sorted(r for r in retired if r.startswith('W15:')),
                         ['W15:magnitude', 'W15:present', 'W15:triattack'])
        self.assertEqual([r for r in fragment('i4.json')['retires'] if r.startswith('W15:')],
                         ['W15:magnitude', 'W15:present', 'W15:triattack'])


class IntermediateLayoutTests(unittest.TestCase):
    """The complete intermediate layouts of the frozen allocation (base; W13 complete; W13 + W15 = the tree)."""

    def test_each_logical_layout_is_complete_and_round_trips_as_json(self):
        oldest = storage_layout(read_tree(STORAGE))[0]
        accepted = accepted_storage_sets(read_tree(STORAGE))
        for step, layout in zip(('base', *LOGICAL_ORDER), forward(BASE, LOGICAL_ORDER, DELTAS)):
            with self.subTest(step=step):
                if step != 'W13':      # the merge alone predates its storage generation; see the manifest's FINDING
                    self.assertTrue(storage_complete(layout, oldest))
                    self.assertIn(frozenset(layout['battle_state']), accepted)
                    for bank in layout['key_banks']:
                        self.assertIn(bank, layout['suspension_fields'])
                decoded = {k: tuple(v) for k, v in json.loads(canonical({k: list(v) for k, v in layout.items()})).items()}
                self.assertEqual(decoded, layout)

    def test_partial_or_misplaced_layouts_are_not_accepted_storage(self):
        """Dropping one leaf from a complete wave layout is accepted only when it yields exactly the previous storage
        generation; the wave's leaf on any generation older than the wave's base is never accepted."""
        accepted = accepted_storage_sets(read_tree(STORAGE))
        wave_leaves = set(DELTAS['W13']['battle_state'])
        complete = [frozenset(layout['battle_state']) for layout in (BASE, wave1_layout())]
        # Gen 3 wave 2: the wave's two generations are located by the base's own generation count (the unchanged
        # prefix through K), not as the newest two; later generations are the wave-2 manifest's.
        start = len(BASE['storage_generations'])
        self.assertEqual(accepted[start:start + 2], complete)
        for fields in complete:
            previous = accepted[accepted.index(fields) - 1]
            for name in sorted(fields):
                with self.subTest(fields=len(fields), dropped=name):
                    self.assertEqual(fields - {name} in accepted, fields - {name} == previous)
        for older in accepted[:start]:
            for leaf in wave_leaves:
                with self.subTest(older=len(older), leaf=leaf):
                    self.assertNotIn(older | {leaf}, accepted)


@unittest.skipUnless(HAS_JAX, 'requires JAX (finite_gameplay_comparison.decode_state)')
class IntermediateLayoutDecodeTests(unittest.TestCase):
    """Each distinct complete intermediate storage layout decodes, and the decoded root round-trips through the current
    layout; partial, misplaced and malformed layouts refuse."""

    def arrays(self):
        import numpy as np
        from gpu_engine.state import empty_state
        return {k: np.asarray(v) for k, v in empty_state(1, seed=7)._asdict().items()}

    @staticmethod
    def packet(arrays, fields):
        return ({k: arrays[k].tolist() for k in fields},
                {k: {'shape': list(arrays[k].shape[1:]), 'dtype': str(arrays[k].dtype)} for k in fields})

    def test_decode_and_round_trip(self):
        import numpy as np
        from gpu_engine import finite_gameplay_comparison as g
        from gpu_engine.state import BattleState
        arrays = self.arrays()
        distinct = []
        for layout in forward(BASE, LOGICAL_ORDER, DELTAS):
            fields = frozenset(layout['battle_state'])
            if fields not in distinct:
                distinct.append(fields)
        self.assertEqual([len(f) for f in distinct], [82, 83])     # W15 adds no leaf
        for fields in distinct:
            with self.subTest(fields=len(fields)):
                self.assertIn(fields, g.STATE_SCHEMAS)
                # W17: a layout without party_order decodes only with its complete installation histories (here: a scaffold).
                state = g.decode_state(*self.packet(arrays, fields), installations=g.FRESH_CONSTRUCTION)
                for name in BattleState._fields:          # stored leaves verbatim, the rest at their neutral value
                    np.testing.assert_array_equal(np.asarray(getattr(state, name)), arrays[name])
                again = {name: np.asarray(getattr(state, name)) for name in BattleState._fields}
                restored = g.decode_state(*self.packet(again, BattleState._fields))
                for name in BattleState._fields:
                    np.testing.assert_array_equal(np.asarray(getattr(restored, name)), again[name])

    def test_partial_misplaced_and_malformed_refuse(self):
        import numpy as np
        from gpu_engine import finite_gameplay_comparison as g
        arrays = self.arrays()
        # Gen 3 wave 2: the wave's complete layout is the tree's unchanged prefix through K (83 fields), and "older"
        # means the generations before the wave's base; the newer W05 generation is the wave-2 manifest's.
        current = frozenset(wave1_layout()['battle_state'])
        bad = [current - {'random_power_draws'},                                   # partial current layout
               frozenset(BASE['battle_state']) - {'mist_counter'} | {'residual_tie_draws'}]
        bad += [older | {'residual_tie_draws'} for older in accepted_storage_sets(read_tree(STORAGE))[:len(BASE['storage_generations'])]]
        for fields in bad:
            with self.subTest(fields=sorted(current ^ fields)), self.assertRaises(ValueError):
                g.decode_state(*self.packet(arrays, fields))
        packet, layout = self.packet(arrays, current)
        packet['residual_tie_draws'] = np.zeros((1, 7), np.int32).tolist()
        with self.assertRaises(ValueError):
            g.decode_state(packet, layout)


def _git(*args):
    return subprocess.run(['git', *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout


def _has_history():
    try:
        _git('rev-parse', '--verify', '--quiet', REVIEWED_HEAD + '^{commit}')
        _git('rev-parse', '--verify', '--quiet', STEP_COMMITS['base'] + '^{commit}')
        return True
    except (OSError, subprocess.CalledProcessError):
        return False


# Set to 1 on any run that is meant as evidence (the closure run): GitHistoryTests then FAIL, instead of skipping, when
# the history is missing (e.g. a source archive that is not a repository).
REQUIRE_GIT_HISTORY_ENV = 'POKEZERO_REQUIRE_GIT_HISTORY'


def git_history_gate(has_history, environ):
    """None when the history is there; otherwise 'fail' if REQUIRE_GIT_HISTORY_ENV is exactly '1', else 'skip'."""
    if has_history:
        return None
    return 'fail' if environ.get(REQUIRE_GIT_HISTORY_ENV) == '1' else 'skip'


class GitHistoryGateTests(unittest.TestCase):
    def test_missing_history_fails_when_required_and_skips_otherwise(self):
        self.assertIsNone(git_history_gate(True, {}))
        self.assertIsNone(git_history_gate(True, {REQUIRE_GIT_HISTORY_ENV: '1'}))
        self.assertEqual(git_history_gate(False, {REQUIRE_GIT_HISTORY_ENV: '1'}), 'fail')
        for environ in ({}, {REQUIRE_GIT_HISTORY_ENV: '0'}, {REQUIRE_GIT_HISTORY_ENV: ''}):
            with self.subTest(environ=environ):
                self.assertEqual(git_history_gate(False, environ), 'skip')


class GitHistoryTests(unittest.TestCase):
    """Needs an actual repository with the branch history. A skip here is NOT evidence: the closure run must not skip,
    and sets POKEZERO_REQUIRE_GIT_HISTORY=1 so that missing history FAILS these tests instead."""

    def setUp(self):
        gate = git_history_gate(_has_history(), os.environ)
        if gate == 'fail':
            self.fail(f'GIT HISTORY REQUIRED and missing ({REQUIRE_GIT_HISTORY_ENV}=1): {REVIEWED_HEAD} or '
                      f'{STEP_COMMITS["base"]} does not resolve here')
        if gate == 'skip':
            self.skipTest(f'GIT HISTORY REQUIRED (a skip is not evidence; {REQUIRE_GIT_HISTORY_ENV}=1 makes it a failure)')

    def test_actual_first_parent_order(self):
        listed = _git('rev-list', '--first-parent', '--reverse', f'{STEP_COMMITS["base"]}..{REVIEWED_HEAD}').split()
        self.assertEqual(tuple(listed), FIRST_PARENT_ORDER)

    def test_each_step_commit_has_exactly_the_declared_layout(self):
        """Consecutive integrated commits: the layout read from each step's commit equals the forward composition of
        the declared deltas up to that step, and every later first-parent commit through the reviewed head changes no
        structure (so the reviewed head's layout is the last step's)."""
        expected = dict(zip(('base', *ORDER), forward(BASE, ORDER, DELTAS)))
        for step, rev in STEP_COMMITS.items():
            got = extract(lambda path, rev=rev: _git('show', f'{rev}:{path}'), GIT_STRUCTURES, tolerant=True)
            want = {k: expected[step][k] for k in GIT_STRUCTURES}
            with self.subTest(step=step, commit=rev):
                self.assertEqual(got, want)        # an unreadable structure is None and fails here
        last = expected[ORDER[-1]]
        for rev in FIRST_PARENT_ORDER[FIRST_PARENT_ORDER.index(STEP_COMMITS[ORDER[-1]]) + 1:]:
            got = extract(lambda path, rev=rev: _git('show', f'{rev}:{path}'), GIT_STRUCTURES, tolerant=True)
            with self.subTest(later_commit=rev):
                self.assertEqual(got, {k: last[k] for k in GIT_STRUCTURES})

    def test_frozen_commits(self):
        """REFERENCE NEEDED until the reviewer accepts the integration base and the two merged standalone heads."""
        missing = [name for name, value in FROZEN_COMMITS.items() if value is None]
        if missing:
            self.fail('REFERENCE NEEDED: git rev-parse ' + ' '.join(FROZEN_COMMIT_REVS[n] for n in FROZEN_COMMITS)
                      + f' (missing {missing})')
        for name, rev in FROZEN_COMMIT_REVS.items():
            self.assertEqual(_git('rev-parse', rev).strip(), FROZEN_COMMITS[name])


def print_digests():
    records = step_records()
    print(json.dumps({r['step']: r['digest'] for r in records}, indent=1))


if __name__ == '__main__':
    if '--print-digests' in sys.argv:
        print_digests()
    else:
        unittest.main()
