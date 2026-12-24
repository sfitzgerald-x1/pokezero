"""Gen 3 wave-2 integration manifest: the K -> W05 (multi-hit) step (VERDICT-W05-DESIGN section 2 (b)).

The wave-1 manifest (tests/test_gpu_engine_gen3_int_wave1_manifest.py) and its supplement keep their frozen steps, literal
digests, historical [82,83] decode case and planner-boundary evidence; their live-tree / history checks verify the
UNCHANGED PREFIX through K (a99c37495e, the wave-1 closure commit). This module independently establishes the ONE new
boundary after K and the immobility after it:

- the K -> W05 step: the frozen W05 layout delta (ChanceInputs 11 fields, `multihit` at 10; BattleState 84, `multihit_draws`
  at 83; MoveTable 39 `multihit`, 40 `held_extra`; forty finite-law coordinates `multihit.{seat}.{column}`, seat-major,
  after the eight `residual_ties.*`, bounds 8 | 16x8 | 100x3 | 60x4 | 4x4; Baton SUSPENSION_FIELDS ends with
  `multihit_draws`; storage generation `multihit_draws`; `_complete_key(..., *, saved_residual_ties, saved_multihit)`;
  JAX_ONLY_CHANCE gains `multihit`; NATIVE_STEP_CHANCE stays six; both planners declare the forty coordinates), each
  structure read from the live tree AND from K's tree in Git history, with the wave-1 manifest's own readers;
- forward composition and latest-first (reverse) restoration of K from the live tree;
- the exact first-parent boundary (the structural commit is the first-parent child of K and the ONLY first-parent commit
  after K at which any structure changes) and post-boundary immobility;
- planner mirror / partition identity (count masses 3/8, 3/8, 1/8, 1/8; the column roles);
- the positional consumers the wave-1 supplement tabulates, now at width 11, with K's width 10 as a historical case;
- refusal reconciliation (which named refusals exist at K, which at W05; none silently dropped; no retired queued-Psywave
  code and no provisional MULTIHIT_COORDINATE_UNDECLARED);
- the [83,84] storage decode (current packet; K's complete 83-field generation; a malformed current packet is refused and
  never decoded as historical);
- negative mutations of every checker (planted edits of the text or table each check reads);
- the W05 enrolment controls of ruling Q10 (35 -> 38 domain/kernel, 98 -> 101 frame witness) that FAIL until the
  reviewer-gated pin step installs the enrolment (see W05EnrolmentTests / W05EnrolmentGateTests).

Expectations are restated from the ruling (VERDICT-W05-DESIGN) and the frozen layout, never computed from the
implementation under test. Values that only the structural commit or a run can produce are in ONE placeholder block
below; every test that needs one FAILS while it is None. Git-history tests follow the wave-1 convention exactly: they SKIP
without history unless POKEZERO_REQUIRE_GIT_HISTORY=1, which makes missing history a FAILURE (the closure run sets it).

Nothing in this file has been run by its author.
"""
import ast
from contextlib import contextmanager
from fractions import Fraction
import functools
import itertools
import json
import os
import re
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for _path in (str(ROOT), str(HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)
# Modules only (never TestCase classes), so the wave-1 tests are not re-collected here.
import test_gpu_engine_gen3_int_wave1_manifest as manifest  # noqa: E402
import test_gpu_engine_gen3_int_wave1_manifest_supplement as supplement  # noqa: E402
from gpu_engine import finite_law  # noqa: E402  (pure Python: no JAX)
from tests import _source_pins as pins  # noqa: E402  (stdlib only)

LayoutError = manifest.LayoutError
DeltaRefused = manifest.DeltaRefused
DIGEST_COMMAND = 'python -B -m tests.test_gpu_engine_gen3_int_wave2_manifest --print-digests'
PRINT_BOUNDARIES_COMMAND = 'python -B -m tests.test_gpu_engine_gen3_int_wave2_manifest --print-planner-boundaries'

# =====================================================================================================================
# PLACEHOLDERS. Installed at the reviewer-gated pin step, never computed or guessed here. Every test that needs one
# FAILS with a message naming it while it is None (inside the Git-history class, the wave-1 convention applies first:
# without history the test skips, and POKEZERO_REQUIRE_GIT_HISTORY=1 turns that skip into a failure).
W05_STRUCTURAL_COMMIT = 'b62fafc0af91738de42a6b07f8a7d99b796a8085'  # the ONE structural merge commit (first parent K), accepted by name at review
FROZEN_W2_STEP_DIGESTS = {'K': '1cedb77748bee0de21300c5c930f6c6fec4d88758db0e1cc00166863cc8fdacb', 'W05': 'e9df1b247108c685637a8538bb57b7e4bb1af38fae7e4e5beaf8e3e5d934361e'}  # installed at the pin step: DIGEST_COMMAND output on unmodified source, accepted by name
W2_PLANNER_BOUNDARY_DIGEST = 'd2484ee11e10d82fd739adf4ee80a8dc5aa91933c8034a39e66ae6d062dcd1c6'  # installed at the pin step: PRINT_BOUNDARIES_COMMAND output (needs Git history), accepted by name
# =====================================================================================================================

# Known commits (not placeholders). K: VERDICT-W05-DESIGN line 3. The provisional W05 commit is the structural merge's
# SECOND parent (the task's commit shape); only its abbreviation is known to this author, so it is checked as a prefix.
K_COMMIT = 'a99c37495ed8df401b11d1c0c3711fcbe4a6b1fc'
W05_PROVISIONAL_PREFIX = '10f7d38567'
CANDIDATE_ENV = 'POKEZERO_WAVE2_CANDIDATE'


def candidate_rev(environ=None):
    environ = os.environ if environ is None else environ
    return environ.get(CANDIDATE_ENV) or 'HEAD'


PLANNER, PLANNER_D = manifest.PLANNER, manifest.PLANNER_D
MULTIHIT = 'gpu_engine/multihit.py'

# ---------------------------------------------------------------------------------------------------------------------
# The frozen W05 layout, restated from the ruling (VERDICT-W05-DESIGN Q1, Q2, Q3, Q4, Q7) and the task's frozen layout.

RULING_MULTIHIT_BOUNDS = (8,) + (16,) * 8 + (100,) * 3 + (60,) * 4 + (4,) * 4      # `8 | 16x8 | 100x3 | 60x4 | 4x4`
RULING_MULTIHIT_SALT = 2645751
RULING_MULTIHIT_WIDTH = 20
RULING_COUNT_MASSES = {2: Fraction(3, 8), 3: Fraction(3, 8), 4: Fraction(1, 8), 5: Fraction(1, 8)}   # 2-5 hits
# Ruling Q2 column roles: 0 count; 1-8 hits 3-6 crit/damage (W17 activates Beat Up hit 6); 9-10 later Triple Kick accuracy;
# 11 Twineedle's second secondary; 12-15 contact; 16-19 Effect Spore duration.
RULING_ROLL_COLUMNS = {3: (1, 2), 4: (3, 4), 5: (5, 6), 6: (7, 8)}
RULING_COLUMNS = {'count': (0,), 'roll': (1, 2, 3, 4, 5, 6, 7, 8), 'accuracy': (9, 10), 'secondary': (11,),
                  'contact': (12, 13, 14, 15), 'sleep': (16, 17, 18, 19)}
RULING_MULTIHIT_COORDINATES = tuple(f'multihit.{s}.{c}:{b}' for s in range(2) for c, b in enumerate(RULING_MULTIHIT_BOUNDS))
W05_CHANCE_WIDTH = 11          # ChanceInputs fields after W05
K_CHANCE_WIDTH = 10            # ChanceInputs fields at K (historical)

# The planner structure wave 2 adds to the wave-1 structures: the forty coordinates each planner declares
# (chance_consumers.MULTIHIT_COORDINATES; () when the constant is absent, as at K).
W2_EXTRA_STRUCTURES = ('planner_multihit_coordinates',)
W2_STRUCTURES = (*manifest.STRUCTURES, *W2_EXTRA_STRUCTURES)

# K's layout: the wave-1 composition through the W13 binding (the wave-1 supplement checks, with history, that no
# first-parent commit from the binding through K moves it), plus no planner multihit declaration.
K_LAYOUT = {**manifest.forward(manifest.BASE, manifest.ORDER, manifest.DELTAS)[-1], 'planner_multihit_coordinates': ()}
W2_BASE = {**manifest.BASE, 'planner_multihit_coordinates': ()}

# The one declared delta of the wave-2 step, appends only (the wave-1 checker's rules).
W05_DELTA = {
    'battle_state': ('multihit_draws',),                 # BS 83
    'chance_inputs': ('multihit',),                      # CI 10, [B,2,20] int32
    'move_table': ('multihit', 'held_extra'),            # MT 39, 40 (held_extra: the static table, ruling Q1)
    'coordinates': RULING_MULTIHIT_COORDINATES,          # forty, after residual_ties.*
    'suspension_fields': ('multihit_draws',),            # ruling Q4
    'storage_generations': ('multihit_draws',),          # ruling Q7 generation identifier
    'key_banks': ('multihit_draws',),                    # ruling Q3 SAVED_MULTIHIT
    'complete_key_kwonly': ('saved_multihit',),          # ruling Q3, after saved_residual_ties
    'jax_only_chance': ('multihit',),                    # NATIVE_STEP_CHANCE stays six (an invariant)
    'planner_multihit_coordinates': RULING_MULTIHIT_COORDINATES,   # both planners (mirror checked separately)
}
W2_ORDER = ('W05',)
W2_DELTAS = {'W05': W05_DELTA}
W05_LAYOUT = manifest.apply_delta(K_LAYOUT, 'W05', W05_DELTA)
W2_STEP_COMMITS = {'K': K_COMMIT, 'W05': W05_STRUCTURAL_COMMIT}
# The live finite-law coordinates through W05 (wave 3 appends after them).
W05_COORDINATES = tuple(finite_law.COORDINATES[:len(W05_LAYOUT['coordinates'])])

# W21 appends to the complete W17 layout. Bind the predecessor independently of the W05 prefix checks.
W17_LAYOUT_SHA256 = '0785fe3ca1d618786fa30a30103b8a51903f302873fe67ac3665cdf1d272d59b'
W21_HELD_BOUNDS = (100,) * 6 + (10,) * 9
W21_COORDINATES = ('quick_claw:5', *(f'held_extra.{s}.{c}:{b}' for s in range(2) for c, b in enumerate(W21_HELD_BOUNDS)))
W21_DELTA = {
    'battle_state': ('quick_claw_draw', 'held_extra_draws'),            # BS 111, 112
    'chance_inputs': ('quick_claw', 'held_extra'),                      # CI 14, 15
    'coordinates': W21_COORDINATES,                                     # thirty-one, after item_pick.*
    'suspension_fields': ('quick_claw_draw', 'held_extra_draws'),
    'storage_generations': ('held_extra_draws+quick_claw_draw',),       # one generation, both leaves or none
    'key_banks': ('quick_claw_draw', 'held_extra_draws'),
    'complete_key_kwonly': ('saved_quick_claw', 'saved_held_extra'),
    'jax_only_chance': ('quick_claw', 'held_extra'),                    # NATIVE_STEP_CHANCE stays six
}


W18_COORDINATES = tuple(f'crit_third.{s}.{h}:3' for s in range(2) for h in range(1, 7))
W18_DELTA = {
    'battle_state': ('crit_third_draws',),
    'chance_inputs': ('crit_third',),
    'coordinates': W18_COORDINATES,
    'suspension_fields': ('crit_third_draws',),
    'storage_generations': ('crit_third_draws',),
    'key_banks': ('crit_third_draws',),
    'complete_key_kwonly': ('saved_crit_third',),
    'jax_only_chance': ('crit_third',),
}


W24_DELTA = {
    'battle_state': ('last_item',),
    'storage_generations': ('last_item',),
    'complete_key_kwonly': ('last_item',),
}


W26_COORDINATES = tuple(f'conversion_type.{side}:12252240' for side in range(2))
W26_DELTA = {
    'battle_state': ('mimic_restore', 'pp_ups', 'last_used_move', 'last_used_type', 'conversion_type_draws'),
    'move_table': ('copy',),
    'chance_inputs': ('conversion_type',),
    'coordinates': W26_COORDINATES,
    'suspension_fields': ('conversion_type_draws',),
    'storage_generations': ('conversion_type_draws+last_used_move+last_used_type+mimic_restore+pp_ups',),
    'key_banks': ('conversion_type_draws',),
    'complete_key_kwonly': ('saved_conversion_type',),
    'jax_only_chance': ('conversion_type',),
}


W27_COORDINATES = tuple(f'bounce_accuracy.{side}:100' for side in range(2))
W27_DELTA = {
    'battle_state': ('bounce_accuracy_draws',),
    'move_table': ('reflect_steal',),
    'chance_inputs': ('bounce_accuracy',),
    'coordinates': W27_COORDINATES,
    'suspension_fields': ('bounce_accuracy_draws',),
    'storage_generations': ('bounce_accuracy_draws',),
    'key_banks': ('bounce_accuracy_draws',),
    'complete_key_kwonly': ('saved_bounce_accuracy',),
    'jax_only_chance': ('bounce_accuracy',),
}


W25_DELTA = {
    'battle_state': ('last_attacked_move', 'last_attacker', 'prev_attacked_move', 'prev_attacker',
                     'caller_pick_draws', 'metronome_draws'),
    'move_table': ('callers',),
    'chance_inputs': ('caller_pick', 'metronome'),
    'suspension_fields': ('caller_pick_draws', 'metronome_draws'),
    'storage_generations': ('caller_pick_draws+last_attacked_move+last_attacker+metronome_draws+prev_attacked_move+prev_attacker',),
    'jax_only_chance': ('caller_pick', 'metronome'),
}


def before_wave13(layout):
    return manifest.revert_delta(layout, 'W25', W25_DELTA)


def before_wave12(layout):
    return manifest.revert_delta(layout, 'W27', W27_DELTA)


def before_wave11(layout):
    return manifest.revert_delta(layout, 'W26', W26_DELTA)


def before_wave10(layout):
    return manifest.revert_delta(layout, 'W24', W24_DELTA)


def before_wave9(layout):
    return manifest.revert_delta(layout, 'W18', W18_DELTA)


def before_w21(layout):
    """The live layout with W21's exact delta undone; DeltaRefused when a structure does not end with it."""
    return manifest.revert_delta(layout, 'W21', W21_DELTA)

# ---------------------------------------------------------------------------------------------------------------------
# Readers (source text of the live tree, or `git show <rev>:<path>`; nothing imported, no JAX).


def _reads(read):
    cache = {}

    def cached(path):
        if path not in cache:
            cache[path] = read(path)
        return cache[path]
    return cached


def planner_constants(text):
    return manifest.module_constants(text, supplement.PLANNER_EXTRA)


def planner_multihit_coordinates(text):
    """A planner's MULTIHIT_COORDINATES as 'name:bound', () when not assigned; assigned but unreadable raises."""
    if 'MULTIHIT_COORDINATES' not in supplement._assigned_names(ast.parse(text)):
        return ()
    constants = planner_constants(text)
    if 'MULTIHIT_COORDINATES' not in constants:
        raise LayoutError('MULTIHIT_COORDINATES is assigned but is not a readable constant')
    return tuple(f'{name}:{bound}' for name, bound in constants['MULTIHIT_COORDINATES'])


W2_EXTRACT = {'planner_multihit_coordinates': lambda read: planner_multihit_coordinates(read(PLANNER))}
_READ_ERRORS = (LayoutError, LookupError, SyntaxError, subprocess.CalledProcessError, AttributeError, TypeError, ValueError)


def extract2(read, structures=W2_STRUCTURES, *, tolerant=False):
    read = _reads(read)
    out = manifest.extract(read, tuple(s for s in structures if s in manifest.EXTRACT), tolerant=tolerant)
    for name in structures:
        if name in W2_EXTRACT:
            try:
                out[name] = tuple(W2_EXTRACT[name](read))
            except _READ_ERRORS:
                if not tolerant:
                    raise
                out[name] = None
    return out


# The Rage / Leppa batch appended exactly these two MoveTable fields after W05 and before wave 3 (MT 41, 42;
# gpu_engine/ported/rage_leppa.json). W20 (Lansat, Starf) appended no field. The wave-3 manifest's base layout declares them.
POST_W2_MOVE_TABLE = ('power_markers', 'berries')


# After W05 (the Rage / Leppa batch, then Gen 3 waves 3-7) the live-tree checks of this file verify the UNCHANGED
# PREFIX through W05, as the wave-1 manifest's prefix_layout does through K. Neither function enters a digest body.
def prefix_layout2(layout):
    """The part of a later layout that W05 declared: each appendable structure must BEGIN with exactly W05_LAYOUT's and is
    cut to that length; an invariant must be equal whole. An edit inside the prefix raises LayoutError."""
    out = {}
    for key in W2_STRUCTURES:
        present, want = tuple(layout[key]), tuple(W05_LAYOUT[key])
        if (present != want) if key in manifest.INVARIANT else (present[:len(want)] != want):
            raise LayoutError(f'{key}: the tree does not keep the W05 layout {want!r} as its prefix')
        out[key] = present[:len(want)]
    return out


def current_layout2():
    """The live tree's unchanged prefix through W05."""
    return prefix_layout2(extract2(manifest.read_tree))


def _jsonable(value):
    if isinstance(value, finite_law.Observation):
        return f'{value.kind}:{value.argument}'
    if isinstance(value, dict):
        return [[_jsonable(k), _jsonable(v)] for k, v in sorted(value.items(), key=lambda kv: repr(kv[0]))]
    if isinstance(value, (tuple, list)):
        return [_jsonable(v) for v in value]
    if isinstance(value, (frozenset, set)):
        return sorted(_jsonable(v) for v in value)
    return value


def multihit_declaration(text):
    """Every top-level MULTIHIT_* constant of a planner and its multihit.* CONSUMERS entries (JSON-able); assigned but
    unreadable raises."""
    assigned = supplement._assigned_names(ast.parse(text))
    constants = planner_constants(text)
    names = sorted(n for n in assigned if n.startswith('MULTIHIT_'))
    unreadable = [n for n in names if n not in constants]
    if unreadable:
        raise LayoutError(f'{unreadable} assigned but not readable constants')
    consumers = {}
    if 'CONSUMERS' in assigned:
        if 'CONSUMERS' not in constants:
            raise LayoutError('CONSUMERS is assigned but is not a readable constant')
        consumers = {k: list(v) for k, v in constants['CONSUMERS'].items() if k.startswith('multihit.')}
    return {'constants': {n: _jsonable(constants[n]) for n in names}, 'consumers': consumers}


def mirror_problems(text_cc, text_pd):
    """The two planners must declare the same wave structures: the wave-1 declarations (supplement reader), the forty
    coordinates, every MULTIHIT_* constant and every multihit.* consumer entry."""
    problems = []
    try:
        a, b = supplement.planner_declaration(text_cc), supplement.planner_declaration(text_pd)
        if a != b:
            problems.append('the planners differ in their random_power / residual_ties declarations')
        if planner_multihit_coordinates(text_cc) != planner_multihit_coordinates(text_pd):
            problems.append('the planners declare different multihit coordinates')
        ma, mb = multihit_declaration(text_cc), multihit_declaration(text_pd)
        differing = sorted(k for k in set(ma['constants']) | set(mb['constants'])
                           if ma['constants'].get(k) != mb['constants'].get(k))
        if differing:
            problems.append(f'the planners differ in {differing}')
        if ma['consumers'] != mb['consumers']:
            problems.append('the planners differ in their multihit.* CONSUMERS entries')
    except _READ_ERRORS as error:
        problems.append(f'unreadable planner: {error}')
    return problems


def complete_key_default_problems(text):
    function = manifest.top_level(text, ast.FunctionDef, '_complete_key')
    if any(d is not None for d in function.args.kw_defaults):
        return ['_complete_key gives a keyword-only argument a default (ruling Q3: no default for either keyword)']
    return []


def w2_tree_problems(read, expected=None, *, after_w21=True):
    """Everything the K -> W05 step requires of one tree: its layout is exactly K + the W05 delta (forward and
    latest-first), the planners mirror, and _complete_key has no keyword default. `after_w21`: the tree also holds W21's
    declared delta (the live tree does; the W05 structural commit does not), which is undone first."""
    expected = W05_LAYOUT if expected is None else expected
    read = _reads(read)
    try:
        layout = extract2(read)
        layout = prefix_layout2(before_w21(before_wave9(before_wave10(before_wave11(before_wave12(before_wave13(layout)))))) if after_w21 else layout)
    except _READ_ERRORS as error:
        return [f'unreadable structure or changed W05 prefix: {error!r}']
    problems = []
    if layout != expected:
        problems.append(f'layout differs from the declared one in {manifest.layout_diff(layout, expected)}')
    problems += manifest.chain_problems(K_LAYOUT, layout, W2_ORDER, W2_DELTAS)
    problems += mirror_problems(read(PLANNER), read(PLANNER_D))
    try:
        problems += complete_key_default_problems(read(manifest.CONDITIONED))
    except _READ_ERRORS as error:
        problems.append(f'unreadable _complete_key: {error!r}')
    return problems


def mutated_reader(path, old, new, base=None):
    base = manifest.read_tree if base is None else base
    text = base(path)
    if text.count(old) != 1:
        raise AssertionError(f'planted mutation target not found exactly once in {path}: {old!r}')

    def read(p):
        return text.replace(old, new) if p == path else base(p)
    return read


# Planted mutations of the texts the checks read: each must make w2_tree_problems non-empty.
TEXT_MUTATIONS = (
    ('BattleState leaf renamed', manifest.STATE, '    multihit_draws: jax.Array', '    multihit_drawz: jax.Array'),
    ('ChanceInputs field renamed', manifest.TRANSITION, '    multihit: jax.Array | None = None',
     '    multihit_x: jax.Array | None = None'),
    ('MoveTable held_extra dropped', manifest.TRANSITION, '    held_extra: held_rules.HeldExtraTable | None = None\n', ''),
    ('a finite-law bound changed', manifest.FINITE_LAW,
     'MULTIHIT_BOUNDS = (8,) + (16,) * 8 + (100,) * 3 + (60,) * 4 + (4,) * 4',
     'MULTIHIT_BOUNDS = (8,) + (16,) * 8 + (100,) * 3 + (60,) * 3 + (61,) + (4,) * 4'),
    ('Baton suspension tail swapped', manifest.BATON,
     "'residual_tie_draws','multihit_draws','delayed_accuracy_draws','lock_fatigue_draws','item_pick_draws','quick_claw_draw','held_extra_draws','crit_third_draws','conversion_type_draws','bounce_accuracy_draws','caller_pick_draws','metronome_draws')",
     "'multihit_draws','residual_tie_draws','delayed_accuracy_draws','lock_fatigue_draws','item_pick_draws','quick_claw_draw','held_extra_draws','crit_third_draws','conversion_type_draws','bounce_accuracy_draws','caller_pick_draws','metronome_draws')"),
    ('storage generation merged', manifest.STORAGE, 'PRE_FUTURE_ATTACK_FIELDS, PRE_MULTIHIT_FIELDS,\n',
     'PRE_FUTURE_ATTACK_FIELDS,\n'),
    ('_complete_key keywords swapped', manifest.CONDITIONED,
     '*, saved_residual_ties, saved_multihit,\n                  saved_delayed_accuracy, saved_lock_fatigue, saved_item_pick, saved_quick_claw, saved_held_extra,\n                  saved_crit_third, last_item, saved_conversion_type, saved_bounce_accuracy)',
     '*, saved_multihit, saved_residual_ties,\n                  saved_delayed_accuracy, saved_lock_fatigue, saved_item_pick, saved_quick_claw, saved_held_extra,\n                  saved_crit_third, last_item, saved_conversion_type, saved_bounce_accuracy)'),
    ('_complete_key keyword defaulted', manifest.CONDITIONED,
     '*, saved_residual_ties, saved_multihit,\n                  saved_delayed_accuracy, saved_lock_fatigue, saved_item_pick, saved_quick_claw, saved_held_extra,\n                  saved_crit_third, last_item, saved_conversion_type, saved_bounce_accuracy)',
     '*, saved_residual_ties, saved_multihit=None,\n                  saved_delayed_accuracy, saved_lock_fatigue, saved_item_pick, saved_quick_claw, saved_held_extra,\n                  saved_crit_third, last_item, saved_conversion_type, saved_bounce_accuracy)'),
    ('saved mapping keys a bank twice', manifest.CONDITIONED, 'SAVED_MULTIHIT: saved_multihit,\n',
     'SAVED_RESIDUAL_TIES: saved_multihit,\n'),
    ('JAX-only multihit dropped', manifest.ORDINARY,
     "JAX_ONLY_CHANCE = ('effect','shed_skin','random_power','residual_ties','multihit','delayed_accuracy','lock_fatigue',\n    'item_pick','quick_claw','held_extra','crit_third','conversion_type','bounce_accuracy','caller_pick','metronome')",
     "JAX_ONLY_CHANCE = ('effect','shed_skin','random_power','residual_ties','delayed_accuracy','lock_fatigue',\n    'item_pick','quick_claw','held_extra','crit_third','conversion_type','bounce_accuracy','caller_pick','metronome')"),
    ('native step chance widened', manifest.ORDINARY,
     "NATIVE_STEP_CHANCE = ('draws','phazing','secondary','sleep_talk','entry_ties','initial_tie')",
     "NATIVE_STEP_CHANCE = ('draws','phazing','secondary','sleep_talk','entry_ties','initial_tie','multihit')"),
    ('planner bound changed', PLANNER, 'MULTIHIT_BOUNDS = (8,) + (16,) * 8 + (100,) * 3 + (60,) * 4 + (4,) * 4',
     'MULTIHIT_BOUNDS = (8,) + (16,) * 8 + (100,) * 3 + (60,) * 4 + (4,) * 3 + (5,)'),
    ('mirror planner bound changed', PLANNER_D, 'MULTIHIT_BOUNDS = (8,) + (16,) * 8 + (100,) * 3 + (60,) * 4 + (4,) * 4',
     'MULTIHIT_BOUNDS = (8,) + (16,) * 8 + (100,) * 3 + (60,) * 4 + (4,) * 3 + (5,)'),
    ('mirror planner hit 6 rolls reversed', PLANNER_D, '6: (7, 8)}', '6: (8, 7)}'),
)

# ---------------------------------------------------------------------------------------------------------------------
# Partition and column roles (ruling Q2).


def count_partition_problems(observations, hit_sample, bound):
    """The count column: HIT_SAMPLE's masses per count are the ruling's 3/8, 3/8, 1/8, 1/8, and the declared observations
    partition [0, bound) into cells that each lie inside ONE count with the same per-count masses (an exact partition or
    a finer one; never a cell straddling two counts)."""
    problems = []
    if len(hit_sample) != bound:
        return [f'HIT_SAMPLE has {len(hit_sample)} entries for a bound of {bound}']
    sample = {}
    for count in hit_sample:
        sample[count] = sample.get(count, Fraction()) + Fraction(1, bound)
    if sample != RULING_COUNT_MASSES:
        problems.append(f'HIT_SAMPLE masses {sample} are not the ruling\'s {RULING_COUNT_MASSES}')
    cells = finite_law.partition(bound, tuple(observations))
    if sum(c.mass for c in cells) != 1:
        problems.append('the count cells do not have unit mass')
    per_count = {}
    for cell in cells:
        counts = {hit_sample[v] for v in cell.members}
        if len(counts) != 1:
            problems.append(f'a count cell {cell.members} straddles hit counts {sorted(counts)}')
            continue
        count = counts.pop()
        per_count[count] = per_count.get(count, Fraction()) + cell.mass
    if not problems and per_count != RULING_COUNT_MASSES:
        problems.append(f'declared per-count masses {per_count} are not the ruling\'s')
    return problems


def column_role_problems(constants):
    """A planner's (or multihit.py's) column tables against the ruling's column roles; every column 0-19 once."""
    problems = []

    def values(table):
        return tuple(sorted(table.values())) if isinstance(table, dict) else tuple(sorted(table))
    if constants['MULTIHIT_ROLL_COLUMNS'] != RULING_ROLL_COLUMNS:
        problems.append('wrong critical/damage column pairs for hits 3-6')
    if constants.get('MULTIHIT_DORMANT_COLUMNS'):
        problems.append('W17 leaves no dormant multihit columns')
    got = {'count': (constants['MULTIHIT_COUNT_COLUMN'],),
           'roll': tuple(sorted(c for pair in constants['MULTIHIT_ROLL_COLUMNS'].values() for c in pair)),
           'accuracy': values(constants['MULTIHIT_ACCURACY_COLUMNS']),
           'secondary': values(constants['MULTIHIT_SECONDARY_COLUMNS']),
           'contact': values(constants['MULTIHIT_CONTACT_COLUMNS']),
           'sleep': values(constants['MULTIHIT_SLEEP_COLUMNS'])}
    for role, columns in RULING_COLUMNS.items():
        if got[role] != columns:
            problems.append(f'{role} columns {got[role]} are not the ruling\'s {columns}')
    every = sorted(c for columns in got.values() for c in columns)
    if every != list(range(RULING_MULTIHIT_WIDTH)):
        problems.append(f'the column roles do not cover 0-{RULING_MULTIHIT_WIDTH - 1} once each: {every}')
    return problems


def consumer_problems(declaration):
    """W17 requires a consumer for every column on both seats."""
    want = {f'multihit.{s}.{c}' for s in range(2) for c in range(RULING_MULTIHIT_WIDTH)}
    got = set(declaration['consumers'])
    return [] if got == want else [f'multihit consumers differ: missing {sorted(want - got)}, extra {sorted(got - want)}']


def planner_problems(text_cc, text_pd, finite_coordinates, hit_sample):
    """Both planners: the forty coordinates are the ruling's and finite_law's tail after the eight residual_ties; the
    mirror holds; the count partition and column roles are the ruling's; the consumers cover every column."""
    problems = mirror_problems(text_cc, text_pd)
    tail = tuple(f'{n}:{b}' for n, b in finite_coordinates[-len(RULING_MULTIHIT_COORDINATES):])
    names = [n for n, _ in finite_coordinates]
    width = len(RULING_MULTIHIT_COORDINATES)
    if tail != RULING_MULTIHIT_COORDINATES:
        problems.append('finite_law.COORDINATES does not end with the ruling\'s forty multihit coordinates')
    if names[-width - 8:-width] != [f'residual_ties.{c}' for c in range(8)]:
        problems.append('the multihit coordinates do not follow the eight residual_ties coordinates')
    if sum(n.startswith('multihit.') for n in names) != width:
        problems.append('a multihit coordinate is registered outside the frozen tail')
    for path, text in ((PLANNER, text_cc), (PLANNER_D, text_pd)):
        try:
            if planner_multihit_coordinates(text) != RULING_MULTIHIT_COORDINATES:
                problems.append(f'{path} does not declare the ruling\'s forty coordinates')
            constants = planner_constants(text)
            problems += [f'{path}: {p}' for p in count_partition_problems(
                constants['MULTIHIT_COUNT_OBSERVATIONS'], hit_sample, RULING_MULTIHIT_BOUNDS[0])]
            problems += [f'{path}: {p}' for p in column_role_problems(constants)]
            problems += [f'{path}: {p}' for p in consumer_problems(multihit_declaration(text))]
        except (KeyError, *_READ_ERRORS) as error:
            problems.append(f'{path}: unreadable multihit declaration {error!r}')
    return problems


# ---------------------------------------------------------------------------------------------------------------------
# Storage generations (ruling Q7).


def storage_problems(text, k_fields, w05_fields):
    """Live STATE_SCHEMAS through W05 (later generations are the later waves' manifests'): the last of these is exactly
    W05's 84 fields, identifier `multihit_draws`; the one before it is exactly K's 83; every older generation is unchanged
    (K's are its prefix); the leaf is never accepted on an older generation; dropping one W05 name is accepted only when
    it yields K's generation."""
    problems = []
    through = len(W05_LAYOUT['storage_generations'])
    try:
        generations = manifest.storage_layout(text)[1][:through]
        accepted = manifest.accepted_storage_sets(text)[:through + 1]
    except _READ_ERRORS as error:
        return [f'unreadable STATE_SCHEMAS: {error!r}']
    # Wave 7+: the generations through W05 (K's and W05's own); later ones are later waves' manifests'.
    through = len(K_LAYOUT['storage_generations']) + 1
    generations, accepted = generations[:through], accepted[:through + 1]
    if generations[-1:] != ('multihit_draws',):
        problems.append(f'the newest generation is {generations[-1:]!r}, not the identifier multihit_draws')
    if tuple(generations[:-1]) != tuple(K_LAYOUT['storage_generations']):
        problems.append('the generations before W05 are not exactly K\'s')
    if accepted[-1] != frozenset(w05_fields) or accepted[-2] != frozenset(k_fields):
        problems.append('the two newest accepted field sets are not W05\'s 84 and K\'s 83')
    for older in accepted[:-1]:
        if older | {'multihit_draws'} in accepted and older | {'multihit_draws'} != accepted[-1]:
            problems.append(f'multihit_draws is accepted on an older generation ({len(older)} fields)')
    for name in sorted(accepted[-1]):
        partial = accepted[-1] - {name}
        if (partial in accepted) != (partial == accepted[-2]):
            problems.append(f'the current set without {name} is wrongly (not) accepted')
    return problems


# ---------------------------------------------------------------------------------------------------------------------
# Refusal reconciliation.

# Codes containing MULTIHIT that K's tree holds (READ: K's chance_consumers.py:353, phase_d_chance.py:412,
# chance_hooks.cjs:311 and :350; no other K file holds one, INFERRED from the same search over the unchanged files).
K_MULTIHIT_FAMILY = ('CONTACT_MULTIHIT', 'MULTIHIT_CRITICAL', 'MULTIHIT_DAMAGE')
W2_CODE_FAMILY = 'MULTIHIT'
W2_REFUSALS = {'W05': {
    'add': ('MULTIHIT_COORDINATE_LAYOUT', 'SAVED_MULTIHIT_QUEUED_MEMBER', 'ORDINARY_NATIVE_MULTIHIT_CONSUMER',
            'MISSING_SAVED_MULTIHIT_BLOCK', 'INVALID_SAVED_MULTIHIT_BLOCK', 'MULTIHIT_DRAWS_UNREPRESENTED',
            'MULTIHIT_ATTRIBUTION', 'MULTIHIT_STREAM_ABSENT', 'MULTIHIT_HIT_RANGE', 'MULTIHIT_HIT_ORDER',
            'MULTIHIT_ROLL_AFTER_STOP', 'MULTIHIT_REPEATED_USE', 'MULTIHIT_SECONDARY'),
    # chance_hooks.cjs: K's two unknown(...) placeholders for later-hit rolls are replaced by the attributed readers.
    'retire': ('MULTIHIT_CRITICAL', 'MULTIHIT_DAMAGE'),
    'rename': ()}}
# Codes that must not be in the tree: W's provisional blanket refusal (never on the first-parent history; ruling Q2
# replaces it) and the queued-Psywave code wave 1 renamed (ruling Q2: "Do not reinstate the retired queued-Psywave code").
FORBIDDEN_CODES = ('MULTIHIT_COORDINATE_UNDECLARED', 'SAVED_RANDOM_POWER_QUEUED_PSYWAVE')
# Where each named refusal lives (file under gpu_engine/).
REFUSAL_HOMES = {
    'CONTACT_MULTIHIT': ('chance_consumers.py', 'phase_d_chance.py'),
    'MULTIHIT_COORDINATE_LAYOUT': ('chance_consumers.py', 'phase_d_chance.py'),
    'SAVED_MULTIHIT_QUEUED_MEMBER': ('conditional_law.py',),
    'ORDINARY_NATIVE_MULTIHIT_CONSUMER': ('ordinary_law.py',),
    'MISSING_SAVED_MULTIHIT_BLOCK': ('conditioned_future.py',),
    'INVALID_SAVED_MULTIHIT_BLOCK': ('conditioned_future.py',),
    'MULTIHIT_DRAWS_UNREPRESENTED': ('future_state.py',),
    'MULTIHIT_ATTRIBUTION': ('effect_probe.py',),
    **{code: ('chance_hooks.cjs',) for code in ('MULTIHIT_STREAM_ABSENT', 'MULTIHIT_HIT_RANGE', 'MULTIHIT_HIT_ORDER',
                                               'MULTIHIT_ROLL_AFTER_STOP', 'MULTIHIT_REPEATED_USE', 'MULTIHIT_SECONDARY')},
}
_CODE = re.compile(r'[A-Z][A-Z0-9_]{3,}')


def codes_in(name, text):
    """The wave-1 manifest's tree_codes rule for one file: exact upper-case string constants of a .py (AST), quoted
    upper-case strings of a .cjs."""
    if name.endswith('.py'):
        return frozenset(node.value for node in ast.walk(ast.parse(text))
                         if isinstance(node, ast.Constant) and type(node.value) is str and _CODE.fullmatch(node.value))
    return frozenset(re.findall(r"""['"]([A-Z][A-Z0-9_]{3,})['"]""", text))


def reconciliation_problems(k_family, codes, refusals=W2_REFUSALS):
    problems = []
    rules = refusals['W05']
    if set(k_family) != set(K_MULTIHIT_FAMILY):
        problems.append(f'K\'s MULTIHIT family {sorted(k_family)} is not the declared {sorted(K_MULTIHIT_FAMILY)}')
    for code in rules['add']:
        if code in k_family:
            problems.append(f'{code} is declared added by W05 but K already holds it')
    for code in rules['retire']:
        if code not in k_family:
            problems.append(f'{code} is declared retired by W05 but K does not hold it')
    live = (set(k_family) - set(rules['retire'])) | set(rules['add'])
    family = {c for c in codes if W2_CODE_FAMILY in c}
    problems += [f'{c} is live by the declaration but absent from the tree' for c in sorted(live - set(codes))]
    problems += [f'{c} is retired by the declaration but still in the tree' for c in sorted(set(rules['retire']) & set(codes))]
    problems += [f'{c} is in the tree but no step declares it' for c in sorted(family - live)]
    problems += [f'{c} must not be in the tree' for c in FORBIDDEN_CODES if c in codes]
    # The wave-1 declarations still reconcile (their codes live, their retirements gone).
    problems += manifest.reconciliation_problems(manifest.ORDER, manifest.REFUSALS, frozenset(codes))
    return problems


def tree_codes_by_file():
    out = {}
    for path in sorted((ROOT / 'gpu_engine').glob('*.py')) + sorted((ROOT / 'gpu_engine').glob('*.cjs')):
        out[path.name] = codes_in(path.name, path.read_text(encoding='utf-8'))
    return out


# ---------------------------------------------------------------------------------------------------------------------
# W05 enrolment (ruling Q10). FAILS until the reviewer-gated pin step installs it.

W05_MODULES = ('held_extra', 'markers', 'multihit')
# K's transition-domain list (READ: chance_consumers.py:91 = phase_d_chance.py:113 = conditional_law.py:20 in the
# assembled tree, unchanged from K; 35 names).
K_DOMAIN_MODULES = tuple(
    'absorption action_history baton combat critical damage_moves effects encore entry focus_punch forecast formula_moves '
    'infatuation items linked_traps mechanics ohko phazing pressure pursuit random_power request_law residual_order '
    'residual_volatiles secondary self_destruct side_conditions sleep_talk solar_beam state sustain transform transition '
    'variable_moves weather'.split())
# Every module enrolled after wave 2: Rage / Leppa (2), wave 3 (W08, W12), wave 4 (W16 stockpile), wave 5 (W06 locked_moves), wave 6 (W07 two_turn), wave 7 (W10 restrictions), W17 (party_order, special_damage), wave 10 (W24 item_transfer), wave 11 (W26 copy_moves), wave 12 (W27 reflect_steal), wave 13 (W25 caller_wire, callers).
POST_W2_MODULES = ('berries', 'power_markers', 'future_attack', 'gated_moves', 'stockpile', 'locked_moves', 'two_turn', 'restrictions', 'party_order', 'special_damage', 'item_transfer', 'copy_moves', 'reflect_steal', 'caller_wire', 'callers')
K_DOMAIN_COUNT, ENROLLED_DOMAIN_COUNT = 35, 53      # ruling Q10: 35 -> 38; then POST_W2_MODULES: 40, 42, 43, 44, 45, 46, 48 (W17), 49 (W24), 50 (W26), 51 (W27), 53 (W25)
K_WITNESS_COUNT, ENROLLED_WITNESS_COUNT = 98, 116   # ruling Q10: 98 -> 101; then POST_W2_MODULES: 103, 105, 106, 107, 108, 109, 111, 112 (W24), 113 (W26), 114 (W27), 116 (W25)
MODULE_LISTS = (('chance_consumers.py', 'DOMAIN_MODULES'), ('phase_d_chance.py', 'DOMAIN_MODULES'),
                ('conditional_law.py', 'KERNEL_MODULES'))
DOMAIN_TABLES = tuple(pins.DOMAIN_TABLES)          # the four per-module pin tables and the list each binds
WITNESS_TABLE = ('engine_source_frame_witness.py', 'SOURCE_PINS')
PLANNER_SOURCE_TABLES = {'chance_consumers.py': ('chance_consumers_pins.py', 'SOURCE_PINS'),
                         'phase_d_chance.py': ('phase_d_chance.py', 'SOURCE_PINS')}
CENSUS_FILES = ('transition.py', 'chance_consumers.py', 'phase_d_chance.py', *(m + '.py' for m in W05_MODULES))


def engine_imports(text):
    """gpu_engine modules a source imports (`from . import x`, `from .x import y`, `from gpu_engine(.x) import y`)."""
    names = set()
    for node in ast.walk(ast.parse(text)):
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.level == 1:
            if node.module:
                names.add(node.module.split('.')[0])
            else:
                names.update(alias.name for alias in node.names)
        elif node.level == 0 and node.module and node.module.split('.')[0] == 'gpu_engine':
            parts = node.module.split('.')
            if len(parts) > 1:
                names.add(parts[1])
            else:
                names.update(alias.name for alias in node.names)
    return frozenset(names)


def read_enrolment(read_text, pin_counts):
    """read_text(file) -> the text of gpu_engine/file."""
    texts = _reads(read_text)
    sites = {*DOMAIN_TABLES, WITNESS_TABLE, *PLANNER_SOURCE_TABLES.values()}
    return {'lists': {site: tuple(pins.modules(*site, text=texts(site[0]))) for site in MODULE_LISTS},
            'tables': {site: tuple(pins.table(*site, text=texts(site[0]))) for site in sites},
            'imports': {name: engine_imports(texts(name)) for name in CENSUS_FILES},
            'pin_counts': {site: pin_counts.get(site) for site in sites}}


def enrolment_problems(state):
    problems = []
    lists = state['lists']
    for site, names in lists.items():
        for module in W05_MODULES + POST_W2_MODULES:
            if names.count(module) != 1:
                problems.append(f'{site}: {module} occurs {names.count(module)} times, not once')
        if len(names) != ENROLLED_DOMAIN_COUNT:
            problems.append(f'{site}: {len(names)} modules, not {ENROLLED_DOMAIN_COUNT}')
        if tuple(n for n in names if n not in W05_MODULES + POST_W2_MODULES) != K_DOMAIN_MODULES:
            problems.append(f'{site}: K\'s 35 modules are not kept, in K\'s order')
        if 'residual_order' in names and names[names.index('residual_order') + 1:][:1] != ('residual_volatiles',):
            problems.append(f'{site}: residual_volatiles no longer follows residual_order (the W13 enrolment)')
    if len(set(lists.values())) != 1:
        problems.append('the three module lists differ')
    for table_site, list_site in pins.DOMAIN_TABLES.items():
        keys = state['tables'][table_site]
        if keys != tuple(n + '.py' for n in lists.get(list_site, ())):
            problems.append(f'{table_site} does not name {list_site} in order')
        if len(keys) != ENROLLED_DOMAIN_COUNT or state['pin_counts'].get(table_site) != ENROLLED_DOMAIN_COUNT:
            problems.append(f'{table_site}: {len(keys)} pins, PIN_COUNTS {state["pin_counts"].get(table_site)}, '
                            f'not {ENROLLED_DOMAIN_COUNT}')
    witness = state['tables'][WITNESS_TABLE]
    for module in W05_MODULES + POST_W2_MODULES:
        if module + '.py' not in witness:
            problems.append(f'the frame witness SOURCE_PINS lacks {module}.py')
    if len(witness) != ENROLLED_WITNESS_COUNT or state['pin_counts'].get(WITNESS_TABLE) != ENROLLED_WITNESS_COUNT:
        problems.append(f'the frame witness: {len(witness)} pins, PIN_COUNTS {state["pin_counts"].get(WITNESS_TABLE)}, '
                        f'not {ENROLLED_WITNESS_COUNT}')
    domain = set(next(iter(lists.values()), ())) | set(W05_MODULES)
    imports = state['imports']
    if not set(W05_MODULES) <= imports['transition.py']:
        problems.append('transition.py does not import all three W05 modules (the census premise)')
    for module in W05_MODULES:
        outside = sorted(imports[module + '.py'] - domain)
        if outside:
            problems.append(f'{module}.py imports engine modules outside the enrolled closure: {outside}')
    # Planner SOURCE_PINS cover the planner's actual domain dependencies, and only those of the three (ruling Q10:
    # "do not blindly copy the seven-site residual-volatiles rule onto files the planners do not read").
    for planner, site in PLANNER_SOURCE_TABLES.items():
        pinned = set(state['tables'][site])
        needed = {m + '.py' for m in imports[planner] & domain}
        if not needed <= pinned:
            problems.append(f'{site} lacks the planner\'s domain imports {sorted(needed - pinned)}')
        unread = {m + '.py' for m in W05_MODULES if m not in imports[planner]} & pinned
        if unread:
            problems.append(f'{site} pins W05 modules the planner does not import: {sorted(unread)}')
        if state['pin_counts'].get(site) != len(state['tables'][site]):
            problems.append(f'{site}: PIN_COUNTS {state["pin_counts"].get(site)} is not its {len(state["tables"][site])} pins')
    return problems


WAVE7_MODULES = ('restrictions',)   # enrolled after W05 (W10); its own enrolment is test_gpu_engine_gen3_int_wave7.py's


def without_later_modules(state, later=WAVE7_MODULES):
    """The enrolment through W05: each later module leaves every list and table that holds it once, with its count."""
    drop = {m + '.py' for m in later}
    held = {site: len([k for k in keys if k in drop]) for site, keys in state['tables'].items()}
    return {'lists': {site: tuple(n for n in names if n not in later) for site, names in state['lists'].items()},
            'tables': {site: tuple(k for k in keys if k not in drop) for site, keys in state['tables'].items()},
            'imports': state['imports'],
            'pin_counts': {site: None if count is None else count - held[site]
                           for site, count in state['pin_counts'].items()}}


def live_enrolment():
    return read_enrolment(lambda name: (ROOT / 'gpu_engine' / name).read_text(encoding='utf-8'), pins.PIN_COUNTS)


def synthetic_enrolment():
    """A hand-built enrolled state (independent of the tree): the control the negatives mutate."""
    enrolled = tuple(sorted(K_DOMAIN_MODULES + W05_MODULES + POST_W2_MODULES))
    lists = {site: enrolled for site in MODULE_LISTS}
    tables = {site: tuple(n + '.py' for n in enrolled) for site in DOMAIN_TABLES}
    tables[WITNESS_TABLE] = tuple(f'witness_{i}.py' for i in range(K_WITNESS_COUNT)) + tuple(
        m + '.py' for m in POST_W2_MODULES + W05_MODULES)
    planner_imports = frozenset(('future_state', 'held_extra', 'mechanics', 'finite_law', 'residual_volatiles'))
    for site in PLANNER_SOURCE_TABLES.values():
        tables[site] = ('held_extra.py', 'mechanics.py', 'residual_volatiles.py', 'state.py')
    imports = {'transition.py': frozenset(('mechanics', *W05_MODULES)), 'chance_consumers.py': planner_imports,
               'phase_d_chance.py': planner_imports, 'held_extra.py': frozenset(('mechanics',)),
               'markers.py': frozenset(), 'multihit.py': frozenset(('held_extra', 'mechanics'))}
    pin_counts = {site: len(keys) for site, keys in tables.items()}
    return {'lists': lists, 'tables': tables, 'imports': imports, 'pin_counts': pin_counts}


# ---------------------------------------------------------------------------------------------------------------------
# Step records (wave 2 hangs from the accepted wave-1 binding digest; the old wave is not recalculated).


def w2_step_records(deltas=W2_DELTAS, commits=None):
    commits = W2_STEP_COMMITS if commits is None else commits
    records, previous = [], manifest.FROZEN_STEP_DIGESTS['W13-binding']
    for step, layout in zip(('K', *W2_ORDER), manifest.forward(K_LAYOUT, W2_ORDER, deltas)):
        body = {'wave': 2, 'step': step, 'commit': commits.get(step), 'predecessor': previous,
                'layout': {k: list(v) for k, v in layout.items()}, 'partitions': manifest.partition_summary(layout),
                'conditioned_identity': manifest.conditioned_identity(layout)}
        previous = manifest.digest(body)
        records.append({**body, 'digest': previous})
    return records


def w2_link_problems(records):
    problems = []
    for i, record in enumerate(records):
        body = {k: v for k, v in record.items() if k != 'digest'}
        if manifest.digest(body) != record['digest']:
            problems.append(f'{record["step"]}: digest does not match its body')
        expected = manifest.FROZEN_STEP_DIGESTS['W13-binding'] if i == 0 else records[i - 1]['digest']
        if record['predecessor'] != expected:
            problems.append(f'{record["step"]}: predecessor digest is not the previous record\'s')
    return problems


def placeholder_problems():
    missing = []
    if W05_STRUCTURAL_COMMIT is None:
        missing.append('W05_STRUCTURAL_COMMIT')
    missing += [f'FROZEN_W2_STEP_DIGESTS[{k!r}]' for k, v in FROZEN_W2_STEP_DIGESTS.items() if v is None]
    if W2_PLANNER_BOUNDARY_DIGEST is None:
        missing.append('W2_PLANNER_BOUNDARY_DIGEST')
    return missing


# =====================================================================================================================
# Tests (pure Python unless marked).

class LayoutTests(unittest.TestCase):
    """The K -> W05 step against the live tree: positions, the delta forward and latest-first, the wave-1 prefix."""

    def test_frozen_w05_positions(self):
        layout = current_layout2()
        self.assertEqual((len(layout['chance_inputs']), layout['chance_inputs'].index('multihit')), (W05_CHANCE_WIDTH, 10))
        self.assertEqual(layout['chance_inputs'].index('residual_ties'), 9)
        self.assertEqual((len(layout['battle_state']), layout['battle_state'].index('multihit_draws')), (84, 83))
        self.assertEqual(layout['battle_state'].index('residual_tie_draws'), 82)
        self.assertEqual((len(layout['move_table']), layout['move_table'].index('multihit'),
                          layout['move_table'].index('held_extra')), (41, 39, 40))
        self.assertEqual(layout['move_table'].index('random_power'), 38)
        coordinates = layout['coordinates']
        self.assertEqual(coordinates[-40:], RULING_MULTIHIT_COORDINATES)
        self.assertEqual([c.split(':')[0] for c in coordinates[-48:-40]], [f'residual_ties.{c}' for c in range(8)])
        self.assertEqual(layout['suspension_fields'][-2:], ('residual_tie_draws', 'multihit_draws'))
        self.assertEqual(layout['storage_generations'][-1], 'multihit_draws')
        self.assertEqual(layout['key_banks'][-2:], ('residual_tie_draws', 'multihit_draws'))
        self.assertEqual(layout['complete_key_kwonly'], ('saved_residual_ties', 'saved_multihit'))
        self.assertEqual(layout['jax_only_chance'][-1], 'multihit')
        self.assertEqual(layout['native_step_chance'], manifest.BASE['native_step_chance'])     # stays six
        self.assertEqual(layout['capsule_fields'], manifest.BASE['capsule_fields'])             # the Rust v1 wire
        self.assertEqual(layout['complete_key_positional'], manifest.BASE['complete_key_positional'])

    def test_frozen_bounds_salt_and_count_masses(self):
        rules = manifest.module_constants(manifest.read_tree(MULTIHIT))
        self.assertEqual(rules['MULTIHIT_SALT'], RULING_MULTIHIT_SALT)
        self.assertEqual(tuple(rules['MULTIHIT_BOUNDS']), RULING_MULTIHIT_BOUNDS)
        self.assertEqual(rules['MULTIHIT_WIDTH'], RULING_MULTIHIT_WIDTH)
        self.assertEqual(tuple(finite_law.MULTIHIT_BOUNDS), RULING_MULTIHIT_BOUNDS)
        self.assertEqual(len(rules['HIT_SAMPLE']), RULING_MULTIHIT_BOUNDS[0])
        sample = {}
        for count in rules['HIT_SAMPLE']:
            sample[count] = sample.get(count, Fraction()) + Fraction(1, len(rules['HIT_SAMPLE']))
        self.assertEqual(sample, RULING_COUNT_MASSES)

    def test_live_tree_is_k_plus_the_w05_delta_forward_and_reverse(self):
        current = current_layout2()
        self.assertEqual(manifest.chain_problems(K_LAYOUT, current, W2_ORDER, W2_DELTAS), [])
        restored = manifest.latest_first(current, W2_ORDER, W2_DELTAS)
        self.assertEqual(restored[0], K_LAYOUT)                                   # reverse restoration of K
        self.assertEqual(manifest.forward(restored[0], W2_ORDER, W2_DELTAS)[-1], current)   # and forward again
        self.assertEqual(current, W05_LAYOUT)
        # The whole chain from the wave-1 base, the actual first-parent order with W05 last.
        self.assertEqual(manifest.chain_problems(W2_BASE, current, (*manifest.ORDER, 'W05'),
                                                 {**manifest.DELTAS, **W2_DELTAS}), [])

    def test_live_tree_is_w17_plus_exactly_w21_w18_w24_w26_w27_and_w25(self):
        wave13 = extract2(manifest.read_tree)
        wave12 = before_wave13(wave13)
        self.assertEqual(manifest.apply_delta(wave12, 'W25', W25_DELTA), wave13)
        self.assertEqual(tuple(len(wave13[k]) for k in ('battle_state', 'chance_inputs', 'move_table')), (127, 21, 55))
        wave11 = before_wave12(wave12)
        self.assertEqual(manifest.apply_delta(wave11, 'W27', W27_DELTA), wave12)
        self.assertEqual(tuple(len(wave12[k]) for k in ('battle_state', 'chance_inputs', 'move_table')), (121, 19, 54))
        wave10 = before_wave11(wave11)
        self.assertEqual(manifest.apply_delta(wave10, 'W26', W26_DELTA), wave11)
        self.assertEqual(tuple(len(wave11[k]) for k in ('battle_state', 'chance_inputs', 'move_table')), (120, 18, 53))
        current = before_wave10(wave10)
        self.assertEqual(manifest.apply_delta(current, 'W24', W24_DELTA), wave10)
        self.assertEqual(len(wave10['battle_state']), 115)
        live = before_wave9(current)
        self.assertEqual(manifest.apply_delta(live, 'W18', W18_DELTA), current)
        self.assertEqual(tuple(len(current[k]) for k in ('battle_state', 'chance_inputs', 'move_table')), (114, 17, 52))
        predecessor = before_w21(live)
        self.assertEqual(manifest.digest(predecessor), W17_LAYOUT_SHA256)
        self.assertEqual(manifest.apply_delta(predecessor, 'W21', W21_DELTA), live)
        self.assertEqual((len(live['battle_state']), len(live['chance_inputs']), len(live['move_table'])), (113, 16, 52))
        for key, names in W21_DELTA.items():                    # a dropped or reordered W21 name is not undone
            for mutant in (names[:-1], names[::-1]):
                if mutant in ((), names):
                    continue
                with self.subTest(key=key, mutant=len(mutant)):
                    undone = {**live, key: live[key][:-len(names)] + mutant}
                    self.assertRaises(DeltaRefused, before_w21, undone)

    def test_live_tree_keeps_the_wave1_prefix(self):
        current = current_layout2()
        wave1 = {k: current[k] for k in manifest.STRUCTURES}
        self.assertEqual(manifest.prefix_layout(wave1), {k: K_LAYOUT[k] for k in manifest.STRUCTURES})

    def test_complete_key_keywords_have_no_default(self):
        self.assertEqual(complete_key_default_problems(manifest.read_tree(manifest.CONDITIONED)), [])
        self.assertEqual(w2_tree_problems(manifest.read_tree), [])


class DeltaNegativeTests(unittest.TestCase):
    """Every check fails on a planted mutation of what it reads (wave 1's style)."""

    def test_every_dropped_w05_edit_is_rejected(self):
        current = current_layout2()
        cases = 0
        for key, names in W05_DELTA.items():
            for drop in [None, *range(len(names))]:
                kept = tuple(n for i, n in enumerate(names) if drop is not None and i != drop)
                delta = {k: v for k, v in W05_DELTA.items() if k != key}
                if kept:
                    delta[key] = kept
                with self.subTest(key=key, drop=drop):
                    self.assertNotEqual(manifest.chain_problems(K_LAYOUT, current, W2_ORDER, {'W05': delta}), [])
                cases += 1
        self.assertGreater(cases, len(W05_DELTA))
        with self.subTest(dropped_step='W05'):
            self.assertNotEqual(manifest.chain_problems(K_LAYOUT, current, (), {}), [])

    def test_w05_before_any_wave1_step_is_rejected(self):
        current = current_layout2()
        deltas = {**manifest.DELTAS, **W2_DELTAS}
        steps = (*manifest.ORDER, 'W05')
        for order in itertools.permutations(steps):
            if order[-1] == 'W05':
                continue
            with self.subTest(order=order):
                self.assertNotEqual(manifest.chain_problems(W2_BASE, current, order, deltas), [])

    def test_an_undeclared_append_or_swap_is_rejected(self):
        current = current_layout2()
        for key in W2_STRUCTURES:
            mutated = dict(current)
            mutated[key] = tuple(current[key]) + ('an_undeclared_append',)
            with self.subTest(key=key):
                self.assertNotEqual(manifest.chain_problems(K_LAYOUT, mutated, W2_ORDER, W2_DELTAS), [])
        for key in ('battle_state', 'move_table', 'complete_key_kwonly', 'key_banks', 'suspension_fields'):
            swapped = dict(current)
            swapped[key] = (*current[key][:-2], current[key][-1], current[key][-2])
            with self.subTest(swapped=key):
                self.assertNotEqual(manifest.chain_problems(K_LAYOUT, swapped, W2_ORDER, W2_DELTAS), [])
        wrong_bound = dict(W05_DELTA, coordinates=('multihit.0.0:9', *RULING_MULTIHIT_COORDINATES[1:]))
        self.assertNotEqual(manifest.chain_problems(K_LAYOUT, current, W2_ORDER, {'W05': wrong_bound}), [])

    def test_invariants_never_enter_the_w05_delta(self):
        self.assertEqual(set(W05_DELTA) & set(manifest.INVARIANT), set())
        for key in manifest.INVARIANT:
            with self.subTest(key=key), self.assertRaises(DeltaRefused):
                manifest.apply_delta(K_LAYOUT, 'W05', {**W05_DELTA, key: ('multihit',)})

    def test_planted_source_mutations_are_rejected(self):
        self.assertEqual(w2_tree_problems(manifest.read_tree), [])          # the unmutated control
        for name, path, old, new in TEXT_MUTATIONS:
            with self.subTest(mutation=name):
                self.assertNotEqual(w2_tree_problems(mutated_reader(path, old, new)), [])


class StorageGenerationTests(unittest.TestCase):
    """Ruling Q7 on the live STATE_SCHEMAS text (no JAX)."""

    def test_generations_k_then_w05(self):
        text = manifest.read_tree(manifest.STORAGE)
        self.assertEqual(storage_problems(text, K_LAYOUT['battle_state'], W05_LAYOUT['battle_state']), [])
        constants = manifest.module_constants(text)
        self.assertEqual(tuple(constants['MULTIHIT_FIELDS']), ('multihit_draws',))
        self.assertEqual(constants['PRE_MULTIHIT_FIELDS'], frozenset(K_LAYOUT['battle_state']))
        # Wave 3: W05's complete layout is now the generation before W08's leaves.
        self.assertEqual(constants['PRE_FUTURE_ATTACK_FIELDS'], frozenset(W05_LAYOUT['battle_state']))
        self.assertEqual((len(constants['PRE_MULTIHIT_FIELDS']), len(constants['PRE_FUTURE_ATTACK_FIELDS'])), (83, 84))
        self.assertEqual(len(constants['STATE_SCHEMAS']), len(set(constants['STATE_SCHEMAS'])))

    def test_planted_storage_mutations_are_rejected(self):
        text = manifest.read_tree(manifest.STORAGE)
        k_fields, w05_fields = K_LAYOUT['battle_state'], W05_LAYOUT['battle_state']
        for old, new in (('PRE_FUTURE_ATTACK_FIELDS, PRE_MULTIHIT_FIELDS,', 'PRE_FUTURE_ATTACK_FIELDS,'),
                         ("MULTIHIT_FIELDS = ('multihit_draws',)", "MULTIHIT_FIELDS = ('multihit_draws', 'extra_leaf')"),
                         ('PRE_MULTIHIT_FIELDS = PRE_RESIDUAL_TIES_FIELDS | frozenset(RESIDUAL_TIES_FIELDS)',
                          'PRE_MULTIHIT_FIELDS = PRE_RESIDUAL_TIES_FIELDS')):
            with self.subTest(mutation=new):
                self.assertEqual(text.count(old), 1)
                self.assertNotEqual(storage_problems(text.replace(old, new), k_fields, w05_fields), [])


@unittest.skipUnless(manifest.HAS_JAX, 'requires JAX (finite_gameplay_comparison.decode_state)')
class StorageDecodeTests(unittest.TestCase):
    """The [83,84] decode: W05's complete 84-field packet, K's complete 83-field generation, and a malformed W05 packet
    that is refused and never decoded as the older generation. (The wave-1 manifest keeps its own [82,83] case; since wave
    3 the 84-field packet is itself historical, and the wave-3 manifest holds the [84,89,90] case.)"""

    def arrays(self):
        import numpy as np
        from gpu_engine.state import empty_state
        arrays = {k: np.asarray(v) for k, v in empty_state(1, seed=7)._asdict().items()}
        bank = np.zeros((1, 2, RULING_MULTIHIT_WIDTH), np.int32)       # a lawful non-zero bank: (s + c) % bound
        for s in range(2):
            for c, bound in enumerate(RULING_MULTIHIT_BOUNDS):
                bank[0, s, c] = (s + c + 1) % bound
        arrays['multihit_draws'] = bank
        return arrays

    @staticmethod
    def packet(arrays, fields):
        return ({k: arrays[k].tolist() for k in fields},
                {k: {'shape': list(arrays[k].shape[1:]), 'dtype': str(arrays[k].dtype)} for k in fields})

    def test_current_and_k_generations_decode_and_round_trip(self):
        import numpy as np
        from gpu_engine import finite_gameplay_comparison as g
        from gpu_engine.state import BattleState
        arrays = self.arrays()
        current, k_fields = frozenset(W05_LAYOUT['battle_state']), frozenset(K_LAYOUT['battle_state'])
        self.assertEqual(tuple(BattleState._fields[:84]), W05_LAYOUT['battle_state'])
        self.assertEqual([len(k_fields), len(current)], [83, 84])
        for fields in (k_fields, current):
            with self.subTest(fields=len(fields)):
                self.assertIn(fields, g.STATE_SCHEMAS)
                state = g.decode_state(*self.packet(arrays, fields), installations=g.FRESH_CONSTRUCTION)
                for name in BattleState._fields:
                    # K's generation: the neutral zero bank. Wave-3..8 leaves: empty_state's values, which `arrays` holds.
                    zero = name == 'multihit_draws' and name not in fields
                    want = np.zeros_like(arrays[name]) if zero else arrays[name]
                    np.testing.assert_array_equal(np.asarray(getattr(state, name)), want)
                again = {name: np.asarray(getattr(state, name)) for name in BattleState._fields}
                restored = g.decode_state(*self.packet(again, BattleState._fields))
                for name in BattleState._fields:
                    np.testing.assert_array_equal(np.asarray(getattr(restored, name)), again[name])

    def test_malformed_current_packet_refuses_and_is_never_historical(self):
        import numpy as np
        from gpu_engine import finite_gameplay_comparison as g
        arrays = self.arrays()
        current = g.STATE_FIELDS
        good = arrays['multihit_draws']
        out_of_bound = good.copy(); out_of_bound[0, 0, 0] = RULING_MULTIHIT_BOUNDS[0]
        negative = good.copy(); negative[0, 1, 19] = -1
        column_bound = good.copy(); column_bound[0, 1, 12] = RULING_MULTIHIT_BOUNDS[12]
        cases = {'narrow': good[:, :, :19], 'three seats': np.zeros((1, 3, 20), np.int32),
                 'float': good.astype(np.float32), 'bool': good.astype(bool), 'out of bound': out_of_bound,
                 'negative': negative, 'column bound': column_bound}
        for name, bank in cases.items():
            with self.subTest(case=name), self.assertRaises(ValueError):
                g.decode_state(*self.packet({**arrays, 'multihit_draws': bank}, current))
        packet, layout = self.packet(arrays, current)               # a layout that declares (2,20) int32 ...
        packet['multihit_draws'] = good[:, :, :19].tolist()          # ... over a (1,2,19) packet
        with self.assertRaises(ValueError):
            g.decode_state(packet, layout)
        # The control: the same packet WITHOUT the leaf is K's generation and decodes, so the refusals above come from
        # the malformed current leaf, never from a fallback to the historical layout.
        state = g.decode_state(*self.packet(arrays, frozenset(K_LAYOUT['battle_state'])),
                               installations=g.FRESH_CONSTRUCTION)
        np.testing.assert_array_equal(np.asarray(state.multihit_draws), np.zeros_like(good))

    def test_misplaced_or_partial_layouts_refuse(self):
        from gpu_engine import finite_gameplay_comparison as g
        arrays = self.arrays()
        current = frozenset(W05_LAYOUT['battle_state'])
        accepted = manifest.accepted_storage_sets(manifest.read_tree(manifest.STORAGE))
        bad = [current - {'residual_tie_draws'}, current - {'random_power_draws'}]
        bad += [older | {'multihit_draws'} for older in accepted[:len(K_LAYOUT['storage_generations'])]]   # before K's
        for fields in bad:
            with self.subTest(fields=sorted(current ^ fields)), self.assertRaises(ValueError):
                g.decode_state(*self.packet(arrays, fields))


class PlannerMirrorPartitionTests(unittest.TestCase):
    """Both planners declare the forty coordinates identically; count masses 3/8, 3/8, 1/8, 1/8; the column roles."""

    def texts(self):
        return manifest.read_tree(PLANNER), manifest.read_tree(PLANNER_D)

    def hit_sample(self):
        return tuple(manifest.module_constants(manifest.read_tree(MULTIHIT))['HIT_SAMPLE'])

    def test_both_planners_declare_the_ruling(self):
        cc, pd = self.texts()
        self.assertEqual(tuple(f'{n}:{b}' for n, b in finite_law.COORDINATES[-len(W21_COORDINATES + W18_COORDINATES + W26_COORDINATES + W27_COORDINATES):]),
                         W21_COORDINATES + W18_COORDINATES + W26_COORDINATES + W27_COORDINATES)
        self.assertEqual(planner_problems(cc, pd, W05_COORDINATES, self.hit_sample()), [])
        self.assertEqual(planner_multihit_coordinates(cc), RULING_MULTIHIT_COORDINATES)
        self.assertEqual(len(planner_multihit_coordinates(pd)), 40)

    def test_mirror_identity(self):
        cc, pd = self.texts()
        self.assertEqual(mirror_problems(cc, pd), [])
        self.assertEqual(multihit_declaration(cc), multihit_declaration(pd))
        self.assertEqual(supplement.planner_declaration(cc), supplement.planner_declaration(pd))

    def test_engine_column_tables_agree_with_the_ruling(self):
        rules = manifest.module_constants(manifest.read_tree(MULTIHIT))
        self.assertEqual(rules['COUNT_COLUMN'], RULING_COLUMNS['count'][0])
        for name, role in (('ACCURACY_COLUMNS', 'accuracy'), ('SECONDARY_COLUMNS', 'secondary'),
                           ('CONTACT_COLUMNS', 'contact'), ('SLEEP_COLUMNS', 'sleep')):
            with self.subTest(table=name):
                self.assertEqual(tuple(sorted(rules[name].values())), RULING_COLUMNS[role])

    def test_mirror_and_partition_negatives(self):
        cc, pd = self.texts()
        sample = self.hit_sample()
        mutations = (
            ('count cut moved', PLANNER, 'Observation("less_than", 6), Observation("less_than", 7))',
             'Observation("less_than", 5), Observation("less_than", 7))'),
            ('count cut dropped', PLANNER, 'Observation("less_than", 6), Observation("less_than", 7))',
             'Observation("less_than", 7))'),
            ('mirror missing hit 6', PLANNER_D, ', 6: (7, 8)}', '}'),
            ('both reverse hit 6 rolls', 'both', '6: (7, 8)}', '6: (8, 7)}'),
            ('mirror contact column', PLANNER_D, 'MULTIHIT_CONTACT_COLUMNS = {2: 12, 3: 13, 4: 14, 5: 15}',
             'MULTIHIT_CONTACT_COLUMNS = {2: 12, 3: 13, 4: 14, 5: 16}'),
            ('both bounds', 'both', 'MULTIHIT_BOUNDS = (8,) + (16,) * 8 + (100,) * 3 + (60,) * 4 + (4,) * 4',
             'MULTIHIT_BOUNDS = (8,) + (16,) * 8 + (100,) * 3 + (60,) * 4 + (4,) * 3 + (5,)'),
        )
        for name, where, old, new in mutations:
            a = cc.replace(old, new) if where in (PLANNER, 'both') else cc
            b = pd.replace(old, new) if where in (PLANNER_D, 'both') else pd
            with self.subTest(mutation=name):
                self.assertNotEqual((a, b), (cc, pd))
                self.assertNotEqual(planner_problems(a, b, W05_COORDINATES, sample), [])
        shifted = W05_COORDINATES[:-48] + W05_COORDINATES[-40:] + W05_COORDINATES[-48:-40]
        self.assertNotEqual(planner_problems(cc, pd, shifted, sample), [])
        self.assertNotEqual(count_partition_problems((finite_law.Observation('less_than', 3),), sample, 8), [])
        self.assertNotEqual(count_partition_problems((), (2, 2, 3, 3, 3, 3, 4, 5), 8), [])     # wrong masses
        self.assertEqual(count_partition_problems((finite_law.Observation('identity'),), sample, 8), [])   # finer: ok
        consumers = multihit_declaration(cc)
        del consumers['consumers']['multihit.0.7']
        self.assertNotEqual(consumer_problems(consumers), [])


class PositionalConsumerTests(unittest.TestCase):
    """Every consumer the wave-1 supplement tabulates, at the live width; K's width 10 as a historical case."""

    def test_every_tabulated_consumer_at_the_live_width(self):
        fields = manifest.class_fields(manifest.read_tree(manifest.TRANSITION), 'ChanceInputs')
        self.assertEqual(fields[:W05_CHANCE_WIDTH], W05_LAYOUT['chance_inputs'])
        self.assertEqual(fields[:K_CHANCE_WIDTH], K_LAYOUT['chance_inputs'])
        sites = supplement.scan_tree()
        self.assertEqual(supplement.audit_problems(sites, supplement.POSITIONAL_CONSUMERS, fields), [])
        for key, row in supplement.POSITIONAL_CONSUMERS.items():
            for site in (s for s in sites if (s['file'], s['scope'], s['kind']) == key):
                for name in row['full_width']:
                    with self.subTest(consumer=key, table=name):
                        self.assertEqual(site['widths'].get(name), len(fields))

    def test_k_width_10_historical_case(self):
        k_fields = K_LAYOUT['chance_inputs']
        w05_fields = W05_LAYOUT['chance_inputs']
        self.assertEqual(len(k_fields), K_CHANCE_WIDTH)
        row = {('x.py', 'g', 'zip-instance:ChanceInputs'): {'full_width': ('shapes',), 'status': ''}}
        text = 'def g(chance_inputs):\n    shapes = ({})\n    for v, s in zip(chance_inputs, shapes):\n        pass\n'
        ten, eleven = ', '.join(['1'] * 10) + ',', ', '.join(['1'] * 11) + ','
        self.assertEqual(supplement.audit_problems(supplement.scan_source(text.format(ten), 'x.py'), row, k_fields), [])
        self.assertNotEqual(supplement.audit_problems(supplement.scan_source(text.format(ten), 'x.py'), row, w05_fields), [])
        self.assertEqual(supplement.audit_problems(supplement.scan_source(text.format(eleven), 'x.py'), row, w05_fields), [])
        self.assertNotEqual(supplement.audit_problems(supplement.scan_source(text.format(eleven), 'x.py'), row, k_fields), [])

    def test_audit_negatives_at_width_11(self):
        fields = W05_LAYOUT['chance_inputs']
        row = {('x.py', 'f', 'constructor:ChanceInputs'): {'full_width': (), 'status': ''}}
        keyword = 'def f(a):\n    return ChanceInputs(a, a, a, a, a, a, {}=a)\n'
        self.assertEqual(supplement.audit_problems(supplement.scan_source(keyword.format('multihit'), 'x.py'), row, fields), [])
        # At K, `multihit` is not an appended stream: the same constructor is a stray keyword there.
        self.assertNotEqual(supplement.audit_problems(supplement.scan_source(keyword.format('multihit'), 'x.py'), row,
                                                      K_LAYOUT['chance_inputs']), [])
        self.assertNotEqual(supplement.audit_problems(supplement.scan_source(keyword.format('draws'), 'x.py'), row, fields), [])
        seventh = supplement.scan_source('def f(d):\n    return ChanceInputs(d, d, d, d, d, d, d)\n', 'x.py')
        self.assertNotEqual(supplement.audit_problems(seventh, row, fields), [])
        twelve = 'def g(chance_inputs):\n    shapes = (' + ', '.join(['1'] * 12) + ')\n    for v, s in zip(chance_inputs, shapes):\n        pass\n'
        zip_row = {('x.py', 'g', 'zip-instance:ChanceInputs'): {'full_width': ('shapes',), 'status': ''}}
        self.assertNotEqual(supplement.audit_problems(supplement.scan_source(twelve, 'x.py'), zip_row, fields), [])


class RefusalReconciliationTests(unittest.TestCase):
    """Which named refusals exist at K and at W05; none silently dropped; no retired or provisional code."""

    def test_named_refusals_reconcile_with_the_tree(self):
        by_file = tree_codes_by_file()
        codes = frozenset().union(*by_file.values())
        self.assertEqual(codes, manifest.tree_codes())               # the same rule as the wave-1 reader
        self.assertEqual(reconciliation_problems(K_MULTIHIT_FAMILY, codes), [])

    def test_refusal_homes_and_order(self):
        by_file = tree_codes_by_file()
        for code, homes in REFUSAL_HOMES.items():
            for home in homes:
                with self.subTest(code=code, file=home):
                    self.assertIn(code, by_file[home])
        self.assertEqual(set(REFUSAL_HOMES), (set(K_MULTIHIT_FAMILY) - set(W2_REFUSALS['W05']['retire']))
                         | set(W2_REFUSALS['W05']['add']))
        # ruling Q2: SAVED_MULTIHIT_QUEUED_MEMBER on native resume, after K's two existing refusal checks.
        text = manifest.read_tree('gpu_engine/conditional_law.py')
        order = [text.find(anchor) for anchor in ('refuse("SAVED_RANDOM_POWER_QUEUED_MOVE"',
                                                   'refuse(SAVED_RESIDUAL_TIES_NATIVE_ORDER,',
                                                   'refuse("SAVED_MULTIHIT_QUEUED_MEMBER"')]
        self.assertNotIn(-1, order)
        self.assertEqual(order, sorted(order))

    def test_reconciliation_negatives(self):
        codes = manifest.tree_codes()
        rules = W2_REFUSALS['W05']
        for code in rules['add']:
            dropped = {'W05': {**rules, 'add': tuple(c for c in rules['add'] if c != code)}}
            with self.subTest(dropped_addition=code):
                self.assertNotEqual(reconciliation_problems(K_MULTIHIT_FAMILY, codes, dropped), [])
        for code in rules['retire']:
            dropped = {'W05': {**rules, 'retire': tuple(c for c in rules['retire'] if c != code)}}
            with self.subTest(dropped_retirement=code):
                self.assertNotEqual(reconciliation_problems(K_MULTIHIT_FAMILY, codes, dropped), [])
            with self.subTest(silently_kept=code):
                self.assertNotEqual(reconciliation_problems(K_MULTIHIT_FAMILY, codes | {code}), [])
        for code in FORBIDDEN_CODES:
            with self.subTest(forbidden=code):
                self.assertNotEqual(reconciliation_problems(K_MULTIHIT_FAMILY, codes | {code}), [])
        self.assertNotEqual(reconciliation_problems(K_MULTIHIT_FAMILY, codes - {'SAVED_MULTIHIT_QUEUED_MEMBER'}), [])
        self.assertNotEqual(reconciliation_problems(K_MULTIHIT_FAMILY, codes | {'MULTIHIT_UNDECLARED_NEW_CODE'}), [])
        self.assertNotEqual(reconciliation_problems(K_MULTIHIT_FAMILY[:1], codes), [])
        self.assertNotEqual(reconciliation_problems(K_MULTIHIT_FAMILY, codes - {'CONTACT_MULTIHIT'}), [])
        self.assertNotEqual(reconciliation_problems(K_MULTIHIT_FAMILY, codes | {'SAVED_RESIDUAL_TIES_UNBOUND'}), [])


class StepRecordTests(unittest.TestCase):
    """Wave-2 records chain from the ACCEPTED wave-1 binding digest; the old wave is not recalculated."""

    def test_records_chain_from_the_wave1_binding_digest(self):
        records = w2_step_records()
        self.assertEqual([r['step'] for r in records], ['K', 'W05'])
        self.assertEqual(records[0]['predecessor'], manifest.FROZEN_STEP_DIGESTS['W13-binding'])
        self.assertEqual(w2_link_problems(records), [])
        self.assertEqual(records[0]['layout'], {k: list(v) for k, v in K_LAYOUT.items()})
        self.assertEqual(records[-1]['layout'], {k: list(v) for k, v in current_layout2().items()})
        self.assertEqual(records[-1]['conditioned_identity']['keyword_only'], ['saved_residual_ties', 'saved_multihit'])
        self.assertEqual(records[-1]['conditioned_identity']['capsule_fields'], list(manifest.BASE['capsule_fields']))

    def test_broken_links_and_edited_records_are_rejected(self):
        records = w2_step_records()
        relinked = [dict(r) for r in records]
        relinked[1]['predecessor'] = manifest.FROZEN_STEP_DIGESTS['W13-binding']
        self.assertNotEqual(w2_link_problems(relinked), [])
        edited = [dict(r) for r in records]
        edited[1]['layout'] = {**edited[1]['layout'], 'move_table': edited[1]['layout']['move_table'][:-1]}
        self.assertNotEqual(w2_link_problems(edited), [])
        self.assertNotEqual(w2_link_problems(records[::-1]), [])
        other = w2_step_records(commits={'K': K_COMMIT, 'W05': 'f' * 40})
        self.assertNotEqual(other[1]['digest'], records[1]['digest'])     # the commit id is part of the record

    def test_frozen_w2_step_digests(self):
        """PLACEHOLDER: FAILS until the pin step installs W05_STRUCTURAL_COMMIT and the accepted DIGEST_COMMAND output."""
        missing = [m for m in placeholder_problems() if m != 'W2_PLANNER_BOUNDARY_DIGEST']
        if missing:
            self.fail(f'PLACEHOLDER NOT INSTALLED (reviewer-gated pin step): {missing}; then {DIGEST_COMMAND}')
        self.assertEqual({r['step']: r['digest'] for r in w2_step_records()}, FROZEN_W2_STEP_DIGESTS)


class W05EnrolmentTests(unittest.TestCase):
    """Ruling Q10. EXPECTED TO FAIL BEFORE THE PIN STEP: held_extra, markers and multihit enter the three module lists,
    the four domain/kernel pin tables (35 -> 38) and the frame-witness closure (98 -> 101) only at the reviewer-gated
    pin step; tests/_source_pins.py PIN_COUNTS follows there. The W13 seven-site test
    (tests/test_gpu_engine_gen3_int_wave1_enrolment.py) is preserved, not replaced."""

    def test_w05_modules_enrolled_at_every_site(self):
        self.assertEqual(enrolment_problems(live_enrolment()), [])

    def test_import_census(self):
        """Not pin-dependent: the three are real transition dependencies, and their own engine imports stay inside the
        enrolled closure."""
        state = live_enrolment()
        self.assertTrue(set(W05_MODULES) <= state['imports']['transition.py'])
        domain = set(K_DOMAIN_MODULES) | set(W05_MODULES)
        for module in W05_MODULES:
            with self.subTest(module=module):
                self.assertEqual(state['imports'][module + '.py'] - domain, frozenset())
        for planner in PLANNER_SOURCE_TABLES:
            with self.subTest(planner=planner):
                self.assertIn('held_extra', state['imports'][planner])

    def test_enrolment_checker_negatives(self):
        control = synthetic_enrolment()
        self.assertEqual(enrolment_problems(control), [])

        def mutated(edit):
            state = {key: dict(value) for key, value in control.items()}
            edit(state)
            return state
        first_list, first_table = MODULE_LISTS[0], DOMAIN_TABLES[0]
        cases = {
            'a module missing from one list': lambda s: s['lists'].__setitem__(
                first_list, tuple(n for n in s['lists'][first_list] if n != 'markers')),
            'a module twice': lambda s: s['lists'].__setitem__(first_list, s['lists'][first_list] + ('multihit',)),
            'K order changed': lambda s: s['lists'].__setitem__(
                first_list, tuple(reversed(s['lists'][first_list]))),
            'a pin table missing a module': lambda s: s['tables'].__setitem__(
                first_table, tuple(n for n in s['tables'][first_table] if n != 'held_extra.py')),
            'witness lacks one': lambda s: s['tables'].__setitem__(
                WITNESS_TABLE, s['tables'][WITNESS_TABLE][:-1]),
            'witness count 100': lambda s: s['pin_counts'].__setitem__(WITNESS_TABLE, 100),
            'stale PIN_COUNTS': lambda s: s['pin_counts'].__setitem__(first_table, K_DOMAIN_COUNT),
            'planner SOURCE_PINS lack held_extra': lambda s: s['tables'].__setitem__(
                PLANNER_SOURCE_TABLES['chance_consumers.py'], ('mechanics.py', 'residual_volatiles.py', 'state.py')),
            'planner SOURCE_PINS copy an unread module': lambda s: s['tables'].__setitem__(
                PLANNER_SOURCE_TABLES['phase_d_chance.py'], s['tables'][PLANNER_SOURCE_TABLES['phase_d_chance.py']]
                + ('markers.py',)),
            'a W05 module imports outside the closure': lambda s: s['imports'].__setitem__(
                'multihit.py', frozenset(('held_extra', 'mechanics', 'engine_device_public_hooks'))),
            'transition no longer imports one': lambda s: s['imports'].__setitem__(
                'transition.py', frozenset(('mechanics', 'held_extra', 'multihit'))),
            'residual_volatiles moved': lambda s: s['lists'].__setitem__(first_list, tuple(
                n for n in s['lists'][first_list] if n != 'residual_volatiles') + ('residual_volatiles',)),
        }
        for name, edit in cases.items():
            with self.subTest(mutation=name):
                self.assertNotEqual(enrolment_problems(mutated(edit)), [])


@contextmanager
def mutated_engine_module(target):
    """A temporary copy of gpu_engine whose `target` has one appended line, served to the gates that read their own
    package directory (the wave-1 enrolment test's construction)."""
    from unittest.mock import patch
    from tests.test_gpu_engine_source_pin_refresh import scratch_engine
    from test_gpu_engine_source_pin_gates import ENGINE, READ
    with tempfile.TemporaryDirectory() as scratch:
        engine = scratch_engine(scratch) / 'gpu_engine'
        path = engine / target
        path.write_bytes(READ(path) + b'\n# a mutation of a W05-enrolled module\n')
        mutated = READ(path)
        assert mutated != READ(ENGINE / target)

        def read(self):
            return mutated if self.name == target and self.parent == ENGINE else READ(self)

        with patch.object(Path, 'read_bytes', read):
            yield engine, mutated


class _ReachedNativeBuildCheck(Exception):
    """Raised in place of scripts.engine_build_fingerprint.check: ordinary_law._source_certificate reached its native
    build check, i.e. its domain and mapping pins passed. Never an admission: the build check itself is not run here,
    and tests.test_native_w05_ordinary_admission runs the whole gate against a stamped native build."""


class W05EnrolmentGateTests(unittest.TestCase):
    """Ruling Q10 mutation negatives through the gates themselves. EXPECTED TO FAIL BEFORE THE PIN STEP: until the three
    modules are listed and every held pin is refreshed, a gate names another (stale) module or none of these."""

    def test_domain_gates_refuse_a_mutated_w05_module(self):
        from gpu_engine import chance_consumers as cc, phase_d_chance as pd
        from test_gpu_engine_source_pin_gates import ENGINE
        self.assertIsNone(cc._domain_drift(ENGINE))
        self.assertIsNone(pd._domain_drift(ENGINE))
        for module in W05_MODULES:
            target = module + '.py'
            with self.subTest(module=module), mutated_engine_module(target) as (engine, _):
                self.assertEqual(cc._domain_drift(engine), target)
                self.assertEqual(pd._domain_drift(engine), target)

    def test_kernel_and_ordinary_gates_refuse_a_mutated_w05_module(self):
        from gpu_engine import conditional_law as cl, ordinary_law as ol
        cl._source_certificate()
        with mock.patch('scripts.engine_build_fingerprint.check', side_effect=_ReachedNativeBuildCheck):
            with self.assertRaises(_ReachedNativeBuildCheck):
                ol._source_certificate()               # domain and mapping pins pass on the unmutated tree
        for module in W05_MODULES:
            target = module + '.py'
            with self.subTest(module=module), mutated_engine_module(target):
                with self.assertRaisesRegex(ValueError, rf'^CONSUMER_DOMAIN_DRIFT: {re.escape(target)}$'):
                    cl._source_certificate()
                with self.assertRaisesRegex(ValueError, rf'^ORDINARY_CONSUMER_DOMAIN_DRIFT: {re.escape(target)}$'):
                    ol._source_certificate()

    def test_frame_witness_refuses_a_mutated_w05_module(self):
        from gpu_engine import engine_source_frame_witness as witness
        witness._source()
        for module in W05_MODULES:
            target = module + '.py'
            with self.subTest(module=module), mutated_engine_module(target), \
                    self.assertRaisesRegex(ValueError, rf'^ACTUAL_KERNEL_SOURCE_DRIFT: {re.escape(target)}$'):
                witness._source()


# ---------------------------------------------------------------------------------------------------------------------
# Git history (the wave-1 helper and gate).

def _git(*args):
    return manifest._git(*args)


@functools.lru_cache(maxsize=None)
def show(rev, path):
    return _git('show', f'{rev}:{path}')


@functools.lru_cache(maxsize=None)
def layout_at(rev):
    return extract2(lambda path: show(rev, path), tolerant=True)


@functools.lru_cache(maxsize=None)
def w05_prefix_at(rev):
    """layout_at(rev) cut to W05's prefix when it keeps that prefix (a later wave only appended), else the whole layout."""
    layout = layout_at(rev)
    try:
        return prefix_layout2(layout)
    except (LayoutError, TypeError):
        return layout


def mirror_problems_at(rev):
    return mirror_problems(show(rev, PLANNER), show(rev, PLANNER_D))


def first_parent_after(rev, candidate):
    return tuple(_git('rev-list', '--first-parent', '--reverse', f'{rev}..{candidate}').split())


@functools.lru_cache(maxsize=None)
def engine_files_at(rev):
    return tuple(n for n in _git('ls-tree', '--name-only', rev, 'gpu_engine/').split() if n.endswith(('.py', '.cjs')))


def codes_at(rev):
    return frozenset().union(*(codes_in(Path(n).name, show(rev, n)) for n in engine_files_at(rev)))


def planner_boundaries(commits):
    return {step: {path: {'declaration': json.loads(manifest.canonical(supplement.planner_declaration(show(rev, path)))),
                          'multihit': multihit_declaration(show(rev, path))}
                   for path in (PLANNER, PLANNER_D)}
            for step, rev in commits.items()}


def _has_w2_history(candidate):
    try:
        for rev in (K_COMMIT, candidate):
            _git('rev-parse', '--verify', '--quiet', rev + '^{commit}')
        return True
    except (OSError, subprocess.CalledProcessError):
        return False


class W2GitHistoryGateTests(unittest.TestCase):
    def test_the_wave1_gate_is_reused(self):
        self.assertEqual(manifest.REQUIRE_GIT_HISTORY_ENV, 'POKEZERO_REQUIRE_GIT_HISTORY')
        self.assertEqual(manifest.git_history_gate(False, {manifest.REQUIRE_GIT_HISTORY_ENV: '1'}), 'fail')
        self.assertEqual(manifest.git_history_gate(False, {}), 'skip')
        self.assertEqual(candidate_rev({}), 'HEAD')
        self.assertEqual(candidate_rev({CANDIDATE_ENV: K_COMMIT}), K_COMMIT)


class W2GitHistoryTests(unittest.TestCase):
    """Needs the branch history. Wave-1 convention: without it these SKIP (a skip is NOT evidence), and with
    POKEZERO_REQUIRE_GIT_HISTORY=1 they FAIL. With history, a test that needs a placeholder FAILS while it is None."""

    def setUp(self):
        self.candidate = candidate_rev()
        gate = manifest.git_history_gate(_has_w2_history(self.candidate), os.environ)
        if gate == 'fail':
            self.fail(f'GIT HISTORY REQUIRED and missing ({manifest.REQUIRE_GIT_HISTORY_ENV}=1): K {K_COMMIT} or the '
                      f'candidate {self.candidate} does not resolve here')
        if gate == 'skip':
            self.skipTest(f'GIT HISTORY REQUIRED (a skip is not evidence; {manifest.REQUIRE_GIT_HISTORY_ENV}=1 makes it a '
                          'failure); W05_STRUCTURAL_COMMIT-dependent tests also need the pin-step placeholder')

    def structural(self):
        if W05_STRUCTURAL_COMMIT is None:
            self.fail('PLACEHOLDER NOT INSTALLED: W05_STRUCTURAL_COMMIT is None (installed at the reviewer-gated pin step)')
        return _git('rev-parse', W05_STRUCTURAL_COMMIT + '^{commit}').strip()

    def test_k_tree_is_the_wave1_composition(self):
        self.assertEqual(layout_at(K_COMMIT), K_LAYOUT)        # an unreadable structure is None and fails here
        self.assertEqual(mirror_problems_at(K_COMMIT), [])
        self.assertEqual(len(manifest.class_fields(show(K_COMMIT, manifest.TRANSITION), 'ChanceInputs')), K_CHANCE_WIDTH)

    def test_k_storage_is_the_83_field_generation(self):
        k_constants = manifest.module_constants(show(K_COMMIT, manifest.STORAGE))
        live = manifest.module_constants(manifest.read_tree(manifest.STORAGE))
        self.assertEqual(k_constants['STATE_FIELDS'], frozenset(K_LAYOUT['battle_state']))
        self.assertEqual(live['PRE_MULTIHIT_FIELDS'], k_constants['STATE_FIELDS'])      # K's generation preserved
        k_schemas = tuple(k_constants['STATE_SCHEMAS'])
        self.assertEqual(tuple(live['STATE_SCHEMAS'][-len(k_schemas):]), k_schemas)               # and every older one

    def test_exact_first_parent_boundary(self):
        structural = self.structural()
        listed = first_parent_after(K_COMMIT, self.candidate)
        self.assertGreater(len(listed), 0)
        self.assertEqual(listed[0], structural)                                   # the first-parent child of K
        self.assertEqual(_git('rev-parse', structural + '^1').strip(), K_COMMIT)
        self.assertTrue(_git('rev-parse', structural + '^2').strip().startswith(W05_PROVISIONAL_PREFIX))
        changed = [rev for previous, rev in zip((K_COMMIT, *listed), listed) if w05_prefix_at(previous) != w05_prefix_at(rev)]
        self.assertEqual(changed, [structural])               # the ONLY commit that moves anything through W05's prefix

    def test_structural_commit_carries_the_whole_layout(self):
        structural = self.structural()
        self.assertEqual(w2_tree_problems(lambda path: show(structural, path), after_w21=False), [])
        self.assertEqual(layout_at(structural), W05_LAYOUT)

    def test_post_boundary_immobility(self):
        structural = self.structural()
        later = first_parent_after(structural, self.candidate)
        for rev in later:
            with self.subTest(later_commit=rev):
                self.assertEqual(w05_prefix_at(rev), W05_LAYOUT)
                self.assertEqual(mirror_problems_at(rev), [])
        self.assertEqual(current_layout2(), W05_LAYOUT)

    def test_transition_import_delta_from_k(self):
        k_imports = engine_imports(show(K_COMMIT, manifest.TRANSITION))
        w05_imports = engine_imports(show(self.structural(), manifest.TRANSITION))
        self.assertEqual((w05_imports - k_imports, k_imports - w05_imports), (frozenset(W05_MODULES), frozenset()))
        live = engine_imports(manifest.read_tree(manifest.TRANSITION))
        self.assertEqual((live - k_imports, k_imports - live), (frozenset(W05_MODULES + POST_W2_MODULES), frozenset()))

    def test_k_historical_positional_consumers_at_width_10(self):
        k_fields = manifest.class_fields(show(K_COMMIT, manifest.TRANSITION), 'ChanceInputs')
        self.assertEqual(len(k_fields), K_CHANCE_WIDTH)
        sites = []
        for name in engine_files_at(K_COMMIT):
            if name.endswith('.py'):
                sites += supplement.scan_source(show(K_COMMIT, name), Path(name).name)
        # K still zips the ChanceInputs instance in step_with_chance; wave 6 made the live one name-keyed, so that row is in
        # K's inventory only and the live audit (PositionalConsumerTests) refuses it as undeclared.
        self.assertEqual(set(supplement.K_POSITIONAL_CONSUMERS) - set(supplement.POSITIONAL_CONSUMERS),
                         {('transition.py', 'step_with_chance', 'zip-instance:ChanceInputs')})
        self.assertEqual(supplement.audit_problems(sites, supplement.K_POSITIONAL_CONSUMERS, k_fields), [])

    def test_k_refusal_codes_and_none_silently_dropped(self):
        k_codes = codes_at(K_COMMIT)
        family = {c for c in k_codes if W2_CODE_FAMILY in c}
        self.assertEqual(family, set(K_MULTIHIT_FAMILY))
        self.assertEqual([c for c in FORBIDDEN_CODES if c in k_codes], [])
        dropped = set(k_codes) - set(manifest.tree_codes())
        self.assertEqual(dropped, set(W2_REFUSALS['W05']['retire']))     # every other K code is still in the tree

    def test_k_enrolment_is_35_and_98(self):
        k_pin_counts = manifest.module_constants(show(K_COMMIT, 'tests/_source_pins.py'))['PIN_COUNTS']
        state = read_enrolment(lambda name: show(K_COMMIT, 'gpu_engine/' + name), k_pin_counts)
        for site, names in state['lists'].items():
            with self.subTest(site=site):
                self.assertEqual(names, K_DOMAIN_MODULES)
        for site in DOMAIN_TABLES:
            with self.subTest(site=site):
                self.assertEqual((len(state['tables'][site]), k_pin_counts[site]), (K_DOMAIN_COUNT, K_DOMAIN_COUNT))
        self.assertEqual((len(state['tables'][WITNESS_TABLE]), k_pin_counts[WITNESS_TABLE]), (K_WITNESS_COUNT, K_WITNESS_COUNT))
        self.assertNotEqual(enrolment_problems(state), [])                  # K is not the enrolled state

    def test_frozen_w2_planner_boundary_digest(self):
        """PLACEHOLDER: FAILS until the pin step installs W05_STRUCTURAL_COMMIT and PRINT_BOUNDARIES_COMMAND's output."""
        structural = self.structural()
        if W2_PLANNER_BOUNDARY_DIGEST is None:
            self.fail(f'PLACEHOLDER NOT INSTALLED: W2_PLANNER_BOUNDARY_DIGEST is None; {PRINT_BOUNDARIES_COMMAND}')
        boundaries = planner_boundaries({'K': K_COMMIT, 'W05': structural})
        self.assertEqual(manifest.digest(boundaries), W2_PLANNER_BOUNDARY_DIGEST)


def print_digests():
    if W05_STRUCTURAL_COMMIT is None:
        raise SystemExit('W05_STRUCTURAL_COMMIT is None: install the structural commit id first (the records carry it)')
    print(json.dumps({r['step']: r['digest'] for r in w2_step_records()}, indent=1))


def print_planner_boundaries():
    if W05_STRUCTURAL_COMMIT is None:
        raise SystemExit('W05_STRUCTURAL_COMMIT is None: install the structural commit id first')
    boundaries = planner_boundaries({'K': K_COMMIT, 'W05': W05_STRUCTURAL_COMMIT})
    print(json.dumps({'boundaries': boundaries, 'digest': manifest.digest(boundaries)}, indent=1, sort_keys=True))


if __name__ == '__main__':
    if '--print-digests' in sys.argv:
        print_digests()
    elif '--print-planner-boundaries' in sys.argv:
        print_planner_boundaries()
    else:
        unittest.main()
