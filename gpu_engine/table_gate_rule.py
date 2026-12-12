"""The table gate's trigger rule: which changes need the full gate (games replayed through the engine step) on top of
the encoder-only check over the stored fixture, and the instruments that keep the rule complete.

The rule has two parts.

- ``BELIEF_FIELDS`` classifies EVERY field of the belief tables (``engine_device_belief.Tables``): ``fold-read`` (the
  engine step's public hooks or belief fold read it, so only the full gate covers a change to its values),
  ``encoder-only`` (only the encoder reads it; the encoder-only check covers it) or ``exempt`` with a reason. A field
  the schema has and the rule does not classify, or a classification the measured reads contradict, fails closed.
- ``FILES`` classifies the repository files that build the tables and the games or that read the tables: ``step``
  (the engine step reads belief-table data there), ``source`` (the belief tables, the constructed games, or tables
  the step reads are built there), ``encoder`` (encoder-side code and producers; the encoder-only check covers a
  change there) or ``exempt`` with a reason. ``full_gate_required`` lists the changed paths of class step or source.

The classifications are checked from the source towards the lists, not only from the lists towards the source:

- ``trace_reads`` traces a program (the engine step's initialisation and step, or the encoder) with the belief tables
  wrapped so that every attribute access is recorded (field and file), and follows the tables' array leaves through
  the program's jaxpr: every equation that consumes table data is attributed to the innermost repository frame that
  created it. Neither looks at comments or text.
- ``watch_build`` records, while the tables and games are built, every repository function that runs (by its file),
  every repository data file opened and every repository script run as a subprocess.

What the rule cannot see: ``full_gate_required`` reads changed paths, not values. A value-only change that reaches a
fold-read field without touching a classified path (for example a different external simulator checkout, or a new
data file a classified file starts to read) is not flagged by it; the classification of fields says which values need
the full gate, and the change's author must apply it.
"""
from __future__ import annotations

import ast
from contextlib import contextmanager
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SCHEMA_FILE = 'gpu_engine/engine_device_belief.py'
SCHEMA_CLASS = 'Tables'

FOLD, ENCODER_ONLY, EXEMPT = 'fold-read', 'encoder-only', 'exempt'
STEP, SOURCE, ENCODER, EXEMPT_FILE = 'step', 'source', 'encoder', 'exempt'


class Refused(ValueError):
    """The rule's instruments found the rule incomplete or contradicted (fail closed)."""


# ------------------------------------------------------------------------------------------------ the classification

# Every field of engine_device_belief.Tables: (class, reason). fold-read: read in the engine step (initialisation or step
# with the public trackers) as measured by trace_reads. encoder-only: read by the device encoder and not by the step.
# exempt: read by neither in the production preparation; the reason says why it is outside both.
BELIEF_FIELDS = {
    'species_initial_mask': (FOLD, ''),
    'move_mask': (FOLD, ''),
    'ability_mask': (FOLD, ''),
    'item_mask': (FOLD, ''),
    'source_species': (FOLD, ''),
    'variant_valid': (ENCODER_ONLY, ''),
    'variant_ability': (ENCODER_ONLY, ''),
    'variant_item': (ENCODER_ONLY, ''),
    'variant_move': (ENCODER_ONLY, ''),
    'ability_category': (ENCODER_ONLY, ''),
    'item_category': (ENCODER_ONLY, ''),
    'move_category': (ENCODER_ONLY, ''),
    'engine_ability': (FOLD, ''),
    'engine_item': (ENCODER_ONLY, ''),
    'engine_move': (ENCODER_ONLY, ''),
    'max_pp': (ENCODER_ONLY, ''),
    'spreads': (ENCODER_ONLY, ''),
    'spread_status': (ENCODER_ONLY, ''),
    'base_stats': (ENCODER_ONLY, ''),
    'info_present': (ENCODER_ONLY, ''),
    'exact_hp': (ENCODER_ONLY, ''),
    'flying': (ENCODER_ONLY, ''),
    'trapper': (ENCODER_ONLY, ''),
    'early_bird': (FOLD, ''),
    'levitate': (ENCODER_ONLY, ''),
    'species_types': (FOLD, ''),
    'public_move': (FOLD, ''),
    'source_move_evidence': (FOLD, ''),
    'public_foe_targeted': (FOLD, ''),
    'public_pressure': (FOLD, ''),
    'standing_pins_enabled': (ENCODER_ONLY, ''),
    'nonproc_items': (FOLD, ''),
    'self_moves': (ENCODER_ONLY, ''),
    'posterior': (FOLD, 'None in the production preparation; the step reads its presence'),
    'law': (FOLD, 'scalar law version; the step and the encoder read it'),
    'law_valid': (FOLD, ''),
    'law_logp': (ENCODER_ONLY, ''),
    'law_p1': (ENCODER_ONLY, ''),
    'law_count': (ENCODER_ONLY, ''),
    'law_strike': (FOLD, "law 3's strike tables, read by the device fold"),
    'stall_moves': (FOLD, ''),
}

MECHANICS = ('engine mechanics: the build runs it to make the engine\'s own tables, which no table bundle carries, and the '
             'step does not read belief-table data here; a change to it changes games, not tables, which a replay refuses '
             '(drift) and the engine fidelity tests cover')

# Repository files: (class, note). See the module docstring.
FILES = {
    # step: the engine step (initialisation or step) reads or computes on belief-table data here.
    'gpu_engine/absorption.py': (STEP, ''),
    'gpu_engine/combat.py': (STEP, ''),
    'gpu_engine/device_set_posterior.py': (STEP, ''),
    'gpu_engine/device_set_posterior_out.py': (STEP, ''),
    'gpu_engine/engine_device_law.py': (STEP, ''),
    'gpu_engine/engine_device_negative_items.py': (STEP, ''),
    'gpu_engine/engine_device_public_hooks.py': (STEP, ''),
    'gpu_engine/engine_device_public_port.py': (STEP, ''),
    'gpu_engine/engine_device_visible_belief.py': (STEP, ''),
    'gpu_engine/items.py': (STEP, ''),
    'gpu_engine/lane_index.py': (STEP, ''),
    'gpu_engine/mechanics.py': (STEP, ''),
    'gpu_engine/public_belief.py': (STEP, ''),
    'gpu_engine/solar_beam.py': (STEP, ''),
    'gpu_engine/variable_moves.py': (STEP, ''),
    'gpu_engine/weather.py': (STEP, ''),
    # source: the table and game build runs, opens or starts it (tables the step or the encoder reads, or the games).
    'gpu_engine/engine_device_belief.py': (SOURCE, ''),
    'gpu_engine/engine_device_features.py': (SOURCE, ''),
    'gpu_engine/engine_device_observation.py': (SOURCE, ''),
    'gpu_engine/future_state.py': (SOURCE, ''),
    'gpu_engine/gender.py': (SOURCE, ''),
    'gpu_engine/gender_policy.cjs': (SOURCE, ''),
    'gpu_engine/generate_teams.cjs': (SOURCE, ''),
    'gpu_engine/private_actions.py': (SOURCE, ''),
    'gpu_engine/private_self_moves.py': (SOURCE, ''),
    'gpu_engine/private_team.py': (SOURCE, ''),
    'gpu_engine/public_abilities.py': (SOURCE, ''),
    'gpu_engine/public_active.py': (SOURCE, ''),
    'gpu_engine/public_belief_features.py': (SOURCE, ''),
    'gpu_engine/public_belief_lifecycle.py': (SOURCE, ''),
    'gpu_engine/public_belief_refresh.py': (SOURCE, ''),
    'gpu_engine/public_context.py': (SOURCE, ''),
    'gpu_engine/public_damage.py': (SOURCE, ''),
    'gpu_engine/public_exact.py': (SOURCE, ''),
    'gpu_engine/public_expected_stats.py': (SOURCE, ''),
    'gpu_engine/public_field.py': (SOURCE, ''),
    'gpu_engine/public_hazard_exposure.py': (SOURCE, ''),
    'gpu_engine/public_item_nonproc.py': (SOURCE, ''),
    'gpu_engine/public_items.py': (SOURCE, ''),
    'gpu_engine/public_moves.py': (SOURCE, ''),
    'gpu_engine/public_mudshot.py': (SOURCE, ''),
    'gpu_engine/public_refresh_stream.py': (SOURCE, ''),
    'gpu_engine/public_sleep.py': (SOURCE, ''),
    'gpu_engine/public_sleep_clause.py': (SOURCE, ''),
    'gpu_engine/public_substitute.py': (SOURCE, ''),
    'gpu_engine/public_switch_evidence.py': (SOURCE, ''),
    'gpu_engine/public_team.py': (SOURCE, ''),
    'gpu_engine/public_tendency.py': (SOURCE, ''),
    'gpu_engine/public_toxic.py': (SOURCE, ''),
    'gpu_engine/public_types.py': (SOURCE, ''),
    'gpu_engine/source_provenance.py': (SOURCE, ''),
    'gpu_engine/state.py': (SOURCE, ''),
    'gpu_engine/team_pool.py': (SOURCE, ''),
    'gpu_engine/transition.py': (SOURCE, ''),
    'gpu_engine/v4_encoder.py': (SOURCE, ''),
    'gpu_engine/v5_device_backend.py': (SOURCE, ''),
    'src/pokezero/category_vocab.py': (SOURCE, ''),
    'src/pokezero/data/gen3_generator_weights.json': (SOURCE, ''),
    'src/pokezero/data/set_posterior_p1_contexts.json': (SOURCE, ''),
    'src/pokezero/determinization.py': (SOURCE, ''),
    'src/pokezero/dex.py': (SOURCE, ''),
    'src/pokezero/gen3_damage.py': (SOURCE, ''),
    'src/pokezero/generator_weights.py': (SOURCE, ''),
    'src/pokezero/live_protocol_actor.py': (SOURCE, ''),
    'src/pokezero/local_showdown.py': (SOURCE, ''),
    'src/pokezero/node_json.py': (SOURCE, ''),
    'src/pokezero/observation.py': (SOURCE, ''),
    'src/pokezero/paths.py': (SOURCE, ''),
    'src/pokezero/posterior_law_flag.py': (SOURCE, ''),
    'src/pokezero/randbat.py': (SOURCE, ''),
    'src/pokezero/randbat_vocab.py': (SOURCE, ''),
    'src/pokezero/set_posterior_law.py': (SOURCE, ''),
    'src/pokezero/set_posterior_tables.py': (SOURCE, ''),
    'src/pokezero/showdown.py': (SOURCE, ''),
    'src/pokezero/tier2.py': (SOURCE, ''),
    'src/pokezero/v5_phasec.py': (SOURCE, ''),
    # encoder: the encoder reads table data here, or the calculator build (v5 calculator and K1 class tables) runs it.
    'gpu_engine/encoder_numeric.py': (ENCODER, ''),
    'src/pokezero/damage_calc.py': (ENCODER, ''),
    'src/pokezero/set_posterior.py': (ENCODER, ''),
    'src/pokezero/v5_calc.py': (ENCODER, ''),
    'src/pokezero/v5_calc_classes.py': (ENCODER, ''),
    'src/pokezero/v5_calc_model.py': (ENCODER, ''),
    'src/pokezero/v5_contract.py': (ENCODER, ''),
    'src/pokezero/v5_model.py': (ENCODER, ''),
    'src/pokezero/v5_worker.py': (ENCODER, ''),
    # exempt: engine mechanics the build runs to make the engine's own tables; no bundle carries those tables.
    'gpu_engine/baton.py': (EXEMPT_FILE, MECHANICS),
    'gpu_engine/critical.py': (EXEMPT_FILE, MECHANICS),
    'gpu_engine/damage_moves.py': (EXEMPT_FILE, MECHANICS),
    'gpu_engine/effects.py': (EXEMPT_FILE, MECHANICS),
    'gpu_engine/encore.py': (EXEMPT_FILE, MECHANICS),
    'gpu_engine/entry.py': (EXEMPT_FILE, MECHANICS),
    'gpu_engine/focus_punch.py': (EXEMPT_FILE, MECHANICS),
    'gpu_engine/forecast.py': (EXEMPT_FILE, MECHANICS),
    'gpu_engine/infatuation.py': (EXEMPT_FILE, MECHANICS),
    'gpu_engine/linked_traps.py': (EXEMPT_FILE, MECHANICS),
    'gpu_engine/phazing.py': (EXEMPT_FILE, MECHANICS),
    'gpu_engine/pressure.py': (EXEMPT_FILE, MECHANICS),
    'gpu_engine/pursuit.py': (EXEMPT_FILE, MECHANICS),
    'gpu_engine/secondary.py': (EXEMPT_FILE, MECHANICS),
    'gpu_engine/self_destruct.py': (EXEMPT_FILE, MECHANICS),
    'gpu_engine/sleep_talk.py': (EXEMPT_FILE, MECHANICS),
    'gpu_engine/sustain.py': (EXEMPT_FILE, MECHANICS),
    'gpu_engine/transform.py': (EXEMPT_FILE, MECHANICS),
    'gpu_engine/table_gate_world.py': (EXEMPT_FILE, 'the gate itself: builds the games and bundles it compares'),
}


def full_gate_required(changed):
    """The changed repository paths (relative, '/'-separated) whose class is step or source: they require the full gate.
    Empty when the encoder-only check over the stored fixture suffices for the paths. Paths only; see the module
    docstring for what this cannot see."""
    return sorted(p for p in changed if FILES.get(p, (None,))[0] in (STEP, SOURCE))


def counts():
    """Counts per class, for the documentation and the report."""
    fields, files = {}, {}
    for c, _ in BELIEF_FIELDS.values():
        fields[c] = fields.get(c, 0) + 1
    for c, _ in FILES.values():
        files[c] = files.get(c, 0) + 1
    return dict(fields=fields, files=files)


# ------------------------------------------------------------------------------------------------ the schema

def schema_fields(root=ROOT, path=SCHEMA_FILE, name=SCHEMA_CLASS):
    """The belief-table schema read from the source with the AST: the annotated fields of ``class Tables``, in order."""
    tree = ast.parse((Path(root) / path).read_text())
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == name:
            fields = [s.target.id for s in node.body if isinstance(s, ast.AnnAssign) and isinstance(s.target, ast.Name)]
            if fields:
                return tuple(fields)
    raise Refused(f'no class {name} with annotated fields in {path}')


def check_fields(schema, classes, *, fold_reads=None, encoder_reads=None, fold_complete=True):
    """Refuse unless ``classes`` classifies every schema field and nothing else, every class is known and every
    exemption gives a reason. With the measured reads: a field the step reads must be fold-read; an encoder-only field
    must be read by the encoder and not by the step; an exempt field must be read by neither; and, when the step's
    measurement is complete (``fold_complete``: the engine step traced, not only its initialisation), a fold-read field
    must be read by the step."""
    problems = []
    unclassified = [f for f in schema if f not in classes]
    if unclassified:
        problems.append('unclassified belief-table field(s): ' + ', '.join(unclassified))
    stale = sorted(set(classes) - set(schema))
    if stale:
        problems.append('classified field(s) not in the schema: ' + ', '.join(stale))
    for f, value in classes.items():
        kind, reason = value
        if kind not in (FOLD, ENCODER_ONLY, EXEMPT):
            problems.append(f'{f}: unknown class {kind!r}')
        if kind == EXEMPT and not (reason or '').strip():
            problems.append(f'{f}: an exemption needs a reason')
    if fold_reads is not None and encoder_reads is not None:
        for f in schema:
            if f not in classes:
                continue
            kind = classes[f][0]
            measured = FOLD if f in fold_reads else ENCODER_ONLY if f in encoder_reads else EXEMPT
            if measured == FOLD and kind != FOLD:
                problems.append(f'{f}: classified {kind}, measured fold-read')
            elif kind == ENCODER_ONLY and measured != ENCODER_ONLY:
                problems.append(f'{f}: classified encoder-only, measured {measured}')
            elif kind == EXEMPT and measured != EXEMPT:
                problems.append(f'{f}: classified exempt, measured {measured}')
            elif kind == FOLD and measured != FOLD and fold_complete:
                problems.append(f'{f}: classified fold-read, measured {measured}')
    if problems:
        raise Refused('belief-table classification: ' + '; '.join(problems))


def check_files(classes, *, step=None, build=None, encoder=None, calculator=None, step_complete=True, root=ROOT):
    """Refuse unless every classified file exists and every exemption gives a reason, and (for each measured set given)
    every file seen is classified in a class that covers it: the step's readers as step; the files the table and game
    build runs, opens or starts as step, source or exempt; the encoder's readers and the calculator build's files in any
    class. From the lists towards the source (when every set is given): every source file is touched by the build,
    every encoder file by the encoder or the calculator build, every exempt file by some measurement, and, when the
    step's measurement is complete (``step_complete``), every step file by the step."""
    problems = []
    for path, value in classes.items():
        kind, note = value
        if kind not in (STEP, SOURCE, ENCODER, EXEMPT_FILE):
            problems.append(f'{path}: unknown class {kind!r}')
        if kind == EXEMPT_FILE and not (note or '').strip():
            problems.append(f'{path}: an exemption needs a reason')
        if not (Path(root) / path).is_file():
            problems.append(f'{path}: no such file')
    allowed = dict(step=(STEP,), build=(STEP, SOURCE, EXEMPT_FILE), encoder=(STEP, SOURCE, ENCODER, EXEMPT_FILE),
                   calculator=(STEP, SOURCE, ENCODER, EXEMPT_FILE))
    seen = dict(step=step, build=build, encoder=encoder, calculator=calculator)
    for name, files in seen.items():
        if files is None:
            continue
        for path in sorted(files):
            kind = classes.get(path, (None,))[0]
            if kind not in allowed[name]:
                problems.append(f'{path}: seen in the {name} measurement, classified {kind or "nowhere"}'
                                f' (needs {" or ".join(allowed[name])})')
    if all(v is not None for v in seen.values()):
        touched = set(step) | set(build) | set(encoder) | set(calculator)
        for path, (kind, _) in classes.items():
            if kind == STEP and step_complete and path not in step:
                problems.append(f'{path}: classified step, but the step reads no belief-table data there')
            if kind == SOURCE and path not in build:
                problems.append(f'{path}: classified source, but the build neither runs nor reads it')
            if kind == ENCODER and path not in set(encoder) | set(calculator):
                problems.append(f'{path}: classified encoder, but neither the encoder nor the calculator build touches it')
            if kind == EXEMPT_FILE and path not in touched:
                problems.append(f'{path}: exempt, but nothing measured touches it')
    if problems:
        raise Refused('file classification: ' + '; '.join(problems))


# ------------------------------------------------------------------------------------------------ reads of a program

def _relative(filename, root=ROOT):
    try:
        path = Path(filename).resolve()
        return path.relative_to(Path(root).resolve()).as_posix()
    except (ValueError, OSError):
        return None


def _repository_file(filename, root=ROOT):
    rel = _relative(filename, root)
    if rel is None or not rel.endswith('.py'):
        return None
    return rel


_WATCHED = {}


def watched(tables, log):
    """``tables`` (a NamedTuple instance) as an instance of a subclass that records every attribute access to one of its
    fields in ``log`` (a set of (field, repository file of the accessing frame)). Iteration, flattening and _replace
    keep the subclass and record nothing; jax rebuilds it from its type."""
    base = type(tables)
    key = (base, id(log))
    if hasattr(log, 'sink'):
        key = (base, id(log.sink), log.prefix)
    if key not in _WATCHED:
        fields = frozenset(base._fields)

        def __getattribute__(self, name, _fields=fields, _log=log):
            if name in _fields:
                frame = sys._getframe(1)
                _log.add((name, _repository_file(frame.f_code.co_filename) or '<outside>'))
            return base.__getattribute__(self, name)
        _WATCHED[key] = type(base.__name__, (base,), dict(__getattribute__=__getattribute__, __slots__=()))
    return _WATCHED[key](*tuple(tables))


def _is_jaxpr(v):
    return hasattr(v, 'eqns') and hasattr(v, 'invars') and hasattr(v, 'outvars')


def _open(v):
    """The open jaxpr of a Jaxpr or ClosedJaxpr parameter, else None."""
    if _is_jaxpr(v):
        return v
    inner = getattr(v, 'jaxpr', None)
    return inner if _is_jaxpr(inner) else None


def _subjaxprs(eqn):
    out = []
    for name, value in eqn.params.items():
        values = value if isinstance(value, (tuple, list)) else (value,)
        for v in values:
            sub = _open(v)
            if sub is not None:
                out.append((name, sub))
    return out


def _innermost_file(eqn, root):
    """The repository file of the innermost frame of the Python stack that created ``eqn`` (frames outside the repository,
    jax's own included, are skipped)."""
    tb = getattr(eqn.source_info, 'traceback', None)
    if tb is None:
        raise Refused('the trace recorded no source locations; the rule cannot attribute reads')
    codes, _ = tb.raw_frames()
    for code in codes:
        rel = _repository_file(code.co_filename, root)
        if rel is not None:
            return rel
    return None


class _Taint:
    """Forward propagation of label bitmasks through a jaxpr (union over each equation's inputs), with fixpoints for
    loops, recording for each equation that consumes labelled data its innermost repository frame's file."""

    def __init__(self, root):
        self.root = root
        self.files = {}          # file -> union of labels consumed there
        self._attributed = {}    # id(eqn) -> file (cache)
        self._memo = {}          # (id(jaxpr), input masks) -> output masks: a body with the same labels is walked once
        self.walked, self.depth, self.progress = 0, 0, None

    def note(self, eqn, mask):
        key = id(eqn)
        if key not in self._attributed:
            self._attributed[key] = _innermost_file(eqn, self.root) or '<outside>'
        f = self._attributed[key]
        self.files[f] = self.files.get(f, 0) | mask

    def run(self, jaxpr, masks):
        if not any(masks):
            return [0] * len(jaxpr.outvars)   # no labelled input: nothing in this body consumes table data
        key = (id(jaxpr), tuple(masks))
        if key in self._memo:
            return self._memo[key][1]
        outs = self._run(jaxpr, masks)
        self._memo[key] = (jaxpr, outs)    # the jaxpr is kept alive so its id is not reused
        return outs

    def _run(self, jaxpr, masks):
        self.depth += 1
        try:
            return self._walk(jaxpr, masks)
        finally:
            self.depth -= 1

    def _walk(self, jaxpr, masks):
        env = {}       # id(var) -> label mask; literals and unlabelled vars are absent (mask 0)
        get = env.get
        for v, m in zip(jaxpr.invars, masks):
            env[id(v)] = m
        for eqn in jaxpr.eqns:
            self.walked += 1
            if self.progress is not None and self.walked % 200000 == 0:
                self.progress(f'flow: {self.walked} equations walked, depth {self.depth}, {len(self._memo)} bodies memoised')
            ins = [get(id(v), 0) for v in eqn.invars]
            anyin = 0
            for m in ins:
                anyin |= m
            if not anyin:
                continue            # outputs of an equation with no labelled input carry no label (the env default)
            self.note(eqn, anyin)
            outs = self.equation(eqn, ins, anyin)
            for v, m in zip(eqn.outvars, outs):
                if m:
                    env[id(v)] = m
        return [get(id(v), 0) for v in jaxpr.outvars]

    def equation(self, eqn, ins, anyin):
        n = len(eqn.outvars)
        subs = _subjaxprs(eqn)
        if not subs:
            return [anyin] * n
        name = eqn.primitive.name
        p = eqn.params
        if name == 'cond':
            pred, ops = ins[0], ins[1:]
            outs = [0] * n
            for _, sub in subs:
                if len(sub.invars) != len(ops):
                    return self.generic(subs, anyin, n)
                for k, m in enumerate(self.run(sub, ops)):
                    outs[k] |= m
            return [m | pred for m in outs]
        if name == 'while' and 'cond_nconsts' in p and 'body_nconsts' in p:
            cn, bn = p['cond_nconsts'], p['body_nconsts']
            cond, body = _open(p['cond_jaxpr']), _open(p['body_jaxpr'])
            cconst, bconst, carry = ins[:cn], ins[cn:cn + bn], list(ins[cn + bn:])
            for _ in range(64):
                pred = 0
                for m in self.run(cond, cconst + carry):
                    pred |= m
                body_out = self.run(body, bconst + carry)
                new = [a | b | pred for a, b in zip(carry, body_out)]
                if new == carry:
                    break
                carry = new
            return carry
        if name == 'scan' and 'num_consts' in p and 'num_carry' in p:
            nc, nk = p['num_consts'], p['num_carry']
            body = _open(p['jaxpr'])
            consts, carry, xs = ins[:nc], list(ins[nc:nc + nk]), ins[nc + nk:]
            out = None
            for _ in range(64):
                out = self.run(body, consts + carry + xs)
                new = [a | b for a, b in zip(carry, out[:nk])]
                if new == carry:
                    break
                carry = new
            return carry + out[nk:]
        if len(subs) == 1 and len(subs[0][1].invars) == len(ins) and len(subs[0][1].outvars) == n:
            return self.run(subs[0][1], ins)
        return self.generic(subs, anyin, n)

    def generic(self, subs, anyin, n):
        # Unknown higher-order primitive: every output depends on every input; its bodies are walked with every input
        # labelled by the union, so their consumers are still attributed.
        for _, sub in subs:
            self.run(sub, [anyin] * len(sub.invars))
        return [anyin] * n


def trace_reads(fn, labelled, *args, root=ROOT, progress=None):
    """Trace ``fn(entries, *args)`` to a jaxpr without compiling it (make_jaxpr). ``labelled`` is a list of (name, tree).
    A NamedTuple tree is wrapped by ``watched`` (its attribute reads are recorded) and each of its top-level fields gets
    its own label ``name.field``; any other tree gets one label ``name``. Array leaves are traced arguments carrying
    their label; every other leaf (None, Python scalars) is static. ``fn`` receives the rebuilt trees as a list.

    Returns dict(labels: [label], accessed: {(label, file)} for attribute reads of the wrapped trees' fields,
    files: {file: bitmask of the labels consumed by equations created there}, outputs: [bitmask per flattened output
    leaf], equations: the top-level equation count)."""
    import jax
    import numpy as np
    log, labels, entries, slots = set(), [], [], []
    for name, tree in labelled:
        if hasattr(tree, '_fields'):
            parts = [(f'{name}.{f}', getattr(tree, f)) for f in tree._fields]
            wrapped = watched(tree, _Prefixed(log, name))
        else:
            parts, wrapped = [(name, tree)], tree
        bits = []
        for label, part in parts:
            labels.append(label)
            bits.extend([len(labels) - 1] * len(jax.tree.leaves(part, is_leaf=lambda x: x is None)))
        leaves, structure = jax.tree.flatten(wrapped, is_leaf=lambda x: x is None)
        if len(leaves) != len(bits):
            raise Refused(f'trace: the leaves of {name} do not follow its fields')
        dynamic = [isinstance(x, (jax.Array, np.ndarray)) for x in leaves]
        entries.append((structure, dynamic, [None if d else x for d, x in zip(dynamic, leaves)]))
        slots.extend((bit, x) for bit, d, x in zip(bits, dynamic, leaves) if d)

    def run(arrays, *inner):
        it = iter(arrays)
        rebuilt = [jax.tree.unflatten(structure, [next(it) if d else s for d, s in zip(dynamic, static)])
                   for structure, dynamic, static in entries]
        return fn(rebuilt, *inner)
    import time
    arrays = [x for _, x in slots]
    started = time.monotonic()
    closed = jax.make_jaxpr(run)(arrays, *args)
    traced = time.monotonic()
    jaxpr = getattr(closed, 'jaxpr', closed)
    masks = [1 << bit for bit, _ in slots] + [0] * len(jax.tree.leaves(args))
    if len(masks) != len(jaxpr.invars):
        raise Refused('trace: unexpected argument structure')
    taint = _Taint(root)
    taint.progress = progress
    if progress is not None:
        progress(f'traced: {len(jaxpr.eqns)} top-level equations in {traced - started:.1f} s')
    outputs = taint.run(jaxpr, masks)
    return dict(labels=labels, accessed=set(log), files=taint.files, outputs=outputs, equations=len(jaxpr.eqns),
                seconds=dict(trace=round(traced - started, 1), flow=round(time.monotonic() - traced, 1)), walked=taint.walked)


class _Prefixed:
    """A set-like sink for ``watched`` that records (prefix.field, file)."""

    def __init__(self, sink, prefix):
        self.sink, self.prefix = sink, prefix

    def add(self, item):
        self.sink.add((f'{self.prefix}.{item[0]}', item[1]))


def reads(result, prefix):
    """(fields, files) a ``trace_reads`` result shows read under the entry ``prefix``: the fields read by attribute or
    consumed by an equation, and the repository files that read or consumed them."""
    fields, files = set(), set()
    head = prefix + '.'
    for label, file in result['accessed']:
        if label.startswith(head):
            fields.add(label[len(head):])
            if file != '<outside>':
                files.add(file)
    wanted = 0
    for k, label in enumerate(result['labels']):
        if label.startswith(head) or label == prefix:
            wanted |= 1 << k
    for file, mask in result['files'].items():
        if mask & wanted:
            for k, label in enumerate(result['labels']):
                if mask >> k & 1 and label.startswith(head):
                    fields.add(label[len(head):])
            if file != '<outside>':
                files.add(file)
    return fields, files


# ------------------------------------------------------------------------------------------------ the build

@contextmanager
def watch_build(root=ROOT):
    """Record what building tables and games touches in the repository: ``seen['functions']`` the files of every
    repository function that ran, ``seen['data']`` every repository file opened, ``seen['scripts']`` every repository
    file passed to a subprocess. Module bodies, and functions they call while a module is being imported, are not
    counted: what an import runs depends on which modules were imported before, not on what the build does."""
    seen = dict(functions=set(), data=set(), scripts=set())
    root = Path(root).resolve()
    state = _AUDIT.setdefault('state', dict(active=None))
    state['active'] = (seen, root)
    if not _AUDIT.get('installed'):
        sys.addaudithook(_audit)
        _AUDIT['installed'] = True
    monitoring = getattr(sys, 'monitoring', None)
    tool = None
    if monitoring is not None:
        for candidate in (4, 3, 2, 1):
            if monitoring.get_tool(candidate) is None:
                tool = candidate
                break
    if tool is not None:
        monitoring.use_tool_id(tool, 'table_gate_rule')
        monitoring.restart_events()

        def start(code, offset):
            if not code.co_flags & 0x1:     # CO_OPTIMIZED: functions, not module or class bodies
                return monitoring.DISABLE
            rel = _repository_file(code.co_filename, root)
            if rel is None:
                return monitoring.DISABLE
            if _importing(sys._getframe(1)):
                return None                 # run by an import, not by the build: look again at its next call
            seen['functions'].add(rel)
            return monitoring.DISABLE
        monitoring.register_callback(tool, monitoring.events.PY_START, start)
        monitoring.set_events(tool, monitoring.events.PY_START)
        try:
            yield seen
        finally:
            monitoring.set_events(tool, 0)
            monitoring.register_callback(tool, monitoring.events.PY_START, None)
            monitoring.free_tool_id(tool)
            state['active'] = None
    else:
        codes = {}

        def profile(frame, event, arg):
            if event == 'call':
                code = frame.f_code
                if code not in codes and code.co_flags & 0x1:
                    rel = _repository_file(code.co_filename, root)
                    if rel is not None and not _importing(frame.f_back):
                        codes[code] = True
                        seen['functions'].add(rel)
        previous = sys.getprofile()
        sys.setprofile(profile)
        try:
            yield seen
        finally:
            sys.setprofile(previous)
            state['active'] = None


_AUDIT = {}


def _importing(frame):
    """Whether ``frame`` runs inside an import (a module body executing under importlib)."""
    while frame is not None:
        if frame.f_code.co_filename.startswith('<frozen importlib'):
            return True
        frame = frame.f_back
    return False


def _audit(event, args):
    state = _AUDIT.get('state')
    active = state and state['active']
    if not active:
        return
    seen, root = active
    try:
        if event == 'open' and args and isinstance(args[0], (str, os.PathLike)):
            rel = _relative(args[0], root)
            if rel is not None and not rel.endswith('.pyc') and '__pycache__' not in rel:
                seen['data'].add(rel)
        elif event == 'subprocess.Popen' and len(args) > 1:
            for a in args[1] or ():
                if isinstance(a, (str, os.PathLike)) and os.path.isfile(a):
                    rel = _relative(a, root)
                    if rel is not None:
                        seen['scripts'].add(rel)
    except Exception:   # noqa: BLE001 - an audit hook must never raise
        pass


def build_files(seen, *, imported_only=()):
    """The repository files a ``watch_build`` record touched: functions run, data opened (Python sources read by an
    import excluded) and scripts run."""
    data = {p for p in seen['data'] if not p.endswith('.py')}
    return set(seen['functions']) | data | set(seen['scripts'])
