"""Shared reader faults for the December observation parity negative controls (TEST-ONLY; no production module imports
this file).

A comparison between two readers cannot see an error that both readers share. Each fault here reintroduces one known
April-form public rule IDENTICALLY into all three readers:
- D, the device public hooks (engine_device_public_hooks);
- W, the wire owning fold (the gpu_engine public_* ledgers);
- P, the Python belief ledger (pokezero.belief).
The three readers then agree with one another, and only independent expectations (the simulator anchors and the
authored facts) can catch the fault.

install(name) patches module attributes in this process and returns {'fault', 'patched', 'sha256'}:
- patched lists the qualified names it replaced;
- sha256 is over this file's bytes and the fault name.
Call it BEFORE anything is traced or compiled: a jitted program that has already captured a reader keeps the clean
reader. Installing the same fault again is a no-op that returns the same record. Installing a second fault in the same
process refuses; use one process per fault.

Faults:
- pp_shared: no Sleep Talk caller Pressure charge (the pre-24c80eef form). D drops caller_move from the device move
  hook, so its caller block never runs. W masks opposing Pressure off for a Sleep-Talk-called record_move, whose own
  charge is already zero, so only the caller's extra disappears. P makes the called-move caller charge a no-op.
- item_shared: a knocked-off Pokemon keeps a received item at its next switch-in or drag-in (no December strip). The
  device and wire strip gates return False. The belief ledger's rule lookup (replay_rules_of) returns a view of the
  registry record whose knocked_off_item reads 'never_received' (the April value); every other field is the record's.
- sleep_shared: the skipped-sleep refund at re-entry instead of at departure (the April timing). Each reader's
  revision rule lookup returns False, which restores the April form in both places.
- prior_shared: a common-mode corruption of a LITERAL law prior, the uniform test prior that replaces K1 on directed
  witnesses only. Every literal prior row that reaches the law's lane tables is distorted identically for the device
  and wire paths: the first positive weight is doubled, the last halved, then the row is renormalised (exact
  Fractions). The support is unchanged; only the weights and lane values move. A swap of two weights would be a no-op
  on a uniform prior, so it is not used. The K1 prior (no literal prior given or registered) passes through
  untouched, so a slice or bridge run is never corrupted. Seams: engine_device_belief.law_source_tables (the device
  belief tables, and the wire posterior features through set_posterior_features) and v5_observation.law_tables (the
  encoder's P1 lanes).
- pin_disjoint: an isolated injection, never a reader change. The simulator cannot produce a disjoint incoming pin,
  because the true variant always fits. At ONE named boundary of ONE named belief witness, the runner calls
  inject_disjoint_pin on the device carry and on the wire state alike. That applies, through the readers' own
  public_belief.narrow_pin, a second incoming pin that is non-empty and disjoint from the standing pin: every pool bit
  outside it. Expected: the standing pin is preserved, the conflict count rises by 1, nothing else changes. The
  Python twin, inject_disjoint_candidates, does the same for the belief ledger at the same boundary: through
  PublicBattleBeliefEngine.narrow_candidate_variants it offers the source-bound variants outside the standing pin.
  install() patches nothing for this fault and only arms the hooks; each hook refuses unless pin_disjoint is installed
  in the process.
item_shared and sleep_shared are declared by their target names on all three readers. install() refuses, naming every
missing target, until the fixed reader code exists in this tree: the knocked-off item strip at switch-in (wire and
device; the belief ledger has it), and the skipped-sleep refund at departure (all three).
"""
from __future__ import annotations

import functools
import hashlib
import importlib
from pathlib import Path

FAULTS = ('pp_shared', 'item_shared', 'sleep_shared', 'prior_shared', 'pin_disjoint')

# fault -> {reader: (module, attribute path)}: the targets each fault replaces. A target that does not exist refuses.
TARGETS = {
    'pp_shared': {
        'D': ('gpu_engine.engine_device_public_hooks', 'move'),
        'W': ('gpu_engine.public_moves', 'record_move'),
        'P': ('pokezero.belief', 'PublicBattleBeliefEngine._charge_called_pressure_pp'),
    },
    # The December knocked-off strip at every arrival. D and W: the gate each reader's strip is called under (patched to
    # False, the April form). P: the strip is inline in the switch-in handler, under the registry record its rule lookup
    # returns, so the seam is that lookup: its record's knocked_off_item reads the April value, every other field unchanged.
    'item_shared': {
        'D': ('gpu_engine.engine_device_public_hooks', 'knocked_item_lost_on_switch_in'),
        'W': ('gpu_engine.public_items', 'knocked_item_lost_on_switch_in'),
        'P': ('pokezero.belief', 'replay_rules_of'),
    },
    # The December refund at departure, in all three readers. The seam is each reader's revision rule lookup, forced
    # False: that restores the April form both ways (no refund at departure, the refund back at re-entry). Replacing
    # only a departure function would leave no refund at all, which is not April.
    'sleep_shared': {
        'D': ('gpu_engine.engine_device_public_hooks', '_sleep_refund_at_departure'),
        'W': ('gpu_engine.public_sleep', 'refund_at_departure'),
        'P': ('pokezero.belief', 'PublicBattleBeliefEngine._sleep_refund_at_departure'),
    },
}

# Further names that must exist for a fault to have something to revert: the strip itself, gated by the targets above.
REQUIRED = {
    'item_shared': (('gpu_engine.engine_device_public_hooks', 'strip_knocked_on_arrival'),
                    ('gpu_engine.public_items', 'strip_knocked_on_arrival')),
    'sleep_shared': (('gpu_engine.engine_device_public_hooks', '_refund_skipped_on_departure'),
                     ('gpu_engine.public_sleep', '_refund_skipped_on_departure'),
                     ('pokezero.belief', 'PublicBattleBeliefEngine._refund_skipped_on_departure'),
                     ('pokezero.belief', 'sleep_refund_at_departure')),
}
# Extra seams patched with a fault, beside its per-reader target: the belief ledger's module-level rule lookup, which
# its per-instance wrapper reads.
ALSO_PATCHED = {'sleep_shared': (('pokezero.belief', 'sleep_refund_at_departure'),)}

TARGETS['pin_disjoint'] = {'narrow_pin': ('gpu_engine.public_belief', 'narrow_pin')}

# prior_shared's seams, by function rather than reader: both readers reach the law tables through them.
TARGETS['prior_shared'] = {'law_source_tables': ('gpu_engine.engine_device_belief', 'law_source_tables'),
                           'law_tables': ('gpu_engine.v5_observation', 'law_tables')}

_INSTALLED: dict = {}


class FaultRefused(RuntimeError):
    pass


def _resolve(module, path):
    obj = importlib.import_module(module)
    owner = obj
    for part in path.split('.'):
        owner, obj = obj, getattr(obj, part, _MISSING)
        if obj is _MISSING:return None, None
    return owner, obj


_MISSING = object()


def _record(name, patched):
    digest = hashlib.sha256(Path(__file__).read_bytes() + b'\0' + name.encode()).hexdigest()
    return dict(fault=name, patched=list(patched), sha256=digest)


def _require(name):
    missing, found = [], {}
    for reader, (module, path) in TARGETS[name].items():
        owner, obj = _resolve(module, path)
        if obj is None:missing.append(f'{reader}: {module}.{path}')
        else:found[reader] = (owner, path.split('.')[-1], obj, f'{module}.{path}')
    for module, path in REQUIRED.get(name, ()):
        if _resolve(module, path)[1] is None:missing.append(f'required: {module}.{path}')
    if missing:
        raise FaultRefused(f'{name}: the fixed reader code is not in this tree, so there is nothing to revert: '
                           + '; '.join(missing))
    return found


def _pp_shared(found):
    owner, attr, move, _ = found['D']

    @functools.wraps(move)
    def device_move(*args, caller_move=None, **kwargs):
        # The caller's Pressure extra (and its copied-slot part) runs only when caller_move is given.
        return move(*args, **kwargs)

    owner_w, attr_w, record_move, _ = found['W']
    import jax.numpy as jnp
    sleep_talk = importlib.import_module('gpu_engine.public_moves').SLEEP_TALK
    none = importlib.import_module('gpu_engine.public_moves').NONE

    @functools.wraps(record_move)
    def wire_record_move(*args, caller=none, opposing_pressure=False, **kwargs):
        # A Sleep-Talk-called move charges its own slot nothing in either form, so with Pressure masked off only the
        # caller's extra (and the matching doubled flag) disappears.
        pressure = jnp.asarray(opposing_pressure, jnp.bool_) & (jnp.asarray(caller, jnp.int32) != sleep_talk)
        return record_move(*args, caller=caller, opposing_pressure=pressure, **kwargs)

    owner_p, attr_p, charge, _ = found['P']

    @functools.wraps(charge)
    def python_charge(self, belief, *args, **kwargs):
        return belief

    return [(owner, attr, device_move), (owner_w, attr_w, wire_record_move), (owner_p, attr_p, python_charge)]


def _item_shared(found):
    owner_d, attr_d, gate_d, _ = found['D']

    @functools.wraps(gate_d)
    def device_gate(*args, **kwargs):
        return False

    owner_w, attr_w, gate_w, _ = found['W']

    @functools.wraps(gate_w)
    def wire_gate(*args, **kwargs):
        return False

    owner_p, attr_p, lookup, _ = found['P']

    class AprilKnocked:
        """The registry record with knocked_off_item read as April's 'never_received'; every other field delegated."""
        __slots__ = ('_record',)

        def __init__(self, record):
            object.__setattr__(self, '_record', record)

        def __getattr__(self, name):
            return 'never_received' if name == 'knocked_off_item' else getattr(self._record, name)

        def __setattr__(self, name, value):
            raise AttributeError('read-only rule record')

    @functools.wraps(lookup)
    def python_lookup(*args, **kwargs):
        record = lookup(*args, **kwargs)
        if not hasattr(record, 'knocked_off_item'):
            raise FaultRefused('item_shared: the belief ledger rule record has no knocked_off_item field')
        return AprilKnocked(record)

    return [(owner_d, attr_d, device_gate), (owner_w, attr_w, wire_gate), (owner_p, attr_p, python_lookup)]


def corrupt_literal_prior(prior):
    """The common-mode corruption: in each species row with two or more positive weights, the first positive weight is
    doubled and the last halved, and the row is renormalised to sum 1 (exact Fractions). Other rows stay. Support is
    unchanged."""
    from fractions import Fraction
    out = {}
    for key, row in prior.items():
        row = [Fraction(w) for w in row];pos = [i for i, w in enumerate(row) if w > 0]
        if len(pos) >= 2:
            row[pos[0]] *= 2;row[pos[-1]] /= 2;total = sum(row);row = [w / total for w in row]
        out[key] = tuple(row)
    return out


def _prior_shared(found):
    # The wire posterior features cache LOGP per (source, prior) in set_posterior_features._LAW_LOGP: a warm cache would
    # keep the clean tables on the wire side. Install only in a fresh process, before anything has filled it.
    features = importlib.import_module('gpu_engine.set_posterior_features')
    if getattr(features, '_LAW_LOGP', None):
        raise FaultRefused('prior_shared: set_posterior_features._LAW_LOGP is already populated; install in a fresh process')
    owner_s, attr_s, law_source_tables, _ = found['law_source_tables']
    belief = importlib.import_module('gpu_engine.engine_device_belief')

    @functools.wraps(law_source_tables)
    def source_tables(source_tables, *, source=None, prior=None):
        literal = prior if prior is not None else belief._LAW_PRIORS.get(source_tables.source_hash)
        if literal is not None:prior = corrupt_literal_prior(literal)
        return law_source_tables(source_tables, source=source, prior=prior)

    owner_l, attr_l, law_tables, _ = found['law_tables']

    @functools.wraps(law_tables)
    def lane_tables(source_tables, source=None, prior=None):
        if prior is not None:prior = corrupt_literal_prior(prior)
        return law_tables(source_tables, source=source, prior=prior)

    return [(owner_s, attr_s, source_tables), (owner_l, attr_l, lane_tables)]


def _pin_disjoint(found):
    global PIN_DISJOINT_AT
    PIN_DISJOINT_AT = _pin_at()
    return []   # the injection is the explicit hook (pre_tick); no reader is patched


def disjoint_incoming(pin, pool):
    """The incoming pin of the control: every source-pool bit outside the standing pin ([...,2] uint32 each)."""
    import jax.numpy as jnp
    return jnp.asarray(pool, jnp.uint32) & ~jnp.asarray(pin, jnp.uint32)


def inject_disjoint_pin(state, pool):
    """Apply the control's disjoint incoming pin to one public_belief.BeliefState through narrow_pin (the readers' own
    rule). Refuses unless pin_disjoint is installed, the standing pin is active, and the incoming pin is non-empty."""
    import jax.numpy as jnp
    if 'pin_disjoint' not in _INSTALLED:raise FaultRefused('inject_disjoint_pin: pin_disjoint is not installed')
    incoming = disjoint_incoming(state.pin, pool)
    if not bool(jnp.all(state.pin_active)) or not bool(jnp.all(jnp.any(incoming != 0, axis=-1))):
        raise FaultRefused('inject_disjoint_pin: needs an active standing pin and a non-empty disjoint incoming pin')
    updated, _ = importlib.import_module('gpu_engine.public_belief').narrow_pin(state, incoming)
    return updated


def inject_disjoint_candidates(engine, key, variants):
    """The Python control: offer `engine` (a pokezero.belief.PublicBattleBeliefEngine) the source-bound `variants` of
    `key`'s species that lie OUTSIDE its standing pin, through narrow_candidate_variants (the ledger's own rule).
    Refuses unless pin_disjoint is installed, a standing pin exists, and the disjoint set is non-empty. Returns the
    ledger's own result (False: the standing pin is kept)."""
    if 'pin_disjoint' not in _INSTALLED:raise FaultRefused('inject_disjoint_candidates: pin_disjoint is not installed')
    from pokezero.belief import variant_identity
    standing = engine._variant_pins.get(key)
    if not standing:raise FaultRefused(f'inject_disjoint_candidates: {key!r} has no standing pin')
    disjoint = [v for v in variants if variant_identity(v) not in standing]
    if not disjoint:raise FaultRefused(f'inject_disjoint_candidates: every variant of {key!r} lies inside the pin')
    return engine.narrow_candidate_variants(key, disjoint, reason='a2 disjoint-pin control')


# The named boundary of the disjoint-pin control: {"case": "<dir>/<scenario>/<case_id>", "step": int, "side": 0|1,
# "physical": 0..5} (the holder), set from the environment variable A2_PIN_DISJOINT_AT (JSON) at install time.
PIN_DISJOINT_AT = None


def pre_tick(role, case, step, value, *, get_belief=None, put_belief=None):
    """The runner's pre-tick carry hook: called on the host before each D tick (role 'D', the collector carry) and each
    W view (role 'W0'/'W1', the owner fold state). With pin_disjoint installed it applies the disjoint incoming pin
    at the named boundary only, on every role alike; otherwise it returns None (unchanged).

    The runner supplies the addressing: get_belief(value, role, side, physical) -> (BeliefState of that one holder, its
    source pool bits) and put_belief(value, role, side, physical, state) -> value with that holder's pin, pin_active and
    conflicts replaced. Nothing else of the carry is touched."""
    if 'pin_disjoint' not in _INSTALLED or PIN_DISJOINT_AT is None:return None
    at = PIN_DISJOINT_AT
    if case != at['case'] or step != at['step']:return None
    if get_belief is None or put_belief is None:raise FaultRefused('pre_tick: the runner must pass get_belief and put_belief')
    state, pool = get_belief(value, role, at['side'], at['physical'])
    return put_belief(value, role, at['side'], at['physical'], inject_disjoint_pin(state, pool))


def _pin_at():
    import json
    import os
    text = os.environ.get('A2_PIN_DISJOINT_AT')
    if not text:raise FaultRefused('pin_disjoint: A2_PIN_DISJOINT_AT (the named boundary) is not set')
    at = json.loads(text)
    if (not isinstance(at, dict) or set(at) != {'case', 'step', 'side', 'physical'} or not isinstance(at['case'], str)
            or type(at['step']) is not int or at['side'] not in (0, 1) or at['physical'] not in range(6)):
        raise FaultRefused(f'pin_disjoint: malformed A2_PIN_DISJOINT_AT {text!r}')
    return at


def _false(original):
    @functools.wraps(original)
    def april(*args, **kwargs):
        return False
    return april


def _sleep_shared(found):
    patches = [(found[r][0], found[r][1], _false(found[r][2])) for r in READERS_ORDER]
    for module, path in ALSO_PATCHED['sleep_shared']:
        owner, obj = _resolve(module, path)
        patches.append((owner, path.split('.')[-1], _false(obj)))
    return patches


READERS_ORDER = ('D', 'W', 'P')


_BUILD = {'pp_shared': _pp_shared, 'item_shared': _item_shared, 'sleep_shared': _sleep_shared, 'prior_shared': _prior_shared,
          'pin_disjoint': _pin_disjoint}


def install(name):
    """Install one shared fault in this process; see the module docstring."""
    if name not in FAULTS:raise FaultRefused(f'unknown fault {name!r}; one of {FAULTS}')
    if _INSTALLED:
        if name in _INSTALLED:return dict(_INSTALLED[name])
        raise FaultRefused(f'{next(iter(_INSTALLED))} is already installed in this process; one fault per process')
    found = _require(name)
    patches = _BUILD[name](found)
    for owner, attr, value in patches:setattr(owner, attr, value)
    names = [] if not patches else [found[r][3] for r in found] + [f'{m}.{p}' for m, p in ALSO_PATCHED.get(name, ())]
    record = _record(name, sorted(names))
    if name == 'pin_disjoint':record['at'] = dict(PIN_DISJOINT_AT)
    _INSTALLED[name] = record
    return dict(record)


def installed():
    """The record of the fault installed in this process, or None."""
    return dict(next(iter(_INSTALLED.values()))) if _INSTALLED else None
