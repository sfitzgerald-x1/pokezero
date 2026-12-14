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
- item_shared: a knocked-off Pokemon keeps a received item at its next switch-in (no December strip).
- sleep_shared: the skipped-sleep refund at re-entry instead of at departure (the April timing).
item_shared and sleep_shared are declared by their target names on all three readers. install() refuses, naming every
missing target, until the fixed reader code exists in this tree: the knocked-off item strip at switch-in (wire and
device; the belief ledger has it), and the skipped-sleep refund at departure (all three).
"""
from __future__ import annotations

import functools
import hashlib
import importlib
from pathlib import Path

FAULTS = ('pp_shared', 'item_shared', 'sleep_shared')

# fault -> {reader: (module, attribute path)}: the targets each fault replaces. A target that does not exist refuses.
TARGETS = {
    'pp_shared': {
        'D': ('gpu_engine.engine_device_public_hooks', 'move'),
        'W': ('gpu_engine.public_moves', 'record_move'),
        'P': ('pokezero.belief', 'PublicBattleBeliefEngine._charge_called_pressure_pp'),
    },
    # The December knocked-off strip: the device and wire names the fixes are to add (checked, not assumed), and the
    # belief ledger's revision rule.
    'item_shared': {
        'D': ('gpu_engine.engine_device_public_hooks', 'knocked_item_strip'),
        'W': ('gpu_engine.public_items', 'knocked_item_strip'),
        'P': ('pokezero.belief', '_SIMULATOR_RULES'),
    },
    # The December refund at departure, in all three readers.
    'sleep_shared': {
        'D': ('gpu_engine.engine_device_public_hooks', 'sleep_refund_at_departure'),
        'W': ('gpu_engine.public_sleep', 'sleep_refund_at_departure'),
        'P': ('pokezero.belief', 'PublicBattleBeliefEngine._sleep_refund_at_departure'),
    },
}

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


def _not_yet(name):
    def build(found):
        raise FaultRefused(f'{name}: targets exist but this fault has not been written against them yet')
    return build


_BUILD = {'pp_shared': _pp_shared, 'item_shared': _not_yet('item_shared'), 'sleep_shared': _not_yet('sleep_shared')}


def install(name):
    """Install one shared fault in this process; see the module docstring."""
    if name not in FAULTS:raise FaultRefused(f'unknown fault {name!r}; one of {FAULTS}')
    if _INSTALLED:
        if name in _INSTALLED:return dict(_INSTALLED[name])
        raise FaultRefused(f'{next(iter(_INSTALLED))} is already installed in this process; one fault per process')
    found = _require(name)
    patches = _BUILD[name](found)
    for owner, attr, value in patches:setattr(owner, attr, value)
    record = _record(name, sorted(found[r][3] for r in found))
    _INSTALLED[name] = record
    return dict(record)


def installed():
    """The record of the fault installed in this process, or None."""
    return dict(next(iter(_INSTALLED.values()))) if _INSTALLED else None
