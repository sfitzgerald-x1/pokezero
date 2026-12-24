"""Prewarm the chance streams the DN2W32 host constructor's pending-residual tail saves (_Residual: six + 13 saved operands)."""
from collections import namedtuple
from functools import lru_cache
from threading import local

import numpy as np

_Inputs = namedtuple("_Inputs", "keys replacement_count")
# Gen 3 batch W05 (wave-2 refit, VERDICT-W05-DESIGN Q3-Q4 "Missing writer scope"): `multihit` appended after K's
# `residual_ties`, so the optimized program carries the third saved operand (phase_d_tail.SAVED_OPERANDS) from the SAME
# sample as the other eight streams. Gen 3 batch W08 (wave-3 integration): `delayed_accuracy` appended the same way.
# Gen 3 batch W06 (wave 5): `lock_fatigue`, the fifth saved operand, appended after it.
# Gen 3 batch W19 (wave 6): `item_pick`, the sixth saved operand, appended after it.
# Gen 3 batch W21 (P8, P9): `quick_claw` and `held_extra` appended after it.
# Gen 3 batch W18 (G8): `crit_third`, the ninth saved operand, appended after it.
# Gen 3 batch W26 (M13): `conversion_type`, the tenth saved operand, appended after it.
# Gen 3 batch W27 (M15.R6 / G9): `bounce_accuracy`, the eleventh saved operand, appended after it.
# Gen 3 batch W25 (M12.R7): `caller_pick` and `metronome` appended last.
_Residual = namedtuple("_Residual", "draws phazing secondary sleep_talk effect shed_skin random_power residual_ties multihit "
                                    "delayed_accuracy lock_fatigue item_pick quick_claw held_extra crit_third conversion_type "
                                    "bounce_accuracy caller_pick metronome")


class _Queue(local):
    active = None


_queue = _Queue()


def consumed(chance):
    return _Residual(*(getattr(chance, field) for field in _Residual._fields))


def _host_inputs(state):
    return (
        type(state.hp) is np.ndarray
        and type(state.keys) is np.ndarray
        and state.keys.shape == (1, 2) and state.keys.dtype == np.uint32
        and type(state.replacement_count) is np.ndarray
        and state.replacement_count.shape == (1,) and state.replacement_count.dtype == np.int32
    )


def sample_chance_inputs(state):
    from . import transition

    active = _queue.active
    if active is not None:
        state_type, device, sampler, program = active
        if (type(state) is state_type and _host_inputs(state)
                and transition.jax.config.jax_default_device == device
                and transition.sample_chance_inputs is sampler):
            try:
                return program(state.keys, state.replacement_count)
            except (AttributeError, TypeError, ValueError, RuntimeError):
                # Only this worker degrades. The original sampler owns the request and any exception.
                _queue.active = None
    return transition.sample_chance_inputs(state)


def _same_output(a, b, device):
    return (
        a is not None and b is not None and type(a) is type(b)
        and a.shape == b.shape and a.dtype == b.dtype and a.aval.weak_type == b.aval.weak_type
        and a.committed == b.committed and a.sharding == b.sharding and a.devices() == b.devices() == {device}
        and np.asarray(a).tobytes() == np.asarray(b).tobytes()
    )


@lru_cache(maxsize=1)
def _program(sampler):
    import jax

    @jax.jit
    def residual_draws(keys, replacement_count):
        return consumed(sampler(_Inputs(keys, replacement_count)))

    return residual_draws


def supported(constructor, device):
    masks = getattr(getattr(constructor, "catalog", None), "masks", None)
    return (
        device == "cpu" and getattr(constructor, "rung", None) == "DN2W32"
        and getattr(constructor, "count", None) == 32
        and getattr(masks, "set_posterior_law", None) == 3 and getattr(masks, "self_moves", False) is True
    )


def warm(constructor, device, mode, state):
    """Run on the serving executor after stock warmup. Return its achieved mode."""
    _queue.active = None
    if mode not in ("warm", "jit") or not supported(constructor, device):
        return "off"
    try:
        return _warm_cpu(mode, state)
    except MemoryError:
        raise
    except Exception:
        # Optional startup only. Stock warmup and serving have their own error paths.
        return "off"


def _warm_cpu(mode, state):
    import jax
    from . import phase_d_protocol_world as world, state as engine, transition

    # Gen 3 batch W05: the startup check also requires the multihit_draws leaf (BattleState 83); an engine without it, or a
    # ChanceInputs without `multihit`, leaves the optimization off and the original sampler serves every request. Gen 3
    # batch W08: likewise delayed_accuracy_draws and `delayed_accuracy`. Gen 3 batch W06: likewise lock_fatigue_draws and
    # `lock_fatigue`. Gen 3 batch W19: likewise item_pick_draws and `item_pick`. Gen 3 batch W21: likewise quick_claw_draw
    # and held_extra_draws. Gen 3 batch W18: and the crit_third_draws leaf, alike. Gen 3 batch W26: likewise
    # conversion_type_draws and `conversion_type`. Gen 3 batch W27: likewise bounce_accuracy_draws and `bounce_accuracy`.
    if (not getattr(world, "HOST_WORLDS", False) or not callable(getattr(world, "_host_arrays", None))
            or not callable(getattr(jax, "block_until_ready", None))
            or not {"effect_draws", "shed_skin_draws", "random_power_draws", "residual_tie_draws",
                    "multihit_draws", "delayed_accuracy_draws", "lock_fatigue_draws",
                    "item_pick_draws", "quick_claw_draw", "held_extra_draws",
                    "crit_third_draws", "conversion_type_draws",
                    "bounce_accuracy_draws", "caller_pick_draws", "metronome_draws"}.issubset(engine.BattleState._fields)
            or not set(_Residual._fields).issubset(getattr(getattr(transition, "ChanceInputs", None), "_fields", ()))
            or getattr(jax.config, "jax_enable_x64", True) or getattr(jax.config, "jax_disable_jit", True)
            or getattr(jax.config, "jax_default_prng_impl", None) != "threefry2x32"):
        return "off"

    cpu, *_ = jax.devices("cpu")
    with jax.default_device(cpu):
        if type(state) is not engine.BattleState or not _host_inputs(state):
            return "off"
        jax.block_until_ready(world._device(state))
        sampler = transition.sample_chance_inputs
        reference = consumed(jax.block_until_ready(sampler(state)))
        if mode == "warm" or any(x is None for x in reference):
            return "warm"

        try:
            residual_draws = _program(sampler)
            result = jax.block_until_ready(residual_draws(state.keys, state.replacement_count))
            if all(_same_output(a, b, cpu) for a, b in zip(reference, result, strict=True)):
                _queue.active = (type(state), cpu, sampler, residual_draws)
                return "jit"
        except (AttributeError, TypeError, ValueError, RuntimeError):
            pass
        return "warm"
