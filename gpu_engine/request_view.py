"""Player-view switch legality helpers over already-admitted engine tables.

The engine kernel keeps execution legality (``transition.action_mask``) as its validity check.
Wrappers for declared December contracts show the model the simulator's request mask until a
hidden-trap switch attempt is refused, then show execution legality for that seat's retry tick.
No table constructor, no source selection, and no admission flag lives here.

Module import is pure stdlib (no JAX or engine transition import until ``request_mask`` or
``shown_mask`` is called), so metadata/table-admission helpers stay import-light.
"""
from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import jax
    from . import state as state_module, transition

EXECUTION = 'execution'
REQUEST = 'request'
SWITCH_LEGALITY_VALUES = (EXECUTION, REQUEST)
_MISSING = object()


def instance_switch_legality(obj: object, *, default: object = _MISSING) -> object:
    """Read ``switch_legality`` strictly from ``obj``'s instance state without falling back to a
    class default (e.g. a dataclass default ``switch_legality = 'execution'`` after
    ``object.__delattr__``)."""
    if obj is None:
        return default
    try:
        inst_dict = object.__getattribute__(obj, '__dict__')
    except AttributeError:
        inst_dict = None
    if isinstance(inst_dict, dict):
        return inst_dict['switch_legality'] if 'switch_legality' in inst_dict else default
    return getattr(obj, 'switch_legality', default)


def check_switch_legality(value: object, *, context: str = 'request_view') -> str:
    """Validate an exact ``'execution'`` or ``'request'`` switch-legality convention."""
    if type(value) is not str or value not in SWITCH_LEGALITY_VALUES:
        raise ValueError(
            f"{context}: switch_legality must be exact 'execution' or 'request', got {value!r}"
        )
    return value


def switch_legality_of(observation_tables: object, *, context: str = 'request_view') -> str:
    """Read and validate ``observation_tables.features.switch_legality`` from the instance."""
    features = getattr(observation_tables, 'features', None)
    value = instance_switch_legality(features, default=None)
    return check_switch_legality(value, context=context)


def request_mask(state: state_module.BattleState, table: transition.MoveTable) -> jax.Array:
    """The simulator's ordinary request mask: ``legal_actions`` minus visible Shadow Tag traps only.

    Arena Trap and Magnet Pull are hidden traps in Gen 3 Showdown requests (``maybeTrapped``) and
    stay legal in ``request_mask`` until a switch attempt is refused. Forced replacements, fainted
    actives, and ``table.combat is None`` match ``transition.action_mask`` identically.

    Gen 3 batch W10 (WIRE-RULINGS M08.R1, restrictions.mask_terms): with the restriction table the
    move lanes are the simulator's OBSERVED request (``transition.observed_action_mask``): Taunt and
    Torment are visible and shown disabled, while a foe's Imprison is hidden (the singles active is
    the last active, sim/pokemon.ts:1046-1048), so the private validator set never leaks here.
    ``transition.action_mask`` keeps the private set.
    """
    import jax.numpy as jnp
    from . import state as state_mod

    base = state_mod.legal_actions(state)
    # A table without the field (a test double carrying only ``combat``) has no restriction rows.
    if getattr(table, 'restrictions', None) is not None:
        from . import transition as transition_mod
        observed, _ = transition_mod.observed_action_mask(state, table)
        base = jnp.concatenate((observed[..., :4], base[..., 4:]), axis=-1)
    if table.combat is None:
        return base
    rows = jnp.arange(state.hp.shape[0])[:, None]
    sides = jnp.arange(2)[None, :]
    hp = state.hp[rows, sides, state.active]
    foe_ability = state.ability[rows, sides, state.active][:, ::-1]
    visible = table.combat.shadow_tag[foe_ability] & (hp > 0) & (hp[:, ::-1] > 0)
    forced = state_mod.forced_seats(state)
    return jnp.concatenate((base[..., :4], base[..., 4:] & ~(visible & ~forced)[..., None]), axis=-1)


def shown_mask(
    state: state_module.BattleState,
    table: transition.MoveTable,
    switch_rejected: jax.Array,
) -> jax.Array:
    """Per-seat shown mask: the execution mask's switch lanes after a hidden-trap refusal this turn, else the
    request mask. Gen 3 batch W10 (WIRE-RULINGS M08.R1): the move lanes are always the request's. A refused
    switch reveals the trap only, so the execution mask's private Imprison set must not appear in the retry
    (without the restriction table both masks have the same move lanes, so nothing changes there)."""
    import jax.numpy as jnp
    from . import transition as transition_mod

    flag = jnp.asarray(switch_rejected, dtype=bool)
    shown = request_mask(state, table)
    retry = jnp.concatenate((shown[..., :4], transition_mod.action_mask(state, table)[..., 4:]), axis=-1)
    return jnp.where(flag[..., None], retry, shown)


def require_execution_view(observation_tables: object, *, context: str = 'request_view') -> str:
    """Fail closed by name when an unmigrated execution-mask consumer receives ``'request'`` tables."""
    from .mechanics_guard import EngineMechanicsMismatch

    features = getattr(observation_tables, 'features', None)
    value = instance_switch_legality(features, default=None)
    if type(value) is not str or value not in SWITCH_LEGALITY_VALUES:
        raise EngineMechanicsMismatch(
            f"{context}: observation_tables.features.switch_legality must be exact 'execution' or "
            f"'request', got {value!r}"
        )
    if value != EXECUTION:
        raise EngineMechanicsMismatch(
            f"{context}: observation tables declare switch_legality={value!r}; "
            f"this execution-mask consumer refuses player-view ('request') tables"
        )
    return value
