"""Shared revision check and named-refusal assertions for conditioned native-oracle tests.

The native correspondence oracle (``pokezero_search``'s conditioned step/resume and the
``poke_engine`` suspended successor built for it) implements the champion's simulator rules.
When the GPU engine's pinned mechanics revision differs from ``replay_rules.CHAMPION_REVISION``,
``gpu_engine.conditioned_future`` and ``gpu_engine.ordinary_law`` refuse by name
(``REFUSE_NATIVE_ORACLE_REVISION``) before touching the crate or running any comparison.
"""
from __future__ import annotations

from gpu_engine import future_state as _mapping
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from pokezero import replay_rules as _rr
from pokezero import search_world as _sw


def native_oracle_matches_engine() -> bool:
    """True only when the engine's mechanics pin matches the native oracle's champion revision."""
    return ENGINE_MECHANICS_REVISION == _rr.CHAMPION_REVISION


def assert_native_oracle_refused(
    case,
    value,
    *,
    where: str = 'conditioned_future.suspended_input_from_jax',
    gap_code: str = 'SUSPENSION_INPUT_REFUSED',
) -> None:
    """Assert ``value`` is a named ``REFUSE_NATIVE_ORACLE_REVISION`` refusal from ``where``."""
    case.assertNotEqual(ENGINE_MECHANICS_REVISION, _rr.CHAMPION_REVISION)
    case.assertEqual(_rr.engine_rules().revision, ENGINE_MECHANICS_REVISION)
    case.assertIsInstance(value, _mapping.Refused, value)
    case.assertEqual(len(value.gaps), 1, value.gaps)
    gap = value.gaps[0]
    case.assertEqual(gap.field, 'suspension', gap)
    case.assertEqual(gap.code, gap_code, gap)
    case.assertNotEqual(gap.code, 'INPUT_NOT_BOUND', gap)
    prefix = f'{_sw.ORACLE_CODE}: {where}:'
    case.assertTrue(
        gap.detail.startswith(prefix),
        f'expected refusal starting with {prefix!r}, got {gap.detail!r}',
    )
