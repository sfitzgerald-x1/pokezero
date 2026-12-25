"""Collector launch options shared with the coordinator before JAX loads."""

DEFAULT_MIN_LANES = 128


def collector_lane_overrides(args):
    """Keep legacy identities unchanged for both raw and normalized parser defaults."""
    floor = getattr(args, 'collector_min_lanes', None)
    return {} if floor in (None, DEFAULT_MIN_LANES) else {'collector_min_lanes': floor}
