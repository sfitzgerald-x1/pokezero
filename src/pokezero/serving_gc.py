"""Heap maintenance at the boundary between actor warmup and live decisions."""
from functools import wraps
import gc


def freeze_after_warmup(warm):
    """Collect temporary actors after the warmup frame exits, then protect the warmed heap."""
    @wraps(warm)
    def run(*args, **kwargs):
        result = warm(*args, **kwargs)
        gc.collect()
        gc.freeze()
        return result

    return run
