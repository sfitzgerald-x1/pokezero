"""Call-local placement for the serial constructor's completed host BattleStates."""
import numpy as np


def place_distinct(states, state_type, dtypes, put):
    """Return rebuilt states, or None to retry ordinary tuple placement."""
    if len(states) != 32:
        return None
    positions = {}
    buffers = []
    rows = []
    for state in states:
        if type(state) is not state_type:
            return None
        row = []
        for leaf in state:
            if (type(leaf) is not np.ndarray or leaf.dtype not in dtypes
                    or leaf.dtype.metadata is not None or not leaf.flags.c_contiguous
                    or not leaf.flags.aligned):
                return None
            # This exact snapshot is both the equality key and the transfer storage.
            data = leaf.tobytes()
            key = (leaf.dtype, leaf.shape, data)
            index = positions.get(key)
            if index is None:
                index = len(buffers)
                positions[key] = index
                buffers.append(np.frombuffer(data, leaf.dtype).reshape(leaf.shape))
            row.append(index)
        rows.append(row)

    placed = put(tuple(buffers))
    return tuple(state_type._make(map(placed.__getitem__, row)) for row in rows)
