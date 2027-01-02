"""Per-rank digests of a V2 learner's resumable state (``--rank-state-digests``).

At each committing synchronisation every rank digests its own parameters, optimizer state, RNG, counters and cursor.
The ranks gather the digests; parameters and optimizer state must agree across ranks (a hard stop otherwise), and the
per-rank digests are written into the committed round report. On a native resume each rank recomputes the same digests
from the restored runtime before its first update and refuses on any difference from what it recorded.

What a digest covers. Each tensor contributes its name or position, its dtype, its shape and its element bytes after a
copy to the CPU, in the CPU's byte order, which must be little-endian (refused otherwise). The device a tensor lived on is
NOT covered: a tensor restored to another device with identical dtype, shape and bytes digests the same. Non-tensor
values (optimizer hyperparameters, counters, the cursor, the Python and NumPy RNG states) contribute a canonical,
type-tagged encoding: integers in decimal, floats by their exact hexadecimal form, strings as UTF-8, mappings in sorted
key order. The five digests are:

- ``parameters``: ``model.state_dict()``, parameters and buffers, in name order;
- ``optimizer``: the LIVE optimizer, not the checkpoint's compatibility form: for each parameter group, every group
  attribute except ``params`` (hyperparameters and the implementation flags foreach, fused, capturable, differentiable),
  then each of the group's parameters in order as its name in ``model.named_parameters()`` with its own state tensors
  (step counters in their actual dtype, moments) - so a state tensor is bound to the named parameter it belongs to;
- ``rng``: the runtime's recorded RNG state (``runtime.rng``: Torch CPU and CUDA generator states, Python, NumPy) as the
  trainer last captured it and as the checkpoint stores it for this rank; it is not a read of the live global generators;
- ``counters``: ``steps``, ``rows``, the declared game ``window``, the batch ``order`` and the LR-start origin;
- ``cursor``: the epoch and step cursor.

RNG streams are independent per rank by design, so only parameters and optimizer state are compared across ranks.
"""
from dataclasses import asdict
import hashlib
import math
import re
import sys

SCHEMA = 'v2-rank-state.v1'
FIELDS = ('parameters', 'optimizer', 'rng', 'counters', 'cursor')
AGREEING = ('parameters', 'optimizer')
_HEX = re.compile(r'[0-9a-f]{64}')


def _encode(value, sink):
    import torch
    if torch.is_tensor(value):
        if sys.byteorder != 'little':
            raise ValueError('rank state digests require a little-endian host')
        tensor = value.detach().to('cpu').contiguous()
        sink(b'T' + str(tensor.dtype).encode() + b'|' + repr(tuple(tensor.shape)).encode() + b'|')
        if tensor.numel():
            # hashlib consumes the contiguous bytes synchronously. Avoid a
            # second host copy of every parameter and optimizer tensor.
            sink(memoryview(tensor.reshape(-1).view(torch.uint8).numpy()))
        sink(b';')
    elif value is None:
        sink(b'N;')
    elif type(value) is bool:
        sink(b'B1;' if value else b'B0;')
    elif type(value) is int:
        sink(b'I' + str(value).encode() + b';')
    elif type(value) is float:
        if math.isnan(value):
            raise ValueError('rank state digests refuse NaN values')
        sink(b'F' + value.hex().encode() + b';')
    elif type(value) is str:
        data = value.encode()
        sink(b'S' + str(len(data)).encode() + b':' + data)
    elif type(value) in (list, tuple):
        sink(b'L' + str(len(value)).encode() + b'[')
        for item in value:
            _encode(item, sink)
        sink(b']')
    elif type(value) is dict:
        keys = sorted(value, key=lambda key: (type(key).__name__, repr(key)))
        sink(b'D' + str(len(keys)).encode() + b'{')
        for key in keys:
            _encode(key, sink)
            _encode(value[key], sink)
        sink(b'}')
    else:
        raise ValueError(f'rank state digests cannot encode {type(value).__name__}')


def digest(value):
    hasher = hashlib.sha256(SCHEMA.encode() + b'\n')
    _encode(value, hasher.update)
    return hasher.hexdigest()


def _live_optimizer(runtime):
    names = {id(parameter): name for name, parameter in runtime.model.named_parameters()}
    groups = []
    for group in runtime.optimizer.param_groups:
        if any(id(parameter) not in names for parameter in group['params']):
            raise ValueError('rank state digests need every optimizer parameter to be a named model parameter')
        groups.append(dict(settings={key: value for key, value in group.items() if key != 'params'},
                           parameters=[[names[id(parameter)], dict(runtime.optimizer.state.get(parameter, {}))]
                                       for parameter in group['params']]))
    return groups


def rank_state(runtime):
    """This rank's five digests, read from the live runtime without changing it."""
    window = runtime.window
    counters = dict(steps=runtime.steps, rows=runtime.rows,
                    window=None if window is None else asdict(window),
                    order=runtime.order, lr_start_origin=runtime.lr_start_origin)
    return dict(parameters=digest(dict(runtime.model.state_dict())),
                optimizer=digest(_live_optimizer(runtime)),
                rng=digest(runtime.rng), counters=digest(counters), cursor=digest(runtime.cursor))


def checked_record(value):
    """A recorded per-rank digest set: exactly the five fields, each a lowercase hex SHA-256 string."""
    if type(value) is not dict or tuple(sorted(value)) != tuple(sorted(FIELDS)) or len(value) != len(FIELDS):
        raise ValueError('a rank state record needs exactly its five digests')
    for name in FIELDS:
        if type(value[name]) is not str or not _HEX.fullmatch(value[name]):
            raise ValueError('a rank state digest must be a lowercase hexadecimal SHA-256')
    return value


def checked_records(records, world_size):
    if type(records) is not list or type(world_size) is not int or len(records) != world_size or world_size < 1:
        raise ValueError('rank state records need one entry per rank')
    return [checked_record(record) for record in records]


def check_agreement(records, world_size):
    """After a committing synchronisation: every rank holds the same parameters and optimizer state."""
    records = checked_records(records, world_size)
    for name in AGREEING:
        if len({record[name] for record in records}) != 1:
            raise ValueError(f'ranks disagree on {name} after the committing synchronisation')
    return records


def check_restored(current, recorded):
    """Before the first resumed update: this rank's restored state equals what it recorded at the commit."""
    current, recorded = checked_record(current), checked_record(recorded)
    differing = [name for name in FIELDS if current[name] != recorded[name]]
    if differing:
        raise ValueError('restored rank state differs from the committed record: ' + ', '.join(differing))
    return current
