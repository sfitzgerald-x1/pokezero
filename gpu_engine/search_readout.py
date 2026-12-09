"""DN2W32 owner snapshot only. A serving thread may bind a precompiled B=1 readout."""
from contextlib import contextmanager
from os import getpid
from threading import local

_queue = local()


def bind(con, callback):
    from . import engine_device_trackers as public
    _queue.binding = (con, public.readout, callback, getpid()) if callback is not None else None


def eligible(con):
    from . import phase_d_protocol_world as world
    from .phase_d_protocol_constructor import ProtocolConstructor
    return (type(con) is ProtocolConstructor and con.rung == 'DN2W32' and con.count == 32
            and con.incremental_roots and con.eager_peer_fold and not con.saved_root_admission
            and getattr(con.catalog.masks, 'set_posterior_law', None) == 3 and con.catalog.masks.self_moves and world.HOST_WORLDS)


@contextmanager
def route(con, requests, device, peer_view_b):
    binding = getattr(_queue, 'binding', None)
    previous = getattr(_queue, 'current', None)
    _queue.current = (binding if binding and binding[0] is con and binding[3] == getpid()
                      and device == 'cpu' and peer_view_b
                      and type(requests) in (list, tuple) and len(requests) == 1 and eligible(con) else None)
    try:
        yield
    finally:
        _queue.current = previous


def selected(native):
    current = getattr(_queue, 'current', None)
    return current[2] if current and current[1] is native else native


def key_order(record):
    # These two namedtuple schemas contain plain dictionaries of arrays at field depth one.
    return tuple((name, tuple(value)) for name, value in zip(record._fields, record) if type(value) is dict)


def signature(jax, args):
    leaves, tree = jax.tree.flatten(args)
    return tree, key_order(args[0]), tuple((type(x), x.shape, x.dtype, x.aval.weak_type, x.committed, x.sharding)
                                          for x in leaves)


def check_view(native, candidate):
    import jax
    import numpy as np
    if signature(jax, (native,)) != signature(jax, (candidate,)):
        raise ValueError('readout changed output structure, key order, dtype or placement')
    for a, b in zip(jax.tree.leaves(native), jax.tree.leaves(candidate), strict=True):
        if np.asarray(a).tobytes() != np.asarray(b).tobytes():
            raise ValueError('readout changed output bytes')


class WarmReadout:
    def __init__(self, con, args):
        import jax
        from . import engine_device_trackers as public
        cpu = jax.devices('cpu')[0]
        if not (eligible(con) and jax.config.jax_default_device == cpu
                and not jax.config.jax_enable_x64 and not jax.config.jax_disable_jit
                and type(args[0]) is public.Trackers and getattr(args[0], 'law', None) is not None
                and args[1].shape == (1,) and args[1].dtype.name == 'int32'
                and all(x.devices() == {cpu} for x in jax.tree.leaves(args))):
            raise ValueError('need the original law-3 B=1 CPU constructor stock call')
        self.cpu, self.jax, self.native = cpu, jax, public.readout
        self.spec = signature(jax, args)
        reference = self.native(*args)
        self.order = key_order(reference)
        # The AOT callable can only execute the stock specialization. No live lowering or donation.
        self.program = jax.jit(self.native).lower(*args).compile()
        self.fast = self.fallback = 0
        check_view(reference, self(*args))
        if self.fast != 1:
            raise ValueError('stock readout used native fallback')
        self.fast = 0

    def __call__(self, tracker, owner):
        args = tracker, owner
        config = self.jax.config
        if config.jax_default_device == self.cpu and not config.jax_disable_jit and not config.jax_enable_x64:
            try:
                if signature(self.jax, args) == self.spec:
                    view = self.program(*args)
                    # jit canonicalizes plain dicts by key. Restore native iteration order before _freeze.
                    view = view._replace(**{name: {k: getattr(view, name)[k] for k in keys}
                                           for name, keys in self.order})
                    self.fast += 1
                    return view
            except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
                # Only the optional executable can degrade. Native errors propagate below.
                pass
        self.fallback += 1
        return self.native(*args)


@contextmanager
def capture(con, accept):
    """Scope input capture to the first stock singleton, alongside on_first_world."""
    from . import engine_device_trackers as public
    native = public.readout

    def collect(tracker, owner):
        accept((tracker, owner))
        return native(tracker, owner)

    bind(con, collect)
    try:
        yield
    finally:
        bind(con, None)


def warm(con, args):
    """Install on the serial serving worker. Optional setup may report off."""
    bind(con, None)
    try:
        import jax
        with jax.default_device(jax.devices('cpu')[0]):
            reader = WarmReadout(con, args)
        bind(con, reader)
    except (AttributeError, KeyError, TypeError, ValueError, RuntimeError) as exc:
        return dict(requested='jit', ready='off', reason=f'{type(exc).__name__}: {exc}')
    return dict(requested='jit', ready='jit')
