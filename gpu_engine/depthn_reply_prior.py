"""The live br_fp reply prior (depthn_live_server --reply-archive): a reply model's logits in place of the champion's
root_peer_logits, so the live search's averaging becomes br_fp (averaging with each world's reply prior from the reply model).

Views (--reply-views):
- eager (default): per priced root, each world's depth-0 peer-view inputs are rebuilt exactly as the RR re-pricer's self-check
  rebuilds them (scripts/depthn_rr_reprice.py PeerInputs.capture, bit-exact with the pricer's own root_peer_logits): the
  world's state and public carry are fetched to the host, device_depth2_pricer._make_views(executor) builds both seats'
  observations eagerly, and the peer's encoder inputs of the root's worlds, stacked in world order, go through the reply
  model's own adapter under jax.jit as one batch. The scorer's br_fp (scripts/depthn_rr_score.py) is the same averaging on
  the same logits, so a replay of the RR rows with this prior plays the scorer's br_fp choice.
- jit: one jitted program per owner seat builds every world's peer inputs (the same views, vmapped over the root's worlds on
  the device) and runs the reply model on them; faster, but its float rounding may differ from the eager path's.
- check: plays eager and also computes the jitted logits, reported beside (the max |logit difference| and the jitted blocks,
  whose averaging the search reports): the validation of jit on the RR rows.
A requested world's opponent logits become the reply model's; a waiting world keeps column 0.

Below the root (the live search's reply_scope 'tree', DepthNLiveSearch's module docstring): `tree(chunk)` is the
device_depthn_pricer opponent_prior of this reply model, one jitted program over `chunk` gathered node rows (the reply
model's own views of the opponent seat, vmapped with each row's owner traced, then its forward): logits [chunk, 9] float32,
usable (finite logits and, when the forward reports one, its valid flag) and the reply view's error flag. Its executable-cache
key is ('reply', ('tree', chunk), self_moves, this model's identity), so it is never shared with another reply model's or with
the root programs. The views are the same function the root uses (eager, jit and check alike: one program, whatever the
root's mode), so the tree prior needs no check mode of its own."""
import time

import numpy as np

from pokezero import v5_gumbel as original

VIEWS = ('eager', 'jit', 'check')
TREE_CHUNK = 512   # node rows per below-root reply call (reply_scope 'tree'): one gather and one reply program per pool size


def host_stack(trees):
    """`jax.tree.map(lambda *leaves: jnp.stack(leaves), *trees)`, built on the host: each leaf's values stacked with numpy, then
    ONE jax.device_put of every stacked leaf (to the default device, uncommitted, as jnp.stack of uncommitted arrays places its
    result). Each stacked leaf keeps the leaves' dtype and weak type (jnp.stack's result when they all share them), so a jitted
    program sees the same avals, runs the same compiled executable and returns the same bits. A served root's worlds are tiny
    uncommitted arrays on the host (prepare's device): jnp.stack ran one device dispatch, with a host-to-device copy of every
    world's leaf, per leaf (160 leaves x W worlds per call). A leaf whose worlds differ in dtype or weak type keeps jnp.stack."""
    import jax
    import jax.numpy as jnp
    from jax._src import core, literals
    flat = [jax.tree.flatten(t) for t in trees];treedef = flat[0][1]
    if any(d != treedef for _, d in flat):raise ValueError('host_stack: the trees differ in structure')
    host, out = [], []
    for column in zip(*(leaves for leaves, _ in flat)):
        kinds = {(str(x.dtype), bool(getattr(getattr(x, 'aval', None), 'weak_type', False)), isinstance(x, jax.Array)) for x in column}
        if len(kinds) != 1 or not next(iter(kinds))[2]:
            out.append(jnp.stack(column));continue
        _, weak, _ = next(iter(kinds));value = np.stack([np.asarray(x) for x in column])
        if weak:   # device_put of this makes a weak-typed jax.Array (jax.Array's own unpickling's way, as prepare_pool._weak)
            value = literals.TypedNdArray(value, aval=core.ShapedArray(value.shape, value.dtype, weak_type=True))
        host.append((len(out), value));out.append(None)
    for (i, _), array in zip(host, jax.device_put([v for _, v in host])):
        out[i] = array
    return jax.tree.unflatten(treedef, out)


class ReplyPrior:
    def __init__(self, executor, evaluator, params=None, *, views=None, mode='eager', identity=None, self_moves=None, program_cache=None):
        """`evaluator`: the reply model (a champion_evaluator.ChampionEvaluator of the reply archive, or any callable
        (params, inputs) -> an object with policy_logits); `params` default evaluator.params; `mode` in VIEWS. `identity`: None, or
        the served archive's {archive_sha256, checkpoint_sha256, view}, echoed in every br_fp response's reply_prior record so the
        proxy and the panel can pin the reply model (a server started without it would otherwise answer as the champion's own
        averaging under the same root_operator)."""
        import jax
        from . import device_depth2_pricer as depth2
        if mode not in VIEWS:raise ValueError(f'reply views mode in {VIEWS} required')
        # V2 self_moves: the reply model's declaration (default its archive meta, absent = False); its peer views carry own
        # move/PP cells only when it declares them (never filled from the owner's view).
        self.self_moves = bool((getattr(evaluator, 'meta', None) or {}).get('self_moves', False)) if self_moves is None else bool(self_moves)
        if self.self_moves and getattr(executor, 'observe_self_moves_off', None) is None:
            # Off tables (the executor has no self_moves observe) would hand an on reply model views with no own move cells.
            raise ValueError('a self_moves reply model requires self_moves observation tables')
        self.views = depth2._make_views(executor, peer_self_moves=self.self_moves) if views is None else views
        self.evaluator, self.params, self.mode = evaluator, (evaluator.params if params is None else params), mode
        if identity is not None and (type(identity) is not dict or set(identity) != {'archive_sha256', 'checkpoint_sha256', 'view'}):
            raise ValueError('identity: None or {archive_sha256, checkpoint_sha256, view} required')
        self.identity = None if identity is None else dict(identity)
        self.program = jax.jit(lambda p, x: evaluator(p, x));self._jitted = {}
        # The executable cache's program key names this reply model: its declared identity (archive, checkpoint, view) and
        # the evaluator's own identity (archive, precision). The programs close over the evaluator (its config and precision)
        # and the views, so two reply models with the same input signature must never share an executable. A prior with
        # neither identity cannot be told apart from another, so it compiles without the executable cache.
        own = getattr(evaluator, 'identity', None)
        self._aot_identity = (None if self.identity is None else tuple(sorted(self.identity.items())),
                              None if own is None else tuple(x if isinstance(x, (str, int, float, bool, type(None))) else str(x)
                                                             for x in own))
        self.program_cache = program_cache if self._aot_identity != (None, None) else None
        self._compiled = {};self._tree = None

    def _call(self, name, jit_program, args):
        if self.program_cache is None:
            return jit_program(*args)
        from .depthn_aot import input_signature
        signature = input_signature(args)
        key = (name, signature)
        if key not in self._compiled:
            identity = ('reply', name, self.self_moves, self._aot_identity)
            self._compiled[key], _, _ = self.program_cache.acquire(identity, lambda: jit_program, args, signature=signature)
        return self._compiled[key](*args)

    def inputs(self, worlds, owner):
        """The peer encoder inputs of `worlds` (each with .state and .public), stacked in order: {key: array [W, ...]}."""
        import jax
        batch = []
        for w in worlds:
            if w.state is None:raise ValueError('a priced root with an unconstructed world')
            state, public = jax.device_get((w.state, w.public))   # as constructor_worlds.build and the re-pricer read a world
            _, _, _, inputs = self.views(state, public, owner)
            batch.append({k: np.asarray(v) for k, v in inputs.items()})
        return {k: np.concatenate([b[k] for b in batch]) for k in batch[0]}

    def logits(self, worlds, owner):
        """The reply model's policy logits [W, 9] float32 for the root's worlds (the eager views)."""
        import jax
        args = (self.params, self.inputs(worlds, owner))
        return np.asarray(jax.device_get(self._call('eager', self.program, args)).policy_logits, np.float32)

    def jit_logits(self, worlds, owner):
        """The same logits from one jitted program: the views vmapped over the stacked worlds, then the reply model."""
        import jax
        return np.asarray(jax.device_get(self.jit_dispatch(worlds, owner)), np.float32)

    def jit_dispatch(self, worlds, owner):
        """jit_logits' program dispatched, not fetched: its device array (JAX runs it asynchronously). jit_logits is this,
        then device_get as float32: the batching pipeline's reply_forward='root' dispatches it in the device thread right after
        the price and fetches it in reduce (the same program on the same inputs: the same bits)."""
        import jax
        if any(w.state is None for w in worlds):raise ValueError('a priced root with an unconstructed world')
        if owner not in self._jitted:
            views, evaluator = self.views, self.evaluator
            def program(params, states, publics):
                inputs = jax.vmap(lambda s, p: views(s, p, owner)[3])(states, publics)   # [W, 1, ...] per key: one world each
                inputs = jax.tree.map(lambda x: x.reshape((x.shape[0] * x.shape[1],) + x.shape[2:]), inputs)
                return evaluator(params, inputs).policy_logits
            self._jitted[owner] = jax.jit(program)
        args = (self.params, host_stack([w.state for w in worlds]), host_stack([w.public for w in worlds]))
        return self._call(('jit', owner), self._jitted[owner], args)

    def tree(self, chunk=TREE_CHUNK):
        """The opponent prior below the root (module docstring): a callable (states, publics, owners) -> (logits, usable,
        view_error) device arrays over `chunk` node rows, with attribute `chunk` (device_depthn_pricer.DepthNPricer.price's
        opponent_prior)."""
        import jax
        import jax.numpy as jnp
        if type(chunk) is not int or chunk <= 0:raise ValueError('a positive integer chunk of node rows required')
        if self._tree is None:
            views, evaluator = self.views, self.evaluator
            def program(params, states, publics, owners):
                _, peer, _, inputs = jax.vmap(views)(states, publics, owners)   # [C, 1, ...] per key: one node each
                inputs = jax.tree.map(lambda x: x.reshape((x.shape[0] * x.shape[1],) + x.shape[2:]), inputs)
                out = evaluator(params, inputs)
                logits = jnp.asarray(out.policy_logits).astype(jnp.float32).reshape(-1, 9)
                usable = jnp.all(jnp.isfinite(logits), axis=-1)
                valid = getattr(out, 'valid', None)
                if valid is not None:usable = usable & jnp.asarray(valid).reshape(-1).astype(bool)
                error = jnp.asarray(peer.error).reshape(logits.shape[0], -1)[:, 0] != 0
                return logits, usable, error
            self._tree = jax.jit(program)
        reply = self

        def prior(states, publics, owners):
            owners = np.asarray(owners, np.int32)
            if owners.shape != (chunk,):raise ValueError(f'{owners.shape} owners for a chunk of {chunk} node rows')
            return reply._call(('tree', chunk), reply._tree, (reply.params, states, publics, jnp.asarray(owners)))
        prior.chunk = chunk
        return prior

    def warm(self, worlds):
        """Compile what a live root of these worlds' shapes runs, for both owner seats, before READY (a seat first compiled on
        its first live root cost a ~7 s outlier): eager and check build both seats' eager views and run the reply program;
        jit and check also compile each seat's jitted program. Returns {owner: seconds}."""
        import jax
        seconds = {}
        for owner in (0, 1):
            started = time.perf_counter()
            if self.mode in ('eager', 'check'):self.logits(worlds, owner)
            if self.mode in ('jit', 'check'):jax.block_until_ready(self.jit_logits(worlds, owner))
            seconds[owner] = time.perf_counter() - started
        return seconds

    @staticmethod
    def substitute(blocks, reply):
        """`blocks` with each requested world's opponent_logits replaced by reply[i] (i in block order)."""
        out, i = [], 0
        for pair in blocks:
            row = []
            for w in pair:   # a world without a surface (None) stays None: averaging refuses the root as it would anyway
                if w is not None:
                    logits = tuple(float(x) for x in reply[i]) if w.opponent_requested else w.opponent_logits
                    w = original.WorldPrices(w.opponent_requested, w.opponent_legal, logits, w.joint_values)
                row.append(w);i += 1
            out.append(tuple(row))
        return out

    def apply(self, blocks, worlds, owner, logits=None):
        """(blocks with each requested world's opponent_logits replaced by the reply model's, seconds, check or None).
        `blocks`: the root's backed-up worlds, pairs in block order, which is `worlds`' order. check (mode 'check' only):
        dict(blocks=the jitted logits' blocks, max_abs_logit_diff over the requested worlds). `logits`: the reply model's
        logits [W, 9] for these worlds and owner, already computed (the batching pipeline's batched forward); None computes
        them here (this mode's forward)."""
        started = time.perf_counter()
        flat = [w for pair in blocks for w in pair]
        if len(flat) != len(worlds):raise ValueError(f'{len(flat)} priced worlds for {len(worlds)} constructed')
        if logits is not None and np.shape(logits) != (len(worlds), 9):raise ValueError(f'precomputed reply logits {np.shape(logits)} for {len(worlds)} worlds')
        reply = logits if logits is not None else self.jit_logits(worlds, owner) if self.mode == 'jit' else self.logits(worlds, owner)
        out = self.substitute(blocks, reply);seconds = time.perf_counter() - started;check = None
        if self.mode == 'check':   # eager plays: a failure of the jitted side is recorded, never a refusal of the root
            try:
                other = self.jit_logits(worlds, owner)
                asked = [i for i, w in enumerate(flat) if w is not None and w.opponent_requested]
                diff = float(np.max(np.abs(other[asked].astype(np.float64) - reply[asked]))) if asked else 0.
                check = dict(blocks=self.substitute(blocks, other), max_abs_logit_diff=diff)
            except Exception as error:
                check = dict(error=f'{type(error).__name__}: {str(error)[:200]}')
        return out, seconds, check
