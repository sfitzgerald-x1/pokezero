"""``parse_own_moves`` as it stands at c2950dbbb, copied VERBATIM from that commit's gpu_engine/private_self_moves.py
(git blob a6d27d320e80c51314bfb83c17adf3e53901e0f2, lines 143-168), so the historical negative's wire reader folds the
historical ledger the way it did then. Nothing in the function is edited; its helpers are the integrated module's, which
are unchanged since c2950dbbb (the request parser, the team reader, SLOTS and OwnMoves).
"""
import numpy as np
import jax.numpy as jnp

from pokezero import showdown as reference
from gpu_engine.private_requests import parse_action_request
from gpu_engine.private_self_moves import SLOTS, OwnMoves

SOURCE_BLOB_SHA1 = 'a6d27d320e80c51314bfb83c17adf3e53901e0f2'
SOURCE_LINES = (143, 168)


def parse_own_moves(request, *, owner_side, catalog, lines, history=None):
    """The owner's real moves and exact PP per request slot (pokezero.own_moves.own_move_states over `lines`, the
    owner's protocol history up to and including `request`); never the opponent's request."""
    from pokezero.own_moves import own_move_states
    owner = parse_action_request(request, owner_side=owner_side).owner_side
    team = reference._self_team_from_request(request, f'p{owner_side + 1}')
    maximum = np.asarray(catalog.device.max_pp)
    resolve = own_move_states if history is None else history.states
    states = resolve(lines, request,
        maximum_pp=lambda key: int(maximum[catalog.moves.ids[key]]) if key in catalog.moves.ids else 0)
    by_identity = {state.ident: state for state in states}
    present = np.zeros(6, bool); moves = np.zeros((6, SLOTS), np.int32); pp = np.zeros((6, SLOTS), np.int32)
    known = np.zeros(6, bool)
    for i, mon in enumerate(team):
        if mon.showdown_slot != f'p{owner_side + 1}':raise ValueError('own move row belongs to another seat')
        present[i] = True
        state = by_identity.get(str(mon.ident).split(':', 1)[-1].strip().casefold())
        if state is None:raise ValueError('own move state missing for a request row')
        rows = sorted({catalog.moves.move_id(label): (state.pp[k] if state.pp is not None else 0)
            for k, label in enumerate(state.moves)}.items())
        if len(rows) > SLOTS:raise ValueError('own request row lists more than four moves')
        for k, (move, value) in enumerate(rows):
            moves[i, k], pp[i, k] = move, value
        known[i] = state.pp is not None
    return OwnMoves(owner, catalog.device.move_binding, jnp.asarray(present), jnp.asarray(moves), jnp.asarray(pp),
        jnp.asarray(known))
