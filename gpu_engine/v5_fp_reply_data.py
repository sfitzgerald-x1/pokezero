"""Exact legacy-journal replay with a separate v5 peer-view conversion boundary.

The collection's policy/checkpoint validates the old replay. The v5 feature
factory is independent, so changing the reply format cannot silently change
which game was replayed or waive the original whole-game checks.
"""
from __future__ import annotations

import hashlib
import json
import random

import numpy as np

from . import fp_reply_data as legacy
from .v5_reply_views import decode_choice


def replay(env, collection_policy, game, factory, *, rng=None):
    if any(entry.get('tag') == 'fill' for entry in game['journal'].values()):
        raise legacy.Mismatch('reconstruction fillers are not reply supervision')
    session = factory.session(game['fp'], str(game['seed']))

    def convert(env, player, request, entry):
        # Newer journals carry the exact request digest; never ignore it when
        # present. Legacy owning-wire equality remains in the replay driver.
        expected = entry.get('request_sha256')
        if 'request_sha256' in entry:
            if not isinstance(expected, str) or len(expected) != 12 or any(c not in '0123456789abcdef' for c in expected):
                raise legacy.Mismatch('invalid request digest representation')
            wire = getattr(env, 'last_request', {}).get(player)
            if wire is None or not wire.startswith('|request|') or json.loads(wire[9:]) != request:
                raise legacy.Mismatch('exact raw request wire required for digest validation')
            actual = hashlib.sha256(wire.encode()).hexdigest()
            if actual[:len(expected)] != expected:
                raise legacy.Mismatch('Foul Play request digest differs')
        view = session.encode(env.protocol_lines, request)
        from pokezero.showdown import showdown_choice_for_action
        canonical = showdown_choice_for_action(env._state_for_player(player), int(entry['action']))
        label = decode_choice(canonical, view)
        if label != int(entry['action']):
            raise legacy.Mismatch('v5 choice route differs from the captured action')
        if not np.array_equal(view['legal_action_mask'], np.asarray(env.observe(player).legal_action_mask)):
            raise legacy.Mismatch('v5 legal mask differs from the exact replay')
        return view

    rows, hits, total = legacy.replay(env, collection_policy, game, rng or random.Random(0), decision_view=convert)
    # No partial game escapes: legacy replay validates terminal state/counts
    # before returning any of these rows.
    return [dict(row, observation=row['decision_view']) for row in rows], hits, total
