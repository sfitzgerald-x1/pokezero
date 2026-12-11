"""Replay-prefix v5 reply views, redacted to a protocol search root's peer.

Only public prefixes and the deciding seat's own request enter this encoder.
The law at a real search root contains public hard support and the generator
prior, not the deciding player's private historical damage conclusions. Search
itself evolves simulated evidence below that root; this converter never resets
an ongoing search branch.
"""
from __future__ import annotations

from dataclasses import replace
import hashlib
import json
import random

import numpy as np

from . import g3rb_views as human

SCHEMA = 'pokezero.reply.views.v5'


def root_support(hard, valid):
    """Root peer law ladder, including inconsistent and never-generated support."""
    hard, valid = np.asarray(hard, bool), np.asarray(valid, bool)
    if hard.ndim != 1 or hard.shape != valid.shape or not len(hard):
        raise ValueError('one source-ordered support row required')
    if not hard.any():
        return np.ones_like(hard), 2, False
    supported = hard & valid
    if not supported.any():
        return hard.copy(), 2, True
    return supported, 0, False


def peer_law_inputs(adapter, tail, owner, *, boundary=None):
    """B2 public hard masks under the same zero-evidence root rule as search."""
    import jax.numpy as j
    from . import public_context, set_posterior_features
    from pokezero import set_posterior_law_fold
    from pokezero.randbat import canonical_gen3_randbat_species_id
    catalog = adapter.catalog
    if boundary is None:
        _, copied, ok = public_context.observation_boundary_copy(
            adapter.state.context, adapter.state.beliefs, adapter.state.mons,
            catalog.source.device, catalog.context, valid=j.ones(1, bool))
    else:
        _, copied, ok = boundary(adapter.state)
    if not bool(np.asarray(ok).all()):
        raise ValueError('public observation boundary refused')
    species = np.asarray(copied.species)[0, owner]
    hard = np.asarray(copied.hard)[0, owner]
    prior = np.asarray(tail.tables.law_prior)
    rows = {}
    for slot, sid in enumerate(species):
        if not sid:
            continue
        variants = catalog.source.variants[sid]
        bits = np.array([bool(hard[slot, i // 32] & np.uint32(1 << (i % 32))) for i in range(len(variants))])
        support, reason, conflict = root_support(bits, prior[sid, :len(variants)] > 0)
        name = canonical_gen3_randbat_species_id(catalog.source.species_names[sid])
        rows[name] = dict(variant_ids=[v.variant_id for v in variants], support=support.tolist(),
                          loglik=[0] * len(variants), reason=reason, conflict=conflict)
    payload = dict(schema=set_posterior_law_fold.SCHEMA, law=catalog.masks.set_posterior_law, rows=rows)
    return set_posterior_features.compile_law_inputs(payload, catalog, adapter.state,
                                                    owner=owner, law=catalog.masks.set_posterior_law)


class Factory:
    """Shared compiled observation functions; each replay/seat owns fresh state."""
    def __init__(self, *, source, dex, vocabulary, config, checkpoint_sha256, self_moves=True, law=3):
        import jax
        from pokezero.live_protocol_actor import ActorContract
        from pokezero.live_protocol_runtime import CompiledEncoderFunctions
        from pokezero import v5_contract
        import jax.numpy as j
        from . import public_belief, public_context, v4_encoder, v5_observation
        if law not in (2, 3):
            raise ValueError('v5 reply views require an explicit posterior law')
        self.contract = replace(ActorContract.champion(), checkpoint_sha256=checkpoint_sha256,
                                model_config_sha256=v5_contract._sha(config.metadata()), self_moves=self_moves,
                                set_posterior_law=law)
        self.catalog = v4_encoder.compile_encoder(public_belief.compile_source(source), dex, vocabulary,
            checkpoint_sha256=checkpoint_sha256, feature_masks=self.contract.encoder_masks())
        self.functions = CompiledEncoderFunctions(self.catalog)
        self.tail = v5_observation.compile_adapter(self.catalog, model_config=config)
        self.append = jax.jit(lambda encoded, state, side, post: v5_observation.append_law_device(
            encoded, state, self.tail, observer_sides=side, law_inputs=post))
        self.boundary = jax.jit(lambda state: public_context.observation_boundary_copy(
            state.context, state.beliefs, state.mons, self.catalog.source.device,
            self.catalog.context, valid=j.ones(1, bool)))
        self.config = config

    def session(self, seat, identity):
        return Session(self, seat, identity)


class Session:
    def __init__(self, factory, seat, identity):
        from pokezero.recorded_encoder_runner import JaxRecordedAdapter
        if seat not in ('p1', 'p2'):
            raise ValueError('explicit deciding seat required')
        self.factory, self.seat, self.owner = factory, seat, int(seat[1]) - 1
        self.adapter = JaxRecordedAdapter(factory.catalog, owner_side=self.owner, compiled_functions=factory.functions)
        self.adapter.reset(stream_id=1, battle_id=str(identity))
        self.prefix = ()

    def encode(self, lines, request):
        """One growing prefix. Requests in a source log are never public inputs."""
        import jax.numpy as j
        from pokezero.policy_opponent_view import public_policy_lines
        from . import v4_encoder, fp_reply_data, fp_reply_train
        # Ladder-only setup is absent from sampled search worlds and carries no
        # battle evidence. Rating belongs solely to the explicit opponent type.
        exact = [line for line in lines if line.startswith('|') and not line.startswith('|request|')
                 and line not in ('|rated', '|rated|')]
        public = tuple(public_policy_lines(human.seat_lines(exact, self.seat),
                                           hp_visibility={'p1': 'exact', 'p2': 'exact'}))
        if public[:len(self.prefix)] != self.prefix:
            raise ValueError('reply session prefixes must grow monotonically')
        self.adapter.feed(public[len(self.prefix):])
        self.prefix = public
        if (request.get('side') or {}).get('id') != self.seat:
            raise ValueError('private request belongs to another seat')
        history = self.adapter.own_history(request)
        own = v4_encoder.parse_own_requests(self.factory.catalog, [request], owner_sides=[self.owner],
            own_lines=[history], move_histories=[self.adapter._move_history])
        side = j.asarray([self.owner], j.int32)
        post = peer_law_inputs(self.adapter, self.factory.tail, self.owner, boundary=self.factory.boundary)
        encoded = self.factory.functions.law_encode_step(self.adapter.state, own, side, post)
        if np.asarray(encoded.pending_numeric_columns).size:
            raise ValueError('incomplete reply prefix writers')
        for name, coverage in (('numeric_features', 'numeric_written'), ('categorical_ids', 'categorical_written')):
            values = np.asarray(getattr(encoded.observation, name))
            written = np.asarray(getattr(encoded.observation, coverage))
            if not written.any(axis=(0, 1)).all() or np.any(values[~written] != 0):
                raise ValueError('unwritten reply prefix cells')
        appended = self.factory.append(encoded, self.adapter.state, side, post)
        obs = appended
        if not np.asarray(obs.admitted).all() or np.asarray(obs.error).any():
            raise ValueError('v5 reply observation refused')
        result = {name: np.asarray(getattr(obs, name))[0].copy() for name in
                  ('categorical_ids', 'numeric_features', 'token_type_ids', 'attention_mask', 'legal_action_mask', 'switch_targets')}
        numeric = result['numeric_features']
        credit = fp_reply_data.fp_view_opp_hazard_credit(exact, 'p2' if self.seat == 'p1' else 'p1')
        fp_reply_train.redact_peer_view(numeric[None, :23], 'peer-view-v2', np.asarray([credit], np.float32))
        numeric[:23, 34:36] = 0
        if numeric.shape != (29, 132) or not np.isfinite(numeric).all():
            raise ValueError('finite complete v5 reply input required')
        return result


def decode_choice(choice, observation):
    """Request-position choices mapped through the encoder's switch route."""
    if not choice:
        return None
    parts = choice.split()
    if len(parts) < 2 or not parts[1].isdigit():
        return None
    index = int(parts[1]) - 1
    if parts[0] == 'move':
        action = index if 0 <= index < 4 else None
    elif parts[0] == 'switch':
        matches = np.flatnonzero(np.asarray(observation['switch_targets']) == index)
        action = int(matches[0]) + 4 if len(matches) == 1 else None
    else:
        action = None
    if action is not None and not observation['legal_action_mask'][action]:
        return None  # Same censoring contract as teacher_capture's decoder.
    return action


def human_encoding_lines(lines):
    """Project archive-only metadata out of a human encoding prefix.

    Keep the raw replay for facts, requests, decision boundaries and labels.
    This projection is deliberately not part of the shared/FP encoder or the
    public evidence parser. Unknown shapes remain visible and fail closed.
    """
    result = []
    started = False
    for line in lines:
        parts = line.split('|')
        kind = parts[1] if len(parts) > 1 else ''
        if kind in ('start', 'switch', 'drag', 'move', 'turn'):
            started = True
        # Ladder labels and generator seeds are pre-battle metadata, not
        # observed battle evidence. Only the scalar archive forms are removed.
        if not started and kind == 'rated' and len(parts) in (2, 3):
            if not any(tag in line for tag in ('[from]', '[of]')):
                continue
        if not started and kind == 'seed' and len(parts) == 3:
            seed = parts[2].split(',')
            if len(seed) == 4 and all(x.isascii() and x.isdecimal() for x in seed):
                continue
        # An empty name records a player leaving, including during a battle.
        # Named joins remain unchanged; so do malformed seats/extra fields.
        if kind == 'player' and len(parts) == 4 and parts[2] in ('p1', 'p2') and parts[3] == '':
            continue
        result.append(line)
    return result


HUMAN_ADMISSION_POLICY = 'skip-unmatched-own-team-seat-imputation-v1'


def human_rows(tables, factory, row, *, imputations=1, admission=None):
    """Keep legacy seat/imputation skips; all other failures reject the replay.

    Each retained seat uses only its own sampled request and the public prefix.
    An unsupported peer's private sample is never an input to its session.
    Optional admission counters include attempts that precede a later failure.
    """
    if admission is None:
        admission = {}

    def count(reason, seat):
        for key in (reason, f'{reason}:{seat}'):
            admission[key] = admission.get(key, 0) + 1
    lines = [x for x in row['log'].split('\n') if x.startswith('|') and not x.startswith('|request|')]
    facts, lead = human.facts(lines)
    points = human.decisions(lines)
    result = []
    for imputation in range(imputations):
        for seat in ('p1', 'p2'):
            seed = int(hashlib.sha256(f'{row["id"]}:{seat}:{imputation}'.encode()).hexdigest()[:16], 16)
            count('seat_imputation_attempted', seat)
            team = human.draw_team(tables, facts[seat], lead.get(seat), random.Random(seed))
            if team is None:
                count('seat_team_unmatched', seat)
                continue
            count('seat_team_supported', seat)
            session = factory.session(seat, f'{row["id"]}:{seat}:{imputation}')
            for end, owner, kind, label, locked, censor, turn in points:
                if owner != seat:
                    continue
                prefix = human.seat_lines(lines[:end], seat)
                request = human.request(tables, team, prefix, seat, kind, struggle=label == 'move struggle')
                obs = session.encode(human_encoding_lines(lines[:end]), request)
                choice = human.choice(request, label) if censor == 'none' and label else None
                action = decode_choice(choice, obs)
                if censor == 'none' and action is None:
                    censor = 'label_undecodable'
                result.append(dict(obs=obs, label=-1 if censor != 'none' else action,
                    forced=kind == 'switch', locked=bool(locked), turn=turn, kind=human.KINDS.index(kind),
                    seat=int(seat[1]) - 1, replay=int(row['index']), vintage=human.VINTAGES.index(row['vintage']),
                    rating=float(row.get('rating') or 0), imputation=imputation, censor=human.CENSORS.index(censor)))
    return result
