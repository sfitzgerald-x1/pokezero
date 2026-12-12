"""Replay-prefix v5 reply views, redacted to a protocol search root's peer.

Only public prefixes and the deciding seat's own request enter this encoder.
Human own teams are deliberately reconstructed retrospectively from that seat's
whole-game revelations, matching the incumbent recipe: a player knows its own
team and search supplies a complete sampled team. This is NOT independence from
future own-team evidence. Variant draws retain the incumbent's evidence order;
canonical reordering must not silently change its training population. Later
opponent evidence never conditions the deciding seat's sampled team. The current
request's PP/disabled state uses only the pre-decision prefix, never its label.
The law at a real search root contains public hard support and the generator
prior, not the deciding player's private historical damage conclusions. Search
itself evolves simulated evidence below that root; this converter never resets
an ongoing search branch.
"""
from __future__ import annotations

from dataclasses import replace
import functools
import hashlib
import json
import random
import re

import numpy as np

from . import g3rb_views as human, v5_reply_prefix as prefix_rules

SCHEMA = 'pokezero.reply.views.v5'


class ViewError(ValueError):
    """Malformed evidence, with a stable cause and whole-game admission ledger."""

    def __init__(self, message, *, cause=None):
        self.cause = cause or re.sub(r'[^a-z0-9]+', '_', message.lower()).strip('_')
        self.admission = None
        super().__init__(message)


class AvailabilityError(ViewError):
    """Prefix cannot establish availability; censor without creating an input."""

    def __init__(self, cause):
        self.cause = cause
        super().__init__(cause)


class AdmissionRows(list):
    """Rows and their non-optional census, including decisions with no input."""
    def __init__(self, admission):
        super().__init__()
        self.admission = admission


def _checked(function):
    @functools.wraps(function)
    def checked(*args, **kwargs):
        try:
            return function(*args, **kwargs)
        except ViewError:
            raise
        except (ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError):
            raise ViewError('invalid reply view evidence') from None
    return checked


def _raw_candidate_count(row, imputations):
    """Count a rejected source without trusting metadata or encoding anything.

    An unparseable/unbounded source reports count_known=False, not a fictional
    complete zero-row census. For a bounded protocol log the same decision parser
    supplies both the admitted and rejected game's attempted count.
    """
    if (type(row) is not dict or type(row.get('log')) is not str
            or len(row['log']) > 16 * 1024 * 1024
            or type(imputations) is not int or not 1 <= imputations <= 64):
        return 0, False, {}
    raw = row['log'].splitlines()
    if len(raw) > 100000 or any(len(line) > 65536 for line in raw):
        return 0, False, {}
    try:
        lines = prefix_rules.normalize_lines(raw)
        points = human.decisions([x for x in lines if x.startswith('|') and not x.startswith('|request|')])
    except (ValueError, KeyError, IndexError, TypeError, AttributeError, OverflowError):
        return 0, False, {}
    seats = {seat: sum(p[1] == seat for p in points) * imputations for seat in ('p1', 'p2')}
    return len(points) * imputations, True, seats


def reject_game(error, admission, *, attempted, count_known, encoded=0):
    """Shared accounting contract for discarded games at both view entrances.

    decision_discarded counts absent input rows; censor:<cause> counts specific
    causes, including retained partial-label rows. On game refusal every known
    candidate is discarded, including already encoded rows. Operational failures
    are not passed here and remain fatal to the caller.
    """
    admission.update(game_attempted=1, game_refused=1, rejection_cause=error.cause,
        decision_attempted=attempted, decision_discarded=attempted, decision_retained=0,
        decision_encoded=0, decision_count_known=count_known, encoded_rows_discarded=encoded)
    admission['censor:game_refused:' + error.cause] = attempted
    for seat in ('p1', 'p2'):
        if 'decision_attempted:'+seat in admission:
            count = admission['decision_attempted:'+seat]
            admission['decision_discarded:'+seat] = count
            admission['decision_retained:'+seat] = 0
            admission['encoded_rows_discarded:'+seat] = admission.get('decision_encoded:'+seat, 0)
            admission['decision_encoded:'+seat] = 0
            admission['censor:game_refused:'+error.cause+':'+seat] = count
    error.admission = dict(admission)


def merge_admission(aggregate, ledger):
    """Only additive integer counters leave a private per-game ledger."""
    if aggregate is None: return
    for key, value in ledger.items():
        if type(value) is int:
            aggregate[key] = aggregate.get(key, 0) + value
    known = 'games_count_known' if ledger['decision_count_known'] else 'games_count_unknown'
    aggregate[known] = aggregate.get(known, 0) + 1


def _human_boundary(function):
    @functools.wraps(function)
    def counted(*args, **kwargs):
        aggregate = kwargs.get('admission')
        valid_aggregate = aggregate is None or (isinstance(aggregate, dict) and all(
            type(k) is str and type(v) is int and v >= 0 for k, v in aggregate.items()))
        ledger = dict(game_attempted=1, game_refused=0, decision_attempted=0,
            decision_discarded=0, decision_retained=0, decision_count_known=False)
        kwargs['admission'] = ledger
        try:
            if not valid_aggregate:
                raise ViewError('additive admission counter required')
            result = function(*args, **kwargs)
        except ViewError as error:
            # A nested entrance has a private ledger, never the caller's totals.
            if error.admission is not None:
                ledger = dict(error.admission)
            else:
                row = args[2] if function.__name__ == 'human_rows' and len(args) > 2 else (
                    args[1] if function.__name__ == 'human_decisions' and len(args) > 1 else kwargs.get('row'))
                attempted, known, seats = _raw_candidate_count(row, kwargs.get('imputations', 1))
                for seat, count in seats.items(): ledger['decision_attempted:'+seat] = count
                reject_game(error, ledger, attempted=attempted, count_known=known,
                            encoded=ledger.get('decision_encoded', 0))
            if valid_aggregate: merge_admission(aggregate, ledger)
            raise
        merge_admission(aggregate, ledger)
        return result
    return counted


@_checked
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


@_checked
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
    @_checked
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
    @_checked
    def __init__(self, factory, seat, identity):
        from pokezero.recorded_encoder_runner import JaxRecordedAdapter
        if seat not in ('p1', 'p2'):
            raise ValueError('explicit deciding seat required')
        self.factory, self.seat, self.owner = factory, seat, int(seat[1]) - 1
        self.adapter = JaxRecordedAdapter(factory.catalog, owner_side=self.owner, compiled_functions=factory.functions)
        self.adapter.reset(stream_id=1, battle_id=str(identity))
        self.prefix = ()

    @_checked
    def encode(self, lines, request):
        """One growing prefix. Requests in a source log are never public inputs."""
        import jax.numpy as j
        from pokezero.policy_opponent_view import public_policy_lines
        from . import v4_encoder, fp_reply_data, fp_reply_train
        try:
            lines = prefix_rules.normalize_lines(lines)
        except prefix_rules.PrefixError as error:
            raise ViewError(error.cause) from None
        if not isinstance(request, dict):
            raise ViewError('request object required')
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


@_checked
def decode_choice(choice, observation):
    """Decode only a complete canonical request-position choice, never a prefix."""
    if not isinstance(choice, str) or re.fullmatch(r'(move [1-4]|switch [2-6])', choice) is None:
        return None
    legal = np.asarray(observation['legal_action_mask'])
    targets = np.asarray(observation['switch_targets'])
    if (legal.shape != (9,) or legal.dtype != np.bool_ or targets.shape != (5,)
            or targets.dtype.kind not in 'iu' or np.any((targets < -1) | (targets > 5))):
        raise ViewError('invalid action observation')
    kind, number = choice.split(); index = int(number) - 1
    if kind == 'move':
        action = index
    else:
        matches = np.flatnonzero(targets == index)
        action = int(matches[0]) + 4 if len(matches) == 1 else None
    return action if action is not None and legal[action] else None


def _lines(lines):
    if (not isinstance(lines, (list, tuple)) or len(lines) > 100000
            or any(not isinstance(line, str) or len(line) > 65536 for line in lines)):
        raise ViewError('bounded protocol lines required')


@_checked
def human_encoding_lines(lines):
    """Project archive-only metadata out of a human encoding prefix.

    Keep the raw replay for facts, requests, decision boundaries and labels.
    This projection is deliberately not part of the shared/FP encoder or the
    public evidence parser. Unknown shapes remain visible and fail closed.
    """
    _lines(lines)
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


HUMAN_ADMISSION_POLICY = 'original-team-public-legality-and-chosen-label-v4'
CENSORS = human.CENSORS + ('executed_move_substituted',)
PARTIAL_CENSORS = ('cant', 'fainted_before_acting', 'executed_move_substituted')


def substituted_move(lines, end, seat):
    """Successful same-turn Encore before dispatch hides the submitted move.

    This changes only label identity, never the decision's prefix/request. The
    original direct caller (Sleep Talk, Metronome, Assist, Mirror Move, Nature
    Power) remains its submitted choice; attributed child moves do not replace
    that label. A child with no direct caller is already no_action/cant.
    """
    encored = False
    for line in lines[end:]:
        if line.startswith('|turn|'): break
        p = line.split('|'); kind = p[1] if len(p)>1 else ''
        who = human.ident(p[2]) if len(p)>2 else None
        if not who or who[0] != seat: continue
        if kind in ('switch','drag','replace','cant','faint'): return False
        if kind == '-start' and len(p)>3 and human.toid(p[3]).removeprefix('move') == 'encore':
            encored = True
        if kind == 'move': return encored
    return False


@_checked
def human_request(tables, team, prefix, seat, kind):
    """Every non-disabled move lane must have prefix-established availability."""
    try:
        return prefix_rules.request(tables, team, prefix, seat, kind)
    except prefix_rules.PrefixError as error:
        raise AvailabilityError(error.cause) from None


def _rating(row):
    # The source corpus explicitly uses JSON null for an unrated game.
    value = row.get('rating')
    if value is None:
        return 0.0
    if type(value) not in (int, float) or not np.isfinite(value):
        raise ViewError('finite numeric or unrated rating required')
    return float(value)


@_human_boundary
@_checked
def human_decisions(tables, row, *, imputations=1, admission=None):
    """One admission route, available without an encoder for cause censuses.

    Every candidate has a stable ordinal and cause; the census is always returned
    on the sequence, even when no candidate can be encoded. This is not a label
    dataset: accepted records still require the sole human_rows encoding route.
    """
    if type(imputations) is not int or not 1 <= imputations <= 64:
        raise ViewError('positive bounded imputation count required')
    if not isinstance(row, dict) or not isinstance(row.get('log'), str) or len(row['log']) > 16 * 1024 * 1024:
        raise ViewError('bounded human replay required')
    if (not isinstance(row.get('id'), str) or not 0 < len(row['id']) <= 256
            or type(row.get('index')) is not int or row['index'] < 0
            or row.get('vintage') not in human.VINTAGES):
        raise ViewError('typed human replay identity required')
    _rating(row)
    if admission is None:
        admission = {}
    if not isinstance(admission, dict):
        raise ViewError('admission counter object required')

    def count(reason, seat):
        for key in (reason, f'{reason}:{seat}'):
            admission[key] = admission.get(key, 0) + 1
    raw = row['log'].splitlines()
    try:
        lines = prefix_rules.normalize_lines(raw)
    except prefix_rules.PrefixError as error:
        raise ViewError(error.cause) from None
    lines = [x for x in lines if x.startswith('|') and not x.startswith('|request|')]
    facts, lead = human.facts(prefix_rules.original_team_lines(lines))
    refusals = prefix_rules.original_team_refusals(lines)
    points = human.decisions(lines)
    admission['decision_count_known'] = True
    result = AdmissionRows(admission)
    result.lines = lines
    for imputation in range(imputations):
        for seat in ('p1', 'p2'):
            seed = int(hashlib.sha256(f'{row["id"]}:{seat}:{imputation}'.encode()).hexdigest()[:16], 16)
            count('seat_imputation_attempted', seat)
            causes = refusals[seat]
            team = None if causes else human.draw_team(tables, facts[seat], lead.get(seat), random.Random(seed))
            if team is None:
                causes = causes or ('seat_team_unmatched',)
                for cause in causes: count(cause, seat)
            else:
                count('seat_team_supported', seat)
            for ordinal, (end, owner, kind, label, _locked, censor, turn) in enumerate(points):
                if owner != seat:
                    continue
                count('decision_attempted', seat)
                request = None; reasons = causes
                legacy_contested = kind == 'move' and not _locked and censor == 'none'
                if kind == 'move' and censor == 'none' and substituted_move(lines, end, seat):
                    censor = 'executed_move_substituted'; label = None
                if not reasons:
                    try:
                        request = human_request(tables, team, human.seat_lines(lines[:end], seat), seat, kind)
                    except AvailabilityError as error:
                        reasons = (error.cause,)
                        count('request_availability_unestablished', seat)
                if reasons:
                    count('decision_discarded', seat)
                    for cause in reasons: count('censor:'+cause, seat)
                else:
                    count('decision_retained', seat)
                    if censor != 'none': count('censor:'+str(censor), seat)
                result.append(dict(request=request, causes=reasons, end=end, seat=seat, kind=kind,
                    label=label, censor=censor, turn=turn, decision=ordinal, imputation=imputation,
                    legacy_contested=legacy_contested))
    return result


@_human_boundary
@_checked
def human_rows(tables, factory, row, *, imputations=1, admission=None):
    decisions = human_decisions(tables, row, imputations=imputations)
    admission.update(decisions.admission)
    result = AdmissionRows(admission); sessions = {}
    def count(name, seat):
        for key in (name, name+':'+seat): admission[key] = admission.get(key, 0)+1
    try:
        for decision in decisions:
            if decision['causes']: continue
            seat, imputation = decision['seat'], decision['imputation']
            key = seat, imputation
            if key not in sessions: sessions[key] = factory.session(seat, f'{row["id"]}:{seat}:{imputation}')
            request = decision['request']
            count('decision_encoding_attempted', seat)
            obs = sessions[key].encode(human_encoding_lines(decisions.lines[:decision['end']]), request)
            count('decision_encoded', seat)
            censor, label = decision['censor'], decision['label']
            choice = human.choice(request, label) if censor == 'none' and label else None
            action = decode_choice(choice, obs)
            if censor == 'none' and action is None:
                censor = 'label_undecodable'
                count('censor:'+censor, seat)
            forced = decision['kind'] == 'switch'
            result.append(dict(obs=obs, label=-1 if censor != 'none' else action,
                forced=forced, locked=prefix_rules.locked(obs['legal_action_mask'], forced=forced),
                turn=decision['turn'], kind=human.KINDS.index(decision['kind']), seat=int(seat[1])-1,
                decision=decision['decision'], replay=row['index'], vintage=human.VINTAGES.index(row['vintage']),
                rating=_rating(row), imputation=imputation, censor=CENSORS.index(censor)))
    except ViewError as error:
        reject_game(error, result.admission, attempted=len(decisions), count_known=True, encoded=len(result))
        raise
    return result
