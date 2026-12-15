"""Observation parity: the forced-action actor stub does not interfere with the collector's rows, and the suspended
seat's rows from the parity runner.

NON-INTERFERENCE. The parity runner drives the qualified collector tick (v2_collector RefillCollector, one lane,
chunk_steps 1) under a stub actor that returns forced logits, no calculator features and no value
(observation_parity_gate.forced_actor). This module runs the same tick a second time with the REAL actor forward and
calculator path (v5_model.forward and v5_model.calc_features on real-shaped weights), its logits masked to the same
forced action, and compares the two ticks. Everything except the actor's own outputs must be byte-identical:

- Frames: every field except ``probabilities``, ``values`` and ``actor_finite`` (the actor's outputs);
- compacted Rows: every field except ``action_probabilities`` and ``value_estimates``.

``TwinLane`` is a drop-in for the runner's CollectorLane: it steps both collectors, records each difference, and
returns the forced lane's result, so the runner's own comparison is unchanged. ``run`` installs it and calls the
runner's command line on a small fixed witness cohort.

SUSPENDED SEAT. ``suspended_seat_findings`` reads the runner's combined rows (pokezero.observation_parity_row.v1) and
reports every row where a seat the simulator did not ask to act carries a trainable row, a learner row, an opponent
target or a hidden target (the runner's Stage 1 names for these facts).
"""
from __future__ import annotations

import contextlib
import json
from pathlib import Path

import numpy as np

FRAME_EXCLUDED = frozenset({'probabilities', 'values', 'actor_finite'})
ROW_EXCLUDED = frozenset({'action_probabilities', 'value_estimates'})
SUSPENDED_DIFFS = ('trainable_on_unrequested_seat', 'learner_row_on_unrequested_seat',
                   'opponent_target_on_unrequested_seat', 'hidden_target_on_unrequested_seat', 'row_on_waiting_seat')
FORCED_LOGIT = -1.0e30


def actor_weights(config, *, seed=0, include_auxiliary=False):
    """Real-shaped, finite float32 weights for the actor architecture (v5_model.shapes): small normal matrices, unit
    norms and the original value-bin centers. Only the shapes matter here: the logits are masked to the forced action."""
    from . import v5_model
    rng = np.random.default_rng(seed)
    out = {}
    for name, shape in v5_model.shapes(config, include_auxiliary=include_auxiliary).items():
        if name == 'value_centers':
            edges = np.linspace(-1, 1, config.value_bins + 1, dtype=np.float32)
            out[name] = ((edges[:-1] + edges[1:]) / 2).astype(np.float32)
        elif name.endswith('norm.weight') or name.endswith('norm1.weight') or name.endswith('norm2.weight'):
            out[name] = np.ones(shape, np.float32)
        elif name.endswith('.bias'):
            out[name] = np.zeros(shape, np.float32)
        else:
            out[name] = (rng.standard_normal(shape) * 0.02).astype(np.float32)
    v5_model.validate_weights(out, config, include_auxiliary=include_auxiliary)
    return out


_ARCHIVE = {}


@contextlib.contextmanager
def real_masked_actor():
    """The real actor forward and calculator features, with the logits masked to the forced action carried in the
    parameter tree ({'a2_forced_logits': [rows, 9]}: 0 on the action). The real model's value, value logits and
    validity are kept. Chance inputs carried in the tree ({'a2_chance'}) reach transition.step_with_public exactly as
    under the runner's forced actor."""
    from . import v5_model, transition, observation_parity_gate as gate
    original = (v5_model.forward, v5_model.calc_features, transition.step_with_public)

    def strip(params):
        return {k: v for k, v in params.items() if not k.startswith('a2_')}

    def forward(params, inputs, config, *, compute_dtype='float32', calc_features=None):
        import jax.numpy as j
        gate._FORCED['chance'] = params.get('a2_chance')
        config = _ARCHIVE.get('config', config)
        out = original[0](strip(params), inputs, config, compute_dtype=compute_dtype, calc_features=calc_features)
        forced = params['a2_forced_logits']
        if forced.shape != out.policy_logits.shape:
            raise ValueError('forced logits must cover every actor row')
        logits = j.where(forced == 0, out.policy_logits, j.asarray(FORCED_LOGIT, out.policy_logits.dtype))
        return v5_model.Output(logits, out.value, out.value_logits, out.valid)

    def calc_features(params, inputs, config, *, ops=None):
        return original[1](strip(params), inputs, _ARCHIVE.get('config', config), ops=ops)

    def step_with_public(state, actions, table, trackers, *, belief_tables=None, chance_inputs=None):
        chance = gate._FORCED['chance'] if chance_inputs is None else chance_inputs
        return original[2](state, actions, table, trackers, belief_tables=belief_tables, chance_inputs=chance)

    v5_model.forward, v5_model.calc_features, transition.step_with_public = forward, calc_features, step_with_public
    from pokezero import v5_calc
    saved_a3 = dict(v5_calc.A3)
    if 'a3' in _ARCHIVE:   # stress: smaller A3 budgets push calls past their cap (bitwise-equal paths by contract)
        v5_calc.A3.update(_ARCHIVE['a3'])
    try:
        yield
    finally:
        v5_calc.A3.clear(); v5_calc.A3.update(saved_a3)
        v5_model.forward, v5_model.calc_features, transition.step_with_public = original
        gate._FORCED['chance'] = None


def _counter(lane, name):
    """A collector Book counter of a lane (None when absent on this tree)."""
    value = getattr(getattr(lane, 'book', None), name, None)
    return None if value is None else int(np.asarray(value))


@contextlib.contextmanager
def _actor_context(context):
    """Swap the runner module's forced_actor for ``context`` while a lane method runs."""
    from . import observation_parity_gate as gate
    saved = gate.forced_actor
    gate.forced_actor = context
    try:
        yield
    finally:
        gate.forced_actor = saved


def compare_frames(forced, real):
    """Field names (with first differing index) where two Frames records differ, outside the actor's outputs."""
    diffs = []
    for name in sorted(set(forced) | set(real)):
        if name in FRAME_EXCLUDED:
            continue
        a, b = forced.get(name), real.get(name)
        if a is None and b is None:
            continue
        if a is None or b is None:
            diffs.append(dict(field=name, kind='presence'))
            continue
        a, b = np.asarray(a), np.asarray(b)
        if a.shape != b.shape or a.dtype != b.dtype:
            diffs.append(dict(field=name, kind='shape', forced=[list(a.shape), str(a.dtype)], real=[list(b.shape), str(b.dtype)]))
        elif a.tobytes() != b.tobytes():
            where = np.argwhere(a != b) if a.dtype != np.float32 else np.argwhere(a.view(np.uint32) != b.view(np.uint32))
            diffs.append(dict(field=name, kind='value', first=[int(x) for x in where[0]] if len(where) else None,
                              count=int(len(where))))
    return diffs


def compare_rows(forced, real):
    """Differences between two lists of compacted rows (dicts), outside the actor's outputs."""
    if len(forced) != len(real):
        return [dict(field='row_count', kind='value', forced=len(forced), real=len(real))]
    diffs = []
    for index, (a, b) in enumerate(zip(forced, real)):
        for item in compare_frames({k: v for k, v in a.items() if k not in ROW_EXCLUDED},
                                   {k: v for k, v in b.items() if k not in ROW_EXCLUDED}):
            diffs.append(dict(item, row=index))
    return diffs


def archive_weights(path, config, *, expected_sha256):
    """The actor archive's arrays (network, calculator layer and tables) as one parameter tree, read directly, and
    the archive's own model configuration (from its metadata), which the real actor then runs with in place of the
    runner's: every network tensor must match that configuration's shapes. The calculator arrays are kept as the
    archive carries them, so calc_features runs the real calculator path. ``config`` is the runner's configuration;
    the observation inputs must have the widths both configurations read."""
    import hashlib
    from . import v5_model
    blob = open(path, 'rb').read()
    if hashlib.sha256(blob).hexdigest() != expected_sha256:
        raise ValueError('actor archive sha256 differs')
    import io
    with np.load(io.BytesIO(blob), allow_pickle=False) as archive:
        metadata = json.loads(archive['metadata_json'].tobytes())
        params = {name: archive[name] for name in archive.files if name != 'metadata_json'}
    archived = v5_model.V5ModelConfig.from_metadata(metadata['model'])
    if metadata.get('auxiliary_heads') is not False and archived.label_vocabulary != config.label_vocabulary:
        raise ValueError('an archive with auxiliary heads must carry the runner\'s label vocabulary')
    _ARCHIVE['label_vocabulary_equal'] = archived.label_vocabulary == config.label_vocabulary
    for field in ('category_vocab_size', 'category_vocabulary_sha256'):
        if getattr(archived, field) != getattr(config, field):
            raise ValueError(f'archive model {field} {getattr(archived, field, None)} differs from the runner\'s '
                             f'{getattr(config, field)}')
    config = archived
    _ARCHIVE['config'] = config
    for name, shape in v5_model.shapes(config).items():
        if name in params and tuple(params[name].shape) != tuple(shape):
            raise ValueError(f'archive tensor {name} has shape {params[name].shape}, the architecture needs {shape}')
    missing = sorted(set(v5_model.shapes(config)) - set(params))
    if missing:
        raise ValueError(f'archive lacks network tensors: {missing[:4]}')
    return params


def make_twin_lane(base, *, seed=0, log=None, stream=None, archive=None):
    """A CollectorLane subclass (``base`` is the runner's CollectorLane) that steps a forced and a real-actor collector
    in lock step and appends every difference to ``log`` (a list), and to ``stream`` (a text file, one JSON line per
    tick, flushed) when given, so a run that stops early keeps every finished tick."""
    log = [] if log is None else log

    class RealLane(base):
        def __init__(self, readers, **kwargs):
            super().__init__(readers, **kwargs)
            self.weights = None

        def params(self, policy_actions, chance=None):
            import jax.numpy as j
            if self.weights is None:
                source = (archive_weights(archive[0], self.readers.model_config, expected_sha256=archive[1]) if archive
                          else actor_weights(self.readers.model_config, seed=seed))
                self.weights = {k: j.asarray(v) for k, v in source.items()}
            return tuple(dict(self.weights, **tree) for tree in super().params(policy_actions, chance))

        def start(self, initialized, truth, *, stream_id, sampling_seed=1):
            with _actor_context(real_masked_actor):
                return super().start(initialized, truth, stream_id=stream_id, sampling_seed=sampling_seed)

        def step(self, policy_actions, chance=None):
            with _actor_context(real_masked_actor):
                return super().step(policy_actions, chance)

    class TwinLane(base):
        twin_log = log

        def __init__(self, readers, **kwargs):
            super().__init__(readers, **kwargs)
            self.real = RealLane(readers, **kwargs)
            self.ticks = 0

        def start(self, initialized, truth, *, stream_id, sampling_seed=1):
            carry = super().start(initialized, truth, stream_id=stream_id, sampling_seed=sampling_seed)
            self.real.start(initialized, truth, stream_id=stream_id, sampling_seed=sampling_seed)
            self.ticks = 0
            return carry

        def step(self, policy_actions, chance=None):
            forced = super().step(policy_actions, chance)
            real = self.real.step(policy_actions, chance)
            diffs = compare_frames(forced.frames, real.frames) + compare_rows(forced.rows, real.rows)
            if forced.status != real.status:
                diffs.append(dict(field='status', kind='value', forced=forced.status, real=real.status))
            entry = dict(tick=self.ticks, policy=[int(x) for x in np.asarray(policy_actions).reshape(-1)],
                         rows=len(forced.rows), diffs=diffs,
                         calc_overflow=_counter(self.real, 'calc_overflow'), calc_calls=_counter(self.real, 'calc_calls'),
                         archive_label_vocabulary_equal=_ARCHIVE.get('label_vocabulary_equal'))
            log.append(entry)
            if stream is not None:
                stream.write(json.dumps(entry, sort_keys=True) + '\n')
                stream.flush()
            self.ticks += 1
            return forced

    return TwinLane


def run(argv, out_log, *, seed=0, archive=None):
    """Run the parity runner's command line (``argv``) with TwinLane installed and write the tick log (JSON lines).
    Returns (ticks, ticks with a difference)."""
    from . import observation_parity_gate as gate
    log = []
    saved = gate.CollectorLane
    with open(out_log, 'w', encoding='utf-8') as stream:
        gate.CollectorLane = make_twin_lane(saved, seed=seed, log=log, stream=stream, archive=archive)
        try:
            gate.main(argv)
        finally:
            gate.CollectorLane = saved
    return len(log), sum(1 for entry in log if entry['diffs'])


def suspended_seat_findings(rows, case_prefix):
    """Rows of the runner's combined record for cases starting with ``case_prefix`` where the simulator did not ask the
    seat to act and the collector still gave it a learner row or an auxiliary target."""
    findings = []
    for row in rows:
        if not str(row.get('case', '')).startswith(case_prefix):
            continue
        hit = [d for d in row.get('diffs') or () if d in SUSPENDED_DIFFS]
        if hit:
            findings.append(dict(case=row['case'], step=row.get('step'), seat=row.get('seat'), diffs=hit,
                                 sim_requested=row.get('sim_requested'), sim_wait=row.get('sim_wait')))
    return findings


def read_rows(path):
    """JSON-lines rows."""
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main(argv=None):
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    twin = sub.add_parser('twin', help='run the parity runner with the twin lane; arguments after -- go to the runner')
    twin.add_argument('--log', required=True)
    twin.add_argument('--seed', type=int, default=0)
    twin.add_argument('--actor-archive', default=None, help='actor archive whose weights and calculator layer the real '
                      'collector runs (development only); random real-shaped weights without it')
    twin.add_argument('--actor-archive-sha256', default=None)
    twin.add_argument('--a3-budgets', default=None, help='JSON budgets replacing the calculator\'s A3 shares in the '
                      'real collector only (a stress that drives calls past their cap), e.g. {"two": 0.0001}')
    twin.add_argument('runner', nargs=argparse.REMAINDER)
    seat = sub.add_parser('suspended', help="report the suspended seat's rows")
    seat.add_argument('--rows', required=True)
    seat.add_argument('--case', default='effect_probes/pin_n28_spikes_ko_suspended_request')
    a = p.parse_args(argv)
    if a.command == 'twin':
        runner = a.runner[1:] if a.runner[:1] == ['--'] else a.runner
        if bool(a.actor_archive) != bool(a.actor_archive_sha256):
            p.error('--actor-archive and --actor-archive-sha256 go together')
        archive = (a.actor_archive, a.actor_archive_sha256) if a.actor_archive else None
        if a.a3_budgets:
            _ARCHIVE['a3'] = {k: float(v) for k, v in json.loads(a.a3_budgets).items()}
        ticks, differing = run(runner, a.log, seed=a.seed, archive=archive)
        print(json.dumps(dict(ticks=ticks, ticks_with_differences=differing)))
        return 0 if ticks and not differing else 1
    findings = suspended_seat_findings(read_rows(a.rows), a.case)
    print(json.dumps(dict(case=a.case, findings=findings), sort_keys=True))
    return 1 if findings else 0


if __name__ == '__main__':
    raise SystemExit(main())
