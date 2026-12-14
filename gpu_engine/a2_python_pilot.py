"""Pilot: the Python view (P) against the wire owner encoder on the directed effect-probe witnesses, tokens 0-22.

Diagnostic only. The simulator alone plays each witness script (no engine). Each seat's own channel and its requests
feed two owning streams per seat:
- P: `a2_python_view.PythonOwner`, the production Python encoder;
- B2: the production wire owner backend (`live_protocol_actor.JaxBackend`), whose 23 encoded tokens are the ones the
  public29 view copies into tokens 0-22.
At every boundary where the simulator requests a seat, both views are compared with `a2_python_view.compare_PW`.

usage: python -m gpu_engine.a2_python_pilot --out DIR [--shard I/N] [--deadline SECONDS] [--pattern GLOB ...]
"""
import argparse
import copy
import fnmatch
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
WIRE_LINES = False   # --wire-lines: both owners read the channel through effect_probe_device.wire_lines


class Simulator:
    def __init__(self, node, root):
        self.process = subprocess.Popen([node, '-r', str(ROOT / 'gpu_engine/a2_request_capture.cjs'),
                                         str(ROOT / 'gpu_engine/effect_probe.cjs'), str(root)],
                                        stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)

    def ask(self, **command):
        self.process.stdin.write(json.dumps(command) + '\n'); self.process.stdin.flush()
        line = self.process.stdout.readline()
        if not line:
            raise RuntimeError('simulator exited')
        reply = json.loads(line)
        if not reply.pop('ok'):
            raise RuntimeError(reply['error'])
        return reply

    def close(self):
        self.process.stdin.close(); self.process.wait(timeout=30)


def readers(encoder_root, set_posterior_law, self_moves, literal_sets=None):
    from dataclasses import replace
    import jax
    jax.config.update('jax_enable_x64', False)
    jax.config.update('jax_default_matmul_precision', 'highest')
    from pokezero.dex import load_showdown_dex_cached
    from pokezero.randbat import load_gen3_randbat_source_cached
    from pokezero.randbat_vocab import gen3_category_vocabulary
    from pokezero.live_protocol_actor import ActorContract, _vocab_sha
    from pokezero.local_showdown import LocalShowdownConfig
    from pokezero.observation import ObservationFeatureMasks
    from pokezero.showdown import V4_REPLAY_OBSERVATION_SPEC
    from pokezero.live_protocol_runtime import CompiledEncoderFunctions
    from gpu_engine import public_belief, v4_encoder
    contract = replace(ActorContract.champion(), self_moves=self_moves, set_posterior_law=set_posterior_law)
    vocabulary = gen3_category_vocabulary(encoder_root, include_feature_pack_v4=True)
    if _vocab_sha(vocabulary) != contract.category_vocab_sha256 and os.environ.get('A2_VOCABULARY'):
        from pokezero.category_vocab import CategoryVocabulary
        doc = json.loads(Path(os.environ['A2_VOCABULARY']).read_text())
        vocabulary = CategoryVocabulary(tuple(doc['tokens']), doc['oov_buckets'], doc['aliases'])
    source = load_gen3_randbat_source_cached(encoder_root)
    binding = dict(vocab_sha256=_vocab_sha(vocabulary), source_hash=source.metadata.source_hash)
    if binding['vocab_sha256'] != contract.category_vocab_sha256 or binding['source_hash'] != contract.belief_set_source_hash:
        raise ValueError('encoder root does not give the contract\'s vocabulary and source: %r' % binding)
    law_prior = None
    if literal_sets is not None:
        # W over the witnesses' literal source, as the registered witness run compiles it; P stays bound to the
        # production source and is not run in this mode.
        from gpu_engine import device_set_posterior, effect_probe_device
        from gpu_engine.observation_parity_gate import a2_witness_law_prior
        source = effect_probe_device.literal_source(literal_sets, load_showdown_dex_cached(encoder_root))
        device_set_posterior.register_source(source)
        contract = replace(contract, belief_set_source_hash=source.metadata.source_hash)
        if set_posterior_law is not None:
            law_prior, binding['law_prior_sha256'] = a2_witness_law_prior(source)
        binding['literal_source_hash'] = source.metadata.source_hash
    catalog = v4_encoder.compile_encoder(public_belief.compile_source(source), load_showdown_dex_cached(encoder_root),
                                         vocabulary, checkpoint_sha256=contract.checkpoint_sha256,
                                         feature_masks=contract.encoder_masks())
    masks = dict(catalog.masks.__dict__); masks['opponent_tendency_stats_block'] = masks.pop('stats_block')
    config = LocalShowdownConfig(showdown_root=encoder_root, node_binary=os.environ.get('A_NODE', 'node'),
                                 observation_spec=V4_REPLAY_OBSERVATION_SPEC,
                                 feature_masks=ObservationFeatureMasks(**masks),
                                 category_vocab=catalog.vocabulary, set_belief_source=True)
    from types import SimpleNamespace
    return SimpleNamespace(contract=contract, catalog=catalog, python_config=config, law_prior=law_prior,
                           literal=literal_sets is not None, functions=CompiledEncoderFunctions(catalog), binding=binding)


def _valid_terms(state, own, catalog, sides, law_inputs):
    """Diagnostic only: the encoder's validity terms (gpu_engine/v4_encoder.encode, in its order), each evaluated with
    the same functions on the same state, so a refused observation names the term that failed."""
    import numpy as np
    import jax.numpy as jnp
    from gpu_engine import public_belief_snapshot, public_context, public_switch_evidence
    b = lambda x: bool(np.asarray(x).all())
    context, tables, mons = state.context, catalog.context, state.mons
    t = dict(binding=b(jnp.all(state.binding == catalog.binding, axis=-1)) and b(jnp.all(own.binding == catalog.binding, axis=-1)),
             needs_more=not b(~state.cursor.needs_more), tendency_raw_pending=not b(~context.tendency_raw_pending),
             toxic_raw_pending=not b(~context.toxic_raw_pending), refresh_family=np.asarray(context.refresh.family).tolist())
    valid = jnp.ones(state.mons.encounter.shape[0], bool)
    summary, cache_ok = public_belief_snapshot.read(context.refresh.controller.visible, state.beliefs, catalog.source.device)
    t['cache_ok'] = b(cache_ok)
    t['nonproc'] = None if context.nonproc is None or tables.nonproc is None else b(public_context.validate_nonproc(context, mons, tables))
    t['mudshot'] = None if context.mudshot is None or tables.mudshot is None else b(
        public_context.validate_mudshot(context, mons, catalog.source.device, tables, summary.effective))
    t['switches'] = None if context.switches is None or tables.switches is None else b(public_switch_evidence.validate(
        context.switches, tables.switches, mons, context.abilities, catalog.source.device, summary.effective, context.sleep.live))
    context2, beliefs2, boundary_ok = public_context.observation_boundary_copy(context, state.beliefs, mons,
        catalog.source.device, tables, valid=valid)
    t['boundary_ok'] = b(boundary_ok)
    summary2, cache_ok2 = public_belief_snapshot.read(context2.refresh.controller.visible, beliefs2, catalog.source.device)
    t['cache_ok_after_boundary'] = b(cache_ok2)
    if law_inputs is not None:
        from gpu_engine.set_posterior_features import apply_law
        summary_law, posterior_ok = apply_law(summary2, law_inputs, beliefs2, catalog.source.device)
        t['law_posterior_ok'] = b(posterior_ok)
        from gpu_engine.public_belief_features import _bits
        weights = np.asarray(law_inputs.weights)
        observer = int(np.asarray(sides)[0])
        selected = np.asarray(_bits(summary_law.effective[jnp.arange(weights.shape[0]), observer], weights.shape[-1]))
        t['law_weights'] = [dict(slot=k, weight_sum=float(weights[0, k].sum()), nonzero=int((weights[0, k] > 0).sum()),
                                 selected=int(selected[0, k].sum()),
                                 lane_mismatch=int(((weights[0, k] > 0) != selected[0, k]).sum()),
                                 finite=bool(np.isfinite(weights[0, k]).all()))
                            for k in range(weights.shape[1])]
        try:
            t['law_inputs'] = {k: np.asarray(getattr(law_inputs, k)).tolist() for k in law_inputs._fields
                               if np.asarray(getattr(law_inputs, k)).size <= 64}
        except Exception:
            pass
    return t


def _admission_trace(state, own, catalog, sides, law_inputs):
    """Diagnostic only: evaluate the encode op by op and record each assembly overlay's admission, so a refused
    observation names the component (the overlay call's line in its caller) that cleared `admitted`."""
    import inspect
    import jax
    import numpy as np
    from gpu_engine import v4_assembly, v4_encoder
    trace = []
    last = {}
    def wrap(module, name):
        original = getattr(module, name)
        def traced(result, patch, *args, **kwargs):
            before = bool(np.asarray(result.admitted).all())
            out = original(result, patch, *args, **kwargs)
            last['attention'] = np.asarray(out.attention_mask)
            frame = inspect.stack()[1]
            admitted = getattr(patch, 'admitted', None)
            trace.append(dict(fn=name, caller='%s:%d' % (frame.filename.rsplit('/', 1)[-1], frame.lineno),
                              section=kwargs.get('section'), before=before, after=bool(np.asarray(out.admitted).all()),
                              patch_admitted=None if admitted is None else bool(np.asarray(admitted).all())))
            return out
        setattr(module, name, traced)
        return module, name, original
    saved = [wrap(v4_assembly, 'overlay'), wrap(v4_assembly, 'overlay_public_team'),
             wrap(v4_assembly, 'overlay_public_active'), wrap(v4_encoder, '_overlay_active')]
    try:
        with jax.disable_jit():
            kwargs = {} if law_inputs is None else dict(set_posterior=law_inputs)
            out = v4_encoder.encode(state, own, catalog, observer_sides=sides, **kwargs)
    finally:
        for module, name, original in saved:
            setattr(module, name, original)
    return dict(base_admitted=trace[0]['before'] if trace else None, overlays=len(trace),
                cleared=[t for t in trace if t['before'] and not t['after']],
                refused_patches=[t for t in trace if t['patch_admitted'] is False][:10],
                final_admitted=bool(np.asarray(out.observation.admitted).all()),
                opponent_attended=None if 'attention' not in last else last['attention'][0, 7:13].tolist())


class WireOwner:
    """The production wire owner backend over one seat's channel; sticky refusal."""
    def __init__(self, r, owner_side, case):
        from pokezero.live_protocol_actor import JaxBackend
        self.owner = 'p%d' % (owner_side + 1); self.refusal = None; self.history = []; self.requests = 0
        self.battle_id = 'a2-%s-%s' % (case, self.owner); self.contract = r.contract
        self.diagnosis = None
        try:
            self.backend = JaxBackend(r.contract, catalog=r.catalog, battle_id=self.battle_id, owner=self.owner,
                                      stream_id=1, compiled_functions=r.functions)
            if getattr(r, 'law_prior', None) is not None:
                self.backend.adapter.law_prior = r.law_prior     # the witness runs' disclosed uniform literal prior
        except Exception as error:
            self.refusal = 'construct: %s: %s' % (type(error).__name__, error)

    def _diagnose(self, request_line):
        # Diagnostic only, on an already-refused stream: run the SAME compiled encode once more on the adapter's
        # state and the inputs its refused encode used, and name what the admission check rejected (admission, pending
        # columns, unwritten nonzero cells, the law weights on the opponent tokens).
        import numpy as np
        import jax.numpy as jnp
        from pokezero.live_protocol_actor import _packet
        from gpu_engine.a2_python_view import column_name
        adapter = self.backend.adapter
        side = int(self.owner[1]) - 1
        request = _packet(request_line, self.owner)
        own_lines = None if getattr(adapter.catalog, 'self_moves', None) is None else [adapter.own_history(request)]
        history = {} if own_lines is None else dict(move_histories=[adapter._move_history])
        own = adapter.encoder.parse_own_requests(adapter.catalog, [request], owner_sides=[side], own_lines=own_lines, **history)
        sides = jnp.array([side], jnp.int32)
        if getattr(adapter.catalog.masks, 'set_posterior_law', None) is not None:
            out = adapter.law_encode_step(adapter.state, own, sides, adapter.last_law_inputs)
        else:
            out = adapter.encode_step(adapter.state, own, sides)
        o = out.observation
        terms = None
        try:
            terms = _valid_terms(adapter.state, own, adapter.catalog, sides,
                                 adapter.last_law_inputs if getattr(adapter.catalog.masks, 'set_posterior_law', None) is not None else None)
        except Exception as failure:
            terms = dict(error='%s: %s' % (type(failure).__name__, str(failure)[:300]))
        try:
            trace = _admission_trace(adapter.state, own, adapter.catalog, sides,
                                     adapter.last_law_inputs if getattr(adapter.catalog.masks, 'set_posterior_law', None) is not None else None)
        except Exception as failure:
            trace = dict(error='%s: %s' % (type(failure).__name__, str(failure)[:300]))
        d = dict(admitted=bool(np.asarray(o.admitted).all()), valid_terms=terms, admission=trace,
                 pending_numeric_columns=np.asarray(out.pending_numeric_columns).tolist(),
                 full_encoder_admitted=np.asarray(out.full_encoder_admitted).tolist())
        for name, cover in (('numeric_features', 'numeric_written'), ('categorical_ids', 'categorical_written')):
            v = np.asarray(getattr(o, name))[0]; w = np.asarray(getattr(o, cover))[0]
            never = [int(c) for c in np.nonzero(~w.any(axis=0))[0]]
            stray = [dict(token=int(t), column=int(c), name=column_name(name, int(c)), value=float(v[t, c]))
                     for t, c in np.argwhere((~w) & (v != 0))[:20]]
            d[name] = dict(never_written=[(c, column_name(name, c)) for c in never], unwritten_nonzero=stray)
        weights = np.asarray(out.posterior_weights)[0]
        attention = np.asarray(o.attention_mask)[0]
        d['law'] = [dict(token=7 + k, attended=bool(attention[7 + k]), weight_sum=float(weights[k].sum()),
                         support=int((weights[k] > 0).sum()), finite=bool(np.isfinite(weights[k]).all()))
                    for k in range(weights.shape[0])]
        d['posterior_reason'] = np.asarray(out.posterior_reason)[0].tolist()
        return d

    def feed(self, lines):
        if self.refusal: return
        try:
            self.backend.ingest(tuple(lines)); self.history.extend(lines)
            self.requests += sum(1 for x in lines if x.startswith('|request|'))
        except Exception as error:
            self.refusal = 'feed: %s: %s' % (type(error).__name__, str(error)[:500])
            import hashlib, re
            cause = error.__cause__ or error.__context__
            match = re.search(r'sha256=([0-9a-f]{64})', str(error))
            line = next((x for x in lines if match and hashlib.sha256(x.encode()).hexdigest() == match.group(1)), None)
            self.diagnosis = dict(cause=None if cause is None else '%s: %s' % (type(cause).__name__, str(cause)[:500]),
                                  line=line)

    def view(self, request_line):
        import numpy as np
        from pokezero.live_protocol_actor import OwnerSnapshot
        if self.refusal: return None
        try:
            snapshot = OwnerSnapshot(self.contract.namespace, self.battle_id, self.owner, 0, 1, 0, tuple(self.history),
                                     '0' * 64, self.requests, request_line)
            arrays, targets = self.backend.encode(snapshot)
            out = {k: np.asarray(arrays[k]) for k in ('numeric_features', 'categorical_ids', 'token_type_ids',
                                                       'attention_mask', 'legal_action_mask')}
            out['switch_targets'] = np.asarray(targets, dtype=np.int32); out['admitted'] = True
            return out
        except Exception as error:
            self.refusal = 'view: %s: %s' % (type(error).__name__, str(error)[:500])
            try:
                self.diagnosis = self._diagnose(request_line)
            except Exception as failure:
                self.diagnosis = dict(error='%s: %s' % (type(failure).__name__, failure))
            return None


def run_scenario(path, sim, r, ledger):
    from gpu_engine import effect_probe as ep
    from gpu_engine import a2_python_view as pv
    from gpu_engine.a2_records import sim_seat
    scenario = ep.load_scenario(path); cases = ep.enumerate_cases(scenario)
    prepared = sim.ask(cmd='prepare', teams=scenario['teams'])
    ties = [ep.step_inputs(scenario, c, 0)[1]['initial_tie'] for c in cases]
    started = sim.ask(cmd='start', format=scenario['format'], seed=scenario['seed'], cases=len(cases),
                      sets=prepared['sets'], initial_ties=ties, device=True)
    out = []
    owners = []
    for i, case in enumerate(cases):
        name = '%s/%s' % (scenario['move'], case['case_id'])
        owners.append(dict(name=name, P=[None if r.literal else pv.PythonOwner(r, s, name, allow_undeclared=True) for s in (0, 1)],
                           W=[WireOwner(r, s, name) for s in (0, 1)], live=True, last=None, pending=False,
                           rec=dict(case=name, views=0, compared=0, diff_views=0, diff_cells=0, p_refused=None,
                                    w_refused=None, stop=None, first=None)))
        if any(e['kind'] in ('INITIAL_RANDOM', 'UNRESOLVED') for e in started['audit']):
            owners[-1]['live'] = False; owners[-1]['rec']['stop'] = 'UNRESOLVED_INITIAL_CHANCE'

    def boundary(o, step, channels, requests, ended=False):
        rec = o['rec']
        latest = [None, None]
        for side, text in requests or ():
            latest[side] = text
        for side in (0, 1):
            lines = list(channels[side]) if channels else []
            if WIRE_LINES:
                from gpu_engine.effect_probe_device import wire_lines
                lines = wire_lines(lines)
            request = json.loads(latest[side]) if latest[side] else None
            line = '|request|' + json.dumps(request) if request is not None else None
            o['W'][side].feed(lines + ([line] if line else []))
            if o['P'][side] is not None:
                try:
                    o['P'][side].feed(lines, step=step)
                except pv.PRefused:
                    pass
            if ended or request is None or not sim_seat(request)[0]:
                continue
            rec['views'] += 1
            w = o['W'][side].view(line)
            if w is None and rec['w_refused'] is None:
                rec['w_refused'] = dict(step=step, seat=side, reason=o['W'][side].refusal,
                                        diagnosis=o['W'][side].diagnosis, lines=lines[-40:])
            p = None
            if o['P'][side] is not None:
                try:
                    p = o['P'][side].view(request, step=step)
                except pv.PRefused as error:
                    if rec['p_refused'] is None:
                        rec['p_refused'] = dict(step=step, seat=side, **error.reason)
            if p is None or w is None:
                continue
            diffs = pv.compare_PW(p, w)
            rec['compared'] += 1
            if diffs:
                rec['diff_views'] += 1; rec['diff_cells'] += len(diffs)
                ledger.add(rec['case'], step, side, diffs)
                if rec['first'] is None:
                    rec['first'] = dict(step=step, seat=side, n=len(diffs), diffs=diffs[:12], lines=lines[-30:])

    for i, o in enumerate(owners):
        if o['live']:
            boundary(o, 0, started['channels'][i], started['requests'][i])
    pending = [bool(s.get('residual_pending')) for s in started['snapshots']]
    for step, script in enumerate(scenario['script']):
        live = [o['live'] for o in owners]
        if not any(live):
            break
        tapes, choices = [], []
        for i, o in enumerate(owners):
            body, aux = ep.step_inputs(scenario, cases[i], step)
            if pending[i] and o['last'] is not None:
                body, aux = o['last'][0], dict(o['last'][1], entry_ties=aux['entry_ties'])
            else:
                o['last'] = (body, aux)
            tapes.append(dict(schema=ep.TAPE_SCHEMA, nonce='%s:%d:%d' % (scenario['move'], i, step), **body,
                              entry_ties=list(aux['entry_ties']), resuming=bool(pending[i])))
            choices.append(list(script))
        reply = sim.ask(cmd='step', tapes=tapes, choices=choices, live=live)
        for i, o in enumerate(owners):
            if not live[i]:
                continue
            res = reply['results'][i]
            if any(e['kind'] == 'UNRESOLVED' for e in res['audit']):
                o['live'] = False; o['rec']['stop'] = 'UNRESOLVED@%d' % step; continue
            if res['error']:
                o['live'] = False; o['rec']['stop'] = 'SIM_ERROR@%d' % step; continue
            boundary(o, step + 1, res['channels'], reply['requests'][i], ended=bool(res['snapshot']['ended']))
            pending[i] = bool(res['snapshot'].get('residual_pending'))
            if res['snapshot']['ended']:
                o['live'] = False
    global _P_CONSTRUCTED_SAMPLES
    for o in owners:
        for p in o['P']:
            if p is not None and _P_CONSTRUCTED_SAMPLES > 0 and p.refusal is None and p.views:
                # The run record's p_constructed for the first owners that produced a view.
                from gpu_engine.a2_python_constructed import p_constructed
                o['rec'].setdefault('p_constructed', []).append(dict(
                    owner=p.owner, **p_constructed(p, registered_root=os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT'))))
                _P_CONSTRUCTED_SAMPLES -= 1
            if p is not None:
                p.close()
        out.append(o['rec'])
    return out


_P_CONSTRUCTED_SAMPLES = int(os.environ.get('A2_P_CONSTRUCTED_SAMPLES', '0'))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--shard', default='0/1')
    parser.add_argument('--deadline', type=float, default=1500)
    parser.add_argument('--pattern', action='append', default=None)
    parser.add_argument('--law', type=int, default=3)
    parser.add_argument('--self-moves', type=int, default=1)
    parser.add_argument('--wire-lines', action='store_true')
    parser.add_argument('--literal-source', action='store_true',
                        help='W over the literal source of every effect-probe scenario (P is not run)')
    args = parser.parse_args(argv)
    global WIRE_LINES
    WIRE_LINES = args.wire_lines
    start = time.monotonic()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    index, count = (int(x) for x in args.shard.split('/'))
    patterns = args.pattern or ['pin_*', 'transform_*', 'wh_*', 'attract_*', 'sleepclause*', 'yawn_*', 'counter_*',
                                'trick_*', 'forecast_*', '*']
    paths, seen = [], set()
    for pattern in patterns:
        for p in sorted((ROOT / 'gpu_engine/effect_probes').glob('*.json')):
            if p.name.endswith('.a2_expect.json') or p in seen or not fnmatch.fnmatch(p.name, pattern + '.json' if not pattern.endswith('.json') else pattern):
                continue
            seen.add(p); paths.append(p)
    paths = paths[index::count]
    from gpu_engine.a2_python_view import ColumnLedger
    sim = Simulator(os.environ.get('A_NODE', 'node'), os.environ['POKEZERO_ENGINE_SHOWDOWN_ROOT'])
    literal_sets = None
    if args.literal_source:
        from gpu_engine import effect_probe as ep
        every = [ep.load_scenario(p) for p in paths]        # the run's own witness set, as the registered run builds it
        teams = {json.dumps(x['teams'], sort_keys=True): x['teams'] for x in every}
        literal_sets = [sim.ask(cmd='prepare', teams=t)['sets'] for _, t in sorted(teams.items())]
    r = readers(os.environ['POKEZERO_SHOWDOWN_ROOT'], args.law or None, bool(args.self_moves), literal_sets)
    ledger = ColumnLedger(); records = []; errors = []; done = 0
    setup = time.monotonic() - start
    with open(out / ('cases-%d.jsonl' % index), 'w') as stream:
        for path in paths:
            if time.monotonic() - start > args.deadline:
                break
            try:
                rows = run_scenario(path, sim, r, ledger)
            except Exception as error:
                errors.append(dict(scenario=path.name, error='%s: %s' % (type(error).__name__, str(error)[:500]),
                                   trace=traceback.format_exc()[-1500:]))
                try:
                    sim.close()
                except Exception:
                    pass
                sim = Simulator(os.environ.get('A_NODE', 'node'), os.environ['POKEZERO_ENGINE_SHOWDOWN_ROOT'])
                continue
            done += 1
            for row in rows:
                records.append(row); stream.write(json.dumps(row, sort_keys=True, default=str) + '\n')
            stream.flush()
    summary = dict(shard=args.shard, scenarios_total=len(paths), scenarios_done=done, scenario_errors=errors,
                   setup_seconds=setup, seconds=time.monotonic() - start, binding=r.binding,
                   law=args.law, self_moves=bool(args.self_moves),
                   cases=len(records), views=sum(x['views'] for x in records),
                   compared=sum(x['compared'] for x in records), diff_views=sum(x['diff_views'] for x in records),
                   diff_cells=sum(x['diff_cells'] for x in records),
                   cases_with_diff=sum(1 for x in records if x['diff_views']),
                   p_refused_cases=sum(1 for x in records if x['p_refused']),
                   w_refused_cases=sum(1 for x in records if x['w_refused']),
                   stopped_cases=sum(1 for x in records if x['stop']))
    (out / ('summary-%d.json' % index)).write_text(json.dumps(summary, indent=1, sort_keys=True, default=str))
    (out / ('pw_columns-%d.json' % index)).write_text(json.dumps(ledger.document(), indent=1, sort_keys=True, default=str))
    print(json.dumps({k: v for k, v in summary.items() if k != 'scenario_errors'}, sort_keys=True))
    # A pilot that saw cases but no requested seat measured nothing: fail loudly.
    return 3 if records and not summary['views'] else 0


if __name__ == '__main__':
    sys.exit(main())
