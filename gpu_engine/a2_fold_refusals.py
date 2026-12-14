"""Diagnostic: every refused wire view on the effect-probe witnesses, under the registered witness configuration.

W is the production wire owner backend over each batch's literal witness source (the disclosed uniform literal law
prior), fed each seat's channel through the registered witness adaptation (effect_probe_device.wire_lines) and the
seat's own requests. Every requested view W refuses is listed (case, step, seat, reason). For a refusal of the public
fold ("JAX public fold refused boundary", pokezero.recorded_encoder_runner), the refused delta is re-folded line by
line from the backend's retained pre-refusal state, which names the first line whose events the fold refuses, its
events and the fold's error code (public_inputs.Error).

usage: python -m gpu_engine.a2_fold_refusals --out DIR [--shard I/N] [--deadline S] [--only NAME ...]
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
FOLD = 'JAX public fold refused boundary'


def law_prior(source):
    """The witness runs' disclosed prior: uniform over each species' authored variants, in source order."""
    import hashlib
    from fractions import Fraction
    from pokezero.randbat import canonical_gen3_randbat_species_id
    prior = {}
    for key, universe in source.universes.items():
        n = len(universe.variants)
        prior[canonical_gen3_randbat_species_id(universe.species if hasattr(universe, 'species') else key)] = \
            tuple(Fraction(1, n) for _ in range(n))
    canonical = {k: [f'{x.numerator}/{x.denominator}' for x in v] for k, v in sorted(prior.items())}
    return prior, hashlib.sha256(json.dumps(canonical, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def wire_readers(encoder_root, literal_sets):
    from dataclasses import replace
    from types import SimpleNamespace
    import jax
    jax.config.update('jax_enable_x64', False)
    jax.config.update('jax_default_matmul_precision', 'highest')
    from pokezero.category_vocab import CategoryVocabulary
    from pokezero.dex import load_showdown_dex_cached
    from pokezero.live_protocol_actor import ActorContract, _vocab_sha
    from pokezero.live_protocol_runtime import CompiledEncoderFunctions
    from pokezero.randbat_vocab import gen3_category_vocabulary
    from gpu_engine import device_set_posterior, effect_probe_device, public_belief, v4_encoder
    contract = replace(ActorContract.champion(), self_moves=True, set_posterior_law=3)
    vocabulary = gen3_category_vocabulary(encoder_root, include_feature_pack_v4=True)
    if _vocab_sha(vocabulary) != contract.category_vocab_sha256 and os.environ.get('A2_VOCABULARY'):
        doc = json.loads(Path(os.environ['A2_VOCABULARY']).read_text())
        vocabulary = CategoryVocabulary(tuple(doc['tokens']), doc['oov_buckets'], doc['aliases'])
    if _vocab_sha(vocabulary) != contract.category_vocab_sha256:
        raise ValueError('the recipe vocabulary is required')
    dex = load_showdown_dex_cached(encoder_root)
    source = effect_probe_device.literal_source(literal_sets, dex)
    device_set_posterior.register_source(source)
    contract = replace(contract, belief_set_source_hash=source.metadata.source_hash)
    prior, prior_sha = law_prior(source)
    import inspect
    extra = {}
    if 'simulator_revision' in inspect.signature(v4_encoder.compile_encoder).parameters:
        # Trees whose move ledger is bound to a simulator revision: the witnesses replay the December simulator.
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        extra['simulator_revision'] = ENGINE_MECHANICS_REVISION
        contract = replace(contract, showdown_revision=ENGINE_MECHANICS_REVISION)
    catalog = v4_encoder.compile_encoder(public_belief.compile_source(source), dex, vocabulary,
                                         checkpoint_sha256=contract.checkpoint_sha256, feature_masks=contract.encoder_masks(),
                                         **extra)
    binding = dict(literal_source_hash=source.metadata.source_hash, law_prior_sha256=prior_sha)
    try:
        functions = CompiledEncoderFunctions(catalog)
    except ValueError as error:
        # The shared compiled-function holder refuses this catalog; each backend then compiles its own functions
        # (the backend's own default), and the refusal is reported with the offending catalog path.
        functions = None
        binding['compiled_functions_refused'] = dict(error=str(error), offender=catalog_offender(catalog))
    return SimpleNamespace(contract=contract, catalog=catalog, law_prior=prior, functions=functions, binding=binding)


def catalog_offender(catalog):
    """The first catalog path whose value the compiled-function holder's immutability guard refuses
    (pokezero.live_protocol_runtime._catalog_structure_guard's traversal), with its type."""
    from dataclasses import fields, is_dataclass
    from types import MappingProxyType
    import jax
    import numpy as np
    seen = set()
    def walk(value, path):
        if id(value) in seen:
            return None
        seen.add(id(value))
        if isinstance(value, jax.Array):
            return None
        if is_dataclass(value):
            for item in fields(value):
                found = walk(getattr(value, item.name), path + '.' + item.name)
                if found:
                    return found
            return None
        if type(value) is dict or isinstance(value, MappingProxyType):
            for key, child in value.items():
                found = walk(key, path + '{key}') or walk(child, '%s[%r]' % (path, key))
                if found:
                    return found
            return None
        if isinstance(value, tuple):
            for i, child in enumerate(value):
                found = walk(child, '%s[%d]' % (path, i))
                if found:
                    return found
            return None
        if isinstance(value, (str, int, float, bool, bytes, type(None), np.generic)):
            return None
        return dict(path=path, type='%s.%s' % (type(value).__module__, type(value).__qualname__))
    return walk(catalog, 'catalog')


def fold_diagnosis(backend, lines):
    """Re-fold the refused public delta from the backend's retained pre-refusal state, prefix by prefix, and name
    the first line whose events the fold refuses."""
    import numpy as np
    from gpu_engine import public_inputs, public_wire
    from gpu_engine.public_inputs import Error
    adapter = backend.adapter
    public = [line for line in lines if not line.startswith('|request|')]
    host, rows = adapter.host, []
    for line in public:
        host, projection = public_wire.project_line(host, line, **adapter.encoder.wire_kwargs(adapter.catalog))
        rows.append((line, projection))
    if not rows:
        return dict(error='no public line in the refused delta')
    names = ('species_binding', 'ability_binding', 'move_binding', 'item_binding', 'context_binding', 'field_binding',
             'active_binding', 'damage_binding', 'type_binding', 'sleep_binding', 'toxic_binding', 'tendency_binding')
    bindings = {n: np.asarray(getattr(rows[0][1], n), np.uint32) for n in names}
    for k in range(len(rows)):
        events = [e for _, p in rows[:k + 1] for e in p.events]
        state = adapter.state
        failed = None
        for chunk in public_inputs.pack_chunks(adapter.stream_ids, [events], source_binding=adapter.catalog.source.device.binding,
                                               **bindings):
            state, error = adapter.step(state, chunk)
            code = int(np.asarray(error).max())
            if code:
                failed = code
                break
        if failed:
            line, projection = rows[k]
            kinds = [getattr(e.kind, 'name', str(e.kind)) for e in projection.events]
            return dict(line=line, line_index=k, error=Error(failed).name, events=kinds,
                        previous=[r[0] for r in rows[max(0, k - 4):k]], following=[r[0] for r in rows[k + 1:k + 3]])
    return dict(error='every prefix folds; the refusal needs the whole chunk', lines=public[-12:])


def run_scenario(path, sim, wire, report):
    from gpu_engine import effect_probe as ep
    from gpu_engine.a2_python_pilot import WireOwner
    from gpu_engine.a2_records import sim_seat
    from gpu_engine.effect_probe_device import wire_lines
    scenario = ep.load_scenario(path); cases = ep.enumerate_cases(scenario)
    prepared = sim.ask(cmd='prepare', teams=scenario['teams'])
    ties = [ep.step_inputs(scenario, c, 0)[1]['initial_tie'] for c in cases]
    started = sim.ask(cmd='start', format=scenario['format'], seed=scenario['seed'], cases=len(cases),
                      sets=prepared['sets'], initial_ties=ties, device=True)
    lanes = [dict(name='%s/%s' % (scenario['move'], c['case_id']), live=True, last=None,
                  W=[WireOwner(wire, s, '%s/%s' % (scenario['move'], c['case_id'])) for s in (0, 1)], first=[None, None])
             for c in cases]

    def boundary(lane, step, channels, requests, ended):
        latest = [None, None]
        for side, text in requests or ():
            latest[side] = text
        for side in (0, 1):
            lines = wire_lines(list(channels[side]) if channels else [])
            request = json.loads(latest[side]) if latest[side] else None
            line = '|request|' + json.dumps(request) if request is not None else None
            owner = lane['W'][side]
            before = owner.refusal
            owner.feed(lines + ([line] if line else []))
            if before is None and owner.refusal is not None and FOLD in owner.refusal:
                try:
                    lane['first'][side] = dict(step=step, fold=fold_diagnosis(owner.backend, lines))
                except Exception as error:
                    lane['first'][side] = dict(step=step, fold=dict(error='%s: %s' % (type(error).__name__, error),
                                                                    trace=traceback.format_exc()[-800:]))
            elif before is None and owner.refusal is not None:
                lane['first'][side] = dict(step=step, cause=(owner.diagnosis or {}).get('cause'),
                                           line=(owner.diagnosis or {}).get('line'))
            if ended or request is None or not sim_seat(request)[0]:
                continue
            report['views'] += 1
            if owner.view(line) is None:
                if lane['first'][side] is None:
                    lane['first'][side] = dict(step=step, view=owner.diagnosis)
                report['refused_views'].append(dict(case=lane['name'], step=step, seat=side,
                                                    reason=owner.refusal[:200], first=lane['first'][side]))

    for i, lane in enumerate(lanes):
        boundary(lane, 0, started['channels'][i], started['requests'][i], False)
    pending = [bool(s.get('residual_pending')) for s in started['snapshots']]
    for step, script in enumerate(scenario['script']):
        live = [lane['live'] for lane in lanes]
        if not any(live):
            break
        tapes, choices = [], []
        for i, lane in enumerate(lanes):
            body, aux = ep.step_inputs(scenario, cases[i], step)
            if pending[i] and lane['last'] is not None:
                body, aux = lane['last'][0], dict(lane['last'][1], entry_ties=aux['entry_ties'])
            else:
                lane['last'] = (body, aux)
            tapes.append(dict(schema=ep.TAPE_SCHEMA, nonce='%s:%d:%d' % (scenario['move'], i, step), **body,
                              entry_ties=list(aux['entry_ties']), resuming=bool(pending[i])))
            choices.append(list(script))
        reply = sim.ask(cmd='step', tapes=tapes, choices=choices, live=live)
        for i, lane in enumerate(lanes):
            if not live[i]:
                continue
            res = reply['results'][i]
            if res['error'] or any(e['kind'] == 'UNRESOLVED' for e in res['audit']):
                lane['live'] = False
                continue
            ended = bool(res['snapshot']['ended'])
            boundary(lane, step + 1, res['channels'], reply['requests'][i], ended)
            pending[i] = bool(res['snapshot'].get('residual_pending'))
            if ended:
                lane['live'] = False
    report['cases'] += len(lanes)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True)
    parser.add_argument('--shard', default='0/1')
    parser.add_argument('--deadline', type=float, default=None)
    parser.add_argument('--only', action='append', default=None)
    args = parser.parse_args(argv)
    from gpu_engine.a2_python_pilot import Simulator
    from gpu_engine.a2_debug_neutrality import batches
    start = time.monotonic()
    index, count = (int(x) for x in args.shard.split('/'))
    paths = [p for p in sorted((ROOT / 'gpu_engine/effect_probes').glob('*.json'))
             if not p.name.endswith('.a2_expect.json') and (args.only is None or p.name in args.only)][index::count]
    node = os.environ.get('A_NODE', 'node')
    sim = Simulator(node, os.environ['POKEZERO_ENGINE_SHOWDOWN_ROOT'])
    report = dict(schema='pokezero.a2.fold_refusals.v1', shard=args.shard, scenarios=len(paths), cases=0, views=0,
                  refused_views=[], scenario_errors=[], bindings=[])
    for group, literal_sets in batches(paths, sim):
        wire = wire_readers(os.environ['POKEZERO_SHOWDOWN_ROOT'], literal_sets)
        report['bindings'].append(dict(wire.binding, scenarios=len(group)))
        for path in group:
            if args.deadline is not None and time.monotonic() - start > args.deadline:
                report['scenario_errors'].append(dict(scenario=path.name, error='DEADLINE'))
                continue
            try:
                run_scenario(path, sim, wire, report)
            except Exception as error:
                report['scenario_errors'].append(dict(scenario=path.name, error='%s: %s' % (type(error).__name__, str(error)[:400]),
                                                      trace=traceback.format_exc()[-1200:]))
                try:
                    sim.close()
                except Exception:
                    pass
                sim = Simulator(node, os.environ['POKEZERO_ENGINE_SHOWDOWN_ROOT'])
    report['seconds'] = time.monotonic() - start
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / ('fold_refusals-%d.json' % index)).write_text(json.dumps(report, indent=1, sort_keys=True, default=str))
    print(json.dumps(dict(shard=args.shard, scenarios=report['scenarios'], cases=report['cases'], views=report['views'],
                          refused=len(report['refused_views']), errors=len(report['scenario_errors'])), sort_keys=True))
    return 0


if __name__ == '__main__':
    sys.exit(main())
