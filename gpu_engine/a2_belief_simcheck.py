"""Check the authored December belief expectations (A2 extensions 4 and 5) against the December simulator (stdlib only).

The belief facts hold for declared catalog universes (gpu_engine/a2_registration/a2_belief_universe*.json, each binding
its own scenarios; a scenario is bound by exactly one): the literal source of the authored sets of exactly the listed
witness scenarios (declared_variants replacing a species' sets where given), each species' variants being its distinct
(moves, ability, item, level) tuples in sorted order (the lane order). For every authored belief fact this computes,
from the simulator alone:

- the hard mask: the variants consistent with every public reveal (a move, ability or item named on a line about the
  Pokemon) and every registered exclusion that fired (Intimidate not activating at a switch-in; the shown level);
  an empty mask falls back to the whole pool (reason 2, not a conflict);
- each strike's incoming set and counts: the Pokemon's damaging move followed by an untagged -damage on the
  observer's own active; the case is re-run with the attacker's set replaced by each variant (the used move kept in
  its slot) under the recorded tape, and under each of the 16 damage rolls, and the defender's exact HP drop is read
  from its owner's channel;
- the pin (the first non-empty incoming set activates it, later sets intersect, a disjoint set keeps it and counts a
  conflict), the effective set, and the law-3 tail under the uniform literal prior, from the registered law
  semantics (support ladder with evidence restart, event-time verdicts: a single-variant support is evaluated without
  editing state and a 0-roll fit sets the conflict; a multi-variant support where no lane fits drops the strike
  off-model and sets the sticky conflict; otherwise evidence narrows and LOG_Q[count] accumulates): integer scores,
  weights exp(max(score - top, -FLOOR) / Q) normalised, prior lanes the float32 rounding of 1/n (constants as
  registered in src/pokezero/set_posterior_law.py, restated here, not imported).

It imports no fold, hook, encoder, law or engine module.

usage: python -m gpu_engine.a2_belief_simcheck --out DIR [--dump]
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
from pathlib import Path
import re
import struct
import sys

from gpu_engine import a2_expect_simrun as base

ROOT = Path(__file__).resolve().parents[1]
REGISTRATION = ROOT / 'gpu_engine/a2_registration'
UNIVERSE = REGISTRATION / 'a2_belief_universe.json'


def universes():
    """Every declared universe (a2_registration/a2_belief_universe*.json), each binding its own witness scenarios; a
    scenario is bound by exactly one universe."""
    out, seen = [], {}
    for path in sorted(REGISTRATION.glob('a2_belief_universe*.json')):
        u = json.loads(path.read_text())
        for name in u['scenarios']:
            if name in seen:
                raise SystemExit(f'{name} is bound by both {seen[name]} and {path.name}')
            seen[name] = path.name
        out.append((path, u))
    return out
WITNESS_DIR = ROOT / 'gpu_engine/a2_witnesses'
BELIEF_FIELDS = ('belief_hard', 'visible_hard', 'belief_pin', 'visible_pin', 'belief_conflicts', 'belief_effective',
                 'law_posterior', 'belief_candidates_python', 'NUMERIC_UNCERTAINTY')
# Registered law constants (src/pokezero/set_posterior_law.py), restated.
Q = 65536
FLOOR = 20 * Q
LOG_Q = (None, -181704, -136278, -109706, -90852, -76228, -64280, -54177, -45426, -37707, -30802, -24556, -18854,
         -13608, -8751, -4230, 0)
TAIL_TOKEN0 = 23
DIAG = []


def toid(text):
    return re.sub(r'[^a-z0-9]', '', (text or '').lower())


def f32(x):
    return struct.unpack('<f', struct.pack('<f', x))[0]


PRIORS = {}          # species -> [Fraction] in lane order, for a universe bound to the registered (legal) source
VIDS = {}            # species -> [variant_id] in lane order (the source-bound identities of the Python candidates)


def logp_row(prior):
    """round(Q * ln(p / max p)) per lane (None for p == 0), half-even at 60 significant digits."""
    from decimal import Decimal, ROUND_HALF_EVEN, getcontext
    getcontext().prec = 60
    top = max(prior)
    out = []
    for p in prior:
        if p <= 0:
            out.append(None)
            continue
        ratio = Decimal(p.numerator * top.denominator) / Decimal(p.denominator * top.numerator)
        out.append(int((Decimal(Q) * ratio.ln()).quantize(Decimal(1), rounding=ROUND_HALF_EVEN)))
    return out


def scenario_dir(universe):
    if universe.get('scenario_root'):                 # a registered case directory under gpu_engine/
        return ROOT / 'gpu_engine' / universe['scenario_root']
    return WITNESS_DIR / universe['scenario_dir'] if universe.get('scenario_dir') else WITNESS_DIR


def catalog(sd, universe):
    from fractions import Fraction
    PRIORS.clear()
    VIDS.clear()
    if universe.get('legal_catalog'):
        # the registered source's own variants, in source (lane) order, with the pin's K1 prior
        doc = json.loads((REGISTRATION / universe['legal_catalog']).read_text())
        rows = {}
        for sp, variants in doc['catalog'].items():
            rows[sp] = [(tuple(v['moves']), v['ability'] or '', v['item'] or '', int(v['level'])) for v in variants]
            PRIORS[sp] = [Fraction(v['p1']) for v in variants]
            VIDS[sp] = [v['variant_id'] for v in variants]
        return rows
    rows = {}
    for name in universe['scenarios']:
        scenario = json.loads((scenario_dir(universe) / f'{name}.json').read_text())
        sets = sd.ask(cmd='prepare', teams=scenario['teams'])['sets']
        for team in sets:
            for s in team:
                rows.setdefault(toid(s['species']), set()).add(
                    (tuple(s['moves']), s['ability'] or '', s['item'] or '', int(s['level'])))
    # a declared species list REPLACES that species' authored sets (the inconsistent-reveal witness)
    for sp, variants in universe.get('declared_variants', {}).items():
        rows[sp] = {(tuple(v['moves']), v['ability'], v['item'], int(v['level'])) for v in variants}
    return {k: sorted(v) for k, v in rows.items()}


def prober(names):
    probe = base.Public.__new__(base.Public)
    probe.names = names
    return probe


def strikes_of(lines, names, side, phys):
    """[(move id, defender (side, phys), exact drop)]: the attacker's damaging moves followed by an untagged -damage on
    the other side, read from one channel (the defender owner's channel carries exact HP)."""
    probe = prober(names)
    out, last, hp = [], None, {}
    for index, line in enumerate(lines):
        parts = line.split('|')
        if len(parts) < 3:
            continue
        kind = parts[1]
        who = probe.ident(parts[2]) if parts[2].startswith('p') else None
        if kind in ('switch', 'drag') and who and len(parts) > 4:
            hp[who] = parts[4]
        if kind == 'move' and who:
            last = (who, base.toid(parts[3]))
        elif kind in ('turn', 'upkeep'):
            last = None
        elif kind == '-damage' and who and len(parts) > 3:
            untagged = not any(t.startswith('[from]') for t in parts[4:])
            before = hp.get(who)
            hp[who] = parts[3]
            if last and last[0] == (side, phys) and who[0] != side and untagged and before:
                a = int(before.split()[0].split('/')[0])
                b = 0 if parts[3].startswith('0') else int(parts[3].split()[0].split('/')[0])
                out.append((last[1], who, a - b, index))
        elif kind in ('-heal', '-sethp') and who and len(parts) > 3:
            hp[who] = parts[3]
    return out


PINCH_BERRIES = ('salacberry', 'petayaberry', 'liechiberry')


def reveals(lines, names, side, phys):
    """The hard evidence about one Pokemon on one observer's channel up to a boundary, as a dict:
    moves (freely selected or not, untagged move lines), abilities, original item (the first item named while the
    holder's assignment is unmutated: a Leftovers heal, an item end, or Knock Off's -enditem), levels, intimidate
    absence, choice_ruled_out (two different freely selected moves in one stay, frozen once mutated) and
    pinch_berry_ruled_out (shown HP at or below 1/4 at the boundary with no berry activation)."""
    probe = prober(names)
    ev = dict(moves=set(), abilities=set(), original=None, levels=set(), no_intimidate=False, choice_ruled_out=False,
              pinch_berry_ruled_out=False)
    entered = intimidated = mutated = False
    stay_moves, hp, berry_used = set(), None, False
    for line in lines:
        parts = line.split('|')
        if len(parts) < 3:
            continue
        kind = parts[1]
        who = probe.ident(parts[2]) if parts[2].startswith('p') else None
        mine = who == (side, phys)
        tags = parts[3:]
        if kind in ('switch', 'drag') and mine:
            m = re.search(r', L(\d+)', parts[3])
            ev['levels'].add(int(m.group(1)) if m else 100)
            entered, intimidated, stay_moves = True, False, set()
            hp = parts[4] if len(parts) > 4 else hp
        elif kind in ('switch', 'drag') and who and who[0] == side:
            stay_moves = set()
        if kind == 'move' and mine:
            mv = base.toid(parts[3])
            ev['moves'].add(mv)
            called = any(t.startswith('[from]') for t in parts[4:])
            if not called and not mutated:
                stay_moves.add(mv)
                if len(stay_moves) >= 2:
                    ev['choice_ruled_out'] = True
        if kind == '-ability' and mine:
            ev['abilities'].add(base.toid(parts[3]))
            if base.toid(parts[3]) == 'intimidate':
                intimidated = True
        if kind in ('-damage', '-heal', '-sethp') and mine and len(parts) > 3:
            hp = parts[3]
        item_named = None
        if mine:
            for t in tags:
                if t.startswith('[from] item: '):
                    item_named = base.toid(t[len('[from] item: '):])
            if kind in ('-item', '-enditem'):
                if any('[from] move: Trick' in t for t in tags):
                    mutated = True
                elif kind == '-enditem':
                    item_named = base.toid(parts[3])
                    if base.toid(parts[3]) in PINCH_BERRIES + ('lumberry',):
                        berry_used = True
        for t in tags:
            if t.startswith('[from] ability: ') and kind != '-ability':
                of = [x for x in parts if x.startswith('[of] ')]
                tgt = probe.ident(of[0][5:]) if of else who
                if tgt == (side, phys):
                    ev['abilities'].add(base.toid(t[len('[from] ability: '):]))
        if item_named and not mutated and ev['original'] is None:
            ev['original'] = item_named
    ev['no_intimidate'] = entered and not intimidated
    if hp and not hp.startswith('0') and not berry_used:
        a, b = hp.split()[0].split('/')
        if int(a) * 4 <= int(b):
            ev['pinch_berry_ruled_out'] = True
    return ev


def hard_mask(variants, ev):
    keep = []
    for i, (vm, va, vi, vl) in enumerate(variants):
        if not ev['moves'] <= set(vm):
            continue
        if ev['abilities'] and toid(va) not in ev['abilities']:
            continue
        if ev['original'] is not None and toid(vi) != ev['original']:
            continue
        if ev['levels'] and vl not in ev['levels']:
            continue
        if ev['no_intimidate'] and toid(va) == 'intimidate':
            continue
        if ev['choice_ruled_out'] and toid(vi) == 'choiceband':
            continue
        if ev['pinch_berry_ruled_out'] and toid(vi) in PINCH_BERRIES:
            continue
        keep.append(i)
    return keep


def variant_scenario(scenario, side, phys, variant, slot, move):
    """The scenario with the attacker's set replaced by `variant`, the used move kept in its slot."""
    sc = copy.deepcopy(scenario)
    vm, va, vi, vl = variant
    moves = [m for m in vm if m != move]
    moves.insert(slot, move)
    sc['teams'][side][phys] = dict(species=sc['teams'][side][phys]['species'], level=vl, ability=va, item=vi,
                                   moves=moves[:4])
    return sc


def drop_at(sd, scenario, assignment, step, side, phys, defender, roll=None):
    """The defender's exact HP drop from the attacker's strike at request step `step` (its owner's channel)."""
    sc = copy.deepcopy(scenario)
    if roll is not None:
        sc.setdefault('tape_steps', {}).setdefault(str(step), {})[f'draws.{side}.5'] = roll
    sc['script'] = sc['script'][:step + 1]
    try:
        case = base.run_case(sd, sc, 'x', assignment)
    except Exception as exc:                          # recorded, never hidden
        DIAG.append(dict(step=step, roll=roll, error=str(exc)[:500]))
        return None
    names = [[s['species'] for s in t] for t in case['sets']]
    if len(case['boundaries']) <= step + 1:
        DIAG.append(dict(step=step, roll=roll, error='no boundary', errors=case['errors']))
        return None
    before = strikes_of(case['boundaries'][step]['channels'][defender[0]], names, side, phys)
    after = strikes_of(case['boundaries'][step + 1]['channels'][defender[0]], names, side, phys)
    new = after[len(before):]
    if not new:
        DIAG.append(dict(step=step, roll=roll, error='no strike', errors=case['errors'],
                         tail=case['boundaries'][step + 1]['channels'][defender[0]][-12:]))
    return new[0][2] if new else None


def law_weights(support, scores):
    top = max(scores[v] for v in support)
    w = {v: math.exp(max(scores[v] - top, -FLOOR) / Q) for v in support}
    z = sum(w.values())
    return {v: w[v] / z for v in support}


def public_slot(lines, names, side, phys):
    """The opponent public slot (0..5): the order of first appearance on the observer's channel."""
    probe = prober(names)
    order = []
    for line in lines:
        parts = line.split('|')
        if len(parts) > 2 and parts[1] in ('switch', 'drag'):
            who = probe.ident(parts[2])
            if who and who[0] == side and who[1] not in order:
                order.append(who[1])
    return order.index(phys) if phys in order else -1


def evaluate(sd, cat, keys, scenario, assignment):
    case = base.run_case(sd, scenario, 'base', assignment)
    names = [[s['species'] for s in t] for t in case['sets']]
    strike_cache = {}
    out = {}
    for step, obs, side, phys in keys:
        sp = toid(scenario['teams'][side][phys]['species'])
        variants = cat.get(sp, [])
        lines = case['boundaries'][step]['channels'][obs]
        slot = public_slot(lines, names, side, phys)
        if slot < 0:
            continue
        if not variants:                              # a present species the source does not know (reason 1)
            out[(step, obs, side, phys)] = dict(law_posterior=dict(
                token=TAIL_TOKEN0 + slot, support=[], weights={}, prior={}, prior_valid_count=0, support_count=0,
                reason=1, conflict=0))
            continue
        hard = hard_mask(variants, reveals(lines, names, side, phys))
        reason = 0
        pool = list(range(len(variants)))
        base_set = hard
        if not hard:                                  # INCONSISTENT_REVEALS: raw hard stays empty, the summary uses the pool
            base_set, reason = pool, 2
        pin, conflicts = None, 0
        # valid lanes (PREREG Q4): in the source list with P1 > 0; the law's pool, ladder and support use only these
        valid = [i for i in pool if PRIORS[sp][i] > 0] if sp in PRIORS else pool
        # the law-3 state (PREREG: support ladder, event-time verdicts, sticky conflict)
        law = dict(evid=set(pool), loglik={i: 0 for i in pool}, conflict=0)

        def ladder(hard_t):
            hv = [i for i in hard_t if i in valid]
            if not hv:
                return (list(hard_t), 2) if hard_t else (valid, 2)
            hard_t = hv
            sup = [i for i in hard_t if i in law['evid']]
            if sup:
                return sup, 0
            law.update(evid=set(pool), loglik={i: 0 for i in pool}, conflict=1)   # evidence restart
            return list(hard_t), 0

        verdicts = []
        for s in range(step):
            prev = strikes_of(case['boundaries'][s]['channels'][obs], names, side, phys)
            cur_lines = case['boundaries'][s + 1]['channels'][obs]
            cur = strikes_of(cur_lines, names, side, phys)
            for move, defender, observed, index in cur[len(prev):]:
                if defender[0] != obs:
                    continue
                # the law's support at event time (every line before the damage line): the strike's incoming set and
                # counts are taken over it only (a variant outside it is never re-run)
                s_t, r_t = ladder(hard_mask(variants, reveals(cur_lines[:index], names, side, phys)))
                key = (s, move, tuple(s_t))
                if key not in strike_cache:
                    mslot = case['sets'][side][phys]['moves'].index(move)
                    recorded, counts, by_roll = [], [], []
                    for i, v in enumerate(variants):
                        if i not in s_t:
                            recorded.append(None); counts.append(0); by_roll.append(None)
                            continue
                        sc = variant_scenario(scenario, side, phys, v, mslot, move)
                        recorded.append(drop_at(sd, sc, assignment, s, side, phys, defender))
                        rolls = [drop_at(sd, sc, assignment, s, side, phys, defender, roll=r) for r in range(16)]
                        by_roll.append(rolls)
                        counts.append(sum(1 for d in rolls if d == observed))
                    strike_cache[key] = dict(observed=observed, support=list(s_t), recorded=recorded, counts=counts,
                                             by_roll=by_roll)
                rec = strike_cache[key]
                incoming = [i for i, d in enumerate(rec['recorded']) if d is not None and d == rec['observed']]
                if incoming:
                    if pin is None:
                        pin = incoming
                    else:
                        inter = [i for i in pin if i in incoming]
                        if inter:
                            pin = inter
                        else:
                            conflicts += 1
                # law verdict at event time
                c = rec['counts']
                if r_t == 2 or not s_t:
                    verdicts.append('no-support')
                elif len(s_t) == 1:
                    if c[s_t[0]] == 0:
                        law['conflict'] = 1
                    verdicts.append('single-variant' if c[s_t[0]] else 'single-variant-off-model')
                elif not any(c[i] > 0 for i in s_t):
                    law['conflict'] = 1
                    verdicts.append('off-model-drop')
                else:
                    law['evid'] &= {i for i in pool if c[i] > 0}
                    for i in s_t:
                        if c[i] > 0:                      # a 0-count lane leaves evid instead
                            law['loglik'][i] += LOG_Q[c[i]]
                    verdicts.append('admitted')
        effective = base_set
        if pin is not None:
            inter = [i for i in base_set if i in pin]
            if inter:
                effective = inter
            else:
                conflicts += 1
        support, reason = ladder(hard)
        logp = logp_row(PRIORS[sp]) if sp in PRIORS else [0] * len(variants)
        scores = {i: logp[i] + law['loglik'][i] for i in support} if reason == 0 else {}
        weights = law_weights(support, scores) if reason == 0 else {i: 1 / len(support) for i in support}
        lanes = [f32(float(p)) for p in PRIORS[sp]] if sp in PRIORS else [f32(1 / len(variants))] * len(variants)
        out[(step, obs, side, phys)] = dict(
            belief_hard=hard, visible_hard=hard,
            belief_pin={'active': pin is not None, 'lanes': pin}, visible_pin={'active': pin is not None, 'lanes': pin},
            belief_conflicts=conflicts, belief_effective=effective,
            belief_candidates_python=[VIDS[sp][i] if sp in VIDS else f'probe-{sp}-{i}' for i in hard],
            NUMERIC_UNCERTAINTY=1 if reason == 2 else None,
            law_posterior=dict(token=TAIL_TOKEN0 + slot, support=support, weights={str(i): weights[i] for i in support},
                               prior={str(64 + i): lanes[i] for i in range(len(variants))},
                               prior_valid_count=sum(1 for x in lanes if x > 0), support_count=len(support), reason=reason,
                               conflict=law['conflict']),
            verdicts=verdicts,
            scores={str(i): s_ for i, s_ in scores.items()},
            strikes={f'{k[0]}:{k[1]}:{list(k[2])}': v for k, v in strike_cache.items()})
    return out


def same(a, b):
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= 1e-6 * max(1, abs(b))
    if isinstance(a, dict) and isinstance(b, dict):
        return set(a) == set(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--out', type=Path, default=Path(os.environ.get('HELD_OUT', '.')))
    ap.add_argument('--showdown-root', default=os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT'))
    ap.add_argument('--node', default=os.environ.get('A_NODE', 'node'))
    ap.add_argument('--dump', action='store_true', help='also compute every multi-variant opponent at every boundary')
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    sd = base.Showdown(args.node, args.showdown_root)
    results, counts, catalogs = [], dict(MATCH=0, DIFF=0), {}
    for upath, universe in universes():
        cat = catalog(sd, universe)
        catalogs[upath.name] = {k: [[list(v[0]), v[1], v[2], v[3]] for v in vs] for k, vs in cat.items()
                                if k in universe.get('species', {})}
        for name in universe['scenarios']:
            scenario = json.loads((scenario_dir(universe) / f'{name}.json').read_text())
            path = (ROOT / 'gpu_engine/a2_expect' / universe['scenario_root'] / f'{name}.a2_expect.json'
                    if universe.get('scenario_root') else
                    ROOT / 'gpu_engine/a2_expect/a2_witnesses' / universe.get('scenario_dir', '') / f'{name}.a2_expect.json')
            doc = json.loads(path.read_text()) if path.exists() else dict(case_id='base', facts=[])
            authored = [f for f in doc['facts'] if f['field'] in BELIEF_FIELDS]
            keys = {(f['step'], f['seat_observer'], f['side'], f['physical']) for f in authored}
            if args.dump:
                for k in range(len(scenario['script']) + 1):
                    for o in (0, 1):
                        for p in range(6):
                            if len(cat.get(toid(scenario['teams'][1 - o][p]['species']), [])) > 1:
                                keys.add((k, o, 1 - o, p))
            assignment = dict(base.enumerate_cases(scenario))['base']
            computed = evaluate(sd, cat, sorted(keys), scenario, assignment)
            rows = []
            for f in authored:
                sim = computed.get((f['step'], f['seat_observer'], f['side'], f['physical']), {}).get(f['field'])
                ok = same(sim, f['value'])
                counts['MATCH' if ok else 'DIFF'] += 1
                rows.append(dict(step=f['step'], seat_observer=f['seat_observer'], side=f['side'], physical=f['physical'],
                                 field=f['field'], expected=f['value'], sim=sim, verdict='MATCH' if ok else 'DIFF'))
            dump = {f'{k[0]}:{k[1]}:{k[2]}:{k[3]}': v for k, v in computed.items()} if args.dump else {}
            results.append(dict(scenario=name, universe=upath.name, facts=rows, computed=dump))
    sd.close()
    summary = dict(schema='pokezero.a2.belief_simcheck.v1', simulator='24c80eef', counts=counts, diagnostics=DIAG[:40],
                   catalogs=catalogs)
    (args.out / 'a2_belief_simcheck.json').write_text(json.dumps(dict(summary=summary, results=results), indent=1))
    print(json.dumps(dict(counts=counts)))
    return 0 if counts['DIFF'] == 0 else 1


if __name__ == '__main__':
    sys.exit(main())
