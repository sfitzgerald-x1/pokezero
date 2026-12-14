"""Recompute the field token's two hazard-expectation cells from the server battle, per compared decision and seat.

Reads a real-wire run directory written with the token-0 dump (token0.jsonl), its persisted snapshots (the server's
serialized battle at every boundary) and journals (each owner's raw stream). The rule is W's writer
(gpu_engine/public_hazard_exposure.py, project):
- own count: own members present, not active, not fainted, not Levitate (the server's own ability), not Flying
  (exact species types);
- opponent count: (6 - seen) + seen members that are not publicly active, not fainted, not Flying, not known-Levitate,
  where known-Levitate is a public Levitate reveal on the observer's stream (the law posterior's singleton is not
  recomputed here; the cases where it would matter are reported);
- value = hazard_exposure(count, Spikes layers on that count's side) = min(1, count * {0, 1/8, 1/6, 1/4}[layers] / 6),
  rounded once to float32.
DISCRIMINATING decisions: Spikes on the counted opponent side and a seen, live, non-Flying, benched member whose true
ability is Levitate but publicly unrevealed; for each, W's and P's values, the value with that member counted grounded
or immune, and (with SET_SOURCE_ROOT) whether W's set-posterior support is a Levitate singleton.
Usage: python scripts/a2_realwire_hazard_check.py RUN_DIR [SET_SOURCE_ROOT]
"""
import collections
import gzip
import json
import sys
from pathlib import Path

import numpy as np

TABLE = np.asarray([[min(1.0, n * f / 6) for f in (0.0, 1 / 8, 1 / 6, 1 / 4)] for n in range(7)], np.float32)


def toid(x):
    return ''.join(c for c in str(x or '').lower() if c.isalnum())


def exposure(count, layers):
    return float(TABLE[max(0, min(6, count)), max(0, min(3, layers))])


def layers_of(battle, side):
    sc = battle['sides'][side].get('sideConditions') or {}
    spikes = sc.get('spikes')
    return int(spikes.get('layers', 0)) if isinstance(spikes, dict) else 0


def flying(p):
    return 'flying' in [toid(t) for t in (p.get('baseTypes') or p.get('types') or ())]


def fainted(p):
    return bool(p.get('fainted')) or p.get('hp') == 0


def main(run, source_root=None):
    run = Path(run)
    token0 = collections.defaultdict(dict)
    for line in open(run / 'token0.jsonl'):
        r = json.loads(line)
        token0[r['case']][(r['step'], r['seat'])] = r
    report = collections.Counter()
    mismatches, unexplained, hidden_levitate, hidden_seen, discriminating = [], [], [], [], []
    sources = _load_sources(source_root, run)
    for case, decisions in sorted(token0.items()):
        name = case.replace(':', '_')
        with gzip.open(run / 'snapshots' / f'{name}.jsonl.gz', 'rt') as f:
            snaps = {s['step']: s['battle'] for s in map(json.loads, f)}
        with gzip.open(run / 'journals' / f'{name}.json.gz', 'rt') as f:
            journal = json.load(f)
        for seat in (0, 1):
            opp = 1 - seat
            me = 'p%d' % (seat + 1)
            them = 'p%d' % (opp + 1)
            seen, nick, revealed_lev, faint_pub, active_pub = {}, {}, set(), set(), None
            for entry in journal['owner_chunks'][me]:
                step = entry['step']
                for line in entry['lines']:
                    parts = line.split('|')
                    if len(parts) < 3:
                        continue
                    kind, ident = parts[1], parts[2]
                    if not ident.startswith(them):
                        continue
                    who = toid(ident.split(': ', 1)[1]) if ': ' in ident else ''
                    if kind in ('switch', 'drag', 'replace') and len(parts) > 3:
                        sp = toid(parts[3].split(',')[0])
                        seen[sp] = True
                        nick[who] = sp
                        active_pub = sp
                    elif kind == 'faint':
                        faint_pub.add(nick.get(who, who))
                    if 'Levitate' in line and (kind == '-ability' or 'ability: Levitate' in line):
                        revealed_lev.add(nick.get(who, who))
                if (step, seat) not in decisions:
                    continue
                r = decisions[(step, seat)]
                battle = snaps[step]
                own = battle['sides'][seat]['pokemon']
                own_count = sum(1 for p in own if not p.get('isActive') and not fainted(p)
                                and toid(p.get('ability') or p.get('baseAbility')) != 'levitate' and not flying(p))
                server_opp = {toid(p['set']['species']): p for p in battle['sides'][opp]['pokemon']}
                bench, hidden = 0, []
                for sp in seen:
                    p = server_opp.get(sp)
                    if sp == active_pub or sp in faint_pub or p is None or flying(p) or sp in revealed_lev:
                        continue
                    bench += 1
                    if toid(p.get('ability') or p.get('baseAbility')) == 'levitate':
                        hidden.append(sp)
                unseen = max(0, 6 - len(seen))
                for sp, p in server_opp.items():
                    if sp not in seen and toid(p.get('ability') or p.get('baseAbility')) == 'levitate':
                        hidden.append(sp + ' (unseen)')
                opp_count = unseen + bench
                want = dict(SELF_HAZARD_EXPECTED=exposure(own_count, layers_of(battle, seat)),
                            OPP_HAZARD_EXPECTED=exposure(opp_count, layers_of(battle, opp)))
                report['decisions'] += 1
                for reader in ('w', 'p'):
                    for cell, value in want.items():
                        if np.float32(r[reader][cell]) != np.float32(value):
                            report[f'mismatch_{reader}_{cell}'] += 1
                            if len(mismatches) < 12:
                                mismatches.append(dict(case=case, step=step, seat=seat, reader=reader, cell=cell,
                                                       cell_value=r[reader][cell], recomputed=value,
                                                       own_count=own_count, opp_count=opp_count,
                                                       layers=[layers_of(battle, seat), layers_of(battle, opp)]))
                for side_key, cell, count in (('self_air', 'SELF_HAZARD_EXPECTED', own_count),
                                              ('opp_air', 'OPP_HAZARD_EXPECTED', opp_count)):
                    if r[side_key] and r['w'][cell] != 0:
                        report[f'immune_nonzero_{cell}'] += 1
                        if count > 0:
                            report[f'immune_nonzero_explained_{cell}'] += 1
                        elif len(unexplained) < 8:
                            unexplained.append(dict(case=case, step=step, seat=seat, cell=cell, count=count))
                # DISCRIMINATING: Spikes on the counted (opponent) side, and a seen, live, non-Flying, not publicly
                # active member whose true ability is Levitate but publicly unrevealed. Is W's law posterior a Levitate
                # singleton there, and which count do W and P actually use?
                opp_layers = layers_of(battle, opp)
                disc = [h for h in hidden if not h.endswith('(unseen)')]
                if opp_layers > 0 and disc:
                    report['discriminating_decisions'] += 1
                    excl = exposure(opp_count - len(disc), opp_layers)
                    entry = dict(case=case, step=step, seat=seat, members=disc, layers=opp_layers,
                                 w=r['w']['OPP_HAZARD_EXPECTED'], p=r['p']['OPP_HAZARD_EXPECTED'],
                                 counted_grounded=exposure(opp_count, opp_layers), counted_immune=excl,
                                 w_equals_p=r['w']['OPP_HAZARD_EXPECTED'] == r['p']['OPP_HAZARD_EXPECTED'],
                                 levitate_singleton={h: _levitate_singleton(r, h, sources) for h in disc})
                    report['discriminating_w_eq_p'] += entry['w_equals_p']
                    report['discriminating_w_uses_grounded'] += np.float32(entry['w']) == np.float32(entry['counted_grounded'])
                    report['discriminating_w_uses_immune'] += np.float32(entry['w']) == np.float32(excl)
                    if len(discriminating) < 20:
                        discriminating.append(entry)
                seen_hidden = [h for h in hidden if not h.endswith('(unseen)')]
                if seen_hidden and len(hidden_seen) < 12:
                    hidden_seen.append(dict(case=case, step=step, seat=seat, observer=me, opponent_side=them,
                                            members=[dict(species=h, publicly_seen=True, levitate_revealed=False,
                                                          server_ability='levitate')
                                                     for h in seen_hidden],
                                            layers=layers_of(battle, opp), w=r['w'], p=r['p']))
                if hidden:
                    report['decisions_counting_a_true_levitate_opponent'] += 1
                    report['true_levitate_opponents_counted'] += sum(1 for h in hidden if not h.endswith('(unseen)'))
                    report['true_levitate_opponents_unseen'] += sum(1 for h in hidden if h.endswith('(unseen)'))
                    if len(hidden_levitate) < 8:
                        hidden_levitate.append(dict(case=case, step=step, seat=seat, opponents=hidden))
    print(json.dumps(dict(report=dict(sorted(report.items())), mismatches=mismatches, unexplained=unexplained,
                          hidden_levitate_examples=hidden_levitate, hidden_seen_examples=hidden_seen,
                          discriminating=discriminating), indent=1, default=str))


def _load_sources(source_root, run):
    """{species toid: [variant ability toids in source order]} from the recipe's declared set source, and the category
    vocabulary's tokens (to name W's opponent tokens), or None without a source root."""
    if not source_root:
        return None
    from pokezero import set_source
    source = set_source.load('sets-24c80eef', set_source_root=source_root, mechanics_root=source_root).world.source
    abilities = {toid(k): [toid(v.ability) for v in u.variants] for k, u in source.universes.items()}
    vocab = json.load(open(Path(run) / 'vocab.json'))['tokens'] if (Path(run) / 'vocab.json').exists() else []
    return dict(abilities=abilities, vocab=vocab)


def _levitate_singleton(r, species, sources):
    """Whether W's set-posterior support for that opponent is all-Levitate (None if it cannot be determined)."""
    if sources is None:
        return None
    lanes = sources['abilities'].get(species)
    if not lanes:
        return None
    for entry in r.get('w_law_posterior') or ():
        if entry is None:
            continue
        cat = entry['species_category']
        labels = [sources['vocab'][i] for i in (cat, cat - 1) if 0 <= i < len(sources['vocab'])]
        if any(toid(lab).endswith(species) for lab in labels):
            support = entry['support']
            if not support:
                return dict(support=[], singleton=False)
            abil = sorted({lanes[i] for i in support if i < len(lanes)})
            return dict(support=support, abilities=abil, singleton=abil == ['levitate'])
    return dict(support=None, note='no posterior token found for the species')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)
