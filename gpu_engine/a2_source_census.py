"""The bound census of a declared Gen 3 set source, resolved to effect signatures (the source guard's first stage).

Every generated variant row is kept, the rows of zero generator weight included (a conservative superset): weight only
labels a row ``positive in some context`` or ``zero in all``, and is never used to prune. The source is bound three
ways before anything is read from it: ``set_source.load_source`` (the generator inputs and source hash), the
registered lineage's ``source_rows_sha256`` (``v5_contract.source_variant_census``) and ``source_payload_sha256``, and
the pin's generator-weight table, validated against the exact variant order (``generator_weights_from_payload``).

Every move, ability and item a row generates is resolved, in the mechanics checkout (``Dex.mod('gen3')``, inheritance
resolved), to an EFFECT SIGNATURE: its data facts that bear on PP accounting (target, flags, PP, switching, locks,
volatiles, side and field effects), the names of every handler it and its conditions define, the calls those handlers
make that matter here (useMove, deductPP, PP slot access, ability transfer, Transform, slot copy, drag, faint), and the
sha256 of the handler source text. A signature is what an allowlist audits; a change in any handler is a new signature.

    python -m gpu_engine.a2_source_census --set-source sets-24c80eef --root PATH [--mechanics-root PATH] --out DIR

writes DIR/source_census.json and DIR/source_census.md. Exit 0, or 3 when the source or the checkout does not bind.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

SCHEMA = 'pokezero.a2.source_census.v1'
NAMED = ('spikes', 'curse', 'hiddenpower', 'return', 'solarbeam', 'hyperbeam', 'struggle', 'batonpass', 'mirrormove',
         'metronome', 'naturepower', 'assist', 'magiccoat', 'snatch')

# The calls a handler makes that bear on own PP, Pressure or the request shape.
CALLS = {
    'use_move': r'\buseMove\b|\brunMove\b',
    'deduct_pp': r'\bdeductPP\b',
    'pp_slot': r'\.pp\b|\bmaxpp\b|\bppUps\b',
    'deduct_pp_event': r'\bonDeductPP\b|DeductPP',
    'set_ability': r'\bsetAbility\b',
    'skill_swap': r'\bskillSwap\b',
    'transform': r'\btransformInto\b',
    'slot_copy': r'\bmoveSlots\b|\bbaseMoveSlots\b',
    'drag': r'\bdragIn\b|\bswitchFlag\b|\bforceSwitch\b',
    'faint': r'\bfaint\(|\bfaintMessages\b|\bselfdestruct\b',
    'lock_move': r'\bonLockMove\b|\blockedmove\b|\btwoturnmove\b|\bmustrecharge\b',
    'random_move': r'\bsample\(|\brandom\(',
    'retarget': r'\bretargetLastMove\b|\bRedirectTarget\b|\.target\s*=',
    'disable': r'\bdisableMove\b|\bonDisableMove\b',
}

_SCRIPT = r"""
const root = process.argv[1];
const wanted = JSON.parse(process.argv[2]);
const {Dex} = require(root + '/dist/sim/index.js');
const dex = Dex.mod('gen3');
function handlers(obj, prefix, seen, out) {
  if (!obj || typeof obj !== 'object' || seen.has(obj)) return;
  seen.add(obj);
  for (const key of Object.keys(obj).sort()) {
    const value = obj[key];
    if (typeof value === 'function') out.push([prefix + key, value.toString()]);
    else if (value && typeof value === 'object' && !Array.isArray(value)) handlers(value, prefix + key + '.', seen, out);
  }
}
function plainData(obj) {
  const out = {};
  for (const key of Object.keys(obj).sort()) {
    const value = obj[key];
    if (typeof value === 'function') continue;
    if (value && typeof value === 'object' && !Array.isArray(value)) {
      const inner = {};
      for (const k of Object.keys(value).sort()) if (typeof value[k] !== 'function' && typeof value[k] !== 'object') inner[k] = value[k];
      out[key] = inner;
    } else out[key] = value;
  }
  return out;
}
function volatileNames(move, text) {
  const names = new Set();
  for (const field of [move.volatileStatus, move.self && move.self.volatileStatus,
                       move.secondary && move.secondary.volatileStatus]) if (field) names.add(field);
  for (const m of text.matchAll(/addVolatile\(\s*['"]([a-z0-9]+)['"]/g)) names.add(m[1]);
  return [...names].sort();
}
const out = {moves: {}, abilities: {}, items: {}, conditions: {}};
const conditionNames = new Set();
for (const id of wanted.moves) {
  const move = dex.moves.get(id);
  if (!move.exists) { out.moves[id] = null; continue; }
  const hs = []; handlers(move, '', new Set(), hs);
  const text = hs.map(h => h[1]).join('\n');
  const vols = volatileNames(move, text);
  vols.forEach(v => conditionNames.add(v));
  out.moves[id] = {data: plainData(move), handlers: hs, volatiles: vols};
}
for (const id of wanted.abilities) {
  const ability = dex.abilities.get(id);
  if (!ability.exists) { out.abilities[id] = null; continue; }
  const hs = []; handlers(ability, '', new Set(), hs);
  out.abilities[id] = {data: plainData(ability), handlers: hs};
}
for (const id of wanted.items) {
  const item = dex.items.get(id);
  if (!item.exists) { out.items[id] = null; continue; }
  const hs = []; handlers(item, '', new Set(), hs);
  out.items[id] = {data: plainData(item), handlers: hs};
}
for (const name of conditionNames) {
  const condition = dex.conditions.get(name);
  if (!condition || !condition.exists) { out.conditions[name] = null; continue; }
  const hs = []; handlers(condition, '', new Set(), hs);
  out.conditions[name] = {handlers: hs};
}
out.loaded = Object.keys(require.cache);
console.log(JSON.stringify(out));
"""

# The data facts of a move that bear on PP accounting, Pressure or the request shape.
MOVE_FACTS = ('target', 'category', 'pp', 'priority', 'flags', 'forceSwitch', 'selfSwitch', 'selfdestruct',
              'volatileStatus', 'self', 'sideCondition', 'slotCondition', 'pseudoWeather', 'weather', 'terrain',
              'status', 'multihit', 'noPPBoosts', 'isZ', 'ohko', 'struggleRecoil', 'recoil', 'hasCrashDamage',
              'pressureTarget', 'nonGhostTarget', 'basePower', 'damage', 'tracksTarget', 'smartTarget', 'stallingMove',
              'sleepUsable', 'ignoreImmunity', 'breaksProtect', 'callsMove', 'hasSheerForce')


class CensusInputError(ValueError):
    pass


def _sha(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(text.encode()).hexdigest()


def _id(value: Any) -> str:
    return re.sub(r'[^a-z0-9]', '', str(value or '').lower())


def calls(text: str) -> list[str]:
    return sorted(name for name, pattern in CALLS.items() if re.search(pattern, text))


def move_signature(raw: Mapping, conditions: Mapping) -> dict:
    data = raw['data']
    facts = {k: data[k] for k in MOVE_FACTS if k in data and data[k] not in (None, False, '', 0, {})}
    handler_names = [name for name, _ in raw['handlers']]
    text = '\n'.join(code for _, code in raw['handlers'])
    condition_rows = {}
    for name in raw['volatiles']:
        condition = conditions.get(name)
        condition_rows[name] = None if condition is None else {
            'handlers': [n for n, _ in condition['handlers']],
            'calls': calls('\n'.join(c for _, c in condition['handlers'])),
            'code_sha256': _sha('\n'.join(f'{n}:{c}' for n, c in condition['handlers']))}
    signature = {'facts': facts, 'handlers': handler_names, 'calls': calls(text), 'volatiles': condition_rows,
                 'code_sha256': _sha('\n'.join(f'{n}:{c}' for n, c in raw['handlers']))}
    signature['sha256'] = _sha(signature)
    signature['classes'] = move_classes(signature)
    return signature


def other_signature(raw: Mapping) -> dict:
    text = '\n'.join(code for _, code in raw['handlers'])
    signature = {'handlers': [name for name, _ in raw['handlers']], 'calls': calls(text),
                 'code_sha256': _sha('\n'.join(f'{n}:{c}' for n, c in raw['handlers']))}
    signature['sha256'] = _sha(signature)
    return signature


FOE_PRESSURE_TARGETS = ('normal', 'any', 'adjacentFoe', 'allAdjacentFoes', 'allAdjacent', 'randomNormal', 'scripted', 'all')


def move_classes(signature: Mapping) -> list[str]:
    """Readable labels for a signature (the audit decides on the signature itself, never on these labels)."""
    facts, found = signature['facts'], set(signature['calls'])
    for row in signature['volatiles'].values():
        if row:
            found |= set(row['calls'])
    flags = facts.get('flags') or {}
    out = []
    target = facts.get('target')
    if flags.get('mustpressure'):
        out.append('pressure:mustpressure')
    elif target == 'foeSide':
        out.append('pressure:none(foeSide)')
    elif target in FOE_PRESSURE_TARGETS:
        out.append('pressure:target')
    else:
        out.append(f'pressure:none({target})')
    if 'nonGhostTarget' in facts or ('onModifyMove' in signature['handlers'] and 'retarget' in found):
        out.append('target:dynamic')
    if flags.get('charge'):
        out.append('request:charge')
    self_vol = (facts.get('self') or {}).get('volatileStatus') if isinstance(facts.get('self'), dict) else None
    if self_vol == 'mustrecharge':
        out.append('request:recharge')
    lockers = 'condition.onLockMove' in signature['handlers'] or any(
        row and 'onLockMove' in row['handlers'] for row in signature['volatiles'].values())
    if lockers and not flags.get('charge') and self_vol != 'mustrecharge':
        out.append('request:locked')
    if facts.get('forceSwitch'):
        out.append('exit:force')
    if facts.get('selfSwitch'):
        out.append('exit:self')
    if 'drag' in found and not facts.get('forceSwitch'):
        out.append('exit:handler')
    if 'use_move' in found:
        out.append('caller:useMove')
    if found & {'deduct_pp', 'pp_slot', 'deduct_pp_event'}:
        out.append('pp:handler')
    if found & {'set_ability', 'skill_swap', 'transform'}:
        out.append('ability:transfer')
    if 'slot_copy' in found:
        out.append('slots:copy')
    if facts.get('selfdestruct') or 'faint' in found:
        out.append('interrupt:faint')
    if facts.get('recoil') or facts.get('hasCrashDamage'):
        out.append('interrupt:recoil')
    if 'random_move' in found and 'use_move' in found:
        out.append('caller:random')
    if not signature['handlers'] and len(out) == 1:
        out.append('plain')
    return out


def build(source, mechanics_root: Path, set_root: Path, *, weights=None, lineage=None) -> dict:
    from pokezero.node_json import run_node_json
    rows = []
    for key, universe in source.universes.items():
        species_weights = weights.species[key] if weights is not None else None
        for index, v in enumerate(universe.variants):
            positive = None
            if species_weights is not None:
                if species_weights.variant_ids[index] != v.variant_id:
                    raise CensusInputError(f'weight order differs from the source at {key}#{index}')
                positive = sum(1 for context in species_weights.contexts if context[index] > 0)
            rows.append({'species': key, 'display': v.species, 'index': index, 'variant_id': v.variant_id,
                         'level': int(v.level), 'moves': [_id(m) for m in v.moves if m], 'ability': _id(v.ability),
                         'item': _id(v.item), 'positive_contexts': positive})
    wanted = {'moves': sorted({m for r in rows for m in r['moves']} | {'struggle'}),
              'abilities': sorted({r['ability'] for r in rows if r['ability']}),
              'items': sorted({r['item'] for r in rows if r['item']})}
    if not (mechanics_root / 'dist' / 'sim' / 'index.js').is_file():
        raise CensusInputError('the mechanics root has no built simulator')
    try:
        scanned = run_node_json(_SCRIPT, str(mechanics_root), json.dumps(wanted), what='gen3 effect signatures')
    except Exception as error:   # noqa: BLE001
        raise CensusInputError(f'the effect scan failed ({type(error).__name__})') from None
    executed = bind_executed(mechanics_root, set_root, scanned.pop('loaded', []))
    conditions = scanned['conditions']
    tokens = {'moves': {}, 'abilities': {}, 'items': {}}
    for group, field in (('moves', 'moves'), ('abilities', 'ability'), ('items', 'item')):
        for token in wanted[group]:
            raw = scanned[group].get(token)
            if group == 'moves':
                carriers = [r for r in rows if token in r['moves']]
            else:
                carriers = [r for r in rows if r[field] == token]
            entry = {'rows': len(carriers), 'positive_rows': sum(1 for r in carriers if r['positive_contexts']),
                     'species': sorted({r['species'] for r in carriers})}
            if raw is None:
                entry['signature'] = None
                entry['unresolved'] = 'unknown to the mechanics checkout'
            else:
                entry['signature'] = move_signature(raw, conditions) if group == 'moves' else other_signature(raw)
            tokens[group][token] = entry
    hidden = sorted(t for t in tokens['moves'] if t.startswith('hiddenpower') and tokens['moves'][t]['rows'])
    named = {}
    for name in NAMED:
        if name == 'hiddenpower':
            named[name] = {'occurs': bool(hidden), 'ids': hidden, 'rows': sum(tokens['moves'][h]['rows'] for h in hidden)}
        elif name == 'struggle':
            named[name] = {'occurs': False, 'rows': 0, 'note': 'never in a set; reachable by rule when no move has PP '
                           'or every move is disabled (sim/pokemon.ts getMoves)',
                           'signature_sha256': tokens['moves']['struggle']['signature']['sha256']
                           if tokens['moves']['struggle'].get('signature') else None}
        else:
            entry = tokens['moves'].get(name)
            named[name] = {'occurs': bool(entry and entry['rows']), 'rows': entry['rows'] if entry else 0,
                           'positive_rows': entry['positive_rows'] if entry else 0,
                           'species': entry['species'] if entry else [],
                           'classes': (entry['signature'] or {}).get('classes') if entry else None}
    zero = sum(1 for r in rows if r['positive_contexts'] == 0)
    return {'schema': SCHEMA, 'source_hash': source.metadata.source_hash, 'binding': lineage, 'executed': executed,
            'counts': {'species': len(source.universes), 'variant_rows': len(rows), 'zero_weight_rows': zero,
                       'positive_rows': len(rows) - zero, 'moves': len({m for r in rows for m in r['moves']}),
                       'abilities': len(wanted['abilities']), 'items': len(wanted['items'])},
            'reachability_note': 'every row is kept; positive_contexts counts the 16 generator contexts in which the row '
                                 'has nonzero weight (0 = zero in all). Positive weight is not joint reachability, and '
                                 'no Pressure membership or other support is pruned by weight.',
            'named': named, 'tokens': tokens, 'rows': rows}


def bind_executed(mechanics: Path, set_root: Path, loaded: Sequence[str]) -> dict:
    mechanics, set_root = mechanics.resolve(), set_root.resolve()
    out = []
    for name in loaded:
        path = Path(name).resolve()
        try:
            rel = path.relative_to(mechanics)
        except ValueError:
            raise CensusInputError(f'the scan executed a file outside the mechanics root: {name}') from None
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if mechanics != set_root:
            twin = set_root / rel
            if not twin.is_file() or hashlib.sha256(twin.read_bytes()).hexdigest() != digest:
                raise CensusInputError(f'executed {rel} differs from the verified set-source checkout')
        out.append([str(rel), digest])
    out.sort()
    if not any(r[0] == 'dist/sim/index.js' for r in out):
        raise CensusInputError('the scan did not execute the built simulator')
    return {'files': len(out), 'sha256': _sha(out)}


def bound_source(set_source: str, root: Path):
    """The source, verified by load_source and then bound to the lineage's row and payload hashes and the pin's
    validated generator weights."""
    from pokezero import search_tables as ST
    from pokezero.generator_weights import generator_weights_from_payload
    from pokezero.set_source import lineage, load_source, source_payload_sha256
    from pokezero.v5_contract import source_variant_census
    try:
        record = lineage(set_source)
        source = load_source(set_source, root)
    except Exception as error:   # noqa: BLE001
        raise CensusInputError(f'the declared source does not verify ({type(error).__name__}: {error})') from None
    rows_sha = source_variant_census(source)['source_rows_sha256']
    payload_sha = source_payload_sha256(source)
    if rows_sha != record.source_rows_sha256:
        raise CensusInputError("the source's variant rows are not the registered lineage's")
    if payload_sha != record.source_payload_sha256:
        raise CensusInputError("the source payload is not the registered lineage's")
    pin = ST.search_table_pin(record.pin)
    try:
        weights = generator_weights_from_payload(source, ST.pack_payload(pin.name, 'generator_weights'),
                                                 ST.PACK[pin.name]['generator_weights'][1],
                                                 showdown_commit=pin.showdown_commit, executed_sha256=pin.executed_sha256)
    except Exception as error:   # noqa: BLE001
        raise CensusInputError(f'the generator weights do not bind ({type(error).__name__}: {error})') from None
    binding = {'lineage': record.lineage, 'pin': record.pin, 'source_rows_sha256': rows_sha,
               'source_payload_sha256': payload_sha, 'generator_weights_sha256': weights.provenance,
               'variant_manifest_sha256': weights.variant_manifest_sha256}
    return source, weights, binding


def summary(census: Mapping) -> str:
    c = census['counts']
    lines = [f"# Source census: {census['binding']['pin'] if census.get('binding') else ''} (source hash {census['source_hash']})", '',
             f"{c['species']} species, {c['variant_rows']} variant rows ({c['positive_rows']} positive in some generator "
             f"context, {c['zero_weight_rows']} zero in all; every row kept). {c['moves']} moves, {c['abilities']} abilities, "
             f"{c['items']} items generated.", '', '## Named moves', '', '| move | occurs | rows | classes |', '|---|---|---|---|']
    for name, entry in census['named'].items():
        lines.append(f"| {name} | {'yes' if entry['occurs'] else 'no'} | {entry.get('rows', 0)} | "
                     f"{', '.join(entry.get('classes') or []) or entry.get('note', '') or ', '.join(entry.get('ids', []))} |")
    by_class = {}
    for token, entry in census['tokens']['moves'].items():
        for label in ((entry.get('signature') or {}).get('classes') or ['unresolved']):
            by_class.setdefault(label, []).append(token)
    lines += ['', '## Moves by class (labels only; the audit is on signatures)', '']
    for label in sorted(by_class):
        lines.append(f"- **{label}** ({len(by_class[label])}): {', '.join(sorted(by_class[label]))}")
    for group in ('abilities', 'items'):
        marked = [f"{t} ({', '.join(e['signature']['calls'])})" for t, e in sorted(census['tokens'][group].items())
                  if e.get('signature') and e['signature']['calls']]
        lines += ['', f'## {group.capitalize()} whose handlers make a listed call', '', ', '.join(marked) or 'none']
    unresolved = [f'{g}:{t}' for g in ('moves', 'abilities', 'items') for t, e in census['tokens'][g].items() if e.get('signature') is None]
    lines += ['', '## Unresolved tokens', '', ', '.join(unresolved) or 'none', '']
    return '\n'.join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--set-source', required=True)
    parser.add_argument('--root', required=True)
    parser.add_argument('--mechanics-root')
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(args.root)
    mechanics = Path(args.mechanics_root) if args.mechanics_root else root
    try:
        source, weights, binding = bound_source(args.set_source, root)
        census = build(source, mechanics, root, weights=weights, lineage=binding)
    except CensusInputError as error:
        (out / 'source_census.json').write_text(json.dumps({'schema': SCHEMA, 'error': str(error)}) + '\n')
        print(json.dumps({'exit': 3, 'error': str(error)}))
        return 3
    census['set_source'] = args.set_source
    (out / 'source_census.json').write_text(json.dumps(census, indent=1, sort_keys=True) + '\n')
    (out / 'source_census.md').write_text(summary(census))
    print(json.dumps({'exit': 0, 'counts': census['counts']}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
