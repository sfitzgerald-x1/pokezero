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
from typing import Any, Iterable, Mapping, Sequence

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
const COSMETIC = new Set(['desc', 'shortDesc', 'contestType', 'num', 'gen', 'isNonstandard', 'zMove', 'maxMove',
                          'spritenum', 'fling', 'naturalGift', 'rating', 'effectType', 'fullname', 'exists', 'realMove']);
function handlers(obj, prefix, seen, out) {
  if (!obj || typeof obj !== 'object' || seen.has(obj)) return;
  seen.add(obj);
  for (const key of Object.keys(obj).sort()) {
    const value = obj[key];
    if (typeof value === 'function') out.push([prefix + key, value.toString()]);
    else if (value && typeof value === 'object' && !Array.isArray(value)) handlers(value, prefix + key + '.', seen, out);
  }
}
function data(obj, depth) {
  if (Array.isArray(obj)) return obj.map(v => (v && typeof v === 'object') ? data(v, depth + 1) : v);
  const out = {};
  for (const key of Object.keys(obj).sort()) {
    if (depth === 0 && COSMETIC.has(key)) continue;
    const value = obj[key];
    if (typeof value === 'function') { out[key] = '<handler>'; continue; }
    if (value && typeof value === 'object') { out[key] = depth < 4 ? data(value, depth + 1) : '<deep>'; continue; }
    out[key] = value;
  }
  return out;
}
// The literal effect references a handler or a data field makes: the reachable dependencies.
const REFS = [
  ['condition', /(?:addVolatile|removeVolatile|addSideCondition|removeSideCondition|addSlotCondition|addPseudoWeather|setWeather|trySetStatus|setStatus|cureStatus|getVolatile|volatiles)\(\s*['"]([a-z0-9]+)['"]/g],
  ['condition', /volatiles\[\s*['"]([a-z0-9]+)['"]\s*\]/g],
  ['condition', /sideConditions\[\s*['"]([a-z0-9]+)['"]\s*\]/g],
  ['move', /(?:getActiveMove|useMove|moves\.get|runMove)\(\s*['"]([a-z0-9]+)['"]/g],
  ['ability', /(?:hasAbility|setAbility|abilities\.get)\(\s*['"]([a-z0-9]+)['"]/g],
  ['item', /(?:hasItem|setItem|items\.get)\(\s*['"]([a-z0-9]+)['"]/g],
];
const DYNAMIC = /(?:addVolatile|removeVolatile|addSideCondition|useMove|setAbility|setStatus|trySetStatus|runMove|getActiveMove)\(\s*(?!['"])/g;
function lookup(kind, id) {
  if (kind === 'move') return dex.moves.get(id);
  if (kind === 'ability') return dex.abilities.get(id);
  if (kind === 'item') return dex.items.get(id);
  return dex.conditions.get(id);
}
const effects = {};
function visit(kind, id) {
  const key = kind + ':' + id;
  if (key in effects) return;
  const effect = lookup(kind, id);
  if (!effect || !effect.exists) { effects[key] = null; return; }
  const hs = []; handlers(effect, '', new Set(), hs);
  const text = hs.map(h => h[1]).join('\n');
  const deps = new Set();
  for (const [depKind, pattern] of REFS) for (const m of text.matchAll(pattern)) deps.add(depKind + ':' + m[1]);
  for (const field of ['volatileStatus', 'sideCondition', 'slotCondition', 'pseudoWeather', 'weather', 'status']) {
    if (typeof effect[field] === 'string' && effect[field]) deps.add('condition:' + effect[field]);
    for (const nested of ['self', 'secondary']) {
      const inner = effect[nested];
      if (inner && typeof inner === 'object' && typeof inner[field] === 'string' && inner[field]) deps.add('condition:' + inner[field]);
    }
  }
  if (Array.isArray(effect.secondaries)) for (const sec of effect.secondaries) {
    for (const field of ['volatileStatus', 'status']) if (sec && typeof sec[field] === 'string' && sec[field]) deps.add('condition:' + sec[field]);
  }
  if (kind === 'move' && effect.condition) deps.delete('condition:' + id);   // its own nested condition is in its handlers
  deps.delete(key);
  const dynamic = (text.match(DYNAMIC) || []).length;
  effects[key] = {kind, id: effect.id, data: data(effect, 0), handlers: hs, deps: [...deps].sort(), dynamic};
  for (const dep of deps) { const [k, i] = dep.split(':'); visit(k, i); }
}
for (const id of wanted.moves) visit('move', id);
for (const id of wanted.abilities) visit('ability', id);
for (const id of wanted.items) visit('item', id);
const out = {effects};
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


NODE_VERSION = 'v22.22.2'
NODE_SHA256 = '81925c0995b5c1427b5d538e6a90ca2fdc4daffb786b09af749beaf7369d4e90'


def resolve_node(path: str | None = None, *, expected_version: str = NODE_VERSION,
                 expected_sha256: str = NODE_SHA256) -> tuple[dict, str]:
    """Select and verify the Node executable once: absolute path (explicit, POKEZERO_NODE, or PATH), PATH agreement
    (the source verification's own Node calls use PATH), exact version and exact preregistered binary sha256.

    Returns ``(durable_identity, runtime_path)`` where ``durable_identity`` is ``{'version', 'sha256'}`` (path-free,
    safe for durable recording) and ``runtime_path`` is the resolved executable path used only at runtime."""
    import os
    import shutil
    import subprocess
    declared = path if path is not None else os.environ.get('POKEZERO_NODE')
    found = shutil.which('node')
    if declared and not Path(declared).is_absolute():
        raise CensusInputError('REFUSE_NODE_IDENTITY: Node must be selected by absolute path')
    chosen = declared or found
    if not chosen or not Path(chosen).is_absolute():
        raise CensusInputError('REFUSE_NODE_IDENTITY: no Node selected by absolute path')
    resolved = Path(chosen).resolve()
    if not resolved.is_file():
        raise CensusInputError('REFUSE_NODE_IDENTITY: selected Node binary does not exist')
    if found is None or Path(found).resolve() != resolved:
        raise CensusInputError('REFUSE_NODE_IDENTITY: PATH node disagrees with the selected Node binary')
    try:
        proc = subprocess.run([str(resolved), '--version'], capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as error:
        raise CensusInputError(f'REFUSE_NODE_IDENTITY: Node does not run ({type(error).__name__})') from None
    if proc.returncode != 0:
        raise CensusInputError(f'REFUSE_NODE_IDENTITY: Node --version exited {proc.returncode}')
    version = proc.stdout.strip()
    if version != expected_version:
        raise CensusInputError(f'REFUSE_NODE_IDENTITY: Node version {version!r} is not {expected_version!r}')
    try:
        digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
    except OSError as error:
        raise CensusInputError(f'REFUSE_NODE_IDENTITY: cannot hash Node binary ({type(error).__name__})') from None
    if digest != expected_sha256:
        raise CensusInputError(f'REFUSE_NODE_IDENTITY: Node binary sha256 {digest} is not {expected_sha256}')
    return {'version': version, 'sha256': digest}, str(resolved)


def node_identity(path: str | None = None, *, expected_version: str = NODE_VERSION,
                  expected_sha256: str = NODE_SHA256) -> dict:
    """The durable, path-free Node identity ``{'version', 'sha256'}`` verified via ``resolve_node``."""
    durable, _ = resolve_node(path, expected_version=expected_version, expected_sha256=expected_sha256)
    return durable


def durable_census(census: Mapping) -> dict:
    """A path-free copy of a census document suitable for durable serialization (``source_census.json``) and
    path-independent receipt hashing: strips any runtime-only Node path (``node_path`` / ``_path``) and normalizes
    ``node`` to ``{'version', 'sha256'}``."""
    out = dict(census)
    node = out.get('node')
    if isinstance(node, Mapping):
        version = node.get('version') if 'version' in node else node.get('node_version')
        digest = node.get('sha256') if 'sha256' in node else node.get('node_sha256')
        clean = {k: v for k, v in node.items() if not k.startswith('_') and k not in ('node_path', 'path', 'node_version', 'node_sha256')}
        if version is not None:
            clean['version'] = version
        if digest is not None:
            clean['sha256'] = digest
        out['node'] = clean
    return out


def census_receipt_sha256(census: Mapping) -> str:
    """Path-independent sha256 receipt digest of a census document."""
    return _sha(durable_census(census))


def _run_node(node: str | Mapping, script: str, *args: str) -> Any:
    import subprocess
    exe = node if isinstance(node, str) else (node.get('_path') or node.get('node_path'))
    if not exe:
        raise CensusInputError('REFUSE_NODE_IDENTITY: missing runtime Node path')
    failures = []
    for attempt, timeout in enumerate((120, 240), 1):
        try:
            result = subprocess.run([exe, '-e', script, *args], check=True, capture_output=True, text=True,
                                    timeout=timeout)
            return json.loads(result.stdout)
        except (subprocess.SubprocessError, OSError, ValueError) as error:
            failures.append(f'attempt {attempt}: {type(error).__name__}')
    raise CensusInputError('the effect scan failed: ' + '; '.join(failures))


def _sha(value: Any) -> str:
    text = value if isinstance(value, str) else json.dumps(value, sort_keys=True, separators=(',', ':'))
    return hashlib.sha256(text.encode()).hexdigest()


def _id(value: Any) -> str:
    return re.sub(r'[^a-z0-9]', '', str(value or '').lower())


def calls(text: str) -> list[str]:
    return sorted(name for name, pattern in CALLS.items() if re.search(pattern, text))


def own_sha(entry: Mapping) -> str:
    """One effect's own identity: kind, canonical id, resolved data and flags, and every handler's source."""
    return _sha({'kind': entry['kind'], 'id': entry['id'], 'data': entry['data'],
                 'handlers': [[n, c] for n, c in entry['handlers']]})


def signature(effects: Mapping, key: str) -> dict:
    """The effect signature of one generated token: its kind, canonical id, resolved data facts, handler names, the
    calls its handlers make, and its full reachable dependency closure (every effect it names, transitively), each by
    its own identity. A dependency the checkout does not resolve is listed as unresolved; a handler call whose target
    is not a literal is counted as dynamic. Both refuse at the guard unless the allowlist audits that signature."""
    entry = effects[key]
    closure, queue, unresolved, dynamic, text = {}, list(entry['deps']), [], entry['dynamic'], []
    while queue:
        dep = queue.pop(0)
        if dep in closure:
            continue
        target = effects.get(dep)
        if target is None:
            closure[dep] = None
            unresolved.append(dep)
            continue
        closure[dep] = own_sha(target)
        dynamic += target['dynamic']
        text += [c for _, c in target['handlers']]
        queue += [d for d in target['deps'] if d not in closure and d != key]
    own_text = '\n'.join(c for _, c in entry['handlers'])
    data = entry['data']
    facts = {k: data[k] for k in MOVE_FACTS if k in data and data[k] not in (None, False, '', 0, {})} if entry['kind'] == 'move' else {}
    direct = {dep: (None if effects.get(dep) is None else [n for n, _ in effects[dep]['handlers']]) for dep in entry['deps']}
    out = {'kind': entry['kind'], 'id': entry['id'], 'own_sha256': own_sha(entry), 'facts': facts,
           'handlers': [n for n, _ in entry['handlers']], 'calls': calls(own_text), 'direct_dependencies': direct,
           'dependency_calls': calls('\n'.join(text)), 'dependencies': dict(sorted(closure.items())),
           'unresolved': sorted(unresolved), 'dynamic_calls': dynamic}
    out['sha256'] = _sha(out)
    if entry['kind'] == 'move':
        out['classes'] = move_classes(out)
    return out


FOE_PRESSURE_TARGETS = ('normal', 'any', 'adjacentFoe', 'allAdjacentFoes', 'allAdjacent', 'randomNormal', 'scripted', 'all')


def move_classes(signature: Mapping) -> list[str]:
    """Readable labels for a signature (the audit decides on the signature itself, never on these labels)."""
    facts, found = signature['facts'], set(signature['calls'])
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
    applied = {facts.get('volatileStatus'), self_vol}
    lockers = 'condition.onLockMove' in signature['handlers'] or any(
        'onLockMove' in (names or ()) for dep, names in signature['direct_dependencies'].items()
        if dep.startswith('condition:') and dep.split(':', 1)[1] in applied)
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
    if signature['unresolved']:
        out.append('unresolved')
    if signature['dynamic_calls']:
        out.append('dynamic_calls')
    if not signature['handlers'] and not signature['dependencies'] and len(out) == 1:
        out.append('plain')
    return out


def _require_species_types(species_metadata: Any, species_key: str) -> list[str]:
    """Require non-empty species types from ``source.species_metadata``; never silently fall back to empty types
    (which would let ``species_uniformity``'s variant-type check pass vacuously)."""
    if not isinstance(species_metadata, Mapping) or not species_metadata:
        raise CensusInputError('REFUSE_SPECIES_METADATA: source has no species_metadata')
    meta = species_metadata.get(_id(species_key))
    types = meta.get('types') if isinstance(meta, Mapping) else None
    if not isinstance(types, Sequence) or isinstance(types, (str, bytes)) or not types or not all(isinstance(t, str) and t for t in types):
        raise CensusInputError(f'REFUSE_SPECIES_METADATA: missing species types for {species_key!r}')
    return list(types)


def build(source, mechanics_root: Path, set_root: Path, *, weights=None, lineage=None) -> dict:
    species_metadata = getattr(source, 'species_metadata', None)
    if not isinstance(species_metadata, Mapping) or not species_metadata:
        raise CensusInputError('REFUSE_SPECIES_METADATA: source has no species_metadata')
    species_types = {_id(k): _require_species_types(species_metadata, k) for k in source.universes}
    rows = []
    for key, universe in source.universes.items():
        species_weights = weights.species[key] if weights is not None else None
        for index, v in enumerate(universe.variants):
            positive = None
            if species_weights is not None:
                if species_weights.variant_ids[index] != v.variant_id:
                    raise CensusInputError(f'weight order differs from the source at {key}#{index}')
                positive = sum(1 for context in species_weights.contexts if context[index] > 0)
            row_types = _require_species_types(species_metadata, v.species)
            rows.append({'species': key, 'display': v.species, 'index': index, 'variant_id': v.variant_id,
                         'types': row_types,
                         'level': int(v.level), 'moves': [_id(m) for m in v.moves if m], 'ability': _id(v.ability),
                         'item': _id(v.item), 'positive_contexts': positive})
    wanted = {'moves': sorted({m for r in rows for m in r['moves']} | {'struggle'}),
              'abilities': sorted({r['ability'] for r in rows if r['ability']}),
              'items': sorted({r['item'] for r in rows if r['item']})}
    if not (mechanics_root / 'dist' / 'sim' / 'index.js').is_file():
        raise CensusInputError('the mechanics root has no built simulator')
    node_durable, node_path = resolve_node()
    scanned = _run_node(node_path, _SCRIPT, str(mechanics_root), json.dumps(wanted))
    executed = bind_executed(mechanics_root, set_root, scanned.pop('loaded', []))
    effects = scanned['effects']
    tokens = {'moves': {}, 'abilities': {}, 'items': {}}
    for group, field, kind in (('moves', 'moves', 'move'), ('abilities', 'ability', 'ability'), ('items', 'item', 'item')):
        for token in wanted[group]:
            if group == 'moves':
                carriers = [r for r in rows if token in r['moves']]
            else:
                carriers = [r for r in rows if r[field] == token]
            entry = {'rows': len(carriers), 'positive_rows': sum(1 for r in carriers if r['positive_contexts']),
                     'species': sorted({r['species'] for r in carriers}),
                     'name': ((effects.get(f'{kind}:{token}') or {}).get('data') or {}).get('name')}
            if effects.get(f'{kind}:{token}') is None:
                entry['signature'] = None
                entry['unresolved'] = 'unknown to the mechanics checkout'
            else:
                entry['signature'] = signature(effects, f'{kind}:{token}')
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
            'node': node_durable,
            'counts': {'species': len(source.universes), 'variant_rows': len(rows), 'zero_weight_rows': zero,
                       'positive_rows': len(rows) - zero, 'moves': len({m for r in rows for m in r['moves']}),
                       'abilities': len(wanted['abilities']), 'items': len(wanted['items'])},
            'reachability_note': 'every row is kept; positive_contexts counts the 16 generator contexts in which the row '
                                 'has nonzero weight (0 = zero in all). Positive weight is not joint reachability, and '
                                 'no Pressure membership or other support is pruned by weight.',
            'named': named, 'tokens': tokens, 'rows': rows, 'inventory': move_inventory(effects, wanted['moves']),
            'species_types': species_types,
            'identity': census_identity(source.metadata.source_hash, rows, tokens)}


def _secondaries(data: Mapping) -> list:
    out = []
    for sec in ([data['secondary']] if isinstance(data.get('secondary'), Mapping) else []) + list(data.get('secondaries') or []):
        if isinstance(sec, Mapping):
            out.append({k: sec[k] for k in ('chance', 'status', 'volatileStatus') if k in sec})
    return out


def move_inventory(effects: Mapping, moves: Iterable[str]) -> dict:
    """An inventory of every generated move's target, flags, category, PRIMARY effect (status, volatileStatus, OHKO)
    and its SECONDARY effects, read from the executed dex data independently of the PP signature classes. The guard's
    absence closures read it: a primary effect an ability blocks makes the whole move fail after payment; a secondary
    effect it blocks leaves the move hitting (no failure)."""
    out = {}
    for move in sorted(set(moves) | {'struggle'}):
        entry = effects.get(f'move:{move}')
        if entry is None:
            out[move] = None
            continue
        data = entry['data']
        out[move] = {'target': data.get('target'), 'category': data.get('category'),
                     'flags': sorted(k for k, v in (data.get('flags') or {}).items() if v),
                     'primary': {k: data[k] for k in ('status', 'volatileStatus', 'ohko', 'sideCondition') if data.get(k)},
                     'secondaries': _secondaries(data)}
    return out


def census_identity(source_hash: str, rows: Sequence[Mapping], tokens: Mapping) -> dict:
    """The frozen identity of a census: the source, every row (species, variant, moves, ability, item, level) and every
    token's effect-signature sha256 (which binds its handler sources and dependency closure)."""
    row_part = [[r['species'], r['index'], r['variant_id'], list(r['moves']), r['ability'], r['item'], r['level']]
                for r in rows]
    signatures = {f'{group}:{token}': (entry.get('signature') or {}).get('sha256')
                  for group in ('moves', 'abilities', 'items') for token, entry in sorted(tokens[group].items())}
    return {'source_hash': source_hash, 'rows_sha256': _sha(row_part), 'signatures': signatures,
            'sha256': _sha({'source_hash': source_hash, 'rows': row_part, 'signatures': signatures})}


def compiled_dist_manifest(mechanics: Path) -> tuple[str, dict[str, str]]:
    """Hash every .js and .json file under ``mechanics / 'dist'`` with the exact ``compiledTree`` algorithm
    (``gpu_engine/gender_policy.cjs``) used by ``declared_binding`` and pinned in ``pokezero.rulesets``.
    Returns ``(compiled_tree_sha256, {'dist/' + rel_posix: file_sha256})``."""
    dist = mechanics.resolve() / 'dist'
    if not dist.is_dir():
        raise CensusInputError('the mechanics root has no dist directory')
    files = sorted((p for p in dist.rglob('*') if p.is_file() and p.suffix in ('.js', '.json')),
                   key=lambda p: p.as_posix())
    h = hashlib.sha256()
    manifest = {}
    for p in files:
        rel = p.relative_to(dist).as_posix()
        digest = hashlib.sha256(p.read_bytes()).digest()
        h.update((rel + '\0').encode())
        h.update(digest)
        manifest['dist/' + rel] = digest.hex()
    return h.hexdigest(), manifest


def bind_executed(mechanics: Path, set_root: Path, loaded: Sequence[str]) -> dict:
    mechanics, set_root = mechanics.resolve(), set_root.resolve()
    ct_sha, ct_map = compiled_dist_manifest(mechanics)
    if mechanics != set_root:
        set_ct_sha, _ = compiled_dist_manifest(set_root)
        if set_ct_sha != ct_sha:
            raise CensusInputError('mechanics compiled tree differs from the verified set-source checkout')
    out = []
    for name in loaded:
        path = Path(name).resolve()
        try:
            rel = path.relative_to(mechanics)
        except ValueError:
            raise CensusInputError('the scan executed a file outside the mechanics root') from None
        rel_posix = rel.as_posix()
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if rel_posix.startswith('dist/') and path.suffix in ('.js', '.json'):
            if ct_map.get(rel_posix) != digest:
                raise CensusInputError(f'executed {rel_posix} disagrees with the compiled tree')
        if mechanics != set_root:
            twin = set_root / rel
            if not twin.is_file() or hashlib.sha256(twin.read_bytes()).hexdigest() != digest:
                raise CensusInputError(f'executed {rel_posix} differs from the verified set-source checkout')
        out.append([rel_posix, digest])
    out.sort()
    if not any(r[0] == 'dist/sim/index.js' for r in out):
        raise CensusInputError('the scan did not execute the built simulator')
    non_dist = {r[0]: r[1] for r in out if not r[0].startswith('dist/')}
    return {'files': len(out), 'sha256': _sha(out), 'compiled_tree_sha256': ct_sha,
            'compiled_tree_files': len(ct_map), 'non_dist': non_dist}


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
    deps = [f"{g}:{t} -> {', '.join(e['signature']['unresolved'])}" for g in ('moves', 'abilities', 'items')
            for t, e in census['tokens'][g].items() if e.get('signature') and e['signature']['unresolved']]
    dynamic = [f"{g}:{t} ({e['signature']['dynamic_calls']})" for g in ('moves', 'abilities', 'items')
               for t, e in census['tokens'][g].items() if e.get('signature') and e['signature']['dynamic_calls']]
    lines += ['', '## Unresolved dependencies (refuse unless audited)', '', '; '.join(deps) or 'none',
              '', '## Tokens with non-literal handler calls (dynamic dependencies)', '', ', '.join(dynamic) or 'none']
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
    census = durable_census(census)
    census['set_source'] = args.set_source
    (out / 'source_census.json').write_text(json.dumps(census, indent=1, sort_keys=True) + '\n')
    (out / 'source_census.md').write_text(summary(census))
    print(json.dumps({'exit': 0, 'counts': census['counts']}))
    return 0


if __name__ == '__main__':
    sys.exit(main())
