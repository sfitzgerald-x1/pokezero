"""The shared posterior law's static tables (workstream P, P2; contract K1): the prior P1 and the class tables.

Pure Python, built once from the bound Gen 3 randbats source, the generator weight table and the team model:

- P1(v | s): the probability that a generated opponent mon of species s is variant v, marginalised over team composition,
  generation slot, the 4-bit team context, the incoming Wobbuffet flag and both seats equally (PREREG v2 1.2). The 190
  context-free species read it off the weight table; the 30 context-dependent ones use exact integer solves of the joint
  team oracle (joint_generator.JointGenerator), one per (arm, generated variant).
- var_exists / var_generated, and per species the full move pool (generic Hidden Power), var_has_move, attacker classes per
  (species, move), defender classes and speed classes, keyed exactly by the calculator's K2 read-list (COMBINED 2.2), over
  every EXISTING variant (generated or not), with each class's attribute record.
- check(): T1's structural checks and the brute-force lossless-class battery.

Nothing here is imported by a product path yet.
"""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Mapping, Optional

from . import set_posterior as SP
from . import set_posterior_law as LAW
from . import tier2
from .dex import normalize_id
from .generator_weights import load_generator_weights, source_manifest

SCHEMA = 'pokezero.set_posterior_tables.v1'
DECLARED = dict(Cd=6, Ca=6, Cs=4, pool=14)   # T1: Leftovers stays in the defender key
PINCH = {'overgrow': 'Grass', 'blaze': 'Fire', 'torrent': 'Water', 'swarm': 'Bug'}
RECOIL = frozenset({'doubleedge', 'submission', 'takedown', 'volttackle'})
HP_DEPENDENT = frozenset({'flail', 'reversal'})
TYPE_BOOST = {'silkscarf': 'Normal', 'twistedspoon': 'Psychic'}
DEFENDER_KEY_ABILITIES = frozenset({'waterabsorb', 'thickfat', 'battlearmor', 'shellarmor', 'immunity', 'insomnia',
                                    'earlybird', 'liquidooze'})
SPEED_ABILITIES = frozenset({'swiftswim', 'chlorophyll'})


def generated(table, key) -> tuple[bool, ...]:
    row = table.species[key]
    return tuple(any(ctx[v] for ctx in row.contexts) for v in range(len(row.variant_ids)))


def context_free(table, key) -> bool:
    row = table.species[key]
    return all(ctx == row.contexts[0] for ctx in row.contexts)


P1_CONTEXTS_SCHEMA = 'pokezero.set_posterior_p1_contexts.v1'
# The frozen K1 prior (the sampled fallback): its prior_sha256, the context-count data
# file's own hash and the tables payload hash it produced at T1.
K1_PRIOR_SHA256 = '5301b80edf7966dbcd1d129d49ace9cda8356c393fb406b8deaf2653bd6c21fc'
K1_TABLES_SHA256 = '20cbe0f2b3438b127959bcdc8f3d8eb77220ee2185a6a83a28d0ca90cdc3bd16'
P1_CONTEXTS_SHA256 = '13b19140a384da3edf5f818d763559fce0f3fe54acdabc26fe15e6904e60d684'


def load_p1_contexts(path=None) -> dict[str, Any]:
    """The sampled team-context counts of the context-dependent species (hash- and pin-checked)."""
    from .generator_weights import EXECUTED_PIN, SHOWDOWN_PIN
    path = Path(path) if path is not None else Path(__file__).with_name('data') / 'set_posterior_p1_contexts.json'
    payload = json.loads(path.read_text())
    digest = payload.pop('sha256')
    if digest != hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest():
        raise ValueError('P1 context counts hash mismatch')
    if (digest != P1_CONTEXTS_SHA256 or payload['schema'] != P1_CONTEXTS_SCHEMA or payload['showdown_commit'] != SHOWDOWN_PIN
            or payload['executed_sha256'] != EXECUTED_PIN):
        raise ValueError('P1 context counts are not the frozen K1 sample at the pinned generator')
    return payload


def k1_prior(source, *, table=None, contexts=None, expected_sha256=K1_PRIOR_SHA256) -> dict[str, tuple[Fraction, ...]]:
    """The frozen K1 P1 rows (species key -> source-order Fractions): exact from the generator weight table for every
    context-free species; for the context-dependent ones, the sampled context frequencies mixed over their exact
    per-context weights (PREREG v2 1.2, S5). Refuses unless the result hashes to `expected_sha256` (K1_PRIOR_SHA256; a
    search-table pin supplies its own table, contexts and hash, search_tables.world_tables).

    With every default taken, a source whose hash is a declared set source's (pokezero.set_source) reads that pin's own
    weight table, context counts and recorded prior hash instead of the default pin's: the source names its tables. Any
    other source reads the defaults exactly as before."""
    if table is None and contexts is None and expected_sha256 == K1_PRIOR_SHA256:
        from .set_source import declared_prior_inputs
        declared = declared_prior_inputs(source)
        if declared is not None:
            table, contexts, expected_sha256 = declared
    table = table or load_generator_weights(source)
    contexts = contexts or load_p1_contexts()
    prior = {}
    for key in source.universes:
        row = table.species[key]
        if context_free(table, key):
            prior[key] = tuple(Fraction(w, row.denominator) for w in row.contexts[0])
            continue
        counts = contexts['counts'].get(key)
        if counts is None or len(counts) != len(row.contexts):
            raise ValueError(f'{key}: context-dependent species without sampled context counts')
        total = sum(counts)
        prior[key] = tuple(sum(Fraction(counts[c], total) * Fraction(row.contexts[c][v], row.denominator)
                               for c in range(len(row.contexts))) for v in range(len(row.variant_ids)))
    if LAW.prior_sha256(prior) != expected_sha256:
        raise ValueError('the K1 prior does not reproduce its frozen hash')
    return prior


def p1_exact(source, *, table=None, model=None, species=None, max_states=50_000_000, max_seconds=7200.0,
             progress=None) -> dict[str, tuple[Fraction, ...]]:
    """Exact P1 per species key (source.universes order). `species` restricts the context-dependent solves."""
    from .joint_generator import JointGenerator
    table = table or load_generator_weights(source)
    model = model or json.loads((Path(__file__).with_name('data') / 'gen3_team_model.json').read_text())
    manifest = source_manifest(source)
    out: dict[str, tuple[Fraction, ...]] = {}
    for key in source.universes:
        row = table.species[key]
        if context_free(table, key):
            out[key] = tuple(Fraction(w, row.denominator) for w in row.contexts[0])
    pending = [key for key in source.universes if key not in out and (species is None or key in species)]
    if not pending:
        return out

    def solve(evidence=None, fixed=None, flag=False):
        joint = JointGenerator(model, manifest, table, evidence=evidence, fixed_slots=fixed, initial_wobbuffet=flag,
                               max_states=max_states, max_seconds=max_seconds)
        return joint.normalizer()

    z = {flag: solve(flag=flag) for flag in (False, True)}
    wobbuffet = 'wobbuffet'
    q = sum(Fraction(solve(evidence={wobbuffet: (1,) * len(manifest['species'][wobbuffet])}, fixed={slot: wobbuffet}),
                     z[False]) for slot in range(model['slots'] - 1))
    for key in pending:
        n = len(table.species[key].variant_ids)
        gen = generated(table, key)
        numerators = []
        for v in range(n):
            if not gen[v]:
                numerators.append(Fraction(0))
                continue
            indicator = tuple(int(i == v) for i in range(n))
            m_false = Fraction(solve(evidence={key: indicator}, flag=False), z[False])
            m_true = Fraction(solve(evidence={key: indicator}, flag=True), z[True])
            numerators.append(m_false + (1 - q) * m_false + q * m_true)
        total = sum(numerators)
        out[key] = tuple(x / total for x in numerators)
        if progress:
            progress(key)
    return out


def _participant(source, key, variant):
    return SP._variant_participant(source, key, variant)


def _move_view(dex, move, participant):
    """(typed move id, info) for this variant's version of `move` (generic Hidden Power resolves per variant)."""
    if move == 'hiddenpower':
        move = next((m for m in participant.moves if m.startswith('hiddenpower')), move)
    return move, dex.move_info(move)


def attacker_key(dex, move, participant) -> Optional[tuple]:
    typed, info = _move_view(dex, move, participant)
    if info is None or info.gen3_category not in ('Physical', 'Special'):
        return ('status',)
    physical = info.gen3_category == 'Physical'
    ability, item = participant.ability, participant.item
    pinch = PINCH.get(ability) == info.type
    return (
        participant.stats['atk'] if physical else participant.stats['spa'],
        (info.type, info.base_power) if move == 'hiddenpower' else None,
        participant.stats['hp'] if (move in HP_DEPENDENT or pinch or move in RECOIL) else None,
        item == 'choiceband' and physical,
        TYPE_BOOST.get(item) == info.type,
        ability == 'guts' and physical,
        pinch,
        ability == 'compoundeyes',
        ability == 'rockhead' and move in RECOIL,
    )


def defender_key(participant) -> tuple:
    return (participant.stats['def'], participant.stats['spd'], participant.stats['hp'], participant.item == 'leftovers',
            participant.ability if participant.ability in DEFENDER_KEY_ABILITIES else '')


def speed_key(participant) -> tuple:
    return (participant.stats['spe'], participant.ability if participant.ability in SPEED_ABILITIES else '')


def _classes(keys):
    """Class ids in order of first appearance (source order); None keys get -1."""
    ids, order = {}, []
    out = []
    for key in keys:
        if key is None:
            out.append(-1)
            continue
        if key not in ids:
            ids[key] = len(order)
            order.append(key)
        out.append(ids[key])
    return out, order


def build(source, dex, prior: Mapping[str, tuple[Fraction, ...]], *, table=None) -> dict[str, Any]:
    """The K1 tables over every existing variant, in source species order."""
    table = table or load_generator_weights(source)
    species = {}
    maxima = dict(Cd=0, Ca=0, Cs=0, pool=0)
    for key, universe in source.universes.items():
        variants = universe.variants
        parts = [_participant(source, key, v) for v in variants]
        if any(p is None for p in parts):
            raise ValueError(f'{key}: a variant has no participant (fixture or base stats missing)')
        moves = [tuple(sorted({'hiddenpower' if m.startswith('hiddenpower') else m for m in p.moves})) for p in parts]
        p1 = prior[key]
        mass = {}
        for ms, w in zip(moves, p1):
            for m in ms:
                mass[m] = mass.get(m, Fraction(0)) + w
        pool = sorted({m for ms in moves for m in ms}, key=lambda m: (-mass.get(m, 0), m))
        has = [[m in ms for m in pool] for ms in moves]
        atk_ids, atk_attrs = [], []
        for j, move in enumerate(pool):
            ids, keys = _classes([attacker_key(dex, move, p) if has[i][j] else None for i, p in enumerate(parts)])
            atk_ids.append(ids)
            atk_attrs.append([dict(zip(('stat', 'hidden_power', 'max_hp', 'choice_band', 'type_boost', 'guts', 'pinch',
                                         'compound_eyes', 'rock_head'), k)) if len(k) > 1 else dict(status=True) for k in keys])
            maxima['Ca'] = max(maxima['Ca'], len(keys))
        def_ids, def_keys = _classes([defender_key(p) for p in parts])
        spe_ids, spe_keys = _classes([speed_key(p) for p in parts])
        maxima['Cd'] = max(maxima['Cd'], len(def_keys))
        maxima['Cs'] = max(maxima['Cs'], len(spe_keys))
        maxima['pool'] = max(maxima['pool'], len(pool))
        gen = generated(table, key)
        live = [i for i, g in enumerate(gen) if g]
        counts = dict(Cd=len(def_keys), Cs=len(spe_keys), Ca=max((len(k) for k in [set(atk_ids[j][i] for i in range(len(parts)) if atk_ids[j][i] >= 0) for j in range(len(pool))]), default=0),
                      Cd_generated=len({def_ids[i] for i in live}), Cs_generated=len({spe_ids[i] for i in live}),
                      Ca_generated=max((len({atk_ids[j][i] for i in live if atk_ids[j][i] >= 0}) for j in range(len(pool))), default=0))
        for name in ('Cd_generated', 'Cs_generated', 'Ca_generated'):
            maxima[name] = max(maxima.get(name, 0), counts[name])
        species[key] = dict(
            variant_ids=[v.variant_id for v in variants], var_exists=[True] * len(variants), var_generated=list(gen),
            p1=[f'{p.numerator}/{p.denominator}' for p in p1], logp=list(LAW.logp_row(p1)),
            level=[p.level for p in parts], var_item=[p.item for p in parts], var_ability=[p.ability for p in parts],
            pool=pool, var_has_move=has, var_atk_class=[[atk_ids[j][i] for j in range(len(pool))] for i in range(len(variants))],
            atk_class=atk_attrs, var_def_class=def_ids,
            def_class=[dict(zip(('def', 'spd', 'max_hp', 'leftovers', 'ability'), k)) for k in def_keys],
            var_spe_class=spe_ids, spe_class=[dict(zip(('spe', 'ability'), k)) for k in spe_keys], class_counts=counts)
    payload = dict(schema=SCHEMA, law_spec=LAW.LAW_SPEC, source_hash=source.metadata.source_hash,
                   prior_sha256=LAW.prior_sha256(prior), declared=DECLARED, maxima=maxima, species=species)
    payload['sha256'] = hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return payload


# ------------------------------------------------------------------ T1 checks


def check(source, dex, prior, tables, *, table=None, battery=None, species=None) -> dict[str, Any]:
    """T1: prior sums, generated <=> P1 > 0, declared maxima, identity collisions, and the lossless-class battery."""
    from .belief import variant_identity
    table = table or load_generator_weights(source)
    problems = []
    for key, row in tables['species'].items():
        p1 = prior[key]
        if sum(p1) != 1:
            problems.append(f'{key}: P1 sums to {sum(p1)}')
        if [p > 0 for p in p1] != row['var_generated']:
            problems.append(f'{key}: P1 > 0 differs from generated')
        ids = [variant_identity(v.to_summary()) for v, g in zip(source.universes[key].variants, row['var_generated']) if g]
        if len(ids) != len(set(ids)):
            problems.append(f'{key}: two generated variants share a belief identity')
    for name, limit in DECLARED.items():
        if tables['maxima'][name] > limit:
            over = sorted((k, r['class_counts'][name]) for k, r in tables['species'].items()
                          if name in r['class_counts'] and r['class_counts'][name] > limit)
            problems.append(f'maximum {name} = {tables["maxima"][name]} exceeds the declared {limit}: {over}')
    lossless = lossless_battery(source, dex, tables, battery=battery, species=species)
    return dict(problems=problems, lossless=lossless, ok=not problems and not lossless['mismatches'])


def default_battery(source, *, count=24):
    """A deterministic battery of opposing participants: the first generated variant of every k-th species."""
    keys = sorted(source.universes)
    step = max(1, len(keys) // count)
    out = []
    for key in keys[::step][:count]:
        variant = source.universes[key].variants[0]
        out.append((key, _participant(source, key, variant)))
    return out


def _rolls(dex, attacker, defender, defender_key_, move, *, boost, status, weather, crit, hp_fraction):
    info = dex.species_info(defender_key_)
    context = tier2.StrikeContext(attacker_species=attacker.species_key, defender_species=defender.species_key,
                                  attacker_status=status, attacker_boosts={'atk': boost, 'spa': boost},
                                  attacker_hp_fraction=hp_fraction)
    token = SimpleNamespace(crit=crit, weather=weather, pursuit_intercept=False)
    result = tier2._strike_damage(attacker=attacker, defender=defender, defender_types=tuple(info.types) if info else (),
                                  observed_move=move, token=token, context=context, dex=dex, require_move_in_set=True,
                                  pinch_ambiguity_band=0.0, split_choice_band_baseline=False)
    return None if result is None else result.rolls


STATES = tuple((boost, status, weather, crit, frac) for boost in (-2, 0, 2) for status in (None, 'brn')
               for weather in ('', 'raindance', 'sunnyday', 'sandstorm') for crit in (False, True) for frac in (1.0, 0.25))


def lossless_battery(source, dex, tables, *, battery=None, species=None) -> dict[str, Any]:
    """Members of one class must give identical rolls to the class's first member over the battery: attacker classes per
    (species, move) against the battery's defenders; defender classes against the battery's attackers' moves."""
    battery = battery or default_battery(source)
    mismatches, compared = [], 0
    for key, row in tables['species'].items():
        if species is not None and key not in species:
            continue
        variants = source.universes[key].variants
        parts = [_participant(source, key, v) for v in variants]
        for j, move in enumerate(row['pool']):
            members = {}
            for i in range(len(variants)):
                cls = row['var_atk_class'][i][j]
                if cls >= 0:
                    members.setdefault(cls, []).append(i)
            for cls, group in members.items():
                if len(group) < 2 or row['atk_class'][j][cls].get('status'):
                    continue
                first = parts[group[0]]
                for other in group[1:]:
                    for dkey, defender in battery:
                        for state in STATES:
                            boost, status, weather, crit, frac = state
                            typed = _move_view(dex, move, first)[0]
                            a = _rolls(dex, first, defender, dkey, typed, boost=boost, status=status, weather=weather,
                                       crit=crit, hp_fraction=frac)
                            typed_b = _move_view(dex, move, parts[other])[0]
                            b = _rolls(dex, parts[other], defender, dkey, typed_b, boost=boost, status=status, weather=weather,
                                       crit=crit, hp_fraction=frac)
                            compared += 1
                            if a != b:
                                mismatches.append(dict(kind='attacker', species=key, move=move, cls=cls,
                                                       first=variants[group[0]].variant_id, other=variants[other].variant_id,
                                                       defender=dkey, state=state))
                                break
        members = {}
        for i, cls in enumerate(row['var_def_class']):
            members.setdefault(cls, []).append(i)
        for cls, group in members.items():
            if len(group) < 2:
                continue
            first = parts[group[0]]
            for other in group[1:]:
                for akey, attacker in battery:
                    for move in attacker.moves:
                        info = dex.move_info(move)
                        if info is None or info.gen3_category not in ('Physical', 'Special'):
                            continue
                        for state in STATES[::7]:
                            boost, status, weather, crit, frac = state
                            a = _rolls(dex, attacker, first, key, move, boost=boost, status=status, weather=weather, crit=crit,
                                       hp_fraction=frac)
                            b = _rolls(dex, attacker, parts[other], key, move, boost=boost, status=status, weather=weather,
                                       crit=crit, hp_fraction=frac)
                            compared += 1
                            if a != b:
                                mismatches.append(dict(kind='defender', species=key, cls=cls, first=variants[group[0]].variant_id,
                                                       other=variants[other].variant_id, attacker=akey, move=move, state=state))
                                break
    return dict(compared=compared, mismatches=mismatches[:200], mismatch_count=len(mismatches))
