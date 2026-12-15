"""Source-only public belief algebra for the direct device encoder.

No engine/world argument exists here. Masks are original source predicates;
all changing facts are supplied by the public tracker. No fold or event ledger
is constructed. Tables are compiled once with the worker's immutable catalog.
"""
from typing import NamedTuple
import jax
import jax.numpy as j
from . import encoder_numeric as en
import numpy as np

from pokezero.dex import normalize_id
from . import public_belief_features as original
from . import public_expected_stats as expected


class Tables(NamedTuple):
    # Directly usable by device-public reveal hooks; engine-ID namespaces.
    species_initial_mask: object
    move_mask: object
    ability_mask: object
    item_mask: object
    source_species: object
    variant_valid: object
    variant_ability: object
    variant_item: object
    variant_move: object
    ability_category: object
    item_category: object
    move_category: object
    engine_ability: object
    engine_item: object
    engine_move: object
    max_pp: object
    spreads: object
    spread_status: object
    base_stats: object
    info_present: object
    exact_hp: object
    flying: object
    trapper: object
    early_bird: object
    levitate: object
    species_types: object
    public_move: object
    source_move_evidence: object
    public_foe_targeted: object
    public_pressure: object
    standing_pins_enabled: object  # exact resolved checkpoint provenance bit
    # [4] engine item IDs of Lum Berry, Salac, Petaya and Liechi Berry for the upkeep non-proc rules
    # (engine_device_negative_items.upkeep); an ID absent from the vocabulary is 0, and a pinch berry absent there takes
    # a present one's ID (a repeated name is a no-op in visible_belief.exclude). None: no Lum/pinch rules (fixtures).
    nonproc_items: object = None
    # V2 self_moves (v4_encoder.Masks.self_moves): SelfMoves when on, None when off. engine_device_observation.encode writes
    # the own move/PP cells only when this is not None, so every off trace is unchanged.
    self_moves: object = None
    # Narrowing A (appended): device_set_posterior.PosteriorTables, present only when the resolved checkpoint masks
    # carry set_posterior_narrowing; None keeps every flag-off program unchanged (the damage-reveal producer is traced
    # only when it is set, and standing_pins_enabled then comes from the same mask).
    posterior: object = None
    # The shared set-posterior law (workstream P; set_posterior_law 2 or 3 in the resolved checkpoint masks): a scalar
    # int32 law version when declared, None when absent. None keeps every flag-off program unchanged: the law's device
    # changes (the absorption-heal pre-item snapshot, ...) are traced only when it is set.
    law: object = None
    # The law's K1 tables on the compiled source's species axis (row 0 empty), present with `law` when compiled from a
    # catalog (compile_tables / law_source_tables): valid = in the source list and P1 > 0 as [S,2] uint32 source-order
    # bits, LOGP [S,64] int32 (round(Q ln(P1 / max P1)), 0 on invalid lanes), the float32 P1 lanes 64-127 [S,64] and lane
    # 128's valid count [S]. None on law-only fixtures (effect probes), whose project refuses the law lanes.
    law_valid: object = None
    law_logp: object = None
    law_p1: object = None
    law_count: object = None
    # Law 3's strike tables (engine_device_law.LawStrike: the D7 kernel's PosteriorTables, the D8 kernel's OutTables,
    # the Sleep Talk move and Choice Band item ids), compiled only for set_posterior_law 3: with them the device fold
    # (engine_device_law) is traced; None keeps the law-2 and flag-off programs unchanged.
    law_strike: object = None
    # [M] bool over the metadata move vocabulary: Protect, Detect and Endure. The move hook ends the public stall chain
    # on every other declared move, as B2's STALL_ATTEMPT 0 does on any |move| line (e.g. a Focus Punch that lost its
    # focus: its move line and |cant|, but no action). None on tables built without it.
    stall_moves: object = None


class SelfMoves(NamedTuple):
    """Engine move ID -> the B2 (v4_encoder catalog) lexical move ID and the belief:possible_move category of the name
    the owner's request shows. Hidden Power stays typed (hiddenpower<type>), unlike engine_move/public_move."""
    rank: object        # [M] int32, catalog.moves ID (lexical order); 0 for the padding ID
    category: object    # [M] int32 vocabulary row of belief:possible_move:<name>


def compile_self_moves(metadata, catalog):
    """SelfMoves over the engine move vocabulary. Refuses a move the catalog's namespace lacks, and refuses outright
    without exact_state: the PP cells are exact-state columns, which Python and B2 write only under it."""
    if not catalog.masks.exact_state:raise ValueError('self_moves requires exact_state (its PP cells are exact-state columns)')
    names = metadata['vocabulary']['moves']
    rank = [catalog.moves.ids.get(normalize_id(n), 0) if i else 0 for i, n in enumerate(names)]
    missing = [n for i, n in enumerate(names) if i and not rank[i]]
    if missing:raise ValueError('self moves: engine moves missing from the catalog move namespace: ' + ', '.join(missing[:5]))
    category = np.asarray(catalog.self_moves.device.category)[np.asarray(rank, np.int32)]
    return SelfMoves(j.asarray(rank, j.int32), j.asarray(category, j.int32))


def compile_tables(metadata, catalog, *, posterior_source=None):
    """Join existing compiled source tables; never sample/materialize a world.

    With set_posterior_narrowing on (catalog.masks; absent means off) the standing pins are enabled and the damage
    reveal's producer tables are compiled over the bound Gen3RandbatSource (posterior_source, else the process's
    cached source with the catalog's source hash; device_set_posterior.bound_source)."""
    # The device public hooks (engine_device_public_hooks) mirror the engine's own battle, whose rules are the
    # registry's engine binding (replay_rules.engine_rules); their Sleep Talk + Pressure PP charge is that record's. A
    # catalog bound to any other simulator revision describes another world and cannot drive them.
    from pokezero.replay_rules import ReplayRuleError, engine_rules
    from . import replay_rules_device, v4_encoder
    from .public_moves import require_simulator_revision
    try:
        replay_rules_device.admit_engine(catalog)
    except ReplayRuleError:
        # A genuine, internally consistent catalog bound to another registered revision still reports
        # SimulatorRevisionMismatch; an unauthentic or mixed catalog re-raises its admission refusal.
        try:
            rules = v4_encoder.catalog_rules(catalog)
        except ValueError:
            rules = None
        if rules is not None:
            require_simulator_revision(
                rules, engine_rules().revision,
                world="the engine's own battle (device belief tables mirror the engine's December world)")
        raise
    v = metadata['vocabulary']; source = catalog.source; feature = catalog.features
    # The standing pins' producer: set_posterior's support (narrowing A), replacing the never-installed investment
    # producer, whose mask the frozen champion catalog requires False (v4_encoder.Masks.from_checkpoint).
    narrowing = bool(getattr(catalog.masks, 'set_posterior_narrowing', False))
    sid = np.asarray([source.species_id(n) if i else 0 for i, n in enumerate(v['species'])], np.int32)
    def predicates(kind, names):
        ids = [source.predicate_id(kind, 'hiddenpower' if kind == 'move' and normalize_id(n).startswith('hiddenpower') else n)
            if i else 0 for i, n in enumerate(names)]
        result = np.asarray(source.device.predicates)[ids][:, sid].transpose(1, 0, 2).copy()
        # ID0 is absent evidence, not an unknown nonempty source predicate.
        result[:, 0] = np.asarray(source.device.pool)[sid]
        return result
    def ids(names, mapping):return np.asarray([mapping.get(normalize_id(n), 0) if i else 0 for i, n in enumerate(names)], np.int32)
    pub = np.asarray([catalog.species.ids.get(normalize_id(n), 0) if i else 0 for i, n in enumerate(v['species'])], np.int32)
    e = catalog.expected.device
    floating = {'base_stats'}
    from pokezero import showdown as reference
    type_ids = {normalize_id(n): i for i, n in enumerate(v['types'])}
    species_types = []
    for i, name in enumerate(v['species']):
        info = reference._species_info_base_fallback(catalog.dex, catalog.species.names[pub[i]]) if i else None
        kinds = () if info is None else info.types
        species_types.append([type_ids.get(normalize_id(kinds[k]), 0) if k < len(kinds) else 0 for k in (0, 1)])
    hp_ids = [i for i, name in enumerate(v['moves']) if normalize_id(name).startswith('hiddenpower')]
    generic_hp = next((i for i in hp_ids if normalize_id(v['moves'][i]) == 'hiddenpower'), hp_ids[0] if hp_ids else 0)
    public_move = [generic_hp if i in hp_ids else i for i in range(len(v['moves']))]
    engine_moves = ids(v['moves'], catalog.moves.ids)
    for i in hp_ids:engine_moves[i] = catalog.moves.ids.get('hiddenpower', 0)
    arrays = (np.asarray(source.device.pool)[sid], predicates('move', v['moves']),
        predicates('ability', v['abilities']), predicates('item', v['items']), sid,
        np.asarray(feature.variant_valid), np.asarray(feature.variant_ability), np.asarray(feature.variant_item),
        np.asarray(feature.variant_move), np.asarray(feature.ability_category), np.asarray(feature.item_category),
        np.asarray(feature.move_category), ids(v['abilities'], catalog.abilities.ids),
        ids(v['items'], catalog.items.ids), engine_moves, np.asarray(feature.move_tables.max_pp),
        np.asarray(e.spreads), np.asarray(e.spread_status), np.asarray(e.base)[pub], np.asarray(e.info_present)[pub],
        np.asarray(e.exact_hp)[pub], np.asarray(catalog.hazard.device.exact_flying)[pub],
        np.asarray(catalog.exact.device.trapper), np.asarray(catalog.exact.device.early_bird), np.asarray(catalog.hazard.device.levitate),
        np.asarray(species_types, np.int32), np.asarray(public_move, np.int32),
        np.asarray([bool(i) and normalize_id(n) != 'struggle' for i, n in enumerate(v['moves'])], bool),
        np.asarray(feature.move_tables.foe_targeted)[engine_moves],
        np.asarray([bool(i) and normalize_id(n) == 'pressure' for i, n in enumerate(v['abilities'])], bool),
        np.asarray(narrowing,bool), nonproc_item_ids(v['items']))
    # Preserve primitive dtype (especially uint32 bitmasks and compact spreads).
    tables = Tables(*(j.asarray(a, j.float32 if n in floating else None) for n, a in zip(Tables._fields, arrays)),
        self_moves=compile_self_moves(metadata, catalog) if getattr(catalog.masks, 'self_moves', False) else None)
    if narrowing:
        from . import device_set_posterior
        source_object = device_set_posterior.bound_source(catalog.source.source_hash, posterior_source)
        tables = tables._replace(posterior=device_set_posterior.compile_tables(source_object, catalog.dex, metadata,
            source_tables=catalog.source)[0])
    tables = tables._replace(stall_moves=j.asarray([bool(i) and normalize_id(n) in ('protect', 'detect', 'endure')
                                                     for i, n in enumerate(v['moves'])], bool))
    law = getattr(catalog.masks, 'set_posterior_law', None)
    if law is not None:
        if narrowing:raise ValueError('set_posterior_law and set_posterior_narrowing are exclusive')
        tables = enable_law(tables, law, source_tables=catalog.source, source=posterior_source)
        if law == 3:
            tables = tables._replace(law_strike=compile_law_strike(metadata, catalog, source=posterior_source))
    return tables


def compile_law_strike(metadata, catalog, *, source=None):
    """Law 3's strike tables over the catalog's bound source (device_set_posterior.compile_tables and
    device_set_posterior_out.out_tables_for), with the metadata vocabulary's Sleep Talk and Choice Band ids."""
    from . import device_set_posterior, device_set_posterior_out, engine_device_law
    bound = device_set_posterior.bound_source(catalog.source.source_hash, source)
    posterior = device_set_posterior.compile_tables(bound, catalog.dex, metadata, source_tables=catalog.source)[0]
    from pokezero import set_posterior_law as LAW
    v = metadata['vocabulary']
    index = lambda names, name:next((i for i, n in enumerate(names) if i and normalize_id(n) == name), 0)
    gap = np.zeros((len(catalog.source.species_names), 64), bool); gap_ability = np.zeros_like(gap)
    for sid, variants in enumerate(catalog.source.variants):
        for k, variant in enumerate(variants):
            gap[sid, k] = normalize_id(variant.item or '') in LAW.ENGINE_GAP_ITEMS
            gap_ability[sid, k] = normalize_id(variant.ability or '') in LAW.ENGINE_GAP_ABILITIES
    return engine_device_law.LawStrike(posterior, device_set_posterior_out.out_tables_for(posterior, catalog.dex),
        j.asarray(index(v['moves'], 'sleeptalk'), j.int32), j.asarray(index(v['items'], 'choiceband'), j.int32),
        j.asarray(gap), j.asarray(gap_ability))


def enable_law(tables, law, *, source_tables=None, source=None, prior=None):
    """Belief tables with the shared set-posterior law declared (2 or 3); absent (None) is today's behaviour, bitwise.
    With the compiled source tables the law's K1 lane tables are attached (law_source_tables); without them only the
    version is (the law's device fixes, e.g. the absorption-heal snapshot, need nothing else)."""
    if law not in (2, 3):raise ValueError('set_posterior_law must be 2 or 3')
    tables = tables._replace(law=j.asarray(law, j.int32))
    if source_tables is not None:
        valid, logp, p1, count = law_source_tables(source_tables, source=source, prior=prior)
        tables = tables._replace(law_valid=j.asarray(valid), law_logp=j.asarray(logp), law_p1=j.asarray(p1),
                                 law_count=j.asarray(count))
    return tables


_LAW_PRIORS = {}


def register_law_prior(source_hash, prior):
    """The law prior (species key -> source-order Fractions) of a literal test source: K1 covers only the pinned source,
    and compiling the law over any other source refuses unless its prior is registered here."""
    _LAW_PRIORS[source_hash] = prior
    return prior


def law_source_tables(source_tables, *, source=None, prior=None):
    """(valid [S,2] uint32, LOGP [S,64] int32, P1 lanes [S,64] float32, valid count [S] int32) on the compiled source's
    species axis, from the hash-pinned K1 prior of the bound Gen3RandbatSource (set_posterior_tables.k1_prior). `prior`
    (species key -> source-order Fractions) replaces K1 only for a literal test source, which K1 does not cover."""
    from pokezero import set_posterior_law as LAW, set_posterior_tables as T
    from pokezero.randbat import canonical_gen3_randbat_species_id
    from .declared_device_source import declared, refuse_prior_override, require_compiled
    name = declared(source_tables.source_hash)
    if name is not None:   # a declared source: its lineage's K1 prior, laid on its lineage's own variant rows
        if prior is not None or source_tables.source_hash in _LAW_PRIORS:
            refuse_prior_override(name, context='device law tables')
        require_compiled(source_tables, name, context='device law tables')
    if prior is None:
        prior = _LAW_PRIORS.get(source_tables.source_hash)
    if prior is None:
        from .device_set_posterior import bound_source
        prior = T.k1_prior(bound_source(source_tables.source_hash, source))
    rows = len(source_tables.species_names)
    valid = np.zeros((rows, 2), np.uint32); logp = np.zeros((rows, 64), np.int32)
    p1 = np.zeros((rows, 64), np.float32); count = np.zeros(rows, np.int32)
    for sid, name in enumerate(source_tables.species_names):
        if not sid:continue
        row = prior[canonical_gen3_randbat_species_id(name)]
        if len(row) != len(source_tables.variants[sid]):raise ValueError('K1 prior row and source variants differ')
        for v, (p, q) in enumerate(zip(row, LAW.logp_row(row))):
            if p > 0:
                valid[sid, v // 32] |= np.uint32(1 << (v % 32)); logp[sid, v] = q
        p1[sid, :len(row)] = LAW.p1_lanes(row); count[sid] = LAW.valid_count(row)
    return valid, logp, p1, count


def law_weights(selected, score, uniform):
    """The law's lane routine on the device ([...,64] bool support, [...,64] int32 score = LOGP + loglik, [...] bool
    ladder fallback): d = max(score - top, -FLOOR) over the support (exact int32), exp(float32(d) / Q) in float32 (Q is a
    power of two, so the division is exact), normalised by the float32 sum; on a fallback 1 / |support|. Lanes outside the
    support are exactly 0 and every support lane is > 0 (the floor). Within a few float32 ulps of set_posterior_law.weights
    (XLA's exp and sum order)."""
    from pokezero import set_posterior_law as LAW
    floor = j.int32(LAW.FLOOR)
    top = j.max(j.where(selected, score, j.iinfo(j.int32).min), axis=-1, keepdims=True)
    d = j.maximum(j.where(selected, score - top, -floor), -floor)
    e = j.where(selected, j.exp(d.astype(j.float32) / j.float32(LAW.Q)), j.float32(0))
    weights = e / j.maximum(j.sum(e, axis=-1, keepdims=True), j.finfo(j.float32).tiny)
    size = j.sum(selected, axis=-1, keepdims=True).astype(j.float32)
    flat = j.where(selected, j.float32(1) / j.maximum(size, 1), j.float32(0))
    return j.where(uniform[..., None], flat, weights).astype(j.float32)


def nonproc_item_ids(items):
    """[Lum, Salac, Petaya, Liechi] engine item IDs (0 when absent); a missing pinch berry repeats a present one."""
    found = {normalize_id(n): i for i, n in enumerate(items) if i}
    lum = found.get('lumberry', 0); pinch = [found.get(n, 0) for n in ('salacberry', 'petayaberry', 'liechiberry')]
    present = [x for x in pinch if x]
    return np.asarray([lum] + [x or (present[0] if present else 0) for x in pinch], np.int32)


def _take(table, ids):return table[j.clip(ids, 0, table.shape[0] - 1)]


def _optional(view, name, default):
    value = getattr(view, name, None)
    return default if value is None else value


class Result(NamedTuple):
    numeric: object
    categorical: object
    weights: object
    effective: object
    count: object
    uncertainty: object
    reason: object
    pin_conflict: object
    certain_ability: object
    error: object
    # Under the law (Tables.law with its K1 lane tables): lanes 64-127 (the P1 float32 lanes of the slot's species) and
    # lane 128's valid count, on visible slots; None when the law is off.
    law_prior: object = None
    law_count: object = None


def project(view, tables):
    """Original source fallback, lexical buckets and exact revealed PP use."""
    species = view.species; b = species.shape[0]
    source_id = _take(tables.source_species, species)
    pool = _take(tables.species_initial_mask, species)
    hard = _optional(view, 'belief_mask', pool)
    if hard.shape != (b, 6, 2) or hard.dtype != j.uint32:
        raise ValueError('public hard mask requires Bx6x2 uint32')
    malformed = j.any((hard & ~pool) != 0, axis=(1, 2))
    hard = hard & pool
    known = j.any(pool != 0, axis=-1)
    inconsistent = known & ~j.any(hard != 0, axis=-1)
    base = j.where(inconsistent[..., None], pool, hard)
    pin = _optional(view, 'belief_pin', pool)
    pin_active = _optional(view, 'belief_pin_active', j.zeros((b, 6), bool))
    if pin.shape != (b, 6, 2) or pin.dtype != j.uint32 or pin_active.shape != (b, 6) or pin_active.dtype != j.bool_:
        raise ValueError('public pin requires Bx6x2 uint32 and Bx6 bool activity')
    enabled=tables.standing_pins_enabled
    if enabled.shape!=() or enabled.dtype!=j.bool_:raise ValueError('resolved standing-pin capability requires scalar bool')
    # The actual frozen B2/champion catalog rejects a true provenance mask.
    # Optional pin transport is not permission to enable either Tier2 producer.
    # Keep its typed/namespace checks, but disabled pins cannot change any view.
    pin_active=pin_active&enabled
    malformed |= j.any((pin & ~pool) != 0, axis=(1, 2))
    pin = pin & pool
    intersection = base & pin
    conflict = known & ~inconsistent & pin_active & ~j.any(intersection != 0, axis=-1)
    effective = j.where((known & ~inconsistent & pin_active & ~conflict)[..., None], intersection, base)
    law = tables.law
    if law is not None:
        # The shared set-posterior law's support ladder (set_posterior_law; PREREG v2 1.1): hard (law 3 adds the fold's
        # H5 / H3b exclusions, law_hard) restricted to valid (P1 > 0), then to the fold's evidence bits (law 3); a
        # contradiction (the fold restarts it eagerly) falls back to hard and valid; a hard support with no valid variant
        # is never-generated (the hard support, uniform, conflict); an empty hard support is the pool (uniform). Pins
        # are not read (narrowing is exclusive with the law).
        if tables.law_valid is None:raise ValueError('set_posterior_law lanes need the K1 law tables (enable_law with source_tables)')
        law3 = law == 3
        has = lambda m:j.any(m != 0, axis=-1)
        law_hard = hard & j.where(law3, _optional(view, 'law_hard', pool), pool)
        valid_hard = law_hard & _take(tables.law_valid, source_id)
        supported = valid_hard & j.where(law3, _optional(view, 'law_evid', pool), pool)
        never = known & ~has(valid_hard) & has(law_hard)
        inconsistent = known & ~has(law_hard)
        contradiction = known & has(valid_hard) & ~has(supported)
        effective = j.where(inconsistent[..., None], pool, j.where(never[..., None], law_hard,
            j.where(has(supported)[..., None], supported, valid_hard)))
        sticky = _optional(view, 'law_conflict', j.zeros((b, 6), bool))
        conflict = known & ((law3 & sticky) | never | contradiction)
        inconsistent = inconsistent | never
    maximum = tables.variant_valid.shape[-1]
    selected = original._bits(effective, maximum)
    count = j.sum(selected, axis=-1).astype(j.int32)
    total = j.sum(jax.lax.population_count(pool), axis=-1)
    uncertainty = j.where(known & ~inconsistent, en.ratio(count, total, limit=64), 1).astype(j.float32)
    reason = j.where(~known, 1, j.where(inconsistent, 2, 0)).astype(j.int32)
    ability = _take(tables.variant_ability, source_id)
    item = _take(tables.variant_item, source_id)
    moves = _take(tables.variant_move, source_id).reshape(b, 6, -1)
    length = moves.shape[-1]
    # The candidate-move ranking base: hard (the pool when inconsistent); under the law its support, as B2 and the
    # Python writer rank the law's surviving variants.
    base_selected = selected if law is not None else original._bits(j.where(inconsistent[..., None], effective, hard), maximum)
    ability_first = original._first_occurrences(ability, selected, tables.ability_category.shape[0])
    item_first = original._first_occurrences(item, selected, tables.item_category.shape[0])
    possible_first = original._first_occurrences(moves, j.repeat(selected, 4, axis=-1), tables.move_category.shape[0])
    base_first = original._first_occurrences(moves, j.repeat(base_selected, 4, axis=-1), tables.move_category.shape[0])
    possible_move = possible_first < length
    possible_ability = ability_first < maximum; possible_item = item_first < maximum
    known_ability = _take(tables.engine_ability, view.ability)
    known_item = _take(tables.engine_item, view.item)
    revealed_engine = _optional(view, 'revealed_moves', j.zeros((b, 6, 4), j.int32))
    used = _optional(view, 'move_pp_used', j.zeros_like(revealed_engine))
    malformed |= j.any((revealed_engine < 0) | (revealed_engine >= tables.engine_move.shape[0]) | (used < 0), axis=(1, 2))
    revealed = _take(tables.engine_move, revealed_engine)
    ability_mask = j.where((known_ability > 0)[..., None], j.arange(tables.ability_category.shape[0]) == known_ability[..., None], possible_ability)
    item_mask = j.where((known_item > 0)[..., None], j.arange(tables.item_category.shape[0]) == known_item[..., None], possible_item)
    revealed_first = original._first_occurrences(revealed, revealed > 0, tables.move_category.shape[0])
    revealed_mask = revealed_first < revealed.shape[-1]
    revealed_count = j.sum(revealed > 0, axis=-1)
    candidates = possible_move & ~revealed_mask
    rank = j.argsort(j.argsort(j.where(candidates, base_first, length), axis=-1, stable=True), axis=-1, stable=True)
    extra = candidates & (rank < j.maximum(0, 16 - revealed_count)[..., None])
    move_buckets = original._buckets(revealed_mask | extra, 16)
    ability_buckets = original._buckets(ability_mask, 2); item_buckets = original._buckets(item_mask, 6)
    matches = (revealed[..., None, :] == move_buckets[..., :, None]) & (revealed[..., None, :] > 0)
    seen = j.any(matches, axis=-1) & (move_buckets > 0)
    uses = j.sum(j.where(matches, j.maximum(0, used[..., None, :]), 0), axis=-1)
    max_pp = _take(tables.max_pp, move_buckets)
    fractions = j.where(seen & (max_pp > 0), en.ratio(j.maximum(0, max_pp - uses), max_pp, limit=64), 0)
    removed = _optional(view, 'item_removed', j.zeros((b, 6), bool))
    core = j.stack((revealed_count, count, uncertainty, ability_mask.sum(-1), item_mask.sum(-1),
        possible_move.sum(-1), known_ability > 0, (known_item > 0) & ~removed), axis=-1).astype(j.float32)
    values = j.concatenate((core, fractions, seen.astype(j.float32)), axis=-1)
    cats = j.concatenate((tables.ability_category[ability_buckets], tables.item_category[item_buckets], tables.move_category[move_buckets]), axis=-1)
    visible = view.present[..., None]
    numeric = j.zeros((b, 6, 132), j.float32).at[..., j.asarray(original.NUMERIC_COLUMNS)].set(j.where(visible, values, 0))
    categorical = j.zeros((b, 6, 41), j.int32).at[..., j.asarray(original.CATEGORY_COLUMNS)].set(j.where(visible, cats, 0))
    weights = en.ratio(selected.astype(j.int32), count[..., None], limit=64)
    weights = j.pad(weights, ((0, 0), (0, 0), (0, 64 - maximum)))
    law_prior = law_count = None
    if law is not None:
        selected64 = j.pad(selected, ((0, 0), (0, 0), (0, 64 - maximum)))
        loglik = j.where(law == 3, _optional(view, 'law_loglik', j.zeros((b, 6, 64), j.int32)), 0)
        if loglik.shape != (b, 6, 64) or loglik.dtype != j.int32:raise ValueError('law loglik requires Bx6x64 int32')
        weights = law_weights(selected64, _take(tables.law_logp, source_id) + loglik, inconsistent)
        law_prior = j.where(view.present[..., None] & known[..., None], _take(tables.law_p1, source_id), 0)
        law_count = j.where(view.present & known, _take(tables.law_count, source_id), 0)
    supplied=getattr(view,'set_posterior_weights',None)
    if law is None and supplied is not None:
        if supplied.shape!=(b,6,64)or supplied.dtype!=j.float32:raise ValueError('source-ordered posterior weights required')
        selected64=j.pad(selected,((0,0),(0,0),(0,64-maximum)))
        weighted=j.where(selected64,supplied,0)
        total=weighted.sum(-1,keepdims=True)
        bad=j.any(~j.isfinite(supplied)|(supplied<0),axis=-1)|(total[...,0]<=0)
        use_supplied=enabled&view.present&j.any(supplied!=0,axis=-1)
        malformed|=j.any(use_supplied&bad,axis=-1)
        weights=j.where(use_supplied[...,None],weighted/j.maximum(total,j.finfo(j.float32).tiny),weights)
    semantic_count = possible_ability.sum(axis=-1)
    certain = j.where(known_ability > 0, known_ability, j.where(semantic_count == 1, j.argmax(possible_ability, axis=-1), 0))
    return Result(numeric, categorical, j.where(visible, weights, 0), effective, count, uncertainty,
        reason, conflict, certain, malformed, law_prior, law_count)


def expected_stats(view, result, tables, *, own_species=None, own_stats=None):
    """The same original baseline/spread bounds, never true opponent stats."""
    species = view.species; b = species.shape[0]; sid = _take(tables.source_species, species)
    level = j.clip(view.level, 1, 100)
    selected = original._bits(result.effective, tables.variant_valid.shape[-1])
    status = tables.spread_status[j.clip(sid, 0, tables.spreads.shape[0] - 1), level]
    maximum = selected.shape[-1]
    first = j.min(j.where(selected & (status != 1), j.arange(maximum), maximum), axis=-1)
    first_status = j.take_along_axis(j.pad(status, ((0, 0), (0, 0), (0, 1)), constant_values=1), first[..., None], axis=-1)[..., 0]
    use = (result.count > 0) & (first == maximum)
    spread = tables.spreads[sid, level].astype(j.int32)
    low = j.min(j.where(selected[..., None], spread, 65535), axis=-2)
    high = j.max(j.where(selected[..., None], spread, 0), axis=-2)
    base = _take(tables.base_stats, species).astype(j.int32)
    baseline = ((2 * base + 31 + 85 // 4) * level[..., None]) // 100 + 5
    baseline = baseline.at[..., 0].set(((2 * base[..., 0] + 31 + 85 // 4) * level) // 100 + level + 10)
    hp, atk = baseline[..., 0], baseline[..., 1]
    values = j.stack((hp, j.where(use, low[..., 0], hp), j.where(use, high[..., 0], hp),
        atk, j.where(use, low[..., 1], atk), j.where(use, high[..., 1], atk),
        *(j.where(base[..., n] > 0, j.where(use, high[..., n], baseline[..., n]), 0) for n in range(2, 6))), axis=-1)
    values = values.at[..., :6].set(j.where(((base[..., 0] > 0) & (base[..., 1] > 0))[..., None], values[..., :6], 0))
    values = j.where(_take(tables.info_present, species)[..., None], values, 0)
    transformed = _optional(view, 'transformed', j.zeros((b, 6), bool))
    copied = j.zeros_like(values)
    if own_species is not None and own_stats is not None:
        donor = _optional(view, 'transform_species', j.zeros((b, 6), j.int32))
        match = (donor[..., None] == own_species[:, None]) & (own_species[:, None] > 0)
        at = j.max(j.where(match, j.arange(6), -1), axis=-1)
        stats = own_stats[j.arange(b)[:, None], j.clip(at, 0, 5)]
        hp_base = _take(tables.exact_hp, species).astype(j.int32)
        trans_hp = j.where(hp_base > 0, ((2 * hp_base + 31 + 85 // 4) * level) // 100 + level + 10, 0)
        copied = j.stack((trans_hp, trans_hp, trans_hp, stats[..., 1], stats[..., 1], stats[..., 1],
            *(stats[..., n] for n in range(2, 6))), axis=-1)
        copied = j.where((at >= 0)[..., None], copied, 0)
    values = en.normalized(j.where(transformed[..., None], copied, values), 714)
    return j.where(view.present[..., None], values, 0).astype(j.float32), j.any(view.present & ~transformed & (first_status == 2), axis=-1)
