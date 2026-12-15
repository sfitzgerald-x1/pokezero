"""Device admission for a DECLARED set source: the law prior and the compiled source tables that device tables and
constructor labels are built from are bound to the source's lineage record (pokezero.set_source.LINEAGES, looked up by
name), never to the object that was handed in.

Every check is keyed on a declaration. ``declared(source_hash)`` names the registered pin whose lineage has that hash,
and returns None for any other source, whose path does not change. No check alters a value: each one either admits its
input exactly as given or refuses it by name."""
from types import MappingProxyType

from pokezero import set_source as S


def declared(source_hash):
    """The registered pin whose lineage has this source hash, or None. The hash must be exactly a str."""
    return S.name_of_source_hash(source_hash)


def refuse_prior_override(name, *, context):
    """A diagnostic law prior (an explicit prior, or one registered for the hash) under a declared source. The prior a
    declared source encodes is its lineage's K1 prior, read through the checked path (set_posterior_tables.k1_prior),
    and nothing else."""
    raise S.SetSourceError(f"set source '{name}': {context}: a caller-supplied law prior is refused for a declared "
                           "source; the prior it encodes is the lineage's pinned K1 prior, read through the checked path")


def require_source(source, name, *, context):
    """The Gen3RandbatSource resolved for a declared hash must have the lineage's CONTENT, not just its embedded hash:
    the payload digest is recomputed from the source on every call and compared with the lineage record's."""
    from pokezero.randbat import Gen3RandbatSource
    record = S.lineage(name)
    if type(source) is not Gen3RandbatSource:
        raise S.SetSourceError(f"set source '{name}': {context}: the resolved source is a {type(source).__name__}, "
                               'not a Gen3RandbatSource')
    try:
        recomputed = S.source_payload_sha256(source)
    except Exception as error:   # noqa: BLE001 - a source whose content cannot be read is refused
        raise S.SetSourceError(f"set source '{name}': {context}: the resolved source's content cannot be read "
                               f'({type(error).__name__})') from None
    if recomputed != record.source_payload_sha256:
        raise S.SetSourceError(f"set source '{name}': {context}: the resolved source carries the lineage's hash but "
                               "not its content (its recomputed payload digest differs from the lineage record's)")
    return source


def require_prior(prior, name, *, context):
    """A law prior a declared consumer holds (from a cache any in-process writer can reach) must be the lineage's K1
    prior: exactly a dict of exact str keys and tuples of exact Fractions, whose digest (set_posterior_law.prior_sha256)
    is the lineage record's ``k1_prior_sha256``. Checked on every use."""
    from fractions import Fraction
    from pokezero import set_posterior_law as LAW
    record = S.lineage(name)
    if (type(prior) is not dict or any(type(k) is not str or type(row) is not tuple
                                       or any(type(p) is not Fraction for p in row) for k, row in prior.items())):
        raise S.SetSourceError(f"set source '{name}': {context}: the held law prior is not an exact table of Fractions")
    if LAW.prior_sha256(prior) != record.k1_prior_sha256:
        raise S.SetSourceError(f"set source '{name}': {context}: the held law prior is not the lineage's pinned K1 prior")
    return prior


_VARIANT_FIELDS = (('variant_id', str), ('source_set_id', str), ('species', str), ('role', str), ('level', int),
                   ('ability', str), ('item', str))


def _refuse_compiled(name, context, detail):
    return S.SetSourceError(f"set source '{name}': {context}: the compiled source tables {detail}")


def require_compiled(compiled, name, *, context):
    """Compiled source tables (public_belief.SourceTables) under a declared source. Their effective species order,
    species ids and source-order variants must reproduce the lineage's source census (``source_rows_sha256``,
    v5_contract.source_variant_census). The digest is recomputed from the tables' own rows, so a same-hash table with
    a changed, reordered, added or removed variant is refused. Exact types are checked before anything is read or
    compared."""
    from pokezero import v5_contract as contract
    from pokezero.randbat import Gen3RandbatVariant, canonical_gen3_randbat_species_id as canonical
    from . import public_belief
    record = S.lineage(name)
    if type(compiled) is not public_belief.SourceTables:
        raise _refuse_compiled(name, context, f'are a {type(compiled).__name__}, not public_belief.SourceTables')
    source_hash, names, ids, variants = compiled.source_hash, compiled.species_names, compiled.species_ids, compiled.variants
    if type(source_hash) is not str or source_hash != record.source_hash:
        raise _refuse_compiled(name, context, "carry another source hash than the lineage's")
    if (type(names) is not tuple or type(variants) is not tuple or len(names) != len(variants) or len(names) < 2
            or any(type(n) is not str for n in names) or names[0] != ''
            or any(type(rows) is not tuple for rows in variants) or variants[0] != ()):
        raise _refuse_compiled(name, context, 'do not have an exact species axis (a tuple of names, row 0 empty)')
    rows = []
    for species, entries in zip(names[1:], variants[1:]):
        for v in entries:
            if (type(v) is not Gen3RandbatVariant or any(type(getattr(v, f)) is not t for f, t in _VARIANT_FIELDS)
                    or type(v.moves) is not tuple or any(type(m) is not str for m in v.moves)):
                raise _refuse_compiled(name, context, f'hold a variant of {species!r} that is not an exact '
                                       'Gen3RandbatVariant of exact fields')
        rows.append((canonical(species), tuple(v.to_summary() for v in entries)))
    if type(ids) is not MappingProxyType or any(type(k) is not str or type(i) is not int for k, i in ids.items()):
        raise _refuse_compiled(name, context, 'have no exact species id mapping')
    if dict(ids) != {key: i for i, (key, _) in enumerate(rows, 1)}:
        raise _refuse_compiled(name, context, 'map a species to another row than its own')
    digest = contract._sha(dict(source_hash=source_hash, format_id='gen3randombattle', generation=3,
                                source_ordered_variants=tuple(rows)))
    if digest != record.source_rows_sha256:
        raise _refuse_compiled(name, context, "carry the lineage's hash but not its variant rows (their ordered "
                               "variants differ from the lineage's source census)")
    return compiled
