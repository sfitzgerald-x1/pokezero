"""What W's constructor PRODUCED, by content hash (w_constructed in run.json).

A later head carries the W leg forward only if every digest here is equal on the same checkout; otherwise W re-runs
on the stored D rows. Every name is present on every run, as a sha256 or null (null: the part does not exist for
this run, e.g. no set-posterior law; a part that exists but could not be hashed is null WITH an entry in `errors`).

Names (fixed):
  reader_tables       engine_device_observation.compile_tables output (incl. the belief tables)
  catalog             v4_encoder.compile_encoder output, every field (catalog_parts: per field)
  adapter             v5_observation.compile_adapter output (model config and tables)
  hostfold_law        what the host fold (set_posterior_law_fold.HostFold) is built from: the law, the prior rows
                      (the witness literal prior, else the hash-pinned K1 prior of the bound source), its prior and law
                      shas, the simulator revision and the bound source hash; null when the law is off
  tail                the constants append_law_device reads (the adapter's tables)
  vocabulary_rows     the category vocabulary's index rows (tokens, and the extension when non-empty)
  vocabulary_aliases  its aliases
  lineage_label       the set-source lineage the run declares (recipe name, pin, source hash, source binding)
  pressure_species    own_moves.pressure_species(catalog.source), sorted
Plus: total (digest of the nine), vocabulary_sha256 / vocabulary_aliases_sha256 (a2_digest's lineage-definition
identities), vocabulary_binding {verdict, binding_sha256, lineage_binding_sha256} (the verdict is prepare_readers'
own, readers.constructors['vocabulary_binding'], never a second check), vocabulary_verified, the plain lineage label,
hostfold_prior {prior_sha256, origin, equals_ruling, equals_lineage} (law-3 validity: the fold's prior is the lineage
prior 50831535...), and schema_sha256 (the leaf schema itself goes to its own file; see split_schema).
"""
import time

from . import a2_digest as D

SCHEMA = 'pokezero.a2.w_constructed.v1'
# The lineage K1 prior (set_source's registered sets-24c80eef k1_prior_sha256): law-3 results are valid only where the
# host fold's prior hashes to this.
RULING_K1_PRIOR_SHA256 = '50831535aea4028b7323da4fe8c2de1e3d4b795f30b9a434e70ac3763a05183a'
NAMES = ('reader_tables', 'catalog', 'adapter', 'hostfold_law', 'tail', 'vocabulary_rows', 'vocabulary_aliases',
         'lineage_label', 'pressure_species')


def _lineage(readers):
    from pokezero import set_source as SS
    name = (readers.recipe or {}).get('set_source')
    if name is None:
        return None
    try:
        return SS.lineage(name)
    except Exception:          # a witness or development recipe naming no registered pin
        return None


def _hostfold(readers):
    catalog = readers.catalog
    law = getattr(catalog.masks, 'set_posterior_law', None)
    if law is None:
        return None
    from pokezero import set_posterior_law as LAW
    if readers.law_prior is not None:
        prior, origin = readers.law_prior, 'witness_literal'
    else:
        from pokezero.recorded_encoder_runner import _k1_prior
        from .device_set_posterior import bound_source
        prior, origin = _k1_prior(bound_source(catalog.source.source_hash)), 'k1'
    prior_sha = LAW.prior_sha256(prior)
    return dict(law=law, prior_origin=origin, prior={k: tuple(v) for k, v in prior.items()}, prior_sha256=prior_sha,
                law_sha256=LAW.law_sha256(law=law, prior_sha256=prior_sha, source_binding=catalog.source.source_hash),
                simulator_revision=(readers.metadata or {}).get('source_commit_label'),
                source_hash=catalog.source.source_hash)


def _parts(readers):
    """name -> zero-argument function giving the value to hash (None = the part does not exist on this run)."""
    catalog, vocabulary = readers.catalog, readers.catalog.vocabulary

    def rows():
        extension = tuple(getattr(vocabulary, 'extension', ()) or ())
        return dict(tokens=tuple(vocabulary.tokens), extension=extension or None)

    def lineage_label():
        lineage = _lineage(readers)
        return dict(set_source=(readers.recipe or {}).get('set_source'),
                    pin=getattr(lineage, 'pin', None), lineage=getattr(lineage, 'lineage', None),
                    source_hash=catalog.source.source_hash, source_binding=readers.source_binding)

    def pressure():
        from pokezero.own_moves import pressure_species
        return tuple(sorted(pressure_species(catalog.source)))

    return dict(
        reader_tables=lambda: D.lower(readers.tables),
        catalog=lambda: D.lower(catalog),
        adapter=lambda: D.lower(readers.adapter),
        hostfold_law=lambda: _hostfold(readers),
        tail=lambda: D.lower(readers.adapter.tables),
        vocabulary_rows=rows,
        vocabulary_aliases=lambda: dict(vocabulary.aliases),
        lineage_label=lineage_label,
        pressure_species=pressure)


def _hash(name, build, errors, schemas, seconds):
    start = time.perf_counter()
    try:
        value = build()
        if value is None:
            schemas[name] = None
            return None
        schemas[name] = D.schema(name, value)['leaves']
        return D.digest(name, value)
    except Exception as error:
        errors[name] = f'{type(error).__name__}: {error}'[:500]
        return None
    finally:
        seconds[name] = round(time.perf_counter() - start, 3)


def w_constructed(readers):
    """The fixed w_constructed record for one Readers (see the module doc). Never raises for a part: a part that
    cannot be hashed is null and named in `errors`."""
    errors, schemas, seconds = {}, {}, {}
    out = dict(schema=SCHEMA, format=D.FORMAT)
    parts = _parts(readers)
    digests = {name: _hash(name, parts[name], errors, schemas, seconds) for name in NAMES}
    out.update(digests)
    out['total'] = D.digest('w_constructed', digests)
    # catalog per field, so a moved catalog digest names the field that moved
    catalog_parts = {}
    import dataclasses
    for field in dataclasses.fields(readers.catalog):
        catalog_parts[field.name] = _hash(f'catalog.{field.name}',
                                          lambda f=field.name: D.lower(getattr(readers.catalog, f)), errors, {}, {})
    out['catalog_parts'] = catalog_parts
    vocabulary = readers.catalog.vocabulary
    lineage = _lineage(readers)
    # prepare_readers' own check (real-source runs only): {'binding', 'registered', 'verified'}; a mismatch refused
    # there (REFUSE_VOCABULARY_BINDING), so a record that reaches here unverified names that verdict.
    checked = (readers.constructors or {}).get('vocabulary_binding')
    verdict = None
    if isinstance(checked, dict):
        verdict = 'ok' if checked.get('verified') is True else 'REFUSE_VOCABULARY_BINDING'
    lineage_rows = getattr(lineage, 'category_vocabulary_sha256', None)
    out['vocabulary_sha256'] = D.vocabulary_sha256(vocabulary)
    out['vocabulary_aliases_sha256'] = D.vocabulary_aliases_sha256(vocabulary)
    out['vocabulary_binding'] = dict(
        verdict=verdict, binding_sha256=D.vocabulary_binding(vocabulary),
        lineage_binding_sha256=(checked or {}).get('registered') if isinstance(checked, dict)
        else getattr(lineage, 'category_vocabulary_binding', None))
    out['vocabulary_verified'] = bool(verdict == 'ok' and lineage_rows is not None
                                      and out['vocabulary_sha256'] == lineage_rows
                                      and out['vocabulary_binding']['binding_sha256']
                                      == out['vocabulary_binding']['lineage_binding_sha256'])
    out['lineage_label_text'] = getattr(lineage, 'pin', None)
    # Law-3 results count only where the host fold's prior is the lineage prior (the ruling's sha).
    try:
        fold = _hostfold(readers)
    except Exception as error:
        fold = None
        errors.setdefault('hostfold_law', f'{type(error).__name__}: {error}'[:500])
    prior_sha = None if fold is None else fold['prior_sha256']
    out['hostfold_prior'] = dict(
        prior_sha256=prior_sha, origin=None if fold is None else fold['prior_origin'],
        ruling_sha256=RULING_K1_PRIOR_SHA256, equals_ruling=prior_sha == RULING_K1_PRIOR_SHA256,
        lineage_sha256=getattr(lineage, 'k1_prior_sha256', None),
        equals_lineage=prior_sha is not None and prior_sha == getattr(lineage, 'k1_prior_sha256', None))
    out['errors'] = errors
    out['seconds'] = seconds
    out['schema_doc'] = dict(schema=SCHEMA, format=D.FORMAT, leaves=schemas)
    out['schema_sha256'] = D.json_digest(out['schema_doc'])
    return out


def split_schema(record):
    """(record without the leaf schema, the schema document) for writing run.json and its schema file apart."""
    record = dict(record)
    return record, record.pop('schema_doc')
