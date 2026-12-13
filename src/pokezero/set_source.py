"""Declared set sources for v5 runs: one optional key, absent = the default (``pinned``) source of today.

A v5 run may declare its Gen 3 random-battle set source as a registered search-table pin (``search_tables``), for
example ``sets-24c80eef``. Every model-input table is then built from that one source: the randbat source (the belief
lanes, the device belief and damage-evidence tables), the K1 prior and class tables, the category vocabulary and the
label vocabulary. Dex data and battle mechanics stay on the engine's own pinned build: the vocabulary's dex facts and
the calculator read the mechanics checkout.

Each declarable pin has one frozen ``SetSourceLineage`` here: the identities of everything built from it, recorded
before any checkpoint trains on it. A reader rebuilds each table from the pin's verified checkout and compares it with
the record; nothing is taken from a file on trust. ``pinned`` has no entry and cannot be declared: absent means it.

Every document that records the declaration (the run plan's manifest, the runtime document, the actor contract's
identity, the trainer checkpoint's and the actor archive's metadata) writes ``set_source`` and ``set_source_sha256``
only when a pin is declared, so an undeclared run's bytes, hashes and compiled programs are those of today
(the pattern of ``posterior_law_flag``).

Relation to the set-list version registry (#2085, ``set_versions``): a declared pin is that registry's rule-port entry
at the pin's commit, bound by the same payload hash (``source_payload_sha256``, copied from #2085's
``src/pokezero/set_versions.py`` until it merges). A lineage built here and one built from that registry's
exact-enumeration list at the same commit are different lineages: no checkpoint crosses between them.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

KEY = 'set_source'
SHA_KEY = 'set_source_sha256'
DEFAULT = 'pinned'
# The category vocabulary recipe of every lineage: the champion's (base rows, the v4 feature pack, 16 spare rows).
VOCABULARY_RECIPE = MappingProxyType(dict(oov_buckets=16, include_feature_pack_v4=True))


class SetSourceError(ValueError):
    """Every refusal of this module."""


def _refuse(message: str) -> SetSourceError:
    return SetSourceError(message)


def _sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class SetSourceLineage:
    """The frozen identities of everything a declared pin builds (recorded once, before any checkpoint trains)."""
    lineage: str
    pin: str
    pin_sha256: str
    source_hash: str
    source_rows_sha256: str
    source_payload_sha256: str
    k1_prior_sha256: str
    k1_tables_sha256: str
    category_vocabulary_sha256: str        # live_protocol_actor._vocab_sha: the tokens
    category_vocabulary_binding: str       # v5_phasec.category_binding: tokens, spare rows and aliases
    category_vocab_size: int
    label_vocabulary_sha256: str

    def identity(self) -> dict[str, Any]:
        return dict(dataclasses.asdict(self), vocabulary_recipe=dict(VOCABULARY_RECIPE))

    @property
    def sha256(self) -> str:
        return _sha(self.identity())


LINEAGES: Mapping[str, SetSourceLineage] = MappingProxyType({
    # Recorded 13 December 2026 from a fresh build of both checkouts (24c80eef for the set list, the default pin for the
    # mechanics dex); the category vocabulary and the K1 class tables were measured twice, by two separate code paths.
    'sets-24c80eef': SetSourceLineage(
        lineage='randbat-24c80eef-1', pin='sets-24c80eef',
        pin_sha256='67c4578deb682c708afa5e95975a766d2e57594c6c8bb203d7c122be3af10321',
        source_hash='c77b19b6990ed2e5',
        source_rows_sha256='b0149a82118d14cefd5f0d6635b7bf994302efd82773a7f7f10347793c68781c',
        source_payload_sha256='1e84efa24e93c7c1635eaf73805ad194ecb21dd419be197df6942987c3719633',
        k1_prior_sha256='50831535aea4028b7323da4fe8c2de1e3d4b795f30b9a434e70ac3763a05183a',
        k1_tables_sha256='ab16846c8328d76aedaa1f13e34b2932ec4234e9fbc9ef9d0772fb88a96fc8ea',
        category_vocabulary_sha256='0c91474a53d5e5dfa8c2fcd9591ec920ca9b4390cf9c7729a457fa23b604c1f3',
        category_vocabulary_binding='d3eac3f21516f4ad6b860a0bff341e0eab3009c60a292bb40bfd65ab1cebcf91',
        category_vocab_size=917,
        label_vocabulary_sha256='b655b3972b2c35b4f6c9d56e2c408f9f425a46f7f89396dfe04392f441043730'),
})


def describe(name: str | None) -> str:
    """The name a refusal prints for a declaration: the pin, or the default."""
    return DEFAULT if name is None else name


def lineage(name: Any) -> SetSourceLineage:
    """The registered lineage of a declarable pin. ``pinned`` is refused: absent means it."""
    if name == DEFAULT:
        raise _refuse(f"set source: '{DEFAULT}' is never declared; an absent set_source means it")
    if type(name) is not str or name not in LINEAGES:
        raise _refuse(f'set source: no declarable lineage for {name!r} (declarable: {sorted(LINEAGES)})')
    return LINEAGES[name]


def check(value: Any, *, context: str = KEY) -> str | None:
    """``value`` as declared: None (the default) or a declarable pin name."""
    if value is None:
        return None
    try:
        lineage(value)
    except SetSourceError as error:
        raise _refuse(f'{context}: {error}') from None
    return value


def run_declaration(name: Any) -> tuple[str | None, str | None]:
    """(name, lineage sha256) for a declared pin; (None, None) when undeclared."""
    name = check(name)
    return (None, None) if name is None else (name, LINEAGES[name].sha256)


def write_declaration(document: dict, name: Any) -> dict:
    """``document`` with both keys added only when a pin is declared (in place; returned for chaining)."""
    name, digest = run_declaration(name)
    if name is not None:
        document[KEY] = name
        document[SHA_KEY] = digest
    return document


def read_declaration(document: Mapping, *, context: str = KEY) -> tuple[str | None, str | None]:
    """(name, sha256) a document records: both absent -> (None, None). A present name needs its digest, the digest must
    be the registered lineage's, and a digest without a name is refused."""
    if KEY not in document:
        if SHA_KEY in document:
            raise _refuse(f'{context}: a recorded {SHA_KEY} needs its {KEY}')
        return None, None
    name = check(document[KEY], context=context)
    if name is None:
        raise _refuse(f'{context}: a recorded {KEY} key must carry a pin name (absent = {DEFAULT})')
    if document.get(SHA_KEY) != LINEAGES[name].sha256:
        raise _refuse(f"{context}: set source '{name}' is recorded with a lineage digest other than the registered one")
    return name, document[SHA_KEY]


def require_equal(recorded: str | None, expected: str | None, *, context: str) -> None:
    """Refuse a consumer whose set source differs from the producer's, naming both (absent on both sides is equal)."""
    if check(recorded, context=context) != check(expected, context=context):
        raise _refuse(f"{context}: built on set source '{describe(recorded)}', but this consumer is built on "
                      f"'{describe(expected)}'")


# ---------------------------------------------------------------------------------------------------- source payload
# Copied verbatim from #2085 (src/pokezero/set_versions.py, S1 r3: source_payload and source_payload_sha256) so that
# its rule-port entry at a pin's commit and the lineage here record the same digest. Replace with an import when #2085
# merges.

_CHECKOUT_FIELDS = ('showdown_root', 'sets_path', 'generator_path')


def _plain(value: Any) -> Any:
    """A JSON value of every field of a dataclass value, recursively (mappings by key, sequences in order)."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: _plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def source_payload(source: Any) -> dict[str, Any]:
    """Everything a port source returns except where its checkout lies: every field of its metadata but the three
    checkout paths, every species universe in source order (all its fields: species, level and each variant's fields),
    the resolved move metadata and the resolved species metadata (types, base stats, gender)."""
    plain = _plain(source)
    if set(plain) != {'metadata', 'universes', 'move_metadata', 'species_metadata'}:
        raise _refuse(f'a port source has other fields than this binding knows: {sorted(plain)}')
    plain['metadata'] = {key: item for key, item in plain['metadata'].items() if key not in _CHECKOUT_FIELDS}
    plain['universes'] = [[key, plain['universes'][key]] for key in source.universes]
    return plain


def source_payload_sha256(source: Any) -> str:
    """The sha256 of ``source_payload`` (canonical JSON): the ``payload_sha256`` a port entry records."""
    return _sha(source_payload(source))


# ----------------------------------------------------------------------------------------------------------- builders

def load_source(name: Any, set_source_root: Any):
    """The pin's randbat source from its checkout, verified four ways by ``search_tables.load_source`` and loaded FRESH:
    the shared on-disk cache trusts any file whose embedded hash matches, so it is never read here."""
    from . import search_tables as ST
    name = lineage(name).pin
    with tempfile.TemporaryDirectory(prefix='set-source-') as cache:
        return ST.load_source(name, set_source_root, cache_dir=cache)


def category_vocabulary(set_source_root: Any, mechanics_root: Any):
    """A lineage's category vocabulary: the set list of the declared checkout, the dex of the mechanics checkout."""
    from .randbat_vocab import gen3_category_vocabulary
    return gen3_category_vocabulary(mechanics_root, sets_root=set_source_root, **VOCABULARY_RECIPE)


def label_vocabulary(source: Any, *, expected_source_hash: str):
    """A lineage's label vocabulary: every move of the source's variants (Hidden Power collapsed) plus Struggle, and the
    source's full variant axis (the recipe of ``s0_transfer_harness.scratch_label_vocabulary``)."""
    from .dex import normalize_id
    from .v5_contract import LabelVocabulary
    moves = {normalize_id(move) for universe in source.universes.values()
             for variant in universe.variants for move in variant.moves}
    moves = {'hiddenpower' if m.startswith('hiddenpower') else m for m in moves}
    return LabelVocabulary.from_public_source(source, move_ids=tuple(sorted(moves | {'struggle'})),
                                             expected_source_hash=expected_source_hash)


def vocabulary_identities(vocabulary: Any) -> tuple[str, str, int]:
    """(tokens sha, full binding, size) of a category vocabulary, by the definitions the actor contract and the run's
    model configuration use."""
    from .category_vocab import category_identity_payload
    from .live_protocol_actor import _vocab_sha
    return _vocab_sha(vocabulary), _sha(category_identity_payload(vocabulary)), vocabulary.size


@dataclass(frozen=True)
class SetSourceTables:
    """Everything a declared run builds from its pin, each part checked against the lineage record."""
    lineage: SetSourceLineage
    world: Any                 # search_tables.WorldTables: pin, source, K1 prior, team model path
    generator_weights: Any     # generator_weights.GeneratorWeights of the pin
    category_vocabulary: Any
    label_vocabulary: Any
    k1_tables: Mapping | None  # set_posterior_tables.build payload, when requested

    @property
    def name(self) -> str:
        return self.lineage.pin

    @property
    def source(self):
        return self.world.source


def measure(pin_name: Any, *, set_source_root: Any, mechanics_root: Any, k1_tables: bool = True) -> tuple[dict, dict]:
    """Build every table of a registered search-table pin from its verified checkout and the mechanics checkout, and
    return (identities, parts): the identities a ``SetSourceLineage`` records (the K1 class tables' only when
    ``k1_tables``) and the built objects. Nothing is compared here; ``load`` compares, and authoring a lineage reads the
    identities of a fresh build (scripts/set_source_tables.py)."""
    from . import search_tables as ST
    from .dex import load_showdown_dex_cached
    from .generator_weights import generator_weights_from_payload
    from .v5_contract import source_variant_census
    pin = ST.search_table_pin(pin_name)
    if pin.name == DEFAULT:
        raise _refuse(f"set source: '{DEFAULT}' is never declared; an absent set_source means it")
    with tempfile.TemporaryDirectory(prefix='set-source-') as cache:
        world = ST.world_tables(pin.name, set_source_root, cache_dir=cache)
    source = world.source
    weights = generator_weights_from_payload(source, ST.pack_payload(pin.name, 'generator_weights'),
                                             ST.PACK[pin.name]['generator_weights'][1],
                                             showdown_commit=pin.showdown_commit, executed_sha256=pin.executed_sha256)
    vocabulary = category_vocabulary(set_source_root, mechanics_root)
    labels = label_vocabulary(source, expected_source_hash=pin.source_hash)
    vocab_sha, binding, size = vocabulary_identities(vocabulary)
    identities = dict(pin=pin.name, pin_sha256=pin.sha256, source_hash=source.metadata.source_hash,
                      source_rows_sha256=source_variant_census(source)['source_rows_sha256'],
                      source_payload_sha256=source_payload_sha256(source), k1_prior_sha256=world.pin.k1_prior_sha256,
                      category_vocabulary_sha256=vocab_sha, category_vocabulary_binding=binding,
                      category_vocab_size=size, label_vocabulary_sha256=labels.sha256)
    parts = dict(world=world, generator_weights=weights, category_vocabulary=vocabulary, label_vocabulary=labels,
                 k1_tables=None)
    if k1_tables:
        from . import set_posterior_tables as T
        tables = T.build(source, load_showdown_dex_cached(mechanics_root), world.k1_prior, table=weights)
        identities['k1_tables_sha256'] = tables['sha256']
        parts['k1_tables'] = MappingProxyType(dict(tables))
    return identities, parts


def load(name: Any, *, set_source_root: Any, mechanics_root: Any, k1_tables: bool = False) -> SetSourceTables:
    """Build every table of a declared pin and compare each with the lineage record; refuse by name on any difference.
    ``k1_tables`` also rebuilds the K1 class tables (the calculator's), with the mechanics dex."""
    record = lineage(name)
    identities, parts = measure(record.pin, set_source_root=set_source_root, mechanics_root=mechanics_root,
                                k1_tables=k1_tables)
    expected = {key: value for key, value in dataclasses.asdict(record).items() if key in identities}
    for key in sorted(expected):
        if identities[key] != expected[key]:
            raise _refuse(f"set source '{record.pin}': the rebuilt {key} is not the registered lineage's")
    return SetSourceTables(record, parts['world'], parts['generator_weights'], parts['category_vocabulary'],
                           parts['label_vocabulary'], parts['k1_tables'])


def vocabulary_document(tables: SetSourceTables) -> dict[str, Any]:
    """The runtime ``category_vocabulary`` document of a declared run (its file is bound by path and sha256 in the
    runtime document): the rows, spare-row count and aliases, the tokens digest, the source hash and the declaration.
    Unlike the champion's document it names no checkpoint: its provenance is the lineage."""
    vocabulary = tables.category_vocabulary
    document = dict(tokens=list(vocabulary.tokens), oov_buckets=vocabulary.oov_buckets, aliases=dict(vocabulary.aliases),
                    category_vocab_sha256=tables.lineage.category_vocabulary_sha256,
                    source_hash=tables.lineage.source_hash)
    return write_declaration(document, tables.name)


# --------------------------------------------------------------------------------------------------------- team banks
# The one manifest field that binds a team bank to the generator that drew it (agreed with the bank owner, 13 December):
# ``set_generator`` and ``set_generator_sha256``. A bank of record and every trainer pool projected from it carry both;
# a declared run refuses a bank or pool whose object or digest is not exactly ``set_generator(name)``. Execution facts
# (Node binary, generator script digest, seed range, the dist tree, the RNG package record) stay in the bank manifest,
# outside the object, so a rerun of the same bank on another machine has the same digest.

BANK_KEY = 'set_generator'
BANK_SHA_KEY = 'set_generator_sha256'
SEED_DOMAIN = 'pokezero-gpu-pool-v1'   # sha256(SEED_DOMAIN + ':' + address) -> four little-endian 16-bit words


def set_generator(name: Any) -> dict[str, str]:
    """The ``set_generator`` object of a bank drawn by a declared pin's own generator, derived from the registry alone:
    the pin and lineage names, the commit, the format, the pin's three table and generator file digests, its executed
    generator build (``search_tables.executed_digest``: every JS/JSON file the Gen 3 generator loads, its dependencies
    included), the seed domain, and the lineage's source payload digest."""
    from . import search_tables as ST
    record = lineage(name)
    pin = ST.search_table_pin(record.pin)
    return dict(set_source=pin.name, lineage=record.lineage, showdown_commit=pin.showdown_commit,
                format='gen3randombattle', sets_json_sha256=pin.sets_sha256, teams_ts_sha256=pin.generator_sha256,
                teams_js_sha256=pin.built_generator_sha256, executed_sha256=pin.executed_sha256, seed_domain=SEED_DOMAIN,
                source_payload_sha256=record.source_payload_sha256)


def set_generator_sha256(value: Mapping) -> str:
    """The digest of a ``set_generator`` object: sha256 of its canonical JSON."""
    return _sha(dict(value))


def check_bank_generator(manifest: Mapping, name: Any, *, context: str = 'team bank') -> None:
    """Refuse a bank manifest or pool header whose generator is not exactly the declared pin's, naming both."""
    expected = set_generator(name)
    record = manifest.get(BANK_KEY) if isinstance(manifest, Mapping) else None
    found = record.get('set_source') if isinstance(record, Mapping) else None
    if (not isinstance(record, Mapping) or dict(record) != expected
            or manifest.get(BANK_SHA_KEY) != set_generator_sha256(expected)):
        raise _refuse(f"{context}: drawn by generator {found!r}, not by the declared set source '{name}''s "
                      f"(set_generator differs from the registered object or its digest)")
