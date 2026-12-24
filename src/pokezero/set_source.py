"""Declared set sources for v5 runs: one optional key, absent = the default (``pinned``) source of today.

A v5 run may declare its Gen 3 random-battle set source as a registered search-table pin (``search_tables``), for
example ``sets-24c80eef``. Every model-input table is then built from that one source: the randbat source (the belief
lanes, the device belief and damage-evidence tables), the K1 prior and class tables, the category vocabulary and the
label vocabulary. Dex data and battle mechanics stay on the engine's own pinned build: the vocabulary's dex facts and
the calculator read the mechanics checkout.

Each declarable pin has one frozen ``SetSourceLineage`` here: an immutable tuple of strings and one int, the identities
of everything built from it, recorded before any checkpoint trains on it. A reader rebuilds each table from the pin's
checkout and compares it with the record; nothing is taken from a file or a cache on trust. ``pinned`` has no entry and
cannot be declared: absent means it.

What "the pin's checkout" means is CONTENT verification, not commit verification: ``search_tables.load_source`` checks
the three table and generator files byte for byte, the executed generator build (every file the Gen 3 generator loads)
and the resulting source hash; it compares the git commit only when the checkout has git metadata. ``load`` is the one
verified entry point: it rebuilds every table and compares each with the record (``measure`` only builds).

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
from typing import Any, Mapping, NamedTuple

KEY = 'set_source'
SHA_KEY = 'set_source_sha256'
DEFAULT = 'pinned'
# March shares the April champion's tokens and model binding. Neither identifies a
# declared source on its own. Keep these defaults independent of the monthly registry.
_DEFAULT_CATEGORY_VOCABULARY_SHA256 = '66627e048ac8a07053599b32398211579ec3216f51a390f74442ebb4c64650e8'
_DEFAULT_CATEGORY_BINDING = '6a4fcb1266edfdcd76372e428989af0f3092ef79dc944d62116fbe3e09198a99'

# The category vocabulary recipe of every lineage: the champion's (base rows, the v4 feature pack, 16 spare rows).
# A tuple of pairs, so nothing can change it in place; dict(VOCABULARY_RECIPE) is the recipe.
VOCABULARY_RECIPE = (('oov_buckets', 16), ('include_feature_pack_v4', True))


class SetSourceError(ValueError):
    """Every refusal of this module."""


def _refuse(message: str) -> SetSourceError:
    return SetSourceError(message)


def _sha(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


class SetSourceLineage(NamedTuple):
    """The frozen identities of everything a declared pin builds (recorded once, before any checkpoint trains). A named
    tuple of primitives: no attribute can be assigned, re-initialising it changes nothing, and it has no ``__dict__``."""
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
        """Every field and the vocabulary recipe. The record is checked first (``_intact``): an over-long, shortened or
        mistyped instance refuses here instead of hashing to a good record's digest or crashing."""
        _require_intact(self)
        return dict(zip(SetSourceLineage._fields, tuple.__iter__(self)), vocabulary_recipe=dict(VOCABULARY_RECIPE))

    # Rule 9b: no method reaches another through ``self`` (a subclass or a foreign receiver could answer instead); each
    # calls the defining class's implementation by name, so its validation always runs.
    @property
    def sha256(self) -> str:
        return _sha(SetSourceLineage.identity(self))

    # Equality and hashing validate first (rule 9; the choice of #2085's SetVersion): both operands must be intact records.
    # A malformed record, or another tuple-derived value, REFUSES (SetSourceError); a value that is not tuple-derived
    # compares unequal. A malformed record therefore never equals, hashes like, or finds the dictionary entry of a good one.
    def __eq__(self, other: Any) -> bool:
        _require_intact(self)
        if type(other) is not SetSourceLineage:
            if any(base is tuple for base in type(other).__mro__):
                raise _refuse('set source: a lineage record is compared only with a lineage record')
            return False
        _require_intact(other)
        return tuple.__eq__(self, other)

    def __ne__(self, other: Any) -> bool:
        return not SetSourceLineage.__eq__(self, other)

    def __hash__(self) -> int:
        _require_intact(self)
        return tuple.__hash__(self)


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
    'sets-1d8968ac': SetSourceLineage(
        lineage='randbat-1d8968ac-1',
        pin='sets-1d8968ac',
        pin_sha256='b28b950d2d89da52e47035b82b2153d6bf1f29f139437ffc05d2b6ee7112f9d2',
        source_hash='1e3baa80793bc383',
        source_rows_sha256='1f0d72e109515172b3d4ca1f81086620ad60a94054033dc1d23eea09a79c6170',
        source_payload_sha256='16ffa62f99a7914f332bdc25a058f184aa5b6aad80cf374a484dfcc18fb4411e',
        k1_prior_sha256='8d75cc1ce61078d2f5c7a9f27c88b9e0a5fae97e1c6b8c43582cc155aae3ddaf',
        k1_tables_sha256='b54769cb8d5578c578247dbd81d8224a35f0a9e492a88fb6bf123b77b55b6f76',
        category_vocabulary_sha256='66627e048ac8a07053599b32398211579ec3216f51a390f74442ebb4c64650e8',
        category_vocabulary_binding='6a4fcb1266edfdcd76372e428989af0f3092ef79dc944d62116fbe3e09198a99',
        category_vocab_size=916,
        label_vocabulary_sha256='69d6acb790b3c9efb2e4093ba6be459ec66b7a86ae25bc2eb36245028aabd3d6'),
    'sets-a83c88b8': SetSourceLineage(
        lineage='randbat-a83c88b8-1',
        pin='sets-a83c88b8',
        pin_sha256='cd61992115197b3a3316b6f0e29f526551b18cd20335772d2c428926c013abd2',
        source_hash='82a3e494660b7298',
        source_rows_sha256='3cb2d30bffc807bda825f884aa81fe93f1d838ee397cc9b5891fdded5b88682b',
        source_payload_sha256='9213fe9bba5000087cd14fcf495574fc1dd656c59bb70bcaa5eae9acf3c0b612',
        k1_prior_sha256='fa59a2b2d521c554a76a7398b1003a5ccab3c4c6bd8877182daab28aa102961f',
        k1_tables_sha256='7baacead7c436f8994faa3e1da50df3e5cb0f99abcba1b983c9d02faad8ddb3a',
        category_vocabulary_sha256='1fa02840e4b6a6482d62d0d3f0a0f7f4f3ffc39bd8cb7c179ff5e54aa025628a',
        category_vocabulary_binding='4f9c9fdf85885f681d879732b75d5a0ba8076d14c84015abd656e722dc81061a',
        category_vocab_size=914,
        label_vocabulary_sha256='f5bb41f76eb41e4d617df5fbfc1d496b18811b23eabc7c1bd13c2b450431e4be'),
    'sets-2079c747': SetSourceLineage(
        lineage='randbat-2079c747-1',
        pin='sets-2079c747',
        pin_sha256='5b2f791c25f35683da4b251c00002ea3780bb10e157fcc1ea9bc3061f43017e1',
        source_hash='e1a733f8b83606e4',
        source_rows_sha256='7615f00992e878e2f2d0ef296c8dc8ad3b31da999e385ebb8c492adee2af2bca',
        source_payload_sha256='b6a2eb3acad955e5af61e507b848a655c032b9dc00cac08b0a668408a210dc58',
        k1_prior_sha256='1a81b85b9011723c24049e75ef224105cd49f8fbee4e669c496d12587e58581a',
        k1_tables_sha256='c10324c5386856b9e95af5bbc46fed417621ddbe668934b0ed9d8cfb4eb485b3',
        category_vocabulary_sha256='1fa02840e4b6a6482d62d0d3f0a0f7f4f3ffc39bd8cb7c179ff5e54aa025628a',
        category_vocabulary_binding='4f9c9fdf85885f681d879732b75d5a0ba8076d14c84015abd656e722dc81061a',
        category_vocab_size=914,
        label_vocabulary_sha256='398ea8db44c915654d13cb58670980586b3592eec156064da511d83e902788cc'),
    'sets-636de89d': SetSourceLineage(
        lineage='randbat-636de89d-1',
        pin='sets-636de89d',
        pin_sha256='6666a4a9e94b505eb9bf98f1064ff996af387dbe19151933021cc5785bdc3b3f',
        source_hash='0468aa2c4262d134',
        source_rows_sha256='d980ec8704dbad11160a0028ce74fb7d66d328fb0104c081658701f0249fb3b0',
        source_payload_sha256='d738566d0672620ff8b522f020c20d02bfcad4649bfa8498aad4b0fed976a043',
        k1_prior_sha256='5827da2a3c30120f7afe237c8ce765c223999625392c1b7986ec21113cb80d4c',
        k1_tables_sha256='5b3ad9597f970689578f982903b062585d661043d146aebdfd7703fe46ce99b5',
        category_vocabulary_sha256='1fa02840e4b6a6482d62d0d3f0a0f7f4f3ffc39bd8cb7c179ff5e54aa025628a',
        category_vocabulary_binding='4f9c9fdf85885f681d879732b75d5a0ba8076d14c84015abd656e722dc81061a',
        category_vocab_size=914,
        label_vocabulary_sha256='bad4f6bd6b554d80d9854450aeb2cceaef86c313a75addd07af38bc31e62d559'),
    'sets-db93869d': SetSourceLineage(
        lineage='randbat-db93869d-1',
        pin='sets-db93869d',
        pin_sha256='87cd84c66255ba2757108d99daf8b46cc37e1a893f91fe32aaf3a78e2d8ef99c',
        source_hash='15a778f9c5aaf72a',
        source_rows_sha256='305a886f3c3e9b73515a9fd4472e1ec0ac4a98a4fa17f8c2ff9a143123e62628',
        source_payload_sha256='9b742eaabaf6f88881a1b0db168b6a258c26d85743c63c0ef856a5a033a7c532',
        k1_prior_sha256='2379451e6ac71b0f7576ae576ed62f1b266d98f0b275f7e6f59746598f4355fe',
        k1_tables_sha256='67111bd25ca6c1c03a277fd5c1682a53bdb98aea8bb1535072822b92a1a64938',
        category_vocabulary_sha256='1fa02840e4b6a6482d62d0d3f0a0f7f4f3ffc39bd8cb7c179ff5e54aa025628a',
        category_vocabulary_binding='4f9c9fdf85885f681d879732b75d5a0ba8076d14c84015abd656e722dc81061a',
        category_vocab_size=914,
        label_vocabulary_sha256='a6d6a4c8363dc527e5fb3847720f8797ffbf7fee2da7803105423466526a2275'),
    'sets-0490edb4': SetSourceLineage(
        lineage='randbat-0490edb4-1',
        pin='sets-0490edb4',
        pin_sha256='4c8ef322a1f0dce2167e9c28216c568b7c9fc193496c4bc6fce8c544a4516972',
        source_hash='efdde3c50e34c647',
        source_rows_sha256='1651ac9c6e1c91b559db283828839abfaf0d03ab110a0d5901c71b886ded5436',
        source_payload_sha256='2e0cda65e1afb695974c6fc465573f8eb0d33e32b3d1c48b066c622d823e3d6c',
        k1_prior_sha256='9b45b103be13755839f4bc7f0f647fbc64f89531569a79aa70b2f34639af70ca',
        k1_tables_sha256='874f5fb888c4e590b0620a3be1177066716dcc0bb8142ccc30d4ae617994a5e1',
        category_vocabulary_sha256='0c91474a53d5e5dfa8c2fcd9591ec920ca9b4390cf9c7729a457fa23b604c1f3',
        category_vocabulary_binding='d3eac3f21516f4ad6b860a0bff341e0eab3009c60a292bb40bfd65ab1cebcf91',
        category_vocab_size=917,
        label_vocabulary_sha256='11d26bd3b49d1889b4e01eba9324b69feea2496f4993db92c11675e043c23046'),
    'sets-c211813a': SetSourceLineage(
        lineage='randbat-c211813a-1',
        pin='sets-c211813a',
        pin_sha256='e17a5e19e36ee9a5ce7f756ecf7bbbf3149f90c3aadf3d2237a8b38996f18033',
        source_hash='26ea75480eda6398',
        source_rows_sha256='a47645c2ef9145339695770ee45276ebd39d0051c9b2bfb81c40ec1c779600fc',
        source_payload_sha256='a92d84cc304c2b4dbda4e967b014c3aa9aa7e30d967f629425b4c2042691dca2',
        k1_prior_sha256='049c7d9b8c75ed32c4958abd9c76d2646e0a99ca56055895dcd2413456b31b23',
        k1_tables_sha256='7ae9d4de16f2903adecb3674dfff1f24fe7ffccc7b8b613d03440850b2bdc8ca',
        category_vocabulary_sha256='0c91474a53d5e5dfa8c2fcd9591ec920ca9b4390cf9c7729a457fa23b604c1f3',
        category_vocabulary_binding='d3eac3f21516f4ad6b860a0bff341e0eab3009c60a292bb40bfd65ab1cebcf91',
        category_vocab_size=917,
        label_vocabulary_sha256='71012cf665edfe9697e7a4f11cad0946e32cd4e5e85bf7ecab7b28099fecc1a4'),
    'sets-51d66c40': SetSourceLineage(
        lineage='randbat-51d66c40-1',
        pin='sets-51d66c40',
        pin_sha256='461c105c161548c166ecaccb60cf9b0c2d7a235534a581ac492be7793927f3d4',
        source_hash='e6120d5dd7942572',
        source_rows_sha256='76a74d577d93ccb7b5b8f471d8c652cf68fec4f36397e434d3ce1efa9dfddc78',
        source_payload_sha256='57b7c6a2dc8106e09c318bff5e512ce8ad484881f89c4b788b64177e4bfab3eb',
        k1_prior_sha256='8dc1bf0de99c3bb7a1317c79a359fd3065b69d8a33600917f5d60b0f9fe46329',
        k1_tables_sha256='41ffdbee497da250539df363e7d192796bfbe6748ef9117a802752712d501419',
        category_vocabulary_sha256='0c91474a53d5e5dfa8c2fcd9591ec920ca9b4390cf9c7729a457fa23b604c1f3',
        category_vocabulary_binding='d3eac3f21516f4ad6b860a0bff341e0eab3009c60a292bb40bfd65ab1cebcf91',
        category_vocab_size=917,
        label_vocabulary_sha256='61afba36da6beb54e2500d3c6ee924258f5361807f5d13786a6eb767cfc068d0'),
})


# The exact type of every record field (bool is not an int here).
FIELD_TYPES = MappingProxyType({name: (int if name == 'category_vocab_size' else str) for name in SetSourceLineage._fields})
# The exact length of every digest field: lowercase hexadecimal of this many characters. The rest are names (non-empty,
# printable ASCII without spaces) and the size (a positive int).
HEX_FIELDS = MappingProxyType({'pin_sha256': 64, 'source_hash': 16, 'source_rows_sha256': 64, 'source_payload_sha256': 64,
                               'k1_prior_sha256': 64, 'k1_tables_sha256': 64, 'category_vocabulary_sha256': 64,
                               'category_vocabulary_binding': 64, 'label_vocabulary_sha256': 64})
NAME_FIELDS = ('lineage', 'pin')


def _mapping(value: Any) -> bool:
    """Exactly a dict or a read-only mapping view, by type identity (never isinstance, never ``type(x) in ...``)."""
    return type(value) is dict or type(value) is MappingProxyType


def _hex(value: Any, length: int) -> bool:
    return type(value) is str and len(value) == length and all(c in '0123456789abcdef' for c in value)


def _name(value: Any) -> bool:
    return type(value) is str and 0 < len(value) <= 128 and value.isascii() and value.isprintable() and ' ' not in value


def _intact(record: Any) -> bool:
    """The validator checklist for an immutable record (WORKER-RULES.md), in order: the exact class (no subclass), the
    exact length BEFORE any field is read (tuple.__new__ can make an exact instance with an extra or a missing element),
    the exact primitive type of every field (bool is not an int; a str-like is not a str), then every field's value:
    each digest lowercase hex of its exact length, each name non-empty printable ASCII, the size positive."""
    if type(record) is not SetSourceLineage or tuple.__len__(record) != len(SetSourceLineage._fields):
        return False
    values = {field: tuple.__getitem__(record, index) for index, field in enumerate(SetSourceLineage._fields)}
    if any(type(value) is not FIELD_TYPES[field] for field, value in values.items()):
        return False
    return (all(_hex(values[field], length) for field, length in HEX_FIELDS.items())
            and all(_name(values[field]) for field in NAME_FIELDS) and values['category_vocab_size'] > 0
            and set(HEX_FIELDS) | set(NAME_FIELDS) | {'category_vocab_size'} == set(SetSourceLineage._fields))


def _require_intact(record: Any) -> None:
    if not _intact(record):
        raise _refuse('set source: the lineage record is not an intact record')


def _checked_record(name: str, record: Any) -> SetSourceLineage:
    """The registered record, after the checklist (``_intact``) and then its value: it names its own pin."""
    if not _intact(record) or record.pin != name:
        raise _refuse(f"set source '{name}': the registered lineage record is not an intact record of its pin")
    return record


def _registry() -> Mapping[str, SetSourceLineage]:
    """The registry container, checked like its entries: exactly a read-only mapping of str names."""
    if type(LINEAGES) is not MappingProxyType or any(type(name) is not str for name in LINEAGES):
        raise _refuse('set source: the lineage registry is not a read-only mapping of pin names')
    return LINEAGES


# What must differ between any two lineages. The vocabularies may be equal: two months can deal the same names.
_DISTINCT_FIELDS = ('lineage', 'pin_sha256', 'source_hash', 'source_payload_sha256')


def check_registry() -> tuple[str, ...]:
    """Every registered lineage, checked as a set: each intact and of its own registered search-table pin, and no two
    with the same lineage name, pin digest, source hash or source payload (a source hash must name one pin). Returns the
    pin names. For registration tooling and tests: a run looks up its own lineage by name and does not call this."""
    seen: dict[tuple[str, str], str] = {}
    names = tuple(_registry())
    for name in names:
        record = lineage(name)
        _registered_pin(name)
        for field in _DISTINCT_FIELDS:
            other = seen.setdefault((field, getattr(record, field)), name)
            if other != name:
                raise _refuse(f"set source '{name}': its {field} is also that of set source '{other}'")
    return names


def describe(name: str | None) -> str:
    """The name a refusal prints for a declaration: the pin, or the default."""
    return DEFAULT if name is None else name


def lineage(name: Any) -> SetSourceLineage:
    """The registered lineage of a declarable pin. ``pinned`` is refused: absent means it. The name's exact type is
    checked before anything compares it, so a str-like's own ``__eq__`` is never run."""
    if type(name) is not str:
        raise _refuse(f'set source: no declarable lineage for a {type(name).__name__} (a pin name is exactly a str)')
    if name == DEFAULT:
        raise _refuse(f"set source: '{DEFAULT}' is never declared; an absent set_source means it")
    registry = _registry()
    if type(name) is not str or name not in registry:
        raise _refuse(f'set source: no declarable lineage for {name!r} (declarable: {sorted(registry)})')
    return _checked_record(name, registry[name])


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
    return (None, None) if name is None else (name, lineage(name).sha256)


def write_declaration(document: dict, name: Any) -> dict:
    """``document`` declaring ``name`` (in place; returned for chaining): both keys for a pin, neither for the default.
    Writing the default removes an existing declaration; an existing declaration of another pin, or a malformed one,
    is refused rather than overwritten."""
    name, digest = run_declaration(name)
    if type(document) is not dict:
        raise _refuse('set source: a declaration is written into a dict')
    if KEY in document or SHA_KEY in document:
        recorded, _ = read_declaration(document, context='existing declaration')
        if name is not None and recorded != name:
            raise _refuse(f"set source: the document already declares '{recorded}'; it cannot be rewritten as '{name}'")
    if name is None:
        document.pop(KEY, None)
        document.pop(SHA_KEY, None)
    else:
        document[KEY] = name
        document[SHA_KEY] = digest
    return document


def read_declaration(document: Mapping, *, context: str = KEY) -> tuple[str | None, str | None]:
    """(name, sha256) a document records: both absent -> (None, None). A present name needs its digest, the digest must
    be the registered lineage's (exactly a str), and a digest without a name is refused."""
    if not _mapping(document):
        raise _refuse(f'{context}: a declaration is read from a mapping')
    if KEY not in document:
        if SHA_KEY in document:
            raise _refuse(f'{context}: a recorded {SHA_KEY} needs its {KEY}')
        return None, None
    name = check(document[KEY], context=context)
    if name is None:
        raise _refuse(f'{context}: a recorded {KEY} key must carry a pin name (absent = {DEFAULT})')
    if type(document.get(SHA_KEY)) is not str or document.get(SHA_KEY) != lineage(name).sha256:
        raise _refuse(f"{context}: set source '{name}' is recorded with a lineage digest other than the registered one")
    return name, document[SHA_KEY]


def require_equal(recorded: str | None, expected: str | None, *, context: str) -> None:
    """Refuse a consumer whose set source differs from the producer's, naming both (absent on both sides is equal)."""
    if check(recorded, context=context) != check(expected, context=context):
        raise _refuse(f"{context}: built on set source '{describe(recorded)}', but this consumer is built on "
                      f"'{describe(expected)}'")


def law_inputs(name: Any) -> tuple[str, str]:
    """(K1 prior digest, source binding) the set-posterior law hash binds for a run on this set source: the frozen K1
    prior and the champion contract's belief source for the default, the lineage's for a declared pin."""
    name = check(name)
    if name is None:
        from .live_protocol_actor import ActorContract
        from .set_posterior_tables import K1_PRIOR_SHA256
        return K1_PRIOR_SHA256, ActorContract.champion().belief_set_source_hash
    record = lineage(name)
    return record.k1_prior_sha256, record.source_hash


def name_of_source_hash(source_hash: Any) -> str | None:
    """The declarable pin whose lineage has this source hash, or None (the default, or no lineage). The hash must be
    exactly a str: a str-like that compares equal is refused, never matched."""
    if type(source_hash) is not str:
        raise _refuse(f'set source: a source hash is a str, not {type(source_hash).__name__}')
    for name in _registry():
        if lineage(name).source_hash == source_hash:
            return name
    return None


def name_of_label_vocabulary(label_vocabulary_sha256: Any) -> str | None:
    """The declarable pin whose lineage has this label vocabulary, or None (the default's, or no lineage's). The digest
    must be exactly a str."""
    if type(label_vocabulary_sha256) is not str:
        raise _refuse(f'set source: a label vocabulary digest is a str, not {type(label_vocabulary_sha256).__name__}')
    for name in _registry():
        if lineage(name).label_vocabulary_sha256 == label_vocabulary_sha256:
            return name
    return None


def name_of_category_vocabulary(category_vocabulary_sha256: Any) -> str | None:
    """The declarable pin whose lineage has this category vocabulary (its tokens digest), or None (the default's, or no
    lineage's). The digest must be exactly a str."""
    if type(category_vocabulary_sha256) is not str:
        raise _refuse(f'set source: a category vocabulary digest is a str, not {type(category_vocabulary_sha256).__name__}')
    if category_vocabulary_sha256 == _DEFAULT_CATEGORY_VOCABULARY_SHA256:
        return None
    for name in _registry():
        if lineage(name).category_vocabulary_sha256 == category_vocabulary_sha256:
            return name
    return None


def name_of_category_binding(category_vocabulary_binding: Any) -> str | None:
    """The declarable pin whose lineage has this category vocabulary BINDING (the model's category_vocabulary_sha256:
    v5_phasec.category_binding, not the tokens digest name_of_category_vocabulary takes), or None (the default's, or no
    lineage's). The binding must be exactly a str."""
    if type(category_vocabulary_binding) is not str:
        raise _refuse(f'set source: a category vocabulary binding is a str, not '
                      f'{type(category_vocabulary_binding).__name__}')
    if category_vocabulary_binding == _DEFAULT_CATEGORY_BINDING:
        return None
    for name in _registry():
        if lineage(name).category_vocabulary_binding == category_vocabulary_binding:
            return name
    return None


def declared_prior_inputs(source: Any):
    """(weight table, context counts, recorded K1 prior digest) of the declared pin whose lineage has this source's
    hash, for ``set_posterior_tables.k1_prior``; None for any other source (the default pin's tables apply). The
    source's embedded hash only chooses the pin: its CONTENT is then checked by recomputing its payload digest, which
    must be the lineage's (WORKER-RULES rule 8), before any table is returned for it."""
    source_hash = getattr(getattr(source, 'metadata', None), 'source_hash', None)
    if type(source_hash) is not str:
        return None   # not a declared source: k1_prior's default path runs exactly as before (and checks its own hash)
    name = name_of_source_hash(source_hash)
    if name is None:
        return None
    from . import search_tables as ST
    from .generator_weights import generator_weights_from_payload
    record = lineage(name)
    try:
        # Recomputed on EVERY use, never cached by object identity: a source's nested metadata mappings can be changed
        # in place, and the same object must not stand for unchanged content (WORKER-RULES rule 9b).
        recomputed = source_payload_sha256(source)
    except Exception as error:   # noqa: BLE001 - any failure to read the content is a refusal of this source
        raise _refuse(f"set source '{name}': the source's content cannot be read ({type(error).__name__})") from None
    if recomputed != record.source_payload_sha256:
        raise _refuse(f"set source '{name}': the source carries the lineage's hash but not its content")
    pin = _registered_pin(name)
    table = generator_weights_from_payload(source, ST.pack_payload(pin.name, 'generator_weights'),
                                           ST.PACK[pin.name]['generator_weights'][1],
                                           showdown_commit=pin.showdown_commit, executed_sha256=pin.executed_sha256)
    return table, ST.pack_payload(pin.name, 'p1_contexts'), record.k1_prior_sha256


# The runtime document's optional key: {"name": pin, "root": absolute path of the pin's built checkout}. The runtime's
# `showdown` entry stays the mechanics checkout.
RUNTIME_KEYS = ('name', 'root')


def runtime_declaration(runtime: Mapping, *, context: str = 'runtime') -> tuple[str | None, str | None]:
    """(name, root) a runtime document declares; (None, None) when it has no ``set_source`` key."""
    if not _mapping(runtime):
        raise _refuse(f'{context}: a runtime document is a mapping')
    if KEY not in runtime:
        return None, None
    value = runtime[KEY]
    if type(value) is not dict or any(type(key) is not str for key in value) or set(value) != set(RUNTIME_KEYS):
        raise _refuse(f'{context}: set_source must be exactly {{name, root}}')
    name = check(value['name'], context=context)
    if name is None:
        raise _refuse(f'{context}: a set_source key must name a pin (absent = {DEFAULT})')
    root = value['root']
    if type(root) is not str or not Path(root).is_absolute():
        raise _refuse(f'{context}: set_source root must be an absolute path')
    return name, root


# ---------------------------------------------------------------------------------------------------- source payload
# Copied from #2085 (src/pokezero/set_versions.py; _plain as of its head 0a383add: exact types, exact str keys) so that
# its rule-port entry at a pin's commit and the lineage here record the same digest. Replace with an import when #2085
# merges.

_CHECKOUT_FIELDS = ('showdown_root', 'sets_path', 'generator_path')


_SCALARS = (str, int, float, bool, type(None))


def _is(value: Any, kinds: tuple) -> bool:
    """Whether ``value``'s type is exactly one of ``kinds``, by identity (never ``==`` or ``isinstance``)."""
    return any(type(value) is kind for kind in kinds)


def _plain(value: Any) -> Any:
    """A JSON value of every field of a dataclass value, recursively (mappings by key, sequences in order). Types are
    matched exactly: a dataclass instance, a dict or read-only mapping with str keys, a list or tuple, or a JSON scalar;
    anything else is refused. (As #2085's current head, 0a383add: no key is converted, so two different mappings can
    never serialise alike.)"""
    if dataclasses.is_dataclass(value) and type(value) is not type:
        return {f.name: _plain(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if _is(value, (dict, MappingProxyType)):
        if not all(type(key) is str for key in value):
            raise _refuse('a port source holds a mapping with a key that is not an exact str')
        return {key: _plain(item) for key, item in value.items()}
    if _is(value, (list, tuple)):
        return [_plain(item) for item in value]
    if not _is(value, _SCALARS):
        raise _refuse(f'a port source holds a value of type {type(value).__name__}')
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
    """The pin's randbat source from its checkout, content-verified by ``search_tables.load_source`` (three file
    digests, the executed generator build, the resulting source hash; the commit only where git metadata exists) and
    loaded FRESH: the shared on-disk cache trusts any file whose embedded hash matches, so it is never read here."""
    from . import search_tables as ST
    name = lineage(name).pin
    with tempfile.TemporaryDirectory(prefix='set-source-') as cache:
        return ST.load_source(name, set_source_root, cache_dir=cache)


def _fresh_dex(mechanics_root: Any, *, node: str = 'node'):
    """A fresh load of the mechanics checkout's dex, never ``load_showdown_dex_cached`` (keyed by path only)."""
    from .dex import load_showdown_dex
    return load_showdown_dex(mechanics_root, node=node)


def category_vocabulary(set_source_root: Any, mechanics_root: Any, *, dex: Any = None):
    """A lineage's category vocabulary: the set list of the declared checkout, the dex of the mechanics checkout.
    Built FRESH on every call, by the steps of ``randbat_vocab._cached_category_vocabulary`` for the recipe (never
    through that cache, which holds shared objects whose lookup could drift under an unchanged identity), and returned
    only after its complete lookup has been rebuilt from its rows and aliases and found equal."""
    from .category_vocab import build_category_vocabulary
    from .randbat_vocab import gen3_category_string_aliases, gen3_randbat_category_strings
    recipe = dict(VOCABULARY_RECIPE)
    options = dict(include_feature_pack_v4=recipe['include_feature_pack_v4'], sets_root=set_source_root)
    if dex is None:   # never the path-keyed cache: a fresh load of the mechanics checkout's dex
        dex = _fresh_dex(mechanics_root)
    strings = [s for group in gen3_randbat_category_strings(mechanics_root, dex=dex, **options).values() for s in group]
    aliases = gen3_category_string_aliases(mechanics_root, **options)
    return checked_lookup(build_category_vocabulary(strings, oov_buckets=recipe['oov_buckets'], aliases=aliases))


def expected_lookup(tokens: Any, aliases: Mapping) -> dict[str, int]:
    """The complete string -> row lookup a plain category vocabulary with these rows and aliases must hold: each row's
    normalised token, then each alias whose base is a row (the rule of ``CategoryVocabulary``)."""
    from .category_vocab import normalize_category_value
    index: dict[str, int] = {}
    for row, token in enumerate(tokens, start=1):
        key = normalize_category_value(token)
        if type(token) is not str or not key or key in index:
            raise _refuse(f'set source: category vocabulary row {row} ({token!r}) is empty or repeats a row')
        index[key] = row
    rows = dict(index)
    for alias, base in aliases.items():
        row = rows.get(normalize_category_value(base))
        if row is not None:
            index[normalize_category_value(alias)] = row
    return index


def checked_lookup(vocabulary: Any):
    """``vocabulary`` after checking it is a plain, unextended ``CategoryVocabulary`` whose live lookup (what
    ``encode`` reads), spare-row offset and drift record are exactly those its rows and aliases define."""
    from .category_vocab import CategoryVocabulary
    if (type(vocabulary) is not CategoryVocabulary or type(vocabulary.extension) is not tuple
            or vocabulary.extension != () or type(vocabulary.tokens) is not tuple):
        raise _refuse('set source: a declared category vocabulary must be a plain base CategoryVocabulary')
    try:
        index, offset, observed = vocabulary._index, vocabulary._oov_offset, vocabulary._observed_oov
    except Exception:
        index = offset = observed = None
    aliases = vocabulary.aliases
    if (type(index) is not dict or any(type(key) is not str or type(row) is not int for key, row in index.items())
            or not _mapping(aliases)
            or any(type(key) is not str or type(base) is not str for key, base in aliases.items())
            or type(vocabulary.oov_buckets) is not int or vocabulary.oov_buckets < 1
            or index != expected_lookup(vocabulary.tokens, aliases)
            or type(offset) is not int or offset != 1 + len(vocabulary.tokens) or type(observed) is not set or observed):
        raise _refuse("set source: the category vocabulary's lookup is not the one its rows and aliases define")
    return vocabulary


# The families each variant field must have an enumerated row in, and the token each value is looked up by.
COVERAGE_FAMILIES = ('species:', 'move:', 'belief:possible_move:', 'belief:possible_ability:', 'belief:possible_item:')


def variant_coverage(source: Any, vocabulary: Any, dex: Any) -> dict[str, Any]:
    """Every species, move, ability and item of every variant of ``source`` against ``vocabulary``'s rebuilt lookup:
    each must resolve to an ENUMERATED row (never padding or a spare row) whose token is of the right family, and
    distinct values of one family must resolve to distinct rows. Returns counts and every problem found."""
    from .category_vocab import normalize_category_value
    from .randbat_vocab import _normalize_identifier
    tokens = vocabulary.tokens
    index = expected_lookup(tokens, vocabulary.aliases)
    by_row = dict(enumerate(tokens, start=1))
    def species_token(species):
        info = dex.species_info(species)
        return f'species:{info.name if info is not None and info.name else species}'
    wanted: dict[str, dict[str, str]] = {family: {} for family in COVERAGE_FAMILIES}   # family -> value -> token
    variants = empty_items = 0
    for universe in source.universes.values():
        for variant in universe.variants:
            variants += 1
            wanted['species:'][variant.species] = species_token(variant.species)
            for move in variant.moves:
                move_id = _normalize_identifier(move)
                wanted['move:'][move_id] = f'move:{move_id}'
                wanted['belief:possible_move:'][move_id] = f'belief:possible_move:{move_id}'
            wanted['belief:possible_ability:'][variant.ability] = f'belief:possible_ability:{_normalize_identifier(variant.ability)}'
            if variant.item:
                wanted['belief:possible_item:'][variant.item] = f'belief:possible_item:{_normalize_identifier(variant.item)}'
            else:
                empty_items += 1
    problems: list[str] = []
    for family, values in wanted.items():
        rows: dict[int, str] = {}
        for value, token in sorted(values.items()):
            row = index.get(normalize_category_value(token))
            if row is None or not 1 <= row <= len(tokens):
                problems.append(f'{token}: no enumerated row')
                continue
            if not normalize_category_value(by_row.get(row, '')).startswith(family):
                problems.append(f'{token}: row {row} is {by_row.get(row)!r}, not of family {family!r}')
            if row in rows:
                problems.append(f'{token}: row {row} is shared with {rows[row]!r}')
            rows[row] = value
    return dict(variants=variants, variants_without_item=empty_items,
                values={family: len(values) for family, values in wanted.items()}, problems=problems)


def require_coverage(source: Any, vocabulary: Any, dex: Any, *, pin: str) -> dict[str, Any]:
    """``variant_coverage``, refused by name unless it found no problem."""
    report = variant_coverage(source, vocabulary, dex)
    if report['problems']:
        shown = '; '.join(report['problems'][:8])
        raise _refuse(f"set source '{pin}': {len(report['problems'])} variant values lack their own enumerated row "
                      f"in the category vocabulary ({shown})")
    return report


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
    vocabulary = checked_lookup(vocabulary)
    return _vocab_sha(vocabulary), _sha(category_identity_payload(vocabulary)), vocabulary.size


@dataclass(frozen=True, eq=False)
class SetSourceTables:
    """Everything a declared run builds from its pin, each part checked against the lineage record by ``load``.

    A transient carrier, not an identity-bearing record: ``load`` builds it and returns it, and its caller uses the parts.
    No public function of this module accepts one back (WORKER-RULES validator rule 8): whatever emits or binds a
    registered identity (``vocabulary_document``, ``lineage_files``) calls ``load`` itself and serialises what it has
    just built and verified. It has no methods: reading a part is reading a field. ``eq=False``: carriers compare and
    hash by identity only (nothing compares carriers, and a field-wise comparison would compare unvalidated parts)."""
    lineage: SetSourceLineage
    world: Any                 # search_tables.WorldTables: pin, source, K1 prior, team model path
    generator_weights: Any     # generator_weights.GeneratorWeights of the pin
    category_vocabulary: Any
    label_vocabulary: Any
    k1_tables: Mapping | None  # set_posterior_tables.build payload, when requested
    # Set only by a shared-vocabulary load, whose two vocabularies above are the shared ones: the source's own labels,
    # which its variant census and team truth are read by.
    source_label_vocabulary: Any = None


def measure(pin_name: Any, *, set_source_root: Any, mechanics_root: Any, k1_tables: bool = True,
            dex: Any = None, node: str = 'node') -> tuple[dict, dict]:
    """Build every table of a registered search-table pin from its content-verified checkout and the mechanics
    checkout, and return (identities, parts): the identities a ``SetSourceLineage`` records (the K1 class tables' only
    when ``k1_tables``) and the built objects. Nothing is compared with a record here; ``load`` compares, and authoring a
    lineage reads the identities of a fresh build (scripts/set_source_tables.py). The structural requirement holds
    here too: every value of every variant must have its own enumerated row (``require_coverage``). ``node`` is the
    Node executable every Node step runs with (the executed generator build, the resolved dex metadata, a fresh dex):
    ``node`` from PATH by default; a declared run passes its verified executable."""
    from . import search_tables as ST
    from .generator_weights import generator_weights_from_payload
    from .v5_contract import source_variant_census
    if type(pin_name) is not str:
        raise _refuse(f'set source: no registered search-table pin {pin_name!r}')
    if pin_name == DEFAULT:
        raise _refuse(f"set source: '{DEFAULT}' is never declared; an absent set_source means it")
    try:
        pin = ST.search_table_pin(pin_name)
    except ST.SearchTableError as error:
        raise _refuse(f'set source: no registered search-table pin {pin_name!r} ({error})') from None
    with tempfile.TemporaryDirectory(prefix='set-source-') as cache:
        world = ST.world_tables(pin.name, set_source_root, cache_dir=cache, node=node)
    source = world.source
    weights = generator_weights_from_payload(source, ST.pack_payload(pin.name, 'generator_weights'),
                                             ST.PACK[pin.name]['generator_weights'][1],
                                             showdown_commit=pin.showdown_commit, executed_sha256=pin.executed_sha256)
    # ``dex``: the verified mechanics checkout's dex (v5_worker.VerifiedCheckout); omitted, a fresh load of the checkout,
    # never the path-keyed cache. Every dex read below is this one object.
    dex = _fresh_dex(mechanics_root, node=node) if dex is None else dex
    vocabulary = category_vocabulary(set_source_root, mechanics_root, dex=dex)
    coverage = require_coverage(source, vocabulary, dex, pin=pin.name)
    labels = label_vocabulary(source, expected_source_hash=pin.source_hash)
    vocab_sha, binding, size = vocabulary_identities(vocabulary)
    identities = dict(pin=pin.name, pin_sha256=pin.sha256, source_hash=source.metadata.source_hash,
                      source_rows_sha256=source_variant_census(source)['source_rows_sha256'],
                      source_payload_sha256=source_payload_sha256(source), k1_prior_sha256=world.pin.k1_prior_sha256,
                      category_vocabulary_sha256=vocab_sha, category_vocabulary_binding=binding,
                      category_vocab_size=size, label_vocabulary_sha256=labels.sha256)
    parts = dict(world=world, generator_weights=weights, category_vocabulary=vocabulary, label_vocabulary=labels,
                 k1_tables=None, coverage=coverage)
    if k1_tables:
        from . import set_posterior_tables as T
        tables = T.build(source, dex, world.k1_prior, table=weights)
        identities['k1_tables_sha256'] = tables['sha256']
        parts['k1_tables'] = MappingProxyType(dict(tables))
    return identities, parts


def load(name: Any, *, set_source_root: Any, mechanics_root: Any, k1_tables: bool = False,
         dex: Any = None, node: str = 'node', shared_vocabulary: Any = None) -> SetSourceTables:
    """Build every table of a declared pin and compare each with the lineage record; refuse by name on any difference.
    ``k1_tables`` also rebuilds the K1 class tables (the calculator's), with the mechanics dex.

    ``shared_vocabulary`` (a ``shared_gen3_vocab.SharedGen3Vocabulary``; None by default) returns the same verified
    tables on the vocabularies every Gen 3 format shares. The pin's own build is still compared with its record first."""
    record = lineage(name)
    if type(k1_tables) is not bool:
        raise _refuse('set source: k1_tables is a bool')
    if shared_vocabulary is not None and dex is None:   # admission below reads the dex the tables are built with
        dex = _fresh_dex(mechanics_root, node=node)
    identities, parts = measure(record.pin, set_source_root=set_source_root, mechanics_root=mechanics_root,
                                k1_tables=k1_tables, dex=dex, node=node)
    # The key set the build must return is the record's own (less its name, and the K1 class tables when not asked):
    # a builder result missing a key, or carrying another, or a value of another type, is refused before comparing.
    required = set(SetSourceLineage._fields) - {'lineage'} - (set() if k1_tables else {'k1_tables_sha256'})
    if type(identities) is not dict or set(identities) != required:
        found = set(identities) if _mapping(identities) else set()
        raise _refuse(f"set source '{record.pin}': the rebuilt identities are not the record's keys (missing "
                      f"{sorted(required - found)}, extra {sorted(found - required)})")
    for key in sorted(required):
        if type(identities[key]) is not FIELD_TYPES[key]:
            raise _refuse(f"set source '{record.pin}': the rebuilt {key} is a {type(identities[key]).__name__}, "
                          f"not a {FIELD_TYPES[key].__name__}")
        if identities[key] != getattr(record, key):
            raise _refuse(f"set source '{record.pin}': the rebuilt {key} is not the registered lineage's")
    vocabulary = checked_lookup(parts['category_vocabulary'])
    if shared_vocabulary is not None:
        category, labels = _shared_vocabularies(record, parts, shared_vocabulary, dex)
        return SetSourceTables(record, parts['world'], parts['generator_weights'], category, labels,
                               parts['k1_tables'], parts['label_vocabulary'])
    return SetSourceTables(record, parts['world'], parts['generator_weights'], vocabulary,
                           parts['label_vocabulary'], parts['k1_tables'])


def _shared_vocabularies(record: SetSourceLineage, parts: Mapping, shared: Any, dex: Any) -> tuple[Any, Any]:
    """The shared (category, label) vocabularies, once every name the source can deal is known to have its row there.
    Items without a battle effect share one row by design, so ``require_coverage``'s one-row-per-value rule does not
    apply; ``SharedGen3Vocabulary.admit_source`` holds the shared rule and refuses the excluded items by name."""
    from .shared_gen3_vocab import SharedGen3Vocabulary, SharedVocabularyError
    if type(shared) is not SharedGen3Vocabulary or shared.labels is None:
        raise _refuse('set source: a shared vocabulary is a complete SharedGen3Vocabulary')
    if vocabulary_identities(shared.category)[1:] != (shared.binding, shared.size):
        raise _refuse("set source: the shared vocabulary's binding is not its category vocabulary's")
    variants = [variant for universe in parts['world'].source.universes.values() for variant in universe.variants]
    def display(species):
        info = dex.species_info(species)
        return info.name if info is not None and info.name else species
    try:
        shared.admit_source(species=sorted({display(variant.species) for variant in variants}),
                            moves=sorted({move for variant in variants for move in variant.moves}),
                            abilities=sorted({variant.ability for variant in variants}),
                            items=sorted({variant.item for variant in variants if variant.item}))
        shared.admit_labels(parts['label_vocabulary'])
    except SharedVocabularyError as error:
        raise _refuse(f"set source '{record.pin}': {error}") from None
    return shared.category, shared.labels


def _vocabulary_document(record: SetSourceLineage, vocabulary: Any) -> dict[str, Any]:
    """The runtime vocabulary document of a vocabulary ``load`` has just built and compared (private: never handed one by
    a caller). Its identities are recomputed from its content and must equal the registered record's."""
    if vocabulary_identities(vocabulary) != (record.category_vocabulary_sha256, record.category_vocabulary_binding,
                                            record.category_vocab_size):
        raise _refuse(f"set source '{record.pin}': the category vocabulary is not the lineage's")
    document = dict(tokens=list(vocabulary.tokens), oov_buckets=vocabulary.oov_buckets, aliases=dict(vocabulary.aliases),
                    category_vocab_sha256=record.category_vocabulary_sha256, source_hash=record.source_hash)
    return write_declaration(document, record.pin)


def _verified_k1(record: SetSourceLineage, k1_tables: Any, *, context: str) -> dict[str, Any]:
    """A K1 class-table payload checked by its CONTENT (private): exact JSON types throughout (``_plain``: str keys, no
    key converted), a non-empty species map, its digest RECOMPUTED from the content (the canonical JSON of every key but
    ``sha256``, the rule of ``set_posterior_tables.build``) and equal to both its embedded digest and the registered
    record's, and its source and prior equal to the record's. Returns a fresh copy built from the checked content, so a
    caller's object is never read again after the check."""
    try:
        payload = _plain(k1_tables) if _mapping(k1_tables) else None
    except SetSourceError as error:   # a value of another type anywhere inside: refused under this context
        raise _refuse(f"{context}: set source '{record.pin}': the K1 class tables are not a complete payload ({error})") from None
    if (type(payload) is not dict or type(payload.get('sha256')) is not str or type(payload.get('species')) is not dict
            or not payload['species']):
        raise _refuse(f"{context}: set source '{record.pin}': the K1 class tables are not a complete payload")
    content = {key: value for key, value in payload.items() if key != 'sha256'}
    recomputed = hashlib.sha256(json.dumps(content, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    if not (recomputed == payload['sha256'] == record.k1_tables_sha256):
        raise _refuse(f"{context}: set source '{record.pin}': the K1 class tables' content does not hash to the "
                      f"lineage's ({recomputed[:12]}..., recorded {payload['sha256'][:12]}..., lineage "
                      f"{record.k1_tables_sha256[:12]}...)")
    if payload.get('source_hash') != record.source_hash or payload.get('prior_sha256') != record.k1_prior_sha256:
        raise _refuse(f"{context}: set source '{record.pin}': the K1 class tables' source or prior is not the lineage's")
    return json.loads(json.dumps(payload))


def check_k1_tables(name: Any, k1_tables: Any, *, context: str = 'K1 class tables') -> dict[str, Any]:
    """The K1 class tables a declared run's calculator compiles, checked by content against the registered lineage of
    ``name`` (names in: the record is looked up here, never taken from the caller). Returns the checked copy: compile
    from it, not from the object passed in."""
    return _verified_k1(lineage(name), k1_tables, context=context)


def _k1_document(record: SetSourceLineage, k1_tables: Any) -> dict[str, Any]:
    """The K1 class-table document of tables ``load`` has just built (private), checked by content (``_verified_k1``)."""
    return _verified_k1(record, k1_tables, context='lineage files')


def vocabulary_document(name: Any, *, set_source_root: Any, mechanics_root: Any) -> dict[str, Any]:
    """The runtime ``category_vocabulary`` document of declared pin ``name`` (its file is bound by path and sha256 in the
    runtime document): the rows, spare-row count and aliases, the tokens digest, the source hash and the declaration.
    Unlike the champion's document it names no checkpoint: its provenance is the lineage. It calls ``load`` itself and
    serialises what ``load`` has just built and verified; it never takes tables from its caller."""
    tables = load(name, set_source_root=set_source_root, mechanics_root=mechanics_root)
    return _vocabulary_document(lineage(name), tables.category_vocabulary)


def lineage_files(name: Any, *, set_source_root: Any, mechanics_root: Any) -> dict[str, dict]:
    """The files a declared run's runtime binds, by file name: ``category-vocabulary.json`` (``vocabulary_document``)
    and ``k1-tables.json`` (the K1 class tables the v5 calculator reads, ``--v5-calc-k1``). One ``load`` with the K1
    tables, called here; each document's identities are recomputed from its content and checked against the record."""
    tables = load(name, set_source_root=set_source_root, mechanics_root=mechanics_root, k1_tables=True)
    record = lineage(name)
    return {'category-vocabulary.json': _vocabulary_document(record, tables.category_vocabulary),
            'k1-tables.json': _k1_document(record, tables.k1_tables)}


# --------------------------------------------------------------------------------------------------------- team banks
# The one manifest field that binds a team bank to the generator that drew it (agreed with the bank owner, 13 December):
# ``set_generator`` and ``set_generator_sha256``. A bank of record and every trainer pool projected from it carry both;
# a declared run refuses a bank or pool whose object or digest is not exactly ``set_generator(name)``. Execution facts
# (Node binary, generator script digest, seed range, the dist tree, the RNG package record) stay in the bank manifest,
# outside the object, so a rerun of the same bank on another machine has the same digest.

BANK_KEY = 'set_generator'
BANK_SHA_KEY = 'set_generator_sha256'
SEED_DOMAIN = 'pokezero-gpu-pool-v1'   # sha256(SEED_DOMAIN + ':' + address) -> four little-endian 16-bit words


def _registered_pin(name: Any):
    """The search-table pin of declared pin ``name`` (private, by name: it is never handed a record), after checking its
    name, digest and source hash against the registered lineage record; every refusal is a SetSourceError."""
    from . import search_tables as ST
    record = lineage(name)
    try:
        pin = ST.search_table_pin(record.pin)
    except ST.SearchTableError as error:
        raise _refuse(f"set source '{record.pin}': no search-table pin ({error})") from None
    if (pin.name, pin.sha256, pin.source_hash) != (record.pin, record.pin_sha256, record.source_hash):
        raise _refuse(f"set source '{record.pin}': the search-table pin is not the one its lineage records")
    return pin


def set_generator(name: Any) -> dict[str, str]:
    """The ``set_generator`` object of a bank drawn by a declared pin's own generator, derived from the registry alone:
    the pin and lineage names, the commit, the format, the pin's three table and generator file digests, its executed
    generator build (``search_tables.executed_digest``: every JS/JSON file the Gen 3 generator loads, its dependencies
    included), the seed domain, and the lineage's source payload digest."""
    record = lineage(name)
    pin = _registered_pin(name)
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
    record = manifest.get(BANK_KEY) if _mapping(manifest) else None
    found = record.get('set_source') if _mapping(record) else None
    digest = manifest.get(BANK_SHA_KEY) if _mapping(manifest) else None
    # Exact types first: a str-like value compares equal to a str, so equality alone is not the check.
    exact = (type(record) is dict and all(type(key) is str and type(value) is str for key, value in record.items())
             and type(digest) is str)
    if not exact or record != expected or digest != set_generator_sha256(expected):
        raise _refuse(f"{context}: drawn by generator {found!r}, not by the declared set source '{name}''s "
                      f"(set_generator differs from the registered object or its digest)")
