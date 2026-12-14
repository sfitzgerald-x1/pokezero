"""Another search-table pin's bound world source (pokezero.search_tables, docs/search_tables.md).

The pin is intrinsic to the bound source. bind() loads a pin's tables through the verified offline loader (files, commit,
executed build, source hash) and hands device_public_worlds.compile_source an unverified claim; compile_source seals it
(seal()): the descriptor, prior digest and team model are checked against the trusted pin registry, the frozen source's
ordered variant census and species coverage against the pin's authenticated generator manifest, and the sealed WorldPin
records the final binding digest and holds the frozen original it verified. The verification mark is not an init field,
so a pin rebuilt with replaced fields (dataclasses.replace) is unverified. There is no registry of sources.

pin_of(source) is the verified pin of a bound source, None for a default source. It re-checks the pin's descriptor, prior
digest and team-model identity against the registry, the source's binding against the recorded digest, and that the
source's original is the very object the pin verified. A source whose hash is a known non-default pin's but which carries
no verified pin is refused wherever it is met.

admit() is the one admission check for another pin's worlds (constructor, world range, direct materialisation);
admit_encoder() checks the encoder axis (the catalog's compiled source binding against the genuine default encoder
source's). With no pin neither runs anything else, so every default path is the historical one. Device samplers, detach
paths and device table compilation and materialisation refuse any pinned or known-hash source (refuse_device).
request_problem() is the request contract: a non-default server serves only requests naming its exact pin; a default
server refuses a request naming another pin. The wrong pin can therefore never complete a request; a transparent proxy
pool mixing pins is an operator error that fails loudly with pin-mismatch refusals.

The home set source (pokezero.set_source; docs/set_source.md). A server's root encoder is built on one set source, its
HOME: the default pin (``pinned``: no home record, everything above exactly as before), or a declared pin read from the
served archive. A declared home's source is bound by bind_home(name, roots), which takes the home's name and checkout roots
and loads its tables itself (one set_source.load; never tables from its caller), and carries a sealed HomePin: an immutable
named tuple that every reader, its own identity() included, re-validates in full before it reads a field (_home_ok: the
exact class and length, the exact type of every field, digest syntax, the descriptor against values built independently
from the lineage and search-table registries, and the K1 prior's and the frozen source's content recomputed against the
lineage's digests; home_of also recomputes the source's binding from its content). For such a source "default" means "home": pin_of treats it as a
default source, the known non-default hashes are every registered pin's but the home's (known_non_default), the genuine
encoder is the home's (its source hash and variant-row digest taken from the lineage record), and the home's K1 prior and
team model (search_tables.world_tables of the home pin) replace the module defaults (phase_d_protocol_world). A request
to a declared home names it exactly (home_problem: HOME_KEY with home_identity, plus the server's mechanics revision only
when the served archive declares one, pokezero.mechanics_revision); a default server's requests are unchanged. HomePin's
methods call the module's validation (and each other) by name, never through ``self``, and no digest of a home record or
source is memoised by object identity: each is recomputed from the content at every use.

Threat model. These checks protect against accidental misuse through the public constructors and entry points with
honestly constructed objects. Deliberate in-process forgery is out of scope, not fixed: rewriting fields of verified
objects beyond what the seal, binding and encoder checks catch (for example object.__setattr__ on a frozen record),
relabelling hashes before compilation, private attribute writes, long-lived shared memos with recycled object ids, and
hand-edited law snapshot rows.
"""
import hashlib
import json
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType
from typing import NamedTuple

from pokezero import search_tables as ST

DEFAULT_SOURCE_HASH = ST.SEARCH_TABLE_PINS[ST.DEFAULT_SEARCH_TABLES].source_hash
# The default checkout's ordered variant census (v5_contract.source_variant_census), recorded once (tests: real checkout).
DEFAULT_SOURCE_ROWS_SHA256 = '01f51bc38812474a95169b3614605272f06426f1a93edc4e04bc0f3f078ec035'
KNOWN_NON_DEFAULT = frozenset(pin.source_hash for name, pin in ST.SEARCH_TABLE_PINS.items()
                              if name != ST.DEFAULT_SEARCH_TABLES)
SUPPORTED_PRIORS = ('model', 'law3', 'law3-uncapped')
REQUEST_KEY = 'search_tables'
HOME_KEY = 'set_source'   # a request's home set source (home_problem): only to a server whose home is declared
_SEAL = object()
_HOME_SEAL = object()
_ABSENT = object()


class PinRefusal(ValueError):
    """A source, request or mode that another pin's worlds cannot serve."""


@dataclass(frozen=True, eq=False)
class WorldPin:
    """A non-default pin's facts. Verified only when compile_source sealed it (seal()); the mark is not an init field."""
    name: str
    sha256: str
    source_hash: str
    source_rows_sha256: str
    k1_prior: object          # MappingProxyType: species key -> tuple[Fraction, ...] in source order
    k1_prior_sha256: str
    team_model_path: str
    team_model_sha256: str
    binding_sha256: str | None = None     # the bound source's final binding (set when sealed)
    original: object = field(default=None, repr=False)   # the frozen source the pin verified (set when sealed)
    verified: object = field(default=None, init=False, repr=False, compare=False)

    def identity(self):
        """The compact identity requests, responses and READY carry: {name, sha256}."""
        return dict(name=self.name, sha256=self.sha256)


def compact_identity(name):
    """The compact {name, sha256} identity of registered pin `name`."""
    pin = ST.search_table_pin(name)
    return dict(name=pin.name, sha256=pin.sha256)


def _hashes(source):
    original = getattr(source, 'original', source)
    return {getattr(source, 'source_hash', None), getattr(getattr(original, 'metadata', None), 'source_hash', None)} - {None}


def _team_model_path(name):
    return str(ST.DATA / ST.PACK[name]['team_model'][0])


def _descriptor_ok(pin):
    """The pin's descriptor against the trusted registry (cheap; the prior's content is checked when sealed)."""
    try:
        trusted = ST.search_table_pin(pin.name)
    except ValueError:
        return False
    return (trusted.name != ST.DEFAULT_SEARCH_TABLES and pin.sha256 == trusted.sha256 and pin.source_hash == trusted.source_hash
            and pin.k1_prior_sha256 == trusted.k1_prior_sha256 and pin.team_model_sha256 == ST.PACK[trusted.name]['team_model'][1]
            and pin.team_model_path == _team_model_path(trusted.name) and type(pin.k1_prior) is MappingProxyType)


class HomePin(NamedTuple):
    """A declared home set source's facts, carried by its bound source (bind_home). An immutable named tuple; verified only
    when seal_home sealed it (``seal`` is the module's private mark). Every reader, its own identity() included, re-validates
    it in full before it reads a field (_home_ok: the checklist of _home_intact, the descriptor against the lineage and
    search-table registries, and the K1 prior's and the frozen source's content against the lineage's digests)."""
    name: str
    sha256: str                 # the search-table pin's digest
    lineage_sha256: str         # the lineage record's digest (set_source_sha256)
    source_hash: str
    source_rows_sha256: str
    k1_prior: object            # MappingProxyType: species key -> tuple[Fraction, ...] in source order
    k1_prior_sha256: str
    team_model_path: str
    team_model_sha256: str
    binding_sha256: object = None   # the bound source's final binding (set when sealed)
    original: object = None         # the frozen source the home verified (set when sealed)
    seal: object = None

    def identity(self):
        """The compact identity a declared home's requests, responses and READY carry: {name, sha256 (lineage digest)}, read
        from the lineage registry after the record itself is re-validated in full (_verified_home; PinRefusal otherwise)."""
        return home_identity(tuple.__getitem__(_verified_home(self), 0))

    # Rule 9b: no method reaches another through ``self`` (a subclass or a foreign receiver could answer instead); each
    # calls the module's validation, or HomePin's own implementation, by name. Equality and hashing validate first (rule 9;
    # set_source.SetSourceLineage is the precedent): both operands must be home records every reader may read (_home_ok,
    # in full). A malformed record, or another tuple-derived value (a plain tuple of the fields included), REFUSES
    # (PinRefusal); a value that is not tuple-derived compares unequal. A malformed record therefore never equals, hashes
    # like, or finds the dictionary entry of a good one.
    def __eq__(self, other):
        _verified_home(self)
        if type(other) is not HomePin:
            if any(base is tuple for base in type(other).__mro__):
                raise PinRefusal(_HOME_COMPARE_REFUSAL)
            return False
        _verified_home(other)
        return tuple.__eq__(self, other)

    def __ne__(self, other):
        return not HomePin.__eq__(self, other)

    def __hash__(self):
        # The digest and name fields only (the K1 prior is a read-only mapping, which has no hash): records equal field by
        # field have equal digests and names, and a verified record's prior and original hash to its recorded digests.
        record = _verified_home(self)
        return hash(tuple(tuple.__getitem__(record, index) for index, field in enumerate(HomePin._fields)
                          if field not in ('k1_prior', 'original', 'seal')))


# A home record's digest fields and the exact length of each (lowercase hexadecimal); its other str fields are the name
# and the team model path. binding_sha256 is None on a claim and a 64-character digest once sealed.
_HOME_HEX = MappingProxyType({'sha256': 64, 'lineage_sha256': 64, 'source_hash': 16, 'source_rows_sha256': 64,
                              'k1_prior_sha256': 64, 'team_model_sha256': 64})
_HOME_RECORD_REFUSAL = 'UNVERIFIED_HOME_SET_SOURCE: not an intact home record of its declared set source'
_HOME_COMPARE_REFUSAL = 'UNVERIFIED_HOME_SET_SOURCE: a home record is compared only with a home record'


def _hex(value, length):
    return type(value) is str and len(value) == length and all(c in '0123456789abcdef' for c in value)


def _prior_intact(prior):
    """A home's K1 prior in content: exactly a read-only mapping view, non-empty, every key a non-empty str and every row a
    non-empty tuple of exact Fractions (by type identity)."""
    if type(prior) is not MappingProxyType or len(prior) == 0:
        return False
    return all(type(key) is str and key and type(row) is tuple and row and all(type(p) is Fraction for p in row)
               for key, row in prior.items())


def _home_intact(home):
    """The validator checklist for an immutable record (WORKER-RULES.md), in order: the exact class (no subclass), the exact
    length BEFORE any field is read (tuple.__new__ can make an exact instance with an extra or a missing element), the exact
    type of every field, then values: the name non-empty printable ASCII, every digest lowercase hex of its exact length, the
    team model path non-empty, the K1 prior in content (_prior_intact), and the seal state: an unsealed claim has no binding,
    original or seal; a sealed record has a 64-character binding digest, its original and exactly this module's seal."""
    if type(home) is not HomePin or tuple.__len__(home) != len(HomePin._fields):
        return False
    values = {field: tuple.__getitem__(home, index) for index, field in enumerate(HomePin._fields)}
    if any(type(values[field]) is not str for field in ('name', 'team_model_path', *_HOME_HEX)):
        return False
    name = values['name']
    if not (0 < len(name) <= 128 and name.isascii() and name.isprintable() and ' ' not in name and values['team_model_path']
            and all(_hex(values[field], length) for field, length in _HOME_HEX.items()) and _prior_intact(values['k1_prior'])):
        return False
    if values['seal'] is None:
        return values['binding_sha256'] is None and values['original'] is None
    return values['seal'] is _HOME_SEAL and _hex(values['binding_sha256'], 64) and values['original'] is not None


def home_identity(name):
    """The compact {name, sha256} identity of declared home `name`: the pin name and its lineage record's digest, read from
    the lineage registry (never from a home record)."""
    from pokezero import set_source as declared
    record = declared.lineage(name)
    return dict(name=record.pin, sha256=record.sha256)


def home_source_identity(home):
    """(source hash, ordered variant-row digest) of a home: the recorded default constants for the default (None), the
    lineage record's values for a declared home."""
    if home is None:
        return DEFAULT_SOURCE_HASH, DEFAULT_SOURCE_ROWS_SHA256
    from pokezero import set_source as declared
    record = declared.lineage(home)
    return record.source_hash, record.source_rows_sha256


def known_non_default(home):
    """The source hashes refused without a verified world pin under `home`: KNOWN_NON_DEFAULT for the default home; every
    registered pin's but the declared home's (the default pin's included) for a declared one."""
    if home is None:
        return KNOWN_NON_DEFAULT
    own = home_source_identity(home)[0]
    return frozenset(pin.source_hash for pin in ST.SEARCH_TABLE_PINS.values() if pin.source_hash != own)


def _home_descriptor_ok(home):
    """A home record, intact (_home_intact, first), whose descriptor is the values built independently: the lineage record
    and the search-table registry."""
    from pokezero import set_source as declared
    if not _home_intact(home):
        return False
    try:
        record = declared.lineage(home.name)
        trusted = ST.search_table_pin(home.name)
    except ValueError:
        return False
    return (home.sha256 == trusted.sha256 == record.pin_sha256 and home.lineage_sha256 == record.sha256
            and home.source_hash == trusted.source_hash == record.source_hash and home.source_rows_sha256 == record.source_rows_sha256
            and home.k1_prior_sha256 == trusted.k1_prior_sha256 == record.k1_prior_sha256
            and home.team_model_path == _team_model_path(trusted.name) and home.team_model_sha256 == ST.PACK[trusted.name]['team_model'][1]
            and type(home.k1_prior) is MappingProxyType)


# No digest below is memoised by object identity: a held object's nested content can change in place (a read-only view of
# a dict its caller still holds, a source whose attributes are reassigned), so every digest is recomputed from the content
# at every use.


def _prior_digest(prior):
    """The K1 prior digest (set_posterior_law.prior_sha256) of a home's prior, recomputed from its content at every use."""
    from pokezero import set_posterior_law as LAW
    return LAW.prior_sha256(prior)


def _original_digest(original):
    """The payload digest (set_source.source_payload_sha256) of a sealed home's frozen source, recomputed from its content
    at every use; None when its content cannot be read."""
    from pokezero import set_source as declared
    try:
        return declared.source_payload_sha256(original)
    except Exception:   # noqa: BLE001 - content that cannot be read is refused by the caller (no digest)
        return None


def _home_ok(home):
    """Whether `home` is a home record every reader may read: intact and its descriptor the registries' (_home_descriptor_ok),
    its K1 prior's content hashing to the recorded (and lineage) prior digest, and, once sealed, its frozen source's content
    hashing to the lineage's payload digest. An embedded digest is a claim: each is recomputed from the content it names."""
    from pokezero import set_source as declared
    if not _home_descriptor_ok(home):
        return False
    if _prior_digest(home.k1_prior) != home.k1_prior_sha256:
        return False
    return home.seal is None or _original_digest(home.original) == declared.lineage(home.name).source_payload_sha256


def _verified_home(home):
    """`home` after _home_ok; PinRefusal otherwise."""
    if not _home_ok(home):
        raise PinRefusal(_HOME_RECORD_REFUSAL)
    return home


def _binding_digest(source, home):
    """The binding compile_source records for a declared home's own source, recomputed from the source's content (its
    engine namespaces, source hash and variant-row digest) and the home's verified name and lineage digest at every use
    (never memoised: the source's namespaces can change in place); None when the source's content cannot be read."""
    from .device_public_worlds import SCHEMA
    try:
        namespaces = {name: list(values) for name, values in source.vocabulary.items()}
        document = (SCHEMA, source.source_hash, source.source_rows_sha256, namespaces,
                    ('set_source', home.name, home.lineage_sha256))
        return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    except Exception:   # noqa: BLE001 - content that cannot be read is refused by the caller (no digest)
        return None


def home_of(source):
    """The verified home record a bound source carries, None for a source without one (the default home). The record is
    re-validated in full first (_home_ok); a home that is unsealed, malformed, altered in content under a kept digest,
    carried beside a world pin, or not this very source's own (its hashes, rows, binding recomputed from the source's
    content, and the very original the seal holds) is refused."""
    home = getattr(source, 'home', None)
    if home is None:
        return None
    if (not _home_ok(home) or home.seal is not _HOME_SEAL
            or any(type(getattr(source, name, None)) is not str for name in ('source_hash', 'source_rows_sha256', 'binding_sha256'))
            or getattr(source, 'pin', None) is not None or _hashes(source) != {home.source_hash}
            or getattr(source, 'source_rows_sha256', None) != home.source_rows_sha256
            or getattr(source, 'binding_sha256', None) != home.binding_sha256
            or getattr(source, 'original', None) is not home.original
            or _binding_digest(source, home) != home.binding_sha256):
        raise PinRefusal('UNVERIFIED_HOME_SET_SOURCE: the source does not carry its own verified home set source')
    return home


def home_name(source):
    """The declared home set source a bound source carries (None: the default), verified (home_of)."""
    home = home_of(source)
    return None if home is None else home.name


def pin_of(source):
    """The verified pin of a bound world source, None for a default one (a declared home's source is a default one). A
    known non-default source without its verified pin, or a pin that is unsealed, altered, or not this source's own, is
    refused."""
    pin = getattr(source, 'pin', None)
    if pin is None:
        if _hashes(source) & known_non_default(home_name(source)):
            raise PinRefusal('UNVERIFIED_SEARCH_TABLE_SOURCE: a non-default pin\'s source must be bound by search_world_source.bind')
        return None
    if (type(pin) is not WorldPin or pin.verified is not _SEAL or not _descriptor_ok(pin)
            or getattr(source, 'home', None) is not None
            or _hashes(source) != {pin.source_hash} or getattr(source, 'source_rows_sha256', None) != pin.source_rows_sha256
            or getattr(source, 'binding_sha256', None) != pin.binding_sha256 or getattr(source, 'original', None) is not pin.original):
        raise PinRefusal('UNVERIFIED_SEARCH_TABLE_SOURCE: the source does not carry its own verified pin')
    return pin


def check_compile(source, expected_source_hash, world_pin, home=None):
    """compile_source's gate: a known non-default source compiles only with a claim for its pin; a claim only onto its own
    source hash (seal() then verifies everything else). A home claim (bind_home) binds only its own declared set source's
    hash, never beside a world pin (seal_home then verifies everything else)."""
    hashes = _hashes(source) | {expected_source_hash}
    if home is not None:
        if world_pin is not None or not _home_ok(home) or home.seal is not None or hashes != {home.source_hash}:
            raise PinRefusal('UNVERIFIED_HOME_SET_SOURCE: a home claim binds only its own declared set source, without a world pin')
        return
    if world_pin is None:
        if hashes & KNOWN_NON_DEFAULT:
            raise PinRefusal('UNVERIFIED_SEARCH_TABLE_SOURCE: a non-default pin\'s source must be bound by search_world_source.bind')
        return
    if type(world_pin) is not WorldPin or hashes != {world_pin.source_hash} or not _descriptor_ok(world_pin):
        raise PinRefusal('UNVERIFIED_SEARCH_TABLE_SOURCE: a world pin binds only its own registered source')


def seal(claim, *, original, census, binding_sha256):
    """The sealed pin of `claim` for the frozen `original` compile_source built (with its census and final binding), after
    checking every fact against trusted values: the registry descriptor, the prior's digest and coverage, the team model's
    digest, and the ordered variant census and species coverage against the pin's authenticated generator manifest."""
    from pokezero import set_posterior_law as LAW
    from pokezero.determinization import generator_team_rules
    from pokezero.generator_weights import generator_weights_from_payload
    if type(claim) is not WorldPin or not _descriptor_ok(claim):
        raise PinRefusal('UNVERIFIED_SEARCH_TABLE_SOURCE: a world pin binds only its own registered source')
    trusted = ST.search_table_pin(claim.name)
    if original.metadata.source_hash != trusted.source_hash or census['source_rows_sha256'] != claim.source_rows_sha256:
        raise PinRefusal(f'search-table pin {trusted.name}: source differs from its claim')
    manifest = generator_weights_from_payload(original, ST.pack_payload(trusted.name, 'generator_weights'),
                                              ST.PACK[trusted.name]['generator_weights'][1], showdown_commit=trusted.showdown_commit,
                                              executed_sha256=trusted.executed_sha256)
    if set(manifest.species) != set(original.universes):
        raise PinRefusal(f'search-table pin {trusted.name}: species coverage differs from its manifest')
    for key, universe in original.universes.items():
        if tuple(v.variant_id for v in universe.variants) != tuple(manifest.species[key].variant_ids):
            raise PinRefusal(f'search-table pin {trusted.name}: variant order differs from its manifest ({key})')
    prior = MappingProxyType({key: tuple(Fraction(p) for p in row) for key, row in claim.k1_prior.items()})
    if set(prior) != set(original.universes) or LAW.prior_sha256(prior) != trusted.k1_prior_sha256:
        raise PinRefusal(f'search-table pin {trusted.name}: K1 prior differs')
    if generator_team_rules(claim.team_model_path).sha256 != ST.PACK[trusted.name]['team_model'][1]:
        raise PinRefusal(f'search-table pin {trusted.name}: team model differs')
    sealed = WorldPin(trusted.name, trusted.sha256, trusted.source_hash, claim.source_rows_sha256, prior, trusted.k1_prior_sha256,
                      claim.team_model_path, claim.team_model_sha256, binding_sha256, original)
    object.__setattr__(sealed, 'verified', _SEAL)
    return sealed


def seal_home(claim, *, original, census, binding_sha256):
    """The sealed home record of `claim` for the frozen `original` compile_source built (with its census and final binding),
    after checking every fact against values built independently: the lineage and search-table registries, the prior's
    digest and coverage, the team model's digest, and the ordered variant census and species coverage against the pin's
    authenticated generator manifest (as seal() does for a world pin). The claim is re-validated in full first (_home_ok);
    the sealed record is built fresh from the registries' values (never the claim's) and re-validated in full, its frozen
    source's content against the lineage's payload digest."""
    from pokezero import set_posterior_law as LAW, set_source as declared
    from pokezero.determinization import generator_team_rules
    from pokezero.generator_weights import generator_weights_from_payload
    if not _home_ok(claim) or claim.seal is not None:
        raise PinRefusal('UNVERIFIED_HOME_SET_SOURCE: a home claim binds only its own declared set source, without a world pin')
    record = declared.lineage(claim.name)
    trusted = ST.search_table_pin(record.pin)
    if original.metadata.source_hash != record.source_hash or census['source_rows_sha256'] != record.source_rows_sha256:
        raise PinRefusal(f'home set source {claim.name}: source differs from its lineage')
    manifest = generator_weights_from_payload(original, ST.pack_payload(trusted.name, 'generator_weights'),
                                              ST.PACK[trusted.name]['generator_weights'][1], showdown_commit=trusted.showdown_commit,
                                              executed_sha256=trusted.executed_sha256)
    if set(manifest.species) != set(original.universes):
        raise PinRefusal(f'home set source {claim.name}: species coverage differs from its manifest')
    for key, universe in original.universes.items():
        if tuple(v.variant_id for v in universe.variants) != tuple(manifest.species[key].variant_ids):
            raise PinRefusal(f'home set source {claim.name}: variant order differs from its manifest ({key})')
    prior = MappingProxyType({key: tuple(Fraction(p) for p in row) for key, row in claim.k1_prior.items()})
    if set(prior) != set(original.universes) or LAW.prior_sha256(prior) != record.k1_prior_sha256:
        raise PinRefusal(f'home set source {claim.name}: K1 prior differs')
    if generator_team_rules(_team_model_path(trusted.name)).sha256 != ST.PACK[trusted.name]['team_model'][1]:
        raise PinRefusal(f'home set source {claim.name}: team model differs')
    sealed = HomePin(record.pin, trusted.sha256, record.sha256, record.source_hash, record.source_rows_sha256, prior,
                     record.k1_prior_sha256, _team_model_path(trusted.name), ST.PACK[trusted.name]['team_model'][1],
                     binding_sha256, original, _HOME_SEAL)
    return _verified_home(sealed)


def refuse_device(source):
    """Device public-world samplers, detach paths and device tables read B2 masks by position: never another pin's source
    (a declared home's own source is its server's default)."""
    if getattr(source, 'pin', None) is not None or _hashes(source) & known_non_default(home_name(source)):
        raise PinRefusal('device public worlds serve the default search-table pin only')


def bind(name, showdown_root, metadata, *, cache_dir=None):
    """The bound world source of non-default pin `name` from its built checkout (verified loader, then a sealed claim)."""
    from pokezero import v5_contract
    from pokezero.determinization import generator_team_rules
    from . import device_public_worlds
    tables = ST.world_tables(name, showdown_root, cache_dir=cache_dir)   # verified: files, commit, executed build, source hash
    pin = tables.pin
    if pin.name == ST.DEFAULT_SEARCH_TABLES or pin != ST.search_table_pin(pin.name):
        raise PinRefusal('bind serves a registered non-default search-table pin only')
    census = v5_contract.source_variant_census(tables.source)
    claim = WorldPin(pin.name, pin.sha256, pin.source_hash, census['source_rows_sha256'],
                     MappingProxyType({k: tuple(v) for k, v in tables.k1_prior.items()}), pin.k1_prior_sha256,
                     tables.team_model_path, generator_team_rules(tables.team_model_path).sha256)
    return device_public_worlds.compile_source(tables.source, metadata, expected_source_hash=pin.source_hash,
                                               expected_source_rows_sha256=census['source_rows_sha256'], world_pin=claim)


def bind_home(name, *, set_source_root, mechanics_root, metadata):
    """(tables, vocabulary document, bound source) of declared home set source `name`. It takes the name and the two checkout
    roots, never tables: ONE set_source.load of the pin's checkout against the mechanics checkout, called here
    (set_source.load_with_vocabulary_document: every table rebuilt and compared with the lineage record, and the lineage's
    runtime vocabulary document recomputed from the vocabulary just loaded), and the source just loaded compiled with a home
    claim that compile_source seals (seal_home). A malformed name refuses (SetSourceError) before any checkout is read."""
    from pokezero import set_source as declared, v5_contract
    from pokezero.determinization import generator_team_rules
    from . import device_public_worlds
    record = declared.lineage(name)
    tables, document = declared.load_with_vocabulary_document(record.pin, set_source_root=set_source_root,
                                                              mechanics_root=mechanics_root)
    source = tables.world.source
    trusted = ST.search_table_pin(record.pin)
    census = v5_contract.source_variant_census(source)
    claim = HomePin(record.pin, trusted.sha256, record.sha256, record.source_hash, census['source_rows_sha256'],
                    MappingProxyType({k: tuple(Fraction(p) for p in v) for k, v in tables.world.k1_prior.items()}),
                    trusted.k1_prior_sha256, tables.world.team_model_path,
                    generator_team_rules(tables.world.team_model_path).sha256)
    bound = device_public_worlds.compile_source(source, metadata, expected_source_hash=record.source_hash,
                                                expected_source_rows_sha256=record.source_rows_sha256, home=claim)
    return tables, document, bound


_ENCODER_BINDINGS = {}


def _catalog_binding(catalog_source):
    device = getattr(catalog_source, 'device', None)
    binding = getattr(device, 'binding', None)
    if binding is None:
        return None
    import numpy as np
    return hashlib.sha256(np.asarray(binding).tobytes()).hexdigest()


def _genuine_home_encoder(encoder_source, home):
    """Whether `encoder_source` is a genuine bound source of `home` (None: the default): unpinned, the home's source hash
    and ordered census (home_source_identity: the recorded default constants, or the lineage record's values)."""
    expected_hash, expected_rows = home_source_identity(home)
    return (encoder_source is not None and getattr(encoder_source, 'pin', _ABSENT) is None
            and _hashes(encoder_source) == {expected_hash}
            and getattr(encoder_source, 'source_rows_sha256', None) == expected_rows)


def _encoder_home(encoder_source):
    """(home, problem): the home an encoder source carries (home_name), or a problem when its home record is not verified."""
    try:
        return home_name(encoder_source), None
    except PinRefusal as error:
        return None, str(error)


def admit_encoder(catalog, encoder_source):
    """The encoder axis for a pinned world source: a genuine encoder source of the server's home (the default, or the
    declared home the encoder source carries), a catalog whose compiled source binding is that encoder source's own
    (public_belief.compile_source of its original, computed once), and law 3."""
    problems = []
    home, problem = _encoder_home(encoder_source)
    if problem is not None:
        problems.append(problem)
    elif not _genuine_home_encoder(encoder_source, home):
        problems.append('the encoder source must be the genuine default-bound source' if home is None else
                        f'the encoder source must be the genuine bound source of its home set source {home}')
    else:
        key = id(encoder_source.original)
        held = _ENCODER_BINDINGS.get(key)
        if held is None or held[0] is not encoder_source.original:
            from . import public_belief
            held = _ENCODER_BINDINGS[key] = (encoder_source.original,
                                             _catalog_binding(public_belief.compile_source(encoder_source.original)))
        if _catalog_binding(getattr(catalog, 'source', None)) != held[1]:
            problems.append('the catalog must be compiled from the genuine default encoder source' if home is None else
                            f'the catalog must be compiled from the genuine encoder source of its home set source {home}')
    if getattr(getattr(catalog, 'masks', None), 'set_posterior_law', None) != 3:
        problems.append('the catalog must declare set_posterior_law 3')
    return problems


def _catalog_home(catalog):
    """The home a catalog's compiled source names: the declared set source whose lineage has its source hash, else None."""
    from pokezero import set_source as declared
    hashes = _hashes(getattr(catalog, 'source', None))
    return declared.name_of_source_hash(next(iter(hashes))) if len(hashes) == 1 else None


def admit(source, *, catalog, world_prior, encoder_source=_ABSENT, joint_plan=None, law_state=None, truth=None,
          condition=None, experimental_public_level_worlds=False, joint_generator=False, allow_oracle=False):
    """The verified pin of `source` when its worlds may be drawn in this configuration, None for a default source (and
    nothing else is checked but the encoder source's home record, when it carries one; a declared home's own source is a
    default source). Another pin requires a catalog compiled
    from the server's home source (where the encoder source is given, its home and its compiled binding against that genuine
    source's; else the home the catalog's source names), a world pin other than the home, declared law 3, world prior
    model, law3 or law3-uncapped, and no joint plan or generator, law snapshot, oracle roster or condition, or public-level
    mode."""
    pin = pin_of(source)
    if pin is None:
        if encoder_source is not _ABSENT:
            home_name(encoder_source)   # a malformed or unverified home record on the encoder source refuses; nothing else runs
        return None
    problems = []
    home = _encoder_home(encoder_source)[0] if encoder_source is not _ABSENT else _catalog_home(catalog)
    if _hashes(getattr(catalog, 'source', None)) != {home_source_identity(home)[0]}:
        problems.append('the catalog must be bound to the default search tables' if home is None else
                        f'the catalog must be bound to the search tables of its home set source {home}')
    if home is not None and pin.source_hash == home_source_identity(home)[0]:
        problems.append(f'the world pin must not be the home set source {home}: the home\'s worlds are its own source\'s')
    if encoder_source is not _ABSENT:
        if encoder_source is source:
            problems.append('the encoder source must be separate from the world source')
        problems.extend(p for p in admit_encoder(catalog, encoder_source) if p not in problems)
    elif getattr(getattr(catalog, 'masks', None), 'set_posterior_law', None) != 3:
        problems.append('the catalog must declare set_posterior_law 3')
    if world_prior not in SUPPORTED_PRIORS:
        problems.append(f'the world prior must be one of {SUPPORTED_PRIORS}, not {world_prior!r}')
    for label, value in (('a joint plan', joint_plan), ('a law snapshot', law_state), ('an oracle roster', truth),
                         ('an oracle condition', condition)):
        if value is not None:
            problems.append(f'{label} is not served')
    for label, value in (('public-level worlds', experimental_public_level_worlds), ('joint generation', joint_generator),
                         ('oracle requests', allow_oracle)):
        if value:
            problems.append(f'{label} are not served')
    if problems:
        raise PinRefusal(f'SEARCH_TABLE_MODE_NOT_SUPPORTED ({pin.name}): ' + '; '.join(problems))
    return pin


def request_field(source):
    """The request field a client sends to the server of `source`: {} for a default source."""
    pin = pin_of(source)
    return {} if pin is None else {REQUEST_KEY: pin.identity()}


def request_problem(request, source):
    """Why `request` may not be served by the server of `source`, or None (module docstring). A declared home's own world
    source serves requests naming no search tables (never the default pin's)."""
    served = pin_of(source)
    sent = request.get(REQUEST_KEY, _ABSENT) if isinstance(request, dict) else _ABSENT
    if served is None:
        home = home_name(source)
        if sent is _ABSENT or (home is None and sent == compact_identity(ST.DEFAULT_SEARCH_TABLES)):
            return None
        if home is None:
            return 'SEARCH_TABLES_NOT_SERVED: this server serves the default search tables'
        return f'SEARCH_TABLES_NOT_SERVED: this server serves the search tables of its home set source {home}'
    if sent != served.identity():
        return f'SEARCH_TABLES_REQUIRED: this server serves search tables {served.name}; a request must name them exactly'
    return None


def _served_home(home, mechanics_revision):
    """The home object a server whose root encoder is built on `home` under `mechanics_revision` (pokezero
    .mechanics_revision; None: the champion's) carries: None for the default home; else home_identity(home), plus the
    mechanics revision only when declared, so an undeclared server's object is exactly as before. The default set source
    on a declared mechanics revision is refused by name (mechanics_revision.require_supported) before anything is read."""
    from pokezero import mechanics_revision as declared_mechanics
    mechanics = declared_mechanics.check(mechanics_revision, context='search server home')
    declared_mechanics.require_supported(home, mechanics, context='search server home')
    if home is None:
        return None
    identity = home_identity(home)
    if mechanics is not None:
        identity[declared_mechanics.KEY] = mechanics
    return identity


def home_field(home, mechanics_revision=None):
    """The request field a client of a server whose home is `home` (under `mechanics_revision`, None: the champion's)
    sends: {} for the default home; the mechanics revision joins the home object only when declared."""
    served = _served_home(home, mechanics_revision)
    return {} if served is None else {HOME_KEY: served}


def home_problem(request, home, mechanics_revision=None):
    """Why `request` may not be served by a server whose root encoder is built on `home` (None: the default) under
    `mechanics_revision` (None: the champion's), or None. A declared home serves only requests naming it exactly
    (home_identity, from the lineage registry, and the declared mechanics revision, when there is one). The default home
    is never asked: its servers keep their historical request contract (the key is unexpected there)."""
    served = _served_home(home, mechanics_revision)
    if served is None:
        return None
    sent = request.get(HOME_KEY, _ABSENT) if isinstance(request, dict) else _ABSENT
    if sent != served:
        from pokezero import mechanics_revision as declared_mechanics
        return (f'SET_SOURCE_REQUIRED: this server\'s root encoder is built on set source {home} (mechanics revision '
                f'{declared_mechanics.describe(mechanics_revision)}); a request must name both exactly'
                if mechanics_revision is not None else
                f'SET_SOURCE_REQUIRED: this server\'s root encoder is built on set source {home}; a request must name it '
                'exactly')
    return None
