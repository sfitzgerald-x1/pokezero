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
served archive. A declared home's source is bound by bind_home from set_source.load's verified tables and carries a sealed
HomePin (an immutable named tuple; the seal is checked by home_of at every use against values built independently from
the lineage registry and the search-table registry). For such a source "default" means "home": pin_of treats it as a
default source, the known non-default hashes are every registered pin's but the home's (known_non_default), the genuine
encoder is the home's (its source hash and variant-row digest taken from the lineage record), and the home's K1 prior and
team model (search_tables.world_tables of the home pin) replace the module defaults (phase_d_protocol_world). A request
to a declared home names it exactly (home_problem: HOME_KEY with home_identity); a default server's requests are unchanged.

Threat model. These checks protect against accidental misuse through the public constructors and entry points with
honestly constructed objects. Deliberate in-process forgery is out of scope, not fixed: rewriting fields of verified
objects beyond what the seal, binding and encoder checks catch (for example object.__setattr__ on a frozen record),
relabelling hashes before compilation, private attribute writes, long-lived shared memos with recycled object ids, and
hand-edited law snapshot rows.
"""
import hashlib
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
    when seal_home sealed it (``seal`` is the module's private mark) and home_of re-checks every descriptor field against the
    lineage and search-table registries at each use."""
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
        """The compact identity a declared home's requests, responses and READY carry: {name, sha256 (lineage digest)}."""
        return home_identity(self.name)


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
    """A home record's descriptor against values built independently: the lineage record and the search-table registry."""
    from pokezero import set_source as declared
    if type(home) is not HomePin:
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


_HOME_PRIORS = {}   # id(prior) -> (prior, its LAW.prior_sha256): each sealed prior's digest computed once, the object held


def _prior_digest(prior):
    from pokezero import set_posterior_law as LAW
    held = _HOME_PRIORS.get(id(prior))
    if held is None or held[0] is not prior:
        held = _HOME_PRIORS[id(prior)] = (prior, LAW.prior_sha256(prior))
    return held[1]


def home_of(source):
    """The verified home record a bound source carries, None for a source without one (the default home). A home that is
    unsealed, altered, carried beside a world pin, or not this very source's own is refused."""
    home = getattr(source, 'home', None)
    if home is None:
        return None
    if (type(home) is not HomePin or home.seal is not _HOME_SEAL or not _home_descriptor_ok(home)
            or getattr(source, 'pin', None) is not None or _hashes(source) != {home.source_hash}
            or getattr(source, 'source_rows_sha256', None) != home.source_rows_sha256
            or getattr(source, 'binding_sha256', None) != home.binding_sha256 or home.binding_sha256 is None
            or getattr(source, 'original', None) is not home.original or home.original is None
            or _prior_digest(home.k1_prior) != home.k1_prior_sha256):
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
        if (world_pin is not None or type(home) is not HomePin or home.seal is not None or not _home_descriptor_ok(home)
                or hashes != {home.source_hash}):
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
    authenticated generator manifest (as seal() does for a world pin)."""
    from pokezero import set_posterior_law as LAW
    from pokezero.determinization import generator_team_rules
    from pokezero.generator_weights import generator_weights_from_payload
    if type(claim) is not HomePin or claim.seal is not None or not _home_descriptor_ok(claim):
        raise PinRefusal('UNVERIFIED_HOME_SET_SOURCE: a home claim binds only its own declared set source, without a world pin')
    expected_hash, expected_rows = home_source_identity(claim.name)
    trusted = ST.search_table_pin(claim.name)
    if original.metadata.source_hash != expected_hash or census['source_rows_sha256'] != expected_rows:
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
    if set(prior) != set(original.universes) or LAW.prior_sha256(prior) != home_source_identity_prior(claim.name):
        raise PinRefusal(f'home set source {claim.name}: K1 prior differs')
    if generator_team_rules(claim.team_model_path).sha256 != ST.PACK[trusted.name]['team_model'][1]:
        raise PinRefusal(f'home set source {claim.name}: team model differs')
    return claim._replace(k1_prior=prior, binding_sha256=binding_sha256, original=original, seal=_HOME_SEAL)


def home_source_identity_prior(home):
    """The K1 prior digest a declared home's lineage records."""
    from pokezero import set_source as declared
    return declared.lineage(home).k1_prior_sha256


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


def bind_home(tables, metadata):
    """The bound source of a declared home set source: `tables` are set_source.load's (every table rebuilt from the pin's
    checkout and compared with its lineage record), compiled with a home claim that compile_source seals (seal_home)."""
    from pokezero import set_source as declared, v5_contract
    from pokezero.determinization import generator_team_rules
    from . import device_public_worlds
    if type(tables) is not declared.SetSourceTables:
        raise PinRefusal('bind_home serves the verified tables of a declared set source (set_source.load) only')
    record = declared.lineage(tables.name)
    trusted = ST.search_table_pin(record.pin)
    census = v5_contract.source_variant_census(tables.source)
    claim = HomePin(record.pin, trusted.sha256, record.sha256, record.source_hash, census['source_rows_sha256'],
                    MappingProxyType({k: tuple(v) for k, v in tables.world.k1_prior.items()}), trusted.k1_prior_sha256,
                    tables.world.team_model_path, generator_team_rules(tables.world.team_model_path).sha256)
    return device_public_worlds.compile_source(tables.source, metadata, expected_source_hash=record.source_hash,
                                               expected_source_rows_sha256=record.source_rows_sha256, home=claim)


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
    nothing else is checked; a declared home's own source is a default source). Another pin requires a catalog compiled
    from the server's home source (where the encoder source is given, its home and its compiled binding against that genuine
    source's; else the home the catalog's source names), a world pin other than the home, declared law 3, world prior
    model, law3 or law3-uncapped, and no joint plan or generator, law snapshot, oracle roster or condition, or public-level
    mode."""
    pin = pin_of(source)
    if pin is None:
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


def home_field(home):
    """The request field a client of a server whose home is `home` sends: {} for the default home."""
    return {} if home is None else {HOME_KEY: home_identity(home)}


def home_problem(request, home):
    """Why `request` may not be served by a server whose root encoder is built on `home` (None: the default), or None. A
    declared home serves only requests naming it exactly (home_identity, from the lineage registry). The default home is
    never asked: its servers keep their historical request contract (the key is unexpected there)."""
    if home is None:
        return None
    sent = request.get(HOME_KEY, _ABSENT) if isinstance(request, dict) else _ABSENT
    if sent != home_identity(home):
        return (f'SET_SOURCE_REQUIRED: this server\'s root encoder is built on set source {home}; a request must name it '
                'exactly')
    return None
