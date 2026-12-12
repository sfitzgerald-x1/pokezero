"""Another search-table pin's bound world source (pokezero.search_tables, docs/search_tables.md).

The pin is intrinsic to the bound source. bind() is the ONLY way to obtain a bound world source of a non-default pin: it
loads the pin's tables through the verified offline loader (files, commit, executed build, source hash), checks the ordered
variant census and species coverage against the pin's authenticated generator manifest, and freezes the verified facts
(the K1 prior, the team model) into a sealed WorldPin that device_public_worlds.compile_source binds into the source and
its binding. There is no registry and no caller-supplied registration.

pin_of(source) is the verified pin of a bound source, None for a default source; a source whose hash is a known non-default
pin's but which carries no verified pin is refused wherever it is met. admit() is the one admission check for another
pin's worlds (constructor, world range, direct materialisation); with no pin it returns None and nothing else is checked,
so every default path is the historical one. Device samplers and detach paths refuse any pinned source (refuse_device).
request_problem() is the request contract: a non-default server serves only requests naming its exact pin; a default
server refuses a request naming another pin.
"""
from dataclasses import dataclass, field
from fractions import Fraction
from types import MappingProxyType

from pokezero import search_tables as ST

DEFAULT_SOURCE_HASH = ST.SEARCH_TABLE_PINS[ST.DEFAULT_SEARCH_TABLES].source_hash
KNOWN_NON_DEFAULT = frozenset(pin.source_hash for name, pin in ST.SEARCH_TABLE_PINS.items()
                              if name != ST.DEFAULT_SEARCH_TABLES)
SUPPORTED_PRIORS = ('model', 'law3', 'law3-uncapped')
REQUEST_KEY = 'search_tables'
_SEAL = object()
_ABSENT = object()


class PinRefusal(ValueError):
    """A source, request or mode that another pin's worlds cannot serve."""


@dataclass(frozen=True, eq=False)
class WorldPin:
    """The verified, immutable facts of a non-default pin a bound world source carries. Created only by bind()."""
    name: str
    sha256: str
    source_hash: str
    source_rows_sha256: str
    k1_prior: object          # MappingProxyType: species key -> tuple[Fraction, ...] in source order
    k1_prior_sha256: str
    team_model_path: str
    team_model_sha256: str
    seal: object = field(default=None, repr=False)

    def __post_init__(self):
        if self.seal is not _SEAL:
            raise PinRefusal('a world pin is created only by search_world_source.bind')

    def identity(self):
        return dict(name=self.name, sha256=self.sha256)


def _hashes(source):
    original = getattr(source, 'original', source)
    return {getattr(source, 'source_hash', None), getattr(getattr(original, 'metadata', None), 'source_hash', None)} - {None}


def pin_of(source):
    """The verified pin of a bound world source, None for a default one. A known non-default source without its verified
    pin, or a pin that does not belong to the source it sits on, is refused."""
    pin = getattr(source, 'pin', None)
    if pin is None:
        if _hashes(source) & KNOWN_NON_DEFAULT:
            raise PinRefusal('UNVERIFIED_SEARCH_TABLE_SOURCE: a non-default pin\'s source must be bound by search_world_source.bind')
        return None
    if (type(pin) is not WorldPin or pin.seal is not _SEAL or _hashes(source) != {pin.source_hash}
            or getattr(source, 'source_rows_sha256', None) != pin.source_rows_sha256):
        raise PinRefusal('UNVERIFIED_SEARCH_TABLE_SOURCE: the source does not carry its own verified pin')
    return pin


def check_compile(source, expected_source_hash, world_pin):
    """compile_source's gate: a known non-default source compiles only with its verified pin; a pin only onto its own source."""
    hashes = _hashes(source) | {expected_source_hash}
    if world_pin is None:
        if hashes & KNOWN_NON_DEFAULT:
            raise PinRefusal('UNVERIFIED_SEARCH_TABLE_SOURCE: a non-default pin\'s source must be bound by search_world_source.bind')
        return
    if type(world_pin) is not WorldPin or world_pin.seal is not _SEAL or hashes != {world_pin.source_hash}:
        raise PinRefusal('UNVERIFIED_SEARCH_TABLE_SOURCE: a world pin binds only its own verified source')


def refuse_device(source):
    """Device public-world samplers and detach paths read B2 masks by position: never another pin's source."""
    if getattr(source, 'pin', None) is not None or _hashes(source) & KNOWN_NON_DEFAULT:
        raise PinRefusal('device public worlds serve the default search-table pin only')


def bind(name, showdown_root, metadata, *, cache_dir=None):
    """The bound world source of non-default pin `name` from its built checkout: the only way to obtain one."""
    from pokezero import set_posterior_law as LAW, v5_contract
    from pokezero.determinization import generator_team_rules
    from pokezero.generator_weights import generator_weights_from_payload
    from . import device_public_worlds
    tables = ST.world_tables(name, showdown_root, cache_dir=cache_dir)   # verified: files, commit, executed build, source hash
    pin = tables.pin
    if pin.name == ST.DEFAULT_SEARCH_TABLES or pin != ST.search_table_pin(pin.name):
        raise PinRefusal('bind serves a registered non-default search-table pin only')
    source = tables.source
    if source.metadata.source_hash != pin.source_hash:
        raise PinRefusal(f'search-table pin {pin.name}: source hash differs')
    # The ordered variant census against the pin's authenticated manifest: the pack's generator table lists every species'
    # variant ids in source order (its bytes are hash-checked); the loader refuses any species whose order differs.
    manifest = generator_weights_from_payload(source, ST.pack_payload(pin.name, 'generator_weights'),
                                              ST.PACK[pin.name]['generator_weights'][1], showdown_commit=pin.showdown_commit,
                                              executed_sha256=pin.executed_sha256)
    if set(manifest.species) != set(source.universes):
        raise PinRefusal(f'search-table pin {pin.name}: species coverage differs from its manifest')
    for key, universe in source.universes.items():
        if tuple(v.variant_id for v in universe.variants) != tuple(manifest.species[key].variant_ids):
            raise PinRefusal(f'search-table pin {pin.name}: variant order differs from its manifest ({key})')
    prior = MappingProxyType({key: tuple(Fraction(p) for p in row) for key, row in tables.k1_prior.items()})
    if set(prior) != set(source.universes) or LAW.prior_sha256(prior) != pin.k1_prior_sha256:
        raise PinRefusal(f'search-table pin {pin.name}: K1 prior differs')
    team = generator_team_rules(tables.team_model_path).sha256
    if team != ST.PACK[pin.name]['team_model'][1]:
        raise PinRefusal(f'search-table pin {pin.name}: team model differs')
    census = v5_contract.source_variant_census(source)
    world_pin = WorldPin(pin.name, pin.sha256, pin.source_hash, census['source_rows_sha256'], prior, pin.k1_prior_sha256,
                         tables.team_model_path, team, seal=_SEAL)
    return device_public_worlds.compile_source(source, metadata, expected_source_hash=pin.source_hash,
                                               expected_source_rows_sha256=census['source_rows_sha256'], world_pin=world_pin)


def admit(source, *, catalog, world_prior, encoder_source=_ABSENT, joint_plan=None, law_state=None, truth=None,
          condition=None, experimental_public_level_worlds=False, joint_generator=False, allow_oracle=False):
    """The verified pin of `source` when its worlds may be drawn in this configuration, None for a default source (and
    nothing else is checked). Another pin requires: a default-bound catalog (and, where given, a default-bound encoder source
    that is not the world source), declared law 3, world prior model, law3 or law3-uncapped, and no joint plan or generator,
    law snapshot, oracle roster or condition, or public-level mode."""
    pin = pin_of(source)
    if pin is None:
        return None
    problems = []
    if _hashes(getattr(catalog, 'source', None)) != {DEFAULT_SOURCE_HASH}:
        problems.append('the catalog must be bound to the default search tables')
    if encoder_source is not _ABSENT:
        if (encoder_source is source or getattr(encoder_source, 'pin', None) is not None
                or _hashes(encoder_source) != {DEFAULT_SOURCE_HASH}):
            problems.append('the encoder source must be the default-bound source, separate from the world source')
    if getattr(getattr(catalog, 'masks', None), 'set_posterior_law', None) != 3:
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
    """Why `request` may not be served by the server of `source`, or None (module docstring)."""
    served = pin_of(source)
    sent = request.get(REQUEST_KEY, _ABSENT) if isinstance(request, dict) else _ABSENT
    if served is None:
        default = ST.search_table_pin(ST.DEFAULT_SEARCH_TABLES)
        if sent is _ABSENT or sent == dict(name=default.name, sha256=default.sha256):
            return None
        return 'SEARCH_TABLES_NOT_SERVED: this server serves the default search tables'
    if sent != served.identity():
        return f'SEARCH_TABLES_REQUIRED: this server serves search tables {served.name}; a request must name them exactly'
    return None
