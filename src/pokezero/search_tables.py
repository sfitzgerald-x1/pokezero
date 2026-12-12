"""Versioned search-side set-table pins.

A search-table pin names one Showdown commit whose Gen 3 random-battle tables (``sets.json``) and
generator (``teams.ts`` and its built ``teams.js``) move together, plus the version of this
repository's port of that generator's rules (``randbat.GEN3_RULES``). ``pinned`` is the commit every
model input, training run and evaluation is built on; it stays the default everywhere. Another pin
is selected only explicitly, and only for search-side consumers (world construction and the
evidence that weights it); nothing here changes any model input.

Nothing reads a pin at runtime yet. ``verify_root`` refuses a Showdown checkout whose table and
generator files differ from the pin's recorded digests, so a source loaded under a pin is exactly
the source the pin names.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from .generator_weights import EXECUTED_PIN, SHOWDOWN_PIN
from .randbat import GEN3_RULES_24C80EEF, GEN3_RULES_F76228A1, Gen3RandbatSource, load_gen3_randbat_source_cached

SETS = 'data/random-battles/gen3/sets.json'
GENERATOR = 'data/random-battles/gen3/teams.ts'
BUILT_GENERATOR = 'dist/data/random-battles/gen3/teams.js'
DEFAULT_SEARCH_TABLES = 'pinned'


@dataclass(frozen=True)
class SearchTablePin:
    name: str
    showdown_commit: str
    rules: str
    sets_sha256: str
    generator_sha256: str
    built_generator_sha256: str
    executed_sha256: str

    def identity(self) -> dict[str, str]:
        """Every field: the document a binding, header or receipt records for this pin."""
        return dict(self.__dict__)

    @property
    def sha256(self) -> str:
        return hashlib.sha256(repr(sorted(self.identity().items())).encode()).hexdigest()


SEARCH_TABLE_PINS = MappingProxyType({
    'pinned': SearchTablePin(
        name='pinned', showdown_commit=SHOWDOWN_PIN, rules=GEN3_RULES_F76228A1,
        sets_sha256='367bf8b3a45700aa6c0bc44089b8a4db623dd909f88d7fc2935a066418d3d4cb',
        generator_sha256='c41f6a1e60688d29cfdc1171028b17c3b7bc75e205c956d84d012e78ec2e0a67',
        built_generator_sha256='b4db5c8a2bc7e5fc0d523649433da2085613061723dbddbd2c75d715c11494d3',
        executed_sha256=EXECUTED_PIN),
    'sets-24c80eef': SearchTablePin(
        name='sets-24c80eef', showdown_commit='24c80eefdadc02bbcac1d3a3e69c9f89dad244f7', rules=GEN3_RULES_24C80EEF,
        sets_sha256='cffa624ce30795754307b805a81ca65736c3de1416cd96dc6ff1c02c1cbfaa19',
        generator_sha256='4511caf63fd0c28182264ffdd25117f2698fbb9d240f69f19fdee0676596a6f1',
        built_generator_sha256='008c886906e480e7df1573411d8f44686ab2f98df0802774c8c49436fc24fcfa',
        executed_sha256='79911428138a81444414ec2f235cfcfddad5f9610c639fbe3c1ffcb368b4a7cd'),
})


DATA = Path(__file__).with_name('data')
# Generator tables derived offline for each pin (scripts/search_tables_generate.cjs): exact per-variant P1 weights
# over the variant list exported under the pin's rules, and the joint team model. The pinned files are the
# existing tables every current consumer reads; they are listed here only so a pin names all of its parts.
PACK = MappingProxyType({
    'pinned': MappingProxyType({
        'generator_weights': ('gen3_generator_weights.json', '22c41e107150650a76d274946acad097a14d017806f9c07d472e3565b1df2528'),
        'team_model': ('gen3_team_model.json', '74d83850ba3cb47ced59caa136e2775d8dc6d7ee664e06dd8e3e80dce35d7aa9'),
    }),
    'sets-24c80eef': MappingProxyType({
        'generator_weights': ('gen3_generator_weights-24c80eef.json',
                              '5d58b2631adf7dda32d5abdebec2b77e7cf9eb8da86700915158b32e57df479e'),
        'team_model': ('gen3_team_model-24c80eef.json', 'e26b323f0d62c71bdb17a203157821bb6acf193c8b95fe86b1d1456fd9fc1655'),
    }),
})


def pack_payload(name: str, kind: str) -> dict:
    """A pin's derived table, after checking its self-hash, its recorded hash and its commit/build binding."""
    pin = search_table_pin(name)
    filename, expected = PACK[name][kind]
    payload = json.loads((DATA / filename).read_text())
    digest = payload.pop('sha256')
    if digest != expected or digest != hashlib.sha256(json.dumps(payload, separators=(',', ':'), ensure_ascii=False).encode()).hexdigest():
        raise ValueError(f'search-table pin {name}: {kind} hash mismatch')
    if payload['showdown_commit'] != pin.showdown_commit or payload['executed_sha256'] != pin.executed_sha256:
        raise ValueError(f'search-table pin {name}: {kind} is bound to another generator build')
    return payload


def search_table_pin(name: str) -> SearchTablePin:
    try:
        return SEARCH_TABLE_PINS[name]
    except KeyError:
        raise ValueError(f'unknown search-table pin: {name!r}') from None


def verify_root(name: str, showdown_root: Path | str) -> SearchTablePin:
    """The pin, after checking the checkout's table and generator files byte for byte against it."""
    pin = search_table_pin(name)
    root = Path(showdown_root).expanduser().resolve()
    for relative, expected in ((SETS, pin.sets_sha256), (GENERATOR, pin.generator_sha256),
                               (BUILT_GENERATOR, pin.built_generator_sha256)):
        path = root / relative
        if not path.is_file():
            raise ValueError(f'search-table pin {name}: missing {relative}')
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'search-table pin {name}: {relative} differs from the pinned file')
    return pin


def load_source(name: str, showdown_root: Path | str) -> Gen3RandbatSource:
    """The randbat source of a verified checkout, enumerated under the pin's generator rules."""
    pin = verify_root(name, showdown_root)
    return load_gen3_randbat_source_cached(showdown_root, rules=pin.rules)
