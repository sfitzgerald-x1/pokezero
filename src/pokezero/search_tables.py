"""Versioned search-side set-table pins.

A search-table pin names one Showdown commit whose Gen 3 random-battle tables (``sets.json``) and
generator (``teams.ts`` and its built ``teams.js``) move together, plus the version of this
repository's port of that generator's rules (``randbat.GEN3_RULES``). ``pinned`` is the commit the model's
encoder, training runs and evaluations are built on; it stays the default everywhere. Another pin
is selected only explicitly, and only for search-side world construction.

The search server can draw its hidden worlds from another pin under law 3 only, with the root encoder on the default tables
(docs/search_tables.md: what stays invariant and what is world-dependent); world_tables loads and verifies a pin's world
tables. ``load_source`` binds a checkout to a pin in four ways and
refuses otherwise: the table and generator files byte for byte; the checkout's git commit when it is
a git checkout; the executed generator build, which is every JS/JSON file the Gen 3 generator actually
loads, including inherited generators and dependencies (``EXECUTED_DIGEST_SCRIPT``, the same definition as
``executedDigest`` in ``scripts/gen3_generator_weights.cjs``); and the source hash of the enumerated
universe, which covers the table files, the built simulator and data sources and the resolved Gen 3 dex
(``randbat._source_hash``, unchanged). Every file this module reads goes through one strict loader: a bounded read, no
duplicate keys or non-finite numbers, bounded integers and depth, a validated shape, and every
parse or filesystem failure refused as ``SearchTableError``.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import selectors
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .generator_weights import EXECUTED_PIN, SHOWDOWN_PIN
from .randbat import GEN3_RULES_24C80EEF, GEN3_RULES_F76228A1, Gen3RandbatSource
from .set_posterior_tables import K1_PRIOR_SHA256

SETS = 'data/random-battles/gen3/sets.json'
GENERATOR = 'data/random-battles/gen3/teams.ts'
BUILT_GENERATOR = 'dist/data/random-battles/gen3/teams.js'
DEFAULT_SEARCH_TABLES = 'pinned'
KINDS = ('generator_weights', 'team_model', 'p1_contexts')
MAX_FILE_BYTES = 4 * 1024 * 1024
MAX_DEPTH = 8
MAX_INTEGER_DIGITS = 64
MAX_SUBPROCESS_OUTPUT = 1024 * 1024   # bytes of stdout + stderr a verification subprocess may produce


class SearchTableError(ValueError):
    """Every refusal of this module: unknown pins or kinds, a checkout or table that is not the pin's."""


@dataclass(frozen=True)
class SearchTablePin:
    name: str
    showdown_commit: str
    rules: str
    sets_sha256: str
    generator_sha256: str
    built_generator_sha256: str
    executed_sha256: str
    source_hash: str
    k1_prior_sha256: str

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
        executed_sha256=EXECUTED_PIN, source_hash='f5a5265143d423af', k1_prior_sha256=K1_PRIOR_SHA256),
    'sets-24c80eef': SearchTablePin(
        name='sets-24c80eef', showdown_commit='24c80eefdadc02bbcac1d3a3e69c9f89dad244f7', rules=GEN3_RULES_24C80EEF,
        sets_sha256='cffa624ce30795754307b805a81ca65736c3de1416cd96dc6ff1c02c1cbfaa19',
        generator_sha256='4511caf63fd0c28182264ffdd25117f2698fbb9d240f69f19fdee0676596a6f1',
        built_generator_sha256='008c886906e480e7df1573411d8f44686ab2f98df0802774c8c49436fc24fcfa',
        executed_sha256='79911428138a81444414ec2f235cfcfddad5f9610c639fbe3c1ffcb368b4a7cd', source_hash='c77b19b6990ed2e5',
        k1_prior_sha256='50831535aea4028b7323da4fe8c2de1e3d4b795f30b9a434e70ac3763a05183a'),
})

DATA = Path(__file__).with_name('data')
# Generator tables derived offline for each pin (scripts/search_tables_generate.cjs): exact per-variant P1 weights
# over the variant list exported under the pin's rules, and the joint team model. The pinned files are the
# existing tables every current consumer reads; they are listed here only so a pin names all of its parts.
PACK = MappingProxyType({
    'pinned': MappingProxyType({
        'generator_weights': ('gen3_generator_weights.json', '22c41e107150650a76d274946acad097a14d017806f9c07d472e3565b1df2528'),
        'team_model': ('gen3_team_model.json', '74d83850ba3cb47ced59caa136e2775d8dc6d7ee664e06dd8e3e80dce35d7aa9'),
        'p1_contexts': ('set_posterior_p1_contexts.json', '13b19140a384da3edf5f818d763559fce0f3fe54acdabc26fe15e6904e60d684'),
    }),
    'sets-24c80eef': MappingProxyType({
        'generator_weights': ('gen3_generator_weights-24c80eef.json',
                              '5d58b2631adf7dda32d5abdebec2b77e7cf9eb8da86700915158b32e57df479e'),
        'team_model': ('gen3_team_model-24c80eef.json', 'e26b323f0d62c71bdb17a203157821bb6acf193c8b95fe86b1d1456fd9fc1655'),
        'p1_contexts': ('set_posterior_p1_contexts-24c80eef.json',
                        '1195f5adc2ef55ff4604f6785c5e2035cf44c7f6d8e3c2839c7b4960bfa1967b'),
    }),
})


def _refuse(message: str) -> SearchTableError:
    return SearchTableError(message)


def _read_bytes(path: Path, what: str) -> bytes:
    try:
        with open(path, 'rb') as stream:
            data = stream.read(MAX_FILE_BYTES + 1)
    except (OSError, ValueError) as error:
        raise _refuse(f'{what}: unreadable ({type(error).__name__})') from None
    if len(data) > MAX_FILE_BYTES:
        raise _refuse(f'{what}: larger than {MAX_FILE_BYTES} bytes')
    return data


def _strict_json(data: bytes, what: str) -> Any:
    def pairs(items):
        out = {}
        for key, value in items:
            if key in out:
                raise _refuse(f'{what}: duplicate key {key!r}')
            out[key] = value
        return out

    def constant(name):
        raise _refuse(f'{what}: non-finite number {name}')

    def integer(text):
        if len(text.lstrip('-')) > MAX_INTEGER_DIGITS:
            raise _refuse(f'{what}: integer too large')
        return int(text)

    def number(text):
        value = float(text)
        if not math.isfinite(value):
            raise _refuse(f'{what}: non-finite number')
        return value

    try:
        value = json.loads(data.decode('utf-8'), object_pairs_hook=pairs, parse_constant=constant, parse_int=integer,
                           parse_float=number)
    except SearchTableError:
        raise
    except (ValueError, TypeError, RecursionError, UnicodeDecodeError, MemoryError) as error:
        raise _refuse(f'{what}: not strict JSON ({type(error).__name__})') from None
    stack = [(value, 1)]
    while stack:
        item, depth = stack.pop()
        if depth > MAX_DEPTH:
            raise _refuse(f'{what}: nested deeper than {MAX_DEPTH}')
        if isinstance(item, dict):
            stack.extend((child, depth + 1) for child in item.values())
        elif isinstance(item, list):
            stack.extend((child, depth + 1) for child in item)
    return value


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise _refuse(message)


def _digits(value: Any, *, positive: bool = False) -> bool:
    return (type(value) is str and value.isdigit() and value.isascii() and len(value) <= MAX_INTEGER_DIGITS
            and (value == '0' or not value.startswith('0')) and (not positive or value != '0'))


def _validate_weights(payload: dict, what: str) -> None:
    keys = {'schema', 'showdown_commit', 'source_hash', 'probability_model', 'executed_sha256', 'compiler_sha256',
            'complete', 'variant_manifest_sha256', 'context_keys', 'species'}
    _require(keys <= set(payload), f'{what}: missing fields')
    _require(payload['schema'] == 'gen3-generator-weights-v1' and payload['complete'] is True, f'{what}: schema')
    _require(type(payload['species']) is dict and payload['species'], f'{what}: species')
    for key, row in payload['species'].items():
        _require(type(row) is dict and set(row) == {'denominator', 'variant_ids', 'contexts'}, f'{what}: {key} row')
        ids, contexts = row['variant_ids'], row['contexts']
        _require(_digits(row['denominator'], positive=True), f'{what}: {key} denominator')
        _require(type(ids) is list and 0 < len(ids) <= 64 and all(type(v) is str for v in ids), f'{what}: {key} variants')
        _require(type(contexts) is dict and set(contexts) == {str(i) for i in range(16)}, f'{what}: {key} contexts')
        for weights in contexts.values():
            _require(type(weights) is list and len(weights) == len(ids) and all(_digits(w) for w in weights)
                     and sum(int(w) for w in weights) == int(row['denominator']), f'{what}: {key} weights')


def _validate_team_model(payload: dict, what: str) -> None:
    _require({'schema', 'showdown_commit', 'executed_sha256', 'slots', 'types', 'bases'} <= set(payload), f'{what}: missing fields')
    _require(payload['schema'] == 'gen3-joint-team-model-v1' and payload['slots'] == 6, f'{what}: schema')
    _require(type(payload['types']) is list and all(type(t) is str for t in payload['types']), f'{what}: types')
    _require(type(payload['bases']) is list and payload['bases'], f'{what}: bases')
    for base in payload['bases']:
        _require(type(base) is dict and type(base.get('name')) is str and type(base.get('incompatible')) is list,
                 f'{what}: base')


def _validate_p1_contexts(payload: dict, what: str) -> None:
    keys = {'schema', 'showdown_commit', 'executed_sha256', 'contexts', 'counts', 'note', 'seeds', 'sets', 'teams'}
    _require(set(payload) == keys, f'{what}: fields')
    _require(payload['schema'] == 'pokezero.set_posterior_p1_contexts.v1' and type(payload['contexts']) is int
             and payload['contexts'] == 16, f'{what}: schema')
    _require(type(payload['note']) is str and payload['note'].strip(), f'{what}: note')
    _require(type(payload['counts']) is dict and payload['counts'] and all(type(k) is str and k for k in payload['counts']),
             f'{what}: counts')
    for key, row in payload['counts'].items():
        _require(type(row) is list and len(row) == 16 and all(type(n) is int and n >= 0 for n in row) and sum(row) > 0,
                 f'{what}: {key} counts')
    seeds = payload['seeds']
    _require(type(seeds) is list and seeds and all(type(x) is str and x for x in seeds) and len(set(seeds)) == len(seeds),
             f'{what}: seeds')
    _require(all(type(payload[k]) is int and payload[k] > 0 for k in ('sets', 'teams')) and payload['sets'] == 6 * payload['teams'],
             f'{what}: totals')


VALIDATORS = {'generator_weights': _validate_weights, 'team_model': _validate_team_model, 'p1_contexts': _validate_p1_contexts}


def search_table_pin(name: Any) -> SearchTablePin:
    if type(name) is not str or name not in SEARCH_TABLE_PINS:
        raise _refuse(f'unknown search-table pin: {name!r}')
    return SEARCH_TABLE_PINS[name]


def pack_payload(name: Any, kind: Any) -> dict:
    """A pin's derived table, after checking its shape, self-hash, recorded hash and commit/build binding."""
    pin = search_table_pin(name)
    try:
        return _pack_payload(pin, kind)
    except SearchTableError:
        raise
    except Exception as error:
        raise _refuse(f'search-table pin {pin.name}: table unreadable ({type(error).__name__})') from None


def _pack_payload(pin: SearchTablePin, kind: Any) -> dict:
    if type(kind) is not str or kind not in KINDS or kind not in PACK.get(pin.name, {}):
        raise _refuse(f'search-table pin {pin.name}: unknown table kind {kind!r}')
    filename, expected = PACK[pin.name][kind]
    what = f'search-table pin {pin.name} {kind}'
    payload = _strict_json(_read_bytes(DATA / filename, what), what)
    _require(type(payload) is dict and type(payload.get('sha256')) is str, f'{what}: not a signed table')
    digest = payload.pop('sha256')
    try:
        # The context counts were always hashed with sorted keys (set_posterior_tables.load_p1_contexts); the tables without.
        canonical = json.dumps(payload, separators=(',', ':'), ensure_ascii=kind == 'p1_contexts', allow_nan=False,
                               sort_keys=kind == 'p1_contexts').encode()
    except (ValueError, TypeError) as error:
        raise _refuse(f'{what}: not canonical JSON ({type(error).__name__})') from None
    _require(digest == expected and digest == hashlib.sha256(canonical).hexdigest(), f'{what}: hash mismatch')
    _require(payload.get('showdown_commit') == pin.showdown_commit and payload.get('executed_sha256') == pin.executed_sha256,
             f'{what}: bound to another generator build')
    VALIDATORS[kind](payload, what)
    return payload


# The offline compiler's executed-build digest (scripts/gen3_generator_weights.cjs loadGenerator + executedDigest):
# load the built Gen 3 generator as the compiler does, then hash every loaded JS/JSON file under the checkout or its
# node_modules, by relative path, in sorted order.
EXECUTED_DIGEST_SCRIPT = r'''
const fs = require('node:fs'), path = require('node:path'), crypto = require('node:crypto');
const root = fs.realpathSync(process.argv[1]);
const {RandomGen3Teams} = require(path.join(root, 'dist/data/random-battles/gen3/teams.js'));
new RandomGen3Teams('gen3randombattle', [1, 2, 3, 4]);
const modulesRoot = fs.realpathSync(path.join(root, 'node_modules'));
const files = Object.keys(require.cache).flatMap(file => {
  if (file.startsWith(modulesRoot + path.sep)) return [[`node_modules/${path.relative(modulesRoot, file)}`, file]];
  if (file.startsWith(root + path.sep)) return [[path.relative(root, file), file]];
  return [];
}).sort(([a], [b]) => a.localeCompare(b));
const hash = crypto.createHash('sha256');
for (const [relative, file] of files) {
  hash.update(relative.split(path.sep).join('/') + '\0');
  hash.update(fs.readFileSync(file)); hash.update('\0');
}
console.log(JSON.stringify(hash.digest('hex')));
'''


def _run_bounded(args: list[str], *, what: str, timeout: float, limit: int = MAX_SUBPROCESS_OUTPUT) -> tuple[int, bytes]:
    """Run a verification subprocess under one whole-call deadline (taken before launch) with its combined output
    bounded at the pipe. Past `limit` bytes, the deadline, or any failure after a successful start, the child is killed
    if alive, reaped and both pipes closed, and the call refuses. Returns (exit code, stdout)."""
    deadline = time.monotonic() + timeout
    try:
        proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except Exception as error:
        raise _refuse(f'{what}: cannot start ({type(error).__name__})') from None
    try:
        try:
            selector = selectors.DefaultSelector()
            try:
                out, err = bytearray(), bytearray()
                buffers = {proc.stdout.fileno(): out, proc.stderr.fileno(): err}
                selector.register(proc.stdout, selectors.EVENT_READ)
                selector.register(proc.stderr, selectors.EVENT_READ)
                while selector.get_map():
                    left = deadline - time.monotonic()
                    _require(left > 0, f'{what}: timed out')
                    for key, _ in selector.select(left):
                        chunk = os.read(key.fd, 65536)
                        if chunk:
                            buffers[key.fd] += chunk
                            _require(len(out) + len(err) <= limit, f'{what}: output exceeds {limit} bytes')
                        else:
                            selector.unregister(key.fileobj)
                left = deadline - time.monotonic()
                _require(left > 0, f'{what}: timed out')
                try:
                    return proc.wait(timeout=left), bytes(out)
                except subprocess.TimeoutExpired:
                    raise _refuse(f'{what}: timed out') from None
            finally:
                selector.close()
        except SearchTableError:
            raise
        except Exception as error:
            raise _refuse(f'{what}: failed ({type(error).__name__})') from None
    finally:
        try:
            if proc.poll() is None:
                proc.kill()
            proc.wait()
        finally:
            proc.stdout.close()
            proc.stderr.close()


def _resolve(showdown_root: Any, what: str) -> Path:
    try:
        root = Path(showdown_root).expanduser().resolve(strict=True)
        _require(root.is_dir(), f'{what}: no checkout')
        return root
    except SearchTableError:
        raise
    except Exception as error:
        raise _refuse(f'{what}: no checkout ({type(error).__name__})') from None


def executed_digest(showdown_root: Any, *, node: str = 'node') -> str:
    """The executed generator build of a checkout, by the offline compiler's definition. ``node`` is the Node executable
    that computes it (default ``node`` from PATH; a declared route passes the executable it has verified)."""
    _require(type(node) is str and bool(node), 'executed generator build: the Node executable is a non-empty str')
    root = _resolve(showdown_root, 'executed generator build')
    code, stdout = _run_bounded([node, '-e', EXECUTED_DIGEST_SCRIPT, str(root)], what='executed generator build', timeout=120.)
    _require(code == 0, 'executed generator build unreadable')
    value = _strict_json(stdout, 'executed generator build')
    _require(type(value) is str and len(value) == 64 and all(c in '0123456789abcdef' for c in value),
             'executed generator build unreadable')
    return value


def _git_head(root: Path) -> str | None:
    if not (root / '.git').exists():
        return None
    code, stdout = _run_bounded(['git', '-C', str(root), 'rev-parse', 'HEAD'], what='git checkout', timeout=30.)
    _require(code == 0, 'git checkout unreadable')
    try:
        return stdout.decode('ascii').strip()
    except UnicodeDecodeError:
        raise _refuse('git checkout unreadable') from None


def verify_root(name: Any, showdown_root: Any) -> SearchTablePin:
    """The pin, after checking the checkout's table and generator files byte for byte and its git commit. Every
    filesystem or subprocess failure is refused as SearchTableError."""
    pin = search_table_pin(name)
    try:
        return _verify_root(pin, showdown_root)
    except SearchTableError:
        raise
    except Exception as error:
        raise _refuse(f'search-table pin {pin.name}: checkout unreadable ({type(error).__name__})') from None


def _verify_root(pin: SearchTablePin, showdown_root: Any) -> SearchTablePin:
    root = _resolve(showdown_root, f'search-table pin {pin.name}')
    for relative, expected in ((SETS, pin.sets_sha256), (GENERATOR, pin.generator_sha256),
                               (BUILT_GENERATOR, pin.built_generator_sha256)):
        path = root / relative
        _require(path.is_file(), f'search-table pin {pin.name}: missing {relative}')
        digest = hashlib.sha256(_read_bytes(path, f'search-table pin {pin.name} {relative}')).hexdigest()
        _require(digest == expected, f'search-table pin {pin.name}: {relative} differs from the pinned file')
    head = _git_head(root)
    _require(head is None or head == pin.showdown_commit, f'search-table pin {pin.name}: checkout is not commit {pin.showdown_commit}')
    return pin


def load_source(name: Any, showdown_root: Any, *, cache_dir: Path | str | None = None,
                node: str = 'node') -> Gen3RandbatSource:
    """The randbat source of a verified checkout, enumerated under the pin's rules. Refused unless the files and commit
    verify, the executed generator build is the pin's, and the resulting source hash (sets, generator, built simulator
    and data sources, resolved dex) is the pin's. A missing or changed build, including an inherited generator, cannot pass."""
    pin = search_table_pin(name)
    root = _resolve(showdown_root, f'search-table pin {pin.name}')   # one absolute path for every check and the load
    verify_root(pin.name, root)
    try:
        _require(executed_digest(root, node=node) == pin.executed_sha256,
                 f'search-table pin {pin.name}: executed generator build differs from the pin')
        source = Gen3RandbatSource.from_showdown_root(root, rules=pin.rules, cache_dir=cache_dir, node=node)
        _require(bool(source.move_metadata) and bool(source.species_metadata),
                 f'search-table pin {pin.name}: resolved dex metadata missing')
        _require(source.metadata.source_hash == pin.source_hash, f'search-table pin {pin.name}: source hash differs from the pin')
        return source
    except SearchTableError:
        raise
    except Exception as error:
        raise _refuse(f'search-table pin {pin.name}: checkout does not load ({type(error).__name__})') from None


@dataclass(frozen=True)
class WorldTables:
    """Everything a search world is drawn from under one pin: the pin, its randbat source (enumerated under its rules), the
    exact K1 prior over that source's variants (from the pin's own generator weights and context counts, hash-pinned),
    and the path of the pin's joint team model (sha-checked by the loader). Nothing here is a model input."""
    pin: SearchTablePin
    source: Gen3RandbatSource
    k1_prior: Any
    team_model_path: str | None   # None: the default path determinization.generator_team_rules() reads

    def identity(self) -> dict[str, str]:
        return self.pin.identity()


def world_tables(name: Any, showdown_root: Any, *, cache_dir: Path | str | None = None,
                 node: str = 'node') -> WorldTables:
    """The pin's world tables from a checkout that load_source verifies (files, commit, executed build, source hash).
    The pinned pin reproduces the default objects exactly: the default weight and context files, K1_PRIOR_SHA256 and the
    default team-model path. Every failure is refused as SearchTableError."""
    pin = search_table_pin(name)
    source = load_source(pin.name, showdown_root, cache_dir=cache_dir, node=node)
    try:
        from .generator_weights import generator_weights_from_payload
        from .set_posterior_tables import k1_prior
        from .determinization import generator_team_rules
        weights = pack_payload(pin.name, 'generator_weights')
        table = generator_weights_from_payload(source, weights, PACK[pin.name]['generator_weights'][1],
                                               showdown_commit=pin.showdown_commit, executed_sha256=pin.executed_sha256)
        contexts = pack_payload(pin.name, 'p1_contexts')
        dependent = {key for key in source.universes if any(c != table.species[key].contexts[0] for c in table.species[key].contexts)}
        _require(set(contexts['counts']) == dependent,
                 f'search-table pin {pin.name}: context counts do not cover exactly the context-dependent species')
        prior = k1_prior(source, table=table, contexts=contexts, expected_sha256=pin.k1_prior_sha256)
        pack_payload(pin.name, 'team_model')   # strict read and binding check before the rules loader reads the same file
        path = None if pin.name == DEFAULT_SEARCH_TABLES else str(DATA / PACK[pin.name]['team_model'][0])
        _require(generator_team_rules(path).sha256 == PACK[pin.name]['team_model'][1],
                 f'search-table pin {pin.name}: team model differs')
        return WorldTables(pin, source, MappingProxyType(dict(prior)), path)
    except SearchTableError:
        raise
    except Exception as error:
        raise _refuse(f'search-table pin {pin.name}: world tables unavailable ({type(error).__name__})') from None
