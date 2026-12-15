"""The source guard's reader fixtures: the historical negative readers and the launched head's readers, both in the
interface the guard's diagnostic harness takes, ``fn(lines, request, maximum_pp) -> {identity: (moves, pp or None)}``.

- NEGATIVE: ``own_moves_c2950dbbb.py`` is ``src/pokezero/own_moves.py`` byte for byte as it stands at c2950dbbb (git
  blob b69d3cb59be235bd7e96fcb3301993279725d11f), loaded by path inside its own package, whose ``belief`` is the
  c2950dbbb definitions it imports (``belief_c2950dbbb.py``, verbatim), so the head's belief changes cannot reach it. This reader overwrites a transformed Pokemon's saved ledger on every ``-transform``, never
  learns a foe's Pressure acquired by Transform, and refuses the ``[from] Pursuit`` line. Its wire reader is the head's
  ``gpu_engine.private_self_moves.parse_own_moves`` over it.
- HEAD: ``pokezero.own_moves`` as imported, with its wire reader built the same way.

Both wire readers take a move catalog built from the census tokens (every move key, its maximum PP the Gen 3
random-battle 3-PP-Up rule floor(pp * 8 / 5)), not the production catalog the qualifying run compiles from the
source. Standard library and the repository only.
"""
from __future__ import annotations

import hashlib
import importlib.util
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
NEGATIVE_OWN_MOVES = HERE / 'own_moves_c2950dbbb.py'
NEGATIVE_BLOB = 'b69d3cb59be235bd7e96fcb3301993279725d11f'
NEGATIVE_BELIEF = HERE / 'belief_c2950dbbb.py'
NEGATIVE_PACKAGE = 'a2_guard_c2950dbbb'
NEGATIVE_MODULE = NEGATIVE_PACKAGE + '.own_moves'
# The species whose every December row (census v3 8ae767be..., all 1,586 rows) has Pressure: what
# own_moves.pressure_species(source) returns for the bound sets-24c80eef source. Used for a head whose readers require
# it when the caller passes no source; checked against the source when one is passed.
DECEMBER_PRESSURE_SPECIES = frozenset({
    'absol', 'articuno', 'deoxys', 'deoxysattack', 'deoxysdefense', 'deoxysspeed', 'dusclops', 'entei', 'hooh',
    'lugia', 'mewtwo', 'moltres', 'raikou', 'suicune', 'zapdos'})


class FixtureError(RuntimeError):
    pass


def git_blob_sha1(data: bytes) -> str:
    return hashlib.sha1(b'blob %d\0' % len(data) + data).hexdigest()


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


def load_negative_own_moves():
    """The c2950dbbb own_moves module, loaded by path after checking its git blob identity, inside its own package
    whose ``belief`` is the c2950dbbb definitions it imported (belief_c2950dbbb.py, verbatim) and whose ``dex`` and
    ``tier2`` are the repository's (normalize_id and canonical_move_id unchanged since c2950dbbb). It never sees the
    head's belief module, so it runs as it stood whatever the head has changed."""
    data = NEGATIVE_OWN_MOVES.read_bytes()
    if git_blob_sha1(data) != NEGATIVE_BLOB:
        raise FixtureError('own_moves_c2950dbbb.py is not the c2950dbbb blob')
    if NEGATIVE_MODULE in sys.modules:
        return sys.modules[NEGATIVE_MODULE]
    import types
    from pokezero import dex, tier2
    package = types.ModuleType(NEGATIVE_PACKAGE)
    package.__path__ = []
    sys.modules[NEGATIVE_PACKAGE] = package
    sys.modules[NEGATIVE_PACKAGE + '.dex'] = dex
    sys.modules[NEGATIVE_PACKAGE + '.tier2'] = tier2
    _load(NEGATIVE_PACKAGE + '.belief', NEGATIVE_BELIEF)
    return _load(NEGATIVE_MODULE, NEGATIVE_OWN_MOVES)


def census_catalog(census, templates=None):
    """A move catalog over the census's move keys and the recorded templates' own moves (their truth gives each move's
    maximum PP), in the shape the wire reader reads."""
    import numpy as np
    from gpu_engine import a2_source_guard as G
    top = {}
    for token, entry in census['tokens']['moves'].items():
        pp = int((((entry.get('signature') or {}).get('facts') or {}).get('pp')) or 0)
        top[G._key(token)] = max(top.get(G._key(token), 0), pp * 8 // 5)
    for token in list(census['tokens']['moves']):
        top.setdefault(token, top.get(G._key(token), 0))
    for template in (templates or {}).values():
        for boundary in template.get('boundaries') or []:
            for slots in G.base_truth(boundary).values():
                for move, (_, maxpp) in slots.items():
                    top.setdefault(G._key(move), int(maxpp))
    labels = sorted(top)
    names = ('',) + tuple(labels)
    ids = {name: i for i, name in enumerate(names) if i}

    def move_id(label):
        key = G._id(label)
        if key in ids:
            return ids[key]
        return ids[G._key(key)]
    moves = SimpleNamespace(names=names, ids=ids, move_id=move_id)
    device = SimpleNamespace(max_pp=np.asarray([0] + [top[n] for n in labels], np.int32),
                             move_binding=np.zeros(8, np.uint32))
    return SimpleNamespace(moves=moves, device=device, top=dict(top))


def _history_factory(module, pressure_species=None):
    from gpu_engine import a2_source_guard as G
    kwargs = {'simulator_revision': G.MECHANICS_REVISION}
    if 'pressure_species' in inspect.signature(module.OwnMoveHistory.__init__).parameters:
        if pressure_species is None:
            raise FixtureError('this own_moves requires a bound pressure_species')
        kwargs['pressure_species'] = pressure_species
    return lambda: module.OwnMoveHistory(**kwargs)


def _readers(module, census, templates=None, pressure_species=None):
    """Both readers over ONE catalog: the wire reader takes maximum PP from its catalog (parse_own_moves), so the
    own_moves reader takes it from the same table, falling back to the harness's only for a move the table lacks."""
    from gpu_engine import a2_source_guard as G
    new_history = _history_factory(module, pressure_species)
    catalog = census_catalog(census, templates)
    own = G.make_own_moves_reader(new_history)

    def own_moves(lines, request, maximum_pp):
        return own(lines, request, lambda key: catalog.top[key] if key in catalog.top else maximum_pp(key))
    return {'own_moves': own_moves, 'wire': G.make_wire_reader(catalog, new_history)}


def head_pressure_species(source=None):
    """The always-Pressure species the head's readers are bound to: own_moves.pressure_species(source) when a bound
    source is given (and it must equal the registered December set), else the registered December set."""
    if source is None:
        return DECEMBER_PRESSURE_SPECIES
    from pokezero import own_moves
    bound = own_moves.pressure_species(source)
    if bound != DECEMBER_PRESSURE_SPECIES:
        raise FixtureError(f'the bound source\'s Pressure species differ from the registered December set: '
                           f'{sorted(bound ^ DECEMBER_PRESSURE_SPECIES)}')
    return bound


def negative_readers(census, templates=None):
    """{own_moves, wire} at c2950dbbb: the readers the three historical negatives must refuse (built without any
    bound species: that reader has its own fixed list)."""
    return _readers(load_negative_own_moves(), census, templates)


def head_readers(census, templates=None, source=None):
    """{own_moves, wire} at the launched head (the head's pokezero.own_moves), bound to the December Pressure species
    where the head requires them."""
    from pokezero import own_moves
    needs = 'pressure_species' in inspect.signature(own_moves.OwnMoveHistory.__init__).parameters
    return _readers(own_moves, census, templates, head_pressure_species(source) if needs else None)
