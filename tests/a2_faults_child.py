"""Child process for tests/test_gpu_engine_a2_faults.py: install one fault (or none), then report the three readers' Sleep Talk +
Pressure charges as JSON on stdout. usage: python tests/a2_faults_child.py FAULT|none"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'src'), str(ROOT / 'tests')]

name = sys.argv[1]
record = None
if name != 'none':
    from gpu_engine import a2_faults
    record = a2_faults.install(name)    # before any reader is imported for use, traced or compiled

import jax
import jax.numpy as j
from gpu_engine import engine_device_public_hooks as h, engine_device_trackers as tr
from gpu_engine import public_moves, public_mon_state, public_belief
from gpu_engine.state import empty_state
from pokezero.belief import PublicBattleBeliefEngine
from pokezero.showdown import parse_showdown_replay
import test_gpu_engine_device_observation as fixtures


def device_and_wire():
    """The December caller-charge fixture of the device/wire parity test (rows: Pressure + foe-targeted Surf; no
    Pressure + Surf; Pressure + self-targeted Rest), read by D and W."""
    from copy import deepcopy
    from gpu_engine import engine_device_observation as obs
    fixtures.DeviceObservationTests.setUpClass()
    fixture = fixtures.DeviceObservationTests()
    catalog = fixture.catalog;b = 3;rows = j.arange(b)
    meta = deepcopy(fixture.metadata)
    meta['vocabulary']['moves'] = ['_none', 'surf', 'bodyslam', 'struggle', 'sleeptalk', 'rest']
    tables = obs.compile_tables(meta, catalog=catalog)
    source_id = catalog.source.species_id('snorlax');public_id = catalog.species.species_id('snorlax')
    belief = public_belief.initialize(j.zeros((b, 2, 6), j.int32).at[:, 0, 0].set(source_id), catalog.source.device)
    mons = public_mon_state.initialize(b, species_binding=catalog.species.device.binding)
    mons = mons._replace(encounter=mons.encounter.at[:, 1, 0].set(1), active=mons.active.at[:, 1].set(0),
        species=mons.species.at[:, 1, 0].set(public_id), source_species=mons.source_species.at[:, 1, 0].set(source_id))
    st_pub = catalog.moves.move_id('sleeptalk');surf_pub = catalog.moves.move_id('surf');rest_pub = catalog.moves.move_id('rest')
    caller_eng = j.full(b, 4, j.int32);called_eng = j.asarray([1, 1, 5], j.int32)
    caller_pub = j.full(b, st_pub, j.int32);called_pub = j.asarray([surf_pub, surf_pub, rest_pub], j.int32)
    pressure = j.asarray([True, False, True])
    kw = dict(side=j.ones(b, j.int32), slot=j.zeros(b, j.int32), encounter=j.ones(b, j.int32),
              opposing_pressure=pressure, valid=j.ones(b, bool))
    first = public_moves.record_move(public_moves.initialize(b, catalog.moves.device), belief, mons,
        catalog.moves.device, catalog.source.device, move_id=caller_pub, **kw)
    second = public_moves.record_move(first.state, first.beliefs, mons, catalog.moves.device, catalog.source.device,
        move_id=called_pub, caller=j.full(b, public_moves.SLEEP_TALK, j.int32), has_from=j.ones(b, bool), **kw)
    state = empty_state(b)._replace(done=j.zeros(b, bool), species=j.full((b, 2, 6), 2, j.int32),
        hp=j.full((b, 2, 6), 100, j.int32), max_hp=j.full((b, 2, 6), 100, j.int32), level=j.full((b, 2, 6), 80, j.int32),
        ability=j.zeros((b, 2, 6), j.int32).at[:, 0, 0].set(j.asarray([2, 1, 2])))

    def write(state):
        c = h.initialize(state, tables.belief)
        c = h.move(c, state, 1, caller_eng, j.ones(b, bool), pp_use=True)
        c = h.move(c, state, 1, called_eng, j.ones(b, bool), pp_use=False, count_turn=False, caller_move=caller_eng)
        return tr.readout(c.trackers, j.zeros(b, j.int32))
    view = jax.jit(write)(state)
    return dict(D=view.move_pp_used[:, 0, :2].tolist(), W=second.state.uses[rows, 1, 0, :2].tolist(),
                W_charge=second.charge.tolist(), W_doubled=second.doubled_despite_wire.tolist())


def python_ledger():
    """The belief ledger's Pressure ledger test: Blissey vs a Pressure Entei, Ice Beam twice, Rest, then a sleeping
    Sleep Talk calling Ice Beam (foe-targeted, into Pressure)."""
    lines = ["|player|p1|PokeZeroBot|1", "|player|p2|Rival|2",
             "|switch|p1a: Entei|Entei, L78|307/307", "|-ability|p1a: Entei|Pressure",
             "|switch|p2a: Blissey|Blissey, L80|600/600", "|turn|1",
             "|move|p2a: Blissey|Ice Beam|p1a: Entei", "|turn|2", "|move|p2a: Blissey|Ice Beam|p1a: Entei", "|turn|3",
             "|move|p2a: Blissey|Rest|p2a: Blissey", "|-status|p2a: Blissey|slp|[from] move: Rest", "|turn|4",
             "|cant|p2a: Blissey|slp", "|move|p2a: Blissey|Sleep Talk|p2a: Blissey",
             "|move|p2a: Blissey|Ice Beam|p1a: Entei|[from]Sleep Talk"]
    import inspect
    # A head whose ledger is bound to a simulator revision replays the engine's December one.
    kwargs = {}
    if 'simulator_revision' in inspect.signature(PublicBattleBeliefEngine).parameters:
        kwargs['simulator_revision'] = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
    engine = PublicBattleBeliefEngine(**kwargs)
    for event in parse_showdown_replay(lines, battle_id='b').public_events:engine.ingest_event(event)
    blissey = next(m for m in engine.snapshot().sides['p2'] if m.species == 'Blissey')
    return dict(dict(blissey.move_uses))


print(json.dumps(dict(record=record, wire_device=device_and_wire(), python=python_ledger())))
