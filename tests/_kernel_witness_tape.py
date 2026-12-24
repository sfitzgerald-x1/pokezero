"""Historical recorded chance tapes of the kernel witnesses (test support only; no production interface).

The kernel witnesses of tests/test_replay_rule_part1_kernel_witness.py and
tests/test_replay_rule_switch_in_kernel_witnesses.py replay sha256-bound tapes. Five witnesses (simultaneous_weather,
forecast_with_suppressor, tied_switch_in_sorts, spikes_ko_replacement, entry_ability_after_hazard_ko, with their
observation controls) were re-recorded with random_power and residual_ties; five retain reviewed recordings made before
those two streams. All ten predate Gen 3 batch W18's crit_third stream. effect_probe.Engine.chance stacks every declared
stream from every tape, so none of them can be stepped as recorded. advance_recorded is the one path for both modules: a
current tape steps as recorded, and a compatibility fill is admitted for exactly the two reviewed older generations of
GENERATIONS:

1. Generation (tape_generation). A step's tapes are CURRENT (every tape stream the engine declares), PRE_CRIT_THIRD
   (every one except exactly crit_third) or HISTORICAL (every one except exactly random_power, residual_ties and
   crit_third, so effect and shed_skin included), each with exactly the entry auxiliary inputs entry_ties and
   initial_tie. Every recorded stream and auxiliary input is checked against effect_probe.DEFAULT_TAPE / DEFAULT_AUX's
   shape and effect_probe.BOUNDS. Anything else refuses by name: another missing stream (a stream appended later is NOT
   covered: ChanceInputs._field_defaults is no licence to supply it), a tape with only one of random_power and
   residual_ties, an incomplete predecessor, a malformed recorded value or auxiliary input, a step that mixes
   generations.
2. Non-reachability (non_reachability) of exactly the absent streams, established BEFORE and independently of any step
   comparison, never from the witness's expected answer: on the actual pre-step state of every lane and both sides, a
   conservative battle-level exclusion over the move ids, abilities, types, items, species and volatile bits the state
   holds, using the engine's own reviewed reader inventory in gpu_engine/chance_consumers.py (_RANDOM_POWER_READERS for
   random_power; _residual_tie_holders, RESIDUAL_TIES_KINDS, RESIDUAL_TIES_GHOST_ABILITIES and
   RESIDUAL_TIES_GHOST_MOVES for residual_ties; _crit_ratios for crit_third, read only at critical ratio 4).
3. Suspension (compatibility fills only; a current tape supplies its own recorded operands and steps as recorded). A step
   that suspends its turn (successor pending_residual) saves its random_power, residual_ties and crit_third operands for
   the resumed turn (state.random_power_draws, residual_tie_draws, crit_third_draws). A supplied value would survive
   suspension as an original operand, so such a step refuses by name, whichever streams were absent.
4. Mutation control (mutation_control), an ADDITIONAL control only, never proof of non-reachability: with the neutral
   value supplied, each side, registered column or crit_third cell of the absent streams is perturbed alone, and the
   whole StepResult (the state with its saved banks and keys, and every other leaf) must be unchanged.

Gen 3 batch W26: every recording, current or historical, predates the conversion_type stream (LATER_ABSENT). It is not
filled: effect_probe.Engine.chance leaves the field to the engine's key-derived stream when no tape of the step carries it,
as it does for multihit. Its only readers are Conversion and Conversion 2, so a step whose tapes lack it is refused by name
when either side holds one of them (conversion_type_readers), before anything steps. Neither name of the two generations
above covers any other later stream.

A recorded value is never replaced. The two module copies this replaces are gone; both modules call this one.
"""
from __future__ import annotations

import copy

import numpy as np

from tests import replay_rule_witness as rw

# The reviewed older generations and the appended ChanceInputs streams each one predates. Gen 3 batch W18 appended
# crit_third after both.
HISTORICAL_ABSENT = ('random_power', 'residual_ties', 'crit_third')
PRE_CRIT_THIRD_ABSENT = ('crit_third',)
CURRENT, PRE_CRIT_THIRD, HISTORICAL = 'current', 'pre_crit_third', 'historical'
GENERATIONS = {CURRENT: (), PRE_CRIT_THIRD: PRE_CRIT_THIRD_ABSENT, HISTORICAL: HISTORICAL_ABSENT}
# Gen 3 wave 10 (W19 + W20): item_pick is absent from every committed recording; filled with the neutral pair only when
# no Pokemon holds and no active position's last_item names a flavour berry or Starf Berry.
ITEM_PICK = 'item_pick'
# Gen 3 batch W26: the one later stream a recording may also lack, with the only moves that read it.
LATER_ABSENT = ('conversion_type',)
CONVERSION_TYPE_READERS = ('conversion', 'conversion2')

# BattleState leaves that hold move ids (gpu_engine/state.py:48-57, :107) and ability ids (:60-61). Every move a side
# can execute in a step, its Sleep Talk callables and an Encore lock included, is one of its party's move slots, so the
# union over these leaves bounds the closed selected sets chance_consumers computes (chance_consumers.py:362-393).
_MOVE_LEAVES = ('moves', 'transform_moves', 'encore_move', 'charge_move', 'choice_move')
_ABILITY_LEAVES = ('ability', 'base_ability')


def _refuse(message):
    raise rw.WitnessError(message)


def tape_streams(transition, probe):
    """The ChanceInputs fields the probe harness carries on its tape (entry_ties and initial_tie are auxiliary inputs)."""
    return tuple(name for name in transition.ChanceInputs._fields if name in probe.DEFAULT_TAPE)


def _check_value(where, value, shape, bound):
    try:
        array = np.asarray(value)
    except (TypeError, ValueError):
        array = None
    if array is None or array.shape != tuple(shape) or array.dtype.kind not in 'iu':
        _refuse(f'{where} must be integers of shape {tuple(shape)}, got {value!r}')
    if not np.all((array >= 0) & (array < np.broadcast_to(np.asarray(bound), tuple(shape)))):
        _refuse(f'{where} is outside its bounds: {value!r}')


def lacks_item_pick(tapes):
    """True when every tape of the step predates item_pick, False when every tape carries it; a mixed step refuses."""
    carried = {isinstance(tape, dict) and ITEM_PICK in tape for tape in tapes}
    if len(carried) != 1:
        _refuse('the recorded tapes of one step disagree on the item_pick stream')
    return not carried.pop()


def item_pick_findings(host, state):
    """Named findings, [] when no lane's battle holds a flavour berry (ItemTable.i2_flavour) or Starf Berry
    (HeldExtraTable.starf) on any party member or in either active position's last_item."""
    from gpu_engine import chance_consumers as cc
    findings = []
    for leaf in ('item', 'last_item'):
        if not hasattr(state, leaf):
            continue
        held = np.asarray(getattr(state, leaf))
        for lane in range(held.shape[0]):
            berries = sorted(i for i in {int(x) for x in held[lane].ravel()}
                             if cc._opt(host, 'items', 'i2_flavour', i, 0) or cc._opt(host, 'held_extra', 'starf', i, False))
            if berries:
                findings.append(f'lane {lane}: item_pick is reachable: {leaf} holds flavour/Starf berry ids {berries}')
    return findings


def tape_generation(tapes, auxes, transition, probe):
    """The GENERATIONS name of this step's recorded tapes. Anything else refuses by name (module docstring, item 1)."""
    current = tape_streams(transition, probe)
    defaults = transition.ChanceInputs._field_defaults
    for name in HISTORICAL_ABSENT:
        if name not in current or name not in defaults:
            _refuse(f'the engine does not declare {name} as an appended tape stream; the reviewed historical tape '
                    'generation does not apply to this engine')
    if not isinstance(tapes, list) or not isinstance(auxes, list) or not tapes or len(tapes) != len(auxes):
        _refuse('recorded tapes and auxiliary inputs must be two non-empty lists of equal length')
    if ITEM_PICK in current and lacks_item_pick(tapes):
        current = tuple(name for name in current if name != ITEM_PICK)
    seen = set()
    for lane, (tape, aux) in enumerate(zip(tapes, auxes)):
        if not isinstance(tape, dict) or not isinstance(aux, dict):
            _refuse(f'recorded lane {lane}: the tape and the auxiliary inputs must be mappings')
        missing = [name for name in current if name not in tape and name not in LATER_ABSENT]
        named = [name for name, absent in GENERATIONS.items() if set(missing) == set(absent)]
        if named:
            seen.add(named[0])
        elif set(HISTORICAL_ABSENT) <= set(missing):
            _refuse(f'recorded tape {lane}: incomplete predecessor tape, it lacks '
                    f'{[name for name in missing if name not in HISTORICAL_ABSENT]} besides {list(HISTORICAL_ABSENT)}; '
                    'the reviewed historical generation carries every other tape stream')
        else:
            _refuse(f'recorded tape {lane}: unknown tape generation, it lacks {missing}; only a tape lacking exactly '
                    f'{list(HISTORICAL_ABSENT)} or exactly {list(PRE_CRIT_THIRD_ABSENT)} is compatible')
        for name in current:
            if name in tape:
                _check_value(f'recorded tape {lane} stream {name}', tape[name], np.shape(probe.DEFAULT_TAPE[name]),
                             probe.BOUNDS[name])
        if 'schema' in tape and tape['schema'] != probe.TAPE_SCHEMA:
            _refuse(f'recorded tape {lane}: tape schema {tape["schema"]!r} is not {probe.TAPE_SCHEMA!r}')
        if set(aux) != set(probe.DEFAULT_AUX):
            _refuse(f'recorded lane {lane}: the entry auxiliary inputs must be exactly {sorted(probe.DEFAULT_AUX)}, '
                    f'got {sorted(aux)}')
        for name in probe.DEFAULT_AUX:
            _check_value(f'recorded lane {lane} auxiliary input {name}', aux[name], np.shape(probe.DEFAULT_AUX[name]),
                         probe.BOUNDS[name])
    if len(seen) != 1:
        _refuse(f'the recorded tapes of one step mix tape generations {sorted(seen)}')
    return seen.pop()


_HOSTS = {}


def host_table(engine):
    """The engine's own kernel table as the host dictionary chance_consumers reads (chance_consumers._host)."""
    from gpu_engine import chance_consumers as cc
    cached = _HOSTS.get(id(engine))
    if cached is None or cached[0] is not engine:
        cached = _HOSTS[id(engine)] = (engine, cc._host(engine.table))
    return cached[1]


def _crit_third_findings(host, lane, battle, moves, leaves):
    """crit_third is read only at critical ratio 4 (chance_consumers._crit_ratios, the engine's own superset). Every
    input is battle-wide: every move id either side holds, every party member of both sides a participant (so any item
    pairs with any species), and the Focus Energy bit set on every member when any member has it (Baton Pass) or either
    side holds the move."""
    from gpu_engine import chance_consumers as cc
    volatile = np.asarray(leaves['volatile'][lane]).astype(np.int64)
    members = volatile.shape[1]
    if np.any(volatile & cc.FOCUS_ENERGY_BIT) or any(moves[i] == 'focusenergy' for i in battle):
        volatile = volatile | cc.FOCUS_ENERGY_BIT
    data = dict(item=leaves['item'][lane].tolist(), species=leaves['species'][lane].tolist(), volatile=volatile.tolist(),
                transform_species=leaves['transform_species'][lane].tolist())
    ratios = [cc._crit_ratios(host, data, side, [set(range(members))] * 2, sorted(battle)) for side in range(2)]
    if any(found is None for found in ratios):
        return [f'lane {lane}: the kernel critical table is partial, so crit_third cannot be excluded '
                '(chance_consumers._crit_ratios)']
    if any(4 in found for found in ratios):
        return [f'lane {lane}: crit_third is reachable: a hit may be at critical ratio 4 '
                '(chance_consumers._crit_ratios: high-crit moves, Focus Energy, Scope Lens, Lucky Punch, Stick)']
    return []


def non_reachability(host, vocabulary, state, absent=HISTORICAL_ABSENT):
    """Named findings, [] when no stream of `absent` can be read in the next step on any lane.

    random_power: any reader of chance_consumers._RANDOM_POWER_READERS (Psywave, Magnitude, Present, Tri Attack;
    chance_consumers.py:163-166) among the move ids either side holds in any party slot, Transform copy, Encore lock,
    charge or choice lock, or the kernel's Struggle row. Both sides at once (a Transform copies the foe's slots).
    residual_ties: chance_consumers._residual_tie_holders (chance_consumers.py:217-240) with the conservative inputs
    every move id of the side (and of the foe when either side holds Transform), every party member a participant, and
    every ability of either side (Trace); a column of RESIDUAL_TIES_KINDS is reachable when both sides may hold its
    kind. A non-Ghost Curse alone makes no side a Curse holder. Columns 3-7 have no reader in transition.py
    (chance_consumers.py:197-198, :706-708).
    crit_third: _crit_third_findings."""
    from gpu_engine import chance_consumers as cc
    moves, abilities = list(vocabulary['moves']), vocabulary.get('abilities')
    if abilities is None and 'residual_ties' in absent:
        return ['the vocabulary carries no abilities, so a Color Change or Trace user cannot be excluded (residual_ties)']
    abilities = list(abilities or ())
    names = _MOVE_LEAVES + ('volatile',)
    if 'residual_ties' in absent:
        names += _ABILITY_LEAVES + ('types',)
    if 'crit_third' in absent:
        names += ('item', 'species', 'transform_species')
    leaves = {name: np.asarray(getattr(state, name)) for name in names}
    struggle = host.get('struggle')
    extra = set() if struggle is None else {int(x) for x in np.asarray(struggle).ravel()}
    findings = []
    for lane in range(leaves['moves'].shape[0]):
        ids = []
        for side in range(2):
            held = {int(x) for leaf in _MOVE_LEAVES for x in leaves[leaf][lane, side].ravel()} | extra
            outside = sorted(i for i in held if not 0 <= i < len(moves))
            if outside:
                findings.append(f'lane {lane} side {side}: move ids {outside} are outside the vocabulary')
            ids.append({i for i in held if 0 <= i < len(moves)})
        battle = ids[0] | ids[1]
        if 'crit_third' in absent:
            findings += _crit_third_findings(host, lane, battle, moves, leaves)
        for (family, field), _ in cc._RANDOM_POWER_READERS if 'random_power' in absent else ():
            readers = sorted(moves[i] for i in battle if cc._opt(host, family, field, i, False))
            if readers:
                findings.append(f'lane {lane}: random_power is reachable: {family}.{field} reader {readers} is held '
                                'by a side (chance_consumers._RANDOM_POWER_READERS)')
        if 'residual_ties' not in absent:
            continue
        transform = bool({moves[i] for i in battle} & cc.RESIDUAL_TIES_GHOST_MOVES)
        selected = [battle if transform else ids[side] for side in range(2)]
        ability_ids = set()
        for side in range(2):
            held = {int(x) for leaf in _ABILITY_LEAVES for x in leaves[leaf][lane, side].ravel()}
            outside = sorted(i for i in held if not 0 <= i < len(abilities))
            if outside:
                findings.append(f'lane {lane} side {side}: ability ids {outside} are outside the vocabulary')
            ability_ids |= held
        members = leaves['volatile'].shape[2]
        holders = cc._residual_tie_holders({'vocabulary': vocabulary},
                                           {'volatile': leaves['volatile'][lane], 'types': leaves['types'][lane]},
                                           selected, [set(range(members))] * 2, [ability_ids] * 2)
        for kind, column in cc.RESIDUAL_TIES_KINDS:
            if all(holders[kind]):
                findings.append(f'lane {lane}: residual_ties.{column} is reachable: both sides may hold {kind} at the '
                                'order-10 residual (chance_consumers._residual_tie_holders: existing bits, moves, '
                                'Ghost typing, Color Change / Trace, Transform)')
    return findings


def conversion_type_readers(vocabulary, state):
    """Named findings, [] when neither side of any lane holds Conversion or Conversion 2 in any _MOVE_LEAVES leaf."""
    moves = list(vocabulary['moves'])
    readers = {moves.index(name): name for name in CONVERSION_TYPE_READERS if name in moves}
    if not readers:
        return []
    findings = []
    for leaf in _MOVE_LEAVES:
        values = np.asarray(getattr(state, leaf))
        for lane in range(values.shape[0]):
            held = sorted({readers[int(x)] for x in values[lane].ravel() if int(x) in readers})
            if held:
                findings.append(f'lane {lane}: {leaf} holds {held}')
    return findings


def same_step(engine, left, right):
    """The whole StepResult pytree is identical: structure, and every leaf's shape, dtype and values."""
    tree_util = engine.jax.tree_util
    left_leaves, right_leaves = tree_util.tree_leaves(left), tree_util.tree_leaves(right)
    return (tree_util.tree_structure(left) == tree_util.tree_structure(right)
            and len(left_leaves) == len(right_leaves)
            and all(a.shape == b.shape and a.dtype == b.dtype and bool(np.all(a == b))
                    for a, b in ((np.asarray(x), np.asarray(y)) for x, y in zip(left_leaves, right_leaves))))


def _neutral(probe, absent=HISTORICAL_ABSENT):
    return {name: copy.deepcopy(probe.DEFAULT_TAPE[name]) for name in absent}


def _filled(tapes, values):
    """The tapes with `values` supplied, and the neutral item_pick pair where a tape predates it."""
    from gpu_engine import effect_probe as probe
    neutral = {ITEM_PICK: probe.DEFAULT_TAPE[ITEM_PICK]}
    return [{**copy.deepcopy(neutral), **copy.deepcopy(tape), **copy.deepcopy(values)} for tape in tapes]


def perturbations(probe, absent=HISTORICAL_ABSENT):
    """(label, change): one random_power side set to 1, 2 or bound - 1, one registered residual_ties column or one
    crit_third cell set to each non-neutral value, every other operand neutral; only streams of `absent`. Independent by
    side, by column and by cell, never all at once."""
    out = []
    neutral, bound = probe.DEFAULT_TAPE['random_power'], int(probe.BOUNDS['random_power'])
    for side in range(len(neutral)):
        for value in sorted({1, 2, bound - 1}):
            if value != neutral[side]:
                stream = list(neutral)
                stream[side] = value
                out.append((f'random_power[{side}]={value}', {'random_power': stream}))
    neutral, bound = probe.DEFAULT_TAPE['residual_ties'], int(probe.BOUNDS['residual_ties'])
    for column in range(len(neutral)):
        for value in range(bound):
            if value != neutral[column]:
                stream = list(neutral)
                stream[column] = value
                out.append((f'residual_ties[{column}]={value}', {'residual_ties': stream}))
    neutral, bound = probe.DEFAULT_TAPE['crit_third'], int(probe.BOUNDS['crit_third'])
    for side in range(len(neutral)):
        for column in range(len(neutral[side])):
            for value in range(bound):
                if value != neutral[side][column]:
                    stream = copy.deepcopy(neutral)
                    stream[side][column] = value
                    out.append((f'crit_third[{side}][{column}]={value}', {'crit_third': stream}))
    return [(label, change) for label, change in out if set(change) <= set(absent)]


def mutation_control(engine, state, actions, tapes, auxes, baseline=None, absent=HISTORICAL_ABSENT):
    """Labels of the perturbations that change the step result against the neutral-filled baseline ([] when none)."""
    from gpu_engine import effect_probe as probe
    neutral = _neutral(probe, absent)
    if baseline is None:
        baseline = engine.advance(state, actions, _filled(tapes, neutral), auxes)
    changed = []
    for label, change in perturbations(probe, absent):
        if not same_step(engine, baseline, engine.advance(state, actions, _filled(tapes, dict(neutral, **change)), auxes)):
            changed.append(label)
    return changed


def advance_recorded(engine, state, actions, tapes, auxes, *, vocabulary):
    """engine.advance on recorded tapes: current tapes as recorded; tapes of an older reviewed generation only when the
    absent streams' non-reachability is established on this step's actual state, the step does not suspend, and the
    mutation control finds no change. Every other case refuses by name with WitnessError."""
    from gpu_engine import effect_probe as probe
    generation = tape_generation(tapes, auxes, engine.transition, probe)
    absent = GENERATIONS[generation]
    if any(name not in tape for tape in tapes for name in LATER_ABSENT):
        readers = conversion_type_readers(vocabulary, state)
        if readers:
            _refuse('recorded tape lacks conversion_type and a reader of it is held: ' + '; '.join(readers)
                    + '; re-record the witness with the stream')
    if lacks_item_pick(tapes):
        findings = item_pick_findings(host_table(engine), state)
        if findings:
            _refuse('the recorded tape predates item_pick and its non-reachability is not established: '
                    + '; '.join(findings) + '; re-record the witness with the stream')
        if not absent:
            return engine.advance(state, actions, _filled(tapes, {}), auxes)
    if not absent:
        return engine.advance(state, actions, tapes, auxes)
    remedy = f'; re-record the witness with {list(absent)}'
    findings = non_reachability(host_table(engine), vocabulary, state, absent)
    if findings:
        _refuse(f'{generation} tape lacks {list(absent)} and their non-reachability is not established: '
                + '; '.join(findings) + remedy)
    result = engine.advance(state, actions, _filled(tapes, _neutral(probe, absent)), auxes)
    suspended = np.asarray(result.state.pending_residual)
    if np.any(suspended):
        _refuse(f'{generation} tape: the step suspends its turn (pending_residual on lanes '
                f'{np.flatnonzero(suspended).tolist()}) and saves its {list(absent)} operands for the resumed turn; a '
                'supplied operand must not survive suspension' + remedy)
    changed = mutation_control(engine, state, actions, tapes, auxes, baseline=result, absent=absent)
    if changed:
        _refuse(f'{generation} tape: unexplained changed successor, perturbing {changed} changes the step result '
                'although non-reachability was established' + remedy)
    return result
