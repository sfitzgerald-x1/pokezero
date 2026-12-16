"""Part 3's engine-step witness machinery (no registration here): the step projection read alike from the simulator's
snapshot and from the engine's state, the runner that runs the engine step on a recorded scenario's inputs, the
observation, the activation predicates over the simulator's protocol log, and the Grudge census query. Registered by
tests/test_replay_rule_kernel_witnesses.py; used by the recorder that produced the scenarios."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

DECEMBER = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
NODE = os.environ.get('A_NODE') or shutil.which('node')
ATTRACT_BIT = 128
STATUS = ['', 'par', 'brn', 'psn', 'tox', 'slp', 'frz']     # gpu_engine/effect_probe.STATUS


# ---- exact reads of observed values: no rounding or truncating cast may turn a fractional observation into a match --

def exact_int(value):
    """An observed integer, exactly: an integer or boolean scalar of any NumPy/JAX/Python integer kind. A float, even a
    whole-valued one, is refused, so a fractional observation (0.25 for 0) can never be cast into an exact match."""
    import numpy as np
    array = np.asarray(value)
    if array.shape != () or array.dtype.kind not in 'iub':
        raise AssertionError(f'observed value {value!r} is not an exact integer scalar')
    return int(array)


def exact_bool(value):
    """An observed flag, exactly: a boolean scalar, or an integer scalar that is 0 or 1. Anything else is refused."""
    import numpy as np
    array = np.asarray(value)
    if array.shape == () and array.dtype.kind == 'b':
        return bool(array)
    if array.shape == () and array.dtype.kind in 'iu' and int(array) in (0, 1):
        return bool(int(array))
    raise AssertionError(f'observed value {value!r} is not an exact flag')


def json_flag(value):
    """A recorded JSON flag: absent (False), or exactly true or false."""
    if value is None:
        return False
    if type(value) is not bool:
        raise AssertionError(f'recorded flag {value!r} is not a JSON boolean')
    return value


# ---- one projection of a step, read the same way from the simulator snapshot and from the engine state ------------

def project_snapshot(snapshot):
    """The step's comparable consequences from the December simulator's snapshot (gpu_engine/effect_probe.cjs)."""
    sides = []
    for side in snapshot['sides']:
        active = side['active']
        mon = side['mons'][active] if active is not None else None
        v = (mon or {}).get('volatiles') or {}
        alive = mon is not None and mon['hp'] > 0
        sides.append(dict(active=active, hp=None if mon is None else mon['hp'],
                          pp=None if mon is None else list(mon['pp']),
                          boosts=None if mon is None else list(mon['boosts']),
                          status=(mon['status'] or '') if alive else None,
                          attract=json_flag(v.get('attract')), attract_source=v.get('attract_source')))
    if type(snapshot['ended']) is not bool:
        raise AssertionError(f"recorded ended {snapshot['ended']!r} is not a JSON boolean")
    return dict(ended=snapshot['ended'], sides=sides)


def project_view(view):
    """The same consequences from one engine lane (effect_probe.lane_view of the engine's state)."""
    sides = []
    for side in range(2):
        active = exact_int(view['active'][side])
        source = exact_int(view['attract_source'][side, active]) if 'attract_source' in view else -1
        hp = exact_int(view['hp'][side, active])
        sides.append(dict(active=active, hp=hp, pp=[exact_int(x) for x in view['pp'][side, active]],
                          boosts=[exact_int(x) for x in view['boosts'][side, active]],
                          status=STATUS[exact_int(view['status'][side, active])] if hp > 0 else None,
                          attract=bool(exact_int(view['volatile'][side, active]) & ATTRACT_BIT),
                          attract_source=None if source < 0 else source))
    return dict(ended=exact_bool(view['done']), sides=sides)


def consequences(steps, pp_lengths):
    """{key: value} over a run's projected steps."""
    def pp(side, step):
        values = step['sides'][side]['pp']
        return None if values is None else values[:pp_lengths[side]]
    return dict(
        final_active=[s['active'] for s in steps[-1]['sides']],
        final_ended=steps[-1]['ended'],
        trajectory_active=[[s['active'] for s in step['sides']] for step in steps],
        trajectory_p1_pp=[pp(0, step) for step in steps],
        trajectory_attract=[[[s['attract'], s['attract_source']] for s in step['sides']] for step in steps],
        trajectory_hp_boosts=[[[s['hp'], s['boosts'], s['status']] for s in step['sides']] for step in steps],
    )


# ---- the runner: the engine step on a scenario's recorded inputs (no simulator) ------------------------------------

_POOL = {}


def december_metadata():
    """The engine's tables come from a team pool generated at the verified December checkout."""
    if 'metadata' not in _POOL:
        from gpu_engine import effect_probe as probe, team_pool
        from tests._showdown_root import engine_showdown_root
        with tempfile.TemporaryDirectory(prefix='kernel-witness-') as tmp:
            pool = Path(tmp) / 'pool.npz'
            team_pool.generate(pool, teams=2, seed_start=650000000, node=NODE, showdown_root=engine_showdown_root(),
                               source_commit_label=DECEMBER)
            _POOL['metadata'], _ = probe.load_pool(pool, None)
    return _POOL['metadata']


def run_probe_case(*, probe, case, rows, genders, vocabulary_sha256, pp_lengths):
    """Run the engine step (effect_probe.Engine: transition.step_with_chance) through the probe's script on the
    recorded inputs, with the probe's own tapes; project each step."""
    import numpy as np
    from gpu_engine import effect_probe as P
    metadata = december_metadata()
    if hashlib.sha256(json.dumps(metadata['vocabulary'], sort_keys=True).encode()).hexdigest() != vocabulary_sha256:
        raise AssertionError('the pool vocabulary is not the one the scenario was recorded with')
    if 'engine' not in _POOL:                     # one compiled step for every scenario (same tables, one lane)
        _POOL['engine'] = P.Engine(metadata, lanes=1)
    engine = _POOL['engine']
    engine.explicit_genders = genders
    state = engine.start(rows, initial_ties=[P.step_inputs(probe, case, 0)[1]['initial_tie']])
    steps, last = [], None
    for step, script in enumerate(probe['script']):
        pending = exact_bool(np.asarray(state.pending_residual)[0])
        body, aux = P.step_inputs(probe, case, step)
        if pending and last is not None:
            body, aux = last[0], dict(last[1], entry_ties=aux['entry_ties'])
        else:
            last = (body, aux)
        tape = dict(schema=P.TAPE_SCHEMA, nonce=f"{probe['move']}:0:{step}", **body,
                    entry_ties=list(aux['entry_ties']), resuming=pending)
        active = np.asarray(state.active)
        actions = [[max(0, P.engine_action(script[s], exact_int(active[0, s]))) for s in range(2)]]
        state = engine.advance(state, actions, [tape], [aux]).state
        arrays, _ = engine.views(state)
        steps.append(project_view(P.lane_view(arrays, 0)))
        if steps[-1]['ended']:
            break
    return consequences(steps, pp_lengths)


def observe_consequences(result):
    """The runner already projected the engine's consequences; the observation reads them as they are."""
    return dict(result)


# ---- activation predicates: from the simulator's own protocol lines, the rule really fired -----------------------

def pursuit_bench_entry_first(log):
    """bench_entry_first: the last foe faints to Pursuit with Destiny Bond up, and our switch-in runs before the win."""
    if not any('|move|' in l and '|Pursuit|' in l for l in log):
        return False
    wins = [i for i, l in enumerate(log) if l.startswith('|win|')]
    if not wins or not any('Destiny Bond' in l for l in log):
        return False
    faints = [i for i, l in enumerate(log[:wins[0]]) if l.startswith('|faint|p2a')]
    return bool(faints) and any(l.startswith('|switch|p1a') for l in log[faints[-1]:wins[0]])


def truant_repeat_trace_acts(log):
    """clock_and_volatile: a repeat Trace of Truant with no residual between leaves no volatile, so the holder acts on
    the next two turns where the clock alone would have it loaf."""
    traced = [i for i, l in enumerate(log) if l.startswith('|-ability|p1a') and 'Truant' in l and 'Trace' in l]
    if len(traced) < 2:
        return False
    after = log[traced[-1]:]
    moves = [i for i, l in enumerate(after) if l.startswith('|move|p1a')]
    loafs = [i for i, l in enumerate(after) if l.startswith('|cant|p1a') and 'Truant' in l]
    return len(moves) >= 2 and (not loafs or loafs[0] > moves[1])


def attract_survives_spikes_ko(log):
    """next_update: the source faints to Spikes on entry and the infatuation still acts afterwards, with no Attract
    end between (no Update ran)."""
    # A faint is a Spikes KO when the fainting Pokemon's own last damage event (since it entered) is the Spikes damage
    # that took it to 0: matched by identity and event, never by line position.
    last_damage = {}
    for i, line in enumerate(log):
        parts = line.split('|')
        if line.startswith(('|switch|', '|drag|', '|replace|')) and len(parts) > 2:
            last_damage.pop(parts[2], None)
        elif line.startswith('|-damage|') and len(parts) > 3:
            last_damage[parts[2]] = parts[3].endswith(' fnt') and any(p == '[from] Spikes' for p in parts[4:])
        if line.startswith('|faint|') and len(parts) > 2 and last_damage.get(parts[2]):
            for later in log[i + 1:]:
                if later.startswith('|-end|') and 'Attract' in later:
                    break
                if ('|-activate|' in later and 'move: Attract' in later) or (later.startswith('|cant|') and 'Attract' in later):
                    return True
    return False


# ---- grudge_source: the admitted December set list cannot carry Grudge ---------------------------------------------

def _toid(text):
    return ''.join(c for c in str(text).lower() if c.isalnum())


def grudge_rows(sets):
    """Every (species, role) of a Gen 3 random-battle set list whose movepool carries Grudge, any weight."""
    rows = []
    for species, entry in sorted(sets.items()):
        for index, role in enumerate(entry.get('sets') or ()):
            if any(_toid(m) == 'grudge' for m in role.get('movepool') or ()):
                rows.append([species, role.get('role', index)])
        if any(_toid(m) == 'grudge' for m in entry.get('moves') or ()):
            rows.append([species, '_top_level'])
    return rows
