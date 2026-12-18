"""Data-only kernel witnesses for the seven entry, replacement and sleep-refund mechanics rules.

Each witness test is an empty-body method decorated with ``@kernel_witness`` from
``tests/replay_rule_witness.py``. Runners, observations (with discriminating engine
controls) and log activation predicates (with activating and near-miss inactive
controls) are registered at module level from this module; the shared helper invokes
the real GPU engine step itself and owns every assertion.
"""
from __future__ import annotations

import atexit
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
import unittest

import numpy as np

try:
    from tests._showdown_root import engine_showdown_root
except ImportError:
    from _showdown_root import engine_showdown_root

from gpu_engine import effect_probe as probe
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
from pokezero.local_showdown import checkout_simulator_revision
from tests import _kernel_witness_tape as kwt
from tests import replay_rule_witness as witness

ROOT = Path(__file__).resolve().parents[1]
NODE = os.environ.get('A_NODE') or os.environ.get('NODE') or shutil.which('node')
WEATHER_ID_TO_SHOWDOWN = ('', 'raindance', 'sunnyday', 'sandstorm', 'hail')

# field -> (witness_file, witness_sha256, control_file, control_sha256, inactive_file, inactive_sha256)
WITNESS_SPECS: dict[str, tuple[str, str, str, str, str, str]] = {
    'white_herb_entry_drop': (
        'white_herb_entry_drop.json',
        'b89f59c37db6319b3ce2bb07dad6c9ca78ec552449336ad0f612d71faa7da8fc',
        'white_herb_entry_drop_control.json',
        '7cff3a2401537ba8cbd2721b4f8a3362414f840f26b48150507e8f451f1bba4e',
        'white_herb_entry_drop_inactive.json',
        '6f700a688fb919e1af14ea5eef047c84323f304bbf85fcf082b74f82a4131af3',
    ),
    'simultaneous_weather': (
        'simultaneous_weather.json',
        'f779731bbcb60aef4b91a0698d302acd9440b6a48238a1f3601bfbeeaf3b652f',
        'simultaneous_weather_control.json',
        'c792a072ce7ed875cea50aa19c00ef901776a56594270e07d3e68e14ffb770df',
        'simultaneous_weather_inactive.json',
        '48a39c27a80ead67ab81be894369896dc6b740c7db2e4430ae94971ceca332d9',
    ),
    'forecast_with_suppressor': (
        'forecast_with_suppressor.json',
        'b09e0aa33660cbf8b3e47a0f27de030618fd65c539dacf265f52c77903239e8c',
        'forecast_with_suppressor_control.json',
        'c0d46a476d87c4818c473be4be8eaa21b4a548616acde17b415579cca1e4638e',
        'forecast_with_suppressor_inactive.json',
        'f0af2a5cc0d0545d68417087da57255470ca81f379c816b1a43dd4d596716fc2',
    ),
    'tied_switch_in_sorts': (
        'tied_switch_in_sorts.json',
        '6e69824a6c1cb20f9382bc1d00c779a9d63f2a2b1bb3eefe011a9d215e175bbf',
        'tied_switch_in_sorts_control.json',
        '3299dfbacb81f978fd52f614ab34c40128b8eacd0ae57dba06370553a5d5674c',
        'tied_switch_in_sorts_inactive.json',
        'd137fc1091ad37c29a999fd2c9e3e66e32d15595bbfae1061289e7979b376e08',
    ),
    'spikes_ko_replacement': (
        'spikes_ko_replacement.json',
        '3b477070da7d86729e7ab12328fef52d77b5d2eac557082ce96b6b5f08acc98e',
        'spikes_ko_replacement_control.json',
        '14f8959f06e759865477089b97a12c1d317dd249469c14e244a1ecd7fa02627b',
        'spikes_ko_replacement_inactive.json',
        '6e33a99a3fbf41b0e01de044e1fe3735ace70105e1579039d7879b43c06cf117',
    ),
    'entry_ability_after_hazard_ko': (
        'entry_ability_after_hazard_ko.json',
        'cfd223d321d245428437dda3cdacd8f6408f608a0408dde9d7f60f8e9c699447',
        'entry_ability_after_hazard_ko_control.json',
        'dda3e4168c7e676db6e71b30da7a99258ead383d1c653669f2a476ba58501b47',
        'entry_ability_after_hazard_ko_inactive.json',
        '16a72f59eccb3366380ae14ee900ce88ee40f49163fe633675c92b892c9d114f',
    ),
    'sleep_skipped_time_refund': (
        'sleep_skipped_time_refund.json',
        '328cce7bc2ade9e3bfebd18317dd8ef39bd785f8dd4524ff8e164258d22dabe3',
        'sleep_skipped_time_refund_control.json',
        '58077355b42bd589680f9982dfa68ae4ab7944e7bebfdd9ef42dbcf473123bed',
        'sleep_skipped_time_refund_control.json',
        '58077355b42bd589680f9982dfa68ae4ab7944e7bebfdd9ef42dbcf473123bed',
    ),
}

# Expected tape generation of every replayed witness and observation control, per family (freeze ruling B.1): the five
# families re-recorded with random_power and residual_ties on every step are 'current'; the two retained families are
# the reviewed 'historical' generation (tests/_kernel_witness_tape.py tape_generation). Every step of both is checked.
EXPECTED_TAPE_GENERATION: dict[str, str] = {
    'white_herb_entry_drop': 'historical',
    'simultaneous_weather': 'current',
    'forecast_with_suppressor': 'current',
    'tied_switch_in_sorts': 'current',
    'spikes_ko_replacement': 'current',
    'entry_ability_after_hazard_ko': 'current',
    'sleep_skipped_time_refund': 'historical',
}


# ---- engine runner (receives scenario inputs only; compiles the engine step once per process) ------------------

_SESSION: dict | None = None


def _engine_session() -> dict:
    global _SESSION
    if _SESSION is not None:
        return _SESSION
    from gpu_engine import team_pool

    if not NODE:
        raise AssertionError('node executable is required to prepare scenario vocabularies')
    root = engine_showdown_root()
    observed = checkout_simulator_revision(root)
    if observed != ENGINE_MECHANICS_REVISION:
        raise AssertionError(
            f'engine Showdown checkout at {root} is {observed!r}, '
            f'expected {ENGINE_MECHANICS_REVISION!r}'
        )
    tmp = tempfile.TemporaryDirectory(prefix='kernel-witness-pool-')
    pool_path = Path(tmp.name) / 'pool.npz'
    team_pool.generate(
        pool_path,
        teams=2,
        seed_start=650000000,
        node=NODE,
        showdown_root=root,
        source_commit_label=ENGINE_MECHANICS_REVISION,
    )
    metadata, _ = probe.load_pool(pool_path, None)
    engine = probe.Engine(metadata, lanes=1)
    # Used strictly for prepare (mapping authored team sets to vocabulary row ids),
    # never for stepping battles: outcomes come solely from the real GPU engine step.
    prep = probe.Showdown(NODE, str(root))

    def _close():
        try:
            prep.close()
        finally:
            tmp.cleanup()

    atexit.register(_close)
    _SESSION = dict(engine=engine, prep=prep, vocab=metadata['vocabulary'], tmp=tmp)
    return _SESSION


def verify_source_probe(relpath: str, expected_sha256: str, *, root: Path = ROOT) -> dict:
    """Verify a source probe file still matches its pinned sha256 before loading it."""
    path = root / relpath
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected_sha256:
        raise AssertionError(
            f'{relpath}: source probe sha256 {digest} differs from pinned {expected_sha256}'
        )
    return probe.load_scenario(path)


# ---- recorded tapes as the engine step takes them -------------------------------------------------------------
#
# Two witnesses (white_herb_entry_drop, sleep_skipped_time_refund) were recorded before ChanceInputs gained random_power
# and residual_ties; the other five and their observation controls were re-recorded with both streams on every step
# (EXPECTED_TAPE_GENERATION). Every step goes through the shared path tests/_kernel_witness_tape.py advance_recorded:
# current tapes step as recorded; a historical tape only on the reviewed generation, with non-reachability established
# on the actual state first, no supplied operand surviving suspension, and the mutation control.


def assert_record_generation(name: str, record: dict, expected: str) -> None:
    """The per-record generation assertion of the inventory: every replayed step of the record has the expected
    generation ('current' or 'historical') by tests/_kernel_witness_tape.py tape_generation (which itself refuses an
    unknown, incomplete or malformed tape by name), and the record has at least one step. Raises AssertionError
    naming the first step whose generation differs (so a record mixing the two generations is rejected)."""
    from gpu_engine import transition
    historical = {'historical': True, 'current': False}[expected]
    steps = 0
    for case in record['inputs']['kwargs']['cases']:
        for st_in in case['steps']:
            steps += 1
            observed = kwt.tape_generation([st_in['tape']], [st_in['aux']], transition, probe)
            if observed is not historical:
                raise AssertionError(
                    f"{name} case {case['case_id']} step {st_in['step']}: tape generation is "
                    f"{'historical' if observed else 'current'}, expected {expected}"
                )
    if steps == 0:
        raise AssertionError(f'{name}: the record has no replayed step')


def run_kernel_probe(*, source_probe: str, source_probe_sha256: str, cases: list[dict]) -> dict:
    """Run the real GPU engine step on the scenario's recorded inputs and return raw state views."""
    session = _engine_session()
    engine, prep, vocab = session['engine'], session['prep'], session['vocab']
    loaded = verify_source_probe(source_probe, source_probe_sha256)
    prepared = prep.ask(cmd='prepare', teams=loaded['teams'])
    if prepared['vocabulary'] != vocab:
        raise AssertionError('prepared vocabulary differs from engine pool metadata')
    engine.explicit_genders = prepared.get('genders')

    out_cases = []
    for case in cases:
        state = engine.start(prepared['rows'], initial_ties=[int(case['initial_tie'])])
        init_arrays, _ = engine.views(state)
        step_views = []
        for st_in in case['steps']:
            active = np.asarray(state.active)
            actions = [[probe.engine_action(st_in['choices'][s], int(active[0, s])) for s in range(2)]]
            step_result = kwt.advance_recorded(engine, state, actions, [st_in['tape']], [st_in['aux']], vocabulary=vocab)
            state = step_result.state
            if bool(np.asarray(step_result.invalid_actions)[0]):
                raise AssertionError(f"{source_probe} step {st_in['step']}: engine reported invalid action")
            arrays, _ = engine.views(state)
            step_views.append(probe.lane_view(arrays, 0))
        out_cases.append(dict(
            case_id=case['case_id'],
            assignment=case['assignment'],
            init=probe.lane_view(init_arrays, 0),
            steps=step_views,
        ))
    return dict(vocab=vocab, cases=out_cases)


# ---- module-level observations (extract discriminating consequences from the runner's engine views) -------------

def _type_names(vocab: dict, type_ids) -> list[str]:
    return [vocab['types'][int(x)] for x in type_ids if int(x)]


def observe_white_herb_entry_drop(result: dict) -> dict:
    v0 = result['cases'][0]['steps'][0]
    return {'target_hp_after_step0': int(v0['hp'][1, 1])}


def observe_simultaneous_weather(result: dict) -> dict:
    steps = result['cases'][0]['steps']
    v2, v3 = steps[2], steps[3]
    return {
        'weather_after_entry': WEATHER_ID_TO_SHOWDOWN[int(v2['weather'])],
        'hp_after_exchange': [int(v3['hp'][0, 1]), int(v3['hp'][1, 1])],
    }


def observe_forecast_with_suppressor(result: dict) -> dict:
    steps = result['cases'][0]['steps']
    v2, v3 = steps[2], steps[3]
    return {
        'castform_types_after_entry': _type_names(result['vocab'], v2['types'][0, 1]),
        'target_hp_after_weatherball': int(v3['hp'][1, 1]),
    }


def observe_tied_switch_in_sorts(result: dict) -> dict:
    steps = result['cases'][0]['steps']
    v2, v3 = steps[2], steps[3]
    return {
        'weather_after_entry_tie1': WEATHER_ID_TO_SHOWDOWN[int(v2['weather'])],
        'hp_after_exchange_tie1': [int(v3['hp'][0, 1]), int(v3['hp'][1, 1])],
    }


def observe_spikes_ko_replacement(result: dict) -> dict:
    steps = result['cases'][0]['steps']
    v5, v6 = steps[5], steps[6]
    return {
        'active_after_ko': [int(v5['active'][0]), int(v5['active'][1])],
        'weather_after_replacement': WEATHER_ID_TO_SHOWDOWN[int(v6['weather'])],
        'p2_entrant_hp_after_replacement': int(v6['hp'][1, 1]),
    }


def observe_entry_ability_after_hazard_ko(result: dict) -> dict:
    steps = result['cases'][0]['steps']
    v6, v7 = steps[6], steps[7]
    return {
        'replacement_boosts_after_entry': [int(x) for x in v6['boosts'][1, 2]],
        'faster_entrant_hp_after_exchange': int(v7['hp'][0, 1]),
    }


def observe_sleep_skipped_time_refund(result: dict) -> dict:
    v3 = result['cases'][0]['steps'][3]
    return {'bench_sleep_time_after_switch_out': int(v3['status_counter'][0, 0])}


# ---- module-level activation predicates over recorded simulator protocol logs ---------------------------------

def _split_battles(log: list[str]) -> list[list[str]]:
    starts = [i for i, line in enumerate(log) if line == '|start']
    if not starts:
        return []
    return [log[a:b] for a, b in zip(starts, starts[1:] + [len(log)])]


def _turn_segments(battle: list[str]) -> list[list[str]]:
    marks = [i for i, line in enumerate(battle) if line.startswith('|turn|')]
    if not marks:
        return [battle]
    segs = [battle[:marks[0]]]
    for a, b in zip(marks, marks[1:] + [len(battle)]):
        segs.append(battle[a:b])
    return segs


def _slot_of(ident: str) -> str:
    return ident.split(':', 1)[0].strip()


def _species_of(ident: str) -> str:
    return ident.split(':', 1)[1].strip() if ':' in ident else ''


def _ability_weather_events(lines: list[str]) -> list[tuple[int, str, str]]:
    """Ordered (line_index, weather, side_slot) for |-weather|<W>|[from] ability: ...|[of] <ident>."""
    out = []
    for idx, line in enumerate(lines):
        if not line.startswith('|-weather|'):
            continue
        parts = line.split('|')
        if len(parts) < 5:
            continue
        from_part = next((p for p in parts[3:] if p.startswith('[from] ability:')), None)
        of_part = next((p for p in parts[3:] if p.startswith('[of] ')), None)
        if from_part and of_part:
            out.append((idx, parts[2], _slot_of(of_part[5:])))
    return out


def _switch_events(lines: list[str]) -> list[tuple[int, str, int | None]]:
    """Ordered (line_index, side_slot, level) for |switch| lines."""
    out = []
    for idx, line in enumerate(lines):
        if not line.startswith('|switch|'):
            continue
        parts = line.split('|')
        if len(parts) < 4:
            continue
        level = None
        for token in parts[3].split(','):
            t = token.strip()
            if t.startswith('L') and t[1:].isdigit():
                level = int(t[1:])
        out.append((idx, _slot_of(parts[2]), level))
    return out


def _replacement_phases(battle: list[str]) -> list[list[str]]:
    out = []
    for seg in _turn_segments(battle)[1:]:
        faints = [i for i, line in enumerate(seg) if line.startswith('|faint|')]
        if len(faints) >= 2:
            out.append(seg[faints[0]:])
    return out


def _per_entrant_weather_pair(phase: list[str]) -> tuple[int, int] | None:
    """Return (level_first, level_second) when two opposite-side entrants each set a distinct ability weather
    immediately on entry (first weather fires before the second entrant's |switch|, second weather after it)."""
    if any('|0 fnt|[from] Spikes' in line for line in phase):
        return None
    switches = _switch_events(phase)
    weathers = _ability_weather_events(phase)
    if len(switches) < 2 or len(weathers) < 2:
        return None
    (sw1_i, sw1_s, sw1_lv), (sw2_i, sw2_s, sw2_lv) = switches[0], switches[1]
    (w1_i, w1_name, w1_s), (w2_i, w2_name, w2_s) = weathers[0], weathers[1]
    if sw1_s == sw2_s or w1_s != sw1_s or w2_s != sw2_s or w1_name == w2_name:
        return None
    if not (sw1_i < w1_i < sw2_i < w2_i):
        return None
    if sw1_lv is None or sw2_lv is None:
        return None
    return (sw1_lv, sw2_lv)


def activated_white_herb_entry_drop(log: list[str]) -> bool:
    for battle in _split_battles(log):
        for seg in _turn_segments(battle)[1:]:
            intimidated = None
            restored = False
            for idx, line in enumerate(seg):
                parts = line.split('|')
                if line.startswith('|-ability|') and len(parts) >= 4 and parts[3] == 'Intimidate':
                    intimidated = _slot_of(parts[2])
                elif intimidated and line.startswith('|-unboost|') and len(parts) >= 4 and parts[3] == 'atk':
                    holder = _slot_of(parts[2])
                    if holder != intimidated:
                        intimidated = holder
                elif intimidated and line.startswith('|-enditem|') and len(parts) >= 4 and parts[3] == 'White Herb':
                    if _slot_of(parts[2]) == intimidated:
                        restored = True
                elif restored and line.startswith('|-clearnegativeboost|') and len(parts) >= 3:
                    if _slot_of(parts[2]) == intimidated:
                        if any(later.startswith(f'|move|{intimidated}:') for later in seg[idx + 1:]):
                            return True
    return False


def activated_simultaneous_weather(log: list[str]) -> bool:
    battles = _split_battles(log)
    if len(battles) != 1:
        return False
    for phase in _replacement_phases(battles[0]):
        pair = _per_entrant_weather_pair(phase)
        if pair is not None and pair[0] != pair[1]:
            return True
    return False


def activated_forecast_with_suppressor(log: list[str]) -> bool:
    has_forecast_forme = False
    has_suppressor = False
    for battle in _split_battles(log):
        for phase in _replacement_phases(battle):
            switches = _switch_events(phase)
            if len({s for _, s, _ in switches}) >= 2 and any(
                l.startswith('|-formechange|') and '|Castform-' in l and '[from] ability: Forecast' in l
                for l in phase
            ):
                has_forecast_forme = True
        if any(
            'suppressed by Air Lock' in line
            or (line.startswith('|-ability|') and ('|Cloud Nine' in line or '|Air Lock' in line))
            for line in battle
        ):
            has_suppressor = True
    return has_forecast_forme and has_suppressor


def activated_tied_switch_in_sorts(log: list[str]) -> bool:
    for battle in _split_battles(log):
        for phase in _replacement_phases(battle):
            pair = _per_entrant_weather_pair(phase)
            if pair is not None and pair[0] == pair[1]:
                return True
    return False


def activated_spikes_ko_replacement(log: list[str]) -> bool:
    for battle in _split_battles(log):
        for phase in _replacement_phases(battle):
            ko_side = None
            replaced_same_side = False
            for line in phase:
                parts = line.split('|')
                if ko_side is None and line.startswith('|-damage|') and '|0 fnt|[from] Spikes' in line:
                    ko_side = _slot_of(parts[2])
                elif ko_side is not None and not replaced_same_side and line.startswith('|switch|'):
                    if _slot_of(parts[2]) == ko_side:
                        replaced_same_side = True
                    else:
                        break
                elif replaced_same_side and line.startswith('|switch|'):
                    if _slot_of(parts[2]) != ko_side:
                        return True
    return False


def activated_entry_ability_after_hazard_ko(log: list[str]) -> bool:
    for battle in _split_battles(log):
        for phase in _replacement_phases(battle):
            first_entrant = None
            ko_side = None
            replacement_in = False
            for line in phase:
                parts = line.split('|')
                if first_entrant is None and line.startswith('|switch|'):
                    first_entrant = _slot_of(parts[2])
                elif first_entrant is not None and ko_side is None and line.startswith('|-damage|') and '|0 fnt|[from] Spikes' in line:
                    side = _slot_of(parts[2])
                    if side != first_entrant:
                        ko_side = side
                elif ko_side is not None and not replacement_in and line.startswith('|switch|'):
                    if _slot_of(parts[2]) == ko_side:
                        replacement_in = True
                elif replacement_in and line.startswith('|-ability|') and len(parts) >= 4:
                    if _slot_of(parts[2]) == first_entrant and parts[3] in ('Intimidate', 'Trace'):
                        return True
    return False


def activated_sleep_skipped_time_refund(log: list[str]) -> bool:
    for battle in _split_battles(log):
        sleeper = None
        used_sleep_talk = False
        for line in battle:
            parts = line.split('|')
            if line.startswith('|-status|') and len(parts) >= 4 and parts[3] == 'slp':
                sleeper = (_slot_of(parts[2]), _species_of(parts[2]))
                used_sleep_talk = False
            elif sleeper and line.startswith('|move|') and len(parts) >= 4 and parts[3] == 'Sleep Talk':
                if (_slot_of(parts[2]), _species_of(parts[2])) == sleeper:
                    used_sleep_talk = True
            elif sleeper and used_sleep_talk and line.startswith('|switch|') and len(parts) >= 3:
                if _slot_of(parts[2]) == sleeper[0] and _species_of(parts[2]) != sleeper[1]:
                    return True
    return False


# ---- registrations (each field's runner, observation + control, and activation + controls) --------------------

_OBSERVATIONS = {
    'white_herb_entry_drop': (observe_white_herb_entry_drop, ('target_hp_after_step0',)),
    'simultaneous_weather': (observe_simultaneous_weather, ('weather_after_entry', 'hp_after_exchange')),
    'forecast_with_suppressor': (
        observe_forecast_with_suppressor, ('castform_types_after_entry', 'target_hp_after_weatherball'),
    ),
    'tied_switch_in_sorts': (
        observe_tied_switch_in_sorts, ('weather_after_entry_tie1', 'hp_after_exchange_tie1'),
    ),
    'spikes_ko_replacement': (
        observe_spikes_ko_replacement,
        ('active_after_ko', 'weather_after_replacement', 'p2_entrant_hp_after_replacement'),
    ),
    'entry_ability_after_hazard_ko': (
        observe_entry_ability_after_hazard_ko,
        ('replacement_boosts_after_entry', 'faster_entrant_hp_after_exchange'),
    ),
    'sleep_skipped_time_refund': (observe_sleep_skipped_time_refund, ('bench_sleep_time_after_switch_out',)),
}

_ACTIVATIONS = {
    'white_herb_entry_drop': activated_white_herb_entry_drop,
    'simultaneous_weather': activated_simultaneous_weather,
    'forecast_with_suppressor': activated_forecast_with_suppressor,
    'tied_switch_in_sorts': activated_tied_switch_in_sorts,
    'spikes_ko_replacement': activated_spikes_ko_replacement,
    'entry_ability_after_hazard_ko': activated_entry_ability_after_hazard_ko,
    'sleep_skipped_time_refund': activated_sleep_skipped_time_refund,
}

for _field, (_w_file, _w_sha, _c_file, _c_sha, _i_file, _i_sha) in WITNESS_SPECS.items():
    witness.register_runner(_field, f'run_{_field}', run_kernel_probe)
    _obs_fn, _obs_keys = _OBSERVATIONS[_field]
    witness.register_observation(
        _field,
        f'observe_{_field}',
        _obs_fn,
        keys=_obs_keys,
        control=_c_file,
        control_sha256=_c_sha,
    )
    witness.register_activation(
        _field,
        f'activated_{_field}',
        _ACTIVATIONS[_field],
        activating=_w_file,
        activating_sha256=_w_sha,
        inactive=_i_file,
        inactive_sha256=_i_sha,
    )


# ---- pin and cross-rule guard tests ---------------------------------------------------------------------------

class ProbePinGuardTests(unittest.TestCase):
    """Fixture digests, source-probe sha256 pins, data-only checks, and cross-rule activation refusal."""

    def test_pinned_probes_match_recorded_digests(self):
        from tests import replay_rule_enrolment as table
        for field, (w_file, w_sha, c_file, c_sha, i_file, i_sha) in WITNESS_SPECS.items():
            with self.subTest(field=field):
                entry = table.KERNEL_WITNESSES[field]
                self.assertEqual(entry[:2], (w_file, w_sha))
                w_sc = witness.load_scenario(w_file, w_sha)
                self.assertEqual((w_sc['field'], w_sc['value']), (field, entry[2]))
                verify_source_probe(w_sc['provenance']['source_probe'], w_sc['provenance']['source_probe_sha256'])
                c_sc = witness.load_scenario(c_file, c_sha)
                self.assertEqual(c_sc['field'], field)
                verify_source_probe(c_sc['provenance']['source_probe'], c_sc['provenance']['source_probe_sha256'])
                i_sc = witness.load_scenario(i_file, i_sha)
                self.assertEqual(i_sc['field'], field)
                verify_source_probe(i_sc['provenance']['source_probe'], i_sc['provenance']['source_probe_sha256'])

    def test_probe_digest_mismatch_is_refused(self):
        w_file, w_sha, *_ = WITNESS_SPECS['white_herb_entry_drop']
        sc = witness.load_scenario(w_file, w_sha)
        relpath = sc['provenance']['source_probe']
        expected = sc['provenance']['source_probe_sha256']
        with tempfile.TemporaryDirectory(prefix='kernel-witness-pin-') as tmp:
            copy_path = Path(tmp) / relpath
            copy_path.parent.mkdir(parents=True, exist_ok=True)
            copy_path.write_bytes((ROOT / relpath).read_bytes() + b'\n')
            with self.assertRaisesRegex(AssertionError, 'source probe sha256'):
                verify_source_probe(relpath, expected, root=Path(tmp))

    def test_activation_predicates_refuse_every_other_rules_scenario_and_near_miss_and_empty(self):
        loaded = {f: witness.load_scenario(s[0], s[1]) for f, s in WITNESS_SPECS.items()}
        for target_field, spec in WITNESS_SPECS.items():
            predicate = _ACTIVATIONS[target_field]
            self.assertIs(predicate([]), False)
            inactive = witness.load_scenario(spec[4], spec[5])
            self.assertIs(predicate(list(inactive['log'])), False)
            for source_field, sc in loaded.items():
                with self.subTest(predicate=target_field, scenario=source_field):
                    self.assertIs(predicate(list(sc['log'])), target_field == source_field)

    def test_every_replayed_tape_has_its_familys_expected_generation(self):
        """The witness and the observation control are the scenarios run_kernel_probe replays. Every step of both has
        its family's expected generation in EXPECTED_TAPE_GENERATION (five re-recorded families current, the two
        retained families historical; freeze ruling B.1), by assert_record_generation, and each has a step."""
        self.assertEqual(set(EXPECTED_TAPE_GENERATION), set(WITNESS_SPECS))
        self.assertEqual(sorted(EXPECTED_TAPE_GENERATION.values()), ['current'] * 5 + ['historical'] * 2)
        for field, (w_file, w_sha, c_file, c_sha, _i_file, _i_sha) in WITNESS_SPECS.items():
            for role, name, sha in (('witness', w_file, w_sha), ('control', c_file, c_sha)):
                with self.subTest(field=field, role=role):
                    assert_record_generation(name, witness.load_scenario(name, sha), EXPECTED_TAPE_GENERATION[field])

    def test_a_mixed_or_incomplete_generation_record_fails_the_inventory(self):
        """Negative controls for the inventory. One step of a re-recorded record reverted to the historical generation
        makes the record mixed, and the same per-record assertion the inventory uses rejects it; a record without a
        step is rejected by it too; a step lacking only one of the pair is an unknown generation; a step lacking the
        pair and effect is an incomplete predecessor."""
        import copy
        from gpu_engine import transition

        def generation(st_in):
            return kwt.tape_generation([st_in['tape']], [st_in['aux']], transition, probe)

        w_file, w_sha = WITNESS_SPECS['simultaneous_weather'][:2]
        expected = EXPECTED_TAPE_GENERATION['simultaneous_weather']
        record = witness.load_scenario(w_file, w_sha)
        assert_record_generation(w_file, record, expected)
        steps = record['inputs']['kwargs']['cases'][0]['steps']
        self.assertEqual({generation(st_in) for st_in in steps}, {False})

        mixed = copy.deepcopy(record)
        mixed_steps = mixed['inputs']['kwargs']['cases'][0]['steps']
        for name in kwt.HISTORICAL_ABSENT:
            del mixed_steps[0]['tape'][name]
        self.assertEqual({generation(st_in) for st_in in mixed_steps}, {True, False})
        with self.assertRaisesRegex(AssertionError, 'tape generation is historical, expected current'):
            assert_record_generation(w_file, mixed, expected)

        empty = copy.deepcopy(record)
        empty['inputs']['kwargs']['cases'][0]['steps'] = []
        with self.assertRaisesRegex(AssertionError, 'no replayed step'):
            assert_record_generation(w_file, empty, expected)

        for drop, pattern in ((('random_power',), 'unknown tape generation'),
                              (('residual_ties',), 'unknown tape generation'),
                              (kwt.HISTORICAL_ABSENT + ('effect',), 'incomplete predecessor tape')):
            broken = copy.deepcopy(steps[0])
            for name in drop:
                del broken['tape'][name]
            with self.subTest(drop=drop), self.assertRaisesRegex(witness.WitnessError, pattern):
                generation(broken)

    def test_decorator_refuses_callables_in_witness_data(self):
        with self.assertRaises(witness.WitnessError):
            witness.kernel_witness(
                'white_herb_entry_drop',
                scenario='white_herb_entry_drop.json',
                sha256=WITNESS_SPECS['white_herb_entry_drop'][1],
                runner=run_kernel_probe,
                observe='observe_white_herb_entry_drop',
                activation='activated_white_herb_entry_drop',
            )


# ---- seven data-only @kernel_witness tests (method bodies never run) ------------------------------------------

class SwitchInKernelWitnessTests(unittest.TestCase):
    """Seven data-only @kernel_witness declarations executed through the shared witness helper."""

    @witness.kernel_witness(
        'white_herb_entry_drop',
        scenario='white_herb_entry_drop.json',
        sha256='b89f59c37db6319b3ce2bb07dad6c9ca78ec552449336ad0f612d71faa7da8fc',
        runner='run_white_herb_entry_drop',
        observe='observe_white_herb_entry_drop',
        activation='activated_white_herb_entry_drop',
    )
    def test_white_herb_entry_drop(self):
        pass

    @witness.kernel_witness(
        'simultaneous_weather',
        scenario='simultaneous_weather.json',
        sha256='f779731bbcb60aef4b91a0698d302acd9440b6a48238a1f3601bfbeeaf3b652f',
        runner='run_simultaneous_weather',
        observe='observe_simultaneous_weather',
        activation='activated_simultaneous_weather',
    )
    def test_simultaneous_weather(self):
        pass

    @witness.kernel_witness(
        'forecast_with_suppressor',
        scenario='forecast_with_suppressor.json',
        sha256='b09e0aa33660cbf8b3e47a0f27de030618fd65c539dacf265f52c77903239e8c',
        runner='run_forecast_with_suppressor',
        observe='observe_forecast_with_suppressor',
        activation='activated_forecast_with_suppressor',
    )
    def test_forecast_with_suppressor(self):
        pass

    @witness.kernel_witness(
        'tied_switch_in_sorts',
        scenario='tied_switch_in_sorts.json',
        sha256='6e69824a6c1cb20f9382bc1d00c779a9d63f2a2b1bb3eefe011a9d215e175bbf',
        runner='run_tied_switch_in_sorts',
        observe='observe_tied_switch_in_sorts',
        activation='activated_tied_switch_in_sorts',
    )
    def test_tied_switch_in_sorts(self):
        pass

    @witness.kernel_witness(
        'spikes_ko_replacement',
        scenario='spikes_ko_replacement.json',
        sha256='3b477070da7d86729e7ab12328fef52d77b5d2eac557082ce96b6b5f08acc98e',
        runner='run_spikes_ko_replacement',
        observe='observe_spikes_ko_replacement',
        activation='activated_spikes_ko_replacement',
    )
    def test_spikes_ko_replacement(self):
        pass

    @witness.kernel_witness(
        'entry_ability_after_hazard_ko',
        scenario='entry_ability_after_hazard_ko.json',
        sha256='cfd223d321d245428437dda3cdacd8f6408f608a0408dde9d7f60f8e9c699447',
        runner='run_entry_ability_after_hazard_ko',
        observe='observe_entry_ability_after_hazard_ko',
        activation='activated_entry_ability_after_hazard_ko',
    )
    def test_entry_ability_after_hazard_ko(self):
        pass

    @witness.kernel_witness(
        'sleep_skipped_time_refund',
        scenario='sleep_skipped_time_refund.json',
        sha256='328cce7bc2ade9e3bfebd18317dd8ef39bd785f8dd4524ff8e164258d22dabe3',
        runner='run_sleep_skipped_time_refund',
        observe='observe_sleep_skipped_time_refund',
        activation='activated_sleep_skipped_time_refund',
    )
    def test_sleep_skipped_time_refund(self):
        pass


if __name__ == '__main__':
    unittest.main()
