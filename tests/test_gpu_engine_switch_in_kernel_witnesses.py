"""Kernel witnesses for the seven entry, replacement and sleep-refund mechanics rules.

Each test is decorated with ``@kernel_witness(field, scenario)`` from
``tests/replay_rule_witness.py``. The recorded scenario under
``tests/fixtures/kernel_witness/`` carries the successor simulator's protocol log
and post-step truth, bound by sha256 in ``tests/replay_rule_enrolment.py``.
Each test verifies the source probe's sha256, steps the real GPU engine
(``gpu_engine.transition.initialize`` and ``step_with_chance``) on the scenario's
inputs, and returns the engine's own discriminating consequence dict; the shared
witness helper owns every assertion.
"""
from __future__ import annotations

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
from gpu_engine.request_law import seat_requests
from pokezero.local_showdown import checkout_simulator_revision
from tests import replay_rule_witness as witness

ROOT = Path(__file__).resolve().parents[1]
NODE = os.environ.get('A_NODE') or os.environ.get('NODE') or shutil.which('node')
WEATHER_ID_TO_SHOWDOWN = ('', 'raindance', 'sunnyday', 'sandstorm', 'hail')

WITNESS_SCENARIOS: dict[str, str] = {
    'white_herb_entry_drop': 'white_herb_entry_drop.json',
    'simultaneous_weather': 'simultaneous_weather.json',
    'forecast_with_suppressor': 'forecast_with_suppressor.json',
    'tied_switch_in_sorts': 'tied_switch_in_sorts.json',
    'spikes_ko_replacement': 'spikes_ko_replacement.json',
    'entry_ability_after_hazard_ko': 'entry_ability_after_hazard_ko.json',
    'sleep_skipped_time_refund': 'sleep_skipped_time_refund.json',
}


def _split_battles(log: list[str]) -> list[list[str]]:
    starts = [i for i, line in enumerate(log) if line == '|start']
    if not starts:
        return []
    ends = starts[1:] + [len(log)]
    return [log[a:b] for a, b in zip(starts, ends)]


def _turn_segments(battle: list[str]) -> list[list[str]]:
    """Split one battle log into segments: index 0 is startup (before |turn|1), index k is turn k."""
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


def _ability_weather_setters(lines: list[str]) -> list[tuple[str, str]]:
    """Ordered (weather, side_slot) pairs for |-weather|<W>|[from] ability: ...|[of] <ident> lines."""
    out = []
    for line in lines:
        if not line.startswith('|-weather|'):
            continue
        parts = line.split('|')
        if len(parts) < 5:
            continue
        weather = parts[2]
        from_part = next((p for p in parts[3:] if p.startswith('[from] ability:')), None)
        of_part = next((p for p in parts[3:] if p.startswith('[of] ')), None)
        if from_part and of_part:
            out.append((weather, _slot_of(of_part[5:])))
    return out


def _replacement_phases(battle: list[str]) -> list[list[str]]:
    """Post-double-faint replacement slices within turn >= 1 segments (from first |faint| to segment end)."""
    out = []
    for seg in _turn_segments(battle)[1:]:
        faints = [i for i, line in enumerate(seg) if line.startswith('|faint|')]
        if len(faints) >= 2:
            out.append(seg[faints[0]:])
    return out


def _activated_white_herb_entry_drop(log: list[str]) -> bool:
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


def _activated_simultaneous_weather(log: list[str]) -> bool:
    battles = _split_battles(log)
    if len(battles) != 1:
        return False
    for phase in _replacement_phases(battles[0]):
        if any('|0 fnt|[from] Spikes' in line for line in phase):
            continue
        setters = _ability_weather_setters(phase)
        if len(setters) >= 2 and len({s for _, s in setters}) >= 2 and len({w for w, _ in setters}) >= 2:
            return True
    return False


def _activated_forecast_with_suppressor(log: list[str]) -> bool:
    has_forecast_forme = False
    has_suppressor = False
    for battle in _split_battles(log):
        for phase in _replacement_phases(battle):
            switches = [_slot_of(l.split('|')[2]) for l in phase if l.startswith('|switch|') and len(l.split('|')) >= 3]
            if len(set(switches)) >= 2 and any(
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


def _activated_tied_switch_in_sorts(log: list[str]) -> bool:
    battles = _split_battles(log)
    if len(battles) < 2:
        return False
    orders = set()
    for battle in battles:
        startup = _turn_segments(battle)[0]
        setters = _ability_weather_setters(startup)
        if len(setters) >= 2:
            orders.add(tuple(side for _, side in setters[:2]))
    return ('p1a', 'p2a') in orders and ('p2a', 'p1a') in orders


def _activated_spikes_ko_replacement(log: list[str]) -> bool:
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


def _activated_entry_ability_after_hazard_ko(log: list[str]) -> bool:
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


def _activated_sleep_skipped_time_refund(log: list[str]) -> bool:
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


witness.register_activation(
    'white_herb_entry_drop',
    _activated_white_herb_entry_drop,
    ('holder_item_after_step0', 'holder_boosts_after_step0', 'target_hp_after_step0'),
)
witness.register_activation(
    'simultaneous_weather',
    _activated_simultaneous_weather,
    ('weather_after_entry', 'hp_after_exchange'),
)
witness.register_activation(
    'forecast_with_suppressor',
    _activated_forecast_with_suppressor,
    ('castform_types_after_entry', 'target_hp_after_weatherball'),
)
witness.register_activation(
    'tied_switch_in_sorts',
    _activated_tied_switch_in_sorts,
    ('weather_by_tie_order', 'hp_by_tie_order'),
)
witness.register_activation(
    'spikes_ko_replacement',
    _activated_spikes_ko_replacement,
    ('active_after_ko', 'requested_seats_after_ko', 'active_after_replacement',
     'weather_after_replacement', 'p2_entrant_hp_after_replacement'),
)
witness.register_activation(
    'entry_ability_after_hazard_ko',
    _activated_entry_ability_after_hazard_ko,
    ('replacement_boosts_after_entry', 'faster_entrant_hp_after_exchange'),
)
witness.register_activation(
    'sleep_skipped_time_refund',
    _activated_sleep_skipped_time_refund,
    ('bench_sleep_time_after_switch_out', 'active_sleep_time_after_reentry'),
)


def verify_source_probe(scenario: dict, *, root: Path = ROOT) -> dict:
    """Verify the source probe file named in provenance still matches its pinned sha256."""
    prov = scenario['provenance']
    relpath = prov['source_probe']
    expected = prov['source_probe_sha256']
    path = root / relpath
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise AssertionError(
            f'{relpath}: source probe sha256 {digest} differs from pinned {expected}'
        )
    return probe.load_scenario(path)


class ProbePinGuardTests(unittest.TestCase):
    """Fixture digests, source-probe sha256 pins, and cross-rule activation refusal."""

    def test_pinned_probes_match_recorded_digests(self):
        from tests import replay_rule_enrolment as table
        for field, filename in WITNESS_SCENARIOS.items():
            with self.subTest(field=field):
                entry = table.KERNEL_WITNESSES[field]
                self.assertIsInstance(entry, tuple)
                self.assertEqual(len(entry), 3)
                self.assertEqual(entry[0], filename)
                self.assertEqual(witness.scenario_digest(filename), entry[1])
                sc = witness.load_scenario(filename)
                self.assertEqual(sc['field'], field)
                self.assertEqual(sc['value'], entry[2])
                verify_source_probe(sc)

    def test_probe_digest_mismatch_is_refused(self):
        sc = witness.load_scenario(WITNESS_SCENARIOS['white_herb_entry_drop'])
        relpath = sc['provenance']['source_probe']
        with tempfile.TemporaryDirectory(prefix='kernel-witness-pin-') as tmp:
            copy_path = Path(tmp) / relpath
            copy_path.parent.mkdir(parents=True, exist_ok=True)
            copy_path.write_bytes((ROOT / relpath).read_bytes() + b'\n')
            with self.assertRaisesRegex(AssertionError, 'source probe sha256'):
                verify_source_probe(sc, root=Path(tmp))

    def test_activation_predicates_refuse_every_other_rules_scenario(self):
        loaded = {field: witness.load_scenario(name) for field, name in WITNESS_SCENARIOS.items()}
        for target_field in WITNESS_SCENARIOS:
            self.assertEqual(witness.ACTIVATION_OWNER[target_field], __name__)
            activated, keys = witness.ACTIVATION[target_field]
            self.assertTrue(keys)
            for source_field, sc in loaded.items():
                with self.subTest(predicate=target_field, scenario=source_field):
                    self.assertEqual(
                        activated(list(sc['log'])),
                        target_field == source_field,
                        f'ACTIVATION[{target_field!r}] gave unexpected result on {source_field!r}',
                    )

    def test_helper_refuses_wrong_rule_scenario_and_wrong_outcome(self):
        with self.assertRaises(witness.WitnessError):
            witness._kernel(
                self,
                ('white_herb_entry_drop', WITNESS_SCENARIOS['simultaneous_weather']),
                {},
            )
        sc = witness.load_scenario(WITNESS_SCENARIOS['white_herb_entry_drop'])
        wrong = dict(sc['outcome'], target_hp_after_step0=sc['outcome']['target_hp_after_step0'] + 1)
        with self.assertRaises(witness.WitnessError):
            witness._kernel(
                self,
                ('white_herb_entry_drop', WITNESS_SCENARIOS['white_herb_entry_drop']),
                wrong,
            )


class SwitchInKernelWitnessTests(unittest.TestCase):
    """Seven @kernel_witness tests running the real GPU engine step on recorded scenarios."""

    @classmethod
    def setUpClass(cls):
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
        cls._tmp = tempfile.TemporaryDirectory(prefix='kernel-witness-pool-')
        cls.addClassCleanup(cls._tmp.cleanup)
        pool_path = Path(cls._tmp.name) / 'pool.npz'
        team_pool.generate(
            pool_path,
            teams=2,
            seed_start=650000000,
            node=NODE,
            showdown_root=root,
            source_commit_label=ENGINE_MECHANICS_REVISION,
        )
        cls.metadata, _ = probe.load_pool(pool_path, None)
        cls.vocab = cls.metadata['vocabulary']
        cls.lanes = max(
            len(witness.load_scenario(name)['inputs']['cases'])
            for name in WITNESS_SCENARIOS.values()
        )
        cls.engine = probe.Engine(cls.metadata, lanes=cls.lanes)
        # Used strictly for prepare (translating authored teams into vocabulary row ids),
        # never for stepping battles: battle outcomes come solely from the real JAX engine step.
        cls._prep = probe.Showdown(NODE, str(root))
        cls.addClassCleanup(cls._prep.close)

    def _run_engine(self, filename: str) -> list[dict]:
        """Run the real GPU engine step over every case in the scenario's recorded inputs.

        Returns one dict per case with ``init`` and ``steps`` numpy state views.
        """
        scenario = witness.load_scenario(filename)
        source_probe = verify_source_probe(scenario)
        prepared = self._prep.ask(cmd='prepare', teams=source_probe['teams'])
        if prepared['vocabulary'] != self.vocab:
            raise AssertionError('prepared vocabulary differs from engine pool metadata')
        self.engine.explicit_genders = prepared.get('genders')

        cases = scenario['inputs']['cases']
        n_cases = len(cases)
        init_ties = [int(c['initial_tie']) for c in cases]
        lane_init_ties = init_ties + [init_ties[0]] * (self.lanes - n_cases)
        state = self.engine.start(prepared['rows'], initial_ties=lane_init_ties)

        def snapshot_lanes(st):
            arrays, mask = self.engine.views(st)
            return [
                dict(view=probe.lane_view(arrays, i), mask=mask[i])
                for i in range(n_cases)
            ]

        init_views = snapshot_lanes(state)
        per_case = [dict(case_id=c['case_id'], assignment=c['assignment'], init=init_views[i], steps=[])
                    for i, c in enumerate(cases)]

        n_steps = len(cases[0]['steps'])
        for step_idx in range(n_steps):
            active = np.asarray(state.active)
            tapes, auxes, actions = [], [], []
            for i, c in enumerate(cases):
                st_in = c['steps'][step_idx]
                tapes.append(st_in['tape'])
                auxes.append(st_in['aux'])
                actions.append([probe.engine_action(st_in['choices'][s], int(active[i, s])) for s in range(2)])
            for _ in range(n_cases, self.lanes):
                tapes.append(tapes[0])
                auxes.append(auxes[0])
                actions.append(actions[0])
            step_result = self.engine.advance(state, actions, tapes, auxes)
            state = step_result.state
            invalid = np.asarray(step_result.invalid_actions)
            step_views = snapshot_lanes(state)
            for i in range(n_cases):
                if bool(invalid[i]):
                    raise AssertionError(f'{filename} case {i} step {step_idx}: engine reported invalid action')
                per_case[i]['steps'].append(step_views[i])
        return per_case

    def _item_name(self, idx) -> str:
        val = int(idx)
        return '' if val == 0 else self.vocab['items'][val]

    def _type_names(self, type_ids) -> list[str]:
        return [self.vocab['types'][int(x)] for x in type_ids if int(x)]

    @witness.kernel_witness('white_herb_entry_drop', 'white_herb_entry_drop.json')
    def test_white_herb_entry_drop(self):
        v0 = self._run_engine('white_herb_entry_drop.json')[0]['steps'][0]['view']
        return {
            'holder_item_after_step0': self._item_name(v0['item'][0, 0]),
            'holder_boosts_after_step0': [int(x) for x in v0['boosts'][0, 0]],
            'target_hp_after_step0': int(v0['hp'][1, 1]),
        }

    @witness.kernel_witness('simultaneous_weather', 'simultaneous_weather.json')
    def test_simultaneous_weather(self):
        steps = self._run_engine('simultaneous_weather.json')[0]['steps']
        v2, v3 = steps[2]['view'], steps[3]['view']
        return {
            'weather_after_entry': WEATHER_ID_TO_SHOWDOWN[int(v2['weather'])],
            'hp_after_exchange': [int(v3['hp'][0, 1]), int(v3['hp'][1, 1])],
        }

    @witness.kernel_witness('forecast_with_suppressor', 'forecast_with_suppressor.json')
    def test_forecast_with_suppressor(self):
        steps = self._run_engine('forecast_with_suppressor.json')[0]['steps']
        v2, v3 = steps[2]['view'], steps[3]['view']
        return {
            'castform_types_after_entry': self._type_names(v2['types'][0, 1]),
            'target_hp_after_weatherball': int(v3['hp'][1, 1]),
        }

    @witness.kernel_witness('tied_switch_in_sorts', 'tied_switch_in_sorts.json')
    def test_tied_switch_in_sorts(self):
        cases = self._run_engine('tied_switch_in_sorts.json')
        weather_by_tie, hp_by_tie = {}, {}
        for c in cases:
            k = str(c['assignment']['tie'])
            v_init = c['init']['view']
            v0 = c['steps'][0]['view']
            weather_by_tie[k] = WEATHER_ID_TO_SHOWDOWN[int(v_init['weather'])]
            hp_by_tie[k] = [int(v0['hp'][0, 0]), int(v0['hp'][1, 0])]
        return {
            'weather_by_tie_order': weather_by_tie,
            'hp_by_tie_order': hp_by_tie,
        }

    @witness.kernel_witness('spikes_ko_replacement', 'spikes_ko_replacement.json')
    def test_spikes_ko_replacement(self):
        steps = self._run_engine('spikes_ko_replacement.json')[0]['steps']
        s5, s6 = steps[5], steps[6]
        v5, v6 = s5['view'], s6['view']
        host5 = type('S', (), {
            name: np.asarray(v5[name])[None, ...]
            for name in ('hp', 'active', 'forced_switch', 'done', 'queued_switch_target')
        })
        req5 = seat_requests(host5, done=host5.done, xp=np).requested[0]
        return {
            'active_after_ko': [int(v5['active'][0]), int(v5['active'][1])],
            'requested_seats_after_ko': [bool(req5[0]), bool(req5[1])],
            'active_after_replacement': [int(v6['active'][0]), int(v6['active'][1])],
            'weather_after_replacement': WEATHER_ID_TO_SHOWDOWN[int(v6['weather'])],
            'p2_entrant_hp_after_replacement': int(v6['hp'][1, 1]),
        }

    @witness.kernel_witness('entry_ability_after_hazard_ko', 'entry_ability_after_hazard_ko.json')
    def test_entry_ability_after_hazard_ko(self):
        steps = self._run_engine('entry_ability_after_hazard_ko.json')[0]['steps']
        v6, v7 = steps[6]['view'], steps[7]['view']
        return {
            'replacement_boosts_after_entry': [int(x) for x in v6['boosts'][1, 2]],
            'faster_entrant_hp_after_exchange': int(v7['hp'][0, 1]),
        }

    @witness.kernel_witness('sleep_skipped_time_refund', 'sleep_skipped_time_refund.json')
    def test_sleep_skipped_time_refund(self):
        steps = self._run_engine('sleep_skipped_time_refund.json')[0]['steps']
        v3, v4 = steps[3]['view'], steps[4]['view']
        return {
            'bench_sleep_time_after_switch_out': int(v3['status_counter'][0, 0]),
            'active_sleep_time_after_reentry': int(v4['status_counter'][0, 0]),
        }


if __name__ == '__main__':
    unittest.main()
