"""Unit tests for the pin-move acceptance gate (gpu_engine/pin_gate.py) and fidelity scaling."""
from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from gpu_engine import effect_probe as probe
from gpu_engine import pin_gate as gate
from gpu_engine import pin_gate_receipt as pgr


def _mon(
    species, *, ability='Run Away', item='', hp=100, fainted=False,
    item_knocked=False, moves=None, volatiles=None, truant_turn=False,
    status='', status_state=None,
):
    return dict(
        set=dict(species=species),
        ability=ability,
        item=item,
        hp=hp,
        fainted=fainted,
        itemKnockedOff=item_knocked,
        truantTurn=truant_turn,
        status=status,
        statusState=dict(status_state) if status_state is not None else {},
        moveSlots=[dict(id=m, pp=pp) for m, pp in (moves or [('splash', 40)])],
        volatiles=volatiles or {},
    )


def _battle(p1_mons, p2_mons, *, weather='', log=None, p1_team=None, p2_team=None):
    t1 = p1_team if p1_team is not None else ''.join(str(i + 1) for i in range(len(p1_mons)))
    t2 = p2_team if p2_team is not None else ''.join(str(i + 1) for i in range(len(p2_mons)))
    return dict(
        field=dict(weather=weather),
        sides=[dict(team=t1, pokemon=p1_mons), dict(team=t2, pokemon=p2_mons)],
        log=list(log or ()),
    )


_DIR_KEY = dict(scenario='pin_whiteherb_intimidate_switch', case='dmg=0', seed=[1, 2, 3, 4], step=0, field='1:1:hp')
_DIR_DIV = dict(_DIR_KEY, check='white_herb_intimidate')


class TriggerDetectionTests(unittest.TestCase):
    def test_cause1_pressure_sleep_talk_positive_and_negative(self):
        gs = gate.new_game_tracker_state()
        pre = _battle(
            [_mon('Snorlax', ability='thickfat', moves=[('sleeptalk', 16), ('bodyslam', 24), ('rest', 16)])],
            [_mon('Zapdos', ability='pressure', moves=[('thunderbolt', 24)])],
        )
        post = _battle(
            [_mon('Snorlax', ability='thickfat', moves=[('sleeptalk', 14), ('bodyslam', 24), ('rest', 16)])],
            [_mon('Zapdos', ability='pressure', moves=[('thunderbolt', 24)])],
        )
        log = [
            '|move|p1a: Snorlax|Sleep Talk|p1a: Snorlax',
            '|move|p1a: Snorlax|Body Slam|p2a: Zapdos|[from] move: Sleep Talk',
        ]
        res = gate.detect_step_triggers(pre, post, log, {'p1': 0, 'p2': 0}, [], gs)
        self.assertEqual(res['triggers']['pressure_sleep_talk'], 1)

        # Negative control: Sleep Talk calling Rest (self-targeting, only 1 PP deducted).
        post_rest = _battle(
            [_mon('Snorlax', ability='thickfat', moves=[('sleeptalk', 15), ('bodyslam', 24), ('rest', 16)])],
            [_mon('Zapdos', ability='pressure', moves=[('thunderbolt', 24)])],
        )
        log_rest = [
            '|move|p1a: Snorlax|Sleep Talk|p1a: Snorlax',
            '|move|p1a: Snorlax|Rest|p1a: Snorlax|[from] move: Sleep Talk',
        ]
        res_neg = gate.detect_step_triggers(pre, post_rest, log_rest, {'p1': 0, 'p2': 0}, [], gs)
        self.assertEqual(res_neg['triggers']['pressure_sleep_talk'], 0)

    def test_cause2_white_herb_intimidate_switch_in_and_turn0(self):
        init_battle = _battle(
            [_mon('Deoxys-Attack', item='')],
            [_mon('Salamence', ability='intimidate')],
            log=[
                '|switch|p1a: Deoxys|Deoxys-Attack, L70|180/180',
                '|switch|p2a: Salamence|Salamence, L75, M|260/260',
                '|-ability|p2a: Salamence|Intimidate|boost',
                '|-unboost|p1a: Deoxys|atk|1',
                '|-enditem|p1a: Deoxys|White Herb',
                '|-clearnegativeboost|p1a: Deoxys|[silent]',
            ],
        )
        init_res = gate.detect_initial_triggers(init_battle, [])
        self.assertEqual(init_res['triggers']['white_herb_intimidate'], 1)

        gs = gate.new_game_tracker_state()
        pre = _battle([_mon('Snorlax', item='whiteherb')], [_mon('Blissey'), _mon('Gyarados', ability='intimidate')])
        post = _battle([_mon('Snorlax', item='')], [_mon('Gyarados', ability='intimidate'), _mon('Blissey')])
        log = [
            '|switch|p2a: Gyarados|Gyarados, L75, M|266/266',
            '|-ability|p2a: Gyarados|Intimidate|boost',
            '|-unboost|p1a: Snorlax|atk|1',
            '|-enditem|p1a: Snorlax|White Herb',
            '|-clearnegativeboost|p1a: Snorlax|[silent]',
            '|move|p1a: Snorlax|Body Slam|p2a: Gyarados',
        ]
        res = gate.detect_step_triggers(pre, post, log, {'p1': 0, 'p2': 4}, [], gs)
        self.assertEqual(res['triggers']['white_herb_intimidate'], 1)

        # Negative control: White Herb after Overheat self-drop (no Intimidate).
        log_overheat = [
            '|move|p1a: Arcanine|Overheat|p2a: Blissey',
            '|-unboost|p1a: Arcanine|spa|2',
            '|-enditem|p1a: Arcanine|White Herb',
        ]
        res_neg = gate.detect_step_triggers(pre, post, log_overheat, {'p1': 0, 'p2': 0}, [], gs)
        self.assertEqual(res_neg['triggers']['white_herb_intimidate'], 0)

    def test_cause3_encore_slower_after_moved_positive_and_faster_negative(self):
        gs = gate.new_game_tracker_state()
        b = _battle([_mon('Smeargle')], [_mon('Jolteon')])
        log_slower = [
            '|move|p2a: Jolteon|Splash|p2a: Jolteon',
            '|move|p1a: Smeargle|Encore|p2a: Jolteon',
            '|-start|p2a: Jolteon|Encore',
        ]
        res = gate.detect_step_triggers(b, b, log_slower, {'p1': 0, 'p2': 0}, [], gs)
        self.assertEqual(res['triggers']['encore_slower_after_moved'], 1)
        self.assertTrue(gs['active_slower_encore'][1])

        # Later expiry sets encore_ended_this_step for delayed LEGAL_ACTION_MISMATCH attribution.
        log_end = ['|move|p2a: Jolteon|Splash|p2a: Jolteon', '|-end|p2a: Jolteon|Encore']
        gate.detect_step_triggers(b, b, log_end, {'p1': 0, 'p2': 0}, [], gs)
        self.assertTrue(gs['encore_ended_this_step'][1])
        self.assertFalse(gs['active_slower_encore'][1])

        # Negative control: faster Encore BEFORE target moved.
        gs2 = gate.new_game_tracker_state()
        log_faster = [
            '|move|p1a: Alakazam|Encore|p2a: Blissey',
            '|-start|p2a: Blissey|Encore',
            '|move|p2a: Blissey|Soft-Boiled|p2a: Blissey',
        ]
        res_fast = gate.detect_step_triggers(b, b, log_faster, {'p1': 0, 'p2': 0}, [], gs2)
        self.assertEqual(res_fast['triggers']['encore_slower_after_moved'], 0)

    def test_cause4_simultaneous_weather_switch_in(self):
        gs = gate.new_game_tracker_state()
        pre = _battle(
            [_mon('Forretress', hp=0, fainted=True), _mon('Kyogre', ability='drizzle')],
            [_mon('Pineco', hp=0, fainted=True), _mon('Groudon', ability='drought')],
        )
        post = _battle(
            [_mon('Kyogre', ability='drizzle'), _mon('Forretress', hp=0, fainted=True)],
            [_mon('Groudon', ability='drought'), _mon('Pineco', hp=0, fainted=True)],
            weather='sunnyday',
        )
        log = [
            '|switch|p1a: Kyogre|Kyogre, L65|220/220',
            '|-weather|RainDance|[from] ability: Drizzle|[of] p1a: Kyogre',
            '|switch|p2a: Groudon|Groudon, L80|290/290',
            '|-weather|SunnyDay|[from] ability: Drought|[of] p2a: Groudon',
        ]
        res = gate.detect_step_triggers(pre, post, log, {'p1': 4, 'p2': 4}, [], gs)
        self.assertEqual(res['triggers']['simultaneous_weather_switch_in'], 1)

    def test_cause5_forecast_vs_air_lock_double_faint(self):
        gs = gate.new_game_tracker_state()
        pre = _battle(
            [_mon('Forretress', hp=0, fainted=True), _mon('Castform', ability='forecast')],
            [_mon('Pineco', hp=0, fainted=True), _mon('Rayquaza', ability='airlock')],
            weather='raindance',
        )
        post = _battle(
            [_mon('Castform', ability='forecast'), _mon('Forretress', hp=0, fainted=True)],
            [_mon('Rayquaza', ability='airlock'), _mon('Pineco', hp=0, fainted=True)],
            weather='raindance',
        )
        log = [
            '|switch|p1a: Castform|Castform, L85, M|250/250',
            '|-formechange|p1a: Castform|Castform-Rainy|[from] ability: Forecast',
            '|switch|p2a: Rayquaza|Rayquaza, L65|230/230',
            '|-ability|p2a: Rayquaza|Air Lock',
        ]
        res = gate.detect_step_triggers(pre, post, log, {'p1': 4, 'p2': 4}, [], gs)
        self.assertEqual(res['triggers']['forecast_vs_air_lock_double_faint'], 1)
        self.assertTrue(gs['forecast_after_suppressor'][0])

    def test_cause6_spikes_ko_simultaneous_replacement(self):
        gs = gate.new_game_tracker_state()
        pre = _battle(
            [_mon('Forretress', hp=0, fainted=True), _mon('Dugtrio', hp=1)],
            [_mon('Smeargle', hp=0, fainted=True), _mon('Groudon', ability='drought')],
        )
        post = _battle(
            [_mon('Dugtrio', hp=0, fainted=True), _mon('Forretress', hp=0, fainted=True)],
            [_mon('Smeargle', hp=0, fainted=True), _mon('Groudon', ability='drought')],
        )
        log = [
            '|switch|p1a: Dugtrio|Dugtrio, L30, M|1/76',
            '|-damage|p1a: Dugtrio|0 fnt|[from] Spikes',
            '|faint|p1a: Dugtrio',
        ]
        res = gate.detect_step_triggers(pre, post, log, {'p1': 4, 'p2': 4}, [], gs)
        self.assertEqual(res['triggers']['spikes_ko_simultaneous_replacement'], 1)

        # Negative control 1: single-side switch into Spikes KO.
        pre_single = _battle([_mon('Blissey', hp=100), _mon('Dugtrio', hp=1)], [_mon('Smeargle', hp=100)])
        res_neg = gate.detect_step_triggers(pre_single, post, log, {'p1': 4, 'p2': 0}, [], gs)
        self.assertEqual(res_neg['triggers']['spikes_ko_simultaneous_replacement'], 0)

        # Positive: |split| emits two |switch| lines for one side, AND either entrant fainting to Spikes
        # during simultaneous replacement triggers Cause 6 (plus followup runSwitch carryover).
        log_split = [
            '|split|p1',
            '|switch|p1a: Dugtrio|Dugtrio, L30, M|1/76',
            '|switch|p1a: Dugtrio|Dugtrio, L30, M|1/76',
            '|split|p1',
            '|-damage|p1a: Dugtrio|0 fnt|[from] Spikes',
            '|-damage|p1a: Dugtrio|0 fnt|[from] Spikes',
            '|faint|p1a: Dugtrio',
        ]
        gs_s = gate.new_game_tracker_state()
        res_split = gate.detect_step_triggers(pre, post, log_split, {'p1': 4, 'p2': 4}, [], gs_s)
        self.assertEqual(res_split['triggers']['spikes_ko_simultaneous_replacement'], 1)
        self.assertTrue(gs_s['pending_spikes_ko_runswitch'])

    def test_cause7_knock_off_then_trick_and_switch_in_strip(self):
        gs = gate.new_game_tracker_state()
        pre = _battle([_mon('Houndoom', item='choiceband')], [_mon('Blissey', item='', item_knocked=True)])
        post = _battle([_mon('Houndoom', item='')], [_mon('Blissey', item='choiceband', item_knocked=True)])
        log_trick = [
            '|move|p1a: Houndoom|Splash|p1a: Houndoom',
            '|move|p2a: Blissey|Trick|p1a: Houndoom',
            '|-activate|p2a: Blissey|move: Trick|[of] p1a: Houndoom',
            '|-item|p2a: Blissey|Choice Band|[from] move: Trick',
        ]
        res = gate.detect_step_triggers(pre, post, log_trick, {'p1': 2, 'p2': 0}, [], gs)
        self.assertEqual(res['triggers']['knock_off_then_trick'], 1)

        # Part B: switch-in item strip.
        pre_sw = _battle([_mon('Houndoom')], [_mon('Snorlax'), _mon('Blissey', item='choiceband', item_knocked=True)])
        post_sw = _battle([_mon('Houndoom')], [_mon('Blissey', item='', item_knocked=True), _mon('Snorlax')])
        log_sw = ['|switch|p2a: Blissey|Blissey, L75, F|500/500', '|-hint|Blissey lost its item because it was knocked off.']
        res_sw = gate.detect_step_triggers(pre_sw, post_sw, log_sw, {'p1': 2, 'p2': 4}, [], gs)
        self.assertEqual(res_sw['triggers']['knock_off_then_trick'], 1)

    def test_cause8_equal_speed_switch_in_dedup_and_orders(self):
        # Turn 0 dedup: insertChoice + runSwitch both audit initial_tie -> counts once.
        init_events = [
            dict(kind='COUPLED_INITIAL', role='initial_tie', raw=0),
            dict(kind='COUPLED_INITIAL', role='initial_tie', raw=0),
        ]
        init_res = gate.detect_initial_triggers(_battle([_mon('Kyogre')], [_mon('Groudon')]), init_events)
        self.assertEqual(init_res['triggers']['equal_speed_switch_in'], 1)
        self.assertEqual(init_res['order_counts'], {'p1_first': 1, 'p2_first': 0, 'phazing_drag_ties': 0})

        # Turn > 0: entry_tie + run_switch_tie with same raw -> counts once; switch_tie counts separately.
        gs = gate.new_game_tracker_state()
        b = _battle([_mon('Kyogre')], [_mon('Groudon')])
        audit = [
            dict(kind='COUPLED', role='switch_tie', side=0, raw=1),
            dict(kind='COUPLED', role='entry_tie', side=0, raw=0),
            dict(kind='COUPLED', role='run_switch_tie', side=0, raw=0),
        ]
        res = gate.detect_step_triggers(b, b, [], {'p1': 4, 'p2': 4}, audit, gs)
        self.assertEqual(res['triggers']['equal_speed_switch_in'], 2)
        self.assertEqual(res['order_counts'], {'p1_first': 1, 'p2_first': 1, 'phazing_drag_ties': 0})

    def test_phazing_drag_entry_tie_counted_as_subcount_not_mismatch_cause(self):
        gs = gate.new_game_tracker_state()
        b = _battle([_mon('Snorlax')], [_mon('Snorlax')])
        audit_drag_only = [dict(kind='COUPLED', role='drag_entry_tie', side=0, raw=1)]
        res = gate.detect_step_triggers(b, b, [], {'p1': 1, 'p2': 0}, audit_drag_only, gs)
        self.assertEqual(res['triggers']['equal_speed_switch_in'], 1)
        self.assertEqual(res['order_counts'], {'p1_first': 0, 'p2_first': 1, 'phazing_drag_ties': 1})
        # Phazing raw-Speed tie is simulator-side only and never masks an unrelated mismatch.
        row = dict(status='STATE_MISMATCH', first_divergence=[dict(field='0:0:hp', showdown=100, gpu=99)])
        self.assertIsNone(gate.attribute_mismatch(row, res['triggers'], gs))
        # When a non-drag entry_tie also occurred, equal_speed_switch_in still attributes.
        audit_both = [
            dict(kind='COUPLED', role='drag_entry_tie', side=0, raw=1),
            dict(kind='COUPLED', role='entry_tie', side=0, raw=0),
        ]
        res2 = gate.detect_step_triggers(b, b, [], {'p1': 4, 'p2': 4}, audit_both, gs)
        self.assertEqual(res2['order_counts'], {'p1_first': 1, 'p2_first': 1, 'phazing_drag_ties': 1})
        self.assertEqual(gate.attribute_mismatch(row, res2['triggers'], gs), 'equal_speed_switch_in')

    def test_cause9_grudge_recoil_ko(self):
        gs = gate.new_game_tracker_state()
        b = _battle([_mon('Gardevoir')], [_mon('Snorlax')])
        log = [
            '|move|p1a: Gardevoir|Grudge|p1a: Gardevoir',
            '|-singlemove|p1a: Gardevoir|Grudge',
            '|move|p2a: Snorlax|Double-Edge|p1a: Gardevoir',
            '|-damage|p1a: Gardevoir|0 fnt',
            '|faint|p1a: Gardevoir',
            '|-damage|p2a: Snorlax|0 fnt|[from] Recoil',
            '|faint|p2a: Snorlax',
        ]
        res = gate.detect_step_triggers(b, b, log, {'p1': 0, 'p2': 0}, [], gs)
        self.assertEqual(res['triggers']['grudge_recoil_ko'], 1)

    def test_cause10_sleep_skipped_time_switch_out(self):
        gs = gate.new_game_tracker_state()
        pre_snorlax = dict(_mon('Snorlax', ability='thickfat'), status='slp', statusState={'id': 'slp', 'time': 2, 'skippedTime': 1})
        post_snorlax = dict(_mon('Snorlax', ability='thickfat'), status='slp', statusState={'id': 'slp', 'time': 3, 'skippedTime': 0})
        pre = _battle([pre_snorlax, _mon('Starmie')], [_mon('Blissey')])
        post = _battle([_mon('Starmie'), post_snorlax], [_mon('Blissey')])
        log = [
            '|split|p1',
            '|switch|p1a: Starmie|Starmie, L75|210/210',
            '|switch|p1a: Starmie|Starmie, L75|210/210',
            '|move|p2a: Blissey|Splash|p2a: Blissey',
        ]
        res = gate.detect_step_triggers(pre, post, log, {'p1': 4, 'p2': 1}, [], gs)
        self.assertEqual(res['triggers']['sleep_skipped_time_switch_out'], 1)
        row = dict(status='STATE_MISMATCH', first_divergence=[dict(field='0:0:status_counter', showdown=3, gpu=2)])
        self.assertEqual(gate.attribute_mismatch(row, res['triggers'], gs), 'sleep_skipped_time_switch_out')

        # Negative control: sleeping mon with skippedTime == 0 switches out (no refund difference).
        pre_zero = dict(_mon('Snorlax', ability='thickfat'), status='slp', statusState={'id': 'slp', 'time': 2, 'skippedTime': 0})
        pre2 = _battle([pre_zero, _mon('Starmie')], [_mon('Blissey')])
        post2 = _battle([_mon('Starmie'), pre_zero], [_mon('Blissey')])
        res_neg = gate.detect_step_triggers(pre2, post2, log, {'p1': 4, 'p2': 1}, [], gate.new_game_tracker_state())
        self.assertEqual(res_neg['triggers']['sleep_skipped_time_switch_out'], 0)

    def test_cause_faster_entrant_ability_on_replacement_intimidate_and_trace(self):
        # Intimidate path: faster P1 Gyarados enters & survives; slower P2 Pineco faints to Spikes;
        # next step P2 sends Snorlax and Gyarados's suspended Intimidate fires onto Snorlax.
        gs = gate.new_game_tracker_state()
        pre1 = _battle(
            [_mon('Forretress', hp=0, fainted=True), _mon('Gyarados', ability='intimidate')],
            [_mon('Smeargle', hp=0, fainted=True), _mon('Pineco', hp=1), _mon('Snorlax', ability='immunity')],
        )
        post1 = _battle(
            [_mon('Gyarados', ability='intimidate'), _mon('Forretress', hp=0, fainted=True)],
            [_mon('Pineco', hp=0, fainted=True), _mon('Smeargle', hp=0, fainted=True), _mon('Snorlax', ability='immunity')],
        )
        log1 = [
            '|switch|p1a: Gyarados|Gyarados, L85|290/290',
            '|switch|p2a: Pineco|Pineco, L20|1/50',
            '|-damage|p2a: Pineco|0 fnt|[from] Spikes',
            '|faint|p2a: Pineco',
        ]
        res1 = gate.detect_step_triggers(pre1, post1, log1, {'p1': 4, 'p2': 4}, [], gs)
        self.assertEqual(res1['triggers']['spikes_ko_simultaneous_replacement'], 1)
        self.assertEqual(res1['triggers']['faster_entrant_ability_on_replacement'], 0)
        self.assertEqual(gs['pending_spikes_ko_ability_sides'], {0})

        post2 = _battle(
            [_mon('Gyarados', ability='intimidate'), _mon('Forretress', hp=0, fainted=True)],
            [_mon('Snorlax', ability='immunity'), _mon('Pineco', hp=0, fainted=True), _mon('Smeargle', hp=0, fainted=True)],
        )
        log2 = [
            '|switch|p2a: Snorlax|Snorlax, L75|350/350',
            '|-ability|p1a: Gyarados|Intimidate|boost',
            '|-unboost|p2a: Snorlax|atk|1',
        ]
        res2 = gate.detect_step_triggers(post1, post2, log2, {'p2': 5}, [], gs)
        self.assertEqual(res2['triggers']['faster_entrant_ability_on_replacement'], 1)
        row = dict(status='STATE_MISMATCH', first_divergence=[dict(field='1:2:boosts', showdown=-1, gpu=0)])
        self.assertEqual(gate.attribute_mismatch(row, res2['triggers'], gs), 'faster_entrant_ability_on_replacement')

        # Trace path: faster P1 Gardevoir copies replacement Snorlax's Immunity.
        gs_t = gate.new_game_tracker_state()
        pre_t1 = _battle(
            [_mon('Forretress', hp=0, fainted=True), _mon('Gardevoir', ability='trace')],
            [_mon('Smeargle', hp=0, fainted=True), _mon('Pineco', hp=1), _mon('Snorlax', ability='immunity')],
        )
        post_t1 = _battle(
            [_mon('Gardevoir', ability='trace'), _mon('Forretress', hp=0, fainted=True)],
            [_mon('Pineco', hp=0, fainted=True), _mon('Smeargle', hp=0, fainted=True), _mon('Snorlax', ability='immunity')],
        )
        log_t1 = [
            '|switch|p1a: Gardevoir|Gardevoir, L85|240/240',
            '|switch|p2a: Pineco|Pineco, L20|1/50',
            '|-damage|p2a: Pineco|0 fnt|[from] Spikes',
            '|faint|p2a: Pineco',
        ]
        gate.detect_step_triggers(pre_t1, post_t1, log_t1, {'p1': 4, 'p2': 4}, [], gs_t)
        log_t2 = [
            '|switch|p2a: Snorlax|Snorlax, L75|350/350',
            '|-ability|p1a: Gardevoir|Immunity|[from] ability: Trace|[of] p2a: Snorlax',
        ]
        res_t2 = gate.detect_step_triggers(post_t1, post2, log_t2, {'p2': 5}, [], gs_t)
        self.assertEqual(res_t2['triggers']['faster_entrant_ability_on_replacement'], 1)

        # Negative control: ordinary single switch with Intimidate does not trigger.
        gs_neg = gate.new_game_tracker_state()
        res_neg = gate.detect_step_triggers(post2, post2, log2, {'p1': 4, 'p2': 0}, [], gs_neg)
        self.assertEqual(res_neg['triggers']['faster_entrant_ability_on_replacement'], 0)

    def test_cause_pursuit_destiny_bond_win_check_positive_and_controls(self):
        gs = gate.new_game_tracker_state()
        pre = _battle(
            [_mon('Gengar', hp=50), _mon('Shedinja', hp=1)],
            [_mon('Tyranitar', hp=200), _mon('Forretress', hp=0, fainted=True)],
        )
        post = _battle(
            [_mon('Shedinja', hp=0, fainted=True), _mon('Gengar', hp=0, fainted=True)],
            [_mon('Tyranitar', hp=0, fainted=True), _mon('Forretress', hp=0, fainted=True)],
        )
        log = [
            '|-activate|p1a: Gengar|move: Pursuit',
            '|move|p2a: Tyranitar|Pursuit|p1a: Gengar|[from] Pursuit',
            '|-damage|p1a: Gengar|0 fnt',
            '|faint|p1a: Gengar',
            '|-activate|p1a: Gengar|move: Destiny Bond',
            '|faint|p2a: Tyranitar',
            '|switch|p1a: Shedinja|Shedinja, L75|1/1',
            '|-damage|p1a: Shedinja|0 fnt|[from] Spikes',
            '|faint|p1a: Shedinja',
        ]
        res = gate.detect_step_triggers(pre, post, log, {'p1': 4, 'p2': 0}, [], gs)
        self.assertEqual(res['triggers']['pursuit_destiny_bond_win_check'], 1)
        row = dict(status='STATE_MISMATCH', first_divergence=[dict(field='winner', showdown=2, gpu=0)])
        self.assertEqual(gate.attribute_mismatch(row, res['triggers'], gs), 'pursuit_destiny_bond_win_check')

        # Negative control 1: switching side has no living bench Pokemon.
        pre_no_bench = _battle([_mon('Gengar', hp=50), _mon('Shedinja', hp=0, fainted=True)], [_mon('Tyranitar', hp=200)])
        res_nb = gate.detect_step_triggers(pre_no_bench, post, log, {'p1': 4, 'p2': 0}, [], gate.new_game_tracker_state())
        self.assertEqual(res_nb['triggers']['pursuit_destiny_bond_win_check'], 0)

        # Negative control 2: Pursuer has another living bench Pokemon (not last mon).
        pre_extra = _battle(
            [_mon('Gengar', hp=50), _mon('Shedinja', hp=1)],
            [_mon('Tyranitar', hp=200), _mon('Forretress', hp=100)],
        )
        post_extra = _battle(
            [_mon('Shedinja', hp=1), _mon('Gengar', hp=0, fainted=True)],
            [_mon('Tyranitar', hp=0, fainted=True), _mon('Forretress', hp=100)],
        )
        res_ex = gate.detect_step_triggers(pre_extra, post_extra, log, {'p1': 4, 'p2': 0}, [], gate.new_game_tracker_state())
        self.assertEqual(res_ex['triggers']['pursuit_destiny_bond_win_check'], 0)

        # Negative control 3: Destiny Bond without Pursuit.
        log_no_pursuit = [
            '|move|p2a: Tyranitar|Crunch|p1a: Gengar',
            '|-damage|p1a: Gengar|0 fnt',
            '|faint|p1a: Gengar',
            '|-activate|p1a: Gengar|move: Destiny Bond',
            '|faint|p2a: Tyranitar',
        ]
        res_np = gate.detect_step_triggers(pre, post, log_no_pursuit, {'p1': 0, 'p2': 2}, [], gate.new_game_tracker_state())
        self.assertEqual(res_np['triggers']['pursuit_destiny_bond_win_check'], 0)

    def test_cause_truant_two_state_desync_pursuit_baton_and_controls(self):
        # 1. Repeat Trace after residual faint: truantTurn=True, volatiles={} -> acts on Turn 3.
        gs = gate.new_game_tracker_state()
        pre = _battle(
            [_mon('Gardevoir', ability='truant', truant_turn=True, volatiles={})],
            [_mon('Slaking', ability='truant', truant_turn=False, volatiles={})],
        )
        post = _battle(
            [_mon('Gardevoir', ability='truant', truant_turn=False, volatiles={})],
            [_mon('Slaking', ability='truant', truant_turn=True, volatiles={'truant': {}})],
        )
        log_act = [
            '|move|p1a: Gardevoir|Psychic|p2a: Slaking',
            '|move|p2a: Slaking|Splash|p2a: Slaking',
        ]
        res = gate.detect_step_triggers(pre, post, log_act, {'p1': 0, 'p2': 0}, [], gs)
        self.assertEqual(res['triggers']['truant_two_state'], 1)
        row = dict(status='STATE_MISMATCH', first_divergence=[dict(field='0:0:pp', showdown=[15], gpu=[16])])
        self.assertEqual(gate.attribute_mismatch(row, res['triggers'], gs), 'truant_two_state')

        # 2. Pursuit after repeat Trace: same desynced pre_battle with Pursuit.
        gs2 = gate.new_game_tracker_state()
        log_pursuit = [
            '|-activate|p2a: Slaking|move: Pursuit',
            '|move|p1a: Gardevoir|Pursuit|p2a: Slaking|[from] Pursuit',
            '|switch|p2a: Blissey|Blissey, L75|500/500',
        ]
        res2 = gate.detect_step_triggers(pre, post, log_pursuit, {'p1': 0, 'p2': 4}, [], gs2)
        self.assertEqual(res2['triggers']['truant_two_state'], 1)

        # 3. Baton Pass copying volatiles['truant'] to recipient.
        gs3 = gate.new_game_tracker_state()
        pre_bp = _battle(
            [_mon('Mr. Mime', ability='truant', truant_turn=True, volatiles={'truant': {}}), _mon('Snorlax')],
            [_mon('Blissey')],
        )
        post_bp = _battle(
            [_mon('Snorlax', ability='immunity', truant_turn=False, volatiles={'truant': {}}), _mon('Mr. Mime')],
            [_mon('Blissey')],
        )
        log_bp = [
            '|move|p1a: Mr. Mime|Baton Pass|p1a: Mr. Mime',
            '|switch|p1a: Snorlax|Snorlax, L75|350/350|[from] Baton Pass',
        ]
        res3 = gate.detect_step_triggers(pre_bp, post_bp, log_bp, {'p1': 0, 'p2': 0}, [], gs3)
        self.assertEqual(res3['triggers']['truant_two_state'], 1)

        # Negative control 1: synchronized native Slaking (truantTurn == has_volatile).
        pre_sync = _battle(
            [_mon('Slaking', ability='truant', truant_turn=True, volatiles={'truant': {}})],
            [_mon('Blissey')],
        )
        log_loaf = ['|cant|p1a: Slaking|ability: Truant']
        res_neg1 = gate.detect_step_triggers(pre_sync, pre_sync, log_loaf, {'p1': 0, 'p2': 0}, [], gate.new_game_tracker_state())
        self.assertEqual(res_neg1['triggers']['truant_two_state'], 0)

        # Negative control 2: repeat Trace after mid-turn faint (pre-existing defect; synced False/False at Turn 4).
        pre_sync2 = _battle(
            [_mon('Gardevoir', ability='truant', truant_turn=False, volatiles={})],
            [_mon('Blissey')],
        )
        res_neg2 = gate.detect_step_triggers(pre_sync2, pre_sync2, log_act, {'p1': 0, 'p2': 0}, [], gate.new_game_tracker_state())
        self.assertEqual(res_neg2['triggers']['truant_two_state'], 0)


class AttributionAndReceiptTests(unittest.TestCase):
    def test_attribution_covers_causes_and_preserves_unattributed(self):
        gs = gate.new_game_tracker_state()
        tr = gate.empty_trigger_counts()
        tr['pressure_sleep_talk'] = 1
        row = dict(status='STATE_MISMATCH', first_divergence=[dict(field='0:0:pp', showdown=[14], gpu=[15])])
        self.assertEqual(gate.attribute_mismatch(row, tr, gs), 'pressure_sleep_talk')

        # Unrelated HP mismatch with no trigger stays unattributed (None).
        empty = gate.empty_trigger_counts()
        row_other = dict(status='STATE_MISMATCH', first_divergence=[dict(field='0:0:hp', showdown=100, gpu=99)])
        self.assertIsNone(gate.attribute_mismatch(row_other, empty, gs))

    def test_unresolved_attribution_requires_independent_switch_in_evidence(self):
        from types import SimpleNamespace

        gs = gate.new_game_tracker_state()
        empty = gate.empty_trigger_counts()
        with_switch = dict(empty, equal_speed_switch_in=1)
        row_step = dict(status='UNRESOLVED_CHANCE_ROLE', first_divergence=None)

        # Positive: explicit switch/entry tie audit evidence attributes to equal_speed_switch_in.
        # Note: REPEATED_ROLE on the aliased 'switch_tie:0' key requires independent coupled switch_tie provenance.
        for audit in (
            [dict(kind='UNRESOLVED', role='TIE_ORDER', detail=['switch', 'switch'])],
            [dict(kind='UNRESOLVED', role='TIE_ORDER', detail=['instaswitch', 'instaswitch'])],
            [dict(kind='UNRESOLVED', role='TIE_ORDER', detail=['runSwitch', 'runSwitch'])],
            [dict(kind='UNRESOLVED', role='ENTRY_TIE_OVERFLOW', detail={'runSwitchIdx': 1, 'resuming': True})],
            [dict(kind='UNRESOLVED', role='REPEATED_ROLE', detail='entry_tie:0')],
            [dict(kind='UNRESOLVED', role='REPEATED_ROLE', detail='entry_tie:1')],
            [dict(kind='UNRESOLVED', role='REPEATED_ROLE', detail='run_switch_tie:0')],
            [
                dict(kind='COUPLED', role='switch_tie', side=0, raw=0),
                dict(kind='UNRESOLVED', role='REPEATED_ROLE', detail='switch_tie:0'),
            ],
        ):
            with self.subTest(positive=audit):
                self.assertEqual(
                    gate.attribute_mismatch(row_step, empty, gs, last_audit=audit),
                    'equal_speed_switch_in',
                )

        # Negative: beforeTurnMove tie stays unattributed (None), both alone and with a coincident switch trigger.
        bt_audit = [dict(kind='UNRESOLVED', role='TIE_ORDER', detail=['beforeTurnMove', 'beforeTurnMove'])]
        self.assertIsNone(gate.attribute_mismatch(row_step, empty, gs, last_audit=bt_audit))
        self.assertIsNone(gate.attribute_mismatch(row_step, with_switch, gs, last_audit=bt_audit))

        # Negative: repeated switch_tie:0 from before_turn_move_tie aliasing (or without independent switch_tie provenance)
        # and malformed suffixes NEVER become an attributed cause.
        for bad_audit in (
            [],
            [dict(kind='UNRESOLVED', role='TIE_ORDER', detail=None)],
            [dict(kind='UNRESOLVED', role='TIE_ORDER', detail='')],
            [dict(kind='UNRESOLVED', role='TIE_ORDER', detail=[])],
            [dict(kind='UNRESOLVED', role='TIE_ORDER', detail=['switch'])],
            [dict(kind='UNRESOLVED', role='TIE_ORDER', detail=['switch', 'move'])],
            [dict(kind='UNRESOLVED', role='TIE_ORDER', detail=['magnetpull', 'magnetpull'])],
            [dict(kind='UNRESOLVED', role='TIE_ORDER', detail=123)],
            [dict(kind='UNRESOLVED', role='TIE_ORDER', detail={'choice': 'switch'})],
            [dict(kind='UNRESOLVED', role='ENTRY_INSERTION_CONTEXT', detail={'m': 0, 'n': 2})],
            [dict(kind='UNRESOLVED', role='ENTRY_TIE_OVERFLOW', detail=None)],
            [dict(kind='UNRESOLVED', role='ENTRY_TIE_OVERFLOW', detail={'runSwitchIdx': -1})],
            [dict(kind='UNRESOLVED', role='REPEATED_ROLE', detail='switch_tie:0')],
            [
                dict(kind='COUPLED', role='before_turn_move_tie', side=0, raw=0),
                dict(kind='UNRESOLVED', role='REPEATED_ROLE', detail='switch_tie:0'),
            ],
            [
                dict(kind='COUPLED', role='switch_tie', side=0, raw=0),
                dict(kind='COUPLED', role='before_turn_move_tie', side=0, raw=0),
                dict(kind='UNRESOLVED', role='REPEATED_ROLE', detail='switch_tie:0'),
            ],
            [
                dict(kind='COUPLED', role='switch_tie', side=1, raw=0),
                dict(kind='UNRESOLVED', role='REPEATED_ROLE', detail='switch_tie:0'),
            ],
            [dict(kind='UNRESOLVED', role='REPEATED_ROLE', detail='switch_tie:')],
            [dict(kind='UNRESOLVED', role='REPEATED_ROLE', detail='switch_tie:abc')],
            [dict(kind='UNRESOLVED', role='REPEATED_ROLE', detail='switch_tie:-1')],
            [dict(kind='UNRESOLVED', role='REPEATED_ROLE', detail='switch_tie:0:1')],
            [dict(kind='UNRESOLVED', role='REPEATED_ROLE', detail='switch_tie:00')],
            [dict(kind='UNRESOLVED', role='REPEATED_ROLE', detail='entry_tie:')],
            [dict(kind='UNRESOLVED', role='REPEATED_ROLE', detail='entry_tie:foo')],
            [dict(kind='UNRESOLVED', role='REPEATED_ROLE', detail='entry_tie:-1')],
            [dict(kind='UNRESOLVED', role='REPEATED_ROLE', detail='entry_tie:0:extra')],
            [dict(kind='UNRESOLVED', role='REPEATED_ROLE', detail='run_switch_tie:0\n')],
            [dict(kind='UNRESOLVED', role='REPEATED_ROLE', detail='drag_entry_tie:0')],
            [dict(kind='UNRESOLVED', role='REPEATED_ROLE', detail='before_turn_prep:0')],
            [dict(kind='UNRESOLVED', role='REPEATED_ROLE', detail=None)],
            [dict(kind='UNRESOLVED', role='REPEATED_ROLE', detail=['entry_tie'])],
            [dict(kind='UNRESOLVED', role='QUICK_CLAW', detail=None)],
            ['malformed-entry'],
        ):
            with self.subTest(negative=bad_audit):
                self.assertIsNone(gate.attribute_mismatch(row_step, empty, gs, last_audit=bad_audit))
                self.assertIsNone(gate.attribute_mismatch(row_step, with_switch, gs, last_audit=bad_audit))

        # Initial unresolved random draw (e.g. initial Magnet Pull tie alongside a Turn-0 initial_tie):
        # attributed_cause must remain None while authentic Turn-0 trigger and order counts stay preserved.
        obs = gate.GameStepObserver()
        init_snap = SimpleNamespace(bridge_snapshot={'battle': _battle([_mon('Magneton', ability='magnetpull')], [_mon('Magneton', ability='magnetpull')])})
        init_events = [
            dict(kind='COUPLED_INITIAL', role='initial_tie', raw=0),
            dict(kind='INITIAL_RANDOM', args=[2], raw=1, stack=['at Battle.speedSort']),
        ]
        obs.on_initial(0, init_snap, init_events, None, None)
        row_init = dict(status='UNRESOLVED_INITIAL_CHANCE', first_divergence=None, initial_chance_audit=init_events)
        self.assertIsNone(obs.attribute(row_init))
        rec = obs.game_record(row_init)
        self.assertEqual(rec['triggers']['equal_speed_switch_in'], 1)
        self.assertEqual(rec['order_counts']['p1_first'], 1)
        self.assertEqual(rec['order_counts']['p2_first'], 0)

        # Coincident genuine switch trigger on a step followed by an unrelated beforeTurnMove UNRESOLVED error:
        # observer preserves authentic trigger/order counts and leaves attribution None.
        obs2 = gate.GameStepObserver()
        obs2.on_initial(1, init_snap, [dict(kind='COUPLED_INITIAL', role='initial_tie', raw=1)], None, None)
        obs2.on_step_error(1, 0, init_snap, {'p1': 0, 'p2': 0}, bt_audit, 'SPIKE_UNRESOLVED:TIE_ORDER', None, None)
        self.assertIsNone(obs2.attribute(row_step))
        rec2 = obs2.game_record(dict(row_step, last_step=dict(chance_audit=bt_audit)))
        self.assertEqual(rec2['triggers']['equal_speed_switch_in'], 1)
        self.assertEqual(rec2['order_counts']['p2_first'], 1)

    def test_receipt_marks_under_20_as_not_checked_and_carries_no_verdict(self):
        rand = dict(
            games=200, workers=1, wall_seconds=10.0, status_counts={'MATCHED_TERMINAL': 200},
            matched=200, nonmatched=0, harness_errors=0, skips=0, unattributed_mismatches=0,
            triggers={cid: (30 if cid == 'pressure_sleep_talk' else 0) for cid in gate.CAUSE_IDS},
            mismatches_by_cause=gate.empty_trigger_counts(),
            order_counts={'p1_first': 12, 'p2_first': 10, 'phazing_drag_ties': 2},
            role_counts={'initial_tie': 20, 'drag_entry_tie': 2},
        )
        directed = dict(
            scenario_count=24, total_cases=192, wall_seconds=5.0, status_counts={'EXACT': 192},
            harness_errors=0, skips=0,
            triggers={cid: (0 if cid == 'grudge_recoil_ko' else 24) for cid in gate.CAUSE_IDS},
            mismatches_by_cause=gate.empty_trigger_counts(),
            order_counts={'p1_first': 12, 'p2_first': 12, 'phazing_drag_ties': 4},
            role_counts={'initial_tie': 8, 'entry_tie': 12, 'drag_entry_tie': 4},
        )
        census = dict(showdown_commit='24c80eef', species_count=220, roles_count=350, grudge_sets=0, conclusion='NO_SET_CARRIES_GRUDGE')

        receipt = gate.build_receipt(
            source_commit='abc', showdown_root='showdown-target', showdown_commit='24c80eef',
            team_pool='pool.npz', team_pool_sha256='deadbeef', format_id=gate.SLEEP_CLAUSE_FORMAT,
            random_play=rand, directed_scenarios=directed, grudge_census=census,
        )
        # The detail report issues no verdict: its summary is a non-qualifying form check.
        self.assertIs(receipt['summary']['qualifying'], False)
        self.assertEqual(receipt['summary']['reason'], pgr.NONQUALIFYING_REASON)
        self.assertNotIn('gate_pass', receipt['summary'])
        self.assertEqual(receipt['causes']['pressure_sleep_talk']['status'], 'NO_MISMATCH_COUNTED')
        self.assertEqual(receipt['causes']['grudge_recoil_ko']['status'], 'NOT CHECKED')
        self.assertEqual(
            receipt['causes']['equal_speed_switch_in']['order_counts_total'],
            {'p1_first': 24, 'p2_first': 22, 'phazing_drag_ties': 6},
        )
        md = gate.render_receipt_markdown(receipt)
        self.assertIn('p1_first=24, p2_first=22, phazing_drag_ties=6', md)
        self.assertIn('non-qualifying form check', md)

        # Dropping a non-exempt cause below 20 triggers marks it NOT CHECKED.
        directed_low = dict(directed, triggers=dict(directed['triggers'], knock_off_then_trick=19))
        receipt_low = gate.build_receipt(
            source_commit='abc', showdown_root='showdown-target', showdown_commit='24c80eef',
            team_pool='pool.npz', team_pool_sha256='deadbeef', format_id=gate.SLEEP_CLAUSE_FORMAT,
            random_play=rand, directed_scenarios=directed_low, grudge_census=census,
        )
        self.assertEqual(receipt_low['causes']['knock_off_then_trick']['status'], 'NOT CHECKED')
        self.assertIn('knock_off_then_trick', receipt_low['summary']['causes_not_checked'])
        self.assertIs(receipt_low['summary']['qualifying'], False)
        self.assertNotIn('gate_pass', receipt_low['summary'])

    def test_closed_receipt_and_verdict_counterexamples(self):
        unreach = pgr.load_unreachable_declarations(gate.DEFAULT_UNREACHABLE_FILE)
        empty_dm = pgr.load_declared_mismatches(gate.DEFAULT_DECLARED_MISMATCHES_FILE)
        self.assertEqual([u.cause for u in unreach], ['grudge_recoil_ko'])
        self.assertEqual(empty_dm.random_mismatches, ())
        self.assertEqual(empty_dm.directed_mismatches, ())

        def make(
            *,
            rand_status=None,
            rand_triggers=None,
            dir_triggers=None,
            rand_mm=None,
            dir_mm=None,
            rand_ord=None,
            dir_ord=None,
            rand_divs=None,
            dir_divs=None,
            declared=None,
            reg_range=(3508000000, 3508020000),
            ctor_range=(3508000000, 3508020000),
            unreachable=None,
        ):
            r_tr = {cid: (10 if cid == 'equal_speed_switch_in' else 0) for cid in gate.CAUSE_IDS}
            if rand_triggers:
                r_tr.update(rand_triggers)
            d_tr = {cid: (0 if cid == 'grudge_recoil_ko' else 24) for cid in gate.CAUSE_IDS}
            if dir_triggers:
                d_tr.update(dir_triggers)
            r_mm = gate.empty_trigger_counts()
            if rand_mm:
                r_mm.update(rand_mm)
            d_mm = gate.empty_trigger_counts()
            if dir_mm:
                d_mm.update(dir_mm)
            rand = dict(
                first_game=0, games=200, constructor_range=list(ctor_range), full_state=True, turn_cap=200,
                status_counts=rand_status or {'MATCHED_TERMINAL': 200},
                triggers=r_tr,
                mismatches_by_cause=r_mm,
                order_counts=rand_ord or {'p1_first': 6, 'p2_first': 4, 'phazing_drag_ties': 1},
                first_divergences=rand_divs or [],
            )
            directed = dict(
                triggers=d_tr,
                mismatches_by_cause=d_mm,
                order_counts=dir_ord or {'p1_first': 12, 'p2_first': 12, 'phazing_drag_ties': 4},
                directed_first_divergences=dir_divs or [],
            )
            return gate.build_closed_receipt(
                source_commit='a' * 40,
                source_sha256=pgr.combine_source_hashes({'gpu_engine/pin_gate.py': 'b' * 64}),
                showdown_commit='24c80eefdadc02bbcac1d3a3e69c9f89dad244f7',
                pool_sha256='c' * 64,
                format_id=gate.SLEEP_CLAUSE_FORMAT,
                random_play=rand,
                directed_scenarios=directed,
                unreachable_causes=unreach if unreachable is None else unreachable,
                declared_mismatches=empty_dm if declared is None else declared,
                registered_range=list(reg_range),
            )

        # 1. Clean receipt: the form check finds nothing (and is still not qualifying).
        clean = make()
        self.assertEqual(set(clean.keys()), pgr.RECEIPT_KEYS)
        self.assertEqual(clean['form_check']['findings'], [], clean['form_check'])

        # 2. Counterexample: 19 triggers on a non-unreachable cause FAILS.
        r19 = make(dir_triggers={'knock_off_then_trick': 19})
        self.assertFalse(r19['causes']['knock_off_then_trick']['checked'])
        self.assertTrue(r19['form_check']['findings'])
        self.assertTrue(any('19 total triggers' in f for f in r19['form_check']['findings']))

        # 3. Counterexample: single random trigger of an unreachable cause REFUTES declaration & FAILS.
        r_refuted = make(rand_triggers={'grudge_recoil_ko': 1})
        self.assertTrue(r_refuted['form_check']['findings'])
        self.assertTrue(any('refuted' in f for f in r_refuted['form_check']['findings']))

        # 4. Counterexample: tampered census sha256 raises Refused.
        bad_unreach = (pgr.UnreachableCause(
            cause=unreach[0].cause,
            reason=unreach[0].reason,
            census_path=unreach[0].census_path,
            census_sha256='0' * 64,
        ),)
        with self.assertRaises(pgr.Refused):
            make(unreachable=bad_unreach)

        # 5. Counterexample: unnamed random-play mismatch FAILS.
        r_unnamed_rand = make(
            rand_status={'MATCHED_TERMINAL': 199, 'STATE_MISMATCH': 1},
            rand_mm={'pressure_sleep_talk': 1},
            rand_divs=[dict(pair=12, step=5, field='0:0:pp', cause='pressure_sleep_talk')],
        )
        self.assertTrue(r_unnamed_rand['form_check']['findings'])
        self.assertTrue(any('unnamed random-play mismatch' in f for f in r_unnamed_rand['form_check']['findings']))

        # 6. Counterexample: unnamed directed mismatch FAILS.
        r_unnamed_dir = make(
            dir_mm={'white_herb_intimidate': 1},
            dir_divs=[_DIR_DIV],
        )
        self.assertTrue(r_unnamed_dir['form_check']['findings'])
        self.assertTrue(any('unnamed directed mismatch' in f for f in r_unnamed_dir['form_check']['findings']))

        # 7. Individually naming both random and directed mismatches PASSES.
        named_both = dict(
            schema=pgr.DECLARED_MISMATCHES_SCHEMA,
            random_mismatches=[dict(pair=12, step=5, field='0:0:pp', reason='known Pressure diff', optional=False, optional_reason='')],
            directed_mismatches=[dict(_DIR_KEY, reason='known WH diff', optional=False, optional_reason='')],
        )
        r_named = make(
            rand_status={'MATCHED_TERMINAL': 199, 'STATE_MISMATCH': 1},
            rand_mm={'pressure_sleep_talk': 1},
            dir_mm={'white_herb_intimidate': 1},
            rand_divs=[dict(pair=12, step=5, field='0:0:pp', cause='pressure_sleep_talk')],
            dir_divs=[_DIR_DIV],
            declared=named_both,
        )
        self.assertEqual(r_named['form_check']['findings'], [], r_named['form_check'])

        # 8. Counterexample: unobserved non-optional named entry (random OR directed) FAILS.
        r_unobs = make(declared=named_both)
        self.assertTrue(r_unobs['form_check']['findings'])
        self.assertTrue(any('unobserved named random-play mismatch' in f for f in r_unobs['form_check']['findings']))
        self.assertTrue(any('unobserved named directed mismatch' in f for f in r_unobs['form_check']['findings']))

        # 9. Unobserved optional named entry with optional_reason PASSES.
        opt_both = dict(
            schema=pgr.DECLARED_MISMATCHES_SCHEMA,
            random_mismatches=[dict(pair=12, step=5, field='0:0:pp', reason='x', optional=True, optional_reason='only fires under seed variant')],
            directed_mismatches=[dict(_DIR_KEY, reason='x', optional=True, optional_reason='optional')],
        )
        self.assertEqual(make(declared=opt_both)['form_check']['findings'], [])

        # 10. Counterexample: wrong registered seed range raises Refused.
        with self.assertRaises(pgr.Refused):
            make(ctor_range=(3998000000, 3998020000), reg_range=(3508000000, 3508020000))

        # 11. Counterexample: extra key in closed receipt raises Refused.
        tampered = dict(clean, extra_key=1)
        with self.assertRaises(pgr.Refused):
            pgr.nonqualifying_form_check(tampered, expected_pairs=200, registered_range=(3508000000, 3508020000))

        # 12. Counterexample: wildcard in field raises Refused.
        with self.assertRaises(pgr.Refused):
            make(
                rand_status={'MATCHED_TERMINAL': 199, 'STATE_MISMATCH': 1},
                rand_divs=[dict(pair=12, step=5, field='0:0:*', cause=None)],
            )

        # 13. Counterexample: equal-Speed order count mismatch raises Refused.
        with self.assertRaises(pgr.Refused):
            make(rand_ord={'p1_first': 1, 'p2_first': 1, 'phazing_drag_ties': 0})

        # 14. Counterexample: phazing_drag_ties sub-count exceeding total equal-Speed triggers raises Refused.
        with self.assertRaises(pgr.Refused):
            make(rand_ord={'p1_first': 6, 'p2_first': 4, 'phazing_drag_ties': 99})

    def test_registered_records_and_registries_are_immutable_values(self):
        from collections import UserString

        unreach = pgr.load_unreachable_declarations(gate.DEFAULT_UNREACHABLE_FILE)
        dm = pgr.load_declared_mismatches(gate.DEFAULT_DECLARED_MISMATCHES_FILE)
        # Independently spelled-out expected values (never comparing a registered object to itself).
        expected_cause_ids = (
            'pressure_sleep_talk',
            'white_herb_intimidate',
            'encore_slower_after_moved',
            'simultaneous_weather_switch_in',
            'forecast_vs_air_lock_double_faint',
            'spikes_ko_simultaneous_replacement',
            'faster_entrant_ability_on_replacement',
            'knock_off_then_trick',
            'equal_speed_switch_in',
            'grudge_recoil_ko',
            'sleep_skipped_time_switch_out',
            'pursuit_destiny_bond_win_check',
            'truant_two_state',
            'attract_survives_entry_hazard_ko',
            'attract_hazard_ko_source_returns',
        )
        self.assertEqual(pgr.CAUSE_IDS, expected_cause_ids)
        self.assertEqual(pgr.REGISTERED_CONSTRUCTOR_RANGE, (3508020000, 3508220000))
        pgr.validate_cause_registry(pgr.CAUSES)

        cause_rec = pgr.CauseSpec('pressure_sleep_talk', 'Pressure with Sleep Talk')
        unreach_rec = pgr.UnreachableCause(
            'grudge_recoil_ko', 'Zero sets carry Grudge',
            'gpu_engine/pin_gate_scenarios/grudge_census_24c80eef.json', 'a' * 64,
        )
        rand_entry = pgr.DeclaredRandomMismatch(1, 2, '0:0:pp', 'reason', False, '')
        dir_entry = pgr.DeclaredDirectedMismatch('pin_x', 'base', (1, 2, 3, 4), 0, '0:0:hp', 'reason', False, '')
        dm_rec = pgr.DeclaredMismatches(pgr.DECLARED_MISMATCHES_SCHEMA, (rand_entry,), (dir_entry,))
        form_rec = pgr.FormCheck(False, pgr.NONQUALIFYING_REASON, ('a finding',), 0, 1, 2, 3)

        class _StrSub(str):
            pass

        # The validator checklist for every immutable record type:
        specs = (
            (cause_rec, pgr.CauseSpec, pgr.validate_cause_spec, 'id', '', ('id', UserString('pressure_sleep_talk')), ('id', _StrSub('pressure_sleep_talk'))),
            (unreach_rec, pgr.UnreachableCause, pgr.validate_unreachable_cause, 'cause', 'not_a_cause', ('cause', UserString('grudge_recoil_ko')), ('census_sha256', _StrSub('a' * 64))),
            (rand_entry, pgr.DeclaredRandomMismatch, pgr.validate_declared_random_mismatch, 'field', '0:0:*', ('field', UserString('0:0:pp')), ('pair', True)),
            (dir_entry, pgr.DeclaredDirectedMismatch, pgr.validate_declared_directed_mismatch, 'field', '0:0:?', ('scenario', UserString('pin_x')), ('step', False)),
            (dm_rec, pgr.DeclaredMismatches, pgr.validate_declared_mismatches, 'schema', 'wrong.schema', ('schema', UserString(pgr.DECLARED_MISMATCHES_SCHEMA)), ('random_mismatches', [])),
            (form_rec, pgr.FormCheck, pgr.validate_form_check, 'qualifying', True, ('reason', UserString(pgr.NONQUALIFYING_REASON)), ('random_waiver_keys', True)),
        )
        for record, cls, validator, bad_field, bad_val, (us_field, us_val), (sub_field, sub_val) in specs:
            with self.subTest(record=cls.__name__):
                self.assertIs(type(record), cls)
                validator(record)
                # Record digest covers every element.
                self.assertEqual(len(pgr.record_digest(record)), 64)
                # 1. vars() update fails
                with self.assertRaises(TypeError):
                    vars(record).update({bad_field: bad_val})
                # 2. object.__setattr__ fails
                with self.assertRaises(AttributeError):
                    object.__setattr__(record, bad_field, bad_val)
                # 3. re-initialisation fails
                with self.assertRaises(TypeError):
                    record.__init__(*record)
                # 4. attribute assignment fails
                with self.assertRaises(AttributeError):
                    setattr(record, bad_field, bad_val)
                # 5. item assignment fails
                with self.assertRaises(TypeError):
                    record[0] = bad_val
                # 6. _replace() with an invalid value fails
                with self.assertRaises(pgr.Refused):
                    record._replace(**{bad_field: bad_val})
                # 7. subclassing is refused, and a same-shaped foreign type fails (exact type, not isinstance)
                import collections
                with self.assertRaises(TypeError):
                    class _Sub(cls):
                        __slots__ = ()
                lookalike = collections.namedtuple(cls.__name__, cls._fields)
                with self.assertRaises(pgr.Refused):
                    validator(lookalike(*record))
                # 8. plain tuple of right length fails
                with self.assertRaises(pgr.Refused):
                    validator(tuple(record))
                # 9. over-long exact instance fails BEFORE field access
                over_long = tuple.__new__(cls, (*record, 'extra'))
                with self.assertRaises(pgr.Refused):
                    validator(over_long)
                # 10. shortened exact instance fails BEFORE field access (Refused, not IndexError)
                shortened = tuple.__new__(cls, tuple(record)[:-1])
                with self.assertRaises(pgr.Refused):
                    validator(shortened)
                # 11. UserString / str-like / bool-as-int in primitive field fails
                raw_us = list(record)
                raw_us[cls._fields.index(us_field)] = us_val
                with self.assertRaises(pgr.Refused):
                    validator(tuple.__new__(cls, raw_us))
                raw_sub = list(record)
                raw_sub[cls._fields.index(sub_field)] = sub_val
                with self.assertRaises(pgr.Refused):
                    validator(tuple.__new__(cls, raw_sub))
                # 12. omitted constructor field fails
                with self.assertRaises(TypeError):
                    cls(*tuple(record)[:-1])

        # Every registry container must be exact tuple or read-only MappingProxyType.
        self.assertIs(type(pgr.CAUSES), tuple)
        self.assertIs(type(pgr.CAUSE_IDS), tuple)
        self.assertIs(type(pgr.REGISTERED_CONSTRUCTOR_RANGE), tuple)
        self.assertIs(type(unreach), tuple)
        self.assertIs(type(dm.random_mismatches), tuple)
        self.assertIs(type(dm.directed_mismatches), tuple)
        with self.assertRaises(pgr.Refused):
            pgr.validate_cause_registry(list(pgr.CAUSES))
        for reg in (pgr.CAUSE_LABELS, pgr.SCHEMA_REGISTRY, pgr.KEY_SET_REGISTRY):
            with self.assertRaises(TypeError):
                reg['new_key'] = 'mutated'
            with self.assertRaises(TypeError):
                vars(reg)
            with self.assertRaises(AttributeError):
                object.__setattr__(reg, 'x', 1)

        # Omitted key in unreachable or declared-mismatches files refuses.
        with tempfile.TemporaryDirectory() as td:
            bad_u = Path(td) / 'bad_unreach.json'
            bad_u.write_text(json.dumps({'schema': pgr.UNREACHABLE_SCHEMA, 'causes': [{'cause': 'grudge_recoil_ko', 'reason': 'x', 'census_path': 'y'}]}))
            with self.assertRaises(pgr.Refused):
                pgr.load_unreachable_declarations(bad_u)
            bad_d = Path(td) / 'bad_decl.json'
            bad_d.write_text(json.dumps({'schema': pgr.DECLARED_MISMATCHES_SCHEMA, 'random_mismatches': []}))
            with self.assertRaises(pgr.Refused):
                pgr.load_declared_mismatches(bad_d)

    def test_introspective_adversary_closes_every_public_callable_and_record_method(self):
        """Rule 7/8/9 introspective adversary test over every public callable & record method of pin_gate_receipt."""
        from collections import UserString
        import inspect

        # Explicit classification of EVERY public callable in gpu_engine.pin_gate_receipt (no heuristics).
        RECORD_TAKERS = {
            'record_digest': ('record',),
            'validate_cause_spec': ('value',),
            'validate_unreachable_cause': ('value',),
            'validate_declared_random_mismatch': ('value',),
            'validate_declared_directed_mismatch': ('value',),
            'validate_declared_mismatches': ('value',),
            'validate_cause_registry': ('causes',),
            'check_unreachable_declaration': ('value',),
            'validate_pinned_unreachable': ('value',),
            'nonqualifying_form_check': ('unreachable_declarations', 'declared_mismatches'),
            'validate_form_check': ('value',),
            'make_receipt': ('unreachable_causes', 'declared_mismatches'),
        }
        NON_RECORD_CALLABLES = {
            'Refused': 'exception class',
            'CauseSpec': 'record constructor (tested via record methods)',
            'UnreachableCause': 'record constructor (tested via record methods)',
            'DeclaredRandomMismatch': 'record constructor (tested via record methods)',
            'DeclaredDirectedMismatch': 'record constructor (tested via record methods)',
            'DeclaredMismatches': 'record constructor (tested via record methods)',
            'PinnedUnreachable': 'record constructor of the pinned unreachable table',
            'FormCheck': 'record constructor of the non-qualifying form check result',
            'VerdictUnavailable': 'exception class (no reader issues a verdict)',
            'exact_seed': 'primitive predicate',
            'directed_key': 'directed observation key builder',
            'census_proves_unreachable': 'census JSON document check',
            'declared_mismatches_from_json': 'builds records from a JSON dict',
            'exact_int': 'primitive predicate',
            'exact_nonneg_int': 'primitive predicate',
            'exact_pos_int': 'primitive predicate',
            'exact_bool': 'primitive predicate',
            'exact_str': 'primitive predicate',
            'exact_hex': 'primitive predicate',
            'nonempty_str': 'primitive predicate',
            'check_exact_keys': 'JSON dict key validator',
            'reject_nonfinite_tree': 'JSON float validator',
            'is_matched_status': 'status string predicate',
            'file_sha256': 'path digest helper',
            'combine_source_hashes': 'path->sha256 dict digest helper',
            'validate_registered_range': 'seed-range list/tuple validator',
            'load_unreachable_declarations': 'reads JSON from path',
            'load_declared_mismatches': 'reads JSON from path',
            'validate_receipt': 'validates JSON dict receipt',
        }
        public_callables = {
            name for name, obj in inspect.getmembers(pgr)
            if not name.startswith('_') and callable(obj)
            and getattr(obj, '__module__', None) == pgr.__name__
        }
        classified = set(RECORD_TAKERS) | set(NON_RECORD_CALLABLES)
        self.assertEqual(public_callables, classified, f'unclassified public callables: {public_callables ^ classified}')

        class _StrSub(str):
            pass

        class _MetaList(type):
            def __eq__(cls, other):
                return other is tuple

        class _FakeTupleList(list, metaclass=_MetaList):
            pass

        # Independent valid fixtures with NON-EMPTY nested fields.
        cause_ok = pgr.CauseSpec('truant_two_state', 'Truant two-state check')
        (unreach_ok,) = pgr.load_unreachable_declarations(gate.DEFAULT_UNREACHABLE_FILE)
        rand_ok = pgr.DeclaredRandomMismatch(1, 2, '0:0:pp', 'reason', False, '')
        dir_ok = pgr.DeclaredDirectedMismatch('pin_x', 'dmg=0', (1, 2, 3, 4), 0, '0:0:hp', 'reason', False, '')
        dm_ok = pgr.DeclaredMismatches(pgr.DECLARED_MISMATCHES_SCHEMA, (rand_ok,), (dir_ok,))

        def malformed_variants(rec, cls, field_types):
            variants = []
            # Over-long (before and after mutating extra list element)
            extra = ['mutable']
            over = tuple.__new__(cls, (*rec, extra))
            variants.append(('over_long', over))
            extra.append('mutated')
            variants.append(('over_long_mutated', over))
            # Shortened
            variants.append(('shortened', tuple.__new__(cls, tuple(rec)[:-1])))
            # Subclass: a registered record type refuses to be subclassed at all.
            with self.assertRaises(TypeError):
                class _Sub(cls):
                    __slots__ = ()
            # Plain tuple
            variants.append(('plain_tuple', tuple(rec)))
            # Field-level type confusion (UserString, str subclass, bool-as-int, int-as-bool, metaclass list-as-tuple)
            for idx, (fname, ftype) in enumerate(zip(cls._fields, field_types)):
                base_list = list(rec)
                if ftype is str:
                    for tag, bad in (('UserString', UserString(rec[idx])), ('StrSub', _StrSub(rec[idx]))):
                        m = list(base_list)
                        m[idx] = bad
                        variants.append((f'{fname}:{tag}', tuple.__new__(cls, m)))
                elif ftype is int:
                    m = list(base_list)
                    m[idx] = True
                    variants.append((f'{fname}:bool_in_int', tuple.__new__(cls, m)))
                elif ftype is bool:
                    m = list(base_list)
                    m[idx] = 1
                    variants.append((f'{fname}:int_in_bool', tuple.__new__(cls, m)))
                elif ftype is tuple:
                    m = list(base_list)
                    m[idx] = _FakeTupleList(rec[idx])
                    variants.append((f'{fname}:metaclass_list', tuple.__new__(cls, m)))
            return variants

        record_specs = (
            (cause_ok, pgr.CauseSpec, (str, str), pgr.validate_cause_spec),
            (unreach_ok, pgr.UnreachableCause, (str, str, str, str), pgr.validate_unreachable_cause),
            (rand_ok, pgr.DeclaredRandomMismatch, (int, int, str, str, bool, str), pgr.validate_declared_random_mismatch),
            (dir_ok, pgr.DeclaredDirectedMismatch, (str, str, tuple, int, str, str, bool, str),
             pgr.validate_declared_directed_mismatch),
            (dm_ok, pgr.DeclaredMismatches, (str, tuple, tuple), pgr.validate_declared_mismatches),
        )
        for rec, cls, ftypes, validator in record_specs:
            # Valid __eq__ / __ne__ / __hash__ / _asdict / record_digest
            self.assertEqual(rec, cls(*rec))
            self.assertFalse(rec != cls(*rec))
            self.assertEqual(hash(rec), hash(cls(*rec)))
            self.assertIsInstance(rec._asdict(), dict)
            self.assertEqual(len(pgr.record_digest(rec)), 64)
            for tag, bad in malformed_variants(rec, cls, ftypes):
                with self.subTest(cls=cls.__name__, variant=tag):
                    with self.assertRaises(pgr.Refused):
                        validator(bad)
                    if tag != 'plain_tuple':
                        # A plain tuple of primitives is digestible as such; it is never the record it copies.
                        with self.assertRaises(pgr.Refused):
                            pgr.record_digest(bad)
                    if type(bad) is cls or isinstance(bad, cls):
                        with self.assertRaises(pgr.Refused):
                            _ = (bad == rec)
                        with self.assertRaises(pgr.Refused):
                            _ = (rec == bad)
                        with self.assertRaises(pgr.Refused):
                            _ = (bad != rec)
                        with self.assertRaises(pgr.Refused):
                            _ = (rec != bad)
                        with self.assertRaises(pgr.Refused):
                            hash(bad)
                        with self.assertRaises(pgr.Refused):
                            bad._asdict()
                        with self.assertRaises(pgr.Refused):
                            bad._replace(**{cls._fields[0]: rec[0]})
                    else:
                        # Plain tuple must NEVER compare equal to a registered record.
                        self.assertFalse(rec == bad)
                        self.assertTrue(rec != bad)

        # validate_cause_registry refuses metaclass list & malformed CauseSpec elements.
        with self.assertRaises(pgr.Refused):
            pgr.validate_cause_registry(_FakeTupleList(pgr.CAUSES))
        for tag, bad in malformed_variants(cause_ok, pgr.CauseSpec, (str, str)):
            with self.assertRaises(pgr.Refused):
                pgr.validate_cause_registry((bad,))

        # nonqualifying_form_check & make_receipt refuse malformed UnreachableCause & DeclaredMismatches.
        clean_causes = {cid: dict(random_triggers=0, directed_triggers=(0 if cid == 'grudge_recoil_ko' else 24), mismatches=0, checked=(cid != 'grudge_recoil_ko')) for cid in pgr.CAUSE_IDS}
        clean_oc = {'p1_first': 12, 'p2_first': 12, 'phazing_drag_ties': 4}
        clean_receipt = pgr.make_receipt(
            source_commit='a' * 40,
            source_sha256='b' * 64,
            showdown_commit='24c80eefdadc02bbcac1d3a3e69c9f89dad244f7',
            pool_sha256='c' * 64,
            format_id=gate.SLEEP_CLAUSE_FORMAT,
            first_game=0,
            games=200,
            constructor_range=[3508020000, 3508220000],
            status_counts={'MATCHED_TERMINAL': 200},
            causes=clean_causes,
            equal_speed_order_counts=clean_oc,
            first_divergences=[],
            directed_first_divergences=[],
            unreachable_causes=(unreach_ok,),
            declared_mismatches=pgr.DeclaredMismatches(pgr.DECLARED_MISMATCHES_SCHEMA, (), ()),
            
        )
        for tag, bad_u in malformed_variants(unreach_ok, pgr.UnreachableCause, (str, str, str, str)):
            with self.subTest(fn='unreachable_arg', variant=tag):
                with self.assertRaises(pgr.Refused):
                    pgr.nonqualifying_form_check(
                        clean_receipt, expected_pairs=200, unreachable_declarations=(bad_u,)
                    )
                with self.assertRaises(pgr.Refused):
                    pgr.make_receipt(
                        source_commit='a' * 40, source_sha256='b' * 64,
                        showdown_commit='24c80eefdadc02bbcac1d3a3e69c9f89dad244f7', pool_sha256='c' * 64,
                        format_id=gate.SLEEP_CLAUSE_FORMAT, first_game=0, games=200,
                        constructor_range=[3508020000, 3508220000], status_counts={'MATCHED_TERMINAL': 200},
                        causes=clean_causes, equal_speed_order_counts=clean_oc, first_divergences=[],
                        unreachable_causes=(bad_u,), 
                    )
        for tag, bad_dm in malformed_variants(dm_ok, pgr.DeclaredMismatches, (str, tuple, tuple)):
            with self.subTest(fn='declared_mismatches_arg', variant=tag):
                with self.assertRaises(pgr.Refused):
                    pgr.nonqualifying_form_check(
                        clean_receipt, expected_pairs=200, unreachable_declarations=(unreach_ok,),
                        declared_mismatches=bad_dm, 
                    )
                with self.assertRaises(pgr.Refused):
                    pgr.make_receipt(
                        source_commit='a' * 40, source_sha256='b' * 64,
                        showdown_commit='24c80eefdadc02bbcac1d3a3e69c9f89dad244f7', pool_sha256='c' * 64,
                        format_id=gate.SLEEP_CLAUSE_FORMAT, first_game=0, games=200,
                        constructor_range=[3508020000, 3508220000], status_counts={'MATCHED_TERMINAL': 200},
                        causes=clean_causes, equal_speed_order_counts=clean_oc, first_divergences=[],
                        unreachable_causes=(unreach_ok,), declared_mismatches=bad_dm, 
                    )

        # Rule 8: embedded digest is a claim, not a check — a census whose content does not prove the cause refuses.
        with self.assertRaises(pgr.Refused):
            pgr.census_proves_unreachable('grudge_recoil_ko', {'conclusion': 'GRUDGE_FOUND', 'grudge_sets': 1})


_RANGE = (3508000000, 3508020000)
_GROUP = 'preexisting_trace_truant'


def _receipt_inputs(*, games=200, bad_pairs=(), causes=None, directed_divs=(), unreachable=None, groups=None,
                    showdown_commit='24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'):
    """make_receipt inputs for an otherwise-clean panel: every cause but Grudge has 24 directed triggers, Grudge is
    declared unreachable from the committed file, and ``bad_pairs`` diverge with one unattributed record each."""
    if causes is None:
        causes = {cid: dict(random_triggers=(10 if cid == 'equal_speed_switch_in' else 0),
                            directed_triggers=(0 if cid == 'grudge_recoil_ko' else 24), mismatches=0)
                  for cid in pgr.CAUSE_IDS}
    eq = causes['equal_speed_switch_in']
    total_eq = eq['random_triggers'] + eq['directed_triggers']
    status = {'MATCHED_TERMINAL': games - len(bad_pairs)}
    if bad_pairs:
        status['STATE_MISMATCH'] = len(bad_pairs)
    return dict(
        source_commit='a' * 40,
        source_sha256=pgr.combine_source_hashes({'gpu_engine/pin_gate.py': 'b' * 64}),
        showdown_commit=showdown_commit,
        pool_sha256='c' * 64,
        format_id=gate.SLEEP_CLAUSE_FORMAT,
        first_game=0,
        games=games,
        constructor_range=list(_RANGE),
        status_counts=status,
        causes=causes,
        equal_speed_order_counts={'p1_first': total_eq - total_eq // 2, 'p2_first': total_eq // 2,
                                  'phazing_drag_ties': 0},
        first_divergences=[dict(pair=p, step=3, field='1:0:hp', cause=None) for p in bad_pairs],
        directed_first_divergences=list(directed_divs),
        unreachable_causes=(pgr.load_unreachable_declarations(gate.DEFAULT_UNREACHABLE_FILE)
                            if unreachable is None else unreachable),
        additional_directed_checks=groups,
        registered_range=list(_RANGE),
    )


def _clean_causes(**mismatches):
    causes = {cid: dict(random_triggers=(10 if cid == 'equal_speed_switch_in' else 0),
                        directed_triggers=(0 if cid == 'grudge_recoil_ko' else 24), mismatches=0)
              for cid in pgr.CAUSE_IDS}
    for cid, count in mismatches.items():
        causes[cid]['mismatches'] = count
    return causes


def _waiver(div, **extra):
    entry = {k: div[k] for k in ('scenario', 'case', 'seed', 'step', 'field')}
    return dict(entry, reason='known directed difference', optional=False, optional_reason='', **extra)


def _declared(random=(), directed=()):
    return dict(schema=pgr.DECLARED_MISMATCHES_SCHEMA, random_mismatches=list(random), directed_mismatches=list(directed))


class GateReceiptFailClosedTests(unittest.TestCase):
    """The receipt's verdict, unreachable exemptions, mismatch accounting and directed waivers fail closed."""

    def reader(self, receipt, *, declared=None, games=200):
        return dict(expected_pairs=games, registered_range=_RANGE,
                    unreachable_declarations=pgr.load_unreachable_declarations(gate.DEFAULT_UNREACHABLE_FILE),
                    declared_mismatches=declared)

    def test_honest_clean_receipt_form_checks_with_no_findings(self):
        receipt = pgr.make_receipt(**_receipt_inputs())
        self.assertEqual(receipt['form_check'], dict(qualifying=False, reason=pgr.NONQUALIFYING_REASON, findings=[],
                                                     waived_random_observations=0, random_waiver_keys=0,
                                                     waived_directed_observations=0, directed_waiver_keys=0))
        record = pgr.nonqualifying_form_check(receipt, **self.reader(receipt))
        self.assertIs(type(record), pgr.FormCheck)
        self.assertEqual(tuple(record), (False, pgr.NONQUALIFYING_REASON, (), 0, 0, 0, 0))
        with self.assertRaises(pgr.VerdictUnavailable):
            pgr.validate_receipt(receipt, **self.reader(receipt))
        # The committed declarations equal the pinned table's row, field for field.
        pinned = pgr.PINNED_UNREACHABLE['grudge_recoil_ko']
        (declared,) = pgr.load_unreachable_declarations(gate.DEFAULT_UNREACHABLE_FILE)
        self.assertEqual(tuple(declared), (pinned.cause, pinned.reason, pinned.census_path, pinned.census_sha256))
        self.assertEqual(pinned.showdown_commit, '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7')
        self.assertEqual(pinned.census_sha256, 'b4aad96345e47d86a232db36445b3b16c20cfa10d5e75a6c60c28e72010ae78c')

    def test_form_check_refuses_an_edited_form_check(self):
        failing = pgr.make_receipt(**_receipt_inputs(games=1000, bad_pairs=range(589)))
        self.assertEqual(sum('unnamed random-play mismatch' in f for f in failing['form_check']['findings']), 589)
        record = pgr.nonqualifying_form_check(failing, **self.reader(failing, games=1000))
        self.assertEqual(list(record.findings), failing['form_check']['findings'])
        # Erasing the findings is refused: they are re-derived from the evidence, never read from the receipt.
        edited = dict(failing, form_check=dict(failing['form_check'], findings=[]))
        with self.assertRaises(pgr.Refused):
            pgr.nonqualifying_form_check(edited, **self.reader(edited, games=1000))
        promoted = dict(failing, form_check=dict(failing['form_check'], qualifying=True))
        with self.assertRaises(pgr.Refused):
            pgr.nonqualifying_form_check(promoted, **self.reader(promoted, games=1000))

    def test_a_borrowed_unreachable_declaration_refuses(self):
        causes = _clean_causes()
        causes['knock_off_then_trick']['directed_triggers'] = 0
        no_trick = pgr.make_receipt(**_receipt_inputs(causes=causes))
        self.assertTrue(no_trick['form_check']['findings'])
        self.assertTrue(any("'knock_off_then_trick' has only 0" in f for f in no_trick['form_check']['findings']))
        (grudge,) = pgr.load_unreachable_declarations(gate.DEFAULT_UNREACHABLE_FILE)
        borrowed = grudge._replace(cause='knock_off_then_trick')
        with self.assertRaises(pgr.Refused):
            pgr.make_receipt(**_receipt_inputs(causes=causes, unreachable=(grudge, borrowed)))
        # Neither the receipt's own block nor the caller's list may carry it.
        in_receipt = dict(no_trick, unreachable_causes=no_trick['unreachable_causes'] + [borrowed._asdict()])
        with self.assertRaises(pgr.Refused):
            pgr.nonqualifying_form_check(in_receipt, **self.reader(in_receipt))
        reader = self.reader(no_trick)
        reader['unreachable_declarations'] = (grudge, borrowed)
        with self.assertRaises(pgr.Refused):
            pgr.nonqualifying_form_check(no_trick, **reader)

    def test_an_unreachable_declaration_must_equal_its_pinned_row(self):
        (grudge,) = pgr.load_unreachable_declarations(gate.DEFAULT_UNREACHABLE_FILE)
        pgr.check_unreachable_declaration(grudge, showdown_commit=pgr.SHOWDOWN_REVISION)   # control
        changed = dict(
            reason=grudge.reason + ' Also reviewed.',
            census_path='gpu_engine/pin_gate_scenarios/grudge_census_24c80eef.receipt.json',
            census_sha256=gate.sha256_file(ROOT / 'gpu_engine/pin_gate_scenarios/grudge_census_24c80eef.receipt.json'),
            cause='white_herb_intimidate',
        )
        for field, value in changed.items():
            with self.subTest(field=field):
                with self.assertRaises(pgr.Refused):
                    pgr.check_unreachable_declaration(grudge._replace(**{field: value}))
        with self.subTest(field='showdown_commit'):
            with self.assertRaises(pgr.Refused):
                pgr.check_unreachable_declaration(grudge, showdown_commit='f76228a1' + '0' * 32)
            with self.assertRaises(pgr.Refused):
                pgr.make_receipt(**_receipt_inputs(showdown_commit='f76228a1' + '0' * 32))

    def test_census_document_needs_exact_keys_and_types(self):
        census = json.loads(gate.DEFAULT_GRUDGE_CENSUS.read_text(encoding='utf-8'))
        pgr.census_proves_unreachable('grudge_recoil_ko', census)   # control: the committed census
        forged = dict(
            grudge_sets_false=dict(census, grudge_sets=False),
            grudge_sets_float=dict(census, grudge_sets=0.0),
            grudge_mentions_bool=dict(census, grudge_mentions_in_teams_ts=False),
            extra_key=dict(census, note='x'),
            missing_key={k: v for k, v in census.items() if k != 'grudge_hits'},
            other_revision=dict(census, showdown_commit='f76228a1' + '0' * 32),
            variants_bool=dict(census, variant_port_check=dict(census['variant_port_check'], grudge_variants=False)),
        )
        for name, document in forged.items():
            with self.subTest(forged=name):
                with self.assertRaises(pgr.Refused):
                    pgr.census_proves_unreachable('grudge_recoil_ko', document)
        with self.assertRaises(pgr.Refused):
            pgr.census_proves_unreachable('knock_off_then_trick', census)

    def test_check_group_mismatches_need_divergence_records(self):
        groups = {_GROUP: dict(scenarios=3, cases=24, triggers=24, mismatches=0)}
        self.assertEqual(pgr.make_receipt(**_receipt_inputs(groups=groups))['form_check']['findings'], [])   # control
        groups[_GROUP]['mismatches'] = 1
        unrecorded = pgr.make_receipt(**_receipt_inputs(groups=groups))
        self.assertTrue(unrecorded['form_check']['findings'])
        self.assertTrue(any(f"directed check '{_GROUP}' reports 1 mismatches but 0" in f
                            for f in unrecorded['form_check']['findings']), unrecorded['form_check'])
        # Accounted for by one observed record, named individually: passes.
        div = dict(scenario='pin_trace_truant_forced_stay', case='dmg=3', seed=[1, 2, 3, 4], check=_GROUP, step=2,
                   field='0:0:hp')
        named = pgr.make_receipt(**_receipt_inputs(groups=groups, directed_divs=[div]),
                                 declared_mismatches=_declared(directed=[_waiver(div)]))
        self.assertEqual(named['form_check']['findings'], [], named['form_check'])

    def test_cause_mismatches_need_one_record_per_case(self):
        div = dict(scenario='pin_pressure_sleeptalk_snorlax', case='st=0,dmg=1', seed=[1, 2, 3, 4],
                   check='pressure_sleep_talk', step=1, field='0:0:pp')
        declared = _declared(directed=[_waiver(div)])
        one = pgr.make_receipt(**_receipt_inputs(causes=_clean_causes(pressure_sleep_talk=1), directed_divs=[div]),
                               declared_mismatches=declared)
        self.assertEqual(one['form_check']['findings'], [], one['form_check'])   # control
        two = pgr.make_receipt(**_receipt_inputs(causes=_clean_causes(pressure_sleep_talk=2), directed_divs=[div]),
                               declared_mismatches=declared)
        self.assertTrue(two['form_check']['findings'])
        self.assertTrue(any("cause 'pressure_sleep_talk' reports 2 mismatches but 1" in f
                            for f in two['form_check']['findings']), two['form_check'])

    def test_directed_observations_are_kept_and_waived_per_case_and_seed(self):
        # 124 directed observations: 62 diverging cases of 13 scenarios, two fields each, which share only 26
        # (scenario, step, field) keys.
        divs = []
        for s in range(13):
            for k in range(5 if s < 10 else 4):
                for field in ('0:0:hp', '1:0:hp'):
                    divs.append(dict(scenario=f'pin_scenario_{s}', case=f'dmg={k}', seed=[1, 2, 3, 10 + k],
                                     check='white_herb_intimidate', step=1, field=field))
        self.assertEqual(len(divs), 124)
        self.assertEqual(len({(d['scenario'], d['step'], d['field']) for d in divs}), 26)
        causes = _clean_causes(white_herb_intimidate=62)
        one_case_each = [_waiver(d) for d in divs if d['case'] == 'dmg=0']
        self.assertEqual(len(one_case_each), 26)
        partial = pgr.make_receipt(**_receipt_inputs(causes=causes, directed_divs=divs),
                                   declared_mismatches=_declared(directed=one_case_each))
        self.assertTrue(partial['form_check']['findings'])
        self.assertEqual(sum('unnamed directed mismatch' in f for f in partial['form_check']['findings']), 98)
        self.assertEqual(partial['form_check']['waived_directed_observations'], 26)
        self.assertEqual(partial['form_check']['directed_waiver_keys'], 26)
        every_case = pgr.make_receipt(**_receipt_inputs(causes=causes, directed_divs=divs),
                                      declared_mismatches=_declared(directed=[_waiver(d) for d in divs]))
        self.assertEqual(every_case['form_check']['findings'], [], every_case['form_check'])   # control
        self.assertEqual(every_case['form_check']['waived_directed_observations'], 124)
        self.assertEqual(every_case['form_check']['directed_waiver_keys'], 124)
        # One observation recorded twice is refused, not counted once.
        with self.assertRaises(pgr.Refused):
            pgr.make_receipt(**_receipt_inputs(causes=causes, directed_divs=divs + divs[:1]))

    def test_a_missing_committed_census_fails_its_test(self):
        missing = ROOT / 'gpu_engine/pin_gate_scenarios/no_such_census.json'
        result = unittest.TestResult()
        with patch.object(gate, 'DEFAULT_GRUDGE_CENSUS', missing):
            GrudgeCensusTests('test_committed_grudge_census_matches_receipt').run(result)
        self.assertEqual((result.testsRun, len(result.skipped), len(result.errors), len(result.failures)), (1, 0, 0, 1))


def _detector_step(step, pre, post, log, *, actions=None, requests=None):
    return dict(step=step, diffs=[], coupled=[],
                detector=dict(pre=pre, post=post, log=list(log), requests=requests or {'p1': None, 'p2': None},
                              actions=actions or {'p1': 'move 1', 'p2': 'move 1'}))


def _white_herb_case(case_id, *, fires=True, diffs=()):
    pre = _battle([_mon('Snorlax', item='whiteherb')], [_mon('Blissey'), _mon('Gyarados', ability='intimidate')])
    post = _battle([_mon('Snorlax', item='' if fires else 'whiteherb')],
                   [_mon('Gyarados', ability='intimidate'), _mon('Blissey')])
    log = ['|switch|p2a: Gyarados|Gyarados, L75, M|266/266', '|-ability|p2a: Gyarados|Intimidate|boost',
           '|-unboost|p1a: Snorlax|atk|1']
    if fires:
        log += ['|-enditem|p1a: Snorlax|White Herb', '|-clearnegativeboost|p1a: Snorlax|[silent]']
    step = _detector_step(1, pre, post, log, actions={'p1': 'move 1', 'p2': 'switch 2'})
    step['diffs'] = [dict(field=f) for f in diffs]
    return dict(case_id=case_id, status='MISMATCH' if diffs else 'EXACT', initial_diffs=[], initial_audit=[],
                initial_detector=dict(battle=pre, log=[]), steps=[step])


def _sleep_talk_case(case_id, *, called):
    """A directed case authored for pressure_sleep_talk: a sleeping Snorlax's Sleep Talk calls ``called`` into a Pressure
    Zapdos. Body Slam targets the Pressure holder (two PP: the call and Pressure); Rest targets the user (one PP)."""
    moves = lambda pp: [('sleeptalk', pp), ('bodyslam', 24), ('rest', 16)]
    pre = _battle([_mon('Snorlax', ability='thickfat', moves=moves(16))], [_mon('Zapdos', ability='pressure')])
    after = 14 if called == 'Body Slam' else 15
    post = _battle([_mon('Snorlax', ability='thickfat', moves=moves(after))], [_mon('Zapdos', ability='pressure')])
    target = 'p2a: Zapdos' if called == 'Body Slam' else 'p1a: Snorlax'
    log = ['|move|p1a: Snorlax|Sleep Talk|p1a: Snorlax', f'|move|p1a: Snorlax|{called}|{target}|[from] move: Sleep Talk']
    step = _detector_step(1, pre, post, log)
    return dict(case_id=case_id, status='EXACT', initial_diffs=[], initial_audit=[],
                initial_detector=dict(battle=pre, log=[]), steps=[step])


class DirectedObservationTests(unittest.TestCase):
    """Directed cases count a trigger only when random play's detector sees it, and keep one record per case and seed."""

    def test_a_directed_sleep_talk_case_that_calls_rest_is_not_credited(self):
        # An authored pressure_sleep_talk case runs without a harness error, but its Sleep Talk calls Rest, which targets
        # the user: Pressure takes no extra PP, the mechanic never fires, and the case is not counted for its cause.
        self.assertEqual(gate.detect_directed_case_triggers(_sleep_talk_case('rest', called='Rest'))['pressure_sleep_talk'], 0)
        self.assertEqual(
            gate.detect_directed_case_triggers(_sleep_talk_case('slam', called='Body Slam'))['pressure_sleep_talk'], 1)
        scenario = dict(move='pin_n1_sleep_talk_pressure', pin_cause='pressure_sleep_talk', seed=[1, 2, 3, 4])
        result = dict(results=[_sleep_talk_case('slam', called='Body Slam'), _sleep_talk_case('rest', called='Rest')],
                      status_counts={})
        with tempfile.TemporaryDirectory() as td, \
                patch.object(gate, 'discover_directed_scenarios', return_value=[(Path(td) / 'x.json', scenario)]), \
                patch.object(probe, 'load_pool', return_value=({}, 'd' * 64)), \
                patch.object(probe, 'enumerate_cases', return_value=[dict(case_id='slam'), dict(case_id='rest')]), \
                patch.object(probe, 'Engine'), patch.object(probe, 'Showdown'), \
                patch.object(probe, 'run_scenario', return_value=result):
            out = gate.run_directed_scenarios(Path(td), Path(td) / 'pool', Path(td), 'node', Path(td))
        self.assertEqual(out['triggers']['pressure_sleep_talk'], 1)                       # only the Body Slam case
        self.assertEqual(out['harness_errors'], 1)                                        # the Rest case refuses
        self.assertEqual(out['status_counts'].get(gate.DIRECTED_TRIGGER_NOT_OBSERVED), 1)

    def test_directed_triggers_come_from_the_random_play_detector(self):
        self.assertEqual(gate.detect_directed_case_triggers(_white_herb_case('dmg=0'))['white_herb_intimidate'], 1)
        self.assertEqual(gate.detect_directed_case_triggers(_white_herb_case('dmg=1', fires=False))['white_herb_intimidate'], 0)
        missing = _white_herb_case('dmg=2')
        del missing['steps'][0]['detector']
        with self.assertRaises(ValueError):
            gate.detect_directed_case_triggers(missing)

    def test_a_directed_case_without_its_detected_cause_is_refused(self):
        scenario = dict(move='pin_whiteherb_intimidate_switch', pin_cause='white_herb_intimidate', seed=[1, 2, 3, 4])
        cases = [_white_herb_case('dmg=0'), _white_herb_case('dmg=1', fires=False),
                 _white_herb_case('dmg=2', diffs=('1:0:hp',))]
        result = dict(results=cases, status_counts={})
        with tempfile.TemporaryDirectory() as td, \
                patch.object(gate, 'discover_directed_scenarios', return_value=[(Path(td) / 'x.json', scenario)]), \
                patch.object(probe, 'load_pool', return_value=({}, 'd' * 64)), \
                patch.object(probe, 'enumerate_cases', return_value=[dict(case_id=f'dmg={i}') for i in range(3)]), \
                patch.object(probe, 'Engine'), patch.object(probe, 'Showdown'), \
                patch.object(probe, 'run_scenario', return_value=result):
            out = gate.run_directed_scenarios(Path(td), Path(td) / 'pool', Path(td), 'node', Path(td))
        self.assertEqual(out['triggers']['white_herb_intimidate'], 2)
        self.assertEqual(out['harness_errors'], 1)
        self.assertEqual(out['status_counts'].get(gate.DIRECTED_TRIGGER_NOT_OBSERVED), 1)
        self.assertEqual(out['mismatches_by_cause']['white_herb_intimidate'], 1)
        self.assertEqual(out['directed_first_divergences'], [dict(
            scenario='pin_whiteherb_intimidate_switch', case='dmg=2', seed=[1, 2, 3, 4], check='white_herb_intimidate',
            step=1, field='1:0:hp')])
        detected = out['per_scenario']['pin_whiteherb_intimidate_switch']['detected_triggers']
        self.assertEqual([d['triggers'] for d in detected],
                         [{'white_herb_intimidate': 1}, {}, {'white_herb_intimidate': 1}])

    def test_directed_divergence_records_are_kept_per_case_and_seed(self):
        records = []
        for s in range(13):
            for k in range(5 if s < 10 else 4):
                rec = dict(case_id=f'dmg={k}', status='MISMATCH', steps=[
                    dict(step=1, diffs=[dict(field='0:0:hp'), dict(field='1:0:hp'), dict(field='0:0:hp')])])
                records += gate.directed_case_divergences(scenario=f'pin_scenario_{s}', check='white_herb_intimidate',
                                                          seed=[1, 2, 3, 10 + k], record=rec)
        self.assertEqual(len(records), 124)
        self.assertEqual(len({(r['scenario'], r['case'], tuple(r['seed'])) for r in records}), 62)
        self.assertEqual(len({(r['scenario'], r['step'], r['field']) for r in records}), 26)
        counts = gate.empty_trigger_counts()
        counts['white_herb_intimidate'] = 62
        gate.reconcile_directed_counts(records, counts, {})   # control
        counts['white_herb_intimidate'] = 61
        with self.assertRaises(ValueError):
            gate.reconcile_directed_counts(records, counts, {})
        counts['white_herb_intimidate'] = 62
        with self.assertRaises(ValueError):
            gate.reconcile_directed_counts(records, counts, {'preexisting_trace_truant': dict(
                scenarios=3, cases=24, triggers=24, mismatches=1)})


class DirectedScenarioSuiteTests(unittest.TestCase):
    def test_directed_scenarios_cover_all_reachable_causes_and_additional_groups(self):
        scenarios = gate.discover_directed_scenarios(gate.DEFAULT_SCENARIO_DIR)
        names = {path.name for path, _ in scenarios}
        self.assertEqual(len(pgr.CAUSE_IDS), 15)
        self.assertGreaterEqual(len(scenarios), 98)

        # Excluded Quick Claw cells must NOT be in the gate scenario directory.
        excluded_qc = (
            'pin_n16_bench_qc_inert_attack.json',
            'pin_n16_drag_qc_fresh_0.json',
            'pin_n16_forced_qc_0.json',
            'pin_n16_vol_qc_0.json',
            'pin_n16_bench_qc_silent_ko_turn1.json',
            'pin_n16_inert_qc_bench_shedinja_leechseed.json',
        )
        for name in excluded_qc:
            self.assertNotIn(name, names)

        # Verify all expected directed scenario families are discovered.
        self.assertEqual(sum(1 for n in names if n.startswith('pin_n14_')), 7)
        self.assertEqual(sum(1 for n in names if n.startswith('pin_n12_')), 6)
        self.assertEqual(sum(1 for n in names if n.startswith('pin_n11_')), 4)
        self.assertEqual(sum(1 for n in names if n.startswith('pin_n8_soundproof_')), 7)
        self.assertEqual(sum(1 for n in names if n.startswith('pin_n16_')), 44)

        counts = gate.empty_trigger_counts()
        group_counts: dict[str, int] = {}
        group_scenarios: dict[str, int] = {}
        for path, sc in scenarios:
            cases = probe.enumerate_cases(sc)
            self.assertGreater(len(cases), 0, path)
            self.assertLessEqual(len(cases), 24, path)
            if sc.get('pin_cause') is not None:
                counts[sc['pin_cause']] += len(cases)
            else:
                grp = sc['check_group']
                group_counts[grp] = group_counts.get(grp, 0) + len(cases)
                group_scenarios[grp] = group_scenarios.get(grp, 0) + 1
        for cid in gate.CAUSE_IDS:
            if cid in gate.EXEMPT_BY_CENSUS:
                continue
            self.assertGreaterEqual(counts[cid], gate.MIN_TRIGGERS, f'{cid} has only {counts[cid]} directed cases')

        # Pre-existing defect fixes and Soundproof / INERT groups stay separate from CAUSES.
        self.assertEqual(group_scenarios.get('preexisting_trace_truant'), 3)
        self.assertEqual(group_scenarios.get('preexisting_truant_departure'), 2)
        self.assertEqual(group_scenarios.get('soundproof_dealt_sound_moves'), 7)
        self.assertEqual(group_scenarios.get('n16_inert_tie_proofs'), 9)
        self.assertGreaterEqual(group_counts.get('preexisting_truant_departure', 0), 20)


class GrudgeCensusTests(unittest.TestCase):
    def test_grudge_census_detects_absence_and_presence(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / 'data/random-battles/gen3').mkdir(parents=True)
            (root / 'dist/data/random-battles/gen3').mkdir(parents=True)
            (root / '.git').mkdir()
            (root / '.git/HEAD').write_text('24c80eefdadc02bbcac1d3a3e69c9f89dad244f7\n')
            (root / 'data/random-battles/gen3/sets.json').write_text(json.dumps({
                'gardevoir': {'level': 80, 'sets': [{'role': 'Setup Sweeper', 'movepool': ['Psychic', 'Calm Mind']}]},
            }))
            (root / 'data/random-battles/gen3/teams.ts').write_text('// no grudge here? wait: avoid the word\n')
            (root / 'dist/data/random-battles/gen3/teams.js').write_text('// clean build\n')
            # Clean check (remove the comment word first).
            (root / 'data/random-battles/gen3/teams.ts').write_text('// clean generator\n')
            c_out = root / 'census.json'
            r_out = root / 'receipt.json'
            census = gate.run_grudge_census(root, out_census=c_out, out_receipt=r_out)
            self.assertEqual(census['grudge_sets'], 0)
            self.assertEqual(census['conclusion'], 'NO_SET_CARRIES_GRUDGE')
            rec = json.loads(r_out.read_text())
            self.assertEqual(rec['census_sha256'], hashlib.sha256(c_out.read_bytes()).hexdigest())

            # Positive detection if Grudge is added to a set.
            (root / 'data/random-battles/gen3/sets.json').write_text(json.dumps({
                'gardevoir': {'level': 80, 'sets': [{'role': 'Support', 'movepool': ['Psychic', 'Grudge']}]},
            }))
            census2 = gate.run_grudge_census(root)
            self.assertEqual(census2['grudge_sets'], 1)
            self.assertEqual(census2['conclusion'], 'GRUDGE_FOUND')

    def test_committed_grudge_census_matches_receipt(self):
        census_path = gate.DEFAULT_GRUDGE_CENSUS
        receipt_path = census_path.with_suffix('.receipt.json')
        # A required artifact: its absence fails the test, never skips it.
        self.assertTrue(census_path.is_file(), f'committed December Grudge census missing: {census_path}')
        self.assertTrue(receipt_path.is_file(), f'committed December Grudge census receipt missing: {receipt_path}')
        census = json.loads(census_path.read_text(encoding='utf-8'))
        receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        self.assertEqual(census['schema'], gate.CENSUS_SCHEMA)
        self.assertEqual(receipt['schema'], gate.CENSUS_RECEIPT_SCHEMA)
        self.assertEqual(receipt['census_sha256'], gate.sha256_file(census_path))
        self.assertEqual(census['grudge_sets'], 0)
        self.assertEqual(census['grudge_mentions_in_teams_ts'], 0)
        self.assertEqual(census['grudge_mentions_in_teams_js'], 0)
        self.assertEqual(census['conclusion'], 'NO_SET_CARRIES_GRUDGE')


@unittest.skipUnless(importlib.util.find_spec('jax'), 'requires JAX')
class FidelityScalingTests(unittest.TestCase):
    def test_completion_turn_cap_variants(self):
        import jax.numpy as j
        from gpu_engine.fidelity import completion, protocol_completed
        from gpu_engine.state import empty_state
        s = empty_state(1)._replace(hp=j.full((1, 2, 6), 100), done=j.array([False]), turn=j.array([20]))
        self.assertEqual(completion(s, None)[0], 'MATCHED_THROUGH_TURN20')
        self.assertIsNone(completion(s, None, turn_cap=None)[0])
        self.assertIsNone(completion(s, None, turn_cap=100)[0])
        self.assertEqual(completion(s._replace(turn=j.array([100])), None, turn_cap=100)[0], 'MATCHED_THROUGH_TURN100')
        self.assertTrue(protocol_completed([dict(status='MATCHED_TERMINAL')] * 5, expected=5))
        self.assertFalse(protocol_completed([dict(status='MATCHED_TERMINAL')] * 4, expected=5))

    def test_compare_full_state_catches_pp_weather_item_boosts_encore(self):
        import jax.numpy as j
        from gpu_engine.fidelity import compare
        from gpu_engine.state import empty_state
        s = empty_state(1)._replace(
            hp=j.full((1, 2, 6), 100),
            weather=j.array([1]),
            pp=j.full((1, 2, 6, 4), 15),
            item=j.zeros((1, 2, 6), j.int32),
            ability=j.ones((1, 2, 6), j.int32),
            types=j.ones((1, 2, 6, 2), j.int32),
            encore_counter=j.zeros((1, 2, 6), j.int32).at[0, 1, 0].set(4),
            choice_move=j.zeros((1, 2, 6), j.int32).at[0, 0, 0].set(2),
        )
        vocab = dict(
            items=['_none', 'whiteherb'],
            abilities=['_none', 'pressure'],
            types=['_none', 'normal', 'water'],
            moves=['_none', 'splash', 'hiddenpowerghost'],
        )
        parties = [[dict(
            hp=100, status='', fainted=False, item='', itemKnockedOff=False, ability='pressure',
            types=['Normal', 'Normal'], boosts={'atk': 0, 'def': 0, 'spa': 0, 'spd': 0, 'spe': 0, 'accuracy': 0, 'evasion': 0},
            moveSlots=[dict(id='splash', pp=15)], volatiles={},
        ) for _ in range(6)] for _ in range(2)]
        parties[0][0]['moveSlots'][0]['pp'] = 14
        parties[0][0]['volatiles'] = {'choicelock': {'move': 'hiddenpower'}}
        parties[1][0]['volatiles'] = {'encore': {'duration': 3, 'move': ''}}
        battle = dict(field=dict(weather='sunnyday'))
        with patch('gpu_engine.fidelity.native_view', return_value=(battle, parties, [0, 0])):
            self.assertEqual(compare(s, None, None, vocab, full_state=False), [])
            diffs = compare(s, None, None, vocab, full_state=True)
            fields = {d['field'] for d in diffs}
            self.assertIn('weather', fields)
            self.assertIn('0:0:pp', fields)
            self.assertIn('1:0:encore_counter', fields)
            # Hidden Power canonicalization prevents false choice_move mismatch.
            self.assertNotIn('0:0:choice_move', fields)



def _snap(battle, requests=None):
    from types import SimpleNamespace
    return SimpleNamespace(bridge_snapshot=dict(battle=battle, boundaryRequests=requests))


class _TinyState(tuple):
    _fields = ('hp', 'turn')

    def __new__(cls, hp, turn):
        return tuple.__new__(cls, (hp, turn))

    hp = property(lambda self: tuple.__getitem__(self, 0))
    turn = property(lambda self: tuple.__getitem__(self, 1))


def _tiny(hp=100, turn=1):
    import numpy as np
    return _TinyState(np.full((1, 2, 6), hp, np.int32), np.array([turn], np.int32))


class RandomRowFieldTests(unittest.TestCase):
    """The per-pair row fields: triggers, orders with drag ties by order, firings observed by the comparator at the
    firing step, unresolved roles and the per-step comparison digest."""

    def _equal_speed_game(self, checked, *, drag_raw=1):
        obs = gate.GameStepObserver()
        obs.begin_game()
        b = _battle([_mon('Kyogre')], [_mon('Groudon')])
        obs.on_initial(7, _snap(b), [], None, None)
        obs.on_compared(7, -1, _tiny(), None, [], ['active_party_indices', '0:0:hp'])
        audit = [dict(kind='COUPLED', role='entry_tie', side=0, raw=0),
                 dict(kind='COUPLED', role='drag_entry_tie', side=1, raw=drag_raw)]
        obs.on_step(7, 0, _snap(b), _snap(b), [], {'p1': 4, 'p2': 4}, audit, None, None)
        obs.on_compared(7, 0, _tiny(90, 2), {'p1': {4: 4}, 'p2': {0: 0}}, audit, checked)
        return obs

    def test_row_fields_are_exactly_the_registered_extension(self):
        obs = self._equal_speed_game(['active_party_indices'])
        rec = obs.game_record(dict(status='MATCHED_TERMINAL'))
        self.assertEqual(tuple(gate.RANDOM_ROW_KEYS[:6]),
                         ('game_id', 'status', 'ordinary_turns', 'request_steps', 'attributed_cause', 'first_divergence'))
        self.assertEqual(set(rec), set(gate.RANDOM_ROW_KEYS[6:]))
        self.assertEqual(set(rec['triggers']), set(gate.CAUSE_IDS))
        self.assertIsNone(rec['mismatch_step'])
        self.assertEqual(rec['digest_steps'], 2)
        self.assertRegex(rec['comparison_digest'], r'^[0-9a-f]{64}$')
        for f in rec['firings']:
            self.assertEqual(tuple(f), gate.FIRING_KEYS)
        json.dumps(rec)

    def test_per_pair_triggers_and_orders_with_drag_ties_by_order(self):
        rec = self._equal_speed_game(['active_party_indices']).game_record(dict(status='MATCHED_TERMINAL'))
        self.assertEqual(rec['triggers']['equal_speed_switch_in'], 2)
        self.assertEqual(sum(rec['triggers'].values()), 2)
        self.assertEqual(rec['order_counts']['p1_first'], 1)
        self.assertEqual(rec['order_counts']['p2_first'], 1)
        self.assertEqual((rec['order_counts']['drag_p1_first'], rec['order_counts']['drag_p2_first']), (0, 1))
        rec0 = self._equal_speed_game(['active_party_indices'], drag_raw=0).game_record(dict(status='MATCHED_TERMINAL'))
        self.assertEqual((rec0['order_counts']['drag_p1_first'], rec0['order_counts']['drag_p2_first']), (1, 0))

    def test_a_firing_is_observed_only_when_its_consequential_field_was_compared(self):
        seen = self._equal_speed_game(['0:0:hp', 'active_party_indices']).game_record(dict(status='MATCHED_TERMINAL'))
        self.assertEqual(seen['firings'], [dict(cause='equal_speed_switch_in', step=0, count=2, observed=True,
                                                fields=['active_party_indices'])])
        blind = self._equal_speed_game(['0:0:hp']).game_record(dict(status='MATCHED_TERMINAL'))
        self.assertEqual(blind['firings'], [dict(cause='equal_speed_switch_in', step=0, count=2, observed=False,
                                                 fields=[])])

    def test_a_firing_whose_step_never_reached_a_comparison_is_kept_unobserved(self):
        obs = gate.GameStepObserver()
        obs.begin_game()
        b = _battle([_mon('Kyogre')], [_mon('Groudon')])
        obs.on_initial(7, _snap(b), [], None, None)
        audit = [dict(kind='COUPLED', role='switch_tie', side=0, raw=1)]
        obs.on_step(7, 3, _snap(b), _snap(b), [], {'p1': 4, 'p2': 4}, audit, None, None)
        rec = obs.game_record(dict(status='STATE_MISMATCH', mismatch_step=3,
                                   last_step=dict(chance_audit=[dict(kind='UNRESOLVED', role='TIE_ORDER')])))
        self.assertEqual(rec['firings'], [dict(cause='equal_speed_switch_in', step=3, count=1, observed=False, fields=[])])
        self.assertEqual(rec['mismatch_step'], 3)
        self.assertEqual(rec['unresolved_roles'], ['TIE_ORDER'])
        self.assertEqual(rec['digest_steps'], 0)

    def test_truant_firings_are_never_observed_by_the_comparator(self):
        self.assertEqual(gate.CONSEQUENTIAL_FIELDS['truant_two_state'], ())
        self.assertLessEqual(set(gate.CAUSE_IDS), set(gate.CONSEQUENTIAL_FIELDS))
        with self.assertRaises(TypeError):
            gate.CONSEQUENTIAL_FIELDS['truant_two_state'] = ('volatile',)

    def test_comparison_digest_follows_state_legal_map_and_chance_roles(self):
        def digest(state=None, maps=None, events=()):
            obs = gate.GameStepObserver()
            obs.begin_game()
            obs.on_compared(1, 0, state or _tiny(), maps if maps is not None else {'p1': {0: 0}}, list(events), [])
            return obs.game_record(dict(status='MATCHED_TERMINAL'))['comparison_digest']
        base = digest()
        self.assertEqual(base, digest())
        self.assertNotEqual(base, digest(state=_tiny(hp=99)))
        self.assertNotEqual(base, digest(state=_tiny(turn=2)))
        self.assertNotEqual(base, digest(maps={'p1': {0: 1}}))
        self.assertNotEqual(base, digest(events=[dict(kind='COUPLED', role='entry_tie', side=0, raw=0)]))
        self.assertNotEqual(digest(events=[dict(kind='COUPLED', role='entry_tie', side=0, raw=0)]),
                            digest(events=[dict(kind='COUPLED', role='entry_tie', side=0, raw=1)]))

    def test_begin_game_starts_a_fresh_pair_record(self):
        obs = self._equal_speed_game(['active_party_indices'])
        first = obs.game_record(dict(status='MATCHED_TERMINAL'))
        obs.begin_game()
        fresh = obs.game_record(dict(status='HARNESS_ERROR'))
        self.assertEqual(sum(fresh['triggers'].values()), 0)
        self.assertEqual(fresh['firings'], [])
        self.assertEqual(fresh['digest_steps'], 0)
        self.assertNotEqual(fresh['comparison_digest'], first['comparison_digest'])
        self.assertEqual(obs.triggers['equal_speed_switch_in'], 2)   # worker totals keep accumulating

    def test_compare_reports_every_checked_field_without_changing_the_comparison(self):
        import jax.numpy as j
        from gpu_engine.fidelity import compare
        from gpu_engine.state import empty_state
        s = empty_state(1)._replace(hp=j.full((1, 2, 6), 100), weather=j.array([1]), pp=j.full((1, 2, 6, 4), 15))
        vocab = dict(items=['_none'], abilities=['_none'], types=['_none', 'normal'], moves=['_none', 'splash'])
        parties = [[dict(hp=100, status='', fainted=False, item='', itemKnockedOff=False, ability='_none',
                         types=['Normal'], boosts={'atk': 0, 'def': 0, 'spa': 0, 'spd': 0, 'spe': 0, 'accuracy': 0,
                                                   'evasion': 0},
                         moveSlots=[dict(id='splash', pp=15)], volatiles={}) for _ in range(6)] for _ in range(2)]
        parties[0][1]['moveSlots'][0]['pp'] = 3
        with patch('gpu_engine.fidelity.native_view', return_value=(dict(field=dict(weather='sunnyday')), parties, [0, 0])):
            plain = compare(s, None, None, vocab, full_state=True)
            checked = []
            same = compare(s, None, None, vocab, full_state=True, checked=checked)
        self.assertEqual(plain, same)
        self.assertIn('0:1:pp', {d['field'] for d in same})
        self.assertIn('active_party_indices', checked)
        self.assertIn('weather', checked)
        self.assertIn('0:1:pp', checked)
        self.assertIn('1:0:encore_counter', checked)
        self.assertNotIn('0:1:boosts', checked)          # benched: the comparator does not check its boosts


class DetectorRefusalAndIdentityTests(unittest.TestCase):
    """Missing detector fields refuse by name; hazard source-return requires actual recorded source identity."""

    def test_truant_clock_missing_or_nonbool_is_refused_by_name(self):
        gs = gate.new_game_tracker_state()
        pre = _battle(
            [_mon('Slaking', ability='truant', truant_turn=True, volatiles={'truant': {}})],
            [_mon('Blissey')],
        )
        post = copy.deepcopy(pre)
        log = ['|cant|p1a: Slaking|ability: Truant']
        # Control: valid synchronized Slaking produces 0 triggers.
        self.assertEqual(gate.detect_step_triggers(pre, post, log, {'p1': 0, 'p2': 0}, [], gs)['triggers']['truant_two_state'], 0)

        # Missing truantTurn must refuse by name, never silently read as False.
        missing = copy.deepcopy(pre)
        del missing['sides'][0]['pokemon'][0]['truantTurn']
        with self.assertRaisesRegex(pgr.Refused, 'truantTurn'):
            gate.detect_step_triggers(missing, post, log, {'p1': 0, 'p2': 0}, [], gate.new_game_tracker_state())

        # Non-Truant mon missing truantTurn also refuses by name.
        missing_other = copy.deepcopy(pre)
        del missing_other['sides'][1]['pokemon'][0]['truantTurn']
        with self.assertRaisesRegex(pgr.Refused, 'truantTurn'):
            gate.detect_step_triggers(missing_other, post, log, {'p1': 0, 'p2': 0}, [], gate.new_game_tracker_state())

        # Non-bool truantTurn values refuse by name.
        for bad in (None, 0, 1, 'true'):
            with self.subTest(bad=bad):
                bad_b = copy.deepcopy(pre)
                bad_b['sides'][0]['pokemon'][0]['truantTurn'] = bad
                with self.assertRaisesRegex(pgr.Refused, 'truantTurn'):
                    gate.detect_step_triggers(bad_b, post, log, {'p1': 0, 'p2': 0}, [], gate.new_game_tracker_state())

    def test_sweep_ii_every_missing_detector_key_is_refused_by_name(self):
        base = _battle(
            [_mon('Snorlax', status='slp', status_state={'time': 2, 'skippedTime': 0},
                  volatiles={'attract': {'source': '[Pokemon:p2a]'}})],
            [_mon('Clefable')],
        )
        # Control passes cleanly.
        gate.detect_initial_triggers(base, [])
        gate.detect_step_triggers(base, base, [], {'p1': 0, 'p2': 0}, [], gate.new_game_tracker_state(),
                                  pre_requests={'p1': None, 'p2': None})

        # Initial battle missing log refuses by name.
        no_log = {k: v for k, v in base.items() if k != 'log'}
        with self.assertRaisesRegex(pgr.Refused, 'log'):
            gate.detect_initial_triggers(no_log, [])

        # Every required key on pre_battle refuses by name when deleted.
        def mutate(fn):
            b = copy.deepcopy(base)
            fn(b)
            return b

        cases = [
            ('field', lambda b: b.pop('field'), 'field'),
            ('field.weather', lambda b: b['field'].pop('weather'), 'field.weather'),
            ('sides', lambda b: b.pop('sides'), 'sides'),
            ('side.pokemon', lambda b: b['sides'][0].pop('pokemon'), 'pokemon'),
            ('side.team', lambda b: b['sides'][0].pop('team'), 'team'),
            ('side.team_malformed', lambda b: b['sides'][0].__setitem__('team', '99'), 'team'),
            ('mon.set', lambda b: b['sides'][0]['pokemon'][0].pop('set'), 'set.species'),
            ('mon.set.species', lambda b: b['sides'][0]['pokemon'][0]['set'].pop('species'), 'set.species'),
            ('mon.ability', lambda b: b['sides'][0]['pokemon'][0].pop('ability'), 'ability'),
            ('mon.item', lambda b: b['sides'][0]['pokemon'][0].pop('item'), 'item'),
            ('mon.itemKnockedOff', lambda b: b['sides'][0]['pokemon'][0].pop('itemKnockedOff'), 'itemKnockedOff'),
            ('mon.status', lambda b: b['sides'][0]['pokemon'][0].pop('status'), 'status'),
            ('mon.statusState', lambda b: b['sides'][0]['pokemon'][0].pop('statusState'), 'statusState'),
            ('mon.statusState.time', lambda b: b['sides'][0]['pokemon'][0]['statusState'].pop('time'), 'statusState.time'),
            ('mon.moveSlots', lambda b: b['sides'][0]['pokemon'][0].pop('moveSlots'), 'moveSlots'),
            ('mon.moveSlots.id', lambda b: b['sides'][0]['pokemon'][0]['moveSlots'][0].pop('id'), 'id'),
            ('mon.moveSlots.pp', lambda b: b['sides'][0]['pokemon'][0]['moveSlots'][0].pop('pp'), 'pp'),
            ('mon.volatiles', lambda b: b['sides'][0]['pokemon'][0].pop('volatiles'), 'volatiles'),
            ('mon.volatiles.attract.source', lambda b: b['sides'][0]['pokemon'][0]['volatiles']['attract'].pop('source'), 'source'),
            ('mon.volatiles.attract.bad_source', lambda b: b['sides'][0]['pokemon'][0]['volatiles']['attract'].__setitem__('source', 'p2a'), 'source'),
            ('mon.volatiles.attract.oob_source', lambda b: b['sides'][0]['pokemon'][0]['volatiles']['attract'].__setitem__('source', '[Pokemon:p2f]'), 'out of range'),
            ('mon.hp', lambda b: b['sides'][0]['pokemon'][0].pop('hp'), 'hp'),
            ('mon.fainted', lambda b: b['sides'][0]['pokemon'][0].pop('fainted'), 'fainted'),
            ('mon.truantTurn', lambda b: b['sides'][0]['pokemon'][0].pop('truantTurn'), 'truantTurn'),
        ]
        for name, fn, pattern in cases:
            with self.subTest(case=name):
                with self.assertRaisesRegex(pgr.Refused, pattern):
                    gate.detect_step_triggers(mutate(fn), base, [], {'p1': 0, 'p2': 0}, [], gate.new_game_tracker_state())

        # Malformed pre_requests refuses by name.
        with self.assertRaisesRegex(pgr.Refused, 'requests'):
            gate.detect_step_triggers(base, base, [], {'p1': 0, 'p2': 0}, [], gate.new_game_tracker_state(),
                                      pre_requests={'p1': None})

    def test_hazard_source_return_tracks_source_identity_across_ko_chain(self):
        # Side 0 original slots: 0=Clefable, 1=Shedinja#1, 2=Shedinja#2, 3=Metagross.
        # Side 1 original slot: 0=Skarmory (infatuated by Clefable).
        clef = lambda: _mon('Clefable', ability='cutecharm', hp=300)
        shed = lambda hp=1, fnt=False: _mon('Shedinja', ability='wonderguard', hp=hp, fainted=fnt)
        meta = lambda: _mon('Metagross', ability='clearbody', hp=300)
        skarm = lambda src=None: _mon('Skarmory', ability='keeneye',
                                      volatiles=({'attract': {'source': src}} if src else {}))

        # Step 1: Clefable (orig 0) switches to Shedinja#1 (orig 1), which faints to Spikes.
        # After swap: pokemon = [Shedinja#1(orig 1), Clefable(orig 0), Shedinja#2(orig 2), Metagross(orig 3)] -> team '2134'.
        pre1 = _battle([clef(), shed(), shed(), meta()], [skarm('[Pokemon:p1a]')], p1_team='1234', p2_team='1')
        post1 = _battle([shed(0, True), clef(), shed(), meta()], [skarm('[Pokemon:p1b]')], p1_team='2134', p2_team='1')
        log1 = [
            '|switch|p1a: Shedinja|Shedinja, L75|1/1',
            '|-damage|p1a: Shedinja|0 fnt|[from] Spikes',
            '|faint|p1a: Shedinja',
        ]
        gs = gate.new_game_tracker_state()
        r1 = gate.detect_step_triggers(pre1, post1, log1, {'p1': 'switch 2', 'p2': 'move 4'}, [], gs)
        self.assertEqual(r1['triggers']['attract_survives_entry_hazard_ko'], 1)
        self.assertEqual(r1['triggers']['attract_hazard_ko_source_returns'], 0)
        self.assertEqual(gs['attract_hazard_ko'], dict(holder=1, holder_slot=0, side=0, source_slot=0))

        # Step 2: Shedinja#2 (orig 2) replaces Shedinja#1 and ALSO faints to Spikes.
        # After swap (pos 0 <-> pos 2): pokemon = [Shedinja#2(2), Clefable(0), Shedinja#1(1), Metagross(3)] -> team '2314'.
        post2 = _battle([shed(0, True), clef(), shed(0, True), meta()], [skarm('[Pokemon:p1b]')], p1_team='2314', p2_team='1')
        r2 = gate.detect_step_triggers(post1, post2, log1, {'p1': 'switch 3', 'p2': ''}, [], gs)
        self.assertEqual(r2['triggers']['attract_survives_entry_hazard_ko'], 1)
        self.assertEqual(r2['triggers']['attract_hazard_ko_source_returns'], 0)
        self.assertEqual(gs['attract_hazard_ko'], dict(holder=1, holder_slot=0, side=0, source_slot=0))

        # Branch A (actual return): Clefable (orig 0) replaces Shedinja#2 and survives Spikes.
        # After swap (pos 0 <-> pos 1): pokemon = [Clefable(0), Shedinja#2(2), Shedinja#1(1), Metagross(3)] -> team '1324'.
        post3_ret = _battle([clef(), shed(0, True), shed(0, True), meta()], [skarm('[Pokemon:p1a]')], p1_team='1324', p2_team='1')
        log3_ret = ['|switch|p1a: Clefable|Clefable, L100, F|300/300', '|-damage|p1a: Clefable|225/300|[from] Spikes']
        gs_ret = copy.deepcopy(gs)
        r3_ret = gate.detect_step_triggers(post2, post3_ret, log3_ret, {'p1': 'switch 1', 'p2': ''}, [], gs_ret)
        self.assertEqual(r3_ret['triggers']['attract_hazard_ko_source_returns'], 1)

        # Branch B (third-party replacement): Metagross (orig 3) enters; even if Skarmory were somehow still infatuated,
        # the active mon is not the recorded source -> 0 credit.
        # After swap (pos 0 <-> pos 3): pokemon = [Metagross(3), Clefable(0), Shedinja#1(1), Shedinja#2(2)] -> team '2341'.
        post3_third = _battle([meta(), clef(), shed(0, True), shed(0, True)], [skarm('[Pokemon:p1a]')], p1_team='2341', p2_team='1')
        log3_third = ['|switch|p1a: Metagross|Metagross, L100|300/300']
        gs_third = copy.deepcopy(gs)
        r3_third = gate.detect_step_triggers(post2, post3_third, log3_third, {'p1': 'switch 4', 'p2': ''}, [], gs_third)
        self.assertEqual(r3_third['triggers']['attract_hazard_ko_source_returns'], 0)

        # Branch C (source returns but faints to Spikes on entry): not a surviving return -> 0 credit.
        post3_ko = _battle([_mon('Clefable', ability='cutecharm', hp=0, fainted=True), shed(0, True), shed(0, True), meta()],
                           [skarm('[Pokemon:p1a]')], p1_team='1324', p2_team='1')
        log3_ko = ['|switch|p1a: Clefable|Clefable, L100, F|1/300', '|-damage|p1a: Clefable|0 fnt|[from] Spikes', '|faint|p1a: Clefable']
        gs_ko = copy.deepcopy(gs)
        r3_ko = gate.detect_step_triggers(post2, post3_ko, log3_ko, {'p1': 'switch 1', 'p2': ''}, [], gs_ko)
        self.assertEqual(r3_ko['triggers']['attract_hazard_ko_source_returns'], 0)


class MissingDirectedCasesAndSourceHashTests(unittest.TestCase):
    """Missing directed cases cannot vanish, case identity is checked per scenario, and nested scenarios are hashed."""

    def test_missing_engine_fields_and_empty_results_charge_named_harness_errors(self):
        from gpu_engine import pin_gate_witness as witness

        scenario = dict(move='pin_missing_fields_test', pin_cause='white_herb_intimidate', seed=[1, 2, 3, 4],
                        require_fields=['perish_counter'])
        expected = [dict(case_id='roll=0', assignment={'roll': 0}), dict(case_id='roll=1', assignment={'roll': 1})]

        # 1. Empty results with MISSING_ENGINE_FIELDS top-level status charges MISSING_ENGINE_FIELDS per expected case.
        empty_missing = dict(results=[], status_counts={'MISSING_ENGINE_FIELDS': 1}, missing_engine_fields=['perish_counter'])
        with tempfile.TemporaryDirectory() as td, \
                patch.object(gate, 'discover_directed_scenarios', return_value=[(Path(td) / 'x.json', scenario)]), \
                patch.object(probe, 'load_pool', return_value=({}, 'd' * 64)), \
                patch.object(probe, 'enumerate_cases', return_value=expected), \
                patch.object(probe, 'Engine'), patch.object(probe, 'Showdown'), \
                patch.object(probe, 'run_scenario', return_value=empty_missing):
            out = gate.run_directed_scenarios(Path(td), Path(td) / 'pool', Path(td), 'node', Path(td))
        self.assertEqual(out['total_cases'], 2)
        self.assertEqual(out['harness_errors'], 2)
        self.assertEqual(out['status_counts'], {'MISSING_ENGINE_FIELDS': 2})
        self.assertEqual([r['case'] for r in out['case_records']], ['roll=0', 'roll=1'])
        self.assertEqual({r['status'] for r in out['case_records']}, {'MISSING_ENGINE_FIELDS'})
        sc_info = out['per_scenario']['pin_missing_fields_test']
        self.assertEqual(sc_info['expected_cases'], ['roll=0', 'roll=1'])
        self.assertEqual(sc_info['executed_cases'], [])
        self.assertEqual(sc_info['missing_cases'], ['roll=0', 'roll=1'])
        dirx = witness.aggregate_directed(out)
        witness.check_stored_directed(dict(out, pool_sha256='d' * 64), dirx, dict(pool_sha256='d' * 64))

        # 2. Empty results with no MISSING_ENGINE_FIELDS marker charges DIRECTED_NO_CASES by name.
        empty_plain = dict(results=[], status_counts={})
        with tempfile.TemporaryDirectory() as td, \
                patch.object(gate, 'discover_directed_scenarios', return_value=[(Path(td) / 'x.json', scenario)]), \
                patch.object(probe, 'load_pool', return_value=({}, 'd' * 64)), \
                patch.object(probe, 'enumerate_cases', return_value=expected), \
                patch.object(probe, 'Engine'), patch.object(probe, 'Showdown'), \
                patch.object(probe, 'run_scenario', return_value=empty_plain):
            out2 = gate.run_directed_scenarios(Path(td), Path(td) / 'pool', Path(td), 'node', Path(td))
        self.assertEqual(out2['harness_errors'], 2)
        self.assertEqual(out2['status_counts'], {gate.DIRECTED_NO_CASES: 2})
        dirx2 = witness.aggregate_directed(out2)
        witness.check_stored_directed(dict(out2, pool_sha256='d' * 64), dirx2, dict(pool_sha256='d' * 64))

        # 3. Actual probe.run_scenario on an engine lacking required fields produces per-case MISSING_ENGINE_FIELDS
        # and run_directed_scenarios charges every case.
        team = [dict(species='Snorlax', moves=['tackle'], ability='Thick Fat')] * 6
        full_sc = dict(schema=probe.SCENARIO_SCHEMA, move='pin_real_missing', pin_cause='white_herb_intimidate',
                       format=probe.SLEEP_CLAUSE_FORMAT, seed=[1, 2, 3, 4], teams=[team, team],
                       script=[['move 1', 'move 1']], axes=[dict(name='roll', field='draws.0.5', values=[0, 1])],
                       require_fields=['perish_counter'])
        fake_engine = type('E', (), dict(fields=set(), lanes=16))()
        with tempfile.TemporaryDirectory() as td, \
                patch.object(gate, 'discover_directed_scenarios', return_value=[(Path(td) / 'x.json', full_sc)]), \
                patch.object(probe, 'load_pool', return_value=({}, 'd' * 64)), \
                patch.object(probe, 'Engine', return_value=fake_engine), patch.object(probe, 'Showdown'):
            out3 = gate.run_directed_scenarios(Path(td), Path(td) / 'pool', Path(td), 'node', Path(td))
        self.assertEqual(out3['total_cases'], 2)
        self.assertEqual(out3['harness_errors'], 2)
        self.assertEqual(out3['status_counts'], {'MISSING_ENGINE_FIELDS': 2})
        dirx3 = witness.aggregate_directed(out3)
        witness.check_stored_directed(dict(out3, pool_sha256='d' * 64), dirx3, dict(pool_sha256='d' * 64))

    def test_expected_versus_executed_case_identity_check_per_scenario(self):
        from gpu_engine import pin_gate_witness as witness

        scenario = dict(move='pin_case_identity_test', pin_cause='white_herb_intimidate', seed=[1, 2, 3, 4])
        expected = [dict(case_id='dmg=0'), dict(case_id='dmg=1'), dict(case_id='dmg=2')]

        # Missing one expected case (dmg=1 dropped) + one unexpected extra case (dmg=99) injected.
        cases = [_white_herb_case('dmg=0'), _white_herb_case('dmg=2'), _white_herb_case('dmg=99')]
        with tempfile.TemporaryDirectory() as td, \
                patch.object(gate, 'discover_directed_scenarios', return_value=[(Path(td) / 'x.json', scenario)]), \
                patch.object(probe, 'load_pool', return_value=({}, 'd' * 64)), \
                patch.object(probe, 'enumerate_cases', return_value=expected), \
                patch.object(probe, 'Engine'), patch.object(probe, 'Showdown'), \
                patch.object(probe, 'run_scenario', return_value=dict(results=cases, status_counts={})):
            out = gate.run_directed_scenarios(Path(td), Path(td) / 'pool', Path(td), 'node', Path(td))
        self.assertEqual(out['triggers']['white_herb_intimidate'], 2)            # only dmg=0 and dmg=2 credited
        self.assertEqual(out['harness_errors'], 2)                               # dmg=1 missing + dmg=99 unexpected
        self.assertEqual(out['status_counts'].get(gate.DIRECTED_MISSING_CASE), 1)
        self.assertEqual(out['status_counts'].get(gate.DIRECTED_UNEXPECTED_CASE), 1)
        sc_info = out['per_scenario']['pin_case_identity_test']
        self.assertEqual(sc_info['expected_cases'], ['dmg=0', 'dmg=1', 'dmg=2'])
        self.assertEqual(sc_info['executed_cases'], ['dmg=0', 'dmg=2', 'dmg=99'])
        self.assertEqual(sc_info['missing_cases'], ['dmg=1'])
        self.assertEqual(sc_info['unexpected_cases'], ['dmg=99'])
        dirx = witness.aggregate_directed(out)
        witness.check_stored_directed(dict(out, pool_sha256='d' * 64), dirx, dict(pool_sha256='d' * 64))

        # Duplicate executed case_id refuses by name.
        dup_cases = [_white_herb_case('dmg=0'), _white_herb_case('dmg=0')]
        with tempfile.TemporaryDirectory() as td, \
                patch.object(gate, 'discover_directed_scenarios', return_value=[(Path(td) / 'x.json', scenario)]), \
                patch.object(probe, 'load_pool', return_value=({}, 'd' * 64)), \
                patch.object(probe, 'enumerate_cases', return_value=expected), \
                patch.object(probe, 'Engine'), patch.object(probe, 'Showdown'), \
                patch.object(probe, 'run_scenario', return_value=dict(results=dup_cases, status_counts={})):
            with self.assertRaisesRegex(pgr.Refused, 'duplicate executed case_id'):
                gate.run_directed_scenarios(Path(td), Path(td) / 'pool', Path(td), 'node', Path(td))

    def test_source_file_hashes_covers_nested_scenario_files(self):
        hashes = gate.source_file_hashes()
        for rel in (
            'gpu_engine/pin_gate_scenarios/pin_n11_truant_repeat_residual_faint.json',
            'gpu_engine/pin_gate_scenarios/pin_gate_attract_switch_spikes_ko_chain_source_returns.json',
            'gpu_engine/pin_gate_scenarios/grudge_census_24c80eef.json',
        ):
            self.assertIn(rel, hashes)
            self.assertEqual(hashes[rel], gate.sha256_file(ROOT / rel))
        # Every committed JSON in DEFAULT_SCENARIO_DIR is hashed.
        committed_scenarios = {str(p.relative_to(ROOT)) for p in gate.DEFAULT_SCENARIO_DIR.rglob('*.json')}
        self.assertTrue(committed_scenarios)
        self.assertTrue(committed_scenarios <= set(hashes))
        # Nested subdirectories under DEFAULT_SCENARIO_DIR are hashed too (and dotfiles/__pycache__ excluded).
        with tempfile.TemporaryDirectory(dir=ROOT / 'gpu_engine') as td:
            sub = Path(td) / 'nested'
            sub.mkdir()
            sc_file = sub / 'deep_scenario.json'
            sc_file.write_text('{"x": 1}\n', encoding='utf-8')
            (sub / '.hidden').write_text('ignore\n', encoding='utf-8')
            with patch.object(gate, 'DEFAULT_SCENARIO_DIR', Path(td)):
                nested_hashes = gate.source_file_hashes()
            rel_deep = str(sc_file.relative_to(ROOT))
            self.assertEqual(nested_hashes.get(rel_deep), gate.sha256_file(sc_file))
            self.assertNotIn(str((sub / '.hidden').relative_to(ROOT)), nested_hashes)


def _live_node() -> str | None:
    return os.environ.get('NODE') or os.environ.get('A_NODE') or shutil.which('node')


def _drive_live_showdown_case(sd, scenario: dict, *, case_index: int = 0, max_steps: int | None = None) -> dict:
    """Drive one scenario case through live gpu_engine/effect_probe.cjs and return a detector-bearing case record."""
    prepared = sd.ask(cmd='prepare', teams=scenario['teams'])
    case = probe.enumerate_cases(scenario)[case_index]
    init_tie = probe.step_inputs(scenario, case, 0)[1]['initial_tie']
    started = sd.ask(
        cmd='start', format=scenario['format'], seed=scenario['seed'],
        cases=1, sets=prepared['sets'], initial_ties=[init_tie],
    )
    pending = bool(started['snapshots'][0]['residual_pending'])
    last_tape, last_aux = None, None
    steps = []
    script = scenario['script'] if max_steps is None else scenario['script'][:max_steps]
    for step_idx, choices in enumerate(script):
        body, aux = probe.step_inputs(scenario, case, step_idx)
        if pending and last_tape is not None:
            body, aux = last_tape, dict(last_aux, entry_ties=aux['entry_ties'])
        else:
            last_tape, last_aux = body, aux
        tape = dict(
            schema=probe.TAPE_SCHEMA, nonce=f"{scenario['move']}:{case_index}:{step_idx}",
            entry_ties=list(aux['entry_ties']), resuming=pending, **body,
        )
        reply = sd.ask(cmd='step', tapes=[tape], choices=[list(choices)], live=[True])['results'][0]
        if reply['error']:
            raise AssertionError(f"step {step_idx} error: {reply['error']}")
        unresolved = [e for e in reply['audit'] if e['kind'] == 'UNRESOLVED']
        if unresolved:
            raise AssertionError(f"step {step_idx} unresolved chance: {unresolved}")
        steps.append(dict(step=step_idx, diffs=[], coupled=[], detector=reply['detector']))
        pending = bool(reply['snapshot']['residual_pending'])
    return dict(
        case_id=case['case_id'], status='EXACT', initial_diffs=[], initial_audit=started['audit'],
        initial_detector=started['detectors'][0], steps=steps,
    )


class LiveShowdownDetectorIntegrationTests(unittest.TestCase):
    """Live JS-to-Python detector tests against the verified December (24c80eef) Showdown checkout."""

    def _open_december(self):
        from tests._showdown_root import engine_showdown_root
        node = _live_node()
        if not node:
            self.fail('node binary required for live JS-to-Python detector tests')
        root = engine_showdown_root()
        return node, root, probe.Showdown(node, root)

    def test_live_december_truant_synchronized_slaking_gives_no_trigger(self):
        _, _, sd = self._open_december()
        try:
            filler = dict(species='Blissey', moves=['splash'], ability='Natural Cure', level=75)
            slaking = dict(species='Slaking', moves=['splash'], ability='Truant', level=75)
            scenario = dict(
                schema=probe.SCENARIO_SCHEMA, move='live_sync_slaking', format=probe.SLEEP_CLAUSE_FORMAT,
                seed=[1, 2, 3, 4],
                teams=[[slaking] + [dict(filler) for _ in range(5)], [dict(filler) for _ in range(6)]],
                script=[['move 1', 'move 1']] * 3, axes=[],
            )
            record = _drive_live_showdown_case(sd, scenario)
        finally:
            sd.close()
        # Turn 2 (step 1): Slaking loaves while synchronized (truantTurn=True and 'truant' in volatiles).
        step1 = record['steps'][1]['detector']
        p1_pre = step1['pre']['sides'][0]['pokemon'][0]
        self.assertIs(p1_pre['truantTurn'], True)
        self.assertIn('truant', p1_pre['volatiles'])
        self.assertTrue(any(line.startswith('|cant|p1a: Slaking|ability: Truant') for line in step1['log']))
        found = gate.detect_directed_case_triggers(record)
        self.assertEqual(found['truant_two_state'], 0)

    def test_live_december_truant_repeat_trace_triggers_on_split_holder_and_turn(self):
        _, _, sd = self._open_december()
        try:
            scenario = probe.load_scenario(gate.DEFAULT_SCENARIO_DIR / 'pin_n11_truant_repeat_residual_faint.json')
            record = _drive_live_showdown_case(sd, scenario, case_index=0)
        finally:
            sd.close()

        # Verify step by step: synchronized Slaking loaf on step 1 gives 0; split Gardevoir on step 3 gives 1.
        gs = gate.new_game_tracker_state()
        init = record['initial_detector']
        gate.detect_initial_triggers(dict(init['battle'], log=init['log']), [])
        per_step = []
        for step in record['steps']:
            d = step['detector']
            res = gate.detect_step_triggers(d['pre'], d['post'], d['log'], d['actions'], [], gs, pre_requests=d['requests'])
            per_step.append(res['triggers']['truant_two_state'])
        self.assertEqual(per_step, [0, 0, 0, 1, 0])

        # Confirm step 1 really had Slaking's synchronized loaf (not credited).
        d1 = record['steps'][1]['detector']
        slaking_s1 = d1['pre']['sides'][1]['pokemon'][0]
        self.assertEqual(gate.toid(slaking_s1['set']['species']), 'slaking')
        self.assertIs(slaking_s1['truantTurn'], True)
        self.assertIn('truant', slaking_s1['volatiles'])
        self.assertTrue(any(line.startswith('|cant|p2a: Slaking|ability: Truant') for line in d1['log']))

        # Confirm step 3 really had Gardevoir split (truantTurn=True, volatile absent) acting while Slaking synced.
        d3 = record['steps'][3]['detector']
        gard_s3 = d3['pre']['sides'][0]['pokemon'][0]
        slak_s3 = d3['pre']['sides'][1]['pokemon'][0]
        self.assertEqual(gate.toid(gard_s3['set']['species']), 'gardevoir')
        self.assertEqual(gate.toid(gard_s3['ability']), 'truant')
        self.assertIs(gard_s3['truantTurn'], True)
        self.assertNotIn('truant', gard_s3['volatiles'])
        self.assertIs(slak_s3['truantTurn'], False)
        self.assertNotIn('truant', slak_s3['volatiles'])
        self.assertTrue(any(line.startswith('|move|p1a: Gardevoir|Psychic|') for line in d3['log']))

        self.assertEqual(gate.detect_directed_case_triggers(record)['truant_two_state'], 1)

    def test_live_december_attract_hazard_ko_chain_and_controls(self):
        _, _, sd = self._open_december()
        try:
            chain_sc = probe.load_scenario(
                gate.DEFAULT_SCENARIO_DIR / 'pin_gate_attract_switch_spikes_ko_chain_source_returns.json'
            )
            full_chain = _drive_live_showdown_case(sd, chain_sc, case_index=0)
            stopped_before_return = _drive_live_showdown_case(sd, chain_sc, case_index=0, max_steps=12)

            third_sc = probe.load_scenario(
                gate.DEFAULT_SCENARIO_DIR / 'pin_gate_attract_switch_spikes_ko_third_replaces.json'
            )
            third_replaces = _drive_live_showdown_case(sd, third_sc, case_index=0)
        finally:
            sd.close()

        # 1. Stopped after Shedinja #2 faints to Spikes (before Clefable returns): 0 source-return credit!
        stopped_found = gate.detect_directed_case_triggers(stopped_before_return)
        self.assertEqual(stopped_found['attract_survives_entry_hazard_ko'], 2)
        self.assertEqual(stopped_found['attract_hazard_ko_source_returns'], 0)

        # 2. Full chain: step 10 (Shedinja #1 KO) and step 11 (Shedinja #2 KO) give 0 source-return;
        # step 12 (Clefable actually returns and survives) gives 1!
        gs = gate.new_game_tracker_state()
        init = full_chain['initial_detector']
        gate.detect_initial_triggers(dict(init['battle'], log=init['log']), [])
        ret_by_step = []
        for step in full_chain['steps']:
            d = step['detector']
            res = gate.detect_step_triggers(d['pre'], d['post'], d['log'], d['actions'], [], gs, pre_requests=d['requests'])
            ret_by_step.append(res['triggers']['attract_hazard_ko_source_returns'])
        self.assertEqual([i for i, v in enumerate(ret_by_step) if v], [12])
        self.assertEqual(gate.detect_directed_case_triggers(full_chain)['attract_hazard_ko_source_returns'], 1)

        # Verify detectorBattle projected Clefable's real source identity across the KO chain.
        skarm_s11 = full_chain['steps'][11]['detector']['post']['sides'][1]['pokemon'][0]
        self.assertIn('attract', skarm_s11['volatiles'])
        self.assertEqual(
            gate._resolve_attract_source(full_chain['steps'][11]['detector']['post'], 1, 'step11'),
            (0, 3),
        )

        # 3. Third-party replacement (Metagross replaces Shedinja): 0 source-return credit!
        third_found = gate.detect_directed_case_triggers(third_replaces)
        self.assertEqual(third_found['attract_survives_entry_hazard_ko'], 1)
        self.assertEqual(third_found['attract_hazard_ko_source_returns'], 0)

    def test_live_december_state_serialize_battle_accepted_by_detectors(self):
        # Verify real State.serializeBattle output (random-play input shape) passes every strict detector validation.
        node, root, sd = self._open_december()
        sd.close()
        script = r"""
const path = require('node:path');
const root = process.argv[1];
const {Battle} = require(path.join(root, 'dist/sim/battle.js'));
const {State} = require(path.join(root, 'dist/sim/state.js'));
const b = new Battle({formatid: 'gen3customgame@@@sleepclausemod', seed: [1, 2, 3, 4]});
const fill = (species, moves, ability, gender) => ({
  species, level: 75, moves, ability, item: '', evs: {hp:85,atk:85,def:85,spa:85,spd:85,spe:85},
  ivs: {hp:31,atk:31,def:31,spa:31,spd:31,spe:31}, ...(gender ? {gender} : {}),
});
b.setPlayer('p1', {name: 'p1', team: [
  fill('Slaking', ['splash', 'rest'], 'Truant', 'M'),
  fill('Snorlax', ['splash'], 'Thick Fat', 'M'),
  fill('Blissey', ['splash'], 'Natural Cure', 'F'),
  fill('Starmie', ['splash'], 'Illuminate'),
  fill('Skarmory', ['splash'], 'Keen Eye', 'M'),
  fill('Metagross', ['splash'], 'Clear Body'),
]});
b.setPlayer('p2', {name: 'p2', team: [
  fill('Clefable', ['attract', 'spore'], 'Cute Charm', 'F'),
  fill('Blissey', ['splash'], 'Natural Cure', 'F'),
  fill('Starmie', ['splash'], 'Illuminate'),
  fill('Skarmory', ['splash'], 'Keen Eye', 'M'),
  fill('Metagross', ['splash'], 'Clear Body'),
  fill('Snorlax', ['splash'], 'Thick Fat', 'M'),
]});
const s0 = State.serializeBattle(b);
const c0 = b.log.length;
b.makeChoices('move 1', 'move 1');
const s1 = State.serializeBattle(b);
const l1 = b.log.slice(c0);
const c1 = b.log.length;
b.makeChoices('move 1', 'move 2');
const s2 = State.serializeBattle(b);
const l2 = b.log.slice(c1);
console.log(JSON.stringify({s0, s1, l1, s2, l2}));
"""
        raw = subprocess.check_output([node, '-e', script, str(root)], text=True, timeout=60)
        payload = json.loads(raw)
        gate.detect_initial_triggers(payload['s0'], [])
        gs = gate.new_game_tracker_state()
        r1 = gate.detect_step_triggers(payload['s0'], payload['s1'], payload['l1'], {'p1': 0, 'p2': 0}, [], gs)
        r2 = gate.detect_step_triggers(payload['s1'], payload['s2'], payload['l2'], {'p1': 0, 'p2': 1}, [], gs)
        self.assertEqual(r1['triggers']['truant_two_state'], 0)
        self.assertEqual(r2['triggers']['truant_two_state'], 0)
        # Confirm Slaking is asleep and infatuated by Clefable (1, 0) in real State.serializeBattle.
        slaking = payload['s2']['sides'][0]['pokemon'][0]
        self.assertEqual(slaking['status'], 'slp')
        self.assertIn('attract', slaking['volatiles'])
        self.assertEqual(gate._resolve_attract_source(payload['s2'], 0, 's2'), (1, 0))


if __name__ == '__main__':
    unittest.main()
