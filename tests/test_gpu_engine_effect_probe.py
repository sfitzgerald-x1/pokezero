"""The per-move probe's pure parts, the committed scenarios, its Showdown side, and its device mode's pure parts.

The device mode's end-to-end subset (step_with_public run eagerly, so minutes per step) is DeviceModeTests in
tests/test_gpu_engine_effect_probe_device.py, in the extended tier; the full set runs as a pod script.
"""
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import unittest

import numpy as np

from _showdown_root import requires_showdown, showdown_root
from gpu_engine import effect_probe as probe
from gpu_engine import effect_probe_device as device

ROOT = Path(__file__).resolve().parents[1]
NODE = os.environ.get('NODE') or shutil.which('node')
SCENARIOS = sorted((ROOT / 'gpu_engine/effect_probes').glob('*.json'))
VOLATILES = dict(confusion=None, choicelock=None, encore=None, perishsong=None, yawn=None, partiallytrapped=None,
                 mustrecharge=None, destinybond=False, substitute=None, names=[])
VOCAB = dict(items=['_none', 'leftovers'], moves=['_none', 'tackle', 'encore'])


def scenario(**extra):
    team = [dict(species='Snorlax', moves=['tackle'], ability='Thick Fat')] * 6
    data = dict(schema=probe.SCENARIO_SCHEMA, move='tackle', teams=[team, team], script=[['move 1', 'move 1']] * 2)
    data.update(extra);return data


def mon(**extra):
    base = dict(hp=100, maxhp=100, status='', fainted=False, status_time=None, tox_stage=None, boosts=[0] * 7,
                item='leftovers', item_knocked=False, moves=['tackle'], pp=[56], volatiles=copy.deepcopy(VOLATILES))
    base.update(extra);return base


def snapshot():
    sides = [dict(active=0, mons=[mon() for _ in range(6)], mask=[True] + [False] * 3 + [True] * 5) for _ in range(2)]
    return dict(turn=1, ended=False, winner=None, sides=sides)


def view():
    z = lambda *shape: np.zeros(shape, np.int32)
    v = dict(active=z(2), hp=np.full((2, 6), 100), status=z(2, 6), status_counter=z(2, 6), item=np.ones((2, 6), np.int32),
             pp=np.full((2, 6, 4), 56), boosts=z(2, 6, 7), confusion_counter=z(2, 6), choice_move=z(2, 6),
             encore_counter=z(2, 6), encore_move=z(2, 6), substitute_hp=z(2, 6), volatile=np.zeros((2, 6), np.uint32),
             gender=np.full((2, 6), -1, np.int32), done=np.bool_(False), winner=np.int32(-1))
    v['pp'][..., 1:] = 0
    return v


MASK = np.array([[True] + [False] * 3 + [True] * 5] * 2)


class PureTests(unittest.TestCase):
    def write(self, data):
        path = Path(self.tmp) / 's.json';path.write_text(json.dumps(data));return path

    def setUp(self):
        import tempfile
        self.tmp = tempfile.mkdtemp(prefix='probe-test-')

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_scenario_validation(self):
        loaded = probe.load_scenario(self.write(scenario()))
        self.assertEqual(loaded['format'], probe.SLEEP_CLAUSE_FORMAT);self.assertEqual(loaded['expect'], dict(exact=True))
        bad = [scenario(schema='x'), dict(scenario(), teams=[[]] * 2), scenario(axes=[dict(name='a', field='draws.0.6', values=[100])]),
               scenario(axes=[dict(name='a', field='effect.0.3', values=[2])]), scenario(axes=[dict(name='a', field='nope.0', values=[0])]),
               scenario(axes=[dict(name='a', field='draws.0', values=[0])]), scenario(tape_steps={'0': {'secondary.2': 0}}),
               scenario(tape={'draws.1.4': 16}), scenario(tape={'phazing.0': 60}), scenario(tape={'initial_tie': 2})]
        for i, data in enumerate(bad):
            with self.subTest(i=i), self.assertRaises((ValueError, KeyError)):probe.load_scenario(self.write(data))

    def test_cases_are_the_axis_product_and_axes_apply_on_their_steps(self):
        s = scenario(axes=[dict(name='hit', field='draws.0.6', steps=[0], values=[0, 99]),
                           dict(name='roll', field='effect.1.2', values=[0, 1, 3])],
                     tape={'secondary.1': 7, 'phazing.0': 5}, tape_steps={'1': {'draws.1.4': 0}})
        cases = probe.enumerate_cases(s)
        self.assertEqual(len(cases), 6);self.assertEqual(cases[0]['case_id'], 'hit=0,roll=0')
        case = cases[-1]                                   # hit=99, roll=3
        tape, aux = probe.step_inputs(s, case, 0)
        # Tape v3 (fidelity tier D): phazing is a tape field (the contact abilities' Showdown role), no longer an engine-only aux.
        self.assertEqual((tape['draws'][0][6], tape['effect'][1][2], tape['secondary'][1], tape['phazing'][0]), (99, 3, 7, 5))
        self.assertNotIn('phazing', aux)
        tape, _ = probe.step_inputs(s, case, 1)
        self.assertEqual((tape['draws'][0][6], tape['draws'][1][4], tape['effect'][1][2]), (probe.DEFAULT_ROW[6], 0, 3))
        self.assertEqual(probe.enumerate_cases(scenario()), [dict(case_id='base', assignment={})])

    def test_choices_map_to_engine_actions_by_original_party_position(self):
        self.assertEqual(probe.engine_action('move 3', 0), 2)
        self.assertEqual([probe.engine_action(f'switch {k}', 0) for k in range(2, 7)], [4, 5, 6, 7, 8])
        self.assertEqual([probe.engine_action(f'switch {k}', 2) for k in (1, 2, 4, 6)], [4, 5, 6, 8])
        self.assertEqual(probe.engine_action('switch 3', 2), -1)
        self.assertEqual(probe.engine_action(None, 0), 0)

    def test_compare_lane_fields(self):
        self.assertEqual(probe.compare_lane(view(), snapshot(), VOCAB, mask=MASK), [])
        sd = snapshot();sd['sides'][1]['mons'][2]['hp'] = 90
        sd['sides'][0]['mons'][0]['volatiles']['encore'] = dict(duration=3, move='tackle')
        sd['sides'][0]['mons'][0].update(status='slp', status_time=2)
        sd['sides'][0]['mons'][3]['volatiles']['confusion'] = 4   # a benched mon's volatiles are not compared
        fields = {d['field'] for d in probe.compare_lane(view(), sd, VOCAB, mask=MASK)}
        self.assertEqual(fields, {'1:2:hp', '0:0:encore_counter', '0:0:encore_move', '0:0:status', '0:0:status_counter'})
        mask = MASK.copy();mask[1, 4] = False
        self.assertEqual([d['field'] for d in probe.compare_lane(view(), snapshot(), VOCAB, mask=mask)], ['1:mask'])

    def test_compare_gender_checks_known_values_and_preserves_unknown(self):
        sd=snapshot();sd['sides'][0]['mons'][0]['gender']=1
        v=view()
        self.assertEqual(probe.compare_lane(v,sd,VOCAB,mask=MASK),[])
        for gender in (0,1,2):
            v['gender'][0,0]=gender
            fields=[d['field']for d in probe.compare_lane(v,sd,VOCAB,mask=MASK)]
            self.assertEqual(fields,[]if gender==1 else ['0:0:gender'])

    def test_absent_engine_fields_compare_as_neutral_values(self):
        sd = snapshot();sd['sides'][0]['mons'][0]['volatiles']['perishsong'] = 3
        sd['sides'][0]['mons'][0]['volatiles']['destinybond'] = True
        sd['sides'][1]['mons'][2]['item_knocked'] = True
        sd['sides'][1]['mons'][0]['volatiles']['partiallytrapped'] = dict(duration=4, source=0)
        fields = [d['field'] for d in probe.compare_lane(view(), sd, VOCAB, mask=MASK)]
        self.assertEqual(sorted(fields), ['0:0:destiny_bond', '0:0:perish_counter', '1:0:partial_trap_counter',
                                          '1:0:partial_trap_source', '1:2:item_knocked'])
        v = view();v['perish_counter'] = np.zeros((2, 6), np.int32);v['perish_counter'][0, 0] = 3;v['volatile'][0, 0] = 64
        v['item_knocked'] = np.zeros((2, 6), bool);v['item_knocked'][1, 2] = True
        v['partial_trap_counter'] = np.zeros((2, 6), np.int32);v['partial_trap_counter'][1, 0] = 4
        v['partial_trap_source'] = np.full((2, 6), -1, np.int32);v['partial_trap_source'][1, 0] = 0
        self.assertEqual(probe.compare_lane(v, sd, VOCAB, mask=MASK, destiny_bond=64), [])

    def test_require_fields_are_validated(self):
        loaded = probe.load_scenario(self.write(scenario(require_fields=['perish_counter', 'destiny_bond'])))
        self.assertEqual(loaded['require_fields'], ['perish_counter', 'destiny_bond'])
        with self.assertRaises(ValueError):probe.load_scenario(self.write(scenario(require_fields=['perish'])))
        engine = type('E', (), dict(fields=set(), lanes=16))()
        result = probe.run_scenario(dict(loaded, expect=dict(exact=True)), engine, None, None)
        self.assertEqual(result['status_counts'], {'MISSING_ENGINE_FIELDS': 1});self.assertFalse(result['expectation_met'])
        self.assertEqual(result['cases'], 1)
        self.assertEqual([r['case_id'] for r in result['results']], ['base'])
        self.assertEqual([r['status'] for r in result['results']], ['MISSING_ENGINE_FIELDS'])
        # Multi-case scenario emits one MISSING_ENGINE_FIELDS record per enumerated case (never an empty list).
        multi = probe.load_scenario(self.write(scenario(
            require_fields=['perish_counter'],
            axes=[dict(name='roll', field='draws.0.5', values=[0, 7, 15])],
        )))
        mres = probe.run_scenario(multi, engine, None, None)
        self.assertEqual(mres['cases'], 3)
        self.assertEqual(mres['status_counts'], {'MISSING_ENGINE_FIELDS': 3})
        self.assertEqual([r['case_id'] for r in mres['results']], ['roll=0', 'roll=7', 'roll=15'])
        self.assertEqual({r['status'] for r in mres['results']}, {'MISSING_ENGINE_FIELDS'})

    def test_showdown_lines_are_validated_and_matched_as_one_ordered_run(self):
        steps = len(scenario()['script'])
        loaded = probe.load_scenario(self.write(scenario(showdown_lines={'0': ['|-item|p2a: X|Choice Band|[from] move: Trick']})))
        self.assertIn('0', loaded['showdown_lines'])
        for bad in ({str(steps): ['|x']}, {'0': []}, {'0': ['-item|p2a: X']}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):probe.load_scenario(self.write(scenario(showdown_lines=bad)))
        log = ['|move|a', '|-item|b', '|-enditem|c', '|-clearnegativeboost|c|[silent]', '|-item|c', '|upkeep']
        self.assertTrue(probe.lines_in_order(log, log[1:5]))
        self.assertFalse(probe.lines_in_order(log, [log[2], log[1], log[3], log[4]]))      # out of order
        self.assertFalse(probe.lines_in_order(log, [log[1], log[3]]))                       # not adjacent

    def test_expectation_judge(self):
        exact = dict(case_id='a', assignment=dict(hit=99), status='EXACT', steps=[dict(diffs=[])])
        wrong = dict(case_id='b', assignment=dict(hit=0), status='MISMATCH', steps=[dict(diffs=[dict(field='1:0:status')])])
        self.assertTrue(probe.judge(dict(expect=dict(exact=True)), [exact])[0])
        self.assertFalse(probe.judge(dict(expect=dict(exact=True)), [exact, wrong])[0])
        expect = dict(expect=dict(mismatch_fields=['status'], exact_cases=[dict(hit=99)]))
        self.assertTrue(probe.judge(expect, [exact, wrong])[0])
        stray = dict(wrong, steps=[dict(diffs=[dict(field='1:0:hp')])])
        self.assertFalse(probe.judge(expect, [exact, stray])[0])
        self.assertFalse(probe.judge(expect, [dict(exact, status='UNRESOLVED'), wrong])[0])

    def test_committed_scenarios_load(self):
        self.assertTrue(SCENARIOS)
        for path in SCENARIOS:
            with self.subTest(path=path.name):
                data = probe.load_scenario(path);self.assertEqual(path.stem, data['move'])
                self.assertLessEqual(len(probe.enumerate_cases(data)), 16)


class TapeV6AdapterTests(unittest.TestCase):
    def test_suspended_request_keeps_saved_draws_but_uses_fresh_entry_coins(self):
        from types import SimpleNamespace as NS
        initial_state=lambda: NS(active=np.zeros((2,2),np.int32),pending_residual=np.zeros(2,bool))
        class Engine:
            lanes=2;fields={'effect'};destiny_bond=None;has_effect=True
            jax=NS(device_get=lambda x:x)
            def __init__(self):self.calls=[];self.initial=[];self.public_initial=[]
            def start(self,rows,initial_ties=None):
                self.initial=initial_ties;return initial_state()
            def start_public(self,rows,initial_ties=None):
                self.public_initial=initial_ties;return initial_state(),None
            def views(self,state):
                return {k:np.stack([v,v]) for k,v in view().items()},np.stack([MASK,MASK])
            def advance(self,state,actions,tapes,auxes):
                self.calls.append(copy.deepcopy((tapes,auxes)))
                state=NS(active=state.active,pending_residual=np.array([len(self.calls)==1]*2))
                self.result=NS(state=state,invalid_actions=np.zeros(2,bool),placeholder_moves=np.zeros(2,bool))
                return self.result
            def advance_public(self,state,trackers,actions,tapes,auxes):
                self.public_args=copy.deepcopy((tapes,auxes));return NS(step=self.result,trackers=None)
        class Showdown:
            def __init__(self):self.calls=[]
            def ask(self,**cmd):
                self.calls.append(copy.deepcopy(cmd))
                if cmd['cmd']=='prepare':return dict(sets=[],rows=[],vocabulary=VOCAB)
                if cmd['cmd']=='start':return dict(snapshots=[snapshot()],audit=[],channels=[[[],[]]])
                return dict(results=[dict(snapshot=snapshot(),audit=[],error=None,ignored=[],channels=[[],[]])])
        class Device:
            dev=NS(trees_equal=lambda a,b:True,field_kind=lambda x:x)
            b2=NS(reset=lambda x:None,feed=lambda x:None,host=lambda:None)
            # run_scenario resets and feeds through the Device wrapper (B2 plus the optional narrowing), not b2 directly
            def reset(self,owners):self.b2.reset(owners)
            def feed(self,deltas):return self.b2.feed(deltas)
            def compare(self,scenario,record,*args,state=None):record['device']['steps_compared']+=1
        data=scenario(format=probe.SLEEP_CLAUSE_FORMAT,seed=[1,2,3,4],expect=dict(exact=True),
            tape={'initial_tie':1,'entry_ties.0':0,'entry_ties.1':1,'effect.0.4':0,'phazing.0':19},
            tape_steps={'1':{'initial_tie':0,'entry_ties.0':1,'entry_ties.1':0,'effect.0.4':1,'phazing.0':20}})
        engine=Engine();sd=Showdown()
        result=probe.run_scenario(data,engine,sd,dict(vocabulary=VOCAB),device=Device())
        self.assertEqual(result['status_counts'],{'EXACT':1})
        self.assertEqual(result['device']['status_counts'],{'EXACT':1})
        self.assertEqual(sd.calls[1]['initial_ties'],[1])
        self.assertEqual(engine.initial,[1,1]);self.assertEqual(engine.public_initial,[1,1])
        first,second=engine.calls
        self.assertEqual(first[0][0]['schema'],'pokezero.gpu_chance_tape.v6')
        self.assertFalse(first[0][0]['resuming']);self.assertTrue(second[0][0]['resuming'])
        self.assertEqual(first[0][0]['entry_ties'],[0,1]);self.assertEqual(second[0][0]['entry_ties'],[1,0])
        self.assertEqual(second[1][0]['entry_ties'],[1,0])
        self.assertEqual(second[1][0]['initial_tie'],1)
        for field in ('draws','effect','phazing','secondary','sleep_talk'):
            self.assertEqual(second[0][0][field],first[0][0][field],field)
        self.assertEqual(second[0][0]['effect'][0][4],0)
        self.assertEqual(second[0][0]['phazing'][0],19)
        self.assertEqual(sd.calls[3]['tapes'],second[0][:1])
        self.assertEqual(engine.public_args,second)
        self.assertEqual(second[0][1],second[0][0])  # padded lane keeps the same wire contract


def side_view(**mon):
    base = dict(present=True, species='raichu', level=83, fainted=False, hp_percent=100, status='', moves=[('thunderbolt', 1)])
    base.update(mon)
    return dict(mons=[base] + [None] * 5, active=dict(boosts=[0] * 7, volatiles=[]),
                side=dict(active_slot=0, moved=False, matchup={(0, 0): [0, 0]}))


class DevicePureTests(unittest.TestCase):
    def views(self):
        return {0: side_view(), 1: side_view(species='snorlax'), 'field': dict(turn=1, weather='')}

    def test_compare_views_keys_and_presence(self):
        self.assertEqual(device.compare_views(self.views(), self.views()), [])
        dev, b2 = self.views(), self.views()
        dev[1]['mons'][0]['shown_item'] = b2[1]['mons'][0]['shown_item'] = 'whiteherb'
        dev[1]['mons'][0]['shown_item'] = 'leftovers';dev[0]['active']['volatiles'] = ['confusion']
        dev[0]['side']['matchup'][(0, 0)] = [1, 0];dev['field']['turn'] = 2
        dev[0]['mons'][1] = dict(dev[0]['mons'][0])                           # a slot only the device shows
        fields = [d['field'] for d in device.compare_views(dev, b2)]
        self.assertEqual(fields, ['0:1:present', '0:active:volatiles', '0:matchup:0:0', '1:0:shown_item', 'field:turn'])
        self.assertEqual([device.field_kind(f) for f in fields], ['present', 'volatiles', 'matchup', 'shown_item', 'turn'])

    def test_compare_views_refuses_views_with_different_keys(self):
        for part in ('active', 'side'):
            dev, b2 = self.views(), self.views()
            dev[0][part]['only_on_device'] = 1
            with self.subTest(part=part), self.assertRaisesRegex(ValueError, 'differ in keys'):device.compare_views(dev, b2)
        dev, b2 = self.views(), self.views();b2[1]['mons'][0]['only_in_b2'] = 1
        with self.assertRaisesRegex(ValueError, 'differ in keys'):device.compare_views(dev, b2)
        dev, b2 = self.views(), self.views();dev['field']['only_on_device'] = 0
        with self.assertRaisesRegex(ValueError, 'differ in keys'):device.compare_views(dev, b2)

    def test_float_fields_one_ulp_apart_are_mismatches(self):
        dev, b2 = self.views(), self.views()
        for v in (dev, b2):v[1]['active']['last_damage_taken'] = 0.30000001192092896
        dev[1]['active']['last_damage_taken'] = 0.29999998211860657             # float32 30 * 0.01: one ulp low
        numeric = []
        self.assertEqual([d['field'] for d in device.compare_views(dev, b2, numeric)], ['1:active:last_damage_taken'])
        self.assertEqual(numeric, [])
        dev[1]['active']['last_damage_taken'] = 0.29                             # a real difference stays a diff
        self.assertEqual([d['field'] for d in device.compare_views(dev, b2, [])], ['1:active:last_damage_taken'])
        dev[1]['active']['last_damage_taken'] = b2[1]['active']['last_damage_taken']
        dev[1]['active']['boosts'] = [1] + [0] * 6                               # integers never take the ulp class
        self.assertEqual([d['field'] for d in device.compare_views(dev, b2, [])], ['1:active:boosts'])

    def test_allowlist_is_keyed_by_scenario_case_step_field_and_pinned_to_its_values(self):
        diffs = [dict(field='1:0:hp_percent', b2=50, device=51), dict(field='1:0:status', b2='', device='par')]
        allow = {('wrap', 'base', 3, '1:0:hp_percent'): 'reason'}
        pins = {('wrap', 'base', 3, '1:0:hp_percent'): [50, 51]}
        used = set()
        open_, allowed = device.apply_allowlist('wrap', 'base', 3, diffs, used, allow, pins)
        self.assertEqual([d['field'] for d in open_], ['1:0:status']);self.assertEqual(allowed[0]['reason'], 'reason')
        self.assertEqual(used, set(allow))
        for key in (('wrap', 'base', 2), ('wrap', 'other', 3), ('yawn', 'base', 3)):
            self.assertEqual(len(device.apply_allowlist(*key, diffs, set(), allow, pins)[0]), 2)
        # a further change at an allowlisted key, on either side, or a missing pin, stays open
        for moved, pin in (([50, 52], pins), ([49, 51], pins), ([50, 51], {})):
            with self.subTest(moved=moved, pinned=bool(pin)):
                d = [dict(field='1:0:hp_percent', b2=moved[0], device=moved[1])]
                open_, allowed = device.apply_allowlist('wrap', 'base', 3, d, set(), allow, pin)
                self.assertEqual((len(open_), allowed), (1, []));self.assertEqual(open_[0]['reason'], 'reason')
        # tuples and lists pin alike (the run output's JSON form)
        moves = [dict(field='0:0:moves', b2=[('sleeptalk', 1), ('counter', 0)], device=[('sleeptalk', 1)])]
        self.assertEqual(len(device.apply_allowlist('c', 'b', 1, moves, set(), {('c', 'b', 1, '0:0:moves'): 'r'},
            {('c', 'b', 1, '0:0:moves'): [[['sleeptalk', 1], ['counter', 0]], [['sleeptalk', 1]]]})[1]), 1)
        for key, reason in device.ALLOWLIST.items():
            with self.subTest(key=key):
                self.assertEqual(len(key), 4);self.assertTrue(reason.strip())
                self.assertTrue((ROOT / 'gpu_engine/effect_probes' / f'{key[0]}.json').exists())
                self.assertIn(key, device.PINS)                          # every explained mismatch carries its values
        self.assertEqual(set(device.PINS), set(device.ALLOWLIST))       # and no pin outlives its entry

    def test_b2_refusal_is_explained_only_by_its_pinned_kind_and_error(self):
        pin = dict(kind='FOLD_ERROR', error=6)
        self.assertTrue(device.refusal_matches(dict(kind='FOLD_ERROR', error=6, step=2), pin))
        for other in (dict(kind='FOLD_ERROR', error=5), dict(kind='WIRE_REFUSED', line='|x', error='6'), {}):
            self.assertFalse(device.refusal_matches(other, pin))
        self.assertFalse(device.refusal_matches(dict(kind='FOLD_ERROR', error=6), None))
        for key, value in device.PINS.items():
            if key[3] == 'b2_refusal':
                with self.subTest(key=key):self.assertEqual(set(value), {'kind', 'error'})

    def test_device_compare_explains_a_refusal_only_when_every_refusing_stream_is_the_pinned_one(self):
        key, pin = ('s', 'base', 2, 'b2_refusal'), dict(kind='FOLD_ERROR', error=6)
        def compare(refused, allowlist={key: 'limit'}):
            d = object.__new__(probe.Device)
            d.dev, d.b2, d.allowlist, d.pins, d.used = device, type('B2', (), dict(refused=refused))(), allowlist, {key: pin}, set()
            record = dict(case_id='base', device=dict(steps_compared=0, numeric=0, steps=[]))
            d.compare({'move': 's'}, record, 2, None, None, 0, None)
            return record['device'], d.used
        pinned, other = dict(kind='FOLD_ERROR', error=6), dict(kind='FOLD_ERROR', error=5)
        for refused, status in (([pinned, None], 'B2_LIMIT'), ([None, pinned], 'B2_LIMIT'), ([pinned, pinned], 'B2_LIMIT'),
                                ([pinned, other], 'B2_REFUSED'), ([other, pinned], 'B2_REFUSED'), ([other, None], 'B2_REFUSED')):
            with self.subTest(refused=refused):
                result, used = compare(refused)
                self.assertEqual((result['status'], used), (status, {key}))
                self.assertEqual('reason' in result['refusal'], status == 'B2_LIMIT')
        result, used = compare([pinned, None], allowlist={})
        self.assertEqual((result['status'], used, 'reason' in result['refusal']), ('B2_REFUSED', set(), False))

    def test_device_refuses_to_judge_without_its_pins_file(self):
        original = device.PINS_PATH
        try:
            device.PINS_PATH = Path('/nonexistent/effect_probe_device_pins.json')
            with self.assertRaises(FileNotFoundError):probe.Device.__init__(object.__new__(probe.Device), None, None, 1)
        finally:device.PINS_PATH = original

    def test_pins_file_refuses_another_schema_and_a_repeated_key(self):
        import tempfile
        row = dict(scenario='s', case='base', step=1, field='0:0:hp', value=[1, 2])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, 'pins.json')
            for data, message in ((dict(schema='other', pins=[row]), 'schema'),
                                  (dict(schema=device.PINS_SCHEMA, pins=[row, row]), 'two pins')):
                path.write_text(json.dumps(data))
                with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):device.load_pins(path)
            device.write_pins({('s', 'base', 1, '0:0:hp'): [1, 2]}, path)
            self.assertEqual(device.load_pins(path), {('s', 'base', 1, '0:0:hp'): [1, 2]})
        # the committed file round-trips through the writer byte for byte
        with tempfile.TemporaryDirectory() as tmp:
            device.write_pins(device.PINS, Path(tmp, 'pins.json'))
            self.assertEqual(Path(tmp, 'pins.json').read_text(), device.PINS_PATH.read_text())

    def test_recording_pins_takes_each_allowlisted_value_and_refuses_anything_else(self):
        import importlib.util, tempfile
        spec = importlib.util.spec_from_file_location('record_pins', ROOT / 'scripts/record_effect_probe_device_pins.py')
        record = importlib.util.module_from_spec(spec);spec.loader.exec_module(record)
        allow = {('s', 'base', 1, 'f'): 'bug', ('s', 'base', 2, 'f'): 'bug', ('s', 'r', 3, 'b2_refusal'): 'limit',
                 ('t', 'base', 0, 'f'): 'bug'}
        diff = lambda b2, dv: dict(field='f', b2=b2, device=dv)
        run = dict(move='s', results=[
            dict(case_id='base', device=dict(steps=[dict(step=1, diffs=[diff((1, 2), [1, 3])], allowlisted=[]),
                                                    dict(step=2, diffs=[], allowlisted=[diff(4, 5)])])),
            dict(case_id='r', device=dict(steps=[], refusal=dict(kind='FOLD_ERROR', error=6, step=3)))])
        existing = {('t', 'base', 0, 'f'): [0, 1], ('gone', 'base', 0, 'f'): [0, 1]}
        with tempfile.TemporaryDirectory() as tmp:
            def run_with(data):
                Path(tmp, 's.json').write_text(json.dumps(data))
                return record.record([str(Path(tmp, 's.json'))], allowlist=allow, existing=existing)
            pins, problems = run_with(run)
            self.assertEqual(problems, [])
            self.assertEqual(pins, {('s', 'base', 1, 'f'): [[1, 2], [1, 3]], ('s', 'base', 2, 'f'): [4, 5],
                                    ('s', 'r', 3, 'b2_refusal'): dict(kind='FOLD_ERROR', error=6), ('t', 'base', 0, 'f'): [0, 1]})
            bad = copy.deepcopy(run);bad['results'][0]['device']['steps'][0]['diffs'].append(dict(field='g', b2=0, device=1))
            self.assertIn("open diff outside the allowlist at ('s', 'base', 1, 'g')", run_with(bad)[1])
            bad = copy.deepcopy(run);bad['results'][1]['device']['refusal']['other_streams'] = [dict(kind='FOLD_ERROR', error=5, step=3)]
            self.assertTrue(any('streams refuse differently' in p for p in run_with(bad)[1]))
            bad = copy.deepcopy(run);del bad['results'][0]['device']['steps'][1]
            self.assertIn("allowlist entry with no pin: ('s', 'base', 2, 'f')", run_with(bad)[1])

    def test_name_keeps_an_out_of_range_id_visible(self):
        self.assertEqual([device._name(['_none', 'Leftovers'], i) for i in (0, -1, 1, 2, 7)], ['', '', 'leftovers', '?2', '?7'])

    def test_device_judge_accepts_exact_and_explained_b2_limits_only(self):
        rec = lambda status, diffs=(), equal=True: dict(case_id='c', device=dict(status=status, state_equal=equal,
            steps=[dict(diffs=list(diffs), allowlisted=[], numeric=[])]))
        self.assertTrue(probe.judge_device([rec('EXACT'), rec('B2_LIMIT')])[0])
        for bad in (rec('MISMATCH', [dict(field='0:0:hp_percent')]), rec('B2_REFUSED'), rec('EXACT', equal=False),
                    rec('NOT_COMPARED')):
            with self.subTest(bad=bad['device']['status']):self.assertFalse(probe.judge_device([rec('EXACT'), bad])[0])

    def test_wire_lines_percent_and_field_tables(self):
        lines = ['|tier|[Gen 3] Custom Game', '|debug|x', '|raw|<div>1 custom rule</div>', '|move|p1a: A|Splash|p1a: A', '|-nothing',
                 '|turn|1']
        self.assertEqual(device.wire_lines(lines), [device.TIER_LINE, '|move|p1a: A|Splash|p1a: A', '|turn|1'])
        self.assertEqual([device._percent(n, d) for n, d in ((0, 0), (253, 253), (252, 253), (1, 253), (37, 100))], [0, 100, 99, 1, 37])
        names = [f[0] for f in device.FIELDS]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue({'shown_item', 'item_removed', 'item_mutated', 'item_original', 'boosts'} <= set(names))
        left = {n.strip() for key in device.LEFT_OUT for n in key.split(',')}
        self.assertFalse(left & set(names))

    def test_wire_lines_drop_exactly_the_battle_end_lines(self):
        # B2 folds per decision and no decision follows a battle end: a stream with |win| or |tie| wires as it does without,
        # and every other line, including ones that only resemble the two kinds, passes through unchanged
        step = ['|', '|t:|1763100000', '|move|p1a: Misdreavus|Splash|p1a: Misdreavus', '|-start|p1a: Misdreavus|perish0',
                '|-start|p2a: Misdreavus|perish0', '|faint|p1a: Misdreavus', '|faint|p2a: Misdreavus']
        near = [device.TIER_LINE, '|winner|p1', '|tied', '|-message|p1 wins', '|c|p1|tie', '|-hint|win', 'win', '']
        self.assertEqual(device.wire_lines(step + near), step + near)
        for end in (['|win|p2'], ['|win|p1'], ['|tie']):
            with self.subTest(end=end):
                self.assertEqual(device.wire_lines(step + end), device.wire_lines(step))
                self.assertEqual(device.wire_lines(step[:3] + end + step[3:]), step)


@requires_showdown()
@unittest.skipUnless(NODE, 'requires node')
class ShowdownSideTests(unittest.TestCase):
    def test_prepare_start_and_step_protocol(self):
        sd = probe.Showdown(NODE, showdown_root())
        try:
            data = probe.load_scenario(ROOT / 'gpu_engine/effect_probes/thunderbolt.json')
            prepared = sd.ask(cmd='prepare', teams=data['teams'])
            self.assertEqual(prepared['sets'][0][0]['level'], 83)            # randbats level for Raichu
            self.assertEqual(prepared['sets'][0][0]['evs']['spe'], 85)
            self.assertEqual(len(prepared['rows'][1]), 6)
            self.assertEqual(prepared['vocabulary']['moves'][prepared['rows'][0][0]['moves'][0]], 'thunderbolt')
            started = sd.ask(cmd='start', format=data['format'], seed=data['seed'], cases=2, sets=prepared['sets'])
            self.assertEqual([s['sides'][0]['active'] for s in started['snapshots']], [0, 0])
            self.assertEqual({e['kind'] for e in started['audit']} - {'INERT_GENDER', 'INERT_QUICK_CLAW_ROLL'}, set())
            mirror = [prepared['sets'][1][0]] + prepared['sets'][0][1:]                      # equal-Speed leads
            tie = sd.ask(cmd='start', format=data['format'], seed=data['seed'], cases=1, sets=[mirror, prepared['sets'][1]])
            self.assertIn('INITIAL_RANDOM', {e['kind'] for e in tie['audit']})
            started = sd.ask(cmd='start', format=data['format'], seed=data['seed'], cases=2, sets=prepared['sets'])
            tape, aux = probe.step_inputs(data, dict(assignment=dict(par=0, full_para=99)), 0)
            tapes = [dict(schema=probe.TAPE_SCHEMA, nonce=f'test:{i}', entry_ties=aux['entry_ties'], resuming=False, **tape) for i in range(2)]
            tapes[1]['secondary'] = [99, 99]
            reply = sd.ask(cmd='step', tapes=tapes, choices=[['move 1', 'move 1']] * 2, live=[True, True])
            first, second = reply['results']
            self.assertIsNone(first['error']);self.assertEqual(first['snapshot']['sides'][1]['mons'][0]['status'], 'par')
            self.assertEqual(second['snapshot']['sides'][1]['mons'][0]['status'], '')
            self.assertIn('secondary', [e['role'] for e in first['audit'] if e['kind'] == 'COUPLED'])
            bad = sd.ask(cmd='step', tapes=tapes, choices=[['move 1', None]] * 2, live=[True, False])
            self.assertIn('SCRIPT_MISSING_CHOICE', bad['results'][0]['error']);self.assertIsNone(bad['results'][1])
        finally:
            sd.close()

    def test_detector_evidence_is_kept_for_every_step(self):
        sd = probe.Showdown(NODE, showdown_root())
        try:
            data = probe.load_scenario(ROOT / 'gpu_engine/effect_probes/thunderbolt.json')
            prepared = sd.ask(cmd='prepare', teams=data['teams'])
            started = sd.ask(cmd='start', format=data['format'], seed=data['seed'], cases=1, sets=prepared['sets'])
            (initial,) = started['detectors']
            self.assertEqual(set(initial), {'battle', 'log'})
            self.assertTrue(any(line.startswith('|switch|') for line in initial['log']))
            self.assertEqual(initial['battle']['sides'][0]['team'], '123456')
            mon = initial['battle']['sides'][0]['pokemon'][0]
            self.assertEqual(set(mon), {'set', 'ability', 'item', 'itemKnockedOff', 'truantTurn', 'status', 'statusState',
                                        'moveSlots', 'volatiles', 'hp', 'fainted'})
            self.assertIs(mon['truantTurn'], False)
            self.assertEqual(mon['moveSlots'][0]['id'], 'thunderbolt')
            tape, aux = probe.step_inputs(data, dict(assignment=dict(par=0, full_para=99)), 0)
            tapes = [dict(schema=probe.TAPE_SCHEMA, nonce='test:0', entry_ties=aux['entry_ties'], resuming=False, **tape)]
            (first,) = sd.ask(cmd='step', tapes=tapes, choices=[['move 1', 'move 1']], live=[True])['results']
            d = first['detector']
            self.assertEqual(set(d), {'pre', 'post', 'log', 'requests', 'actions'})
            self.assertEqual(d['post']['sides'][1]['pokemon'][0]['status'], 'par')
            self.assertEqual(d['pre']['sides'][1]['pokemon'][0]['status'], '')
            self.assertLess(d['post']['sides'][0]['pokemon'][0]['moveSlots'][0]['pp'],
                            d['pre']['sides'][0]['pokemon'][0]['moveSlots'][0]['pp'])
            self.assertTrue(any(line.startswith('|move|p1a: ') for line in d['log']))
            self.assertIn('|gametype|singles', initial['log'])
            self.assertNotIn('|gametype|singles', d['log'])   # the step's own lines only
            self.assertEqual(set(d['requests']), {'p1', 'p2'})
            self.assertEqual(set(d['actions']), {'p1', 'p2'})
        finally:
            sd.close()

    def test_initial_tie_bits_are_per_case_and_malformed_inputs_rejected(self):
        sd=probe.Showdown(NODE,showdown_root())
        try:
            lead=lambda species,ability:dict(species=species,ability=ability,moves=['splash'],level=100)
            bench=[lead('Snorlax','Thick Fat') for _ in range(5)]
            prepared=sd.ask(cmd='prepare',teams=[[lead('Groudon','Drought'),*bench],[lead('Kyogre','Drizzle'),*bench]])
            start=dict(cmd='start',format=probe.SLEEP_CLAUSE_FORMAT,seed=[1,2,3,4],cases=2,sets=prepared['sets'])
            reply=sd.ask(**start,initial_ties=[0,1])
            coupled=[e['raw'] for e in reply['audit'] if e['kind']=='COUPLED_INITIAL']
            self.assertEqual(coupled,[0,1])
            self.assertFalse(any(e['kind'] in ('INITIAL_RANDOM','UNRESOLVED') for e in reply['audit']))
            for bad in ([0],[0,2],[True,0],['0',1]):
                with self.subTest(bad=bad),self.assertRaisesRegex(RuntimeError,'initial tie bit'):
                    sd.ask(**start,initial_ties=bad)
        finally:
            sd.close()

    def test_device_channels_are_each_players_stream_with_shared_percent(self):
        sd = probe.Showdown(NODE, showdown_root())
        try:
            data = probe.load_scenario(ROOT / 'gpu_engine/effect_probes/thunderbolt.json')
            prepared = sd.ask(cmd='prepare', teams=data['teams'])
            started = sd.ask(cmd='start', format=data['format'], seed=data['seed'], cases=1, sets=prepared['sets'], device=True)
            p1, p2 = started['channels'][0]
            self.assertIn('|turn|1', p1);self.assertIn('|turn|1', p2)
            self.assertFalse(any(line.startswith('|split|') for line in p1 + p2))
            mine = [x for x in p1 if x.startswith('|switch|p1a:')];theirs = [x for x in p2 if x.startswith('|switch|p1a:')]
            self.assertNotEqual(mine[0].rsplit('|', 1)[1], '100/100')            # p1's own exact HP (the split's secret)
            self.assertTrue(theirs[0].endswith('|100/100'))                     # HP Percentage Mod's shared percent
            tape, aux = probe.step_inputs(data, dict(assignment=dict(par=0, full_para=99)), 0)
            reply = sd.ask(cmd='step', tapes=[dict(schema=probe.TAPE_SCHEMA, nonce='t:0', entry_ties=aux['entry_ties'], resuming=False, **tape)], choices=[['move 1', 'move 1']],
                           live=[True])
            p1, p2 = reply['results'][0]['channels']
            self.assertIn('|turn|2', p1);self.assertNotIn('|turn|1', p1)          # only the step's new lines
            self.assertTrue(any(x.startswith('|-damage|p2a:') and x.endswith('/100') for x in p1))
        finally:
            sd.close()


if __name__ == '__main__':
    unittest.main()
