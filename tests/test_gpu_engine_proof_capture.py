"""The proof-capture hook (gpu_engine/move_proof.py ``_run_scenario(..., capture=...)``) and producer
(gpu_engine/proof_capture.py).

Simulator-free and JAX-free: ``_run_scenario`` runs on authored stand-ins for the engine, the device leg and the
capture bridge (same call surface, deterministic replies), with ``_compare_full`` replaced by an authored comparison.
The production readers need JAX, the B2 catalog and the live Python backend; here the recorder is given test readers
that derive their own input identity from the lines they were fed (the training stand-in binds the device row it
sliced, as the production reader does). The production training reader's ``view`` runs with its JAX observe replaced.
Covered: None equivalence (the run and every call it makes are identical with and without a callback, including a
callback that corrupts its event), immutable bindings (identity tokens, never a live table; a nested-mutation
negative control), initial and resumed turns, terminal and wait boundaries, early comparison failure, B2 refusal
independence, the per-boundary device status (five-step rule, joint across observers, never inherited), scenario end
(early exhaustion refused, truncation and deferred differences kept), training input identity (swapped-state,
swapped-lane and foreign-table controls), raw owning streams and the declared wire normalisation, the step identity
fields, padded lanes, callback failure, lost captures, batch W05's per-hit multihit attribution (the effect-probe
stand-in's call surface before and after W05, an untagged audit, a named attribution problem, a clean use carried with
the capture), named refusals for an absent live-Python view and oracle, the
real oracle entry point (gpu_engine/proof_oracle.py expected_view) through the recorder with oracle refusals recorded
in the verifier's named-code form, the live-Python reader against v6_live_python_view's call surface
(capture_python_state, then complete_view returning fields and blocks) on a stand-in module, and (when the v6 reducer
is importable) the written capture reduced by the reducer itself.

    JAX_PLATFORMS=cpu python -B -m unittest tests.test_gpu_engine_proof_capture
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.util
import inspect
import json
from pathlib import Path
import tempfile
from types import MappingProxyType, SimpleNamespace
from typing import NamedTuple
import unittest
from unittest import mock

import numpy as np

from gpu_engine import effect_probe_device as epd
from gpu_engine import mechanic_proof_verify as mpv
from gpu_engine import move_proof as mp
from gpu_engine import proof_capture as pc
from gpu_engine import proof_oracle as po

ROOT = Path(__file__).resolve().parents[1]
VOCAB = {'moves': ['', 'tackle'], 'species': ['']}
SELECTION = dict(vocabulary_sha256=hashlib.sha256(json.dumps(VOCAB, sort_keys=True).encode()).hexdigest(),
                 pool='authored-test-pool')
CONTRACT = 'pokezero.training_contract.v5'
MEMBER = dict(species='A0', ability='Static', item='', moves=['tackle'])
TEAMS = [[dict(MEMBER, species=f'A{k}') for k in range(6)], [dict(MEMBER, species=f'B{k}') for k in range(6)]]
MOVE = dict(name='Unused Move', id='unusedmove', target='normal')
MASK = [True] + [False] * 8


class FState(NamedTuple):
    pending_residual: object
    active: object
    hp: object
    clock: object
    lane: object


class FTrackers(NamedTuple):
    seen: object


class FakeJax:
    class tree_util:
        @staticmethod
        def tree_map(fn, tree):
            return pc._map_tree(fn, tree)

    @staticmethod
    def device_get(tree):
        return pc._map_tree(lambda x: np.array(x, copy=True), tree)


class World:
    """Authored battles: lane l's simulator log, owning streams and standing requests at boundary t (-1: initial).

    ``b2_diff``: (lane, step) -> 'open' | 'allowed', a B2 difference the device stand-in records at that comparison.
    ``state_unequal_clock``: the engine clock at which the device public state differs from the engine state.
    ``win_at``: (lane, step) boundaries whose owning streams carry a battle-end line although the battle goes on.
    ``drop_detector``: (lane, step) step results returned without their detector record.
    ``multihit_rows``: (lane, step) -> the audit rows that step result carries (default: an empty audit, as before)."""
    def __init__(self, lanes=3, engine_lanes=4, steps=3, end_at=None, mismatch=(), pending=(), b2_refuse_from=None,
                 wait=None, error_at=(), drop_owning=(), drop_request=(), wrong_standing=(), b2_diff=None,
                 state_unequal_clock=None, win_at=(), drop_detector=(), multihit_rows=None):
        self.lanes, self.engine_lanes, self.steps = lanes, engine_lanes, steps
        self.multihit_rows = dict(multihit_rows or {})
        self.end_at, self.mismatch, self.pending = dict(end_at or {}), set(mismatch), set(pending)
        self.b2_refuse_from, self.wait, self.error_at = b2_refuse_from, dict(wait or {}), set(error_at)
        self.drop_owning, self.drop_request, self.wrong_standing = set(drop_owning), set(drop_request), set(wrong_standing)
        self.drop_detector = set(drop_detector)
        self.b2_diff, self.state_unequal_clock, self.win_at = dict(b2_diff or {}), state_unequal_clock, set(win_at)
        self.calls = []

    def ended(self, lane, t):
        return t >= 0 and lane in self.end_at and t >= self.end_at[lane]

    def step_lines(self, lane, t):
        first, second = ('p1a: A0', 'p2a: B0') if lane % 2 == 0 else ('p2a: B0', 'p1a: A0')
        lines = [f'|move|{first}|Tackle|{second}', f'|-damage|{second}|{90 - 10 * t}/100',
                 f'|move|{second}|Tackle|{first}', f'|-damage|{first}|{90 - 10 * t}/100']
        if self.ended(lane, t):return lines + ['|faint|p2a: B0', '|win|p1']
        return lines + ['|', f'|turn|{t + 2}']

    def log(self, lane, t):
        lines = ['|start', '|switch|p1a: A0|A0|100/100', '|switch|p2a: B0|B0|100/100', '|turn|1']
        for k in range(t + 1):lines += self.step_lines(lane, k)
        return lines

    def snapshot(self, lane, t):
        return dict(turn=t + 2, ended=self.ended(lane, t), winner=None, log_tail=self.log(lane, t)[-40:],
                    sides=[dict(active=0, mask=[True] * 4 + [False] * 5, mons=[{'hp': 100 - t, 'lane': lane}])
                           for _ in range(2)], residual_pending=False)

    def request(self, lane, t, s):
        side = dict(name=f'p{s + 1}', id=f'p{s + 1}',
                    pokemon=[dict(ident=f'p{s + 1}: {"AB"[s]}0', details=f'{"AB"[s]}0', condition='100/100', active=True)])
        if self.wait.get((lane, t)) == s:
            return '|request|' + json.dumps(dict(wait=True, side=side, rqid=10 + t))
        return '|request|' + json.dumps(dict(active=[dict(moves=[dict(move='Tackle', id='tackle', pp=35, maxpp=35,
                                                                       target='normal', disabled=False)])],
                                             side=side, rqid=10 + t))

    def owning(self, lane, t):
        base = ['|start', '|switch|p1a: A0|A0|100/100', '|switch|p2a: B0|B0|100/100', '|turn|1'] if t < 0 \
            else self.step_lines(lane, t)
        if (lane, t) in self.win_at:base = base + ['|win|p1']
        out = []
        for s in range(2):
            lines = list(base)
            if not self.ended(lane, t) and (lane, t) not in self.drop_request:lines.append(self.request(lane, t, s))
            out.append(lines)
        return out

    def standing(self, lane, t):
        if self.ended(lane, t):
            return {'p1': None, 'p2': None, 'ended': True, 'request_state': '', 'flush_error': None}
        seat = lambda s: {'forceSwitch': None, 'wait': (self.wait.get((lane, t)) == s) != ((lane, t) in self.wrong_standing)}
        return {'p1': seat(0), 'p2': seat(1), 'ended': False, 'request_state': 'move', 'flush_error': None}

    def compare(self, ep, engine, view, snap, vocab, mask, unmapped):
        lane, t = int(view['lane']), snap['turn'] - 2
        return [dict(field='0:0:hp', showdown=1, engine=2)] if (lane, t) in self.mismatch else []


class PreW05FakeEP:
    """The effect-probe call surface before batch W05 (historical case, kept): no ``multihit_attribution``."""
    TAPE_SCHEMA = 'pokezero.test-tape'
    DRAW_BOUNDS = (2, 100, 100, 100, 16, 16, 100, 4, 8, 2, 2, 2)
    EFFECT_BOUNDS = (16, 16, 4, 2, 2)

    @staticmethod
    def lane_view(arrays, lane):
        return {k: v[lane] for k, v in arrays.items()}

    @staticmethod
    def engine_action(text, active):
        return 0


class FakeEP(PreW05FakeEP):
    """The current effect-probe call surface: the pre-W05 one plus batch W05's per-hit ``multihit_attribution``
    (gpu_engine/effect_probe.py), which move_proof._run_scenario calls once per compared lane step."""

    @staticmethod
    def multihit_attribution(audit, lines=None):
        """effect_probe.multihit_attribution's return shape, authored: (uses, problems). Only COUPLED rows that carry
        ``hit`` are read (no row of a bank-less tape carries it, so such an audit gives ([], [])); one use per
        (nonce, side, move); ``executed`` is the highest hit with a damage row; ``sampled`` the ``count`` of a
        multihit_count row; one role twice for one hit is MULTIHIT_DUPLICATE_ROLE. With ``lines``, ``public_hitcount``
        is None (the authored logs print no -hitcount line)."""
        uses, order, problems = {}, [], []
        for e in audit:
            if e.get('kind') != 'COUPLED' or 'hit' not in e:continue
            key = (e.get('nonce'), e.get('side'), e.get('move'))
            if key not in uses:
                uses[key] = dict(roles=set(), rows=[], sampled=None)
                order.append(key)
            use, hit, role = uses[key], e['hit'], e.get('role')
            if (hit, role) in use['roles']:
                problems.append(f'MULTIHIT_DUPLICATE_ROLE: {key[2]} seat {key[1]} hit {hit} {role}')
            use['roles'].add((hit, role))
            use['rows'].append([hit, role, e.get('raw')])
            if role == 'multihit_count':use['sampled'] = e.get('count')
        out = []
        for nonce, side, move in order:
            use = uses[(nonce, side, move)]
            summary = dict(nonce=nonce, side=side, move=move, sampled=use['sampled'],
                           executed=max([h for h, r in use['roles'] if r == 'damage'], default=0), later_stop=None,
                           substitute_hits=[], secondary=[], rows=use['rows'])
            if lines is not None:summary['public_hitcount'] = None
            out.append(summary)
        return out, problems


class FakeEngine:
    def __init__(self, world):
        self.world, self.lanes, self.destiny_bond, self.explicit_genders = world, world.engine_lanes, None, None
        self.inner = SimpleNamespace(jax=FakeJax, table={'leaf': np.arange(3)})

    def _state(self, clock):
        e = self.lanes
        return FState(pending_residual=np.array([(l, clock) in self.world.pending for l in range(e)]),
                      active=np.zeros((e, 2), np.int32), hp=np.full((e, 2, 6), 100 - clock, np.int32),
                      clock=np.full((e,), clock, np.int32), lane=np.arange(e, dtype=np.int32))

    def start_rows(self, rows, initial_ties):
        self.world.calls.append(('start_rows', json.dumps(initial_ties)))
        return self._state(0)

    def start_public_rows(self, rows, initial_ties):
        return self._state(0), FTrackers(seen=np.zeros(self.lanes, np.int32))

    def views(self, state):
        c = int(state.clock[0])
        done = np.array([self.world.ended(l, c - 1) for l in range(self.lanes)])
        return dict(done=done, hp=np.asarray(state.hp), lane=np.asarray(state.lane)), np.ones((self.lanes, 2, 9), bool)

    def advance(self, state, actions, tapes, auxes):
        self.world.calls.append(('advance', json.dumps(tapes, sort_keys=True), json.dumps(actions)))
        return SimpleNamespace(state=self._state(int(state.clock[0]) + 1), invalid_actions=np.zeros(self.lanes, bool),
                               placeholder_moves=np.zeros(self.lanes, np.int32))

    def advance_public(self, pstate, trackers, actions, tapes, auxes):
        nxt = self._state(int(pstate.clock[0]) + 1)
        return SimpleNamespace(step=SimpleNamespace(state=nxt, invalid_actions=np.zeros(self.lanes, bool),
                                                    placeholder_moves=np.zeros(self.lanes, np.int32)),
                               trackers=FTrackers(seen=np.asarray(trackers.seen) + 1))


class FakeDevice:
    def __init__(self, world):
        self.world = world
        def trees_equal(a, b):
            clock = world.state_unequal_clock
            return not (clock is not None and hasattr(a, 'clock') and int(np.asarray(a.clock)[0]) == clock)
        self.dev = SimpleNamespace(trees_equal=trees_equal)
        self.belief_tables, self.catalog, self.narrowing = {'belief': np.zeros(2)}, object(), None
        self.b2 = SimpleNamespace(host=lambda: {'b2': 0})

    def reset(self, owners):
        self.world.calls.append(('reset', json.dumps(owners)))

    def feed(self, deltas):
        self.world.calls.append(('feed', json.dumps(deltas)))

    def compare(self, scenario, record, step, trackers, b2, lane, vocab, channels=None, state=None):
        """Effect_probe.Device.compare's record effects: a refusal sets the status and returns before counting; a
        comparison counts once and keeps a step entry only when it has a difference."""
        self.world.calls.append(('compare', lane, step))
        d = record['device']
        if self.world.b2_refuse_from is not None and step != 'initial' and step >= self.world.b2_refuse_from:
            d.update(status='B2_REFUSED', refusal=dict(kind='WIRE_REFUSED'))
            return
        d['steps_compared'] += 1
        kind = self.world.b2_diff.get((lane, step))
        if kind is not None:
            diff = dict(field='side0:hp_percent', b2=90, device=91)
            d['steps'].append(dict(step=step, diffs=[diff] if kind == 'open' else [],
                                   allowlisted=[dict(diff, reason='authored pinned explanation')] if kind == 'allowed'
                                   else [], numeric=[]))


class FakeBridge:
    schema = pc.BRIDGE_SCHEMA

    def __init__(self, world):
        self.world, self.clock = world, {}

    def ask(self, **command):
        self.world.calls.append(('ask', json.dumps(command, sort_keys=True)))
        cmd, w = command['cmd'], self.world
        if cmd == 'prepare':
            return dict(vocabulary=copy.deepcopy(VOCAB), rows=[[{'r': 0}] * 6] * 2, sets=copy.deepcopy(command['teams']),
                        genders=[[-1] * 6] * 2, bridge=pc.BRIDGE_SCHEMA)
        if cmd == 'start':
            n = command['cases']
            # G6 (move_proof._lane_initial_audits): each battle its own audit list and its own no-op initial entry
            entry = lambda: dict(schema=mp.INITIAL_ENTRY_SCHEMA, tie=0, tie_rows=1, switches=[], handlers=[],
                                 handler_sides=[], first_handler_side=None)
            return dict(snapshots=[w.snapshot(l, -1) for l in range(n)], audit=[], audits=[[] for _ in range(n)],
                        initial_entry=[entry() for _ in range(n)], channels=[[[], []] for _ in range(n)],
                        owning=[w.owning(l, -1) for l in range(n)], standing=[w.standing(l, -1) for l in range(n)],
                        bridge=pc.BRIDGE_SCHEMA)
        results = []
        for lane, live in enumerate(command['live']):
            if not live:
                results.append(None)
                continue
            t = self.clock.get(lane, 0)
            self.clock[lane] = t + 1
            result = dict(snapshot=w.snapshot(lane, t), audit=copy.deepcopy(w.multihit_rows.get((lane, t), [])),
                          error='boom' if (lane, t) in w.error_at else None,
                          ignored=[], channels=[[], []], owning=w.owning(lane, t), standing=w.standing(lane, t),
                          # move_proof._check_switches: the PRE-step choice boundary, a fresh move-only record per lane
                          # and step (the sibling stand-in's form), never derived from the post-step standing requests
                          detector=dict(requests={'p1': {'active': [{}]}, 'p2': {'active': [{}]}}, actions={}, pre={}))
            if (lane, t) in w.drop_owning:result.pop('owning')
            if (lane, t) in w.drop_detector:result.pop('detector')
            results.append(result)
        return dict(results=results, bridge=pc.BRIDGE_SCHEMA)

    def spawn(self):
        return FakeBridge(self.world)

    def close(self):
        pass


def scenario(lanes=3, steps=3, name='s1'):
    case = dict(label='base', entries=[], teams=TEAMS, force={}, script={})
    return dict(name=name, move='tackle', lanes=lanes, steps=steps, lane_cases=[case],
                policy=dict(prefer=[None, None], p_move=[0.0, 0.0], p_switch=[0.0, 0.0]))


def run_with(world, engine, device, capture=None, ep=FakeEP):
    with mock.patch.object(mp, '_compare_full', side_effect=world.compare):
        return mp._run_scenario(ep, engine, FakeBridge(world), dict(vocabulary=copy.deepcopy(VOCAB)),
                                scenario(world.lanes, world.steps), MOVE, [], {}, device, capture=capture)


def run(world, capture=None, device=True):
    return run_with(world, FakeEngine(world), FakeDevice(world) if device else None, capture)


class Events(list):
    def __call__(self, event):
        self.append(event)
        return True

    def of(self, boundary, lane=None):
        return [e for e in self if e['boundary'] == boundary and (lane is None or e['lane'] == lane)]


def _zeros_view(packet):
    view = {name: np.zeros(shape, dtype) for name, (shape, dtype) in pc.FIELDS.items()}
    view['legal_action_mask'][0] = not packet.get('wait')
    return view


class EchoReader:
    """A test reader: its fields are fixed, its consumed input is derived from the lines it was fed."""
    def __init__(self, name, drop_first=False, fields=None):
        self.name, self.identity, self.drop_first, self.fields = name, f'test.{name}', drop_first, fields
        self.fed = {}

    def source_sha256(self):
        return hashlib.sha256(self.identity.encode()).hexdigest()

    def begin(self, lane_key, observer):
        self.fed[(lane_key, observer)] = []

    def feed(self, lane_key, observer, lines):
        lines = list(lines)
        got = self.fed[(lane_key, observer)]
        got.extend(lines[1:] if self.drop_first and not got else lines)

    def view(self, ctx):
        lines = self.fed[(ctx['lane_key'], ctx['observer'])]
        request = [l for l in lines if l.startswith('|request|')][-1]
        packet = pc.parse_request(request, ctx['observer'])
        return dict(fields=self.fields(packet) if self.fields else _zeros_view(packet), blocks={},
                    consumed=dict(own_request_sha256=pc.request_sha256(packet),
                                  owning_prefix_sha256=pc.prefix_sha256(lines),
                                  table_selection_sha256=pc.table_selection_sha256(SELECTION)))


class DeviceEchoReader(EchoReader):
    """The training stand-in: like the production reader it slices one device row from the hook event and reports
    ``bound`` (row, observer, row digests, table digests and tokens, legal mask). Controls: ``row_shift`` encodes
    another row while naming its own (swapped lane); ``stale_state`` keeps encoding the first event's state (swapped
    state); ``tokens`` reports other table and catalog tokens (foreign tables); ``tables`` cycles table digests."""
    def __init__(self, row_shift=0, stale_state=False, tokens=None, tables=None, fields=None):
        super().__init__('training_device', fields=fields)
        self.row_shift, self.stale_state, self.tokens, self.tables = row_shift, stale_state, tokens, tables
        self.first_state, self.views = None, 0

    def view(self, ctx):
        got = super().view(ctx)
        event = ctx['event']
        state = event['state']
        if self.stale_state:
            if self.first_state is None:self.first_state = state
            state = self.first_state
        batch = event['engine_lanes']
        row = (event['lane'] + self.row_shift) % batch
        tokens = self.tokens or {k: event['bindings'][k] for k in ('table_token', 'catalog_token')}
        tables = self.tables[self.views % len(self.tables)] if self.tables else ('d' * 64, 'e' * 64)
        self.views += 1
        got['consumed']['bound'] = dict(
            lane_row=event['lane'], observer=ctx['observer'],
            device_state_sha256=pc.tree_sha256(pc.slice_row(state, row, batch)),
            trackers_sha256=pc.tree_sha256(pc.slice_row(event['trackers'], row, batch)),
            observation_tables_sha256=tables[0], engine_table_sha256=tables[1],
            legal_action_mask=list(MASK), legal_action_mask_sha256=pc.legal_mask_sha256(MASK), **tokens)
        return got


def echo_readers(**overrides):
    readers = {name: EchoReader(name) for name in pc.READERS}
    readers['training_device'] = DeviceEchoReader()
    readers.update(overrides)
    return readers


def full_oracle(ctx):
    packet = ctx['packet']
    view = _zeros_view(packet)
    return dict(fields={name: (value, np.ones(value.shape, bool)) for name, value in view.items()}, blocks={})


def recorder(scenarios, kind='scripted', readers=None, oracle=full_oracle, run_id='t'):
    case = {'scripted': 'v5.scripted_lane', 'random_order': 'v5.random_order_lane'}[kind]
    return pc.Recorder(run_id=run_id, scenarios=scenarios, lane_kinds={s['name']: kind for s in scenarios},
                       case_ids={s['name']: [case] for s in scenarios}, readers=readers or echo_readers(), oracle=oracle,
                       table_selection=SELECTION, contract_version=CONTRACT)


def run_recorded(world, kind='scripted', readers=None, oracle=full_oracle):
    rec = recorder([scenario(world.lanes, world.steps)], kind=kind, readers=readers, oracle=oracle)
    result = run(world, capture=rec)
    rec.finalize()
    return rec, result


def _dump(value):
    return json.dumps(value, sort_keys=True, default=repr)


def _copy_event(event):
    """A deep copy of a hook event that keeps its read-only bindings object (a mappingproxy cannot be deep-copied)."""
    out = copy.deepcopy({k: v for k, v in event.items() if k != 'bindings'})
    out['bindings'] = event['bindings']
    return out


# ---------------------------------------------------------------------------------------------------- the hook

class HookTests(unittest.TestCase):
    def test_capture_is_an_optional_keyword_only_none_default(self):
        p = inspect.signature(mp._run_scenario).parameters['capture']
        self.assertIs(p.kind, inspect.Parameter.KEYWORD_ONLY)
        self.assertIsNone(p.default)

    def test_none_equivalence_result_and_every_call(self):
        """A recording callback and none give the same result and the same engine, device and bridge calls."""
        plain, hooked = World(pending={(0, 1)}, end_at={1: 1}), World(pending={(0, 1)}, end_at={1: 1})
        events = Events()
        self.assertEqual(_dump(run(plain)), _dump(run(hooked, capture=events)))
        self.assertEqual(plain.calls, hooked.calls)
        self.assertTrue(events)

    def test_corrupting_callback_cannot_alter_the_run(self):
        """Negative control: a callback that mutates everything it is given leaves the run byte-identical."""
        attempts = {'bindings_refused': 0}

        def corrupt(event):
            for side in (event.get('simulator') or {}).get('owning') or []:side.append('|corrupt|')
            if event.get('state') is not None:
                event['state'].hp[...] = -7
                event['state'].pending_residual[...] = True
            if event.get('trackers') is not None:event['trackers'].seen[...] = 99
            event['lane_record']['status'] = 'CORRUPT'
            event['lane_record'].setdefault('device', {})['status'] = 'CORRUPT'
            if 'choices' in event:event['choices'][:] = ['switch 9', 'switch 9']
            if 'tape' in event:event['tape']['draws'][0][0] = 1
            if 'actions' in event:event['actions'][:] = [8, 8]
            try:
                event['bindings']['table_token'] = None
            except TypeError:
                attempts['bindings_refused'] += 1
            return True
        plain, hooked = World(pending={(0, 1)}), World(pending={(0, 1)})
        self.assertEqual(_dump(run(plain)), _dump(run(hooked, capture=corrupt)))
        self.assertEqual(plain.calls, hooked.calls)
        self.assertGreater(attempts['bindings_refused'], 0)

    def test_initial_and_resumed_turns(self):
        events = Events()
        run(World(pending={(0, 1)}), capture=events)
        initial = events.of('initial')
        self.assertEqual([e['lane'] for e in initial], [0, 1, 2])
        for e in initial:
            self.assertEqual(e['step'], 'initial')
            self.assertEqual(int(e['state'].clock[e['lane']]), 0)
            self.assertIn('|request|', e['simulator']['owning'][0][-1])
        steps = events.of('step', 0)
        self.assertEqual([e['step'] for e in steps], [0, 1, 2])
        for e in steps:
            # the post-step device public state of this boundary, as a copy of the whole host batch
            self.assertEqual(int(e['state'].clock[0]), e['step'] + 1)
            self.assertEqual(e['state'].hp.shape[0], 4)
        resumed = steps[1]
        self.assertIs(resumed['tape']['resuming'], True)
        self.assertEqual(resumed['tape']['draws'], steps[0]['tape']['draws'])
        other = events.of('step', 1)
        self.assertIs(other[1]['tape']['resuming'], False)
        self.assertNotEqual(other[1]['tape']['draws'], other[0]['tape']['draws'])

    def test_bindings_are_identity_tokens_never_live_objects(self):
        world, events = World(), Events()
        engine, device = FakeEngine(world), FakeDevice(world)
        run_with(world, engine, device, events)
        for event in events:
            b = event['bindings']
            self.assertIsInstance(b, MappingProxyType)
            self.assertEqual(set(b), set(pc.BINDING_KEYS))
            self.assertTrue(all(type(v) is str for v in b.values()))
            for live in (engine.inner.table, device.catalog, device.belief_tables):
                self.assertFalse(any(v is live for v in b.values()))
        b = events[0]['bindings']
        self.assertEqual(b['table_token'], pc.identity_token('table', engine.inner.table))
        self.assertEqual(b['catalog_token'], pc.identity_token('catalog', device.catalog))
        self.assertEqual(b['belief_tables_token'], pc.identity_token('belief_tables', device.belief_tables))
        self.assertEqual(b['vocabulary_sha256'], SELECTION['vocabulary_sha256'])
        # a token names one object: another table of equal content has another token
        self.assertNotEqual(b['table_token'], pc.identity_token('table', {'leaf': np.arange(3)}))

    def test_nested_mutation_through_bindings_cannot_reach_the_run(self):
        """Negative control: a callback that mutates whatever is nested inside every binding value. With live
        table / catalog objects in the bindings (the pre-amendment hook) the engine table is overwritten."""
        def nested(event):
            for value in event['bindings'].values():
                if isinstance(value, dict):
                    for leaf in value.values():
                        if isinstance(leaf, np.ndarray):leaf[...] = -1
                    value['injected'] = True
                elif isinstance(value, np.ndarray):
                    value[...] = -1
                elif hasattr(value, '__dict__') and not isinstance(value, type):
                    value.injected = True
            return True
        plain_world, world = World(pending={(0, 1)}), World(pending={(0, 1)})
        engine, device = FakeEngine(world), FakeDevice(world)
        self.assertEqual(_dump(run(plain_world)), _dump(run_with(world, engine, device, nested)))
        self.assertEqual(plain_world.calls, world.calls)
        self.assertEqual(set(engine.inner.table), {'leaf'})
        self.assertEqual(engine.inner.table['leaf'].tolist(), [0, 1, 2])
        self.assertEqual(set(device.belief_tables), {'belief'})
        self.assertEqual(device.belief_tables['belief'].tolist(), [0.0, 0.0])
        self.assertFalse(hasattr(device.catalog, 'injected'))

    def test_event_schema_and_truncation_count(self):
        events = Events()
        run(World(end_at={1: 1}), capture=events)
        self.assertTrue(all(e['schema'] == pc.EVENT_SCHEMA for e in events))
        for e in events.of('step') + events.of('scenario_end'):
            self.assertIs(type(e['log_tail_truncations']), int)
        self.assertNotIn('log_tail_truncations', events.of('initial')[0])

    def test_terminal_boundary(self):
        events = Events()
        run(World(end_at={1: 1}), capture=events)
        lane1 = [e for e in events if e['lane'] == 1]
        self.assertEqual([(e['boundary'], e['step']) for e in lane1],
                         [('initial', 'initial'), ('step', 0), ('step', 1), ('scenario_end', None)])
        self.assertIs(lane1[2]['live'], False)
        self.assertIsNone(lane1[2]['lane_status'])
        self.assertEqual(lane1[3]['lane_status'], 'EXACT')

    def test_early_comparison_failure_initial_and_later(self):
        events = Events()
        run(World(mismatch={(0, -1), (2, 1)}), capture=events)
        lane0 = [e for e in events if e['lane'] == 0]
        self.assertEqual([e['boundary'] for e in lane0], ['initial', 'scenario_end'])
        self.assertEqual(lane0[0]['lane_status'], 'INITIAL_MISMATCH')
        self.assertIs(lane0[0]['live'], False)
        lane2 = [e for e in events if e['lane'] == 2]
        self.assertEqual([(e['boundary'], e['step']) for e in lane2],
                         [('initial', 'initial'), ('step', 0), ('step', 1), ('scenario_end', None)])
        self.assertEqual(lane2[2]['lane_status'], 'MISMATCH')

    def test_lane_closed_when_not_compared(self):
        events = Events()
        run(World(error_at={(1, 1)}), capture=events)
        closed = events.of('lane_closed')
        self.assertEqual([(e['lane'], e['step'], e['lane_status']) for e in closed], [(1, 1, 'SHOWDOWN_ERROR')])

    def test_a_step_result_without_its_detector_closes_the_lane_before_comparison(self):
        """Negative control: one ordinary live lane's step result lacks its detector record; move_proof refuses that
        lane by name before comparing it, and the other lanes go on being compared."""
        world, events = World(drop_detector={(1, 0)}), Events()
        result = run(world, capture=events)
        closed = events.of('lane_closed')
        self.assertEqual([(e['lane'], e['step'], e['lane_status']) for e in closed], [(1, 0, mp.DRIVER_REFUSED)])
        detail = closed[0]['lane_record']['detail']
        self.assertEqual((detail['step'], detail['code']), (0, 'DETECTOR_MISSING'))
        self.assertEqual([p['code'] for p in detail['problems']], ['DETECTOR_MISSING'])
        # closed before comparison: no step counted, no device comparison and no compared boundary at step 0
        self.assertEqual(closed[0]['lane_record']['steps'], 0)
        self.assertNotIn(('compare', 1, 0), world.calls)
        self.assertEqual(events.of('step', 1), [])
        self.assertEqual([(r['lane'], r['status'], r['detail']['code']) for r in result['not_exact']],
                         [(1, mp.DRIVER_REFUSED, 'DETECTOR_MISSING')])
        # the unaffected lanes go on being compared at every step
        for lane in (0, 2):
            self.assertEqual([e['step'] for e in events.of('step', lane)], [0, 1, 2])
            self.assertEqual([c[2] for c in world.calls if c[0] == 'compare' and c[1] == lane], ['initial', 0, 1, 2])
        self.assertEqual(result['status_counts'], {'EXACT': 2, mp.DRIVER_REFUSED: 1})

    def test_capture_does_not_depend_on_b2_status(self):
        """B2 refuses from step 0: move_proof stops calling device.compare, the capture continues at every step."""
        world, events = World(b2_refuse_from=0), Events()
        run(world, capture=events)
        compares = [c for c in world.calls if c[0] == 'compare']
        self.assertEqual(sorted({c[2] for c in compares}, key=str), [0, 'initial'])
        self.assertEqual(len(events.of('step')), 3 * 3)
        self.assertTrue(all(e['b2_status'] == 'B2_REFUSED' for e in events.of('step') if e['step'] >= 1))

    def test_no_callback_for_padded_lanes(self):
        events = Events()
        run(World(lanes=3, engine_lanes=8), capture=events)
        self.assertEqual({e['lane'] for e in events}, {0, 1, 2})
        self.assertTrue(all(e['engine_lanes'] == 8 and e['lanes'] == 3 for e in events))

    def test_callback_error_fails_the_run(self):
        def boom(event):
            raise KeyError('capture failed')
        with self.assertRaises(KeyError):
            run(World(), capture=boom)

    def test_unacknowledged_callback_fails_the_run(self):
        for value in (None, 1, 'True', False):
            with self.subTest(value=value), self.assertRaisesRegex(RuntimeError, 'did not acknowledge'):
                run(World(), capture=lambda event, v=value: v)

    def test_capture_requires_the_device_leg_and_a_callable(self):
        with self.assertRaisesRegex(ValueError, 'device leg'):
            run(World(), capture=Events(), device=False)
        with self.assertRaisesRegex(TypeError, 'callable'):
            run(World(), capture='not callable')


# ---------------------------------------------------------------------------------------------------- W05 attribution

def _hit_row(hit, role, raw, nonce=7, side=0, move='doublekick'):
    """One per-hit COUPLED audit row in the tagged form chance_hooks.cjs writes on a bank-carrying tape."""
    return dict(kind='COUPLED', role=role, side=side, raw=raw, threshold=None, nonce=nonce, hit=hit, move=move)


TWO_CLEAN_HITS = [_hit_row(1, 'critical', 15), _hit_row(1, 'damage', 0), _hit_row(2, 'critical', 15),
                  _hit_row(2, 'damage', 0)]


class MultihitAttributionTests(unittest.TestCase):
    """Batch W05: move_proof._run_scenario asks the effect probe for each compared step's per-hit attribution; a
    problem closes the lane as UNRESOLVED before comparison, clean uses are carried in the scenario result."""

    def test_the_pre_w05_effect_probe_surface_is_not_enough(self):
        """Historical case: the effect-probe stand-in as it was before W05 has no multihit_attribution, and the run
        stops at the first compared step on that name; the current stand-in completes the same world."""
        world = World(lanes=1, steps=1)
        with self.assertRaisesRegex(AttributeError, 'multihit_attribution'):
            run_with(world, FakeEngine(world), FakeDevice(world), Events(), ep=PreW05FakeEP)
        self.assertEqual(run(World(lanes=1, steps=1), capture=Events())['status_counts'], {'EXACT': 1})

    def test_an_untagged_audit_gives_the_pre_w05_result(self):
        """Without hit-tagged rows (every bank-less tape) there is nothing to attribute: the lanes are compared as
        before and the result has no multihit_attribution key; an untagged COUPLED row is not a use."""
        untagged = dict(kind='COUPLED', role='damage', side=0, raw=0, threshold=None)
        for rows in ({}, {(0, 1): [untagged]}):
            with self.subTest(rows=rows):
                world, events = World(multihit_rows=rows), Events()
                result = run(world, capture=events)
                self.assertNotIn('multihit_attribution', result)
                self.assertEqual(result['status_counts'], {'EXACT': 3})
                self.assertEqual(events.of('lane_closed'), [])
                self.assertEqual([e['step'] for e in events.of('step', 0)], [0, 1, 2])

    def test_an_attribution_problem_closes_the_lane_unresolved(self):
        """Negative control: one hit's damage row twice in lane 1's step 1 audit; the lane is closed UNRESOLVED with
        the named problem before comparison, the other lanes go on being compared."""
        rows = TWO_CLEAN_HITS[:2] + [_hit_row(1, 'damage', 3)]
        world, events = World(multihit_rows={(1, 1): rows}), Events()
        result = run(world, capture=events)
        closed = events.of('lane_closed')
        self.assertEqual([(e['lane'], e['step'], e['lane_status']) for e in closed], [(1, 1, 'UNRESOLVED')])
        detail = closed[0]['lane_record']['detail']
        self.assertEqual(detail['step'], 1)
        self.assertEqual(detail['multihit_attribution'], ['MULTIHIT_DUPLICATE_ROLE: doublekick seat 0 hit 1 damage'])
        # closed before comparison: one step counted, no device comparison and no compared boundary at step 1
        self.assertEqual(closed[0]['lane_record']['steps'], 1)
        self.assertNotIn(('compare', 1, 1), world.calls)
        self.assertEqual([e['step'] for e in events.of('step', 1)], [0])
        self.assertEqual([(r['lane'], r['status']) for r in result['not_exact']], [(1, 'UNRESOLVED')])
        self.assertEqual(result['status_counts'], {'EXACT': 2, 'UNRESOLVED': 1})
        for lane in (0, 2):
            self.assertEqual([e['step'] for e in events.of('step', lane)], [0, 1, 2])
        # the use of the failed step is still listed with its lane and step
        self.assertEqual([(u['lane'], u['step'], u['move']) for u in result['multihit_attribution']],
                         [(1, 1, 'doublekick')])

    def test_a_clean_attribution_is_carried_with_the_capture(self):
        """Two clean hits in lane 0's step 1: the lane stays EXACT and is captured at every step, the step event
        carries the tagged rows as the simulator gave them, and the run's result lists the use by lane and step."""
        world = World(multihit_rows={(0, 1): TWO_CLEAN_HITS})
        rec = recorder([scenario()])
        with mock.patch.object(mp, '_compare_full', side_effect=world.compare):
            out = pc.run_public_capture(FakeEP, FakeEngine(world), FakeBridge(world), dict(vocabulary=copy.deepcopy(VOCAB)),
                                        [scenario()], MOVE, [], {}, FakeDevice(world), rec)
        result = out['results'][0]
        self.assertEqual(result['status_counts'], {'EXACT': 3})
        self.assertEqual(result['multihit_attribution'], [dict(
            lane=0, step=1, nonce=7, side=0, move='doublekick', sampled=None, executed=2, later_stop=None,
            substitute_hits=[], secondary=[], rows=[[1, 'critical', 15], [1, 'damage', 0], [2, 'critical', 15],
                                                    [2, 'damage', 0]], public_hitcount=None)])
        self.assertEqual(out['accounting']['lanes']['t:s1:0']['closed']['reason'], 'STEPS_EXHAUSTED')
        # the same world through a plain recording callback: every boundary of lane 0 is a compared step
        events = Events()
        run(World(multihit_rows={(0, 1): TWO_CLEAN_HITS}), capture=events)
        self.assertEqual(events.of('lane_closed'), [])
        steps = events.of('step', 0)
        self.assertEqual([e['step'] for e in steps], [0, 1, 2])
        self.assertEqual(steps[1]['simulator']['audit'], TWO_CLEAN_HITS)
        self.assertEqual(steps[0]['simulator']['audit'], [])
        self.assertEqual(events.of('scenario_end', 0)[0]['lane_status'], 'EXACT')


# ---------------------------------------------------------------------------------------------------- the recorder

class RecorderTests(unittest.TestCase):
    def test_every_boundary_is_accounted_for_both_observers(self):
        rec, _ = run_recorded(World(end_at={1: 1}, mismatch={(2, 1)}))
        kinds = rec.summary['entry_kinds']
        # lane 0: initial + 3 steps = 4 views per observer; lane 1: initial + step 0 views, step 1 terminal;
        # lane 2: initial + step 0 views, step 1 refused (state diverged)
        self.assertEqual(kinds, {'VIEW': 2 * (4 + 2 + 2), 'TERMINAL': 2, 'REFUSED': 2})
        self.assertEqual(rec.summary['refusal_codes'], {'LANE_STATE_DIVERGED:MISMATCH': 2})
        lanes = rec.summary['lanes']
        self.assertEqual(lanes['t:s1:0']['closed']['reason'], 'STEPS_EXHAUSTED')
        self.assertEqual(lanes['t:s1:1']['closed'], dict(reason='TERMINAL', step=1))
        self.assertEqual(lanes['t:s1:2']['closed'], dict(reason='LANE_STATE_DIVERGED:MISMATCH', step=1))
        self.assertEqual(lanes['t:s1:2']['steps_not_run'], 1)
        self.assertIs(lanes['t:s1:2']['truncated'], True)
        self.assertIs(lanes['t:s1:0']['truncated'], False)
        self.assertEqual(lanes['t:s1:0']['audit_executed_moves'], [['Tackle'], ['Tackle']])
        self.assertTrue(rec.summary['numerical_evidence'].startswith('REFUSED'))

    def test_view_metadata_binds_each_reader_input(self):
        rec, _ = run_recorded(World())
        for view in rec.views:
            m = view['metadata']
            key = pc.comparison_key(contract_version=m['contract_version'], observer_side=m['owner_side'],
                                    own_request_sha256=m['own_request_sha256'],
                                    owning_prefix_sha256=m['owning_prefix_sha256'],
                                    table_selection_sha256=m['table_selection_sha256'])
            self.assertEqual(set(m['reader_input_keys']), set(pc.READERS))
            self.assertTrue(all(v == key for v in m['reader_input_keys'].values()))
            self.assertEqual(m['case_ids'], ['v5.scripted_lane'])

    def test_a_reader_fed_other_lines_gets_another_key(self):
        """Negative control: a reader that missed one owning line names an input key that is not the step's."""
        rec, _ = run_recorded(World(), readers=echo_readers(live_python=EchoReader('live_python', drop_first=True)))
        for view in rec.views:
            keys = view['metadata']['reader_input_keys']
            self.assertEqual(keys['training_device'], keys['wire_fold'])
            self.assertNotEqual(keys['live_python'], keys['wire_fold'])

    def test_wait_boundary_is_recorded_not_viewed(self):
        world = World(wait={(2, 0): 1})
        rec, _ = run_recorded(world)
        waits = [e for e in rec.entries if e['kind'] == 'WAIT']
        self.assertEqual([(e['lane_key'], e['step'], e['observer']) for e in waits], [('t:s1:2', 0, 1)])
        self.assertIn('"wait": true', waits[0]['request_lines'][-1])
        self.assertFalse(any(v['metadata']['step_id'] == 't:s1:2:0:1' for v in rec.views))
        self.assertEqual(waits[0]['device']['status'], 'EXACT')            # a WAIT boundary is still accounted

    def test_wait_disagreeing_with_the_standing_request_fails(self):
        with self.assertRaises(pc.ProofCaptureRefusal) as caught:
            run_recorded(World(wait={(2, 0): 1}, wrong_standing={(2, 0)}))
        self.assertEqual(caught.exception.code, 'REQUEST_STANDING_DISAGREES')

    def test_initial_failure_is_refused_by_name(self):
        rec, _ = run_recorded(World(mismatch={(0, -1)}))
        codes = [e['code'] for e in rec.entries if e['lane_key'] == 't:s1:0']
        self.assertEqual(codes, ['LANE_NOT_LIVE_AT_INITIAL:INITIAL_MISMATCH'] * 2)
        self.assertEqual(rec.summary['lanes']['t:s1:0']['steps_not_run'], 3)

    def test_lane_closed_is_refused_by_name(self):
        rec, _ = run_recorded(World(error_at={(1, 1)}))
        self.assertEqual(rec.summary['refusal_codes'], {'LANE_CLOSED:SHOWDOWN_ERROR': 2})
        # the closed step's raw owning lines are kept (raw stream and digest), and fed to no reader
        closed = [e for e in rec.entries if e.get('code') == 'LANE_CLOSED:SHOWDOWN_ERROR']
        raw = World().owning(1, 1)[0]
        self.assertEqual(closed[0]['streams']['raw_delta_sha256'], pc.prefix_sha256(raw))
        self.assertIsNone(closed[0]['streams']['adapted_delta_sha256'])
        self.assertEqual(rec.lanes[('s1', 1)]['raw'][0][-len(raw):], raw)
        self.assertIn('|-damage|p1a: A0|80/100', raw)
        self.assertNotIn('|-damage|p1a: A0|80/100', rec.readers['wire_fold'].fed[('t:s1:1', 0)])

    def test_capture_continues_after_b2_refuses(self):
        rec, _ = run_recorded(World(b2_refuse_from=0))
        self.assertEqual(rec.summary['entry_kinds'], {'VIEW': 3 * 2 * 4})

    def test_lost_owning_stream_fails_the_run(self):
        with self.assertRaises(pc.ProofCaptureRefusal) as caught:
            run_recorded(World(drop_owning={(0, 1)}))
        self.assertEqual(caught.exception.code, 'OWNING_STREAM_MISSING')

    def test_lost_request_fails_the_run(self):
        with self.assertRaises(pc.ProofCaptureRefusal) as caught:
            run_recorded(World(drop_request={(1, 0)}))
        self.assertEqual(caught.exception.code, 'REQUEST_MISSING')

    def test_lost_boundaries_and_ends_fail(self):
        world = World()
        events = Events()
        run(world, capture=events)
        rec = recorder([scenario()])
        rec(_copy_event(events.of('initial', 0)[0]))
        with self.assertRaises(pc.ProofCaptureRefusal) as caught:
            rec(_copy_event(events.of('step', 0)[1]))           # step 1 before step 0
        self.assertEqual(caught.exception.code, 'LOST_BOUNDARY')
        rec = recorder([scenario()])
        for e in events.of('initial'):rec(_copy_event(e))
        with self.assertRaises(pc.ProofCaptureRefusal) as caught:
            rec.finalize()
        self.assertEqual(caught.exception.code, 'LOST_SCENARIO_END')
        rec = recorder([scenario()])
        for e in events:
            if e['lane'] == 0:rec(_copy_event(e))                # lane 0 complete, lanes 1 and 2 never opened
        with self.assertRaises(pc.ProofCaptureRefusal) as caught:
            rec.finalize()
        self.assertEqual(caught.exception.code, 'LOST_LANE')

    def test_foreign_vocabulary_is_refused(self):
        events = Events()
        run(World(), capture=events)
        event = copy.deepcopy({k: v for k, v in events[0].items() if k != 'bindings'})
        event['bindings'] = dict(events[0]['bindings'], vocabulary_sha256='0' * 64)
        with self.assertRaises(pc.ProofCaptureRefusal) as caught:
            recorder([scenario()])(event)
        self.assertEqual(caught.exception.code, 'TABLE_SELECTION_MISMATCH')

    def test_a_live_object_in_the_bindings_is_refused(self):
        """Negative control: an event whose bindings carry a live table (the pre-amendment shape) is refused."""
        events = Events()
        run(World(), capture=events)
        for bindings in (dict(events[0]['bindings'], table_token={'leaf': np.arange(3)}),
                         dict(table={'leaf': np.arange(3)}, belief_tables={}, catalog=object(),
                              vocabulary_sha256=SELECTION['vocabulary_sha256'])):
            event = copy.deepcopy({k: v for k, v in events[0].items() if k != 'bindings'})
            event['bindings'] = bindings
            with self.subTest(keys=sorted(bindings)), self.assertRaises(pc.ProofCaptureRefusal) as caught:
                recorder([scenario()])(event)
            self.assertEqual(caught.exception.code, 'BINDINGS_NOT_IMMUTABLE')

    def test_random_order_views_need_a_mover(self):
        rec, _ = run_recorded(World(), kind='random_order')
        refused = [e for e in rec.entries if e['kind'] == 'REFUSED']
        self.assertEqual({e['code'] for e in refused}, {'RANDOM_ORDER_BOUNDARY_WITHOUT_MOVER'})
        self.assertEqual({e['step'] for e in refused}, {'initial'})
        movers = {v['metadata']['first_mover'] for v in rec.views}
        self.assertEqual(movers, {0, 1})                   # lanes of one step group differ in move order

    def test_reader_and_oracle_errors_are_recorded_refusals(self):
        class Broken(EchoReader):
            def view(self, ctx):
                raise ValueError('reader broke')
        def bad_oracle(ctx):
            raise pc.ReaderRefusal('ORACLE_TEST', 'oracle refused')
        rec, _ = run_recorded(World(lanes=1, steps=1), readers=echo_readers(wire_fold=Broken('wire_fold')),
                              oracle=bad_oracle)
        for view in rec.views:
            self.assertEqual(view['readers']['wire_fold'], {'refusal': 'ValueError: reader broke'})
            self.assertIsNone(view['oracle'])
        self.assertTrue(all(e['oracle_refusal'] == 'ORACLE_TEST: oracle refused' for e in rec.entries if e['kind'] == 'VIEW'))

    def test_oracle_never_receives_the_snapshot(self):
        seen = []
        def spy(ctx):
            seen.append(set(ctx))
            return full_oracle(ctx)
        run_recorded(World(lanes=1, steps=1), oracle=spy)
        self.assertTrue(seen)
        for keys in seen:
            self.assertEqual(keys, {'step_id', 'observer', 'request_line', 'packet', 'owning_lines', 'declaration',
                                    'table_selection', 'case_ids'})

    def test_hidden_state_digest_ignores_the_log_and_sees_hidden_fields(self):
        w = World()
        a, b = w.snapshot(0, 0), w.snapshot(0, 0)
        b['log_tail'] = ['|different|']
        self.assertEqual(pc.hidden_state_sha256(a), pc.hidden_state_sha256(b))
        b['sides'][1]['mons'][0]['hp'] = 1
        self.assertNotEqual(pc.hidden_state_sha256(a), pc.hidden_state_sha256(b))


# ---------------------------------------------------------------------------------------------------- review #11

class DeviceBoundaryTests(unittest.TestCase):
    """The per-boundary device status (five-step rule), joint across observers, never copied or inherited."""

    def device_at(self, rec, lane, step):
        entries = [e for e in rec.entries if e['lane_key'] == f't:s1:{lane}' and e['step'] == step]
        self.assertEqual(sorted(e['observer'] for e in entries), [0, 1])
        self.assertEqual(entries[0]['device'], entries[1]['device'])     # B2 is joint: one record, both observers
        return entries[0]['device'], entries

    def test_each_boundary_carries_its_own_status(self):
        rec, _ = run_recorded(World(lanes=1, steps=4, b2_refuse_from=2))
        statuses = [self.device_at(rec, 0, s)[0]['status'] for s in ('initial', 0, 1, 2, 3)]
        self.assertEqual(statuses, ['EXACT', 'EXACT', 'EXACT', 'B2_REFUSED', 'NOT_COMPARED'])
        # the lane's final status is B2_REFUSED; the earlier boundaries are not copied from it
        self.assertEqual(rec.summary['lanes']['t:s1:0']['final_b2_status'], 'B2_REFUSED')
        exact = self.device_at(rec, 0, 1)[0]
        self.assertEqual((exact['compared'], exact['b2_steps_compared_delta'], exact['refusal']), (True, 1, None))
        refused = self.device_at(rec, 0, 2)[0]
        self.assertIs(refused['refused_at_this_boundary'], True)
        self.assertEqual(refused['refusal'], {'kind': 'WIRE_REFUSED'})
        self.assertEqual(refused['b2_steps_compared_delta'], 0)
        later, entries = self.device_at(rec, 0, 3)
        self.assertEqual(later['not_compared_reason'], 'B2_STOPPED_AT_EARLIER_BOUNDARY:B2_REFUSED')
        self.assertIsNone(later['refusal'])
        self.assertIs(later['compared'], False)
        # the observers' reader fields stay separate
        self.assertNotEqual(entries[0]['comparison_key'], entries[1]['comparison_key'])

    def test_open_and_allowlisted_differences(self):
        rec, _ = run_recorded(World(lanes=1, steps=2, b2_diff={(0, 0): 'allowed', (0, 1): 'open'}))
        allowed = self.device_at(rec, 0, 0)[0]
        self.assertEqual(allowed['status'], 'EXACT')
        self.assertIs(allowed['allowed_differences'], True)
        self.assertEqual(allowed['discrepancies'], [])
        self.assertEqual([a['reason'] for a in allowed['allowlisted']], ['authored pinned explanation'])
        self.assertEqual(allowed['allowlisted_review'], pc.ALLOWLIST_REVIEW_NOTE)
        mismatch = self.device_at(rec, 0, 1)[0]
        self.assertEqual(mismatch['status'], 'MISMATCH')
        self.assertEqual(mismatch['discrepancies'], [dict(field='side0:hp_percent', b2=90, device=91)])
        self.assertEqual(self.device_at(rec, 0, 'initial')[0]['allowlisted'], [])

    def test_state_divergence_is_first_and_persists(self):
        rec, _ = run_recorded(World(lanes=1, steps=3, state_unequal_clock=2))
        statuses = [self.device_at(rec, 0, s)[0]['status'] for s in ('initial', 0, 1, 2)]
        self.assertEqual(statuses, ['EXACT', 'EXACT', 'STATE_DIVERGED', 'STATE_DIVERGED'])
        diverged = self.device_at(rec, 0, 1)[0]
        self.assertIs(diverged['compared'], True)                         # the comparison happened; it is still not EXACT
        after = self.device_at(rec, 0, 2)[0]
        self.assertEqual((after['state_equal'], after['state_equal_since_start']), (True, False))

    def test_an_unperformed_comparison_is_never_exact(self):
        rec, _ = run_recorded(World(lanes=2, steps=2, error_at={(1, 1)}, mismatch={(0, -1)}))
        initial = self.device_at(rec, 0, 'initial')[0]
        self.assertEqual((initial['status'], initial['not_compared_reason']),
                         ('NOT_COMPARED', 'LANE_NOT_LIVE_AT_INITIAL:INITIAL_MISMATCH'))
        closed = self.device_at(rec, 1, 1)[0]
        self.assertEqual((closed['status'], closed['not_compared_reason']),
                         ('NOT_COMPARED', 'LANE_CLOSED:SHOWDOWN_ERROR'))
        self.assertTrue(all(e['device']['compared'] for e in rec.entries if e['device']['status'] == 'EXACT'))
        self.assertEqual(set(rec.summary['device_boundary_statuses']), {'EXACT', 'NOT_COMPARED'})

    def test_an_inconsistent_device_ledger_fails(self):
        events = Events()
        run(World(lanes=1, steps=2), capture=events)
        for change, code in ((lambda d: d.update(steps_compared=d['steps_compared'] + 5), 'DEVICE_LEDGER_INCONSISTENT'),
                             (lambda d: d.update(status='EXACT'), 'DEVICE_LEDGER_INCONSISTENT'),
                             (lambda d: d['steps'].append(dict(step=7, diffs=[], allowlisted=[], numeric=[])),
                              'DEVICE_LEDGER_INCONSISTENT'),
                             (lambda d: d.clear(), 'DEVICE_RECORD_MISSING')):
            rec = recorder([scenario(1, 2)])
            rec(_copy_event(events.of('initial', 0)[0]))
            bad = _copy_event(events.of('step', 0)[0])
            change(bad['lane_record']['device'])
            with self.subTest(code=code), self.assertRaises(pc.ProofCaptureRefusal) as caught:
                rec(bad)
            self.assertEqual(caught.exception.code, code)


# ---------------------------------------------------------------------------------------------------- scenario end

class ScenarioEndTests(unittest.TestCase):
    def events(self, world):
        events = Events()
        run(world, capture=events)
        return events

    def test_early_exhaustion_is_refused(self):
        """Negative control: the boundary just before scenario end is lost; the open lane is not STEPS_EXHAUSTED."""
        events = self.events(World(lanes=1, steps=3))
        rec = recorder([scenario(1, 3)])
        for e in events:
            if e['boundary'] == 'step' and e['step'] == 2:continue
            if e['boundary'] == 'scenario_end':
                with self.assertRaises(pc.ProofCaptureRefusal) as caught:
                    rec(_copy_event(e))
                self.assertEqual(caught.exception.code, 'EARLY_EXHAUSTION')
            else:
                rec(_copy_event(e))

    def test_every_planned_boundary_exhausts(self):
        rec = recorder([scenario(1, 3)])
        for e in self.events(World(lanes=1, steps=3)):rec(_copy_event(e))
        lane = rec.finalize()['lanes']['t:s1:0']
        self.assertEqual(lane['closed'], dict(reason='STEPS_EXHAUSTED', step=2))
        self.assertEqual((lane['steps_not_run'], lane['truncated'], lane['compared_steps']), (0, False, 3))

    def test_scenario_end_disagreeing_with_the_closure_fails(self):
        events = self.events(World(lanes=1, steps=2))
        for change, code in ((lambda e: e.update(lane_status='MISMATCH'), 'SCENARIO_END_DISAGREES'),
                             (lambda e: e['lane_record'].update(steps=1), 'LOST_BOUNDARY')):
            rec = recorder([scenario(1, 2)])
            for e in events[:-1]:rec(_copy_event(e))
            end = _copy_event(events[-1])
            change(end)
            with self.subTest(code=code), self.assertRaises(pc.ProofCaptureRefusal) as caught:
                rec(end)
            self.assertEqual(caught.exception.code, code)

    def test_deferred_and_truncation_are_kept(self):
        events = self.events(World(lanes=1, steps=2))
        rec = recorder([scenario(1, 2)])
        for e in events[:-1]:rec(_copy_event(e))
        end = _copy_event(events[-1])
        end.update(lane_status='DEFERRED:CC-FAINT', log_tail_truncations=2)
        end['lane_record']['deferred'] = dict(cls='CC-FAINT', step=1, diffs=[{'field': '0:0:hp'}], showdown_lines=['|x'])
        rec(end)
        lane = rec.finalize()['lanes']['t:s1:0']
        self.assertEqual(lane['final_status'], 'DEFERRED:CC-FAINT')
        self.assertEqual(lane['deferred'], dict(cls='CC-FAINT', step=1, diffs=[{'field': '0:0:hp'}]))
        self.assertEqual(lane['log_tail_truncations'], 2)

    def test_terminal_needs_the_simulator_witness(self):
        """A lane the hook marks ended at a boundary the simulator does not show as ended is a failed closure."""
        events = self.events(World(lanes=1, steps=2))
        rec = recorder([scenario(1, 2)])
        rec(_copy_event(events.of('initial', 0)[0]))
        step = _copy_event(events.of('step', 0)[0])
        step['live'] = False
        rec(step)
        end = _copy_event(events.of('scenario_end', 0)[0])
        end['lane_record']['steps'] = 1
        rec(end)
        lane = rec.finalize()['lanes']['t:s1:0']
        self.assertEqual(lane['closed'], dict(reason='LANE_ENDED_WITHOUT_SIMULATOR_TERMINAL', step=0))
        self.assertEqual((lane['steps_not_run'], lane['truncated']), (1, True))


# ---------------------------------------------------------------------------------------------------- training identity

class TrainingIdentityTests(unittest.TestCase):
    def training_refusals(self, rec):
        return [e['reader_refusals'].get('training_device') for e in rec.entries if e['kind'] == 'VIEW']

    def test_each_view_binds_its_own_device_row(self):
        rec, _ = run_recorded(World(lanes=2, steps=1))
        views = [e for e in rec.entries if e['kind'] == 'VIEW']
        self.assertTrue(views and all(r is None for r in self.training_refusals(rec)))
        for e in views:
            bound = e['training_input']
            self.assertEqual((bound['lane_row'], bound['observer']), (int(e['lane_key'][-1]), e['observer']))
            self.assertEqual(bound['legal_action_mask'], MASK)
        by_step = {}
        for e in views:by_step.setdefault((e['step'], e['observer']), {})[e['lane_key']] = e['training_input']
        for rows in by_step.values():
            self.assertNotEqual(rows['t:s1:0']['device_state_sha256'], rows['t:s1:1']['device_state_sha256'])
        a = [e['training_input']['device_state_sha256'] for e in views if e['step'] == 0 and e['lane_key'] == 't:s1:0']
        self.assertEqual(len(set(a)), 1)                                  # both observers read the same row

    def test_swapped_lane_is_refused(self):
        rec, _ = run_recorded(World(lanes=2, steps=1), readers=echo_readers(training_device=DeviceEchoReader(row_shift=1)))
        refusals = self.training_refusals(rec)
        self.assertTrue(refusals and all(r.startswith('TRAINING_INPUT_IDENTITY') for r in refusals))
        self.assertTrue(all(e['training_input'] is None for e in rec.entries if e['kind'] == 'VIEW'))
        for view in rec.views:
            keys = view['metadata']['reader_input_keys']
            self.assertNotEqual(keys['training_device'], keys['wire_fold'])

    def test_swapped_state_is_refused(self):
        rec, _ = run_recorded(World(lanes=1, steps=2), readers=echo_readers(training_device=DeviceEchoReader(stale_state=True)))
        by_step = {e['step']: e['reader_refusals'].get('training_device') for e in rec.entries if e['kind'] == 'VIEW'}
        self.assertIsNone(by_step['initial'])
        self.assertTrue(by_step[0].startswith('TRAINING_INPUT_IDENTITY') and by_step[1].startswith('TRAINING_INPUT_IDENTITY'))

    def test_foreign_table_tokens_are_refused(self):
        tokens = dict(table_token=pc.identity_token('table', {'leaf': np.arange(3)}),
                      catalog_token=pc.identity_token('catalog', object()))
        rec, _ = run_recorded(World(lanes=1, steps=1), readers=echo_readers(training_device=DeviceEchoReader(tokens=tokens)))
        refusals = self.training_refusals(rec)
        self.assertTrue(refusals and all('table_token' in r and 'catalog_token' in r for r in refusals))

    def test_training_tables_may_not_change_within_a_run(self):
        reader = DeviceEchoReader(tables=[('d' * 64, 'e' * 64), ('f' * 64, 'e' * 64)])
        rec, _ = run_recorded(World(lanes=1, steps=1), readers=echo_readers(training_device=reader))
        refusals = self.training_refusals(rec)
        self.assertIsNone(refusals[0])
        self.assertTrue(refusals[1].startswith('TRAINING_TABLES_CHANGED'))

    def test_an_unbound_training_reader_is_refused(self):
        rec, _ = run_recorded(World(lanes=1, steps=1), readers=echo_readers(training_device=EchoReader('training_device')))
        self.assertTrue(all(r.startswith('TRAINING_INPUT_UNBOUND') for r in self.training_refusals(rec)))

    def production_reader(self, engine_table, catalog, observation_tables, calls):
        reader = pc.TrainingDeviceReader.__new__(pc.TrainingDeviceReader)
        reader._bind(engine_table=engine_table, observation_tables=observation_tables, catalog=catalog,
                     table_selection=SELECTION)

        def observe(state, trackers, side):                               # stands in for the jitted encode
            calls.append((state, trackers, side))
            fields = {n: np.zeros((1,) + shape, dtype) for n, (shape, dtype) in pc.FIELDS.items()}
            return SimpleNamespace(error=np.zeros(1, np.int32), **fields), np.array([MASK])
        reader._observe = observe
        return reader

    def test_production_training_reader_binds_its_row_and_refuses_foreign_tables(self):
        world, events = World(lanes=2, steps=1), Events()
        engine, device = FakeEngine(world), FakeDevice(world)
        device.catalog = SimpleNamespace(name='authored catalog')
        run_with(world, engine, device, events)
        tables, calls = dict(species=np.arange(4, dtype=np.int32)), []
        reader = self.production_reader(engine.inner.table, device.catalog, tables, calls)
        event = events.of('step', 1)[0]
        ctx = dict(event=event, observer=1, own_request_sha256='a' * 64, owning_prefix_sha256='b' * 64)
        bound = reader.view(ctx)['consumed']['bound']
        self.assertEqual((bound['lane_row'], bound['observer']), (1, 1))
        self.assertEqual(int(np.asarray(calls[0][0].lane)[0]), 1)       # it encoded row 1
        self.assertEqual(bound['device_state_sha256'],
                         pc.tree_sha256(pc.slice_row(event['state'], 1, event['engine_lanes'])))
        self.assertEqual(bound['observation_tables_sha256'], pc.tree_sha256(tables))
        self.assertEqual(bound['engine_table_sha256'], pc.tree_sha256(engine.inner.table))
        self.assertEqual(bound['legal_action_mask'], MASK)
        self.assertEqual(bound['table_token'], event['bindings']['table_token'])
        # foreign tables: a reader bound to another table of equal content refuses
        other = self.production_reader({'leaf': np.arange(3)}, device.catalog, tables, [])
        with self.assertRaises(pc.ReaderRefusal) as caught:
            other.view(ctx)
        self.assertEqual(caught.exception.code, 'FOREIGN_TABLES')
        # and the recorder accepts the production reader's bound input
        rec = recorder([scenario(2, 1)], readers=echo_readers(training_device=reader))
        for e in events:rec(_copy_event(e))
        rec.finalize()
        self.assertTrue(all(r is None for r in self.training_refusals(rec)))

    def test_a_table_without_byte_identity_is_refused(self):
        reader = pc.TrainingDeviceReader.__new__(pc.TrainingDeviceReader)
        with self.assertRaises(pc.ProofCaptureRefusal) as caught:
            reader._bind(engine_table={'leaf': np.arange(3)}, observation_tables=dict(x=object()), catalog=object(),
                         table_selection=SELECTION)
        self.assertEqual(caught.exception.code, 'TABLE_DIGEST')


# ---------------------------------------------------------------------------------------------------- raw streams

class NoisyWorld(World):
    """The format lines of a real probe owning stream plus every declared normalisation class."""
    def owning(self, lane, t):
        out = super().owning(lane, t)
        if t < 0:
            head = ['|gametype|singles', '|gen|3', '|tier|[Gen 3] Custom Game', '|raw|<div>rules</div>', '|debug|x',
                    epd.EV_LIMIT_WARNING]
            return [head + side for side in out]
        if t == 0:return [['|-nothing'] + side for side in out]
        return out


class StreamTests(unittest.TestCase):
    def test_raw_streams_and_declared_omissions_are_kept(self):
        world = NoisyWorld(lanes=1, steps=2, end_at={0: 1})
        events = Events()
        run(world, capture=events)
        rec = recorder([scenario(1, 2)])
        for e in events:rec(_copy_event(e))
        rec.finalize()
        entries = [e for e in rec.entries if e['observer'] == 0]
        omitted = {e['step']: sorted({o['cls'] for o in e['streams']['omitted']}) for e in entries}
        self.assertEqual(omitted, {'initial': ['DEBUG_LINE', 'EV_LIMIT_WARNING', 'RAW_INFOBOX', 'TIER_HEADER'],
                                   0: ['NOTHING_MESSAGE'], 1: ['BATTLE_END']})
        raw = [line for e in events if e['boundary'] in ('initial', 'step') for line in e['simulator']['owning'][0]]
        last = entries[-1]['streams']
        self.assertEqual(last['raw_prefix_sha256'], pc.prefix_sha256(raw))
        self.assertEqual(last['adapted_prefix_sha256'], pc.prefix_sha256(epd.wire_lines(raw)))
        self.assertEqual(last['raw_delta'][1], len(raw))
        fed = rec.readers['wire_fold'].fed[('t:s1:0', 0)]
        self.assertEqual(fed, epd.wire_lines(raw))                       # the readers get the normalised lines only
        self.assertIn('|tier|[Gen 3] Random Battle', fed)
        with tempfile.TemporaryDirectory() as folder:
            out = pc.write_capture(rec, folder)
            streams_bytes = (Path(folder) / 'streams.json').read_bytes()
            ledger = json.loads((Path(folder) / 'ledger.json').read_text())
        streams = json.loads(streams_bytes)
        self.assertEqual(streams['lanes']['t:s1:0'][0]['raw'], raw)
        self.assertEqual(streams['lanes']['t:s1:0'][0]['raw_sha256'], pc.prefix_sha256(raw))
        self.assertEqual(hashlib.sha256(streams_bytes).hexdigest(), out['streams_sha256'])
        self.assertEqual(ledger['streams_sha256'], out['streams_sha256'])
        self.assertEqual([n['cls'] for n in ledger['normalisation']], list(pc.NORMALISATION_CLASSES))

    def test_a_battle_end_line_at_a_live_boundary_fails(self):
        with self.assertRaises(pc.ProofCaptureRefusal) as caught:
            run_recorded(World(lanes=1, steps=2, win_at={(0, 0)}))
        self.assertEqual(caught.exception.code, 'NORMALISATION_DROPPED_MODEL_EVENT')

    def test_an_undeclared_adaptation_fails(self):
        real = pc.adapt_owning
        def dropping(lines):
            return tuple(l for l in real(lines) if not l.startswith('|turn|'))
        with mock.patch.object(pc, 'adapt_owning', side_effect=dropping):
            with self.assertRaises(pc.ProofCaptureRefusal) as caught:
                run_recorded(World(lanes=1, steps=1))
        self.assertEqual(caught.exception.code, 'NORMALISATION_UNDECLARED')

    def test_every_declared_class_is_what_wire_lines_changes(self):
        samples = {'DEBUG_LINE': '|debug|x', 'RAW_INFOBOX': '|raw|<b>x</b>', 'NOTHING_MESSAGE': '|-nothing',
                   'EV_LIMIT_WARNING': epd.EV_LIMIT_WARNING, 'BATTLE_END': '|win|p1', 'TIER_HEADER': '|tier|x'}
        self.assertEqual(set(samples), set(pc.NORMALISATION_CLASSES))
        self.assertEqual(pc.normalisation_class('|tie'), 'BATTLE_END')
        for cls, line in samples.items():
            self.assertEqual(pc.normalisation_class(line), cls)
            self.assertEqual(epd.wire_lines([line]), [epd.TIER_LINE] if cls == 'TIER_HEADER' else [])
        for line in ('|move|p1a: A0|Tackle|p2a: B0', '|turn|2', '|', '|request|{}', '|-damage|p2a: B0|50/100'):
            self.assertIsNone(pc.normalisation_class(line))
            self.assertEqual(epd.wire_lines([line]), [line])
        for spec in pc.NORMALISATION:
            self.assertTrue(spec['why'] and spec['readers'] and spec['action'] in ('omit', 'rewrite'))


# ---------------------------------------------------------------------------------------------------- review #12, audit

class StepIdentityTests(unittest.TestCase):
    def test_raw_step_and_capture_indices_are_kept(self):
        rec, _ = run_recorded(World(lanes=2, steps=2))
        self.assertEqual([e['entry_index'] for e in rec.entries], list(range(len(rec.entries))))
        indices = [e['capture_event_index'] for e in rec.entries]
        self.assertEqual(indices, sorted(indices))
        for e in rec.entries:
            self.assertEqual(e['boundary_kind'], 'initial' if e['step'] == 'initial' else 'step')
            self.assertEqual(e['boundary_ordinal'], 0 if e['step'] == 'initial' else e['step'] + 1)
            self.assertEqual(e['step_id'], f"{e['lane_key']}:{e['step']}:{e['observer']}")
        lane0 = [e for e in rec.entries if e['lane_key'] == 't:s1:0' and e['observer'] == 0]
        self.assertEqual([e['lane_event_index'] for e in lane0], [0, 1, 2])
        pairs = {}
        for e in rec.entries:pairs.setdefault((e['lane_key'], e['step']), set()).add(e['capture_event_index'])
        self.assertTrue(all(len(v) == 1 for v in pairs.values()))         # both observers: one hook event
        self.assertEqual(rec.summary['events'], 2 * (1 + 2 + 1))
        self.assertIsInstance(rec.summary['lanes']['t:s1:0']['scenario_end_capture_event_index'], int)

    def test_branch_witnesses_are_labelled_audit_data(self):
        rec, _ = run_recorded(World(lanes=1, steps=1))
        self.assertTrue(all('witnesses' not in e and 'audit_branch_witnesses' in e for e in rec.entries))
        step = [e for e in rec.entries if e['step'] == 0][0]
        self.assertEqual([u['move'] for u in step['audit_branch_witnesses']], ['Tackle', 'Tackle'])
        self.assertEqual(rec.summary['audit_witness_note'], pc.AUDIT_WITNESS_NOTE)
        self.assertNotIn('executed_moves', rec.summary['lanes']['t:s1:0'])


# ---------------------------------------------------------------------------------------------------- pieces

class PieceTests(unittest.TestCase):
    def test_branch_witnesses(self):
        fresh = ['|move|p2a: B0|Quick Attack|p1a: A0', '|-activate|p1a: A0|move: Protect', '|',
                 '|move|p1a: A0|Thunder Wave|p2a: B0', '|-miss|p1a: A0|p2a: B0', '|',
                 '|move|p1a: A0|Tackle|p2a: B0', '|-activate|p2a: B0|Substitute|[damage]', '|-crit|p2a: B0', '|turn|3']
        uses = pc.branch_witnesses(fresh)
        self.assertEqual([(u['user_side'], u['move']) for u in uses], [(1, 'Quick Attack'), (0, 'Thunder Wave'), (0, 'Tackle')])
        self.assertEqual([(u['protected'], u['missed'], u['substitute'], u['crit']) for u in uses],
                         [(True, False, False, False), (False, True, False, False), (False, False, True, True)])
        self.assertEqual(pc.first_mover(uses), 1)
        self.assertIsNone(pc.first_mover(pc.branch_witnesses(['|turn|2'])))

    def test_bridge_reply_checks(self):
        good = dict(bridge=pc.BRIDGE_SCHEMA, owning=[[['|x'], ['|y']]], standing=[{}])
        pc.check_bridge_reply(dict(cmd='start', cases=1), good)
        for bad in (dict(good, bridge='effect_probe'), dict(good, owning=[[['|x']]]), dict(good, owning=None)):
            with self.subTest(bad=bad), self.assertRaises(pc.ProofCaptureRefusal):
                pc.check_bridge_reply(dict(cmd='start', cases=1), bad)
        pc.check_bridge_reply(dict(cmd='step'), dict(bridge=pc.BRIDGE_SCHEMA, results=[None]))
        with self.assertRaises(pc.ProofCaptureRefusal):
            pc.check_bridge_reply(dict(cmd='step'), dict(bridge=pc.BRIDGE_SCHEMA, results=[dict(owning=[['|x'], ['|y']])]))

    def test_canonical_view_fields_refuses_lossy_values(self):
        ok = _zeros_view({})
        self.assertEqual(set(pc.canonical_view_fields(ok)), set(pc.FIELDS))
        lossy = dict(ok, numeric_features=np.full((29, 132), 0.1, np.float64))
        with self.assertRaises(pc.ReaderRefusal) as caught:
            pc.canonical_view_fields(lossy)
        self.assertEqual(caught.exception.code, 'VIEW_FIELD_NOT_FLOAT32')
        with self.assertRaises(pc.ReaderRefusal):
            pc.canonical_view_fields(dict(ok, categorical_ids=np.full((29, 41), -1, np.int64)))

    def test_tree_digest_refuses_leaves_without_byte_identity(self):
        self.assertEqual(len(pc.tree_sha256(FTrackers(seen=np.zeros(2, np.int32)))), 64)
        with self.assertRaises(ValueError):
            pc.tree_sha256(dict(x=object()))

    def test_plain_makes_hook_data_json_safe(self):
        value = dict(a=np.int32(3), b=np.array([1.5, 2.0]), c={1, 2}, d=(np.bool_(True), float('nan')))
        self.assertEqual(pc._plain(value), dict(a=3, b=[1.5, 2.0], c=[1, 2], d=[True, 'nan']))
        json.dumps(pc._plain(value), allow_nan=False)

    def test_live_python_view_absent_is_refused_by_name(self):
        real = importlib.import_module
        def no_live(name, *a, **k):
            if name == pc.LIVE_VIEW_MODULE:raise ImportError('absent for the test')
            return real(name, *a, **k)
        with mock.patch.object(pc.importlib, 'import_module', side_effect=no_live):
            reader = pc.LivePythonReader(backend_factory=lambda **k: None, table_selection=SELECTION)
        self.assertIsNone(reader.source_sha256())
        reader.begin('lane', 0)
        reader.feed('lane', 0, ['|turn|1'])
        with self.assertRaises(pc.ReaderRefusal) as caught:
            reader.view(dict(lane_key='lane', observer=0))
        self.assertEqual(caught.exception.code, 'LIVE_PYTHON_VIEW_ABSENT')

    def test_oracle_absent_is_refused_by_name(self):
        real = importlib.import_module
        def no_oracle(name, *a, **k):
            if name == pc.ORACLE_MODULE:raise ImportError('absent for the test')
            return real(name, *a, **k)
        with mock.patch.object(pc.importlib, 'import_module', side_effect=no_oracle):
            with self.assertRaises(pc.ProofCaptureRefusal) as caught:
                pc.resolve_oracle()
        self.assertEqual(caught.exception.code, 'ORACLE_ABSENT')

    def test_run_public_capture_refuses_other_bridges_and_narrowing(self):
        world = World()
        rec = recorder([scenario()])
        class Plain(FakeBridge):
            schema = 'effect_probe'
        with self.assertRaises(pc.ProofCaptureRefusal) as caught:
            pc.run_public_capture(FakeEP, FakeEngine(world), Plain(world), dict(vocabulary=VOCAB), [scenario()], MOVE,
                                  [], {}, FakeDevice(world), rec)
        self.assertEqual(caught.exception.code, 'CAPTURE_BRIDGE_REQUIRED')
        device = FakeDevice(world)
        device.narrowing = object()
        with self.assertRaises(pc.ProofCaptureRefusal) as caught:
            pc.run_public_capture(FakeEP, FakeEngine(world), FakeBridge(world), dict(vocabulary=VOCAB), [scenario()],
                                  MOVE, [], {}, device, rec)
        self.assertEqual(caught.exception.code, 'SET_POSTERIOR_NARROWING_UNSUPPORTED')

    def test_run_public_capture_end_to_end(self):
        world = World(end_at={2: 0})
        rec = recorder([scenario()])
        with mock.patch.object(mp, '_compare_full', side_effect=world.compare):
            out = pc.run_public_capture(FakeEP, FakeEngine(world), FakeBridge(world), dict(vocabulary=copy.deepcopy(VOCAB)),
                                        [scenario()], MOVE, [], {}, FakeDevice(world), rec)
        self.assertEqual(out['numerical_evidence'], pc.NUMERICAL_EVIDENCE)
        self.assertEqual(len(out['accounting']['lanes']), 3)
        self.assertEqual(out['accounting']['lanes']['t:s1:2']['closed'], dict(reason='TERMINAL', step=0))

    def test_bridge_is_a_separate_file_reusing_the_probe_helpers(self):
        src = (ROOT / 'gpu_engine/proof_capture_bridge.cjs').read_text()
        self.assertIn("require('./effect_probe.cjs')", src)
        self.assertIn('sendUpdates()', src)
        self.assertIn('CAPTURE_REQUIRES_DEVICE', src)
        self.assertIn(pc.BRIDGE_SCHEMA, src)


# ---------------------------------------------------------------------------------------------------- seams

class FormatWorld(World):
    """The authored battles with the format lines a real owning stream starts with (|gametype| and |gen|)."""
    def owning(self, lane, t):
        out = super().owning(lane, t)
        return [['|gametype|singles', '|gen|3'] + side for side in out] if t < 0 else out


TARGETED = 'proof.t1.targeted'


def targeted_recorder(world, oracle, readers=None):
    return pc.Recorder(run_id='t', scenarios=[scenario(world.lanes, world.steps)], lane_kinds={'s1': 'scripted'},
                       case_ids={'s1': [TARGETED]}, readers=readers or echo_readers(), oracle=oracle,
                       table_selection=SELECTION, contract_version=CONTRACT)


def views_by_step(rec):
    return {v['metadata']['step_id']: v for v in rec.views}


class OracleSeamTests(unittest.TestCase):
    """The producer and the real oracle (gpu_engine/proof_oracle.py expected_view), and the oracle refusal recorded
    in the verifier's named-code form (mechanic_proof_verify._NAMED_CODE)."""

    def test_the_default_oracle_is_the_real_entry_point(self):
        self.assertIs(pc.resolve_oracle(), po.expected_view)
        self.assertTrue(callable(po.expected_view))

    def test_the_producer_context_is_the_oracle_context(self):
        world = FormatWorld(lanes=1, steps=1)
        seen = []

        def spy(ctx):
            seen.append(set(ctx))
            return po.expected_view(ctx)
        run(world, capture=targeted_recorder(world, spy))
        self.assertTrue(seen)
        self.assertTrue(all(keys == po.CONTEXT_KEYS for keys in seen))

    def test_real_oracle_answers_every_view_through_the_recorder(self):
        world = FormatWorld(lanes=2, steps=2)
        rec = targeted_recorder(world, po.expected_view)
        run(world, capture=rec)
        rec.finalize()
        self.assertTrue(rec.views)
        for entry in rec.entries:
            if entry['kind'] == 'VIEW':
                self.assertIsNone(entry['oracle_refusal'], entry['step_id'])
        for view in rec.views:
            self.assertIsNotNone(view['oracle'])
        views = views_by_step(rec)
        initial = views['t:s1:0:initial:0']['oracle']['fields']['numeric_features']
        after = views['t:s1:0:0:0']['oracle']['fields']['numeric_features']
        self.assertEqual(initial[0][7, 0], np.float32(1.0))
        self.assertEqual(after[0][7, 0], np.float32(0.9))             # p2's B0 shown at 90/100 after step 0
        self.assertTrue(after[1][7, 0])
        legal = views['t:s1:1:0:1']['oracle']['fields']['legal_action_mask'][0]
        self.assertEqual(legal.tolist(), [True] + [False] * 8)        # one move, no bench (World's request)
        with tempfile.TemporaryDirectory() as folder:
            pc.write_capture(rec, folder)
            doc = json.loads((Path(folder) / 'capture.json').read_text())
            with np.load(Path(folder) / doc['steps'][0]['tensors']['path']) as blob:
                self.assertIn('oracle__numeric_features__mask', blob.files)
        self.assertEqual(doc['source_bindings'][pc.ORACLE], po.expected_view.identity)

    def test_oracle_refusal_is_recorded_by_its_code(self):
        def refusing(ctx):
            raise po.OracleRefusal('ORACLE_FORMAT', 'the channel must state the format')
        rec, _ = run_recorded(World(lanes=1, steps=1), oracle=refusing)
        codes = [e['oracle_refusal'] for e in rec.entries if e['kind'] == 'VIEW']
        self.assertTrue(codes)
        for code in codes:
            self.assertEqual(code, 'ORACLE_FORMAT: the channel must state the format')
            self.assertIsNotNone(mpv._NAMED_CODE.fullmatch(code))
            self.assertEqual(mpv._named_code(code, 'test'), code)       # the verifier's own record check accepts it
        # negative control: the old rendering is exactly what the verifier refuses as malformed
        old = f"{type(po.OracleRefusal('ORACLE_FORMAT', 'x')).__name__}: ORACLE_FORMAT: x"
        self.assertIsNone(mpv._NAMED_CODE.fullmatch(old))
        with self.assertRaises(mpv.MalformedRecord):
            mpv._named_code(old, 'test')

    def test_an_uncoded_oracle_error_still_records_a_named_code(self):
        def broken(ctx):
            raise TypeError('oracle bug')
        rec, _ = run_recorded(World(lanes=1, steps=1), oracle=broken)
        for entry in rec.entries:
            if entry['kind'] == 'VIEW':
                self.assertEqual(entry['oracle_refusal'], 'ORACLE_EXCEPTION: TypeError: oracle bug')
                self.assertIsNotNone(mpv._NAMED_CODE.fullmatch(entry['oracle_refusal']))

    def test_real_oracle_refusals_pass_through_by_name(self):
        # a B07 whole-view case: refused by name while any compared cell is uncovered
        rec, _ = run_recorded(FormatWorld(lanes=1, steps=1), oracle=po.expected_view)
        codes = [e['oracle_refusal'] for e in rec.entries if e['kind'] == 'VIEW']
        self.assertTrue(codes)
        self.assertTrue(all(c.startswith('ORACLE_WHOLE_VIEW_NOT_COVERED: ') for c in codes))
        self.assertTrue(all(mpv._NAMED_CODE.fullmatch(c) for c in codes))
        self.assertTrue(all(v['oracle'] is None for v in rec.views))
        # a targeted case on a stream without the format lines: the oracle's ORACLE_FORMAT, by name
        world = World(lanes=1, steps=1)
        rec = targeted_recorder(world, po.expected_view)
        run(world, capture=rec)
        codes = [e['oracle_refusal'] for e in rec.entries if e['kind'] == 'VIEW']
        self.assertTrue(codes and all(c.startswith('ORACLE_FORMAT: ') for c in codes))


class FakeViewRefused(ValueError):
    """Stands in for v6_live_python_view.PythonViewRefused."""


class FakePythonBackend:
    """A stand-in live Python backend: holds the owning lines it ingested and its latest own request, as
    PythonBackend.ingest keeps env._latest_requests."""
    def __init__(self, owner):
        self.owner, self.lines = owner, []
        self.env = SimpleNamespace(_latest_requests={})

    def ingest(self, lines):
        for line in lines:
            self.lines.append(line)
            if line.startswith('|request|'):self.env._latest_requests[self.owner] = json.loads(line[len('|request|'):])


def fake_live_module(shape='nested', refuse=None):
    """A stand-in for pokezero.v6_live_python_view with its real call surface: capture_python_state(backend, snapshot,
    *, label_vocabulary, address, category_vocabulary_sha256) and complete_view(state, declaration) returning
    {'fields': {...}, 'blocks': {...}}."""
    calls = []

    def capture_python_state(backend, snapshot, *, label_vocabulary, address, category_vocabulary_sha256):
        calls.append(dict(kind='capture', backend=backend, request_line=snapshot.own_request_line,
                          label_vocabulary=label_vocabulary, address=address,
                          category_vocabulary_sha256=category_vocabulary_sha256))
        if refuse:raise FakeViewRefused(refuse)
        return ('STATE', backend)

    def complete_view(state, declaration):
        calls.append(dict(kind='complete', state=state, declaration=declaration))
        backend = state[1]
        fields = _zeros_view(backend.env._latest_requests[backend.owner])
        if shape == 'flat':return dict(fields, blocks={})
        if shape == 'short':fields.pop('attention_mask')
        return {'fields': fields, 'blocks': {}}
    module = SimpleNamespace(__file__=__file__, complete_view=complete_view, capture_python_state=capture_python_state,
                             PythonViewRefused=FakeViewRefused)
    return module, calls


def live_reader(module, **inputs):
    real = importlib.import_module

    def patched(name, *a, **k):
        return module if name == pc.LIVE_VIEW_MODULE else real(name, *a, **k)
    with mock.patch.object(pc.importlib, 'import_module', side_effect=patched):
        return pc.LivePythonReader(backend_factory=lambda **k: FakePythonBackend(k['owner']), table_selection=SELECTION,
                                   **inputs)


LIVE_INPUTS = dict(label_vocabulary=SimpleNamespace(name='authored label vocabulary'),
                   category_vocabulary_sha256='c' * 64)


class LivePythonSeamTests(unittest.TestCase):
    """The live-Python reader against v6_live_python_view's actual surface (PV4b): capture_python_state first, then
    complete_view(state, declaration) returning {'fields', 'blocks'}."""

    LINES = ['|gametype|singles', '|gen|3', '|start', '|switch|p1a: A0|A0|100/100', '|turn|1']

    def request_line(self):
        return World().request(0, -1, 0)

    def test_capture_state_then_complete_view(self):
        from pokezero.v5_contract import DecisionAddress
        module, calls = fake_live_module()
        reader = live_reader(module, **LIVE_INPUTS)
        reader.begin('lane', 0)
        line = self.request_line()
        reader.feed('lane', 0, self.LINES + [line])
        got = reader.view(dict(lane_key='lane', observer=0, request_line=line))
        self.assertEqual(set(got['fields']), set(pc.FIELDS))
        self.assertEqual(got['blocks'], {})
        self.assertEqual(got['consumed']['own_request_sha256'], pc.request_sha256(json.loads(line[len('|request|'):])))
        self.assertEqual(got['consumed']['owning_prefix_sha256'], pc.prefix_sha256(self.LINES + [line]))
        capture, complete = calls
        self.assertEqual(capture['request_line'], line)
        self.assertIs(capture['label_vocabulary'], LIVE_INPUTS['label_vocabulary'])
        self.assertEqual(capture['category_vocabulary_sha256'], 'c' * 64)
        self.assertEqual(capture['address'], DecisionAddress(1, 0, 0))
        self.assertEqual(complete['state'], ('STATE', capture['backend']))
        self.assertIsNone(complete['declaration'])
        reader.view(dict(lane_key='lane', observer=0, request_line=line))
        self.assertEqual(calls[2]['address'], DecisionAddress(1, 1, 0))      # the next view on this lane and seat

    def test_negative_controls(self):
        line = self.request_line()
        ctx = dict(lane_key='lane', observer=0, request_line=line)
        for shape, code in (('flat', 'LIVE_PYTHON_VIEW_KEYS'), ('short', 'LIVE_PYTHON_VIEW_SHAPE')):
            reader = live_reader(fake_live_module(shape)[0], **LIVE_INPUTS)
            reader.begin('lane', 0)
            reader.feed('lane', 0, self.LINES + [line])
            with self.subTest(shape=shape), self.assertRaises(pc.ReaderRefusal) as caught:
                reader.view(ctx)
            self.assertEqual(caught.exception.code, code)
        reader = live_reader(fake_live_module(refuse='state: the exact PythonReaderState is required')[0],
                             **LIVE_INPUTS)
        reader.begin('lane', 0)
        reader.feed('lane', 0, self.LINES + [line])
        with self.assertRaises(pc.ReaderRefusal) as caught:
            reader.view(ctx)
        self.assertEqual(caught.exception.code, 'LIVE_PYTHON_VIEW_REFUSED')
        module, calls = fake_live_module()
        reader = live_reader(module)                                         # no run inputs given
        reader.begin('lane', 0)
        reader.feed('lane', 0, self.LINES + [line])
        with self.assertRaises(pc.ReaderRefusal) as caught:
            reader.view(ctx)
        self.assertEqual(caught.exception.code, 'LIVE_PYTHON_INPUTS_UNDECLARED')
        self.assertEqual(calls, [])

    def test_live_reader_key_matches_the_step_in_a_recorded_run(self):
        reader = live_reader(fake_live_module()[0], **LIVE_INPUTS)
        rec, _ = run_recorded(World(lanes=2, steps=1), readers=echo_readers(live_python=reader))
        self.assertTrue(rec.views)
        for view in rec.views:
            self.assertNotIn('refusal', view['readers']['live_python'])
            keys = view['metadata']['reader_input_keys']
            self.assertEqual(keys['live_python'], keys['wire_fold'])


# ---------------------------------------------------------------------------------------------------- the written capture

def _reducer():
    try:
        return importlib.import_module('pokezero.v6_reader_parity')
    except ImportError:
        return None


def _reducer_script():
    path = ROOT / 'scripts/v6_reader_parity.py'
    if _reducer() is None or not path.is_file():return None
    spec = importlib.util.spec_from_file_location('v6_reader_parity_script_for_proof_capture', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class WrittenCaptureTests(unittest.TestCase):
    def test_capture_files_and_digests(self):
        rec, _ = run_recorded(World(lanes=2, steps=1))
        with tempfile.TemporaryDirectory() as folder:
            out = pc.write_capture(rec, folder)
            payload = (Path(folder) / 'capture.json').read_bytes()
            self.assertEqual(hashlib.sha256(payload).hexdigest(), out['capture_sha256'])
            doc = json.loads(payload)
            self.assertEqual(doc['schema'], pc.CAPTURE_SCHEMA)
            self.assertEqual(len(doc['steps']), len(rec.views))
            for step in doc['steps']:
                blob = (Path(folder) / step['tensors']['path']).read_bytes()
                self.assertEqual(hashlib.sha256(blob).hexdigest(), step['tensors']['sha256'])
            ledger_bytes = (Path(folder) / 'ledger.json').read_bytes()
            ledger = json.loads(ledger_bytes)
            self.assertEqual(hashlib.sha256(ledger_bytes).hexdigest(), out['ledger_sha256'])
            self.assertEqual(ledger['schema'], pc.LEDGER_SCHEMA)
            self.assertEqual(ledger['event_schema'], pc.EVENT_SCHEMA)
            self.assertEqual(ledger['capture_sha256'], out['capture_sha256'])
            self.assertTrue(all(e['device']['status'] in pc.DEVICE_STATUSES for e in ledger['entries']))
            with self.assertRaises(pc.ProofCaptureRefusal) as caught:
                pc.write_capture(rec, folder)
            self.assertEqual(caught.exception.code, 'OUTPUT_EXISTS')

    def test_absent_reader_identity_is_not_bound(self):
        class Absent(EchoReader):
            def source_sha256(self):
                return None
        rec, _ = run_recorded(World(lanes=1, steps=1), readers=echo_readers(live_python=Absent('live_python')))
        with tempfile.TemporaryDirectory() as folder:
            pc.write_capture(rec, folder)
            doc = json.loads((Path(folder) / 'capture.json').read_text())
        self.assertNotIn('live_python', doc['reader_identities'])
        self.assertEqual(doc['source_bindings']['live_python'], 'ABSENT:test.live_python')

    def test_unfinalized_or_empty_recorder_is_refused(self):
        rec = recorder([scenario()])
        with tempfile.TemporaryDirectory() as folder, self.assertRaises(pc.ProofCaptureRefusal):
            pc.write_capture(rec, folder)

    @unittest.skipIf(_reducer() is None, 'pokezero.v6_reader_parity is not on this branch (v6 worktree)')
    def test_constants_match_the_reducer(self):
        parity = _reducer()
        self.assertEqual(pc.CAPTURE_SCHEMA, parity.CAPTURE_SCHEMA)
        self.assertEqual(pc.READERS, parity.READERS)
        self.assertEqual(pc.ORACLE, parity.ORACLE)
        self.assertEqual(pc.LANE_KINDS, parity.LANE_KINDS)
        self.assertEqual(pc.COMPARISON_KEY_FIELDS, parity.COMPARISON_KEY_FIELDS)
        self.assertEqual({k: (tuple(s), d) for k, (s, d) in pc.FIELDS.items()},
                         {k: (tuple(s), d) for k, (s, d) in parity.FIELDS.items()})
        meta = dict(contract_version=CONTRACT, owner_side=1, own_request_sha256='a' * 64,
                    owning_prefix_sha256='b' * 64, table_selection_sha256='c' * 64)
        self.assertEqual(parity.comparison_key(meta),
                         pc.comparison_key(contract_version=CONTRACT, observer_side=1, own_request_sha256='a' * 64,
                                           owning_prefix_sha256='b' * 64, table_selection_sha256='c' * 64))

    @unittest.skipIf(_reducer_script() is None, 'scripts/v6_reader_parity.py is not on this branch (v6 worktree)')
    def test_reducer_reads_the_capture_and_refuses_a_foreign_input(self):
        script = _reducer_script()
        rec, _ = run_recorded(World(lanes=2, steps=2))
        with tempfile.TemporaryDirectory() as folder:
            out = pc.write_capture(rec, folder)
            report = script.reduce_capture(Path(folder) / 'capture.json', out['capture_sha256'])
        self.assertEqual(report['counts']['compared'], len(rec.views))
        self.assertEqual(report['refusals'], [])
        self.assertEqual(report['mismatches'], [])
        # negative control: one reader fed other lines is refused by the reducer for its input key
        rec, _ = run_recorded(World(lanes=2, steps=2),
                              readers=echo_readers(wire_fold=EchoReader('wire_fold', drop_first=True)))
        with tempfile.TemporaryDirectory() as folder:
            out = pc.write_capture(rec, folder)
            report = script.reduce_capture(Path(folder) / 'capture.json', out['capture_sha256'])
        self.assertEqual(report['counts'].get('compared', 0), 0)
        self.assertTrue(any(r['source'] == 'wire_fold' and r['reason'].startswith('READER_INPUT_KEY')
                            for r in report['refusals']))
        self.assertFalse(report['passed'])

    @unittest.skipIf(_reducer_script() is None, 'scripts/v6_reader_parity.py is not on this branch (v6 worktree)')
    def test_three_readers_agreeing_on_a_wrong_value_do_not_pass(self):
        """Negative control: all three readers share one wrong cell; the oracle asserts it; the reducer fails it."""
        def wrong(packet):
            view = _zeros_view(packet)
            view['token_type_ids'][0] = 5
            return view
        readers = {name: EchoReader(name, fields=wrong) for name in pc.READERS}
        readers['training_device'] = DeviceEchoReader(fields=wrong)
        script = _reducer_script()
        rec, _ = run_recorded(World(lanes=2, steps=1), readers=readers)
        with tempfile.TemporaryDirectory() as folder:
            out = pc.write_capture(rec, folder)
            report = script.reduce_capture(Path(folder) / 'capture.json', out['capture_sha256'])
        self.assertFalse(report['passed'])
        self.assertTrue(any(m['right'] == 'oracle' and m['field'] == 'token_type_ids' for m in report['mismatches']))


if __name__ == '__main__':
    unittest.main()
