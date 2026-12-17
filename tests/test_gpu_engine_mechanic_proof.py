"""Tests of the proof-record builder (gpu_engine/mechanic_proof.py, PV5; record seam gen3-PV5-seam).

No simulator, no JAX. Every input is a synthetic but format-true fixture written here from the formats the builder
consumes:

- ``capture.json`` and ``ledger.json`` exactly as ``gpu_engine/proof_capture.py`` ``write_capture`` writes them (capture
  schema, producer, reader identities, source bindings, declaration fields, steps with the reducer's metadata keys; the
  ledger's run id, capture digest, contract version, table selection, accounting and entries), PLUS the forward fields
  the round-1 review and the amended record format require and today's capture does not write
  (``mechanic_proof.CAPTURE_MUST_RECORD``: the per-boundary B2 record, the live-Python DecisionAddress and backends, the
  driver and force-plan digests, the owning-prefix and hidden-state digests of non-VIEW boundaries);
- the reducer report exactly as ``scripts/v6_reader_parity.py`` ``reduce_capture`` returns it, PLUS the forward
  per-step results (``mechanic_proof.REDUCER_MUST_RECORD``);
- the oracle companion from the real ``proof_oracle.ExpectedView`` binding (numpy is imported through the oracle);
- the builder's own run input, numerical run and execution evidence schemas.

The scenario has three lanes of one team: lanes 0 and 1 are random-order lanes (actual first movers 0 and 1: the
mixed-order group; their initial boundaries are refused RANDOM_ORDER_BOUNDARY_WITHOUT_MOVER), lane 2 is a scripted lane
whose compared initial view covers that initial decision (author ruling 2), and lanes 1 and 2 share every public input
at step 1 (the hidden-state control).

The source tree is a temporary directory holding every reviewed closure file (the verifier is copied from this tree;
every other file is a stand-in whose digest the fixture computes), so the closure is complete and strict.

The verifier's coverage is derived by the verifier itself (``expected_coverage``) from a synthetic family table that its
strict parser accepts, never constructed positionally. The positive provisional package is parsed by the verifier's
``evidence_of``, its verdicts derived, and the record (completed only with the fields the builder names as unsourced)
is run through ``check_record``.

Every negative of the review's E.1 list has a test that the builder refuses by name: omitted required events,
incorrect masks, wrong reader input, wrong source, swapped lane, incomplete controls, impossible order, post-hoc case
names, compiled CPU labelled final, outstanding conditional obligations.

    JAX_PLATFORMS=cpu python -B -m unittest tests.test_gpu_engine_mechanic_proof
"""
from __future__ import annotations

import ast
import copy
import hashlib
import inspect
import json
from pathlib import Path
import tempfile
from typing import NamedTuple
import unittest

from gpu_engine import mechanic_proof as mp
from gpu_engine import mechanic_proof_verify as mpv
from gpu_engine import proof_oracle
from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hx(label: str) -> str:
    return sha(label.encode('ascii'))


RUN_ID, NUM_RUN_ID, SCEN, FAMILY = hx('public run'), hx('numerical run'), 'sc', 'F1'
OBS = ('p1', 'p2')
GROUP = {0: 'A', 1: 'B', 2: 'B'}       # lanes 1 and 2 share every public input at step 1 (the hidden-state control)
FIRST = {0: 0, 1: 1, 2: 1}             # the actual first mover at the first step
KIND = {0: 'random_order', 1: 'random_order', 2: 'scripted'}
CV = 'pokezero.training_contract.v5'
CASE_RO, CASE_SC = 't1.random_order', 't1.scripted'
CASE_OF = {0: CASE_RO, 1: CASE_RO, 2: CASE_SC}
GROUPS = list(proof_oracle.T1_GROUPS)
FORCE = {'accuracy.0': 10}
CHANCE_PLAN = [{'step': 1, 'event': 'accuracy', 'role': 'accuracy', 'coordinate': 'accuracy.0', 'draw': 10,
                'bound': 100, 'threshold': 100, 'outcome': 'success'}]
TEAMS = hx('teams')
MEMBER = {'kind': 'move', 'key': 'tackle'}
IDENT = {'training_device': 'gpu_engine.engine_device_observation.encode',
         'wire_fold': 'gpu_engine.device_protocol_reference.Reference',
         'live_python': 'pokezero.v6_live_python_view.complete_view'}
TABLE_SELECTION = {'vocabulary_sha256': hx('vocab'), 'tables': 'gen3'}
V5_BASE = {'observation_schema': mpv.V5_OBSERVATION_SCHEMA, 'training_schema': mpv.V5_TRAINING_SCHEMA,
           'contract_descriptor_sha256': hx('v5base')}
ADMISSION = 'gpu_engine/ported/fixture.json'


class Receipt(NamedTuple):
    harness: str
    record: str
    record_sha256: str
    showdown_commit: str
    verdict: str


def lane_key(i: int) -> str:
    return f'{RUN_ID}:{SCEN}:{i}'


CASE_STEP = f'{lane_key(0)}:0:0'       # lane 0, observer p1, capture step 0: a case step


def make_tree(root: Path) -> None:
    for rel in mpv.SOURCE_CLOSURE_FILES + mp.EXTRA_REQUIRED_SOURCES + ('gpu_engine/effect_probes/probe.json',
                                                                        ADMISSION):
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if rel == mpv.VERIFIER_PATH:
            path.write_bytes((mpv.REPO_ROOT / mpv.VERIFIER_PATH).read_bytes())
        else:
            path.write_bytes(f'# fixture stand-in for {rel}\n'.encode('ascii'))


def reader_sha(root: Path, name: str) -> str:
    paths = mp.READER_SOURCE_PATHS[name]
    digests = {p: sha((root / p).read_bytes()) for p in paths}
    if len(digests) == 1:
        return next(iter(digests.values()))
    return sha(json.dumps(digests, sort_keys=True, separators=(',', ':')).encode())


def boundary(delta=1, **changes) -> dict:
    out = {'b2_compared_delta': delta, 'discrepancies': [], 'allowlisted': [], 'refusal': None, 'state_equal': True,
           'device_status': None}
    out.update(changes)
    return out


def request_line(i: int, o: int, rqid: int) -> str:
    return '|request|' + json.dumps({'rqid': rqid, 'side': {'id': OBS[o], 'group': GROUP[i]}, 'wait': False})


def initial_request_line(o: int) -> str:
    """The initial request: one team, so the same for every lane (the scripted lane covers the random-order lanes)."""
    return '|request|' + json.dumps({'rqid': 1, 'side': {'id': OBS[o]}, 'wait': False})


def request_digest(line: str) -> str:
    return mp.canonical_sha256(json.loads(line[len('|request|'):]))


def uses(i: int) -> list:
    def use(side, user):
        return {'user': user, 'user_side': side, 'move': 'Tackle', 'target': 'p2a: Foe' if side == 0 else 'p1a: Own',
                'kinds': ['-damage'], 'activations': [], 'missed': False, 'immune': False, 'failed': False,
                'crit': False, 'damaged': True, 'protected': False, 'substitute': False}
    own, foe = use(0, 'p1a: Own'), use(1, 'p2a: Foe')
    return [own, foe] if FIRST[i] == 0 else [foe, own]


def step_index(docs: dict, step_id: str) -> int:
    return next(n for n, s in enumerate(docs['capture']['steps']) if s['metadata']['step_id'] == step_id)


def fixture(root: Path) -> dict:
    masks = {'exact_state': True, 'set_posterior_narrowing': False}
    census = {'source_hash': '0123456789abcdef', 'format_id': 'gen3randombattle', 'generation': 3,
              'source_ordered_variants': [['swalot', [{'set': 'a'}, {'set': 'b'}]], ['pikachu', [{'set': 'c'}]]]}
    label = {'source_binding_sha256': mp.canonical_sha256(census), 'moves': ['tackle', 'protect'],
             'species_variants': [['swalot', 2], ['pikachu', 1]]}
    lanes = [{'lane': i, 'mechanic': dict(MEMBER), 'branch': 'S',
              'user_order': 'first' if FIRST[i] == 0 else 'second', 'user_side': 0, 'subject': None,
              'lane_kind': KIND[i], 'teams_sha256': TEAMS, 'driver_sha256': hx(f'driver{i}'),
              'force': dict(FORCE), 'execution_witness': {'move': 'Tackle',
                                                          'outcome': {'damaged': True, 'missed': False}},
              'chance_plan': copy.deepcopy(CHANCE_PLAN)}
             for i in range(3)]
    run_input = {
        'schema': mp.RUN_INPUT_SCHEMA,
        'scenario_identity': {'family': FAMILY, 'scenario': SCEN, 'move': 'tackle', 'seed': 'seed-1', 'steps': 1,
                              'lanes': lanes},
        'feature_masks': masks, 'readers': {r: {'feature_masks': dict(masks)} for r in mp.READERS},
        'declaration': {'blocks': [], 'payload': mpv.declaration_payload(V5_BASE, [])}, 'v5_base': dict(V5_BASE),
        'table_selection': dict(TABLE_SELECTION), 'item_mapping_sha256': hx('items'), 'contract_version': CV,
        'live_python': {'label_vocabulary': label, 'label_vocabulary_sha256': mp.canonical_sha256(label),
                        'source_census': census, 'category_vocabulary_sha256': hx('categories')},
        'required_events': [{'lane': i, 'step': 1, 'event': 'accuracy', 'role': 'accuracy',
                             'coordinate': 'accuracy.0', 'outcome': 'below'} for i in range(3)],
        'case_plan': [{'reducer_case_id': CASE_OF[i], 'lane': i, 'observer': o, 'step': 1,
                       'keys': [dict(MEMBER)], 'oracle_groups': list(GROUPS), 'whole_view': False}
                      for i in range(3) for o in OBS],
        'controls': [{'observer': o, 'lanes': [1, 2], 'step': 1} for o in OBS],
        'mixed_order': [{'step': 1, 'lanes': [0, 1]}],
        'obligations': {'deferred': []},
    }
    force_sha = mp.canonical_sha256(FORCE)
    numerical = {
        'schema': mp.NUMERICAL_RUN_SCHEMA, 'run_id': NUM_RUN_ID,
        'scenario_identity_sha256': mp.canonical_sha256(run_input['scenario_identity']), 'step_domain': 'normalized',
        'lanes': [{'lane': i, 'identity': {'teams_sha256': TEAMS, 'driver_sha256': hx(f'driver{i}'),
                                           'force_sha256': force_sha},
                   'terminal': 'EXACT', 'executed': [dict(MEMBER)], 'branch_witnesses': ['S'],
                   'effect_witnesses': [],
                   'requests': 2, 'comparisons': [{'step': 0, 'equal': True}, {'step': 1, 'equal': True}],
                   'chance': [{'step': 1, 'event': 'accuracy', 'role': 'accuracy', 'coordinate': 'accuracy.0',
                               'draw': 10, 'threshold': 100, 'witnessed': True}],
                   'unmapped_state': [],
                   'flags': {'deferred': False, 'truncated': False, 'placeholder': False, 'patched': False}}
                  for i in range(3)],
        # The family table's one boundary case of tackle derives the requirement boundary:tackle:0.
        'requirements': [{'name': 'boundary:tackle:0', 'kind': 'boundary', 'met': True,
                          'detail': 'accuracy roll below its threshold hits',
                          'witnesses': [{'scenario': SCEN, 'lane': 0, 'step': 1}], 'admission': None}],
        # A move member classified move_row needs a detected own-row mutation ('row <path>').
        'mutations': [{'leaf': 'row basePower', 'key': dict(MEMBER), 'detected': True, 'errored': False}],
    }
    binding = mp.expected_oracle_binding(True)
    ts = mp.canonical_sha256(TABLE_SELECTION)
    entries, steps, consumed, view_tags = [], [], [], []

    def add_view(i, label, o, *, req, prefix, hidden, first, case_ids, tag, line_kinds):
        step_id = f'{lane_key(i)}:{label}:{o}'
        meta = {'step_id': step_id, 'lane_id': lane_key(i), 'lane_kind': KIND[i],
                'step_group': f'{RUN_ID}:{SCEN}:{label}', 'owner_side': o, 'turn': 1 if label == 'initial' else 2,
                'first_mover': first, 'owning_prefix_sha256': prefix, 'own_request_sha256': req,
                'contract_version': CV, 'table_selection_sha256': ts, 'hidden_state_sha256': hidden,
                'case_ids': list(case_ids), 'line_kinds': list(line_kinds)}
        key = mp.comparison_key(contract_version=CV, observer_side=o, own_request_sha256=req,
                                owning_prefix_sha256=prefix, table_selection_sha256=ts)
        meta['reader_input_keys'] = {r: key for r in mp.READERS}
        steps.append({'metadata': meta, 'tensors': {'path': f'steps/{len(steps):06d}.npz',
                                                    'sha256': hx(f'npz{len(steps)}')}})
        view_tags.append((tag, o))
        consumed.append({'step_id': step_id, 'plan_sha256': binding['plan_sha256'],
                         'consumed_sha256': hx(f'consumed:{step_id}')})
        return step_id, key

    for i in range(3):                          # the Recorder's order: every lane's initial boundary first
        for o in (0, 1):
            line = initial_request_line(o)
            common = {'step_id': f'{lane_key(i)}:initial:{o}', 'lane_key': lane_key(i), 'step': 'initial',
                      'observer': o, 'request_lines': [line], 'replaced': False,
                      'standing': {'wait': False, 'forceSwitch': None}, 'terminal': False, 'witnesses': [],
                      'first_mover': None, 'line_kinds': ['player', 'start', 'switch', 'turn'],
                      'boundary': boundary()}
            if KIND[i] == 'random_order':
                entries.append(dict(common, kind='REFUSED', code=mpv.RANDOM_ORDER_NO_MOVER,
                                    owning_prefix_sha256=hx(f'prefix:init:{o}'),
                                    hidden_state_sha256=hx(f'hidden:init:{i}')))
            else:
                _, key = add_view(i, 'initial', o, req=request_digest(line), prefix=hx(f'prefix:init:{o}'),
                                  hidden=hx(f'hidden:init:{i}'), first=None, case_ids=[], tag='init',
                                  line_kinds=common['line_kinds'])
                entries.append(dict(common, kind='VIEW', view_index=len(steps) - 1, comparison_key=key,
                                    reader_refusals={}, oracle_refusal=None,
                                    device_input_sha256=hx(f'device:init:{i}'),
                                    live_address={'stream': 1 + 2 * i + o, 'frame': 0, 'owner': o}))
    for i in range(3):
        for o in (0, 1):
            step_id, key = add_view(i, 0, o, req=hx(f'req:{GROUP[i]}:{o}'), prefix=hx(f'prefix:{GROUP[i]}:{o}'),
                                    hidden=hx(f'hidden:{i}'), first=FIRST[i], case_ids=[CASE_OF[i]], tag=GROUP[i],
                                    line_kinds=['move', '-damage', 'turn'])
            entries.append({'step_id': step_id, 'lane_key': lane_key(i), 'step': 0, 'observer': o, 'kind': 'VIEW',
                            'view_index': len(steps) - 1, 'comparison_key': key, 'reader_refusals': {},
                            'oracle_refusal': None, 'device_input_sha256': hx(f'device:{i}'),
                            'request_lines': [request_line(i, o, 2)], 'replaced': False,
                            'standing': {'wait': False, 'forceSwitch': None}, 'terminal': False,
                            'witnesses': uses(i), 'first_mover': FIRST[i],
                            'line_kinds': ['move', '-damage', 'turn'], 'boundary': boundary(),
                            'live_address': {'stream': 1 + 2 * i + o, 'frame': 1 if KIND[i] == 'scripted' else 0,
                                             'owner': o}})
    capture = {'schema': mp.CAPTURE_SCHEMA,
               'producer': {'identity': 'gpu_engine.proof_capture',
                            'source_sha256': sha((root / mp.PRODUCER_SOURCE).read_bytes())},
               'reader_identities': {r: {'identity': IDENT[r], 'source_sha256': reader_sha(root, r)}
                                     for r in mp.READERS},
               'source_bindings': dict(IDENT, oracle=binding['identity']),
               'declaration_blocks': [], 'declaration_sha256': None, 'steps': steps}
    accounting = {
        'lanes': {lane_key(i): {'identity': {'run_id': RUN_ID, 'scenario': SCEN, 'lane': i, 'case': None,
                                             'teams_sha256': TEAMS, 'move': 'tackle',
                                             'driver_sha256': hx(f'driver{i}'), 'force_sha256': force_sha},
                                'identity_sha256': hx(f'identity{i}'), 'lane_kind': KIND[i],
                                'final_status': 'EXACT', 'final_b2_status': 'EXACT',
                                'closed': {'reason': 'STEPS_EXHAUSTED', 'step': 0}, 'steps_executed': 1,
                                'steps_not_run': 0, 'executed_moves': [['Tackle'], ['Tackle']],
                                'reader_stream_refusals': [{}, {}]} for i in range(3)},
        'entry_kinds': {'REFUSED': 4, 'VIEW': 8}, 'refusal_codes': {mpv.RANDOM_ORDER_NO_MOVER: 4}, 'views': 8,
        'numerical_evidence': 'REFUSED: a capture run is public evidence only'}
    ledger = {'schema': mp.LEDGER_SCHEMA, 'run_id': RUN_ID, 'capture_sha256': None, 'contract_version': CV,
              'table_selection': dict(TABLE_SELECTION), 'table_selection_sha256': ts, 'accounting': accounting,
              'entries': entries,
              'live_backends': [{'lane_key': lane_key(i), 'observer': o, 'stream': 1 + 2 * i + o, 'owner': o,
                                 'category_vocab_sha256': hx('categories')} for i in range(3) for o in (0, 1)]}
    # The reducer's B07 definitions: the five whole fields, no blocks (v6_reader_parity.CASES, facts=V5_FULL_VIEW).
    whole = [{'name': f, 'field': f, 'rows': None, 'columns': None} for f in mpv.COMPARED_FIELDS]
    b07 = [{'case_id': c, 'added_by': 'B07', 'lane_kind': k, 'blocks': [], 'facts': copy.deepcopy(whole),
            'attempted': 0, 'compared': 0, 'joint_match': 0}
           for c, k in zip(mp.B07_CASES, ('recorded', 'scripted', 'random_order'))]
    report = {
        'schema': mpv.REDUCER_SCHEMA, 'kind': 'reducer over captured tensors', 'source_bindings': None,
        'readers': list(mp.READERS), 'reader_sources': {r: r for r in mp.READERS},
        'compared_fields': list(mpv.COMPARED_FIELDS),
        'not_compared': {'switch_targets': 'source-specific'}, 'declaration_sha256': None, 'declared_blocks': [],
        'counts': {'attempted': 8, 'compared': 8, 'readers_equal': 8, 'oracle_equal': 8, 'joint_match': 8},
        'lane_kinds_compared': {'random_order': 4, 'scripted': 4}, 'mismatches': [], 'refusals': [],
        'move_order': {'rule': 'random_order lanes of one random_order step group only',
                       'random_order_step_groups': 1, 'step_groups_with_both_orders': 1,
                       'examples': [f'{RUN_ID}:{SCEN}:0']},
        'cases': b07 + [{'case_id': CASE_RO, 'added_by': 'PV7', 'lane_kind': 'random_order', 'blocks': [],
                         'facts': [], 'attempted': 4, 'compared': 4, 'joint_match': 4},
                        {'case_id': CASE_SC, 'added_by': 'PV7', 'lane_kind': 'scripted', 'blocks': [],
                         'facts': [], 'attempted': 2, 'compared': 2, 'joint_match': 2}],
        'no_leak': {'comparison_key_fields': list(mpv.COMPARISON_KEY_FIELDS),
                    'distinct_comparison_keys': 6, 'violations': [], 'hidden_state_controls': 2,
                    'control_examples': []},
        'failures': [f'case {c} has no fully matching compared step (attempted 0, compared 0, matched 0)'
                     for c in mp.B07_CASES],
        'passed': False, 'qualification': 'over the recorded capture only',
        'producer': capture['producer'], 'reader_identities': capture['reader_identities'], 'capture_sha256': None,
        'step_results': [{'step_id': s['metadata']['step_id'], 'joint': True, 'refusals': [],
                          'digests': {r: hx(f'view:{tag}:{o}') for r in mp.READERS},
                          'masked': {r: hx(f'masked:{tag}:{o}') for r in mp.READERS},
                          'oracle_sha256': hx(f'masked:{tag}:{o}')} for s, (tag, o) in zip(steps, view_tags)],
    }
    companion = {'schema': mp.ORACLE_COMPANION_SCHEMA, 'binding': binding, 'consumed': consumed}
    execution = {'schema': mp.EXECUTION_SCHEMA, 'public_run_id': RUN_ID, 'backend': 'cpu', 'compiled': False,
                 'device_kind': 'cpu', 'compiled_functions': 0, 'eager_step_calls': 2, 'admissions': [ADMISSION],
                 'evidence_sha256': hx('execution log')}
    return {'run_input': run_input, 'numerical_run': numerical, 'capture': capture, 'ledger': ledger,
            'reducer_report': report, 'oracle_companion': companion, 'execution': execution}


def encode(docs: dict, *, sync: bool = True) -> dict:
    """Each document as authenticated bytes. ``sync`` re-derives the digests that join the documents (the capture
    digest in the ledger and report, the report's source bindings, the numerical scenario identity) so that one
    tampered field is the only difference a test introduces."""
    docs = copy.deepcopy(docs)
    if sync:
        docs['numerical_run']['scenario_identity_sha256'] = mp.canonical_sha256(
            docs['run_input']['scenario_identity'])
        docs['reducer_report']['source_bindings'] = copy.deepcopy(docs['capture']['source_bindings'])
    capture = (json.dumps(docs['capture'], sort_keys=True, indent=1, allow_nan=False) + '\n').encode()
    if sync:
        docs['ledger']['capture_sha256'] = sha(capture)
        docs['reducer_report']['capture_sha256'] = sha(capture)
    data = {'capture': capture}
    data['ledger'] = (json.dumps(docs['ledger'], sort_keys=True, indent=1, allow_nan=False) + '\n').encode()
    data['reducer_report'] = (json.dumps(docs['reducer_report'], sort_keys=True, indent=2, allow_nan=False)
                              + '\n').encode()
    for name in ('run_input', 'numerical_run', 'oracle_companion', 'execution'):
        data[name] = json.dumps(docs[name], sort_keys=True, indent=1).encode()
    return {name: mp.BuildInput(name, payload, sha(payload)) for name, payload in data.items()}


def codes(result: dict) -> list:
    return [r['code'] for r in result['refusals']]


# ---- The verifier's side: a synthetic family table its strict parser accepts, and the completed record -------------


def family_table_document() -> dict:
    """A family table holding one TODAY move family F1 = {tackle}, branches S and O, tackle classified move_row with
    one boundary case. Every top-level block is what ``mechanic_proof_verify._parse_top_spec`` requires."""
    def codes_of(names):
        return {name: f'fixture description of {name}' for name in names}
    universe = {'moves': 354, 'hiddenpower_typed': len(mpv.HIDDEN_POWER_TYPES),
                'move_keys': 354 + len(mpv.HIDDEN_POWER_TYPES), 'abilities': 76, 'items': len(mpv.BATTLE_ITEMS),
                'item_keys': len(mpv.ITEM_KEYS), 'shared_noeffect_key': mpv.SHARED_ITEM_KEY}
    spec = {'simulator_commit': ENGINE_MECHANICS_REVISION, 'universe': universe,
            'status_values': codes_of(mpv.FAMILY_STATUSES), 'branch_codes': codes_of(mpv.BRANCH_CODES),
            'branch_codes_ext': codes_of(mpv.EXT_BRANCH_CODES), 'basis_values': codes_of(mpv.BASES),
            'lane_values': codes_of(mpv.LANE_VALUES), 'obligation_codes': codes_of(mpv.OBLIGATIONS),
            'order_rule': 'fixture order rule', 'authoring': 'fixture', 'wire_batches': {'W07': 'W07-fixture'},
            'noeffect': {'key': mpv.SHARED_ITEM_KEY, 'names_source': 'fixture',
                         'names_count': len(mpv.NOEFFECT_NAMES), 'rule': 'fixture'},
            'exceptions': [{'id': 'X-doubles', 'kind': 'move', 'status': 'EXCEPTION_DOUBLES_ONLY', 'proven': False,
                            'members': {m: {'singles_behaviour': 'fixture'} for m in mpv.DOUBLES_ONLY_MOVES},
                            'basis': 'fixture'}],
            'numerical_classes': codes_of(mpv.NUMERICAL_CLASSES),
            'member_checks': {FAMILY: {'tackle': {'numerical': {'class': 'move_row'},
                                                  'boundaries': [{'case': 'accuracy roll below its threshold hits',
                                                                  'sim': 'fixture/sim.ts:1'}]}}}}
    family = {'status': 'TODAY', 'wire_batch': None, 'members': [dict(MEMBER)], 'representatives': [dict(MEMBER)],
              'branches': ['S', 'O'], 'riders': [],
              'spec': {'census': 'fixture', 'members': {'tackle': {'basis': 'REPRESENTATIVE', 'lane': 'NUM+P1+P2'}}}}
    return {'schema': mpv.FAMILY_TABLE_SCHEMA, 'note': 'fixture', 'spec': spec, 'families': {FAMILY: family}}


def family_table_bytes() -> bytes:
    return json.dumps(family_table_document(), sort_keys=True, indent=1, ensure_ascii=True).encode('ascii')


def move_row() -> dict:
    row = {f: None for f in mpv.MOVE_ROW_FIELDS}
    row.update(id='tackle', type='Normal', category='Physical', basePower=35, accuracy=95, priority=0, pp=35,
               target='normal', flags={'contact': 1, 'protect': 1, 'mirror': 1})
    return row


def complete_record(sections: dict, family_table_sha256: str | None) -> dict:
    """The builder's record sections plus, as test stand-ins, exactly the fields it names in RECORD_MUST_SUPPLY."""
    keys = [{'kind': 'move', 'key': 'tackle', 'bridge': mpv.bridge_key('move', 'tackle').as_json(),
             'table_comparison': {'projection': mpv.MOVE_ROW_PROJECTION, 'simulator': move_row(),
                                  'engine': move_row(), 'handlers': []},
             'obligations': None, 'integration_lane': [SCEN, 0]}]
    record = copy.deepcopy(sections)
    record.update(
        schema=mpv.RECORD_SCHEMA, mode='provisional', family=FAMILY, family_table_sha256=family_table_sha256,
        keys=keys, representatives=[dict(MEMBER)],
        simulator={'showdown_commit': ENGINE_MECHANICS_REVISION, 'compiled_tree': hx('compiled tree'),
                   'checks': {'head_is_pinned': True, 'compiled_tree_matches_pool': True,
                              'pool_label_is_pinned': True}, 'certified': True},
        engine={'source_commit': hx('commit')[:40], 'source_clean': True, 'ported_digest': hx('ported'),
                'pool_sha256': hx('pool'), 'move_table_sha256': hx('move table')},
        verdict={'state': mpv.PROVEN, 'public': mpv.PROVEN, 'three_reader': mpv.FAIL})
    record['artifacts'] = dict(record['artifacts'], table_rows=mpv.table_rows_sha256(keys))
    return record


class BuilderTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        make_tree(self.root)
        self.docs = fixture(self.root)

    def tearDown(self):
        self._tmp.cleanup()

    def build(self, mode='provisional', *, sync=True, inputs=None):
        inputs = encode(self.docs, sync=sync) if inputs is None else inputs
        return mp.build_package(mode=mode, root=self.root, **inputs)

    def assertRefused(self, result, code):
        self.assertEqual(result['schema'], mp.REFUSAL_SCHEMA, result.get('refusals'))
        self.assertIn(code, codes(result))

    def assertItemRefused(self, result, code):
        self.assertEqual(result['schema'], mp.PACKAGE_SCHEMA, result.get('refusals'))
        self.assertIn(code, codes(result))
        self.assertFalse(result['complete'])


# ---- The positive provisional package -----------------------------------------------------------------------------


class PositivePackage(BuilderTestCase):
    def test_provisional_package_names_only_the_unsourced_record_fields(self):
        result = self.build()
        self.assertEqual(result['schema'], mp.PACKAGE_SCHEMA, result.get('refusals'))
        unsourced = [f for f, _ in mp.RECORD_MUST_SUPPLY]
        self.assertEqual([(r['code'], r['where']['field']) for r in result['refusals']],
                         [('RECORD_FIELD_UNSOURCED', f) for f in unsourced])
        self.assertFalse(result['complete'])          # no package is complete while a record field is unsourced
        self.assertEqual(result['mode'], 'provisional')
        self.assertEqual(list(result)[:3], ['capture_must_record', 'reducer_must_record', 'record_must_supply'])
        self.assertEqual(result['capture_must_record'], [])
        self.assertEqual(result['reducer_must_record'], [])
        self.assertEqual([f['field'] for f in result['record_must_supply']], unsourced)
        self.assertTrue(result['admission'].startswith('NOT_ADMITTED'))
        self.assertNotIn('verdict', result)
        sections = result['record_sections']
        for field in ('verdict', 'keys', 'representatives', 'simulator', 'engine', 'family_table_sha256'):
            self.assertNotIn(field, sections)
        self.assertNotIn('table_rows', sections['artifacts'])

    def test_final_package_refuses_while_record_fields_are_unsourced(self):
        self.docs['execution'].update(backend='gpu', compiled=True, compiled_functions=1, eager_step_calls=0)
        self.assertRefused(self.build('final'), 'FINAL_INCOMPLETE')

    def test_step_ledger_normalises_and_keeps_capture_references(self):
        result = self.build()
        entries = self.docs['ledger']['entries']
        for row in result['step_ledger']:
            raw = entries[row['raw_capture_index']]
            self.assertEqual(row['step_id'], raw['step_id'])
            self.assertEqual(row['original_step'], raw['step'])
            self.assertEqual(row['step'], 0 if raw['step'] == 'initial' else raw['step'] + 1)
        self.assertEqual(sorted({r['step'] for r in result['step_ledger']}), [0, 1])
        views = [v for lane in result['record_sections']['public']['lanes'] for o in OBS for v in lane['observers'][o]]
        for v in views:
            raw = entries[v['raw_index']]
            self.assertEqual(v['capture_step_id'], raw['step_id'])
            self.assertEqual(v['capture_step'], None if raw['step'] == 'initial' else raw['step'])

    def test_expected_coverage_is_derived_by_the_verifier(self):
        expected = mpv.expected_coverage(mpv.parse_family_table(family_table_document()), FAMILY)
        member = ('move', 'tackle')
        # The two fields the amended Expected added, with the values the verifier derives from the table: no
        # conditional re-proof is retired for F1, and tackle is classified move_row.
        self.assertEqual(expected.reproofs, frozenset())
        self.assertEqual(dict(expected.numerical_class), {member: ('move_row', None)})
        self.assertEqual(expected.requirements, (('boundary:tackle:0', 'boundary'),))
        self.assertEqual(expected.deferred, ())
        self.assertEqual(expected.required_pairs, (('S', 'first'), ('S', 'second')))
        self.assertTrue(expected.mixed_order_required)

    def test_record_sections_parse_and_derive_under_the_verifier(self):
        result = self.build()
        sections = result['record_sections']
        self.assertEqual(sections['sources'], {p: mpv.source_digest(self.root, p)
                                               for p in mpv.source_closure(self.root)})
        expected = mpv.expected_coverage(mpv.parse_family_table(family_table_document()), FAMILY)
        ev = mpv.evidence_of(complete_record(sections, None), expected)
        self.assertEqual(mpv.derive_state_verdict(ev), mpv.Derived(mpv.PROVEN, ()))
        self.assertEqual(mpv.derive_public_verdict(ev), mpv.Derived(mpv.PROVEN, ()))
        three = mpv.derive_three_reader_verdict(ev)
        self.assertEqual(three.verdict, mpv.FAIL)        # the real reducer fails B07: never converted
        # Every case passes; the only reasons are the reducer cohort, the three B07 cases and the whole view.
        self.assertEqual(len(three.reasons), 6, three.reasons)
        self.assertTrue(three.reasons[0].startswith('reducer cohort did not pass'), three.reasons)
        self.assertEqual(set(three.reasons[1:]),
                         {f'reviewed B07 case {c!r} has no fully matching compared step in the cohort'
                          for c in mp.B07_CASES} | {f'no passing whole-view case for {o}' for o in OBS})
        bindings = sections['three_reader']['bindings']
        self.assertEqual(bindings['declaration_sha256'], sections['public']['declaration_sha256'])
        self.assertEqual(bindings['table_selection_sha256'], sections['public']['table_selection_sha256'])
        self.assertEqual(sections['three_reader']['report_sha256'], sections['artifacts']['reducer_report'])
        self.assertEqual(sections['three_reader']['report_sha256'],
                         mpv.report_sha256(sections['three_reader']['report']))
        self.assertEqual(sections['artifacts']['public_execution'],
                         sections['public']['execution']['execution_sha256'])
        self.assertEqual(sections['declaration'], {'base': V5_BASE, 'blocks': []})
        self.assertTrue(result['reducer']['b07_whole_view_open'])

    def test_record_passes_every_verifier_check_but_the_derived_three_reader_verdict(self):
        raw = family_table_bytes()
        (self.root / mpv.FAMILY_TABLE_PATH).write_bytes(raw)
        record = mpv.dump_record(complete_record(self.build()['record_sections'], sha(raw)))
        with self.assertRaises(mpv.NotProven) as caught:
            mpv.check_record(record, root=self.root, family_table_pin=sha(raw), v5_base_pin=hx('v5base'))
        self.assertEqual(caught.exception.derived,
                         {'state': mpv.PROVEN, 'public': mpv.PROVEN, 'three_reader': mpv.FAIL})
        with self.assertRaises(mpv.DeclarationBindingRefused):      # the literal v5 base pin is None: fail closed
            mpv.check_record(record, root=self.root, family_table_pin=sha(raw))

    def test_cases_carry_the_actual_oracle_mask(self):
        cases = self.build()['record_sections']['three_reader']['cases']
        self.assertEqual(len(cases), 6)
        plan = proof_oracle.ExpectedView(proof_oracle.T1_GROUPS, exact_state=True).plan
        self.assertTrue(plan.masks)
        for case in cases:
            for field in mpv.COMPARED_FIELDS:
                mask = plan.masks.get(field)
                if mask is None:                     # a field the plan does not assert: every bit zero
                    self.assertEqual(set(case['mask'][field]), {'0'})
                    self.assertEqual(len(case['mask'][field]), len(mpv.full_mask_hex(field)))
                else:
                    self.assertEqual(case['mask'][field], mpv.mask_hex(mask.ravel().tolist()))
            self.assertEqual(case['oracle_mask_sha256'], mpv.oracle_mask_sha256(case['mask'], case['oracle_blocks']))
            self.assertEqual(case['oracle_plan_sha256'], plan.plan_sha256)
            self.assertEqual(case['declaration']['execution_step'], 1)
            self.assertEqual(case['declaration']['reducer_case_ids'], [CASE_OF[case['declaration']['lane']]])

    def test_empty_declaration_digest_is_the_payload_digest(self):
        result = self.build()
        payload = self.docs['run_input']['declaration']['payload']
        digest = sha(json.dumps(payload, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode('ascii'))
        self.assertEqual(result['declaration']['sha256'], digest)
        self.assertEqual(digest, mpv.declaration_sha256(V5_BASE, []))
        self.assertEqual(result['record_sections']['public']['declaration_sha256'], digest)
        self.assertIsNone(result['declaration']['capture_and_reducer_digest'])
        self.assertNotIn(digest, mp.FORGED_DECLARATION_DIGESTS)

    def test_witnesses_are_extracted(self):
        result = self.build()
        witnesses = result['witnesses']
        self.assertEqual(sorted(w['lane'] for w in witnesses['branch']), [0, 1, 2])
        self.assertTrue(all(w['step'] == 1 and w['order_observed'] for w in witnesses['branch']))
        self.assertEqual(len(witnesses['chance']), 3)
        self.assertEqual(len(witnesses['control']), 2)
        self.assertEqual(len(witnesses['state']), 12)
        self.assertEqual(len(witnesses['exposure']), 12)


# ---- #11 and the TOP list -------------------------------------------------------------------------------------------


class BoundaryStatus(BuilderTestCase):
    def test_five_step_rule(self):
        d = mp.derive_boundary_status
        self.assertEqual(d(boundary(state_equal=False, discrepancies=['x']))[0], 'STATE_DIVERGED')
        self.assertEqual(d(boundary(discrepancies=['x'], refusal={'kind': 'B2_PROTOCOL', 'error': 1}))[0],
                         'MISMATCH')
        status, reason = d(boundary(delta=0, refusal={'kind': 'B2_PROTOCOL', 'error': 'unknown line'}))
        self.assertEqual((status, reason), ('B2_REFUSED', 'B2_PROTOCOL: unknown line'))
        self.assertEqual(d(boundary(delta=0, refusal={'kind': 'B2_LIMIT', 'error': 'x'}))[0], 'B2_LIMIT')
        self.assertEqual(d(boundary(delta=0), ('B2_REFUSED', 'B2_PROTOCOL: x'))[0], 'B2_REFUSED')
        self.assertEqual(d(boundary(delta=1)), ('EXACT', None))
        self.assertEqual(d(boundary(delta=0))[0], 'NOT_COMPARED')

    def test_device_status_is_never_copied(self):
        self.assertEqual(mp.derive_boundary_status(boundary(delta=0, device_status='EXACT'))[0], 'NOT_COMPARED')

    def test_comparison_after_refusal_is_inconsistent(self):
        with self.assertRaises(ValueError):
            mp.derive_boundary_status(boundary(delta=1), ('B2_REFUSED', 'B2_PROTOCOL: x'))

    def test_allowlist_needs_a_reviewed_statement(self):
        with self.assertRaises(ValueError):
            mp.check_boundary(boundary(allowlisted=[{'difference': 'x', 'irrelevance_statement_sha256': None}]),
                              'test')

    def test_capture_without_boundary_status_refuses_each_view_and_names_it_at_the_top(self):
        for e in self.docs['ledger']['entries']:
            del e['boundary']
        result = self.build()
        self.assertItemRefused(result, 'CAPTURE_LACKS_BOUNDARY_STATUS')
        self.assertEqual(codes(result).count('CAPTURE_LACKS_BOUNDARY_STATUS'), 12)
        self.assertEqual(list(result)[0], 'capture_must_record')
        self.assertEqual([f['field'] for f in result['capture_must_record']], ['ledger.entries[].boundary'])
        views = [v for lane in result['record_sections']['public']['lanes']
                 for o in OBS for v in lane['observers'][o]]
        self.assertTrue(all(v['status'] == 'NOT_COMPARED' and not v['compared'] and not v['state_equal']
                            for v in views))

    def test_boundary_must_be_joint_across_observers(self):
        self.docs['ledger']['entries'][6]['boundary'] = boundary(delta=0)
        self.assertRefused(self.build(), 'BOUNDARY_OBSERVER_DISAGREES')

    def test_b2_refusal_is_derived_at_its_boundary(self):
        for e in self.docs['ledger']['entries']:
            if e['lane_key'] == lane_key(0) and e['step'] == 0:
                e['boundary'] = boundary(delta=0, refusal={'kind': 'B2_PROTOCOL', 'error': 'unknown line'})
        result = self.build()
        views = result['record_sections']['public']['lanes'][0]['observers']['p1']
        self.assertEqual(views[1]['status'], 'B2_REFUSED')
        self.assertFalse(views[1]['compared'])
        self.assertIn('CASE_STEP_NOT_COMPARED', codes(result))     # never a case at an uncompared view

    def test_non_view_boundary_without_digests_is_named_at_the_top(self):
        del self.docs['ledger']['entries'][0]['owning_prefix_sha256']
        result = self.build()
        self.assertItemRefused(result, 'CAPTURE_LACKS_VIEW_DIGEST')
        self.assertEqual([f['field'] for f in result['capture_must_record']],
                         ['ledger.entries[non-VIEW].owning_prefix_sha256'])


# ---- The review's E.1 negatives -----------------------------------------------------------------------------------


class OmittedRequiredEvents(BuilderTestCase):
    def test_omitted_required_roll(self):
        self.docs['numerical_run']['lanes'][0]['chance'] = []
        self.assertItemRefused(self.build(), 'REQUIRED_EVENT_OMITTED')

    def test_inconsistent_threshold_even_when_witnessed(self):
        self.docs['numerical_run']['lanes'][0]['chance'][0]['draw'] = 150
        self.assertItemRefused(self.build(), 'THRESHOLD_INCONSISTENT')

    def test_unwitnessed_required_roll(self):
        self.docs['numerical_run']['lanes'][1]['chance'][0]['witnessed'] = False
        self.assertItemRefused(self.build(), 'CHANCE_UNWITNESSED')

    def test_required_event_disagrees_with_the_pinned_chance_contract(self):
        self.docs['run_input']['scenario_identity']['lanes'][0]['chance_plan'][0]['outcome'] = 'failure'
        self.assertRefused(self.build(), 'CHANCE_PLAN_DISAGREES')


class IncorrectMasks(BuilderTestCase):
    def test_tampered_mask_digest(self):
        self.docs['oracle_companion']['binding']['masks']['numeric_features'][1] = hx('another mask')
        self.assertRefused(self.build(), 'ORACLE_BINDING_MISMATCH')

    def test_oracle_built_without_exact_state(self):
        self.docs['oracle_companion']['binding'] = mp.expected_oracle_binding(False)
        self.assertRefused(self.build(), 'ORACLE_BINDING_MISMATCH')

    def test_exact_state_undeclared(self):
        del self.docs['run_input']['feature_masks']['exact_state']
        self.assertRefused(self.build(), 'EXACT_STATE_UNDECLARED')

    def test_reader_disagrees_on_exact_state(self):
        self.docs['run_input']['readers']['live_python']['feature_masks']['exact_state'] = False
        self.assertRefused(self.build(), 'EXACT_STATE_DISAGREES')
        with self.assertRaises(mp.BuildRefused) as caught:
            mp.construct_oracle(self.docs['run_input'])
        self.assertEqual(caught.exception.code, 'EXACT_STATE_DISAGREES')

    def test_constructed_oracle_is_the_t1_plan_with_substitute(self):
        oracle = mp.construct_oracle(fixture(self.root)['run_input'])
        self.assertEqual(oracle.binding, mp.expected_oracle_binding(True))
        self.assertIn('substitute', oracle.binding['groups'])
        self.assertEqual(oracle.identity, oracle.binding['identity'])
        self.assertEqual(json.loads(oracle.companion_bytes())['consumed'], [])

    def test_consumed_observer_input_missing(self):
        consumed = self.docs['oracle_companion']['consumed']
        consumed[:] = [c for c in consumed if c['step_id'] != CASE_STEP]
        self.assertItemRefused(self.build(), 'ORACLE_CONSUMED_INPUT_MISSING')

    def test_capture_bound_another_oracle(self):
        self.docs['capture']['source_bindings']['oracle'] = 'gpu_engine.proof_oracle.ExpectedView:' + hx('x')
        self.assertRefused(self.build(), 'ORACLE_IDENTITY_MISMATCH')

    def test_reducer_case_facts_beyond_the_mask(self):
        case = next(c for c in self.docs['reducer_report']['cases'] if c['case_id'] == CASE_RO)
        case['facts'] = [{'name': 'whole numeric', 'field': 'numeric_features', 'rows': None, 'columns': None}]
        self.assertItemRefused(self.build(), 'CASE_NOT_COVERED_BY_MASK')


class WrongReaderInput(BuilderTestCase):
    def test_reader_input_key_is_not_the_step_key(self):
        n = step_index(self.docs, CASE_STEP)
        self.docs['capture']['steps'][n]['metadata']['reader_input_keys']['wire_fold'] = hx('another input')
        self.assertItemRefused(self.build(), 'READER_INPUT_KEY_MISMATCH')

    def test_reordered_label_axis_with_matching_counts(self):
        live = self.docs['run_input']['live_python']
        live['source_census']['source_ordered_variants'][1][1].append({'set': 'd'})   # both species: 2 variants
        live['label_vocabulary']['source_binding_sha256'] = mp.canonical_sha256(live['source_census'])
        live['label_vocabulary']['species_variants'] = [['pikachu', 2], ['swalot', 2]]
        live['label_vocabulary_sha256'] = mp.canonical_sha256(live['label_vocabulary'])
        self.assertRefused(self.build(), 'LIVE_PYTHON_INPUT_MISMATCH')

    def test_backend_owner_is_not_the_observer(self):
        self.docs['ledger']['live_backends'][0]['owner'] = 1
        self.assertRefused(self.build(), 'LIVE_PYTHON_INPUT_MISMATCH')

    def test_backend_category_vocabulary_differs(self):
        self.docs['ledger']['live_backends'][3]['category_vocab_sha256'] = hx('other categories')
        self.assertRefused(self.build(), 'LIVE_PYTHON_INPUT_MISMATCH')

    def test_decision_frame_is_not_the_view_ordinal(self):
        self.docs['ledger']['entries'][6]['live_address']['frame'] = 1
        self.assertRefused(self.build(), 'LIVE_PYTHON_INPUT_MISMATCH')

    def test_unrecorded_live_backends_are_named_at_the_top(self):
        del self.docs['ledger']['live_backends']
        result = self.build()
        self.assertItemRefused(result, 'LIVE_PYTHON_ADDRESS_UNRECORDED')
        self.assertIn('ledger.live_backends', [f['field'] for f in result['capture_must_record']])


class WrongSource(BuilderTestCase):
    def test_producer_source_is_not_this_tree(self):
        self.docs['capture']['producer']['source_sha256'] = hx('another producer')
        self.assertRefused(self.build(), 'SOURCE_MISMATCH')

    def test_reader_source_is_not_this_tree(self):
        self.docs['capture']['reader_identities']['live_python']['source_sha256'] = hx('another reader')
        self.assertRefused(self.build(), 'SOURCE_MISMATCH')

    def test_missing_closure_file_is_a_refusal(self):
        (self.root / 'gpu_engine/proof_oracle.py').unlink()
        self.assertRefused(self.build(), 'SOURCE_CLOSURE_MISSING')

    def test_missing_live_adapter_is_a_refusal(self):
        (self.root / 'src/pokezero/v6_live_python_view.py').unlink()
        self.assertRefused(self.build(), 'SOURCE_CLOSURE_MISSING')

    def test_missing_probe_catalogs_are_a_refusal(self):
        (self.root / 'gpu_engine/effect_probes/probe.json').unlink()
        self.assertRefused(self.build(), 'SOURCE_CLOSURE_MISSING')

    def test_report_source_bindings_name_closure_files(self):
        result = self.build()
        bindings = result['record_sections']['three_reader']['report']['source_bindings']
        sources = result['record_sections']['sources']
        self.assertEqual(set(bindings), set(mpv.SOURCE_BINDING_NAMES))
        for name, value in bindings.items():
            path, _, digest = value.partition('@')
            self.assertEqual(path, mp.SOURCE_BINDING_PATHS[name])
            self.assertEqual(sources[path], digest)


class SwappedLane(BuilderTestCase):
    def test_capture_lanes_swapped(self):
        lanes = self.docs['ledger']['accounting']['lanes']
        a, b = lanes[lane_key(0)]['identity'], lanes[lane_key(1)]['identity']
        a['driver_sha256'], b['driver_sha256'] = b['driver_sha256'], a['driver_sha256']
        self.assertRefused(self.build(), 'SCENARIO_IDENTITY_MISMATCH')

    def test_numerical_lanes_swapped(self):
        lanes = self.docs['numerical_run']['lanes']
        lanes[0]['identity'], lanes[1]['identity'] = lanes[1]['identity'], lanes[0]['identity']
        self.assertRefused(self.build(), 'SCENARIO_IDENTITY_MISMATCH')

    def test_capture_identity_without_driver_and_force(self):
        for info in self.docs['ledger']['accounting']['lanes'].values():
            del info['identity']['driver_sha256'], info['identity']['force_sha256']
        result = self.build()
        self.assertRefused(result, 'CAPTURE_IDENTITY_INCOMPLETE')
        self.assertEqual([f['field'] for f in result['capture_must_record']],
                         ['ledger.accounting.lanes[].identity.driver_sha256',
                          'ledger.accounting.lanes[].identity.force_sha256'])

    def test_one_run_id_for_both_runs(self):
        self.docs['numerical_run']['run_id'] = RUN_ID
        self.assertRefused(self.build(), 'RUNS_NOT_SEPARATE')

    def test_run_ids_must_be_hex64(self):
        self.docs['ledger']['run_id'] = 'pub1'
        self.docs['execution']['public_run_id'] = 'pub1'
        self.assertRefused(self.build(), 'RUN_ID_NOT_HEX64')

    def test_case_on_a_lane_of_another_kind(self):
        case = next(c for c in self.docs['reducer_report']['cases'] if c['case_id'] == CASE_SC)
        case['lane_kind'] = 'random_order'
        self.assertItemRefused(self.build(), 'CASE_LANE_KIND_MISMATCH')


class IncompleteControls(BuilderTestCase):
    def test_control_on_a_refused_boundary(self):
        self.docs['run_input']['controls'][0]['step'] = 0
        self.assertItemRefused(self.build(), 'CONTROL_INCOMPLETE')

    def test_control_with_different_public_inputs(self):
        self.docs['run_input']['controls'][0]['lanes'] = [0, 1]
        self.assertItemRefused(self.build(), 'CONTROL_INCOMPLETE')

    def test_control_without_per_step_reducer_digests(self):
        del self.docs['reducer_report']['step_results']
        result = self.build()
        self.assertItemRefused(result, 'CONTROL_INCOMPLETE')
        self.assertIn('REDUCER_LACKS_PER_STEP_RESULTS', codes(result))
        self.assertEqual([f['field'] for f in result['reducer_must_record']], ['report.step_results'])

    def test_controls_name_their_steps(self):
        controls = self.build()['record_sections']['public']['controls']
        self.assertEqual([c['steps'] for c in controls], [[1, 1], [1, 1]])


class ImpossibleOrder(BuilderTestCase):
    def test_declared_order_contradicts_the_actual_first_mover(self):
        self.docs['run_input']['scenario_identity']['lanes'][0]['user_order'] = 'second'
        self.assertItemRefused(self.build(), 'ORDER_NOT_OBSERVED')

    def test_mixed_order_group_without_both_movers(self):
        self.docs['run_input']['mixed_order'] = [{'step': 1, 'lanes': [1, 2]}]
        self.assertItemRefused(self.build(), 'MIXED_ORDER_NOT_OBSERVED')

    def test_execution_never_observed(self):
        for lane in self.docs['run_input']['scenario_identity']['lanes']:
            lane['execution_witness']['outcome']['missed'] = True
        result = self.build()
        self.assertItemRefused(result, 'BRANCH_NOT_OBSERVED')
        self.assertIn('CASE_BEFORE_EXECUTION', codes(result))


class PostHocCaseNames(BuilderTestCase):
    def test_capture_names_an_undeclared_case(self):
        self.docs['capture']['steps'][0]['metadata']['case_ids'].append('t1.after_the_fact')
        self.assertRefused(self.build(), 'POST_HOC_CASE')

    def test_case_not_registered_in_the_reducer(self):
        self.docs['reducer_report']['cases'] = [c for c in self.docs['reducer_report']['cases']
                                                if c['case_id'] != CASE_RO]
        self.assertItemRefused(self.build(), 'CASE_NOT_REGISTERED')

    def test_partial_t1_is_never_whole_view(self):
        self.docs['run_input']['case_plan'][0]['whole_view'] = True
        self.assertRefused(self.build(), 'PARTIAL_T1_NOT_WHOLE_VIEW')

    def test_missing_oracle_output_is_not_reconstructed(self):
        n = step_index(self.docs, CASE_STEP)
        self.docs['reducer_report']['step_results'][n]['oracle_sha256'] = None
        self.assertItemRefused(self.build(), 'ORACLE_OUTPUT_MISSING')

    def test_one_case_per_address(self):
        self.docs['run_input']['case_plan'].append(copy.deepcopy(self.docs['run_input']['case_plan'][0]))
        self.assertRefused(self.build(), 'CASE_ADDRESS_REPEATS')


class CompiledCpuLabelledFinal(BuilderTestCase):
    def test_compiled_cpu_cannot_be_final(self):
        self.docs['execution'].update(compiled=True, compiled_functions=1, eager_step_calls=0)
        self.assertRefused(self.build('final'), 'FINAL_REQUIRES_COMPILED_GPU')

    def test_eager_gpu_cannot_be_final(self):
        self.docs['execution']['backend'] = 'gpu'
        self.assertRefused(self.build('final'), 'FINAL_REQUIRES_COMPILED_GPU')

    def test_unknown_backend_identity(self):
        self.docs['execution']['backend'] = 'tpu-ish'
        self.assertRefused(self.build(), 'EXECUTION_BACKEND_UNKNOWN')

    def test_eager_run_labelled_compiled(self):
        self.docs['execution']['compiled'] = True           # compiled_functions 0, eager_step_calls 2
        self.assertRefused(self.build(), 'EXECUTION_INCONSISTENT')

    def test_execution_without_admissions(self):
        self.docs['execution']['admissions'] = []
        self.assertRefused(self.build(), 'EXECUTION_ADMISSIONS_MISSING')

    def test_admission_outside_the_closure(self):
        self.docs['execution']['admissions'] = ['gpu_engine/ported/absent.json']
        self.assertRefused(self.build(), 'ADMISSION_NOT_IN_CLOSURE')

    def test_receipt_for_a_provisional_package_is_refused(self):
        package = mp.dump_package(self.build())
        receipt = Receipt(mpv.HARNESS_NAME, f'{mpv.RECORDS_DIR}/{FAMILY}.json', sha(package),
                          ENGINE_MECHANICS_REVISION, 'PROVEN')
        with self.assertRaises(mpv.MechanicProofRefused):
            mpv.verify_receipt('move', 'tackle', receipt)


class OutstandingConditionalObligations(BuilderTestCase):
    def setUp(self):
        super().setUp()
        self.docs['run_input']['obligations']['deferred'] = [
            {'name': 'conditional_reproof:W07:unrestricted form', 'wire_batch': 'W07'}]

    def test_final_with_deferred_obligations_refuses(self):
        self.docs['execution'].update(backend='gpu', compiled=True, compiled_functions=1, eager_step_calls=0)
        result = self.build('final')
        self.assertRefused(result, 'FINAL_WITH_OUTSTANDING_OBLIGATIONS')
        self.assertNotIn('FINAL_REQUIRES_COMPILED_GPU', codes(result))

    def test_provisional_package_lists_them(self):
        result = self.build()
        self.assertEqual(result['schema'], mp.PACKAGE_SCHEMA)
        self.assertEqual(result['deferred_obligations'], self.docs['run_input']['obligations']['deferred'])
        self.assertEqual(result['record_sections']['numerical']['deferred'],
                         ['conditional_reproof:W07:unrestricted form'])


# ---- Authentication, digests, the ledger and the reducer -----------------------------------------------------------


class Joins(BuilderTestCase):
    def test_input_digest_mismatch(self):
        inputs = encode(self.docs)
        inputs['capture'] = inputs['capture']._replace(sha256=hx('recorded elsewhere'))
        self.assertRefused(self.build(inputs=inputs), 'INPUT_DIGEST_MISMATCH')

    def test_reducer_reduced_another_capture(self):
        inputs = encode(self.docs)
        report = json.loads(inputs['reducer_report'].data)
        report['capture_sha256'] = hx('another capture')
        data = json.dumps(report).encode()
        inputs['reducer_report'] = mp.BuildInput('reducer_report', data, sha(data))
        self.assertRefused(self.build(inputs=inputs), 'CAPTURE_DIGEST_MISMATCH')

    def test_null_digest_forgery_with_no_blocks(self):
        self.docs['capture']['declaration_sha256'] = sha(b'null')
        self.assertRefused(self.build(), 'DECLARATION_MISMATCH')

    def test_declaration_over_another_base(self):
        self.docs['run_input']['declaration']['payload']['base'] = {'v5_sha256': hx('old base')}
        self.assertRefused(self.build(), 'DECLARATION_MALFORMED')

    def test_lost_boundary_is_a_gap(self):
        self.docs['ledger']['entries'] = [e for e in self.docs['ledger']['entries']
                                          if not (e['lane_key'] == lane_key(0) and e['step'] == 'initial'
                                                  and e['observer'] == 0)]
        self.assertRefused(self.build(), 'LEDGER_GAP')

    def test_reducer_counts_must_account_for_every_step(self):
        self.docs['reducer_report']['counts']['attempted'] = 9
        self.assertRefused(self.build(), 'REDUCER_ACCOUNTING')

    def test_early_exhaustion_is_named(self):
        self.docs['ledger']['accounting']['lanes'][lane_key(2)]['steps_executed'] = 0
        self.assertItemRefused(self.build(), 'EARLY_EXHAUSTION')


# ---- The builder's own shape --------------------------------------------------------------------------------------


class NoBypass(unittest.TestCase):
    def test_no_option_to_set_pass_or_bypass(self):
        params = set(inspect.signature(mp.build_package).parameters)
        self.assertEqual(params, {'mode', 'root', 'run_input', 'numerical_run', 'capture', 'ledger',
                                  'reducer_report', 'oracle_companion', 'execution'})
        self.assertEqual(mp.MODES, ('diagnostic', 'provisional', 'final'))

    def test_stdlib_only_at_import_time(self):
        tree = ast.parse(Path(mp.__file__).read_text())
        allowed = {'__future__', 'collections', 'hashlib', 'json', 'pathlib', 're', 'typing'}
        for node in tree.body:
            if isinstance(node, ast.Import):
                self.assertTrue({a.name.split('.')[0] for a in node.names} <= allowed, ast.dump(node))
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    self.assertEqual([a.name for a in node.names], ['mechanic_proof_verify'])
                else:
                    self.assertIn(node.module.split('.')[0], allowed)

    def test_oracle_groups_are_the_verifier_groups(self):
        self.assertEqual(tuple(proof_oracle.T1_GROUPS), mpv.ORACLE_GROUPS)

    def test_normalized_step(self):
        self.assertEqual(mp.normalized_step('initial'), 0)
        self.assertEqual(mp.normalized_step(0), 1)
        self.assertEqual(mp.normalized_step(4), 5)
        with self.assertRaises(ValueError):
            mp.normalized_step(-1)

    def test_comparison_key_is_the_verifiers(self):
        args = ('cv', 1, hx('req'), hx('prefix'), hx('tables'))
        self.assertEqual(mp.comparison_key(contract_version=args[0], observer_side=args[1],
                                           own_request_sha256=args[2], owning_prefix_sha256=args[3],
                                           table_selection_sha256=args[4]), mpv.comparison_key(*args))

    def test_declaration_digest_rejects_another_base(self):
        payload = mpv.declaration_payload(V5_BASE, [])
        self.assertEqual(mp.declaration_digest(payload, dict(V5_BASE)), mpv.declaration_sha256(V5_BASE, []))
        self.assertEqual(mp.declaration_digest(payload, dict(V5_BASE)), mp.canonical_sha256(payload))
        with self.assertRaises(ValueError):
            mp.declaration_digest(payload, dict(V5_BASE, contract_descriptor_sha256=hx('other')))
        with self.assertRaises(ValueError):          # not the verifier's canonical payload schema
            mp.declaration_digest(dict(payload, schema='pokezero.v6-declaration.v1'), dict(V5_BASE))


if __name__ == '__main__':
    unittest.main()
