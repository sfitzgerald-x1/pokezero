"""Generator and byte-for-byte verifier for Part 2's 20 kernel-witness fixtures.

Records all 20 JSON files under ``tests/fixtures/kernel_witness/`` (7 December
``24c80eef`` witness fixtures, 7 December ``24c80eef`` observation controls, and
6 April ``f76228a1`` inactive near-miss controls) directly from the committed
source probes in ``gpu_engine/pin_gate_scenarios/`` through
``gpu_engine/effect_probe.cjs`` on the two pinned Showdown checkouts.

Usage::

    # Regenerate all 20 fixtures in memory and verify byte-for-byte equality
    # against tests/fixtures/kernel_witness/ (masking only non-semantic |t:|
    # lines if any ever appear):
    PYTHONPATH=src:. python -m tests.record_part2_kernel_witness_fixtures --check

    # Rewrite tests/fixtures/kernel_witness/*.json in place:
    PYTHONPATH=src:. python -m tests.record_part2_kernel_witness_fixtures --write
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

from gpu_engine import effect_probe as probe
from pokezero import replay_rules as rr
from pokezero.local_showdown import checkout_simulator_revision

ROOT = Path(__file__).resolve().parents[1]
FIXTURE_DIR = ROOT / 'tests' / 'fixtures' / 'kernel_witness'
TAPE_KEYS = ('draws', 'effect', 'phazing', 'secondary', 'shed_skin', 'sleep_talk')
# The current tape generation: the two newest appended ChanceInputs streams as well (freeze ruling B.1). The five
# witnesses whose double-faint step suspends its turn, and their observation controls, are recorded with it; every
# other input-bearing fixture keeps TAPE_KEYS, so --check stays byte-exact for all twenty files. Wave 10's item_pick is not
# saved: _kernel_witness_tape.py supplies it where no flavour berry is in the battle.
CURRENT_TAPE_KEYS = TAPE_KEYS + ('random_power', 'residual_ties')
CURRENT_GENERATION = frozenset({
    'simultaneous_weather.json', 'simultaneous_weather_control.json',
    'forecast_with_suppressor.json', 'forecast_with_suppressor_control.json',
    'tied_switch_in_sorts.json', 'tied_switch_in_sorts_control.json',
    'spikes_ko_replacement.json', 'spikes_ko_replacement_control.json',
    'entry_ability_after_hazard_ko.json', 'entry_ability_after_hazard_ko_control.json',
})


def tape_keys_for(filename: str) -> tuple[str, ...]:
    """The tape streams saved for one fixture file."""
    return CURRENT_TAPE_KEYS if filename in CURRENT_GENERATION else TAPE_KEYS


# Each spec: (filename, field, revision_role, source_probe_relpath, assignment_filter, script_override, include_inputs)
# revision_role: 'successor' (24c80eef, POKEZERO_ENGINE_SHOWDOWN_ROOT) or 'champion' (f76228a1, POKEZERO_SHOWDOWN_ROOT)
SPECS: tuple[tuple[str, str, str, str, dict[str, int] | None, dict[int, list[str]] | None, bool], ...] = (
    # ---- 7 December witness fixtures ----
    (
        'white_herb_entry_drop.json',
        'white_herb_entry_drop',
        'successor',
        'gpu_engine/pin_gate_scenarios/pin_whiteherb_intimidate_switch.json',
        None,
        None,
        True,
    ),
    (
        'simultaneous_weather.json',
        'simultaneous_weather',
        'successor',
        'gpu_engine/pin_gate_scenarios/pin_weather_df_drizzle_vs_drought.json',
        None,
        None,
        True,
    ),
    (
        'forecast_with_suppressor.json',
        'forecast_with_suppressor',
        'successor',
        'gpu_engine/pin_gate_scenarios/pin_forecast_df_cloudnine_rain.json',
        None,
        None,
        True,
    ),
    (
        'tied_switch_in_sorts.json',
        'tied_switch_in_sorts',
        'successor',
        'gpu_engine/pin_gate_scenarios/pin_eqspeed_df_weather.json',
        {'entry': 1, 'dmg': 0},
        None,
        True,
    ),
    (
        'spikes_ko_replacement.json',
        'spikes_ko_replacement',
        'successor',
        'gpu_engine/pin_gate_scenarios/pin_spikes_ko_df_drizzle.json',
        None,
        None,
        True,
    ),
    (
        'entry_ability_after_hazard_ko.json',
        'entry_ability_after_hazard_ko',
        'successor',
        'gpu_engine/pin_gate_scenarios/pin_n14_df_faster_intimidate_spikes_ko.json',
        None,
        None,
        True,
    ),
    (
        'sleep_skipped_time_refund.json',
        'sleep_skipped_time_refund',
        'successor',
        'gpu_engine/pin_gate_scenarios/pin_slp_skipped_time_snorlax_rest.json',
        None,
        None,
        True,
    ),
    # ---- 7 December observation controls ----
    (
        'white_herb_entry_drop_control.json',
        'white_herb_entry_drop',
        'successor',
        'gpu_engine/pin_gate_scenarios/pin_whiteherb_intimidate_switch.json',
        {'dmg': 15},
        None,
        True,
    ),
    (
        'simultaneous_weather_control.json',
        'simultaneous_weather',
        'successor',
        'gpu_engine/pin_gate_scenarios/pin_weather_df_sandstream_vs_drizzle.json',
        None,
        None,
        True,
    ),
    (
        'forecast_with_suppressor_control.json',
        'forecast_with_suppressor',
        'successor',
        'gpu_engine/pin_gate_scenarios/pin_forecast_df_cloudnine_sun.json',
        None,
        None,
        True,
    ),
    (
        'tied_switch_in_sorts_control.json',
        'tied_switch_in_sorts',
        'successor',
        'gpu_engine/pin_gate_scenarios/pin_eqspeed_df_weather.json',
        {'entry': 1, 'dmg': 15},
        None,
        True,
    ),
    (
        'spikes_ko_replacement_control.json',
        'spikes_ko_replacement',
        'successor',
        'gpu_engine/pin_gate_scenarios/pin_spikes_ko_df_drought.json',
        None,
        None,
        True,
    ),
    (
        'entry_ability_after_hazard_ko_control.json',
        'entry_ability_after_hazard_ko',
        'successor',
        'gpu_engine/pin_gate_scenarios/pin_n14_df_faster_intimidate_spikes_ko.json',
        {'dmg0': 15, 'dmg1': 15},
        None,
        True,
    ),
    (
        'sleep_skipped_time_refund_control.json',
        'sleep_skipped_time_refund',
        'successor',
        'gpu_engine/pin_gate_scenarios/pin_slp_skipped_time_snorlax_rest.json',
        None,
        {2: ['move 3', 'move 2']},
        True,
    ),
    # ---- 6 April inactive near-miss controls ----
    (
        'white_herb_entry_drop_inactive.json',
        'white_herb_entry_drop',
        'champion',
        'gpu_engine/pin_gate_scenarios/pin_whiteherb_intimidate_switch.json',
        None,
        None,
        False,
    ),
    (
        'simultaneous_weather_inactive.json',
        'simultaneous_weather',
        'champion',
        'gpu_engine/pin_gate_scenarios/pin_weather_df_drizzle_vs_drought.json',
        None,
        None,
        False,
    ),
    (
        'forecast_with_suppressor_inactive.json',
        'forecast_with_suppressor',
        'champion',
        'gpu_engine/pin_gate_scenarios/pin_forecast_df_cloudnine_rain.json',
        None,
        None,
        False,
    ),
    (
        'tied_switch_in_sorts_inactive.json',
        'tied_switch_in_sorts',
        'champion',
        'gpu_engine/pin_gate_scenarios/pin_eqspeed_df_weather.json',
        {'entry': 1, 'dmg': 0},
        None,
        False,
    ),
    (
        'spikes_ko_replacement_inactive.json',
        'spikes_ko_replacement',
        'champion',
        'gpu_engine/pin_gate_scenarios/pin_spikes_ko_df_drizzle.json',
        None,
        None,
        False,
    ),
    (
        'entry_ability_after_hazard_ko_inactive.json',
        'entry_ability_after_hazard_ko',
        'champion',
        'gpu_engine/pin_gate_scenarios/pin_n14_df_faster_intimidate_spikes_ko.json',
        None,
        None,
        False,
    ),
)


def _extract_outcome(field: str, steps: list[dict]) -> dict:
    """Project the discriminating consequence keys from Showdown step snapshots."""
    if field == 'white_herb_entry_drop':
        s0 = steps[0]['snapshot']
        return {'target_hp_after_step0': int(s0['sides'][1]['mons'][1]['hp'])}
    if field == 'simultaneous_weather':
        s2, s3 = steps[2]['snapshot'], steps[3]['snapshot']
        return {
            'weather_after_entry': str(s2['weather']),
            'hp_after_exchange': [
                int(s3['sides'][0]['mons'][1]['hp']),
                int(s3['sides'][1]['mons'][1]['hp']),
            ],
        }
    if field == 'forecast_with_suppressor':
        s2, s3 = steps[2]['snapshot'], steps[3]['snapshot']
        raw_types = s2['sides'][0]['mons'][1]['transform']['types']
        return {
            'castform_types_after_entry': [str(t).lower() for t in raw_types],
            'target_hp_after_weatherball': int(s3['sides'][1]['mons'][1]['hp']),
        }
    if field == 'tied_switch_in_sorts':
        s2, s3 = steps[2]['snapshot'], steps[3]['snapshot']
        return {
            'weather_after_entry_tie1': str(s2['weather']),
            'hp_after_exchange_tie1': [
                int(s3['sides'][0]['mons'][1]['hp']),
                int(s3['sides'][1]['mons'][1]['hp']),
            ],
        }
    if field == 'spikes_ko_replacement':
        s5, s6 = steps[5]['snapshot'], steps[6]['snapshot']
        return {
            'active_after_ko': [int(s5['sides'][0]['active']), int(s5['sides'][1]['active'])],
            'weather_after_replacement': str(s6['weather']),
            'p2_entrant_hp_after_replacement': int(s6['sides'][1]['mons'][1]['hp']),
        }
    if field == 'entry_ability_after_hazard_ko':
        s6, s7 = steps[6]['snapshot'], steps[7]['snapshot']
        return {
            'replacement_boosts_after_entry': [int(x) for x in s6['sides'][1]['mons'][2]['boosts']],
            'faster_entrant_hp_after_exchange': int(s7['sides'][0]['mons'][1]['hp']),
        }
    if field == 'sleep_skipped_time_refund':
        s3 = steps[3]['snapshot']
        return {'bench_sleep_time_after_switch_out': int(s3['sides'][0]['mons'][0]['status_time'])}
    raise ValueError(f'unknown field {field!r}')


def _select_case(cases: list[dict], assignment_filter: dict[str, int] | None) -> dict:
    if assignment_filter is None:
        return cases[0]
    for c in cases:
        if all(c['assignment'].get(k) == v for k, v in assignment_filter.items()):
            return c
    raise ValueError(f'no case matching assignment {assignment_filter!r}')


def _normalize_log(raw: list[str]) -> list[str]:
    """Drop non-semantic ``|t:|`` wall-clock lines and keep the exact secret HP line of each ``|split|`` pair."""
    out: list[str] = []
    i = 0
    while i < len(raw):
        line = raw[i]
        if line.startswith('|t:|'):
            i += 1
            continue
        if line.startswith('|split|'):
            if i + 1 < len(raw):
                out.append(raw[i + 1])
            i += 3
            continue
        out.append(line)
        i += 1
    return out


def _record_one(
    sd: probe.Showdown,
    *,
    field: str,
    revision: str,
    relpath: str,
    assignment_filter: dict[str, int] | None,
    script_override: dict[int, list[str]] | None,
    include_inputs: bool,
    root: Path = ROOT,
    tape_keys: tuple[str, ...] = TAPE_KEYS,
) -> dict:
    path = root / relpath
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    sc = copy.deepcopy(probe.load_scenario(path))
    if script_override:
        for step_idx, choices in script_override.items():
            sc['script'][step_idx] = list(choices)
    prep = sd.ask(cmd='prepare', teams=sc['teams'])
    case = _select_case(probe.enumerate_cases(sc), assignment_filter)
    init_tie = probe.step_inputs(sc, case, 0)[1]['initial_tie']
    started = sd.ask(
        cmd='start',
        format=sc['format'],
        seed=sc['seed'],
        cases=1,
        sets=prep['sets'],
        initial_ties=[init_tie],
    )
    if 'detectors' not in started:
        # The effect probe returns per-case detector logs only from the layer that adds them (part 3); below it the
        # fixtures cannot be regenerated or compared, and the run stops by name rather than on a missing key.
        raise SystemExit('KERNEL_WITNESS_FIXTURES_REQUIRE_DETECTORS: the effect probe on this tree returns no per-case '
                         'detectors; regenerate and compare these fixtures on a tree that includes part 3 (or the final tree)')
    init_log = list(started['detectors'][0]['log'])
    init_snapshot = started['snapshots'][0]
    recorded_steps: list[dict] = []
    input_steps: list[dict] = []
    for step_idx, script in enumerate(sc['script']):
        body, aux = probe.step_inputs(sc, case, step_idx)
        prev_snap = recorded_steps[-1]['snapshot'] if recorded_steps else init_snapshot
        resuming = bool(prev_snap.get('residual_pending'))
        if resuming and recorded_steps:
            prev = recorded_steps[-1]
            # Every stream the step sent is re-sent (Gen 3 wave 10's item_pick, which no fixture saves, included).
            body = {k: prev['tape'][k] for k in body}
            aux = dict(prev['aux'], entry_ties=aux['entry_ties'])
        tape = dict(
            schema=probe.TAPE_SCHEMA,
            nonce=f'gen:{field}:{step_idx}',
            **body,
            entry_ties=list(aux['entry_ties']),
            resuming=resuming,
        )
        choices = list(script)
        reply = sd.ask(cmd='step', tapes=[tape], choices=[choices], live=[True])
        res = reply['results'][0]
        if res['error'] is not None:
            raise RuntimeError(f'{field} step {step_idx} simulator error: {res["error"]!r}')
        recorded_steps.append(dict(
            step=step_idx,
            tape=tape,
            aux=aux,
            log=list(res['detector']['log']),
            snapshot=res['snapshot'],
        ))
        input_steps.append(dict(
            step=step_idx,
            choices=choices,
            aux=dict(entry_ties=list(aux['entry_ties']), initial_tie=int(aux['initial_tie'])),
            tape={k: body[k] for k in tape_keys},
        ))

    raw_log = list(init_log)
    for st in recorded_steps:
        raw_log.extend(st['log'])
    full_log = _normalize_log(raw_log)

    provenance: dict = dict(
        cases=[case['case_id']],
        revision=revision,
        source_probe=relpath,
        source_probe_sha256=sha,
        tool='gpu_engine/effect_probe.cjs',
    )
    if script_override:
        provenance['script_override'] = {str(k): list(v) for k, v in script_override.items()}

    doc: dict = dict(
        field=field,
        revision=revision,
        value=getattr(rr.described_rules(revision), field),
        provenance=provenance,
        log=full_log,
        outcome=_extract_outcome(field, recorded_steps),
    )
    if include_inputs:
        doc['inputs'] = dict(
            args=[],
            kwargs=dict(
                source_probe=relpath,
                source_probe_sha256=sha,
                cases=[dict(
                    case_id=case['case_id'],
                    assignment=dict(case['assignment']),
                    initial_tie=int(init_tie),
                    steps=input_steps,
                )],
            ),
        )
    return doc


def _mask_wall_clock(doc: dict) -> dict:
    masked = dict(doc)
    if 'log' in masked and isinstance(masked['log'], list):
        masked['log'] = [line for line in masked['log'] if not line.startswith('|t:|')]
    return masked


def generate_all(*, node: str, dec_root: str, apr_root: str, root: Path = ROOT) -> dict[str, bytes]:
    revisions = {
        'successor': (dec_root, rr.SUCCESSOR_REVISION),
        'champion': (apr_root, rr.CHAMPION_REVISION),
    }
    for role, (sd_root, expected_rev) in revisions.items():
        observed = checkout_simulator_revision(sd_root)
        if observed != expected_rev:
            raise RuntimeError(
                f'{role} Showdown checkout at {sd_root!r} is {observed!r}, expected {expected_rev!r}'
            )

    sessions = {
        role: probe.Showdown(node, sd_root)
        for role, (sd_root, _) in revisions.items()
    }
    rendered: dict[str, bytes] = {}
    try:
        for filename, field, role, relpath, assignment_filter, script_override, include_inputs in SPECS:
            _, revision = revisions[role]
            doc = _record_one(
                sessions[role],
                field=field,
                revision=revision,
                relpath=relpath,
                assignment_filter=assignment_filter,
                script_override=script_override,
                include_inputs=include_inputs,
                root=root,
                tape_keys=tape_keys_for(filename),
            )
            rendered[filename] = (json.dumps(doc, indent=2, sort_keys=True) + '\n').encode('utf-8')
    finally:
        for sd in sessions.values():
            sd.close()
    return rendered


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check', action='store_true', help='Regenerate all 20 fixtures and compare against committed files.')
    mode.add_argument('--write', action='store_true', help='Regenerate and overwrite all 20 fixtures in place.')
    parser.add_argument('--node', default=os.environ.get('A_NODE') or os.environ.get('NODE') or shutil.which('node'))
    parser.add_argument('--dec-root', default=os.environ.get('POKEZERO_ENGINE_SHOWDOWN_ROOT'))
    parser.add_argument('--apr-root', default=os.environ.get('POKEZERO_SHOWDOWN_ROOT'))
    args = parser.parse_args(argv)

    if not args.node:
        raise SystemExit('node executable is required (--node or A_NODE/NODE/PATH)')
    if not args.dec_root:
        raise SystemExit('December Showdown root is required (--dec-root or POKEZERO_ENGINE_SHOWDOWN_ROOT)')
    if not args.apr_root:
        raise SystemExit('April Showdown root is required (--apr-root or POKEZERO_SHOWDOWN_ROOT)')

    rendered = generate_all(node=args.node, dec_root=args.dec_root, apr_root=args.apr_root)

    if args.write:
        FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
        for filename, payload in sorted(rendered.items()):
            (FIXTURE_DIR / filename).write_bytes(payload)
            print(f'WROTE {filename} sha256={hashlib.sha256(payload).hexdigest()}')
        return 0

    mismatches: list[str] = []
    exact = 0
    masked_only = 0
    for filename, payload in sorted(rendered.items()):
        path = FIXTURE_DIR / filename
        if not path.is_file():
            mismatches.append(f'{filename}: missing on disk')
            continue
        committed = path.read_bytes()
        if committed == payload:
            exact += 1
            print(f'EXACT {filename} sha256={hashlib.sha256(payload).hexdigest()}')
            continue
        if _mask_wall_clock(json.loads(committed)) == _mask_wall_clock(json.loads(payload)):
            masked_only += 1
            print(f'MASKED_T_ONLY {filename} sha256={hashlib.sha256(payload).hexdigest()}')
            continue
        mismatches.append(
            f'{filename}: byte mismatch (committed={hashlib.sha256(committed).hexdigest()[:12]}, '
            f'regenerated={hashlib.sha256(payload).hexdigest()[:12]})'
        )
    if mismatches:
        for msg in mismatches:
            print(f'MISMATCH {msg}', file=sys.stderr)
        return 1
    print(f'REGEN_COMPARE_OK: {len(rendered)}/{len(SPECS)} verified (exact={exact}, masked_t_only={masked_only})')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
