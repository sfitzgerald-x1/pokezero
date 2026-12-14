"""The witness probe with one registered exclusion: a fainted slot's current ability in the Transform field set.

Run it exactly as the probe: python -m gpu_engine.effect_probe_faint_ability <effect_probe arguments>.

WHAT IS EXCLUDED, and nothing else. In the Transform field set (a scenario's require_fields 'transform',
effect_probe.transform_fields), the single field 'ability', only for a slot that is fainted on BOTH sides of the
comparison: the simulator's snapshot says fainted and the engine's HP is at most 0. Every other Transform field of
that slot, and every ordinary field (hp, fainted, item, the knocked-off mark, pp, ...), is still compared. A slot fainted on
one side only is not excluded (its 'fainted' field then differs anyway). Each completed run writes the count of excluded
cells, and how many of them differed, to <out>/faint_ability_exclusion.json (refusing to overwrite an existing receipt)
and prints it.

WHY. A pre-existing engine defect, recorded in the known gaps with a follow-up fix. When a Pokemon that acquired an
ability in battle (by Trace) faints, the simulator restores ability = baseAbility:
  faintMessages -> pokemon.clearVolatile(false): sim/battle.ts:2629 and sim/pokemon.ts:1545 at 24c80eef;
  sim/battle.ts:2576 and sim/pokemon.ts:1523 at f76228a1 (the same code at both revisions).
The engine's faint handler mirrors clearVolatile(false) for boosts and infatuation only (transition.py:240,
_clear_fainted_boosts; the step-end faint clears at transition.py:3105-3129 add the volatile counters and a
transformed active's revert), so a fainted slot that is not transformed keeps the acquired ability. Only the switch-out
path restores base_ability (entry.py:88-90).

CONSUMER IMPACT. No identified effect on qualifying gameplay or model observations (own observation columns read
base_ability and foe columns come from the wire; mechanics and the 40,000-pair state gate read live actives or gate on
hp > 0). Conservative and off-model consumers do read the field: whole-party qualification
(engine_weather_speed_profile.py:185-192,239-252; engine_thunder_wave_callbacks.py:213,335), the optional search guard
(depthn_guard_inputs.py:177-187, off by default), native/constructor correspondence (future_state.py:460,552;
source_provenance.py:383), and off-model regression/table tags (v2e_regress.py:502-503,576-577,602,735,781;
table_gate_world.py:562).

GUARD. The exclusion wraps effect_probe.transform_fields by name, resets its counters and restores the wrapped function
on every invocation, and never overwrites an existing receipt or creates --out on failure. It refuses to run unless
transform_fields and compare_lane are byte-identical to the reviewed source it was written against (sha256 of each
function's source segment), so an edit to the probe cannot silently widen or move it.
"""
from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

from . import effect_probe as probe

# sha256 of each function's source segment in gpu_engine/effect_probe.py (ast.get_source_segment).
REVIEWED = {
    'transform_fields': '9f42feaa29c5311e579ae8218cb79564a6e0238a690ab0d2a85a070b2319dcb3',
    'compare_lane': 'fe3eb7086127775ea8abc42e114cd07ebacdfbdcdd4946a852cfa5c227376730',
}
FIELD = 'ability'
RECEIPT = 'faint_ability_exclusion.json'
COUNTS = {'excluded_cells': 0, 'excluded_differing': 0}


def _check_reviewed():
    source = Path(probe.__file__).read_text()
    found = {node.name: hashlib.sha256(ast.get_source_segment(source, node).encode()).hexdigest()
             for node in ast.parse(source).body if isinstance(node, ast.FunctionDef) and node.name in REVIEWED}
    if found != REVIEWED:
        raise SystemExit(f'faint-ability exclusion: effect_probe differs from the reviewed source it wraps: {found}')


def _fainted(view, mon, side, slot):
    return bool(mon['fainted']) and int(view['hp'][side, slot]) <= 0


def transform_fields(view, mon, vocab, side, slot, *, _reviewed=probe.transform_fields, counts=None):
    out = _reviewed(view, mon, vocab, side, slot)
    if FIELD in out and _fainted(view, mon, side, slot):
        want, got = out.pop(FIELD)
        target = COUNTS if counts is None else counts
        target['excluded_cells'] += 1
        target['excluded_differing'] += int(want != got)
    return out


def _out_dir(argv):
    out = None
    for i, a in enumerate(argv):
        if a == '--':break
        if a == '--out' and i + 1 < len(argv):out = Path(argv[i + 1])
        elif a.startswith('--out='):out = Path(a.split('=', 1)[1])
    return out


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    _check_reviewed()
    out = _out_dir(argv)
    existed_before = out is not None and out.exists()
    original = probe.transform_fields
    counts = {'excluded_cells': 0, 'excluded_differing': 0}
    COUNTS.update(counts)

    def _wrapped(view, mon, vocab, side, slot):
        return transform_fields(view, mon, vocab, side, slot, _reviewed=original, counts=counts)

    probe.transform_fields = _wrapped
    try:
        code = probe.main(argv)
    finally:
        probe.transform_fields = original
        COUNTS.update(counts)
    record = dict(exclusion='transform field "ability" on slots fainted in both the simulator and the engine',
                  registration='gpu_engine/effect_probe_faint_ability.py', **counts)
    if out is not None:
        if existed_before:
            raise FileExistsError(f'{out} existed before run; refusing to write {RECEIPT}')
        with (out / RECEIPT).open('x') as handle:
            handle.write(json.dumps(record, indent=1) + '\n')
    print(json.dumps(record), flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
