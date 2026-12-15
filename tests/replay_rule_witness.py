"""Witness helpers for the replay-rule enrolment: the engine step's own rules, revision-invariant sites and wire folds.

Each helper owns its assertion. A witness test is a method decorated with one of the three decorators below. The
decorator registers the test (by its unittest id) with what it witnesses, and wraps it so that the test succeeds
only if the helper's assertion ran to completion inside it. The enrolment test discovers the registered tests,
runs them with the standard unittest runner and compares the roster of discovered witnesses with the roster that
executed successfully, without skips.

kernel_witness(field, scenario=...)
    The test returns `engine_outcome`, the engine step's result on the scenario's inputs (it runs the real step).
    The helper checks the scenario file's digest against KERNEL_WITNESSES, its recorded simulator revision against
    the engine's, and its declared field; requires the field's activation predicate to hold on the recorded
    simulator log (the scenario really exercised this rule); and compares the field's discriminating consequence
    in the engine outcome with the simulator's recorded truth. The engine's registry value for the field must
    equal the scenario's declared value. A scenario recorded for another rule is refused.

kernel_census(field)
    For a rule the admitted format cannot reach. The test returns the census: the admitted source's rows that
    could reach the rule (it must be empty) and the source digest. The helper checks the digest against the
    registered one, so a changed source reopens the question rather than passing silently.

revision_invariant_witness(site, callable)
    The test returns a RevisionInvariantCase. The helper resolves the registered production callable by its
    dotted path and checks the test used that very object; reads both simulator checkouts itself; checks that
    the discriminating case's recorded raw outcomes differ between the revisions while the site's outputs are
    equal to each other and to the independently expected output; and checks the positive control: a change
    in the site's genuine input changes its output to the control's expected value.

wire_fold_witness(site, callable, upstream, upstream_callable, field)
    The test returns a WireFoldCase. The helper resolves both production callables; obtains the upstream's
    decision at each described revision through the real registry records; feeds each decision to the site
    with every other input held fixed; and requires the site's exact expected output for each decision.
"""
from __future__ import annotations

import copy
import functools
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any, Callable, NamedTuple

from pokezero import replay_rules as rr

ROOT = Path(__file__).resolve().parents[1]
SCENARIO_DIR = ROOT / 'tests' / 'fixtures' / 'kernel_witness'
ROOT_VARIABLES = ('POKEZERO_SHOWDOWN_ROOT', 'POKEZERO_ENGINE_SHOWDOWN_ROOT')

# test id -> (kind, key); filled by the decorators at import.
REGISTERED: dict[str, tuple[str, Any]] = {}
# test ids whose helper assertion completed in this process.
EXECUTED: set[str] = set()

# field -> (activation predicate over the recorded simulator log, consequence keys compared with the engine).
# A field's predicate states, from the simulator's own protocol lines, that the rule really fired; it is
# reviewed with the witness that first needs it. A field without one cannot be witnessed.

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
            for line in seg:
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
                        # Confirm the holder attacks afterwards in the same turn.
                        idx = seg.index(line)
                        if any(l.startswith(f'|move|{intimidated}:') for l in seg[idx + 1:]):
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


ACTIVATION: dict[str, tuple[Callable[[list[str]], bool], tuple[str, ...]]] = {
    'white_herb_entry_drop': (
        _activated_white_herb_entry_drop,
        ('holder_item_after_step0', 'holder_boosts_after_step0', 'target_hp_after_step0'),
    ),
    'simultaneous_weather': (
        _activated_simultaneous_weather,
        ('weather_after_entry', 'hp_after_exchange'),
    ),
    'forecast_with_suppressor': (
        _activated_forecast_with_suppressor,
        ('castform_types_after_entry', 'target_hp_after_weatherball'),
    ),
    'tied_switch_in_sorts': (
        _activated_tied_switch_in_sorts,
        ('weather_by_tie_order', 'hp_by_tie_order'),
    ),
    'spikes_ko_replacement': (
        _activated_spikes_ko_replacement,
        ('active_after_ko', 'requested_seats_after_ko', 'active_after_replacement',
         'weather_after_replacement', 'p2_entrant_hp_after_replacement'),
    ),
    'entry_ability_after_hazard_ko': (
        _activated_entry_ability_after_hazard_ko,
        ('replacement_boosts_after_entry', 'faster_entrant_hp_after_exchange'),
    ),
    'sleep_skipped_time_refund': (
        _activated_sleep_skipped_time_refund,
        ('bench_sleep_time_after_switch_out', 'active_sleep_time_after_reentry'),
    ),
}


class WitnessError(AssertionError):
    pass


def _test_id(case) -> str:
    return case.id()


def _register(kind, key):
    def decorate(method):
        @functools.wraps(method)
        def run(case):
            outcome = method(case)
            _HELPERS[kind](case, key, outcome)
            EXECUTED.add(_test_id(case))
        run.__witness__ = (kind, key)
        return run
    return decorate


# ---- the engine step's own rules -------------------------------------------------------------------------------

def scenario_path(name) -> Path:
    return SCENARIO_DIR / name


def scenario_digest(name) -> str:
    return hashlib.sha256(scenario_path(name).read_bytes()).hexdigest()


def load_scenario(name) -> dict:
    return json.loads(scenario_path(name).read_text())


def kernel_witness(field, scenario):
    """Decorate a test that runs the engine step on a recorded scenario and returns the engine outcome (a dict)."""
    return _register('kernel', (field, scenario))


def _kernel(case, key, engine_outcome):
    field, name = key
    from tests import replay_rule_enrolment as table
    entry = table.KERNEL_WITNESSES.get(field)
    if not (isinstance(entry, tuple) and len(entry) == 3 and entry[0] == name):
        raise WitnessError(f'{field}: KERNEL_WITNESSES does not bind the scenario {name}')
    _, digest, expected_value = entry
    if scenario_digest(name) != digest:
        raise WitnessError(f'{field}: the scenario {name} does not match its registered digest')
    scenario = load_scenario(name)
    if scenario.get('field') != field:
        raise WitnessError(f'{field}: the scenario {name} was recorded for {scenario.get("field")!r}')
    if scenario.get('revision') != rr.ENGINE_REVISION:
        raise WitnessError(f'{field}: the scenario was recorded at {scenario.get("revision")}, the engine is at '
                           f'{rr.ENGINE_REVISION}')
    if getattr(rr.engine_rules(), field) != expected_value or scenario.get('value') != expected_value:
        raise WitnessError(f'{field}: the registry, the scenario and the map disagree on the value')
    if field not in ACTIVATION:
        raise WitnessError(f'{field}: no activation predicate is registered for this rule')
    activated, keys = ACTIVATION[field]
    if not activated(list(scenario['log'])):
        raise WitnessError(f'{field}: the recorded simulator log does not show this rule firing')
    if not isinstance(engine_outcome, dict):
        raise WitnessError(f'{field}: the witness must return the engine outcome as a dict')
    truth = scenario['outcome']
    for k in keys:
        if k not in engine_outcome or k not in truth:
            raise WitnessError(f'{field}: the consequence {k!r} is missing from the engine outcome or the record')
        if engine_outcome[k] != truth[k]:
            raise WitnessError(f'{field}: the engine gives {k}={engine_outcome[k]!r}, the simulator recorded '
                               f'{truth[k]!r}')


def kernel_census(field):
    """Decorate a test that returns (rows that could reach the rule, sha256 of the admitted source)."""
    return _register('census', field)


def _census(case, field, outcome):
    from tests import replay_rule_enrolment as table
    entry = table.KERNEL_WITNESSES.get(field)
    if not (isinstance(entry, tuple) and len(entry) == 3 and entry[0] == 'census'):
        raise WitnessError(f'{field}: KERNEL_WITNESSES does not declare a census')
    rows, digest = outcome
    if digest != entry[2]:
        raise WitnessError(f'{field}: the admitted source changed ({digest}); the census must be reviewed again')
    if rows:
        raise WitnessError(f'{field}: the admitted source can reach this rule: {list(rows)[:5]}')


# ---- revision-invariant sites ---------------------------------------------------------------------------------

def resolve(dotted):
    """The object a dotted path names: module.attr[.attr...]."""
    parts = dotted.split('.')
    for cut in range(len(parts) - 1, 0, -1):
        try:
            obj = importlib.import_module('.'.join(parts[:cut]))
        except ImportError:
            continue
        for name in parts[cut:]:
            obj = getattr(obj, name)
        return obj
    raise WitnessError(f'cannot resolve {dotted}')


def _module_path(obj):
    module = importlib.import_module(obj.__module__)
    return Path(module.__file__).resolve().relative_to(ROOT).as_posix()


def _check_callable(site, dotted, used):
    production = resolve(dotted)
    if used is not production:
        raise WitnessError(f'the witness used {used!r}, not the registered production callable {dotted}')
    if _module_path(production) != site:
        raise WitnessError(f'{dotted} is defined in {_module_path(production)}, not in the site {site}')
    return production


def _head(root):
    try:
        return subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], check=True, capture_output=True,
                              text=True, timeout=60).stdout.strip()
    except Exception:
        return None


def simulator_checkouts():
    """{revision: checkout} for the described revisions; both must be present."""
    roots = {}
    for variable in ROOT_VARIABLES:
        root = os.environ.get(variable)
        if root and Path(root).is_dir():
            head = _head(root)
            if head in rr.DESCRIBED_REVISIONS:
                roots[head] = Path(root)
    missing = [r for r in rr.DESCRIBED_REVISIONS if r not in roots]
    if missing:
        raise WitnessError(f'a witness needs a simulator checkout at each described revision; missing {missing}')
    return roots


class RevisionInvariantCase(NamedTuple):
    function: Any                       # the production callable the test used
    record: Callable[[str, Path], tuple]   # (revision, checkout) -> (raw simulator outcome, site input)
    expected: Any                       # the independently expected site output on the discriminating case
    control_input: Any                  # a genuine change to the site's input
    control_expected: Any               # the site output it must produce (different from expected)


def revision_invariant_witness(site, callable):
    return _register('invariant', (site, callable))


def _invariant(case, key, outcome, roots=None):
    site, dotted = key
    if not isinstance(outcome, RevisionInvariantCase):
        raise WitnessError(f'{site}: the witness must return a RevisionInvariantCase')
    fn = _check_callable(site, dotted, outcome.function)
    roots = simulator_checkouts() if roots is None else roots
    recorded = {r: outcome.record(r, roots[r]) for r in rr.DESCRIBED_REVISIONS}
    raws = [recorded[r][0] for r in rr.DESCRIBED_REVISIONS]
    if raws[0] == raws[1]:
        raise WitnessError(f'{site}: the case does not discriminate; both simulators recorded {raws[0]!r}')
    outputs = [fn(copy.deepcopy(recorded[r][1])) for r in rr.DESCRIBED_REVISIONS]
    if outputs[0] != outputs[1]:
        raise WitnessError(f'{site}: the site differs between the revisions: {outputs[0]!r} / {outputs[1]!r}')
    if outputs[0] != outcome.expected:
        raise WitnessError(f'{site}: the site gives {outputs[0]!r}, expected {outcome.expected!r}')
    if outcome.control_expected == outcome.expected:
        raise WitnessError(f'{site}: the positive control expects no change')
    control = fn(copy.deepcopy(outcome.control_input))
    if control != outcome.control_expected:
        raise WitnessError(f'{site}: the positive control gives {control!r}, expected {outcome.control_expected!r}')


# ---- wire folds -----------------------------------------------------------------------------------------------

class WireFoldCase(NamedTuple):
    site_function: Any                  # the site's production callable the test used
    upstream_function: Any              # the upstream's production callable the test used
    decide: Callable[[Any, Any], Any]   # (upstream callable, registry record) -> the upstream's decision
    fold: Callable[[Any, Any, Any], Any]  # (site callable, decision, fixed inputs) -> the site's output
    fixed: Any                          # every other input to the site, held fixed
    expected: dict                      # revision -> the site's exact expected output


def wire_fold_witness(site, callable, upstream, upstream_callable, field):
    return _register('wire', (site, callable, upstream, upstream_callable, field))


def _wire(case, key, outcome):
    site, dotted, upstream, upstream_dotted, field = key
    if not isinstance(outcome, WireFoldCase):
        raise WitnessError(f'{site}: the witness must return a WireFoldCase')
    fn = _check_callable(site, dotted, outcome.site_function)
    up = _check_callable(upstream, upstream_dotted, outcome.upstream_function)
    values = {r: getattr(rr.described_rules(r), field) for r in rr.DESCRIBED_REVISIONS}
    if len(set(values.values())) != 2:
        raise WitnessError(f'{field}: the two revisions do not differ')
    decisions = {r: outcome.decide(up, rr.described_rules(r)) for r in rr.DESCRIBED_REVISIONS}
    if decisions[rr.DESCRIBED_REVISIONS[0]] == decisions[rr.DESCRIBED_REVISIONS[1]]:
        raise WitnessError(f'{upstream}: the upstream decision does not change with the rule')
    for r in rr.DESCRIBED_REVISIONS:
        got = outcome.fold(fn, decisions[r], copy.deepcopy(outcome.fixed))
        if got != outcome.expected.get(r):
            raise WitnessError(f'{site}: with the {r[:8]} decision the site gives {got!r}, expected '
                               f'{outcome.expected.get(r)!r}')


_HELPERS = {'kernel': _kernel, 'census': _census, 'invariant': _invariant, 'wire': _wire}


# ---- the roster ----------------------------------------------------------------------------------------------

def registered_witnesses(test_ids):
    """{test id: (kind, key)} for the given test ids that are decorated witnesses (read from the objects)."""
    import unittest
    out = {}
    for test_id in test_ids:
        try:
            suite = unittest.defaultTestLoader.loadTestsFromName(test_id)
        except Exception:
            continue
        for test in _flatten(suite):
            method = getattr(test, test._testMethodName, None)
            marker = getattr(method, '__witness__', None)
            if marker is not None:
                out[test.id()] = marker
    return out


def _flatten(suite):
    for item in suite:
        if hasattr(item, '__iter__'):
            yield from _flatten(item)
        else:
            yield item


def run_roster(test_ids):
    """Run the given witness tests with unittest; (discovered, succeeded without skip, failures)."""
    import unittest
    discovered = registered_witnesses(test_ids)
    suite = unittest.TestSuite(unittest.defaultTestLoader.loadTestsFromName(t) for t in discovered)
    result = unittest.TestResult()
    before = set(EXECUTED)
    suite.run(result)
    bad = {t.id(): str(e)[-400:] for t, e in result.failures + result.errors}
    skipped = {t.id() for t, _ in result.skipped}
    succeeded = {t for t in discovered if t in EXECUTED and t not in bad and t not in skipped}
    return discovered, succeeded, bad, skipped, EXECUTED - before
