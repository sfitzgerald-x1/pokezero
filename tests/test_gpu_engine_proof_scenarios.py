"""Tests of the proof-lane scenario converter (gpu_engine/proof_scenarios.py, GAPS G1).

Pure Python: no JAX, no simulator, no file outside tmp_path except the text of two engine sources (constants). The two
real pilot lanes below (D01a tackle.S.first, A-static static.S.first) are copied in as literals; the pilot file itself
is never read.
"""
from __future__ import annotations

import ast
import copy
import json
from pathlib import Path

import pytest

from gpu_engine import mechanic_proof as mp
from gpu_engine import mechanic_proof_verify as mpv
from gpu_engine import proof_scenarios as ps

ROOT = Path(__file__).resolve().parents[1]

# ---- Literals copied from the authored pilot scenario file ---------------------------------------------------------------

PILOT_TACKLE_S_FIRST = {
    "sc": "tackle.scripted", "br": "S", "ord": "first", "p1": "J:tackle", "p2": "BLISSEY",
    "s": [["tackle", "splash"]], "f": {"draws.0.6": 0, "draws.0.4": 15, "draws.0.5": 0}, "plan": ["STRIKE0@1:95"],
    "sh": "S_HIT",
    "risk": "If Tackle's Gen 3 accuracy is not 95 the threshold row is inconsistent; the builder refuses "
            "THRESHOLD_INCONSISTENT."}
PILOT_STATIC_S_FIRST = {
    "sc": "static.s1", "br": "S", "ord": "first", "subj": {"kind": "ability", "key": "static", "role": "holder"},
    "p1": ["Electrode", "Static", "", ["splash"]], "lv1": 80, "p2": "Z:tackle", "s": [["splash", "tackle"]],
    "f": {"draws.1.6": 0, "draws.1.4": 15, "draws.1.5": 0, "phazing.1": 0},
    "plan": ["STRIKE1@1:95", [1, "contact_static", "contact_static", "phazing.1", 0, 60, 20, "success"]],
    "sh": "HOLDER", "sim": ["data/mods/gen3/abilities.ts:222-231"],
    "req": ["cell S.first (holder acts before the attacker)", "cross_family:D01a:contact host lane"],
    "risk": "The proc is drawn on the attacker's seat."}

B1 = [["Furret", "Run Away", "", ["splash"]], ["Linoone", "Pickup", "", ["splash"]],
      ["Dodrio", "Run Away", "", ["splash"]], ["Starmie", "Illuminate", "", ["splash"]],
      ["Raticate", "Run Away", "", ["splash"]]]
B2 = [["Sentret", "Run Away", "", ["splash"]], ["Zigzagoon", "Pickup", "", ["splash"]],
      ["Doduo", "Run Away", "", ["splash"]], ["Staryu", "Illuminate", "", ["splash"]],
      ["Rattata", "Run Away", "", ["splash"]]]
B2H = B2[:4] + [["Poochyena", "Run Away", "", ["splash"]]]
BLISSEY = ["Blissey", "Natural Cure", "", ["splash", "protect", "substitute", "doubleteam"]]

D01A_META = {"lane_branches": ["S", "M", "P", "U", "I"],
             "impossible": [{"branch": "P", "order": "first", "rule": "protect_precedes", "source": "table"}],
             "controls": [{"observer": "p1", "lanes": ["tackle.S.first", "tackle.H.b"], "step": 1}],
             "mixed_order": [{"step": 1, "lanes": ["tackle.RO.tie0", "tackle.RO.tie1"]}]}
STATIC_META = {"subject": "holder", "mechanic": {"kind": "ability", "key": "static"}, "host_move": "tackle",
               "lane_branches": ["S"]}


def _doc(families=None, meta=None):
    families = families if families is not None else {"D01a": {"tackle.S.first": copy.deepcopy(PILOT_TACKLE_S_FIRST)}}
    meta = meta if meta is not None else {"D01a": copy.deepcopy(D01A_META)}
    return {
        "schema": ps.AUTHORED_SCHEMA, "note": "test", "format": ps.MOVE_PROOF_FORMAT,
        "defaults": {"level": 100, "user_side": 0, "lane_kind": "scripted", "bench": ["B1", "B2"], "subject": None,
                     "pad": ["move:splash", "move:splash"]},
        "macros": {name: "doc" for name in ps.MACRO_NAMES},
        "team_library": {"B1": copy.deepcopy(B1), "B2": copy.deepcopy(B2), "B2H": copy.deepcopy(B2H)},
        "lead_library": {"BLISSEY": list(BLISSEY),
                         "J:<moves>": "['Jolteon', 'Volt Absorb', '', [<moves>, 'splash']]",
                         "Z:<moves>": "['Snorlax', 'Immunity', '', [<moves>, 'splash']]",
                         "speeds_note": "note"},
        "shapes": {k: {"witness": {}, "sim": []} for k in ("S_HIT", "M", "P", "U", "HOLDER", "DRAG", "I_ABILITY")},
        "family_meta": dict(meta, _end_meta=None),
        "families": dict(families, _end_families=None),
    }


def _lane(**changes):
    lane = copy.deepcopy(PILOT_TACKLE_S_FIRST)
    lane.update(changes)
    return lane


def _codes(report, lane):
    for r in report["refused"]:
        if r["lane"] == lane:
            return [x["code"] for x in r["refusals"]]
    return []


def _runnable(expansion):
    return [n for run in expansion["runs"] for n in run["lane_names"]]


# ---- Module hygiene and constants ---------------------------------------------------------------------------------------

def test_module_imports_no_jax_numpy_or_torch():
    tree = ast.parse((ROOT / "gpu_engine" / "proof_scenarios.py").read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module.split(".")[0] if node.module and node.level == 0 else
                      "." + ",".join(a.name for a in node.names))
    assert names <= {"__future__", "argparse", "copy", "json", "pathlib", "re", "sys", "typing",
                     ".mechanic_proof", ".mechanic_proof_verify"}, names


def test_duplicated_constants_match_move_proof_source_text():
    text = (ROOT / "gpu_engine" / "move_proof.py").read_text(encoding="utf-8")
    assert f"\nSEED = '{ps.MOVE_PROOF_SEED}'\n" in text
    assert f"\nFORMAT = '{ps.MOVE_PROOF_FORMAT}'\n" in text


def test_b07_cases_lane_kinds_and_plan_keys_are_the_builders():
    assert set(ps.B07_CASE_BY_KIND) == set(mpv.LANE_KINDS)
    assert set(ps.B07_CASE_BY_KIND.values()) == set(mp.B07_CASES)
    for kind, case in ps.B07_CASE_BY_KIND.items():
        assert case.split(".", 1)[1].startswith(kind)
    assert set(ps.PLAN_KEYS) == set(mp.CHANCE_PLAN_KEYS)
    assert set(ps.AUTHORED_LANE_KINDS) < set(mpv.LANE_KINDS)


# ---- Schema refusals by name --------------------------------------------------------------------------------------------

def _has(errors, code, fragment=""):
    return any(e.startswith(code + ":") and fragment in e for e in errors)


def test_valid_minimal_doc_has_no_schema_errors():
    assert ps.schema_errors(_doc()) == []
    ps.validate(_doc())


def test_unknown_top_key_refused_by_name():
    doc = _doc()
    doc["extra"] = 1
    assert _has(ps.schema_errors(doc), "TOP_KEY_UNKNOWN", "'extra'")


def test_unknown_lane_key_refused_by_name():
    doc = _doc({"D01a": {"tackle.S.first": _lane(colour="red")}})
    assert _has(ps.schema_errors(doc), "LANE_KEY_UNKNOWN", "'colour'")
    with pytest.raises(ps.ScenarioSchemaError):
        ps.validate(doc)


def test_missing_lane_key_refused_by_name():
    lane = _lane()
    del lane["plan"]
    assert _has(ps.schema_errors(_doc({"D01a": {"tackle.S.first": lane}})), "LANE_KEY_MISSING", "'plan'")


def test_unknown_macro_in_plan_refused_by_name():
    doc = _doc({"D01a": {"tackle.S.first": _lane(plan=["FOO0@1"])}})
    assert _has(ps.schema_errors(doc), "MACRO_UNKNOWN", "FOO0@1")


def test_unknown_or_missing_macro_definition_refused_by_name():
    doc = _doc()
    doc["macros"]["BAR<s>@<k>"] = "x"
    del doc["macros"]["TIE@<k>:<v>"]
    errors = ps.schema_errors(doc)
    assert _has(errors, "MACRO_UNKNOWN", "BAR")
    assert _has(errors, "MACRO_MISSING", "TIE")


def test_unknown_meta_key_refused_by_name():
    doc = _doc(meta={"D01a": dict(D01A_META, flavour=1)})
    assert _has(ps.schema_errors(doc), "META_KEY_UNKNOWN", "'flavour'")


def test_unknown_script_option_refused_by_name():
    doc = _doc({"D01a": {"tackle.S.first": _lane(s=[["tackle", "splash", {"p3_replacements": []}]])}})
    assert _has(ps.schema_errors(doc), "SCRIPT_OPTION_UNKNOWN", "'p3_replacements'")


def test_recorded_lane_kind_refused():
    doc = _doc({"D01a": {"tackle.S.first": _lane(kind="recorded")}})
    assert _has(ps.schema_errors(doc), "LANE_KIND_RECORDED")


def test_impossible_blocked_and_proposed_entries_are_typed():
    doc = _doc({"D01a": {
        "tackle.P.first": {"impossible": "protect_precedes", "reason": "r", "sc": "tackle.scripted"},
        "tackle.M.first": _lane(br="M", proposed=False),
        "tackle.U.first": _lane(br="U", blocked=""),
        "tackle.I.first": _lane(br="I", blocked="GAPS.md G2", proposed=True)}})
    errors = ps.schema_errors(doc)
    assert _has(errors, "LANE_KEY_UNKNOWN", "'sc'")
    assert _has(errors, "PROPOSED_NOT_TRUE", "tackle.M.first")
    assert _has(errors, "BLOCKED_MALFORMED", "tackle.U.first")
    assert _has(errors, "LANE_STATUS_AMBIGUOUS", "tackle.I.first")


def test_family_without_meta_and_schema_mismatch_refused():
    doc = _doc(meta={})
    doc["schema"] = "something.else"
    errors = ps.schema_errors(doc)
    assert _has(errors, "SCHEMA_MISMATCH")
    assert _has(errors, "META_MISSING", "D01a")


def test_duplicate_json_key_refused():
    with pytest.raises(ps.ScenarioSchemaError) as exc:
        ps.loads('{"schema": 1, "schema": 2}')
    assert any(e.startswith("JSON_DUPLICATE_KEY") for e in exc.value.errors)


def test_unknown_lead_and_bench_refused():
    doc = _doc({"D01a": {"tackle.S.first": _lane(p2="NOBODY", b1="B9")}})
    errors = ps.schema_errors(doc)
    assert _has(errors, "LEAD_UNKNOWN", "NOBODY")
    assert _has(errors, "BENCH_UNKNOWN", "B9")


# ---- Macro and alias expansion ------------------------------------------------------------------------------------------

def test_macro_expansion_rows():
    assert ps.expand_macro("STRIKE0@1:95") == [
        [1, "accuracy", "accuracy", "draws.0.6", 0, 100, 95, "success"],
        [1, "critical", "critical", "draws.0.4", 15, 16, 1, "failure"],
        [1, "damage", "damage", "draws.0.5", 0, 16, None, None]]
    assert ps.expand_macro("MISS1@4:50") == [[4, "accuracy", "accuracy", "draws.1.6", 99, 100, 50, "failure"]]
    assert ps.expand_macro("HIT0@2:100") == [[2, "accuracy", "accuracy", "draws.0.6", 0, 100, 100, "success"]]
    assert ps.expand_macro("SWIFT1@3") == [[3, "critical", "critical", "draws.1.4", 15, 16, 1, "failure"],
                                           [3, "damage", "damage", "draws.1.5", 0, 16, None, None]]
    assert ps.expand_macro("SECON0@1:10") == [[1, "secondary", "secondary", "secondary.0", 0, 100, 10, "success"]]
    assert ps.expand_macro("SECOFF0@1:30") == [[1, "secondary", "secondary", "secondary.0", 99, 100, 30, "failure"]]
    assert ps.expand_macro("TIE@2:1") == [[2, "move_tie", "move_tie", "draws.0.0", 1, 2, None, None]]
    assert ps.expand_macro("NOCRIT1@1") == [[1, "critical", "critical", "draws.1.4", 15, 16, 1, "failure"]]
    assert ps.expand_macro("DMG0@5") == [[5, "damage", "damage", "draws.0.5", 0, 16, None, None]]
    for bad in ("STRIKE0@1", "HIT2@1:95", "TIE@1", "HIT0@1:9.5", "strike0@1:95"):
        with pytest.raises(ps.ScenarioSchemaError):
            ps.expand_macro(bad)


def test_expand_plan_mixes_macros_and_rows_in_order():
    rows = ps.expand_plan(["HIT0@1:95", [1, "contact_static", "contact_static", "phazing.1", 0, 60, 20, "success"]])
    assert [r["event"] for r in rows] == ["accuracy", "contact_static"]
    assert set(rows[0]) == set(ps.PLAN_KEYS)


def test_aliases_expand_and_deduplicate():
    doc = _doc()
    assert ps.lead_set(doc, "J:roar,spikes") == ("Jolteon", "Volt Absorb", "", ["roar", "spikes", "splash"])
    assert ps.lead_set(doc, "Z:tackle")[:2] == ("Snorlax", "Immunity")
    member = ps.team_member(*ps.lead_set(doc, "J:splash"), level=100)
    assert member["moves"] == ["splash"]
    assert ps.lead_set(doc, "BLISSEY") == tuple(BLISSEY[:3]) + (BLISSEY[3],)


def test_alias_doc_drift_refused():
    doc = _doc()
    doc["lead_library"]["J:<moves>"] = "['Pikachu', 'Static', '', [<moves>]]"
    assert _has(ps.schema_errors(doc), "ALIAS_DRIFT")


# ---- The two outputs and their join keys --------------------------------------------------------------------------------

def _d01a_family():
    return {
        "tackle.S.first": _lane(),
        "tackle.H.b": _lane(b2="B2H"),
        "tackle.U.first": _lane(br="U", s=[["splash", "substitute"], ["tackle", "splash"]], plan=["STRIKE0@2:95"]),
        "tackle.P.first": {"impossible": "protect_precedes", "reason": "table"},
        "tackle.RO.tie0": _lane(sc="tackle.random_order", kind="random_order", p2="J:splash",
                                f={"draws.0.0": 0, "draws.0.6": 0, "draws.0.4": 15, "draws.0.5": 0},
                                plan=["TIE@1:0", "STRIKE0@1:95"]),
        "tackle.RO.tie1": _lane(sc="tackle.random_order", kind="random_order", ord="second", p2="J:splash",
                                f={"draws.0.0": 1, "draws.0.6": 0, "draws.0.4": 15, "draws.0.5": 0},
                                plan=["TIE@1:1", "STRIKE0@1:95"]),
        "tackle.M.first": _lane(br="M", blocked="GAPS.md G2 (test)"),
        "tackle.P.second.PROPOSED": _lane(br="P", ord="second", proposed=True, req=["not in the spec"]),
    }


def test_two_outputs_agree_on_join_keys():
    exp = ps.expand(_doc({"D01a": _d01a_family()}), "D01a")
    assert exp["runs"]
    for run in exp["runs"]:
        sid = run["run_input"]["scenario_identity"]
        assert run["capture"]["lanes"] == len(sid["lanes"]) == len(run["capture"]["lane_cases"])
        for i in range(len(sid["lanes"])):
            assert ps.capture_join_key(run["capture"], i, run["lane_kind"]) == ps.declaration_join_key(sid, i)
            assert sid["lanes"][i]["teams_sha256"] == mp.canonical_sha256(run["capture"]["lane_cases"][i]["teams"])


def test_join_key_detects_a_changed_capture():
    exp = ps.expand(_doc({"D01a": _d01a_family()}), "D01a")
    run = exp["runs"][0]
    sid = run["run_input"]["scenario_identity"]
    capture = copy.deepcopy(run["capture"])
    capture["lane_cases"][0]["teams"][1][0]["level"] = 99
    assert ps.capture_join_key(capture, 0, run["lane_kind"]) != ps.declaration_join_key(sid, 0)
    capture = copy.deepcopy(run["capture"])
    capture["lane_cases"][0]["script"][0] = ["move:splash", "move:splash"]
    assert ps.capture_join_key(capture, 0, run["lane_kind"]) != ps.declaration_join_key(sid, 0)
    capture = copy.deepcopy(run["capture"])
    capture["lane_cases"][0]["force"]["draws.0.6"] = 1
    assert ps.capture_join_key(capture, 0, run["lane_kind"]) != ps.declaration_join_key(sid, 0)


def test_declaration_lane_holds_exactly_the_builders_keys():
    exp = ps.expand(_doc({"D01a": _d01a_family()}), "D01a")
    builder_keys = {'lane', 'mechanic', 'branch', 'user_order', 'user_side', 'subject', 'lane_kind', 'teams_sha256',
                    'driver_sha256', 'force', 'execution_witness', 'chance_plan'}       # READ mp:634-635
    assert builder_keys == set(mpv._LANE_DECL_KEYS) | {'user_side', 'execution_witness'}
    for run in exp["runs"]:
        sid = run["run_input"]["scenario_identity"]
        assert set(sid) == {"family", "scenario", "move", "seed", "steps", "lanes"}
        assert type(sid["seed"]) is str and sid["seed"]
        for i, lane in enumerate(sid["lanes"]):
            assert set(lane) == builder_keys and lane["lane"] == i
            assert set(lane["execution_witness"]) == {"move", "outcome"}
            assert all(set(p) == mp.CHANCE_PLAN_KEYS for p in lane["chance_plan"])


def test_blocked_impossible_and_proposed_lanes_are_not_emitted():
    exp = ps.expand(_doc({"D01a": _d01a_family()}), "D01a")
    emitted = _runnable(exp)
    report = exp["report"]
    assert "tackle.P.first" not in emitted and [x["lane"] for x in report["impossible"]] == ["tackle.P.first"]
    assert "tackle.M.first" not in emitted and report["blocked"][0]["gaps"] == ["G2"]
    assert "tackle.P.second.PROPOSED" not in emitted
    assert [x["lane"] for x in report["proposed"]] == ["tackle.P.second.PROPOSED"]
    assert sorted(emitted) == sorted(report["runnable"]) == sorted(
        ["tackle.S.first", "tackle.H.b", "tackle.U.first", "tackle.RO.tie0", "tackle.RO.tie1"])
    c = ps.counts(report)
    assert (c["runnable"], c["blocked"], c["impossible"], c["proposed"], c["refused"]) == (5, 1, 1, 1, 0)
    assert c["blocked_by_gap"] == {"G2": 1}


def test_blocked_lane_static_findings_are_reported_not_emitted():
    family = {"intimidate.RO.tie0": dict(
        copy.deepcopy(PILOT_STATIC_S_FIRST), sc="static.random_order", kind="random_order",
        blocked="GAPS.md G6 (initial tie at step 0)",
        f={"initial_tie": 0, "draws.1.6": 0, "draws.1.4": 15, "draws.1.5": 0},
        plan=[[0, "initial_tie", "initial_tie", "initial_tie", 0, 2, None, None], "STRIKE1@1:95"],
        subj={"kind": "ability", "key": "intimidate", "role": "holder"})}
    meta = {"A-intimidate": {"mechanic": {"kind": "ability", "key": "intimidate"}, "host_move": "tackle"}}
    exp = ps.expand(_doc({"A-intimidate": family}, meta), "A-intimidate")
    assert exp["runs"] == []
    blocked = exp["report"]["blocked"][0]
    assert blocked["gaps"] == ["G6"]
    assert "PLAN_STEP_BELOW_1" in [f["code"] for f in blocked["static_findings"]]


def test_scripts_are_padded_to_the_longest_lane_and_keyed_from_zero():
    exp = ps.expand(_doc({"D01a": _d01a_family()}), "D01a")
    run = next(r for r in exp["runs"] if r["scenario"] == "tackle.scripted")
    assert run["capture"]["steps"] == run["run_input"]["scenario_identity"]["steps"] == 2
    case = run["capture"]["lane_cases"][run["lane_names"].index("tackle.S.first")]
    assert case["script"] == {0: ["move:tackle", "move:splash"], 1: ["move:splash", "move:splash"]}
    case = run["capture"]["lane_cases"][run["lane_names"].index("tackle.U.first")]
    assert case["script"] == {0: ["move:splash", "move:substitute"], 1: ["move:tackle", "move:splash"]}


def test_padding_needs_the_pad_move_in_the_lead_set():
    family = {"tackle.S.first": _lane(p1=["Jolteon", "Volt Absorb", "", ["tackle"]]),
              "tackle.U.first": _lane(br="U", s=[["splash", "substitute"], ["tackle", "splash"]],
                                      plan=["STRIKE0@2:95"])}
    report = ps.expand(_doc({"D01a": family}), "D01a")["report"]
    assert _codes(report, "tackle.S.first") == ["PAD_MOVE_NOT_IN_LEAD_SET"]


def test_required_events_case_plan_controls_and_mixed_order():
    exp = ps.expand(_doc({"D01a": _d01a_family()}), "D01a")
    scripted = next(r for r in exp["runs"] if r["scenario"] == "tackle.scripted")
    i = scripted["lane_names"].index("tackle.S.first")
    events = [e for e in scripted["run_input"]["required_events"] if e["lane"] == i]
    assert events == [
        {"lane": i, "step": 1, "event": "accuracy", "role": "accuracy", "coordinate": "draws.0.6", "outcome": "below"},
        {"lane": i, "step": 1, "event": "critical", "role": "critical", "coordinate": "draws.0.4",
         "outcome": "at_or_above"}]
    plan = scripted["run_input"]["case_plan"]
    assert {p["reducer_case_id"] for p in plan} == {"v5.scripted_lane"}
    addresses = [(p["lane"], p["observer"], p["step"]) for p in plan]
    assert len(addresses) == len(set(addresses)) == 2 * 2 * len(scripted["lane_names"])
    assert all(p["keys"] is None and p["oracle_groups"] is None and p["whole_view"] is True for p in plan)
    assert scripted["case_ids"] == {"tackle.scripted": ["v5.scripted_lane"]}
    h = scripted["lane_names"].index("tackle.H.b")
    assert scripted["run_input"]["controls"] == [{"observer": "p1", "lanes": [i, h], "step": 1}]
    ro = next(r for r in exp["runs"] if r["scenario"] == "tackle.random_order")
    assert ro["run_input"]["mixed_order"] == [{"step": 1, "lanes": [0, 1]}]
    assert {p["reducer_case_id"] for p in ro["run_input"]["case_plan"]} == {"v5.random_order_lane"}
    assert ro["lane_kinds"] == {"tackle.random_order": "random_order"}


def test_blocked_mixed_order_group_is_not_emitted():
    meta = dict(D01A_META, mixed_order=[{"step": 1, "lanes": ["tackle.RO.tie0", "tackle.RO.tie1"], "blocked": "G6"}])
    exp = ps.expand(_doc({"D01a": _d01a_family()}, {"D01a": meta}), "D01a")
    assert all(not r["run_input"]["mixed_order"] for r in exp["runs"])
    assert exp["report"]["groups_not_emitted"][0]["reason"].startswith("blocked")


# ---- Static verifier rules: one negative each ---------------------------------------------------------------------------

@pytest.mark.parametrize("lane, code", [
    (_lane(f={"draws.0.6": 0, "draws.0.4": 15, "draws.0.5": 0, "draws.0.7": 0}), "FORCE_NOT_PLANNED"),
    (_lane(f={"draws.0.6": 1, "draws.0.4": 15, "draws.0.5": 0}), "PLAN_DRAW_NOT_FORCE"),
    (_lane(plan=["STRIKE0@0:95"]), "PLAN_STEP_BELOW_1"),
    (_lane(f={"draws.0.6": 100}, plan=[[1, "accuracy", "accuracy", "draws.0.6", 100, 100, 95, "failure"]]),
     "PLAN_DRAW_OUT_OF_BOUND"),
    (_lane(f={"draws.0.6": 0}, plan=[[1, "accuracy", "accuracy", "draws.0.6", 0, 100, 101, "success"]]),
     "PLAN_THRESHOLD_ABOVE_BOUND"),
    (_lane(f={"draws.0.6": 99}, plan=["MISS0@1:100"]), "PLAN_OUTCOME_INCONSISTENT"),
    (_lane(f={"draws.0.6": 0}, plan=["HIT0@1:95", "HIT0@1:95"]), "PLAN_ROLL_TWICE"),
    (_lane(f={"draws.0.6": 0}, plan=["HIT0@1:95", [1, "x", "x", "draws.0.8", None, 2, 1, "success"]]),
     "PLAN_NO_DRAW_HAS_OUTCOME"),
])
def test_static_verifier_rule_refuses_the_lane_by_name(lane, code):
    report = ps.expand(_doc({"D01a": {"tackle.S.first": lane}}), "D01a")["report"]
    assert report["runnable"] == []
    assert code in _codes(report, "tackle.S.first")


def test_static_rules_pass_the_pilot_lanes_and_agree_with_the_verifier():
    for lane in (PILOT_TACKLE_S_FIRST, PILOT_STATIC_S_FIRST):
        plan = ps.expand_plan(lane["plan"])
        assert ps.static_plan_refusals(dict(lane["f"]), plan) == []
        assert ps.verifier_cross_check(dict(lane["f"]), plan) == []


def test_verifier_cross_check_catches_what_the_static_rules_do_not():
    force = {"Bad.Coord": 0}
    plan = [dict(zip(ps.PLAN_KEYS, [1, "accuracy", "accuracy", "Bad.Coord", 0, 100, 95, "success"]))]
    assert ps.static_plan_refusals(force, plan) == []
    assert [c for c, _ in ps.verifier_cross_check(force, plan)] == ["VERIFIER_REFUSED"]


@pytest.mark.parametrize("lane, code", [
    (_lane(br="Z"), "BRANCH_NOT_IN_FAMILY"),
    (_lane(br="P", plan=["HIT0@1:95"], f={"draws.0.6": 0}), "ORDER_RECORDED_UNREACHABLE"),
    (_lane(s=[["tackle", "switch:Linoone"]]), "NEEDS_SCRIPTED_SWITCH"),
    (_lane(s=[["tackle", "splash", {"p2_replacements": ["switch 2"]}]]), "NEEDS_SCRIPTED_SWITCH"),
    (_lane(s=[["earthquake", "splash"]]), "SCRIPT_MOVE_NOT_IN_LEAD_SET"),
    (_lane(p1=["Jolteon", "Volt Absorb", "", ["tackle", "a", "b", "c", "d"]]), "TEAM_MOVES"),
])
def test_lane_level_refusals(lane, code):
    report = ps.expand(_doc({"D01a": {"tackle.S.first": lane}}), "D01a")["report"]
    assert code in _codes(report, "tackle.S.first")


def test_holder_family_without_host_move_is_refused():
    meta = {"I-pinch": {"mechanic": {"kind": "item", "key": "<member>"}}}
    lane = dict(copy.deepcopy(PILOT_STATIC_S_FIRST), sc="apicotberry.s1",
                subj={"kind": "item", "key": "apicotberry", "role": "holder"})
    report = ps.expand(_doc({"I-pinch": {"apicotberry.S.first": lane}}, meta), "I-pinch")["report"]
    assert "NO_HOST_MOVE" in _codes(report, "apicotberry.S.first")


def test_host_moves_map_gives_the_scenario_move():
    meta = {"I-type": {"mechanic": {"kind": "item", "key": "<member>"}, "host_moves": {"silkscarf": "tackle (95)"}}}
    lane = _lane(sc="silkscarf.s1", p1=["Jolteon", "Volt Absorb", "Silk Scarf", ["tackle", "splash"]],
                 subj={"kind": "item", "key": "silkscarf", "role": "holder"}, sh="HOLDER")
    exp = ps.expand(_doc({"I-type": {"silkscarf.S.first": lane}}, meta), "I-type")
    sid = exp["runs"][0]["run_input"]["scenario_identity"]
    assert sid["move"] == "tackle" and sid["lanes"][0]["mechanic"] == {"kind": "item", "key": "silkscarf"}


def test_a_scenario_mixing_lane_kinds_is_refused():
    family = {"tackle.S.first": _lane(),
              "tackle.RO.tie0": _lane(kind="random_order", f={"draws.0.0": 0, "draws.0.6": 0, "draws.0.4": 15,
                                                              "draws.0.5": 0}, plan=["TIE@1:0", "STRIKE0@1:95"])}
    report = ps.expand(_doc({"D01a": family}), "D01a")["report"]
    assert _codes(report, "tackle.S.first") == _codes(report, "tackle.RO.tie0") == ["SCENARIO_INCONSISTENT"]


# ---- Round trip of two real pilot lanes ---------------------------------------------------------------------------------

def test_pilot_lane_d01a_tackle_s_first_round_trip():
    exp = ps.expand(_doc(), "D01a")
    [run] = exp["runs"]
    case = run["capture"]["lane_cases"][0]
    assert run["capture"]["name"] == "tackle.scripted" and run["capture"]["move"] == "tackle"
    assert run["capture"]["policy"] == ps.AUTHORED_POLICY
    assert case["label"] == "tackle.S.first" and case["entries"] == []
    assert case["teams"][0][0] == {"species": "Jolteon", "moves": ["tackle", "splash"], "ability": "Volt Absorb",
                                   "item": "", "level": 100}
    assert case["teams"][1][0] == {"species": "Blissey", "moves": ["splash", "protect", "substitute", "doubleteam"],
                                   "ability": "Natural Cure", "item": "", "level": 100}
    assert [m["species"] for m in case["teams"][0][1:]] == ["Furret", "Linoone", "Dodrio", "Starmie", "Raticate"]
    assert [m["species"] for m in case["teams"][1][1:]] == ["Sentret", "Zigzagoon", "Doduo", "Staryu", "Rattata"]
    assert case["force"] == {"draws.0.6": 0, "draws.0.4": 15, "draws.0.5": 0}
    assert case["script"] == {0: ["move:tackle", "move:splash"]}
    lane = run["run_input"]["scenario_identity"]["lanes"][0]
    assert lane["mechanic"] == {"kind": "move", "key": "tackle"}
    assert (lane["branch"], lane["user_order"], lane["user_side"], lane["subject"], lane["lane_kind"]) == \
        ("S", "first", 0, None, "scripted")
    assert lane["execution_witness"] == {"move": "tackle", "outcome": "S_HIT"}
    assert lane["chance_plan"] == [dict(zip(ps.PLAN_KEYS, r)) for r in ps.expand_macro("STRIKE0@1:95")]
    assert lane["driver_sha256"] == ps.driver_sha256(run["capture"], 0)


def test_pilot_lane_a_static_s_first_round_trip():
    doc = _doc({"A-static": {"static.S.first": copy.deepcopy(PILOT_STATIC_S_FIRST)}},
               {"A-static": copy.deepcopy(STATIC_META)})
    exp = ps.expand(doc, "A-static")
    [run] = exp["runs"]
    sid = run["run_input"]["scenario_identity"]
    assert (sid["family"], sid["scenario"], sid["move"], sid["steps"]) == ("A-static", "static.s1", "tackle", 1)
    lane = sid["lanes"][0]
    assert lane["mechanic"] == {"kind": "ability", "key": "static"}
    assert lane["subject"] == {"kind": "ability", "key": "static", "role": "holder"}
    case = run["capture"]["lane_cases"][0]
    assert case["teams"][0][0] == {"species": "Electrode", "moves": ["splash"], "ability": "Static", "item": "",
                                   "level": 80}
    assert case["teams"][1][0]["species"] == "Snorlax" and case["teams"][1][0]["moves"] == ["tackle", "splash"]
    assert case["script"] == {0: ["move:splash", "move:tackle"]}
    assert lane["chance_plan"][-1] == {"step": 1, "event": "contact_static", "role": "contact_static",
                                       "coordinate": "phazing.1", "draw": 0, "bound": 60, "threshold": 20,
                                       "outcome": "success"}
    assert [e["outcome"] for e in run["run_input"]["required_events"]] == ["below", "at_or_above", "below"]
    assert ps.capture_join_key(run["capture"], 0, "scripted") == ps.declaration_join_key(sid, 0)


def test_written_files_round_trip_with_int_script_keys_and_refuse_overwrite(tmp_path):
    exp = ps.expand(_doc({"D01a": _d01a_family()}), "D01a")
    paths = ps.write_outputs(exp, tmp_path)
    assert (tmp_path / "D01a" / "report.json") in paths
    for run in exp["runs"]:
        loaded = ps.load_capture(tmp_path / "D01a" / f"{run['scenario']}.capture.json")
        assert loaded == run["capture"]
        assert all(type(k) is int for c in loaded["lane_cases"] for k in c["script"])
        part = json.loads((tmp_path / "D01a" / f"{run['scenario']}.run_input.json").read_text())
        sid = part["scenario_identity"]
        for i in range(len(sid["lanes"])):
            assert ps.capture_join_key(loaded, i, run["lane_kind"]) == ps.declaration_join_key(sid, i)
    with pytest.raises(FileExistsError):
        ps.write_outputs(exp, tmp_path)


def test_driver_digest_is_the_same_for_str_and_int_script_keys():
    run = ps.expand(_doc(), "D01a")["runs"][0]
    as_json = json.loads(json.dumps(run["capture"]))
    assert ps.driver_sha256(as_json, 0) == ps.driver_sha256(run["capture"], 0)


# ---- gen3-PV9: annotations never reach identity ---------------------------------------------------------------------------

def _identity_parts(run):
    """Everything of a run that is hashed or played: the capture scenario and the run input (identity, events, plan)."""
    return run["capture"], run["run_input"]


def test_lane_note_changes_no_capture_and_no_digest():
    plain = ps.expand(_doc({"D01a": _d01a_family()}), "D01a")
    family = _d01a_family()
    family["tackle.S.first"]["note"] = "NOTE-TEXT-ONE"
    family["tackle.RO.tie0"]["note"] = "NOTE-TEXT-TWO"
    noted = ps.expand(_doc({"D01a": family}), "D01a")
    assert len(plain["runs"]) == len(noted["runs"])
    for a, b in zip(plain["runs"], noted["runs"]):
        assert _identity_parts(a) == _identity_parts(b)
        sa, sb = a["run_input"]["scenario_identity"], b["run_input"]["scenario_identity"]
        for i in range(len(sa["lanes"])):
            for key in ("teams_sha256", "driver_sha256"):
                assert sa["lanes"][i][key] == sb["lanes"][i][key]
            assert mp.canonical_sha256(sa["lanes"][i]["force"]) == mp.canonical_sha256(sb["lanes"][i]["force"])
            assert ps.capture_join_key(b["capture"], i, b["lane_kind"]) == ps.capture_join_key(a["capture"], i,
                                                                                              a["lane_kind"])
        text = json.dumps(_identity_parts(b))
        assert "NOTE-TEXT" not in text                                   # cannot reach any hashed structure
        assert {k: v for k, v in a.items() if k != "lane_notes"} == {k: v for k, v in b.items() if k != "lane_notes"}
    notes = {n: t for run in noted["runs"] for n, t in run["lane_notes"].items()}
    assert notes == {"tackle.S.first": "NOTE-TEXT-ONE", "tackle.RO.tie0": "NOTE-TEXT-TWO"}
    assert all(run["lane_notes"] == {} for run in plain["runs"])


def test_lane_note_is_written_only_to_the_run_input_part(tmp_path):
    family = _d01a_family()
    family["tackle.S.first"]["note"] = "NOTE-TEXT-ONE"
    exp = ps.expand(_doc({"D01a": family}), "D01a")
    ps.write_outputs(exp, tmp_path)
    part = json.loads((tmp_path / "D01a" / "tackle.scripted.run_input.json").read_text())
    assert part["lane_notes"] == {"tackle.S.first": "NOTE-TEXT-ONE"}
    assert "NOTE-TEXT" not in json.dumps(part["scenario_identity"])
    assert "NOTE-TEXT" not in (tmp_path / "D01a" / "tackle.scripted.capture.json").read_text()


def test_lane_note_must_be_a_str():
    doc = _doc({"D01a": {"tackle.S.first": _lane(note={"x": 1})}})
    assert _has(ps.schema_errors(doc), "LANE_NOTE_MALFORMED", "tackle.S.first.note")


@pytest.mark.parametrize("note", ["a str", {"any": ["object", 1]}, {}])
def test_top_level_note_is_str_or_object_and_never_inspected(note):
    doc = _doc({"D01a": _d01a_family()})
    doc["note"] = note
    assert ps.schema_errors(doc) == []
    reference = _doc({"D01a": _d01a_family()})
    del reference["note"]
    assert ps.expand(doc, "D01a") == ps.expand(reference, "D01a")


@pytest.mark.parametrize("note", [["a", "list"], 3, None])
def test_top_level_note_of_another_type_is_refused(note):
    doc = _doc()
    doc["note"] = note
    assert _has(ps.schema_errors(doc), "NOTE_MALFORMED")


def test_meta_annotation_keys_are_accepted_and_change_nothing():
    meta = dict(D01A_META, boundary_map={"boundary:x:0": "text"}, member_checks=["a"], sim=["x.ts:1"],
                numerical_controls={"k": 1})
    doc = _doc({"D01a": _d01a_family()}, {"D01a": meta})
    assert ps.schema_errors(doc) == []
    assert ps.expand(doc, "D01a")["runs"] == ps.expand(_doc({"D01a": _d01a_family()}), "D01a")["runs"]


def test_unsupported_meta_key_is_refused_by_name():
    meta = dict(D01A_META, scenarios={"tackle.scripted": {"move": "tackle", "steps": 1}})
    errors = ps.schema_errors(_doc(meta={"D01a": meta}))
    assert _has(errors, "META_KEY_UNSUPPORTED", "'scenarios'")
    assert not _has(errors, "META_KEY_UNKNOWN")


def test_every_meta_key_class_is_disjoint():
    assert not ps.META_KEYS & ps.META_ANNOTATION_KEYS
    assert not (ps.META_KEYS | ps.META_ANNOTATION_KEYS) & set(ps.META_KEYS_UNSUPPORTED)


def test_mixed_order_entry_may_carry_a_note():
    meta = dict(D01A_META, mixed_order=[{"step": 1, "lanes": ["tackle.RO.tie0", "tackle.RO.tie1"], "note": "why"}])
    exp = ps.expand(_doc({"D01a": _d01a_family()}, {"D01a": meta}), "D01a")
    ro = next(r for r in exp["runs"] if r["scenario"] == "tackle.random_order")
    assert ro["run_input"]["mixed_order"] == [{"step": 1, "lanes": [0, 1]}]


# ---- gen3-PV9: real lane parameters ---------------------------------------------------------------------------------------

def test_gender_reaches_the_capture_set_and_the_teams_digest():
    plain = ps.expand(_doc(), "D01a")["runs"][0]
    gendered = ps.expand(_doc({"D01a": {"tackle.S.first": _lane(g1="F", g2="M")}}), "D01a")["runs"][0]
    case = gendered["capture"]["lane_cases"][0]
    assert case["teams"][0][0]["gender"] == "F" and case["teams"][1][0]["gender"] == "M"
    assert all("gender" not in m for team in case["teams"] for m in team[1:])          # leads only
    assert "gender" not in plain["capture"]["lane_cases"][0]["teams"][0][0]            # unchanged without g<n>
    a = plain["run_input"]["scenario_identity"]["lanes"][0]["teams_sha256"]
    b = gendered["run_input"]["scenario_identity"]["lanes"][0]["teams_sha256"]
    assert a != b
    sid = gendered["run_input"]["scenario_identity"]
    assert ps.capture_join_key(gendered["capture"], 0, "scripted") == ps.declaration_join_key(sid, 0)


@pytest.mark.parametrize("value", ["m", "X", 1, None, ""])
def test_malformed_gender_is_refused(value):
    doc = _doc({"D01a": {"tackle.S.first": _lane(g2=value)}})
    assert _has(ps.schema_errors(doc), "GENDER_MALFORMED", "tackle.S.first.g2")


@pytest.mark.parametrize("value", [-1, 256, "0", 1.0, True])
def test_malformed_happiness_is_refused(value):
    doc = _doc({"D01a": {"tackle.S.first": _lane(hap1=value)}})
    assert _has(ps.schema_errors(doc), "HAPPINESS_MALFORMED", "tackle.S.first.hap1")


def test_happiness_is_valid_but_the_lane_is_refused_unsupported():
    doc = _doc({"D01a": {"tackle.S.first": _lane(hap1=0),
                         "tackle.H.b": _lane(b2="B2H", hap2=255, blocked="GAPS.md G27 (happiness)")}})
    assert ps.schema_errors(doc) == []
    report = ps.expand(doc, "D01a")["report"]
    assert report["runnable"] == []
    assert _codes(report, "tackle.S.first") == ["LANE_PARAMETER_UNSUPPORTED"]
    detail = report["refused"][0]["refusals"][0]["detail"]
    assert detail.startswith("hap1: ")
    blocked = report["blocked"][0]
    assert [f["code"] for f in blocked["static_findings"]] == ["LANE_PARAMETER_UNSUPPORTED"]
    assert blocked["static_findings"][0]["detail"].startswith("hap2: ")


# ---- gen3-PV9: parameterised aliases ----------------------------------------------------------------------------------------

SNOR_TF = "['Snorlax', 'Thick Fat', '', [<moves>, 'splash']] (Spe 117). Used where a lane needs Thick Fat."


def test_parameterised_alias_expands_from_its_definition():
    doc = _doc({"D01a": {"tackle.S.first": _lane(p2="SNOR_TF:safeguard")}})
    doc["lead_library"]["SNOR_TF:<moves>"] = SNOR_TF
    assert ps.schema_errors(doc) == []
    assert ps.lead_set(doc, "SNOR_TF:safeguard,rest") == ("Snorlax", "Thick Fat", "", ["safeguard", "rest", "splash"])
    case = ps.expand(doc, "D01a")["runs"][0]["capture"]["lane_cases"][0]
    assert case["teams"][1][0] == {"species": "Snorlax", "moves": ["safeguard", "splash"], "ability": "Thick Fat",
                                   "item": "", "level": 100}


def test_parameterised_alias_without_extra_moves_and_with_an_item():
    doc = _doc()
    doc["lead_library"]["HOLD:<moves>"] = "['Snorlax', 'Thick Fat', 'Leftovers', [<moves>]]"
    assert ps.schema_errors(doc) == []
    assert ps.lead_set(doc, "HOLD:splash") == ("Snorlax", "Thick Fat", "Leftovers", ["splash"])


@pytest.mark.parametrize("value", ["Snorlax with Thick Fat", ["Snorlax", "Thick Fat", "", ["splash"]],
                                   "['Snorlax', 'Thick Fat', '', ['splash']]"])
def test_malformed_alias_definition_is_refused(value):
    doc = _doc()
    doc["lead_library"]["SNOR_TF:<moves>"] = value
    assert _has(ps.schema_errors(doc), "ALIAS_MALFORMED", "SNOR_TF:<moves>")


def test_undefined_alias_is_refused_and_other_colon_keys_are_reserved():
    doc = _doc({"D01a": {"tackle.S.first": _lane(p2="SNOR_TF:safeguard")}})
    doc["lead_library"]["X:y"] = list(BLISSEY)
    errors = ps.schema_errors(doc)
    assert _has(errors, "LEAD_UNKNOWN", "SNOR_TF:safeguard")
    assert _has(errors, "LEAD_MALFORMED", "lead_library.X:y")


# ---- gen3-PV9: step options and one-pass schema errors -----------------------------------------------------------------------

def test_p1_replacements_pass_the_schema_and_are_refused_at_expand():
    lane = _lane(s=[["tackle", "splash", {"p1_replacements": ["switch 2"]}]])
    doc = _doc({"D01a": {"tackle.S.first": lane}})
    assert ps.schema_errors(doc) == []
    assert "NEEDS_SCRIPTED_SWITCH" in _codes(ps.expand(doc, "D01a")["report"], "tackle.S.first")


def test_schema_errors_reports_every_independent_error_in_one_pass():
    doc = _doc({"D01a": {"tackle.S.first": _lane(colour="red", br="Q", g1="x"),
                         "bad name!": _lane(hap1=300)}})
    doc["extra"] = 1
    doc["defaults"]["flavour"] = 1
    del doc["defaults"]["pad"]
    doc["lead_library"]["FOO:<moves>"] = "not a template"
    errors = ps.schema_errors(doc)
    for code, fragment in (("TOP_KEY_UNKNOWN", "'extra'"), ("DEFAULT_KEY_UNKNOWN", "'flavour'"),
                           ("DEFAULT_KEY_MISSING", "'pad'"), ("ALIAS_MALFORMED", "FOO"),
                           ("LANE_KEY_UNKNOWN", "'colour'"), ("BRANCH_UNKNOWN", "'Q'"),
                           ("GENDER_MALFORMED", "g1"), ("LANE_NAME_MALFORMED", "bad name!"),
                           ("HAPPINESS_MALFORMED", "bad name!.hap1")):
        assert _has(errors, code, fragment), (code, errors)
    with pytest.raises(ps.ScenarioSchemaError) as exc:
        ps.validate(doc)
    assert exc.value.errors == errors                                   # still refused as a whole


def test_missing_and_malformed_sections_do_not_hide_lane_errors():
    doc = _doc({"D01a": {"tackle.S.first": _lane(br="Q", p2="NOBODY")}})
    del doc["macros"]
    doc["shapes"] = ["not", "an", "object"]
    errors = ps.schema_errors(doc)
    assert _has(errors, "TOP_KEY_MISSING", "'macros'")
    assert _has(errors, "SECTION_MALFORMED", "shapes")
    assert _has(errors, "BRANCH_UNKNOWN", "'Q'")
    assert _has(errors, "LEAD_UNKNOWN", "NOBODY")
    assert not _has(errors, "SHAPE_UNKNOWN")                              # needs the shapes section: skipped


def test_missing_lane_key_does_not_hide_the_other_lane_checks():
    lane = _lane(ord="third", p1="NOBODY")
    del lane["plan"]
    errors = ps.schema_errors(_doc({"D01a": {"tackle.S.first": lane}}))
    assert _has(errors, "LANE_KEY_MISSING", "'plan'")
    assert _has(errors, "ORDER_UNKNOWN", "'third'")
    assert _has(errors, "LEAD_UNKNOWN", "NOBODY")


# ---- CLI ----------------------------------------------------------------------------------------------------------------

def test_cli_check_prints_counts(tmp_path, capsys):
    path = tmp_path / "authored.json"
    path.write_text(json.dumps(_doc({"D01a": _d01a_family()})))
    assert ps.main([str(path), "--check"]) == 0
    out = capsys.readouterr().out
    assert "D01a: runnable 5, blocked 1 (G2 1), impossible 1, proposed 1, refused 0" in out


def test_cli_writes_run_inputs_and_refuses_a_bad_file(tmp_path, capsys):
    path = tmp_path / "authored.json"
    path.write_text(json.dumps(_doc({"D01a": _d01a_family()})))
    assert ps.main([str(path), "--family", "D01a", "--out", str(tmp_path / "out")]) == 0
    assert (tmp_path / "out" / "D01a" / "tackle.scripted.capture.json").exists()
    bad = tmp_path / "bad.json"
    doc = _doc()
    doc["extra"] = 1
    bad.write_text(json.dumps(doc))
    assert ps.main([str(bad), "--check"]) == 1
    assert "TOP_KEY_UNKNOWN" in capsys.readouterr().err
