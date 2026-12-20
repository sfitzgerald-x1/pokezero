"""Tests of the proof-lane scenario converter (gpu_engine/proof_scenarios.py, GAPS G1).

Pure Python: no JAX, no simulator, no file outside a temporary directory except the TEXT of proof_scenarios.py and
proof_oracle.py (one-definition and oracle-group checks; seed / format are checked in test_gpu_engine_proof_driver.py).
The two real pilot lanes below (D01a tackle.S.first, A-static static.S.first) are copied in as literals; the pilot file
itself is never read.

Standard unittest (the component runner discovers this module with the unittest loader); each former pytest parameter
set is a subTest loop over the same cases in the same order.
"""
from __future__ import annotations

import ast
import contextlib
import copy
import io
import json
from pathlib import Path
import re
import tempfile
import unittest

from gpu_engine import mechanic_proof as mp
from gpu_engine import mechanic_proof_verify as mpv
from gpu_engine import proof_driver as pd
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


def _tmp_path(test):
    """A fresh empty directory removed when the test ends (the former pytest tmp_path)."""
    directory = tempfile.TemporaryDirectory()
    test.addCleanup(directory.cleanup)
    return Path(directory.name)


# ---- Module hygiene and constants ---------------------------------------------------------------------------------------

class ModuleHygieneTests(unittest.TestCase):
    def test_module_imports_no_jax_numpy_or_torch(self):
        tree = ast.parse((ROOT / "gpu_engine" / "proof_scenarios.py").read_text(encoding="utf-8"))
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                names.add(node.module.split(".")[0] if node.module and node.level == 0 else
                          "." + ",".join(a.name for a in node.names))
        self.assertLessEqual(names, {"__future__", "argparse", "copy", "hashlib", "json", "pathlib", "re", "sys",
                                     "typing", ".mechanic_proof_verify", ".proof_driver"}, names)

    def test_seed_format_and_driver_come_from_the_shared_driver_module(self):
        self.assertEqual(ps.MOVE_PROOF_SEED, pd.MOVE_PROOF_SEED)
        self.assertEqual(ps.MOVE_PROOF_FORMAT, pd.MOVE_PROOF_FORMAT)
        self.assertIs(ps.driver_sha256, pd.driver_sha256)
        text = (ROOT / "gpu_engine" / "proof_scenarios.py").read_text(encoding="utf-8")
        self.assertNotIn("\nMOVE_PROOF_SEED = '", text)                              # one definition only
        self.assertNotIn("def driver_sha256", text)
        self.assertNotIn("getattr(mpv", text)                                         # no private verifier access

    def test_t1_oracle_groups_are_the_oracles(self):
        text = (ROOT / "gpu_engine" / "proof_oracle.py").read_text(encoding="utf-8")
        self.assertEqual(tuple(re.findall(r"CellGroup\('([a-z_]+)'", text)), ps.T1_ORACLE_GROUPS)

    def test_b07_cases_lane_kinds_and_plan_keys_are_the_builders(self):
        self.assertEqual(set(ps.B07_CASE_BY_KIND), set(mpv.LANE_KINDS))
        self.assertEqual(set(ps.B07_CASE_BY_KIND.values()), set(mp.B07_CASES))
        for kind, case in ps.B07_CASE_BY_KIND.items():
            self.assertTrue(case.split(".", 1)[1].startswith(kind))
        self.assertEqual(set(ps.PLAN_KEYS), set(mp.CHANCE_PLAN_KEYS))
        self.assertLess(set(ps.AUTHORED_LANE_KINDS), set(mpv.LANE_KINDS))


# ---- Schema refusals by name --------------------------------------------------------------------------------------------

def _has(errors, code, fragment=""):
    return any(e.startswith(code + ":") and fragment in e for e in errors)


class SchemaRefusalTests(unittest.TestCase):
    def test_valid_minimal_doc_has_no_schema_errors(self):
        self.assertEqual(ps.schema_errors(_doc()), [])
        ps.validate(_doc())

    def test_unknown_top_key_refused_by_name(self):
        doc = _doc()
        doc["extra"] = 1
        self.assertTrue(_has(ps.schema_errors(doc), "TOP_KEY_UNKNOWN", "'extra'"))

    def test_unknown_lane_key_refused_by_name(self):
        doc = _doc({"D01a": {"tackle.S.first": _lane(colour="red")}})
        self.assertTrue(_has(ps.schema_errors(doc), "LANE_KEY_UNKNOWN", "'colour'"))
        with self.assertRaises(ps.ScenarioSchemaError):
            ps.validate(doc)

    def test_missing_lane_key_refused_by_name(self):
        lane = _lane()
        del lane["plan"]
        self.assertTrue(_has(ps.schema_errors(_doc({"D01a": {"tackle.S.first": lane}})), "LANE_KEY_MISSING", "'plan'"))

    def test_unknown_macro_in_plan_refused_by_name(self):
        doc = _doc({"D01a": {"tackle.S.first": _lane(plan=["FOO0@1"])}})
        self.assertTrue(_has(ps.schema_errors(doc), "MACRO_UNKNOWN", "FOO0@1"))

    def test_unknown_or_missing_macro_definition_refused_by_name(self):
        doc = _doc()
        doc["macros"]["BAR<s>@<k>"] = "x"
        del doc["macros"]["TIE@<k>:<v>"]
        errors = ps.schema_errors(doc)
        self.assertTrue(_has(errors, "MACRO_UNKNOWN", "BAR"))
        self.assertTrue(_has(errors, "MACRO_MISSING", "TIE"))

    def test_unknown_meta_key_refused_by_name(self):
        doc = _doc(meta={"D01a": dict(D01A_META, flavour=1)})
        self.assertTrue(_has(ps.schema_errors(doc), "META_KEY_UNKNOWN", "'flavour'"))

    def test_unknown_script_option_refused_by_name(self):
        doc = _doc({"D01a": {"tackle.S.first": _lane(s=[["tackle", "splash", {"p3_replacements": []}]])}})
        self.assertTrue(_has(ps.schema_errors(doc), "SCRIPT_OPTION_UNKNOWN", "'p3_replacements'"))

    def test_recorded_lane_kind_refused(self):
        doc = _doc({"D01a": {"tackle.S.first": _lane(kind="recorded")}})
        self.assertTrue(_has(ps.schema_errors(doc), "LANE_KIND_RECORDED"))

    def test_impossible_blocked_and_proposed_entries_are_typed(self):
        doc = _doc({"D01a": {
            "tackle.P.first": {"impossible": "protect_precedes", "reason": "r", "sc": "tackle.scripted"},
            "tackle.M.first": _lane(br="M", proposed=False),
            "tackle.U.first": _lane(br="U", blocked=""),
            "tackle.I.first": _lane(br="I", blocked="GAPS.md G2", proposed=True)}})
        errors = ps.schema_errors(doc)
        self.assertTrue(_has(errors, "LANE_KEY_UNKNOWN", "'sc'"))
        self.assertTrue(_has(errors, "PROPOSED_NOT_TRUE", "tackle.M.first"))
        self.assertTrue(_has(errors, "BLOCKED_MALFORMED", "tackle.U.first"))
        self.assertTrue(_has(errors, "LANE_STATUS_AMBIGUOUS", "tackle.I.first"))

    def test_family_without_meta_and_schema_mismatch_refused(self):
        doc = _doc(meta={})
        doc["schema"] = "something.else"
        errors = ps.schema_errors(doc)
        self.assertTrue(_has(errors, "SCHEMA_MISMATCH"))
        self.assertTrue(_has(errors, "META_MISSING", "D01a"))

    def test_duplicate_json_key_refused(self):
        with self.assertRaises(ps.ScenarioSchemaError) as exc:
            ps.loads('{"schema": 1, "schema": 2}')
        self.assertTrue(any(e.startswith("JSON_DUPLICATE_KEY") for e in exc.exception.errors))

    def test_unknown_lead_and_bench_refused(self):
        doc = _doc({"D01a": {"tackle.S.first": _lane(p2="NOBODY", b1="B9")}})
        errors = ps.schema_errors(doc)
        self.assertTrue(_has(errors, "LEAD_UNKNOWN", "NOBODY"))
        self.assertTrue(_has(errors, "BENCH_UNKNOWN", "B9"))


# ---- Macro and alias expansion ------------------------------------------------------------------------------------------

class MacroAndAliasTests(unittest.TestCase):
    def test_macro_expansion_rows(self):
        self.assertEqual(ps.expand_macro("STRIKE0@1:95"), [
            [1, "accuracy", "accuracy", "draws.0.6", 0, 100, 95, "success"],
            [1, "critical", "critical", "draws.0.4", 15, 16, 1, "failure"],
            [1, "damage", "damage", "draws.0.5", 0, 16, None, None]])
        self.assertEqual(ps.expand_macro("MISS1@4:50"), [[4, "accuracy", "accuracy", "draws.1.6", 99, 100, 50, "failure"]])
        self.assertEqual(ps.expand_macro("HIT0@2:100"), [[2, "accuracy", "accuracy", "draws.0.6", 0, 100, 100, "success"]])
        self.assertEqual(ps.expand_macro("SWIFT1@3"), [[3, "critical", "critical", "draws.1.4", 15, 16, 1, "failure"],
                                                       [3, "damage", "damage", "draws.1.5", 0, 16, None, None]])
        self.assertEqual(ps.expand_macro("SECON0@1:10"),
                         [[1, "secondary", "secondary", "secondary.0", 0, 100, 10, "success"]])
        self.assertEqual(ps.expand_macro("SECOFF0@1:30"),
                         [[1, "secondary", "secondary", "secondary.0", 99, 100, 30, "failure"]])
        self.assertEqual(ps.expand_macro("TIE@2:1"), [[2, "move_tie", "move_tie", "draws.0.0", 1, 2, None, None]])
        self.assertEqual(ps.expand_macro("NOCRIT1@1"), [[1, "critical", "critical", "draws.1.4", 15, 16, 1, "failure"]])
        self.assertEqual(ps.expand_macro("DMG0@5"), [[5, "damage", "damage", "draws.0.5", 0, 16, None, None]])
        for bad in ("STRIKE0@1", "HIT2@1:95", "TIE@1", "HIT0@1:9.5", "strike0@1:95"):
            with self.assertRaises(ps.ScenarioSchemaError):
                ps.expand_macro(bad)

    def test_expand_plan_mixes_macros_and_rows_in_order(self):
        rows = ps.expand_plan(["HIT0@1:95", [1, "contact_static", "contact_static", "phazing.1", 0, 60, 20, "success"]])
        self.assertEqual([r["event"] for r in rows], ["accuracy", "contact_static"])
        self.assertEqual(set(rows[0]), set(ps.PLAN_KEYS))

    def test_aliases_expand_and_deduplicate(self):
        doc = _doc()
        self.assertEqual(ps.lead_set(doc, "J:roar,spikes"), ("Jolteon", "Volt Absorb", "", ["roar", "spikes", "splash"]))
        self.assertEqual(ps.lead_set(doc, "Z:tackle")[:2], ("Snorlax", "Immunity"))
        member = ps.team_member(*ps.lead_set(doc, "J:splash"), level=100)
        self.assertEqual(member["moves"], ["splash"])
        self.assertEqual(ps.lead_set(doc, "BLISSEY"), tuple(BLISSEY[:3]) + (BLISSEY[3],))

    def test_alias_doc_drift_refused(self):
        doc = _doc()
        doc["lead_library"]["J:<moves>"] = "['Pikachu', 'Static', '', [<moves>]]"
        self.assertTrue(_has(ps.schema_errors(doc), "ALIAS_DRIFT"))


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


class OutputAndJoinKeyTests(unittest.TestCase):
    def test_two_outputs_agree_on_join_keys(self):
        exp = ps.expand(_doc({"D01a": _d01a_family()}), "D01a")
        self.assertTrue(exp["runs"])
        for run in exp["runs"]:
            sid = run["run_input"]["scenario_identity"]
            self.assertEqual(run["capture"]["lanes"], len(sid["lanes"]))
            self.assertEqual(len(sid["lanes"]), len(run["capture"]["lane_cases"]))
            for i in range(len(sid["lanes"])):
                self.assertEqual(ps.capture_join_key(run["capture"], i, run["lane_kind"]), ps.declaration_join_key(sid, i))
                self.assertEqual(sid["lanes"][i]["teams_sha256"], mp.canonical_sha256(run["capture"]["lane_cases"][i]["teams"]))

    def test_join_key_detects_a_changed_capture(self):
        exp = ps.expand(_doc({"D01a": _d01a_family()}), "D01a")
        run = exp["runs"][0]
        sid = run["run_input"]["scenario_identity"]
        capture = copy.deepcopy(run["capture"])
        capture["lane_cases"][0]["teams"][1][0]["level"] = 99
        self.assertNotEqual(ps.capture_join_key(capture, 0, run["lane_kind"]), ps.declaration_join_key(sid, 0))
        capture = copy.deepcopy(run["capture"])
        capture["lane_cases"][0]["script"][0] = ["move:splash", "move:splash"]
        self.assertNotEqual(ps.capture_join_key(capture, 0, run["lane_kind"]), ps.declaration_join_key(sid, 0))
        capture = copy.deepcopy(run["capture"])
        capture["lane_cases"][0]["force"]["draws.0.6"] = 1
        self.assertNotEqual(ps.capture_join_key(capture, 0, run["lane_kind"]), ps.declaration_join_key(sid, 0))

    def test_declaration_lane_holds_exactly_the_builders_keys(self):
        exp = ps.expand(_doc({"D01a": _d01a_family()}), "D01a")
        builder_keys = {'lane', 'mechanic', 'branch', 'user_order', 'user_side', 'subject', 'lane_kind', 'teams_sha256',
                        'driver_sha256', 'force', 'execution_witness', 'chance_plan'}       # READ mp:634-635
        self.assertEqual(builder_keys, set(mpv._LANE_DECL_KEYS) | {'user_side', 'execution_witness'})
        for run in exp["runs"]:
            sid = run["run_input"]["scenario_identity"]
            self.assertEqual(set(sid), {"family", "scenario", "move", "seed", "steps", "lanes"})
            self.assertTrue(type(sid["seed"]) is str and sid["seed"])
            for i, lane in enumerate(sid["lanes"]):
                self.assertEqual(set(lane), builder_keys)
                self.assertEqual(lane["lane"], i)
                self.assertEqual(set(lane["execution_witness"]), {"move", "outcome"})
                self.assertTrue(all(set(p) == mp.CHANCE_PLAN_KEYS for p in lane["chance_plan"]))

    def test_blocked_impossible_and_proposed_lanes_are_not_emitted(self):
        exp = ps.expand(_doc({"D01a": _d01a_family()}), "D01a")
        emitted = _runnable(exp)
        report = exp["report"]
        self.assertNotIn("tackle.P.first", emitted)
        self.assertEqual([x["lane"] for x in report["impossible"]], ["tackle.P.first"])
        self.assertNotIn("tackle.M.first", emitted)
        self.assertEqual(report["blocked"][0]["gaps"], ["G2"])
        self.assertNotIn("tackle.P.second.PROPOSED", emitted)
        self.assertEqual([x["lane"] for x in report["proposed"]], ["tackle.P.second.PROPOSED"])
        runnable = sorted(report["runnable"])
        self.assertEqual(sorted(emitted), runnable)
        self.assertEqual(runnable, sorted(["tackle.S.first", "tackle.H.b", "tackle.U.first", "tackle.RO.tie0",
                                           "tackle.RO.tie1"]))
        c = ps.counts(report)
        self.assertEqual((c["runnable"], c["blocked"], c["impossible"], c["proposed"], c["refused"]), (5, 1, 1, 1, 0))
        self.assertEqual(c["blocked_by_gap"], {"G2": 1})

    def test_blocked_lane_static_findings_are_reported_not_emitted(self):
        family = {"intimidate.RO.tie0": dict(
            copy.deepcopy(PILOT_STATIC_S_FIRST), sc="static.random_order", kind="random_order",
            blocked="GAPS.md G6 (initial tie at step 0)",
            f={"initial_tie": 0, "draws.1.6": 0, "draws.1.4": 15, "draws.1.5": 0},
            plan=[[0, "initial_tie", "initial_tie", "initial_tie", 0, 2, None, None], "STRIKE1@1:95"],
            subj={"kind": "ability", "key": "intimidate", "role": "holder"})}
        meta = {"A-intimidate": {"mechanic": {"kind": "ability", "key": "intimidate"}, "host_move": "tackle"}}
        exp = ps.expand(_doc({"A-intimidate": family}, meta), "A-intimidate")
        self.assertEqual(exp["runs"], [])
        blocked = exp["report"]["blocked"][0]
        self.assertEqual(blocked["gaps"], ["G6"])
        # F.G6: the initial tie at the normalised step 0 is no longer a static finding.
        codes = [f["code"] for f in blocked["static_findings"]]
        self.assertNotIn("PLAN_STEP_BELOW_1", codes)
        self.assertNotIn("INITIAL_TIE_MALFORMED", codes)

    def test_scripts_are_padded_to_the_longest_lane_and_keyed_from_zero(self):
        exp = ps.expand(_doc({"D01a": _d01a_family()}), "D01a")
        run = next(r for r in exp["runs"] if r["scenario"] == "tackle.scripted")
        steps = run["run_input"]["scenario_identity"]["steps"]
        self.assertEqual(run["capture"]["steps"], steps)
        self.assertEqual(steps, 2)
        case = run["capture"]["lane_cases"][run["lane_names"].index("tackle.S.first")]
        self.assertEqual(case["script"], {0: ["move:tackle", "move:splash"], 1: ["move:splash", "move:splash"]})
        case = run["capture"]["lane_cases"][run["lane_names"].index("tackle.U.first")]
        self.assertEqual(case["script"], {0: ["move:splash", "move:substitute"], 1: ["move:tackle", "move:splash"]})

    def test_padding_needs_the_pad_move_in_the_lead_set(self):
        family = {"tackle.S.first": _lane(p1=["Jolteon", "Volt Absorb", "", ["tackle"]]),
                  "tackle.U.first": _lane(br="U", s=[["splash", "substitute"], ["tackle", "splash"]],
                                          plan=["STRIKE0@2:95"])}
        report = ps.expand(_doc({"D01a": family}), "D01a")["report"]
        self.assertEqual(_codes(report, "tackle.S.first"), ["PAD_MOVE_NOT_IN_LEAD_SET"])

    def test_required_events_case_plan_controls_and_mixed_order(self):
        exp = ps.expand(_doc({"D01a": _d01a_family()}), "D01a")
        scripted = next(r for r in exp["runs"] if r["scenario"] == "tackle.scripted")
        i = scripted["lane_names"].index("tackle.S.first")
        events = [e for e in scripted["run_input"]["required_events"] if e["lane"] == i]
        self.assertEqual(events, [
            {"lane": i, "step": 1, "event": "accuracy", "role": "accuracy", "coordinate": "draws.0.6", "outcome": "below"},
            {"lane": i, "step": 1, "event": "critical", "role": "critical", "coordinate": "draws.0.4",
             "outcome": "at_or_above"}])
        # F.G8: no default B07 case is generated for any step; lanes without declared cases have no case-plan entry.
        self.assertEqual(scripted["run_input"]["case_plan"], [])
        self.assertEqual(scripted["case_ids"], {"tackle.scripted": []})
        self.assertEqual(sorted(exp["report"]["no_case_plan"]), sorted(exp["report"]["runnable"]))
        h = scripted["lane_names"].index("tackle.H.b")
        self.assertEqual(scripted["run_input"]["controls"], [{"observer": "p1", "lanes": [i, h], "step": 1}])
        ro = next(r for r in exp["runs"] if r["scenario"] == "tackle.random_order")
        self.assertEqual(ro["run_input"]["mixed_order"], [{"step": 1, "lanes": [0, 1]}])
        self.assertEqual(ro["run_input"]["case_plan"], [])
        self.assertEqual(ro["lane_kinds"], {"tackle.random_order": "random_order"})

    def test_blocked_mixed_order_group_is_not_emitted(self):
        meta = dict(D01A_META, mixed_order=[{"step": 1, "lanes": ["tackle.RO.tie0", "tackle.RO.tie1"], "blocked": "G6"}])
        exp = ps.expand(_doc({"D01a": _d01a_family()}, {"D01a": meta}), "D01a")
        self.assertTrue(all(not r["run_input"]["mixed_order"] for r in exp["runs"]))
        self.assertTrue(exp["report"]["groups_not_emitted"][0]["reason"].startswith("blocked"))


# ---- Static verifier rules: one negative each ---------------------------------------------------------------------------

STATIC_VERIFIER_RULE_CASES = [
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
]

LANE_LEVEL_REFUSAL_CASES = [
    (_lane(br="Z"), "BRANCH_NOT_IN_FAMILY"),
    (_lane(br="P", plan=["HIT0@1:95"], f={"draws.0.6": 0}), "ORDER_RECORDED_UNREACHABLE"),
    (_lane(s=[["tackle", "switch:Linoone"]]), "NEEDS_SCRIPTED_SWITCH"),
    (_lane(s=[["tackle", "splash", {"p2_replacements": ["switch 2"]}]]), "NEEDS_SCRIPTED_SWITCH"),
    (_lane(s=[["earthquake", "splash"]]), "SCRIPT_MOVE_NOT_IN_LEAD_SET"),
    (_lane(p1=["Jolteon", "Volt Absorb", "", ["tackle", "a", "b", "c", "d"]]), "TEAM_MOVES"),
]


class StaticRuleTests(unittest.TestCase):
    def test_static_verifier_rule_refuses_the_lane_by_name(self):
        for case, (lane, code) in enumerate(STATIC_VERIFIER_RULE_CASES):
            with self.subTest(case=case, code=code):
                report = ps.expand(_doc({"D01a": {"tackle.S.first": lane}}), "D01a")["report"]
                self.assertEqual(report["runnable"], [])
                self.assertIn(code, _codes(report, "tackle.S.first"))

    def test_static_rules_pass_the_pilot_lanes(self):
        for lane in (PILOT_TACKLE_S_FIRST, PILOT_STATIC_S_FIRST):
            plan = ps.expand_plan(lane["plan"])
            self.assertEqual(ps.static_plan_refusals(dict(lane["f"]), plan), [])
        self.assertFalse(hasattr(ps, "verifier_cross_check"))               # the private-getattr cross check is gone

    def test_the_public_rules_catch_a_malformed_coordinate(self):
        force = {"Bad.Coord": 0}
        plan = [dict(zip(ps.PLAN_KEYS, [1, "accuracy", "accuracy", "Bad.Coord", 0, 100, 95, "success"]))]
        codes = [c for c, _ in ps.static_plan_refusals(force, plan)]
        self.assertIn("PLAN_COORDINATE_MALFORMED", codes)
        self.assertIn("FORCE_COORDINATE_MALFORMED", codes)

    def test_lane_level_refusals(self):
        for case, (lane, code) in enumerate(LANE_LEVEL_REFUSAL_CASES):
            with self.subTest(case=case, code=code):
                report = ps.expand(_doc({"D01a": {"tackle.S.first": lane}}), "D01a")["report"]
                self.assertIn(code, _codes(report, "tackle.S.first"))

    def test_holder_family_without_host_move_is_refused(self):
        meta = {"I-pinch": {"mechanic": {"kind": "item", "key": "<member>"}}}
        lane = dict(copy.deepcopy(PILOT_STATIC_S_FIRST), sc="apicotberry.s1",
                    subj={"kind": "item", "key": "apicotberry", "role": "holder"})
        report = ps.expand(_doc({"I-pinch": {"apicotberry.S.first": lane}}, meta), "I-pinch")["report"]
        self.assertIn("NO_HOST_MOVE", _codes(report, "apicotberry.S.first"))

    def test_host_moves_free_text_is_refused_not_read_by_first_token(self):
        meta = {"I-type": {"mechanic": {"kind": "item", "key": "<member>"}, "host_moves": {"silkscarf": "tackle (95)"}}}
        lane = _lane(sc="silkscarf.s1", p1=["Jolteon", "Volt Absorb", "Silk Scarf", ["tackle", "splash"]],
                     subj={"kind": "item", "key": "silkscarf", "role": "holder"}, sh="HOLDER")
        errors = ps.schema_errors(_doc({"I-type": {"silkscarf.S.first": lane}}, meta))
        self.assertTrue(_has(errors, "META_KEY_UNSUPPORTED", "'host_moves'"))

    def test_a_scenario_mixing_lane_kinds_is_refused(self):
        family = {"tackle.S.first": _lane(),
                  "tackle.RO.tie0": _lane(kind="random_order", f={"draws.0.0": 0, "draws.0.6": 0, "draws.0.4": 15,
                                                                  "draws.0.5": 0}, plan=["TIE@1:0", "STRIKE0@1:95"])}
        report = ps.expand(_doc({"D01a": family}), "D01a")["report"]
        codes = _codes(report, "tackle.S.first")
        self.assertEqual(codes, _codes(report, "tackle.RO.tie0"))
        self.assertEqual(codes, ["SCENARIO_INCONSISTENT"])


# ---- Round trip of two real pilot lanes ---------------------------------------------------------------------------------

class PilotRoundTripTests(unittest.TestCase):
    def test_pilot_lane_d01a_tackle_s_first_round_trip(self):
        exp = ps.expand(_doc(), "D01a")
        [run] = exp["runs"]
        case = run["capture"]["lane_cases"][0]
        self.assertEqual(run["capture"]["name"], "tackle.scripted")
        self.assertEqual(run["capture"]["move"], "tackle")
        self.assertEqual(run["capture"]["policy"], ps.AUTHORED_POLICY)
        self.assertEqual(case["label"], "tackle.S.first")
        self.assertEqual(case["entries"], [])
        self.assertEqual(case["teams"][0][0], {"species": "Jolteon", "moves": ["tackle", "splash"],
                                               "ability": "Volt Absorb", "item": "", "level": 100})
        self.assertEqual(case["teams"][1][0], {"species": "Blissey",
                                               "moves": ["splash", "protect", "substitute", "doubleteam"],
                                               "ability": "Natural Cure", "item": "", "level": 100})
        self.assertEqual([m["species"] for m in case["teams"][0][1:]], ["Furret", "Linoone", "Dodrio", "Starmie", "Raticate"])
        self.assertEqual([m["species"] for m in case["teams"][1][1:]], ["Sentret", "Zigzagoon", "Doduo", "Staryu", "Rattata"])
        self.assertEqual(case["force"], {"draws.0.6": 0, "draws.0.4": 15, "draws.0.5": 0})
        self.assertEqual(case["script"], {0: ["move:tackle", "move:splash"]})
        lane = run["run_input"]["scenario_identity"]["lanes"][0]
        self.assertEqual(lane["mechanic"], {"kind": "move", "key": "tackle"})
        self.assertEqual((lane["branch"], lane["user_order"], lane["user_side"], lane["subject"], lane["lane_kind"]),
                         ("S", "first", 0, None, "scripted"))
        self.assertEqual(lane["execution_witness"], {"move": "tackle", "outcome": "S_HIT"})
        self.assertEqual(lane["chance_plan"], [dict(zip(ps.PLAN_KEYS, r)) for r in ps.expand_macro("STRIKE0@1:95")])
        self.assertEqual(lane["driver_sha256"], ps.driver_sha256(run["capture"], 0))

    def test_pilot_lane_a_static_s_first_round_trip(self):
        doc = _doc({"A-static": {"static.S.first": copy.deepcopy(PILOT_STATIC_S_FIRST)}},
                   {"A-static": copy.deepcopy(STATIC_META)})
        exp = ps.expand(doc, "A-static")
        [run] = exp["runs"]
        sid = run["run_input"]["scenario_identity"]
        self.assertEqual((sid["family"], sid["scenario"], sid["move"], sid["steps"]), ("A-static", "static.s1", "tackle", 1))
        lane = sid["lanes"][0]
        self.assertEqual(lane["mechanic"], {"kind": "ability", "key": "static"})
        self.assertEqual(lane["subject"], {"kind": "ability", "key": "static", "role": "holder"})
        case = run["capture"]["lane_cases"][0]
        self.assertEqual(case["teams"][0][0], {"species": "Electrode", "moves": ["splash"], "ability": "Static", "item": "",
                                               "level": 80})
        self.assertEqual(case["teams"][1][0]["species"], "Snorlax")
        self.assertEqual(case["teams"][1][0]["moves"], ["tackle", "splash"])
        self.assertEqual(case["script"], {0: ["move:splash", "move:tackle"]})
        self.assertEqual(lane["chance_plan"][-1], {"step": 1, "event": "contact_static", "role": "contact_static",
                                                   "coordinate": "phazing.1", "draw": 0, "bound": 60, "threshold": 20,
                                                   "outcome": "success"})
        self.assertEqual([e["outcome"] for e in run["run_input"]["required_events"]], ["below", "at_or_above", "below"])
        self.assertEqual(ps.capture_join_key(run["capture"], 0, "scripted"), ps.declaration_join_key(sid, 0))

    def test_written_files_round_trip_with_int_script_keys_and_refuse_overwrite(self):
        tmp_path = _tmp_path(self)
        exp = ps.expand(_doc({"D01a": _d01a_family()}), "D01a")
        paths = ps.write_outputs(exp, tmp_path)
        self.assertIn(tmp_path / "D01a" / "report.json", paths)
        for run in exp["runs"]:
            loaded = ps.load_capture(tmp_path / "D01a" / f"{run['scenario']}.capture.json")
            self.assertEqual(loaded, run["capture"])
            self.assertTrue(all(type(k) is int for c in loaded["lane_cases"] for k in c["script"]))
            part = json.loads((tmp_path / "D01a" / f"{run['scenario']}.run_input.json").read_text())
            sid = part["scenario_identity"]
            for i in range(len(sid["lanes"])):
                self.assertEqual(ps.capture_join_key(loaded, i, run["lane_kind"]), ps.declaration_join_key(sid, i))
        with self.assertRaises(FileExistsError):
            ps.write_outputs(exp, tmp_path)

    def test_driver_digest_is_the_same_for_str_and_int_script_keys(self):
        run = ps.expand(_doc(), "D01a")["runs"][0]
        as_json = json.loads(json.dumps(run["capture"]))
        self.assertEqual(ps.driver_sha256(as_json, 0), ps.driver_sha256(run["capture"], 0))


# ---- gen3-PV9: annotations never reach identity ---------------------------------------------------------------------------

def _identity_parts(run):
    """Everything of a run that is hashed or played: the capture scenario and the run input (identity, events, plan)."""
    return run["capture"], run["run_input"]


TOP_LEVEL_NOTES_ACCEPTED = ["a str", {"any": ["object", 1]}, {}]
TOP_LEVEL_NOTES_REFUSED = [["a", "list"], 3, None]


class AnnotationTests(unittest.TestCase):
    def test_lane_note_changes_no_capture_and_no_digest(self):
        plain = ps.expand(_doc({"D01a": _d01a_family()}), "D01a")
        family = _d01a_family()
        family["tackle.S.first"]["note"] = "NOTE-TEXT-ONE"
        family["tackle.RO.tie0"]["note"] = "NOTE-TEXT-TWO"
        noted = ps.expand(_doc({"D01a": family}), "D01a")
        self.assertEqual(len(plain["runs"]), len(noted["runs"]))
        for a, b in zip(plain["runs"], noted["runs"]):
            self.assertEqual(_identity_parts(a), _identity_parts(b))
            sa, sb = a["run_input"]["scenario_identity"], b["run_input"]["scenario_identity"]
            for i in range(len(sa["lanes"])):
                for key in ("teams_sha256", "driver_sha256"):
                    self.assertEqual(sa["lanes"][i][key], sb["lanes"][i][key])
                self.assertEqual(mp.canonical_sha256(sa["lanes"][i]["force"]), mp.canonical_sha256(sb["lanes"][i]["force"]))
                self.assertEqual(ps.capture_join_key(b["capture"], i, b["lane_kind"]),
                                 ps.capture_join_key(a["capture"], i, a["lane_kind"]))
            text = json.dumps(_identity_parts(b))
            self.assertNotIn("NOTE-TEXT", text)                                  # cannot reach any hashed structure
            self.assertEqual({k: v for k, v in a.items() if k != "lane_notes"},
                             {k: v for k, v in b.items() if k != "lane_notes"})
        notes = {n: t for run in noted["runs"] for n, t in run["lane_notes"].items()}
        self.assertEqual(notes, {"tackle.S.first": "NOTE-TEXT-ONE", "tackle.RO.tie0": "NOTE-TEXT-TWO"})
        self.assertTrue(all(run["lane_notes"] == {} for run in plain["runs"]))

    def test_lane_note_is_written_only_to_the_run_input_part(self):
        tmp_path = _tmp_path(self)
        family = _d01a_family()
        family["tackle.S.first"]["note"] = "NOTE-TEXT-ONE"
        exp = ps.expand(_doc({"D01a": family}), "D01a")
        ps.write_outputs(exp, tmp_path)
        part = json.loads((tmp_path / "D01a" / "tackle.scripted.run_input.json").read_text())
        self.assertEqual(part["lane_notes"], {"tackle.S.first": "NOTE-TEXT-ONE"})
        self.assertNotIn("NOTE-TEXT", json.dumps(part["scenario_identity"]))
        self.assertNotIn("NOTE-TEXT", (tmp_path / "D01a" / "tackle.scripted.capture.json").read_text())

    def test_lane_note_must_be_a_str(self):
        doc = _doc({"D01a": {"tackle.S.first": _lane(note={"x": 1})}})
        self.assertTrue(_has(ps.schema_errors(doc), "LANE_NOTE_MALFORMED", "tackle.S.first.note"))

    def test_top_level_note_is_str_or_object_and_never_inspected(self):
        for note in TOP_LEVEL_NOTES_ACCEPTED:
            with self.subTest(note=note):
                doc = _doc({"D01a": _d01a_family()})
                doc["note"] = note
                self.assertEqual(ps.schema_errors(doc), [])
                reference = _doc({"D01a": _d01a_family()})
                del reference["note"]
                self.assertEqual(ps.expand(doc, "D01a"), ps.expand(reference, "D01a"))

    def test_top_level_note_of_another_type_is_refused(self):
        for note in TOP_LEVEL_NOTES_REFUSED:
            with self.subTest(note=note):
                doc = _doc()
                doc["note"] = note
                self.assertTrue(_has(ps.schema_errors(doc), "NOTE_MALFORMED"))

    def test_meta_annotation_keys_are_accepted_and_change_nothing(self):
        meta = dict(D01A_META, boundary_map={"boundary:x:0": "text"}, member_checks=["a"], sim=["x.ts:1"],
                    numerical_controls={"k": 1})
        doc = _doc({"D01a": _d01a_family()}, {"D01a": meta})
        self.assertEqual(ps.schema_errors(doc), [])
        self.assertEqual(ps.expand(doc, "D01a")["runs"], ps.expand(_doc({"D01a": _d01a_family()}), "D01a")["runs"])

    def test_unsupported_meta_key_is_refused_by_name(self):
        meta = dict(D01A_META, host_moves={"tackle": "tackle"})
        errors = ps.schema_errors(_doc(meta={"D01a": meta}))
        self.assertTrue(_has(errors, "META_KEY_UNSUPPORTED", "'host_moves'"))
        self.assertFalse(_has(errors, "META_KEY_UNKNOWN"))

    def test_the_old_untyped_scenarios_shape_is_refused_by_name(self):
        meta = dict(D01A_META, scenarios={"tackle.scripted": {"move": "tackle", "steps": 1}})
        errors = ps.schema_errors(_doc(meta={"D01a": meta}))
        self.assertTrue(_has(errors, "SCENARIO_DECL_KEY_UNKNOWN", "'move'"))
        for key in ("host_move", "lane_kind", "status"):
            self.assertTrue(_has(errors, "SCENARIO_DECL_KEY_MISSING", f"'{key}'"))

    def test_every_meta_key_class_is_disjoint(self):
        self.assertFalse(ps.META_KEYS & ps.META_ANNOTATION_KEYS)
        self.assertFalse((ps.META_KEYS | ps.META_ANNOTATION_KEYS) & set(ps.META_KEYS_UNSUPPORTED))

    def test_mixed_order_entry_may_carry_a_note(self):
        meta = dict(D01A_META, mixed_order=[{"step": 1, "lanes": ["tackle.RO.tie0", "tackle.RO.tie1"], "note": "why"}])
        exp = ps.expand(_doc({"D01a": _d01a_family()}, {"D01a": meta}), "D01a")
        ro = next(r for r in exp["runs"] if r["scenario"] == "tackle.random_order")
        self.assertEqual(ro["run_input"]["mixed_order"], [{"step": 1, "lanes": [0, 1]}])


# ---- gen3-PV9: real lane parameters ---------------------------------------------------------------------------------------

MALFORMED_GENDERS = ["m", "X", 1, None, ""]
MALFORMED_HAPPINESS = [-1, 256, "0", 1.0, True]


class LaneParameterTests(unittest.TestCase):
    def test_gender_reaches_the_capture_set_and_the_teams_digest(self):
        plain = ps.expand(_doc(), "D01a")["runs"][0]
        gendered = ps.expand(_doc({"D01a": {"tackle.S.first": _lane(g1="F", g2="M")}}), "D01a")["runs"][0]
        case = gendered["capture"]["lane_cases"][0]
        self.assertEqual(case["teams"][0][0]["gender"], "F")
        self.assertEqual(case["teams"][1][0]["gender"], "M")
        self.assertTrue(all("gender" not in m for team in case["teams"] for m in team[1:]))   # leads only
        self.assertNotIn("gender", plain["capture"]["lane_cases"][0]["teams"][0][0])          # unchanged without g<n>
        a = plain["run_input"]["scenario_identity"]["lanes"][0]["teams_sha256"]
        b = gendered["run_input"]["scenario_identity"]["lanes"][0]["teams_sha256"]
        self.assertNotEqual(a, b)
        sid = gendered["run_input"]["scenario_identity"]
        self.assertEqual(ps.capture_join_key(gendered["capture"], 0, "scripted"), ps.declaration_join_key(sid, 0))

    def test_malformed_gender_is_refused(self):
        for value in MALFORMED_GENDERS:
            with self.subTest(value=value):
                doc = _doc({"D01a": {"tackle.S.first": _lane(g2=value)}})
                self.assertTrue(_has(ps.schema_errors(doc), "GENDER_MALFORMED", "tackle.S.first.g2"))

    def test_malformed_happiness_is_refused(self):
        for value in MALFORMED_HAPPINESS:
            with self.subTest(value=value):
                doc = _doc({"D01a": {"tackle.S.first": _lane(hap1=value)}})
                self.assertTrue(_has(ps.schema_errors(doc), "HAPPINESS_MALFORMED", "tackle.S.first.hap1"))

    def test_happiness_is_valid_but_the_lane_is_refused_unsupported(self):
        doc = _doc({"D01a": {"tackle.S.first": _lane(hap1=0),
                             "tackle.H.b": _lane(b2="B2H", hap2=255, blocked="GAPS.md G27 (happiness)")}})
        self.assertEqual(ps.schema_errors(doc), [])
        report = ps.expand(doc, "D01a")["report"]
        self.assertEqual(report["runnable"], [])
        self.assertEqual(_codes(report, "tackle.S.first"), ["LANE_PARAMETER_UNSUPPORTED"])
        detail = report["refused"][0]["refusals"][0]["detail"]
        self.assertTrue(detail.startswith("hap1: "))
        blocked = report["blocked"][0]
        self.assertEqual([f["code"] for f in blocked["static_findings"]], ["LANE_PARAMETER_UNSUPPORTED"])
        self.assertTrue(blocked["static_findings"][0]["detail"].startswith("hap2: "))


# ---- gen3-PV9: parameterised aliases ----------------------------------------------------------------------------------------

SNOR_TF = "['Snorlax', 'Thick Fat', '', [<moves>, 'splash']] (Spe 117). Used where a lane needs Thick Fat."

MALFORMED_ALIAS_DEFINITIONS = ["Snorlax with Thick Fat", ["Snorlax", "Thick Fat", "", ["splash"]],
                               "['Snorlax', 'Thick Fat', '', ['splash']]"]


class ParameterisedAliasTests(unittest.TestCase):
    def test_parameterised_alias_expands_from_its_definition(self):
        doc = _doc({"D01a": {"tackle.S.first": _lane(p2="SNOR_TF:safeguard")}})
        doc["lead_library"]["SNOR_TF:<moves>"] = SNOR_TF
        self.assertEqual(ps.schema_errors(doc), [])
        self.assertEqual(ps.lead_set(doc, "SNOR_TF:safeguard,rest"),
                         ("Snorlax", "Thick Fat", "", ["safeguard", "rest", "splash"]))
        case = ps.expand(doc, "D01a")["runs"][0]["capture"]["lane_cases"][0]
        self.assertEqual(case["teams"][1][0], {"species": "Snorlax", "moves": ["safeguard", "splash"],
                                               "ability": "Thick Fat", "item": "", "level": 100})

    def test_parameterised_alias_without_extra_moves_and_with_an_item(self):
        doc = _doc()
        doc["lead_library"]["HOLD:<moves>"] = "['Snorlax', 'Thick Fat', 'Leftovers', [<moves>]]"
        self.assertEqual(ps.schema_errors(doc), [])
        self.assertEqual(ps.lead_set(doc, "HOLD:splash"), ("Snorlax", "Thick Fat", "Leftovers", ["splash"]))

    def test_malformed_alias_definition_is_refused(self):
        for value in MALFORMED_ALIAS_DEFINITIONS:
            with self.subTest(value=value):
                doc = _doc()
                doc["lead_library"]["SNOR_TF:<moves>"] = value
                self.assertTrue(_has(ps.schema_errors(doc), "ALIAS_MALFORMED", "SNOR_TF:<moves>"))

    def test_undefined_alias_is_refused_and_other_colon_keys_are_reserved(self):
        doc = _doc({"D01a": {"tackle.S.first": _lane(p2="SNOR_TF:safeguard")}})
        doc["lead_library"]["X:y"] = list(BLISSEY)
        errors = ps.schema_errors(doc)
        self.assertTrue(_has(errors, "LEAD_UNKNOWN", "SNOR_TF:safeguard"))
        self.assertTrue(_has(errors, "LEAD_MALFORMED", "lead_library.X:y"))


# ---- gen3-PV9: step options and one-pass schema errors -----------------------------------------------------------------------

class OnePassSchemaTests(unittest.TestCase):
    def test_p1_replacements_pass_the_schema_and_are_refused_at_expand(self):
        lane = _lane(s=[["tackle", "splash", {"p1_replacements": ["switch 2"]}]])
        doc = _doc({"D01a": {"tackle.S.first": lane}})
        self.assertEqual(ps.schema_errors(doc), [])
        self.assertIn("NEEDS_SCRIPTED_SWITCH", _codes(ps.expand(doc, "D01a")["report"], "tackle.S.first"))

    def test_schema_errors_reports_every_independent_error_in_one_pass(self):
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
            self.assertTrue(_has(errors, code, fragment), (code, errors))
        with self.assertRaises(ps.ScenarioSchemaError) as exc:
            ps.validate(doc)
        self.assertEqual(exc.exception.errors, errors)                      # still refused as a whole

    def test_missing_and_malformed_sections_do_not_hide_lane_errors(self):
        doc = _doc({"D01a": {"tackle.S.first": _lane(br="Q", p2="NOBODY")}})
        del doc["macros"]
        doc["shapes"] = ["not", "an", "object"]
        errors = ps.schema_errors(doc)
        self.assertTrue(_has(errors, "TOP_KEY_MISSING", "'macros'"))
        self.assertTrue(_has(errors, "SECTION_MALFORMED", "shapes"))
        self.assertTrue(_has(errors, "BRANCH_UNKNOWN", "'Q'"))
        self.assertTrue(_has(errors, "LEAD_UNKNOWN", "NOBODY"))
        self.assertFalse(_has(errors, "SHAPE_UNKNOWN"))                     # needs the shapes section: skipped

    def test_missing_lane_key_does_not_hide_the_other_lane_checks(self):
        lane = _lane(ord="third", p1="NOBODY")
        del lane["plan"]
        errors = ps.schema_errors(_doc({"D01a": {"tackle.S.first": lane}}))
        self.assertTrue(_has(errors, "LANE_KEY_MISSING", "'plan'"))
        self.assertTrue(_has(errors, "ORDER_UNKNOWN", "'third'"))
        self.assertTrue(_has(errors, "LEAD_UNKNOWN", "NOBODY"))


# ---- CLI ----------------------------------------------------------------------------------------------------------------

class CliTests(unittest.TestCase):
    """The former pytest capsys fixture: stdout and stderr are captured for the whole test body."""

    def test_cli_check_prints_counts(self):
        tmp_path = _tmp_path(self)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            path = tmp_path / "authored.json"
            path.write_text(json.dumps(_doc({"D01a": _d01a_family()})))
            self.assertEqual(ps.main([str(path), "--check"]), 0)
        self.assertIn("D01a: runnable 5, blocked 1 (G2 1), impossible 1, proposed 1, refused 0", out.getvalue())

    def test_cli_writes_run_inputs_and_refuses_a_bad_file(self):
        tmp_path = _tmp_path(self)
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            path = tmp_path / "authored.json"
            path.write_text(json.dumps(_doc({"D01a": _d01a_family()})))
            self.assertEqual(ps.main([str(path), "--family", "D01a", "--out", str(tmp_path / "out")]), 0)
            self.assertTrue((tmp_path / "out" / "D01a" / "tackle.scripted.capture.json").exists())
            bad = tmp_path / "bad.json"
            doc = _doc()
            doc["extra"] = 1
            bad.write_text(json.dumps(doc))
            self.assertEqual(ps.main([str(bad), "--check"]), 1)
        self.assertIn("TOP_KEY_UNKNOWN", err.getvalue())


# ---- Review round 2, E: typed host-bound scenarios -------------------------------------------------------------------------

def _decl(host, steps=1, kind="scripted", status="runnable", **extra):
    d = {"host_move": host, "steps": steps, "lane_kind": kind, "status": status}
    d.update(extra)
    return d


# The two worked examples of RESULT.md (an ability holder family and an item holder family).
ABILITY_META = {"subject": "holder", "mechanic": {"kind": "ability", "key": "static"}, "lane_branches": ["S"],
                "scenarios": {"static.s1": _decl("tackle")}}
ITEM_META = {"subject": "holder", "mechanic": {"kind": "item", "key": "<member>"}, "lane_branches": ["S"],
             "scenarios": {"silkscarf.s1": _decl("tackle")}}


def _item_lane(**changes):
    lane = _lane(sc="silkscarf.s1", p1=["Jolteon", "Volt Absorb", "Silk Scarf", ["tackle", "splash"]],
                 subj={"kind": "item", "key": "silkscarf", "role": "holder"}, sh="HOLDER")
    lane.update(changes)
    return lane


def _item_doc(meta_changes=None, lanes=None):
    meta = copy.deepcopy(ITEM_META)
    meta.update(meta_changes or {})
    return _doc({"I-type": lanes if lanes is not None else {"silkscarf.S.first": _item_lane()}}, {"I-type": meta})


SCENARIO_DECLARATION_CONFLICTS = [
    (None, {"silkscarf.S.first": _item_lane(sc="silkscarf.other")}, "SCENARIO_UNKNOWN"),
    (None, {"silkscarf.S.first": _item_lane(sc="silkscarf.other")}, "SCENARIO_UNREFERENCED"),
    ({"scenarios": {"silkscarf.s1": _decl("tackle", kind="random_order")}}, None, "SCENARIO_KIND_CONFLICT"),
    ({"scenarios": {"silkscarf.s1": _decl("tackle", steps=1)}},
     {"silkscarf.S.first": _item_lane(s=[["splash", "splash"], ["tackle", "splash"]], plan=["STRIKE0@2:95"])},
     "SCENARIO_STEPS_CONFLICT"),
    ({"scenarios": {"silkscarf.s1": _decl("tackle", status="proposed")}}, None, "SCENARIO_STATUS_CONFLICT"),
    ({"scenarios": {"silkscarf.s1": _decl("tackle", status="blocked")}}, None, "SCENARIO_STATUS_MALFORMED"),
    ({"host_move": "tackle"}, None, "META_HOST_MOVE_DISCARDED"),
    ({"scenarios": {"silkscarf.s1": dict(_decl("tackle"), proposed=True)}}, None, "SCENARIO_DECL_KEY_UNKNOWN"),
    ({"scenarios": {"silkscarf.s1": _decl("tackle", pad=["splash", "splash"])}}, None, "SCENARIO_PAD_MALFORMED"),
    ({"scenarios": {}}, None, "SCENARIOS_MALFORMED"),
]


class HostBoundScenarioTests(unittest.TestCase):
    def test_ability_holder_family_binds_its_host_move_in_a_declaration(self):
        doc = _doc({"A-static": {"static.S.first": copy.deepcopy(PILOT_STATIC_S_FIRST)}},
                   {"A-static": copy.deepcopy(ABILITY_META)})
        self.assertEqual(ps.schema_errors(doc), [])
        [run] = ps.expand(doc, "A-static")["runs"]
        sid = run["run_input"]["scenario_identity"]
        self.assertEqual(sid["move"], "tackle")
        self.assertEqual(sid["lanes"][0]["mechanic"], {"kind": "ability", "key": "static"})
        self.assertEqual(run["scenario_declaration"], {"scenario": "static.s1", "declared": True, "host_move": "tackle",
                                                       "mechanic": {"kind": "ability", "key": "static"}, "steps": 1,
                                                       "lane_kind": "scripted", "status": "runnable", "pad": None})

    def test_item_holder_family_keeps_the_mechanic_distinct_from_the_host_move(self):
        [run] = ps.expand(_item_doc(), "I-type")["runs"]
        sid = run["run_input"]["scenario_identity"]
        lane = sid["lanes"][0]
        self.assertEqual(sid["move"], "tackle")
        self.assertEqual(lane["execution_witness"]["move"], "tackle")
        self.assertEqual(lane["mechanic"], {"kind": "item", "key": "silkscarf"})
        self.assertEqual(run["capture"]["move"], "tackle")
        self.assertEqual(ps.capture_join_key(run["capture"], 0, "scripted"), ps.declaration_join_key(sid, 0))

    def test_scenario_declaration_conflicts_are_schema_errors(self):
        for case, (meta_changes, lanes, code) in enumerate(SCENARIO_DECLARATION_CONFLICTS):
            with self.subTest(case=case, code=code):
                self.assertTrue(_has(ps.schema_errors(_item_doc(meta_changes, lanes)), code))

    def test_a_move_family_scenario_move_must_be_the_member(self):
        meta = dict(D01A_META, scenarios={"tackle.scripted": _decl("bodyslam")})
        self.assertTrue(_has(ps.schema_errors(_doc(meta={"D01a": meta})), "SCENARIO_MOVE_CONFLICT"))
        meta = dict(D01A_META, scenarios={"tackle.scripted": _decl("tackle")})
        self.assertEqual(ps.schema_errors(_doc(meta={"D01a": meta})), [])

    def test_status_lanes_follow_their_scenario(self):
        meta = {"scenarios": {"silkscarf.s1": _decl("tackle", status="blocked", blocked="GAPS.md G2 (test)")}}
        exp = ps.expand(_item_doc(meta, {"silkscarf.S.first": _item_lane(blocked="GAPS.md G2 (test)")}), "I-type")
        self.assertEqual(exp["runs"], [])
        self.assertEqual(exp["report"]["blocked"][0]["lane"], "silkscarf.S.first")

    def test_padding_needs_a_declared_pad(self):
        lanes = {"silkscarf.S.first": _item_lane()}
        report = ps.expand(_item_doc({"scenarios": {"silkscarf.s1": _decl("tackle", steps=2)}}, lanes), "I-type")["report"]
        self.assertEqual(_codes(report, "silkscarf.S.first"), ["PAD_NOT_DECLARED"])
        doc = _item_doc({"scenarios": {"silkscarf.s1": _decl("tackle", steps=2, pad=["move:splash", "move:splash"])}},
                        lanes)
        [run] = ps.expand(doc, "I-type")["runs"]
        self.assertEqual(run["capture"]["lane_cases"][0]["script"], {0: ["move:tackle", "move:splash"],
                                                                     1: ["move:splash", "move:splash"]})
        self.assertEqual(run["scenario_declaration"]["pad"], ["move:splash", "move:splash"])
        self.assertEqual(run["capture"]["steps"], 2)

    def test_a_roll_in_a_padded_step_is_refused(self):
        lanes = {"silkscarf.S.first": _item_lane(plan=["HIT0@1:95", "NOCRIT0@2", "DMG0@2"])}
        doc = _item_doc({"scenarios": {"silkscarf.s1": _decl("tackle", steps=2, pad=["move:splash", "move:splash"])}},
                        lanes)
        self.assertIn("PLAN_STEP_BEYOND_SCRIPT", _codes(ps.expand(doc, "I-type")["report"], "silkscarf.S.first"))

    def test_a_host_move_no_step_plays_is_refused(self):
        doc = _item_doc({"scenarios": {"silkscarf.s1": _decl("bodyslam")}})
        self.assertIn("HOST_MOVE_NOT_SCRIPTED", _codes(ps.expand(doc, "I-type")["report"], "silkscarf.S.first"))

    def test_no_host_is_inferred_from_the_first_scripted_move(self):
        meta = {"I-type": {"mechanic": {"kind": "item", "key": "<member>"}}}
        report = ps.expand(_doc({"I-type": {"silkscarf.S.first": _item_lane()}}, meta), "I-type")["report"]
        self.assertIn("NO_HOST_MOVE", _codes(report, "silkscarf.S.first"))


# ---- Review round 2, F.G6: the initial tie at step 0 -----------------------------------------------------------------------

def _tie_lane(draw, order):
    return _lane(sc="tackle.random_order", kind="random_order", ord=order, p2="J:splash",
                 f={"initial_tie": draw, "draws.0.6": 0, "draws.0.4": 15, "draws.0.5": 0},
                 plan=[[0, "initial_tie", "initial_tie", "initial_tie", draw, 2, None, None], "STRIKE0@1:95"])


def _tie_doc(draws=(0, 1), group_step=0):
    family = {"tackle.RO.init0": _tie_lane(draws[0], "first"), "tackle.RO.init1": _tie_lane(draws[1], "second")}
    meta = {"lane_branches": ["S"], "mixed_order": [{"step": group_step, "lanes": ["tackle.RO.init0",
                                                                                   "tackle.RO.init1"]}]}
    return _doc({"D01a": family}, {"D01a": meta})


class InitialTieTests(unittest.TestCase):
    def test_an_initial_tie_group_is_emitted_at_step_0(self):
        exp = ps.expand(_tie_doc(), "D01a")
        self.assertEqual(exp["report"]["refused"], [])
        [run] = exp["runs"]
        self.assertEqual(run["run_input"]["mixed_order"], [{"step": 0, "lanes": [0, 1]}])
        self.assertEqual(run["run_input"]["scenario_identity"]["lanes"][0]["chance_plan"][0]["step"], 0)

    def test_an_initial_tie_group_must_cover_both_outcomes(self):
        exp = ps.expand(_tie_doc(draws=(0, 0)), "D01a")
        self.assertEqual(exp["runs"][0]["run_input"]["mixed_order"], [])
        self.assertTrue(exp["report"]["groups_not_emitted"][0]["reason"].startswith("an initial_tie group exercises both"))

    def test_step_0_is_not_open_to_other_groups(self):
        meta = dict(D01A_META, mixed_order=[{"step": 0, "lanes": ["tackle.RO.tie0", "tackle.RO.tie1"]}])
        exp = ps.expand(_doc({"D01a": _d01a_family()}, {"D01a": meta}), "D01a")
        reasons = [g["reason"] for g in exp["report"]["groups_not_emitted"] if g["kind"] == "mixed_order"]
        self.assertTrue(reasons)
        self.assertTrue(reasons[0].startswith("step 0 is only for an initial_tie group"))

    def test_an_initial_tie_row_at_a_later_step_is_refused(self):
        lane = _tie_lane(0, "first")
        lane["plan"][0] = [1, "initial_tie", "initial_tie", "initial_tie", 0, 2, None, None]
        report = ps.expand(_doc({"D01a": {"tackle.RO.init0": lane}}, {"D01a": {"lane_branches": ["S"]}}), "D01a")["report"]
        self.assertIn("INITIAL_TIE_MALFORMED", _codes(report, "tackle.RO.init0"))


# ---- Review round 2, F.G8: predeclared targeted cases ---------------------------------------------------------------------

CORE_CASE = {"lane_kind": "scripted", "keys": [{"kind": "move", "key": "tackle"}],
             "facts": ["oracle.own_core", "oracle.opponent_core"],
             "oracle_groups": ["legal_actions", "own_core", "opponent_core"]}
TWO_OBSERVERS = [{"case": "t1.tackle.core", "observer": "p1", "step": 1},
                 {"case": "t1.tackle.core", "observer": "p2", "step": 1}]


def _case_doc(parity=None, cases=None, other=None):
    meta = dict(D01A_META, parity_cases=parity if parity is not None else {"t1.tackle.core": copy.deepcopy(CORE_CASE)})
    family = _d01a_family()
    family["tackle.S.first"]["cases"] = copy.deepcopy(cases if cases is not None else TWO_OBSERVERS)
    if other is not None:
        family["tackle.H.b"]["cases"] = other
    return _doc({"D01a": family}, {"D01a": meta})


CASE_DECLARATION_ERRORS = [
    ({"v5.scripted_lane": CORE_CASE}, [{"case": "v5.scripted_lane", "observer": "p1", "step": 1}],
     "TARGETED_CASE_IS_B07"),
    ({"t1.tackle.core": dict(CORE_CASE, facts=["oracle.substitute"])}, None, "CASE_FACT_NOT_IN_GROUPS"),
    ({"t1.tackle.core": dict(CORE_CASE, oracle_groups=["whole_view"])}, None, "PARITY_CASE_GROUPS_MALFORMED"),
    ({"t1.tackle.core": dict(CORE_CASE, keys=[])}, None, "PARITY_CASE_KEYS_MALFORMED"),
    ({"t1.tackle.core": dict(CORE_CASE, whole_view=True)}, None, "PARITY_CASE_MALFORMED"),
    (None, [{"case": "t1.other", "observer": "p1", "step": 1}], "CASE_UNKNOWN"),
    (None, TWO_OBSERVERS + [TWO_OBSERVERS[0]], "CASE_ADDRESS_REPEATS"),
    (None, [{"case": "t1.tackle.core", "observer": "p3", "step": 1}], "LANE_CASES_MALFORMED"),
]

CASE_LANE_MISMATCHES = [
    ({"t1.tackle.core": dict(CORE_CASE, lane_kind="random_order")}, None, "CASE_LANE_KIND_MISMATCH"),
    ({"t1.tackle.core": dict(CORE_CASE, keys=[{"kind": "move", "key": "bodyslam"}])}, None,
     "CASE_KEYS_MISS_LANE_MECHANIC"),
    (None, [{"case": "t1.tackle.core", "observer": "p1", "step": 5}], "CASE_STEP_BEYOND_STEPS"),
]


class TargetedCaseTests(unittest.TestCase):
    def test_targeted_cases_carry_keys_groups_and_no_whole_view(self):
        exp = ps.expand(_case_doc(), "D01a")
        run = next(r for r in exp["runs"] if r["scenario"] == "tackle.scripted")
        i = run["lane_names"].index("tackle.S.first")
        self.assertEqual(run["run_input"]["case_plan"], [
            {"reducer_case_id": "t1.tackle.core", "lane": i, "observer": o, "step": 1,
             "keys": [{"kind": "move", "key": "tackle"}], "oracle_groups": ["legal_actions", "own_core", "opponent_core"],
             "whole_view": False} for o in ("p1", "p2")])
        self.assertEqual(run["case_ids"], {"tackle.scripted": ["t1.tackle.core"]})
        self.assertEqual(run["parity_cases"], [dict(CORE_CASE, case_id="t1.tackle.core", blocks=[], whole_view=False)])
        self.assertNotIn("tackle.S.first", exp["report"]["no_case_plan"])
        self.assertIn("tackle.H.b", exp["report"]["no_case_plan"])

    def test_case_declaration_errors_are_schema_errors(self):
        for case, (parity, cases, code) in enumerate(CASE_DECLARATION_ERRORS):
            with self.subTest(case=case, code=code):
                self.assertTrue(_has(ps.schema_errors(_case_doc(parity, cases)), code))

    def test_case_lane_mismatches_refuse_the_lane(self):
        for case, (parity, cases, code) in enumerate(CASE_LANE_MISMATCHES):
            with self.subTest(case=case, code=code):
                report = ps.expand(_case_doc(parity, cases), "D01a")["report"]
                self.assertIn(code, _codes(report, "tackle.S.first"))

    def test_one_oracle_plan_per_run(self):
        parity = {"t1.tackle.core": copy.deepcopy(CORE_CASE),
                  "t1.tackle.sub": dict(CORE_CASE, facts=["oracle.substitute"], oracle_groups=["substitute"])}
        other = [{"case": "t1.tackle.sub", "observer": "p1", "step": 1}]
        report = ps.expand(_case_doc(parity, None, other), "D01a")["report"]
        codes = _codes(report, "tackle.S.first")
        self.assertEqual(codes, _codes(report, "tackle.H.b"))
        self.assertEqual(codes, ["CASE_GROUPS_INCONSISTENT"])
        self.assertIn("tackle.U.first", report["runnable"])


# ---- Review round 2, C: annotations earn no credit; semantic vs raw digests -----------------------------------------------

class AnnotationCreditAndDigestTests(unittest.TestCase):
    def test_annotation_mentions_are_exact_lane_names(self):
        meta = {"boundaries": {"boundary:x:0": "see tackle.ctl.extra and tackle.S.first."}, "spec": "tackle.ctl"}
        self.assertEqual(ps.annotation_mentions(meta, ["tackle.ctl", "tackle.S.first"]), {"tackle.S.first": ["boundaries"]})

    def test_a_lane_whose_only_source_is_an_annotation_is_refused(self):
        family = _d01a_family()
        family["tackle.ctl"] = _lane(b2="B2H")
        meta = dict(D01A_META, numerical_controls=[{"lanes": ["tackle.S.first", "tackle.ctl"], "step": 1}])
        exp = ps.expand(_doc({"D01a": family}, {"D01a": meta}), "D01a")
        self.assertEqual(_codes(exp["report"], "tackle.ctl"), ["ANNOTATION_ONLY_EVIDENCE"])
        self.assertIn("tackle.S.first", exp["report"]["runnable"])
        self.assertIn({"lane": "tackle.S.first", "keys": ["numerical_controls"]}, exp["report"]["annotation_not_credited"])
        run = next(r for r in exp["runs"] if r["scenario"] == "tackle.scripted")
        self.assertNotIn("numerical_controls", json.dumps(run["run_input"]))

    def test_branch_and_member_numerical_lanes_keep_their_typed_source(self):
        family = _d01a_family()
        family["tackle.NUM"] = _lane()
        family["tackle.S"] = _lane()
        meta = dict(D01A_META, member_checks={"tackle": "tackle.NUM and tackle.S"})
        exp = ps.expand(_doc({"D01a": family}, {"D01a": meta}), "D01a")
        self.assertIn("tackle.NUM", exp["report"]["runnable"])
        self.assertIn("tackle.S", exp["report"]["runnable"])
        self.assertEqual({x["lane"] for x in exp["report"]["annotation_not_credited"]}, {"tackle.NUM", "tackle.S"})

    def test_lane_note_moves_the_raw_file_digest_and_never_the_semantic_digest(self):
        tmp_path = _tmp_path(self)
        plain = ps.expand(_doc({"D01a": _d01a_family()}), "D01a")
        family = _d01a_family()
        family["tackle.S.first"]["note"] = "NOTE-TEXT-ONE"
        noted = ps.expand(_doc({"D01a": family}), "D01a")
        for a, b in zip(plain["runs"], noted["runs"]):
            self.assertEqual(a["semantic_input_sha256"], b["semantic_input_sha256"])
            self.assertEqual(b["semantic_input_sha256"], ps.semantic_input_sha256(b))
        ps.write_outputs(plain, tmp_path / "a")
        ps.write_outputs(noted, tmp_path / "b")
        ra = json.loads((tmp_path / "a" / "D01a" / "report.json").read_text())
        rb = json.loads((tmp_path / "b" / "D01a" / "report.json").read_text())
        self.assertEqual(ra["semantic_input_sha256"], rb["semantic_input_sha256"])
        part = "tackle.scripted.run_input.json"
        self.assertNotEqual(ra["raw_file_sha256"][part], rb["raw_file_sha256"][part])
        self.assertEqual(rb["raw_file_sha256"][part], ps.raw_file_sha256(tmp_path / "b" / "D01a" / part))
        self.assertEqual(ra["raw_file_sha256"]["tackle.scripted.capture.json"],
                         rb["raw_file_sha256"]["tackle.scripted.capture.json"])
        written = json.loads((tmp_path / "b" / "D01a" / part).read_text())
        self.assertEqual(written["semantic_input_sha256"], noted["runs"][0]["semantic_input_sha256"])
        self.assertEqual(written["lane_notes"], {"tackle.S.first": "NOTE-TEXT-ONE"})

    def test_a_semantic_change_moves_the_semantic_digest(self):
        plain = ps.expand(_doc(), "D01a")["runs"][0]
        changed = ps.expand(_doc({"D01a": {"tackle.S.first": _lane(g1="F")}}), "D01a")["runs"][0]
        self.assertNotEqual(plain["semantic_input_sha256"], changed["semantic_input_sha256"])


if __name__ == "__main__":
    unittest.main()
