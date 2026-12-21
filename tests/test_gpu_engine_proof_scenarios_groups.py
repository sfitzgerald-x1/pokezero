"""Tests of the group re-enveloper (gpu_engine/proof_scenarios_groups.py, gen3-PV8).

Pure Python: no JAX, no simulator, no file outside a temporary directory except this repository's own module source. The
base and group documents are synthetic; they copy the shapes the authored group files use (bare, half-enveloped, meta
inside a family) without reading any of those files.

Standard unittest (the component runner discovers this module with the unittest loader); each former pytest parameter
set is a subTest loop over the same cases in the same order.
"""
from __future__ import annotations

import ast
import copy
import json
from collections import Counter
from pathlib import Path
import tempfile
import unittest

from gpu_engine import proof_scenarios as ps
from gpu_engine import proof_scenarios_groups as psg

ROOT = Path(__file__).resolve().parents[1]

B1 = [["Furret", "Run Away", "", ["splash"]], ["Linoone", "Pickup", "", ["splash"]],
      ["Dodrio", "Run Away", "", ["splash"]], ["Starmie", "Illuminate", "", ["splash"]],
      ["Raticate", "Run Away", "", ["splash"]]]
B2 = [["Sentret", "Run Away", "", ["splash"]], ["Zigzagoon", "Pickup", "", ["splash"]],
      ["Doduo", "Run Away", "", ["splash"]], ["Staryu", "Illuminate", "", ["splash"]],
      ["Rattata", "Run Away", "", ["splash"]]]
BLISSEY = ["Blissey", "Natural Cure", "", ["splash", "protect", "substitute", "doubleteam"]]
DEFAULTS = {"level": 100, "user_side": 0, "lane_kind": "scripted", "bench": ["B1", "B2"], "subject": None,
            "pad": ["move:splash", "move:splash"]}

LANE = {"sc": "tackle.scripted", "br": "S", "ord": "first", "p1": "J:tackle", "p2": "BLISSEY",
        "s": [["tackle", "splash"]], "f": {"draws.0.6": 0, "draws.0.4": 15, "draws.0.5": 0},
        "plan": ["STRIKE0@1:95"], "sh": "S_HIT", "risk": "synthetic"}
IMPOSSIBLE = {"impossible": "protect_precedes", "reason": "synthetic"}
META = {"shape": "plain damage", "lane_branches": ["S", "P"],
        "impossible": [{"branch": "P", "order": "first", "rule": "protect_precedes", "source": "synthetic"}],
        "mixed_order": [{"step": 1, "lanes": ["tackle.RO.tie0", "tackle.RO.tie1"]}]}


def _base():
    """A valid document in the pilot's envelope (its own family is dropped by assembly)."""
    return {
        "schema": ps.AUTHORED_SCHEMA, "note": "base note", "simulator_commit": "c0ffee", "format": ps.MOVE_PROOF_FORMAT,
        "defaults": copy.deepcopy(DEFAULTS),
        "macros": {name: "doc" for name in ps.MACRO_NAMES},
        "team_library": {"B1": copy.deepcopy(B1), "B2": copy.deepcopy(B2)},
        "lead_library": {"BLISSEY": list(BLISSEY), "J:<moves>": "Jolteon Volt Absorb doc",
                         "Z:<moves>": "Snorlax Immunity doc", "speeds_note": "note"},
        "shapes": {"S_HIT": {"witness": {"damaged": True}, "sim": []}, "P": {"witness": {"protected": True}}},
        "family_meta": {"BASEFAM": {"shape": "x"}, "_end_meta": None},
        "families": {"BASEFAM": {"tackle.S.first": copy.deepcopy(LANE)}, "_end_families": None},
    }


def _bare():
    """The bare layout: _meta (envelope copy, additions, family_meta), _findings and family ids at the top level."""
    return {
        "_meta": {
            "schema": ps.AUTHORED_SCHEMA, "group": 99, "families": ["FAM1", "FAM2"], "note": "authors' note",
            "simulator_commit": "c0ffee", "format": ps.MOVE_PROOF_FORMAT, "defaults": copy.deepcopy(DEFAULTS),
            "shapes_added": {"NEWSHAPE": {"witness": {"crit": True}, "sim": ["x.ts:1"]}},
            "team_library_additions": {"_why": "uniform bench", "B9": copy.deepcopy(B1)},
            "family_meta": {"FAM1": copy.deepcopy(META), "FAM2": {"shape": "two"}, "_totals": {"lanes": 3}},
        },
        "_findings": [{"id": "F1", "finding": "table vs simulator"}, {"id": "F2", "finding": "guide gap"}],
        "FAM1": {"tackle.S.first": copy.deepcopy(LANE), "tackle.P.first": copy.deepcopy(IMPOSSIBLE)},
        "FAM2": {"tackle.N.first": dict(copy.deepcopy(LANE), sh="NEWSHAPE", b1="B9")},
    }


def _enveloped():
    """The half-enveloped layout: envelope and family_meta at the top level, family ids beside them, an extra key."""
    base = _base()
    return {
        "schema": ps.AUTHORED_SCHEMA,
        "_meta": {"group": 98, "families": ["FAM3"]},
        "note": "group note",
        "simulator_commit": "c0ffee", "format": ps.MOVE_PROOF_FORMAT, "defaults": copy.deepcopy(DEFAULTS),
        "macros": dict(base["macros"]),
        "row_vocabulary": {"thaw": "[k, 'thaw', ...] : text, not a lane"},
        "team_library": {"B1": copy.deepcopy(B1)},
        "lead_library": {"_note": "pilot aliases unchanged", "SETTER": ["Blissey", "Natural Cure", "", ["splash"]]},
        "shapes": {"S_SIDE": {"witness": {"failed": False}}},
        "_findings": ["F1 (text finding)"],
        "family_meta": {"FAM3": copy.deepcopy(META)},
        "FAM3": {"tackle.S.first": copy.deepcopy(LANE), "tackle.X.first": dict(copy.deepcopy(LANE), sh="S_SIDE",
                                                                              p2="SETTER")},
    }


def _lanes(doc):
    return {fid: lanes for fid, lanes in doc["families"].items() if fid not in ps.SENTINEL_KEYS}


def _refusal(test, base, group, **kw):
    with test.assertRaises(psg.GroupAssemblyError) as exc:
        psg.assemble(base, group, **kw)
    return exc.exception.errors


def _tmp_path(test):
    """A fresh empty directory removed when the test ends (the former pytest tmp_path)."""
    directory = tempfile.TemporaryDirectory()
    test.addCleanup(directory.cleanup)
    return Path(directory.name)


# ---- Module hygiene ------------------------------------------------------------------------------------------------------

class ModuleHygieneTests(unittest.TestCase):
    def test_module_imports_only_stdlib_and_the_converter(self):
        tree = ast.parse((ROOT / "gpu_engine" / "proof_scenarios_groups.py").read_text(encoding="utf-8"))
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names |= {a.name.split(".")[0] for a in node.names}
            elif isinstance(node, ast.ImportFrom):
                names.add(node.module.split(".")[0] if node.module and node.level == 0 else
                          "." + ",".join(a.name for a in node.names))
        self.assertLessEqual(names, {"__future__", "copy", "json", "pathlib", ".proof_scenarios"}, names)

    def test_synthetic_base_is_valid(self):
        ps.validate(_base())


# ---- Variants ------------------------------------------------------------------------------------------------------------

class VariantTests(unittest.TestCase):
    def test_bare_group_assembles_and_passes_validate(self):
        group = _bare()
        doc = psg.assemble(_base(), group)
        ps.validate(doc)
        self.assertLessEqual(set(doc), ps.TOP_KEYS)
        self.assertEqual(set(_lanes(doc)), {"FAM1", "FAM2"})                    # exactly the group's families
        self.assertNotIn("BASEFAM", doc["family_meta"])
        self.assertEqual(doc["family_meta"]["FAM1"], META)
        self.assertIn("NEWSHAPE", doc["shapes"])                                # group addition kept, base kept
        self.assertIn("S_HIT", doc["shapes"])
        self.assertEqual(doc["team_library"]["B9"], B1)
        self.assertNotIn("_why", doc["team_library"])
        self.assertEqual(doc["note"]["library_notes"]["team_library"], {"_meta.team_library_additions._why": "uniform bench"})
        self.assertEqual(doc["note"]["family_meta_notes"], {"_totals": {"lanes": 3}})
        self.assertNotIn("_totals", doc["family_meta"])
        self.assertEqual(doc["note"]["group_meta"], group["_meta"])
        self.assertEqual(doc["note"]["group_findings"], group["_findings"])
        self.assertEqual(doc["note"]["base_note"], "base note")
        self.assertIn("FAMILY_META_NOTE_MOVED: _totals: carried in note.family_meta_notes", psg.assembly_findings(doc))

    def test_enveloped_group_with_top_level_family_ids_assembles_and_passes_validate(self):
        group = _enveloped()
        doc = psg.assemble(_base(), group)
        ps.validate(doc)
        self.assertEqual(set(_lanes(doc)), {"FAM3"})
        self.assertEqual(doc["note"]["group_note"], "group note")
        self.assertEqual(doc["note"]["extra_top_keys"], {"row_vocabulary": group["row_vocabulary"]})
        self.assertNotIn("row_vocabulary", doc["families"])
        self.assertTrue(any(f.startswith("GROUP_TOP_KEY_NOT_FAMILY: row_vocabulary") for f in psg.assembly_findings(doc)))
        self.assertEqual(doc["lead_library"]["SETTER"], group["lead_library"]["SETTER"])
        self.assertNotIn("_note", doc["lead_library"])
        self.assertEqual(doc["note"]["library_notes"]["lead_library"], {"lead_library._note": "pilot aliases unchanged"})
        self.assertEqual(doc["team_library"]["B2"], B2)                         # base entry kept beside the group's

    def test_meta_inside_a_family_is_moved_without_touching_lanes(self):
        group = {"_meta": {"schema": ps.AUTHORED_SCHEMA},
                 "FAM4": {"_meta": copy.deepcopy(META), "tackle.S.first": copy.deepcopy(LANE)}}
        doc = psg.assemble(_base(), group)
        ps.validate(doc)
        self.assertEqual(doc["family_meta"]["FAM4"], META)
        self.assertEqual(doc["families"]["FAM4"], {"tackle.S.first": LANE})


# ---- In-family meta versus lanes (gen3-PV10) ------------------------------------------------------------------------------

# Former stacked parametrize: `key` (outer decorator) over psg.IN_FAMILY_META_KEYS and `value` (inner decorator) over
# this list. pytest varies the outer decorator's argument fastest, so the loop is value-outer, key-inner.
AMBIGUOUS_IN_FAMILY_META = [dict(META, sc="tackle.scripted"),
                            {"impossible": "protect_precedes", "lane_branches": ["S", "P"]},
                            {"impossible": [], "reason": "synthetic"},
                            {"impossible": {"branch": "P"}, "shape": "x"},
                            dict(META, plan=["STRIKE0@1:95"])]


class InFamilyMetaTests(unittest.TestCase):
    def test_in_family_meta_kind_tells_the_impossible_list_from_the_impossible_lane(self):
        self.assertEqual(psg.in_family_meta_kind(META), "meta")                 # impossible: [ {...} ] is the meta list
        self.assertEqual(psg.in_family_meta_kind({"impossible": []}), "meta")
        self.assertEqual(psg.in_family_meta_kind({}), "meta")
        self.assertEqual(psg.in_family_meta_kind(IMPOSSIBLE), "lane")           # impossible: "<rule>" is a lane
        self.assertEqual(psg.in_family_meta_kind(LANE), "lane")
        self.assertEqual(psg.in_family_meta_kind({"reason": "r"}), "lane")
        self.assertEqual(psg.in_family_meta_kind(dict(META, sc="tackle.scripted")), "ambiguous")
        self.assertEqual(psg.in_family_meta_kind({"impossible": "protect_precedes", "lane_branches": ["S"]}), "ambiguous")
        self.assertEqual(psg.in_family_meta_kind({"impossible": [], "reason": "r"}), "ambiguous")
        self.assertEqual(psg.in_family_meta_kind({"impossible": {"branch": "P"}}), "ambiguous")
        self.assertEqual(psg.in_family_meta_kind({"impossible": None}), "ambiguous")
        self.assertEqual(psg.in_family_meta_kind("text"), "not_object")

    def test_meta_only_keys_exclude_every_lane_and_impossible_key(self):
        self.assertFalse(psg.META_ONLY_KEYS & ps.LANE_KEYS)
        self.assertFalse(psg.META_ONLY_KEYS & ps.IMPOSSIBLE_KEYS)
        self.assertLessEqual({"shape", "lane_branches", "mixed_order"}, psg.META_ONLY_KEYS)

    def test_ambiguous_in_family_meta_is_refused(self):
        for case, value in enumerate(AMBIGUOUS_IN_FAMILY_META):
            for key in psg.IN_FAMILY_META_KEYS:
                with self.subTest(key=key, value=case):
                    group = {"FAM4": {key: copy.deepcopy(value), "tackle.S.first": copy.deepcopy(LANE)}}
                    errors = _refusal(self, _base(), group)
                    self.assertTrue(any(e.startswith(f"GROUP_META_AMBIGUOUS: families.FAM4.{key}:") for e in errors),
                                    errors)

    def test_meta_under_family_meta_key_inside_a_family_is_moved(self):
        group = {"FAM4": {"family_meta": copy.deepcopy(META), "tackle.S.first": copy.deepcopy(LANE),
                          "tackle.P.first": copy.deepcopy(IMPOSSIBLE)}}
        doc = psg.assemble(_base(), group)
        ps.validate(doc)
        self.assertEqual(doc["family_meta"]["FAM4"], META)
        self.assertEqual(doc["families"]["FAM4"], {"tackle.S.first": LANE, "tackle.P.first": IMPOSSIBLE})

    def test_lane_shaped_object_under_a_meta_key_stays_in_the_family(self):
        group = {"FAM4": {"_meta": copy.deepcopy(IMPOSSIBLE), "tackle.S.first": copy.deepcopy(LANE)}}
        doc = psg.assemble(_base(), group)
        self.assertEqual(doc["families"]["FAM4"], {"_meta": IMPOSSIBLE, "tackle.S.first": LANE})   # nothing dropped or moved
        self.assertNotIn("FAM4", doc["family_meta"])
        found = psg.assembly_findings(doc)
        self.assertTrue(any(f.startswith("GROUP_IN_FAMILY_META_IS_LANE: families.FAM4._meta:") for f in found))
        self.assertTrue(any(f.startswith("FAMILY_META_MISSING: families.FAM4") for f in found))
        errs = ps.schema_errors(doc)
        self.assertIn("LANE_NAME_MALFORMED: families.FAM4._meta", errs)
        self.assertIn("META_MISSING: families.FAM4 has no family_meta entry", errs)

    def test_in_family_meta_conflicting_with_another_meta_is_refused(self):
        group = {"family_meta": {"FAM4": {"shape": "other"}},
                 "FAM4": {"_meta": copy.deepcopy(META), "tackle.S.first": copy.deepcopy(LANE)}}
        self.assertTrue(any(e.startswith("GROUP_META_CONFLICT: FAM4") for e in _refusal(self, _base(), group)))
        group = {"FAM4": {"_meta": copy.deepcopy(META), "family_meta": {"shape": "other"},
                          "tackle.S.first": copy.deepcopy(LANE)}}
        self.assertTrue(any(e.startswith("GROUP_META_CONFLICT: FAM4") for e in _refusal(self, _base(), group)))

    def test_in_family_meta_equal_to_another_meta_is_accepted(self):
        group = {"family_meta": {"FAM4": copy.deepcopy(META)},
                 "FAM4": {"_meta": copy.deepcopy(META), "tackle.S.first": copy.deepcopy(LANE)}}
        doc = psg.assemble(_base(), group)
        ps.validate(doc)
        self.assertEqual(doc["family_meta"]["FAM4"], META)
        self.assertEqual(doc["families"]["FAM4"], {"tackle.S.first": LANE})

    def test_top_level_families_map_is_merged(self):
        group = {"families": {"FAM5": {"tackle.S.first": copy.deepcopy(LANE)}},
                 "FAM6": {"tackle.S.first": copy.deepcopy(LANE)},
                 "family_meta": {"FAM5": {"shape": "a"}, "FAM6": {"shape": "b"}}}
        doc = psg.assemble(_base(), group)
        ps.validate(doc)
        self.assertEqual(set(_lanes(doc)), {"FAM5", "FAM6"})

    def test_sentinels_in_a_group_family_meta_are_kept(self):
        group = _bare()
        group["_meta"]["family_meta"]["_end_meta"] = None
        doc = psg.assemble(_base(), group)
        self.assertIsNone(doc["family_meta"]["_end_meta"])
        ps.validate(doc)

    def test_pointer_values_fall_back_to_the_base(self):
        group = _bare()
        group["_meta"]["macros"] = "as the pilot"
        group["_meta"]["defaults"] = "as the pilot: level 100"
        doc = psg.assemble(_base(), group)
        ps.validate(doc)
        self.assertEqual(doc["macros"], _base()["macros"])
        self.assertEqual(doc["defaults"], DEFAULTS)
        found = psg.assembly_findings(doc)
        self.assertTrue(any(f.startswith("GROUP_ENVELOPE_POINTER: macros") for f in found))
        self.assertTrue(any(f.startswith("GROUP_ENVELOPE_POINTER: defaults") for f in found))

    def test_envelope_absent_from_the_group_comes_from_the_base(self):
        group = {"FAM1": {"tackle.S.first": copy.deepcopy(LANE)}, "family_meta": {"FAM1": {"shape": "a"}}}
        doc = psg.assemble(_base(), group)
        ps.validate(doc)
        for key in ("schema", "format", "simulator_commit", "defaults", "macros", "team_library", "lead_library",
                    "shapes"):
            self.assertEqual(doc[key], _base()[key])


# ---- Refusals and findings -----------------------------------------------------------------------------------------------

ENVELOPE_MISMATCHES = [("schema", "pokezero.other.v1"), ("format", "gen3ou"), ("simulator_commit", "deadbeef")]


class RefusalAndFindingTests(unittest.TestCase):
    def test_library_conflict_is_refused_by_name(self):
        group = _bare()
        group["_meta"]["lead_library"] = {"BLISSEY": ["Blissey", "Natural Cure", "", ["splash"]], "NEW": list(BLISSEY)}
        group["_meta"]["shapes_added"]["S_HIT"] = {"witness": {"damaged": True}, "sim": ["other:1"]}
        errors = _refusal(self, _base(), group)
        self.assertIn("GROUP_LIBRARY_CONFLICT: lead_library.BLISSEY", errors)
        self.assertIn("GROUP_LIBRARY_CONFLICT: shapes.S_HIT", errors)

    def test_equal_library_entries_are_not_a_conflict(self):
        group = _bare()
        group["_meta"]["lead_library"] = {"BLISSEY": list(BLISSEY)}
        group["_meta"]["macros"] = {name: "doc" for name in ps.MACRO_NAMES}
        psg.assemble(_base(), group)

    def test_explicit_resolution_picks_and_is_recorded(self):
        group = _bare()
        group["_meta"]["lead_library"] = {"speeds_note": "group note", "BLISSEY": ["Blissey", "Natural Cure", "",
                                                                                  ["splash"]]}
        doc = psg.assemble(_base(), group, resolutions={"lead_library.speeds_note": "group",
                                                        "lead_library.BLISSEY": "base",
                                                        "shapes.UNUSED": "base"})
        self.assertEqual(doc["lead_library"]["speeds_note"], "group note")
        self.assertEqual(doc["lead_library"]["BLISSEY"], BLISSEY)
        self.assertEqual(doc["note"]["resolutions"], {"lead_library.BLISSEY": "base", "lead_library.speeds_note": "group"})
        self.assertIn("RESOLUTION_UNUSED: shapes.UNUSED: no conflict under that name", psg.assembly_findings(doc))

    def test_bad_resolution_value_is_refused(self):
        errors = _refusal(self, _base(), _bare(), resolutions={"lead_library.BLISSEY": "pilot"})
        self.assertTrue(any(e.startswith("RESOLUTION_MALFORMED: 'lead_library.BLISSEY'") for e in errors))

    def test_conflict_inside_the_group_is_refused_and_not_resolvable(self):
        group = _bare()
        group["_meta"]["shapes_ext"] = {"NEWSHAPE": {"witness": {"crit": False}}}
        errors = _refusal(self, _base(), group, resolutions={"shapes.NEWSHAPE": "group"})
        self.assertTrue(any(e.startswith("GROUP_LIBRARY_CONFLICT: shapes.NEWSHAPE (") for e in errors))

    def test_envelope_mismatch_is_refused(self):
        for key, value in ENVELOPE_MISMATCHES:
            with self.subTest(key=key, value=value):
                group = _bare()
                group["_meta"][key] = value
                errors = _refusal(self, _base(), group)
                self.assertTrue(any(e.startswith(f"GROUP_ENVELOPE_MISMATCH: {key}:") for e in errors))

    def test_envelope_ambiguous_between_top_level_and_meta_is_refused(self):
        group = _bare()
        group["defaults"] = dict(DEFAULTS, level=50)
        errors = _refusal(self, _base(), group)
        self.assertTrue(any(e.startswith("GROUP_ENVELOPE_AMBIGUOUS: defaults") for e in errors))

    def test_duplicate_family_id_is_refused(self):
        group = _bare()
        group["families"] = {"FAM1": {"tackle.S.first": copy.deepcopy(LANE)}}
        errors = _refusal(self, _base(), group)
        self.assertTrue(any(e.startswith("GROUP_FAMILY_DUPLICATE: FAM1") for e in errors))

    def test_meta_conflict_is_refused(self):
        group = _bare()
        group["family_meta"] = {"FAM1": {"shape": "different"}}
        errors = _refusal(self, _base(), group)
        self.assertTrue(any(e.startswith("GROUP_META_CONFLICT: FAM1") for e in errors))

    def test_every_refusal_is_listed_at_once(self):
        group = _bare()
        group["_meta"]["format"] = "gen3ou"
        group["family_meta"] = {"FAM1": {"shape": "different"}}
        codes = {e.split(":", 1)[0] for e in _refusal(self, _base(), group)}
        self.assertEqual(codes, {"GROUP_ENVELOPE_MISMATCH", "GROUP_META_CONFLICT"})

    def test_missing_meta_is_reported_not_invented(self):
        group = _bare()
        del group["_meta"]["family_meta"]["FAM2"]
        doc = psg.assemble(_base(), group)
        self.assertNotIn("FAM2", doc["family_meta"])
        found = psg.assembly_findings(doc)
        self.assertTrue(any(f.startswith("FAMILY_META_MISSING: families.FAM2") for f in found))
        self.assertIn("META_MISSING: families.FAM2 has no family_meta entry", ps.schema_errors(doc))

    def test_orphan_meta_and_family_list_mismatch_are_reported(self):
        group = _bare()
        group["_meta"]["family_meta"]["GHOST"] = {"shape": "no lanes"}
        group["_meta"]["families"] = ["FAM1", "LISTED"]
        doc = psg.assemble(_base(), group)
        found = psg.assembly_findings(doc)
        self.assertEqual(doc["note"]["orphan_family_meta"], {"GHOST": {"shape": "no lanes"}})
        self.assertNotIn("GHOST", doc["family_meta"])
        self.assertTrue(any(f.startswith("FAMILY_META_ORPHAN: GHOST") for f in found))
        self.assertTrue(any(f.startswith("FAMILY_LISTED_NOT_AUTHORED: LISTED") for f in found))
        self.assertTrue(any(f.startswith("FAMILY_AUTHORED_NOT_LISTED: FAM2") for f in found))

    def test_residue_is_left_for_the_converter(self):
        """An unknown lane key and an undefined alias stay as authored; validate names them (gen3-PV9: g1 is now a real
        lane parameter, so the unknown key here is a made-up one)."""
        group = _bare()
        group["FAM1"]["tackle.S.first"]["colour"] = "M"
        group["FAM1"]["tackle.S.first"]["p2"] = "SNOR_TF:safeguard"
        doc = psg.assemble(_base(), group)
        self.assertEqual(doc["families"]["FAM1"]["tackle.S.first"]["colour"], "M")
        errs = ps.schema_errors(doc)
        self.assertIn("LANE_KEY_UNKNOWN: families.FAM1.tackle.S.first: 'colour'", errs)
        self.assertTrue(any(e.startswith("LEAD_UNKNOWN: families.FAM1.tackle.S.first.p2: 'SNOR_TF:safeguard'")
                            for e in errs))


# ---- Library notes (gen3-PV9) ----------------------------------------------------------------------------------------------

def _referenced_names_present(test, doc):
    """Every bench, shape and plain lead a lane (or the defaults) names is still in its library."""
    refs = psg.library_references(doc["families"], doc["defaults"])
    for lib in ("team_library", "shapes"):
        test.assertLessEqual(refs[lib], set(doc[lib]), (lib, refs[lib] - set(doc[lib])))
    plain_leads = {r for r in refs["lead_library"] if ":" not in r}           # J:tackle etc. are aliases
    test.assertLessEqual(plain_leads, set(doc["lead_library"]))


class LibraryNoteTests(unittest.TestCase):
    def test_unreferenced_note_like_library_entries_move_to_the_note(self):
        group = _bare()
        group["_meta"]["lead_library"] = {"stats_note": "stat text", "formulas": "formula text"}
        group["_meta"]["team_library_additions"]["B1G_note"] = "bench text"
        group["_meta"]["macros"] = dict({name: "doc" for name in ps.MACRO_NAMES}, stall_rows_note="no macro")
        group["_meta"]["shapes_added"]["ENTRY_PTR"] = "as the pilot"
        doc = psg.assemble(_base(), group)
        ps.validate(doc)
        notes = doc["note"]["library_notes"]
        self.assertEqual(notes["lead_library"], {"lead_library.stats_note": "stat text",
                                                 "lead_library.formulas": "formula text"})
        self.assertEqual(notes["team_library"]["_meta.team_library_additions.B1G_note"], "bench text")
        self.assertEqual(notes["macros"], {"macros.stall_rows_note": "no macro"})
        self.assertEqual(notes["shapes"], {"_meta.shapes_added.ENTRY_PTR": "as the pilot"})
        for lib, name in (("lead_library", "stats_note"), ("team_library", "B1G_note"), ("macros", "stall_rows_note"),
                          ("shapes", "ENTRY_PTR")):
            self.assertNotIn(name, doc[lib])
            self.assertTrue(any(f.startswith(f"GROUP_LIBRARY_NOTE_MOVED: {lib}.{name}:")
                                for f in psg.assembly_findings(doc)))

    def test_note_like_entry_that_a_lane_references_stays_and_refuses(self):
        group = _bare()
        group["_meta"]["shapes_added"]["S_HIT"] = "as the pilot"                # FAM1's lane uses sh S_HIT
        group["_meta"]["lead_library"] = {"PTR": "a text lead"}
        group["FAM2"]["tackle.N.first"]["p2"] = "PTR"
        errors = _refusal(self, _base(), group)
        self.assertIn("GROUP_LIBRARY_CONFLICT: shapes.S_HIT", errors)
        doc = psg.assemble(_base(), group, resolutions={"shapes.S_HIT": "base"})
        self.assertEqual(doc["lead_library"]["PTR"], "a text lead")             # stays: the converter names it
        self.assertTrue(any(e.startswith("SET_MALFORMED: lead_library.PTR") for e in ps.schema_errors(doc)))
        self.assertEqual(doc["shapes"]["S_HIT"], _base()["shapes"]["S_HIT"])

    def test_alias_definitions_and_converter_note_keys_are_not_moved(self):
        group = _bare()
        group["_meta"]["lead_library"] = {"SNOR_TF:<moves>": "['Snorlax', 'Thick Fat', '', [<moves>, 'splash']] text",
                                          "speeds_note": "note"}
        doc = psg.assemble(_base(), group)
        self.assertIn("SNOR_TF:<moves>", doc["lead_library"])
        self.assertEqual(doc["lead_library"]["speeds_note"], "note")
        self.assertTrue("library_notes" not in doc["note"] or "lead_library" not in doc["note"]["library_notes"])
        ps.validate(doc)

    def test_library_references_reads_lanes_and_default_bench(self):
        families = {"F": {"_meta": {"sh": "NOT_A_LANE"}, "a.S.first": {"p1": "J:tackle", "p2": "X", "b1": "B9",
                                                                         "sh": "S", "plan": ["HIT0@1:95", ["row"]]}}}
        refs = psg.library_references(families, {"bench": ["B1", "B2"]})
        self.assertEqual(refs["lead_library"], {"J:tackle", "X"})
        self.assertEqual(refs["team_library"], {"B9", "B1", "B2"})
        self.assertEqual(refs["shapes"], {"S"})
        self.assertEqual(refs["macros"], {"HIT0@1:95"})

    def test_resolved_away_keeps_the_losing_text(self):
        group = _bare()
        group["_meta"]["shapes_added"]["S_HIT"] = {"witness": {"damaged": True}, "sim": ["group:1"]}
        doc = psg.assemble(_base(), group, resolutions={"shapes.S_HIT": "base"})
        away = doc["note"]["resolved_away"]["shapes.S_HIT"]
        self.assertEqual(away["kept"], "base")
        self.assertEqual(away["group"]["sim"], ["group:1"])
        self.assertEqual(away["base"], _base()["shapes"]["S_HIT"])
        self.assertEqual(doc["shapes"]["S_HIT"], _base()["shapes"]["S_HIT"])

    def test_resolved_away_does_not_drop_or_rename_a_lane(self):
        for choice in psg.RESOLUTION_CHOICES:
            with self.subTest(choice=choice):
                group = _bare()
                group["_meta"]["shapes_added"]["S_HIT"] = {"witness": {"damaged": True}, "sim": ["group:1"]}   # FAM1 uses S_HIT
                doc = psg.assemble(_base(), group, resolutions={"shapes.S_HIT": choice})
                ps.validate(doc)
                self.assertIn("shapes.S_HIT", doc["note"]["resolved_away"])
                self.assertEqual(_lanes(doc), {"FAM1": group["FAM1"], "FAM2": group["FAM2"]})
                self.assertEqual(doc["families"]["FAM1"]["tackle.S.first"]["sh"], "S_HIT")
                kept = _base()["shapes"]["S_HIT"] if choice == "base" else group["_meta"]["shapes_added"]["S_HIT"]
                self.assertEqual(doc["shapes"]["S_HIT"], kept)
                _referenced_names_present(self, doc)

    def test_library_note_move_does_not_drop_or_rename_a_lane(self):
        group = _bare()
        group["_meta"]["lead_library"] = {"stats_note": "stat text", "tackle.S.first": "a note named like a lane"}
        group["_meta"]["team_library_additions"]["B9_note"] = "bench text"
        group["_meta"]["shapes_added"]["FAM1"] = "a note named like a family"
        doc = psg.assemble(_base(), group)
        ps.validate(doc)
        moved = [f for f in psg.assembly_findings(doc) if f.startswith("GROUP_LIBRARY_NOTE_MOVED:")]
        self.assertEqual(len(moved), 4, moved)
        self.assertEqual(_lanes(doc), {"FAM1": group["FAM1"], "FAM2": group["FAM2"]})
        self.assertEqual(doc["team_library"]["B9"], B1)                         # FAM2's referenced bench stays
        _referenced_names_present(self, doc)


# ---- Assembled-output invariant (gen3-PV10) ---------------------------------------------------------------------------------

# (family, lane name, lane body) as authored. FAM5 repeats FAM1's names and bodies: the pair must stay apart.
AUTHORED = (
    ("FAM1", "tackle.S.first", LANE),
    ("FAM1", "tackle.P.first", IMPOSSIBLE),
    ("FAM1", "tackle.S.second", dict(LANE, ord="second", note="lane note")),
    ("FAM2", "tackle.N.first", dict(LANE, sh="NEWSHAPE", b1="B9")),
    ("FAM5", "tackle.S.first", LANE),
    ("FAM5", "tackle.P.first", IMPOSSIBLE),
)


def _key(fid, name, body):
    return fid, name, json.dumps(body, sort_keys=True)


def _group_from(authored):
    """FAM1 bare with its meta (an impossible LIST) inside the family; FAM2 bare with its meta in _meta; FAM5 under a
    top-level families map with its meta at the top level. A resolvable shape conflict and two note-like entries."""
    group = {
        "_meta": {"group": 97,
                  "shapes_added": {"NEWSHAPE": {"witness": {"crit": True}},
                                   "S_HIT": {"witness": {"damaged": True}, "sim": ["group:1"]},
                                   "S_NOTE": "as the pilot"},
                  "team_library_additions": {"B9": copy.deepcopy(B1), "B9_note": "bench text"},
                  "family_meta": {"FAM2": {"shape": "two"}}},
        "family_meta": {"FAM5": {"shape": "five"}},
        "families": {},
    }
    for fid, name, body in authored:
        holder = group["families"] if fid == "FAM5" else group
        holder.setdefault(fid, {})[name] = copy.deepcopy(body)
    group["FAM1"]["_meta"] = copy.deepcopy(META)
    return group


class AssembledOutputTests(unittest.TestCase):
    def test_assembled_lanes_equal_the_authored_lanes_exactly(self):
        for choice in psg.RESOLUTION_CHOICES:
            with self.subTest(choice=choice):
                group = _group_from(AUTHORED)
                doc = psg.assemble(_base(), group, resolutions={"shapes.S_HIT": choice})
                out = Counter(_key(fid, name, body) for fid, lanes in doc["families"].items()
                              if fid not in ps.SENTINEL_KEYS for name, body in lanes.items())
                self.assertEqual(out, Counter(_key(*row) for row in AUTHORED))   # nothing dropped, duplicated or relabelled
                self.assertEqual(set(doc["families"]), {"FAM1", "FAM2", "FAM5"})
                self.assertEqual(doc["family_meta"], {"FAM1": META, "FAM2": {"shape": "two"}, "FAM5": {"shape": "five"}})
                # the rules that move text did fire, and still left every lane as authored
                self.assertIn("shapes.S_HIT", doc["note"]["resolved_away"])
                found = psg.assembly_findings(doc)
                self.assertTrue(any(f.startswith("GROUP_LIBRARY_NOTE_MOVED: shapes.S_NOTE:") for f in found))
                self.assertTrue(any(f.startswith("GROUP_LIBRARY_NOTE_MOVED: team_library.B9_note:") for f in found))
                _referenced_names_present(self, doc)

    def test_invariant_counter_detects_a_dropped_duplicated_or_relabelled_lane(self):
        """The comparison above is not vacuous: each kind of damage changes the multiset."""
        good = Counter(_key(*row) for row in AUTHORED)
        dropped = Counter(_key(*row) for row in AUTHORED[1:])
        duplicated = Counter(_key(*row) for row in AUTHORED + AUTHORED[:1])
        relabelled = Counter(_key(*row) for row in (("FAM2",) + AUTHORED[0][1:],) + AUTHORED[1:])
        renamed = Counter(_key(*row) for row in ((AUTHORED[0][0], "tackle.X.first", AUTHORED[0][2]),) + AUTHORED[1:])
        self.assertTrue(all(bad != good for bad in (dropped, duplicated, relabelled, renamed)))


# ---- Purity, determinism, lanes unchanged ---------------------------------------------------------------------------------

GROUP_MAKERS = [_bare, _enveloped]


class PurityTests(unittest.TestCase):
    def test_no_lane_is_changed_and_inputs_are_not_modified(self):
        for make in GROUP_MAKERS:
            with self.subTest(make=make.__name__):
                base, group = _base(), make()
                base_before, group_before = copy.deepcopy(base), copy.deepcopy(group)
                doc = psg.assemble(base, group)
                self.assertEqual(base, base_before)
                self.assertEqual(group, group_before)
                for fid, lanes in _lanes(doc).items():
                    self.assertEqual(lanes, group[fid])
                doc["families"][next(iter(_lanes(doc)))]["mutated"] = {}            # the output shares nothing with the input
                self.assertEqual(group, group_before)

    def test_same_input_gives_identical_dumps(self):
        for make in GROUP_MAKERS:
            with self.subTest(make=make.__name__):
                self.assertEqual(psg.dumps(psg.assemble(_base(), make())), psg.dumps(psg.assemble(_base(), make())))

    def test_dumps_is_canonical(self):
        text = psg.dumps({"b": 1, "a": {"d": "\u00e9", "c": [1]}})
        self.assertEqual(text, '{\n  "a": {\n    "c": [\n      1\n    ],\n    "d": "\\u00e9"\n  },\n  "b": 1\n}\n')
        self.assertTrue(text.isascii())


# ---- Findings --------------------------------------------------------------------------------------------------------------

class FindingsTests(unittest.TestCase):
    def test_findings_returns_meta_and_each_finding(self):
        group = _bare()
        out = psg.findings(group)
        self.assertEqual([(f["source"], f["index"], f["id"]) for f in out], [("_meta", None, None), ("_findings", 0, "F1"),
                                                                             ("_findings", 1, "F2")])
        self.assertTrue(all(f["group"] == 99 for f in out))
        self.assertEqual(out[0]["finding"], group["_meta"])

    def test_findings_accepts_an_object_and_text_items(self):
        group = {"_meta": {"group": 10}, "_findings": {"F1": "one", "F2": "two"}}
        self.assertEqual([(f["id"], f["finding"]) for f in psg.findings(group)[1:]], [("F1", "one"), ("F2", "two")])
        self.assertEqual([f["finding"] for f in psg.findings({"_findings": ["text"]})], ["text"])
        self.assertEqual(psg.findings({"FAM": {}}), [])


# ---- Files ---------------------------------------------------------------------------------------------------------------

class FileTests(unittest.TestCase):
    def test_assemble_path_reads_strictly(self):
        tmp_path = _tmp_path(self)
        base_path, group_path = tmp_path / "base.json", tmp_path / "group.json"
        base_path.write_text(json.dumps(_base()), encoding="utf-8")
        group_path.write_text(json.dumps(_bare()), encoding="utf-8")
        self.assertEqual(psg.assemble_path(base_path, group_path), psg.assemble(_base(), _bare()))
        group_path.write_text('{"FAM1": {}, "FAM1": {}}', encoding="utf-8")
        with self.assertRaises(psg.GroupAssemblyError) as exc:
            psg.assemble_path(base_path, group_path)
        self.assertTrue(exc.exception.errors[0].startswith("JSON_DUPLICATE_KEY: group.json:"))


if __name__ == "__main__":
    unittest.main()
