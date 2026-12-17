"""Tests of the group re-enveloper (gpu_engine/proof_scenarios_groups.py, gen3-PV8).

Pure Python: no JAX, no simulator, no file outside tmp_path except this repository's own module source. The base and
group documents are synthetic; they copy the shapes the authored group files use (bare, half-enveloped, meta inside a
family) without reading any of those files.
"""
from __future__ import annotations

import ast
import copy
import json
from collections import Counter
from pathlib import Path

import pytest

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


def _refusal(base, group, **kw):
    with pytest.raises(psg.GroupAssemblyError) as exc:
        psg.assemble(base, group, **kw)
    return exc.value.errors


# ---- Module hygiene ------------------------------------------------------------------------------------------------------

def test_module_imports_only_stdlib_and_the_converter():
    tree = ast.parse((ROOT / "gpu_engine" / "proof_scenarios_groups.py").read_text(encoding="utf-8"))
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module.split(".")[0] if node.module and node.level == 0 else
                      "." + ",".join(a.name for a in node.names))
    assert names <= {"__future__", "copy", "json", "pathlib", ".proof_scenarios"}, names


def test_synthetic_base_is_valid():
    ps.validate(_base())


# ---- Variants ------------------------------------------------------------------------------------------------------------

def test_bare_group_assembles_and_passes_validate():
    group = _bare()
    doc = psg.assemble(_base(), group)
    ps.validate(doc)
    assert set(doc) <= ps.TOP_KEYS
    assert set(_lanes(doc)) == {"FAM1", "FAM2"}                           # exactly the group's families
    assert "BASEFAM" not in doc["family_meta"]
    assert doc["family_meta"]["FAM1"] == META
    assert "NEWSHAPE" in doc["shapes"] and "S_HIT" in doc["shapes"]       # group addition kept, base kept
    assert doc["team_library"]["B9"] == B1 and "_why" not in doc["team_library"]
    assert doc["note"]["library_notes"]["team_library"] == {"_meta.team_library_additions._why": "uniform bench"}
    assert doc["note"]["family_meta_notes"] == {"_totals": {"lanes": 3}}
    assert "_totals" not in doc["family_meta"]
    assert doc["note"]["group_meta"] == group["_meta"]
    assert doc["note"]["group_findings"] == group["_findings"]
    assert doc["note"]["base_note"] == "base note"
    assert "FAMILY_META_NOTE_MOVED: _totals: carried in note.family_meta_notes" in psg.assembly_findings(doc)


def test_enveloped_group_with_top_level_family_ids_assembles_and_passes_validate():
    group = _enveloped()
    doc = psg.assemble(_base(), group)
    ps.validate(doc)
    assert set(_lanes(doc)) == {"FAM3"}
    assert doc["note"]["group_note"] == "group note"
    assert doc["note"]["extra_top_keys"] == {"row_vocabulary": group["row_vocabulary"]}
    assert "row_vocabulary" not in doc["families"]
    assert any(f.startswith("GROUP_TOP_KEY_NOT_FAMILY: row_vocabulary") for f in psg.assembly_findings(doc))
    assert doc["lead_library"]["SETTER"] == group["lead_library"]["SETTER"]
    assert "_note" not in doc["lead_library"]
    assert doc["note"]["library_notes"]["lead_library"] == {"lead_library._note": "pilot aliases unchanged"}
    assert doc["team_library"]["B2"] == B2                                # base entry kept beside the group's


def test_meta_inside_a_family_is_moved_without_touching_lanes():
    group = {"_meta": {"schema": ps.AUTHORED_SCHEMA},
             "FAM4": {"_meta": copy.deepcopy(META), "tackle.S.first": copy.deepcopy(LANE)}}
    doc = psg.assemble(_base(), group)
    ps.validate(doc)
    assert doc["family_meta"]["FAM4"] == META
    assert doc["families"]["FAM4"] == {"tackle.S.first": LANE}


# ---- In-family meta versus lanes (gen3-PV10) ------------------------------------------------------------------------------

def test_in_family_meta_kind_tells_the_impossible_list_from_the_impossible_lane():
    assert psg.in_family_meta_kind(META) == "meta"                         # impossible: [ {...} ] is the meta list
    assert psg.in_family_meta_kind({"impossible": []}) == "meta"
    assert psg.in_family_meta_kind({}) == "meta"
    assert psg.in_family_meta_kind(IMPOSSIBLE) == "lane"                   # impossible: "<rule>" is a lane
    assert psg.in_family_meta_kind(LANE) == "lane"
    assert psg.in_family_meta_kind({"reason": "r"}) == "lane"
    assert psg.in_family_meta_kind(dict(META, sc="tackle.scripted")) == "ambiguous"
    assert psg.in_family_meta_kind({"impossible": "protect_precedes", "lane_branches": ["S"]}) == "ambiguous"
    assert psg.in_family_meta_kind({"impossible": [], "reason": "r"}) == "ambiguous"
    assert psg.in_family_meta_kind({"impossible": {"branch": "P"}}) == "ambiguous"
    assert psg.in_family_meta_kind({"impossible": None}) == "ambiguous"
    assert psg.in_family_meta_kind("text") == "not_object"


def test_meta_only_keys_exclude_every_lane_and_impossible_key():
    assert not psg.META_ONLY_KEYS & ps.LANE_KEYS
    assert not psg.META_ONLY_KEYS & ps.IMPOSSIBLE_KEYS
    assert {"shape", "lane_branches", "mixed_order"} <= psg.META_ONLY_KEYS


@pytest.mark.parametrize("key", psg.IN_FAMILY_META_KEYS)
@pytest.mark.parametrize("value", [dict(META, sc="tackle.scripted"),
                                   {"impossible": "protect_precedes", "lane_branches": ["S", "P"]},
                                   {"impossible": [], "reason": "synthetic"},
                                   {"impossible": {"branch": "P"}, "shape": "x"},
                                   dict(META, plan=["STRIKE0@1:95"])])
def test_ambiguous_in_family_meta_is_refused(key, value):
    group = {"FAM4": {key: copy.deepcopy(value), "tackle.S.first": copy.deepcopy(LANE)}}
    errors = _refusal(_base(), group)
    assert any(e.startswith(f"GROUP_META_AMBIGUOUS: families.FAM4.{key}:") for e in errors), errors


def test_meta_under_family_meta_key_inside_a_family_is_moved():
    group = {"FAM4": {"family_meta": copy.deepcopy(META), "tackle.S.first": copy.deepcopy(LANE),
                      "tackle.P.first": copy.deepcopy(IMPOSSIBLE)}}
    doc = psg.assemble(_base(), group)
    ps.validate(doc)
    assert doc["family_meta"]["FAM4"] == META
    assert doc["families"]["FAM4"] == {"tackle.S.first": LANE, "tackle.P.first": IMPOSSIBLE}


def test_lane_shaped_object_under_a_meta_key_stays_in_the_family():
    group = {"FAM4": {"_meta": copy.deepcopy(IMPOSSIBLE), "tackle.S.first": copy.deepcopy(LANE)}}
    doc = psg.assemble(_base(), group)
    assert doc["families"]["FAM4"] == {"_meta": IMPOSSIBLE, "tackle.S.first": LANE}   # nothing dropped or moved
    assert "FAM4" not in doc["family_meta"]
    found = psg.assembly_findings(doc)
    assert any(f.startswith("GROUP_IN_FAMILY_META_IS_LANE: families.FAM4._meta:") for f in found)
    assert any(f.startswith("FAMILY_META_MISSING: families.FAM4") for f in found)
    errs = ps.schema_errors(doc)
    assert "LANE_NAME_MALFORMED: families.FAM4._meta" in errs
    assert "META_MISSING: families.FAM4 has no family_meta entry" in errs


def test_in_family_meta_conflicting_with_another_meta_is_refused():
    group = {"family_meta": {"FAM4": {"shape": "other"}},
             "FAM4": {"_meta": copy.deepcopy(META), "tackle.S.first": copy.deepcopy(LANE)}}
    assert any(e.startswith("GROUP_META_CONFLICT: FAM4") for e in _refusal(_base(), group))
    group = {"FAM4": {"_meta": copy.deepcopy(META), "family_meta": {"shape": "other"},
                      "tackle.S.first": copy.deepcopy(LANE)}}
    assert any(e.startswith("GROUP_META_CONFLICT: FAM4") for e in _refusal(_base(), group))


def test_in_family_meta_equal_to_another_meta_is_accepted():
    group = {"family_meta": {"FAM4": copy.deepcopy(META)},
             "FAM4": {"_meta": copy.deepcopy(META), "tackle.S.first": copy.deepcopy(LANE)}}
    doc = psg.assemble(_base(), group)
    ps.validate(doc)
    assert doc["family_meta"]["FAM4"] == META and doc["families"]["FAM4"] == {"tackle.S.first": LANE}


def test_top_level_families_map_is_merged():
    group = {"families": {"FAM5": {"tackle.S.first": copy.deepcopy(LANE)}},
             "FAM6": {"tackle.S.first": copy.deepcopy(LANE)},
             "family_meta": {"FAM5": {"shape": "a"}, "FAM6": {"shape": "b"}}}
    doc = psg.assemble(_base(), group)
    ps.validate(doc)
    assert set(_lanes(doc)) == {"FAM5", "FAM6"}


def test_sentinels_in_a_group_family_meta_are_kept():
    group = _bare()
    group["_meta"]["family_meta"]["_end_meta"] = None
    doc = psg.assemble(_base(), group)
    assert doc["family_meta"]["_end_meta"] is None
    ps.validate(doc)


def test_pointer_values_fall_back_to_the_base():
    group = _bare()
    group["_meta"]["macros"] = "as the pilot"
    group["_meta"]["defaults"] = "as the pilot: level 100"
    doc = psg.assemble(_base(), group)
    ps.validate(doc)
    assert doc["macros"] == _base()["macros"] and doc["defaults"] == DEFAULTS
    found = psg.assembly_findings(doc)
    assert any(f.startswith("GROUP_ENVELOPE_POINTER: macros") for f in found)
    assert any(f.startswith("GROUP_ENVELOPE_POINTER: defaults") for f in found)


def test_envelope_absent_from_the_group_comes_from_the_base():
    group = {"FAM1": {"tackle.S.first": copy.deepcopy(LANE)}, "family_meta": {"FAM1": {"shape": "a"}}}
    doc = psg.assemble(_base(), group)
    ps.validate(doc)
    for key in ("schema", "format", "simulator_commit", "defaults", "macros", "team_library", "lead_library",
                "shapes"):
        assert doc[key] == _base()[key]


# ---- Refusals and findings -----------------------------------------------------------------------------------------------

def test_library_conflict_is_refused_by_name():
    group = _bare()
    group["_meta"]["lead_library"] = {"BLISSEY": ["Blissey", "Natural Cure", "", ["splash"]], "NEW": list(BLISSEY)}
    group["_meta"]["shapes_added"]["S_HIT"] = {"witness": {"damaged": True}, "sim": ["other:1"]}
    errors = _refusal(_base(), group)
    assert "GROUP_LIBRARY_CONFLICT: lead_library.BLISSEY" in errors
    assert "GROUP_LIBRARY_CONFLICT: shapes.S_HIT" in errors


def test_equal_library_entries_are_not_a_conflict():
    group = _bare()
    group["_meta"]["lead_library"] = {"BLISSEY": list(BLISSEY)}
    group["_meta"]["macros"] = {name: "doc" for name in ps.MACRO_NAMES}
    psg.assemble(_base(), group)


def test_explicit_resolution_picks_and_is_recorded():
    group = _bare()
    group["_meta"]["lead_library"] = {"speeds_note": "group note", "BLISSEY": ["Blissey", "Natural Cure", "",
                                                                              ["splash"]]}
    doc = psg.assemble(_base(), group, resolutions={"lead_library.speeds_note": "group",
                                                    "lead_library.BLISSEY": "base",
                                                    "shapes.UNUSED": "base"})
    assert doc["lead_library"]["speeds_note"] == "group note"
    assert doc["lead_library"]["BLISSEY"] == BLISSEY
    assert doc["note"]["resolutions"] == {"lead_library.BLISSEY": "base", "lead_library.speeds_note": "group"}
    assert "RESOLUTION_UNUSED: shapes.UNUSED: no conflict under that name" in psg.assembly_findings(doc)


def test_bad_resolution_value_is_refused():
    errors = _refusal(_base(), _bare(), resolutions={"lead_library.BLISSEY": "pilot"})
    assert any(e.startswith("RESOLUTION_MALFORMED: 'lead_library.BLISSEY'") for e in errors)


def test_conflict_inside_the_group_is_refused_and_not_resolvable():
    group = _bare()
    group["_meta"]["shapes_ext"] = {"NEWSHAPE": {"witness": {"crit": False}}}
    errors = _refusal(_base(), group, resolutions={"shapes.NEWSHAPE": "group"})
    assert any(e.startswith("GROUP_LIBRARY_CONFLICT: shapes.NEWSHAPE (") for e in errors)


@pytest.mark.parametrize("key, value", [("schema", "pokezero.other.v1"), ("format", "gen3ou"),
                                        ("simulator_commit", "deadbeef")])
def test_envelope_mismatch_is_refused(key, value):
    group = _bare()
    group["_meta"][key] = value
    errors = _refusal(_base(), group)
    assert any(e.startswith(f"GROUP_ENVELOPE_MISMATCH: {key}:") for e in errors)


def test_envelope_ambiguous_between_top_level_and_meta_is_refused():
    group = _bare()
    group["defaults"] = dict(DEFAULTS, level=50)
    errors = _refusal(_base(), group)
    assert any(e.startswith("GROUP_ENVELOPE_AMBIGUOUS: defaults") for e in errors)


def test_duplicate_family_id_is_refused():
    group = _bare()
    group["families"] = {"FAM1": {"tackle.S.first": copy.deepcopy(LANE)}}
    errors = _refusal(_base(), group)
    assert any(e.startswith("GROUP_FAMILY_DUPLICATE: FAM1") for e in errors)


def test_meta_conflict_is_refused():
    group = _bare()
    group["family_meta"] = {"FAM1": {"shape": "different"}}
    errors = _refusal(_base(), group)
    assert any(e.startswith("GROUP_META_CONFLICT: FAM1") for e in errors)


def test_every_refusal_is_listed_at_once():
    group = _bare()
    group["_meta"]["format"] = "gen3ou"
    group["family_meta"] = {"FAM1": {"shape": "different"}}
    codes = {e.split(":", 1)[0] for e in _refusal(_base(), group)}
    assert codes == {"GROUP_ENVELOPE_MISMATCH", "GROUP_META_CONFLICT"}


def test_missing_meta_is_reported_not_invented():
    group = _bare()
    del group["_meta"]["family_meta"]["FAM2"]
    doc = psg.assemble(_base(), group)
    assert "FAM2" not in doc["family_meta"]
    found = psg.assembly_findings(doc)
    assert any(f.startswith("FAMILY_META_MISSING: families.FAM2") for f in found)
    assert "META_MISSING: families.FAM2 has no family_meta entry" in ps.schema_errors(doc)


def test_orphan_meta_and_family_list_mismatch_are_reported():
    group = _bare()
    group["_meta"]["family_meta"]["GHOST"] = {"shape": "no lanes"}
    group["_meta"]["families"] = ["FAM1", "LISTED"]
    doc = psg.assemble(_base(), group)
    found = psg.assembly_findings(doc)
    assert doc["note"]["orphan_family_meta"] == {"GHOST": {"shape": "no lanes"}}
    assert "GHOST" not in doc["family_meta"]
    assert any(f.startswith("FAMILY_META_ORPHAN: GHOST") for f in found)
    assert any(f.startswith("FAMILY_LISTED_NOT_AUTHORED: LISTED") for f in found)
    assert any(f.startswith("FAMILY_AUTHORED_NOT_LISTED: FAM2") for f in found)


def test_residue_is_left_for_the_converter():
    """An unknown lane key and an undefined alias stay as authored; validate names them (gen3-PV9: g1 is now a real
    lane parameter, so the unknown key here is a made-up one)."""
    group = _bare()
    group["FAM1"]["tackle.S.first"]["colour"] = "M"
    group["FAM1"]["tackle.S.first"]["p2"] = "SNOR_TF:safeguard"
    doc = psg.assemble(_base(), group)
    assert doc["families"]["FAM1"]["tackle.S.first"]["colour"] == "M"
    errs = ps.schema_errors(doc)
    assert "LANE_KEY_UNKNOWN: families.FAM1.tackle.S.first: 'colour'" in errs
    assert any(e.startswith("LEAD_UNKNOWN: families.FAM1.tackle.S.first.p2: 'SNOR_TF:safeguard'") for e in errs)


# ---- Library notes (gen3-PV9) ----------------------------------------------------------------------------------------------

def test_unreferenced_note_like_library_entries_move_to_the_note():
    group = _bare()
    group["_meta"]["lead_library"] = {"stats_note": "stat text", "formulas": "formula text"}
    group["_meta"]["team_library_additions"]["B1G_note"] = "bench text"
    group["_meta"]["macros"] = dict({name: "doc" for name in ps.MACRO_NAMES}, stall_rows_note="no macro")
    group["_meta"]["shapes_added"]["ENTRY_PTR"] = "as the pilot"
    doc = psg.assemble(_base(), group)
    ps.validate(doc)
    notes = doc["note"]["library_notes"]
    assert notes["lead_library"] == {"lead_library.stats_note": "stat text", "lead_library.formulas": "formula text"}
    assert notes["team_library"]["_meta.team_library_additions.B1G_note"] == "bench text"
    assert notes["macros"] == {"macros.stall_rows_note": "no macro"}
    assert notes["shapes"] == {"_meta.shapes_added.ENTRY_PTR": "as the pilot"}
    for lib, name in (("lead_library", "stats_note"), ("team_library", "B1G_note"), ("macros", "stall_rows_note"),
                      ("shapes", "ENTRY_PTR")):
        assert name not in doc[lib]
        assert any(f.startswith(f"GROUP_LIBRARY_NOTE_MOVED: {lib}.{name}:") for f in psg.assembly_findings(doc))


def test_note_like_entry_that_a_lane_references_stays_and_refuses():
    group = _bare()
    group["_meta"]["shapes_added"]["S_HIT"] = "as the pilot"                # FAM1's lane uses sh S_HIT
    group["_meta"]["lead_library"] = {"PTR": "a text lead"}
    group["FAM2"]["tackle.N.first"]["p2"] = "PTR"
    errors = _refusal(_base(), group)
    assert "GROUP_LIBRARY_CONFLICT: shapes.S_HIT" in errors
    doc = psg.assemble(_base(), group, resolutions={"shapes.S_HIT": "base"})
    assert doc["lead_library"]["PTR"] == "a text lead"                     # stays: the converter names it
    assert any(e.startswith("SET_MALFORMED: lead_library.PTR") for e in ps.schema_errors(doc))
    assert doc["shapes"]["S_HIT"] == _base()["shapes"]["S_HIT"]


def test_alias_definitions_and_converter_note_keys_are_not_moved():
    group = _bare()
    group["_meta"]["lead_library"] = {"SNOR_TF:<moves>": "['Snorlax', 'Thick Fat', '', [<moves>, 'splash']] text",
                                      "speeds_note": "note"}
    doc = psg.assemble(_base(), group)
    assert "SNOR_TF:<moves>" in doc["lead_library"] and doc["lead_library"]["speeds_note"] == "note"
    assert "library_notes" not in doc["note"] or "lead_library" not in doc["note"]["library_notes"]
    ps.validate(doc)


def test_library_references_reads_lanes_and_default_bench():
    families = {"F": {"_meta": {"sh": "NOT_A_LANE"}, "a.S.first": {"p1": "J:tackle", "p2": "X", "b1": "B9",
                                                                     "sh": "S", "plan": ["HIT0@1:95", ["row"]]}}}
    refs = psg.library_references(families, {"bench": ["B1", "B2"]})
    assert refs["lead_library"] == {"J:tackle", "X"}
    assert refs["team_library"] == {"B9", "B1", "B2"}
    assert refs["shapes"] == {"S"}
    assert refs["macros"] == {"HIT0@1:95"}


def test_resolved_away_keeps_the_losing_text():
    group = _bare()
    group["_meta"]["shapes_added"]["S_HIT"] = {"witness": {"damaged": True}, "sim": ["group:1"]}
    doc = psg.assemble(_base(), group, resolutions={"shapes.S_HIT": "base"})
    away = doc["note"]["resolved_away"]["shapes.S_HIT"]
    assert away["kept"] == "base" and away["group"]["sim"] == ["group:1"] and away["base"] == _base()["shapes"]["S_HIT"]
    assert doc["shapes"]["S_HIT"] == _base()["shapes"]["S_HIT"]


def _referenced_names_present(doc):
    """Every bench, shape and plain lead a lane (or the defaults) names is still in its library."""
    refs = psg.library_references(doc["families"], doc["defaults"])
    for lib in ("team_library", "shapes"):
        assert refs[lib] <= set(doc[lib]), (lib, refs[lib] - set(doc[lib]))
    plain_leads = {r for r in refs["lead_library"] if ":" not in r}           # J:tackle etc. are aliases
    assert plain_leads <= set(doc["lead_library"])


@pytest.mark.parametrize("choice", psg.RESOLUTION_CHOICES)
def test_resolved_away_does_not_drop_or_rename_a_lane(choice):
    group = _bare()
    group["_meta"]["shapes_added"]["S_HIT"] = {"witness": {"damaged": True}, "sim": ["group:1"]}   # FAM1 uses S_HIT
    doc = psg.assemble(_base(), group, resolutions={"shapes.S_HIT": choice})
    ps.validate(doc)
    assert "shapes.S_HIT" in doc["note"]["resolved_away"]
    assert _lanes(doc) == {"FAM1": group["FAM1"], "FAM2": group["FAM2"]}
    assert doc["families"]["FAM1"]["tackle.S.first"]["sh"] == "S_HIT"
    kept = _base()["shapes"]["S_HIT"] if choice == "base" else group["_meta"]["shapes_added"]["S_HIT"]
    assert doc["shapes"]["S_HIT"] == kept
    _referenced_names_present(doc)


def test_library_note_move_does_not_drop_or_rename_a_lane():
    group = _bare()
    group["_meta"]["lead_library"] = {"stats_note": "stat text", "tackle.S.first": "a note named like a lane"}
    group["_meta"]["team_library_additions"]["B9_note"] = "bench text"
    group["_meta"]["shapes_added"]["FAM1"] = "a note named like a family"
    doc = psg.assemble(_base(), group)
    ps.validate(doc)
    moved = [f for f in psg.assembly_findings(doc) if f.startswith("GROUP_LIBRARY_NOTE_MOVED:")]
    assert len(moved) == 4, moved
    assert _lanes(doc) == {"FAM1": group["FAM1"], "FAM2": group["FAM2"]}
    assert doc["team_library"]["B9"] == B1                                  # FAM2's referenced bench stays
    _referenced_names_present(doc)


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


@pytest.mark.parametrize("choice", psg.RESOLUTION_CHOICES)
def test_assembled_lanes_equal_the_authored_lanes_exactly(choice):
    group = _group_from(AUTHORED)
    doc = psg.assemble(_base(), group, resolutions={"shapes.S_HIT": choice})
    out = Counter(_key(fid, name, body) for fid, lanes in doc["families"].items() if fid not in ps.SENTINEL_KEYS
                  for name, body in lanes.items())
    assert out == Counter(_key(*row) for row in AUTHORED)                 # nothing dropped, duplicated or relabelled
    assert set(doc["families"]) == {"FAM1", "FAM2", "FAM5"}
    assert doc["family_meta"] == {"FAM1": META, "FAM2": {"shape": "two"}, "FAM5": {"shape": "five"}}
    # the rules that move text did fire, and still left every lane as authored
    assert "shapes.S_HIT" in doc["note"]["resolved_away"]
    found = psg.assembly_findings(doc)
    assert any(f.startswith("GROUP_LIBRARY_NOTE_MOVED: shapes.S_NOTE:") for f in found)
    assert any(f.startswith("GROUP_LIBRARY_NOTE_MOVED: team_library.B9_note:") for f in found)
    _referenced_names_present(doc)


def test_invariant_counter_detects_a_dropped_duplicated_or_relabelled_lane():
    """The comparison above is not vacuous: each kind of damage changes the multiset."""
    good = Counter(_key(*row) for row in AUTHORED)
    dropped = Counter(_key(*row) for row in AUTHORED[1:])
    duplicated = Counter(_key(*row) for row in AUTHORED + AUTHORED[:1])
    relabelled = Counter(_key(*row) for row in (("FAM2",) + AUTHORED[0][1:],) + AUTHORED[1:])
    renamed = Counter(_key(*row) for row in ((AUTHORED[0][0], "tackle.X.first", AUTHORED[0][2]),) + AUTHORED[1:])
    assert all(bad != good for bad in (dropped, duplicated, relabelled, renamed))


# ---- Purity, determinism, lanes unchanged ---------------------------------------------------------------------------------

@pytest.mark.parametrize("make", [_bare, _enveloped])
def test_no_lane_is_changed_and_inputs_are_not_modified(make):
    base, group = _base(), make()
    base_before, group_before = copy.deepcopy(base), copy.deepcopy(group)
    doc = psg.assemble(base, group)
    assert base == base_before and group == group_before
    for fid, lanes in _lanes(doc).items():
        assert lanes == group[fid]
    doc["families"][next(iter(_lanes(doc)))]["mutated"] = {}            # the output shares nothing with the input
    assert group == group_before


@pytest.mark.parametrize("make", [_bare, _enveloped])
def test_same_input_gives_identical_dumps(make):
    assert psg.dumps(psg.assemble(_base(), make())) == psg.dumps(psg.assemble(_base(), make()))


def test_dumps_is_canonical():
    text = psg.dumps({"b": 1, "a": {"d": "\u00e9", "c": [1]}})
    assert text == '{\n  "a": {\n    "c": [\n      1\n    ],\n    "d": "\\u00e9"\n  },\n  "b": 1\n}\n'
    assert text.isascii()


# ---- Findings --------------------------------------------------------------------------------------------------------------

def test_findings_returns_meta_and_each_finding():
    group = _bare()
    out = psg.findings(group)
    assert [(f["source"], f["index"], f["id"]) for f in out] == [("_meta", None, None), ("_findings", 0, "F1"),
                                                                  ("_findings", 1, "F2")]
    assert all(f["group"] == 99 for f in out)
    assert out[0]["finding"] == group["_meta"]


def test_findings_accepts_an_object_and_text_items():
    group = {"_meta": {"group": 10}, "_findings": {"F1": "one", "F2": "two"}}
    assert [(f["id"], f["finding"]) for f in psg.findings(group)[1:]] == [("F1", "one"), ("F2", "two")]
    assert [f["finding"] for f in psg.findings({"_findings": ["text"]})] == ["text"]
    assert psg.findings({"FAM": {}}) == []


# ---- Files ---------------------------------------------------------------------------------------------------------------

def test_assemble_path_reads_strictly(tmp_path):
    base_path, group_path = tmp_path / "base.json", tmp_path / "group.json"
    base_path.write_text(json.dumps(_base()), encoding="utf-8")
    group_path.write_text(json.dumps(_bare()), encoding="utf-8")
    assert psg.assemble_path(base_path, group_path) == psg.assemble(_base(), _bare())
    group_path.write_text('{"FAM1": {}, "FAM1": {}}', encoding="utf-8")
    with pytest.raises(psg.GroupAssemblyError) as exc:
        psg.assemble_path(base_path, group_path)
    assert exc.value.errors[0].startswith("JSON_DUPLICATE_KEY: group.json:")
