"""Pressure's double PP charge is decided by the move's ENGINE target, never by the wire slot.

``sim/pokemon.ts getMoveTargets`` sets ``pressureTargets = targets``, so a foe is present for
every target kind except ``self`` and the ally-side ones, and ``pressure.onDeductPP`` then
returns an extra 1 (``data/abilities.ts:3395``, not overridden anywhere in the gen3 chain).

The obvious proxy for "is a foe targeted" -- the target slot on the ``|move|`` line -- is not
usable, because ``sim/battle.ts:3155-3159`` deliberately blanks it whenever the move's animation
is suppressed:

    } else if (args.includes('[still]')) {
        // If no animation plays, the target should never be known
        const parts = this.log[this.lastMoveLine].split('|');
        parts[4] = '';

Toxic against a sleeping/immune target, Encore, Will-O-Wisp, Leech Seed and Spikes all hit that
path routinely, and every blanked line lost its Pressure double, drifting the PP ledger for the
rest of the battle. For the size of the class, run the census rather than trusting a number here:

    PYTHONPATH=src .venv/bin/python scripts/blank_target_slot_census.py 60 999

(An earlier version of this docstring quoted "53 of 328 Toxic lines", which no re-run reproduces.
That figure was retracted in 6e550366 and replaced by the script above -- this was its fourth
copy, surviving in a file that commit edited.)

These tests pin the two directions (pressured / never pressured) plus the two members of the
never-pressured set that are not self-evident, and the second producer of a running Pressure.
"""
import unittest

from _showdown_root import DECEMBER_SHOWDOWN_REVISION, engine_showdown_root, requires_showdown, showdown_root_str

from pokezero.belief import PublicBattleBeliefEngine
from pokezero.showdown import parse_showdown_replay


APRIL = "f76228a1354b5d0f307ca2d16101294ad3a2308b"
DECEMBER = "24c80eefdadc02bbcac1d3a3e69c9f89dad244f7"


def _uses(lines, slot, species, move, *, simulator_revision=DECEMBER):
    # The ledger replays the rules of the simulator that wrote `lines`. These Showdown lines are the
    # December simulator's unless a test says otherwise; Sleep Talk's Pressure charge differs.
    engine = PublicBattleBeliefEngine.from_events(
        parse_showdown_replay(
            lines, battle_id="battle-gen3randombattle-pressure"
        ).public_events,
        simulator_revision=simulator_revision,
    )
    for mon in engine.snapshot().side(slot):
        if mon.species.lower().startswith(species.lower()):
            return dict(mon.move_uses).get(move, 0)
    raise AssertionError(f"no {species} on {slot}")


# Zapdos announces Pressure on entry (`data/mods/gen3/abilities.ts:145-150` keeps the shared
# `onStart`, split to its own side). Snorlax is the foe throughout: it carries Curse, Rest and
# Toxic in the pool, so every line below is reachable against a Pressure lead.
OPENING = [
    "|start",
    "|switch|p1a: Zapdos|Zapdos, L77|100/100",
    "|switch|p2a: Snorlax|Snorlax, L79, M|100/100",
    "|-ability|p1a: Zapdos|Pressure|[silent]",
]


class PressureTargetingTest(unittest.TestCase):
    def test_foe_targeted_move_with_a_blanked_target_slot_is_still_pressured(self) -> None:
        """The live defect: `[still]` erases the target and the double charge went with it."""
        lines = [*OPENING, "|move|p2a: Snorlax|Toxic|", "|turn|1"]
        self.assertEqual(_uses(lines, "p2", "Snorlax", "toxic"), 2)

    def test_foe_targeted_move_with_a_named_target_slot_is_pressured(self) -> None:
        lines = [*OPENING, "|move|p2a: Snorlax|Toxic|p1a: Zapdos", "|turn|1"]
        self.assertEqual(_uses(lines, "p2", "Snorlax", "toxic"), 2)

    def test_self_targeted_move_is_never_pressured(self) -> None:
        lines = [*OPENING, "|move|p2a: Snorlax|Rest|p2a: Snorlax", "|turn|1"]
        self.assertEqual(_uses(lines, "p2", "Snorlax", "rest"), 1)

    def test_self_targeted_move_is_not_pressured_even_with_a_blank_slot(self) -> None:
        """The mirror risk of ignoring the wire: a blank slot must not turn Rest into a double."""
        lines = [*OPENING, "|move|p2a: Snorlax|Rest|", "|turn|1"]
        self.assertEqual(_uses(lines, "p2", "Snorlax", "rest"), 1)

    def test_curse_is_not_pressured_for_the_pools_non_ghost_carriers(self) -> None:
        """Curse's dex target is `normal`; `sim/pokemon.ts:999-1002` retargets it to
        `nonGhostTarget` (self) unless the user is Ghost, and all five pool carriers -- Muk
        (Poison), Snorlax, Dunsparce, Miltank (Normal) and Regirock (Rock) -- are non-Ghost."""
        lines = [*OPENING, "|move|p2a: Snorlax|Curse|p2a: Snorlax", "|turn|1"]
        self.assertEqual(_uses(lines, "p2", "Snorlax", "curse"), 1)

    def test_ally_team_move_is_not_pressured(self) -> None:
        """`allyTeam` never reaches a foe. Heal Bell's pool carriers include Miltank."""
        lines = [
            "|start",
            "|switch|p1a: Zapdos|Zapdos, L77|100/100",
            "|switch|p2a: Miltank|Miltank, L80, F|100/100",
            "|-ability|p1a: Zapdos|Pressure|[silent]",
            "|move|p2a: Miltank|Heal Bell|p2a: Miltank",
            "|turn|1",
        ]
        self.assertEqual(_uses(lines, "p2", "Miltank", "healbell"), 1)

    def test_no_pressure_on_the_field_means_a_single_charge(self) -> None:
        lines = [
            "|start",
            "|switch|p1a: Blissey|Blissey, L75, F|100/100",
            "|switch|p2a: Snorlax|Snorlax, L79, M|100/100",
            "|move|p2a: Snorlax|Toxic|",
            "|turn|1",
        ]
        self.assertEqual(_uses(lines, "p2", "Snorlax", "toxic"), 1)

    def test_sleep_talk_calling_foe_targeted_move_charges_extra_pp_to_sleep_talk(self) -> None:
        lines = [
            *OPENING,
            "|cant|p2a: Snorlax|slp",
            "|move|p2a: Snorlax|Sleep Talk|p2a: Snorlax",
            "|move|p2a: Snorlax|Body Slam|p1a: Zapdos|[from] move: Sleep Talk",
            "|turn|1",
        ]
        self.assertEqual(_uses(lines, "p2", "Snorlax", "sleeptalk"), 2)
        self.assertEqual(_uses(lines, "p2", "Snorlax", "bodyslam"), 0)
        # The April simulator charges Sleep Talk nothing extra.
        self.assertEqual(_uses(lines, "p2", "Snorlax", "sleeptalk", simulator_revision=APRIL), 1)

    def test_sleep_talk_calling_blanked_foe_status_move_charges_extra_pp_to_sleep_talk(self) -> None:
        lines = [
            *OPENING,
            "|cant|p2a: Snorlax|slp",
            "|move|p2a: Snorlax|Sleep Talk|p2a: Snorlax",
            "|move|p2a: Snorlax|Toxic||[from] move: Sleep Talk|[still]",
            "|turn|1",
        ]
        self.assertEqual(_uses(lines, "p2", "Snorlax", "sleeptalk"), 2)
        self.assertEqual(_uses(lines, "p2", "Snorlax", "toxic"), 0)
        self.assertEqual(_uses(lines, "p2", "Snorlax", "sleeptalk", simulator_revision=APRIL), 1)

    def test_sleep_talk_calling_self_targeted_move_into_pressure_charges_single_pp(self) -> None:
        for called in ("Rest", "Curse"):
            with self.subTest(called=called):
                lines = [
                    *OPENING,
                    "|cant|p2a: Snorlax|slp",
                    "|move|p2a: Snorlax|Sleep Talk|p2a: Snorlax",
                    f"|move|p2a: Snorlax|{called}|p2a: Snorlax|[from] move: Sleep Talk",
                    "|turn|1",
                ]
                self.assertEqual(_uses(lines, "p2", "Snorlax", "sleeptalk"), 1)
                self.assertEqual(_uses(lines, "p2", "Snorlax", called.lower()), 0)

    def test_sleep_talk_calling_foe_move_into_non_pressure_charges_single_pp(self) -> None:
        lines = [
            "|start",
            "|switch|p1a: Blissey|Blissey, L75, F|100/100",
            "|switch|p2a: Snorlax|Snorlax, L79, M|100/100",
            "|cant|p2a: Snorlax|slp",
            "|move|p2a: Snorlax|Sleep Talk|p2a: Snorlax",
            "|move|p2a: Snorlax|Body Slam|p1a: Blissey|[from] move: Sleep Talk",
            "|turn|1",
        ]
        self.assertEqual(_uses(lines, "p2", "Snorlax", "sleeptalk"), 1)
        self.assertEqual(_uses(lines, "p2", "Snorlax", "bodyslam"), 0)


class TransformedPressureTest(unittest.TestCase):
    """Transform copies the target's ABILITY, so the transformer pressures for real.

    ``sim/pokemon.ts:1353`` -- ``if (this.battle.gen > 2) this.setAbility(pokemon.ability, ...)``
    inside ``transformInto``, and nothing in the gen3 -> gen4 -> ... mod chain overrides it. Ditto
    is in the gen3 randbats pool, so a Ditto copying any of its Pressure members is reachable.
    """

    LINES = [
        "|start",
        "|switch|p1a: Ditto|Ditto, L83|100/100",
        "|switch|p2a: Zapdos|Zapdos, L77|100/100",
        "|-ability|p2a: Zapdos|Pressure|[silent]",
        "|move|p1a: Ditto|Transform|p2a: Zapdos",
        "|-transform|p1a: Ditto|p2a: Zapdos",
        "|turn|1",
        "|move|p2a: Zapdos|Thunderbolt|p1a: Ditto",
        "|turn|2",
    ]

    def test_transformed_ditto_pressures_the_mon_it_copied(self) -> None:
        self.assertEqual(_uses(self.LINES, "p2", "Zapdos", "thunderbolt"), 2)

    def test_the_copy_does_not_overwrite_dittos_revealed_ability(self) -> None:
        """`revealed_ability` stays Ditto's own set ability; only the RUNNING one changes."""
        engine = PublicBattleBeliefEngine.from_events(
            parse_showdown_replay(
                self.LINES, battle_id="battle-gen3randombattle-pressure"
            ).public_events,
            simulator_revision=DECEMBER,
        )
        ditto = next(m for m in engine.snapshot().side("p1") if m.species.startswith("Ditto"))
        self.assertNotEqual((ditto.revealed_ability or "").lower(), "pressure")



@requires_showdown("re-derives the never-pressured set from the randbats data files")
class NeverPressuredSetMatchesThePoolTest(unittest.TestCase):
    """`_NEVER_PRESSURED_POOL_MOVES` is a STATIC set derived from a live data file. Guard it.

    The set was derived once, by hand, from `data/random-battles/gen3/sets.json` and the
    gen3-effective move targets. Two premises make it correct, and neither was checked by anything
    until this test:

    1. the pool's `self` + `allyTeam` moves are exactly the 25 non-Curse members, and
    2. Curse -- whose dex target is `normal` -- is retargeted to `self` for every pool carrier,
       because `sim/pokemon.ts` only applies `nonGhostTarget` to a non-Ghost user and all five
       gen3-randbats carriers (Muk, Snorlax, Dunsparce, Miltank, Regirock) are non-Ghost.

    The failure this guards is SILENT and in the dangerous direction: a move wrongly IN the set
    never gets its Pressure double, and the PP ledger drifts for the rest of the battle with
    nothing raised. That is precisely the defect this whole change fixed, so re-introducing it via
    a data change rather than a code change should not be possible without a red test.

    Skipped without a Showdown checkout, like the rest of the data-dependent suites.
    """

    def _pool_and_targets(self):
        import json
        import os
        import re

        root = showdown_root_str()
        sets_path = os.path.join(root, "data", "random-battles", "gen3", "sets.json")
        if not os.path.exists(sets_path):
            self.skipTest("no gen3 randbats sets.json")

        def blocks(path):
            """Top-level `\\tmoveid: {` blocks, brace-matched."""
            if not os.path.exists(path):
                return {}
            text = open(path).read()
            out = {}
            for match in re.finditer(r"^\t([a-z0-9]+): \{$", text, re.M):
                index, depth = match.end() - 1, 0
                while index < len(text):
                    if text[index] == "{":
                        depth += 1
                    elif text[index] == "}":
                        depth -= 1
                        if depth == 0:
                            break
                    index += 1
                out[match.group(1)] = text[match.end():index]
            return out

        # Resolved along the MOD CHAIN, not off shared data/moves.ts: `surf` is allAdjacentFoes in
        # gen3 and `curse` is re-declared in gen7. Note the checkout writes `target: "self",` with
        # DOUBLE quotes; a single-quote pattern silently matches nothing and every move then looks
        # target-less, which is a failure mode this parser has already hit once.
        chain = [
            os.path.join(root, "data", "mods", g, "moves.ts")
            for g in ("gen3", "gen4", "gen5", "gen6", "gen7", "gen8")
        ] + [os.path.join(root, "data", "moves.ts")]
        layers = [blocks(p) for p in chain]

        def effective_target(move_id):
            for layer in layers:
                body = layer.get(move_id)
                if body is None:
                    continue
                found = re.search(r"""^\t\ttarget: ['"]([a-zA-Z]+)['"],""", body, re.M)
                if found:
                    return found.group(1)
            return None

        pool = set()
        for entry in json.load(open(sets_path)).values():
            for spec in entry.get("sets", []):
                pool |= {
                    m.lower().replace(" ", "").replace("-", "").replace("'", "")
                    for m in spec.get("movepool", [])
                }
        return pool, effective_target

    def test_the_static_set_still_equals_what_the_pool_implies(self) -> None:
        from pokezero.belief import _NEVER_PRESSURED_POOL_MOVES

        pool, effective_target = self._pool_and_targets()
        unresolved = sorted(m for m in pool if effective_target(m) is None)
        self.assertEqual(unresolved, [], "pool moves with no resolvable target")

        derived = {m for m in pool if effective_target(m) in ("self", "allyTeam")} | {"curse"}
        # The silent-loss direction: every never-pressured move the pool implies must be in the hardcoded set.
        self.assertEqual(
            derived - set(_NEVER_PRESSURED_POOL_MOVES),
            set(),
            "the pool implies a never-pressured move the hardcoded set lacks; it would lose its Pressure double SILENTLY",
        )
        # The set may keep moves of another pool (the April and December random-battle pools differ: Tail Glow is in
        # the April pool only), but never one that some move layer targets at a foe. The set is the full Gen 3
        # self/ally rule (gpu_engine/pressure.NON_FOE_MOVES plus Curse), so besides `self` and `allyTeam` its members
        # carry exactly these two non-foe target classes in the pinned simulator (showdown 24c80eef; no mod layer
        # re-declares a target for these five):
        #   allySide:     lightscreen data/moves.ts:10358, mist :12118, reflect :14883, safeguard :15631
        #   adjacentAlly: helpinghand data/moves.ts:8608
        # (howl's base target `allies`, data/moves.ts:9027, is overridden by data/mods/gen7/moves.ts:450 `self`, which
        # effective_target resolves first.) Any foe target (normal, any, allAdjacentFoes, foeSide, randomNormal, ...)
        # still fails.
        non_foe_targets = ("self", "allyTeam", "allySide", "adjacentAlly")
        extra = set(_NEVER_PRESSURED_POOL_MOVES) - derived - {"curse"}
        self.assertEqual(
            sorted((m, effective_target(m)) for m in extra if effective_target(m) not in non_foe_targets),
            [],
            "a hardcoded never-pressured move outside this pool is not self-, allyTeam-, allySide- or "
            "adjacentAlly-targeted here",
        )

    def test_every_pool_curse_carrier_is_still_non_ghost(self) -> None:
        """Curse is in the set as its NON-GHOST form (self-targeted: data/mods/gen4/moves.ts:271-281); the set's
        readers other than pokezero.belief's own ledger take every Curse as that form, which holds while every pool
        carrier is non-Ghost."""
        import json
        import os
        import re

        pool, _ = self._pool_and_targets()
        self.assertIn("curse", pool, "Curse left the pool; its entry in the set is now dead")

        root = showdown_root_str()
        sets_path = os.path.join(root, "data", "random-battles", "gen3", "sets.json")
        carriers = [
            species
            for species, entry in json.load(open(sets_path)).items()
            for spec in entry.get("sets", [])
            if any(m.lower().replace(" ", "") == "curse" for m in spec.get("movepool", []))
        ]
        self.assertTrue(carriers, "no Curse carriers found; the derivation cannot be checked")

        dex = open(os.path.join(root, "data", "pokedex.ts")).read()

        def types_of(species):
            block = re.search(
                r"^\t" + re.escape(species) + r": \{(.*?)^\t\},", dex, re.S | re.M
            )
            if block is None:
                return None
            found = re.search(r"types: \[([^\]]*)\]", block.group(1))
            return found.group(1) if found is not None else None

        # POSITIVE CONTROL, before trusting a single negative result below. This whole assertion
        # is "no carrier is Ghost", which passes just as happily when the extractor returns
        # nothing at all -- and a silent-no-match regex is not hypothetical here: the sibling test
        # in this file parses `target:` out of moves.ts, where a single-quote pattern matches
        # nothing because the checkout uses double quotes. Prove the extractor can find a Ghost
        # before concluding there are none.
        for ghost_species in ("dusclops", "gengar", "misdreavus"):
            self.assertIn(
                "Ghost",
                types_of(ghost_species) or "",
                f"type extraction is broken: it cannot see that {ghost_species} is Ghost, so "
                "the non-Ghost conclusion below would be vacuous",
            )

        ghosts = []
        for species in sorted(set(carriers)):
            types = types_of(species)
            if types is None:
                self.fail(f"no types resolved for Curse carrier {species} in pokedex.ts")
            if "Ghost" in types:
                ghosts.append(species)
        self.assertEqual(
            ghosts,
            [],
            "a Ghost-type Curse carrier is in the pool, so its Curse is FOE-targeted (Pressure doubles it). "
            "pokezero.belief's own ledger already resolves that from the user's current types "
            "(_pressure_targets_foe), so 'curse' STAYS in _NEVER_PRESSURED_POOL_MOVES as the non-Ghost form; "
            "but the set's other readers (gpu_engine/public_moves.py, src/pokezero/own_moves.py, "
            "gpu_engine/phase_d_constructor_rules.py, gpu_engine/constructor_worlds.py) read only the set and "
            "would charge this carrier's Curse single: they need the type-aware rule before this pool is used",
        )


class GhostSpeciesMatchTheGen3DexTest(unittest.TestCase):
    """`pokezero.belief._GEN3_GHOST_SPECIES` is a STATIC list; this asserts it EQUALS the pinned dex (24c80eef).

    The root is the PINNED one, never `showdown_root()` (which may resolve an April or any other checkout): it is
    `engine_showdown_root()` (tests/_showdown_root.py:64-81), the same call and the same policy as the sibling
    pinned-root mechanics tests (e.g. tests/test_gpu_engine_pressure.py:95 calls `engine_showdown_root_str()` inside the
    test body with no skip on the root). That helper FAILS CLOSED -- an unset `POKEZERO_ENGINE_SHOWDOWN_ROOT` or a root
    without data/ and dist/sim/dex.js raises RuntimeError, so the test errors with the helper's message; it never skips.
    The helper checks presence only, not the revision, so this class also reads the root's checked-out commit with
    `pokezero.local_showdown.checkout_simulator_revision` (git metadata, standard library only) and requires it to be
    `DECEMBER_SHOWDOWN_REVISION`. A git-less export has no readable commit; tests/_showdown_root.py records no provenance
    for such an export, so it FAILS with a message saying so (no fallback to another root, no skip).

    Delimiting Gen 1-3 (the Gen 3 dex). A species entry of data/pokedex.ts is in it exactly when its gen, computed as
    the simulator computes it, is 1, 2 or 3: an explicit `gen:` field wins (sim/dex-data.ts:129); otherwise, for
    num >= 1 only, sim/dex-species.ts:341-360 -- num >= 906 or a Paldea forme 9; num >= 810 or forme Gmax / Galar /
    Galar-Zen / Hisui 8; num >= 722 or an Alola* / Starter forme 7; num >= 650 or a Mega (forme includes 'Mega',
    :330) / Primal (:331) forme 6; num >= 494 5; num >= 387 4; num >= 252 3; num >= 152 2; else 1. So Gengar-Mega,
    Sableye-Mega, Banette-Mega, Absol-Mega-Z (Mega, 6), Marowak-Alola (7), Typhlosion-Hisui and Corsola-Galar (8) are
    outside it although their num is <= 386, and num <= 0 entries (CAP, Pokestar, MissingNo.) have no gen at all.

    Types are resolved along the gen3 mod chain (data/mods/gen3/scripts.ts:2 inherit gen4, gen4 -> gen5 -> gen6 ->
    gen7 -> gen8 -> the base data), first layer with a `types:` field wins: e.g. Clefairy is Normal there
    (data/mods/gen5/pokedex.ts:66-68), not Fairy. A species is Ghost when "Ghost" is among those types. Species ids
    are the dex keys (lowercase alphanumeric), the same normalization the constant uses.
    """

    MOD_CHAIN = ("gen3", "gen4", "gen5", "gen6", "gen7", "gen8")

    @staticmethod
    def _blocks(path):
        """Top-level `\\tid: {` blocks of a dex file, brace-matched (the sibling class's parser)."""
        import os
        import re

        if not os.path.exists(path):
            return {}
        text = open(path, encoding="utf-8").read()
        out = {}
        for match in re.finditer(r"^\t([a-z0-9]+): \{$", text, re.M):
            index, depth = match.end() - 1, 0
            while index < len(text):
                if text[index] == "{":
                    depth += 1
                elif text[index] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                index += 1
            out[match.group(1)] = text[match.end():index]
        return out

    @staticmethod
    def _field(body, name, pattern):
        import re

        found = re.search(r"^\t\t" + name + r": " + pattern + r",$", body, re.M)
        return None if found is None else found.group(1)

    @classmethod
    def _gen(cls, body):
        """The simulator's gen of one species entry (sim/dex-data.ts:129; sim/dex-species.ts:330-331, 341-360)."""
        explicit = cls._field(body, "gen", r"(\d+)")
        if explicit is not None:
            return int(explicit)
        num_text = cls._field(body, "num", r"(-?\d+)")
        num = 0 if num_text is None else int(num_text)
        if num < 1:
            return None
        forme = cls._field(body, "forme", r'"([^"]*)"') or ""
        if num >= 906 or "Paldea" in forme:
            return 9
        if num >= 810 or forme in ("Gmax", "Galar", "Galar-Zen", "Hisui"):
            return 8
        if num >= 722 or forme.startswith("Alola") or forme == "Starter":
            return 7
        if num >= 650 or "Mega" in forme or forme == "Primal":
            return 6
        if num >= 494:
            return 5
        if num >= 387:
            return 4
        if num >= 252:
            return 3
        if num >= 152:
            return 2
        return 1

    def _pinned_root(self):
        """The pinned December root, revision-verified; every failure names its cause (never a skip, never a fallback)."""
        from pokezero.local_showdown import checkout_simulator_revision

        root = engine_showdown_root()   # raises RuntimeError (fail closed) when unset or not a built checkout
        revision = checkout_simulator_revision(root)
        if revision is None:
            self.fail(
                f"the engine Showdown root {root} has no readable git revision (a git-less export?). "
                "tests/_showdown_root.py records no provenance for a git-less export, so its revision cannot be "
                f"verified against DECEMBER_SHOWDOWN_REVISION {DECEMBER_SHOWDOWN_REVISION}; point "
                "POKEZERO_ENGINE_SHOWDOWN_ROOT at a git checkout of that commit"
            )
        self.assertEqual(
            revision,
            DECEMBER_SHOWDOWN_REVISION,
            f"the engine Showdown root {root} is at {revision}, not the pinned DECEMBER_SHOWDOWN_REVISION",
        )
        return str(root)

    def _dex(self):
        import os

        root = self._pinned_root()
        base = self._blocks(os.path.join(root, "data", "pokedex.ts"))
        self.assertTrue(base, "no species blocks parsed from data/pokedex.ts")
        layers = [self._blocks(os.path.join(root, "data", "mods", g, "pokedex.ts")) for g in self.MOD_CHAIN] + [base]

        def types_of(species):
            for layer in layers:
                body = layer.get(species)
                if body is None:
                    continue
                found = self._field(body, "types", r"\[([^\]]*)\]")
                if found is not None:
                    return [t.strip().strip('"') for t in found.split(",") if t.strip()]
            return None

        return base, types_of

    def test_the_static_ghost_list_equals_the_gen3_dex(self) -> None:
        from pokezero.belief import _GEN3_GHOST_SPECIES

        base, types_of = self._dex()
        # POSITIVE CONTROLS before the equality: the gen rule and the mod chain must each be seen to work, or an
        # empty / over-wide derivation would compare against the constant meaninglessly.
        gens = {species: self._gen(base[species]) for species in
                ("gengar", "gengarmega", "marowakalola", "typhlosionhisui", "corsolagalar", "deoxys", "drifloon")}
        self.assertEqual(gens, {"gengar": 1, "gengarmega": 6, "marowakalola": 7, "typhlosionhisui": 8,
                                "corsolagalar": 8, "deoxys": 3, "drifloon": 4})
        self.assertEqual(types_of("clefairy"), ["Normal"], "the gen5 mod's type override was not applied")
        self.assertIn("Ghost", types_of("gengar") or [], "type extraction cannot see that Gengar is Ghost")

        unresolved = sorted(s for s, body in base.items() if self._gen(body) in (1, 2, 3) and types_of(s) is None)
        self.assertEqual(unresolved, [], "Gen 1-3 species with no resolvable types")
        derived = {s for s, body in base.items()
                   if self._gen(body) in (1, 2, 3) and "Ghost" in (types_of(s) or [])}
        self.assertEqual(derived, set(_GEN3_GHOST_SPECIES))


if __name__ == "__main__":  # pragma: no cover
    # At the END of the file, deliberately. It sat above NeverPressuredSetMatchesThePoolTest, so
    # direct execution ran 9 tests while pytest collected 11 -- and the two silently omitted ones
    # were exactly the data-decay guards added to stop the never-pressured set drifting from the
    # pool it was derived from.
    unittest.main()
