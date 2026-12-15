from pathlib import Path
import unittest

from pokezero.belief import (
    CandidateSetSummary,
    PlayerBeliefView,
    PublicBattleBeliefEngine,
    RevealedPokemonBelief,
    SimulatorRevisionError,
    sample_opponent_determinizations,
)
from pokezero.showdown import parse_showdown_replay
from _showdown_root import showdown_root_str


FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "showdown"

# The two registered simulator revisions, bound to the repository's constants in
# SimulatorRevisionLedgerTest.
APRIL_REVISION = "f76228a1354b5d0f307ca2d16101294ad3a2308b"
DECEMBER_REVISION = "24c80eefdadc02bbcac1d3a3e69c9f89dad244f7"

# Blissey Ice Beams a Pressure Entei twice, Rests, then Sleep Talk calls Ice Beam into Pressure.
SLEEP_TALK_INTO_PRESSURE = [
    "|switch|p1a: Entei|Entei, L78|307/307",
    "|-ability|p1a: Entei|Pressure",
    "|switch|p2a: Blissey|Blissey, L80|600/600",
    "|turn|1",
    "|move|p2a: Blissey|Ice Beam|p1a: Entei",
    "|turn|2",
    "|move|p2a: Blissey|Ice Beam|p1a: Entei",
    "|turn|3",
    "|move|p2a: Blissey|Rest|p2a: Blissey",
    "|-status|p2a: Blissey|slp|[from] move: Rest",
    "|turn|4",
    "|cant|p2a: Blissey|slp",
    "|move|p2a: Blissey|Sleep Talk|p2a: Blissey",
    "|move|p2a: Blissey|Ice Beam|p1a: Entei|[from]Sleep Talk",
]
# The Sleep Talk turn split off, so a ledger can be cloned or rebuilt before it.
SLEEP_TALK_PREFIX = SLEEP_TALK_INTO_PRESSURE[:-3]
SLEEP_TALK_SUFFIX = SLEEP_TALK_INTO_PRESSURE[-3:]
SLEEP_TALK_USES = ((APRIL_REVISION, 1), (DECEMBER_REVISION, 2))


def _events(lines, *, with_players=True):
    header = ["|player|p1|PokeZeroBot|1", "|player|p2|Rival|2"] if with_players else []
    return parse_showdown_replay([*header, *lines], battle_id="b").public_events


def _sleep_talk_uses(engine: PublicBattleBeliefEngine) -> int:
    for belief in engine.snapshot().sides["p2"]:
        if belief.species == "Blissey":
            return dict(belief.move_uses).get("sleeptalk", 0)
    raise AssertionError("no belief for Blissey")


def fixture_lines(name: str) -> list[str]:
    return (FIXTURE_ROOT / name).read_text(encoding="utf-8").splitlines()


class FakeSetSource:
    def summarize(self, *, format_id, species, revealed_moves):
        candidate_count = max(1, 4 - len(revealed_moves))
        uncertainty = candidate_count / 4.0
        return CandidateSetSummary(
            species=species,
            candidate_count=candidate_count,
            uncertainty=uncertainty,
        )


class PublicBattleBeliefEngineTest(unittest.TestCase):
    def test_tracks_public_gender_from_switch_details(self) -> None:
        replay = parse_showdown_replay(
            [
                "|start",
                "|switch|p1a: Delcatty|Delcatty, L82, F|300/300",
                "|switch|p2a: Tauros|Tauros, L76, M|300/300",
                "|turn|1",
            ],
            battle_id="battle-gen3randombattle-gender",
        )
        snapshot = PublicBattleBeliefEngine.from_events(replay.public_events).snapshot()

        self.assertEqual(snapshot.side("p1")[0].gender, "F")
        self.assertEqual(snapshot.side("p2")[0].gender, "M")
        self.assertEqual(snapshot.side("p1")[0].to_overlay_payload()["gender"], "F")

    def test_tracks_public_reveals_moves_and_conditions(self) -> None:
        replay = parse_showdown_replay(fixture_lines("p2_seat_replay.txt"), battle_id="battle-gen3randombattle-1")

        snapshot = PublicBattleBeliefEngine.from_events(replay.public_events).snapshot()
        p1_species = [pokemon.species for pokemon in snapshot.side("p1")]
        xatu = next(pokemon for pokemon in snapshot.side("p1") if pokemon.species == "Xatu")

        self.assertEqual(p1_species, ["Arcanine", "Xatu"])
        self.assertFalse(snapshot.side("p1")[0].active)
        self.assertTrue(xatu.active)
        self.assertEqual(xatu.condition, "70/100")
        self.assertEqual(xatu.revealed_moves, ("Psychic",))
        self.assertNotIn("Thunder Wave", xatu.revealed_moves)

    def test_tracks_item_reveals_from_passive_tags_and_enditem(self) -> None:
        # The explicit `-item` event (Frisk/Trick/Trace) is the rare case. The common items surface
        # as an inline `[from] item:` tag on -heal/-damage (Leftovers, Life Orb) or via `-enditem`
        # (berries, Knock Off). Neither was tracked before, so Leftovers etc. never registered.
        lines = [
            "|start",
            "|switch|p1a: Blissey|Blissey, F|352/352",
            "|switch|p2a: Skarmory|Skarmory, M|271/271",
            "|turn|1",
            "|-damage|p1a: Blissey|300/352",
            "|-heal|p1a: Blissey|322/352|[from] item: Leftovers",
            "|-enditem|p2a: Skarmory|Salac Berry|[eat]",
            "|turn|2",
        ]
        replay = parse_showdown_replay(lines, battle_id="battle-gen3randombattle-1")

        snapshot = PublicBattleBeliefEngine.from_events(replay.public_events).snapshot()
        blissey = next(pokemon for pokemon in snapshot.side("p1") if pokemon.species == "Blissey")
        skarmory = next(pokemon for pokemon in snapshot.side("p2") if pokemon.species == "Skarmory")

        self.assertEqual(blissey.revealed_item, "Leftovers")
        self.assertEqual(skarmory.revealed_item, "Salac Berry")

    def test_transform_records_target_and_suppresses_copied_moves(self) -> None:
        # Ditto transforms into Blissey and then "uses" Blissey's moves. Those copied moves are not
        # part of Ditto's own set and must not be recorded (they would collapse candidate inference).
        lines = [
            "|start",
            "|switch|p1a: Ditto|Ditto, L78|100/100",
            "|switch|p2a: Blissey|Blissey, F|352/352",
            "|turn|1",
            "|move|p1a: Ditto|Transform|p2a: Blissey",
            "|-transform|p1a: Ditto|p2a: Blissey",
            "|turn|2",
            "|move|p1a: Ditto|Ice Beam|p2a: Blissey",
            "|turn|3",
        ]
        replay = parse_showdown_replay(lines, battle_id="battle-gen3randombattle-1")
        snapshot = PublicBattleBeliefEngine.from_events(replay.public_events).snapshot()
        ditto = next(pokemon for pokemon in snapshot.side("p1") if pokemon.species == "Ditto")

        self.assertTrue(ditto.transformed)
        self.assertEqual(ditto.transform_species, "Blissey")
        self.assertIn("Transform", ditto.revealed_moves)  # its own move, used directly
        self.assertNotIn("Ice Beam", ditto.revealed_moves)  # copied — not Ditto's set

    def test_transform_flag_resets_when_the_mon_leaves_the_field(self) -> None:
        # Transform ends the moment the mon switches out (it reverts to itself on the bench), so the
        # flag must clear on switch-out — not only when it returns.
        lines = [
            "|start",
            "|switch|p1a: Ditto|Ditto, L78|100/100",
            "|switch|p2a: Blissey|Blissey, F|352/352",
            "|turn|1",
            "|move|p1a: Ditto|Transform|p2a: Blissey",
            "|-transform|p1a: Ditto|p2a: Blissey",
            "|turn|2",
            "|switch|p1a: Starmie|Starmie, L78|100/100",  # Ditto leaves the field -> reverts
            "|turn|3",
        ]
        replay = parse_showdown_replay(lines, battle_id="battle-gen3randombattle-1")
        snapshot = PublicBattleBeliefEngine.from_events(replay.public_events).snapshot()
        ditto = next(pokemon for pokemon in snapshot.side("p1") if pokemon.species == "Ditto")

        self.assertFalse(ditto.active)
        self.assertFalse(ditto.transformed)
        self.assertIsNone(ditto.transform_species)

    def test_transform_flag_resets_when_the_mon_faints(self) -> None:
        # A fainted Ditto has already reverted in the simulator. The belief token must not retain
        # the copied target's species, stats, or types while it waits on the bench.
        lines = [
            "|start",
            "|switch|p1a: Ditto|Ditto, L78|100/100",
            "|switch|p2a: Blissey|Blissey, F|352/352",
            "|turn|1",
            "|move|p1a: Ditto|Transform|p2a: Blissey",
            "|-transform|p1a: Ditto|p2a: Blissey",
            "|turn|2",
            "|-damage|p1a: Ditto|0 fnt",
            "|faint|p1a: Ditto",
            "|turn|3",
        ]
        replay = parse_showdown_replay(lines, battle_id="battle-gen3randombattle-1")
        snapshot = PublicBattleBeliefEngine.from_events(replay.public_events).snapshot()
        ditto = next(pokemon for pokemon in snapshot.side("p1") if pokemon.species == "Ditto")

        self.assertFalse(ditto.active)
        self.assertFalse(ditto.transformed)
        self.assertIsNone(ditto.transform_species)

    def test_random_caller_moves_are_not_recorded_as_revealed(self) -> None:
        # Metronome / Assist / Nature Power invoke a RANDOM move that is NOT part of the caller's set,
        # so the invoked move must not be recorded as revealed. (Sleep Talk is the exception — it can
        # only call the mon's OWN set members — and is covered by the test below.) Both the
        # "[from]move: X" and bare "[from] X" protocol forms must be guarded.
        lines = [
            "|start",
            "|switch|p1a: Clefable|Clefable, F|100/100",
            "|switch|p2a: Blissey|Blissey, F|352/352",
            "|turn|1",
            "|move|p1a: Clefable|Metronome|p1a: Clefable",
            "|move|p1a: Clefable|Fissure|p2a: Blissey|[from]move: Metronome",
            "|turn|2",
        ]
        replay = parse_showdown_replay(lines, battle_id="battle-gen3randombattle-1")
        snapshot = PublicBattleBeliefEngine.from_events(replay.public_events).snapshot()
        clefable = next(pokemon for pokemon in snapshot.side("p1") if pokemon.species == "Clefable")

        self.assertIn("Metronome", clefable.revealed_moves)
        self.assertNotIn("Fissure", clefable.revealed_moves)

    def test_sleep_talk_called_moves_are_recorded_as_revealed(self) -> None:
        # Fix 2 (training-data corruption): Sleep Talk — unlike Metronome/Assist — can only call the
        # sleeping mon's OWN set members, so "|move|...|X|[from] Sleep Talk" is a GENUINE reveal of X.
        # The engine used to lump Sleep Talk with the random callers and drop the callee, so a
        # Rest/Talk mon could demonstrate its whole set and record none of it, blinding the model to
        # the opponent's revealed coverage (40/220 Gen 3 species carry Sleep Talk). The callee must be
        # revealed WHILE the PP ledger stays correct: Sleep Talk (the caller) is charged; the callee,
        # which spends no PP of its own, is not. Both protocol forms ("[from]move: X" / "[from] X").
        lines = [
            "|start",
            "|switch|p1a: Starmie|Starmie, F|261/261",
            "|switch|p2a: Snorlax|Snorlax, M|380/380",
            "|turn|1",
            "|move|p2a: Snorlax|Body Slam|p1a: Starmie",
            "|turn|2",
            "|move|p1a: Starmie|Spore|p2a: Snorlax",
            "|-status|p2a: Snorlax|slp|[from] move: Spore",
            "|turn|3",
            "|move|p2a: Snorlax|Sleep Talk|p2a: Snorlax",
            "|move|p2a: Snorlax|Earthquake|p1a: Starmie|[from]move: Sleep Talk",
            "|turn|4",
            "|move|p2a: Snorlax|Sleep Talk|p2a: Snorlax",
            "|move|p2a: Snorlax|Shadow Ball|p1a: Starmie|[from] Sleep Talk",
            "|turn|5",
        ]
        replay = parse_showdown_replay(lines, battle_id="battle-gen3randombattle-1")
        snapshot = PublicBattleBeliefEngine.from_events(replay.public_events).snapshot()
        snorlax = next(pokemon for pokemon in snapshot.side("p2") if pokemon.species == "Snorlax")

        self.assertIn("Sleep Talk", snorlax.revealed_moves)  # the caller (used directly)
        self.assertIn("Earthquake", snorlax.revealed_moves)  # sleep-talk-called set member
        self.assertIn("Shadow Ball", snorlax.revealed_moves)  # sleep-talk-called set member
        # PP ledger unchanged: Sleep Talk charged per use (twice); the called moves spend none.
        uses = {move_id: count for move_id, count in snorlax.move_uses}
        self.assertEqual(uses.get("sleeptalk"), 2)
        self.assertEqual(uses.get("bodyslam"), 1)
        self.assertNotIn("earthquake", uses)
        self.assertNotIn("shadowball", uses)

    def test_struggle_is_not_recorded_and_leaves_belief_untouched(self) -> None:
        # Fix 3 (training-data corruption): Struggle is a forced pseudo-move, never a set member. It
        # used to be appended to revealed_moves unconditionally; since no randbats set contains it,
        # the set source then fell to its inconsistent fallback (full species pool, uncertainty 1.0)
        # for the REST of the game — wiping a hard-won endgame read exactly when it matters most.
        # Struggle must never enter revealed_moves; the accumulated belief must be untouched.
        base = [
            "|start",
            "|switch|p1a: Starmie|Starmie, F|261/261",
            "|switch|p2a: Snorlax|Snorlax, M|380/380",
            "|turn|1",
            "|move|p2a: Snorlax|Body Slam|p1a: Starmie",
            "|turn|2",
            "|move|p2a: Snorlax|Earthquake|p1a: Starmie",
            "|turn|3",
        ]
        struggle = base + [
            "|move|p2a: Snorlax|Struggle|p1a: Starmie",
            "|-damage|p1a: Starmie|200/261",
            "|-damage|p2a: Snorlax|360/380|[from] Recoil|[of] p1a: Starmie",
            "|turn|4",
        ]

        def snorlax_belief(lines):
            replay = parse_showdown_replay(lines, battle_id="battle-gen3randombattle-1")
            snapshot = PublicBattleBeliefEngine.from_events(
                replay.public_events, format_id="gen3randombattle", set_source=FakeSetSource()
            ).snapshot()
            return next(p for p in snapshot.side("p2") if p.species == "Snorlax")

        before = snorlax_belief(base)
        after = snorlax_belief(struggle)
        self.assertNotIn("Struggle", after.revealed_moves)
        # Belief is byte-for-byte what it was before the forced Struggle.
        self.assertEqual(after.revealed_moves, before.revealed_moves)
        self.assertEqual(after.candidate_set_count, before.candidate_set_count)
        self.assertEqual(after.uncertainty, before.uncertainty)

    def test_locked_move_continuation_is_still_recorded(self) -> None:
        # "[from]lockedmove" (Thrash/Outrage/Petal Dance) IS the mon's own move continuing — it must
        # NOT be treated as a called move.
        lines = [
            "|start",
            "|switch|p1a: Gyarados|Gyarados, M|100/100",
            "|switch|p2a: Blissey|Blissey, F|352/352",
            "|turn|1",
            "|move|p1a: Gyarados|Thrash|p2a: Blissey",
            "|turn|2",
            "|move|p1a: Gyarados|Thrash|p2a: Blissey|[from]lockedmove",
            "|turn|3",
        ]
        replay = parse_showdown_replay(lines, battle_id="battle-gen3randombattle-1")
        snapshot = PublicBattleBeliefEngine.from_events(replay.public_events).snapshot()
        gyarados = next(pokemon for pokemon in snapshot.side("p1") if pokemon.species == "Gyarados")

        self.assertIn("Thrash", gyarados.revealed_moves)

    def test_player_view_is_overlay_ready_and_player_relative(self) -> None:
        replay = parse_showdown_replay(fixture_lines("p2_seat_replay.txt"), battle_id="battle-gen3randombattle-1")

        view = PublicBattleBeliefEngine.from_events(replay.public_events).snapshot().for_player("p2")
        payload = view.to_overlay_payload()

        self.assertEqual(payload["self_slot"], "p2")
        self.assertEqual(payload["opponent_slot"], "p1")
        self.assertEqual(
            [pokemon["species"] for pokemon in payload["opponent_pokemon"]],
            ["Arcanine", "Xatu"],
        )
        self.assertEqual(payload["opponent_pokemon"][1]["revealed_moves"], ["Psychic"])

    def test_set_source_can_attach_candidate_summary_without_engine_coupling(self) -> None:
        replay = parse_showdown_replay(fixture_lines("p2_seat_replay.txt"), battle_id="battle-gen3randombattle-1")

        snapshot = PublicBattleBeliefEngine.from_events(
            replay.public_events,
            format_id="gen3randombattle",
            set_source=FakeSetSource(),
        ).snapshot()
        xatu = next(pokemon for pokemon in snapshot.side("p1") if pokemon.species == "Xatu")

        self.assertEqual(xatu.candidate_set_count, 3)
        self.assertEqual(xatu.uncertainty, 0.75)


class OpponentBeliefDeterminizationTest(unittest.TestCase):
    def test_samples_player_relative_opponent_variants_in_source_order(self) -> None:
        view = PlayerBeliefView(
            self_slot="p2",
            opponent_slot="p1",
            self_pokemon=(_belief("p2", "Charizard", variants=("self-charizard",)),),
            opponent_pokemon=(
                _belief("p1", "Arcanine", variants=("arcanine-a", "arcanine-b"), active=True),
                _belief("p1", "Xatu", variants=("xatu-a", "xatu-b")),
            ),
        )

        samples = sample_opponent_determinizations(view, sample_count=4)

        self.assertEqual(len(samples), 4)
        self.assertEqual(samples[0].combination_count, 4)
        self.assertEqual(
            [
                tuple(pokemon.variant_id for pokemon in sample.opponent_pokemon)
                for sample in samples
            ],
            [
                ("arcanine-a", "xatu-a"),
                ("arcanine-b", "xatu-a"),
                ("arcanine-a", "xatu-b"),
                ("arcanine-b", "xatu-b"),
            ],
        )
        self.assertEqual(samples[0].self_slot, "p2")
        self.assertEqual(samples[0].opponent_slot, "p1")
        self.assertTrue(samples[0].opponent_pokemon[0].resolved)
        self.assertEqual(samples[0].to_payload()["unresolved_count"], 0)
        self.assertEqual([pokemon.species for pokemon in samples[0].opponent_pokemon], ["Arcanine", "Xatu"])
        self.assertNotIn("Charizard", [pokemon.species for pokemon in samples[0].opponent_pokemon])

    def test_determinization_cap_does_not_repeat_source_order_combinations(self) -> None:
        view = PlayerBeliefView(
            self_slot="p1",
            opponent_slot="p2",
            self_pokemon=(),
            opponent_pokemon=(_belief("p2", "Xatu", variants=("xatu-a", "xatu-b")),),
        )

        samples = sample_opponent_determinizations(view, sample_count=5)

        self.assertEqual(len(samples), 2)
        self.assertEqual([sample.opponent_pokemon[0].variant_id for sample in samples], ["xatu-a", "xatu-b"])

    def test_unsourced_opponent_stays_unresolved_instead_of_inventing_hidden_facts(self) -> None:
        view = PlayerBeliefView(
            self_slot="p1",
            opponent_slot="p2",
            self_pokemon=(),
            opponent_pokemon=(
                RevealedPokemonBelief(
                    showdown_slot="p2",
                    species="Tauros",
                    active=True,
                    revealed_moves=("Hidden Power",),
                    candidate_set_count=0,
                    possible_moves=("hiddenpowerghost",),
                ),
            ),
        )

        samples = sample_opponent_determinizations(view, sample_count=3)

        self.assertEqual(len(samples), 1)
        self.assertEqual(samples[0].combination_count, 1)
        self.assertEqual(samples[0].unresolved_count, 1)
        tauros = samples[0].opponent_pokemon[0]
        self.assertFalse(tauros.resolved)
        self.assertIsNone(tauros.variant_id)
        self.assertEqual(tauros.revealed_moves, ("Hidden Power",))
        self.assertEqual(tauros.possible_moves, ("hiddenpowerghost",))
        self.assertEqual(tauros.moves, ())

    def test_rejects_non_positive_sample_count(self) -> None:
        view = PlayerBeliefView(self_slot="p1", opponent_slot="p2", self_pokemon=(), opponent_pokemon=())

        with self.assertRaisesRegex(ValueError, "sample_count"):
            sample_opponent_determinizations(view, sample_count=0)


def _belief(
    slot: str,
    species: str,
    *,
    variants: tuple[str, ...],
    active: bool = False,
) -> RevealedPokemonBelief:
    return RevealedPokemonBelief(
        showdown_slot=slot,
        species=species,
        active=active,
        candidate_set_count=len(variants),
        uncertainty=1.0,
        possible_abilities=tuple(f"ability-{variant}" for variant in variants),
        possible_items=tuple(f"item-{variant}" for variant in variants),
        possible_moves=tuple(f"move-{variant}" for variant in variants),
        candidate_variants=tuple(
            {
                "variant_id": variant,
                "source_set_id": f"{variant}-source",
                "role": "fixture",
                "level": 80,
                "moves": [f"move-{variant}"],
                "ability": f"ability-{variant}",
                "item": f"item-{variant}",
            }
            for variant in variants
        ),
    )




class ExactStateLedgerTest(unittest.TestCase):
    """Exact-state belief layer (observation_compression_design.md): PP ledger, non-proc
    pruning, sleep/clause bookkeeping, turns-in-battle, Natural Cure / Early Bird / Shield
    Dust identification, Trick mutation freeze."""

    @staticmethod
    def engine_from(lines: list[str], *, simulator_revision: str | None = None) -> PublicBattleBeliefEngine:
        replay = parse_showdown_replay(["|player|p1|PokeZeroBot|1", "|player|p2|Rival|2", *lines], battle_id="b")
        engine = PublicBattleBeliefEngine(simulator_revision=simulator_revision)
        for event in replay.public_events:
            engine.ingest_event(event)
        return engine

    @staticmethod
    def opponent(engine: PublicBattleBeliefEngine, species: str) -> RevealedPokemonBelief:
        for belief in engine.snapshot().sides["p2"]:
            if belief.species == species:
                return belief
        raise AssertionError(f"no belief for {species}")

    def test_pp_ledger_charges_uses_pressure_and_called_moves(self) -> None:
        # Pressure doubles every foe-targeted charge; the called Ice Beam spends none of its own
        # PP. Whether its foe-targeting also deducts +1 extra PP from the caller depends on the
        # simulator revision: not at f76228a1 (Sleep Talk 1 total), yes at 24c80eef (upstream
        # #12220 / 9b5c760fc; Sleep Talk 2 total).
        for revision, sleep_talk_uses in ((APRIL_REVISION, 1), (DECEMBER_REVISION, 2)):
            with self.subTest(revision=revision):
                engine = self.engine_from(SLEEP_TALK_INTO_PRESSURE, simulator_revision=revision)
                uses = dict(self.opponent(engine, "Blissey").move_uses)
                self.assertEqual(uses.get("icebeam"), 4)
                # self-targeted moves are never pressured in gen3
                self.assertEqual(uses.get("rest"), 1)
                self.assertEqual(uses.get("sleeptalk"), sleep_talk_uses)

    def test_sleep_talk_move_line_charges_caller_only(self) -> None:
        engine = self.engine_from([
            "|switch|p1a: Snorlax|Snorlax, L80|500/500",
            "|switch|p2a: Arcanine|Arcanine, L80|400/400",
            "|turn|1",
            "|move|p2a: Arcanine|Rest|p2a: Arcanine",
            "|-status|p2a: Arcanine|slp|[from] move: Rest",
            "|turn|2",
            "|move|p2a: Arcanine|Sleep Talk|p2a: Arcanine",
            "|move|p2a: Arcanine|Flamethrower|p1a: Snorlax|[from]Sleep Talk",
        ])
        arcanine = self.opponent(engine, "Arcanine")
        uses = dict(arcanine.move_uses)
        self.assertEqual(uses.get("sleeptalk"), 1)
        self.assertEqual(uses.get("rest"), 1)
        self.assertNotIn("flamethrower", uses)  # the callee spends none of its own PP
        # Reveal and PP ledger are decoupled: Sleep Talk can only call the mon's OWN set members, so
        # the callee IS genuine set evidence and must be revealed — while charging it no PP (Fix 2).
        self.assertIn("Flamethrower", arcanine.revealed_moves)

    def test_focus_punch_preparation_reveals_without_charging(self) -> None:
        # Gen 3 prints `-singleturn|X|move: Focus Punch` at the start of the turn, before the |move| line a faint
        # can pre-empt: the move is public there (a reveal, no PP), and its |move| line, if any, pays once.
        prefix = [
            "|switch|p1a: Starmie|Starmie, L80|300/300",
            "|switch|p2a: Machamp|Machamp, L80|350/350",
            "|turn|1",
            "|-singleturn|p2a: Machamp|move: Focus Punch",
        ]
        machamp = self.opponent(self.engine_from(prefix), "Machamp")
        self.assertIn("Focus Punch", machamp.revealed_moves)
        self.assertNotIn("focuspunch", dict(machamp.move_uses))
        fainted = self.engine_from(prefix + ["|move|p1a: Starmie|Surf|p2a: Machamp", "|-damage|p2a: Machamp|0 fnt",
                                             "|faint|p2a: Machamp"])
        machamp = self.opponent(fainted, "Machamp")
        self.assertEqual(machamp.revealed_moves, ("Focus Punch",))
        self.assertNotIn("focuspunch", dict(machamp.move_uses))
        hit = self.engine_from(prefix + ["|move|p1a: Starmie|Surf|p2a: Machamp", "|-damage|p2a: Machamp|50/100",
                                         "|move|p2a: Machamp|Focus Punch|p1a: Starmie"])
        machamp = self.opponent(hit, "Machamp")
        self.assertEqual(machamp.revealed_moves, ("Focus Punch",))
        self.assertEqual(dict(machamp.move_uses).get("focuspunch"), 1)

    def test_sleep_counters_rest_flag_and_early_bird(self) -> None:
        engine = self.engine_from([
            "|switch|p1a: Snorlax|Snorlax, L80|500/500",
            "|switch|p2a: Dodrio|Dodrio, L80|300/300",
            "|turn|1",
            "|move|p2a: Dodrio|Rest|p2a: Dodrio",
            "|-status|p2a: Dodrio|slp|[from] move: Rest",
            "|turn|2",
            "|cant|p2a: Dodrio|slp",
            "|turn|3",
            "|-curestatus|p2a: Dodrio|slp|[msg]",
        ])
        dodrio = self.opponent(engine, "Dodrio")
        self.assertIsNone(dodrio.status)
        self.assertEqual(dodrio.revealed_ability, "Early Bird")

    def test_a_transformed_rest_wake_does_not_pin_early_bird(self) -> None:
        # A Transformed mon runs its target's ability (transformInto), so an Early Bird Rest wake is the copy's, not
        # its set's: a Ditto (Limber) pinned Early Bird has no candidate set. B2's public_abilities.reveal ignores the
        # same inferred claim while the mon is Transformed or borrowing.
        engine = self.engine_from([
            "|switch|p1a: Xatu|Xatu, L80|300/300",
            "|switch|p2a: Ditto|Ditto, L88|250/250",
            "|turn|1",
            "|move|p2a: Ditto|Transform|p1a: Xatu",
            "|-transform|p2a: Ditto|p1a: Xatu",
            "|turn|2",
            "|move|p2a: Ditto|Rest|p2a: Ditto",
            "|-status|p2a: Ditto|slp|[from] move: Rest",
            "|turn|3",
            "|cant|p2a: Ditto|slp",
            "|turn|4",
            "|-curestatus|p2a: Ditto|slp|[msg]",
        ])
        ditto = self.opponent(engine, "Ditto")
        self.assertTrue(ditto.transformed)
        self.assertIsNone(ditto.status)
        self.assertIsNone(ditto.revealed_ability)

    def test_heal_bell_cures_benched_ally_not_active_mon(self) -> None:
        # Heal Bell / Aromatherapy cure every team member; a benched ally serializes WITHOUT a
        # position letter (``|-curestatus|p2: Snorlax|par``). The cure must land on the benched
        # Snorlax, not the active Heal Bell user (Miltank), and must not false-pin an ability.
        engine = self.engine_from([
            "|switch|p1a: Zapdos|Zapdos, L77|300/300",
            "|switch|p2a: Snorlax|Snorlax, L80|500/500",
            "|turn|1",
            "|move|p1a: Zapdos|Thunder Wave|p2a: Snorlax",
            "|-status|p2a: Snorlax|par",
            "|turn|2",
            "|switch|p2a: Miltank|Miltank, L82|300/300",
            "|turn|3",
            "|move|p2a: Miltank|Heal Bell|p2a: Miltank",
            "|-activate|p2a: Miltank|move: Heal Bell",
            "|-curestatus|p2: Snorlax|par|[silent]",
        ])
        snorlax = self.opponent(engine, "Snorlax")
        miltank = self.opponent(engine, "Miltank")
        self.assertIsNone(snorlax.status)  # benched ally's paralysis is cleared
        self.assertIsNone(miltank.status)  # active user never had a status
        self.assertNotEqual(snorlax.revealed_ability, "Early Bird")  # no false Rest-wake pin

    @staticmethod
    def _encoded_status(belief: RevealedPokemonBelief) -> str:
        """Replicate the encoder's status selection (showdown.py): belief.status, else the
        condition-suffix fallback. This is exactly the categorical the opponent seat emits."""
        if belief.status is not None:
            return belief.status
        parts = str(belief.condition or "").split()
        return next((part for part in parts[1:] if part != "fnt"), "none")

    def test_aromatherapy_cureteam_clears_benched_living_member_tox(self) -> None:
        # gen3 Aromatherapy (inherits the gen4 mod) emits a SINGLE |-cureteam|SOURCE and NO
        # per-mon -curestatus. A tox'd mon sent to the bench, then healed by an ally's
        # Aromatherapy, must clear its status AND the condition-suffix the encoder falls back
        # to — otherwise the opponent seat keeps encoding status:tox for a healthy mon.
        engine = self.engine_from([
            "|switch|p1a: Swampert|Swampert, L84|300/300",
            "|switch|p2a: Vigoroth|Vigoroth, L84|301/301",
            "|turn|1",
            "|move|p1a: Swampert|Toxic|p2a: Vigoroth",
            "|-status|p2a: Vigoroth|tox",
            "|-damage|p2a: Vigoroth|283/301 tox|[from] psn",
            "|turn|2",
            "|switch|p2a: Blissey|Blissey, L82|300/300",
            "|turn|3",
            "|move|p2a: Blissey|Aromatherapy|p2a: Blissey",
            "|-cureteam|p2a: Blissey|[from] move: Aromatherapy",
        ])
        vigoroth = self.opponent(engine, "Vigoroth")
        self.assertIsNone(vigoroth.status)
        self.assertNotIn("tox", str(vigoroth.condition).split())
        self.assertEqual(self._encoded_status(vigoroth), "none")

    def test_aromatherapy_cureteam_cross_seat_p1_source(self) -> None:
        # Cross-seat: the same cure emitted for p1's team clears p1's benched member. The
        # belief engine tracks both sides, so both seats' opponent-views are covered.
        engine = self.engine_from([
            "|switch|p1a: Vigoroth|Vigoroth, L84|301/301",
            "|switch|p2a: Swampert|Swampert, L84|300/300",
            "|turn|1",
            "|move|p2a: Swampert|Toxic|p1a: Vigoroth",
            "|-status|p1a: Vigoroth|tox",
            "|-damage|p1a: Vigoroth|283/301 tox|[from] psn",
            "|turn|2",
            "|switch|p1a: Blissey|Blissey, L82|300/300",
            "|turn|3",
            "|move|p1a: Blissey|Aromatherapy|p1a: Blissey",
            "|-cureteam|p1a: Blissey|[from] move: Aromatherapy",
        ])
        vigoroth = next(b for b in engine.snapshot().sides["p1"] if b.species == "Vigoroth")
        self.assertIsNone(vigoroth.status)
        self.assertNotIn("tox", str(vigoroth.condition).split())

    def test_aromatherapy_cureteam_does_not_touch_opponent_or_healthy_members(self) -> None:
        # Blast radius: p2's Aromatherapy must not clear p1's genuinely-tox'd active mon, and
        # must leave an already-healthy own member byte-identical.
        engine = self.engine_from([
            "|switch|p1a: Swampert|Swampert, L84|300/300 tox",
            "|switch|p2a: Vigoroth|Vigoroth, L84|283/301 tox",
            "|turn|1",
            "|-status|p1a: Swampert|tox",
            "|switch|p2a: Blissey|Blissey, L82|300/300",
            "|turn|2",
            "|move|p2a: Blissey|Aromatherapy|p2a: Blissey",
            "|-cureteam|p2a: Blissey|[from] move: Aromatherapy",
        ])
        swampert = next(b for b in engine.snapshot().sides["p1"] if b.species == "Swampert")
        blissey = self.opponent(engine, "Blissey")
        # p1's tox'd mon is on the OTHER side — the cure must not reach it.
        self.assertEqual(swampert.status, "tox")
        self.assertEqual(self._encoded_status(swampert), "tox")
        # the healthy source is unchanged (no status, no suffix).
        self.assertIsNone(blissey.status)

    def test_chesto_rest_wake_clears_condition_status_suffix(self) -> None:
        # Chesto Berry cures the Rest sleep via -curestatus. The status clears, but the
        # condition string still read '523/523 slp' pre-fix, so the encoder's condition-suffix
        # fallback re-derived status:slp for a status-free mon (cross-seat divergence).
        engine = self.engine_from([
            "|switch|p1a: Swampert|Swampert, L84|300/300",
            "|switch|p2a: Snorlax|Snorlax, L82|200/523",
            "|turn|1",
            "|move|p2a: Snorlax|Rest|p2a: Snorlax",
            "|-status|p2a: Snorlax|slp|[from] move: Rest",
            "|-heal|p2a: Snorlax|523/523 slp|[silent]",
            "|-enditem|p2a: Snorlax|Chesto Berry|[eat]",
            "|-curestatus|p2a: Snorlax|slp|[msg]",
        ])
        snorlax = self.opponent(engine, "Snorlax")
        self.assertIsNone(snorlax.status)
        self.assertNotIn("slp", str(snorlax.condition).split())
        self.assertEqual(self._encoded_status(snorlax), "none")

    def test_natural_cure_switch_out_clears_suffix_and_stays_clear_on_reentry(self) -> None:
        # Public Natural Cure switch-out cure: |-curestatus|...|[from] ability: Natural Cure is
        # emitted BEFORE the |switch| (verified against the gen3 sim). The status clears but the
        # condition-suffix was retained, so the benched (alive) mon encoded status:tox until a
        # clean re-entry. The explicit ability tag must still pin Natural Cure.
        lines = [
            "|switch|p1a: Altaria|Altaria, L80|251/251",
            "|switch|p2a: Blissey|Blissey, L80|539/539",
            "|turn|1",
            "|move|p2a: Blissey|Toxic|p1a: Altaria",
            "|-status|p1a: Altaria|tox",
            "|-damage|p1a: Altaria|236/251 tox|[from] psn",
            "|turn|2",
            "|-curestatus|p1a: Altaria|tox|[from] ability: Natural Cure",
            "|switch|p1a: Swampert|Swampert, L80|291/291",
        ]
        engine = self.engine_from(lines)
        altaria = next(b for b in engine.snapshot().sides["p1"] if b.species == "Altaria")
        self.assertIsNone(altaria.status)
        self.assertNotIn("tox", str(altaria.condition).split())
        self.assertEqual(self._encoded_status(altaria), "none")
        self.assertEqual(altaria.revealed_ability, "Natural Cure")
        # Clean re-entry keeps it status-free.
        engine2 = self.engine_from(lines + [
            "|turn|3",
            "|switch|p1a: Altaria|Altaria, L80|236/251",
        ])
        altaria2 = next(b for b in engine2.snapshot().sides["p1"] if b.species == "Altaria")
        self.assertIsNone(altaria2.status)
        self.assertEqual(self._encoded_status(altaria2), "none")
        self.assertEqual(altaria2.revealed_ability, "Natural Cure")

    def test_silent_benched_heal_bell_cure_clears_condition_suffix(self) -> None:
        # Heal Bell's per-mon |-curestatus|p2: X|slp|[silent] on a BENCHED mon whose condition
        # carried a suffix from a pre-switch residual: status + suffix + switch-out ledger clear.
        engine = self.engine_from([
            "|switch|p1a: Swampert|Swampert, L84|300/300",
            "|switch|p2a: Aggron|Aggron, L80|280/280",
            "|turn|1",
            "|move|p1a: Swampert|Toxic|p2a: Aggron",
            "|-status|p2a: Aggron|tox",
            "|-damage|p2a: Aggron|263/280 tox|[from] psn",
            "|turn|2",
            "|switch|p2a: Miltank|Miltank, L82|300/300",
            "|move|p2a: Miltank|Heal Bell|p2a: Miltank",
            "|-activate|p2a: Miltank|move: Heal Bell",
            "|-curestatus|p2: Aggron|tox|[silent]",
        ])
        aggron = self.opponent(engine, "Aggron")
        self.assertIsNone(aggron.status)
        self.assertNotIn("tox", str(aggron.condition).split())
        self.assertEqual(self._encoded_status(aggron), "none")
        self.assertIsNone(aggron.status_on_exit)  # switch-out ledger retired

    def test_silent_benched_cure_clears_cosmetic_forme_mon(self) -> None:
        # gen3 randbats name a cosmetic forme by its BASE species: an Unown-Z serializes as
        # ``p2: Unown`` in the benched cure ident while the belief tracks the lettered forme
        # from the switch details. The species-resolution must reconcile the two, else the
        # cure spawns a phantom base entry and the real forme keeps its stale tox.
        engine = self.engine_from([
            "|switch|p1a: Armaldo|Armaldo, L80|300/300",
            "|switch|p2a: Unown|Unown-Z|258/258",
            "|turn|1",
            "|move|p1a: Armaldo|Toxic|p2a: Unown",
            "|-status|p2a: Unown|tox",
            "|-damage|p2a: Unown|242/258 tox|[from] psn",
            "|turn|2",
            "|switch|p2a: Chimecho|Chimecho, L89|260/260",
            "|move|p2a: Chimecho|Heal Bell|p2a: Chimecho",
            "|-activate|p2a: Chimecho|move: Heal Bell",
            "|-curestatus|p2: Unown|tox|[silent]",
        ])
        species = [b.species for b in engine.snapshot().sides["p2"]]
        self.assertIn("Unown-Z", species)
        self.assertNotIn("Unown", species)  # no phantom base-species entry
        unown = self.opponent(engine, "Unown-Z")
        self.assertIsNone(unown.status)
        self.assertNotIn("tox", str(unown.condition).split())
        self.assertEqual(self._encoded_status(unown), "none")

    def test_active_target_curestatus_still_resolves_to_active_mon(self) -> None:
        # Control: an active-target cure (position-lettered ident) keeps the unchanged shared path,
        # including the 1-turn Rest-wake Early Bird identification.
        engine = self.engine_from([
            "|switch|p1a: Snorlax|Snorlax, L80|500/500",
            "|switch|p2a: Dodrio|Dodrio, L80|300/300",
            "|turn|1",
            "|move|p2a: Dodrio|Rest|p2a: Dodrio",
            "|-status|p2a: Dodrio|slp|[from] move: Rest",
            "|turn|2",
            "|cant|p2a: Dodrio|slp",
            "|turn|3",
            "|-curestatus|p2a: Dodrio|slp|[msg]",
        ])
        dodrio = self.opponent(engine, "Dodrio")
        self.assertIsNone(dodrio.status)
        self.assertEqual(dodrio.revealed_ability, "Early Bird")

    def test_sleep_talk_skipped_turns_refunded_on_pivot(self) -> None:
        # April revision (f76228a1): gen3 refunds Sleep-Talk/Snore turns on switch-in
        # (`slp.onSwitchIn`: `time += skippedTime`) — those turns did not advance the wake timer
        # once the mon pivots. pokezero ticks `sleep_turns` on every `|cant|slp` (Sleep-Talk turns
        # included) and must subtract the skipped turns when the sleeper returns, so the count
        # matches the sim. The 24c80eef twin is SleepRefundAtDepartureTest.
        base = [
            "|switch|p1a: Vaporeon|Vaporeon, L80|400/400",
            "|switch|p2a: Snorlax|Snorlax, L80|500/500",
            "|turn|1",
            "|move|p2a: Snorlax|Rest|p2a: Snorlax",
            "|-status|p2a: Snorlax|slp|[from] move: Rest",
            "|upkeep",
            "|turn|2",
            "|cant|p2a: Snorlax|slp",
            "|move|p2a: Snorlax|Sleep Talk|p2a: Snorlax",
            "|move|p2a: Snorlax|Body Slam|p1a: Vaporeon|[from]Sleep Talk",
            "|upkeep",
            "|turn|3",
            "|cant|p2a: Snorlax|slp",
            "|move|p2a: Snorlax|Sleep Talk|p2a: Snorlax",
            "|move|p2a: Snorlax|Body Slam|p1a: Vaporeon|[from]Sleep Talk",
            "|upkeep",
            "|turn|4",
            "|switch|p2a: Gengar|Gengar, L80|300/300",  # sleeper pivots OUT
            "|upkeep",
            "|turn|5",
        ]
        # Two Sleep-Talk turns accrued: sleep_turns == 2, and both are skippedTime.
        before = self.opponent(self.engine_from(base, simulator_revision=APRIL_REVISION), "Snorlax")
        self.assertEqual(before.sleep_turns, 2)
        self.assertEqual(before.sleep_skipped_turns, 2)
        # On re-entry (still asleep) gen3 refunds the two skipped turns → true progress is 0.
        after = self.opponent(
            self.engine_from(
                base + ["|switch|p2a: Snorlax|Snorlax, L80|450/500 slp", "|upkeep", "|turn|6"],
                simulator_revision=APRIL_REVISION,
            ),
            "Snorlax",
        )
        self.assertEqual(after.sleep_turns, 0)
        self.assertEqual(after.sleep_skipped_turns, 0)

    def test_sleep_talk_skip_reset_by_a_plain_sleep_turn(self) -> None:
        # skippedTime only covers the TRAILING contiguous Sleep-Talk run: a plain sleep turn
        # (`|cant|slp` with no sleepUsable move) resets it to 0 in the sim, so a later pivot
        # refunds nothing for the earlier Sleep-Talk turn.
        engine = self.engine_from([
            "|switch|p1a: Vaporeon|Vaporeon, L80|400/400",
            "|switch|p2a: Snorlax|Snorlax, L80|500/500",
            "|turn|1",
            "|move|p2a: Snorlax|Rest|p2a: Snorlax",
            "|-status|p2a: Snorlax|slp|[from] move: Rest",
            "|upkeep",
            "|turn|2",
            "|cant|p2a: Snorlax|slp",
            "|move|p2a: Snorlax|Sleep Talk|p2a: Snorlax",
            "|move|p2a: Snorlax|Body Slam|p1a: Vaporeon|[from]Sleep Talk",
            "|upkeep",
            "|turn|3",
            "|cant|p2a: Snorlax|slp",  # plain sleep turn: no move follows → skip resets to 0
            "|upkeep",
            "|turn|4",
        ])
        snorlax = self.opponent(engine, "Snorlax")
        self.assertEqual(snorlax.sleep_turns, 2)
        self.assertEqual(snorlax.sleep_skipped_turns, 0)

    def test_shed_skin_activate_confirms_ability(self) -> None:
        # ``|-activate|<holder>|ability: Shed Skin`` is Shed Skin's ONLY public tell
        # (abilities.ts shedskin onResidual). It must confirm the ability on the
        # holder — and precisely: the paralyzing opponent is never tagged with it.
        engine = self.engine_from([
            "|switch|p1a: Jirachi|Jirachi, L84|300/300",
            "|switch|p2a: Dragonair|Dragonair, L84|280/280",
            "|turn|1",
            "|move|p1a: Jirachi|Thunder Wave|p2a: Dragonair",
            "|-status|p2a: Dragonair|par",
            "|turn|2",
            "|-activate|p2a: Dragonair|ability: Shed Skin",
            "|-curestatus|p2a: Dragonair|par|[msg]",
            "|upkeep",
        ])
        dragonair = self.opponent(engine, "Dragonair")
        self.assertEqual(dragonair.revealed_ability, "Shed Skin")
        jirachi = [b for b in engine.snapshot().sides["p1"] if b.species == "Jirachi"][0]
        self.assertNotEqual(jirachi.revealed_ability, "Shed Skin")

    def test_shed_skin_activate_does_not_overwrite_prior_ability_pin(self) -> None:
        # The -activate confirmation rides the same guarded path as the other tag
        # pins, so an authoritative earlier ``-ability`` reveal is never overwritten
        # (a mon has one ability; keep the first, protocol-named confirmation).
        engine = self.engine_from([
            "|switch|p2a: Dragonair|Dragonair, L84|280/280",
            "|-ability|p2a: Dragonair|Marvel Scale",
            "|turn|1",
            "|-activate|p2a: Dragonair|ability: Shed Skin",
            "|-curestatus|p2a: Dragonair|par|[msg]",
        ])
        dragonair = self.opponent(engine, "Dragonair")
        self.assertEqual(dragonair.revealed_ability, "Marvel Scale")

    def test_shed_skin_rest_wake_not_pinned_early_bird(self) -> None:
        # A Shed Skin carrier that Rests can proc its 33% cure on the first upkeep and
        # wake in exactly 1 turn — the same sleep-count as an Early Bird Rest wake.
        # It must be identified as Shed Skin, NOT false-pinned Early Bird (Fix C). The
        # -activate / -curestatus ordering mirrors a real gen3 capture (seed 90004).
        engine = self.engine_from([
            "|switch|p1a: Jirachi|Jirachi, L84|300/300",
            "|switch|p2a: Dragonair|Dragonair, L84|280/280",
            "|turn|1",
            "|move|p2a: Dragonair|Rest|p2a: Dragonair",
            "|-status|p2a: Dragonair|slp|[from] move: Rest",
            "|turn|2",
            "|cant|p2a: Dragonair|slp",
            "|-activate|p2a: Dragonair|ability: Shed Skin",
            "|-curestatus|p2a: Dragonair|slp|[msg]",
            "|upkeep",
        ])
        dragonair = self.opponent(engine, "Dragonair")
        self.assertIsNone(dragonair.status)
        self.assertEqual(dragonair.revealed_ability, "Shed Skin")
        self.assertNotEqual(dragonair.revealed_ability, "Early Bird")

    def test_genuine_early_bird_rest_wake_still_pins_without_shed_skin(self) -> None:
        # Guard direction check: an identical 1-turn Rest wake with NO Shed Skin
        # -activate this turn still pins Early Bird (the guard does not over-suppress).
        engine = self.engine_from([
            "|switch|p1a: Snorlax|Snorlax, L80|500/500",
            "|switch|p2a: Dodrio|Dodrio, L80|300/300",
            "|turn|1",
            "|move|p2a: Dodrio|Rest|p2a: Dodrio",
            "|-status|p2a: Dodrio|slp|[from] move: Rest",
            "|turn|2",
            "|cant|p2a: Dodrio|slp",
            "|-curestatus|p2a: Dodrio|slp|[msg]",
            "|upkeep",
        ])
        dodrio = self.opponent(engine, "Dodrio")
        self.assertEqual(dodrio.revealed_ability, "Early Bird")

    def test_sleep_clause_holder_is_live(self) -> None:
        engine = self.engine_from([
            "|switch|p1a: Breloom|Breloom, L80|300/300",
            "|switch|p2a: Blissey|Blissey, L80|600/600",
            "|turn|1",
            "|move|p1a: Breloom|Spore|p2a: Blissey",
            "|-status|p2a: Blissey|slp",
        ])
        from pokezero.belief import belief_key as _bk
        self.assertEqual(engine.sleep_clause_holders["p1"], _bk("p2", "Blissey"))
        engine2 = self.engine_from([
            "|switch|p1a: Breloom|Breloom, L80|300/300",
            "|switch|p2a: Blissey|Blissey, L80|600/600",
            "|turn|1",
            "|move|p1a: Breloom|Spore|p2a: Blissey",
            "|-status|p2a: Blissey|slp",
            "|turn|2",
            "|-curestatus|p2a: Blissey|slp|[msg]",
        ])
        self.assertIsNone(engine2.sleep_clause_holders["p1"])

    def test_non_proc_pruning_family(self) -> None:
        engine = self.engine_from([
            "|switch|p1a: Tyranitar|Tyranitar, L76|350/350",
            "|switch|p2a: Salamence|Salamence, L76|320/320",
            "|turn|1",
            "|move|p1a: Tyranitar|Rock Slide|p2a: Salamence",
            "|-damage|p2a: Salamence|60/320",
            "|move|p2a: Salamence|Toxic|p1a: Tyranitar",
            "|-status|p1a: Tyranitar|tox",
            "|upkeep",
        ])
        salamence = self.opponent(engine, "Salamence")
        # damaged end of turn, no Leftovers heal, ended at <=25% with no berry, healthy status
        self.assertIn("leftovers", salamence.ruled_out_items)
        self.assertIn("salacberry", salamence.ruled_out_items)
        self.assertNotIn("lumberry", salamence.ruled_out_items)
        # our own statused Tyranitar (p1 side) also gets Lum ruled out
        tyranitar = [b for b in engine.snapshot().sides["p1"] if b.species == "Tyranitar"][0]
        self.assertIn("lumberry", tyranitar.ruled_out_items)

    def test_leftovers_heal_blocks_pruning_and_reveal_registers(self) -> None:
        engine = self.engine_from([
            "|switch|p1a: Tyranitar|Tyranitar, L76|350/350",
            "|switch|p2a: Blissey|Blissey, L80|600/600",
            "|turn|1",
            "|move|p1a: Tyranitar|Rock Slide|p2a: Blissey",
            "|-damage|p2a: Blissey|400/600",
            "|-heal|p2a: Blissey|437/600|[from] item: Leftovers",
            "|upkeep",
        ])
        blissey = self.opponent(engine, "Blissey")
        self.assertNotIn("leftovers", blissey.ruled_out_items)
        self.assertEqual(blissey.revealed_item, "Leftovers")

    def test_turns_active_and_switch_reset(self) -> None:
        engine = self.engine_from([
            "|switch|p1a: Snorlax|Snorlax, L80|500/500",
            "|switch|p2a: Skarmory|Skarmory, L80|300/300",
            "|turn|1",
            "|turn|2",
            "|switch|p2a: Blissey|Blissey, L80|600/600",
            "|turn|3",
        ])
        skarmory = self.opponent(engine, "Skarmory")
        blissey = self.opponent(engine, "Blissey")
        self.assertEqual(skarmory.turns_active, 2)
        self.assertEqual(blissey.turns_active, 1)

    def test_natural_cure_detected_on_clean_reentry(self) -> None:
        engine = self.engine_from([
            "|switch|p1a: Breloom|Breloom, L80|300/300",
            "|switch|p2a: Starmie|Starmie, L80|280/280",
            "|turn|1",
            "|move|p1a: Breloom|Spore|p2a: Starmie",
            "|-status|p2a: Starmie|slp",
            "|turn|2",
            "|switch|p2a: Blissey|Blissey, L80|600/600",
            "|turn|3",
            "|switch|p2a: Starmie|Starmie, L80|280/280",
        ])
        starmie = self.opponent(engine, "Starmie")
        self.assertEqual(starmie.revealed_ability, "Natural Cure")
        self.assertIsNone(starmie.status)

    def test_natural_cure_not_claimed_after_heal_bell(self) -> None:
        engine = self.engine_from([
            "|switch|p1a: Breloom|Breloom, L80|300/300",
            "|switch|p2a: Starmie|Starmie, L80|280/280",
            "|turn|1",
            "|move|p1a: Breloom|Spore|p2a: Starmie",
            "|-status|p2a: Starmie|slp",
            "|turn|2",
            "|switch|p2a: Miltank|Miltank, L80|400/400",
            "|move|p2a: Miltank|Heal Bell|p2a: Miltank",
            "|turn|3",
            "|switch|p2a: Starmie|Starmie, L80|280/280",
        ])
        starmie = self.opponent(engine, "Starmie")
        self.assertIsNone(starmie.revealed_ability)

    def test_trick_mutation_freezes_non_proc_pruning(self) -> None:
        engine = self.engine_from([
            "|switch|p1a: Kecleon|Kecleon, L80|300/300",
            "|switch|p2a: Blissey|Blissey, L80|600/600",
            "|turn|1",
            "|move|p1a: Kecleon|Trick|p2a: Blissey",
            "|-activate|p1a: Kecleon|move: Trick|[of] p2a: Blissey",
            "|-item|p2a: Blissey|Choice Band|[from] move: Trick",
            "|move|p1a: Kecleon|Shadow Ball|p2a: Blissey",
            "|-damage|p2a: Blissey|400/600",
            "|upkeep",
        ])
        blissey = self.opponent(engine, "Blissey")
        self.assertTrue(blissey.item_mutated)
        self.assertEqual(blissey.revealed_item, "Choice Band")
        # pruning frozen post-mutation: no Leftovers rule-out despite a damaged, heal-free turn
        self.assertNotIn("leftovers", blissey.ruled_out_items)
        # A swap, not a removal: the mon HOLDS an item that is not the sampled
        # assignment. The -item line names the current item, so worlds can
        # substitute it (the Trick-swap current-item override).
        self.assertFalse(blissey.item_removed)
        self.assertFalse(blissey.to_overlay_payload()["item_removed"])
        self.assertEqual(blissey.current_public_item, "Choice Band")
        self.assertEqual(blissey.to_overlay_payload()["current_public_item"], "Choice Band")

    def test_knock_off_marks_removal_not_just_mutation(self) -> None:
        engine = self.engine_from([
            "|switch|p1a: Tyranitar|Tyranitar, L74|340/340",
            "|switch|p2a: Blissey|Blissey, L80|600/600",
            "|turn|1",
            "|move|p1a: Tyranitar|Knock Off|p2a: Blissey",
            "|-damage|p2a: Blissey|580/600",
            "|-enditem|p2a: Blissey|Leftovers|[from] move: Knock Off|[of] p1a: Tyranitar",
            "|upkeep",
        ])
        blissey = self.opponent(engine, "Blissey")
        self.assertTrue(blissey.item_mutated)
        # The removal distinction: current public item state is "holds nothing",
        # which a determinized world CAN express by clearing the sampled item.
        self.assertTrue(blissey.item_removed)
        # The -enditem line names the removed item: the original assignment stays known.
        self.assertEqual(blissey.revealed_item, "Leftovers")
        self.assertTrue(blissey.to_overlay_payload()["item_removed"])

    def test_trick_that_takes_without_giving_is_a_removal(self) -> None:
        # Trick against an itemless partner: the victim's item is taken and
        # nothing replaces it — same representable end state as Knock Off.
        engine = self.engine_from([
            "|switch|p1a: Kecleon|Kecleon, L80|300/300",
            "|switch|p2a: Blissey|Blissey, L80|600/600",
            "|turn|1",
            "|move|p1a: Kecleon|Trick|p2a: Blissey",
            "|-activate|p1a: Kecleon|move: Trick|[of] p2a: Blissey",
            "|-enditem|p2a: Blissey|Leftovers|[from] move: Trick",
            "|upkeep",
        ])
        blissey = self.opponent(engine, "Blissey")
        self.assertTrue(blissey.item_mutated)
        self.assertTrue(blissey.item_removed)
        self.assertIsNone(blissey.current_public_item)

    def test_trick_after_knock_off_clears_the_removal(self) -> None:
        # Once a later Trick hands the knocked-off mon an item again, it holds
        # something that is not the sampled assignment — with the current item
        # protocol-named (override-eligible). Defensive only: the real gen3
        # sim REFUSES to Trick with a knocked-off mon involved (gen<=4
        # itemKnockedOff gate; probed: |move|...|Trick||[still] + |-fail|).
        engine = self.engine_from([
            "|switch|p1a: Tyranitar|Tyranitar, L74|340/340",
            "|switch|p2a: Blissey|Blissey, L80|600/600",
            "|turn|1",
            "|move|p1a: Tyranitar|Knock Off|p2a: Blissey",
            "|-damage|p2a: Blissey|580/600",
            "|-enditem|p2a: Blissey|Leftovers|[from] move: Knock Off|[of] p1a: Tyranitar",
            "|upkeep",
            "|turn|2",
            "|switch|p1a: Kecleon|Kecleon, L80|300/300",
            "|turn|3",
            "|move|p1a: Kecleon|Trick|p2a: Blissey",
            "|-activate|p1a: Kecleon|move: Trick|[of] p2a: Blissey",
            "|-item|p2a: Blissey|Choice Band|[from] move: Trick",
            "|upkeep",
        ])
        blissey = self.opponent(engine, "Blissey")
        self.assertTrue(blissey.item_mutated)
        self.assertFalse(blissey.item_removed)
        self.assertEqual(blissey.current_public_item, "Choice Band")

    @staticmethod
    def self_side(engine: PublicBattleBeliefEngine, species: str) -> RevealedPokemonBelief:
        for belief in engine.snapshot().sides["p1"]:
            if belief.species == species:
                return belief
        raise AssertionError(f"no belief for {species}")

    def test_trick_full_swap_confirms_current_item_on_both_mons(self) -> None:
        # Verbatim gen3 protocol (live probe 2026-07-19): a both-items Trick
        # emits ONE -item line per mon, each naming the mon's CURRENT item —
        # the exchange is fully public on both halves.
        engine = self.engine_from([
            "|switch|p1a: Alakazam|Alakazam, L80|219/219",
            "|switch|p2a: Furret|Furret, L80|267/267",
            "|turn|1",
            "|move|p1a: Alakazam|Trick|p2a: Furret",
            "|-activate|p1a: Alakazam|move: Trick|[of] p2a: Furret",
            "|-item|p2a: Furret|Choice Band|[from] move: Trick",
            "|-item|p1a: Alakazam|Petaya Berry|[from] move: Trick",
            "|upkeep",
        ])
        furret = self.opponent(engine, "Furret")
        self.assertTrue(furret.item_mutated)
        self.assertFalse(furret.item_removed)
        self.assertEqual(furret.current_public_item, "Choice Band")
        alakazam = self.self_side(engine, "Alakazam")
        self.assertTrue(alakazam.item_mutated)
        self.assertFalse(alakazam.item_removed)
        self.assertEqual(alakazam.current_public_item, "Petaya Berry")

    def test_trick_give_half_silent_enditem_is_a_removal(self) -> None:
        # Verbatim: Trick into an itemless target — the giver's half is a
        # [silent] -enditem naming the item it handed away; the giver is now
        # publicly itemless.
        engine = self.engine_from([
            "|switch|p1a: Alakazam|Alakazam, L80|219/219",
            "|switch|p2a: Furret|Furret, L80|267/267",
            "|turn|1",
            "|move|p1a: Alakazam|Trick|p2a: Furret",
            "|-activate|p1a: Alakazam|move: Trick|[of] p2a: Furret",
            "|-item|p2a: Furret|Choice Band|[from] move: Trick",
            "|-enditem|p1a: Alakazam|Choice Band|[silent]|[from] move: Trick",
            "|upkeep",
        ])
        alakazam = self.self_side(engine, "Alakazam")
        self.assertTrue(alakazam.item_mutated)
        self.assertTrue(alakazam.item_removed)
        self.assertIsNone(alakazam.current_public_item)
        furret = self.opponent(engine, "Furret")
        self.assertEqual(furret.current_public_item, "Choice Band")

    def test_trick_take_half_silent_enditem_is_a_removal(self) -> None:
        # Verbatim: an item-taking Trick (itemless user) — the victim's half
        # is a [silent] -enditem; the victim is publicly itemless and the
        # taker's -item names its new current item.
        engine = self.engine_from([
            "|switch|p1a: Alakazam|Alakazam, L80|219/219",
            "|switch|p2a: Furret|Furret, L80|267/267",
            "|turn|1",
            "|move|p1a: Alakazam|Trick|p2a: Furret",
            "|-activate|p1a: Alakazam|move: Trick|[of] p2a: Furret",
            "|-enditem|p2a: Furret|Leftovers|[silent]|[from] move: Trick",
            "|-item|p1a: Alakazam|Leftovers|[from] move: Trick",
            "|upkeep",
        ])
        furret = self.opponent(engine, "Furret")
        self.assertTrue(furret.item_mutated)
        self.assertTrue(furret.item_removed)
        self.assertIsNone(furret.current_public_item)
        alakazam = self.self_side(engine, "Alakazam")
        self.assertEqual(alakazam.current_public_item, "Leftovers")

    def test_berry_eat_marks_removed_without_mutation(self) -> None:
        # Verbatim pinch-berry eat: the item is publicly GONE (worlds must not
        # hand it back), but it was the original assignment — no mutation, and
        # revealed_item keeps pinning variant matching.
        engine = self.engine_from([
            "|switch|p1a: Blissey|Blissey, L80|539/539",
            "|switch|p2a: Furret|Furret, L80|267/267",
            "|turn|1",
            "|move|p1a: Blissey|Seismic Toss|p2a: Furret",
            "|-damage|p2a: Furret|27/267",
            "|-enditem|p2a: Furret|Petaya Berry|[eat]",
            "|-boost|p2a: Furret|spa|1|[from] item: Petaya Berry",
            "|upkeep",
        ])
        furret = self.opponent(engine, "Furret")
        self.assertFalse(furret.item_mutated)
        self.assertTrue(furret.item_removed)
        self.assertIsNone(furret.current_public_item)
        self.assertEqual(furret.revealed_item, "Petaya Berry")
        payload = furret.to_overlay_payload()
        self.assertTrue(payload["item_removed"])
        self.assertIsNone(payload["current_public_item"])

    def test_chesto_rest_eat_marks_removed(self) -> None:
        # Verbatim Chesto-Rest consumption on the SELF side.
        engine = self.engine_from([
            "|switch|p1a: Snorlax|Snorlax, L80|387/387",
            "|switch|p2a: Blissey|Blissey, L80|539/539",
            "|turn|1",
            "|move|p2a: Blissey|Seismic Toss|p1a: Snorlax",
            "|-damage|p1a: Snorlax|307/387",
            "|move|p1a: Snorlax|Rest|p1a: Snorlax",
            "|-status|p1a: Snorlax|slp|[from] move: Rest",
            "|-heal|p1a: Snorlax|387/387 slp|[silent]",
            "|-enditem|p1a: Snorlax|Chesto Berry|[eat]",
            "|-curestatus|p1a: Snorlax|slp|[msg]",
            "|upkeep",
        ])
        snorlax = self.self_side(engine, "Snorlax")
        self.assertFalse(snorlax.item_mutated)
        self.assertTrue(snorlax.item_removed)
        self.assertEqual(snorlax.revealed_item, "Chesto Berry")

    def test_tricked_berry_eaten_becomes_a_removal(self) -> None:
        # The seed-7013 composition: Trick puts a Petaya on the mon (override
        # state), the mon later eats it at pinch — final public state is
        # itemless (removal wins; the override must not linger).
        engine = self.engine_from([
            "|switch|p1a: Alakazam|Alakazam, L80|219/219",
            "|switch|p2a: Furret|Furret, L80|267/267",
            "|turn|1",
            "|move|p1a: Alakazam|Trick|p2a: Furret",
            "|-activate|p1a: Alakazam|move: Trick|[of] p2a: Furret",
            "|-item|p2a: Furret|Petaya Berry|[from] move: Trick",
            "|-item|p1a: Alakazam|Leftovers|[from] move: Trick",
            "|upkeep",
            "|turn|2",
            "|move|p1a: Alakazam|Seismic Toss|p2a: Furret",
            "|-damage|p2a: Furret|27/267",
            "|-enditem|p2a: Furret|Petaya Berry|[eat]",
            "|-boost|p2a: Furret|spa|1|[from] item: Petaya Berry",
            "|upkeep",
        ])
        furret = self.opponent(engine, "Furret")
        self.assertTrue(furret.item_mutated)  # Trick history stands
        self.assertTrue(furret.item_removed)  # ... but it now holds nothing
        self.assertIsNone(furret.current_public_item)

    def test_trick_then_knock_off_removal_wins(self) -> None:
        # Verbatim composition: the Tricked item is knocked off — removal ends
        # the override.
        engine = self.engine_from([
            "|switch|p1a: Alakazam|Alakazam, L80|219/219",
            "|switch|p2a: Furret|Furret, L80|267/267",
            "|turn|1",
            "|move|p1a: Alakazam|Trick|p2a: Furret",
            "|-activate|p1a: Alakazam|move: Trick|[of] p2a: Furret",
            "|-item|p2a: Furret|Choice Band|[from] move: Trick",
            "|-item|p1a: Alakazam|Petaya Berry|[from] move: Trick",
            "|upkeep",
            "|turn|2",
            "|move|p1a: Alakazam|Knock Off|p2a: Furret",
            "|-damage|p2a: Furret|243/267",
            "|-enditem|p2a: Furret|Choice Band|[from] move: Knock Off|[of] p1a: Alakazam",
            "|upkeep",
        ])
        furret = self.opponent(engine, "Furret")
        self.assertTrue(furret.item_mutated)
        self.assertTrue(furret.item_removed)
        self.assertIsNone(furret.current_public_item)
        # The self half of the original exchange is untouched by the Knock Off.
        alakazam = self.self_side(engine, "Alakazam")
        self.assertEqual(alakazam.current_public_item, "Petaya Berry")

    def test_unexpected_enditem_move_source_fails_closed(self) -> None:
        # Hardening (PR #741 review): a pool change to Thief/Covet must not be
        # silently treated as a plain reveal (worlds would hand the stolen
        # item back). Unaudited -enditem move sources mark the mutation with
        # no removal and no confirmed current item -> construction blocks.
        engine = self.engine_from([
            "|switch|p1a: Sneasel|Sneasel, L80|250/250",
            "|switch|p2a: Blissey|Blissey, L80|539/539",
            "|turn|1",
            "|move|p1a: Sneasel|Covet|p2a: Blissey",
            "|-damage|p2a: Blissey|500/539",
            "|-enditem|p2a: Blissey|Leftovers|[from] move: Covet|[of] p1a: Sneasel",
            "|upkeep",
        ])
        blissey = self.opponent(engine, "Blissey")
        self.assertTrue(blissey.item_mutated)
        self.assertFalse(blissey.item_removed)
        self.assertIsNone(blissey.current_public_item)

    def test_unexpected_item_move_source_fails_closed(self) -> None:
        # The receiving half of an unaudited item-moving move (the Covet/Thief
        # stealer's -item line): mutation with NO confirmed current item.
        engine = self.engine_from([
            "|switch|p1a: Sneasel|Sneasel, L80|250/250",
            "|switch|p2a: Blissey|Blissey, L80|539/539",
            "|turn|1",
            "|move|p2a: Blissey|Thief|p1a: Sneasel",
            "|-damage|p1a: Sneasel|220/250",
            "|-item|p2a: Blissey|Quick Claw|[from] move: Thief|[of] p1a: Sneasel",
            "|upkeep",
        ])
        blissey = self.opponent(engine, "Blissey")
        self.assertTrue(blissey.item_mutated)
        self.assertFalse(blissey.item_removed)
        self.assertIsNone(blissey.current_public_item)

    def test_mudshot_shield_dust_identification_requires_clean_hit(self) -> None:
        class DustSource(FakeSetSource):
            def summarize(self, *, format_id, species, revealed_moves, **kwargs):
                summary = super().summarize(format_id=format_id, species=species, revealed_moves=revealed_moves)
                return CandidateSetSummary(
                    species=species,
                    candidate_count=summary.candidate_count,
                    uncertainty=summary.uncertainty,
                    possible_abilities=("Shield Dust", "Swarm") if species == "Dustox" else ("Natural Cure",),
                )

        lines = [
            "|switch|p1a: Swampert|Swampert, L78|340/340",
            "|switch|p2a: Dustox|Dustox, L84|280/280",
            "|turn|1",
            "|move|p1a: Swampert|Mud Shot|p2a: Dustox",
            "|-damage|p2a: Dustox|200/280",
            "|upkeep",
        ]
        replay = parse_showdown_replay(["|player|p1|PokeZeroBot|1", "|player|p2|Rival|2", *lines], battle_id="b")
        engine = PublicBattleBeliefEngine(format_id="gen3randombattle", set_source=DustSource())
        for event in replay.public_events:
            engine.ingest_event(event)
        dustox = self.opponent(engine, "Dustox")
        self.assertEqual(dustox.revealed_ability, "Shield Dust")
        # and the drop firing cancels the inference
        lines_dropped = lines[:-1] + ["|-unboost|p2a: Dustox|spe|1", "|upkeep"]
        replay2 = parse_showdown_replay(["|player|p1|PokeZeroBot|1", "|player|p2|Rival|2", *lines_dropped], battle_id="b")
        engine2 = PublicBattleBeliefEngine(format_id="gen3randombattle", set_source=DustSource())
        for event in replay2.public_events:
            engine2.ingest_event(event)
        self.assertIsNone(self.opponent(engine2, "Dustox").revealed_ability)


    def test_residual_chip_does_not_manufacture_leftovers_evidence(self) -> None:
        # Review finding: gen3 runs the Leftovers slot before status chip. A full-HP mon that
        # gets toxic'd and only chips during residuals gave Leftovers no chance to fire.
        engine = self.engine_from([
            "|switch|p1a: Blissey|Blissey, L80|600/600",
            "|switch|p2a: Lugia|Lugia, L70|400/400",
            "|turn|1",
            "|move|p1a: Blissey|Toxic|p2a: Lugia",
            "|-status|p2a: Lugia|tox",
            "|-damage|p2a: Lugia|375/400 tox|[from] psn",
            "|upkeep",
        ])
        lugia = self.opponent(engine, "Lugia")
        self.assertNotIn("leftovers", lugia.ruled_out_items)
        # but Lum is still correctly ruled out (status stuck)
        self.assertIn("lumberry", lugia.ruled_out_items)

    def test_residual_pinch_crossing_keeps_berry_and_monotone_candidates(self) -> None:
        # Report item #8 (seed 3): a pinch-berry holder that first falls to <=25% ONLY from an
        # end-of-turn residual (Toxic) had no gen3 berry-activation opportunity at that boundary,
        # so Petaya/Salac/Liechi must NOT be ruled out. Before the fix the residual crossing pruned
        # the pinch variants, leaving no compatible set and forcing a full-pool fallback that made
        # the candidate count jump 1 -> 2 (a monotonicity break / false uncertainty inflation).
        class PinchSetSource:
            # Two Ludicolo variants (same moves): a Petaya-Berry set and a Leftovers set.
            _POOL = (
                {"item": "Petaya Berry", "item_id": "petayaberry"},
                {"item": "Leftovers", "item_id": "leftovers"},
            )

            def summarize(self, *, format_id, species, revealed_moves,
                          revealed_ability=None, revealed_item=None,
                          ruled_out_abilities=(), ruled_out_items=()):
                ruled = {i.lower().replace(" ", "") for i in ruled_out_items}
                compatible = [v for v in self._POOL if v["item_id"] not in ruled]
                inconsistent = not compatible
                variants = compatible or list(self._POOL)  # full-pool fallback
                return CandidateSetSummary(
                    species=species,
                    candidate_count=len(variants),
                    uncertainty=1.0 if inconsistent else len(variants) / len(self._POOL),
                    possible_items=tuple(v["item"] for v in variants),
                    inconsistent=inconsistent,
                )

        lines = [
            "|switch|p1a: Blissey|Blissey, L80|600/600",
            # Ludicolo switches in already poisoned, above the pinch threshold (93/272 = 34.2%).
            "|switch|p2a: Ludicolo|Ludicolo, L78|93/272 tox",
            "|turn|1",
            # End-of-turn residual Toxic chip crosses the threshold (42/272 = 15.4%).
            "|-damage|p2a: Ludicolo|42/272 tox|[from] psn",
            "|upkeep",
        ]
        replay = parse_showdown_replay(
            ["|player|p1|PokeZeroBot|1", "|player|p2|Rival|2", *lines], battle_id="b"
        )
        engine = PublicBattleBeliefEngine(set_source=PinchSetSource())
        for event in replay.public_events:
            engine.ingest_event(event)
        ludicolo = self.opponent(engine, "Ludicolo")
        # residual-only crossing: the pinch variants survive the sweep
        self.assertNotIn("petayaberry", ludicolo.ruled_out_items)
        self.assertNotIn("salacberry", ludicolo.ruled_out_items)
        self.assertNotIn("liechiberry", ludicolo.ruled_out_items)
        # Leftovers/Lum rule-outs are unaffected (correct, independent mechanics)
        self.assertIn("leftovers", ludicolo.ruled_out_items)
        self.assertIn("lumberry", ludicolo.ruled_out_items)
        # candidate stays at the single compatible (Petaya) set — monotone, no full-pool jump to 2
        self.assertEqual(ludicolo.candidate_set_count, 1)
        self.assertEqual(ludicolo.possible_items, ("Petaya Berry",))

    def test_action_phase_pinch_non_proc_still_prunes(self) -> None:
        # Guard against under-pruning: a mon HIT to <=25% during the action phase that does not
        # eat its berry still rules the pinch variants out (the berry had its chance to fire).
        engine = self.engine_from([
            "|switch|p1a: Tyranitar|Tyranitar, L76|350/350",
            "|switch|p2a: Salamence|Salamence, L76|320/320",
            "|turn|1",
            "|move|p1a: Tyranitar|Rock Slide|p2a: Salamence",
            "|-damage|p2a: Salamence|60/320",
            "|upkeep",
        ])
        salamence = self.opponent(engine, "Salamence")
        self.assertIn("salacberry", salamence.ruled_out_items)
        self.assertIn("petayaberry", salamence.ruled_out_items)
        self.assertIn("liechiberry", salamence.ruled_out_items)

    def test_a_wish_heal_over_the_threshold_keeps_the_pinch_berries(self) -> None:
        # INVERTED 2026-08-04, against the engine. This test previously asserted the opposite --
        # that a Wish landing heal must not "mask" an action-phase pinch non-proc -- on the premise
        # that a mon hit to <=25% during the action phase "had its chance to fire". That premise is
        # false in gen3, and it was the defect: `data/mods/gen3/items.ts` gives all three pinch
        # berries `onUpdate: undefined, // no inherit` plus
        # `onResidualOrder: 10, onResidualSubOrder: 4` and
        # `onResidual(pokemon) { if (pokemon.hp <= pokemon.maxhp / 4) pokemon.eatItem(); }`.
        #
        # So the berry has NO action-phase activation at all; it is offered once, at the residual
        # item slot, and it tests the HP it sees THERE. Wish resolves at residual order 7
        # (`data/mods/gen4/moves.ts`, which gen3 inherits), i.e. BEFORE that slot -- so by the time
        # the berry is offered this Salamence is at 220/320 = 69%, the berry legitimately does not
        # fire, and its silence is not evidence of absence.
        #
        # Found live by the V1 coherence sweep, which caught this rule eliminating the TRUE item on
        # mixed-item species (Zangoose/salacberry, Scyther/liechiberry) and pinning the belief to a
        # single wrong variant.
        engine = self.engine_from([
            "|switch|p1a: Tyranitar|Tyranitar, L76|350/350",
            "|switch|p2a: Salamence|Salamence, L76|320/320",
            "|turn|1",
            "|move|p1a: Tyranitar|Rock Slide|p2a: Salamence",
            "|-damage|p2a: Salamence|60/320",                     # action phase to ~19%
            "|-heal|p2a: Salamence|220/320|[from] move: Wish",    # residual order 7, BEFORE 10/4
            "|upkeep",
        ])
        salamence = self.opponent(engine, "Salamence")
        self.assertNotIn("salacberry", salamence.ruled_out_items)
        self.assertNotIn("petayaberry", salamence.ruled_out_items)
        self.assertNotIn("liechiberry", salamence.ruled_out_items)

    def test_wish_landing_heal_after_residual_only_crossing_keeps_the_berry(self) -> None:
        # Companion to #769 (test_residual_pinch_crossing_keeps_berry_...): a residual-ONLY <=25%
        # crossing (Toxic, already tagged) leaves the pinch variants un-pruned, and a Wish heal
        # landing in the SAME residual phase must not change that — the Wish tag keeps the residual
        # heal off the action-phase snapshot too. Uses the two-Ludicolo Petaya/Leftovers pool.
        class PinchSetSource:
            _POOL = (
                {"item": "Petaya Berry", "item_id": "petayaberry"},
                {"item": "Leftovers", "item_id": "leftovers"},
            )

            def summarize(self, *, format_id, species, revealed_moves,
                          revealed_ability=None, revealed_item=None,
                          ruled_out_abilities=(), ruled_out_items=()):
                ruled = {i.lower().replace(" ", "") for i in ruled_out_items}
                compatible = [v for v in self._POOL if v["item_id"] not in ruled]
                inconsistent = not compatible
                variants = compatible or list(self._POOL)
                return CandidateSetSummary(
                    species=species,
                    candidate_count=len(variants),
                    uncertainty=1.0 if inconsistent else len(variants) / len(self._POOL),
                    possible_items=tuple(v["item"] for v in variants),
                    inconsistent=inconsistent,
                )

        replay = parse_showdown_replay(
            ["|player|p1|PokeZeroBot|1", "|player|p2|Rival|2",
             "|switch|p1a: Blissey|Blissey, L80|600/600",
             "|switch|p2a: Ludicolo|Ludicolo, L78|93/272 tox",
             "|turn|1",
             "|-damage|p2a: Ludicolo|42/272 tox|[from] psn",       # residual-only crossing to 15%
             "|-heal|p2a: Ludicolo|178/272 tox|[from] move: Wish", # residual Wish heal (same phase)
             "|upkeep"],
            battle_id="b",
        )
        engine = PublicBattleBeliefEngine(set_source=PinchSetSource())
        for event in replay.public_events:
            engine.ingest_event(event)
        ludicolo = self.opponent(engine, "Ludicolo")
        self.assertNotIn("petayaberry", ludicolo.ruled_out_items)
        self.assertNotIn("salacberry", ludicolo.ruled_out_items)
        self.assertNotIn("liechiberry", ludicolo.ruled_out_items)

    def test_spikes_chip_counts_as_action_phase_for_leftovers(self) -> None:
        engine = self.engine_from([
            "|switch|p1a: Skarmory|Skarmory, L80|300/300",
            "|switch|p2a: Blissey|Blissey, L80|600/600",
            "|turn|1",
            "|move|p1a: Skarmory|Spikes|p2a: Blissey",
            "|-sidestart|p2: Rival|Spikes",
            "|turn|2",
            "|switch|p2a: Starmie|Starmie, L80|280/280",
            "|-damage|p2a: Starmie|245/280|[from] Spikes",
            "|upkeep",
        ])
        starmie = self.opponent(engine, "Starmie")
        self.assertIn("leftovers", starmie.ruled_out_items)

    def test_solar_beam_release_charges_once(self) -> None:
        engine = self.engine_from([
            "|switch|p1a: Snorlax|Snorlax, L80|500/500",
            "|switch|p2a: Venusaur|Venusaur, L80|360/360",
            "|turn|1",
            "|move|p2a: Venusaur|Solar Beam||[still]",
            "|-prepare|p2a: Venusaur|Solar Beam",
            "|turn|2",
            "|move|p2a: Venusaur|Solar Beam|p1a: Snorlax|[from] lockedmove",
            "|-damage|p1a: Snorlax|300/500",
        ])
        venusaur = self.opponent(engine, "Venusaur")
        self.assertEqual(dict(venusaur.move_uses).get("solarbeam"), 1)

    def test_sethp_updates_condition_for_pinch_sweep(self) -> None:
        engine = self.engine_from([
            "|switch|p1a: Misdreavus|Misdreavus, L80|280/280",
            "|switch|p2a: Snorlax|Snorlax, L80|500/500",
            "|turn|1",
            "|move|p1a: Misdreavus|Pain Split|p2a: Snorlax",
            "|-sethp|p2a: Snorlax|180/500|[from] move: Pain Split|[silent]",
            "|-sethp|p1a: Misdreavus|230/280|[from] move: Pain Split",
            "|upkeep",
        ])
        snorlax = self.opponent(engine, "Snorlax")
        self.assertEqual(snorlax.condition, "180/500")

    def test_mudshot_ko_never_claims_shield_dust(self) -> None:
        lines = [
            "|switch|p1a: Swampert|Swampert, L78|340/340",
            "|switch|p2a: Dustox|Dustox, L84|20/280",
            "|turn|1",
            "|move|p1a: Swampert|Mud Shot|p2a: Dustox",
            "|-damage|p2a: Dustox|0 fnt",
            "|faint|p2a: Dustox",
            "|upkeep",
        ]
        replay = parse_showdown_replay(["|player|p1|PokeZeroBot|1", "|player|p2|Rival|2", *lines], battle_id="b")
        engine = PublicBattleBeliefEngine()
        for event in replay.public_events:
            engine.ingest_event(event)
        dustox = self.opponent(engine, "Dustox")
        self.assertIsNone(dustox.revealed_ability)


class AbsorbAbilityAttributionTest(unittest.TestCase):
    """Ability-evidence attribution for the absorb-class protocol shapes.

    Every protocol line here (except the synthetic conflict case) is VERBATIM
    from the live gen3customgame captures of the absorb audit (2026-07-19,
    probe3_showdown_capture.out): Showdown's heal convention makes ``[of]``
    the MOVE SOURCE (sim/battle.ts:2311), so the pre-fix ``[of]``-is-holder
    read pinned the absorb ability on the ATTACKER and destroyed its
    previously confirmed ability.
    """

    @staticmethod
    def engine_from(lines: list[str], set_source=None) -> PublicBattleBeliefEngine:
        replay = parse_showdown_replay(
            ["|player|p1|PokeZeroBot|1", "|player|p2|Rival|2", *lines], battle_id="b"
        )
        engine = PublicBattleBeliefEngine(
            format_id="gen3randombattle" if set_source is not None else None,
            set_source=set_source,
        )
        for event in replay.public_events:
            engine.ingest_event(event)
        return engine

    @staticmethod
    def belief(engine: PublicBattleBeliefEngine, slot: str, species: str):
        for belief in engine.snapshot().sides[slot]:
            if belief.species == species:
                return belief
        raise AssertionError(f"no belief for {slot} {species}")

    _VOLTABSORB_HEAL_LINES = [
        "|switch|p1a: Zapdos|Zapdos, L80|275/275",
        "|switch|p2a: Lanturn|Lanturn, L80, F|331/331",
        "|-ability|p1a: Zapdos|Pressure|[silent]",
        "|turn|1",
        "|move|p1a: Zapdos|Thunderbolt|p2a: Lanturn",
        "|-heal|p2a: Lanturn|331/331|[from] ability: Volt Absorb|[of] p1a: Zapdos",
        "|turn|2",
    ]

    def test_absorb_heal_pins_the_healed_mon_and_preserves_the_attacker(self) -> None:
        engine = self.engine_from(self._VOLTABSORB_HEAL_LINES)
        lanturn = self.belief(engine, "p2", "Lanturn")
        zapdos = self.belief(engine, "p1", "Zapdos")
        # The healed mon is the ability holder — never the ``[of]`` attacker.
        self.assertEqual(lanturn.revealed_ability, "Volt Absorb")
        # Zapdos's protocol-confirmed Pressure survives (the live-captured bug
        # overwrote it with Volt Absorb).
        self.assertEqual(zapdos.revealed_ability, "Pressure")
        self.assertFalse(
            [e for e in zapdos.evidence if "Volt Absorb" in (e.detail or "")],
            "no Volt Absorb evidence may attach to the attacker",
        )

    def test_immune_pins_the_holder(self) -> None:
        engine = self.engine_from([
            "|switch|p1a: Zapdos|Zapdos, L80|275/275",
            "|switch|p2a: Lanturn|Lanturn, L80, F|331/331",
            "|-ability|p1a: Zapdos|Pressure|[silent]",
            "|turn|1",
            "|move|p1a: Zapdos|Thunderbolt|p2a: Lanturn",
            "|-immune|p2a: Lanturn|[from] ability: Volt Absorb",
            "|turn|2",
        ])
        self.assertEqual(self.belief(engine, "p2", "Lanturn").revealed_ability, "Volt Absorb")
        self.assertEqual(self.belief(engine, "p1", "Zapdos").revealed_ability, "Pressure")

    def test_flashfire_start_pins_the_holder(self) -> None:
        engine = self.engine_from([
            "|switch|p1a: Charizard|Charizard, L80, F|256/256",
            "|switch|p2a: Houndoom|Houndoom, L80, M|251/251",
            "|turn|1",
            "|move|p1a: Charizard|Flamethrower|p2a: Houndoom",
            "|-start|p2a: Houndoom|ability: Flash Fire",
            "|turn|2",
        ])
        self.assertEqual(self.belief(engine, "p2", "Houndoom").revealed_ability, "Flash Fire")
        self.assertIsNone(self.belief(engine, "p1", "Charizard").revealed_ability)

    def test_waterabsorb_heal_shape(self) -> None:
        engine = self.engine_from([
            "|switch|p1a: Suicune|Suicune, L80|291/291",
            "|switch|p2a: Quagsire|Quagsire, L80, F|283/283",
            "|-ability|p1a: Suicune|Pressure|[silent]",
            "|turn|1",
            "|move|p1a: Suicune|Surf|p2a: Quagsire",
            "|-heal|p2a: Quagsire|283/283|[from] ability: Water Absorb|[of] p1a: Suicune",
            "|turn|2",
        ])
        self.assertEqual(self.belief(engine, "p2", "Quagsire").revealed_ability, "Water Absorb")
        self.assertEqual(self.belief(engine, "p1", "Suicune").revealed_ability, "Pressure")

    def test_conflicting_ability_claim_keeps_earlier_confirmation_and_flags(self) -> None:
        # Synthetic conflict shape (the attribution fix removes the captured
        # route to it): a later raw-line claim of a DIFFERENT ability for a mon
        # with a protocol-confirmed one must not overwrite — keep the earlier
        # confirmation, append a conflict flag.
        engine = self.engine_from([
            "|switch|p1a: Zapdos|Zapdos, L80|275/275",
            "|switch|p2a: Lanturn|Lanturn, L80, F|331/331",
            "|-ability|p1a: Zapdos|Pressure|[silent]",
            "|turn|1",
            "|-heal|p1a: Zapdos|275/275|[from] ability: Volt Absorb",
            "|turn|2",
        ])
        zapdos = self.belief(engine, "p1", "Zapdos")
        self.assertEqual(zapdos.revealed_ability, "Pressure")
        conflicts = [e for e in zapdos.evidence if e.kind == "conflicting-ability-evidence"]
        self.assertEqual(len(conflicts), 1)
        self.assertIn("Volt Absorb", conflicts[0].detail)

    def test_pins_flow_into_candidate_summaries_without_off_script_degradation(self) -> None:
        # Regression for the live bug's blast radius: the mis-pinned attacker
        # went off-script (zero surviving variants -> full pool, uncertainty
        # 1.0). With the real randbats universe, the heal must leave BOTH mons
        # on-script: Lanturn pinned to its absorb set, Zapdos still Pressure.
        import os
        from pathlib import Path
        root = Path(
            os.environ.get("POKEZERO_SHOWDOWN_ROOT")
            or showdown_root_str()
        )
        if not (root / "data" / "random-battles" / "gen3" / "sets.json").exists():
            self.skipTest("requires a local Showdown checkout with gen3 randbats sets")
        from pokezero.randbat import Gen3RandbatSource

        source = Gen3RandbatSource.from_showdown_root(root)
        engine = self.engine_from(self._VOLTABSORB_HEAL_LINES, set_source=source)
        lanturn = self.belief(engine, "p2", "Lanturn")
        zapdos = self.belief(engine, "p1", "Zapdos")
        self.assertEqual(lanturn.possible_abilities, ("Volt Absorb",))
        self.assertEqual(zapdos.possible_abilities, ("Pressure",))
        self.assertGreater(lanturn.candidate_set_count, 0)
        self.assertTrue(
            all(v.get("ability") == "Volt Absorb" for v in lanturn.candidate_variants)
        )
        # Pre-fix, Zapdos's revealed ability became Volt Absorb -> zero surviving variants ->
        # off-script fallback (inconsistent=True, uncertainty forced to 1.0). The attribution fix
        # keeps Zapdos on Pressure; assert on the off-script signal directly rather than on
        # uncertainty. (Under the corrected universe every real Zapdos set carries Thunderbolt —
        # Electric IS a STAB-enforced type — so revealing it is legitimately uninformative and
        # uncertainty is 1.0 WITHOUT being off-script; the removed spurious no-Thunderbolt variant
        # is exactly the over-pruning this branch fixes.)
        self.assertGreater(zapdos.candidate_set_count, 0)
        summary = source.summarize(
            format_id="gen3randombattle",
            species="Zapdos",
            revealed_moves=zapdos.revealed_moves,
            revealed_ability=zapdos.revealed_ability,
            revealed_item=zapdos.revealed_item,
            ruled_out_abilities=zapdos.ruled_out_abilities,
        )
        self.assertFalse(summary.inconsistent)


def _sleep_lines(*middle: str) -> list[str]:
    return [
        "|switch|p1a: Vaporeon|Vaporeon, L80|400/400",
        "|switch|p2a: Snorlax|Snorlax, L80|500/500",
        "|turn|1",
        *middle,
    ]


_REST = ["|move|p2a: Snorlax|Rest|p2a: Snorlax", "|-status|p2a: Snorlax|slp|[from] move: Rest", "|upkeep", "|turn|2"]
_TALK = [
    "|cant|p2a: Snorlax|slp",
    "|move|p2a: Snorlax|Sleep Talk|p2a: Snorlax",
    "|move|p2a: Snorlax|Body Slam|p1a: Vaporeon|[from]Sleep Talk",
]
_PLAIN = ["|cant|p2a: Snorlax|slp"]
_OUT = ["|switch|p2a: Gengar|Gengar, L80|300/300"]
_DRAG = ["|move|p1a: Vaporeon|Roar|p2a: Snorlax", "|drag|p2a: Gengar|Gengar, L80|300/300"]
_BACK = ["|switch|p2a: Snorlax|Snorlax, L80|450/500 slp"]


class SleepRefundAtDepartureTest(unittest.TestCase):
    """The skippedTime refund is revision-timed (data/mods/gen3/conditions.ts:20-23): f76228a1
    refunds at the sleeper's next switch-in, 24c80eef as a living sleeper departs. Expected values
    are the simulator's timer by hand: Rest sets time 3, induced sleep draws time 2-5, each attempt
    takes 1 (2 under Early Bird) and a Sleep Talk/Snore attempt adds 1 to skippedTime, which the
    refund adds back to time. sleep_turns counts ATTEMPTS net of refunded attempts."""

    def engine(self, lines: list[str], revision: str | None) -> PublicBattleBeliefEngine:
        return ExactStateLedgerTest.engine_from(lines, simulator_revision=revision)

    def snorlax(self, lines: list[str], revision: str | None) -> tuple[int, int]:
        belief = ExactStateLedgerTest.opponent(self.engine(lines, revision), "Snorlax")
        return belief.sleep_turns, belief.sleep_skipped_turns

    def test_rest_bench_before_return_and_after_return(self) -> None:
        # Rest: time 3; two Sleep Talk attempts: time 1, skippedTime 2. 24c80eef refunds on the
        # switch-out (time 3 on the bench, skippedTime 0): 0 net attempts. f76228a1 keeps both
        # stored until the switch-in. After the return both are time 3, 0 net attempts.
        bench = _sleep_lines(*_REST, *_TALK, "|upkeep", "|turn|3", *_TALK, "|upkeep", "|turn|4", *_OUT)
        self.assertEqual(self.snorlax(bench, DECEMBER_REVISION), (0, 0))
        self.assertEqual(self.snorlax(bench, APRIL_REVISION), (2, 2))
        back = bench + ["|upkeep", "|turn|5", *_BACK]
        for revision in (APRIL_REVISION, DECEMBER_REVISION):
            with self.subTest(revision=revision):
                self.assertEqual(self.snorlax(back, revision), (0, 0))
                # The next attempt on return counts from there: time 2.
                self.assertEqual(self.snorlax(back + ["|cant|p2a: Snorlax|slp", "|upkeep"], revision), (1, 0))

    def test_induced_sleep_drag_out_refunds_at_departure(self) -> None:
        # Induced sleep, a plain attempt (skippedTime 0), then a Sleep Talk attempt (skippedTime 1),
        # then Roar drags it out: 24c80eef refunds 1 on the drag (SwitchOut runs for a drag).
        lines = _sleep_lines(
            "|move|p1a: Vaporeon|Hypnosis|p2a: Snorlax",
            "|-status|p2a: Snorlax|slp",
            "|upkeep",
            "|turn|2",
            *_PLAIN,
            "|upkeep",
            "|turn|3",
            *_TALK,
            "|upkeep",
            "|turn|4",
            *_DRAG,
        )
        self.assertEqual(self.snorlax(lines, DECEMBER_REVISION), (1, 0))
        self.assertEqual(self.snorlax(lines, APRIL_REVISION), (2, 1))

    def test_plain_attempt_then_drag_in_the_same_turn_refunds_nothing(self) -> None:
        # Sleep Talk (skippedTime 1), then next turn a plain attempt (the simulator clears
        # skippedTime at once) and a drag in that same turn: nothing to refund at 24c80eef. The
        # ledger's stale count is retired by upkeep at both revisions.
        lines = _sleep_lines(*_REST, *_TALK, "|upkeep", "|turn|3", *_PLAIN, *_DRAG)
        for revision in (APRIL_REVISION, DECEMBER_REVISION):
            with self.subTest(revision=revision):
                self.assertEqual(self.snorlax(lines, revision), (2, 1))
                self.assertEqual(self.snorlax(lines + ["|upkeep", "|turn|4"], revision), (2, 0))

    def test_early_bird_refunds_one_unit_per_attempt(self) -> None:
        # Early Bird Rest: time 3, one Sleep Talk attempt takes 2 (time 1, skippedTime 1). The
        # refund adds ONE unit (time 2): the ledger removes the one refunded attempt, never two.
        lines = _sleep_lines("|-ability|p2a: Snorlax|Early Bird", *_REST, *_TALK, "|upkeep", "|turn|3", *_OUT)
        self.assertEqual(self.snorlax(lines, DECEMBER_REVISION), (0, 0))
        self.assertEqual(self.snorlax(lines, APRIL_REVISION), (1, 1))

    def test_fainted_departure_is_not_refunded(self) -> None:
        lines = _sleep_lines(
            *_REST, *_TALK, "|-damage|p2a: Snorlax|0 fnt", "|faint|p2a: Snorlax", "|upkeep",
            "|switch|p2a: Gengar|Gengar, L80|300/300",
        )
        # A fainted mon runs no SwitchOut: no refund is decided, so even a revision-less ledger
        # replaces it without refusing.
        self.engine(lines, None)

    def test_witness_rest_cant_sleep_talk_switch_out(self) -> None:
        # Directed witness (tests/sleep_refund_witness.py): Rest, a plain attempt, a Sleep Talk attempt, then a
        # switch-out, as a 24c80eef wire showed. Expected values are the simulator's own statusState at each
        # boundary (startTime - time attempts, skippedTime stored), which test_sleep_refund_witness_simulator
        # checks against both simulator checkouts.
        import sleep_refund_witness as witness

        def sleeper(lines: list[str], revision: str) -> tuple[int, int]:
            engine = ExactStateLedgerTest.engine_from(lines, simulator_revision=revision)
            belief = next(b for b in engine.snapshot().sides["p1"] if b.species == witness.SLEEPER)
            return belief.sleep_turns, belief.sleep_skipped_turns

        for revision in (APRIL_REVISION, DECEMBER_REVISION):
            with self.subTest(revision=revision):
                self.assertEqual(
                    sleeper(witness.BEFORE_SWITCH, revision), witness.expected_counters(revision, "active")
                )
                self.assertEqual(sleeper(witness.WITNESS_LINES, revision), witness.expected_counters(revision, "bench"))
        self.assertEqual(witness.expected_counters(DECEMBER_REVISION, "bench"), (1, 0))

    def test_a_ledger_without_a_revision_refuses_at_the_refund(self) -> None:
        lines = _sleep_lines(*_REST, *_TALK, "|upkeep", "|turn|3")
        self.assertEqual(self.snorlax(lines, None), (1, 1))
        with self.assertRaisesRegex(SimulatorRevisionError, "sleep skippedTime refund"):
            self.engine(lines + _OUT, None)

    def test_rule_lookup_reads_the_registered_rules(self) -> None:
        from pokezero import belief as belief_module
        from pokezero import replay_rules
        from pokezero.belief import sleep_refund_at_departure

        # The ledger keeps no copy of the rule: it reads the registry's field for the world's revision.
        self.assertFalse(hasattr(belief_module, "_SLEEP_REFUND_AT_DEPARTURE"))
        for revision, value in ((APRIL_REVISION, "refund_at_switch_in"), (DECEMBER_REVISION, "refund_at_switch_out")):
            self.assertEqual(replay_rules.described_rules(revision).sleep_skipped_time_refund, value)
        self.assertIs(sleep_refund_at_departure(APRIL_REVISION), False)
        self.assertIs(sleep_refund_at_departure(DECEMBER_REVISION), True)
        for bad in (None, "24c80eef", b"x"):
            with self.subTest(bad=bad), self.assertRaises(SimulatorRevisionError):
                sleep_refund_at_departure(bad)
        # Part 1 replaced belief._SimulatorRules (revision, pressure_extra_pp, knocked_off_item) with
        # belief.replay_rules_of -> replay_rules.described_rules, and public_moves.ledger_rules compiles it.
        self.assertFalse(hasattr(belief_module, "_SimulatorRules"))
        former_fields = ("revision", "pressure_extra_pp", "knocked_off_item")
        self.assertEqual(len(former_fields), 3)
        for revision in (APRIL_REVISION, DECEMBER_REVISION):
            expected = replay_rules.described_rules(revision)
            record = belief_module.replay_rules_of(revision, needed_for="sleep_skipped_time_refund")
            self.assertIs(record, expected)
            for field in (*former_fields, "sleep_skipped_time_refund"):
                self.assertEqual(getattr(record, field), getattr(expected, field))
        import importlib.util

        if importlib.util.find_spec("jax"):
            import gpu_engine.public_moves as public_moves

            for revision in (APRIL_REVISION, DECEMBER_REVISION):
                expected = replay_rules.described_rules(revision)
                compiled = public_moves.ledger_rules(revision)
                self.assertIs(public_moves.require_ledger_rules(compiled), compiled)
                for field in (*former_fields, "sleep_skipped_time_refund"):
                    self.assertEqual(getattr(compiled, field), getattr(expected, field))


class SimulatorRevisionLedgerTest(unittest.TestCase):
    """The PP ledger replays the rules of the simulator revision whose wire it reads: Pressure's
    extra PP on a Sleep-Talk-called move is charged at 24c80eef and not at f76228a1."""

    def test_registered_revisions_are_the_champion_and_engine_constants(self) -> None:
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from pokezero.belief import REGISTERED_SIMULATOR_REVISIONS
        from pokezero.live_protocol_actor import CHAMPION_SHOWDOWN_REVISION

        self.assertIs(type(REGISTERED_SIMULATOR_REVISIONS), tuple)
        self.assertEqual(REGISTERED_SIMULATOR_REVISIONS, (CHAMPION_SHOWDOWN_REVISION, ENGINE_MECHANICS_REVISION))
        self.assertEqual((APRIL_REVISION, DECEMBER_REVISION), REGISTERED_SIMULATOR_REVISIONS)

    def test_the_ledger_keeps_no_rule_table_and_reads_the_registry(self) -> None:
        from pokezero import belief as belief_module
        from pokezero import replay_rules

        self.assertFalse(hasattr(belief_module, "_SIMULATOR_RULES"))
        self.assertEqual(belief_module.REGISTERED_SIMULATOR_REVISIONS, replay_rules.DESCRIBED_REVISIONS)
        for revision in (APRIL_REVISION, DECEMBER_REVISION):
            self.assertIs(belief_module.replay_rules_of(revision, needed_for="t"), replay_rules.described_rules(revision))
        with self.assertRaises(belief_module.SimulatorRevisionError):
            belief_module.replay_rules_of(None, needed_for="t")

    def test_same_sequence_charges_by_revision(self) -> None:
        for revision, uses in SLEEP_TALK_USES:
            with self.subTest(revision=revision):
                engine = PublicBattleBeliefEngine(simulator_revision=revision)
                for event in _events(SLEEP_TALK_INTO_PRESSURE):
                    engine.ingest_event(event)
                self.assertEqual(engine.simulator_revision, revision)
                self.assertEqual(_sleep_talk_uses(engine), uses)

    def test_from_events_charges_by_revision(self) -> None:
        for revision, uses in SLEEP_TALK_USES:
            with self.subTest(revision=revision):
                before = PublicBattleBeliefEngine.from_events(_events(SLEEP_TALK_PREFIX), simulator_revision=revision)
                self.assertEqual(before.simulator_revision, revision)
                engine = PublicBattleBeliefEngine.from_events(
                    _events(SLEEP_TALK_INTO_PRESSURE), simulator_revision=revision
                )
                self.assertEqual(_sleep_talk_uses(engine), uses)

    def test_clone_keeps_the_revision_and_its_rule(self) -> None:
        for revision, uses in SLEEP_TALK_USES:
            with self.subTest(revision=revision):
                engine = PublicBattleBeliefEngine.from_events(
                    _events(SLEEP_TALK_PREFIX), simulator_revision=revision
                )
                twin = engine.clone()
                self.assertEqual(twin.simulator_revision, revision)
                for event in _events(SLEEP_TALK_SUFFIX, with_players=False):
                    twin.ingest_event(event)
                self.assertEqual(_sleep_talk_uses(twin), uses)

    def test_missing_revision_refuses_at_the_revision_dependent_event(self) -> None:
        engine = PublicBattleBeliefEngine()
        events = list(_events(SLEEP_TALK_INTO_PRESSURE))
        for event in events[:-1]:
            engine.ingest_event(event)  # nothing before the called move depends on the revision
        with self.assertRaisesRegex(ValueError, "simulator_revision"):
            engine.ingest_event(events[-1])

    def test_missing_revision_does_not_refuse_without_pressure(self) -> None:
        lines = [line for line in SLEEP_TALK_INTO_PRESSURE if "-ability" not in line]
        engine = PublicBattleBeliefEngine.from_events(_events(lines))
        self.assertEqual(_sleep_talk_uses(engine), 1)

    def test_unregistered_revision_refuses_at_construction(self) -> None:
        from pokezero.belief import SimulatorRevisionError

        class Revision(str):
            pass

        for revision in (
            "0" * 40,
            DECEMBER_REVISION[:8],
            DECEMBER_REVISION.upper(),
            Revision(DECEMBER_REVISION),
            DECEMBER_REVISION.encode(),
            "",
            1,
        ):
            with self.subTest(revision=revision):
                with self.assertRaises(SimulatorRevisionError):
                    PublicBattleBeliefEngine(simulator_revision=revision)
                with self.assertRaises(SimulatorRevisionError):
                    PublicBattleBeliefEngine.from_events((), simulator_revision=revision)


# Production calls that build a belief ledger (directly or through a wrapper that forwards the
# revision) but cannot name the simulator revision of the world they replay. Each entry is
# (file, enclosing function, callee) -> reason, and must match exactly one call.
_REVISIONLESS_LEDGER_CALLS = {
    ("src/pokezero/deep_line_audit.py", "audit_protocol_cut_fixture", "from_events"):
        "a hand-written protocol fixture, written by no simulator",
    ("src/pokezero/deep_line_audit.py", "audit_protocol_cut_fixture", "parse_showdown_replay"):
        "the same hand-written protocol fixture, parsed before its ledger is built; an offline audit",
    ("scripts/foulplay_choice_rank_probe.py", "_build_states_from_captures", "parse_showdown_replay"):
        "captured decisions from a remote server that does not report its simulator revision; an offline probe",
    ("scripts/public_projection_census.py", "evaluate_ready", "render_projection_mismatch"):
        "an offline census over recorded decisions whose simulator revision is not recorded",
    ("gpu_engine/g3rb_views.py", "replay_rows", "build_policy_opponent_view"):
        "explicit None for public server replays, whose simulator revision is not recorded; off every counted path "
        "(call-site gate on the candidate)",
    ("src/pokezero/policy_opponent_view.py", "build_policy_opponent_view_from_native_bundle", "build_policy_opponent_view"):
        "forwards its caller's keyword arguments, simulator_revision included",
    ("gpu_engine/v4_encoder.py", "parse_own_requests", "parse_own_moves"):
        "forwards the authenticated catalog's own-PP world (its admitted rules' revision and its bound source's "
        "Pressure species) as keyword arguments",
    ("src/pokezero/online_client.py", "build_agent", "OnlineBattleAgent"):
        "a remote server, which does not report its simulator revision; the operator sets it on the agent",
    ("src/pokezero/online_client.py", "build_agent_remote", "OnlineBattleAgent"):
        "a remote server, which does not report its simulator revision; the operator sets it on the agent",
    ("gpu_engine/constructor_worlds.py", "_table", "CarryTables"):
        "the carry tables' layout helper; carry_tables sets its catalog's revision, and tables without one refuse every "
        "revision-dependent PP rule",
}
# Wrappers are found, not listed: every function, method or class in the scanned folders that takes
# a ``simulator_revision`` by keyword (a defaulted parameter, a keyword-only one, or a dataclass field) can build a
# ledger for an unnamed revision, so every call to it must pass one, an explicit None included. Fixed entries cover the constructors themselves.
# The value is a keyword that hands a ledger in already built (normalize_for_player builds one only
# when it is not given a belief_engine).
_LEDGER_CALLEES_FIXED = {"PublicBattleBeliefEngine": None, "from_events": None}
_HANDED_IN = {"normalize_for_player": "belief_engine"}
_SCANNED_FOLDERS = ("src/pokezero", "gpu_engine", "scripts")


def _has_defaulted_revision(function) -> bool:
    """Whether the callable takes a ``simulator_revision`` a call must name by keyword: a defaulted one (positional or
    keyword), or a keyword-only one, required or not. A required positional revision is passed by position, which this
    scan does not read; a call cannot omit it."""
    arguments = function.args
    positional = arguments.posonlyargs + arguments.args
    first_default = len(positional) - len(arguments.defaults)
    if any(arg.arg == "simulator_revision" and index >= first_default for index, arg in enumerate(positional)):
        return True
    return any(arg.arg == "simulator_revision" for arg in arguments.kwonlyargs)


def _parsed(repo_root: Path):
    import ast

    for folder in _SCANNED_FOLDERS:
        for path in sorted((repo_root / folder).rglob("*.py")):
            relative = path.relative_to(repo_root).as_posix()
            yield relative, ast.parse(path.read_text(encoding="utf-8"), filename=relative)


def _ledger_wrappers(repo_root: Path) -> dict:
    """{name: (defining files)} for every callable whose simulator_revision a call names by keyword (defaulted, or keyword-only)."""
    import ast

    found: dict = {}
    for relative, tree in _parsed(repo_root):
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if (isinstance(item, ast.FunctionDef) and item.name == "__init__" and _has_defaulted_revision(item)) or (
                        isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name)
                        and item.target.id == "simulator_revision" and item.value is not None
                    ):
                        found.setdefault(node.name, set()).add(relative)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name != "__init__":
                if _has_defaulted_revision(node):
                    found.setdefault(node.name, set()).add(relative)
    for name in _LEDGER_CALLEES_FIXED:
        found.setdefault(name, set()).add("src/pokezero/belief.py")
    return found


def _module_of(relative: str) -> str:
    """The import name of a scanned file: src/pokezero/x.py -> pokezero.x, gpu_engine/x.py -> gpu_engine.x."""
    path = relative[:-3] if relative.endswith(".py") else relative
    if path.startswith("src/"):
        path = path[len("src/"):]
    if path.endswith("/__init__"):
        path = path[: -len("/__init__")]
    return path.replace("/", ".")


def _import_bindings(tree, relative: str) -> tuple[dict, dict]:
    """(names, modules) a file binds by import: {local name: (module, original name)} and {local name: module}."""
    import ast

    package = _module_of(relative).rsplit(".", 1)[0] if "." in _module_of(relative) else ""
    names: dict = {}
    modules: dict = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                parts = package.split(".") if package else []
                parts = parts[: len(parts) - (node.level - 1)] if node.level > 1 else parts
                base = ".".join(parts + ([base] if base else []))
            for alias in node.names:
                local = alias.asname or alias.name
                names[local] = (base, alias.name)
                modules[local] = f"{base}.{alias.name}" if base else alias.name
        elif isinstance(node, ast.Import):
            for alias in node.names:
                modules[alias.asname or alias.name.split(".")[0]] = alias.name if alias.asname else alias.name.split(".")[0]
    return names, modules


def _resolves_to(func, relative: str, defining: set, names: dict, modules: dict) -> bool:
    """Whether a call's callee is the wrapper defined in one of `defining` (module plus name), not a namesake."""
    import ast

    if relative in defining:
        return True
    targets = {_module_of(path) for path in defining}
    if isinstance(func, ast.Name):
        bound = names.get(func.id)
        return bound is not None and bound[0] in targets
    if isinstance(func, ast.Attribute):
        value, dotted = func.value, []
        while isinstance(value, ast.Attribute):
            dotted.insert(0, value.attr)
            value = value.value
        if isinstance(value, ast.Name):
            head = modules.get(value.id, value.id)
            return ".".join([head] + dotted) in targets
    return False


def _ledger_calls(repo_root: Path):
    import ast

    wrappers = _ledger_wrappers(repo_root)
    for relative, tree in _parsed(repo_root):
        names, modules = _import_bindings(tree, relative)
        parents = {}
        for node in ast.walk(tree):
            for child in ast.iter_child_nodes(node):
                parents[child] = node
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            name = func.id if isinstance(func, ast.Name) else func.attr if isinstance(func, ast.Attribute) else None
            if (name == "__init__" and isinstance(func, ast.Attribute) and isinstance(func.value, ast.Call)
                    and isinstance(func.value.func, ast.Name) and func.value.func.id == "super"):
                # super().__init__(...) in a subclass of a wrapper builds that wrapper's ledger.
                cursor = node
                while cursor in parents and not isinstance(cursor, ast.ClassDef):
                    cursor = parents[cursor]
                bases = [base.id if isinstance(base, ast.Name) else base.attr if isinstance(base, ast.Attribute) else None
                         for base in getattr(cursor, "bases", ())]
                name = next((base for base in bases if base in wrappers), None)
            elif name in wrappers and name not in _LEDGER_CALLEES_FIXED and not _resolves_to(
                    func, relative, wrappers[name], names, modules):
                continue   # a function of the same name defined elsewhere builds no ledger
            if name not in wrappers:
                continue
            if name == "from_events" and not (
                isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
                and func.value.id in {"PublicBattleBeliefEngine", "cls"}
            ):
                continue
            if name == "Reference" and not (
                # pokezero.set_posterior_reference.Reference (imported as R); other classes of
                # that name build no belief ledger.
                (isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id == "R")
                or relative == "src/pokezero/set_posterior_reference.py"
            ):
                continue
            enclosing, cursor = "<module>", node
            while cursor in parents:
                cursor = parents[cursor]
                if isinstance(cursor, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    enclosing = cursor.name
                    break
            yield relative, enclosing, name, node


# Dusclops knocks off Snorlax's Leftovers, Snorlax Tricks its way to Dusclops's Choice Band (a
# December-only success), switches out and back in: December strips the Band at the switch-in.
KNOCK_OFF_THEN_TRICK = [
    "|switch|p1a: Dusclops|Dusclops, L84|210/210",
    "|switch|p2a: Snorlax|Snorlax, L74|400/400",
    "|turn|1",
    "|move|p1a: Dusclops|Knock Off|p2a: Snorlax",
    "|-damage|p2a: Snorlax|372/400",
    "|-enditem|p2a: Snorlax|Leftovers|[from] move: Knock Off|[of] p1a: Dusclops",
    "|turn|2",
    "|move|p2a: Snorlax|Trick|p1a: Dusclops",
    "|-activate|p2a: Snorlax|move: Trick|[of] p1a: Dusclops",
    "|-enditem|p1a: Dusclops|Choice Band|[silent]|[from] move: Trick",
    "|-item|p2a: Snorlax|Choice Band|[from] move: Trick",
    "|turn|3",
    "|switch|p2a: Swellow|Swellow, L82|240/240",
    "|turn|4",
    "|switch|p2a: Snorlax|Snorlax, L74|372/400",
]
KNOCK_OFF_SPLIT = -1   # the last line is the switch-in that strips


class KnockedOffItemRevisionTest(unittest.TestCase):
    """At 24c80eef a knocked-off Pokemon that took an item by Trick loses it at its next switch-in;
    at f76228a1 that state cannot arise, and the ledger leaves the item where the wire put it."""

    @staticmethod
    def _snorlax(engine):
        return next(b for b in engine.snapshot().sides["p2"] if b.species == "Snorlax")

    def test_switch_in_strips_by_revision(self) -> None:
        for revision, stripped in ((APRIL_REVISION, False), (DECEMBER_REVISION, True)):
            with self.subTest(revision=revision):
                engine = PublicBattleBeliefEngine(simulator_revision=revision)
                events = list(_events(KNOCK_OFF_THEN_TRICK))
                for event in events[:KNOCK_OFF_SPLIT]:
                    engine.ingest_event(event)
                before = self._snorlax(engine)
                self.assertEqual((before.item_removed, before.current_public_item), (False, "Choice Band"))
                for event in events[KNOCK_OFF_SPLIT:]:
                    engine.ingest_event(event)
                after = self._snorlax(engine)
                self.assertEqual(after.item_removed, stripped)
                self.assertEqual(after.current_public_item, None if stripped else "Choice Band")
                self.assertTrue(after.item_mutated)

    def test_clone_keeps_the_knocked_off_mark(self) -> None:
        for revision, stripped in ((APRIL_REVISION, False), (DECEMBER_REVISION, True)):
            with self.subTest(revision=revision):
                events = list(_events(KNOCK_OFF_THEN_TRICK))
                engine = PublicBattleBeliefEngine.from_events(events[:KNOCK_OFF_SPLIT], simulator_revision=revision)
                twin = engine.clone()
                for event in events[KNOCK_OFF_SPLIT:]:
                    twin.ingest_event(event)
                self.assertEqual(self._snorlax(twin).item_removed, stripped)

    def test_a_pokemon_never_knocked_off_keeps_a_tricked_item(self) -> None:
        lines = [line for line in KNOCK_OFF_THEN_TRICK if "Knock Off" not in line and "-damage" not in line]
        engine = PublicBattleBeliefEngine.from_events(_events(lines), simulator_revision=DECEMBER_REVISION)
        self.assertEqual(self._snorlax(engine).current_public_item, "Choice Band")

    def test_missing_revision_refuses_only_at_the_stripping_switch_in(self) -> None:
        engine = PublicBattleBeliefEngine()
        events = list(_events(KNOCK_OFF_THEN_TRICK))
        for event in events[:KNOCK_OFF_SPLIT]:
            engine.ingest_event(event)   # knock-off, Trick, a switch-out: none depends on the revision
        with self.assertRaisesRegex(ValueError, "simulator_revision"):
            engine.ingest_event(events[KNOCK_OFF_SPLIT])


class SimulatorRevisionGoldenTest(unittest.TestCase):
    """A fixed April-wire transcript (Sleep Talk calling a foe-targeted move into Pressure, a second
    Sleep Talk calling a self-targeted move, Knock Off, a sleeping switch-out and return, Encore)
    replayed under each registered revision matches the ledger output recorded before the pin
    moved: April against main at 0c8cc9fa, December against 15c095d7 (see the generator)."""

    def _assert_matches(self, golden_name: str, revision: str, produced_at: str) -> None:
        import json
        import sys

        folder = Path(__file__).parent / "fixtures" / "belief_revision"
        sys.path.insert(0, str(folder))
        try:
            import generate_golden
        finally:
            sys.path.remove(str(folder))
        golden = json.loads((folder / golden_name).read_text(encoding="utf-8"))
        self.assertIs(type(golden), dict)
        self.assertEqual(set(golden), {"produced_at", "ledger"})
        self.assertIs(type(golden["produced_at"]), str)
        self.assertEqual(golden["produced_at"], produced_at)
        replayed = json.loads(json.dumps(generate_golden.replay(revision), sort_keys=True))
        self._assert_same_types(replayed, golden["ledger"], "ledger")
        self.assertEqual(replayed, golden["ledger"])

    def _assert_same_types(self, replayed, stored, where: str) -> None:
        """Exact keys and exact primitive types before equality (1 is not 1.0, True is not 1)."""
        self.assertIs(type(replayed), type(stored), where)
        if type(stored) is dict:
            self.assertEqual(set(replayed), set(stored), where)
            for key in stored:
                self._assert_same_types(replayed[key], stored[key], f"{where}.{key}")
        elif type(stored) is list:
            self.assertEqual(len(replayed), len(stored), where)
            for index, (left, right) in enumerate(zip(replayed, stored)):
                self._assert_same_types(left, right, f"{where}[{index}]")

    def test_april_revision_matches_main_before_the_pin_moved(self) -> None:
        self._assert_matches("golden_april.json", APRIL_REVISION, "0c8cc9fa3ed20a89fe7d5f9c2fd101b880b5bbf6")

    def test_december_revision_matches_the_unconditional_december_ledger(self) -> None:
        self._assert_matches("golden_december.json", DECEMBER_REVISION, "15c095d7a42aac78994069ee01381df6d3cf7f9e")

    def test_knocked_off_tricked_item_transcript_by_revision(self) -> None:
        import copy
        import json
        import sys

        folder = Path(__file__).parent / "fixtures" / "belief_revision"
        sys.path.insert(0, str(folder))
        try:
            import generate_golden
        finally:
            sys.path.remove(str(folder))
        golden = json.loads((folder / "golden_knockoff_trick_april.json").read_text(encoding="utf-8"))
        self.assertIs(type(golden), dict)
        self.assertEqual(set(golden), {"produced_at", "ledger"})
        self.assertEqual(golden["produced_at"], "0c8cc9fa3ed20a89fe7d5f9c2fd101b880b5bbf6")
        name = "transcript_knockoff_trick.txt"
        april = json.loads(json.dumps(generate_golden.replay(APRIL_REVISION, transcript=name), sort_keys=True))
        self._assert_same_types(april, golden["ledger"], "ledger")
        self.assertEqual(april, golden["ledger"])
        # December differs from main's April output by exactly the stripped item of the knocked-off Snorlax.
        expected = copy.deepcopy(golden["ledger"])
        snorlax = [row for row in expected["sides"]["p2"] if row["species"] == "Snorlax"]
        self.assertEqual(len(snorlax), 1)
        self.assertEqual((snorlax[0]["item_removed"], snorlax[0]["current_public_item"]), (False, "Choice Band"))
        snorlax[0]["item_removed"], snorlax[0]["current_public_item"] = True, None
        december = json.loads(json.dumps(generate_golden.replay(DECEMBER_REVISION, transcript=name), sort_keys=True))
        self._assert_same_types(december, expected, "ledger")
        self.assertEqual(december, expected)

    def test_the_goldens_differ_only_by_the_sleep_talk_pressure_charge(self) -> None:
        import json

        folder = Path(__file__).parent / "fixtures" / "belief_revision"
        april = json.loads((folder / "golden_april.json").read_text(encoding="utf-8"))["ledger"]
        december = json.loads((folder / "golden_december.json").read_text(encoding="utf-8"))["ledger"]
        snorlax = [
            (a, d) for a, d in zip(april["sides"]["p2"], december["sides"]["p2"]) if a["species"] == "Snorlax"
        ]
        self.assertEqual(len(snorlax), 1)
        a, d = snorlax[0]
        self.assertEqual(dict(a["move_uses"])["sleeptalk"], 2)
        self.assertEqual(dict(d["move_uses"])["sleeptalk"], 3)
        self.assertEqual({k: v for k, v in a.items() if k not in {"move_uses", "encoded_pp"}},
                         {k: v for k, v in d.items() if k not in {"move_uses", "encoded_pp"}})
        self.assertEqual(april["sides"]["p1"], december["sides"]["p1"])


def _classify_ledger_call(name: str, node) -> str | None:
    """Classify one ledger-building AST call's ``simulator_revision`` binding.

    Returns ``None`` when the call hands in a pre-built ledger or names a non-``None``
    ``simulator_revision`` keyword (even alongside ``**kwargs``, since Python raises
    ``TypeError`` if the splat supplies the same keyword again). Otherwise returns
    ``"revisionless"`` for an explicit literal ``None``, ``"missing_kwargs"`` for a
    splat without a named revision, or ``"missing"`` when no revision is named.
    """
    import ast

    keywords = {keyword.arg: keyword.value for keyword in node.keywords}
    if name in _HANDED_IN and _HANDED_IN[name] in keywords:
        return None
    value = keywords.get("simulator_revision")
    named = value is not None and not (isinstance(value, ast.Constant) and value.value is None)
    if named:
        return None
    if value is not None:
        return "revisionless"
    if None in keywords:
        return "missing_kwargs"
    return "missing"


class SimulatorRevisionCallSiteTest(unittest.TestCase):
    """Every production call that builds a belief ledger hands it the simulator revision of the
    world it replays, or is named above with the reason it cannot."""

    def test_every_production_ledger_call_names_a_simulator_revision(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        missing, revisionless, seen = [], [], []
        for relative, enclosing, name, node in _ledger_calls(repo_root):
            status = _classify_ledger_call(name, node)
            if status is None:
                continue
            key = (relative, enclosing, name)
            seen.append(key)
            if key not in _REVISIONLESS_LEDGER_CALLS:
                if status == "revisionless":
                    revisionless.append(f"{relative}:{node.lineno} {enclosing} -> {name}")
                elif status == "missing_kwargs":
                    missing.append(f"{relative}:{node.lineno} {enclosing} -> {name} (**kwargs)")
                else:
                    missing.append(f"{relative}:{node.lineno} {enclosing} -> {name}")
        self.assertEqual(missing, [], "ledger built without simulator_revision")
        self.assertEqual(revisionless, [], "ledger built with simulator_revision=None and no named reason")
        for key in _REVISIONLESS_LEDGER_CALLS:
            self.assertEqual(seen.count(key), 1, f"allow-list entry must match exactly one call: {key}")

    def test_keyword_splat_requires_a_named_non_none_simulator_revision(self) -> None:
        import ast

        cases = (
            ("splat_with_named_revision_after", "battle_spec_from_payload(p, **extra, simulator_revision=rev)", "battle_spec_from_payload", None),
            ("splat_with_named_revision_before", "_native_pricer(*args, simulator_revision=rev, **kwargs)", "_native_pricer", None),
            ("splat_only", "battle_spec_from_payload(p, **extra)", "battle_spec_from_payload", "missing_kwargs"),
            ("splat_with_literal_none_after", "battle_spec_from_payload(p, **extra, simulator_revision=None)", "battle_spec_from_payload", "revisionless"),
            ("splat_with_literal_none_before", "_native_pricer(*args, simulator_revision=None, **kwargs)", "_native_pricer", "revisionless"),
        )
        for label, source, callee, expected in cases:
            with self.subTest(case=label):
                call = next(node for node in ast.walk(ast.parse(source)) if isinstance(node, ast.Call))
                self.assertEqual(_classify_ledger_call(callee, call), expected)
        self.assertNotIn(("src/pokezero/engine_world.py", "world_battle_spec", "battle_spec_from_payload"), _REVISIONLESS_LEDGER_CALLS)
        self.assertNotIn(("scripts/price_uniform_rollout_leaves.py", "main", "_native_pricer"), _REVISIONLESS_LEDGER_CALLS)

    def test_a_namesake_of_a_ledger_builder_is_not_a_ledger_call(self) -> None:
        """Calls match a builder by module plus name: an unrelated function that shares a builder's name is not
        flagged, while the builder imported under its own module still is."""
        import ast

        defining = {"gpu_engine/constructor_worlds.py"}
        unrelated = ast.parse("def _table(rows):\n    return rows\n\n_table([1])\n")
        imported = ast.parse("from .constructor_worlds import _table\n_table(rows)\n")
        attribute = ast.parse("from gpu_engine import constructor_worlds as cw\ncw._table(rows)\n")
        other_module = ast.parse("from .damage_tables import _table\n_table(rows)\n")
        cases = ((unrelated, "src/pokezero/damage_calc_extension.py", False),
                 (imported, "gpu_engine/phase_d_transform.py", True),
                 (attribute, "tests_free/x.py", True),
                 (other_module, "src/pokezero/v5_progress_report.py", False))
        for tree, relative, expected in cases:
            names, modules = _import_bindings(tree, relative)
            call = next(node for node in ast.walk(tree) if isinstance(node, ast.Call))
            with self.subTest(relative=relative):
                self.assertIs(_resolves_to(call.func, relative, defining, names, modules), expected)
        repo_root = Path(__file__).resolve().parents[1]
        flagged = {(relative, name) for relative, _, name, _ in _ledger_calls(repo_root) if name == "_table"}
        self.assertFalse({("src/pokezero/damage_calc_extension.py", "_table"),
                          ("src/pokezero/v5_progress_report.py", "_table")} & flagged, flagged)

    def test_the_scan_sees_a_call_that_omits_the_revision(self) -> None:
        import ast

        tree = ast.parse("PublicBattleBeliefEngine.from_events(events, format_id=f)\nPublicBattleBeliefEngine()\n")
        calls = [node for node in ast.walk(tree) if isinstance(node, ast.Call)]
        self.assertEqual(len(calls), 2)
        for call in calls:
            self.assertNotIn("simulator_revision", {keyword.arg for keyword in call.keywords})
        # And the real scan finds the known production ledger calls at all.
        repo_root = Path(__file__).resolve().parents[1]
        found = {(relative, name) for relative, _, name, _ in _ledger_calls(repo_root)}
        for expected in (
            ("src/pokezero/local_showdown.py", "PublicBattleBeliefEngine"),
            ("src/pokezero/policy_opponent_view.py", "from_events"),
            ("src/pokezero/foulplay_bridge.py", "from_events"),
            ("gpu_engine/fp_reply_data.py", "build_policy_opponent_view"),
            ("src/pokezero/local_showdown.py", "own_move_states"),
            ("gpu_engine/phase_d_protocol_world.py", "own_pp_carry"),
            ("src/pokezero/foulplay_bridge.py", "normalize_for_player"),
            ("src/pokezero/mirror_value_probe.py", "PublicBattleBeliefEngine"),
            *((("scripts/encode_foulplay_capture.py", "normalize_for_player"), ("scripts/tier2_gate.py", "infer_tier2"))
              if (repo_root / "scripts").is_dir() else ()),
        ):
            self.assertIn(expected, found)
        # The wrappers are discovered from their signatures, including those that build a ledger
        # only through another wrapper.
        wrappers = _ledger_wrappers(repo_root)
        for name in ("normalize_for_player", "infer_tier2", "infer_investment", "make_policy_opponent_callback",
                     "own_move_states", "own_pp_carry", "HostFold", "OnlineBattleAgent", "_ControlledBattleState"):
            self.assertIn(name, wrappers)


if __name__ == "__main__":  # pragma: no cover
    # At the END of the file. Previously it sat at line 416 of 1655, stranding ExactStateLedgerTest and two more classes --
    # so `python <this file>` and pytest disagreed on what ran.
    unittest.main()
