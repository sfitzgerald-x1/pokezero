"""Defender-side investment inference (v2.1 batch 2 — the CB sibling, inverted).

Infers, from OUR strikes against an opponent mon, whether that defender's
variant-conditioned stats are pinned (``docs/observation_compression_design.md``
corrections item 1: HP and Atk are variant-conditioned; Def/SpA/SpD/Spe carry only the
Hidden-Power IV-override wobble). Two conclusion axes per opponent mon:

- **HP investment** — the defender's max HP (the damage-fraction denominator): full
  85-EV vs generator-trimmed (Sub+Flail/Reversal, Sub+pinch-berry, Belly Drum trim
  loops, plus the HP-IV 30 Hidden-Power overrides). Family separations are 1-4 HP
  points, far below base Tier 2's CB margins — the evidence is exact-damage LATTICE
  MEMBERSHIP, not magnitude exceedance: our attacker stats are exactly known (own
  request), so each candidate defender variant admits exactly 16 legal per-hit damage
  values; ``observed_fraction * candidate_max_hp`` must land ON one of them.
- **Defensive pinning** — Def (physical strikes) / SpD (special strikes) narrowed
  within the variant family via the same lattice check (IV-31 vs Hidden-Power IV-30
  spreads differ by one stored point on some species/levels, which shifts the
  truncation cascade).

Fraction-exactness precondition: the local BattleStream env consumes the OMNISCIENT
protocol channel (``local_showdown._apply_event``; channel -1 carries the secret
``h/maxhp`` form for BOTH sides — ``sim/battle-stream.ts``), so ``damage_fraction`` on
our strikes is an exact rational with the defender's true max HP as denominator. That
is the production training-collection view, and the gate harness measures exactly it.
A consumer feeding percent-quantized PLAYER views (online websocket play) must set
``InvestmentConfig.fraction_granularity`` to the protocol quantum (0.01): the pin rules
stay sound but the ±1%-of-max-HP tolerance window then covers every family (their
separations are smaller), so conclusions correctly never fire — this module cannot
manufacture set knowledge a real player view does not contain.

Evidence discipline (same as base Tier 2's CB bit):

- conservative conditioning — the shared :func:`pokezero.tier2._strike_damage` core
  (NOT a fork): crit-conditioned rolls on ``|-crit|`` strikes, screens/stages/burn/
  weather/Facade/pinch conditioning, and the structural disqualifiers (transform,
  typechange, Trick/Knock Off item mutation, Trace-class ability override, truncated
  outcomes, multi-hit, KO-clipped observations);
- a strike pins a family only when it is consistent with EXACTLY ONE value, every
  other candidate value is rejected by a margin (``rejection_margin_hp``) beyond the
  tolerance window, and at least two candidate values existed BEFORE the strike
  (belief-elimination alone never fires the bit — mirrors ``cb-pinned-by-elimination``);
- an observation consistent with NO candidate variant is off-model and yields no
  evidence in either direction (the precision guard);
- monotone accrual; ``required_pin_strikes`` (default 2, opt-in 1
  — see the config field for the deductive rationale and the k=1/k=2 measurement); any
  conflicting pin or margin-rejection of a previously pinned value before conclusion
  permanently blocks that axis for the mon.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Any, Mapping, Optional, Sequence

from .belief import PublicBattleBeliefEngine, belief_key
from .dex import ShowdownDex, normalize_id
from .gen3_damage import RandbatsSpread, gen3_stat, randbats_spread_details
from .showdown import ShowdownReplayState
from .tier2 import (
    CandidateVariant,
    OwnMon,
    StrikeContext,
    StrikeParticipant,
    _IncrementalContextFold,
    _other,
    _species_key,
    _strike_contexts,
    _strike_damage,
    variant_has_physical_attack,
)
from .transitions import (
    DAMAGE_OUTCOME_ABSORBED,
    DAMAGE_OUTCOME_BLOCKED,
    DAMAGE_OUTCOME_IMMUNE,
    TOKEN_KIND_MOVE,
    TransitionToken,
    _fold_replay,
)

# Fixed exact-damage moves that make legal HP-denominator probes: the dealt damage is
# a public constant (Seismic Toss / Night Shade deal the ATTACKER's level — ours,
# exactly known), so the "lattice" is a single value. The remaining fixed-damage
# callbacks depend on hidden or path-dependent state and are excluded outright.
FIXED_EXACT_DAMAGE_MOVES = frozenset({"seismictoss", "nightshade", "dragonrage", "sonicboom"})
_FIXED_CONSTANT_DAMAGE = {"dragonrage": 40, "sonicboom": 20}
UNMODELED_DAMAGE_MOVES = frozenset({"counter", "mirrorcoat", "psywave", "superfang", "endeavor"})

_TRUNCATION_OUTCOMES = frozenset({"hit-sub", "broke-sub", "endured"})
_NEGATION_OUTCOMES = frozenset({DAMAGE_OUTCOME_BLOCKED, DAMAGE_OUTCOME_IMMUNE, DAMAGE_OUTCOME_ABSORBED})

HP_CLASS_FULL = "full"
HP_CLASS_TRIMMED = "trimmed"
DEFENSE_CLASS_FULL = "full"
DEFENSE_CLASS_REDUCED = "reduced"

# Observation-column codes (single reserved scalar, NUMERIC_TT_INVESTMENT_BIT): the
# HP conclusion owns the unit magnitudes, defensive pins the half magnitudes; an HP
# conclusion takes precedence when both exist. Zero = no damage-evidence conclusion.
INVESTMENT_CODE_HP_FULL = 1.0
INVESTMENT_CODE_HP_TRIMMED = -1.0
INVESTMENT_CODE_DEFENSE_FULL = 0.5
INVESTMENT_CODE_DEFENSE_REDUCED = -0.5


@dataclass(frozen=True)
class InvestmentConfig:
    # Lattice-membership tolerance in HP points: strictly a float-noise guard on exact
    # rational fractions (parse + delta accumulation error is <1e-9 HP at gen3 scales).
    lattice_tolerance_hp: float = 1e-6
    # Granularity of the observed HP fractions. 0.0 = exact secret-channel fractions
    # (the local training env and the gate harness). Percent-quantized player views
    # must use 0.01, widening the tolerance window by 0.01 * candidate max HP.
    fraction_granularity: float = 0.0
    # A candidate value is REJECTED (evidence against) only when its best roll misses
    # by at least this many HP points beyond the tolerance window; the in-between band
    # is treated as ambiguous and yields no pin from the strike.
    rejection_margin_hp: float = 0.25
    # Corroborating clean strikes required before an axis concludes. ONE, unlike
    # Tier2Config.required_cb_strikes, because the two inferences are not the same KIND of
    # inference: the CB bit is a magnitude-exceedance judgement (an unusually hard hit is
    # EVIDENCE FOR a Choice Band, and a second one makes it likelier), whereas this module's
    # lattice test is DEDUCTIVE. A candidate variant admits exactly 16 legal per-hit values;
    # an observed damage that misses all of them by more than the rejection margin makes that
    # variant IMPOSSIBLE, not merely unlikely, so corroboration cannot make the exclusion more
    # sound. A second strike only DELAYS freezing the conclusion — the sole thing it buys is a
    # window in which a later contradicting strike can still block the axis, and the axis
    # ledger already blocks on contradiction whenever it arrives before the freeze.
    #
    # Measured (runs/investment-gate-strikes-20260802/, seed 11, 120 games, source hash
    # f9e35e1f, k=1 vs k=2 on the same replays): precision 1.000 on every conclusion type
    # under BOTH settings — 54/54 hp_value, 52/52 hp_class, 40/40 defense at k=1 against
    # 10/10, 10/10, 6/6 at k=2 — with zero blocked mons either way. k=2 bought no precision
    # and cost 5.4x HP / 6.7x defense coverage (31.4% vs 5.8% of mixed-family HP mons).
    #
    # DEFAULT STAYS 2. The k=1 evidence above is sound, but flipping the default is an UNGATED
    # encode change on a LIVE channel: `tier2_investment` is enabled on running lineages, and a
    # differential over 136k numeric rows showed 89 rows moving 0.0 -> 0.5 in columns 139 and 152.
    # Every other behaviour change in this work sits behind a default-False switch; this one had
    # no gate and no cache provenance bit, so a k=1 cache and a k=2 cache carried IDENTICAL mask
    # metadata and would have been mixed in one training run with no error.
    #
    # So k=1 stays available but is NOT reachable from the live encode path today. This comment
    # previously claimed two mechanisms that do not exist -- a `--investment-pin-strikes` flag and
    # a cache-metadata record of the value. Neither was written. What exists:
    # `scripts/investment_gate.py --required-pin-strikes` for the OFFLINE gate, and this field for
    # direct construction. LocalShowdownEnv builds the tracker with no `config=`, so the live path
    # is k=2 with no way to change it.
    #
    # That makes the cache-mixing hazard UNREACHABLE rather than guarded, which is a different
    # claim and worth stating plainly. Before k=1 is ever wired to the live path it needs a
    # provenance discriminator: cache metadata records `feature_masks` only, so a k=1 cache and a
    # k=2 cache are indistinguishable and would be averaged together silently.
    required_pin_strikes: int = 2
    # Passed through to the shared damage core (our own pinch abilities / Flail
    # breakpoints; own-side fractions are exact but the band costs nothing).
    pinch_ambiguity_band: float = 0.04


@dataclass(frozen=True)
class DefenderStrikeAssessment:
    """One assessed strike of ours against an opponent defender."""

    token_index: int
    turn: int
    defender_key: str  # belief key, e.g. "p2:snorlax"
    move_id: str
    category: Optional[str] = None  # "Physical" | "Special"
    defense_stat_key: Optional[str] = None  # "def" | "spd"
    observed_fraction: float = 0.0
    candidate_hp_values: tuple[int, ...] = ()
    consistent_hp_values: tuple[int, ...] = ()
    candidate_defense_values: tuple[int, ...] = ()
    consistent_defense_values: tuple[int, ...] = ()
    hp_pin: Optional[int] = None
    hp_pin_class: Optional[str] = None  # "full" | "trimmed" | None (mixed EV classes)
    defense_pin: Optional[int] = None
    off_model: bool = False  # observation consistent with NO candidate variant
    margin_ambiguous: bool = False  # some candidate sat between tolerance and rejection
    disqualifiers: tuple[str, ...] = ()


@dataclass(frozen=True)
class InvestmentConclusion:
    """Monotone per-defender conclusions (as of the end of the assessed prefix)."""

    defender_key: str
    hp_value: Optional[int] = None
    hp_class: Optional[str] = None  # "full" | "trimmed" | None (value pinned, class mixed)
    hp_pin_turns: tuple[int, ...] = ()
    hp_blocked: bool = False  # conflicting HP evidence observed before conclusion
    defense_values: Mapping[str, int] = field(default_factory=dict)  # stat key -> value
    defense_classes: Mapping[str, str] = field(default_factory=dict)  # stat key -> class
    defense_pin_turns: Mapping[str, tuple[int, ...]] = field(default_factory=dict)
    defense_blocked: tuple[str, ...] = ()


@dataclass(frozen=True)
class InvestmentInference:
    perspective_slot: str
    opponent_slot: str
    strikes: tuple[DefenderStrikeAssessment, ...]
    conclusions: Mapping[str, InvestmentConclusion]
    # token index -> observation-column code, as of that strike (monotone within the
    # battle: set on our assessed move tokens from the concluding strike onward).
    token_codes: Mapping[int, float]


def conclusion_column_code(conclusion: InvestmentConclusion) -> float:
    """Project a conclusion onto the single reserved observation column.

    HP class conclusions dominate (unit magnitude, sign = full/trimmed); otherwise a
    defensive pin encodes at half magnitude (sign = full/reduced; a reduced pin on
    EITHER defense stat wins the sign — both signal a Hidden-Power IV override).
    Value-only pins (class mixed across surviving spreads) encode zero: the column
    carries the investment CLASS, not the integer.
    """
    if conclusion.hp_value is not None:
        if conclusion.hp_class == HP_CLASS_FULL:
            return INVESTMENT_CODE_HP_FULL
        if conclusion.hp_class == HP_CLASS_TRIMMED:
            return INVESTMENT_CODE_HP_TRIMMED
    if conclusion.defense_values:
        classes = set(conclusion.defense_classes.values())
        if DEFENSE_CLASS_REDUCED in classes:
            return INVESTMENT_CODE_DEFENSE_REDUCED
        if classes == {DEFENSE_CLASS_FULL}:
            return INVESTMENT_CODE_DEFENSE_FULL
    return 0.0


# --- Per-defender monotone ledger. ---


@dataclass
class _AxisLedger:
    pins: list[tuple[int, int, Optional[str]]] = field(default_factory=list)  # (turn, value, class)
    blocked: bool = False
    concluded_value: Optional[int] = None
    concluded_class: Optional[str] = None
    concluded_turns: tuple[int, ...] = ()

    def clone(self) -> "_AxisLedger":
        return _AxisLedger(
            pins=list(self.pins),
            blocked=self.blocked,
            concluded_value=self.concluded_value,
            concluded_class=self.concluded_class,
            concluded_turns=self.concluded_turns,
        )

    def observe(
        self,
        *,
        pin_value: Optional[int],
        pin_class: Optional[str],
        rejected_values: Sequence[int],
        turn: int,
        required: int,
    ) -> None:
        if self.concluded_value is not None:
            return  # frozen: conclusions are monotone within a battle
        if self.blocked:
            return
        # Margin-rejection of a previously pinned value is conflicting evidence even
        # when the strike itself pins nothing (its consistent set was plural).
        if any(value == pinned for _, pinned, _ in self.pins for value in rejected_values):
            self.blocked = True
            return
        if pin_value is None:
            return
        if any(pinned != pin_value for _, pinned, _ in self.pins):
            self.blocked = True
            return
        self.pins.append((turn, pin_value, pin_class))
        if len(self.pins) >= required:
            classes = {pin_class for _, _, pin_class in self.pins}
            self.concluded_value = pin_value
            self.concluded_class = classes.pop() if len(classes) == 1 else None
            self.concluded_turns = tuple(turn for turn, _, _ in self.pins)


@dataclass
class _DefenderLedger:
    hp: _AxisLedger = field(default_factory=_AxisLedger)
    defense: dict[str, _AxisLedger] = field(default_factory=dict)

    def defense_axis(self, stat_key: str) -> _AxisLedger:
        return self.defense.setdefault(stat_key, _AxisLedger())

    def clone(self) -> "_DefenderLedger":
        return _DefenderLedger(
            hp=self.hp.clone(),
            defense={stat: axis.clone() for stat, axis in self.defense.items()},
        )

    def conclusion(self, defender_key: str) -> InvestmentConclusion:
        defense_values = {
            stat: axis.concluded_value
            for stat, axis in self.defense.items()
            if axis.concluded_value is not None
        }
        defense_classes = {
            stat: axis.concluded_class
            for stat, axis in self.defense.items()
            if axis.concluded_value is not None and axis.concluded_class is not None
        }
        defense_turns = {
            stat: axis.concluded_turns
            for stat, axis in self.defense.items()
            if axis.concluded_value is not None
        }
        return InvestmentConclusion(
            defender_key=defender_key,
            hp_value=self.hp.concluded_value,
            hp_class=self.hp.concluded_class,
            hp_pin_turns=self.hp.concluded_turns,
            hp_blocked=self.hp.blocked,
            defense_values=defense_values,
            defense_classes=defense_classes,
            defense_pin_turns=defense_turns,
            defense_blocked=tuple(sorted(stat for stat, axis in self.defense.items() if axis.blocked)),
        )


# --- Candidate spread evaluation. ---


def _variant_spread(
    variant: CandidateVariant,
    species_key: str,
    dex: ShowdownDex,
    cache: dict[tuple, RandbatsSpread],
) -> Optional[RandbatsSpread]:
    info = dex.species_info(species_key)
    if info is None or not info.base_stats:
        return None
    cache_key = (species_key, variant.level, variant.moves, variant.item)
    cached = cache.get(cache_key)
    if cached is not None:
        return cached
    spread = randbats_spread_details(
        info.base_stats,
        level=variant.level,
        moves=variant.moves,
        item=variant.item,
        has_physical_attack=variant_has_physical_attack(variant.moves, dex),
    )
    cache[cache_key] = spread
    return spread


@dataclass(frozen=True)
class _EvaluatedDefender:
    variant: CandidateVariant
    spread: RandbatsSpread
    rolls: tuple[int, ...]
    ambiguous: bool


def _hp_class_of(spread: RandbatsSpread) -> str:
    return HP_CLASS_FULL if int(spread.evs.get("hp", 85)) == 85 else HP_CLASS_TRIMMED


def _classify_values(values: set[str]) -> Optional[str]:
    return values.pop() if len(values) == 1 else None


# --- Strike assessment. ---


def _assess_defender_strike(
    *,
    token: TransitionToken,
    token_index: int,
    context: StrikeContext,
    engine: PublicBattleBeliefEngine,
    opponent: str,
    own_by_species: Mapping[str, OwnMon],
    dex: ShowdownDex,
    config: InvestmentConfig,
    spread_cache: dict[tuple, RandbatsSpread],
) -> Optional[DefenderStrikeAssessment]:
    move_id = normalize_id(token.action)
    defender_species_key = _species_key(context.defender_species)
    defender_key = belief_key(opponent, context.defender_species)
    base = DefenderStrikeAssessment(
        token_index=token_index,
        turn=token.turn,
        defender_key=defender_key,
        move_id=move_id,
        observed_fraction=token.damage_fraction,
    )

    if move_id == "struggle":
        return replace(base, disqualifiers=("struggle",))
    if move_id in UNMODELED_DAMAGE_MOVES:
        return replace(base, disqualifiers=("unmodeled-damage",))
    fixed_move = move_id in FIXED_EXACT_DAMAGE_MOVES
    info = dex.move_info(move_id)
    if not fixed_move and not move_id.startswith("hiddenpower"):
        if info is None:
            return replace(base, disqualifiers=("unknown-move",))
        if info.gen3_category not in {"Physical", "Special"}:
            return None  # status move: no damage channel at all
        if info.base_power <= 0 and move_id not in {"return", "flail", "reversal", "pursuit"}:
            return replace(base, disqualifiers=("no-base-power",))

    # No damage event: misses and negation outcomes carry no lattice evidence.
    if token.miss or token.damage_outcome in _NEGATION_OUTCOMES or token.damage_fraction <= 0:
        return replace(base, disqualifiers=("no-damage-event",))
    if token.called:
        return replace(base, disqualifiers=("called",))
    if token.ko:
        # The observation is clipped at the defender's remaining HP: lattice
        # membership is undefined (mirrors the CB non-KO requirement).
        return replace(base, disqualifiers=("ko-clipped",))
    if token.damage_outcome in _TRUNCATION_OUTCOMES:
        return replace(base, disqualifiers=("truncated-outcome",))
    if max(1, token.n_hits) != 1:
        return replace(base, disqualifiers=("multi-hit",))
    if token.transformed or context.attacker_transformed:
        return replace(base, disqualifiers=("transformed-attacker",))
    if context.defender_transformed:
        return replace(base, disqualifiers=("transformed-defender",))
    if context.attacker_type_changed or context.defender_type_changed:
        return replace(base, disqualifiers=("type-changed",))
    if context.attacker_item_mutated or context.defender_item_mutated:
        return replace(base, disqualifiers=("item-mutated",))
    if context.attacker_ability_overridden or context.defender_ability_overridden:
        return replace(base, disqualifiers=("ability-overridden",))

    own = own_by_species.get(_species_key(context.attacker_species))
    if own is None or not own.stats:
        return replace(base, disqualifiers=("unknown-attacker",))
    defender_info = dex.species_info(defender_species_key)
    if defender_info is None or not defender_info.base_stats:
        return replace(base, disqualifiers=("unknown-defender",))

    belief = next(
        (
            mon
            for mon in engine.snapshot().side(opponent)
            if _species_key(mon.species) == defender_species_key
        ),
        None,
    )
    if belief is None:
        return replace(base, disqualifiers=("no-belief",))
    variants = [CandidateVariant.from_mapping(payload) for payload in belief.candidate_variants]
    if not variants:
        return replace(base, disqualifiers=("no-candidates",))

    # Category / defense-stat resolution. Fixed exact-damage moves probe only the HP
    # denominator (the constant tests no defense stat), so their defense axis is None.
    fixed_value: Optional[int] = None
    if fixed_move:
        fixed_value = _FIXED_CONSTANT_DAMAGE.get(move_id, own.level)
        category = info.gen3_category if info is not None else None
        defense_stat_key = None
    elif move_id.startswith("hiddenpower"):
        own_hp_move = next((move for move in own.moves if move.startswith("hiddenpower")), None)
        own_hp_info = dex.move_info(own_hp_move) if own_hp_move else None
        category = own_hp_info.gen3_category if own_hp_info is not None else None
        if category not in {"Physical", "Special"}:
            return replace(base, disqualifiers=("unknown-category",))
        defense_stat_key = "def" if category == "Physical" else "spd"
    else:
        category = info.gen3_category if info is not None else None
        if category not in {"Physical", "Special"}:
            return replace(base, disqualifiers=("unknown-category",))
        defense_stat_key = "def" if category == "Physical" else "spd"
    base = replace(base, category=category, defense_stat_key=defense_stat_key)

    attacker = StrikeParticipant(
        species_key=_species_key(own.species),
        level=own.level,
        stats=own.stats,
        ability=normalize_id(own.ability or ""),
        item=normalize_id(own.item or ""),
        moves=own.moves,
    )

    evaluated: list[_EvaluatedDefender] = []
    ambiguous = False
    for variant in variants:
        spread = _variant_spread(variant, defender_species_key, dex, spread_cache)
        if spread is None:
            # An unevaluable candidate could be the true one: pinning among the rest
            # would be unsound, so the whole strike is discarded.
            return replace(base, disqualifiers=("no-computable-variant",))
        if fixed_move:
            rolls: tuple[int, ...] = (int(fixed_value),)
            variant_ambiguous = False
        else:
            damage = _strike_damage(
                attacker=attacker,
                defender=StrikeParticipant(
                    species_key=defender_species_key,
                    level=variant.level,
                    stats=spread.stats,
                    ability=variant.ability,
                    item=variant.item,
                    moves=variant.moves,
                ),
                defender_types=defender_info.types,
                observed_move=move_id,
                token=token,
                context=context,
                dex=dex,
                require_move_in_set=bool(own.moves),
                pinch_ambiguity_band=config.pinch_ambiguity_band,
                split_choice_band_baseline=False,
            )
            if damage is None or not damage.rolls:
                return replace(base, disqualifiers=("no-computable-strike",))
            rolls = damage.rolls
            variant_ambiguous = damage.ambiguous
        ambiguous = ambiguous or variant_ambiguous
        evaluated.append(_EvaluatedDefender(variant=variant, spread=spread, rolls=rolls, ambiguous=variant_ambiguous))

    if ambiguous:
        return replace(base, disqualifiers=("conditioning-ambiguity",))

    # Lattice-membership classification per candidate variant.
    consistent: list[_EvaluatedDefender] = []
    rejected: list[_EvaluatedDefender] = []
    margin_ambiguous = False
    for entry in evaluated:
        max_hp = int(entry.spread.stats.get("hp", 0))
        if max_hp <= 0:
            return replace(base, disqualifiers=("no-computable-variant",))
        observed_hp = token.damage_fraction * max_hp
        distance = min(abs(observed_hp - roll) for roll in entry.rolls)
        tolerance = config.lattice_tolerance_hp + config.fraction_granularity * max_hp
        if distance <= tolerance:
            consistent.append(entry)
        elif distance >= tolerance + config.rejection_margin_hp:
            rejected.append(entry)
        else:
            margin_ambiguous = True

    candidate_hp_values = tuple(sorted({int(entry.spread.stats["hp"]) for entry in evaluated}))
    consistent_hp_values = tuple(sorted({int(entry.spread.stats["hp"]) for entry in consistent}))
    if defense_stat_key is not None:
        candidate_defense_values = tuple(
            sorted({int(entry.spread.stats[defense_stat_key]) for entry in evaluated})
        )
        consistent_defense_values = tuple(
            sorted({int(entry.spread.stats[defense_stat_key]) for entry in consistent})
        )
    else:
        candidate_defense_values = ()
        consistent_defense_values = ()
    base = replace(
        base,
        candidate_hp_values=candidate_hp_values,
        candidate_defense_values=candidate_defense_values,
        consistent_hp_values=consistent_hp_values,
        consistent_defense_values=consistent_defense_values,
        margin_ambiguous=margin_ambiguous,
    )

    if not consistent:
        # Off-model: something unmodeled happened. Never evidence (precision guard).
        return replace(base, off_model=True, disqualifiers=("no-consistent-variant",))
    if margin_ambiguous:
        return replace(base, disqualifiers=("margin-ambiguity",))

    hp_pin: Optional[int] = None
    hp_pin_class: Optional[str] = None
    if len(consistent_hp_values) == 1 and len(candidate_hp_values) >= 2:
        hp_pin = consistent_hp_values[0]
        hp_pin_class = _classify_values({_hp_class_of(entry.spread) for entry in consistent})
    defense_pin: Optional[int] = None
    if len(consistent_defense_values) == 1 and len(candidate_defense_values) >= 2:
        defense_pin = consistent_defense_values[0]
    return replace(base, hp_pin=hp_pin, hp_pin_class=hp_pin_class, defense_pin=defense_pin)


def _defense_class(
    *, dex: ShowdownDex, species_key: str, level: int, stat_key: str, value: int
) -> Optional[str]:
    """Full (85 EV / 31 IV baseline) vs reduced (Hidden-Power IV override) defense."""
    info = dex.species_info(species_key)
    if info is None or not info.base_stats:
        return None
    baseline = gen3_stat(int(info.base_stats.get(stat_key, 0)), 31, 85, level)
    if value == baseline:
        return DEFENSE_CLASS_FULL
    if value < baseline:
        return DEFENSE_CLASS_REDUCED
    return None


# --- Belief narrowing (the conclusion's richer consumer). ---


def _surviving_variant_payloads(
    *,
    conclusion: InvestmentConclusion,
    candidate_variants: Sequence[Mapping[str, Any]],
    species_key: str,
    dex: ShowdownDex,
    spread_cache: dict[tuple, RandbatsSpread],
) -> tuple[Mapping[str, Any], ...]:
    """Candidate variants still consistent with every CONCLUDED axis for one defender.

    Returns the RAW payload mappings (not :class:`CandidateVariant`) because the belief
    engine matches on ``belief.variant_identity`` of the mappings it handed out — the same
    objects on both sides, so no normalizer can drift between them.

    Reuses :func:`_variant_spread`, i.e. the shared gen3 spread core the strike assessment
    already ran these variants through. Forking that computation here would let the pin and
    the narrowing disagree about which variant has which stat, which is the one way a sound
    exclusion turns into a wrong one.

    Returns ``()`` when nothing is concluded, when a variant is unevaluable (an unevaluable
    candidate could be the true one, so no exclusion is safe), or when the intersection is
    empty. The caller passes ``()`` straight through: the engine treats an empty survivor
    list as "no evidence", never as "eliminate everything".
    """

    hp_value = conclusion.hp_value
    defense_values = {
        stat: value
        for stat, value in conclusion.defense_values.items()
        if stat in {"def", "spd"}
    }
    if hp_value is None and not defense_values:
        return ()
    survivors: list[Mapping[str, Any]] = []
    for payload in candidate_variants:
        spread = _variant_spread(
            CandidateVariant.from_mapping(payload), species_key, dex, spread_cache
        )
        if spread is None:
            return ()
        if hp_value is not None and int(spread.stats.get("hp", 0)) != hp_value:
            continue
        if any(int(spread.stats.get(stat, -1)) != value for stat, value in defense_values.items()):
            continue
        survivors.append(payload)
    return tuple(survivors)


@dataclass
class _InferenceState:
    """Shared accrual state between the batch entry point and the live tracker."""

    ledgers: dict[str, _DefenderLedger] = field(default_factory=dict)
    strikes: list[DefenderStrikeAssessment] = field(default_factory=list)
    token_codes: dict[int, float] = field(default_factory=dict)

    def clone(self) -> "_InferenceState":
        return _InferenceState(
            ledgers={key: ledger.clone() for key, ledger in self.ledgers.items()},
            strikes=list(self.strikes),
            token_codes=dict(self.token_codes),
        )

    def ledger(self, defender_key: str) -> _DefenderLedger:
        return self.ledgers.setdefault(defender_key, _DefenderLedger())

    def apply(
        self,
        assessment: DefenderStrikeAssessment,
        *,
        dex: ShowdownDex,
        defender_level: Optional[int],
        config: InvestmentConfig,
    ) -> None:
        self.strikes.append(assessment)
        if not assessment.disqualifiers and not assessment.off_model:
            ledger = self.ledger(assessment.defender_key)
            rejected_hp = tuple(
                value
                for value in assessment.candidate_hp_values
                if value not in assessment.consistent_hp_values
            )
            ledger.hp.observe(
                pin_value=assessment.hp_pin,
                pin_class=assessment.hp_pin_class,
                rejected_values=rejected_hp,
                turn=assessment.turn,
                required=config.required_pin_strikes,
            )
            if assessment.defense_stat_key is not None:
                rejected_defense = tuple(
                    value
                    for value in assessment.candidate_defense_values
                    if value not in assessment.consistent_defense_values
                )
                axis = ledger.defense_axis(assessment.defense_stat_key)
                defense_class: Optional[str] = None
                if assessment.defense_pin is not None and defender_level is not None:
                    defense_class = _defense_class(
                        dex=dex,
                        species_key=assessment.defender_key.split(":", 1)[1],
                        level=defender_level,
                        stat_key=assessment.defense_stat_key,
                        value=assessment.defense_pin,
                    )
                axis.observe(
                    pin_value=assessment.defense_pin,
                    pin_class=defense_class,
                    rejected_values=rejected_defense,
                    turn=assessment.turn,
                    required=config.required_pin_strikes,
                )
        # As-of-strike code (mirrors the CB bit): EVERY assessed strike token of a
        # concluded defender carries the code, disqualified strikes included.
        existing = self.ledgers.get(assessment.defender_key)
        if existing is not None:
            code = conclusion_column_code(existing.conclusion(assessment.defender_key))
            if code != 0.0:
                self.token_codes[assessment.token_index] = code

    def conclusions(self) -> dict[str, InvestmentConclusion]:
        return {key: ledger.conclusion(key) for key, ledger in self.ledgers.items()}


def infer_investment(
    replay: ShowdownReplayState,
    *,
    perspective_slot: str,
    own_team: Sequence[OwnMon],
    dex: ShowdownDex,
    set_source: Any = None,
    config: InvestmentConfig | None = None,
    format_id: str = "gen3randombattle",
    simulator_revision: str | None = None,
) -> InvestmentInference:
    """Run the defender-side investment inference for one perspective over a replay.

    Mirrors :func:`pokezero.tier2.infer_tier2`'s evaluation timing: each of OUR strikes
    is assessed against the belief state after ingesting the public events up to the
    next declared action (the strike's own protocol chunk included).
    """
    config = config or InvestmentConfig()
    if perspective_slot not in {"p1", "p2"}:
        raise ValueError(f"perspective_slot must be 'p1' or 'p2', got {perspective_slot!r}.")
    opponent = _other(perspective_slot)

    fold = _fold_replay(replay, perspective_slot=perspective_slot)
    raw_lines = tuple(event.raw_line for event in replay.public_events)
    contexts = _strike_contexts(raw_lines)
    own_by_species = {_species_key(mon.species): mon for mon in own_team}

    # The ledger replays the rules of the simulator revision that wrote ``replay``.
    engine = PublicBattleBeliefEngine(
        format_id=format_id, set_source=set_source, simulator_revision=simulator_revision
    )
    events = replay.public_events
    fed = 0
    spread_cache: dict[tuple, RandbatsSpread] = {}
    state = _InferenceState()
    defender_levels: dict[str, int] = {}

    windows = list(fold.windows)
    for index, (token, window) in enumerate(zip(fold.tokens, windows)):
        feed_until = windows[index + 1].event_index if index + 1 < len(windows) else len(events)
        while fed < feed_until:
            engine.ingest_event(events[fed])
            fed += 1
        if token.kind != TOKEN_KIND_MOVE or token.actor_slot != perspective_slot:
            continue
        context = contexts.get(window.event_index)
        if context is None or not context.defender_species:
            continue
        assessment = _assess_defender_strike(
            token=token,
            token_index=index,
            context=context,
            engine=engine,
            opponent=opponent,
            own_by_species=own_by_species,
            dex=dex,
            config=config,
            spread_cache=spread_cache,
        )
        if assessment is None:
            continue
        defender_level = _defender_level(
            engine, opponent, context.defender_species, defender_levels
        )
        state.apply(assessment, dex=dex, defender_level=defender_level, config=config)

    while fed < len(events):
        engine.ingest_event(events[fed])
        fed += 1

    return InvestmentInference(
        perspective_slot=perspective_slot,
        opponent_slot=opponent,
        strikes=tuple(state.strikes),
        conclusions=state.conclusions(),
        token_codes=dict(state.token_codes),
    )


def _defender_level(
    engine: PublicBattleBeliefEngine,
    opponent: str,
    defender_species: str,
    cache: dict[str, int],
) -> Optional[int]:
    key = _species_key(defender_species)
    cached = cache.get(key)
    if cached is not None:
        return cached
    belief = next(
        (mon for mon in engine.snapshot().side(opponent) if _species_key(mon.species) == key),
        None,
    )
    if belief is None:
        return None
    for payload in belief.candidate_variants:
        level = payload.get("level")
        if isinstance(level, int) and level > 0:
            cache[key] = level
            return level
    return None


class InvestmentLiveTracker:
    """Incremental live consumer: accrues defender-side investment conclusions.

    The per-battle sibling of :class:`pokezero.tier2.Tier2LiveTracker` — shares the
    caller's belief engine, folds each protocol line once, and assesses each of OUR
    move tokens once at the first ``observe`` call that sees it. ``token_codes`` maps
    token indices to the reserved investment-column code as of that strike (monotone).

    With ``narrow_belief_candidates`` the conclusions ALSO feed
    :meth:`PublicBattleBeliefEngine.narrow_candidate_variants`, which is the strictly
    richer consumer: a narrowing moves the candidate-set count, the uncertainty, and the
    possible items/moves/abilities on every opponent-mon token, and sharpens every sampled
    search world — instead of projecting the same evidence onto one +/-1 scalar column.
    Default OFF: narrowing perturbs belief-derived columns under EVERY schema, so a
    pipeline that has not opted in must stay byte-identical.
    """

    def __init__(
        self,
        *,
        perspective_slot: str,
        own_team: Sequence[OwnMon],
        dex: ShowdownDex,
        config: InvestmentConfig | None = None,
        narrow_belief_candidates: bool = False,
    ) -> None:
        if perspective_slot not in {"p1", "p2"}:
            raise ValueError(f"perspective_slot must be 'p1' or 'p2', got {perspective_slot!r}.")
        self._perspective = perspective_slot
        self._opponent = _other(perspective_slot)
        self._own_by_species = {_species_key(mon.species): mon for mon in own_team}
        self._dex = dex
        self._config = config or InvestmentConfig()
        self._narrow_belief_candidates = bool(narrow_belief_candidates)
        self._fold = _IncrementalContextFold()
        self._spread_cache: dict[tuple, RandbatsSpread] = {}
        self._state = _InferenceState()
        self._defender_levels: dict[str, int] = {}
        self._assessed_until = 0
        # Monotone count of narrowings that actually CHANGED the shared belief engine.
        # Diagnostic only. An earlier caller watched this to re-derive a belief view it
        # believed stale; that block was dead -- pins are applied only from the belief
        # engine's own summarize path -- and has been removed.
        self._belief_narrowings = 0

    def clone(self) -> "InvestmentLiveTracker":
        """Clone accumulated public evidence for one independent search branch."""

        cloned = InvestmentLiveTracker.__new__(InvestmentLiveTracker)
        cloned._perspective = self._perspective
        cloned._opponent = self._opponent
        cloned._own_by_species = self._own_by_species
        cloned._dex = self._dex
        cloned._config = self._config
        cloned._narrow_belief_candidates = self._narrow_belief_candidates
        cloned._fold = self._fold.clone()
        cloned._spread_cache = dict(self._spread_cache)
        cloned._state = self._state.clone()
        cloned._defender_levels = dict(self._defender_levels)
        cloned._assessed_until = self._assessed_until
        cloned._belief_narrowings = self._belief_narrowings
        return cloned

    @property
    def narrow_belief_candidates(self) -> bool:
        return self._narrow_belief_candidates

    @property
    def belief_narrowing_count(self) -> int:
        """How many narrowings have actually changed the shared engine's candidate sets."""

        return self._belief_narrowings

    @property
    def token_codes(self) -> dict[int, float]:
        return dict(self._state.token_codes)

    @property
    def conclusions(self) -> dict[str, InvestmentConclusion]:
        return self._state.conclusions()

    def observe(
        self,
        replay: ShowdownReplayState,
        tokens: Sequence[TransitionToken],
        belief_engine: PublicBattleBeliefEngine,
    ) -> dict[int, float]:
        """Assess any new own strikes; returns the current token-code mapping.

        ``tokens`` must be the transition extraction for the same ``replay``;
        ``belief_engine`` is the caller's persistent engine, already fed through the
        replay's boundary (the same live-vs-batch evidence-monotone caveat as the
        Tier-2 tracker: the live boundary may carry strictly more belief evidence).
        """
        raw_lines = tuple(event.raw_line for event in replay.public_events)
        self._fold.process(raw_lines)
        if len(self._fold.token_line_indices) != len(tokens):
            raise ValueError(
                "transition tokens do not align with the tracker's protocol fold "
                f"({len(tokens)} tokens vs {len(self._fold.token_line_indices)} action lines)."
            )
        for index in range(self._assessed_until, len(tokens)):
            token = tokens[index]
            if token.kind != TOKEN_KIND_MOVE or token.actor_slot != self._perspective:
                continue
            context = self._fold.contexts.get(self._fold.token_line_indices[index])
            if context is None or not context.defender_species:
                continue
            assessment = _assess_defender_strike(
                token=token,
                token_index=index,
                context=context,
                engine=belief_engine,
                opponent=self._opponent,
                own_by_species=self._own_by_species,
                dex=self._dex,
                config=self._config,
                spread_cache=self._spread_cache,
            )
            if assessment is None:
                continue
            defender_level = _defender_level(
                belief_engine, self._opponent, context.defender_species, self._defender_levels
            )
            self._state.apply(
                assessment, dex=self._dex, defender_level=defender_level, config=self._config
            )
            if self._narrow_belief_candidates:
                self._narrow(belief_engine, assessment.defender_key, context.defender_species)
        self._assessed_until = len(tokens)
        return dict(self._state.token_codes)

    def _narrow(
        self,
        belief_engine: PublicBattleBeliefEngine,
        defender_key: str,
        defender_species: str,
    ) -> None:
        """Push this defender's standing conclusions into the belief candidate set.

        Called after every assessed strike of the defender rather than only at the moment
        an axis freezes, which makes it IDEMPOTENT and self-healing: re-deriving survivors
        from an already-narrowed set yields the same set, and
        ``narrow_candidate_variants`` returns False without touching the pin. That matters
        under search cloning — a branch whose engine somehow lacked the pin re-acquires it
        from the ledger it cloned, and a branch whose engine already has it does nothing.
        """

        ledger = self._state.ledgers.get(defender_key)
        if ledger is None:
            return
        conclusion = ledger.conclusion(defender_key)
        if conclusion.hp_value is None and not conclusion.defense_values:
            return
        species_key = _species_key(defender_species)
        belief = next(
            (
                mon
                for mon in belief_engine.snapshot().side(self._opponent)
                if _species_key(mon.species) == species_key
            ),
            None,
        )
        if belief is None:
            return
        survivors = _surviving_variant_payloads(
            conclusion=conclusion,
            candidate_variants=belief.candidate_variants,
            species_key=species_key,
            dex=self._dex,
            spread_cache=self._spread_cache,
        )
        # An empty survivor list is passed through unchanged: the engine's refusal
        # asymmetry treats it as "no evidence", never as "eliminate every variant".
        if belief_engine.narrow_candidate_variants(
            defender_key, survivors, reason="investment-lattice"
        ):
            self._belief_narrowings += 1
