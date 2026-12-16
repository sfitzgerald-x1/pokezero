"""Versioned fixed-shape observation contract."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from .actions import ACTION_COUNT

# v2 (the WS-1 C one-way break, docs/observation_compression_design.md + corrections layer):
# window_size=1 snapshots, the 24 recent-event tokens are dropped, and the token sequence gains
# an opponent-tendency-stats token plus a 128-slot transition-token block (K in tokens, corrections item 11).
# Checkpoints trained under v1 must load-and-refuse; replay them from their pinned tag
# (docs/model_versioning.md).
OBSERVATION_SCHEMA_VERSION_V2 = "pokezero.observation.v2"
# v2.1 (checkpoint-driven, NOT a one-way door): defender identity on move transition tokens,
# per-bucket revealed-move PP-validity bits, active-mon substitute HP fraction; the investment
# reserve carries forward. Unlike the v1->v2 break, v2 stays a fully supported encode mode for
# as long as live v2 training runs produce checkpoints: the schema version + numeric width
# resolve from each loaded checkpoint's model_config (feature_masks_from_model_config /
# env_config_from_checkpoint_provenance latch family), so v2 checkpoints keep scoring through every
# harness while fresh trains stamp v2.1.
OBSERVATION_SCHEMA_VERSION_V2_1 = "pokezero.observation.v2.1"
# v2.2 (checkpoint-driven, third entry in the same dual-schema table): TURN-MERGED transition
# tokens — the transition block carries one token per turn/lead/replacement phase with two
# ordered sub-blocks (speed order explicit, negated/absent declarations representable) instead
# of one token per declared action. All v2.1 blocks (defender identity semantics, PP-validity
# bits, sub HP, per-mon pinned Tier-2 bits) carry forward; the appended second-sub-block
# columns extend the v2.1 census. Same resolution mechanism: the schema an env encodes comes
# from the loaded checkpoint's stamped model_config, so v2/v2.1 artifacts stay first-class.
# K BUDGET UNIT CHANGE (loud): the transition budget flag counts TOKENS in every schema, but
# a v2.2 token covers a WHOLE TURN — the v2/v2.1 K=64 horizon (~32 turns) is budget=32 under
# v2.2; an unchanged K roughly doubles the temporal horizon.
OBSERVATION_SCHEMA_VERSION_V2_2 = "pokezero.observation.v2.2"
# v3 (checkpoint-driven, fourth entry in the same dual-schema table; docs/observation_v3_spec.md):
# the v2.2 turn-merged semantic surface plus the documented V3 public signals, reorganized into a
# grouped 155-column numeric layout after removing 14 evidence-backed unreachable fields, with a
# 64-row turn-history tail. The private writer surface remains an encoder implementation detail;
# all consumers use the public V3 layout. Every v2.2 artifact retains its frozen output and
# checkpoint-driven resolution. V3 is NOT the fresh default until the Rust fold encoder mirrors it
# and the golden corpus regenerates at v3.
OBSERVATION_SCHEMA_VERSION_V3 = "pokezero.observation.v3"
# v4 (checkpoint-driven, fifth entry in the same table; docs/observation_v4_spec.md): the k0
# FEATURE PACK. V4 keeps the whole v3 semantic surface and adds enumerated CURRENT-STATE columns
# for public facts that previously reached only the search world, or only the history region:
# opponent forced recharge, per-side last executed move, Truant loaf phase, the currently TRACED
# ability, last-round damage dealt/taken, and the entry-hazard credit / expected-value pair
# (docs/k0-feature-pack-plan.md Parts A and B). The motivating question is whether a pure-Markov
# k0 policy (transition_token_budget=0) can match a k1 one once the facts k1's single history row
# was carrying are named as current state.
# V4 also RETIRES the two live PINNED TIER-2 current-state columns: NUMERIC_TIER2_CB_PINNED
# (writer 138) and NUMERIC_TIER2_INVESTMENT_PINNED (writer 139). Both conclusions now narrow the
# belief candidate set instead (ObservationFeatureMasks.investment_belief_narrowing) — the
# attacker-side Choice Band conclusion to that mon's Choice Band variants, the defender-side
# investment pin to the variants matching its stat lattice — which moves the candidate-set-count
# and uncertainty columns present in every schema plus the possible_items/moves/abilities
# surfaces. That is a strictly richer surface than 139's lossy +/-1 / +/-0.5 class projection or
# 138's single bit, both of which discard which SETS remain and hence what else the mon has.
# v2.1/v2.2/v3 keep both columns: their checkpoints have them in their input layout. Retiring
# them at v4 is a clean census edit while v4 is unlaunched, and a loud schema break afterwards.
# NEW CONTRACT, NEW ARMS: v4 SHRINKS BOTH public censuses — numeric 132 vs v3's 155, categorical
# 41 vs 51 — because dropping the transition-history region and columns 138/139 removes more
# slots (34 + 2 numeric, 12 categorical) than the feature pack adds (13 numeric, 2 categorical).
# The private WRITER surface grows; the public census does not, and the census is what every
# check below compares. So a v4
# checkpoint can never share a cache, an env, or a run with a v3 one. That is enforced at every
# layer (schema validation, an encode-time census EXACT match at v4 — a floor cannot catch a
# census that shrinks, and BOTH v4 censuses shrink, so both exact matches are load-bearing,
# which is why v4 is exact where v3/v2.2 still floor — the checkpoint-provenance latch, the
# search-lane contract pin) exactly as the v2->v2.1->v2.2->v3 breaks were.
OBSERVATION_SCHEMA_VERSION_V4 = "pokezero.observation.v4"
# The CURRENT schema: what fresh artifacts (new trains, checkpoint-free encodes) are stamped
# with. Loading a checkpoint always overrides this default with the checkpoint's own schema.
# v4 took the default slot from v2.2 (2026-08-13). v2.2 had held it since 2026-07-08, when the
# schedule-uncompressed A/B reads put the turn-merged arm at or above v2.1/v2 on every yardstick;
# v2.2/v2.1/v2/v3 artifacts all remain first-class via the checkpoint-driven latch, which
# overrides this line for anything that loads a checkpoint.
#
# ROTATING THIS LINE IS NOT A ONE-LINE CHANGE, and the sequence that established that is worth
# recording here because the next rotation will look equally cheap. Split out of a 42-file branch,
# this line alone broke 41 tests. They were not 41 defects: FOUR dataclass field defaults read
# this global, and a dataclass default is frozen at class-definition time, so every config that
# did not name its schema silently re-aimed the moment this line moved --
# `ObservationSpec.schema_version` (#1244), `PokeZeroObservationV0.schema_version` (#1244),
# `TransformerPolicyConfig.observation_schema_version` (#1251), and
# `LocalShowdownConfig.observation_spec` (#1252). Each named its own schema instead, taking the
# count 41 -> 29 -> 15, and this PR's invariants plus two consumer fixes here and the six in #1255 took 15 to
# ZERO -- measured by set equality against main, same command and same crate.
#
# WHAT THE FOUR NAMINGS DID NOT DO, and it is the thing a future reader most needs: all four
# stamp defaults still say v2.2 (observation.py's two, neural_policy.py's, local_showdown.py's)
# while this line says v4. So a `rollout collect` with no flag stamps v2.2, and a `neural train`
# with no flag stamps v4 -- WHAT A FRESH ARTIFACT GETS DEPENDS ON THE ENTRYPOINT. Chaining them
# flagless is refused loudly (cross-schema at the cache/model check), not silently. Re-aiming
# those four to v4 is the deliberate follow-up that naming them was for.
# `scripts/schema_default_ledger.py` is the census of what still reads this
# global -- run that script for the count, which is frozen by
# tests/test_schema_default_ledger.py so it can only shrink -- and
# `scripts/schema_rotation_drill.sh` is the instrument that measures a rotation's blast radius
# before it lands.
OBSERVATION_SCHEMA_VERSION = OBSERVATION_SCHEMA_VERSION_V4
SUPPORTED_OBSERVATION_SCHEMA_VERSIONS = (
    OBSERVATION_SCHEMA_VERSION_V2,
    OBSERVATION_SCHEMA_VERSION_V2_1,
    OBSERVATION_SCHEMA_VERSION_V2_2,
    OBSERVATION_SCHEMA_VERSION_V3,
    OBSERVATION_SCHEMA_VERSION_V4,
)
# Turn-merged transition-surface family: schemas whose transition block carries
# pokezero.turn_merged.TurnMergedToken rows — their encode requires
# normalize_for_player(include_turn_merged=True) and a vocabulary built with
# include_turn_merged=True. v3 extends v2.2 without changing that surface, so every
# ``schema == V2_2`` include_turn_merged/vocab latch is a membership test on this tuple.
# V4 is deliberately ABSENT: it carries no transition region at all, so it needs neither the
# turn-merged token stream nor the tt_phase/tt2_* vocabulary families.
TURN_MERGED_OBSERVATION_SCHEMA_VERSIONS = (
    OBSERVATION_SCHEMA_VERSION_V2_2,
    OBSERVATION_SCHEMA_VERSION_V3,
)
# V3-lineage family: schemas whose numeric surface is the GROUPED projection of the private
# writer rows (rather than the frozen legacy positions) and which write the v3 public signals.
# V4 extends the projection with its own columns; every ``schema == V3`` writer gate is a
# membership test on this tuple.
GROUPED_LAYOUT_OBSERVATION_SCHEMA_VERSIONS = (
    OBSERVATION_SCHEMA_VERSION_V3,
    OBSERVATION_SCHEMA_VERSION_V4,
)
# k0-feature-pack family: schemas whose encode emits the pack's two categorical families (the
# last-executed-move switch sentinel and ``ability:<id>`` for the current Trace copy). Those rows
# change the vocabulary SIZE, hence every embedding table's shape, so the vocabulary builder takes
# them as an opt-in latch (``gen3_category_vocabulary(include_feature_pack_v4=...)``) exactly as it
# does the turn-merged families — and this tuple is what every such latch tests.
FEATURE_PACK_OBSERVATION_SCHEMA_VERSIONS = (OBSERVATION_SCHEMA_VERSION_V4,)

# Schemas using v3's numeric projection. Exists so `numeric_index_for_schema` can ask a PROPERTY
# ("which projection does this schema use") instead of naming a version -- the identity form
# silently routed any unlisted schema to the UNPROJECTED legacy path, returning
# wrong-but-plausible indices rather than raising.
V3_PROJECTION_OBSERVATION_SCHEMA_VERSIONS = (OBSERVATION_SCHEMA_VERSION_V3,)

# Schemas carrying the v2.1 block set forward: the PP-validity bits and substitute HP. Everything
# except v2. Named as a lineage because that is what the encode gate means; it was previously
# spelled as a three-term disjunction over other gates, which is the same set stated in a form no
# future schema can join.
#
# NOT the per-mon pinned Tier-2 conclusions, which an earlier version of this comment listed. v4
# RETIRES those -- `showdown.py` spells the exclusion `schema_v2_1 and not schema_v4` and says so
# explicitly ("RETIRED AT V4 (and only at v4) ... that flag means 'carries the v2.1 blocks' and v4
# inherits it for the PP-validity bits and sub HP"). The membership was right and the stated RULE
# was wrong, which is the worse of the two errors here: the set can be checked against the tuple,
# but a v6 author deciding whether their schema joins this lineage has only the rule to go on, and
# this comment is the place that decision gets made. Inherited from the old inline gate comment,
# where it was an aside; promoting it to a definition is what made it load-bearing.
V2_1_LINEAGE_OBSERVATION_SCHEMA_VERSIONS = (
    OBSERVATION_SCHEMA_VERSION_V2_1,
    OBSERVATION_SCHEMA_VERSION_V2_2,
    OBSERVATION_SCHEMA_VERSION_V3,
    OBSERVATION_SCHEMA_VERSION_V4,
)

def schema_with(
    *,
    transition_region: bool | None = None,
    turn_merged: bool | None = None,
    grouped_layout: bool | None = None,
    feature_pack: bool | None = None,
) -> str:
    """Return the newest supported schema having the requested properties.

    Say what you NEED, not "whatever is currently default". A test that wants a history-window
    budget needs a schema with a transition region -- it does not care which one, and it must
    not silently become a v4 test (no region at all) the day the default rotates. That silent
    re-aiming is the defect class this function exists to remove: it is what made a one-line
    default rotation break 94 tests, and what hid two real production bugs (#1227 token_count,
    #1228 feature widths) until the default finally moved.

    Newest-first so a caller tracks forward as schemas land, rather than pinning the oldest
    match forever. Raises rather than returning a default when nothing matches: an unsatisfiable
    property set is an authorship error, and returning "the default" is exactly the behaviour
    being retired.

    Use a named version constant instead when the subject genuinely IS one version -- a
    v2.2-census assertion wants `OBSERVATION_SCHEMA_VERSION_V2_2`, not a property query.
    """
    wanted = {
        "transition_region": transition_region,
        "turn_merged": turn_merged,
        "grouped_layout": grouped_layout,
        "feature_pack": feature_pack,
    }
    # Keyword-only with no **kwargs, deliberately: a `**_ignored` signature would silently drop a
    # misspelled constraint (`turn_mergd=False`) and return a schema that does not satisfy what
    # the caller asked for -- a quieter version of the very defect this function replaces.
    if all(v is None for v in wanted.values()):
        raise ValueError(
            "schema_with() needs at least one property. With none, it would be a spelling of "
            "'the current default', which is the conflation this function exists to remove."
        )
    for version in reversed(SUPPORTED_OBSERVATION_SCHEMA_VERSIONS):
        have = {
            "transition_region": REPLAY_TRANSITION_TOKEN_COUNTS_BY_SCHEMA[version] > 0,
            "turn_merged": version in TURN_MERGED_OBSERVATION_SCHEMA_VERSIONS,
            "grouped_layout": version in GROUPED_LAYOUT_OBSERVATION_SCHEMA_VERSIONS,
            "feature_pack": version in FEATURE_PACK_OBSERVATION_SCHEMA_VERSIONS,
        }
        if all(v is None or have[k] is v for k, v in wanted.items()):
            return version
    asked = ", ".join(f"{k}={v}" for k, v in wanted.items() if v is not None)
    raise ValueError(
        f"no supported observation schema has {asked}. Supported: "
        f"{', '.join(SUPPORTED_OBSERVATION_SCHEMA_VERSIONS)}."
    )

LEGACY_OBSERVATION_SCHEMA_VERSIONS = ("pokezero.observation.v1",)
# Sentinel for artifacts whose payload carries NO observation schema version. For a one-way
# door, absent means unknown/legacy and must refuse — never "assume current spec".
UNVERSIONED_OBSERVATION_SCHEMA = "pokezero.observation.unversioned"
SHOWDOWN_PLAYER_SLOTS = ("p1", "p2")
FIELD_TOKEN_COUNT = 1
SELF_POKEMON_TOKEN_COUNT = 6
OPPONENT_POKEMON_TOKEN_COUNT = 6
ACTION_CANDIDATE_TOKEN_COUNT = ACTION_COUNT
# One opponent-tendency-stats token carries the global tendency (count, opportunity) pairs (design doc "Encoding").
OPPONENT_TENDENCY_STATS_TOKEN_COUNT = 1
# Historical name consumed by the committed V2.2 token-format generator.
STATS_TOKEN_COUNT = OPPONENT_TENDENCY_STATS_TOKEN_COUNT
# Transition-token slot budget: 128 tokens ≈ 64 turns of ordered history, truncated oldest-first
# (the truncated prefix is what the unbounded aggregates have already absorbed). The K ∈ {16-turn}
# ablation arm masks the budget down via config (ObservationFeatureMasks) — not a spec change.
TRANSITION_TOKEN_COUNT = 128
# V3 shortens only the physical turn-merged history tail. The legacy constant above remains the
# frozen V2/V2.1/V2.2 capacity and the maximum accepted feature-mask value for old checkpoints.
V3_TRANSITION_TOKEN_COUNT = 64
# V4 REMOVES THE HISTORY REGION ENTIRELY — the plan's stated end goal ("full region trim, no
# synthesized history in search worlds, the simplest observation contract"). Not a budget of
# zero over a region that still exists: the tokens, the history numeric group, and the
# turn-merged categorical families are all gone from the contract. What the history rows were
# carrying is either named as current state by the feature pack or deliberately dropped.
#
# Consequences that make this more than a mask: the sequence is 23 tokens instead of 87, so
# every forward is ~3.8x shorter; there is no transition_token_budget knob to mis-set; and a
# v4 checkpoint cannot silently be fed synthesized history, because there is nowhere to put it.
V4_TRANSITION_TOKEN_COUNT = 0

REPLAY_TRANSITION_TOKEN_COUNTS_BY_SCHEMA: dict[str, int] = {
    OBSERVATION_SCHEMA_VERSION_V2: TRANSITION_TOKEN_COUNT,
    OBSERVATION_SCHEMA_VERSION_V2_1: TRANSITION_TOKEN_COUNT,
    OBSERVATION_SCHEMA_VERSION_V2_2: TRANSITION_TOKEN_COUNT,
    OBSERVATION_SCHEMA_VERSION_V3: V3_TRANSITION_TOKEN_COUNT,
    OBSERVATION_SCHEMA_VERSION_V4: V4_TRANSITION_TOKEN_COUNT,
}



@dataclass(frozen=True)
class ObservationSpec:
    """Uniform token feature widths for efficient batching.

    Different token sections use different feature subsets; unused categorical
    or numeric columns should be padded by the encoder.

    ``schema_version`` keys the encoder's schema-conditional blocks (the v2.1 columns are
    written only under a v2.1 spec) and is stamped onto every encoded observation, so the
    numeric census and the version travel together — never a global constant the shapes
    silently drift away from.
    """

    categorical_feature_count: int
    numeric_feature_count: int
    opponent_tendency_stats_token_count: int = OPPONENT_TENDENCY_STATS_TOKEN_COUNT
    transition_token_count: int = TRANSITION_TOKEN_COUNT
    # v2.2 by NAME, not the global default. Every other default on this dataclass is a v2-family
    # constant -- `transition_token_count` is `TRANSITION_TOKEN_COUNT` (128) and `token_count` is
    # computed from the v2-family module constants above -- so a hand-built spec has a v2.2 SHAPE
    # whatever this field says. Taking the global default here therefore stamps whatever schema
    # currently holds the default slot onto a v2.2-shaped object, and `validate()` accepts it:
    # the incoherence is silent. Under a v4 default that is a spec claiming 41/132/23 while
    # carrying 51/155/151.
    #
    # Real v3/v4 specs come from `REPLAY_OBSERVATION_SPECS_BY_SCHEMA`, which passes
    # `schema_version` explicitly, so this default is reached only by CONSTRUCTING a spec by hand.
    # "Only in tests" would be wrong: `teacher_scenarios._observation` does exactly that, and is
    # reachable from the `pokezero-bootstrap` CLI via bootstrap.py. Which strengthens the case --
    # a default that has to be remembered is one a production path can get wrong too.
    schema_version: str = OBSERVATION_SCHEMA_VERSION_V2_2

    @property
    def token_count(self) -> int:
        return (
            FIELD_TOKEN_COUNT
            + SELF_POKEMON_TOKEN_COUNT
            + OPPONENT_POKEMON_TOKEN_COUNT
            + ACTION_CANDIDATE_TOKEN_COUNT
            + self.opponent_tendency_stats_token_count
            + self.transition_token_count
        )


@dataclass(frozen=True)
class ObservationFeatureMasks:
    """Ablation-arm feature masks (config, NOT spec — shapes and version are unchanged).

    Masked-off content is zeroed and attention-masked at encode time, so an arm trains and
    evaluates on the same spec version with the block simply dark:

    - ``opponent_tendency_stats_block``: the opponent-tendency-stats token + the per-opponent-mon tendency triple.
    - ``exact_state``: the exact-state layer (PP-ledger fractions, sleep/duration counters,
      sleep-clause / trapper / pending-Wish bits, computed expected stats).
    - ``transition_token_budget``: how many of the most recent transition tokens are filled
      (32 tokens = the K=16-turn ablation arm); the remaining slots stay zero + masked.
      UNIT NOTE: under schema v2.2 (turn-merged) each transition token is a WHOLE TURN,
      so the same number roughly doubles the temporal horizon — the v2/v2.1 K=64
      horizon is budget=32 under v2.2.
    - ``tier2_residuals``: whether transition tokens that CARRY Tier-2 residuals (populated
      by ``pokezero.tier2`` behind PR D's precision gate) write the reserved
      residual/validity slots. Tokens from the plain extraction path carry none, so the
      slots stay 0.0 either way for pipelines that never run the Tier-2 inference.
    - ``tier2_investment``: whether tokens carrying defender-side investment conclusions
      (populated by ``pokezero.investment`` behind ITS precision gate) write the reserved
      investment slot. A SEPARATE switch from ``tier2_residuals`` because the provenance
      differs: checkpoints trained after #505 but before the investment channel latched
      residuals live while the investment column was constant zero — one switch could not
      mask investment off for them without also darkening residuals. Default False until
      v2.1 training adopts the column; pre-v2.1 pipelines encode byte-identically.
    - ``feature_pack_last_move``: whether the v4 k0 feature pack writes its A2 column, the
      ACTIVE mon's last executed move (``CATEGORY_LAST_USED_MOVE``). Default True — the pack
      is whole unless an arm deliberately ablates it.

      This exists because A2 is the pack's LARGEST single surface, and the k0-feature-pack
      plan's arm design is exactly ``k0+pack`` against ``k0+pack+lastmove``: two arms whose
      only difference is this column, so the read attributes whatever moves to A2 rather than
      to "the pack" as a bundle. Inert under every schema below v4, where the column does not
      exist — so toggling it can never perturb a v2.x/v3 encode.
    - ``investment_belief_narrowing``: whether a defender-side investment CONCLUSION also
      narrows that mon's belief candidate variants (``pokezero.investment`` calling
      ``PublicBattleBeliefEngine.narrow_candidate_variants``). Default False.

      NOT the same axis as ``tier2_investment``, which governs a COLUMN. This switch changes
      BELIEF STATE, and the belief state feeds columns that exist in EVERY schema —
      ``NUMERIC_CANDIDATE_SET_COUNT`` (5) and ``NUMERIC_UNCERTAINTY`` (6) on every
      opponent-mon token, plus the possible-items/moves/abilities counts and every sampled
      search world. So unlike every other mask here, turning this on is not an ablation of
      something already written: it perturbs encodes that v2/v2.1/v2.2/v3/v4 checkpoints were
      all trained against. Default OFF keeps them byte-identical; an arm that wants the
      richer belief opts in explicitly and trains fresh.

      Narrowing needs the investment inference to be RUNNING, so it is gated on
      ``tier2_residuals`` and the candidate-set source exactly as the tracker is; it does
      NOT require ``tier2_investment``, because the column and the belief write are
      independent consumers of the same conclusion.
    - ``item_belief_narrowing``: whether PROTOCOL-CERTAIN item facts narrow that mon's belief
      candidate variants. Two members so far, both inside ``pokezero.belief``: the ORIGINAL
      held item named by a Knock Off / Trick stays a variant-matching key after the mutation
      (``RevealedPokemonBelief.original_public_item``), and a mon that selects two different
      moves in one stay on the field has Choice Band ruled out (the ``choicelock`` volatile
      forbids it). Default False.

      A SIBLING of ``investment_belief_narrowing``, not a reuse of it, for three reasons.
      The evidence class differs: those are precision-gated statistical inferences over
      damage rolls with a real false-pin risk, these are certainties read straight off the
      protocol with no gate to design. The dependencies differ: the investment switch is
      correctly gated on ``tier2_residuals`` because without the inference running there is
      nothing to narrow with, while these need only the candidate-set source — riding the
      tier2 channel would make them silently inert on a k0 arm for no mechanical reason.
      And arm attribution needs them separable: bundled, a run that moved could not say
      which channel moved it.

      What it shares with ``investment_belief_narrowing`` is the reason for the default.
      Belief state feeds ``NUMERIC_CANDIDATE_SET_COUNT`` (5) and ``NUMERIC_UNCERTAINTY`` (6),
      frozen legacy positions present in EVERY schema, plus the possible-items/moves/abilities
      counts and every sampled search world. Turning this on is not an ablation of something
      already written — it perturbs encodes that every existing checkpoint trained against.
    - ``self_moves`` (V2): whether OUR OWN Pokemon tokens (self tokens 1-6, every own mon, bench
      and active, fainted included) carry their movesets and PP in the move-belief columns that
      are otherwise structurally zero on self tokens. Default False: every existing checkpoint
      (the champion included) trained with those columns zero, and False encodes
      byte-identically. No shape or vocabulary change. Representation, mirroring how a FULLY
      revealed opponent mon is written (our own moves are known exactly, so they are certain):

      * the request's moves (``ShowdownPokemon.moves``; typed Hidden Power ids such as
        ``hiddenpowerfire``, as the request names them) are both the "revealed" and the
        "possible" moves: ``belief:possible_move:<id>`` labels in the 16
        ``CATEGORY_BELIEF_MOVE_OFFSET`` buckets (sorted, as every bucket list is), and
        ``NUMERIC_REVEALED_MOVE_COUNT`` = ``NUMERIC_POSSIBLE_MOVE_COUNT`` = the number of own moves;
      * under ``exact_state`` (as for the opponent): per bucket, the PP validity bit 1.0
        (``NUMERIC_OPP_MOVE_PP_VALID_OFFSET``, v2.1+ schemas) and the remaining-PP fraction
        (``NUMERIC_OPP_MOVE_PP_OFFSET``) = (catalog max PP - uses) / max PP, where ``uses`` is the
        owner's own public PP ledger (the belief engine's ``move_uses`` for our mon: the same
        charging rules as the opponent PP columns, i.e. Pressure doubles only when the foe's
        Pressure is public to us, Sleep Talk's callee and Struggle are uncharged, moves used
        while transformed are not charged to the real set). Typed Hidden Power reads the
        ledger's generic ``hiddenpower`` count. The request's own PP is deliberately NOT used:
        it covers the active mon only, and the bench must follow the same rule as the active.
    """

    opponent_tendency_stats_block: bool = True
    exact_state: bool = True
    transition_token_budget: int = TRANSITION_TOKEN_COUNT
    tier2_residuals: bool = True
    tier2_investment: bool = False
    feature_pack_last_move: bool = True
    investment_belief_narrowing: bool = False
    item_belief_narrowing: bool = False
    # None = not declared (the dataclass default, a checkpoint predating the switch): resolved at
    # construction from the OBS_SELF_MOVES measurement override, else False. An explicit bool is a
    # declaration and always wins. After construction the field is a plain bool.
    self_moves: bool | None = None
    set_posterior_narrowing: bool = False
    # Workstream P's shared set-posterior law (pokezero.posterior_law_flag): 2 or 3 when declared, None = off. It changes
    # the fold, not only encode(); a payload records it only when declared (absent = today's bytes).
    set_posterior_law: int | None = None
    # Player-view switch legality convention: 'execution' (April default; hash=False preserves legacy Python hash for
    # default instances while equality distinguishes conventions) or 'request' (declared December contracts).
    switch_legality: str = field(default="execution", compare=True, hash=False)

    def __post_init__(self) -> None:
        resolved = resolve_self_moves(self.self_moves)
        if resolved is not self.self_moves:
            object.__setattr__(self, "self_moves", resolved)
        from .posterior_law_flag import check as _check_law
        _check_law(self.set_posterior_law, context="ObservationFeatureMasks")
        if type(self.switch_legality) is not str or self.switch_legality not in ("execution", "request"):
            raise ValueError(
                f"switch_legality must be exact 'execution' or 'request', got {self.switch_legality!r}."
            )
        # 0 is a valid budget: the transition region exists but is fully masked
        # (Markov-state-only ablations). The encoder fill/mask paths handle it. Under v4 there
        # is no region at all, so the budget is inert rather than meaningful — the encoder
        # never reads it, and observation_spec.transition_token_count is 0.
        if not 0 <= self.transition_token_budget <= TRANSITION_TOKEN_COUNT:
            raise ValueError(
                f"transition_token_budget must be in 0..{TRANSITION_TOKEN_COUNT}, "
                f"got {self.transition_token_budget}."
            )


SELF_MOVES_ENV = "OBS_SELF_MOVES"


def resolve_self_moves(declared: bool | None) -> bool:
    """The ``self_moves`` mask: a declaration (True/False) wins; an absent one (None) reads ``OBS_SELF_MOVES``.

    ``OBS_SELF_MOVES`` is a MEASUREMENT override for masks built without a declaration (a measurement tool's own
    ``ObservationFeatureMasks(...)`` or a B2 mask dict without the key): ``on`` / ``off``, unset or empty = False. Any
    other value raises: a typo must never silently encode with the default. Read by both mask types,
    ``ObservationFeatureMasks`` (the Python encoder) and ``gpu_engine.v4_encoder.Masks`` (B2), so one process resolves
    both paths the same way. Everything tied to a checkpoint declares (``ActorContract.encoder_masks``,
    ``feature_masks_from_model_config``, ``DEFAULT_OBSERVATION_FEATURE_MASKS``), so the override never flips it, and
    those flows refuse a set override that contradicts their checkpoint (``require_declared_self_moves``). To measure a
    checkpoint with our own moves visible, declare it: ``dataclasses.replace(masks, self_moves=True)``.
    """
    import os

    if declared is not None:
        return bool(declared)
    value = os.environ.get(SELF_MOVES_ENV, "")
    if value == "":
        return False
    if value not in ("on", "off"):
        raise ValueError(f"{SELF_MOVES_ENV} must be 'on' or 'off', got {value!r}")
    return value == "on"


def require_declared_self_moves(declared: bool, *, context: str) -> None:
    """Serving entry points: refuse an ``OBS_SELF_MOVES`` override that differs from the checkpoint's declared value.

    The override exists for measurement tools that deliberately encode a checkpoint with or without our own moves. A
    serving process (the live actor, the search server) must encode exactly what its checkpoint was trained on, so a
    stray environment variable must stop it at startup instead of silently changing every encode.
    """
    import os

    value = os.environ.get(SELF_MOVES_ENV, "")
    if value != "" and resolve_self_moves(None) != bool(declared):
        raise ValueError(
            f"{context}: {SELF_MOVES_ENV}={value!r} overrides the checkpoint's self_moves={bool(declared)}; "
            "serving refuses an observation override (measurement tools only)"
        )


# Declared off: the import-time default never reads the environment.
DEFAULT_OBSERVATION_FEATURE_MASKS = ObservationFeatureMasks(self_moves=False)


def resolve_switch_legality(feature_masks: object, *, context: str = "observation") -> str:
    """Read and validate ``switch_legality`` strictly from ``feature_masks``'s instance state.

    A real ``ObservationFeatureMasks`` (or any type declaring a class-level ``switch_legality``)
    whose instance attribute was deleted is a damaged current-schema record and is refused rather
    than falling through to the class default ``'execution'``. A genuinely legacy non-dataclass
    April stand-in that predates ``switch_legality`` (absent on both instance and class) resolves
    to ``'execution'``.
    """
    if feature_masks is None:
        raise ValueError(f"{context}: switch_legality requires a non-None feature_masks object")
    try:
        inst_dict = object.__getattribute__(feature_masks, "__dict__")
    except AttributeError:
        inst_dict = None
    if isinstance(inst_dict, dict):
        if "switch_legality" in inst_dict:
            value = inst_dict["switch_legality"]
        elif isinstance(feature_masks, ObservationFeatureMasks) or hasattr(type(feature_masks), "switch_legality"):
            raise ValueError(
                f"{context}: switch_legality is missing from {type(feature_masks).__name__} instance"
            )
        else:
            value = "execution"
    else:
        declared = (
            isinstance(feature_masks, ObservationFeatureMasks)
            or hasattr(type(feature_masks), "switch_legality")
        )
        default = None if declared else "execution"
        value = getattr(feature_masks, "switch_legality", default)
    if type(value) is not str or value not in ("execution", "request"):
        raise ValueError(
            f"{context}: switch_legality must be exact 'execution' or 'request', got {value!r}"
        )
    return value


@dataclass(frozen=True)
class ObservationPerspective:
    """Debug/provenance metadata for a player-relative observation.

    Model tensors are normalized to self/opponent sections. Raw Showdown seats
    are retained only so harnesses can audit normalization and submit selected
    actions back to the correct protocol side.
    """

    player_id: str
    showdown_slot: str
    opponent_showdown_slot: str

    def __post_init__(self) -> None:
        _require_showdown_slot("showdown_slot", self.showdown_slot)
        _require_showdown_slot("opponent_showdown_slot", self.opponent_showdown_slot)
        if self.showdown_slot == self.opponent_showdown_slot:
            raise ValueError("showdown_slot and opponent_showdown_slot must differ.")

    @classmethod
    def from_showdown_slot(cls, player_id: str, showdown_slot: str) -> "ObservationPerspective":
        return cls(
            player_id=player_id,
            showdown_slot=showdown_slot,
            opponent_showdown_slot=opponent_showdown_slot(showdown_slot),
        )


@dataclass(frozen=True)
class PokeZeroObservationV0:
    categorical_ids: Any
    numeric_features: Any
    token_type_ids: Any
    attention_mask: Any
    legal_action_mask: Any
    perspective: ObservationPerspective | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    # v2.2 by name, for the same reason as `ObservationSpec.schema_version` and NECESSARILY in
    # step with it: `validate()` below refuses an observation whose stamp differs from the spec's,
    # so a hand-built pair has to agree. Moving one default without the other would turn a silent
    # incoherence into a loud one, which is better but still wrong -- they are one decision.
    # Production observations come from the encoder, which stamps this from the spec it actually
    # encoded under; this default is reachable only by hand construction.
    schema_version: str = OBSERVATION_SCHEMA_VERSION_V2_2

    def validate(self, spec: ObservationSpec) -> None:
        require_current_observation_schema(self.schema_version, context="observation")
        if self.schema_version != spec.schema_version:
            raise ValueError(
                f"observation: schema {self.schema_version!r} does not match the validating "
                f"spec's {spec.schema_version!r} — {OBSERVATION_SCHEMA_VERSION_V2!r} and "
                f"{OBSERVATION_SCHEMA_VERSION_V2_1!r} are both supported but must never be "
                "mixed within one pipeline (checkpoint-driven resolution, no silent coercion)."
            )
        _require_outer_length("categorical_ids", self.categorical_ids, spec.token_count)
        _require_outer_length("numeric_features", self.numeric_features, spec.token_count)
        _require_outer_length("token_type_ids", self.token_type_ids, spec.token_count)
        _require_outer_length("attention_mask", self.attention_mask, spec.token_count)
        _require_outer_length("legal_action_mask", self.legal_action_mask, ACTION_COUNT)
        _require_inner_length("categorical_ids", self.categorical_ids, spec.categorical_feature_count)
        _require_inner_length("numeric_features", self.numeric_features, spec.numeric_feature_count)


def require_current_observation_schema(schema_version: str | None, *, context: str) -> None:
    """Refuse any observation schema outside the supported set, with a clean message.

    This is the data-side latch of the one-way door for LEGACY artifacts: production ingest
    paths call it so a stale v1 (or unversioned) artifact dies here — with the
    replay-from-pinned-tag guidance — instead of surfacing later as a bare tensor-shape error
    mid-training. During the v2/v2.1 dual-schema window BOTH current versions pass this gate;
    pairing an artifact with the RIGHT model is enforced downstream by the checkpoint-driven
    spec resolution plus the numeric-census guard, which names both schemas on a mismatch.
    """
    if schema_version in SUPPORTED_OBSERVATION_SCHEMA_VERSIONS:
        return
    if (
        schema_version in LEGACY_OBSERVATION_SCHEMA_VERSIONS
        or schema_version == UNVERSIONED_OBSERVATION_SCHEMA
        or not schema_version
    ):
        described = schema_version or UNVERSIONED_OBSERVATION_SCHEMA
        raise ValueError(
            f"{context}: observation schema {described!r} predates the supported specs "
            f"({OBSERVATION_SCHEMA_VERSION_V2!r}, {OBSERVATION_SCHEMA_VERSION_V2_1!r}) "
            "(window=1 + transition tokens + exact-state layer). Legacy data and checkpoints "
            "must be replayed from their pinned tag (docs/model_versioning.md)."
        )
    raise ValueError(f"{context}: unsupported observation schema version: {schema_version!r}.")


def opponent_showdown_slot(showdown_slot: str) -> str:
    _require_showdown_slot("showdown_slot", showdown_slot)
    return "p2" if showdown_slot == "p1" else "p1"


def _require_showdown_slot(name: str, value: str) -> None:
    if value not in SHOWDOWN_PLAYER_SLOTS:
        allowed = ", ".join(SHOWDOWN_PLAYER_SLOTS)
        raise ValueError(f"{name} must be one of {allowed}; got {value!r}.")


def _require_outer_length(name: str, values: Any, expected: int) -> None:
    actual = _dimension(values, 0)
    if actual != expected:
        raise ValueError(f"{name} must contain {expected} values, got {actual}.")


def _require_inner_length(name: str, rows: Any, expected: int) -> None:
    width = _dimension(rows, 1)
    if width is not None:
        if width != expected:
            raise ValueError(f"{name} rows must contain {expected} values, got {width}.")
        return
    for index, row in enumerate(rows):
        if len(row) != expected:
            raise ValueError(f"{name}[{index}] must contain {expected} values, got {len(row)}.")


def _dimension(values: Any, axis: int) -> int | None:
    shape = getattr(values, "shape", None)
    if shape is not None and len(shape) > axis:
        return int(shape[axis])
    if axis == 0:
        return len(values)
    return None
