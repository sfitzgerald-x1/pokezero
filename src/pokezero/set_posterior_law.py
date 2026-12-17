"""The shared set-posterior law, versions 2 and 3: constants, refusal list, weight routine and law hash (pure Python).

One law is read identically by the belief tokens (lanes 0-63 of tokens 23-28), the damage calculator (which reads only
those lanes) and search's world sampler. The state per (observer, opponent public slot) is

    hard[64] bits     today's hard facts plus law 3's additions; monotone under law 3
    evid[64] bits     damage-evidence support (starts all ones)
    loglik[64] int32  sum of LOG_Q[count] over admitted strikes; 0 outside the support
    conflict bit      sticky: an off-model drop or an evidence restart happened
    reason            0 resolved, 1 unknown species, 2 inconsistent reveals, 3 no source

and the lane weights are one routine, `weights`, over integer scores LOGP[v] + loglik[v]. The integer state is exact and
order-defined, so device and host compare it bitwise; only the final exp/normalise is floating point.

The law's semantics (support ladder, event-time verdict order, evidence rules) are specified in the workstream-P
pre-registration and implemented by the scalar reference `set_posterior_reference`. This module holds only what every
implementation must share byte for byte. Nothing here is imported by a product path yet.
"""
from __future__ import annotations

from decimal import Decimal, ROUND_HALF_EVEN, getcontext
from fractions import Fraction
import hashlib
import json
import math
import struct
from typing import Mapping, Optional, Sequence

LAW_SPEC = 'pokezero.set_posterior_law.v3.prereg-2'
LAWS = (2, 3)
ROLLS = 16
LANES = 64
Q = 65536
# LOG_Q[c] = round(Q * ln(c / 16)), c = 1..16, at 60 significant digits (half-even; no ties exist). Index 0 is unused:
# a count of 0 clears the lane's evid bit instead.
LOG_Q = (None, -181704, -136278, -109706, -90852, -76228, -64280, -54177, -45426, -37707, -30802, -24556, -18854,
         -13608, -8751, -4230, 0)
# The weight floor (PREREG v2 R2): a lane's log-score is clamped to within FLOOR of the leader before the exponent, so every
# support lane has a nonzero float32 weight on every path (exp(-20) ~ 2.06e-9) and |d| < 2^24 stays float32-exact.
FLOOR = 20 * Q
RESOLVED, UNKNOWN_SPECIES, INCONSISTENT, NO_SOURCE = range(4)

# The verdict order of one strike (first match names it). Preconditions are set_posterior._refusal's order (public state
# only); then the support-dependent checks, evaluated against the support at the moment of the hit (event time).
PRECONDITION_REFUSALS = (
    'window-open', 'called', 'struggle', 'fixed-damage', 'ohko', 'conditional-power', 'multi-hit', 'hit-substitute',
    'endure-or-focusband', 'no-context', 'transform', 'type-change', 'item-changed', 'ability-overridden',
    'defender-semi-invulnerable', 'unmodelled:charge', 'unmodelled:mud/water-sport', 'unvalidated:screen',
    'hp-unknown', 'no-hp-drop', 'unknown-defender', 'defender-maxhp-disagrees', 'unknown-attacker/defender')
# Codes no Gen 3 random battle can produce (sets.json at f76228a1 has no OHKO move, Focus Band, Charge, Mud/Water Sport or
# screen): kept in the list and the hash, marked so no device kernel work is spent on them (PREREG v2 S3).
UNREACHABLE_REFUSALS = frozenset({'ohko', 'unmodelled:charge', 'unmodelled:mud/water-sport', 'unvalidated:screen'})
# The mixed-run law (Gen 3 wave W04, reviewer ruling T1). The declaration above is the historical December one and is
# kept byte for byte, so every law hash already recorded stays valid. A mixed run admits Reflect and Light Screen (Gen 3
# batch W04), and both device producers now raise 'unvalidated:screen' on the defender's screens, so the code is
# reachable there: the mixed-run law lists every other unreachable code and no screen. Only law_sha256(...,
# mixed_run=True) reads this list; it is a different law identity from the historical one for the same inputs.
MIXED_RUN_UNREACHABLE_REFUSALS = frozenset(UNREACHABLE_REFUSALS - {'unvalidated:screen'})
SUPPORT_REFUSALS = ('single-variant', 'no-support', 'core-unsupported', 'ambiguous-band', 'effectiveness-disagreement',
                    'engine-unmodeled')
OFF_MODEL = 'off-model-drop'
REFUSALS = PRECONDITION_REFUSALS + SUPPORT_REFUSALS + (OFF_MODEL,)
# Engine-gap guard: (item ids, ability ids) a strike is refused for whenever a support variant carries one. The engine
# models Silk Scarf and Twisted Spoon (gpu_engine/items.py TYPE_BOOST_ITEMS), Marvel Scale and Plus/Minus
# (gpu_engine/combat.py), but PREREG v2's R6 removes a modifier from the guard only with at least 100 admitted strikes in
# each full-truth corpus. Silk Scarf and Twisted Spoon stay guarded until they meet that bar; Marvel Scale and
# Plus/Minus are not guarded (ENGINE_GAP_ABILITIES is empty), pending their engine self-play check.
ENGINE_GAP_ITEMS: frozenset[str] = frozenset({'silkscarf', 'twistedspoon'})
# A gap item is active on a strike when it boosts the attacker's move type (the variant's own Hidden Power type for
# Hidden Power). Only the attacker's items act, so the guard reads the subject's support on incoming strikes (D7) and
# never fires on outgoing ones (D8: the subject defends).
ENGINE_GAP_ITEM_TYPES = {'silkscarf': 'Normal', 'twistedspoon': 'Psychic'}
ENGINE_GAP_ABILITIES: frozenset[str] = frozenset()

HARD_RULES = ('moves', 'ability', 'item-unmutated', 'items-ruled-out', 'intimidate-absent', 'H3b-original-item',
              'H5-choice-lock')
# H6 candidate sub-rules (PREREG v2 1.3): (name, species, excluded abilities), each cited through the gen3 mod chain. The
# protocol scan counts their firings; a candidate is built only once it also fires >= 200 times on full-truth corpora
# (R7). None has met that bar, so this law version builds none of them: all six are deferred to the next law
# version, not dropped.
H6_CANDIDATES = (('H6a-crit', ('kabutops', 'omastar'), ('battlearmor', 'shellarmor')),
                 ('H6b-poison', ('snorlax',), ('immunity',)),
                 ('H6c-sleep', ('ariados',), ('insomnia',)),
                 ('H6d-recoil', ('aerodactyl', 'relicanth'), ('rockhead',)),
                 ('H6e-water-hit', ('mantine',), ('waterabsorb',)),
                 ('H6f-foe-unboost', ('tentacruel',), ('clearbody',)))
H6_RULES: tuple = ()   # the H6 sub-rules built in this law version (names from H6_CANDIDATES)
SOFT_RULES = ('D7-incoming-exact', 'D8-outgoing-from-100')


def log_q_table(q: int = Q) -> tuple[Optional[int], ...]:
    """Recompute LOG_Q from its definition (the frozen literal must equal this)."""
    getcontext().prec = 60
    return (None,) + tuple(int((Decimal(q) * (Decimal(c) / Decimal(ROLLS)).ln()).to_integral_value(rounding=ROUND_HALF_EVEN))
                           for c in range(1, ROLLS + 1))


def logp_row(prior: Sequence[Fraction]) -> tuple[Optional[int], ...]:
    """LOGP for one species: round(Q * ln(p / max p)) for p > 0, None for p == 0 (invalid lane)."""
    top = max(prior)
    if top <= 0:
        raise ValueError('a species prior needs positive mass')
    getcontext().prec = 60
    out = []
    for p in prior:
        if p < 0:
            raise ValueError('negative prior')
        if p == 0:
            out.append(None)
            continue
        ratio = Decimal(p.numerator * top.denominator) / Decimal(p.denominator * top.numerator)
        out.append(int((Decimal(Q) * ratio.ln()).to_integral_value(rounding=ROUND_HALF_EVEN)))
    return tuple(out)


def f32(x: float) -> float:
    """Round a Python float to IEEE float32 (the law's lane arithmetic is float32 on every path)."""
    return struct.unpack('<f', struct.pack('<f', x))[0]


def weights(support: Sequence[bool], loglik: Sequence[int], logp: Sequence[Optional[int]]) -> tuple[float, ...]:
    """The law's lane weights, the one routine (PREREG v2 1.1), emulating float32 in the fixed operation order:
    d = max(score - max, -FLOOR) (exact int), x = d / Q (exact in float32), e = float32(exp(x)), w = e / float32 sum (in
    source order). Lanes outside the support are exactly 0 and every support lane is > 0."""
    if not any(support):
        raise ValueError('empty support')
    if any(logp[v] is None for v, alive in enumerate(support) if alive):
        raise ValueError('support lane without prior mass')
    top = max(logp[v] + loglik[v] for v, alive in enumerate(support) if alive)
    e = [f32(math.exp(f32(max(logp[v] + loglik[v] - top, -FLOOR)) / Q)) if alive else 0.0 for v, alive in enumerate(support)]
    total = 0.0
    for x in e:
        total = f32(total + x)
    return tuple(f32(x / total) if x else 0.0 for x in e)


def p1_lanes(prior: Sequence[Fraction]) -> tuple[float, ...]:
    """Lanes 64-127 of a species (K1): float32 P1 in source order (0 for never-generated variants), unpadded."""
    return tuple(f32(float(p)) for p in prior)


def valid_count(prior: Sequence[Fraction]) -> int:
    """Lane 128's numerator: variants in the source list with P1 > 0."""
    return sum(1 for p in prior if p > 0)


def joint_likelihoods(support: Sequence[bool], loglik: Sequence[int]) -> tuple[int, ...]:
    """The joint route's integer evidence likelihoods (PREREG v2 5, P6 [S7]): L_v = floor(2^48 * exp((score_v - m) / Q))
    on the support from the floored law state, 0 elsewhere. The joint generator supplies its own team prior, so score_v is
    the law's evidence loglik alone (the tokens add LOGP; only the prior differs). With FLOOR = 20 Q every support lane is
    at least 2^48 e^-20 > 5e5, so the integer step's relative error is under 2e-6."""
    if not any(support):
        raise ValueError('empty support')
    top = max(loglik[v] for v, alive in enumerate(support) if alive)
    return tuple(math.floor(math.ldexp(math.exp(max(loglik[v] - top, -FLOOR) / Q), 48)) if alive else 0
                 for v, alive in enumerate(support))


def floor_binds(support: Sequence[bool], loglik: Sequence[int], logp: Sequence[Optional[int]]) -> bool:
    """True when some support lane's score is clamped by FLOOR (the law departs from exact Bayes there)."""
    scores = [logp[v] + loglik[v] for v, alive in enumerate(support) if alive]
    return bool(scores) and min(scores) - max(scores) < -FLOOR


def weights64(support: Sequence[bool], loglik: Sequence[int], logp: Sequence[Optional[int]]) -> tuple[float, ...]:
    """Diagnostic float64 version without the floor (quantised Bayes): the floor's effect is weights - weights64."""
    scores = [logp[v] + loglik[v] for v, alive in enumerate(support) if alive]
    top = max(scores)
    raw = [math.exp((logp[v] + loglik[v] - top) / Q) if alive else 0.0 for v, alive in enumerate(support)]
    total = math.fsum(raw)
    return tuple(x / total for x in raw)


def uniform(support: Sequence[bool]) -> tuple[float, ...]:
    """Fallbacks 3 and 4: uniform over the support."""
    n = sum(1 for x in support if x)
    if not n:
        raise ValueError('empty support')
    return tuple(f32(1.0 / n) if x else 0.0 for x in support)


def exact(support: Sequence[bool], prior: Sequence[Fraction], likelihood: Sequence[Fraction]) -> tuple[Fraction, ...]:
    """The exact Bayes posterior P1 * prod(count/16) on the support (the law's weights differ only by LOG_Q rounding)."""
    raw = [prior[v] * likelihood[v] if alive else Fraction(0) for v, alive in enumerate(support)]
    total = sum(raw)
    if total <= 0:
        raise ValueError('no posterior mass on the support')
    return tuple(x / total for x in raw)


def law_sha256(*, law: int, prior_sha256: str, source_binding: str, mixed_run: bool = False) -> str:
    """The law hash: every constant an implementation must share, the prior table and the source it binds.

    mixed_run=False (the default) is the historical declaration, byte for byte (UNREACHABLE_REFUSALS). mixed_run=True is
    the mixed-run law: the same document with MIXED_RUN_UNREACHABLE_REFUSALS as its unreachable list, so its identity
    differs from the historical one for the same law, prior and source."""
    if law not in LAWS:
        raise ValueError('unknown set_posterior_law')
    if type(mixed_run) is not bool:
        raise ValueError('mixed_run must be a bool')
    unreachable = MIXED_RUN_UNREACHABLE_REFUSALS if mixed_run else UNREACHABLE_REFUSALS
    document = dict(spec=LAW_SPEC, law=law, q=Q, log_q=LOG_Q[1:], floor=FLOOR, refusals=REFUSALS,
                    unreachable=sorted(unreachable), hard_rules=HARD_RULES, h6=H6_RULES if law == 3 else (),
                    soft_rules=SOFT_RULES if law == 3 else (), engine_gap_items=sorted(ENGINE_GAP_ITEMS),
                    engine_gap_abilities=sorted(ENGINE_GAP_ABILITIES), engine_gap_item_types=ENGINE_GAP_ITEM_TYPES,
                    prior_sha256=prior_sha256,
                    source_binding=source_binding)
    return hashlib.sha256(json.dumps(document, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def prior_sha256(prior: Mapping[str, Sequence[Fraction]]) -> str:
    """Hash of an exact prior table (species key -> source-order Fractions)."""
    rows = {key: [f'{p.numerator}/{p.denominator}' for p in row] for key, row in sorted(prior.items())}
    return hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
