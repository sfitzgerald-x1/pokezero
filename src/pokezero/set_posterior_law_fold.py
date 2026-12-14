"""The host fold of the shared set-posterior law (workstream P, P4): per-decision law state for B2, the Python writer and
the sampler, from the owner's protocol lines. Pure Python.

The fold reuses the scalar reference's incremental law machinery (set_posterior_reference.Reference;
PREREG v2 amendment 7): at a decision it returns, per revealed opponent species, the source-order support
bits, the int32 loglik, the conflict bit, the reason and the float32 lane weights, plus the prior and validity rows of
the frozen K1 tables. Two independent checks keep it honest:
- `x1_host_bound`: the integer law's lanes against the reference's exact Fraction posterior (P1 * prod(count/16)), a
  separate code path, within the law's stated tolerance, and nonzero lanes equal to the support exactly;
- the device fold has its own implementation (gpu_engine), checked bitwise against the reference (X1) and end to end
  against this fold on protocol-rendered engine games (Y1).

Payload schema `pokezero.set_posterior_law.rows.v1`: {species key: {variant_ids, support, loglik, conflict, reason, mode,
weights}} with `law`, `law_sha256`, `prior_sha256` and `game_sha256` (set_posterior.game_lines_sha256 of the prefix).
"""
from __future__ import annotations

from fractions import Fraction
import math
from typing import Any, Mapping, Optional, Sequence

from . import set_posterior as SP
from . import set_posterior_law as LAW
from . import set_posterior_reference as R
from .randbat import canonical_gen3_randbat_species_id

SCHEMA = 'pokezero.set_posterior_law.rows.v1'


def prior_from_tables(tables: Mapping[str, Any]) -> dict[str, tuple[Fraction, ...]]:
    """The exact P1 rows of a K1 tables payload (set_posterior_tables.build)."""
    return {key: tuple(Fraction(x) for x in row['p1']) for key, row in tables['species'].items()}


class HostFold:
    """One owner's host fold. `state(lines)` is the law state after `lines` (a decision prefix): the host semantics of
    set_posterior (a window still open at a prefix end that is not a request refuses), at every decision."""

    def __init__(self, *, source, dex, prior: Mapping[str, Sequence[Fraction]], owner: str, law: int = 3,
                 format_id: str = 'gen3randombattle', source_binding: Optional[str] = None,
                 simulator_revision: Optional[str] = None):
        self.reference = R.Reference(source=source, dex=dex, prior=prior, owner=owner, law=law, format_id=format_id,
                                     simulator_revision=simulator_revision)
        self._live = self.reference.incremental()
        self._last = None   # (lines, views) of the last fold: state() and a search root's seed share one fold
        self.law, self.owner, self.source = law, owner, source
        self.prior_sha256 = LAW.prior_sha256(self.reference.prior)
        self.law_sha256 = LAW.law_sha256(law=law, prior_sha256=self.prior_sha256,
                                         source_binding=source_binding or source.metadata.source_hash)

    def views(self, lines: Sequence[str]) -> dict[str, R.MonView]:
        """The law state after `lines`, folded incrementally (Reference.incremental): one HostFold follows one growing
        history (the live actor's), committing each finished turn once; any other history restarts the fold."""
        lines = tuple(lines)
        if self._last is None or self._last[0] != lines:
            self._last = (lines, self._live.state(lines))
        return self._last[1]

    def state(self, lines: Sequence[str]) -> dict[str, Any]:
        lines = tuple(lines)
        rows = {}
        for key, view in self.views(lines).items():
            canonical = canonical_gen3_randbat_species_id(view.species)
            universe = self.source.universe_for(view.species)
            rows[canonical] = dict(variant_ids=[v.variant_id for v in universe.variants], support=list(view.support),
                                   loglik=list(view.loglik), conflict=view.conflict, reason=view.reason, mode=view.mode,
                                   weights=list(view.weights))
        return dict(schema=SCHEMA, law=self.law, law_sha256=self.law_sha256, prior_sha256=self.prior_sha256,
                    owner=self.owner, game_sha256=SP.game_lines_sha256(lines), rows=rows)


def tolerance(exact: Fraction, admitted: int, lanes: int) -> float:
    """The stated bound on |w_law - w_exact| for a lane the floor does not bind (PREREG v2 amendment 7a, as corrected
    before any outcome): each LOGP / LOG_Q rounding moves a lane's log score by at most 0.5/Q, so a normalised lane moves
    by at most a factor exp(2 * (admitted + 1) * 0.5/Q) (numerator and denominator); the float32 exp, the source-order sum
    over `lanes` support lanes and the division add at most (lanes + 2) roundings of 2^-24 (taken as 2^-23 for headroom);
    plus 1e-6 absolute headroom."""
    return float(exact) * (math.exp((admitted + 1) / LAW.Q + (lanes + 2) * 2.0 ** -23) - 1.0) + 1e-6


def admitted_since_restart(view: R.MonView) -> int:
    """Admitted strikes in the current evidence epoch (a restart clears loglik, so earlier strikes carry no rounding)."""
    n = 0
    for entry in view.ledger:
        if entry.get('kind') == 'restart':
            n = 0
        elif entry.get('kind') == 'strike' and entry.get('admitted'):
            n += 1
    return n


def x1_host_bound(view: R.MonView) -> dict[str, Any]:
    """X1's independent host check for one mon: the integer law's float32 lanes against the exact Fraction posterior.
    Nonzero lanes must equal the support on every mon; the value bound is checked where the mode is normal and the floor
    does not bind (floor-binding mons are counted and reported, not gated)."""
    admitted = admitted_since_restart(view)
    nonzero = tuple(w > 0 for w in view.weights)
    lanes = sum(1 for x in view.support if x)
    result = dict(key=view.key, admitted=admitted, floor_binds=view.floor_binds, mode=view.mode,
                  support_ok=nonzero == tuple(view.support), worst=0.0, violations=0, lanes=lanes, checked=False)
    if view.mode != 'normal' or view.floor_binds:
        return result
    result['checked'] = True
    for w, x, alive in zip(view.weights, view.exact, view.support):
        if not alive:
            continue
        gap = abs(w - float(x))
        bound = tolerance(x, admitted, lanes)
        result['worst'] = max(result['worst'], gap / bound)
        result['violations'] += gap > bound
    return result


def law_view(view, state_payload: Mapping[str, Any], source):
    """The Python 23-token writer's opponent beliefs under the law (tokens 7-12): each opponent belief the host fold holds
    a row for gets the law support's variants as candidate_variants, in source order, with candidate_set_count, the
    possible_* lists built exactly as the set source summarises a surviving list (randbat.Gen3RandbatSource.summarize),
    and uncertainty count / pool (1.0 on a ladder fallback, as for today's inconsistent reveals). Everything else on the
    belief (reveals, ledgers, HP, status) is unchanged. `view` is a belief.PlayerBeliefView."""
    from dataclasses import replace
    from .randbat import _stable_unique
    if state_payload.get('schema') != SCHEMA:
        raise ValueError('host fold law rows required')
    rows = state_payload['rows']
    opponents = []
    for belief in view.opponent_pokemon:
        row = rows.get(canonical_gen3_randbat_species_id(belief.species))
        universe = source.universe_for(belief.species)
        if row is None or universe is None:
            opponents.append(belief)
            continue
        if list(row['variant_ids']) != [v.variant_id for v in universe.variants]:
            raise ValueError('host fold variant order differs from the set source')
        surviving = [v for v, alive in zip(universe.variants, row['support']) if alive]
        if not surviving:
            raise ValueError('a law row has an empty support')
        fallback = row['reason'] == LAW.INCONSISTENT
        opponents.append(replace(
            belief, candidate_variants=tuple(v.to_summary() for v in surviving), candidate_set_count=len(surviving),
            uncertainty=1.0 if fallback else len(surviving) / max(1, len(universe.variants)),
            possible_abilities=tuple(_stable_unique(v.ability for v in surviving if v.ability)),
            possible_items=tuple(_stable_unique(v.item for v in surviving if v.item)),
            possible_moves=tuple(_stable_unique(m for v in surviving for m in v.moves))))
    return replace(view, opponent_pokemon=tuple(opponents))
