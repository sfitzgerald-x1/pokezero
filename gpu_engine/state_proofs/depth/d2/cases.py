"""Lane D2 wave-2 scenario-depth extra cases for the fail-closed move-proof harness (pure: no JAX, no Node).

Provides ``extra_cases(move_id, facts, contract)`` returning lane cases in the exact shape
``gpu_engine.move_proof.contract_cases`` builds: ``dict(label, entries, teams, force, script)``.

Three scenario-fixable classes live here:
1. Compound Eyes accuracy boundary on moves whose neutral-stage Compound Eyes threshold is >= 100
   (base accuracy 80/85/90/95 -> neutral threshold 104/110/117/123). In Gen 3 Showdown
   (``data/mods/gen3/scripts.ts`` ``tryMoveHit``), evasion stages divide accuracy BEFORE
   ``ModifyAccuracy``, and ``runEvent`` applies the Q12 ``chainModify(1.3)`` (5324/4096) whenever the
   post-stage value is an exact IEEE-754 integer. Raising the defender's evasion with ``Double Team``
   to the smallest integer-yielding stage (``+1`` for 80 -> 60 -> 78; ``+2`` for 85/90/95 -> 51/54/57 ->
   66/70/74) brings the modified threshold strictly below 100 and strictly above the plain threshold so
   both sides (``t - 1`` hit, ``t`` miss) are observable in one forced pair.
2. Row ``.always_hit`` on foe-targeting ``accuracy: true`` moves without Hustle on their contract
   (``block``, ``feintattack``, ``shockwave``). Raising defender evasion to ``+1`` (``Double Team`` x1,
   plain accuracy 75) with ``draws.0.6 = 99`` keeps the true move hitting while a mutated
   ``always_hit = False`` misses.
3. Row ``.absorption.fire_thaws`` and ``state:target-frozen`` on damaging Fire moves (``blastburn``).
   The attacker freezes a bulky non-Ice, Fire-resisting defender with ``Ice Beam`` (``secondary.0 = 0``)
   on step 0, then hits and thaws it with the Fire move on step 1 (``draws.1.1 = 99`` prevents
   self-thaw before the hit; ``draws.0.5 = 0`` minimizes damage so the defender survives).
"""
from __future__ import annotations

from gpu_engine import move_proof as mp, move_proof_contract as mc

_BOOST_TABLE = (1, 4 / 3, 5 / 3, 2, 7 / 3, 8 / 3, 3)
_WEATHER_ABILITIES = frozenset({'Drizzle', 'Drought', 'Sand Stream'})
_PASSIVE_MOVES = ('amnesia', 'irondefense', 'barrier')


def _compound_eyes_evasion_target(acc: int):
    """Smallest evasion stage e in 1..6 where acc / boostTable[e] is an exact float64 integer
    and its Compound Eyes Q12 threshold (5324/4096) is strictly between plain and 100, else None."""
    for stage in range(1, 7):
        val = float(acc) / _BOOST_TABLE[stage]
        if val.is_integer():
            plain = int(val)
            ce = (plain * 5324 + 2047) // 4096
            if plain < ce < 100:
                return stage, plain, ce
    return None


def _bulky_neutral_defender(b: mp.Builder, facts: dict, moves: list[str], *, exclude_bases=()):
    """Bulkiest neutral, contract-free, weather-free defender with the given move list."""
    cands = [
        sid for sid in b.ids
        if b.eligible(sid)
        and b.species[sid]['base'] not in exclude_bases
        and b.plain_ability(sid) not in _WEATHER_ABILITIES
    ]
    cands.sort(key=lambda s: (-b.species[s]['bulk'], s))
    if not cands:
        cands = [
            sid for sid in b.ids
            if b.plain_ability(sid) is not None
            and b.species[sid]['base'] not in exclude_bases
            and b.plain_ability(sid) not in _WEATHER_ABILITIES
            and (b.move['category'] == 'Status' or mp.effectiveness(facts, b.move['type'], b.species[sid]['types']) > 0)
        ]
        cands.sort(key=lambda s: (-b.species[s]['bulk'], s))
    sid = cands[0]
    return mp.member(facts, sid, moves, b.plain_ability(sid))


def _bulky_thaw_defender(b: mp.Builder, facts: dict, moves: list[str]):
    """Bulkiest non-Ice, Fire-resisting (0 < eff <= 0.5), Ice-non-weak (eff <= 1.0), contract-free,
    weather-free defender so it survives Ice Beam + Blast Burn and thaws cleanly."""
    cands = [
        sid for sid in b.ids
        if 'Ice' not in b.species[sid]['types']
        and b.plain_ability(sid) is not None
        and b.plain_ability(sid) not in _WEATHER_ABILITIES
        and not (set(b.species[sid]['types']) & b.contract_types)
        and 0 < mp.effectiveness(facts, b.move['type'], b.species[sid]['types']) <= 0.5
        and 0 < mp.effectiveness(facts, 'Ice', b.species[sid]['types']) <= 1.0
    ]
    cands.sort(key=lambda s: (mp.effectiveness(facts, b.move['type'], b.species[sid]['types']),
                              -b.species[s]['bulk'], s))
    sid = cands[0]
    return mp.member(facts, sid, moves, b.plain_ability(sid))


def _compound_eyes_cases(b: mp.Builder, move_id: str, facts: dict, contract: list[dict],
                         attackers: list[dict], defenders: list[dict]) -> list[dict]:
    move = b.move
    if move['accuracy'] is True:
        return []
    if not any(e['id'] == 'ability:compoundeyes:attacker' for e in contract):
        return []
    acc = int(move['accuracy'])
    neutral_ce = (acc * 5324 + 2047) // 4096
    if neutral_ce < 100:
        return []
    picked = _compound_eyes_evasion_target(acc)
    if picked is None:
        return []
    stage, _plain, ce = picked
    holders = b.holders('compoundeyes')
    if not holders:
        return []
    sid = sorted(holders, key=lambda s: (-b.species[s]['bulk'], s))[0]
    lead = mp.member(facts, sid, [move_id, *_PASSIVE_MOVES], 'Compound Eyes')
    # Ensure no other member on either team carries Compound Eyes.
    atk_rest = [m for m in attackers if m['ability'] != 'Compound Eyes']
    def_rest = [m for m in defenders if m['ability'] != 'Compound Eyes']
    defender = _bulky_neutral_defender(
        b, facts, ['doubleteam', *_PASSIVE_MOVES],
        exclude_bases=(),
    )
    team0 = mp._with_lead(lead, atk_rest)
    team1 = mp._with_lead(defender, def_rest)
    script = {s: ['move:amnesia', 'move:doubleteam'] for s in range(stage)}
    for s in range(stage, mp.CONTRACT_STEPS):
        script[s] = [f'move:{move_id}', 'move:amnesia']
    base_force = dict(**mp.APPLY, **mp.NO_CRIT, **{'draws.0.5': 0})
    return [
        dict(
            label=f'ability:compoundeyes:attacker+evasion@acc{ce - 1}',
            entries=['ability:compoundeyes:attacker'],
            teams=[team0, team1],
            force=dict(base_force, **{'draws.0.6': ce - 1}),
            script=dict(script),
        ),
        dict(
            label=f'ability:compoundeyes:attacker+evasion@acc{ce}',
            entries=['ability:compoundeyes:attacker'],
            teams=[team0, team1],
            force=dict(base_force, **{'draws.0.6': ce}),
            script=dict(script),
        ),
    ]


def _always_hit_cases(b: mp.Builder, move_id: str, facts: dict, contract: list[dict],
                      attackers: list[dict], defenders: list[dict]) -> list[dict]:
    move = b.move
    if move['accuracy'] is not True or not mc.foe_targeting(move):
        return []
    if any(e['id'] == 'ability:hustle:attacker' for e in contract):
        return []
    atk_sid = b.stab_attacker()
    lead = mp.member(facts, atk_sid, [move_id, *_PASSIVE_MOVES], b.plain_ability(atk_sid))
    defender = _bulky_neutral_defender(b, facts, ['doubleteam', *_PASSIVE_MOVES])
    team0 = mp._with_lead(lead, attackers)
    team1 = mp._with_lead(defender, defenders)
    script = {0: ['move:amnesia', 'move:doubleteam']}
    for s in range(1, mp.CONTRACT_STEPS):
        script[s] = [f'move:{move_id}', 'move:amnesia']
    force = dict(**mp.APPLY, **mp.NO_CRIT, **{'draws.0.6': 99, 'draws.0.5': 0})
    return [
        dict(
            label='row:.always_hit+evasion@acc99',
            entries=['row .always_hit'],
            teams=[team0, team1],
            force=force,
            script=script,
        ),
    ]


def _fire_thaw_cases(b: mp.Builder, move_id: str, facts: dict, contract: list[dict],
                     attackers: list[dict], defenders: list[dict]) -> list[dict]:
    move = b.move
    if move['type'] != 'Fire' or not mc.damaging(move):
        return []
    if not any(e['id'] == 'state:target-frozen' for e in contract):
        return []
    atk_sid = b.stab_attacker()
    lead = mp.member(facts, atk_sid, [move_id, 'icebeam', 'amnesia', 'irondefense'], b.plain_ability(atk_sid))
    defender = _bulky_thaw_defender(b, facts, ['amnesia', 'irondefense', 'barrier', 'doubleteam'])
    team0 = mp._with_lead(lead, attackers)
    team1 = mp._with_lead(defender, defenders)
    # Step 0 freezes defender via Ice Beam (secondary.0 = 0); step 1 thaws via Fire move (draws.1.1 = 99
    # prevents self-thaw before the hit); step 2 allows recharge for Blast Burn; steps 3-4 repeat once.
    script = {
        0: ['move:icebeam', 'move:amnesia'],
        1: [f'move:{move_id}', 'move:amnesia'],
        2: ['move:amnesia', 'move:amnesia'],
        3: ['move:icebeam', 'move:amnesia'],
        4: [f'move:{move_id}', 'move:amnesia'],
        5: ['move:amnesia', 'move:amnesia'],
        6: ['move:amnesia', 'move:amnesia'],
        7: ['move:amnesia', 'move:amnesia'],
    }
    force = dict(**mp.HIT, **mp.APPLY, **mp.NO_CRIT, **{'draws.0.5': 0, 'draws.1.1': 99})
    return [
        dict(
            label='state:target-frozen',
            entries=['state:target-frozen', 'row .absorption.fire_thaws'],
            teams=[team0, team1],
            force=force,
            script=script,
        ),
    ]


def extra_cases(move_id: str, facts: dict, contract: list[dict]) -> list[dict]:
    """Return D2 wave-2 extra lane cases for ``move_id`` (pure, deterministic).

    Each case dict matches ``move_proof.contract_cases``:
    ``label``, ``entries``, ``teams``, ``force``, ``script``.
    """
    b = mp.Builder(move_id, facts, contract)
    attackers = b.attack_team()
    defenders = b.plain_defenders(6, extra=())
    cases: list[dict] = []
    cases.extend(_compound_eyes_cases(b, move_id, facts, contract, attackers, defenders))
    cases.extend(_always_hit_cases(b, move_id, facts, contract, attackers, defenders))
    cases.extend(_fire_thaw_cases(b, move_id, facts, contract, attackers, defenders))
    return cases
