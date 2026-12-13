"""Wave 2 depth lane D1: extra lane cases for fail-closed move proofs (pure: no JAX, no Node).

Covers the D1 scenario-fixable unmet/surviving contract entries:
- ability:marvelscale:defender (statused Milotic without Refresh/Rest; Swords Dance + low-Def setup for Frustration);
- ability:battlearmor:defender (surviving neutral Kabutops + low-SpA attacker for high-BP Water moves like Hydro Cannon);
- ability:effectspore:defender (forced phazing.0=4 contact proc on Parasect without Spore, non-immune attacker);
- item:lightball:attacker, item:stick:attacker, item:souldew:attacker on recharge moves whose default passive defender
  raises Substitute on every recharge turn (e.g. Frenzy Plant -> non-Substitute Blissey defender);
- ability:hugepower:attacker, ability:purepower:attacker, item:thickclub:attacker, item:silkscarf:attacker on
  1-BP default-happiness Frustration (low-Def Lonely 0-IV/0-EV Blissey + Adamant 252-Atk holders).

Every returned case has the shape move_proof.contract_cases builds:
    dict(label=..., entries=[...], teams=[team0, team1], force={...}, script={...})
with the tested holder as the sole Pokemon across both 6-member teams carrying the entry (and no Trace on the bench).
"""
from __future__ import annotations

from gpu_engine import move_proof as mp


# Rule-backed exemption proposals for reviewer ruling (not applied automatically).
EXEMPTION_PROPOSALS = (
    # Fixed-damage moves: sim/battle-actions.ts getDamage returns source.level / move.damage before
    # ModifyCritRatio, randomChance(1, critMult[critRatio]), CriticalHit, BasePower, or stat modifiers.
    ('dragonrage', 'ability:battlearmor:defender', 'fixed_damage'),
    ('dragonrage', 'ability:shellarmor:defender', 'fixed_damage'),
    ('dragonrage', 'item:lightball:attacker', 'fixed_damage'),
    ('dragonrage', 'item:souldew:attacker', 'fixed_damage'),
    ('dragonrage', 'item:stick:attacker', 'fixed_damage'),
    ('nightshade', 'ability:battlearmor:defender', 'fixed_damage'),
    ('nightshade', 'ability:shellarmor:defender', 'fixed_damage'),
    ('nightshade', 'ability:marvelscale:defender', 'fixed_damage'),
    ('nightshade', 'ability:hugepower:attacker', 'fixed_damage'),
    ('nightshade', 'ability:purepower:attacker', 'fixed_damage'),
    ('nightshade', 'item:thickclub:attacker', 'fixed_damage'),
    ('nightshade', 'item:stick:attacker', 'fixed_damage'),
    ('sonicboom', 'ability:battlearmor:defender', 'fixed_damage'),
    ('sonicboom', 'ability:shellarmor:defender', 'fixed_damage'),
    ('sonicboom', 'ability:marvelscale:defender', 'fixed_damage'),
    ('sonicboom', 'ability:hugepower:attacker', 'fixed_damage'),
    ('sonicboom', 'ability:purepower:attacker', 'fixed_damage'),
    ('sonicboom', 'item:silkscarf:attacker', 'fixed_damage'),
    ('sonicboom', 'item:thickclub:attacker', 'fixed_damage'),
    ('sonicboom', 'item:stick:attacker', 'fixed_damage'),
    # Shield Dust keeps self-targeting secondaries: data/abilities.ts shielddust.onModifySecondaries
    # returns secondaries.filter(effect => !!effect.self), and ancientpower has only secondary.self.boosts.
    ('ancientpower', 'ability:shielddust:defender', 'shield_dust_self_secondary'),
    # Stick + critRatio >= 2: data/mods/gen4/items.ts stick applies only to farfetchd; Gen 3 randbats
    # Farfetch'd (data/random-battles/gen3/sets.json) has zero critRatio >= 2 moves; Custom Game pairing
    # reaches critRatio 4 -> randomChance(1, 3), unrepresentable on the [0, 16) tape (chance_hooks.cjs:284).
    ('aeroblast', 'item:stick:attacker', 'stick_high_crit_unrepresentable'),
    ('aircutter', 'item:stick:attacker', 'stick_high_crit_unrepresentable'),
    ('crabhammer', 'item:stick:attacker', 'stick_high_crit_unrepresentable'),
    ('karatechop', 'item:stick:attacker', 'stick_high_crit_unrepresentable'),
    ('slash', 'item:stick:attacker', 'stick_high_crit_unrepresentable'),
)


def _is_fixed_damage(move):
    return move.get('damage') is not None or bool(move.get('ohko'))


def _clean_bench(b, facts, lead, pool, *, forbid_ability=None, forbid_item=None, carry_move=False):
    """Build a 6-member team led by `lead` with distinct base species and no bench member carrying
    `forbid_ability`, `trace`, or `forbid_item`."""
    bases = {lead['species'].split('-')[0]}
    out = [lead]
    for m in pool:
        if len(out) == 6:
            break
        base = m['species'].split('-')[0]
        if base in bases:
            continue
        aid = mp._ability_id(facts, m['ability'])
        if aid == 'trace' or (forbid_ability and aid == forbid_ability):
            continue
        clean = dict(m, item='')
        if forbid_item and clean.get('item', '').lower().replace(' ', '') == forbid_item:
            clean['item'] = ''
        bases.add(base)
        out.append(clean)
    if len(out) < 6:
        for sid in b.ids:
            if len(out) == 6:
                break
            sp = facts['species'][sid]
            if sp['base'] in bases:
                continue
            ab = b.plain_ability(sid)
            if not ab:
                continue
            aid = mp._ability_id(facts, ab)
            if aid == 'trace' or (forbid_ability and aid == forbid_ability):
                continue
            moves = b.with_move(sid) if carry_move else mp.filler_moves(facts, sp, b.move_id, 4)
            bases.add(sp['base'])
            out.append(mp.member(facts, sid, moves, ab, item=''))
    return out


def _pick_plain_ability(facts, sid, contract_abilities):
    s = facts['species'][sid]
    for name in s['abilities'] + s['legal_abilities']:
        aid = mp._ability_id(facts, name)
        if aid not in contract_abilities and aid != 'trace':
            return name
    return s['abilities'][0] if s['abilities'] else s['legal_abilities'][0]


def _pick_attacker_no_contract(b, facts, preferred_sids, contract_abilities, moves, **extra):
    for sid in preferred_sids:
        if sid not in facts['species']:
            continue
        ab = b.plain_ability(sid)
        if ab and mp._ability_id(facts, ab) != 'trace':
            return mp.member(facts, sid, moves, ab, item='', **extra)
    sid = b.stab_attacker()
    ab = _pick_plain_ability(facts, sid, contract_abilities)
    return mp.member(facts, sid, moves, ab, item='', **extra)


def _marvel_scale_case(b, facts, move_id, move, attackers, defenders, contract_abilities):
    if move['category'] != 'Physical' or _is_fixed_damage(move):
        return None
    if 'milotic' not in facts['species']:
        return None
    if move['basePower'] == 0:
        # Variable-BP physical move whose default happiness yields 1 BP (Frustration):
        # boost Atk with Swords Dance on steps 1-2 after paralyzing Milotic on step 0, against Lonely 0-IV/0-EV Milotic.
        lead0 = _pick_attacker_no_contract(
            b, facts, ('snorlax', 'dodrio', 'linoone', 'kangaskhan'), contract_abilities,
            [move_id, 'thunderwave', 'swordsdance'], evs={'atk': 252}, nature='Adamant',
        )
        lead1 = mp.member(
            facts, 'milotic', ['recover'], 'Marvel Scale', item='',
            evs={'def': 0}, ivs={'def': 0}, nature='Lonely',
        )
        script = {0: ['move:thunderwave', ''], 1: ['move:swordsdance', ''], 2: ['move:swordsdance', '']}
        force = {'draws.0.6': 0, 'secondary.0': 0, 'draws.0.4': 15, 'draws.0.5': 15, 'draws.1.2': 99, 'draws.1.3': 99}
    else:
        sid0 = b.stab_attacker()
        ab0 = _pick_plain_ability(facts, sid0, contract_abilities)
        lead0 = mp.member(facts, sid0, [move_id, 'thunderwave'], ab0, item='')
        lead1 = mp.member(facts, 'milotic', ['recover'], 'Marvel Scale', item='')
        script = {0: ['move:thunderwave', '']}
        force = {'draws.0.6': 0, 'secondary.0': 0, 'draws.0.4': 15, 'draws.1.2': 99, 'draws.1.3': 99}
    t0 = _clean_bench(b, facts, lead0, attackers, forbid_ability='marvelscale', carry_move=True)
    t1 = _clean_bench(b, facts, lead1, defenders, forbid_ability='marvelscale', carry_move=False)
    return dict(
        label='ability:marvelscale:defender+statused',
        entries=['ability:marvelscale:defender'],
        teams=[t0, t1],
        force=force,
        script=script,
    )


def _battle_armor_survive_case(b, facts, move_id, move, attackers, defenders, contract_abilities):
    if move['category'] == 'Status' or _is_fixed_damage(move):
        return None
    if 'armaldo' not in facts['species'] or 'kabutops' not in facts['species']:
        return None
    # Trigger when default Battle Armor holder (Armaldo, Rock/Bug) takes high-BP super-effective damage (e.g. Hydro Cannon)
    # and can be OHKO'd even without a crit, hiding Battle Armor's veto.
    if move['basePower'] < 100 or mp.effectiveness(facts, move['type'], facts['species']['armaldo']['types']) <= 1.0:
        return None
    lead0 = _pick_attacker_no_contract(
        b, facts, ('linoone', 'snorlax', 'miltank', 'blissey'), contract_abilities, [move_id],
    )
    lead1 = mp.member(facts, 'kabutops', ['swordsdance'], 'Battle Armor', item='')
    t0 = _clean_bench(b, facts, lead0, attackers, forbid_ability='battlearmor', carry_move=True)
    t1 = _clean_bench(b, facts, lead1, defenders, forbid_ability='battlearmor', carry_move=False)
    return dict(
        label='ability:battlearmor:defender+survive@crit0',
        entries=['ability:battlearmor:defender'],
        teams=[t0, t1],
        force={'draws.0.6': 0, 'secondary.0': 0, 'draws.0.4': 0},
        script={},
    )


def _effect_spore_case(b, facts, move_id, move, attackers, defenders, contract_abilities):
    if move['category'] == 'Status' or _is_fixed_damage(move) or not move.get('flags', {}).get('contact'):
        return None
    if 'parasect' not in facts['species']:
        return None
    # Non-Poison, non-Steel, non-Immunity, moderate-Atk attacker so Parasect survives and takes psn on phazing.0=4 (< 6).
    lead0 = _pick_attacker_no_contract(
        b, facts, ('linoone', 'vaporeon', 'miltank', 'wigglytuff'), contract_abilities, [move_id],
    )
    lead1 = mp.member(facts, 'parasect', ['synthesis'], 'Effect Spore', item='')
    t0 = _clean_bench(b, facts, lead0, attackers, forbid_ability='effectspore', carry_move=True)
    t1 = _clean_bench(b, facts, lead1, defenders, forbid_ability='effectspore', carry_move=False)
    return dict(
        label='ability:effectspore:defender+proc',
        entries=['ability:effectspore:defender'],
        teams=[t0, t1],
        force={'draws.0.6': 0, 'secondary.0': 0, 'draws.0.4': 15, 'phazing.0': 4},
        script={},
    )


def _recharge_item_cases(b, facts, move_id, move, contract, attackers, defenders, contract_abilities):
    """For recharge moves (mustrecharge, e.g. Frenzy Plant) whose default passive_defender carries Substitute,
    pair Light Ball, Stick (when critRatio == 1), and Soul Dew attackers against a non-Substitute Blissey."""
    if move['category'] == 'Status' or _is_fixed_damage(move):
        return []
    if (move.get('self') or {}).get('volatileStatus') != 'mustrecharge':
        return []
    pd = b.passive_defender()
    if pd is None or not (set(pd['moves']) & {'substitute', 'protect'}):
        return []
    if 'blissey' not in facts['species']:
        return []
    by_id = {e['id']: e for e in contract}
    out = []
    specs = (
        ('item:lightball:attacker', 'pikachu', 'Light Ball', {'draws.0.6': 0, 'secondary.0': 0, 'draws.0.4': 15}, '+nosub'),
        ('item:souldew:attacker', 'latias', 'Soul Dew', {'draws.0.6': 0, 'secondary.0': 0, 'draws.0.4': 15}, '+nosub'),
        ('item:stick:attacker', 'farfetchd', 'Stick', {'draws.0.6': 0, 'secondary.0': 0, 'draws.0.4': 3}, '+nosub@crit3'),
    )
    for eid, sid, item_name, force, suffix in specs:
        if eid not in by_id or sid not in facts['species']:
            continue
        if eid == 'item:stick:attacker' and int(move.get('critRatio') or 1) >= 2:
            continue
        ref = by_id[eid]['ref']
        ab0 = _pick_plain_ability(facts, sid, contract_abilities)
        lead0 = mp.member(facts, sid, [move_id], ab0, item=item_name)
        lead1 = mp.member(facts, 'blissey', ['softboiled'], _pick_plain_ability(facts, 'blissey', contract_abilities), item='')
        t0 = _clean_bench(b, facts, lead0, attackers, forbid_item=ref, carry_move=True)
        t1 = _clean_bench(b, facts, lead1, defenders, forbid_item=ref, carry_move=False)
        out.append(dict(
            label=eid + suffix,
            entries=[eid],
            teams=[t0, t1],
            force=dict(force),
            script={},
        ))
    return out


def _low_bp_attacker_cases(b, facts, move_id, move, contract, attackers, defenders, contract_abilities):
    """For variable-BP Physical moves with 1 BP at default happiness (Frustration), pit Adamant 252-Atk holders
    against Lonely 0-IV/0-EV Defense Blissey so Huge Power, Pure Power, Thick Club, and Silk Scarf produce a
    strictly distinct HP outcome at a request boundary."""
    if move['category'] != 'Physical' or _is_fixed_damage(move) or move['basePower'] != 0:
        return []
    if 'blissey' not in facts['species']:
        return []
    by_id = {e['id']: e for e in contract}
    out = []
    base_force = {'draws.0.6': 0, 'secondary.0': 0, 'draws.0.4': 15, 'draws.0.5': 15}
    blissey_ab = _pick_plain_ability(facts, 'blissey', contract_abilities)

    def lowdef_blissey():
        return mp.member(
            facts, 'blissey', ['softboiled'], blissey_ab, item='',
            evs={'def': 0}, ivs={'def': 0}, nature='Lonely',
        )

    ability_specs = (
        ('ability:hugepower:attacker', 'azumarill', 'Huge Power'),
        ('ability:purepower:attacker', 'medicham', 'Pure Power'),
    )
    for eid, sid, ab_name in ability_specs:
        if eid not in by_id or sid not in facts['species']:
            continue
        ref = by_id[eid]['ref']
        lead0 = mp.member(facts, sid, [move_id], ab_name, item='', evs={'atk': 252}, nature='Adamant')
        t0 = _clean_bench(b, facts, lead0, attackers, forbid_ability=ref, carry_move=True)
        t1 = _clean_bench(b, facts, lowdef_blissey(), defenders, forbid_ability=ref, carry_move=False)
        out.append(dict(
            label=eid + '+lowdef',
            entries=[eid],
            teams=[t0, t1],
            force=dict(base_force),
            script={},
        ))

    if 'item:thickclub:attacker' in by_id and 'marowak' in facts['species']:
        ab0 = _pick_plain_ability(facts, 'marowak', contract_abilities)
        lead0 = mp.member(facts, 'marowak', [move_id], ab0, item='Thick Club', evs={'atk': 252}, nature='Adamant')
        t0 = _clean_bench(b, facts, lead0, attackers, forbid_item='thickclub', carry_move=True)
        t1 = _clean_bench(b, facts, lowdef_blissey(), defenders, forbid_item='thickclub', carry_move=False)
        out.append(dict(
            label='item:thickclub:attacker+lowdef',
            entries=['item:thickclub:attacker'],
            teams=[t0, t1],
            force=dict(base_force),
            script={},
        ))

    if 'item:silkscarf:attacker' in by_id:
        lead0 = _pick_attacker_no_contract(
            b, facts, ('snorlax', 'dodrio', 'linoone', 'kangaskhan'), contract_abilities,
            [move_id, 'swordsdance'], evs={'atk': 252}, nature='Adamant',
        )
        lead0 = dict(lead0, item='Silk Scarf')
        t0 = _clean_bench(b, facts, lead0, attackers, forbid_item='silkscarf', carry_move=True)
        t1 = _clean_bench(b, facts, lowdef_blissey(), defenders, forbid_item='silkscarf', carry_move=False)
        out.append(dict(
            label='item:silkscarf:attacker+lowdef',
            entries=['item:silkscarf:attacker'],
            teams=[t0, t1],
            force=dict(base_force),
            script={0: ['move:swordsdance', '']},
        ))

    return out


def extra_cases(move_id, facts, contract):
    """Return extra lane cases for `move_id` in the shape move_proof.contract_cases builds:
    [dict(label, entries, teams, force, script)] (pure)."""
    move = facts['moves'][move_id]
    b = mp.Builder(move_id, facts, contract)
    attackers = b.attack_team()
    defenders = b.plain_defenders(6, extra=())
    contract_abilities = {e['ref'] for e in contract if e['kind'] == 'ability'}
    by_id = {e['id']: e for e in contract}
    cases = []

    if 'ability:marvelscale:defender' in by_id:
        c = _marvel_scale_case(b, facts, move_id, move, attackers, defenders, contract_abilities)
        if c is not None:
            cases.append(c)

    if 'ability:battlearmor:defender' in by_id:
        c = _battle_armor_survive_case(b, facts, move_id, move, attackers, defenders, contract_abilities)
        if c is not None:
            cases.append(c)

    if 'ability:effectspore:defender' in by_id:
        c = _effect_spore_case(b, facts, move_id, move, attackers, defenders, contract_abilities)
        if c is not None:
            cases.append(c)

    cases.extend(_recharge_item_cases(b, facts, move_id, move, contract, attackers, defenders, contract_abilities))
    cases.extend(_low_bp_attacker_cases(b, facts, move_id, move, contract, attackers, defenders, contract_abilities))
    return cases
