"""Depth scenario cases (lane D3): Color Change, Wonder Guard, type/weather immunities, Cute Charm, Attract, Block.

Pure Python (no JAX, no Node). ``extra_cases(move_id, facts, contract)`` returns lane cases in the exact shape
``gpu_engine.move_proof.contract_cases`` builds: ``dict(label, entries, teams, force, script)``.
"""
from __future__ import annotations

from gpu_engine import move_proof as mp

# Low-Attack Gen 3 species with contract-free abilities across the D3 move set.
LOW_ATK_PREF = (
    'shuckle',
    'blissey',
    'luvdisc',
    'ledian',
    'mantine',
    'nosepass',
    'illumise',
    'noctowl',
    'chimecho',
    'jynx',
    'wailord',
    'umbreon',
    'milotic',
    'regice',
    'suicune',
    'snorlax',
)

SAFE_STATUS_MOVES = ('recover', 'irondefense', 'amnesia', 'agility')

# Moves for which this module produces extra lane cases.
COLOR_CHANGE_NON_NORMAL = frozenset({'ancientpower', 'dynamicpunch', 'karatechop', 'submission'})
COLOR_CHANGE_NORMAL = frozenset({
    'cut', 'eggbomb', 'frustration', 'hornattack', 'hypervoice', 'megakick', 'megapunch',
    'pound', 'scratch', 'slam', 'slash', 'sonicboom', 'strength', 'swift', 'tackle',
    'takedown', 'visegrip',
})
WONDER_GUARD_SE_TRACEABLE = frozenset({
    'ancientpower', 'blastburn', 'feintattack', 'gust', 'peck', 'rockthrow', 'rocktomb', 'wingattack',
})
D3_MOVES = tuple(sorted(
    COLOR_CHANGE_NON_NORMAL | COLOR_CHANGE_NORMAL | WONDER_GUARD_SE_TRACEABLE
    | {'sandstorm', 'pound', 'attract', 'block'}
))

MIN_DAMAGE = {'draws.0.5': 0}
NO_FOE_SELF_HIT = {'draws.1.3': 99}
FOE_HIT = {'draws.1.6': 0}
CUTE_CHARM_PROC = {'phazing.0': 0}
FOE_NO_INFAT_IMMOB = {'effect.1.4': 1}


def _has_entry(contract, eid):
    return any(e['id'] == eid for e in contract)


def _base_force(move):
    force = dict(mp.APPLY, **mp.NO_CRIT)
    if move['accuracy'] is not True:
        force.update(mp.HIT)
    return force


def _pick_plain_species(b, facts, count, *, exclude=(), exclude_types=(), prefer=(), non_stab=False,
                        genderable=False, avoid_abilities=()):
    """Pick ``count`` distinct-base species with contract-free abilities and none of ``avoid_abilities``."""
    excluded_bases = {facts['species'][s]['base'] for s in exclude if s in facts['species']}
    avoid_set = set(avoid_abilities) | {'colorchange', 'wonderguard', 'trace'}
    exclude_type_set = set(exclude_types)
    move_type = b.move['type']

    def ok(sid):
        if sid not in facts['species'] or sid in exclude:
            return False
        sp = facts['species'][sid]
        if sp['base'] in excluded_bases:
            return False
        if exclude_type_set and (set(sp['types']) & exclude_type_set):
            return False
        if genderable and sp.get('gender') is not None:
            return False
        ab = b.plain_ability(sid)
        if ab is None:
            return False
        if mp._ability_id(facts, ab) in avoid_set:
            return False
        return True

    ordered = [sid for sid in prefer if ok(sid)]
    rest = [sid for sid in b.ids if sid not in ordered and ok(sid)]
    if non_stab:
        ordered.sort(key=lambda s: (move_type in facts['species'][s]['types'], prefer.index(s)))
        rest.sort(key=lambda s: (move_type in facts['species'][s]['types'], -facts['species'][s]['bulk'], s))
    else:
        rest.sort(key=lambda s: (-facts['species'][s]['bulk'], s))

    picked = []
    for sid in ordered + rest:
        base = facts['species'][sid]['base']
        if base in excluded_bases:
            continue
        excluded_bases.add(base)
        picked.append(sid)
        if len(picked) == count:
            break
    if len(picked) < count:
        raise ValueError(f'{b.move_id}: needed {count} plain species, found {len(picked)}')
    return picked


def _safe_carrier(b, facts, sid, *, extra_moves=(), **member_kw):
    moves = list(dict.fromkeys([b.move_id] + list(extra_moves) + list(SAFE_STATUS_MOVES)))[:4]
    return mp.member(facts, sid, moves, b.plain_ability(sid), **member_kw)


def _safe_defender(b, facts, sid, *, moves=None, ability=None, **member_kw):
    return mp.member(facts, sid, list(moves or SAFE_STATUS_MOVES), ability or b.plain_ability(sid), **member_kw)


def _color_change_non_normal_case(b, facts):
    """Non-Normal move vs Kecleon (Color Change): low-Atk attacker, min damage roll, Kecleon heals and never faints."""
    move = b.move
    atk_sids = _pick_plain_species(b, facts, 6, exclude=('kecleon',), prefer=LOW_ATK_PREF, non_stab=True)
    def_bench_sids = _pick_plain_species(b, facts, 5, exclude=('kecleon',))
    team0 = [_safe_carrier(b, facts, sid) for sid in atk_sids]
    kecleon = mp.member(facts, 'kecleon', ['irondefense', 'recover', 'amnesia', 'agility'], 'Color Change')
    team1 = [kecleon] + [_safe_defender(b, facts, sid) for sid in def_bench_sids]
    force = dict(_base_force(move), **MIN_DAMAGE, **NO_FOE_SELF_HIT)
    script = {0: ['', 'move:irondefense']}
    for step in range(1, mp.CONTRACT_STEPS):
        script[step] = ['', 'move:recover' if step % 2 == 1 else 'move:irondefense']
    return dict(
        label='ability:colorchange:defender:d3-survive',
        entries=['ability:colorchange:defender'],
        teams=[team0, team1],
        force=force,
        script=script,
    )


def _color_change_normal_trace_case(b, facts):
    """Normal move vs Psychic Gardevoir carrying Traced Color Change.

    Step 0: side-0 lead Kecleon (Color Change) uses Explosion into side-1 Gardevoir's Protect (0 damage, no Color Change
    trigger, Kecleon faints with base Normal type unchanged -> no CC-FAINT).
    Step 1: forced switch brings in a low-Atk contract-free carrier of move_id; Gardevoir is the sole living Color
    Change holder on the field.
    Step 2+: Normal move_id hits Psychic-type Gardevoir (min damage roll, no KO), triggering Color Change to Normal.
    """
    move = b.move
    atk_bench_sids = _pick_plain_species(b, facts, 5, exclude=('kecleon', 'gardevoir'), prefer=LOW_ATK_PREF,
                                         non_stab=True)
    def_bench_sids = _pick_plain_species(b, facts, 5, exclude=('kecleon', 'gardevoir'))
    kecleon = mp.member(facts, 'kecleon', ['explosion', 'irondefense', 'amnesia', 'agility'], 'Color Change')
    gardevoir = mp.member(facts, 'gardevoir', ['protect', 'irondefense', 'recover', 'amnesia'], 'Trace')
    team0 = [kecleon] + [_safe_carrier(b, facts, sid) for sid in atk_bench_sids]
    team1 = [gardevoir] + [_safe_defender(b, facts, sid) for sid in def_bench_sids]
    force = dict(_base_force(move), **MIN_DAMAGE)
    # Explosion needs accuracy hit on step 0 even if move_id has accuracy: true (Swift).
    force.setdefault('draws.0.6', 0)
    script = {0: ['move:explosion', 'move:protect']}
    for step in range(2, mp.CONTRACT_STEPS):
        script[step] = ['', 'move:irondefense' if step == 2 else ('move:recover' if step % 2 == 1 else 'move:amnesia')]
    return dict(
        label='ability:colorchange:defender:d3-trace-nonnormal',
        entries=['ability:colorchange:defender'],
        teams=[team0, team1],
        force=force,
        script=script,
    )


def _wonder_guard_trace_case(b, facts):
    """Fire/Flying/Rock/Dark move vs Normal Porygon2 carrying Traced Wonder Guard.

    Step 0: side-1 Porygon2 (Trace -> Wonder Guard at battle start) uses Toxic (Status, never reads Wonder Guard) on
    side-0 Shedinja (1 HP, uses Agility). Poison KOs Shedinja at end of step 0.
    Step 1: forced switch brings in a contract-free carrier of move_id; Porygon2 is the sole living Wonder Guard holder.
    Step 2+: move_id is 1x against Normal Porygon2 and blocked by Traced Wonder Guard.
    """
    move = b.move
    atk_bench_sids = _pick_plain_species(b, facts, 5, exclude=('shedinja', 'porygon2'), prefer=LOW_ATK_PREF)
    def_bench_sids = _pick_plain_species(b, facts, 5, exclude=('shedinja', 'porygon2'))
    shedinja = mp.member(facts, 'shedinja', ['agility', 'swordsdance', 'protect', 'recover'], 'Wonder Guard')
    porygon2 = mp.member(facts, 'porygon2', ['toxic', 'recover', 'irondefense', 'amnesia'], 'Trace')
    team0 = [shedinja] + [_safe_carrier(b, facts, sid) for sid in atk_bench_sids]
    team1 = [porygon2] + [_safe_defender(b, facts, sid) for sid in def_bench_sids]
    force = dict(_base_force(move), **FOE_HIT)
    script = {0: ['move:agility', 'move:toxic']}
    for step in range(2, mp.CONTRACT_STEPS):
        script[step] = ['', 'move:recover']
    return dict(
        label='ability:wonderguard:defender:d3-trace-block',
        entries=['ability:wonderguard:defender'],
        teams=[team0, team1],
        force=force,
        script=script,
    )


def _sandstorm_user_case(b, facts, *, entry_id, label, lead_sid, lead_ability, exclude_types):
    """Sandstorm (`target: 'all'`) prints `|move|p1a: USER|Sandstorm|p1a: USER`, so attribution reads side 0's lead.

    Placing the sole immunity holder (Donphan for Ground, Cacturne for Sand Veil) as side 0's Sandstorm user with no
    weather-setting abilities ensures Sandstorm succeeds on step 0 and the holder is the sole carrier of the entry.
    """
    avoid = ('sandstream', 'drought', 'drizzle', 'sandveil', 'cloudnine', 'airlock')
    atk_bench = _pick_plain_species(
        b, facts, 5, exclude=(lead_sid,), exclude_types=exclude_types, prefer=LOW_ATK_PREF, avoid_abilities=avoid,
    )
    def_sids = _pick_plain_species(
        b, facts, 6, exclude=(lead_sid,), exclude_types=exclude_types, prefer=LOW_ATK_PREF, avoid_abilities=avoid,
    )
    lead = mp.member(facts, lead_sid, ['sandstorm', 'irondefense', 'amnesia', 'agility'], lead_ability)
    team0 = [lead] + [_safe_carrier(b, facts, sid) for sid in atk_bench]
    team1 = [_safe_defender(b, facts, sid) for sid in def_sids]
    return dict(
        label=label,
        entries=[entry_id],
        teams=[team0, team1],
        force=_base_force(b.move),
        script={k: ['', 'move:recover' if k % 2 == 1 else 'move:irondefense'] for k in range(mp.CONTRACT_STEPS)},
    )


def _cute_charm_case(b, facts):
    """Pound vs Clefable (Cute Charm) with explicit opposite genders (M vs F) and forced 1/3 contact roll (phazing.0=0)."""
    atk_sids = _pick_plain_species(
        b, facts, 6, exclude=('clefable', 'wigglytuff', 'delcatty'),
        prefer=('shuckle', 'luvdisc', 'ledian', 'mantine', 'noctowl', 'swellow'),
        non_stab=True, genderable=True, avoid_abilities=('cutecharm', 'oblivious'),
    )
    def_bench = _pick_plain_species(
        b, facts, 5, exclude=('clefable', 'wigglytuff', 'delcatty'),
        avoid_abilities=('cutecharm', 'oblivious'),
    )
    team0 = [_safe_carrier(b, facts, atk_sids[0], gender='M')] + [_safe_carrier(b, facts, sid) for sid in atk_sids[1:]]
    clefable = mp.member(facts, 'clefable', ['irondefense', 'recover', 'amnesia', 'agility'], 'Cute Charm', gender='F')
    team1 = [clefable] + [_safe_defender(b, facts, sid) for sid in def_bench]
    force = dict(_base_force(b.move), **MIN_DAMAGE, **CUTE_CHARM_PROC)
    script = {k: ['', 'move:irondefense' if k % 2 == 0 else 'move:recover'] for k in range(mp.CONTRACT_STEPS)}
    return dict(
        label='ability:cutecharm:defender:d3-opposite-gender',
        entries=['ability:cutecharm:defender'],
        teams=[team0, team1],
        force=force,
        script=script,
    )


def _attract_end_update_case(b, facts):
    """Attract condition.onUpdate + condition.onEnd: Attract lands on step 0, source faints via Explosion into Protect
    on step 1, and replacement arrival triggers condition.onUpdate -> removeVolatile('attract') -> condition.onEnd
    (`|-end|p2a: ...|Attract|[silent]`) while the victim remains active and alive.
    """
    atk_sids = _pick_plain_species(
        b, facts, 6, exclude=('blissey',),
        prefer=('shuckle', 'snorlax', 'luvdisc', 'mantine', 'noctowl', 'umbreon'),
        genderable=True, avoid_abilities=('oblivious', 'cutecharm'),
    )
    def_bench = _pick_plain_species(
        b, facts, 5, exclude=('blissey',), avoid_abilities=('oblivious', 'cutecharm'),
    )
    lead = mp.member(facts, atk_sids[0], ['attract', 'explosion', 'irondefense', 'amnesia'],
                     b.plain_ability(atk_sids[0]), gender='M')
    team0 = [lead] + [_safe_carrier(b, facts, sid) for sid in atk_sids[1:]]
    # Blissey is always female in Gen 3 and has Natural Cure (not Oblivious).
    blissey = mp.member(facts, 'blissey', ['protect', 'irondefense', 'recover', 'amnesia'], 'Natural Cure', gender='F')
    team1 = [blissey] + [_safe_defender(b, facts, sid) for sid in def_bench]
    force = dict(_base_force(b.move), **FOE_NO_INFAT_IMMOB)
    script = {
        0: ['move:attract', 'move:irondefense'],
        1: ['move:explosion', 'move:protect'],
    }
    for step in range(2, mp.CONTRACT_STEPS):
        script[step] = ['move:irondefense', 'move:recover' if step % 2 == 1 else 'move:amnesia']
    return dict(
        label='attract:onUpdate+onEnd:source-faint',
        entries=[],
        teams=[team0, team1],
        force=force,
        script=script,
    )


def _block_on_hit_case(b, facts):
    """Block move.onHit: step 0 traps an untrapped defender (`|-activate|...|trapped`, trapped=True, trapper=True,
    switch mask disabled); step 1 repeats Block on the already-trapped defender (`|-fail|...`).
    """
    atk_sids = _pick_plain_species(b, facts, 6, prefer=LOW_ATK_PREF)
    def_sids = _pick_plain_species(b, facts, 6, prefer=('blissey', 'wailord', 'snorlax', 'umbreon', 'milotic', 'suicune'))
    team0 = [_safe_carrier(b, facts, sid) for sid in atk_sids]
    team1 = [_safe_defender(b, facts, sid) for sid in def_sids]
    script = {k: ['move:block' if k < 2 else 'move:irondefense', 'move:irondefense'] for k in range(mp.CONTRACT_STEPS)}
    return dict(
        label='block:onHit:trap-and-repeat',
        entries=[],
        teams=[team0, team1],
        force=_base_force(b.move),
        script=script,
    )


def _block_gen3_ghost_case(b, facts):
    """Block against a Ghost target (Misdreavus): verifies Gen 3 Ghost is trapped (no Gen 6+ Ghost trapping immunity)."""
    atk_sids = _pick_plain_species(b, facts, 6, exclude=('misdreavus',), prefer=LOW_ATK_PREF)
    def_bench = _pick_plain_species(b, facts, 5, exclude=('misdreavus',))
    team0 = [_safe_carrier(b, facts, sid) for sid in atk_sids]
    ghost = mp.member(facts, 'misdreavus', ['irondefense', 'recover', 'amnesia', 'agility'], 'Levitate')
    team1 = [ghost] + [_safe_defender(b, facts, sid) for sid in def_bench]
    script = {k: ['move:block' if k < 2 else 'move:irondefense', 'move:irondefense'] for k in range(mp.CONTRACT_STEPS)}
    return dict(
        label='block:onTryImmunity-gen3-ghost:ghost-target',
        entries=[],
        teams=[team0, team1],
        force=_base_force(b.move),
        script=script,
    )


def extra_cases(move_id, facts, contract):
    """Extra depth lane cases for ``move_id`` in the shape ``move_proof.contract_cases`` builds."""
    move = facts['moves'][move_id]
    b = mp.Builder(move_id, facts, contract)
    out = []

    if _has_entry(contract, 'ability:colorchange:defender'):
        if move_id in COLOR_CHANGE_NON_NORMAL:
            out.append(_color_change_non_normal_case(b, facts))
        elif move_id in COLOR_CHANGE_NORMAL:
            out.append(_color_change_normal_trace_case(b, facts))

    if _has_entry(contract, 'ability:wonderguard:defender') and move_id in WONDER_GUARD_SE_TRACEABLE:
        out.append(_wonder_guard_trace_case(b, facts))

    if move_id == 'sandstorm':
        if _has_entry(contract, 'type:ground:sandstorm'):
            out.append(_sandstorm_user_case(
                b, facts,
                entry_id='type:ground:sandstorm',
                label='type:ground:sandstorm:d3-user-ground',
                lead_sid='donphan',
                lead_ability='Sturdy',
                exclude_types=('Ground', 'Rock', 'Steel'),
            ))
        if _has_entry(contract, 'ability:sandveil:defender'):
            out.append(_sandstorm_user_case(
                b, facts,
                entry_id='ability:sandveil:defender',
                label='ability:sandveil:defender:d3-user-cacturne',
                lead_sid='cacturne',
                lead_ability='Sand Veil',
                exclude_types=('Ground', 'Rock', 'Steel'),
            ))

    if move_id == 'pound' and _has_entry(contract, 'ability:cutecharm:defender'):
        out.append(_cute_charm_case(b, facts))

    if move_id == 'attract':
        out.append(_attract_end_update_case(b, facts))

    if move_id == 'block':
        out.append(_block_on_hit_case(b, facts))
        out.append(_block_gen3_ghost_case(b, facts))

    return out
