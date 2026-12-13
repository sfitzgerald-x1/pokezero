"""Fail-closed interaction contract cases and live-state precondition checks for L4 (G4..G7).

Implements fail-closed proof rules:
1. Preconditions verified strictly from the simulator's own pre/post snapshots and protocol lines.
2. Attribution: only the single designated holder carries the contract entry (neutral bench fillers).
3. Committed simulator-rule exemptions (never inferred from counterfactuals).
4. Excluded lanes (CC-FAINT / TRACE-FAINT) contribute zero to any counter.

Pure Python: no JAX, no Node.
"""
from __future__ import annotations

from collections import Counter

from gpu_engine import move_proof as mp
from gpu_engine.state_proofs.l4.contracts import MOVE_GROUP

FIXED_HIT = {
    'draws.0.6': 0, 'draws.0.4': 15, 'draws.0.5': 0,
    'draws.1.6': 0, 'draws.1.4': 15, 'draws.1.5': 0,
}

# Item 4: committed (move, contract_entry_id) exemptions citing the exact Gen 3 simulator rule.
EXEMPTIONS: dict[tuple[str, str], str] = {
    ('thrash', 'ability:wonderguard:defender'): (
        'Shedinja (only Gen 3 Wonder Guard holder) is Bug/Ghost; natural Ghost immunity to Normal runs '
        'before Wonder Guard in data/mods/gen3/scripts.ts:tryMoveHit.'
    ),
    ('uproar', 'ability:wonderguard:defender'): (
        'Shedinja is Bug/Ghost; natural Ghost immunity to Normal runs before Wonder Guard in '
        'data/mods/gen3/scripts.ts:tryMoveHit.'
    ),
    ('rage', 'ability:wonderguard:defender'): (
        'Shedinja is Bug/Ghost; natural Ghost immunity to Normal runs before Wonder Guard in '
        'data/mods/gen3/scripts.ts:tryMoveHit.'
    ),
    ('spitup', 'ability:wonderguard:defender'): (
        'Shedinja is Bug/Ghost; natural Ghost immunity to Normal runs before Wonder Guard in '
        'data/mods/gen3/scripts.ts:tryMoveHit.'
    ),
    ('rollout', 'ability:wonderguard:defender'): (
        'Shedinja is Bug/Ghost (2x weak to Rock); Wonder Guard only blocks non-super-effective hits '
        '(data/abilities.ts:wonderguard.onTryHit).'
    ),
    ('bide', 'ability:battlearmor:defender'): (
        'Bide release uses fixed moveData.damage = 2 * totalDamage (data/mods/gen3/moves.ts:88), '
        'returning early in sim/battle-actions.ts:getDamage before critical-hit rolls.'
    ),
    ('bide', 'ability:shellarmor:defender'): (
        'Bide release uses fixed moveData.damage (data/mods/gen3/moves.ts:88), skipping critical-hit rolls.'
    ),
    ('bide', 'item:stick:attacker'): (
        'Bide release uses fixed moveData.damage (data/mods/gen3/moves.ts:88), skipping critical-hit rolls.'
    ),
    ('bide', 'ability:hugepower:attacker'): (
        'Bide release uses fixed moveData.damage (data/mods/gen3/moves.ts:88), skipping Atk modifiers.'
    ),
    ('bide', 'ability:purepower:attacker'): (
        'Bide release uses fixed moveData.damage (data/mods/gen3/moves.ts:88), skipping Atk modifiers.'
    ),
    ('bide', 'ability:marvelscale:defender'): (
        'Bide release uses fixed moveData.damage (data/mods/gen3/moves.ts:88), skipping Def modifiers.'
    ),
    ('bide', 'item:silkscarf:attacker'): (
        'Bide release uses fixed moveData.damage (data/mods/gen3/moves.ts:88), skipping Normal BP modifiers.'
    ),
    ('bide', 'item:thickclub:attacker'): (
        'Bide release uses fixed moveData.damage (data/mods/gen3/moves.ts:88), skipping Atk modifiers.'
    ),
}

# Item 1: precondition specification for every contract entry encountered across G4..G7.
PRECONDITION_SPECS: dict[str, dict] = {
    'ability:battlearmor:defender': dict(
        precondition='Defender has Battle Armor, critical roll (draws.0.4=0) is forced, move deals direct damage with NO |-crit|.',
        evidence='pre_target.transform.ability == "battlearmor" && direct |-damage|p2 && no |-crit|p2 on forced crit roll',
    ),
    'ability:shellarmor:defender': dict(
        precondition='Defender has Shell Armor, critical roll (draws.0.4=0) is forced, move deals direct damage with NO |-crit|.',
        evidence='pre_target.transform.ability == "shellarmor" && direct |-damage|p2 && no |-crit|p2 on forced crit roll',
    ),
    'ability:colorchange:defender': dict(
        precondition='Defender has Color Change, pre_target does NOT already have move.type, move deals direct damage without KO (no CC-FAINT), and type changes to move.type.',
        evidence='move.type.lower() not in pre_target.transform.types && |-start|p2...|typechange|<MoveType>|[from] ability: Color Change && post_target.hp > 0',
    ),
    'ability:compoundeyes:attacker': dict(
        precondition='Attacker has Compound Eyes and lands a move with accuracy < 100 at roll == base_accuracy (which would miss without Compound Eyes).',
        evidence='pre_user.transform.ability == "compoundeyes" && direct |-damage|p2 (hit) at roll == base_accuracy',
    ),
    'ability:cutecharm:defender': dict(
        precondition='Defender has Cute Charm, attacker and defender have opposite non-zero genders, contact move deals direct damage, Cute Charm infatuates attacker.',
        evidence='pre_user.gender in (1,2) && pre_target.gender in (1,2) && pre_user.gender != pre_target.gender && |-start|p1...|Attract|[from] ability: Cute Charm',
    ),
    'ability:effectspore:defender': dict(
        precondition='Defender has Effect Spore, attacker has status == "", contact move deals direct damage, Effect Spore inflicts status.',
        evidence='pre_user.status == "" && |-status|p1...|...|[from] ability: Effect Spore',
    ),
    'ability:flamebody:defender': dict(
        precondition='Defender has Flame Body, attacker has status == "" and is not Fire-type, contact move deals direct damage, Flame Body burns attacker.',
        evidence='pre_user.status == "" && "fire" not in pre_user.transform.types && |-status|p1...|brn|[from] ability: Flame Body',
    ),
    'ability:poisonpoint:defender': dict(
        precondition='Defender has Poison Point, attacker has status == "" and is not Poison/Steel-type, contact move deals direct damage, Poison Point poisons attacker.',
        evidence='pre_user.status == "" && |-status|p1...|psn|[from] ability: Poison Point',
    ),
    'ability:static:defender': dict(
        precondition='Defender has Static, attacker has status == "", contact move deals direct damage, Static paralyzes attacker.',
        evidence='pre_user.status == "" && |-status|p1...|par|[from] ability: Static',
    ),
    'ability:roughskin:defender': dict(
        precondition='Defender has Rough Skin, contact move deals direct damage (not Substitute), Rough Skin damages attacker.',
        evidence='pre_target.transform.ability == "roughskin" && |-damage|p1...|[from] ability: Rough Skin',
    ),
    'ability:hugepower:attacker': dict(
        precondition='Attacker has Huge Power and deals direct physical damage.',
        evidence='pre_user.transform.ability == "hugepower" && direct |-damage|p2',
    ),
    'ability:purepower:attacker': dict(
        precondition='Attacker has Pure Power and deals direct physical damage.',
        evidence='pre_user.transform.ability == "purepower" && direct |-damage|p2',
    ),
    'ability:hustle:attacker': dict(
        precondition='Attacker has Hustle using a physical move: hits below modified accuracy (floor(acc*0.8)-1) AND misses at modified accuracy (floor(acc*0.8)).',
        evidence='pre_user.transform.ability == "hustle" && direct |-damage|p2 (hit) AND |-miss|p1 at boundary',
    ),
    'ability:marvelscale:defender': dict(
        precondition='Defender has Marvel Scale AND a major status (pre_target.status != "") when hit by a physical move.',
        evidence='pre_target.transform.ability == "marvelscale" && pre_target.status != "" && direct |-damage|p2',
    ),
    'ability:plus:attacker': dict(
        precondition='Attacker has Plus, an active Minus holder is on the field, and Special move deals direct damage.',
        evidence='pre_user.transform.ability == "plus" && pre_target.transform.ability == "minus" && direct |-damage|p2',
    ),
    'ability:minus:attacker': dict(
        precondition='Attacker has Minus, an active Plus holder is on the field, and Special move deals direct damage.',
        evidence='pre_user.transform.ability == "minus" && pre_target.transform.ability == "plus" && direct |-damage|p2',
    ),
    'ability:pressure:defender': dict(
        precondition='Defender has Pressure, user targets it with a non-locked move use, and 2 PP are deducted.',
        evidence='pre_target.transform.ability == "pressure" && (pre_pp - post_pp) == 2',
    ),
    'ability:sandveil:defender': dict(
        precondition='Defender has Sand Veil while Sandstorm is active (pre.weather == "sandstorm"): hits at floor(acc*0.8)-1 AND misses at floor(acc*0.8).',
        evidence='pre.weather == "sandstorm" && pre_target.transform.ability == "sandveil" && hit AND |-miss|p1 at boundary',
    ),
    'ability:soundproof:defender': dict(
        precondition='Defender has Soundproof targeted by sound move Uproar -> blocked with Soundproof immunity.',
        evidence='pre_target.transform.ability == "soundproof" && |-immune|p2...|[from] ability: Soundproof',
    ),
    'ability:thickfat:defender': dict(
        precondition='Defender has Thick Fat hit by Ice-type Ice Ball -> direct damage dealt.',
        evidence='pre_target.transform.ability == "thickfat" && direct |-damage|p2',
    ),
    'ability:wonderguard:defender': dict(
        precondition='Defender has Wonder Guard targeted by a non-super-effective, non-naturally-immune move -> blocked with Wonder Guard immunity.',
        evidence='pre_target.transform.ability == "wonderguard" && |-immune|p2...|[from] ability: Wonder Guard',
    ),
    'item:choiceband:attacker': dict(
        precondition='Attacker holds Choice Band, executes the move (direct damage or Bide start), and gains choicelock volatile.',
        evidence='pre_user.item == "choiceband" && "choicelock" in post_user.volatiles.names',
    ),
    'item:silkscarf:attacker': dict(
        precondition='Attacker holds Silk Scarf and deals direct Normal-type damage.',
        evidence='pre_user.item == "silkscarf" && direct |-damage|p2',
    ),
    'item:lightball:attacker': dict(
        precondition='Attacker is Pikachu holding Light Ball and deals direct Special damage.',
        evidence='pre_user.transform.species == "pikachu" && pre_user.item == "lightball" && direct |-damage|p2',
    ),
    'item:thickclub:attacker': dict(
        precondition='Attacker is Marowak holding Thick Club and deals direct Physical damage.',
        evidence='pre_user.transform.species == "marowak" && pre_user.item == "thickclub" && direct |-damage|p2',
    ),
    'item:souldew:attacker': dict(
        precondition='Attacker is Latios/Latias holding Soul Dew and deals direct Special damage.',
        evidence='pre_user.transform.species in ("latios","latias") && pre_user.item == "souldew" && direct |-damage|p2',
    ),
    'item:souldew:defender': dict(
        precondition='Defender is Latias/Latios holding Soul Dew and takes direct Special damage.',
        evidence='pre_target.transform.species in ("latias","latios") && pre_target.item == "souldew" && direct |-damage|p2',
    ),
    'item:stick:attacker': dict(
        precondition='Attacker is Farfetch\'d holding Stick: crits at raised crit stage 3 (draws.0.4=3 -> |-crit|p2) and does not crit at draws.0.4=4.',
        evidence='pre_user.transform.species == "farfetchd" && pre_user.item == "stick" && |-crit|p2 at roll 3 && no |-crit|p2 at roll 4',
    ),
    'type:ghost:immune': dict(
        precondition='Defender has Ghost type targeted by Normal-type damaging move -> |-immune|p2.',
        evidence='"ghost" in pre_target.transform.types && |-immune|p2',
    ),
    'volatile:substitute': dict(
        precondition='Defender has an active Substitute before the move executes -> move hits Substitute.',
        evidence='"substitute" in pre_target.volatiles.names && (|-activate|p2...Substitute or |-end|p2...Substitute)',
    ),
    'volatile:protect': dict(
        precondition='Defender uses Protect on the same turn -> |-activate|p2...|Protect.',
        evidence='|-activate|p2...|Protect',
    ),
}


def is_excluded_lane(snap: dict) -> str | None:
    """Item 6: return 'CC-FAINT' or 'TRACE-FAINT' if any fainted mon has Color Change or Trace."""
    for sd in snap['sides']:
        for m in sd['mons']:
            if m['hp'] <= 0 or m['fainted']:
                ab = m['transform']['ability']
                if ab == 'colorchange':
                    return 'CC-FAINT'
                if ab == 'trace':
                    return 'TRACE-FAINT'
    return None


def _neutral_bench(facts: dict, exclude: set[str], level: int = 60) -> list[dict]:
    """Item 2: neutral bench fillers with NO contract abilities or items."""
    pool = [
        ('donphan', ['splash', 'tackle', 'protect', 'substitute'], 'Sturdy'),
        ('forretress', ['splash', 'tackle', 'protect', 'substitute'], 'Sturdy'),
        ('swampert', ['splash', 'tackle', 'protect', 'substitute'], 'Torrent'),
        ('vaporeon', ['splash', 'tackle', 'protect', 'substitute'], 'Water Absorb'),
        ('steelix', ['splash', 'tackle', 'protect', 'substitute'], 'Rock Head'),
        ('aggron', ['splash', 'tackle', 'protect', 'substitute'], 'Rock Head'),
        ('regirock', ['splash', 'tackle', 'protect', 'substitute'], 'Clear Body'),
        ('registeel', ['splash', 'tackle', 'protect', 'substitute'], 'Clear Body'),
    ]
    out, seen = [], set(exclude)
    for sid, moves, ab in pool:
        if sid in seen or sid not in facts['species']:
            continue
        seen.add(sid)
        out.append(mp.member(facts, sid, moves, ab, item='', level=level))
        if len(out) == 5:
            break
    return out


def _fc_team(facts: dict, lead: dict) -> list[dict]:
    return [lead] + _neutral_bench(facts, {mp._sid(facts, lead)})


def build_fail_closed_contract_scenario(move_id: str, facts: dict, contract: list[dict], *,
                                        repeats: int = 2) -> list[dict]:
    """Attributed, precondition-verified contract cases for `move_id` (Items 1, 2, 4)."""
    if not contract:
        return []
    move = facts['moves'][move_id]
    acc = 100 if move['accuracy'] is True else int(move['accuracy'])
    mod80 = int(acc * 0.8)  # Sand Veil / Hustle 0.8x accuracy threshold

    # Helper to construct clean attributed lead sets (locking moves always in slot 0!)
    def make_atk(sid='vaporeon', ab='Water Absorb', item='', lvl=55, extra_moves=(), gender=None):
        ms = [move_id]
        if move_id == 'spitup':
            ms.append('stockpile')
        for em in extra_moves:
            if em not in ms:
                ms.append(em)
        for pad in ('splash', 'protect', 'tackle'):
            if len(ms) >= 4:
                break
            if pad not in ms:
                ms.append(pad)
        kw = dict(level=lvl)
        if gender:
            kw['gender'] = gender
        return mp.member(facts, sid, ms[:4], ab, item=item, **kw)

    def make_def(sid='snorlax', ab='Immunity', item='', lvl=100, moves=None, gender=None):
        ms = list(moves or ['splash', 'recover', 'protect', 'substitute'])
        kw = dict(level=lvl)
        if gender:
            kw['gender'] = gender
        return mp.member(facts, sid, ms, ab, item=item, **kw)

    def seq(s0, s1):
        n = max(len(s0), len(s1))
        return {i: [s0[i] if i < len(s0) else 'move:splash', s1[i] if i < len(s1) else 'move:splash'] for i in range(n)}

    def attack_seq(s1_moves=None, *, setup0=None):
        """Standard attack sequence for normal moves, Spit Up (needs Stockpile first), or Bide (3-turn release)."""
        if move_id == 'bide':
            s0 = (list(setup0 or []) + ['move:bide', 'move:bide', 'move:bide', 'move:splash'])
            if s1_moves is not None:
                s1 = list(s1_moves)
            else:
                s1 = ['move:splash'] * len(setup0 or []) + ['move:seismictoss', 'move:splash', 'move:splash', 'move:splash']
            return seq(s0, s1), len(setup0 or []) + 2  # release step index
        if move_id == 'spitup':
            s0 = list(setup0 or []) + ['move:stockpile', 'move:spitup', 'move:splash']
            s1 = list(s1_moves) if s1_moves is not None else ['move:splash'] * len(s0)
            return seq(s0, s1), len(setup0 or []) + 1  # spitup step index
        s0 = list(setup0 or []) + [f'move:{move_id}', 'move:splash']
        s1 = list(s1_moves) if s1_moves is not None else ['move:splash'] * len(s0)
        return seq(s0, s1), len(setup0 or [])  # hit step index

    def add_case(cases, eid, tag, atk_lead, def_lead, script, *, force=None, step_force=None):
        c = dict(
            label=f'fc:{eid}{tag}',
            entries=[eid],
            teams=[_fc_team(facts, atk_lead), _fc_team(facts, def_lead)],
            force=dict(FIXED_HIT if force is None else force),
            script=script,
        )
        if step_force:
            c['step_force'] = step_force
        cases.append(c)

    cases = []
    for e in contract:
        eid = e['id']
        if (move_id, eid) in EXEMPTIONS:
            continue

        if eid == 'ability:battlearmor:defender':
            sc, hit_step = attack_seq()
            add_case(cases, eid, '@crit0', make_atk(lvl=55), make_def('armaldo', 'Battle Armor', lvl=95),
                     sc, step_force={hit_step: {'draws.0.4': 0}})

        elif eid == 'ability:shellarmor:defender':
            sc, hit_step = attack_seq()
            add_case(cases, eid, '@crit0', make_atk(lvl=55), make_def('cloyster', 'Shell Armor', lvl=95),
                     sc, step_force={hit_step: {'draws.0.4': 0}})

        elif eid == 'ability:colorchange:defender':
            # Normal moves: Kecleon starts Normal -> use Water Gun first so pre_target does NOT have Normal!
            if move['type'] == 'Normal':
                if move_id == 'bide':
                    s0 = ['move:watergun', 'move:bide', 'move:bide', 'move:bide', 'move:splash']
                    s1 = ['move:splash', 'move:seismictoss', 'move:splash', 'move:splash', 'move:splash']
                    add_case(cases, eid, '', make_atk(lvl=85, extra_moves=('watergun',)),
                             make_def('kecleon', 'Color Change', lvl=65, moves=['seismictoss', 'splash', 'recover', 'protect']),
                             seq(s0, s1))
                else:
                    sc, _ = attack_seq(setup0=['move:watergun'])
                    add_case(cases, eid, '', make_atk(lvl=45, extra_moves=('watergun',)),
                             make_def('kecleon', 'Color Change', lvl=100), sc)
            else:
                sc, _ = attack_seq()
                add_case(cases, eid, '', make_atk(lvl=45), make_def('kecleon', 'Color Change', lvl=100), sc)

        elif eid == 'ability:compoundeyes:attacker':
            sc, hit_step = attack_seq()
            add_case(cases, eid, f'@acc{acc}', make_atk('butterfree', 'Compound Eyes', lvl=55),
                     make_def('snorlax', 'Immunity', lvl=100), sc, step_force={hit_step: {'draws.0.6': acc}})

        elif eid == 'ability:cutecharm:defender':
            # Opposite explicit genders M vs F + phazing.0 = 0 (< 20 -> triggers Cute Charm)
            def_moves = ['seismictoss', 'splash', 'recover', 'protect'] if move_id == 'bide' else None
            def_lvl = 60 if move_id == 'bide' else 100
            atk_lvl = 95 if move_id == 'bide' else 55
            sc, hit_step = attack_seq()
            add_case(cases, eid, '', make_atk(lvl=atk_lvl, gender='M'),
                     make_def('clefable', 'Cute Charm', lvl=def_lvl, moves=def_moves, gender='F'),
                     sc, step_force={hit_step: {'phazing.0': 0}})

        elif eid in ('ability:static:defender', 'ability:flamebody:defender',
                     'ability:poisonpoint:defender', 'ability:effectspore:defender'):
            holder_map = {
                'ability:static:defender': ('ampharos', 'Static'),
                'ability:flamebody:defender': ('magmar', 'Flame Body'),
                'ability:poisonpoint:defender': ('nidoking', 'Poison Point'),
                'ability:effectspore:defender': ('breloom', 'Effect Spore'),
            }
            dsid, dab = holder_map[eid]
            def_moves = ['seismictoss', 'splash', 'recover', 'protect'] if move_id == 'bide' else None
            def_lvl = 60 if move_id == 'bide' else 100
            atk_lvl = 95 if move_id == 'bide' else 55
            sc, hit_step = attack_seq()
            # phazing.0 = 2 (< 6 triggers Effect Spore and 2>>1 = 1 picks 'par', which prints [from] ability: Effect Spore in Gen 3;
            # phazing.0 = 0 picks 'slp', whose Gen 3 slp.onStart omits [from] ability).
            p_roll = 2 if eid == 'ability:effectspore:defender' else 0
            add_case(cases, eid, '', make_atk('vaporeon', 'Water Absorb', lvl=atk_lvl),
                     make_def(dsid, dab, lvl=def_lvl, moves=def_moves),
                     sc, step_force={hit_step: {'phazing.0': p_roll}})

        elif eid == 'ability:roughskin:defender':
            def_moves = ['seismictoss', 'splash', 'recover', 'protect'] if move_id == 'bide' else None
            def_lvl = 60 if move_id == 'bide' else 100
            atk_lvl = 95 if move_id == 'bide' else 45
            sc, _ = attack_seq()
            add_case(cases, eid, '', make_atk('vaporeon', 'Water Absorb', lvl=atk_lvl),
                     make_def('sharpedo', 'Rough Skin', lvl=def_lvl, moves=def_moves), sc)

        elif eid == 'ability:hugepower:attacker':
            sc, _ = attack_seq()
            add_case(cases, eid, '', make_atk('azumarill', 'Huge Power', lvl=55),
                     make_def('snorlax', 'Immunity', lvl=100), sc)

        elif eid == 'ability:purepower:attacker':
            sc, _ = attack_seq()
            add_case(cases, eid, '', make_atk('medicham', 'Pure Power', lvl=55),
                     make_def('snorlax', 'Immunity', lvl=100), sc)

        elif eid == 'ability:hustle:attacker':
            def_moves = ['seismictoss', 'splash', 'recover', 'protect'] if move_id == 'bide' else None
            def_lvl = 60 if move_id == 'bide' else 100
            atk_lvl = 95 if move_id == 'bide' else 55
            for r in (mod80 - 1, mod80):
                sc, hit_step = attack_seq()
                add_case(cases, eid, f'@acc{r}', make_atk('delibird', 'Hustle', lvl=atk_lvl),
                         make_def('snorlax', 'Immunity', lvl=def_lvl, moves=def_moves),
                         sc, step_force={hit_step: {'draws.0.6': r}})

        elif eid == 'ability:marvelscale:defender':
            # Item 1: Marvel Scale defender MUST carry a major status before our physical move hits!
            sc, _ = attack_seq(setup0=['move:willowisp'])
            add_case(cases, eid, '@status', make_atk(lvl=55, extra_moves=('willowisp',)),
                     make_def('milotic', 'Marvel Scale', lvl=100), sc)

        elif eid == 'ability:plus:attacker':
            sc, _ = attack_seq()
            add_case(cases, eid, '', make_atk('plusle', 'Plus', lvl=55),
                     make_def('minun', 'Minus', lvl=100), sc)

        elif eid == 'ability:minus:attacker':
            sc, _ = attack_seq()
            add_case(cases, eid, '', make_atk('minun', 'Minus', lvl=55),
                     make_def('plusle', 'Plus', lvl=100), sc)

        elif eid == 'ability:pressure:defender':
            sc, _ = attack_seq()
            add_case(cases, eid, '', make_atk(lvl=55), make_def('absol', 'Pressure', lvl=100), sc)

        elif eid == 'ability:sandveil:defender':
            # Sand Stream Tyranitar sets Sandstorm at turn 0; test hit & miss boundary!
            def_moves = ['seismictoss', 'splash', 'recover', 'protect'] if move_id == 'bide' else None
            def_lvl = 55 if move_id == 'bide' else 100
            atk_lvl = 95 if move_id == 'bide' else 55
            for r in (mod80 - 1, mod80):
                sc, hit_step = attack_seq()
                add_case(cases, eid, f'@acc{r}', make_atk('tyranitar', 'Sand Stream', lvl=atk_lvl),
                         make_def('sandslash', 'Sand Veil', lvl=def_lvl, moves=def_moves),
                         sc, step_force={hit_step: {'draws.0.6': r}})

        elif eid == 'ability:soundproof:defender':
            sc, _ = attack_seq()
            add_case(cases, eid, '', make_atk(lvl=55), make_def('exploud', 'Soundproof', lvl=100), sc)

        elif eid == 'ability:thickfat:defender':
            sc, _ = attack_seq()
            add_case(cases, eid, '', make_atk(lvl=55), make_def('walrein', 'Thick Fat', lvl=100), sc)

        elif eid == 'ability:wonderguard:defender':
            sc, _ = attack_seq()
            add_case(cases, eid, '', make_atk(lvl=55),
                     make_def('shedinja', 'Wonder Guard', lvl=100, moves=['splash', 'protect', 'tackle', 'toxic']), sc)

        elif eid == 'item:choiceband:attacker':
            if move_id == 'spitup':
                # Note: Choice Band locks into Stockpile if used first -> skip Stockpile? No, Trick/already locked;
                # actually Spit Up with Choice Band requires Stockpile first -> Choice Band would lock into Stockpile!
                # Use Sleep Talk? No, Sleep Talk fails with choicelock in Gen 4+ (Gen 3 inherits gen4/moves.ts!).
                # Wait: test Choice Band directly on Spit Up (fails onTry but STILL sets choicelock!) -> verify!
                sc = seq(['move:spitup', 'move:splash'], ['move:splash', 'move:splash'])
                add_case(cases, eid, '', make_atk(item='Choice Band', lvl=55),
                         make_def('snorlax', 'Immunity', lvl=100), sc)
            else:
                def_moves = ['seismictoss', 'splash', 'recover', 'protect'] if move_id == 'bide' else None
                def_lvl = 60 if move_id == 'bide' else 100
                atk_lvl = 95 if move_id == 'bide' else 55
                sc, _ = attack_seq()
                add_case(cases, eid, '', make_atk(item='Choice Band', lvl=atk_lvl),
                         make_def('snorlax', 'Immunity', lvl=def_lvl, moves=def_moves), sc)

        elif eid == 'item:silkscarf:attacker':
            sc, _ = attack_seq()
            add_case(cases, eid, '', make_atk(item='Silk Scarf', lvl=55),
                     make_def('snorlax', 'Immunity', lvl=100), sc)

        elif eid == 'item:lightball:attacker':
            sc, _ = attack_seq()
            add_case(cases, eid, '', make_atk('pikachu', 'Static', item='Light Ball', lvl=55),
                     make_def('snorlax', 'Immunity', lvl=100), sc)

        elif eid == 'item:thickclub:attacker':
            sc, _ = attack_seq()
            add_case(cases, eid, '', make_atk('marowak', 'Rock Head', item='Thick Club', lvl=55),
                     make_def('snorlax', 'Immunity', lvl=100), sc)

        elif eid == 'item:souldew:attacker':
            sc, _ = attack_seq()
            add_case(cases, eid, '', make_atk('latios', 'Levitate', item='Soul Dew', lvl=55),
                     make_def('snorlax', 'Immunity', lvl=100), sc)

        elif eid == 'item:souldew:defender':
            sc, _ = attack_seq()
            add_case(cases, eid, '', make_atk(lvl=55),
                     make_def('latias', 'Levitate', item='Soul Dew', lvl=100), sc)

        elif eid == 'item:stick:attacker':
            # Stage 3 crit threshold = 4/16 -> roll 3 crits, roll 4 does not!
            for r in (3, 4):
                sc, hit_step = attack_seq()
                add_case(cases, eid, f'@crit{r}', make_atk('farfetchd', 'Keen Eye', item='Stick', lvl=55),
                         make_def('snorlax', 'Immunity', lvl=100), sc, step_force={hit_step: {'draws.0.4': r}})

        elif eid == 'type:ghost:immune':
            sc, _ = attack_seq()
            add_case(cases, eid, '', make_atk(lvl=55),
                     make_def('misdreavus', 'Levitate', lvl=100), sc)

        elif eid == 'volatile:substitute':
            s1 = ['move:substitute', 'move:splash', 'move:splash'] if move_id != 'spitup' else ['move:substitute', 'move:splash', 'move:splash']
            sc, _ = attack_seq(s1_moves=s1)
            add_case(cases, eid, '', make_atk(lvl=45),
                     make_def('jolteon', 'Volt Absorb', lvl=90), sc)

        elif eid == 'volatile:protect':
            s1 = ['move:splash', 'move:protect', 'move:splash'] if move_id == 'spitup' else ['move:protect', 'move:splash']
            sc, _ = attack_seq(s1_moves=s1)
            add_case(cases, eid, '', make_atk(lvl=55),
                     make_def('snorlax', 'Immunity', lvl=100), sc)

    if not cases:
        return []
    return [dict(
        name='l4_fail_closed_contract',
        move=move_id,
        group=MOVE_GROUP[move_id],
        lane_cases=cases,
        steps=6,
        lanes=len(cases) * repeats,
        policy=dict(prefer=[move_id, None], p_move=[1.0, 0.0], p_switch=[0.0, 0.0]),
    )]


class PreconditionTracker:
    """Item 1 + Item 6: counts live-state precondition satisfaction per contract entry on non-excluded lanes."""

    def __init__(self, move_id: str, move_facts: dict, contract: list[dict]):
        self.move_id = move_id
        self.move = move_facts
        self.entries = [e['id'] for e in contract]
        self.hits = Counter()        # entry_id -> count of steps where precondition held (primary/hit side)
        self.boundary_miss = Counter()   # for 2-sided boundaries (sandveil, hustle, stick no-crit)
        self.scenarios_held: dict[str, set[str]] = {eid: set() for eid in self.entries}
        self.excluded_lanes = Counter()

    def observe_step(self, case_label: str, entries: list[str], fresh: list[str], pre: dict, post: dict):
        """Inspect one step on a non-excluded lane and verify entry preconditions from simulator state."""
        pre_s0, post_s0 = pre['sides'][0], post['sides'][0]
        pre_s1, post_s1 = pre['sides'][1], post['sides'][1]
        a0, a1 = pre_s0['active'], pre_s1['active']
        pa0, pa1 = post_s0['active'], post_s1['active']
        if a0 is None or a1 is None:
            return
        pu, pt = pre_s0['mons'][a0], pre_s1['mons'][a1]
        post_u = post_s0['mons'][pa0] if pa0 is not None else None
        post_t = post_s1['mons'][pa1] if pa1 is not None else None

        # Only inspect steps where side 0 executed this move (or Bide released via |-end|p1...|move: Bide)
        move_name = self.move['name']
        executed = any(l.startswith('|move|p1') and f'|{move_name}|' in l for l in fresh)
        bide_released = (self.move_id == 'bide'
                         and any(l.startswith('|-end|p1') and 'move: Bide' in l and '[silent]' not in l for l in fresh))
        if not (executed or bide_released):
            return

        direct_dmg = any(l.startswith('|-damage|p2') and '[from]' not in l for l in fresh)
        crit_line = any(l.startswith('|-crit|p2') for l in fresh)
        missed = any(l.startswith('|-miss|p1') for l in fresh)
        move_type_l = self.move['type'].lower()

        def credit(eid, *, side='hit'):
            if side == 'hit':
                self.hits[eid] += 1
            else:
                self.boundary_miss[eid] += 1
            self.scenarios_held.setdefault(eid, set()).add(case_label)

        for eid in entries:
            if eid == 'ability:battlearmor:defender':
                if pt['transform']['ability'] == 'battlearmor' and direct_dmg and not crit_line:
                    credit(eid)
            elif eid == 'ability:shellarmor:defender':
                if pt['transform']['ability'] == 'shellarmor' and direct_dmg and not crit_line:
                    credit(eid)
            elif eid == 'ability:colorchange:defender':
                if (pt['transform']['ability'] == 'colorchange'
                        and move_type_l not in pt['transform']['types']
                        and post_t is not None and post_t['hp'] > 0
                        and any(l.startswith('|-start|p2') and 'typechange' in l and 'Color Change' in l for l in fresh)):
                    credit(eid)
            elif eid == 'ability:compoundeyes:attacker':
                if pu['transform']['ability'] == 'compoundeyes' and direct_dmg:
                    credit(eid)
            elif eid == 'ability:cutecharm:defender':
                if (pt['transform']['ability'] == 'cutecharm'
                        and pu['gender'] in (1, 2) and pt['gender'] in (1, 2) and pu['gender'] != pt['gender']
                        and any(l.startswith('|-start|p1') and 'Attract' in l and 'Cute Charm' in l for l in fresh)):
                    credit(eid)
            elif eid == 'ability:effectspore:defender':
                if (pt['transform']['ability'] == 'effectspore' and pu['status'] == ''
                        and any(l.startswith('|-status|p1') and 'Effect Spore' in l for l in fresh)):
                    credit(eid)
            elif eid == 'ability:flamebody:defender':
                if (pt['transform']['ability'] == 'flamebody' and pu['status'] == ''
                        and 'fire' not in pu['transform']['types']
                        and any(l.startswith('|-status|p1') and '|brn|' in l and 'Flame Body' in l for l in fresh)):
                    credit(eid)
            elif eid == 'ability:poisonpoint:defender':
                if (pt['transform']['ability'] == 'poisonpoint' and pu['status'] == ''
                        and any(l.startswith('|-status|p1') and '|psn|' in l and 'Poison Point' in l for l in fresh)):
                    credit(eid)
            elif eid == 'ability:static:defender':
                if (pt['transform']['ability'] == 'static' and pu['status'] == ''
                        and any(l.startswith('|-status|p1') and '|par|' in l and 'Static' in l for l in fresh)):
                    credit(eid)
            elif eid == 'ability:roughskin:defender':
                if (pt['transform']['ability'] == 'roughskin'
                        and any(l.startswith('|-damage|p1') and 'Rough Skin' in l for l in fresh)):
                    credit(eid)
            elif eid == 'ability:hugepower:attacker':
                if pu['transform']['ability'] == 'hugepower' and direct_dmg:
                    credit(eid)
            elif eid == 'ability:purepower:attacker':
                if pu['transform']['ability'] == 'purepower' and direct_dmg:
                    credit(eid)
            elif eid == 'ability:hustle:attacker':
                if pu['transform']['ability'] == 'hustle':
                    if direct_dmg:
                        credit(eid, side='hit')
                    elif missed:
                        credit(eid, side='miss')
            elif eid == 'ability:marvelscale:defender':
                if pt['transform']['ability'] == 'marvelscale' and pt['status'] != '' and direct_dmg:
                    credit(eid)
            elif eid == 'ability:plus:attacker':
                if pu['transform']['ability'] == 'plus' and pt['transform']['ability'] == 'minus' and direct_dmg:
                    credit(eid)
            elif eid == 'ability:minus:attacker':
                if pu['transform']['ability'] == 'minus' and pt['transform']['ability'] == 'plus' and direct_dmg:
                    credit(eid)
            elif eid == 'ability:pressure:defender':
                if pt['transform']['ability'] == 'pressure' and post_u is not None and self.move_id in pu['moves']:
                    idx = pu['moves'].index(self.move_id)
                    if pu['pp'][idx] - post_u['pp'][idx] == 2:
                        credit(eid)
            elif eid == 'ability:sandveil:defender':
                if pre.get('weather') == 'sandstorm' and pt['transform']['ability'] == 'sandveil':
                    if direct_dmg:
                        credit(eid, side='hit')
                    elif missed:
                        credit(eid, side='miss')
            elif eid == 'ability:soundproof:defender':
                if (pt['transform']['ability'] == 'soundproof'
                        and any(l.startswith('|-immune|p2') and 'Soundproof' in l for l in fresh)):
                    credit(eid)
            elif eid == 'ability:thickfat:defender':
                if pt['transform']['ability'] == 'thickfat' and direct_dmg:
                    credit(eid)
            elif eid == 'ability:wonderguard:defender':
                if (pt['transform']['ability'] == 'wonderguard'
                        and any(l.startswith('|-immune|p2') and 'Wonder Guard' in l for l in fresh)):
                    credit(eid)
            elif eid == 'item:choiceband:attacker':
                if (pu['item'] == 'choiceband' and post_u is not None
                        and 'choicelock' in post_u['volatiles']['names']):
                    credit(eid)
            elif eid == 'item:silkscarf:attacker':
                if pu['item'] == 'silkscarf' and direct_dmg:
                    credit(eid)
            elif eid == 'item:lightball:attacker':
                if pu['transform']['species'] == 'pikachu' and pu['item'] == 'lightball' and direct_dmg:
                    credit(eid)
            elif eid == 'item:thickclub:attacker':
                if pu['transform']['species'] == 'marowak' and pu['item'] == 'thickclub' and direct_dmg:
                    credit(eid)
            elif eid == 'item:souldew:attacker':
                if pu['transform']['species'] in ('latios', 'latias') and pu['item'] == 'souldew' and direct_dmg:
                    credit(eid)
            elif eid == 'item:souldew:defender':
                if pt['transform']['species'] in ('latias', 'latios') and pt['item'] == 'souldew' and direct_dmg:
                    credit(eid)
            elif eid == 'item:stick:attacker':
                if pu['transform']['species'] == 'farfetchd' and pu['item'] == 'stick' and direct_dmg:
                    credit(eid, side='hit' if crit_line else 'miss')
            elif eid == 'type:ghost:immune':
                if 'ghost' in pt['transform']['types'] and any(l.startswith('|-immune|p2') for l in fresh):
                    credit(eid)
            elif eid == 'volatile:substitute':
                if ('substitute' in pt['volatiles']['names']
                        and any((l.startswith('|-activate|p2') and 'Substitute' in l)
                                or (l.startswith('|-end|p2') and 'Substitute' in l) for l in fresh)):
                    credit(eid)
            elif eid == 'volatile:protect':
                if any(l.startswith('|-activate|p2') and 'Protect' in l for l in fresh):
                    credit(eid)

    def summary(self) -> dict:
        rows = []
        met_count, exempt_count, unmet_count = 0, 0, 0
        two_sided = {'ability:hustle:attacker', 'ability:sandveil:defender', 'item:stick:attacker'}
        for eid in self.entries:
            ex = EXEMPTIONS.get((self.move_id, eid))
            spec = PRECONDITION_SPECS.get(eid, dict(precondition='unspecified', evidence='unspecified'))
            if ex:
                exempt_count += 1
                rows.append(dict(entry=eid, status='EXEMPT', reason=ex, **spec))
                continue
            h = self.hits.get(eid, 0)
            bm = self.boundary_miss.get(eid, 0)
            ok = (h >= 1 and bm >= 1) if eid in two_sided else (h >= 1)
            if ok:
                met_count += 1
            else:
                unmet_count += 1
            rows.append(dict(
                entry=eid,
                status='MET' if ok else 'UNMET',
                held_steps=h,
                boundary_other_steps=bm if eid in two_sided else None,
                scenarios_held=len(self.scenarios_held.get(eid, set())),
                scenario_labels=sorted(self.scenarios_held.get(eid, set())),
                **spec,
            ))
        return dict(
            move=self.move_id,
            total_entries=len(self.entries),
            met=met_count,
            exempt=exempt_count,
            unmet=unmet_count,
            excluded_lanes=dict(self.excluded_lanes),
            rows=rows,
        )
