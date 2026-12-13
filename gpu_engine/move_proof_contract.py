"""The move proof's contracts and coverage rules (pure: no JAX, no Node).

Three contracts decide what a move's proof must contain before its state verdict can be PROVEN
(``gpu_engine/move_proof.py`` runs the battles):

- the INTERACTION CONTRACT (``interaction_contract``): every ability, item, type and volatile that can change this move's
  outcome, derived mechanically from the pinned simulator's Gen 3 data. An ability or item enters when it has a handler
  of an event the move raises (the handler's own source decides relevance: a handler that names types, move flags, a
  damage category, statuses, volatiles or stats enters only for a move that has one of them); a type enters when the
  simulator's type chart makes it immune to the move's type or to a status the move inflicts. Each entry gets lanes
  where it must occur (the holder placed where the interaction happens, the roll forced), and it must be ENCOUNTERED;
- the COVERAGE RULES (``requirements``): counted from what the simulator printed, never from the configured tape: the
  move executed in every scenario; successful hits; each effect applied; for a probabilistic effect an eligible
  non-application; each threshold consumed on each side against an eligible, non-immune, surviving target; each
  contract entry encountered with its precondition holding (``PRECONDITIONS``); each table leaf's own self-mutation
  detected with its first difference attributed to the entry (the harness proves itself; fail-closed: an errored or
  unattributed detection earns nothing);
- the COMPARISON CONTRACT (``COMPARED``, ``NOT_COMPARED``, ``defining_state``): what the state comparison reads, what
  it does not, and the rule that a move whose defining state is not compared, or whose battles meet a simulator
  volatile the comparison does not map, is not PROVEN.
"""
from __future__ import annotations

import re
from collections import Counter

GEN3_TYPES = ('Normal', 'Fire', 'Water', 'Electric', 'Grass', 'Ice', 'Fighting', 'Poison', 'Ground', 'Flying',
              'Psychic', 'Bug', 'Rock', 'Ghost', 'Dragon', 'Dark', 'Steel')
PHYSICAL_TYPES = frozenset({'Normal', 'Fighting', 'Flying', 'Poison', 'Ground', 'Rock', 'Bug', 'Ghost', 'Steel'})
FOE_TARGETS = frozenset({'normal', 'any', 'randomNormal', 'adjacentFoe', 'allAdjacentFoes', 'allAdjacent'})
STATUSES = ('par', 'slp', 'psn', 'tox', 'brn', 'frz')
STATS = ('atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion')
STAT_NAMES = {'atk': 'Attack', 'def': 'Defense', 'spa': 'Special Attack', 'spd': 'Special Defense', 'spe': 'Speed',
              'accuracy': 'accuracy', 'evasion': 'evasion'}

# ---------------------------------------------------------------------------------------------------- move facts

def statuses(move):
    out = [move['status']] if move.get('status') else []
    out += [s['status'] for s in move['secondaries'] if s.get('status')]
    return sorted(set(out))


def volatiles(move):
    out = [move['volatileStatus']] if move.get('volatileStatus') else []
    out += [s['volatileStatus'] for s in move['secondaries'] if s.get('volatileStatus')]
    return sorted(set(out))


def target_boosts(move):
    """Stage changes the move puts on its target: {stat: amount} (primary boosts on a foe target and secondaries')."""
    out = {}
    if move.get('boosts') and move['target'] != 'self':out.update(move['boosts'])
    for s in move['secondaries']:
        if s.get('boosts'):out.update(s['boosts'])
    return out


def self_boosts(move):
    out = {}
    if move.get('boosts') and move['target'] == 'self':out.update(move['boosts'])
    if move.get('self') and move['self'].get('boosts'):out.update(move['self']['boosts'])
    for s in move['secondaries']:
        if s.get('self') and s['self'].get('boosts'):out.update(s['self']['boosts'])
    return out


def effects(move):
    """The move's observable effects: [dict(id, kind, value, chance, on, secondary)] (pure). kind: status | volatile |
    boost | selfboost | weather. A 100% effect has no non-application to observe; its chance is 100. secondary: the
    effect comes from the move's secondaries (a roll, and Shield Dust, Substitute or Safeguard can stop it silently),
    even at chance 100."""
    out = []
    def add(kind, value, chance, on, secondary=False):
        key = f'{kind}:{value}' + (':self' if on == 'self' and kind != 'selfboost' else '')
        if all(e['id'] != key for e in out):
            out.append(dict(id=key, kind=kind, value=value, chance=chance, on=on, secondary=secondary))
    if move.get('status'):add('status', move['status'], 100, 'target')
    if move.get('volatileStatus'):add('volatile', move['volatileStatus'], 100, 'target' if move['target'] != 'self' else 'self')
    if move.get('boosts'):
        for stat, n in move['boosts'].items():
            add('selfboost' if move['target'] == 'self' else 'boost', f'{stat}{n:+d}', 100, 'self' if move['target'] == 'self' else 'target')
    if move.get('self') and move['self'].get('boosts'):
        for stat, n in move['self']['boosts'].items():add('selfboost', f'{stat}{n:+d}', 100, 'self')
    if (move.get('self') or {}).get('volatileStatus'):add('volatile', move['self']['volatileStatus'], 100, 'self')
    for s in move['secondaries']:
        c = s['chance']
        if s.get('status'):add('status', s['status'], c, 'target', True)
        if s.get('volatileStatus'):add('volatile', s['volatileStatus'], c, 'target', True)
        if s.get('boosts'):
            for stat, n in s['boosts'].items():add('boost', f'{stat}{n:+d}', c, 'target', True)
        if s.get('self') and s['self'].get('boosts'):
            for stat, n in s['self']['boosts'].items():add('selfboost', f'{stat}{n:+d}', c, 'self', True)
    if move.get('weather'):add('weather', move['weather'], 100, 'field')
    return out


def foe_targeting(move):
    return move['target'] in FOE_TARGETS


def damaging(move):
    return move['category'] != 'Status'


def checks_type_immunity(move):
    """Gen 3: a damaging move checks its type's immunity; a status move only when its data says ignoreImmunity: false
    (sim/battle-actions.ts tryMoveHit sets ignoreImmunity for Status moves otherwise)."""
    return foe_targeting(move) and (damaging(move) or move.get('ignoreImmunity') is False)


# ---------------------------------------------------------------------------------------------------- contract

def interaction_contract(move, facts, *, abilities, items, holders):
    """[dict(id, kind, name, ref, side, why, placeable)] (pure).

    Abilities and items come from ``facts['interactions'][move]``: move_proof.FACTS_SCRIPT runs each Gen 3 ability's
    and item's own handler of every event this move raises against stub holders (plain, and affected by what the move
    inflicts) and keeps those that act (return a value, change the move, or touch the battle or a Pokemon), plus
    onImmunity against the move's type, statuses and weather. Only the format's abilities and items enter
    (``abilities`` / ``items``: on Gen 3 random-battle sets / named by its generator, and in the engine vocabulary);
    the others are listed by ``out_of_format``, not compared. ``holders(ability_id)``: species that can hold it (an ability with none is kept and
    marked unplaceable, never dropped). Types come from the simulator's type chart; volatiles and states from the
    move's own data."""
    out = []
    def add(**entry):
        if all(e['id'] != entry['id'] for e in out):out.append(entry)
    for x in facts['interactions'][move['id']]:
        if x['kind'] == 'ability' and x['id'] in abilities:
            add(id=f'ability:{x["id"]}:{x["side"]}', kind='ability', name=x['name'], ref=x['id'], side=x['side'],
                why=x['why'], placeable=bool(holders(x['id'])))
        elif x['kind'] == 'item' and x['id'] in items:
            add(id=f'item:{x["id"]}:{x["side"]}', kind='item', name=x['name'], ref=x['id'], side=x['side'],
                why=x['why'], placeable=True)
    # The user's own recoil (Take Down, Submission): the scanner raises onDamage on the defender with the move as the
    # effect, so an ability that stops recoil damage on its holder (Rock Head: data/abilities.ts rockhead.onDamage,
    # effect.id === 'recoil') is added here, on the attacker's side.
    if move.get('recoil'):
        for aid, a in sorted((facts.get('abilities') or {}).items()):
            if aid in abilities and 'recoil' in (a.get('handlers') or {}).get('onDamage', ''):
                add(id=f'ability:{aid}:attacker', kind='ability', name=a['name'], ref=aid, side='attacker',
                    why=['onDamage(recoil) on the user'], placeable=bool(holders(aid)))
    if checks_type_immunity(move):
        for t in GEN3_TYPES:
            if facts['typeChart'][t.lower()].get(move['type'], 0) == 3:
                add(id=f'type:{t.lower()}:immune', kind='type', name=t, ref=t, side='defender',
                    why=[f'type chart: {t} is immune to {move["type"]}'], placeable=True)
    for s in statuses(move):
        for t in GEN3_TYPES:
            if facts['typeChart'][t.lower()].get(s, 0) == 3:
                add(id=f'type:{t.lower()}:{s}', kind='type', name=t, ref=t, side='defender',
                    why=[f'type chart: {t} cannot take {s}'], placeable=True)
    w = (move.get('weather') or '').lower()
    if w in ('sandstorm', 'hail'):
        for t in GEN3_TYPES:
            if facts['typeChart'][t.lower()].get(w, 0) == 3:
                add(id=f'type:{t.lower()}:{w}', kind='type', name=t, ref=t, side='defender',
                    why=[f'type chart: {t} takes no {w} damage'], placeable=True)
    if foe_targeting(move):
        add(id='volatile:substitute', kind='volatile', name='Substitute', ref='substitute', side='defender',
            why=['a Substitute stands between the move and its target'], placeable=True)
        if move['flags'].get('protect'):
            add(id='volatile:protect', kind='volatile', name='Protect', ref='protect', side='defender',
                why=['flags.protect: Protect blocks it'], placeable=True)
        for s in statuses(move):
            add(id=f'state:has-status:{s}', kind='state', name=f'target already has a status', ref=s,
                side='defender', why=['a statused target cannot take another'], placeable=True)
        for v in volatiles(move):
            if v in ('confusion', 'attract'):
                add(id=f'state:has-volatile:{v}', kind='state', name=f'target already has {v}', ref=v, side='defender',
                    why=[f'addVolatile fails on an existing {v}'], placeable=True)
        for stat, n in target_boosts(move).items():
            add(id=f'state:stage-limit:{stat}', kind='state', name=f'target {stat} at {"-6" if n < 0 else "+6"}',
                ref=stat, side='defender', why=['a stage at its limit does not move'], placeable=True)
        if move['type'] == 'Fire' and damaging(move):
            add(id='state:target-frozen', kind='state', name='target frozen', ref='frz', side='defender',
                why=['a damaging Fire move thaws a frozen target (data/conditions.ts frz.onDamagingHit; engine '
                     'absorption.fire_thaws)'], placeable=False, unplaced='no generated case freezes the target yet')
        if 'attract' in volatiles(move):
            add(id='state:same-gender', kind='state', name='target of the same gender', ref='same', side='defender',
                why=['data/moves.ts attract.onTryImmunity: fails unless the genders are opposite'], placeable=True)
            add(id='state:genderless', kind='state', name='a genderless user or target', ref='genderless',
                side='defender', why=['data/moves.ts attract.onTryImmunity: a genderless Pokemon is never infatuated'],
                placeable=True)
    if move['id'] in ('frustration', 'return'):
        add(id='state:happiness-sweep', kind='state', name='user happiness across its range', ref='happiness',
            side='attacker', why=[f'data/moves.ts {move["id"]}.basePowerCallback reads the user\'s happiness'],
            placeable=False, unplaced='no generated case varies happiness yet')
    return out


def out_of_format(move, facts, *, abilities, items):
    """Abilities and items the simulator says interact with the move but the format never deals (pure)."""
    return sorted(f'{x["kind"]} {x["name"]} ({x["side"]})' for x in facts['interactions'][move['id']]
                  if x['id'] not in (abilities if x['kind'] == 'ability' else items))


# ---------------------------------------------------------------------------------------------------- protocol uses

TURN_BOUNDARY = ('turn', 'upkeep', '')


def _ident_name(ident):
    return ident.split(': ', 1)[1] if ': ' in ident else ident


def _ident_side(ident):
    return 0 if ident.startswith('p1') else 1 if ident.startswith('p2') else None


def parse_uses(lines, move_name):
    """Uses of the named move in one step's fresh protocol lines: [dict(user, target, lines, after)] (pure). ``lines``
    of a use run to the next |move| or turn boundary; ``after`` is the rest of that turn (for flinch)."""
    out = []
    for i, line in enumerate(lines):
        parts = line.split('|')
        if len(parts) < 4 or parts[1] != 'move' or parts[3] != move_name:continue
        if '[still]' in parts or any(p.startswith('[from]') for p in parts[5:]):pass
        target = parts[4] if len(parts) > 4 and parts[4] else ''
        own, rest = [], []
        j = i + 1
        while j < len(lines):
            p = lines[j].split('|')
            kind = p[1] if len(p) > 1 else ''
            if kind == 'move' or kind in TURN_BOUNDARY:break
            own.append(lines[j]);j += 1
        while j < len(lines):
            p = lines[j].split('|')
            if len(p) > 1 and p[1] in TURN_BOUNDARY:break
            rest.append(lines[j]);j += 1
        out.append(dict(user=parts[2], target=target, lines=own, after=rest, before=list(lines[:i])))
    return out


def _lines_of(lines, kind, ident=None):
    out = []
    for line in lines:
        p = line.split('|')
        if len(p) > 1 and p[1] == kind and (ident is None or (len(p) > 2 and _ident_name(p[2]) == _ident_name(ident)
                                                              and _ident_side(p[2]) == _ident_side(ident))):
            out.append(p)
    return out


def classify_use(use, move, pre_target, pre_user, blockers):
    """One use's outcome from the simulator's lines and the target's state before the step (pure).

    pre_target / pre_user: the snapshot mons ({status, boosts, volatiles, transform: {ability, types}}) or None.
    blockers: {effect kind: set of ability ids that silently or loudly block it} from the move's contract.
    Returns dict(missed, protected, immune, failed, substitute, hit, crit, fainted, revealed: [names],
    applied: {effect id: bool}, eligible: {effect id: bool})."""
    L, T, U = use['lines'], use['target'], use['user']
    on_target = lambda kind: _lines_of(L, kind, T) if T else []
    missed = bool(_lines_of(L, '-miss'))
    protected = any(len(p) > 3 and p[3].replace('move: ', '') in ('Protect', 'Detect') for p in on_target('-activate'))
    substitute = any('Substitute' in '|'.join(p) for p in on_target('-activate')) or bool(
        [p for p in on_target('-end') if len(p) > 3 and 'Substitute' in p[3]])
    # '-immune|T' or '-immune|T|[from] ...' refuses the whole move; '-immune|T|confusion|...' (Own Tempo's onHit) names
    # one effect of a move that hit.
    immune = any(len(p) < 4 or not p[3] or p[3].startswith('[') for p in on_target('-immune'))
    failed = bool(_lines_of(L, '-fail')) and not any('[from] ability' in '|'.join(p) or 'unboost' in p
                                                    for p in _lines_of(L, '-fail'))
    failed |= bool(_lines_of(L, '-notarget'))
    damage = [p for p in on_target('-damage') if not any(x.startswith('[from]') for x in p[4:])]
    if foe_targeting(move):
        hit = not (missed or protected or substitute or immune or failed) and (bool(damage) or not damaging(move))
    else:
        hit = not (missed or failed)
    crit = bool(on_target('-crit'))
    fainted = bool(_lines_of(L + use['after'], 'faint', T)) if T else False
    revealed = sorted({x.split(': ', 1)[1] for line in L for x in line.split('|')
                       if x.startswith('[from] ability: ') or x.startswith('ability: ') or x.startswith('[from] item: ')})
    applied, eligible = {}, {}
    pre_ability = (pre_target or {}).get('transform', {}).get('ability', '')
    pre_types = [t.capitalize() for t in (pre_target or {}).get('transform', {}).get('types', [])]
    pre_item = (pre_target or {}).get('item', '')
    def blocked(key):
        return pre_ability in blockers.get(key, ()) or any(t in blockers.get('type:' + key, ()) for t in pre_types)
    for e in effects(move):
        k, v = e['kind'], e['value']
        if k == 'status':
            got = any(len(p) > 3 and p[3] == v for p in on_target('-status'))
            ok = (pre_target is not None and pre_target['status'] == '' and not blocked(v))
        elif k == 'volatile' and v == 'flinch':
            got = bool(_lines_of(use['after'], 'cant', T)) and any(len(p) > 3 and p[3] == 'flinch'
                                                                for p in _lines_of(use['after'], 'cant', T))
            moved_later = bool(_lines_of(use['after'], 'move', T))
            ok = not blocked('flinch') and (moved_later or got)
        elif k == 'volatile' and e['on'] == 'self' and v == 'mustrecharge':
            # Hyper Beam class (self.volatileStatus): the simulator prints -mustrecharge on the user when it lands.
            got = bool(_lines_of(L, '-mustrecharge', U))
            ok = True
        elif k == 'volatile' and e['on'] == 'self':
            # A self volatile (Protect, Detect, Endure): -singleturn or -start on the user.
            got = any(len(p) > 3 and p[3].replace('move: ', '').lower() in (v, move['name'].lower())
                      for kind in ('-singleturn', '-start') for p in _lines_of(L, kind, U))
            ok = True
        elif k == 'volatile':
            name = {'confusion': 'confusion', 'attract': 'Attract'}.get(v, v)
            got = any(len(p) > 3 and p[3].replace('move: ', '').lower() == name.lower() for p in on_target('-start'))
            vols = (pre_target or {}).get('volatiles', {})
            ok = pre_target is not None and not vols.get(v) and not blocked(v)
        elif k in ('boost', 'selfboost'):
            stat, n = re.match(r'([a-z]+)([+-]\d+)$', v).groups();n = int(n)
            who = T if k == 'boost' else U
            kind = '-unboost' if n < 0 else '-boost'
            # a zero-amount line (the simulator prints one for a primary boost at the cap) is not an application
            got = any(len(p) > 4 and p[3] == stat and p[4].strip() not in ('', '0') for p in _lines_of(L, kind, who))
            mon = pre_target if k == 'boost' else pre_user
            idx = STATS.index(stat)
            stage = (mon or {}).get('boosts', [0] * 7)[idx] if mon else None
            ok = (mon is not None and (stage > -6 if n < 0 else stage < 6)
                  and (k == 'selfboost' or n > 0 or not blocked('drop:' + stat)))
        elif k == 'weather':
            got = any(len(p) > 2 and p[2].lower() == v.lower() and '[upkeep]' not in p for p in _lines_of(L, '-weather'))
            ok = True
        else:
            got, ok = False, False
        needs_hit = e['on'] not in ('field', 'self') or (damaging(move) and k in ('selfboost', 'volatile'))
        base = hit if needs_hit else not (missed or failed)
        alive = not fainted or k in ('selfboost', 'weather')
        applied[e['id']] = bool(base and got)
        eligible[e['id']] = bool(base and ok and alive and not (k != 'selfboost' and e['on'] == 'target'
                                                                 and pre_target is not None
                                                                 and (pre_target.get('volatiles') or {}).get('substitute')))
    return dict(missed=missed, protected=protected, immune=immune, failed=failed, substitute=substitute, hit=hit,
                crit=crit, fainted=fainted, revealed=revealed, applied=applied, eligible=eligible)


def blockers_from_contract(contract, facts=None):
    """{effect key: ability ids (or type names under 'type:<key>') that stop the effect landing} for eligibility
    (pure). Keys: a status id, a volatile id, 'drop:<stat>'. A handler that cures after landing (onUpdate) does not
    stop the effect's line and is not a blocker."""
    out = {}
    every = list(STATUSES) + ['confusion', 'flinch', 'attract'] + [f'drop:{s}' for s in STATS]
    for e in contract:
        if e['kind'] != 'ability' or e['side'] != 'defender':continue
        for w in e['why']:
            m = re.match(r'(\w+)(?:\((\w+)\))?(?:\[([\w,]+)\])?$', w)
            if not m:continue
            key, arg, deleted = m.groups()
            keys = []
            if key in ('onTryHit', 'onModifySecondaries'):keys = every
            elif key == 'onImmunity':keys = every if arg and arg.capitalize() in GEN3_TYPES else [arg]
            elif key in ('onSetStatus', 'onTryAddVolatile'):keys = [arg]
            elif key == 'onTryBoost':keys = [f'drop:{x}' for x in (deleted or '').split(',') if x]
            for k in keys:out.setdefault(k, set()).add(e['ref'])
    for e in contract:
        if e['kind'] != 'type':continue
        last = e['id'].split(':')[-1]
        for k in (every if last == 'immune' else [last]):out.setdefault('type:' + k, set()).add(e['name'])
    return out


# ---------------------------------------------------------------------------------------------------- coverage

def new_coverage():
    """One lane's (or a merge of EXACT lanes') coverage. Only lanes whose comparison ran to the end exactly contribute
    to a verdict (move_proof.run_scenario merges them): a lane attributed to a documented difference class (CC-FAINT,
    TRACE-FAINT), stopped by an unresolved roll, or failed contributes nothing."""
    return dict(uses=0, hits=0, misses=0, crits=0, applied=Counter(), eligible_applied=Counter(),
                eligible_not_applied=Counter(), cases={}, entries={}, outcomes=Counter(), roles=Counter(),
                rolls=Counter(), unmet_precondition=Counter(), secondary_drawn=Counter())


def add_use(cov, outcome, case_label=None, entries=(), unmet=(), rolls=(), witnessed=(), unnatural=()):
    """unmet: contract entries whose holder was in its role but whose precondition did not hold (visible, never
    credited); rolls: (case label, kind, raw, threshold, outcome) observations of the simulator's audited draws."""
    for eid in unmet:cov['unmet_precondition'][eid] += 1
    for eid in witnessed:cov['entries'].setdefault(eid, Counter())['witness'] += 1
    # encounters whose holder is not the natural one (a copied ability, a changed type): an exemption never covers them
    for eid in unnatural:cov['entries'].setdefault(eid, Counter())['unnatural'] += 1
    for r in rolls:cov['rolls'][r] += 1
    for k in ('missed', 'protected', 'immune', 'failed', 'substitute', 'hit', 'crit'):cov['outcomes'][k] += bool(outcome[k])
    cov['uses'] += 1;cov['hits'] += outcome['hit'];cov['misses'] += outcome['missed'];cov['crits'] += outcome['crit']
    for eid, got in outcome['applied'].items():
        cov['applied'][eid] += got
        if outcome['eligible'][eid]:
            if got:cov['eligible_applied'][eid] += 1
            else:cov['eligible_not_applied'][eid] += 1
    if case_label is not None:
        c = cov['cases'].setdefault(case_label, dict(uses=0, hits=0, misses=0, crits=0, hit_no_crit=0,
                                                       eligible_applied=Counter(), eligible_not_applied=Counter()))
        c['uses'] += 1;c['hits'] += outcome['hit'];c['misses'] += outcome['missed'];c['crits'] += outcome['crit']
        c['hit_no_crit'] += outcome['hit'] and not outcome['crit']
        for eid, got in outcome['applied'].items():
            if outcome['eligible'][eid]:
                (c['eligible_applied'] if got else c['eligible_not_applied'])[eid] += 1
    for eid in entries:
        e = cov['entries'].setdefault(eid, Counter())
        e['encountered'] += 1
        e['hit' if outcome['hit'] else 'missed' if outcome['missed'] else 'protected' if outcome['protected']
          else 'substitute' if outcome['substitute'] else 'immune' if outcome['immune'] else 'failed'] += 1
        for name in outcome['revealed']:e['revealed:' + name] += 1
        for eff, got in outcome['applied'].items():
            if got:e['applied:' + eff] += 1


def merge_coverage(covs):
    out = new_coverage()
    for c in covs:
        for k in ('uses', 'hits', 'misses', 'crits'):out[k] += c[k]
        for k in ('applied', 'eligible_applied', 'eligible_not_applied', 'outcomes', 'roles', 'rolls', 'unmet_precondition',
                  'secondary_drawn'):
            out[k].update(c.get(k) or {})
        for label, v in c['cases'].items():
            d = out['cases'].setdefault(label, dict(uses=0, hits=0, misses=0, crits=0, hit_no_crit=0,
                                                    eligible_applied=Counter(), eligible_not_applied=Counter()))
            for k in ('uses', 'hits', 'misses', 'crits', 'hit_no_crit'):d[k] += v[k]
            d['eligible_applied'].update(v['eligible_applied']);d['eligible_not_applied'].update(v['eligible_not_applied'])
        for eid, v in c['entries'].items():out['entries'].setdefault(eid, Counter()).update(v)
    return out


# Numeric minimums (one table; the PR carries it with its basis).
MINIMUMS = dict(
    uses=(64, 'one use per default lane: below this the move barely ran'),
    hits=(32, 'half the default lanes: enough successful hits that damage, type and stage changes are compared '
              'against varied rolls'),
    applied=(4, 'four applications of each effect: one per forced lane of a threshold case'),
    eligible_not_applied=(4, 'four eligible non-applications of each effect under 100%: the effect\'s absence is '
                             'compared as often as its presence is required'),
    threshold_side=(1, 'each side of each threshold consumed at least once against an eligible target'),
    entry=(1, 'each contract entry encountered at least once (the holder targeted by, or using, the move)'),
)


def threshold_cases(move, crit):
    """The forced threshold cases: [dict(label, field, value, expect)] (pure). expect: applied | not_applied | hit |
    miss | crit | no_crit; a 100% chance has no not-applied side (recorded, not forced)."""
    out = []
    for e in effects(move):
        c = e['chance']
        if e['kind'] == 'weather' or c >= 100:continue
        out.append(dict(label=f'{e["id"]}<{c}', field='secondary.0', value=c - 1, expect='applied', effect=e['id']))
        out.append(dict(label=f'{e["id"]}>={c}', field='secondary.0', value=c, expect='not_applied', effect=e['id']))
    if move['accuracy'] is not True and move['accuracy'] < 100:
        a = move['accuracy']
        out.append(dict(label=f'accuracy<{a}', field='draws.0.6', value=a - 1, expect='hit'))
        out.append(dict(label=f'accuracy>={a}', field='draws.0.6', value=a, expect='miss'))
    if crit is not None:
        out.append(dict(label=f'crit<{crit}', field='draws.0.4', value=crit - 1, expect='crit'))
        out.append(dict(label=f'crit>={crit}', field='draws.0.4', value=crit, expect='no_crit'))
    return out


# Preconditions (committed; the fail-closed rule): an interaction that acts only when something holds is credited only
# on a use where it held, read from the simulator: its state before the use, the use's protocol and its audited rolls.
# ctx (move_proof.encounters): holder (the snapshot mon), hit, damaged, fainted, move_type, holder_types, crit_rolled
# (the simulator's audited critical draw for the user was below its threshold), secondary_would_apply (the move has a
# secondary and the use's forced secondary draw is below its chance: Shield Dust removes the secondaries before the
# simulator draws, so the draw is the tape's).
PRECONDITIONS = {
    'marvelscale': ('the holder has a major status (data/abilities.ts marvelscale.onModifyDef: if (pokemon.status))',
                    lambda c: bool((c['holder'] or {}).get('status'))),
    'battlearmor': ('the simulator rolled a critical hit for the user (audited draw below its threshold)',
                    lambda c: bool(c['crit_rolled'])),
    'shellarmor': ('the simulator rolled a critical hit for the user (audited draw below its threshold)',
                   lambda c: bool(c['crit_rolled'])),
    'shielddust': ('the move has a secondary and its draw would have applied it',
                   lambda c: bool(c['secondary_would_apply'])),
    'colorchange': ('a damaging hit of a type the holder does not have, the holder surviving '
                    '(data/abilities.ts colorchange.onAfterMoveSecondary)',
                    lambda c: c['hit'] and c['damaged'] and c['move_type'] not in c['holder_types'] and not c['fainted']),
    'rockhead': ('the holder used a recoil move that hit (data/abilities.ts rockhead.onDamage, effect recoil)',
                 lambda c: c['hit'] and c['damaged']),
}


def precondition_held(ref, ctx):
    """(held, rule) for an ability or item ref (pure); refs without a committed precondition hold on presence."""
    rule = PRECONDITIONS.get(ref)
    return (True, None) if rule is None else (bool(rule[1](ctx)), rule[0])


MUTATION_CLASSES = ('DETECTED', 'UNATTRIBUTED', 'SURVIVED', 'ERRORED', 'NOT_TABLE_DRIVEN')

# Positive behavioural WITNESSES (committed): a contract entry is met by an attributable mutation detection, or else by
# a use on which the simulator showed the interaction's own effect or refusal at the instant of the move. Presence is not
# a witness. The three state-refusal witnesses apply to a primary effect on a surviving target, or to a secondary only
# on the simulator's own successful draw for that use with no silent prevention (move_proof.secondary_blocked); a
# failed secondary roll was never an attempt, so it is never a witness.
WITNESSES = {
    'ability': 'the simulator printed the ability acting for its holder in its role on that use '
               '([from] ability: <name> or -ability on the holder)',
    'item': 'the simulator printed the item acting for its holder on that use ([from] item: <name>, -item or '
            '-enditem on the holder)',
    'type:immune': 'the move was refused by the simulator as immune (-immune on the target) against a holder of that type',
    'volatile:substitute': 'the move struck the Substitute on that use (Substitute -activate or -end on the target)',
    'volatile:protect': 'the move was stopped by Protect or Detect on that use (-activate on the target)',
    'state:has-status': 'for a primary status, or for a secondary only on the simulator\'s own successful secondary draw '
                        'with no silent prevention (move_proof.secondary_blocked) and a surviving target: '
                        'the target held a major status at the instant of the move (nothing in the step cured, '
                        'set or replaced it first), the move reached it, and the status was refused or not applied',
    'state:has-volatile': 'for a primary volatile, or for a secondary only on the simulator\'s own successful secondary '
                          'draw with no silent prevention and a surviving target: '
                          'the target held the volatile at the instant of the move (nothing ended or started it '
                          'first in the step), the move reached it, and the volatile was refused or not applied',
    'state:stage-limit': "for a primary stage change, or for a secondary only on the simulator's own successful "
                         "secondary draw with no silent prevention and a surviving target: "
                         "the target's stage was at the limit in the move's own direction at the instant of the move "
                         '(no stage line on it first in the step), the move reached it, and no nonzero change of that '
                         'stage was printed',
    'state:gender': 'the move reached a target with the gender condition and was refused (-fail or -immune)',
}


def secondary_effect_of(move, e):
    """The move's SECONDARY effect a state-refusal entry concerns, or None (pure): has-status:<s> -> status:<s>,
    has-volatile:<v> -> volatile:<v>, stage-limit:<stat> -> boost:<stat><n>, when that effect comes from a secondary."""
    eid = e['id']
    if eid.startswith('state:has-status:'):key = 'status:' + e['ref']
    elif eid.startswith('state:has-volatile:'):key = 'volatile:' + e['ref']
    elif eid.startswith('state:stage-limit:'):key = f"boost:{e['ref']}{target_boosts(move).get(e['ref'], 0):+d}"
    else:return None
    eff = next((x for x in effects(move) if x['id'] == key), None)
    return eff if eff is not None and eff['secondary'] else None


def witness_kind(e):
    """The WITNESSES key for a contract entry, or None (pure)."""
    eid = e['id']
    if e['kind'] in ('ability', 'item'):return e['kind']
    if e['kind'] == 'type':return 'type:immune' if eid.endswith(':immune') else None
    if eid in ('volatile:substitute', 'volatile:protect'):return eid
    for prefix in ('state:has-status', 'state:has-volatile', 'state:stage-limit'):
        if eid.startswith(prefix + ':'):return prefix
    if eid in ('state:same-gender', 'state:genderless'):return 'state:gender'
    return None


def mutation_class(m):
    """DETECTED only for a literal True detection whose first difference is attributed to the entry's holder in its
    role; an exception is ERRORED (the proof is incomplete), never a detection (pure)."""
    d = m.get('detected')
    if d is None:return 'NOT_TABLE_DRIVEN'
    if d is True:return 'DETECTED' if m.get('attributed') is True else 'UNATTRIBUTED'
    if d is False:return 'SURVIVED'
    return 'ERRORED'


def handler_gaps(move, handled):
    """(gaps, requires) for the move's own function handlers (pure). handled: the policy's committed list
    (move_proof_policy.json 'handled'). Every handler of the move, its condition or its self-effect that is not listed
    is a gap (the move is HARNESS_GAP); a listed one brings its required evidence (requirement tokens)."""
    gaps, requires = [], []
    listed = {(h['move'], h['scope'], h['handler']): h for h in handled}
    for scope, names in sorted((move.get('fns') or {}).items()):
        for name in names:
            h = listed.get((move['id'], scope, name))
            if h is None:gaps.append(f'unhandled simulator handler {scope}.{name} (not on the committed handled list)')
            else:requires += [(f'{scope}.{name}', tok) for tok in h['requires']]
    return gaps, requires


def requirements(move, contract, cov, scenario_uses, *, cases, mutations, controls=(), exemptions=(), requires=(),
                 boundaries=()):
    """[(requirement, met, detail)] (pure). cases: threshold_cases; mutations: one per table leaf, dict(entry, leaf,
    detected, attributed, blocking, exempt); a None detected = not table-driven, so no self-test applies. exemptions:
    the committed (move, entry) pairs; requires: (handler, token) from handler_gaps; boundaries: (name, met, detail)
    for modified-threshold pairs (move_proof.boundary_requirements)."""
    out = []
    def need(name, met, detail):out.append((name, met is True, detail))
    exempt = {x['entry']: x['reason'] for x in exemptions if x['move'] == move['id'] and x.get('leaf', '*') == '*'}
    need('uses', cov['uses'] >= MINIMUMS['uses'][0], f"{cov['uses']} uses")
    for name, uses in scenario_uses.items():need(f'executed in {name}', uses >= 1, f'{uses} uses')
    if foe_targeting(move) or move['target'] != 'self':
        need('hits', cov['hits'] >= MINIMUMS['hits'][0], f"{cov['hits']} successful hits")
    for e in effects(move):
        need(f'applied {e["id"]}', cov['applied'][e['id']] >= MINIMUMS['applied'][0], f"{cov['applied'][e['id']]} applications")
        if e['chance'] < 100:
            n = cov['eligible_not_applied'][e['id']]
            need(f'eligible non-application {e["id"]}', n >= MINIMUMS['eligible_not_applied'][0], f'{n} eligible uses without it')
    for c in cases:
        got = cov['cases'].get(c['label'])
        if c['expect'] == 'applied':n = got['eligible_applied'][c['effect']] if got else 0
        elif c['expect'] == 'not_applied':n = got['eligible_not_applied'][c['effect']] if got else 0
        elif c['expect'] == 'hit':n = got['hits'] if got else 0
        elif c['expect'] == 'miss':n = got['misses'] if got else 0
        elif c['expect'] == 'crit':n = got['crits'] if got else 0
        else:n = got['hit_no_crit'] if got else 0
        need(f'threshold {c["label"]} ({c["expect"]})', n >= MINIMUMS['threshold_side'][0], f'{n} qualifying uses')
    for e in contract:
        if e['id'] in exempt:
            # the exemption's scope is a runtime predicate: it covers only encounters with the natural holder in its own
            # typing (move_proof.natural_holder); one encounter outside that scope voids it for this record
            off = cov['entries'].get(e['id'], Counter())['unnatural']
            if off:
                need(f'contract {e["id"]}', False, f'committed exemption out of scope: {off} encounters with a copied '
                     'ability or a changed type (the exemption covers the natural holder in its own typing only)')
            else:
                need(f'contract {e["id"]}', True, f'committed exemption: {exempt[e["id"]]}')
            continue
        if not e.get('placeable', True):
            need(f'contract {e["id"]}', False, e.get('unplaced', 'no usable holder to place'));continue
        got = cov['entries'].get(e['id'], Counter())
        n, w = got['encountered'], got['witness']
        sec = secondary_effect_of(move, e)
        if sec is not None and w:
            # independent of the witness count: a secondary effect's state witness is credited only up to the uses the
            # coverage records as the simulator's own successful secondary draw for that effect that did not apply
            # (secondary_drawn, written beside the audited roll); a hand-supplied or miscounted witness gets no more
            backed = cov.get('secondary_drawn', Counter())[sec['id']]
            w = min(w, backed)
        u = cov.get('unmet_precondition', Counter())[e['id']]
        detected = [m for m in mutations if m.get('entry') == e['id'] and mutation_class(m) == 'DETECTED']
        kind = witness_kind(e)
        if detected:
            need(f'contract {e["id"]}', True, f'attributable mutation detection ({len(detected)} leaves); encountered {n}')
        elif kind is None:
            need(f'contract {e["id"]}', False, 'no attributable mutation detection, and no committed witness definition '
                 f'for this entry kind (encountered {n} times; presence is not evidence)')
        else:
            need(f'contract {e["id"]}', w >= MINIMUMS['entry'][0],
                 f'{w} witnessed uses ({WITNESSES[kind]}); encountered {n} with its precondition holding'
                 + (f', {u} more without it' if u else ''))
    for c in controls:
        n = cov['entries'].get(c, Counter())['encountered']
        need(f'negative control {c}', n >= MINIMUMS['entry'][0], f'encountered {n} times')
    for m in mutations:
        cls = mutation_class(m)
        if cls == 'ERRORED':
            # an execution failure never establishes anything, blocking or not, exempt or excluded
            need(f'self-test {m["entry"]} {m.get("leaf", "")}'.rstrip(), False, f'ERRORED: {m.get("detail", "")}');continue
        if m['detected'] is None or not m.get('blocking', True):continue
        # the detection value itself goes to need(): only a literal True (attributed) is met; 'errored' is not
        need(f'self-test {m["entry"]} {m.get("leaf", "")}'.rstrip(), m['detected'] if cls != 'UNATTRIBUTED' else False,
             f'{cls}: {m.get("detail", "")}')
    reached = {name: met for name, met, _ in out}
    for handler, tok in requires:
        kind, _, arg = tok.partition(':')
        if kind == 'outcome':n = cov.get('outcomes', Counter())[arg];ok = n >= 1;d = f'{n} uses with outcome {arg}'
        elif kind == 'applied':n = cov['applied'][arg];ok = n >= MINIMUMS['applied'][0];d = f'{n} applications of {arg}'
        elif kind == 'role':n = cov.get('roles', Counter())[arg];ok = n >= 1;d = f'{n} coupled {arg} draws in exact lanes'
        elif kind == 'contract':ok = reached.get(f'contract {arg}') is True;d = f'contract entry {arg}'
        else:ok, d = False, f'unknown requirement token {tok}'
        need(f'handler {handler} ({tok})', ok, d)
    for name, met, detail in boundaries:need(name, met, detail)
    return out


# ---------------------------------------------------------------------------------------------------- comparison contract

COMPARED = (
    'every mon: hp, max hp, fainted, status and its counters, item, knocked-off item, pp, species, stats, types, '
    'ability, move identities, gender; transform flags; the active mon: Truant\'s clock (truantTurn; a holder\'s entry '
    'rewrites it, so a benched value is never read)',
    'every living mon on and off the field: stat stages, confusion, choice lock, Encore, Substitute HP, the two-turn '
    'charge (move and remaining turns), '
    'perish/yawn/partial-trap/recharge counters, Destiny Bond, Attract, Protect\'s stall counter, the mapped '
    'volatile set (a bench mon must hold none)',
    'each side: active slot, Spikes layers, Wish (turns; Gen 3 stores no HP), the linked Mean Look / Block trap '
    '(trapped and trapper), both legal-action masks',
    'field: weather and its remaining turns; winner',
)
NOT_COMPARED = (
    'protocol text and message order on the CPU leg (the device leg compares the public fields the model reads)',
    'volatiles of fainted mons',
    'Reflect, Light Screen, Safeguard, Mist, Mud Sport, Water Sport, Future Sight, Taunt, Torment, Disable, '
    'Foresight, Lock-On, Nightmare, Curse, Uproar, Rage, Bide, Imprison, Grudge, Snatch, Magic Coat, Charge, '
    'Helping Hand, Follow Me and Stockpile (moves that create them are not filler; a move under proof that defines '
    'one of them is HARNESS_GAP)',
)
# Simulator volatiles the comparison maps. Each is compared to an engine leaf, or (TURN_LOCAL) declared to carry no
# state across a request boundary, with the reason.
# Gen 3 two-turn moves: Showdown adds twoturnmove and a volatile named after the move on the charge turn.
CHARGE_MOVES = ('solarbeam', 'dig', 'dive', 'fly', 'bounce', 'skyattack', 'razorwind', 'skullbash')
MAPPED_VOLATILES = frozenset({'substitute', 'confusion', 'leechseed', 'ingrain', 'destinybond', 'attract', 'flinch',
                              'choicelock', 'encore', 'perishsong', 'yawn', 'partiallytrapped', 'mustrecharge', 'stall',
                              'trapped', 'trapper', 'flashfire', 'twoturnmove'} | set(CHARGE_MOVES))
# Simulator volatiles that mirror a field compared on its own: the target simulator's Gen 3 Truant adds a 'truant'
# volatile exactly while pokemon.truantTurn is set (data/mods/gen3/abilities.ts); truantTurn is compared on both
# simulators against the engine's truant_loaf, so the mirror is not a member of the compared volatile set.
FIELD_TRACKED = {'truant': 'truant_turn (pokemon.truantTurn) against truant_loaf'}
TURN_LOCAL = {
    'protect': 'lives until the end of the turn it was used in; a request inside that turn (a replacement after a '
               'faint) has no move left to block (data/moves.ts protect condition duration 1)',
    'endure': 'as Protect: duration 1, nothing left to endure at a request inside the turn',
    'pursuit': "Pursuit's beforeTurnCallback marker, removed when the turn's actions end",
    'stall-expiring': "Protect's stall counter at a request inside a turn, before the residual that expires it (duration "
                      "1), on a mon with no move still queued that turn: nothing reads it before it expires; compared as absent",
    'substitutebroken': 'a marker with no handlers in Gen 3 (data/mods/gen4/conditions.ts; read only by U-turn)',
    'twoturnmove-expiring': "a two-turn move's twoturnmove at a request inside its attack turn, before the residual that "
                            "expires it (duration 1): its holder chooses again only after that residual, so nothing "
                            "reads it; compared as absent",
}
COMPARED_SIDE = {'spikes': 'spikes'}
COMPARED_SLOT = {'wish': 'wish'}


def defining_state(move):
    """[(state, compared)] the move exists to create (pure)."""
    out = []
    for v in volatiles(move) + ([move['self']['volatileStatus']] if (move.get('self') or {}).get('volatileStatus') else []):
        out.append((f'volatile {v}', v in MAPPED_VOLATILES or v in TURN_LOCAL))
    if move.get('sideCondition'):out.append((f'side condition {move["sideCondition"]}', move['sideCondition'].lower() in COMPARED_SIDE))
    if move.get('slotCondition'):out.append((f'slot condition {move["slotCondition"]}', move['slotCondition'].lower() in COMPARED_SLOT))
    if move.get('pseudoWeather'):out.append((f'field condition {move["pseudoWeather"]}', False))
    if move.get('weather'):out.append((f'weather {move["weather"]}', True))
    if move['id'] in ('meanlook', 'block', 'spiderweb'):out.append(('trapped / trapper', True))
    if move['id'] in ('protect', 'detect', 'endure'):out.append(('stall counter', True))
    if move['flags'].get('charge'):out.append(('two-turn charge (twoturnmove, charge_move, charge_counter)', move['id'] in CHARGE_MOVES))
    return out


def filler_allowed(move):
    """A filler move may not create state the comparison does not read (pure)."""
    if move['flags'].get('charge'):return False      # a lock across requests: never filler, only the move under proof
    return all(ok for _, ok in defining_state(move))


def state_verdict(lane_counts, reqs, unmapped, defining, handler_gaps=()):
    """(verdict, reasons) for the state part (pure). Fail-closed: PROVEN only when every lane is exact, every
    requirement is met by a literal True, and no simulator handler of the move is outside the committed list."""
    bad = {k: v for k, v in lane_counts.items() if k != 'EXACT' and not k.startswith('DEFERRED:')}
    if any(k in bad for k in ('MISMATCH', 'INITIAL_MISMATCH', 'ENGINE_INVALID_ACTION')):
        return 'FAILED', [f'{k}: {v} lanes' for k, v in sorted(bad.items())]
    gap = [f'{k}: {v} lanes' for k, v in sorted(bad.items())]
    gap += [f'unmapped simulator volatile {n} ({c} requests)' for n, c in sorted(unmapped.items())]
    gap += [f'defining state not compared: {s}' for s, ok in defining if not ok]
    gap += list(handler_gaps)
    if gap:return 'HARNESS_GAP', gap
    thin = [f'{name}: {detail}' for name, met, detail in reqs if met is not True]
    if thin:return 'THIN', thin
    return 'PROVEN', []
