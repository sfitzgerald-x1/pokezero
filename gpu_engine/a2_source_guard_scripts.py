"""Parametrised branch scripts and their positive semantic reach predicates (source guard, re-simulation).

Each template (``<BRANCH>`` or ``<BRANCH>_<CONTEXT>``) is a :class:`Script`: pinned census rows per role (the recorded
example), a step builder that takes the assignment's rows, and a reach predicate. ``instantiate`` turns a script and an
assignment into a simulator job. ``reach`` decides REACHED from the simulator's own trace (``a2_source_guard_sim``),
independently of any reader.

Roles: OURS, OURS2 (our side); FOE, FOE2 (theirs). Every team member is a census row. Its nickname is its species
name, so protocol idents are production-style. The move roles are MOVE (the move under test, held by ``move_holder``)
and, for Sleep Talk, CALL (the slot Sleep Talk calls).

Setup controls (``before``: hp, status, stats, PP) set initial conditions only. The event under test and its PP
consequence are always produced by the simulator: the predicate requires the event in the trace, never the tweak.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable, Mapping, Sequence

from gpu_engine import a2_source_guard_sim as SIM

SCHEMA = 'pokezero.a2.source_guard_scripts.v1'
SETUPS = 8   # alternative setups (the k-th '@attack'/'@harmless' candidate) per assignment; seeds per setup: SIM.SEED_BUDGET


class ScriptError(ValueError):
    """The script cannot be instantiated for this assignment (an ERROR outcome, never NOT_REACHED)."""


# ------------------------------------------------------------------------------------------------ pinned rows
P_FOE, PL_FOE = 'suicune-2-variant-3', 'blastoise-3-variant-13'   # a Pressure foe without phazing; a plain foe
PLAIN, CONTACT, PLAIN2 = 'venomoth-1-variant-11', 'poliwrath-1-variant-5', 'venusaur-2-variant-5'
HOLDER, DITTO_ROW, PHAZER = 'suicune-2-variant-2', 'ditto-1-variant-1', 'skarmory-2-variant-2'
P1_BENCH = ('sandslash-1-variant-3', 'machamp-1-variant-1', 'golduck-1-variant-2', 'primeape-2-variant-8',
            'poliwrath-2-variant-12', 'charizard-2-variant-5', 'venusaur-3-variant-9', 'snorlax-1-variant-1')
P2_BENCH = ('machamp-1-variant-1', 'golduck-1-variant-12', 'primeape-2-variant-8', 'charizard-2-variant-5',
            'venomoth-1-variant-13', 'sandslash-1-variant-3', 'tyranitar-1-variant-1')
FOE2_DEFAULT = 'sandslash-1-variant-3'
A_PLAIN = 'hiddenpowerfire'   # PLAIN's attack slot
PLAIN_ATTACKS = (A_PLAIN, 'psychic', 'signalbeam', 'sludgebomb')   # alternatives when a varied foe defeats one
PRESSURE_FOES = (P_FOE, 'lugia-1-variant-4', 'dusclops-2-variant-2', 'entei-2-variant-2')

FAST, SLOW = {'spe': 999}, {'spe': 1}
SOFT = {'def': 999, 'spd': 999, 'atk': 1, 'spa': 1}
DYING = {'hp': 1, 'status': 'psn'}
EXPOSED = {'hp': 1, 'stats': {'spe': 999, 'def': 1, 'spd': 1}}   # odd setups: any hit after our move faints us
STRONG = {'atk': 999, 'spa': 999}

# Frozen choice rules for '@attack' and '@harmless' on any row (used for roles an assignment varies).
UNSUITABLE_ATTACK = frozenset((
    'explosion', 'selfdestruct', 'hyperbeam', 'solarbeam', 'focuspunch', 'skyattack', 'razorwind', 'skullbash', 'bide',
    'counter', 'mirrorcoat', 'outrage', 'thrash', 'petaldance', 'rollout', 'iceball', 'uproar', 'doubleedge',
    'volttackle', 'submission', 'takedown', 'struggle', 'endeavor', 'futuresight', 'doomdesire', 'dreameater', 'snore',
    'fakeout', 'pursuit', 'superfang', 'knockoff', 'thief', 'covet', 'rapidspin', 'dig', 'fly', 'dive', 'bounce',
    'gigadrain', 'megadrain', 'absorb', 'leechlife', 'triattack', 'naturepower', 'secretpower', 'spitup', 'beatup'))
HARMLESS = ('calmmind', 'swordsdance', 'bulkup', 'dragondance', 'agility', 'amnesia', 'irondefense', 'cosmicpower',
            'howl', 'growth', 'sharpen', 'meditate', 'harden', 'withdraw', 'defensecurl', 'barrier', 'acidarmor',
            'doubleteam', 'minimize', 'focusenergy', 'tailglow', 'charge', 'stockpile', 'reflect', 'lightscreen',
            'safeguard', 'mist', 'mudsport', 'watersport', 'camouflage', 'splash', 'growl', 'tailwhip', 'leer',
            'screech', 'scaryface', 'charm', 'featherdance', 'faketears', 'metalsound', 'sandattack', 'smokescreen',
            'flash', 'kinesis', 'sweetscent', 'stringshot', 'cottonspore', 'tickle')


def _canon(move: str) -> str:
    return 'hiddenpower' if move.startswith('hiddenpower') else move


def attack_candidates(row: Mapping, facts: Mapping) -> list:
    out = [m for m in row['moves'] if (facts.get(m) or {}).get('category') not in (None, 'Status') and m not in UNSUITABLE_ATTACK]
    out += [m for m in row['moves'] if m not in out and (facts.get(m) or {}).get('category') not in (None, 'Status')]
    return out + [m for m in row['moves'] if m not in out]


def harmless_candidates(row: Mapping, facts: Mapping) -> list:
    out = [m for m in row['moves'] if m in HARMLESS]
    rest = [m for m in row['moves'] if m not in out]
    return out + rest


# ------------------------------------------------------------------------------------------------ instantiation view
@dataclass
class R:
    """One instantiation: role rows, the assigned moves, the setup index and the census move facts."""
    rows: dict
    move: str | None
    call: str | None
    setup: int
    facts: Mapping
    script: 'Script'

    def row(self, role):
        return self.rows[role]

    def use(self, role, move='MOVE'):
        row = self.rows[role]
        if move == 'MOVE':
            move = self.move
        elif move == 'CALL':
            move = self.call
        elif move in ('@attack', '@harmless'):
            pool = (attack_candidates if move == '@attack' else harmless_candidates)(row, self.facts)
            if not pool:
                raise ScriptError(f'{role} ({row["variant_id"]}) has no {move} candidate')
            move = pool[(self.setup // 2) % len(pool)]
        if move not in row['moves']:
            raise ScriptError(f'{role} ({row["variant_id"]}) does not carry {move}')
        return f'use {move}'

    def attack(self, role):
        return self.use(role, '@attack')

    def harmless(self, role):
        return self.use(role, '@harmless')

    def others(self, role, keep):
        return [m for m in self.rows[role]['moves'] if m != keep]


def turn(p1_choice, p2_choice, p1=None, p2=None):
    return {'before': {'p1': dict({'stats': FAST}, **(p1 or {})), 'p2': dict({'stats': SOFT}, **(p2 or {}))},
            'p1': p1_choice, 'p2': p2_choice}


# ------------------------------------------------------------------------------------------------ reach DSL
def run(role, move='MOVE'):
    return ('run', role, move)


def pay(role, move='MOVE', ctx=None, copied=False):
    """A positive base payment: the simulator's deduction of role's move, paid >= 1, the slot's PP falling by exactly
    the amount paid, copied or real as stated (a copied payment leaves the real base slot unchanged). With ctx, the
    branch-specific Pressure consequence: 'pressure' requires an attributed extra charge of exactly 1 from a holder
    whose current ability is Pressure, before role's next action or the next request; 'plain' requires none."""
    return ('pay', role, move, ctx, copied)


def nopay(role, move='MOVE'):
    """No PP payment by role for move anywhere in the action window of the next matched item: from the last p1
    request before the previous match (the request the action answers) to the next match."""
    return ('nopay', role, move)


def used(role, move, source):
    return ('use', role, move, source)


def xform(role, donor):
    return ('xform', role, donor)


def ability(role, to):
    return ('ability', role, to)


def line(pattern):
    """A log line; {ROLE} is replaced by the role's escaped ident (p1a: Species)."""
    return ('line', pattern)


def faint(role):
    return ('line', r'^\|faint\|{%s}$' % role)


def req(**cond):
    return ('request', cond)


NOREQ = ('noreq',)   # no p1 request from here until the next request step matches (one contiguous window)

# Extension points for the branch predicates (spec v2, F2/F3). Registered by name:
# PREDICATES[op](item, step, job, result, roles) -> bool       a matcher for a step ('op', ...) over one stream item
# CHECKS[name](items, positions, at, step, job, result, roles) -> str | None
#     an assertion over the stream evaluated when a step ('check', name, ...) is reached: positions are the matched
#     item indices so far, at the current index; returns a failure reason or None. It consumes no item.
PREDICATES: dict = {}
CHECKS: dict = {}


def check(name, *args):
    return ('check', name) + args


# ---- predicates (B2)
def _b2_actions(result: Mapping) -> dict:
    return {e['aid']: e for e in result['events'] if e['k'] == 'action'}


def _b2_action_span(items: Sequence, aid) -> tuple:
    start = end = None
    for idx, (k, d) in enumerate(items):
        if k != 'event':
            continue
        if d['k'] == 'action' and d['aid'] == aid and start is None:
            start = idx
        elif d['k'] == 'action_end' and d['aid'] == aid:
            end = idx
            break
    return start, end


def _b2_real_slot(job: Mapping, result: Mapping, role: str, move_token: str) -> int:
    spec = job['roles'].get(role)
    if spec is None:
        return -1
    moves = result['sets'][spec['side']][spec['index']]['moves']
    want = _canon(_move_of(move_token, job))
    for idx, m in enumerate(moves):
        if _canon(m) == want:
            return idx
    return -1


def _b2_prev_req(items: Sequence, idx: int) -> int:
    return max((j for j in range(idx) if items[j][0] == 'request'), default=0)


def _b2_next_req(items: Sequence, idx: int) -> int:
    return next((j for j in range(idx + 1, len(items)) if items[j][0] == 'request'), len(items))


def _b2_actor_eq(a, b) -> bool:
    return (isinstance(a, Mapping) and isinstance(b, Mapping)
            and a.get('side') == b.get('side')
            and a.get('member') is not None and a.get('member') == b.get('member'))


def _b2_check_surcharge(result: Mapping, actions: Mapping, root_aid, actor: Mapping, base_move: str, base_slot: int,
                        copied: bool, expected_surcharge: int, foe_role: str | None, roles: Mapping, *,
                        allow_base_seq: int | None = None, trigger_move: str | None = None) -> str | None:
    sur = SIM.surcharge(result, {'action': root_aid, 'mon': actor})
    if sur['unlinked'] or sur['broken']:
        return f'broken or unlinked surcharge {sur}'
    if sur['paid'] != expected_surcharge or sur['nominal'] != expected_surcharge:
        return f'expected surcharge {expected_surcharge}, got {sur}'
    if any(h != 'pressure' for h in sur['holders']):
        return f'non-Pressure surcharge holder in {sur}'
    root_pays = [e for e in result['events']
                 if e['k'] == 'pay' and _b2_actor_eq(e['mon'], actor)
                 and (actions.get(e.get('action')) or {}).get('root') == root_aid]
    root_press = [e for e in result['events']
                  if e['k'] == 'pressure' and _b2_actor_eq(e['user'], actor) and e['extra'] > 0
                  and (actions.get(e.get('action')) or {}).get('root') == root_aid]
    for e in root_pays:
        if e.get('paid', 0) <= 0:
            continue
        if e['move'] != base_move or e['slot'] != base_slot:
            return f"charged wrong slot/move {e['move']}@{e['slot']} (want {base_move}@{base_slot})"
        if bool(e['copied']) != bool(copied):
            return f"copied mismatch on deduction {e['seq']}"
        if e.get('pp_before') is None or e['pp_before'] - e['pp_after'] != e['paid']:
            return f"pp delta mismatch on deduction {e['seq']}"
        if not copied:
            if e.get('base_slot') != base_slot or e.get('base_before') is None or e['base_before'] - e['base_after'] != e['paid']:
                return f"base slot delta mismatch on deduction {e['seq']}"
        elif e.get('base_slot', -1) >= 0 and e.get('base_before') != e.get('base_after'):
            return f"copied payment mutated real slot on deduction {e['seq']}"
    surcharge_pays = [e for e in root_pays if e.get('surcharge_of')]
    extra_pays = [e for e in root_pays if e['seq'] != allow_base_seq and e.get('paid', 0) > 0]
    if any(not e.get('surcharge_of') for e in extra_pays):
        return 'duplicated unlinked extra deduction in root action'
    if sum(e['paid'] for e in surcharge_pays) != expected_surcharge:
        return f'surcharge deduction sum {sum(e["paid"] for e in surcharge_pays)} != {expected_surcharge}'
    if expected_surcharge == 0:
        if surcharge_pays or root_press:
            return f'unexpected surcharge events when expected 0: pays={len(surcharge_pays)}, press={len(root_press)}'
        return None
    if not surcharge_pays or not root_press or sur['groups'] < 1:
        return f'missing linked Pressure surcharge group: {sur}'
    for p in root_press:
        if p.get('holder_ability') != 'pressure':
            return f"surcharge holder ability is {p.get('holder_ability')!r}, not 'pressure'"
        if p.get('charged_move') != base_move or p.get('charged_slot') != base_slot:
            return f"pressure charged {p.get('charged_move')}@{p.get('charged_slot')}, want {base_move}@{base_slot}"
        if foe_role and not _mon_is(p.get('holder'), roles, foe_role):
            return f"pressure holder {p.get('holder')} is not {foe_role}"
        if trigger_move is not None and p.get('move') != trigger_move:
            return f"pressure triggering move {p.get('move')!r} != {trigger_move!r}"
    return None


def _chk_b2_pay(items, positions, at, step, job, result, roles):
    _, _, role, move, foe_ctx, expected_surcharge, copied, foe_role, trigger_move = step
    if not positions or items[positions[-1]][0] != 'event':
        return 'no preceding pay event'
    base = items[positions[-1]][1]
    if base.get('k') != 'pay':
        return f"preceding event is {base.get('k')!r}, not 'pay'"
    if not _mon_is(base.get('mon'), roles, role):
        return f'pay actor does not match {role} by (side, member)'
    if base.get('surcharge_of'):
        return 'matched a surcharge deduction instead of base payment'
    if not base.get('paid') or base['paid'] < 1:
        return f"base payment paid={base.get('paid')}"
    if base.get('pp_before') is None or base['pp_before'] - base['pp_after'] != base['paid']:
        return 'base payment pp_before - pp_after != paid'
    if bool(base.get('copied')) != bool(copied):
        return f"copied={base.get('copied')}, want {copied}"
    want_move = _canon(_move_of(move, job))
    if base.get('move') != want_move:
        return f"paid move {base.get('move')!r} != {want_move!r}"
    if not copied:
        want_slot = _b2_real_slot(job, result, role, move)
        if want_slot < 0 or base.get('slot') != want_slot or base.get('base_slot') != want_slot:
            return f"charged slot {base.get('slot')}/{base.get('base_slot')} != assigned slot {want_slot}"
        if base.get('base_before') is None or base['base_before'] - base['base_after'] != base['paid']:
            return 'real base slot PP did not fall by paid'
    else:
        if base.get('slot', -1) < 0:
            return 'copied payment has invalid slot'
        if base.get('base_slot', -1) >= 0 and base.get('base_before') != base.get('base_after'):
            return 'copied payment mutated real base slot'
    actions = _b2_actions(result)
    act = actions.get(base.get('action'))
    if act is None:
        return 'base payment has no enclosing action'
    root_act = actions.get(act['root'])
    if root_act is None:
        return 'base payment root action missing'
    if not _mon_is(act.get('mon'), roles, role) or not _mon_is(root_act.get('mon'), roles, role):
        return f'action actor does not match {role}'
    if _canon(root_act.get('move', '')) != want_move:
        return f"root action move {root_act.get('move')!r} != {want_move!r}"
    if foe_role and not _mon_is(base.get('foe'), roles, foe_role):
        return f"active foe at payment is not {foe_role}"
    if foe_ctx == 'pressure' and base.get('foe_ability') != 'pressure':
        return f"foe_ability is {base.get('foe_ability')!r}, want 'pressure'"
    if foe_ctx == 'plain' and base.get('foe_ability') == 'pressure':
        return "foe_ability is 'pressure' in plain context"
    if expected_surcharge is not None:
        trig = None if trigger_move is None else _canon(_move_of(trigger_move, job))
        return _b2_check_surcharge(result, actions, act['root'], base['mon'], base['move'], base['slot'],
                                   copied, expected_surcharge, foe_role, roles,
                                   allow_base_seq=base['seq'], trigger_move=trig)
    return None


def _chk_b2_reconstruct(items, positions, at, step, job, result, roles):
    _, _, role, fainted, active, transformed, restored, move, delta = step
    if not positions or items[positions[-1]][0] != 'request':
        return 'no preceding p1 request'
    b = result['boundaries'][items[positions[-1]][1]]
    req_ = b.get('request') or {}
    if req_.get('wait'):
        return 'WAIT request is not a reconstruction decision boundary'
    if not (req_.get('active') or req_.get('forceSwitch')):
        return 'boundary is neither active nor forceSwitch decision request'
    spec = job['roles'][role]
    name = roles[role]['name']
    truth = ((b.get('truth') or {}).get('p1') or {}).get(name)
    if not truth or not truth.get('base'):
        return f'reconstruction truth missing real ledger for {role}'
    real_moves = result['sets'][spec['side']][spec['index']]['moves']
    if len(truth['base']) != len(real_moves):
        return f"real ledger length {len(truth['base'])} != roster length {len(real_moves)}"
    if fainted is not None and bool(truth.get('fainted')) != bool(fainted):
        return f"fainted={truth.get('fainted')}, want {fainted}"
    if active is not None and bool(truth.get('active')) != bool(active):
        return f"active={truth.get('active')}, want {active}"
    if transformed is not None and bool(truth.get('transformed')) != bool(transformed):
        return f"transformed={truth.get('transformed')}, want {transformed}"
    if restored:
        if truth.get('active') or truth.get('transformed'):
            return 'member still active or transformed after restoration'
        cur = [list(s[:3]) for s in (truth.get('current') or [])]
        base_ = [list(s[:3]) for s in truth['base']]
        if cur != base_:
            return f'unrestored current slots {cur} != base slots {base_}'
    if move is not None and delta is not None:
        slot = _b2_real_slot(job, result, role, move)
        if slot < 0:
            return f'assigned move {move!r} not in real roster'
        b0 = result['boundaries'][0]
        t0 = ((b0.get('truth') or {}).get('p1') or {}).get(name)
        if not t0 or len(t0.get('base') or ()) <= slot:
            return f'opening truth missing base slot {slot}'
        if truth['base'][slot][1] != t0['base'][slot][1] - delta:
            return f"real PP {truth['base'][slot][1]} != {t0['base'][slot][1]} - {delta}"
    return None


def _chk_b2_no_pay_window(items, positions, at, step, job, result, roles):
    _, _, role, move, anchor_offset, foe_ctx, foe_role = step
    if abs(anchor_offset) > len(positions):
        return 'anchor offset out of range'
    anchor = positions[anchor_offset]
    win_start = _b2_prev_req(items, anchor)
    win_end = _b2_next_req(items, anchor)
    want = None if move == '*' else _canon(_move_of(move, job))
    for k, d in items[win_start:win_end]:
        if k != 'event':
            continue
        if d['k'] == 'pay' and _mon_is(d.get('mon'), roles, role):
            if want is None or d.get('move') == want:
                return f"unexpected payment {d.get('move')} (paid={d.get('paid')}) in whole action window"
        if want is None and d['k'] == 'pressure' and _mon_is(d.get('user'), roles, role) and d.get('extra', 0) > 0:
            return 'unexpected Pressure surcharge event in failed-before-payment window'
    if foe_ctx is not None:
        if items[win_start][0] != 'request':
            return 'no opening request boundary to verify foe context'
        b_open = result['boundaries'][items[win_start][1]]
        p2a = (b_open.get('truth') or {}).get('p2_active')
        if not p2a:
            return 'opening boundary missing p2_active truth'
        if foe_ctx == 'pressure' and p2a.get('ability') != 'pressure':
            return f"opening foe ability is {p2a.get('ability')!r}, want 'pressure'"
        if foe_ctx == 'plain' and p2a.get('ability') == 'pressure':
            return "opening foe ability is 'pressure' in plain context"
        if foe_role and p2a.get('name') != roles[foe_role]['name']:
            return f"opening foe {p2a.get('name')!r} != {roles[foe_role]['name']!r}"
    return None


def _chk_b2_same_root_action(items, positions, at, step, job, result, roles):
    _, _, pay_offset, target_offset = step
    if abs(pay_offset) > len(positions) or abs(target_offset) > len(positions):
        return 'position offset out of range'
    pay_item = items[positions[pay_offset]]
    if pay_item[0] != 'event' or pay_item[1].get('k') != 'pay':
        return 'pay_offset does not refer to a pay event'
    actions = _b2_actions(result)
    act = actions.get(pay_item[1].get('action'))
    if act is None:
        return 'pay event has no enclosing action'
    start, end = _b2_action_span(items, act['root'])
    target_pos = positions[target_offset]
    if start is None or end is None or not (start < target_pos < end):
        return f'target at {target_pos} is outside root action span ({start}, {end})'
    return None


def _chk_b2_ability_blocked(items, positions, at, step, job, result, roles):
    _, _, foe_role, ability_id, pay_offset, block_offset = step
    if abs(pay_offset) > len(positions) or abs(block_offset) > len(positions):
        return 'position offset out of range'
    pay_pos, block_pos = positions[pay_offset], positions[block_offset]
    if items[pay_pos][0] != 'event' or items[pay_pos][1].get('k') != 'pay':
        return 'pay_offset does not refer to a pay event'
    pay_ev = items[pay_pos][1]
    if not _mon_is(pay_ev.get('foe'), roles, foe_role):
        return f'active foe at payment is not {foe_role}'
    if pay_ev.get('foe_ability') != ability_id:
        return f"foe_ability at payment is {pay_ev.get('foe_ability')!r}, want {ability_id!r}"
    actions = _b2_actions(result)
    act = actions.get(pay_ev.get('action'))
    if act is None:
        return 'pay event has no enclosing action'
    start, end = _b2_action_span(items, act['root'])
    if start is None or end is None or not (start < block_pos < end):
        return f'block line at {block_pos} is outside paid move root action ({start}, {end})'
    ours_id = re.escape(_ident(roles, 'OURS'))
    foe_id = re.escape(_ident(roles, foe_role))
    for k, d in items[start:end]:
        if k != 'line':
            continue
        if re.search(rf'^\|-miss\|{ours_id}\b', d) or re.search(rf'^\|move\|{ours_id}\|.*\|\[miss\]', d):
            return 'move missed rather than being blocked by ability'
        if ability_id == 'levitate' and re.search(rf'^\|-damage\|{foe_id}\|', d):
            return 'foe took damage despite Levitate block'
        if ability_id == 'stickyhold' and re.search(rf'^\|-item\|{foe_id}\|', d):
            return 'item transferred despite Sticky Hold block'
    win_start = _b2_prev_req(items, pay_pos)
    if items[win_start][0] == 'request':
        p2a = (result['boundaries'][items[win_start][1]].get('truth') or {}).get('p2_active') or {}
        if p2a.get('ability') != ability_id:
            return f"opening foe ability is {p2a.get('ability')!r}, want {ability_id!r}"
    return None


def _chk_b2_sleeptalk_call(items, positions, at, step, job, result, roles):
    _, _, foe_ctx, expected_surcharge, zero_pp = step
    pay_pos = next((p for p in reversed(positions)
                    if items[p][0] == 'event' and items[p][1].get('k') == 'pay'
                    and _mon_is(items[p][1].get('mon'), roles, 'OURS')
                    and items[p][1].get('move') == 'sleeptalk'), None)
    if pay_pos is None:
        return 'no matched Sleep Talk base payment'
    if not positions or items[positions[-1]][0] != 'request':
        return 'no reconstruction request at end of Sleep Talk window'
    recon_pos = positions[-1]
    win_start = _b2_prev_req(items, pay_pos)
    if items[win_start][0] != 'request':
        return 'no opening request boundary before Sleep Talk'
    call_move = _canon(job['call'])
    call_slot = _b2_real_slot(job, result, 'OURS', 'CALL')
    st_slot = _b2_real_slot(job, result, 'OURS', 'sleeptalk')
    if call_slot < 0 or st_slot < 0 or call_slot == st_slot:
        return f'invalid Sleep Talk slots st={st_slot}, call={call_slot}'
    ours_name = roles['OURS']['name']
    b_before = result['boundaries'][items[win_start][1]]
    b_after = result['boundaries'][items[recon_pos][1]]
    base_before = ((b_before.get('truth') or {}).get('p1') or {}).get(ours_name, {}).get('base')
    base_after = ((b_after.get('truth') or {}).get('p1') or {}).get(ours_name, {}).get('base')
    if not base_before or not base_after:
        return 'missing before/after real ledger for Sleep Talk caller'
    if base_after[st_slot][1] != base_before[st_slot][1] - (1 + expected_surcharge):
        return f"caller slot PP {base_before[st_slot][1]} -> {base_after[st_slot][1]}, want delta {1 + expected_surcharge}"
    if base_after[call_slot][1] != base_before[call_slot][1]:
        return f"called slot PP changed {base_before[call_slot][1]} -> {base_after[call_slot][1]}"
    actions = _b2_actions(result)
    pay_ev = items[pay_pos][1]
    root_aid = (actions.get(pay_ev.get('action')) or {}).get('root')
    if root_aid is None:
        return 'Sleep Talk payment has no root action'
    if zero_pp:
        if base_before[call_slot][1] != 0:
            return f"zero-PP call had pp_before={base_before[call_slot][1]} != 0"
        for a in actions.values():
            if a['root'] == root_aid and a['aid'] != root_aid and a['kind'] == 'use' and a.get('source') == 'sleeptalk':
                if a.get('move') != call_move or a.get('slot') != call_slot or a.get('pp_before') != 0:
                    return f'nested zero-PP action mismatch {a}'
    else:
        use_pos = next((p for p in reversed(positions)
                        if items[p][0] == 'event' and items[p][1].get('k') == 'use'
                        and items[p][1].get('source') == 'sleeptalk'), None)
        if use_pos is None:
            return 'no matched Sleep Talk called use event'
        use_act = actions.get(items[use_pos][1].get('action'))
        if use_act is None or use_act['root'] != root_aid:
            return 'called move use action is not nested under Sleep Talk root action'
        if use_act.get('slot') != call_slot or use_act.get('move') != call_move:
            return f"called action {use_act.get('move')}@{use_act.get('slot')} != {call_move}@{call_slot}"
    for k, d in items[win_start:recon_pos]:
        if k != 'event' or d['k'] != 'pay' or not _mon_is(d.get('mon'), roles, 'OURS'):
            continue
        if d['move'] == 'sleeptalk':
            continue
        if zero_pp and d['move'] == call_move and d.get('paid', 0) == 0 and d.get('pp_before') == 0 and d.get('pp_after') == 0:
            continue
        return f"forbidden payment for {d['move']} (paid={d.get('paid')}) in Sleep Talk window"
    return None


def _chk_b2_pursuit(items, positions, at, step, job, result, roles):
    _, _, foe_ctx, expected_surcharge = step
    if len(positions) < 5:
        return 'Pursuit sequence incomplete'
    act_pos, pay_pos, use_pos, move_pos, sw_pos = positions[-5:]
    if not (act_pos < pay_pos < use_pos < move_pos < sw_pos):
        return 'Pursuit events out of order relative to switch'
    win_start = _b2_prev_req(items, act_pos)
    if not any(k == 'choice' and d.get('side') == 'p2' and str(d.get('choice', '')).startswith('switch ')
               for k, d in items[win_start:act_pos]):
        return 'no p2 switch attempt before Pursuit interception'
    foe2_id = re.escape(_ident(roles, 'FOE2'))
    if any(k == 'line' and re.search(rf'^\|switch\|{foe2_id}\|', d) for k, d in items[win_start:sw_pos]):
        return 'replacement switched in before Pursuit interception completed'
    pay_ev = items[pay_pos][1]
    use_ev = items[use_pos][1]
    if pay_ev.get('k') != 'pay' or use_ev.get('k') != 'use':
        return 'missing pay or use event for Pursuit'
    if not _mon_is(pay_ev.get('mon'), roles, 'OURS') or not _mon_is(pay_ev.get('foe'), roles, 'FOE'):
        return 'Pursuit actor or foe mismatch'
    if pay_ev.get('surcharge_of'):
        return 'matched surcharge deduction instead of base Pursuit payment'
    pursuit_slot = _b2_real_slot(job, result, 'OURS', 'pursuit')
    if pursuit_slot < 0 or pay_ev.get('slot') != pursuit_slot or pay_ev.get('base_slot') != pursuit_slot:
        return f"Pursuit charged slot {pay_ev.get('slot')}/{pay_ev.get('base_slot')} != {pursuit_slot}"
    if pay_ev.get('base_before') is None or pay_ev['base_before'] - pay_ev['base_after'] != pay_ev['paid']:
        return 'Pursuit real base PP delta mismatch'
    if foe_ctx == 'pressure' and pay_ev.get('foe_ability') != 'pressure':
        return f"Pursuit foe_ability={pay_ev.get('foe_ability')!r}, want 'pressure'"
    if foe_ctx == 'plain' and pay_ev.get('foe_ability') == 'pressure':
        return "Pursuit foe_ability='pressure' in plain context"
    actions = _b2_actions(result)
    use_act = actions.get(use_ev.get('action'))
    if use_act is None or use_act.get('kind') != 'use' or use_act.get('source') != 'pursuit' or use_act.get('move') != 'pursuit':
        return f'Pursuit use action malformed: {use_act}'
    if not _mon_is(use_act.get('mon'), roles, 'OURS') or use_act.get('slot') != pursuit_slot:
        return 'Pursuit use action actor or slot mismatch'
    if use_act.get('pp_before') != pay_ev.get('pp_after'):
        return f"Pursuit use action pp_before {use_act.get('pp_before')} != base pp_after {pay_ev.get('pp_after')}"
    # Strict adjacency when Pursuit's base pay is recorded outside any action (beforeSwitch -> useMove):
    # no other event or request may sit between the base pay and its 'use' action event.
    if pay_ev.get('action') is None:
        act_start, _ = _b2_action_span(items, use_act['aid'])
        if act_start is None or act_start <= pay_pos:
            return 'Pursuit use action did not follow base pay'
        if any(k in ('event', 'request', 'request_p2') for k, _ in items[pay_pos + 1:act_start]):
            return 'intervening event or request between Pursuit base pay and use action'
    elif (actions.get(pay_ev.get('action')) or {}).get('root') != use_act['root']:
        return 'Pursuit base pay belongs to a different action than Pursuit use'
    err = _b2_check_surcharge(result, actions, use_act['root'], pay_ev['mon'], 'pursuit', pursuit_slot, False,
                              expected_surcharge, 'FOE', roles, allow_base_seq=pay_ev['seq'])
    if err:
        return err
    allowed = {pay_ev['seq']} | {e['seq'] for e in result['events']
                                 if e['k'] == 'pay' and e.get('surcharge_of')
                                 and (actions.get(e.get('action')) or {}).get('root') == use_act['root']}
    for k, d in items[win_start:sw_pos]:
        if k == 'event' and d['k'] == 'pay' and _mon_is(d.get('mon'), roles, 'OURS') and d['seq'] not in allowed:
            return f"unexpected extra payment seq={d['seq']} in Pursuit switch window"
    return None


def _chk_b2_lock_request(items, positions, at, step, job, result, roles):
    _, _, role, move, item_id = step
    if not positions or items[positions[-1]][0] != 'request':
        return 'no preceding locked request'
    b = result['boundaries'][items[positions[-1]][1]]
    req_ = b.get('request') or {}
    if req_.get('wait') or req_.get('forceSwitch') or not req_.get('active'):
        return 'locked request is not an active decision request'
    spec = job['roles'][role]
    real_moves = result['sets'][spec['side']][spec['index']]['moves']
    if item_id is not None:
        have_item = _sid(result['sets'][spec['side']][spec['index']]['item'])
        if have_item != item_id:
            return f"role {role} item is {have_item!r}, want {item_id!r}"
    moves = req_['active'][0].get('moves') or []
    if len(moves) != len(real_moves) or len(moves) < 2:
        return f'locked request has {len(moves)} moves (want full {len(real_moves)}-move roster, not continuation shape)'
    if any(m.get('pp') is None for m in moves):
        return 'locked request omits PP (continuation shape, not Encore/Choice Band lock)'
    want_slot = _b2_real_slot(job, result, role, move)
    if want_slot < 0:
        return f'assigned move {move!r} not in roster'
    if moves[want_slot].get('disabled'):
        return f'assigned locked slot {want_slot} is disabled'
    if not all(m.get('disabled') for idx, m in enumerate(moves) if idx != want_slot):
        return 'other move slots are not disabled in locked request'
    truth = ((b.get('truth') or {}).get('p1') or {}).get(roles[role]['name']) or {}
    cur = truth.get('current') or []
    if len(cur) != len(real_moves) or cur[want_slot][3] or not all(cur[i][3] for i in range(len(cur)) if i != want_slot):
        return 'effective truth disabled flags do not match locked request'
    return None


def _chk_b2_self_ko_action(items, positions, at, step, job, result, roles):
    _, _, role, pay_offset, faint_offset = step
    if abs(pay_offset) > len(positions) or abs(faint_offset) > len(positions):
        return 'position offset out of range'
    pay_pos, faint_pos = positions[pay_offset], positions[faint_offset]
    if items[pay_pos][0] != 'event' or items[pay_pos][1].get('k') != 'pay':
        return 'pay_offset is not a pay event'
    actions = _b2_actions(result)
    act = actions.get(items[pay_pos][1].get('action'))
    if act is None:
        return 'self-KO payment has no enclosing action'
    start, end = _b2_action_span(items, act['root'])
    if start is None or end is None or not (start < faint_pos < end):
        return f'faint at {faint_pos} occurred outside self-KO root action ({start}, {end})'
    role_id = re.escape(_ident(roles, role))
    if any(k == 'line' and re.search(rf'^\|-damage\|{role_id}\|', d) for k, d in items[start:faint_pos]):
        return 'unexpected damage line before Explosion/Self-Destruct self-KO faint'
    return None


def _chk_b2_interrupt_source(items, positions, at, step, job, result, roles):
    _, _, role, cause_offset, faint_offset = step
    if abs(cause_offset) > len(positions) or abs(faint_offset) > len(positions):
        return 'position offset out of range'
    cause_pos, faint_pos = positions[cause_offset], positions[faint_offset]
    if not (cause_pos < faint_pos):
        return 'interruption cause did not precede faint'
    role_id = re.escape(_ident(roles, role))
    for k, d in items[cause_pos + 1:faint_pos]:
        if k == 'request':
            return 'intervening request between interruption cause and faint'
        if k == 'line' and re.search(rf'^\|-damage\|{role_id}\|0 fnt\|', d):
            return f'different lethal damage line {d!r} replaced named interruption'
    return None


def _chk_b2_transform_ok(items, positions, at, step, job, result, roles):
    _, _, role, donor_role, want_ability, copied_pp = step
    if not positions or items[positions[-1]][0] != 'event':
        return 'no preceding transform event'
    e = items[positions[-1]][1]
    if e.get('k') != 'transform' or not e.get('ok'):
        return 'transform event failed or missing'
    if not _mon_is(e.get('mon'), roles, role) or not _mon_is(e.get('donor'), roles, donor_role):
        return 'transform actor or donor mismatch'
    if want_ability is not None and e.get('ability') != want_ability:
        return f"transformed ability {e.get('ability')!r} != {want_ability!r}"
    moves = e.get('moves') or []
    if not moves or any(len(s) < 3 or s[1] != copied_pp for s in moves):
        return f'copied Transform moves did not initialize to {copied_pp} PP: {moves}'
    return None


def _chk_b2_traced_ability(items, positions, at, step, job, result, roles):
    _, _, role, donor_role, ability_id = step
    if not positions or items[positions[-1]][0] != 'event':
        return 'no preceding ability event'
    e = items[positions[-1]][1]
    if e.get('k') != 'ability' or not e.get('ok') or not _mon_is(e.get('mon'), roles, role) or e.get('to') != ability_id:
        return f'ability event did not establish {role} -> {ability_id}'
    role_id = re.escape(_ident(roles, role))
    donor_id = re.escape(_ident(roles, donor_role))
    pat = rf'^\|-ability\|{role_id}\|[^|]+\|Trace\|\[from\] ability: Trace\|\[of\] {donor_id}$'
    if not any(k == 'line' and re.search(pat, d) for k, d in items[:positions[-1] + 5]):
        return f'missing Trace protocol line from {donor_role}'
    return None


def _chk_b2_drag_out(items, positions, at, step, job, result, roles):
    _, _, victim_role, phazer_role, move_offset, drag_offset = step
    if abs(move_offset) > len(positions) or abs(drag_offset) > len(positions):
        return 'position offset out of range'
    use_pos, drag_pos = positions[move_offset], positions[drag_offset]
    if items[use_pos][0] != 'event' or items[use_pos][1].get('k') != 'use':
        return 'phazer move use event missing'
    use_ev = items[use_pos][1]
    if not _mon_is(use_ev.get('mon'), roles, phazer_role):
        return f'phazer use actor is not {phazer_role}'
    actions = _b2_actions(result)
    act = actions.get(use_ev.get('action'))
    if act is None:
        return 'phazer use event has no enclosing action'
    start, end = _b2_action_span(items, act['root'])
    if start is None or end is None or drag_pos <= start:
        return f'drag line at {drag_pos} did not follow phazer root action ({start}, {end})'
    if drag_pos > end:
        for k, d in items[end + 1:drag_pos]:
            if k == 'request' or (k == 'event' and d.get('k') == 'action'):
                return f'intervening request or action between phazer root action end {end} and drag line {drag_pos}'
    drag_line = items[drag_pos][1]
    if re.search(rf'^\|drag\|{re.escape(_ident(roles, victim_role))}\|', drag_line):
        return f'dragged in {victim_role} instead of dragging it out'
    return None


CHECKS.update({
    'b2_pay': _chk_b2_pay,
    'b2_reconstruct': _chk_b2_reconstruct,
    'b2_no_pay_window': _chk_b2_no_pay_window,
    'b2_same_root_action': _chk_b2_same_root_action,
    'b2_ability_blocked': _chk_b2_ability_blocked,
    'b2_sleeptalk_call': _chk_b2_sleeptalk_call,
    'b2_pursuit': _chk_b2_pursuit,
    'b2_lock_request': _chk_b2_lock_request,
    'b2_self_ko_action': _chk_b2_self_ko_action,
    'b2_interrupt_source': _chk_b2_interrupt_source,
    'b2_transform_ok': _chk_b2_transform_ok,
    'b2_traced_ability': _chk_b2_traced_ability,
    'b2_drag_out': _chk_b2_drag_out,
})


def b2_pay(role, move='MOVE', *, foe_ctx=None, surcharge=None, copied=False, foe_role='FOE', trigger_move=None):
    return check('b2_pay', role, move, foe_ctx, surcharge, copied, foe_role, trigger_move)


def b2_recon(role='OURS', *, fainted=None, active=None, transformed=None, restored=False, move=None, delta=None):
    return check('b2_reconstruct', role, fainted, active, transformed, restored, move, delta)


def b2_nopay_window(role='OURS', move='*', anchor_offset=-1, foe_ctx=None, foe_role=None):
    return check('b2_no_pay_window', role, move, anchor_offset, foe_ctx, foe_role)


def b2_same_root_action(pay_offset=-2, target_offset=-1):
    return check('b2_same_root_action', pay_offset, target_offset)


def b2_ability_blocked(foe_role, ability_id, *, pay_offset=-2, block_offset=-1):
    return check('b2_ability_blocked', foe_role, ability_id, pay_offset, block_offset)


def b2_sleeptalk_call(foe_ctx, expected_surcharge, *, zero_pp=False):
    return check('b2_sleeptalk_call', foe_ctx, expected_surcharge, zero_pp)


def b2_pursuit(foe_ctx, expected_surcharge):
    return check('b2_pursuit', foe_ctx, expected_surcharge)


def b2_lock_request(role='OURS', move='MOVE', *, item=None):
    return check('b2_lock_request', role, move, item)


def b2_self_ko_action(role='OURS', *, pay_offset=-3, faint_offset=-1):
    return check('b2_self_ko_action', role, pay_offset, faint_offset)


def b2_interrupt_source(role='OURS', *, cause_offset=-2, faint_offset=-1):
    return check('b2_interrupt_source', role, cause_offset, faint_offset)


def b2_transform_ok(role, donor_role, *, ability=None, copied_pp=5):
    return check('b2_transform_ok', role, donor_role, ability, copied_pp)


def b2_traced_ability(role='OURS', donor_role='FOE', ability_id='pressure'):
    return check('b2_traced_ability', role, donor_role, ability_id)


def b2_drag_out(victim_role='OURS', phazer_role='FOE', *, move_offset=-2, drag_offset=-1):
    return check('b2_drag_out', victim_role, phazer_role, move_offset, drag_offset)


@dataclass
class Script:
    name: str
    family: str
    roles: dict                       # role -> pinned variant id
    move_holder: str | None           # the role holding MOVE (None: no move under test)
    move: str | None                  # the pinned MOVE
    steps: Callable[[R], list]
    reach: Callable[[R], list]
    call: str | None = None           # the pinned CALL (Sleep Talk)
    ctx: str | None = None            # 'pressure' | 'plain' | None: the effective foe ability at our payment
    genders: dict = field(default_factory=dict)
    note: str = ''
    move_alts: tuple = ()             # alternative MOVEs by setup when the assignment does not vary MOVE
    alts: dict = field(default_factory=dict)   # role -> alternative pinned rows by setup when the role is not assigned
    covers: tuple = ()                # the branch's required predicate classes (the coverage inventory, spec v2)


SCRIPTS: dict = {}


def add(script: Script):
    if script.name in SCRIPTS:
        raise ValueError(f'duplicate script {script.name}')
    SCRIPTS[script.name] = script


CTX = (('PRESSURE', P_FOE, 'pressure'), ('PLAIN', PL_FOE, 'plain'))
# Odd setups face a foe of the same context with a Fire attack first (a Wonder Guard user, Shedinja, takes it).
CTX_ALTS = {'PRESSURE': (P_FOE, 'moltres-1-variant-1'), 'PLAIN': (PL_FOE, 'ninetales-1-variant-4')}


def both(name, roles, move_holder, move, steps, reach, **kw):
    for context, foe, ctx in CTX:
        alts = dict(kw.pop('alts', {}) if False else {}, FOE=CTX_ALTS[context])
        add(Script(f'{name}_{context}', name, dict(roles, FOE=foe), move_holder, move, steps, reach, ctx=ctx, alts=alts, **kw))


def _dying_turn(r, holder='OURS', move='MOVE', foe='FOE', p2_choice=None, extra=None):
    """Our move, then our faint before the next request: by poison at the residual (even setups), or by a strong foe
    hit after our move (odd setups: our move may heal or cure)."""
    if r.setup % 2 == 0 or p2_choice is not None:
        return turn(r.use(holder, move), p2_choice or r.harmless(foe), p1=dict(DYING, **(extra or {})))
    return turn(r.use(holder, move), r.attack(foe), p1=dict(EXPOSED, **(extra or {})), p2={'stats': STRONG})


# The standard suffix: our payment (in context), then our faint before the next request.
def _copied_dying_turn(r):
    """Our move against a foe that copied us: poison faints us at the residual (even setups), or the foe's copy of our
    attack, at 999 attack, faints us after our move (odd setups: our move may restore HP, as Pain Split does)."""
    if r.setup % 2 == 0:
        return turn(r.use('OURS'), 'move 1', p1=DYING)
    return turn(r.use('OURS'), r.attack('OURS'), p1=EXPOSED, p2={'stats': STRONG})


def _paid_then_faint(ctx, holder='OURS'):
    return [run(holder), pay(holder, ctx=ctx), NOREQ, faint(holder), req()]


# ------------------------------------------------------------------------------------------------ the scripts
# Ability uncertainty: our attack into a foe with / without Pressure.
for name, foe, ctx in (('PRESSURE_FOE_HOLDER', P_FOE, 'pressure'), ('PRESSURE_FOE_NONHOLDER', PL_FOE, 'plain')):
    add(Script(name, name, {'OURS': PLAIN, 'FOE': foe}, 'OURS', A_PLAIN,
               lambda r: [_dying_turn(r)], lambda r, ctx=ctx: _paid_then_faint(ctx), ctx=ctx, move_alts=PLAIN_ATTACKS))

# Every move by Pressure class.
for name, ours, m in (('MOVE_COST_TARGET', PLAIN, A_PLAIN), ('MOVE_COST_SELF', 'clefable-2-variant-8', 'calmmind'),
                      ('MOVE_COST_ALLYTEAM', 'articuno-1-variant-1', 'healbell'),
                      ('MOVE_COST_MUSTPRESSURE', 'cloyster-1-variant-4', 'spikes'),
                      ('MOVE_COST_HIDDENPOWER', 'venusaur-1-variant-1', 'hiddenpowergrass'),
                      ('MOVE_COST_RETURN', 'pidgeot-1-variant-4', 'return'), ('CURSE_NONGHOST', 'snorlax-1-variant-2', 'curse')):
    if m in ('healbell', 'curse'):   # Heal Bell cures our poison, Immunity refuses it: the foe's hit faints us at 1 HP
        steps = lambda r: [turn(r.use('OURS'), r.attack('FOE'), p1={'hp': 1})]
    else:
        steps = lambda r: [_dying_turn(r)]
    both(name, {'OURS': ours}, 'OURS', m, steps, lambda r: _paid_then_faint(r.script.ctx))

# Acquisition by Transform (an intervening request between acquisition and our charged move).
add(Script('ACQUIRED_PRESSURE_GAIN_TRANSFORM', 'ACQUIRED_PRESSURE_GAIN_TRANSFORM', {'OURS': HOLDER, 'FOE': DITTO_ROW},
           'OURS', 'surf',
           lambda r: [turn(r.use('OURS'), r.use('FOE', 'transform'), p2={'stats': dict(SOFT, spe=1)}), _copied_dying_turn(r)],
           lambda r: [xform('FOE', 'OURS'), req(), run('OURS'), pay('OURS', ctx='pressure'), NOREQ, faint('OURS')]))
# The same-turn witness: successful foe acquisition, our charge against the acquired Pressure, interruption, and only
# then the first request (no intervening correcting request).
add(Script('ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT', 'ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT', {'OURS': HOLDER, 'FOE': DITTO_ROW},
           'OURS', 'surf',
           lambda r: [turn(r.use('OURS'), r.use('FOE', 'transform'), p1=dict(DYING, stats=SLOW),
                           p2=dict({'stats': dict(SOFT, spe=999)}, **({} if r.setup % 2 == 0 else {'hp': 2})))],
           lambda r: [xform('FOE', 'OURS'), NOREQ, run('OURS'), pay('OURS', ctx='pressure'), NOREQ, faint('OURS'), req()],
           note='the foe outspeeds us and Transforms into our Pressure holder; our attack pays against the copied Pressure; '
                'poison faints us before any request'))
add(Script('OWN_TRANSFORM_RECOPY', 'OWN_TRANSFORM_RECOPY', {'OURS': DITTO_ROW, 'FOE': DITTO_ROW, 'FOE2': P_FOE},
           'OURS', 'transform',
           lambda r: [turn(r.use('OURS'), r.use('FOE', 'transform'), p2={'stats': dict(SOFT, spe=1)}),
                      turn('use transform', 'switch 2'),
                      turn('move 1', r.harmless('FOE2'), p1=DYING)],
           lambda r: [run('OURS'), pay('OURS', 'transform'), xform('OURS', 'FOE'), req(), run('OURS', 'transform'),
                      pay('OURS', 'transform', copied=True), xform('OURS', 'FOE2'), req(), run('OURS', '*'), NOREQ,
                      faint('OURS')],
           note='the first copy is of the foe Transform user; the second, by the copied Transform slot, is of its '
                'replacement'))
# Repeated copy, then restoration on departure and a later real-ledger observation.
add(Script('OWN_TRANSFORM_RECOPY_RESTORE', 'OWN_TRANSFORM_RECOPY_RESTORE',
           {'OURS': DITTO_ROW, 'OURS2': PLAIN2, 'FOE': DITTO_ROW, 'FOE2': PL_FOE}, 'OURS', 'transform',
           lambda r: [turn(r.use('OURS'), r.use('FOE', 'transform'), p2={'stats': dict(SOFT, spe=1)}),
                      turn('use transform', 'switch 2'),
                      turn('switch 2', r.harmless('FOE2')),
                      turn(r.attack('OURS2'), r.harmless('FOE2'))],
           lambda r: [xform('OURS', 'FOE'), req(), run('OURS', 'transform'), pay('OURS', 'transform', copied=True),
                      xform('OURS', 'FOE2'), req(), line(r'^\|switch\|{OURS2}\|'), req(restored='OURS')],
           note='the re-copy targets a plain replacement (copied Transform 5 -> 4); then our Pokemon switches out (reverting to its real slots); the next requests show its '
                'real ledger from the bench'))
add(Script('TRACE_PRESSURE', 'TRACE_PRESSURE', {'OURS': HOLDER, 'FOE': 'gardevoir-1-variant-2'}, 'OURS', 'surf',
           lambda r: [_dying_turn(r)],
           lambda r: [ability('FOE', 'pressure'), run('OURS'), pay('OURS', ctx='pressure'), NOREQ, faint('OURS')]))
add(Script('ACQUISITION_RESET', 'ACQUISITION_RESET', {'OURS': HOLDER, 'FOE': DITTO_ROW, 'FOE2': PL_FOE}, 'OURS', 'surf',
           lambda r: [turn(r.use('OURS'), r.use('FOE', 'transform'), p2={'stats': dict(SOFT, spe=1)}),
                      turn(r.use('OURS'), 'switch 2'),
                      turn(r.use('OURS'), 'switch 2', p1=DYING)],
           lambda r: [xform('FOE', 'OURS'), req(), line(r'^\|switch\|{FOE2}\|'), pay('OURS', ctx='plain'),
                      req(), line(r'^\|switch\|{FOE}\|'), run('OURS'), pay('OURS', ctx='plain'), NOREQ, faint('OURS')],
           note='the foe that acquired Pressure switches out and back: its Pressure is gone'))
add(Script('PRESSURE_ACROSS_OWNER_SWAP', 'PRESSURE_ACROSS_OWNER_SWAP', {'OURS': HOLDER, 'OURS2': PLAIN2, 'FOE': DITTO_ROW},
           'OURS2', 'earthquake',
           lambda r: [turn(r.use('OURS', 'surf'), r.use('FOE', 'transform'), p2={'stats': dict(SOFT, spe=1)}),
                      turn('switch 2', 'move 1'),
                      turn(r.use('OURS2'), 'move 1', p1=DYING)],
           lambda r: [xform('FOE', 'OURS'), req(), line(r'^\|switch\|{OURS2}\|'), req(), run('OURS2'),
                      pay('OURS2', ctx='pressure'), NOREQ, faint('OURS2')]))

# Request shapes and interruptions.
SOLAR = 'victreebel-1-variant-1'
both('SOLARBEAM_CHARGE', {'OURS': SOLAR}, 'OURS', 'solarbeam',
     lambda r: [turn(r.use('OURS'), r.harmless('FOE')), turn('move 1', r.harmless('FOE'), p1=DYING)],
     lambda r: [run('OURS'), pay('OURS', ctx=r.script.ctx), line(r'^\|-prepare\|{OURS}\|'), req(), run('OURS'),
                nopay('OURS'), NOREQ, faint('OURS')])
both('SOLARBEAM_CHARGE_INTERRUPTED', {'OURS': SOLAR}, 'OURS', 'solarbeam', lambda r: [_dying_turn(r)],
     lambda r: [run('OURS'), pay('OURS', ctx=r.script.ctx), line(r'^\|-prepare\|{OURS}\|'), NOREQ, faint('OURS')])
DROUGHT = 'groudon-2-variant-6'
add(Script('SOLARBEAM_SUN_PLAIN', 'SOLARBEAM_SUN', {'OURS': SOLAR, 'FOE': DROUGHT}, 'OURS', 'solarbeam',
           lambda r: [_dying_turn(r)],
           lambda r: [line(r'^\|-weather\|SunnyDay'), run('OURS'), pay('OURS', ctx='plain'), NOREQ, faint('OURS')], ctx='plain'))
add(Script('SOLARBEAM_SUN_PRESSURE', 'SOLARBEAM_SUN', {'OURS': SOLAR, 'FOE': DROUGHT, 'FOE2': P_FOE}, 'OURS', 'solarbeam',
           lambda r: [_dying_turn(r, p2_choice='switch 2')],
           lambda r: [line(r'^\|-weather\|SunnyDay'), line(r'^\|switch\|{FOE2}\|'), run('OURS'), pay('OURS', ctx='pressure'),
                      NOREQ, faint('OURS')], ctx='pressure', alts={'FOE2': PRESSURE_FOES},
           note='sun from the Drought lead, which switches to the Pressure holder before our Solar Beam'))
HB = 'slaking-1-variant-1'
both('HYPERBEAM_RECHARGE', {'OURS': HB}, 'OURS', 'hyperbeam',
     lambda r: [turn(r.use('OURS'), r.harmless('FOE')), turn('default', r.harmless('FOE'), p1=DYING)],
     lambda r: [run('OURS'), pay('OURS', ctx=r.script.ctx), line(r'^\|-mustrecharge\|{OURS}$'), req(),
                line(r'^\|cant\|{OURS}\|recharge'), NOREQ, faint('OURS')])
BP = 'jolteon-2-variant-2'
both('SELF_EXIT_BATONPASS', {'OURS': BP, 'OURS2': PLAIN2}, 'OURS', 'batonpass',
     lambda r: [turn(r.use('OURS'), r.harmless('FOE')), {'p1': 'switch 2'}],
     lambda r: [run('OURS'), pay('OURS', ctx=r.script.ctx), req(forceSwitch=True), line(r'^\|switch\|{OURS2}\|')])
add(Script('DRAG_ORDINARY', 'DRAG_ORDINARY', {'OURS': PLAIN, 'OURS2': PLAIN2, 'FOE': PHAZER}, 'OURS', A_PLAIN,
           lambda r: [turn(r.use('OURS'), r.use('FOE', 'whirlwind' if 'whirlwind' in r.row('FOE')['moves'] else 'roar'))],
           lambda r: [run('OURS'), pay('OURS'), line(r'^\|drag\|p1a: '), req()], move_alts=PLAIN_ATTACKS))
both('REENTRY', {'OURS': PLAIN, 'OURS2': PLAIN2}, 'OURS', A_PLAIN,
     lambda r: [turn(r.use('OURS'), r.harmless('FOE')), turn('switch 2', r.harmless('FOE')),
                turn('switch 2', r.harmless('FOE')), turn(r.use('OURS'), r.harmless('FOE'), p1=DYING)],
     lambda r: [pay('OURS', ctx=r.script.ctx), req(), line(r'^\|switch\|{OURS2}\|'), req(), line(r'^\|switch\|{OURS}\|'),
                req(), run('OURS'), pay('OURS', ctx=r.script.ctx), NOREQ, faint('OURS')])
add(Script('FORCE_SWITCH', 'FORCE_SWITCH', {'OURS': PLAIN, 'OURS2': PLAIN2, 'FOE': PL_FOE}, 'OURS', A_PLAIN,
           lambda r: [_dying_turn(r), {'p1': 'switch 2'}],
           lambda r: [pay('OURS'), faint('OURS'), req(forceSwitch=True), line(r'^\|switch\|{OURS2}\|')]))
add(Script('WAIT', 'WAIT', {'OURS': PLAIN, 'FOE': PL_FOE, 'FOE2': P_FOE}, 'OURS', A_PLAIN,
           lambda r: [turn(r.use('OURS'), r.harmless('FOE'), p2={'hp': 1, 'stats': {}}), {'p2': 'switch 2'},
                      turn(r.use('OURS'), r.harmless('FOE2'), p1=DYING)],
           lambda r: [pay('OURS'), faint('FOE'), req(wait=True), line(r'^\|switch\|{FOE2}\|'), req(), run('OURS'),
                      pay('OURS'), NOREQ, faint('OURS')]))
# Struggle from a visible history: every move at 1 PP (shown by the first request), each used once, then the
# Struggle-only request and our Struggle with its recoil faint.
both('STRUGGLE', {'OURS': PLAIN}, 'OURS', None,
     lambda r: [turn('move 1', r.harmless('FOE'), p1={'pp': {'*': 1}}), turn('move 2', r.harmless('FOE')),
                turn('move 3', r.harmless('FOE')), turn('move 4', r.harmless('FOE')),
                turn('move 1', r.harmless('FOE'), p1={'hp': 1})],
     lambda r: [pay('OURS', m) for m in r.row('OURS')['moves']] + [req(only='struggle'), run('OURS', 'struggle'),
                                                                   NOREQ, faint('OURS')])
both('FAILED_BEFORE_PAYMENT', {'OURS': PLAIN}, 'OURS', A_PLAIN,
     lambda r: [turn(r.use('OURS'), r.attack('FOE'), p1={'hp': 1, 'setStatus': 'par'})],
     lambda r: [line(r'^\|cant\|{OURS}\|par$'), nopay('OURS'), NOREQ, faint('OURS'), req(),
                b2_nopay_window('OURS', anchor_offset=-3, foe_ctx=r.script.ctx, foe_role='FOE'),
                b2_recon('OURS', fainted=True)],
     covers=('failed_before_payment', 'whole_window_nopay', 'foe_context', 'noreq_window', 'reconstruction'),
     note='fully paralysed: the chosen move is never used; the foe\'s hit faints us')
REST = 'blastoise-1-variant-1'
both('PAID_BUT_FAILED', {'OURS': REST}, 'OURS', 'rest', lambda r: [turn(r.use('OURS'), r.harmless('FOE'))],
     lambda r: [run('OURS'), pay('OURS'), b2_pay('OURS', foe_ctx=r.script.ctx, surcharge=0),
                line(r'^\|-fail\|{OURS}\|heal$'), b2_same_root_action(-2, -1), NOREQ, req(),
                b2_recon('OURS', active=True, fainted=False)],
     covers=('paid_but_failed', 'direct_charge', 'surcharge_zero', 'foe_context', 'noreq_window', 'reconstruction'),
     note='Rest at full HP pays its PP (self-target: zero surcharge even into Pressure) and fails; the boundary is the next request')
TALK = 'blastoise-1-variant-1'
for name, call, zero in (('CALLER_SLEEPTALK_FOE_CALL', 'icebeam', False), ('CALLER_SLEEPTALK_NONFOE_CALL', 'rest', False),
                         ('CALLER_SLEEPTALK_ZERO_PP', 'icebeam', True)):
    def steps(r, zero=zero):
        tweak = {'hp': 1, 'setStatus': 'slp'}
        if zero:
            tweak['pp'] = {m: 0 for m in r.others('OURS', 'sleeptalk')}
        if r.setup % 2:          # the call may restore HP (Pain Split, Rest): the foe's hit must still faint us
            tweak['stats'] = EXPOSED['stats']
            return [turn(r.use('OURS'), r.attack('FOE'), p1=tweak, p2={'stats': STRONG})]
        return [turn(r.use('OURS'), r.attack('FOE'), p1=tweak)]

    if zero:
        def reach_fn(r):
            return [run('OURS', 'sleeptalk'), pay('OURS', 'sleeptalk'),
                    b2_pay('OURS', 'sleeptalk', foe_ctx=r.script.ctx, surcharge=0),
                    line(r'^\|cant\|{OURS}\|nopp\|' + _canon(r.call) + '$'), b2_same_root_action(-2, -1),
                    NOREQ, faint('OURS'), req(),
                    b2_sleeptalk_call(r.script.ctx, 0, zero_pp=True), b2_recon('OURS', fainted=True)]
    else:
        def reach_fn(r, is_foe=(name == 'CALLER_SLEEPTALK_FOE_CALL')):
            sur = 1 if (is_foe and r.script.ctx == 'pressure') else 0
            return [run('OURS', 'sleeptalk'), pay('OURS', 'sleeptalk'),
                    b2_pay('OURS', 'sleeptalk', foe_ctx=r.script.ctx, surcharge=sur,
                           trigger_move='CALL' if sur else None),
                    used('OURS', 'CALL', 'sleeptalk'), NOREQ, faint('OURS'), req(),
                    b2_sleeptalk_call(r.script.ctx, sur, zero_pp=False), b2_recon('OURS', fainted=True)]
    both(name, {'OURS': TALK}, 'OURS', 'sleeptalk', steps, reach_fn, call=call,
         note='asleep by setStatus before turn 1; a seed whose call is CALL; the foe\'s hit faints the 1 HP caller'
              + ('; every other slot at 0 PP' if zero else ''))
    if zero:
        for _suf in ('PRESSURE', 'PLAIN'):
            SCRIPTS[f'{name}_{_suf}'].covers = (
                'sleeptalk_zero_pp', 'sleeptalk_caller', 'whole_window_nopay', 'surcharge_zero',
                'foe_context', 'noreq_window', 'reconstruction')
    elif name == 'CALLER_SLEEPTALK_FOE_CALL':
        SCRIPTS[f'{name}_PRESSURE'].covers = (
            'sleeptalk_caller', 'whole_window_nopay', 'surcharge_pressure',
            'foe_context', 'noreq_window', 'reconstruction')
        SCRIPTS[f'{name}_PLAIN'].covers = (
            'sleeptalk_caller', 'whole_window_nopay', 'surcharge_zero',
            'foe_context', 'noreq_window', 'reconstruction')
    else:
        for _suf in ('PRESSURE', 'PLAIN'):
            SCRIPTS[f'{name}_{_suf}'].covers = (
                'sleeptalk_caller', 'whole_window_nopay', 'surcharge_zero',
                'foe_context', 'noreq_window', 'reconstruction')
PURSUER = 'murkrow-2-variant-3'
both('PURSUIT_SWITCH', {'OURS': PURSUER}, 'OURS', 'pursuit',
     lambda r: [_dying_turn(r, p2_choice='switch 2')],
     lambda r: [line(r'^\|-activate\|{FOE}\|move: Pursuit$'), NOREQ, pay('OURS'), used('OURS', 'MOVE', 'pursuit'),
                line(r'^\|move\|{OURS}\|Pursuit\|{FOE}\|\[from\] Pursuit$'), line(r'^\|switch\|{FOE2}\|'),
                b2_pursuit(r.script.ctx, 1 if r.script.ctx == 'pressure' else 0),
                faint('OURS'), req(), b2_recon('OURS', fainted=True)],
     note='the foe was switching; our Pursuit intercepts it before the replacement enters')
SCRIPTS['PURSUIT_SWITCH_PRESSURE'].covers = (
    'pursuit_interception', 'direct_charge', 'surcharge_pressure', 'foe_context', 'noreq_window', 'reconstruction')
SCRIPTS['PURSUIT_SWITCH_PLAIN'].covers = (
    'pursuit_interception', 'direct_charge', 'surcharge_zero', 'foe_context', 'noreq_window', 'reconstruction')
ENC = 'raichu-1-variant-1'
add(Script('ENCORED', 'ENCORED', {'OURS': PLAIN, 'FOE': ENC}, 'OURS', A_PLAIN,
           lambda r: [turn(r.use('OURS'), r.use('FOE', 'encore'), p2={'stats': dict(SOFT, spe=1)}),
                      turn(r.use('OURS'), r.attack('FOE'), p1=DYING)],
           lambda r: [run('OURS'), pay('OURS'),
                      b2_pay('OURS', foe_ctx='pressure' if r.row('FOE')['ability'] == 'pressure' else 'plain',
                             surcharge=1 if r.row('FOE')['ability'] == 'pressure' else 0),
                      line(r'^\|-start\|{OURS}\|Encore$'), req(locked='MOVE'), b2_lock_request('OURS', 'MOVE'),
                      run('OURS'), pay('OURS'),
                      b2_pay('OURS', foe_ctx='pressure' if r.row('FOE')['ability'] == 'pressure' else 'plain',
                             surcharge=1 if r.row('FOE')['ability'] == 'pressure' else 0),
                      NOREQ, faint('OURS'), req(), b2_recon('OURS', fainted=True)],
           move_alts=PLAIN_ATTACKS,
           covers=('encore_lock', 'direct_charge', 'surcharge_zero', 'noreq_window', 'reconstruction')))
DE = 'beedrill-2-variant-4'
both('INTERRUPT_RECOIL', {'OURS': DE}, 'OURS', 'doubleedge',
     lambda r: [turn(r.use('OURS'), r.harmless('FOE'), p1={'hp': 1})],
     lambda r: [run('OURS'), pay('OURS'),
                b2_pay('OURS', foe_ctx=r.script.ctx, surcharge=1 if r.script.ctx == 'pressure' else 0),
                NOREQ, line(r'^\|-damage\|{OURS}\|0 fnt\|\[from\] Recoil$'), faint('OURS'),
                b2_interrupt_source('OURS'), req(), b2_recon('OURS', fainted=True)])
SCRIPTS['INTERRUPT_RECOIL_PRESSURE'].covers = (
    'named_interruption', 'direct_charge', 'surcharge_pressure', 'foe_context', 'noreq_window', 'reconstruction')
SCRIPTS['INTERRUPT_RECOIL_PLAIN'].covers = (
    'named_interruption', 'direct_charge', 'surcharge_zero', 'foe_context', 'noreq_window', 'reconstruction')
ROUGH = 'sharpedo-2-variant-2'
add(Script('INTERRUPT_CONTACT', 'INTERRUPT_CONTACT', {'OURS': CONTACT, 'FOE': ROUGH}, 'OURS', 'brickbreak',
           lambda r: [turn(r.use('OURS'), r.harmless('FOE'), p1={'hp': 1})],
           lambda r: [run('OURS'), pay('OURS'), b2_pay('OURS', foe_ctx='plain', surcharge=0), NOREQ,
                      line(r'^\|-damage\|{OURS}\|0 fnt\|\[from\] ability: Rough Skin\|\[of\] {FOE}$'),
                      faint('OURS'), b2_interrupt_source('OURS'), req(), b2_recon('OURS', fainted=True)],
           covers=('named_interruption', 'direct_charge', 'surcharge_zero', 'foe_context', 'noreq_window', 'reconstruction')))
both('INTERRUPT_RESIDUAL_POISON', {'OURS': PLAIN}, 'OURS', A_PLAIN, lambda r: [_dying_turn(r)],
     lambda r: [run('OURS'), pay('OURS'),
                b2_pay('OURS', foe_ctx=r.script.ctx, surcharge=1 if r.script.ctx == 'pressure' else 0),
                NOREQ, line(r'^\|-damage\|{OURS}\|0 fnt\|\[from\] psn$'), faint('OURS'),
                b2_interrupt_source('OURS'), req(), b2_recon('OURS', fainted=True)])
SCRIPTS['INTERRUPT_RESIDUAL_POISON_PRESSURE'].covers = (
    'named_interruption', 'direct_charge', 'surcharge_pressure', 'foe_context', 'noreq_window', 'reconstruction')
SCRIPTS['INTERRUPT_RESIDUAL_POISON_PLAIN'].covers = (
    'named_interruption', 'direct_charge', 'surcharge_zero', 'foe_context', 'noreq_window', 'reconstruction')
SAND = 'tyranitar-1-variant-1'
add(Script('INTERRUPT_RESIDUAL_WEATHER_PLAIN', 'INTERRUPT_RESIDUAL_WEATHER', {'OURS': PLAIN, 'FOE': SAND}, 'OURS', A_PLAIN,
           lambda r: [turn(r.use('OURS'), r.harmless('FOE'), p1={'hp': 1})],
           lambda r: [line(r'^\|-weather\|Sandstorm\|\[from\] ability: Sand Stream\|\[of\] {FOE}$'),
                      run('OURS'), pay('OURS'), b2_pay('OURS', foe_ctx='plain', surcharge=0), NOREQ,
                      line(r'^\|-damage\|{OURS}\|0 fnt\|\[from\] Sandstorm$'), faint('OURS'),
                      b2_interrupt_source('OURS'), req(), b2_recon('OURS', fainted=True)],
           ctx='plain',
           covers=('named_interruption', 'direct_charge', 'surcharge_zero', 'foe_context', 'noreq_window', 'reconstruction')))
add(Script('INTERRUPT_RESIDUAL_WEATHER_PRESSURE', 'INTERRUPT_RESIDUAL_WEATHER', {'OURS': PLAIN, 'FOE': SAND, 'FOE2': P_FOE},
           'OURS', A_PLAIN,
           lambda r: [turn(r.use('OURS'), 'switch 2', p1={'hp': 1})],
           lambda r: [line(r'^\|-weather\|Sandstorm\|\[from\] ability: Sand Stream\|\[of\] {FOE}$'),
                      line(r'^\|switch\|{FOE2}\|'), run('OURS'), pay('OURS'),
                      b2_pay('OURS', foe_ctx='pressure', surcharge=1, foe_role='FOE2'), NOREQ,
                      line(r'^\|-damage\|{OURS}\|0 fnt\|\[from\] Sandstorm$'), faint('OURS'),
                      b2_interrupt_source('OURS'), req(), b2_recon('OURS', fainted=True)],
           ctx='pressure',
           covers=('named_interruption', 'direct_charge', 'surcharge_pressure', 'foe_context', 'noreq_window', 'reconstruction')))
both('OWN_TRANSFORM_ONCE', {'OURS': DITTO_ROW}, 'OURS', 'transform', lambda r: [_dying_turn(r)],
     lambda r: [run('OURS', 'transform'), pay('OURS', 'transform'),
                b2_pay('OURS', 'transform', foe_ctx=r.script.ctx, surcharge=1 if r.script.ctx == 'pressure' else 0),
                xform('OURS', 'FOE'), b2_transform_ok('OURS', 'FOE'), NOREQ, faint('OURS'), req(),
                b2_recon('OURS', fainted=True, move='transform', delta=2 if r.script.ctx == 'pressure' else 1)])
SCRIPTS['OWN_TRANSFORM_ONCE_PRESSURE'].covers = (
    'transform_once', 'direct_charge', 'surcharge_pressure', 'foe_context', 'noreq_window', 'reconstruction')
SCRIPTS['OWN_TRANSFORM_ONCE_PLAIN'].covers = (
    'transform_once', 'direct_charge', 'surcharge_zero', 'foe_context', 'noreq_window', 'reconstruction')
TRACER = 'gardevoir-1-variant-3'
add(Script('OWN_TRACE_THEN_FOE_TRANSFORM', 'OWN_TRACE_THEN_FOE_TRANSFORM', {'OURS': TRACER, 'FOE': P_FOE, 'FOE2': DITTO_ROW},
           'OURS', 'psychic',
           lambda r: [turn(r.use('OURS', 'calmmind'), 'switch 2'),
                      turn(r.use('OURS', 'calmmind'), r.use('FOE2', 'transform'), p2={'stats': dict(SOFT, spe=1)}),
                      turn(r.use('OURS'), 'move 1', p1=DYING)],
           lambda r: [ability('OURS', 'pressure'), b2_traced_ability('OURS', 'FOE', 'pressure'),
                      line(r'^\|switch\|{FOE2}\|'), xform('FOE2', 'OURS'),
                      b2_transform_ok('FOE2', 'OURS', ability='pressure'), req(), run('OURS'), pay('OURS'),
                      b2_pay('OURS', foe_ctx='pressure', surcharge=1, foe_role='FOE2'), NOREQ, faint('OURS'),
                      req(), b2_recon('OURS', fainted=True, move='MOVE', delta=2)],
           covers=('trace_then_transform', 'direct_charge', 'surcharge_pressure', 'foe_context', 'noreq_window', 'reconstruction')))
add(Script('OWN_TRANSFORM_DRAGGED_PRESSURE', 'OWN_TRANSFORM_DRAGGED', {'OURS': DITTO_ROW, 'OURS2': PLAIN2, 'FOE': P_FOE,
                                                                     'FOE2': PHAZER}, 'OURS', 'transform',
           lambda r: [turn(r.use('OURS'), r.harmless('FOE')), turn('move 1', 'switch 2'),
                      turn('move 1', r.use('FOE2', 'whirlwind'))],
           lambda r: [run('OURS', 'transform'), pay('OURS', 'transform'),
                      b2_pay('OURS', 'transform', foe_ctx='pressure', surcharge=1),
                      xform('OURS', 'FOE'), b2_transform_ok('OURS', 'FOE'), req(),
                      line(r'^\|switch\|{FOE2}\|'), req(), used('FOE2', 'whirlwind', None),
                      line(r'^\|drag\|p1a: '), b2_drag_out('OURS', 'FOE2'), NOREQ, req(restored='OURS'),
                      b2_recon('OURS', active=False, transformed=False, restored=True, move='transform', delta=2)],
           ctx='pressure',
           covers=('transform_dragged', 'restored_ledger', 'direct_charge', 'surcharge_pressure', 'foe_context', 'noreq_window', 'reconstruction'),
           note='the Pressure holder knows no phazing move; its replacement Whirlwinds our transformed Pokemon out'))
add(Script('OWN_TRANSFORM_DRAGGED_PLAIN', 'OWN_TRANSFORM_DRAGGED', {'OURS': DITTO_ROW, 'OURS2': PLAIN2, 'FOE': PHAZER},
           'OURS', 'transform',
           lambda r: [turn(r.use('OURS'), r.use('FOE', 'whirlwind'))],
           lambda r: [run('OURS', 'transform'), pay('OURS', 'transform'),
                      b2_pay('OURS', 'transform', foe_ctx='plain', surcharge=0),
                      xform('OURS', 'FOE'), b2_transform_ok('OURS', 'FOE'),
                      used('FOE', 'whirlwind', None), line(r'^\|drag\|p1a: '), b2_drag_out('OURS', 'FOE'),
                      NOREQ, req(restored='OURS'),
                      b2_recon('OURS', active=False, transformed=False, restored=True, move='transform', delta=1)],
           ctx='plain',
           covers=('transform_dragged', 'restored_ledger', 'direct_charge', 'surcharge_zero', 'foe_context', 'noreq_window', 'reconstruction')))


# ---- Recorded effects of existing branches (fixed rows; each its own script).
def fixed(template, context, roles, move, steps, reach, **kw):
    add(Script(f'{template}_{context}', template, roles, 'OURS' if move else None, move, steps, reach, **kw))


fixed('INTERRUPT_RESIDUAL_POISON', 'BURN', {'OURS': PLAIN, 'FOE': PL_FOE}, A_PLAIN,
      lambda r: [turn(r.use('OURS'), r.harmless('FOE'), p1={'hp': 1, 'status': 'brn'})],
      lambda r: [run('OURS'), pay('OURS'), b2_pay('OURS', foe_ctx='plain', surcharge=0), NOREQ,
                 line(r'^\|-damage\|{OURS}\|0 fnt\|\[from\] brn$'), faint('OURS'),
                 b2_interrupt_source('OURS'), req(), b2_recon('OURS', fainted=True)],
      covers=('named_interruption', 'direct_charge', 'surcharge_zero', 'foe_context', 'noreq_window', 'reconstruction'))
LEECH = 'venusaur-1-variant-2'
fixed('INTERRUPT_RESIDUAL_POISON', 'LEECHSEED', {'OURS': PLAIN, 'FOE': LEECH}, A_PLAIN,
      lambda r: [turn(r.use('OURS'), r.use('FOE', 'leechseed'), p1={'hp': 1})],
      lambda r: [run('OURS'), pay('OURS'), b2_pay('OURS', foe_ctx='plain', surcharge=0), NOREQ,
                 line(r'^\|-start\|{OURS}\|move: Leech Seed$'),
                 line(r'^\|-damage\|{OURS}\|0 fnt\|\[from\] Leech Seed\|\[of\] {FOE}$'),
                 faint('OURS'), b2_interrupt_source('OURS'), req(), b2_recon('OURS', fainted=True)],
      covers=('named_interruption', 'direct_charge', 'surcharge_zero', 'foe_context', 'noreq_window', 'reconstruction'))
WRAP, BANDZARD = 'shuckle-1-variant-1', 'charizard-1-variant-2'
fixed('INTERRUPT_RESIDUAL_POISON', 'WRAP', {'OURS': BANDZARD, 'FOE': WRAP}, 'earthquake',
      lambda r: [turn(r.use('OURS'), r.use('FOE', 'wrap'), p1={'hp': 3})],
      lambda r: [run('OURS'), pay('OURS'), b2_pay('OURS', foe_ctx='plain', surcharge=0), NOREQ,
                 line(r'^\|-activate\|{OURS}\|move: Wrap\|\[of\] {FOE}$'),
                 line(r'^\|-damage\|{OURS}\|0 fnt\|\[from\] move: Wrap\|\[partiallytrapped\]$'),
                 faint('OURS'), b2_interrupt_source('OURS'), req(), b2_recon('OURS', fainted=True)],
      covers=('named_interruption', 'direct_charge', 'surcharge_zero', 'foe_context', 'noreq_window', 'reconstruction'),
      note='3 HP, no Leftovers (a Choice Band row) and a foe with 1 Attack: Wrap\'s hit leaves us standing; its residual faints us')
PERISH = 'misdreavus-2-variant-8'
fixed('INTERRUPT_RESIDUAL_POISON', 'PERISHSONG', {'OURS': PLAIN, 'FOE': PERISH}, A_PLAIN,
      lambda r: [turn(r.use('OURS'), r.use('FOE', 'perishsong'))] + [turn(r.use('OURS'), r.use('FOE', 'meanlook')) for _ in range(3)],
      lambda r: [used('FOE', 'perishsong', None), line(r'^\|-fieldactivate\|move: Perish Song$'), req(), req(), req(),
                 run('OURS'), pay('OURS'), b2_pay('OURS', foe_ctx='plain', surcharge=0), NOREQ,
                 line(r'^\|-start\|{OURS}\|perish0$'), faint('OURS'),
                 b2_interrupt_source('OURS'), req(), b2_recon('OURS', fainted=True)],
      covers=('named_interruption', 'direct_charge', 'surcharge_zero', 'foe_context', 'noreq_window', 'reconstruction'))
for context, ours, move, label in (('EXPLOSION', 'golem-2-variant-4', 'explosion', 'Explosion'),
                                   ('SELFDESTRUCT', 'snorlax-1-variant-1', 'selfdestruct', 'Self-Destruct')):
    fixed('INTERRUPT_RECOIL', context, {'OURS': ours, 'FOE': P_FOE}, move,
          lambda r: [turn(r.use('OURS'), r.harmless('FOE'))],
          lambda r, label=label: [run('OURS'), pay('OURS'), b2_pay('OURS', foe_ctx='pressure', surcharge=1), NOREQ,
                                  line(rf'^\|move\|{{OURS}}\|{re.escape(label)}\|'), faint('OURS'),
                                  b2_self_ko_action('OURS'), req(), b2_recon('OURS', fainted=True)],
          covers=('named_interruption', 'direct_charge', 'surcharge_pressure', 'foe_context', 'noreq_window', 'reconstruction'))
DBOND = 'gengar-1-variant-1'
fixed('INTERRUPT_RECOIL', 'DESTINYBOND', {'OURS': PLAIN, 'FOE': DBOND}, 'psychic',
      lambda r: [turn(r.use('OURS'), r.use('FOE', 'destinybond'), p1={'stats': SLOW}, p2={'hp': 1, 'stats': {'spe': 999}})],
      lambda r: [used('FOE', 'destinybond', None), line(r'^\|-singlemove\|{FOE}\|Destiny Bond$'),
                 run('OURS'), pay('OURS'), b2_pay('OURS', foe_ctx='plain', surcharge=0), NOREQ,
                 line(r'^\|-activate\|{FOE}\|move: Destiny Bond$'), faint('FOE'), faint('OURS'),
                 b2_interrupt_source('OURS', cause_offset=-3, faint_offset=-1), req(), b2_recon('OURS', fainted=True)],
      covers=('named_interruption', 'direct_charge', 'surcharge_zero', 'foe_context', 'noreq_window', 'reconstruction'))
fixed('FAILED_BEFORE_PAYMENT', 'FREEZE', {'OURS': PLAIN, 'FOE': P_FOE}, A_PLAIN,
      lambda r: [turn(r.use('OURS'), r.attack('FOE'), p1={'hp': 1, 'status': 'frz'})],
      lambda r: [line(r'^\|cant\|{OURS}\|frz$'), nopay('OURS'), NOREQ, faint('OURS'), req(),
                 b2_nopay_window('OURS', anchor_offset=-3, foe_ctx='pressure', foe_role='FOE'),
                 b2_recon('OURS', fainted=True)],
      covers=('failed_before_payment', 'whole_window_nopay', 'foe_context', 'noreq_window', 'reconstruction'))
FLINCHER = 'charizard-2-variant-5'
fixed('FAILED_BEFORE_PAYMENT', 'FLINCH', {'OURS': PLAIN2, 'FOE': FLINCHER}, 'earthquake',
      lambda r: [turn(r.use('OURS'), r.use('FOE', 'rockslide'), p1={'hp': 10, 'status': 'psn', 'stats': SLOW},
                      p2={'stats': dict(SOFT, spe=999)})],
      lambda r: [used('FOE', 'rockslide', None), line(r'^\|cant\|{OURS}\|flinch$'), nopay('OURS'), NOREQ,
                 faint('OURS'), req(),
                 b2_nopay_window('OURS', anchor_offset=-3, foe_ctx='plain', foe_role='FOE'),
                 b2_recon('OURS', fainted=True)],
      covers=('failed_before_payment', 'whole_window_nopay', 'foe_context', 'noreq_window', 'reconstruction'),
      note='Rock Slide (30% flinch) by a 1 Attack foe leaves us standing; poison faints us at the residual')
CONFUSER = 'venomoth-1-variant-2'
fixed('FAILED_BEFORE_PAYMENT', 'CONFUSION', {'OURS': PLAIN2, 'FOE': CONFUSER}, 'earthquake',
      lambda r: [turn(r.use('OURS'), r.use('FOE', 'signalbeam'), p1={'hp': 8, 'stats': SLOW}, p2={'stats': dict(SOFT, spe=999)})
                 for _ in range(8)],
      lambda r: [line(r'^\|-start\|{OURS}\|confusion$'),
                 line(r'^\|-damage\|{OURS}\|0 fnt\|\[from\] confusion$'), nopay('OURS'), NOREQ,
                 faint('OURS'), req(),
                 b2_nopay_window('OURS', anchor_offset=-3, foe_ctx='plain', foe_role='FOE'),
                 b2_recon('OURS', fainted=True)],
      covers=('confusion_self_hit', 'failed_before_payment', 'whole_window_nopay', 'foe_context', 'noreq_window', 'reconstruction'),
      note='Signal Beam (10% confusion) from a 1 Special Attack foe each turn, our HP set to 8 before each turn: once '
           'confused, a self-hit faints us before our move is used')
CHARM = 'clefable-1-variant-1'
fixed('FAILED_BEFORE_PAYMENT', 'ATTRACT', {'OURS': CONTACT, 'FOE': CHARM}, 'brickbreak',
      lambda r: [turn(r.use('OURS'), r.harmless('FOE')), turn(r.use('OURS'), r.attack('FOE'), p1={'hp': 1})],
      lambda r: [run('OURS'), pay('OURS'), b2_pay('OURS', foe_ctx='plain', surcharge=0),
                 line(r'^\|-start\|{OURS}\|Attract\|\[from\] ability: Cute Charm\|\[of\] {FOE}$'), req(),
                 line(r'^\|cant\|{OURS}\|Attract$'), nopay('OURS'), NOREQ, faint('OURS'), req(),
                 b2_nopay_window('OURS', anchor_offset=-3, foe_ctx='plain', foe_role='FOE'),
                 b2_recon('OURS', fainted=True)],
      genders={'OURS': 'M', 'FOE': 'F'},
      covers=('direct_charge', 'surcharge_zero', 'failed_before_payment', 'whole_window_nopay', 'foe_context', 'noreq_window', 'reconstruction'),
      note='infatuated by Cute Charm on our contact move, immobilised next turn')
TRUANT = 'slaking-1-variant-2'
fixed('FAILED_BEFORE_PAYMENT', 'TRUANT', {'OURS': TRUANT, 'FOE': PL_FOE}, 'earthquake',
      lambda r: [turn(r.use('OURS'), r.harmless('FOE')), turn(r.use('OURS'), r.harmless('FOE'), p1=DYING)],
      lambda r: [run('OURS'), pay('OURS'), b2_pay('OURS', foe_ctx='plain', surcharge=0), req(),
                 line(r'^\|cant\|{OURS}\|ability: Truant$'), nopay('OURS'), NOREQ, faint('OURS'), req(),
                 b2_nopay_window('OURS', anchor_offset=-3, foe_ctx='plain', foe_role='FOE'),
                 b2_recon('OURS', fainted=True)],
      covers=('direct_charge', 'surcharge_zero', 'failed_before_payment', 'whole_window_nopay', 'foe_context', 'noreq_window', 'reconstruction'))
FP = 'poliwrath-3-variant-18'
fixed('PAID_BUT_FAILED', 'FOCUSPUNCH', {'OURS': FP, 'FOE': PL_FOE}, 'focuspunch',
      lambda r: [turn(r.use('OURS'), r.attack('FOE'), p1={'hp': 10, 'status': 'psn'})],
      lambda r: [line(r'^\|-singleturn\|{OURS}\|move: Focus Punch$'),
                 run('OURS', 'focuspunch'), pay('OURS', 'focuspunch'),
                 b2_pay('OURS', 'focuspunch', foe_ctx='plain', surcharge=0),
                 line(r'^\|move\|{OURS}\|Focus Punch\|'), b2_same_root_action(-2, -1),
                 line(r'^\|cant\|{OURS}\|Focus Punch'), b2_same_root_action(-3, -1),
                 NOREQ, faint('OURS'), req(), b2_recon('OURS', fainted=True)],
      covers=('focus_punch_broken', 'paid_but_failed', 'direct_charge', 'surcharge_zero', 'noreq_window', 'reconstruction'),
      note='the foe\'s 1 Attack hit breaks focus; poison faints us at the residual')
ABILITY_BLOCKS = (
    ('IMMUNITY', 'blastoise-1-variant-2', 'toxic', 'snorlax-1-variant-1', 'immunity',
     r'^\|-immune\|{FOE}\|\[from\] ability: Immunity$'),
    ('INSOMNIA', 'venusaur-1-variant-2', 'sleeppowder', 'hypno-1-variant-1', 'insomnia',
     r'^\|-immune\|{FOE}\|\[from\] ability: Insomnia$'),
    ('LIMBER', 'clefable-1-variant-2', 'thunderwave', 'persian-2-variant-2', 'limber',
     r'^\|-immune\|{FOE}\|\[from\] ability: Limber$'),
    ('SOUNDPROOF', 'blastoise-2-variant-4', 'roar', 'mrmime-1-variant-1', 'soundproof',
     r'^\|-immune\|{FOE}\|\[from\] ability: Soundproof$'),
    ('STICKYHOLD', 'furret-2-variant-3', 'trick', 'muk-1-variant-2', 'stickyhold',
     r'^\|-immune\|{FOE}(?:\|\[from\] ability: Sticky Hold)?$'),
    ('SUCTIONCUPS', 'blastoise-2-variant-4', 'roar', 'octillery-1-variant-1', 'suctioncups',
     r'^\|-activate\|{FOE}\|ability: Suction Cups$'),
    ('VITALSPIRIT', 'venusaur-1-variant-2', 'sleeppowder', 'primeape-1-variant-2', 'vitalspirit',
     r'^\|-immune\|{FOE}\|\[from\] ability: Vital Spirit$'),
    ('WATERVEIL', 'ninetales-1-variant-3', 'willowisp', 'wailord-1-variant-2', 'waterveil',
     r'^\|-immune\|{FOE}\|\[from\] ability: Water Veil$'),
    ('WONDERGUARD', 'blastoise-3-variant-13', 'surf', 'shedinja-1-variant-2', 'wonderguard',
     r'^\|-immune\|{FOE}\|\[from\] ability: Wonder Guard$'),
    ('VOLTABSORB', 'raichu-1-variant-1', 'thunderbolt', 'jolteon-1-variant-1', 'voltabsorb',
     r'^\|-(?:immune\|{FOE}\|\[from\] ability: Volt Absorb|heal\|{FOE}\|.*\|\[from\] ability: Volt Absorb)$'),
    ('WATERABSORB', 'blastoise-3-variant-13', 'surf', 'poliwrath-1-variant-1', 'waterabsorb',
     r'^\|-(?:immune\|{FOE}\|\[from\] ability: Water Absorb|heal\|{FOE}\|.*\|\[from\] ability: Water Absorb)$'),
    ('LEVITATE', 'venusaur-2-variant-5', 'earthquake', 'gengar-1-variant-2', 'levitate',
     r'^\|-immune\|{FOE}(?:\|\[from\] ability: Levitate)?$'),
    ('FLASHFIRE', 'ninetales-1-variant-4', 'fireblast', 'ninetales-1-variant-1', 'flashfire',
     r'^\|-start\|{FOE}\|ability: Flash Fire$'),
)
for context, ours, move, foe, ab_id, block_pat in ABILITY_BLOCKS:
    def steps(r, move=move):
        foe_choice = r.use('FOE', 'thunderwave') if move == 'roar' and 'thunderwave' in r.row('FOE')['moves'] else None
        return [_dying_turn(r, p2_choice=foe_choice)]
    fixed('PAID_BUT_FAILED', context, {'OURS': ours, 'FOE': foe}, move, steps,
          lambda r, ab_id=ab_id, block_pat=block_pat: [
              run('OURS'), pay('OURS'), b2_pay('OURS', foe_ctx='plain', surcharge=0),
              line(block_pat), b2_ability_blocked('FOE', ab_id), NOREQ, faint('OURS'),
              req(), b2_recon('OURS', fainted=True)],
          covers=('ability_blocked', 'paid_but_failed', 'direct_charge', 'surcharge_zero', 'noreq_window', 'reconstruction'))
fixed('ENCORED', 'CHOICEBAND', {'OURS': BANDZARD, 'FOE': PL_FOE}, 'earthquake',
      lambda r: [turn(r.use('OURS'), r.harmless('FOE')), turn(r.use('OURS'), r.harmless('FOE'), p1=DYING)],
      lambda r: [run('OURS'), pay('OURS'), b2_pay('OURS', foe_ctx='plain', surcharge=0),
                 req(locked='MOVE'), b2_lock_request('OURS', 'MOVE', item='choiceband'),
                 run('OURS'), pay('OURS'), b2_pay('OURS', foe_ctx='plain', surcharge=0),
                 NOREQ, faint('OURS'), req(), b2_recon('OURS', fainted=True)],
      covers=('choiceband_lock', 'direct_charge', 'surcharge_zero', 'noreq_window', 'reconstruction'))
TRICKER = 'furret-2-variant-3'
fixed('ENCORED', 'TRICK', {'OURS': PLAIN, 'FOE': TRICKER}, A_PLAIN,
      lambda r: [turn(r.use('OURS'), r.use('FOE', 'trick'), p1={'stats': SLOW}, p2={'stats': dict(SOFT, spe=999)}),
                 turn(r.use('OURS'), r.attack('FOE'), p1=DYING)],
      lambda r: [used('FOE', 'trick', None), line(r'^\|-activate\|{FOE}\|move: Trick\|\[of\] {OURS}$'),
                 line(r'^\|-item\|{OURS}\|Choice Band\|\[from\] move: Trick$'),
                 line(r'^\|-item\|{FOE}\|Leftovers\|\[from\] move: Trick$'),
                 run('OURS'), pay('OURS'), b2_pay('OURS', foe_ctx='plain', surcharge=0),
                 req(locked='MOVE'), b2_lock_request('OURS', 'MOVE'),
                 run('OURS'), pay('OURS'), b2_pay('OURS', foe_ctx='plain', surcharge=0),
                 NOREQ, faint('OURS'), req(), b2_recon('OURS', fainted=True)],
      covers=('trick_exchange', 'choiceband_lock', 'direct_charge', 'surcharge_zero', 'noreq_window', 'reconstruction'))
DRAINER, OOZE = 'parasect-1-variant-4', 'tentacruel-1-variant-2'
fixed('INTERRUPT_CONTACT', 'LIQUIDOOZE', {'OURS': DRAINER, 'FOE': OOZE}, 'gigadrain',
      lambda r: [turn(r.use('OURS'), r.harmless('FOE'), p1={'hp': 1})],
      lambda r: [run('OURS'), pay('OURS'), b2_pay('OURS', foe_ctx='plain', surcharge=0), NOREQ,
                 line(r'^\|-damage\|{OURS}\|0 fnt\|\[from\] ability: Liquid Ooze\|\[of\] {FOE}$'),
                 faint('OURS'), b2_interrupt_source('OURS'), req(), b2_recon('OURS', fainted=True)],
      covers=('named_interruption', 'direct_charge', 'surcharge_zero', 'foe_context', 'noreq_window', 'reconstruction'))
fixed('STRUGGLE', 'CHOICEBAND', {'OURS': BANDZARD, 'FOE': PL_FOE}, 'earthquake',
      lambda r: [turn(r.use('OURS'), r.harmless('FOE'), p1={'pp': {r.move: 1}}), turn(r.use('OURS'), r.harmless('FOE'), p1={'hp': 1})],
      lambda r: [pay('OURS'), req(only='struggle'), run('OURS', 'struggle'), NOREQ, faint('OURS')])


# ------------------------------------------------------------------------------------------------ instantiate
def _mon(row, gender='N'):
    return {'name': row['display'], 'species': row['display'], 'item': row['item'], 'ability': row['ability'],
            'moves': list(row['moves']), 'nature': 'Hardy', 'gender': gender, 'level': row['level'],
            'evs': {s: 84 for s in ('hp', 'atk', 'def', 'spa', 'spd', 'spe')},
            'ivs': {s: 31 for s in ('hp', 'atk', 'def', 'spa', 'spd', 'spe')}}


def _sid(name: str) -> str:
    return re.sub(r'[^a-z0-9]', '', name.lower())


def role_rows(script: Script, assignment: Sequence[tuple], rows_by_vid: Mapping, setup: int = 0) -> tuple[dict, str | None, str | None]:
    """(role -> census row, MOVE, CALL) for an assignment of (role, variant_id, move|None). A role or MOVE the
    assignment does not vary may take the script's frozen alternative for this setup."""
    rows = {}
    for role, vid in script.roles.items():
        alts = script.alts.get(role) or (vid,)
        rows[role] = rows_by_vid[alts[setup % len(alts)]]
    move, call = script.move, script.call
    varied_move = False
    for role, vid, m in assignment:
        if role not in rows:
            raise ScriptError(f'{script.name} has no role {role}')
        rows[role] = rows_by_vid[vid]
        if m is not None:
            if script.call is not None and role == script.move_holder:
                call = m          # Sleep Talk: the varying slot is the called move
            elif role == script.move_holder:
                move, varied_move = m, True
            else:
                raise ScriptError(f'{script.name}: role {role} carries no move role')
    if not varied_move and script.move_alts:
        move = script.move_alts[setup % len(script.move_alts)]
    return rows, move, call


def instantiate(script: Script, assignment: Sequence[tuple], rows_by_vid: Mapping, facts: Mapping, attempt: int = 0) -> dict:
    """The simulator job for one attempt: setup = attempt // SEED_BUDGET (alternative choices, rows and the faint
    mode), seed = the attempt-th frozen seed (distinct across setups)."""
    setup = attempt // SIM.SEED_BUDGET
    rows, move, call = role_rows(script, assignment, rows_by_vid, setup)
    assigned = {role for role, _, _ in assignment}
    if 'FOE2' not in rows:
        rows['FOE2'] = rows_by_vid[FOE2_DEFAULT]
    # A role the assignment does not fix yields to an assigned one of the same species: the next frozen alternative
    # (the script's alternatives, then the side's bench pool) that keeps the side's species distinct.
    for side_roles in (('OURS', 'OURS2'), ('FOE', 'FOE2')):
        taken = {_sid(rows[r]['display']) for r in side_roles if r in rows and r in assigned}
        for role in side_roles:
            if role not in rows or role in assigned or _sid(rows[role]['display']) not in taken:
                if role in rows:
                    taken.add(_sid(rows[role]['display']))
                continue
            pool = list(script.alts.get(role) or ()) + list(P1_BENCH if role.startswith('OURS') else P2_BENCH)
            pick = next((v for v in pool if _sid(rows_by_vid[v]['display']) not in taken), None)
            if pick is None:
                raise ScriptError(f'{script.name}: no distinct-species row for {role}')
            rows[role] = rows_by_vid[pick]
            taken.add(_sid(rows[role]['display']))
    r = R(rows, move, call, setup, facts, script)
    teams = {'p1': [], 'p2': []}
    roles, bench = {}, []
    for role in ('OURS', 'OURS2', 'FOE', 'FOE2'):
        if role not in rows:
            continue
        row = rows[role]
        side = 'p1' if role.startswith('OURS') else 'p2'
        if _sid(row['display']) in {_sid(m['species']) for m in teams[side]}:
            raise ScriptError(f'{script.name}: {role} repeats species {row["display"]} on {side}')
        roles[role] = {'side': side, 'index': len(teams[side]), 'variant_id': row['variant_id']}
        teams[side].append(_mon(row, script.genders.get(role, 'N')))
    for side, pool in (('p1', P1_BENCH), ('p2', P2_BENCH)):
        for vid in pool:
            if len(teams[side]) == 6:
                break
            row = rows_by_vid[vid]
            if _sid(row['display']) in {_sid(m['species']) for m in teams[side]}:
                continue
            bench.append({'side': side, 'index': len(teams[side]), 'variant_id': vid})
            teams[side].append(_mon(row))
        if len(teams[side]) != 6:
            raise ScriptError(f'{script.name}: cannot fill six distinct species on {side}')
    steps = script.steps(r)
    return {'id': None, 'format': SIM.FORMAT, 'p1': teams['p1'], 'p2': teams['p2'], 'steps': steps,
            'seed': SIM.seed(attempt), 'roles': roles, 'bench': bench, 'move': move, 'call': call,
            'move_holder': script.move_holder, 'setup': setup, 'attempt': attempt}


def named_roles(job: Mapping, result: Mapping) -> dict:
    """role -> {side, member, name}: each role's stable team member (its index in the submitted team) and its simulator
    name (its species name, for protocol idents), read from the battle's own sets."""
    return {role: {'side': spec['side'], 'member': spec['index'], 'name': result['sets'][spec['side']][spec['index']]['name']}
            for role, spec in job['roles'].items()}


# ------------------------------------------------------------------------------------------------ reach
def _ident(roles, role):
    spec = roles[role]
    return f"{spec['side']}a: {spec['name']}"


def _mon_is(e_mon, roles, role):
    if role not in roles or e_mon is None:
        return False
    # event schema v2: the stable team member, never the species name or active position
    return e_mon['side'] == roles[role]['side'] and e_mon.get('member') == roles[role]['member']


def _move_of(token, job):
    if token == 'MOVE':
        return job['move']
    if token == 'CALL':
        return job['call']
    return token


def _match(item, step, job, result, roles):
    kind_, data = item
    op = step[0]
    if op == 'line':
        if kind_ != 'line':
            return False
        pattern = re.sub(r'\{(OURS2|OURS|FOE2|FOE)\}', lambda m: re.escape(_ident(roles, m.group(1))), step[1])
        return re.search(pattern, data) is not None
    if op == 'request':
        if kind_ != 'request':
            return False
        b = result['boundaries'][data]
        req_ = b['request']
        cond = step[1]
        if cond.get('forceSwitch') and not req_.get('forceSwitch'):
            return False
        if cond.get('wait') and not req_.get('wait'):
            return False
        if 'only' in cond:
            moves = (req_.get('active') or [{}])[0].get('moves') or []
            if [m.get('id') for m in moves] != [cond['only']]:
                return False
        if 'locked' in cond:
            moves = (req_.get('active') or [{}])[0].get('moves') or []
            want = _canon(_move_of(cond['locked'], job))
            enabled = [_canon(m.get('id', '')) for m in moves if not m.get('disabled')]
            if enabled != [want] and not (len(moves) == 1 and _canon(moves[0].get('id', '')) == want):
                return False
        if 'restored' in cond:
            truth = b['truth']['p1'].get(roles[cond['restored']]['name'])
            if truth is None or truth['active'] or truth['transformed']:
                return False
        return True
    if kind_ != 'event':
        return False
    e = data
    if op == 'run':
        return e['k'] == 'run' and _mon_is(e['mon'], roles, step[1]) and (
            step[2] == '*' or e['move'] == _canon(_move_of(step[2], job)))
    if op == 'pay':
        _, role, mv, ctx, copied = step
        if e['k'] != 'pay' or not _mon_is(e['mon'], roles, role) or e['move'] != _canon(_move_of(mv, job)):
            return False
        if e.get('surcharge_of'):        # a surcharge deduction is never the ordinary payment (event schema v2)
            return False
        if bool(e['copied']) != bool(copied):
            return False
        if not e.get('paid') or e['paid'] < 1:
            return False
        if e.get('slot', -1) < 0 or e.get('pp_before') is None or e['pp_before'] - e['pp_after'] != e['paid']:
            return False
        if copied and e.get('base_slot', -1) >= 0 and e.get('base_before') != e.get('base_after'):
            return False
        if ctx == 'pressure' and e['foe_ability'] != 'pressure':
            return False
        if ctx == 'plain' and e['foe_ability'] == 'pressure':
            return False
        return True
    if op == 'use':
        _, role, mv, source = step
        return (e['k'] == 'use' and _mon_is(e['mon'], roles, role) and e['move'] == _canon(_move_of(mv, job))
                and e['source'] == source)
    if op == 'xform':
        return e['k'] == 'transform' and e['ok'] and _mon_is(e['mon'], roles, step[1]) and _mon_is(e['donor'], roles, step[2])
    if op == 'ability':
        return e['k'] == 'ability' and _mon_is(e['mon'], roles, step[1]) and e['to'] == step[2]
    return False


def _match_any(item, step, job, result, roles):
    fn = PREDICATES.get(step[0])
    if fn is not None:
        return fn(item, step, job, result, roles)
    return _match(item, step, job, result, roles)


def reach(script: Script, job: Mapping, result: Mapping, rows_by_vid: Mapping) -> dict:
    """{'reached': bool, 'failed_step': int|None, 'positions': [...]} from the simulator's trace alone."""
    if result.get('exception') or result.get('errors'):
        return {'reached': False, 'error': result.get('exception') or result.get('errors'), 'failed_step': None}
    rows = {role: rows_by_vid[spec['variant_id']] for role, spec in job['roles'].items()}
    r = R(rows, job['move'], job['call'], job['setup'], {}, script)
    roles = named_roles(job, result)
    steps = script.reach(r)
    items = SIM.stream(result)
    real = [s for s in steps if s != NOREQ and s[0] not in ('nopay', 'check')]
    if any(s[0] == 'pay' for s in real) and real[-1][0] != 'request':
        # a payment counts only with a later owner observation at which it must be reconstructed
        return {'reached': False, 'failed_step': len(steps) - 1, 'step': 'no reconstruction request after the payment',
                'positions': []}
    at, positions, noreq_from, guard_nopay = 0, [], None, []
    for n, step in enumerate(steps):
        if step == NOREQ:
            noreq_from = at          # one contiguous window, closed only by the next request step
            continue
        if step[0] == 'nopay':
            guard_nopay.append(step)
            continue
        if step[0] == 'check':
            fn = CHECKS.get(step[1])
            why = 'unknown check' if fn is None else fn(items, positions, at, step, job, result, roles)
            if why:
                return {'reached': False, 'failed_step': n, 'step': f'{step[1]}: {why}', 'positions': positions}
            continue
        start = at
        while at < len(items) and not _match_any(items[at], step, job, result, roles):
            at += 1
        if at >= len(items):
            return {'reached': False, 'failed_step': n, 'step': repr(step), 'positions': positions}
        if noreq_from is not None and any(k == 'request' for k, _ in items[noreq_from:at]):
            return {'reached': False, 'failed_step': n, 'step': 'request before ' + repr(step), 'positions': positions}
        if step[0] == 'request':
            noreq_from = None
        if guard_nopay:
            # the whole action window: from the request the previous action answered
            anchor = positions[-1] if positions else start
            window_start = max((j for j in range(anchor + 1) if items[j][0] == 'request'), default=0)
            for np_ in guard_nopay:
                want = _canon(_move_of(np_[2], job))
                if any(k == 'event' and d['k'] == 'pay' and _mon_is(d['mon'], roles, np_[1]) and d['move'] == want
                       for k, d in items[window_start:at]):
                    return {'reached': False, 'failed_step': n, 'step': 'payment in the window of ' + repr(step),
                            'positions': positions}
        guard_nopay = []
        if step[0] == 'pay' and step[3] in ('pressure', 'plain'):
            # the expected surcharge of this branch (event schema v2): exactly 1 actually paid, linked one-to-one to
            # DeductPP events of Pressure holders, or none
            sur = SIM.surcharge(result, items[at][1])
            want = 1 if step[3] == 'pressure' else 0
            if sur['unlinked'] or sur['broken'] or sur['paid'] != want or any(h != 'pressure' for h in sur['holders']):
                return {'reached': False, 'failed_step': n, 'positions': positions,
                        'step': f'Pressure consequence {sur} for {step!r}'}
        positions.append(at)
        at += 1
    return {'reached': True, 'failed_step': None, 'positions': positions}


def binding(job: Mapping, result: Mapping, rows_by_vid: Mapping) -> list:
    """R1: every team member is its census row (species, level, ability, item, move inventory in slot order), and the
    move under test was selected from the assigned slot. Returns the discrepancies (empty when bound)."""
    problems = []
    members = [dict(spec, role=role) for role, spec in job['roles'].items()] + [dict(b, role='bench') for b in job['bench']]
    for spec in members:
        row = rows_by_vid[spec['variant_id']]
        sets = result['sets'][spec['side']]
        if spec['index'] >= len(sets):
            problems.append(f"{spec['side']} {spec['role']} missing")
            continue
        got = sets[spec['index']]
        want = {'species': _sid(row['display']), 'level': row['level'], 'ability': row['ability'], 'item': row['item'],
                'moves': list(row['moves'])}
        have = {'species': _sid(got['species']), 'level': got['level'], 'ability': _sid(got['ability']),
                'item': _sid(got['item']), 'moves': got['moves']}
        for k in want:
            if want[k] != have[k]:
                problems.append(f"{spec['side']} {spec['role']} {k}: census {want[k]!r}, simulator {have[k]!r}")
    holder = job['roles'].get(job.get('move_holder') or '')
    if job.get('move') and holder is not None:
        row_moves = rows_by_vid[holder['variant_id']]['moves']
        name = result['sets'][holder['side']][holder['index']]['name']
        picks = [c for c in result['choices'] if c['mon'] == name and c['move'] == job['move'] and not c['copied']]
        if job['move'] in row_moves and any(c['slot'] != row_moves.index(job['move']) for c in picks):
            problems.append(f"move {job['move']} selected from slot {picks[0]['slot']}, census slot {row_moves.index(job['move'])}")
    return problems
