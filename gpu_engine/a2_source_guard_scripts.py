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
     lambda r: [line(r'^\|cant\|{OURS}\|par'), nopay('OURS'), NOREQ, faint('OURS')],
     note='fully paralysed: the chosen move is never used; the foe\'s hit faints us')
REST = 'blastoise-1-variant-1'
both('PAID_BUT_FAILED', {'OURS': REST}, 'OURS', 'rest', lambda r: [turn(r.use('OURS'), r.harmless('FOE'))],
     lambda r: [run('OURS'), pay('OURS', ctx=r.script.ctx), line(r'^\|-fail\|{OURS}'), req()],
     note='Rest at full HP pays its PP and fails; the boundary is the next request')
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
        reach = lambda r: [run('OURS'), pay('OURS', 'sleeptalk', ctx=r.script.ctx), line(r'^\|cant\|{OURS}\|nopp\|' + _canon(r.call) + '$'),
                           nopay('OURS', 'CALL'), NOREQ, faint('OURS')]
    else:
        reach = lambda r: [run('OURS'), pay('OURS', 'sleeptalk', ctx=r.script.ctx), used('OURS', 'CALL', 'sleeptalk'),
                           nopay('OURS', 'CALL'), NOREQ, faint('OURS')]
    both(name, {'OURS': TALK}, 'OURS', 'sleeptalk', steps, reach, call=call,
         note='asleep by setStatus before turn 1; a seed whose call is CALL; the foe\'s hit faints the 1 HP caller'
              + ('; every other slot at 0 PP' if zero else ''))
PURSUER = 'murkrow-2-variant-3'
both('PURSUIT_SWITCH', {'OURS': PURSUER}, 'OURS', 'pursuit',
     lambda r: [_dying_turn(r, p2_choice='switch 2')],
     lambda r: [line(r'^\|-activate\|{FOE}\|move: Pursuit'), pay('OURS', ctx=r.script.ctx), used('OURS', 'MOVE', 'pursuit'),
                line(r'^\|switch\|{FOE2}\|'), NOREQ, faint('OURS')],
     note='the foe was switching; our Pursuit intercepts it before the replacement enters')
ENC = 'raichu-1-variant-1'
add(Script('ENCORED', 'ENCORED', {'OURS': PLAIN, 'FOE': ENC}, 'OURS', A_PLAIN,
           lambda r: [turn(r.use('OURS'), r.use('FOE', 'encore'), p2={'stats': dict(SOFT, spe=1)}),
                      turn(r.use('OURS'), r.attack('FOE'), p1=DYING)],
           lambda r: [pay('OURS'), line(r'^\|-start\|{OURS}\|Encore'), req(locked='MOVE'), run('OURS'), pay('OURS'), NOREQ,
                      faint('OURS')], move_alts=PLAIN_ATTACKS))
DE = 'beedrill-2-variant-4'
both('INTERRUPT_RECOIL', {'OURS': DE}, 'OURS', 'doubleedge',
     lambda r: [turn(r.use('OURS'), r.harmless('FOE'), p1={'hp': 1})],
     lambda r: [run('OURS'), pay('OURS', ctx=r.script.ctx), line(r'^\|-damage\|{OURS}\|0 fnt\|\[from\] Recoil'), NOREQ, faint('OURS')])
ROUGH = 'sharpedo-2-variant-2'
add(Script('INTERRUPT_CONTACT', 'INTERRUPT_CONTACT', {'OURS': CONTACT, 'FOE': ROUGH}, 'OURS', 'brickbreak',
           lambda r: [turn(r.use('OURS'), r.harmless('FOE'), p1={'hp': 1})],
           lambda r: [run('OURS'), pay('OURS'), line(r'^\|-damage\|{OURS}\|0 fnt\|\[from\] ability: Rough Skin'), NOREQ,
                      faint('OURS')]))
both('INTERRUPT_RESIDUAL_POISON', {'OURS': PLAIN}, 'OURS', A_PLAIN, lambda r: [_dying_turn(r)],
     lambda r: [run('OURS'), pay('OURS', ctx=r.script.ctx), line(r'^\|-damage\|{OURS}\|0 fnt\|\[from\] psn'), NOREQ, faint('OURS')])
SAND = 'tyranitar-1-variant-1'
add(Script('INTERRUPT_RESIDUAL_WEATHER_PLAIN', 'INTERRUPT_RESIDUAL_WEATHER', {'OURS': PLAIN, 'FOE': SAND}, 'OURS', A_PLAIN,
           lambda r: [turn(r.use('OURS'), r.harmless('FOE'), p1={'hp': 1})],
           lambda r: [run('OURS'), pay('OURS', ctx='plain'), line(r'^\|-damage\|{OURS}\|0 fnt\|\[from\] Sandstorm'), NOREQ,
                      faint('OURS')], ctx='plain'))
add(Script('INTERRUPT_RESIDUAL_WEATHER_PRESSURE', 'INTERRUPT_RESIDUAL_WEATHER', {'OURS': PLAIN, 'FOE': SAND, 'FOE2': P_FOE},
           'OURS', A_PLAIN,
           lambda r: [turn(r.use('OURS'), 'switch 2', p1={'hp': 1})],
           lambda r: [line(r'^\|switch\|{FOE2}\|'), run('OURS'), pay('OURS', ctx='pressure'),
                      line(r'^\|-damage\|{OURS}\|0 fnt\|\[from\] Sandstorm'), NOREQ, faint('OURS')], ctx='pressure'))
both('OWN_TRANSFORM_ONCE', {'OURS': DITTO_ROW}, 'OURS', 'transform', lambda r: [_dying_turn(r)],
     lambda r: [run('OURS'), pay('OURS', ctx=r.script.ctx), xform('OURS', 'FOE'), NOREQ, faint('OURS')])
TRACER = 'gardevoir-1-variant-3'
add(Script('OWN_TRACE_THEN_FOE_TRANSFORM', 'OWN_TRACE_THEN_FOE_TRANSFORM', {'OURS': TRACER, 'FOE': P_FOE, 'FOE2': DITTO_ROW},
           'OURS', 'psychic',
           lambda r: [turn(r.use('OURS', 'calmmind'), 'switch 2'),
                      turn(r.use('OURS', 'calmmind'), r.use('FOE2', 'transform'), p2={'stats': dict(SOFT, spe=1)}),
                      turn(r.use('OURS'), 'move 1', p1=DYING)],
           lambda r: [ability('OURS', 'pressure'), line(r'^\|switch\|{FOE2}\|'), xform('FOE2', 'OURS'), req(), run('OURS'),
                      pay('OURS', ctx='pressure'), NOREQ, faint('OURS')]))
add(Script('OWN_TRANSFORM_DRAGGED_PRESSURE', 'OWN_TRANSFORM_DRAGGED', {'OURS': DITTO_ROW, 'OURS2': PLAIN2, 'FOE': P_FOE,
                                                                     'FOE2': PHAZER}, 'OURS', 'transform',
           lambda r: [turn(r.use('OURS'), r.harmless('FOE')), turn('move 1', 'switch 2'),
                      turn('move 1', r.use('FOE2', 'whirlwind'))],
           lambda r: [pay('OURS', ctx='pressure'), xform('OURS', 'FOE'), req(), line(r'^\|switch\|{FOE2}\|'), req(),
                      line(r'^\|drag\|p1a: '), req(restored='OURS')], ctx='pressure',
           note='the Pressure holder knows no phazing move; its replacement Whirlwinds our transformed Pokemon out'))
add(Script('OWN_TRANSFORM_DRAGGED_PLAIN', 'OWN_TRANSFORM_DRAGGED', {'OURS': DITTO_ROW, 'OURS2': PLAIN2, 'FOE': PHAZER},
           'OURS', 'transform',
           lambda r: [turn(r.use('OURS'), r.use('FOE', 'whirlwind'))],
           lambda r: [pay('OURS', ctx='plain'), xform('OURS', 'FOE'), line(r'^\|drag\|p1a: '), req(restored='OURS')], ctx='plain'))


# ---- Recorded effects of existing branches (fixed rows; each its own script).
def fixed(template, context, roles, move, steps, reach, **kw):
    add(Script(f'{template}_{context}', template, roles, 'OURS' if move else None, move, steps, reach, **kw))


fixed('INTERRUPT_RESIDUAL_POISON', 'BURN', {'OURS': PLAIN, 'FOE': PL_FOE}, A_PLAIN,
      lambda r: [turn(r.use('OURS'), r.harmless('FOE'), p1={'hp': 1, 'status': 'brn'})],
      lambda r: [pay('OURS'), line(r'^\|-damage\|{OURS}\|0 fnt\|\[from\] brn'), NOREQ, faint('OURS')])
LEECH = 'venusaur-1-variant-2'
fixed('INTERRUPT_RESIDUAL_POISON', 'LEECHSEED', {'OURS': PLAIN, 'FOE': LEECH}, A_PLAIN,
      lambda r: [turn(r.use('OURS'), r.use('FOE', 'leechseed'), p1={'hp': 1})],
      lambda r: [pay('OURS'), line(r'^\|-damage\|{OURS}\|0 fnt\|\[from\] Leech Seed'), NOREQ, faint('OURS')])
WRAP, BANDZARD = 'shuckle-1-variant-1', 'charizard-1-variant-2'
fixed('INTERRUPT_RESIDUAL_POISON', 'WRAP', {'OURS': BANDZARD, 'FOE': WRAP}, 'earthquake',
      lambda r: [turn(r.use('OURS'), r.use('FOE', 'wrap'), p1={'hp': 3})],
      lambda r: [pay('OURS'), line(r'^\|-damage\|{OURS}\|0 fnt\|.*Wrap'), NOREQ, faint('OURS')],
      note='3 HP, no Leftovers (a Choice Band row) and a foe with 1 Attack: Wrap\'s hit leaves us standing; its residual faints us')
PERISH = 'misdreavus-2-variant-8'
fixed('INTERRUPT_RESIDUAL_POISON', 'PERISHSONG', {'OURS': PLAIN, 'FOE': PERISH}, A_PLAIN,
      lambda r: [turn(r.use('OURS'), r.use('FOE', 'perishsong'))] + [turn(r.use('OURS'), r.use('FOE', 'meanlook')) for _ in range(3)],
      lambda r: [used('FOE', 'perishsong', None), req(), req(), req(), run('OURS'), pay('OURS'),
                 line(r'^\|-start\|{OURS}\|perish0'), NOREQ, faint('OURS')])
for context, ours, move in (('EXPLOSION', 'golem-2-variant-4', 'explosion'), ('SELFDESTRUCT', 'snorlax-1-variant-1', 'selfdestruct')):
    fixed('INTERRUPT_RECOIL', context, {'OURS': ours, 'FOE': P_FOE}, move,
          lambda r: [turn(r.use('OURS'), r.harmless('FOE'))],
          lambda r: [run('OURS'), pay('OURS'), NOREQ, faint('OURS')])
DBOND = 'gengar-1-variant-1'
fixed('INTERRUPT_RECOIL', 'DESTINYBOND', {'OURS': PLAIN, 'FOE': DBOND}, 'psychic',
      lambda r: [turn(r.use('OURS'), r.use('FOE', 'destinybond'), p1={'stats': SLOW}, p2={'hp': 1, 'stats': {'spe': 999}})],
      lambda r: [used('FOE', 'destinybond', None), run('OURS'), pay('OURS'), faint('FOE'), NOREQ, faint('OURS')])
fixed('FAILED_BEFORE_PAYMENT', 'FREEZE', {'OURS': PLAIN, 'FOE': P_FOE}, A_PLAIN,
      lambda r: [turn(r.use('OURS'), r.attack('FOE'), p1={'hp': 1, 'status': 'frz'})],
      lambda r: [line(r'^\|cant\|{OURS}\|frz'), nopay('OURS'), NOREQ, faint('OURS')])
FLINCHER = 'charizard-2-variant-5'
fixed('FAILED_BEFORE_PAYMENT', 'FLINCH', {'OURS': PLAIN2, 'FOE': FLINCHER}, 'earthquake',
      lambda r: [turn(r.use('OURS'), r.use('FOE', 'rockslide'), p1={'hp': 10, 'status': 'psn', 'stats': SLOW},
                      p2={'stats': dict(SOFT, spe=999)})],
      lambda r: [used('FOE', 'rockslide', None), line(r'^\|cant\|{OURS}\|flinch'), nopay('OURS'), NOREQ, faint('OURS')],
      note='Rock Slide (30% flinch) by a 1 Attack foe leaves us standing; poison faints us at the residual')
CONFUSER = 'venomoth-1-variant-2'
fixed('FAILED_BEFORE_PAYMENT', 'CONFUSION', {'OURS': PLAIN2, 'FOE': CONFUSER}, 'earthquake',
      lambda r: [turn(r.use('OURS'), r.use('FOE', 'signalbeam'), p1={'hp': 8, 'stats': SLOW}, p2={'stats': dict(SOFT, spe=999)})
                 for _ in range(8)],
      lambda r: [line(r'^\|-start\|{OURS}\|confusion'), nopay('OURS'), line(r'^\|-damage\|{OURS}\|0 fnt\|\[from\] confusion'),
                 NOREQ, faint('OURS')],
      note='Signal Beam (10% confusion) from a 1 Special Attack foe each turn, our HP set to 8 before each turn: once '
           'confused, a self-hit faints us before our move is used')
CHARM = 'clefable-1-variant-1'
fixed('FAILED_BEFORE_PAYMENT', 'ATTRACT', {'OURS': CONTACT, 'FOE': CHARM}, 'brickbreak',
      lambda r: [turn(r.use('OURS'), r.harmless('FOE')), turn(r.use('OURS'), r.attack('FOE'), p1={'hp': 1})],
      lambda r: [pay('OURS'), line(r'^\|-start\|{OURS}\|Attract'), req(), line(r'^\|cant\|{OURS}\|Attract'), nopay('OURS'),
                 NOREQ, faint('OURS')],
      genders={'OURS': 'M', 'FOE': 'F'}, note='infatuated by Cute Charm on our contact move, immobilised next turn')
TRUANT = 'slaking-1-variant-2'
fixed('FAILED_BEFORE_PAYMENT', 'TRUANT', {'OURS': TRUANT, 'FOE': PL_FOE}, 'earthquake',
      lambda r: [turn(r.use('OURS'), r.harmless('FOE')), turn(r.use('OURS'), r.harmless('FOE'), p1=DYING)],
      lambda r: [pay('OURS'), req(), line(r'^\|cant\|{OURS}\|ability: Truant'), nopay('OURS'), NOREQ, faint('OURS')])
FP = 'poliwrath-3-variant-18'
fixed('PAID_BUT_FAILED', 'FOCUSPUNCH', {'OURS': FP, 'FOE': PL_FOE}, 'focuspunch',
      lambda r: [turn(r.use('OURS'), r.attack('FOE'), p1={'hp': 10, 'status': 'psn'})],
      lambda r: [line(r'^\|cant\|{OURS}\|Focus Punch'), NOREQ, faint('OURS')],
      note='the foe\'s 1 Attack hit breaks focus; poison faints us at the residual')
BLOCKED = r'^\|-(immune|fail|activate|block|start)\|{FOE}'
for context, ours, move, foe in (
        ('IMMUNITY', 'blastoise-1-variant-2', 'toxic', 'snorlax-1-variant-1'),
        ('INSOMNIA', 'venusaur-1-variant-2', 'sleeppowder', 'hypno-1-variant-1'),
        ('LIMBER', 'clefable-1-variant-2', 'thunderwave', 'persian-2-variant-2'),
        ('SOUNDPROOF', 'blastoise-2-variant-4', 'roar', 'mrmime-1-variant-1'),
        ('STICKYHOLD', 'furret-2-variant-3', 'trick', 'muk-1-variant-2'),
        ('SUCTIONCUPS', 'blastoise-2-variant-4', 'roar', 'octillery-1-variant-1'),
        ('VITALSPIRIT', 'venusaur-1-variant-2', 'sleeppowder', 'primeape-1-variant-2'),
        ('WATERVEIL', 'ninetales-1-variant-3', 'willowisp', 'wailord-1-variant-2'),
        ('WONDERGUARD', 'blastoise-3-variant-13', 'surf', 'shedinja-1-variant-2'),
        ('VOLTABSORB', 'raichu-1-variant-1', 'thunderbolt', 'jolteon-1-variant-1'),
        ('WATERABSORB', 'blastoise-3-variant-13', 'surf', 'poliwrath-1-variant-1'),
        ('LEVITATE', 'venusaur-2-variant-5', 'earthquake', 'gengar-1-variant-2'),
        ('FLASHFIRE', 'ninetales-1-variant-4', 'fireblast', 'ninetales-1-variant-1')):
    def steps(r, move=move):
        foe_choice = r.use('FOE', 'thunderwave') if move == 'roar' and 'thunderwave' in r.row('FOE')['moves'] else None
        return [_dying_turn(r, p2_choice=foe_choice)]
    fixed('PAID_BUT_FAILED', context, {'OURS': ours, 'FOE': foe}, move, steps,
          lambda r: [run('OURS'), pay('OURS'), line(BLOCKED), NOREQ, faint('OURS')])
fixed('ENCORED', 'CHOICEBAND', {'OURS': BANDZARD, 'FOE': PL_FOE}, 'earthquake',
      lambda r: [turn(r.use('OURS'), r.harmless('FOE')), turn(r.use('OURS'), r.harmless('FOE'), p1=DYING)],
      lambda r: [pay('OURS'), req(locked='MOVE'), run('OURS'), pay('OURS'), NOREQ, faint('OURS')])
TRICKER = 'furret-2-variant-3'
fixed('ENCORED', 'TRICK', {'OURS': PLAIN, 'FOE': TRICKER}, A_PLAIN,
      lambda r: [turn(r.use('OURS'), r.use('FOE', 'trick'), p2={'stats': dict(SOFT, spe=1)}),
                 turn(r.use('OURS'), r.attack('FOE'), p1=DYING)],
      lambda r: [pay('OURS'), used('FOE', 'trick', None), req(), run('OURS'), pay('OURS'), NOREQ, faint('OURS')])
DRAINER, OOZE = 'parasect-1-variant-4', 'tentacruel-1-variant-2'
fixed('INTERRUPT_CONTACT', 'LIQUIDOOZE', {'OURS': DRAINER, 'FOE': OOZE}, 'gigadrain',
      lambda r: [turn(r.use('OURS'), r.harmless('FOE'), p1={'hp': 1})],
      lambda r: [run('OURS'), pay('OURS'), line(r'^\|-damage\|{OURS}\|0 fnt\|.*Liquid Ooze'), NOREQ, faint('OURS')])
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
