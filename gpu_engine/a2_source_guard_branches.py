"""The source guard's BRANCH TABLE: every semantic protocol branch the guard supports, its recorded template, the roles
it substitutes from the census, the precondition a census row must meet to fill a role, and its contexts.

A branch is played on the real simulator by its script (``gpu_engine.a2_source_guard_scripts``), with census variants
in its VARYING roles only; every other role keeps the script's pinned Pokemon. A variant must satisfy the role's
precondition: a variant that would change eligibility or reachability belongs to another branch, or to none (then its
token's signature cannot be SUPPORTED and the census refuses it).

Units and their keys: for each branch, each combination of varying-role variants that meets the preconditions, each
context, each recorded owner request (boundary), each reader, each own member and each of its real move slots:
``(variant, branch, context, boundary, reader, member, slot)``, with ``variant`` the '|'-joined census row ids of the
varying roles (``-`` when the branch has none). ``expected_keys`` derives the set from the census and this table alone.

Pure data and stdlib; frozen with the guard (its sha256 is bound in guard.json).
"""
from __future__ import annotations

from typing import Callable, Mapping, NamedTuple, Sequence

READERS = ('own_moves', 'wire')
SCHEMA = 'pokezero.a2.source_guard_branches.v1'


class Role(NamedTuple):
    role: str                         # the template role substituted (OURS, FOE, ...)
    precondition: str                 # a name in PRECONDITIONS
    slot_wise: bool = False           # one unit per qualifying slot of the variant (the slot's move fills MOVE)
    pick: str = ''                    # else: a SLOT_PRECONDITIONS name whose FIRST qualifying slot fills MOVE


class Branch(NamedTuple):
    name: str
    template: str                     # the template file name (without .json)
    varying: tuple                    # Roles filled from the census; () = the recorded Pokemon only
    contexts: tuple                   # context labels; each context is its own template (template + '_' + context)
    summary: str
    anchors: str                      # what the device-side parity anchors must cover (for the D cross-check)


# ------------------------------------------------------------------------------------------------ preconditions
# Each takes (row, census) and returns whether the census row may fill the role. ``row`` is one census row
# (species, display, index, variant_id, level, moves, ability, item, types, positive_contexts); slot-wise roles get
# (row, census, move) as well. Signature classes come from the census (labels), the decision from the allowlist.
def _sig(census, move):
    entry = census['tokens']['moves'].get(move) or {}
    return entry.get('signature') or {}


def _classes(census, move):
    return set(_sig(census, move).get('classes') or ())


def _own_use_shaped(census, move):
    """Our ordinary use of the move is one |move| line from us plus effect lines the readers do not act on for the
    user's own PP before the next request (a foe drag or a -start line; the template ends in our faint): a direct
    charge. Excluded: callers (Sleep Talk), Transform, charge/recharge/locked requests, dynamic targeting (Curse), and
    Hidden Power (its own branch, for its line name)."""
    c = _classes(census, move)
    return (move not in ('sleeptalk', 'transform', 'return', 'frustration') and not move.startswith('hiddenpower')
            and not (c & {'request:charge', 'request:recharge', 'request:locked', 'target:dynamic', 'ability:transfer',
                          'unresolved'}))


def _plain_move(census, move):
    c = _classes(census, move)
    return not (c & {'caller:useMove', 'exit:force', 'exit:self', 'exit:handler', 'ability:transfer', 'slots:copy',
                     'pp:handler', 'request:charge', 'request:recharge', 'request:locked', 'target:dynamic',
                     'unresolved', 'dynamic_calls'}) and not move.startswith('hiddenpower')


def _plain_pressure_target(census, move):
    return _plain_move(census, move) and 'pressure:target' in _classes(census, move)


PRECONDITIONS: Mapping[str, Callable] = {
    'any': lambda row, census: True,
    'holder': lambda row, census: row['ability'] == 'pressure',
    'nonholder': lambda row, census: row['ability'] != 'pressure',
    'transform_user_nonholder': lambda row, census: 'transform' in row['moves'] and row['ability'] != 'pressure',
    'transform_user_holder': lambda row, census: 'transform' in row['moves'] and row['ability'] == 'pressure',
    'transform_user': lambda row, census: 'transform' in row['moves'],
    'any_foe': lambda row, census: True,
    'tracer': lambda row, census: row['ability'] == 'trace',
    'holder_with_plain_pressure_move': lambda row, census: row['ability'] == 'pressure' and any(
        _plain_pressure_target(census, m) for m in row['moves']),
    'holder_with_phazing': lambda row, census: row['ability'] == 'pressure' and bool({'roar', 'whirlwind'} & set(row['moves'])),
    'phazer_nonacquirer': lambda row, census: bool({'roar', 'whirlwind'} & set(row['moves'])) and 'transform' not in row['moves'],
    'baton_passer': lambda row, census: 'batonpass' in row['moves'],
    'pursuer': lambda row, census: 'pursuit' in row['moves'],
    'sleep_talker': lambda row, census: 'sleeptalk' in row['moves'],
    'solar_beam': lambda row, census: 'solarbeam' in row['moves'],
    'hyper_beam': lambda row, census: 'hyperbeam' in row['moves'],
    'curse_ghost': lambda row, census: 'curse' in row['moves'] and 'Ghost' in (row.get('types') or ()),
    'curse_nonghost': lambda row, census: 'curse' in row['moves'] and 'Ghost' not in (row.get('types') or ()),
    'hidden_power': lambda row, census: any(m.startswith('hiddenpower') for m in row['moves']),
    'recoil_user': lambda row, census: bool({'doubleedge', 'volttackle'} & set(row['moves'])),
    'sleep_talker_with_call': lambda row, census: 'sleeptalk' in row['moves'],
    'rough_skin': lambda row, census: row['ability'] == 'roughskin',
    'encorer': lambda row, census: 'encore' in row['moves'],
    'sun_setter': lambda row, census: row['ability'] == 'drought' or 'sunnyday' in row['moves'],
}

def _talkable(census, m):
    flags = _sig(census, m).get('facts', {}).get('flags', {})
    return m != 'sleeptalk' and not flags.get('nosleeptalk') and not flags.get('charge')


def _foe_paid(row, census, m):
    """Whether the call's pressure targets include the foe: by the target class, except Curse, whose target depends
    on the user's typing (a Ghost's Curse targets the foe, any other user's retargets to itself)."""
    if 'target:dynamic' in _classes(census, m):
        return m == 'curse' and 'Ghost' in (row.get('types') or ())
    return 'pressure:target' in _classes(census, m) or 'pressure:mustpressure' in _classes(census, m)


# Slot-wise preconditions: (row, census, move) -> the slot's move may fill the branch.
SLOT_PRECONDITIONS: Mapping[str, Callable] = {
    'plain_pressure_target': lambda row, census, m: _plain_pressure_target(census, m),
    'cost_target': lambda row, census, m: _own_use_shaped(census, m) and 'pressure:target' in _classes(census, m),
    'cost_self': lambda row, census, m: _plain_move(census, m) and 'pressure:none(self)' in _classes(census, m),
    'cost_allyteam': lambda row, census, m: _plain_move(census, m) and 'pressure:none(allyTeam)' in _classes(census, m),
    'cost_mustpressure': lambda row, census, m: _plain_move(census, m) and 'pressure:mustpressure' in _classes(census, m),
    'cost_foeside': lambda row, census, m: _plain_move(census, m) and 'pressure:none(foeSide)' in _classes(census, m),
    'recoil_move': lambda row, census, m: m in ('doubleedge', 'volttackle'),
    'hidden_power_slot': lambda row, census, m: m.startswith('hiddenpower'),
    'return_slot': lambda row, census, m: m in ('return', 'frustration'),
    'talk_any_call': lambda row, census, m: _talkable(census, m),
    'talk_foe_call': lambda row, census, m: _talkable(census, m) and _foe_paid(row, census, m),
    'talk_nonfoe_call': lambda row, census, m: _talkable(census, m) and not _foe_paid(row, census, m),
}

P = ('pressure', 'plain')   # against a Pressure foe and against one without it
BRANCHES = (
    # ability uncertainty: every generated set as the foe
    Branch('PRESSURE_FOE_HOLDER', 'PRESSURE_FOE_HOLDER', (Role('FOE', 'holder'),), ('-',),
           'a foe holding Pressure (never shown in Gen 3); our move pays two', 'S-PP.effective own, foe holder'),
    Branch('PRESSURE_FOE_NONHOLDER', 'PRESSURE_FOE_NONHOLDER', (Role('FOE', 'nonholder'),), ('-',),
           'a foe without Pressure; our move pays one', 'S-PP.effective own'),
    # every plain generated move, by pressure class, of every set
    Branch('MOVE_COST_TARGET', 'MOVE_COST_TARGET', (Role('OURS', 'any', True),), P,
           "a move whose pressure targets include the foe", 'S-PP.effective own, Pressure foe'),
    Branch('MOVE_COST_SELF', 'MOVE_COST_SELF', (Role('OURS', 'any', True),), P,
           'a self-targeted move: never a Pressure charge', 'S-PP.effective own'),
    Branch('MOVE_COST_ALLYTEAM', 'MOVE_COST_ALLYTEAM', (Role('OURS', 'any', True),), P,
           'an ally-team move (Heal Bell, Aromatherapy): never a Pressure charge', 'S-PP.effective own'),
    Branch('MOVE_COST_MUSTPRESSURE', 'MOVE_COST_MUSTPRESSURE', (Role('OURS', 'any', True),), P,
           'a foe-side move flagged mustpressure (Spikes): pays Pressure', 'S-PP.effective own, Spikes into Pressure'),
    Branch('MOVE_COST_FOESIDE', 'MOVE_COST_FOESIDE', (Role('OURS', 'any', True),), P,
           'a foe-side move without mustpressure: no Pressure charge', 'S-PP.effective own'),
    Branch('MOVE_COST_HIDDENPOWER', 'MOVE_COST_HIDDENPOWER', (Role('OURS', 'hidden_power', True),), P,
           "Hidden Power: the move line says 'Hidden Power', the request id is 'hiddenpower'", 'S-PP.effective own, Hidden Power'),
    Branch('MOVE_COST_RETURN', 'MOVE_COST_RETURN', (Role('OURS', 'any', True),), P,
           "Return/Frustration: request rows label it with its resolved power (e.g. 'return102')", 'S-PP.effective own, Return'),
    Branch('CURSE_GHOST', 'CURSE_GHOST', (Role('OURS', 'curse_ghost'),), P,
           'Curse used by a Ghost targets the foe (pays Pressure)', 'S-PP.effective own, Ghost Curse'),
    Branch('CURSE_NONGHOST', 'CURSE_NONGHOST', (Role('OURS', 'curse_nonghost'),), P,
           'Curse used by a non-Ghost retargets to the user (no Pressure)', 'S-PP.effective own, non-Ghost Curse'),
    # acquisition and loss
    Branch('ACQUIRED_PRESSURE_GAIN_TRANSFORM', 'ACQUIRED_PRESSURE_GAIN_TRANSFORM',
           (Role('FOE', 'transform_user_nonholder'), Role('OURS', 'holder_with_plain_pressure_move', pick='plain_pressure_target')), ('-',),
           'a foe Transforms into our Pressure holder (silent), we attack it and faint before the next request',
           'S-PP.effective own after a foe Transform, fainted member'),
    Branch('ACQUIRED_PRESSURE_LOSS_TRANSFORM', 'ACQUIRED_PRESSURE_LOSS_TRANSFORM',
           (Role('FOE', 'transform_user_holder'),), ('-',),
           'a Pressure holder Transforms away its Pressure', 'S-PP.effective own'),
    Branch('OWN_TRANSFORM_RECOPY', 'OWN_TRANSFORM_RECOPY', (Role('OURS', 'transform_user'), Role('FOE', 'transform_user')), ('-',),
           'our transformed Pokemon uses its copied Transform again (on a foe Transform user), then faints',
           'S-PP.effective own, repeated Transform and reversion'),
    Branch('ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT', 'ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT',
           (Role('FOE', 'transform_user_nonholder'), Role('OURS', 'holder_with_plain_pressure_move', slot_wise=True)), ('-',),
           'a foe Transforms into our Pressure holder and, in the same turn, our charged move pays against the copied '
           'Pressure and we faint before any request', 'S-PP.effective own, same-turn acquisition, fainted member'),
    Branch('OWN_TRANSFORM_RECOPY_RESTORE', 'OWN_TRANSFORM_RECOPY_RESTORE',
           (Role('OURS', 'transform_user'), Role('FOE', 'transform_user')), ('-',),
           'our transformed Pokemon re-copies with its copied Transform, then switches out (reverting) and its real '
           'ledger is observed from the bench', 'S-PP.effective own, repeated Transform and restoration'),
    Branch('OWN_TRANSFORM_ONCE', 'OWN_TRANSFORM_ONCE', (Role('OURS', 'transform_user'),), P,
           'our Transform user Transforms once into the foe (paying Pressure into a holder), then faints',
           'S-PP.effective own, Transform once'),
    Branch('OWN_TRANSFORM_DRAGGED', 'OWN_TRANSFORM_DRAGGED', (Role('OURS', 'transform_user'),), P,
           'our transformed Pokemon is dragged out (base PP restored at switch-out) and checked on the bench',
           'S-PP.effective own, transformed then dragged'),
    Branch('OWN_TRACE_THEN_FOE_TRANSFORM', 'OWN_TRACE_THEN_FOE_TRANSFORM',
           (Role('FOE2', 'transform_user_nonholder'),), ('-',),
           'our tracer copies a foe Pressure (announced); a foe Transform user then copies it from us silently; '
           'our next attack pays two, and we faint', 'S-PP.effective own, Trace then Transform'),
    Branch('TRACE_PRESSURE', 'TRACE_PRESSURE', (Role('FOE', 'tracer'), Role('OURS', 'holder_with_plain_pressure_move', pick='plain_pressure_target')), ('-',),
           'a foe Trace holder copies our Pressure (announced before turn 1)', 'S-PP.effective own after Trace'),
    Branch('ACQUISITION_RESET', 'ACQUISITION_RESET', (Role('FOE', 'transform_user_nonholder'),), ('-',),
           'a foe that acquired Pressure switches out and back: Pressure gone', 'S-PP.effective own'),
    Branch('PRESSURE_ACROSS_OWNER_SWAP', 'PRESSURE_ACROSS_OWNER_SWAP', (Role('FOE', 'transform_user_nonholder'),), ('-',),
           'after a foe acquires Pressure we switch; the foe keeps it against our next Pokemon', 'S-PP.effective own'),
    Branch('ACQUIRED_PRESSURE_FORCED_EXIT', 'ACQUIRED_PRESSURE_FORCED_EXIT',
           (Role('FOE', 'transform_user_nonholder'), Role('OURS', 'holder_with_phazing')), ('-',),
           'a Transformed foe drags our holder out with the copied phazing move', 'S-PP.effective own, benched'),
    # request shapes and interruptions
    Branch('SOLARBEAM_CHARGE', 'SOLARBEAM_CHARGE', (Role('OURS', 'solar_beam'),), P,
           'Solar Beam charge turn, locked request without PP, continuation, faint', 'S-PP.effective own, Solar Beam'),
    Branch('SOLARBEAM_CHARGE_INTERRUPTED', 'SOLARBEAM_CHARGE_INTERRUPTED', (Role('OURS', 'solar_beam'),), P,
           'Solar Beam charges and our Pokemon faints before the continuation', 'S-PP.effective own'),
    Branch('SOLARBEAM_SUN', 'SOLARBEAM_SUN', (Role('OURS', 'solar_beam'),), P,
           'Solar Beam in sun: no charge turn', 'S-PP.effective own'),
    Branch('HYPERBEAM_RECHARGE', 'HYPERBEAM_RECHARGE', (Role('OURS', 'hyper_beam'),), P,
           'Hyper Beam, recharge request, cant recharge, faint', 'S-PP.effective own, Hyper Beam'),
    Branch('SELF_EXIT_BATONPASS', 'SELF_EXIT_BATONPASS', (Role('OURS', 'baton_passer'),), P,
           'Baton Pass and the replacement (real row reorder)', 'S-PP.effective own, benched passer'),
    Branch('DRAG_ORDINARY', 'DRAG_ORDINARY', (Role('FOE', 'phazer_nonacquirer'),), ('-',),
           'an ordinary Roar/Whirlwind drags our attacker out (real row reorder)', 'S-PP.effective own, benched'),
    Branch('REENTRY', 'REENTRY', (), P, 'our Pokemon switches out and back in across requests', 'S-PP.effective own'),
    Branch('FORCE_SWITCH', 'FORCE_SWITCH', (), ('-',), 'our faint and the forced replacement request', 'S-PP.effective own'),
    Branch('WAIT', 'WAIT', (), ('-',), 'a WAIT request while the foe replaces a fainted Pokemon', 'S-PP.effective own'),
    Branch('STRUGGLE', 'STRUGGLE', (), P, 'no move with PP: Struggle, which pays nothing', 'S-PP.effective own, Struggle'),
    Branch('FAILED_BEFORE_PAYMENT', 'FAILED_BEFORE_PAYMENT', (), P,
           'our move is stopped before PP is paid (full paralysis / sleep)', 'S-PP.effective own'),
    Branch('PAID_BUT_FAILED', 'PAID_BUT_FAILED', (), P, 'our move pays PP and then fails or misses', 'S-PP.effective own'),
    Branch('CALLER_SLEEPTALK_FOE_CALL', 'CALLER_SLEEPTALK_FOE_CALL', (Role('OURS', 'sleep_talker', True),), P,
           'Sleep Talk calls a foe-targeted move: the caller pays (plus Pressure); the call pays nothing', 'S-PP.effective own, Sleep Talk'),
    Branch('CALLER_SLEEPTALK_NONFOE_CALL', 'CALLER_SLEEPTALK_NONFOE_CALL', (Role('OURS', 'sleep_talker', True),), P,
           'Sleep Talk calls a self or status move', 'S-PP.effective own, Sleep Talk'),
    Branch('CALLER_SLEEPTALK_ZERO_PP', 'CALLER_SLEEPTALK_ZERO_PP', (Role('OURS', 'sleep_talker', True),), P,
           'Sleep Talk picks a move with no PP (cant nopp)', 'S-PP.effective own'),
    Branch('PURSUIT_SWITCH', 'PURSUIT_SWITCH', (Role('OURS', 'pursuer'),), P,
           'our Pursuit hits a switching foe ([from] Pursuit), faint before the next request', 'S-PP.effective own, Pursuit'),
    Branch('ENCORED', 'ENCORED', (Role('FOE', 'encorer'),), ('-',), 'our Pokemon is encored, then faints', 'S-PP.effective own'),
    Branch('INTERRUPT_RECOIL', 'INTERRUPT_RECOIL', (Role('OURS', 'recoil_user', True),), P,
           'our recoil move KOs us after paying', 'S-PP.effective own, fainted'),
    Branch('INTERRUPT_CONTACT', 'INTERRUPT_CONTACT', (Role('FOE', 'rough_skin'),), ('-',),
           'Rough Skin KOs our attacker after paying', 'S-PP.effective own, fainted'),
    Branch('INTERRUPT_RESIDUAL_POISON', 'INTERRUPT_RESIDUAL_POISON', (), P, 'poison KOs us at end of turn', 'S-PP.effective own'),
    Branch('INTERRUPT_RESIDUAL_WEATHER', 'INTERRUPT_RESIDUAL_WEATHER', (), P, 'sandstorm KOs us at end of turn', 'S-PP.effective own'),
)
_EQUIVALENCE = {
    'INTERRUPT_RESIDUAL_POISON': ('burn', 'leechseed', 'wrap', 'perishsong'),
    'INTERRUPT_RECOIL': ('explosion', 'selfdestruct', 'destinybond'),
    'FAILED_BEFORE_PAYMENT': ('freeze', 'flinch', 'confusion', 'attract', 'truant'),
    'PAID_BUT_FAILED': ('focuspunch', 'voltabsorb', 'waterabsorb', 'levitate', 'flashfire', 'immunity', 'insomnia',
                        'limber', 'magmaarmor', 'oblivious', 'owntempo', 'soundproof', 'stickyhold', 'sturdy',
                        'suctioncups', 'vitalspirit', 'waterveil', 'wonderguard'),
    'ENCORED': ('choiceband', 'trick'),
    'STRUGGLE': ('choiceband',),
    'INTERRUPT_CONTACT': ('liquidooze',),
}
# Each reader-equivalence row is recorded: a fixed branch (the recorded Pokemon, no substitution) per effect, whose
# template is <TEMPLATE>_<EFFECT>. No effect is supported by argument alone.
BRANCHES = BRANCHES + tuple(
    Branch(f'{name}/{effect.upper()}', name, (), (effect,), f'{name}, recorded with {effect}', 'S-PP.effective own')
    for name, effects in _EQUIVALENCE.items() for effect in effects)
BY_NAME = {b.name: b for b in BRANCHES}


def _rows(census, group, token):
    return ((census['tokens'].get(group) or {}).get(token) or {}).get('rows', 0)


# A fixed branch whose effect needs census support beyond its own recorded Pokemon: it is required only when the census
# generates both the ability and a move it can make fail after payment. Absent otherwise (census-proved, no unit).
CONFUSING_STATUS = ('confuseray', 'swagger', 'supersonic', 'teeterdance', 'flatter', 'sweetkiss')
OHKO = ('fissure', 'sheercold', 'horndrill', 'guillotine')
REQUIRES = {
    # Oblivious blocks only Attract in Gen 3.
    'PAID_BUT_FAILED/OBLIVIOUS': lambda c: _rows(c, 'abilities', 'oblivious') > 0 and _rows(c, 'moves', 'attract') > 0,
    # Own Tempo makes only a confusing STATUS move fail; a damaging move's confusion secondary is blocked while the move
    # hits (no failure).
    'PAID_BUT_FAILED/OWNTEMPO': lambda c: _rows(c, 'abilities', 'owntempo') > 0 and any(_rows(c, 'moves', m) for m in CONFUSING_STATUS),
    # Gen 3 Sturdy blocks only OHKO moves.
    'PAID_BUT_FAILED/STURDY': lambda c: _rows(c, 'abilities', 'sturdy') > 0 and any(_rows(c, 'moves', m) for m in OHKO),
    # Magma Armor blocks only freezing, which no Gen 3 move inflicts as its sole effect: the move always hits.
    'PAID_BUT_FAILED/MAGMAARMOR': lambda c: _rows(c, 'abilities', 'magmaarmor') > 0 and bool(_closure_blocked((), 'magmaarmor', BLOCKS['magmaarmor'])(c)),
}
REQUIRES['PAID_BUT_FAILED/OBLIVIOUS'] = lambda c: _rows(c, 'abilities', 'oblivious') > 0 and bool(ABSENCE_CLOSURE['PAID_BUT_FAILED/OBLIVIOUS'](c))
REQUIRES['PAID_BUT_FAILED/OWNTEMPO'] = lambda c: _rows(c, 'abilities', 'owntempo') > 0 and bool(ABSENCE_CLOSURE['PAID_BUT_FAILED/OWNTEMPO'](c))
REQUIRES['PAID_BUT_FAILED/STURDY'] = lambda c: _rows(c, 'abilities', 'sturdy') > 0 and bool(ABSENCE_CLOSURE['PAID_BUT_FAILED/STURDY'](c))


# ABSENCE CLOSURE: a census-absent branch is absent only if no acquisition or change route reaches it either. Each
# predicate returns the routes that WOULD reach the branch in this census (empty = closed). A non-empty result on a
# branch with no fillers refuses by name (REFUSE_ABSENT_BRANCH_REACHABLE_<branch>).
RANDOM_CALLERS = ('metronome', 'mirrormove', 'assist', 'naturepower', 'magiccoat', 'snatch')
TRANSFER_MOVES = ('roleplay', 'skillswap')


def _carriers(census, pred):
    return sorted({row_id(r) for r in census['rows'] if pred(r)})


def _reachable_moves(census):
    """Every move any Pokemon can use: its own set, Sleep Talk's calls (its own set), Transform's copies (any set's
    moves); refused routes (random callers, Mimic, Sketch) are listed separately by the closures that need them."""
    return {m for r in census['rows'] for m in r['moves']}


def _primary_blocked(inventory_entry, blocked) -> bool:
    """Whether a move's PRIMARY effect is one the ability blocks (the whole move fails after payment)."""
    primary = (inventory_entry or {}).get('primary') or {}
    return any(blocked(k, v) for k, v in primary.items())


def _closure_blocked(moves, ability, blocked=None):
    """Routes to a paid-but-failed move against ``ability``: a reachable move whose PRIMARY effect the ability blocks
    (from the census inventory when present, else the named list), or any caller that could reach one. Moves whose
    blocked effect is only a SECONDARY are not routes (the move hits); blocked_secondaries lists them."""
    def closure(census):
        routes = []
        reach = _reachable_moves(census)
        inventory = census.get('inventory')
        if inventory is not None and blocked is not None:
            hits = sorted(m for m in reach if _primary_blocked(inventory.get(m), blocked))
        else:
            hits = sorted(reach & set(moves))
        if hits:
            routes.append(f'a move the ability makes fail is generated: {hits}')
        for caller in RANDOM_CALLERS + ('mimic', 'sketch'):
            if _rows(census, 'moves', caller):
                routes.append(f'{caller} can reach a blocked move')
        return routes
    return closure


def blocked_secondaries(census, blocked) -> list:
    """Reachable moves whose blocked effect is only a secondary: the move pays and hits; only the secondary is stopped."""
    inventory = census.get('inventory') or {}
    return sorted(m for m in _reachable_moves(census)
                  if any(blocked(k, v) for sec in (inventory.get(m) or {}).get('secondaries', []) for k, v in sec.items()))


BLOCKS = {
    'oblivious': lambda k, v: k == 'volatileStatus' and v == 'attract',
    'owntempo': lambda k, v: k == 'volatileStatus' and v == 'confusion',
    'sturdy': lambda k, v: k == 'ohko' and bool(v),
    'magmaarmor': lambda k, v: k == 'status' and v == 'frz',
}


def _foeside_routes(census):
    """From the census inventory: a reachable foe-side move WITHOUT the mustpressure flag (it would pay no Pressure:
    the MOVE_COST_FOESIDE class)."""
    inventory = census.get('inventory')
    if inventory is None:
        return []
    hits = sorted(m for m in _reachable_moves(census) if (inventory.get(m) or {}).get('target') == 'foeSide'
                  and 'mustpressure' not in (inventory.get(m) or {}).get('flags', []))
    return [f'a foe-side move without mustpressure is generated: {hits}'] if hits else []


ABSENCE_CLOSURE = {
    'PAID_BUT_FAILED/OBLIVIOUS': _closure_blocked(('attract',), 'oblivious', BLOCKS['oblivious']),
    'PAID_BUT_FAILED/OWNTEMPO': _closure_blocked(CONFUSING_STATUS, 'owntempo', BLOCKS['owntempo']),
    'PAID_BUT_FAILED/STURDY': _closure_blocked(OHKO, 'sturdy', BLOCKS['sturdy']),
    'PAID_BUT_FAILED/MAGMAARMOR': _closure_blocked((), 'magmaarmor', BLOCKS['magmaarmor']),
    'CURSE_GHOST': lambda census: (
        [f'a Curse carrier with Color Change: {x}' for x in _carriers(census, lambda r: 'curse' in r['moves'] and r['ability'] == 'colorchange')]
        + [f'a Curse carrier with Conversion: {x}' for x in _carriers(census, lambda r: 'curse' in r['moves'] and {'conversion', 'conversion2'} & set(r['moves']))]
        + [f'a Transform user can copy a Ghost with Curse: {x}' for x in _carriers(census, lambda r: 'curse' in r['moves'] and 'Ghost' in (r.get('types') or ()))]
        + [f'{c} can call Curse' for c in RANDOM_CALLERS if _rows(census, 'moves', c)]),
    'ACQUIRED_PRESSURE_LOSS_TRANSFORM': lambda census: (
        [f'a Pressure holder can shed it: {x}' for x in _carriers(census, lambda r: r['ability'] == 'pressure'
                                                                 and set(r['moves']) & ({'transform'} | set(TRANSFER_MOVES)))]),
    'ACQUIRED_PRESSURE_FORCED_EXIT': lambda census: (
        [f'Transform copies a holder phazing move: {x}' for x in _carriers(census, lambda r: r['ability'] == 'pressure' and {'roar', 'whirlwind'} & set(r['moves']))]
        if _rows(census, 'moves', 'transform') else [])
        + [f'a tracer drags with its own move: {x}' for x in _carriers(census, lambda r: r['ability'] == 'trace' and {'roar', 'whirlwind'} & set(r['moves']))]
        + [f'{m} transfers Pressure' for m in TRANSFER_MOVES if _rows(census, 'moves', m)],
    'MOVE_COST_FOESIDE': _foeside_routes,
}
# Effects with no branch at all, absent by the census and closed the same way (they refuse if a source generates them).
ABSENT_EFFECTS = {
    'MIMIC_COPIED_SLOT': lambda census: ([f'mimic is generated ({_rows(census, "moves", "mimic")} rows)'] if _rows(census, 'moves', 'mimic') else [])
                                        + [f'{c} can call Mimic' for c in RANDOM_CALLERS if _rows(census, 'moves', c)],
    # Infatuation source Baton Pass (registered absent): the infatuation source must be a Cute Charm
    # holder (Attract the move is absent) that can use Baton Pass: a Cute Charm row with Baton Pass, or a Trace holder
    # (which can copy Cute Charm) with Baton Pass. Transform takes a set's ability and moves together, so it adds nothing
    # beyond the rows themselves.
    'ATTRACT_SOURCE_BATON_PASS': lambda census: (
        [f'a Cute Charm holder carries Baton Pass: {x}' for x in _carriers(census, lambda r: r['ability'] == 'cutecharm' and 'batonpass' in r['moves'])]
        + [f'a Trace holder (copies Cute Charm) carries Baton Pass: {x}' for x in _carriers(census, lambda r: r['ability'] == 'trace' and 'batonpass' in r['moves'])]
        + [f'Attract is generated ({_rows(census, "moves", "attract")} rows)' for _ in [0] if _rows(census, 'moves', 'attract')]
        + [f'{c} can call Baton Pass or Attract' for c in RANDOM_CALLERS if _rows(census, 'moves', c)]),
    'ATTRACT_MOVE': lambda census: ([f'attract is generated ({_rows(census, "moves", "attract")} rows)'] if _rows(census, 'moves', 'attract') else [])
                                   + [f'{c} can call Attract' for c in RANDOM_CALLERS if _rows(census, 'moves', c)],
    # A Grudge source (registered absent): Grudge carried by any row, whatever its weight, or a random caller that can
    # call it. Sleep Talk and Transform reach Grudge only through a set that carries it.
    'GRUDGE_SOURCE': lambda census: ([f'grudge is generated ({_rows(census, "moves", "grudge")} rows)'] if _rows(census, 'moves', 'grudge') else [])
                                    + [f'{c} can call Grudge' for c in RANDOM_CALLERS if _rows(census, 'moves', c)],
}


def absent_inventory(census) -> dict:
    """The absent-key inventory of this census: every branch the census makes unreachable (with its contexts) and every
    branchless effect whose closure is closed, each with its census evidence. The guard compares it EXACTLY with the
    registered inventory: a registered absent key that becomes required refuses by name, as does an unregistered one."""
    out = {}
    for branch in BRANCHES:
        if required(branch, census):
            continue
        evidence = {'fillers': 0, 'contexts': list(branch.contexts)}
        name = branch.name.split('/')[-1].lower()
        if name in BLOCKS:
            evidence.update(ability_rows=_rows(census, 'abilities', name),
                            blocked_primary_moves=[], blocked_secondary_only=blocked_secondaries(census, BLOCKS[name]))
        if branch.name == 'MOVE_COST_FOESIDE':
            inventory = census.get('inventory') or {}
            evidence['foe_side_moves'] = sorted((m, 'mustpressure' in (inventory.get(m) or {}).get('flags', []))
                                                for m in _reachable_moves(census)
                                                if (inventory.get(m) or {}).get('target') == 'foeSide')
        out[branch.name] = evidence
    for name, closure in ABSENT_EFFECTS.items():
        if not closure(census):
            if name == 'ATTRACT_SOURCE_BATON_PASS':
                out[name] = {'cutecharm_rows': _rows(census, 'abilities', 'cutecharm'),
                             'trace_rows': _rows(census, 'abilities', 'trace'), 'batonpass_rows': _rows(census, 'moves', 'batonpass'),
                             'cutecharm_with_batonpass': 0, 'trace_with_batonpass': 0}
            else:
                out[name] = {'move_rows': _rows(census, 'moves', name.split('_')[0].lower())}
    return out


def absence_findings(census) -> dict:
    """{name: routes} for every census-absent branch or effect whose closure is NOT closed in this census."""
    out = {}
    for branch in BRANCHES:
        if branch.name in ABSENCE_CLOSURE and not required(branch, census):
            routes = ABSENCE_CLOSURE[branch.name](census)
            if routes:
                out[branch.name] = routes
    for name, closure in ABSENT_EFFECTS.items():
        routes = closure(census)
        if routes:
            out[name] = routes
    return out


def required(branch: Branch, census) -> bool:
    """Whether the census makes a branch reachable: any filler for a varying branch; for a fixed branch, its REQUIRES
    predicate where it has one, else always."""
    if branch.varying:
        return bool(fillers(branch, census))
    rule = REQUIRES.get(branch.name)
    return True if rule is None else bool(rule(census))

# The slot-wise branches: which slot precondition picks a slot's move (MOVE role) for a slot-wise varying role.
SLOT_RULE = {
    'MOVE_COST_TARGET': 'cost_target', 'MOVE_COST_SELF': 'cost_self', 'MOVE_COST_ALLYTEAM': 'cost_allyteam',
    'MOVE_COST_MUSTPRESSURE': 'cost_mustpressure', 'MOVE_COST_FOESIDE': 'cost_foeside',
    'ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT': 'plain_pressure_target',
    'CALLER_SLEEPTALK_FOE_CALL': 'talk_foe_call', 'CALLER_SLEEPTALK_NONFOE_CALL': 'talk_nonfoe_call',
    'CALLER_SLEEPTALK_ZERO_PP': 'talk_any_call', 'INTERRUPT_RECOIL': 'recoil_move',
    'MOVE_COST_HIDDENPOWER': 'hidden_power_slot', 'MOVE_COST_RETURN': 'return_slot',
}


# Where each branch's PP consequence lands, for the device-side anchor check: the own role whose slot changes, and the
# move when the branch fixes it (None: the template's recorded move, or the substituted slot's move for slot-wise roles).
AFFECTED_ROLE: Mapping[str, str] = {
    'PRESSURE_ACROSS_OWNER_SWAP': 'OURS2',
}


def affected_role(branch_name: str) -> str:
    """The own battle role whose real slot carries the branch's PP consequence (never hardcoded to OURS)."""
    return AFFECTED_ROLE.get(branch_name, 'OURS')


CONSEQUENCE = {
    'SOLARBEAM_CHARGE': 'solarbeam', 'SOLARBEAM_CHARGE_INTERRUPTED': 'solarbeam', 'SOLARBEAM_SUN': 'solarbeam',
    'HYPERBEAM_RECHARGE': 'hyperbeam', 'SELF_EXIT_BATONPASS': 'batonpass', 'PURSUIT_SWITCH': 'pursuit',
    'CALLER_SLEEPTALK_FOE_CALL': 'sleeptalk', 'CALLER_SLEEPTALK_NONFOE_CALL': 'sleeptalk',
    'CALLER_SLEEPTALK_ZERO_PP': 'sleeptalk', 'CURSE_GHOST': 'curse', 'CURSE_NONGHOST': 'curse',
    'OWN_TRANSFORM_RECOPY': 'transform', 'OWN_TRANSFORM_RECOPY_RESTORE': 'transform',
    'OWN_TRANSFORM_ONCE': 'transform', 'OWN_TRANSFORM_DRAGGED': 'transform',
    'INTERRUPT_RECOIL/EXPLOSION': 'explosion', 'INTERRUPT_RECOIL/SELFDESTRUCT': 'selfdestruct',
    'PAID_BUT_FAILED/FOCUSPUNCH': 'focuspunch',
    'STRUGGLE': None, 'STRUGGLE/CHOICEBAND': None,
}

# Explicit restoration / interruption category per registered branch family (no generic fallback).
BRANCH_CATEGORY: Mapping[str, str] = {
    'PRESSURE_FOE_HOLDER': 'faint_interruption',
    'PRESSURE_FOE_NONHOLDER': 'faint_interruption',
    'MOVE_COST_TARGET': 'faint_interruption',
    'MOVE_COST_SELF': 'faint_interruption',
    'MOVE_COST_ALLYTEAM': 'faint_interruption',
    'MOVE_COST_MUSTPRESSURE': 'faint_interruption',
    'MOVE_COST_FOESIDE': 'faint_interruption',
    'MOVE_COST_HIDDENPOWER': 'faint_interruption',
    'MOVE_COST_RETURN': 'faint_interruption',
    'CURSE_GHOST': 'faint_interruption',
    'CURSE_NONGHOST': 'faint_interruption',
    'ACQUIRED_PRESSURE_GAIN_TRANSFORM': 'faint_interruption',
    'ACQUIRED_PRESSURE_LOSS_TRANSFORM': 'faint_interruption',
    'ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT': 'same_turn_acquisition_interruption',
    'OWN_TRANSFORM_ONCE': 'transform_copied_slot_faint',
    'OWN_TRANSFORM_RECOPY': 'transform_copied_slot_faint',
    'OWN_TRANSFORM_RECOPY_RESTORE': 'transform_restoration_switch',
    'OWN_TRANSFORM_DRAGGED': 'transform_restoration_drag',
    'OWN_TRACE_THEN_FOE_TRANSFORM': 'faint_interruption',
    'TRACE_PRESSURE': 'faint_interruption',
    'ACQUISITION_RESET': 'faint_interruption',
    'PRESSURE_ACROSS_OWNER_SWAP': 'faint_interruption',
    'ACQUIRED_PRESSURE_FORCED_EXIT': 'forced_exit_bench_preservation',
    'SOLARBEAM_CHARGE': 'charge_continuation_interruption',
    'SOLARBEAM_CHARGE_INTERRUPTED': 'charge_continuation_interruption',
    'SOLARBEAM_SUN': 'faint_interruption',
    'HYPERBEAM_RECHARGE': 'recharge_continuation_interruption',
    'SELF_EXIT_BATONPASS': 'self_exit_bench_preservation',
    'DRAG_ORDINARY': 'forced_exit_bench_preservation',
    'REENTRY': 'reentry_preservation',
    'FORCE_SWITCH': 'force_switch_replacement',
    'WAIT': 'wait_request_transition',
    'STRUGGLE': 'struggle_exhaustion_interruption',
    'FAILED_BEFORE_PAYMENT': 'failed_before_payment_interruption',
    'PAID_BUT_FAILED': 'paid_but_failed_post_payment',
    'CALLER_SLEEPTALK_FOE_CALL': 'faint_interruption',
    'CALLER_SLEEPTALK_NONFOE_CALL': 'faint_interruption',
    'CALLER_SLEEPTALK_ZERO_PP': 'faint_interruption',
    'PURSUIT_SWITCH': 'faint_interruption',
    'ENCORED': 'locked_move_interruption',
    'INTERRUPT_RECOIL': 'self_ko_recoil_interruption',
    'INTERRUPT_CONTACT': 'contact_drain_interruption',
    'INTERRUPT_RESIDUAL_POISON': 'residual_end_of_turn_interruption',
    'INTERRUPT_RESIDUAL_WEATHER': 'residual_end_of_turn_interruption',
}

BRANCH_SLOT_KIND: Mapping[str, str] = {
    'PRESSURE_FOE_HOLDER': 'real_slot_base_plus_pressure',
    'PRESSURE_FOE_NONHOLDER': 'real_slot_base_only',
    'MOVE_COST_TARGET': 'real_slot_context_pressure',
    'MOVE_COST_SELF': 'real_slot_base_only',
    'MOVE_COST_ALLYTEAM': 'real_slot_base_only',
    'MOVE_COST_MUSTPRESSURE': 'real_slot_context_pressure',
    'MOVE_COST_FOESIDE': 'real_slot_base_only',
    'MOVE_COST_HIDDENPOWER': 'real_slot_typed_hiddenpower_context_pressure',
    'MOVE_COST_RETURN': 'real_slot_canonical_power_suffix_context_pressure',
    'CURSE_GHOST': 'real_slot_context_pressure',
    'CURSE_NONGHOST': 'real_slot_base_only',
    'ACQUIRED_PRESSURE_GAIN_TRANSFORM': 'real_slot_acquired_pressure',
    'ACQUIRED_PRESSURE_LOSS_TRANSFORM': 'real_slot_base_only',
    'ACQUIRED_PRESSURE_SAME_TURN_INTERRUPT': 'real_slot_same_turn_acquired_pressure',
    'OWN_TRANSFORM_ONCE': 'real_slot_transform_context_pressure',
    'OWN_TRANSFORM_RECOPY': 'real_slot_once_then_copied_slot_only',
    'OWN_TRANSFORM_RECOPY_RESTORE': 'real_slot_once_copied_only_restored_on_switch',
    'OWN_TRANSFORM_DRAGGED': 'real_slot_transform_restored_on_drag',
    'OWN_TRACE_THEN_FOE_TRANSFORM': 'real_slot_acquired_pressure',
    'TRACE_PRESSURE': 'real_slot_traced_pressure',
    'ACQUISITION_RESET': 'real_slot_base_only',
    'PRESSURE_ACROSS_OWNER_SWAP': 'real_slot_acquired_pressure_after_owner_swap',
    'ACQUIRED_PRESSURE_FORCED_EXIT': 'real_slot_preserved_on_forced_exit',
    'SOLARBEAM_CHARGE': 'real_slot_charge_pays_continuation_zero',
    'SOLARBEAM_CHARGE_INTERRUPTED': 'real_slot_charge_pays_before_faint',
    'SOLARBEAM_SUN': 'real_slot_context_pressure_no_charge',
    'HYPERBEAM_RECHARGE': 'real_slot_use_pays_recharge_zero',
    'SELF_EXIT_BATONPASS': 'real_slot_base_preserved_on_self_exit',
    'DRAG_ORDINARY': 'real_slot_base_preserved_on_forced_exit',
    'REENTRY': 'real_slot_context_pressure_across_reentry',
    'FORCE_SWITCH': 'real_slot_base_preserved_on_force_switch',
    'WAIT': 'real_slot_base_across_wait_request',
    'STRUGGLE': 'struggle_no_real_slot_charge',
    'FAILED_BEFORE_PAYMENT': 'real_slot_no_charge',
    'PAID_BUT_FAILED': 'real_slot_charge_despite_failure',
    'CALLER_SLEEPTALK_FOE_CALL': 'caller_pays_context_pressure_called_zero',
    'CALLER_SLEEPTALK_NONFOE_CALL': 'caller_pays_base_only_called_zero',
    'CALLER_SLEEPTALK_ZERO_PP': 'caller_pays_base_only_zero_pp_called_zero',
    'PURSUIT_SWITCH': 'real_slot_pursuit_interception_context_pressure',
    'ENCORED': 'real_slot_charge_under_move_lock',
    'INTERRUPT_RECOIL': 'real_slot_charge_before_self_ko',
    'INTERRUPT_CONTACT': 'real_slot_charge_before_contact_ko',
    'INTERRUPT_RESIDUAL_POISON': 'real_slot_charge_before_residual_ko',
    'INTERRUPT_RESIDUAL_WEATHER': 'real_slot_context_pressure_before_residual_ko',
}


def branch_consequence(branch: Branch, context: str | None = None) -> dict:
    """Registered real move/slot consequence and restoration/interruption category for a branch (and optional context)."""
    base, effect = (branch.name.split('/', 1) if '/' in branch.name else (branch.name, None))
    role = affected_role(branch.name)
    move = CONSEQUENCE.get(branch.name)
    if move is None and branch.name not in CONSEQUENCE:
        if any(r.slot_wise or r.pick for r in branch.varying if r.role == role):
            move = 'ASSIGNED_SLOT'
        else:
            move = 'TEMPLATE_MOVE'
    slot_kind = BRANCH_SLOT_KIND[base]
    category = BRANCH_CATEGORY[base]
    if effect is not None and base == 'PAID_BUT_FAILED':
        category = 'paid_but_failed_interruption'
    ctx_tag = context if context is not None else (branch.contexts[0] if len(branch.contexts) == 1 else '|'.join(branch.contexts))
    effect_note = f' via {effect.lower()}' if effect else ''
    description = f'{role} {slot_kind} ({branch.name} [{ctx_tag}]{effect_note}): {branch.summary}'
    return {
        'role': role,
        'move': move,
        'slot_kind': slot_kind,
        'category': category,
        'effect': effect.lower() if effect else None,
        'description': description,
    }


def row_id(row) -> str:
    return f"{row['species']}#{row['index']}"


def fillers(branch: Branch, census) -> list[tuple]:
    """Every assignment of census rows (and slot moves) to the branch's varying roles that meets its preconditions:
    a list of tuples of (role, row id, move or None)."""
    rows = census['rows']
    choices = []
    for role in branch.varying:
        options = []
        for row in rows:
            if not PRECONDITIONS[role.precondition](row, census):
                continue
            if role.slot_wise:
                rule = SLOT_PRECONDITIONS[SLOT_RULE[branch.name]]
                options += [(role.role, row_id(row), move) for move in row['moves'] if rule(row, census, move)]
            elif role.pick:
                rule = SLOT_PRECONDITIONS[role.pick]
                first = next((m for m in row['moves'] if rule(row, census, m)), None)
                if first is not None:
                    options.append((role.role, row_id(row), first))
            else:
                options.append((role.role, row_id(row), None))
        choices.append(options)
    out = [()]
    for options in choices:
        out = [prefix + (option,) for prefix in out for option in options]
    return out if branch.varying else [()]


def variant_key(assignment: Sequence[tuple]) -> str:
    if not assignment:
        return '-'
    return '|'.join(f'{role}={rid}' + (f':{move}' if move else '') for role, rid, move in assignment)


def expected_keys(census, templates: Mapping[str, Mapping], branches: Sequence[Branch] = None) -> set:
    """The unit-key set the census and this table require: for every branch, filler assignment, context, recorded
    owner request, reader, own member and real slot. ``templates`` gives each branch context's recorded boundaries and
    own team (moves per member AFTER substitution are taken from the assigned rows for varying roles)."""
    keys = set()
    rows = {row_id(r): r for r in census['rows']}
    for branch in (BRANCHES if branches is None else branches):
        for context in branch.contexts:
            template = templates.get(template_name(branch, context))
            if template is None:
                continue          # a missing template is refused separately (REFUSE_TEMPLATE_MISSING)
            for assignment in fillers(branch, census):
                members = own_members(template, assignment, rows)
                for boundary in range(len(template['boundaries'])):
                    for reader in READERS:
                        for member, slots in members.items():
                            for slot in range(slots):
                                keys.add((variant_key(assignment), branch.name, context, boundary, reader, member, slot))
    return keys


def template_name(branch: Branch, context: str) -> str:
    return branch.template if context == '-' else f'{branch.template}_{context.upper()}'


def own_members(template: Mapping, assignment: Sequence[tuple], rows: Mapping) -> dict:
    """{own member nickname: number of real slots} after substitution."""
    out = {}
    substituted = {role: rows[rid] for role, rid, _ in assignment}
    for role, spec in template['roles'].items():
        if not isinstance(spec, Mapping) or not str(spec.get('side', 'p1')).startswith('p1') or 'nickname' not in spec:
            continue
        moves = substituted[role]['moves'] if role in substituted else spec['moves']
        out[spec['nickname']] = len(moves)
    return out


def table_document() -> dict:
    """The table as data (for the device cross-check and for review)."""
    return {'schema': SCHEMA, 'branches': [
        {'name': b.name, 'templates': [template_name(b, c) for c in b.contexts], 'contexts': list(b.contexts),
         'varying': [r._asdict() for r in b.varying], 'summary': b.summary, 'anchors': b.anchors,
         'consequence': branch_consequence(b)} for b in BRANCHES]}
