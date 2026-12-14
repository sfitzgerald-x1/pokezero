"""The source guard's BRANCH TABLE: every semantic protocol branch the guard supports, its recorded template, the roles
it substitutes from the census, the precondition a census row must meet to fill a role, and its contexts.

A branch is one recording of the real simulator (``gpu_engine/a2_source_guard_templates/<template>.json``, recorded by
``gpu_engine.a2_source_guard_record``). Expansion substitutes census variants into the branch's VARYING roles only;
every other role keeps the recorded Pokemon. A substituted variant must satisfy the role's precondition, which is what
keeps the branch's protocol shape and PP arithmetic unchanged (the reviewer's "expansion preserves preconditions"):
a variant that would change eligibility or reachability belongs to another branch, or to none (then its token's
signature cannot be SUPPORTED and the census refuses it).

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
    return (move not in ('sleeptalk', 'transform') and not move.startswith('hiddenpower')
            and not (c & {'request:charge', 'request:recharge', 'request:locked', 'target:dynamic', 'ability:transfer',
                          'unresolved'}))


def _plain_move(census, move):
    c = _classes(census, move)
    return not (c & {'caller:useMove', 'exit:force', 'exit:self', 'exit:handler', 'ability:transfer', 'slots:copy',
                     'pp:handler', 'request:charge', 'request:recharge', 'request:locked', 'target:dynamic',
                     'unresolved', 'dynamic_calls'}) and not move.startswith('hiddenpower')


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
        _plain_move(census, m) and 'pressure:target' in _classes(census, m) for m in row['moves']),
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
    'cost_target': lambda row, census, m: _own_use_shaped(census, m) and 'pressure:target' in _classes(census, m),
    'cost_self': lambda row, census, m: _plain_move(census, m) and 'pressure:none(self)' in _classes(census, m),
    'cost_allyteam': lambda row, census, m: _plain_move(census, m) and 'pressure:none(allyTeam)' in _classes(census, m),
    'cost_mustpressure': lambda row, census, m: _plain_move(census, m) and 'pressure:mustpressure' in _classes(census, m),
    'cost_foeside': lambda row, census, m: _plain_move(census, m) and 'pressure:none(foeSide)' in _classes(census, m),
    'recoil_move': lambda row, census, m: m in ('doubleedge', 'volttackle'),
    'hidden_power_slot': lambda row, census, m: m.startswith('hiddenpower'),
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
    Branch('CURSE_GHOST', 'CURSE_GHOST', (Role('OURS', 'curse_ghost'),), P,
           'Curse used by a Ghost targets the foe (pays Pressure)', 'S-PP.effective own, Ghost Curse'),
    Branch('CURSE_NONGHOST', 'CURSE_NONGHOST', (Role('OURS', 'curse_nonghost'),), P,
           'Curse used by a non-Ghost retargets to the user (no Pressure)', 'S-PP.effective own, non-Ghost Curse'),
    # acquisition and loss
    Branch('ACQUIRED_PRESSURE_GAIN_TRANSFORM', 'ACQUIRED_PRESSURE_GAIN_TRANSFORM',
           (Role('FOE', 'transform_user_nonholder'), Role('OURS', 'holder_with_plain_pressure_move', pick='cost_target')), ('-',),
           'a foe Transforms into our Pressure holder (silent), we attack it and faint before the next request',
           'S-PP.effective own after a foe Transform, fainted member'),
    Branch('ACQUIRED_PRESSURE_LOSS_TRANSFORM', 'ACQUIRED_PRESSURE_LOSS_TRANSFORM',
           (Role('FOE', 'transform_user_holder'),), ('-',),
           'a Pressure holder Transforms away its Pressure', 'S-PP.effective own'),
    Branch('OWN_TRANSFORM_RECOPY', 'OWN_TRANSFORM_RECOPY', (Role('OURS', 'transform_user'), Role('FOE', 'transform_user')), ('-',),
           'our transformed Pokemon uses its copied Transform again (on a foe Transform user), then faints',
           'S-PP.effective own, repeated Transform and reversion'),
    Branch('OWN_TRANSFORM_ONCE', 'OWN_TRANSFORM_ONCE', (Role('OURS', 'transform_user'),), P,
           'our Transform user Transforms once into the foe (paying Pressure into a holder), then faints',
           'S-PP.effective own, Transform once'),
    Branch('OWN_TRACE_THEN_FOE_TRANSFORM', 'OWN_TRACE_THEN_FOE_TRANSFORM',
           (Role('OURS', 'tracer'), Role('FOE2', 'transform_user_nonholder')), ('-',),
           'our tracer copies a foe Pressure (announced); a foe Transform user then copies it from us silently; '
           'our next attack pays two, and we faint', 'S-PP.effective own, Trace then Transform'),
    Branch('TRACE_PRESSURE', 'TRACE_PRESSURE', (Role('FOE', 'tracer'), Role('OURS', 'holder_with_plain_pressure_move', pick='cost_target')), ('-',),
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

# The slot-wise branches: which slot precondition picks a slot's move (MOVE role) for a slot-wise varying role.
SLOT_RULE = {
    'MOVE_COST_TARGET': 'cost_target', 'MOVE_COST_SELF': 'cost_self', 'MOVE_COST_ALLYTEAM': 'cost_allyteam',
    'MOVE_COST_MUSTPRESSURE': 'cost_mustpressure', 'MOVE_COST_FOESIDE': 'cost_foeside',
    'CALLER_SLEEPTALK_FOE_CALL': 'talk_foe_call', 'CALLER_SLEEPTALK_NONFOE_CALL': 'talk_nonfoe_call',
    'CALLER_SLEEPTALK_ZERO_PP': 'talk_any_call', 'INTERRUPT_RECOIL': 'recoil_move',
    'MOVE_COST_HIDDENPOWER': 'hidden_power_slot',
}


# Where each branch's PP consequence lands, for the device-side anchor check: the own role whose slot changes, and the
# move when the branch fixes it (None: the template's recorded move, or the substituted slot's move for slot-wise roles).
CONSEQUENCE = {
    'SOLARBEAM_CHARGE': 'solarbeam', 'SOLARBEAM_CHARGE_INTERRUPTED': 'solarbeam', 'SOLARBEAM_SUN': 'solarbeam',
    'HYPERBEAM_RECHARGE': 'hyperbeam', 'SELF_EXIT_BATONPASS': 'batonpass', 'PURSUIT_SWITCH': 'pursuit',
    'CALLER_SLEEPTALK_FOE_CALL': 'sleeptalk', 'CALLER_SLEEPTALK_NONFOE_CALL': 'sleeptalk',
    'CALLER_SLEEPTALK_ZERO_PP': 'sleeptalk', 'CURSE_GHOST': 'curse', 'CURSE_NONGHOST': 'curse',
    'OWN_TRANSFORM_RECOPY': 'transform', 'OWN_TRANSFORM_ONCE': 'transform', 'STRUGGLE': None,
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
    """The table as data (for the D cross-check and the reviewer)."""
    return {'schema': SCHEMA, 'branches': [
        {'name': b.name, 'templates': [template_name(b, c) for c in b.contexts], 'contexts': list(b.contexts),
         'varying': [r._asdict() for r in b.varying], 'summary': b.summary, 'anchors': b.anchors,
         'consequence': {'role': 'OURS', 'move': CONSEQUENCE.get(b.name)}} for b in BRANCHES]}
