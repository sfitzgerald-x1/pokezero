"""Independent public-fact ORACLE for the Gen 3 proof lane (plan section 1.2 item 4; batch PV3, amended to the design
review's section 2 'Independent oracle').

What it is. For one observer side and one decision request it derives the expected values of a DECLARED set of
model-facing cells of the v5 observation, as the ``(values, mask)`` pairs the three-reader reducer compares every
reader against (the reducer's oracle format: ``{'fields': {name: (values, mask)}, 'blocks': {}}``).

INPUTS (the review's visibility boundary). Exactly two simulator outputs, both owner-visible, plus the declaration:

- the observer's OWN protocol channel: the simulator's player channel (``sim/battle.ts:33-66``). ``channel_lines``
  ports ``extractChannelMessages`` so an omniscient log can be reduced to that channel; ``|split|`` secrets never
  reach the wrong observer;
- the observer's OWN request JSON exactly as the simulator sent it (the literal owning request; PV4's bridge supplies
  it. It is never reconstructed from an engine mask or a state snapshot);
- the format, checked from the channel itself (``|gen|3`` and ``|gametype|singles`` are required);
- the ``OraclePlan`` (the declaration: cell groups and the run's ``exact_state`` feature mask), fixed before any input
  is read. No declared table input is consumed: every covered group is derived without the move, species or set
  tables; groups that would need a table are uncovered (``NOT_COVERED``) and, when added, must bind the table
  selection in the plan.

Nothing else is read: no simulator state snapshot, no other side's request, no hidden state. ``derive`` has no
parameter through which a private fact could arrive. Private snapshot fields may be used by TESTS to establish that two
battles differ in hidden facts; they are never an input here.

INDEPENDENCE. It imports nothing from ``pokezero`` or ``gpu_engine``: only the standard library (``__future__``,
``collections.abc``, ``dataclasses``, ``hashlib``, ``json``, ``re``, ``types``) and ``numpy`` (the array type the reducer
requires; not a reader). The public attribution (whose line is it), visibility (what this observer was shown), HP
denominators (the own request's exact max HP; the shared channel's pixel denominator), rounding (float64 quotient
rounded once to float32), and the encoding projection into cells are implemented here, not by calling or copying the
readers' parser, belief update or feature writers. Candidate elimination and the posterior are NOT derived (named
uncovered group ``belief``). Only frozen schema constants are shared: the v5 layout numbers below are TRANSCRIBED,
each with its source line, and the tests check the transcription against the contract source TEXT (parsed with
``ast``, never imported), which the review accepts (frozen schema constants, vocabulary and source-table data may be
shared). Importing any ``pokezero`` module would execute ``src/pokezero/__init__.py``, which imports the live reader
(``pokezero.showdown``) and the belief engine; that is why the schema text is parsed rather than imported.

POSITIVE VALUES AND ABSENCES. Every asserted cell is written explicitly by a group writer (``derive`` refuses with
``ORACLE_UNDERIVED`` if a declared cell was left at its default, and ``ORACLE_WRITER_SCOPE`` if a writer wrote outside
its declared cells). ``OracleView.absent`` names the asserted numeric and boolean cells whose derived value is
zero/False (id fields such as token roles are excluded: their 0 is a value): the derived ABSENCES (an unrevealed opponent token, an own token past the request rows, no live Substitute, no turn yet, attention
off, an illegal action, a benched or fainted flag). A reader that leaks a hidden or absent fact into such a cell fails
against the oracle.

MASKS ARE FIXED FIRST. ``make_plan`` computes the masks from the declared groups alone (data-independent, read-only,
digested in ``plan_sha256``). ``derive`` re-derives the masks from the plan's groups, refuses a plan whose masks or
digest do not match (``ORACLE_PLAN``), and asserts exactly the plan's masks on every input: a mask can never be chosen
after a discrepancy is seen. A data condition the oracle cannot answer is a refusal of the whole answer, never a
narrower mask.

WHOLE VIEW. The reducer's three B07 cases (``B07_WHOLE_VIEW_CASES``) require the oracle to assert EVERY compared cell
(``v6_reader_parity.py:120-144`` in the v6 worktree). Targeted groups here extend coverage; they do not replace those
cases. ``derive_whole_view`` answers them only when no cell is uncovered; until then it refuses with
``ORACLE_WHOLE_VIEW_NOT_COVERED`` naming every region of ``uncovered_regions()``, a partition of the cells no group
covers.

COVERED cell groups (``GROUPS``), chosen for proof cohort T1 (plain damage, Protect, Substitute):

- ``token_roles``: every token type id;
- ``attention``: every attention bit except token 22;
- ``legal_actions``: the nine legal-action bits, from the own request;
- ``field_core``: the field token's present bit and turn count;
- ``own_core`` / ``opponent_core``: HP fraction, active, legal (not fainted) and present on the six own and six
  opponent tokens;
- ``substitute``: the Substitute HP column on all twelve team tokens; it needs ``exact_state`` declared in the plan,
  because the column is written only under that feature mask (``showdown.py:6963,6972-6977``).

Failure mode. Every input problem raises ``OracleRefusal`` with a code; the capture producer records it by its code
(``CODE: detail``, the verifier's named-code form) as the view's oracle refusal. The oracle never returns a partial
answer for a declared plan.

PRODUCER ENTRY POINT. ``expected_view(ctx)`` (an ``ExpectedView`` built with ``DEFAULT_GROUPS``) is what
``gpu_engine/proof_capture.py`` resolves and calls with its context (``CONTEXT_KEYS``: the observer 0/1, the literal
request line and its parsed packet, the observer's owning lines, the declaration, the table selection, the case ids).
It maps the observer to the side, passes the literal request separately, strips every ``|request|`` line from the
channel it folds, and returns the capture's oracle record. Its plan is fixed when it is built, before any context.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import re
from types import MappingProxyType

import numpy as np


SCHEMA = 'pokezero.proof_oracle.v2'
OBSERVATION_SCHEMA = 'pokezero.observation.v5'

# ---- transcribed v5 layout (checked against the contract text by tests/test_gpu_engine_proof_oracle.py) -------------
# src/pokezero/v5_contract.py:26-27; src/pokezero/actions.py:14,16.
V5_TOKENS, NUMERIC_FEATURES, CATEGORICAL_FEATURES = 29, 132, 41
ACTION_COUNT, MOVE_ACTION_COUNT, TEAM_TOKENS = 9, 4, 6
FIELD_TOKEN, OWN_OFFSET, OPPONENT_OFFSET, ACTION_OFFSET, STATS_TOKEN, BELIEF_OFFSET = 0, 1, 7, 13, 22, 23
# v5_contract.py:318 (v4 roles: field 0, own 1, opponent 2, action 3, stats 5) and :315 (belief role 7, six tokens).
TOKEN_TYPE_IDS = (0,) + (1,) * 6 + (2,) * 6 + (3,) * 9 + (5,) + (7,) * 6
# Physical v4 numeric columns: position in the grouped layout ``core`` then ``pokemon_state`` (showdown.py:840-889)
# after the v4 drops (showdown.py:1080-1100). Keys are the schema constant names without ``NUMERIC_``.
COLUMNS = MappingProxyType({
    'HP_FRACTION': 0,       # showdown.py:113,844; written :6947 / :8199 (numerator / denominator, clamped)
    'ACTIVE': 1,            # :114,845; :6948
    'LEGAL': 2,             # :115,846; :6949 (0 when the condition says fainted)
    'PRESENT': 3,           # :116,847; :6950 (team tokens), :6105 (field token)
    'TURN_COUNT': 5,        # :155,849; :6114-6115 (min(1, turn / 1000) when a turn has started)
    'SUB_HP_FRACTION': 29,  # :313,878; :6972-6977 and :7233-7244
})
FIELDS = MappingProxyType({
    'categorical_ids': ((V5_TOKENS, CATEGORICAL_FEATURES), np.dtype('int32')),
    'numeric_features': ((V5_TOKENS, NUMERIC_FEATURES), np.dtype('float32')),
    'token_type_ids': ((V5_TOKENS,), np.dtype('int32')),
    'attention_mask': ((V5_TOKENS,), np.dtype('bool')),
    'legal_action_mask': ((ACTION_COUNT,), np.dtype('bool')),
})
# The reducer's three whole-view cases (v6 worktree src/pokezero/v6_reader_parity.py:136-144, facts=V5_FULL_VIEW).
B07_WHOLE_VIEW_CASES = ('v5.recorded_stream', 'v5.scripted_lane', 'v5.random_order_lane')

_OWN_ROWS = tuple(range(OWN_OFFSET, OWN_OFFSET + TEAM_TOKENS))
_OPPONENT_ROWS = tuple(range(OPPONENT_OFFSET, OPPONENT_OFFSET + TEAM_TOKENS))
_ACTION_ROWS = tuple(range(ACTION_OFFSET, ACTION_OFFSET + ACTION_COUNT))
_BELIEF_ROWS = tuple(range(BELIEF_OFFSET, BELIEF_OFFSET + TEAM_TOKENS))
_CORE = (COLUMNS['HP_FRACTION'], COLUMNS['ACTIVE'], COLUMNS['LEGAL'], COLUMNS['PRESENT'])


class OracleRefusal(ValueError):
    """A named refusal: the oracle cannot give the requested cells for this input. ``code`` names the reason."""

    def __init__(self, code, detail):
        super().__init__(f'{code}: {detail}')
        self.code = code
        self.detail = detail


@dataclass(frozen=True)
class CellGroup:
    """One covered group of cells: ``rows`` are token indices (``None``: all), ``columns`` feature indices of a 2-D
    field (``None``: all; always ``None`` for a 1-D field). The same shape as the reducer's ``OracleFact``."""
    name: str
    field: str
    rows: tuple | None
    columns: tuple | None
    definition: str


GROUPS = MappingProxyType({group.name: group for group in (
    CellGroup('token_roles', 'token_type_ids', None, None,
              'v5 token roles: field 0, own 1 x6, opponent 2 x6, action 3 x9, stats 5, belief 7 x6 '
              '(v5_contract.py:315,318)'),
    CellGroup('attention', 'attention_mask', tuple(i for i in range(V5_TOKENS) if i != STATS_TOKEN), None,
              'field and action tokens attend; own token i attends iff the own request lists at least i+1 '
              'Pokemon; opponent token i attends iff at least i+1 distinct opponent Pokemon were revealed on the '
              'observer channel; the six belief tokens attend (showdown.py:8573-8583; v5_contract.py:319)'),
    CellGroup('legal_actions', 'legal_action_mask', None, None,
              'own request: move slot i is legal iff the active row lists move i and it is not disabled; switch '
              'slot k (action 4+k) targets the k-th non-active request row in request order and is legal iff '
              'switching is allowed (a forced switch, or a move request whose active row is not trapped) and the '
              'target is not fainted (actions.py:55-75; simulator request rows sim/pokemon.ts:1174-1186)'),
    CellGroup('field_core', 'numeric_features', (FIELD_TOKEN,), (COLUMNS['PRESENT'], COLUMNS['TURN_COUNT']),
              'field token: present 1; turn count min(1, N / 1000) for the last |turn|N line, 0 before any '
              '(showdown.py:6105,6114-6115)'),
    CellGroup('own_core', 'numeric_features', _OWN_ROWS, _CORE,
              'own token i = own request side.pokemon[i]: HP fraction of its condition, active flag, legal = not '
              'fainted, present 1; tokens past the request rows all zero (showdown.py:5914-5941,6947-6950,8193-8206)'),
    CellGroup('opponent_core', 'numeric_features', _OPPONENT_ROWS, _CORE,
              'opponent token i = the i-th distinct opponent Pokemon in first-reveal order on the observer '
              'channel (switch/drag): HP fraction of the last HP the observer was shown, active = it is the '
              'side\'s current active, legal = not fainted, present 1; unrevealed tokens all zero '
              '(showdown.py:5992-5996,8539-8554,4992-5011)'),
    CellGroup('substitute', 'numeric_features', _OWN_ROWS + _OPPONENT_ROWS, (COLUMNS['SUB_HP_FRACTION'],),
              'Substitute column, written only under the exact_state feature mask: on the active token of a side '
              'whose active has a live Substitute (-start/-end Substitute; cleared by switch, drag and faint), '
              'floor(maxhp/4)/maxhp for the own side (maxhp from the own request) and 0.25 for the opponent; 0 '
              'elsewhere (showdown.py:6963,6972-6977,7233-7244; sim data/moves.ts:18331-18341,18379-18381)'),
)})
T1_GROUPS = tuple(GROUPS)

NOT_COVERED = MappingProxyType({
    'categorical': 'categorical_ids: every cell is a category-vocabulary id of a reader label string (species, move, '
                   'status, volatile, belief buckets); the vocabulary binding and the label conventions are not '
                   'transcribed here yet, so Substitute and Protect volatile categories are NOT asserted',
    'stats_token_attention': 'attention bit of token 22: it depends on the opponent_tendency_stats_block feature '
                             'mask and on the tendency aggregates (showdown.py:8584-8585)',
    'stall_counter': 'Protect/Detect/Endure consecutive-success column (showdown.py:481-490): a public counting '
                     'convention whose reset rules this oracle does not yet derive',
    'last_damage': 'last damage dealt / taken columns (showdown.py:643-644): not derived',
    'boosts': 'stat stage columns: not derived',
    'status': 'non-volatile status (categorical secondary column): not derived',
    'level_and_stats': 'level, base, actual and expected stat columns: need the dex or the set source',
    'belief': 'belief tokens 23-28 (numeric posterior rows and categorical copies): need the set source and the '
              'posterior law; candidate elimination and the posterior are not derived',
    'action_tokens': 'action token numerics (base power, accuracy, PP, priority, ...): need the dex',
    'field_conditions': 'weather, hazards, screens, wish and sleep-clause columns: not derived',
    'volatile_clocks': 'confusion, encore, wrap and Mean Look columns: not derived',
    'v6_blocks': 'v6 declaration blocks: not derived (the oracle returns no blocks)',
})

# The cells no covered group asserts, partitioned into named regions: (field, rows; None = all rows, reason). A
# region is its rows minus every covered cell of its field (``uncovered_regions``); the tests check the partition.
_UNCOVERED_REGION_SPECS = MappingProxyType({
    'categorical_all': ('categorical_ids', None, NOT_COVERED['categorical']),
    'field_token_other_numerics': ('numeric_features', (FIELD_TOKEN,),
                                   'field token numerics other than present and turn count: '
                                   + NOT_COVERED['field_conditions']),
    'team_token_other_numerics': ('numeric_features', _OWN_ROWS + _OPPONENT_ROWS,
                                  'team token numerics other than HP, active, legal, present and Substitute: stall '
                                  'counter, last damage, boosts, level and stats, volatile clocks; not derived'),
    'action_token_numerics': ('numeric_features', _ACTION_ROWS, NOT_COVERED['action_tokens']),
    'stats_token_numerics': ('numeric_features', (STATS_TOKEN,), 'opponent tendency aggregates: not derived'),
    'belief_token_numerics': ('numeric_features', _BELIEF_ROWS, NOT_COVERED['belief']),
    'stats_token_attention': ('attention_mask', (STATS_TOKEN,), NOT_COVERED['stats_token_attention']),
})

# Protocol line kinds (``|kind|...``) the fold handles. Anything else is refused by name.
_IGNORED = frozenset({
    '', 'player', 'teamsize', 'tier', 'rule', 'rated', 'seed', 'title', 'j', 'J', 'l', 'L', 'n', 'N',
    'c', 'chat', 'raw', 'html', 'uhtml', 'uhtmlchange', 't:', 'start', 'upkeep', 'cant', 'win', 'tie', 'done',
    'inactive', 'inactiveoff', 'debug', 'error', 'message', 'timestamp', '-fail', '-miss', '-immune', '-crit',
    '-supereffective', '-resisted', '-activate', '-singleturn', '-singlemove', '-hint', '-message', '-boost',
    '-unboost', '-setboost', '-clearboost', '-clearallboost', '-clearnegativeboost', '-clearpositiveboost',
    '-copyboost', '-invertboost', '-swapboost', '-status', '-curestatus', '-cureteam', '-item', '-enditem',
    '-ability', '-endability', '-weather', '-fieldstart', '-fieldend', '-sidestart', '-sideend', '-prepare',
    '-mustrecharge', '-nothing', '-notarget', '-ohko', '-hitcount', '-center', '-combine', '-waiting', '-anim',
    '-block', '-fieldactivate',
})
_REFUSED = MappingProxyType({
    'split': 'an unresolved |split| group: pass the observer channel (channel_lines) or the omniscient log through '
             'channel_lines first',
    'request': 'a request line inside the protocol channel: the own request is a separate input',
    'replace': 'identity replacement (Illusion) is not a Gen 3 mechanic and is not folded',
    'detailschange': 'a details change would move the opponent identity key; not folded',
    '-formechange': 'a forme change is not folded',
    '-transform': 'Transform is not folded',
    'swap': 'position swaps are doubles-only',
    'poke': 'team preview reveals are not folded (Gen 3 has no team preview)',
    'clearpoke': 'team preview reveals are not folded (Gen 3 has no team preview)',
    'teampreview': 'team preview is not folded (Gen 3 has no team preview)',
})
_STATUSES = frozenset({'brn', 'par', 'slp', 'frz', 'psn', 'tox'})
_HP = re.compile(r'(\d+)/(\d+)')
_IDENT = re.compile(r'p([12])([a-z]?): (.+)')
_SPLIT = re.compile(r'\|split\|p([1-4])')


def _sha256_json(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


# ---- channel extraction: a port of the simulator's extractChannelMessages (sim/battle.ts:33-66) ---------------------
def _lines(log):
    if isinstance(log, str):
        lines = log.split('\n')
    elif isinstance(log, Sequence) and not isinstance(log, (bytes, bytearray)):
        lines = list(log)
    else:
        raise OracleRefusal('ORACLE_LOG', 'a string or a sequence of protocol lines is required')
    if any(type(line) is not str or '\n' in line for line in lines):
        raise OracleRefusal('ORACLE_LOG', 'every protocol line must be a string without a newline')
    return lines


def channel_lines(log, observer_side):
    """The observer's channel of an omniscient simulator log, exactly as ``extractChannelMessages`` builds the
    player channel ``observer_side + 1``: a ``|split|pN`` line is followed by the secret and the shared line; player N
    gets the secret, everyone else the shared line, and an empty chosen line is dropped; every other non-empty line is
    kept (sim/battle.ts:33,53-62)."""
    if type(observer_side) is not int or observer_side not in (0, 1):
        raise OracleRefusal('ORACLE_OBSERVER', 'observer_side must be 0 or 1')
    lines = _lines(log)
    channel = observer_side + 1
    out = []
    index = 0
    while index < len(lines):
        line = lines[index]
        match = _SPLIT.fullmatch(line)
        if match:
            if index + 2 >= len(lines):
                raise OracleRefusal('ORACLE_SPLIT_TRUNCATED', f'line {index}: a |split| group needs its secret and '
                                                              f'shared lines')
            chosen = lines[index + 1] if int(match.group(1)) == channel else lines[index + 2]
            if chosen:
                out.append(chosen)
            index += 3
            continue
        if line:
            out.append(line)
        index += 1
    return tuple(out)


# ---- the public fold of one observer channel -----------------------------------------------------------------------
def _hp(condition, where):
    """(fraction, fainted) of a simulator condition string ``hp/max[ status]`` or ``0 fnt`` (sim/pokemon.ts:2084-2125).
    The denominator is the one printed: the own request's exact max HP, or the shared channel's pixel scale. The
    fraction is computed in float64 and stored as float32 by the caller; for integers below 2**24 that equals the
    correctly rounded float32 quotient (double rounding is innocuous when 53 >= 2 * 24 + 2)."""
    if type(condition) is not str:
        raise OracleRefusal('ORACLE_CONDITION', f'{where}: a condition string is required')
    if condition == '0 fnt':
        return 0.0, True
    parts = condition.split(' ')
    match = _HP.fullmatch(parts[0])
    if (match is None or int(match.group(2)) == 0 or len(parts) > 2
            or (len(parts) == 2 and parts[1] not in _STATUSES)):
        raise OracleRefusal('ORACLE_CONDITION', f'{where}: unparsed condition {condition!r}')
    numerator, denominator = int(match.group(1)), int(match.group(2))
    if numerator == 0 or numerator > denominator:
        raise OracleRefusal('ORACLE_CONDITION', f'{where}: condition {condition!r} is outside 1..max (a fainted '
                                                f'Pokemon prints exactly "0 fnt")')
    return numerator / denominator, False


def _ident(text, where, *, position=True):
    match = _IDENT.fullmatch(text) if type(text) is str else None
    if match is None or (position and not match.group(2)):
        raise OracleRefusal('ORACLE_IDENT', f'{where}: {"an active" if position else "a"} Pokemon ident is required, '
                                            f'got {text!r}')
    return int(match.group(1)) - 1


def _effect_id(text):
    text = text[len('move: '):] if text.startswith('move: ') else text
    return re.sub('[^a-z0-9]', '', text.lower())


@dataclass
class _Fold:
    observer: int
    turn: int
    order: list
    condition: dict
    active: dict
    substitute: dict
    generation: bool = False
    singles: bool = False


def _fold(observer_side, channel):
    if type(observer_side) is not int or observer_side not in (0, 1):
        raise OracleRefusal('ORACLE_OBSERVER', 'observer_side must be 0 or 1')
    opponent = 1 - observer_side
    fold = _Fold(observer_side, 0, [], {}, {0: None, 1: None}, {0: False, 1: False})
    for number, line in enumerate(_lines(channel)):
        where = f'channel line {number}'
        if not line:
            continue
        parts = line.split('|')
        if parts[0] != '':
            raise OracleRefusal('ORACLE_LINE_FORMAT', f'{where}: a protocol line starts with "|", got {line[:80]!r}')
        kind = parts[1]
        if kind in _REFUSED:
            raise OracleRefusal('ORACLE_UNSUPPORTED_LINE', f'{where}: |{kind}|: {_REFUSED[kind]}')
        if kind == 'gen':
            if parts[2:3] != ['3']:
                raise OracleRefusal('ORACLE_GENERATION', f'{where}: this oracle folds Gen 3 battles only')
            fold.generation = True
        elif kind == 'gametype':
            if parts[2:3] != ['singles']:
                raise OracleRefusal('ORACLE_FORMAT', f'{where}: this oracle folds singles battles only')
            fold.singles = True
        elif kind == 'turn':
            if len(parts) < 3 or not parts[2].isdigit():
                raise OracleRefusal('ORACLE_TURN', f'{where}: |turn| needs a turn number')
            fold.turn = int(parts[2])
        elif kind in ('switch', 'drag'):
            if len(parts) < 5 or any(part.startswith('[from]') for part in parts[5:]):
                raise OracleRefusal('ORACLE_SWITCH', f'{where}: |{kind}|IDENT|DETAILS|HP required, without a '
                                                     f'[from] source (Baton Pass is not folded)')
            side = _ident(parts[2], where)
            species = parts[3].split(',')[0].strip()
            if not species:
                raise OracleRefusal('ORACLE_SWITCH', f'{where}: details name no species')
            _hp(parts[4], where)
            fold.substitute[side] = False
            fold.active[side] = species
            if side == opponent:
                if species not in fold.order:
                    if len(fold.order) == TEAM_TOKENS:
                        raise OracleRefusal('ORACLE_SWITCH', f'{where}: a seventh opponent Pokemon')
                    fold.order.append(species)
                fold.condition[species] = parts[4]
        elif kind in ('-damage', '-heal', '-sethp'):
            if len(parts) < 4:
                raise OracleRefusal('ORACLE_HP_LINE', f'{where}: |{kind}|IDENT|HP required')
            side = _ident(parts[2], where)
            _hp(parts[3], where)
            if side == opponent:
                if fold.active[side] is None:
                    raise OracleRefusal('ORACLE_HP_LINE', f'{where}: HP change before the opponent sent anything in')
                fold.condition[fold.active[side]] = parts[3]
        elif kind == 'faint':
            side = _ident(parts[2] if len(parts) > 2 else None, where)
            fold.substitute[side] = False
            if side == opponent:
                if fold.active[side] is None:
                    raise OracleRefusal('ORACLE_FAINT', f'{where}: faint before the opponent sent anything in')
                fold.condition[fold.active[side]] = '0 fnt'
        elif kind in ('-start', '-end'):
            side = _ident(parts[2] if len(parts) > 2 else None, where)
            if len(parts) > 3 and _effect_id(parts[3]) == 'substitute':
                fold.substitute[side] = kind == '-start'
        elif kind == 'move':
            if len(parts) < 4:
                raise OracleRefusal('ORACLE_MOVE', f'{where}: |move|IDENT|MOVE required')
            _ident(parts[2], where)
            if _effect_id(parts[3]) == 'batonpass':
                raise OracleRefusal('ORACLE_UNSUPPORTED_LINE', f'{where}: Baton Pass passes volatiles; not folded')
        elif kind not in _IGNORED:
            raise OracleRefusal('ORACLE_UNSUPPORTED_LINE', f'{where}: line kind |{kind}| is not folded by this oracle')
    if not fold.generation or not fold.singles:
        raise OracleRefusal('ORACLE_FORMAT', 'the channel must state the format: |gen|3 and |gametype|singles '
                                             'are both required')
    return fold


# ---- the own request -----------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _Own:
    conditions: tuple
    active_flags: tuple
    active_index: int
    legal: tuple


def _own(request, observer_side):
    if isinstance(request, (str, bytes)):
        try:
            request = json.loads(request)
        except ValueError as error:
            raise OracleRefusal('ORACLE_REQUEST', f'request is not JSON: {error}') from None
    if not isinstance(request, Mapping):
        raise OracleRefusal('ORACLE_REQUEST', 'the own request must be a JSON object')
    if request.get('wait') or request.get('teamPreview'):
        raise OracleRefusal('ORACLE_NO_DECISION', 'a wait or team-preview request is not a decision')
    side = request.get('side')
    if not isinstance(side, Mapping) or side.get('id') != f'p{observer_side + 1}':
        raise OracleRefusal('ORACLE_REQUEST_OWNER', f'the request is not side p{observer_side + 1}\'s own request')
    rows = side.get('pokemon')
    if (not isinstance(rows, list) or not 1 <= len(rows) <= TEAM_TOKENS
            or any(not isinstance(row, Mapping) or type(row.get('active')) is not bool for row in rows)):
        raise OracleRefusal('ORACLE_REQUEST', 'side.pokemon must list 1..6 rows, each with a boolean active flag')
    conditions = tuple(row.get('condition') for row in rows)
    for index, condition in enumerate(conditions):
        _hp(condition, f'request side.pokemon[{index}]')
    flags = tuple(row['active'] for row in rows)
    if flags.count(True) != 1:
        raise OracleRefusal('ORACLE_REQUEST', 'exactly one active request row is required (singles)')
    active_index = flags.index(True)
    legal = [False] * ACTION_COUNT
    force = request.get('forceSwitch')
    forced = isinstance(force, list) and any(bool(slot) for slot in force)
    if forced:
        switching = True
    else:
        active_rows = request.get('active')
        if not isinstance(active_rows, list) or not active_rows or not isinstance(active_rows[0], Mapping):
            raise OracleRefusal('ORACLE_REQUEST', 'a move request needs its active row')
        active = active_rows[0]
        if active.get('maybeTrapped'):
            raise OracleRefusal('ORACLE_MAYBE_TRAPPED', 'maybeTrapped switch legality depends on the reader\'s '
                                                        'switch_legality mode; not derived')
        moves = active.get('moves')
        if not isinstance(moves, list):
            raise OracleRefusal('ORACLE_REQUEST', 'the active row lists no moves')
        for slot, move in enumerate(moves[:MOVE_ACTION_COUNT]):
            legal[slot] = isinstance(move, Mapping) and not move.get('disabled', False)
        switching = active.get('trapped') is not True
    if switching:
        targets = [index for index in range(len(rows)) if index != active_index]
        for slot, target in enumerate(targets):
            legal[MOVE_ACTION_COUNT + slot] = not flags[target] and conditions[target] != '0 fnt'
    return _Own(conditions, flags, active_index, tuple(legal))


# ---- cell writers: every declared cell is written explicitly, positive value or derived absence --------------------
class _Cells:
    """The oracle's working arrays, with a record of which cells a writer derived."""

    def __init__(self):
        self.values = {name: np.zeros(shape, dtype) for name, (shape, dtype) in FIELDS.items()}
        self.written = {name: np.zeros(shape, bool) for name, (shape, dtype) in FIELDS.items()}

    def put(self, field, index, value):
        self.values[field][index] = value
        self.written[field][index] = True


def _write_token_roles(cells, fold, own, exact_state):
    cells.put('token_type_ids', slice(None), TOKEN_TYPE_IDS)


def _write_attention(cells, fold, own, exact_state):
    cells.put('attention_mask', FIELD_TOKEN, True)
    for index in range(TEAM_TOKENS):
        cells.put('attention_mask', OWN_OFFSET + index, index < len(own.conditions))
        cells.put('attention_mask', OPPONENT_OFFSET + index, index < len(fold.order))
    for row in _ACTION_ROWS + _BELIEF_ROWS:
        cells.put('attention_mask', row, True)


def _write_legal_actions(cells, fold, own, exact_state):
    cells.put('legal_action_mask', slice(None), own.legal)


def _write_field_core(cells, fold, own, exact_state):
    cells.put('numeric_features', (FIELD_TOKEN, COLUMNS['PRESENT']), 1.0)
    turn = np.float32(min(1.0, fold.turn / 1000.0)) if fold.turn else np.float32(0.0)
    cells.put('numeric_features', (FIELD_TOKEN, COLUMNS['TURN_COUNT']), turn)


def _write_mon(cells, row, condition, active, where):
    fraction, fainted = _hp(condition, where)
    cells.put('numeric_features', (row, COLUMNS['HP_FRACTION']), np.float32(fraction))
    cells.put('numeric_features', (row, COLUMNS['ACTIVE']), 1.0 if active else 0.0)
    cells.put('numeric_features', (row, COLUMNS['LEGAL']), 0.0 if fainted else 1.0)
    cells.put('numeric_features', (row, COLUMNS['PRESENT']), 1.0)


def _write_absent_mon(cells, row):
    for column in _CORE:
        cells.put('numeric_features', (row, column), 0.0)


def _write_own_core(cells, fold, own, exact_state):
    for index in range(TEAM_TOKENS):
        if index < len(own.conditions):
            _write_mon(cells, OWN_OFFSET + index, own.conditions[index], own.active_flags[index],
                       f'request side.pokemon[{index}]')
        else:
            _write_absent_mon(cells, OWN_OFFSET + index)


def _opponent_active_alive(fold):
    key = fold.active[1 - fold.observer]
    if key is not None and fold.condition[key] == '0 fnt':
        raise OracleRefusal('ORACLE_FAINTED_ACTIVE', 'the opponent\'s active Pokemon has fainted and was not '
                                                     'replaced: whether its token is still active is a reader '
                                                     'convention this oracle does not derive')
    return key


def _write_opponent_core(cells, fold, own, exact_state):
    active = _opponent_active_alive(fold)
    for index in range(TEAM_TOKENS):
        if index < len(fold.order):
            species = fold.order[index]
            _write_mon(cells, OPPONENT_OFFSET + index, fold.condition[species], species == active,
                       f'opponent {species}')
        else:
            _write_absent_mon(cells, OPPONENT_OFFSET + index)


def _write_substitute(cells, fold, own, exact_state):
    column = COLUMNS['SUB_HP_FRACTION']
    for row in _OWN_ROWS + _OPPONENT_ROWS:
        cells.put('numeric_features', (row, column), 0.0)
    if not exact_state:
        return
    if fold.substitute[fold.observer]:
        condition = own.conditions[own.active_index]
        if condition == '0 fnt':
            raise OracleRefusal('ORACLE_SUBSTITUTE', 'the channel shows a live own Substitute on a fainted active')
        maximum = int(_HP.fullmatch(condition.split(' ')[0]).group(2))
        cells.put('numeric_features', (OWN_OFFSET + own.active_index, column), np.float32((maximum // 4) / maximum))
    opponent = 1 - fold.observer
    if fold.substitute[opponent]:
        key = _opponent_active_alive(fold)
        cells.put('numeric_features', (OPPONENT_OFFSET + fold.order.index(key), column), np.float32(0.25))


_WRITERS = MappingProxyType({
    'token_roles': _write_token_roles,
    'attention': _write_attention,
    'legal_actions': _write_legal_actions,
    'field_core': _write_field_core,
    'own_core': _write_own_core,
    'opponent_core': _write_opponent_core,
    'substitute': _write_substitute,
})


def _region_mask(field, rows, columns):
    shape = FIELDS[field][0]
    mask = np.zeros(shape, bool)
    rows = np.arange(shape[0]) if rows is None else np.array(rows, np.intp)
    if len(shape) == 1:
        mask[rows] = True
    else:
        columns = np.arange(shape[1]) if columns is None else np.array(columns, np.intp)
        mask[np.ix_(rows, columns)] = True
    return mask


def group_mask(name):
    """The boolean cell mask of one covered group over its field."""
    if name not in GROUPS:
        raise OracleRefusal('ORACLE_NOT_COVERED' if name in NOT_COVERED else 'ORACLE_UNKNOWN_GROUP',
                            NOT_COVERED.get(name, f'no cell group named {name!r}'))
    group = GROUPS[name]
    return _region_mask(group.field, group.rows, group.columns)


def _check_groups(groups):
    if isinstance(groups, str) or not isinstance(groups, Sequence) or not groups:
        raise OracleRefusal('ORACLE_GROUPS', 'a non-empty sequence of cell group names is required')
    names = tuple(groups)
    if len(set(names)) != len(names) or any(type(name) is not str for name in names):
        raise OracleRefusal('ORACLE_GROUPS', 'cell group names must be distinct strings')
    for name in names:
        group_mask(name)
    return names


# ---- the declaration: groups, exact_state and masks, fixed before any input is read --------------------------------
@dataclass(frozen=True)
class OraclePlan:
    """The oracle declaration for a case: its cell ``groups``, the run's ``exact_state`` feature mask (``None`` when
    no declared group depends on it), and the read-only ``masks`` (field -> bool array) those groups assert. The masks
    depend on the declaration only; ``plan_sha256`` binds all three."""
    groups: tuple
    exact_state: bool | None
    masks: Mapping
    plan_sha256: str


def _plan_masks(names):
    masks = {}
    for name in names:
        field = GROUPS[name].field
        masks[field] = masks.get(field, np.zeros(FIELDS[field][0], bool)) | group_mask(name)
    out = {}
    for field in FIELDS:
        if field in masks:
            mask = np.ascontiguousarray(masks[field])
            mask.setflags(write=False)
            out[field] = mask
    return out


def _plan_digest(names, exact_state, masks):
    return _sha256_json(dict(schema=SCHEMA, groups=list(names), exact_state=exact_state,
                             masks={field: [list(mask.shape), hashlib.sha256(mask.tobytes()).hexdigest()]
                                    for field, mask in masks.items()}))


def _check_exact_state(names, exact_state):
    if exact_state is not None and type(exact_state) is not bool:
        raise OracleRefusal('ORACLE_DECLARATION_REQUIRED', 'exact_state is declared as True, False or None')
    if 'substitute' in names and type(exact_state) is not bool:
        raise OracleRefusal('ORACLE_DECLARATION_REQUIRED', 'the substitute group needs the run\'s exact_state '
                                                           'feature mask declared as True or False')


def make_plan(groups=T1_GROUPS, *, exact_state=None):
    """Fix a declaration before any comparison: refuses unknown, uncovered or duplicate groups and an undeclared
    ``exact_state`` that a group needs, without reading any battle input."""
    names = _check_groups(groups)
    _check_exact_state(names, exact_state)
    masks = _plan_masks(names)
    return OraclePlan(names, exact_state, MappingProxyType(masks), _plan_digest(names, exact_state, masks))


def _checked_plan(plan):
    if type(plan) is not OraclePlan:
        raise OracleRefusal('ORACLE_PLAN', 'an OraclePlan from make_plan is required (the masks are fixed first)')
    names = _check_groups(plan.groups)
    _check_exact_state(names, plan.exact_state)
    masks = _plan_masks(names)
    if (not isinstance(plan.masks, Mapping) or set(plan.masks) != set(masks)
            or any(type(plan.masks[f]) is not np.ndarray or plan.masks[f].dtype != np.bool_
                   or plan.masks[f].shape != masks[f].shape or not np.array_equal(plan.masks[f], masks[f])
                   for f in masks)
            or plan.plan_sha256 != _plan_digest(names, plan.exact_state, masks)):
        raise OracleRefusal('ORACLE_PLAN', 'the plan\'s masks or digest do not match its declared groups')
    return names, masks


@dataclass(frozen=True)
class OracleView:
    """One observer's oracle answer. ``view`` is the reducer's oracle record (``fields``: name -> (values, mask);
    ``blocks``: empty) with exactly the plan's masks; ``absent`` (field -> bool array) marks the asserted cells whose
    derived value is a zero/False absence; ``consumed_sha256`` binds exactly the inputs it read."""
    observer_side: int
    plan: OraclePlan
    view: Mapping
    absent: Mapping
    consumed_sha256: str


def consumed_sha256(observer_side, channel, request, plan_sha256):
    """SHA-256 of the canonical JSON of everything the oracle read for one answer: the observer, its channel, its own
    request and the plan digest."""
    if isinstance(request, (str, bytes)):
        request = json.loads(request)
    return _sha256_json(dict(schema=SCHEMA, observer_side=observer_side, channel=list(_lines(channel)),
                             request=request, plan_sha256=plan_sha256))


def derive(observer_side, channel, request, plan):
    """The oracle's cells for one decision of ``observer_side``: ``channel`` is that observer's protocol channel up
    to the decision, ``request`` its own request as the simulator sent it, ``plan`` the declaration from
    ``make_plan``. Raises ``OracleRefusal`` for any input or plan it cannot answer; never answers partially."""
    names, masks = _checked_plan(plan)
    fold = _fold(observer_side, channel)
    own = _own(request, observer_side)
    cells = _Cells()
    for name in names:
        _WRITERS[name](cells, fold, own, plan.exact_state)
    fields, absent = {}, {}
    for field in FIELDS:
        mask = masks.get(field, np.zeros(FIELDS[field][0], bool))
        written = cells.written[field]
        if (written & ~mask).any():
            raise OracleRefusal('ORACLE_WRITER_SCOPE', f'{field}: a writer wrote '
                                                       f'{int((written & ~mask).sum())} cell(s) outside the plan')
        if (mask & ~written).any():
            raise OracleRefusal('ORACLE_UNDERIVED', f'{field}: {int((mask & ~written).sum())} declared cell(s) were '
                                                    f'not derived by any writer')
        if field in masks:
            dtype = FIELDS[field][1]
            asserted = np.ascontiguousarray(np.where(mask, cells.values[field], np.zeros((), dtype)).astype(dtype))
            fields[field] = (asserted, np.array(mask, bool, copy=True))
            # id fields (token roles) carry ids, where 0 is a value, not an absence
            absent[field] = mask & (asserted == 0) if dtype.kind in 'fb' else np.zeros(mask.shape, bool)
    return OracleView(observer_side, plan, MappingProxyType({'fields': fields, 'blocks': {}}),
                      MappingProxyType(absent), consumed_sha256(observer_side, channel, request, plan.plan_sha256))


# ---- coverage of the reducer's whole view ---------------------------------------------------------------------------
def covered_masks():
    """field -> the union of every covered group's cells (all fields, zeros where nothing is covered)."""
    out = {field: np.zeros(shape, bool) for field, (shape, dtype) in FIELDS.items()}
    for name in GROUPS:
        out[GROUPS[name].field] |= group_mask(name)
    return out


def uncovered_regions():
    """name -> (field, mask, reason) for every NON-EMPTY region of cells that no covered group asserts."""
    covered = covered_masks()
    out = {}
    for name, (field, rows, reason) in _UNCOVERED_REGION_SPECS.items():
        mask = _region_mask(field, rows, None) & ~covered[field]
        if mask.any():
            out[name] = (field, mask, reason)
    return out


def whole_view_refusal():
    """The named refusal for the B07 whole-view cases, or ``None`` when every compared cell is covered."""
    regions = uncovered_regions()
    if not regions:
        return None
    return OracleRefusal('ORACLE_WHOLE_VIEW_NOT_COVERED',
                         f'cases {list(B07_WHOLE_VIEW_CASES)} need every compared cell asserted; uncovered regions: '
                         + '; '.join(f'{name} ({field}, {int(mask.sum())} cells): {reason}'
                                     for name, (field, mask, reason) in regions.items()))


def derive_whole_view(observer_side, channel, request, *, exact_state):
    """The whole-view answer for the B07 cases: refuses with ``ORACLE_WHOLE_VIEW_NOT_COVERED`` while any compared
    cell is uncovered, otherwise derives every group."""
    refusal = whole_view_refusal()
    if refusal is not None:
        raise refusal
    return derive(observer_side, channel, request, make_plan(tuple(GROUPS), exact_state=exact_state))


def parity_facts(groups=T1_GROUPS):
    """The covered groups as plain fact descriptions (name, field, rows, columns): the shape of the reducer's
    ``OracleFact``, for the batch that appends targeted ``ParityCase`` entries (PV7). They EXTEND the B07 whole-view
    cases and never replace them. Refuses uncovered groups."""
    return tuple(dict(name='oracle.' + name, field=GROUPS[name].field, rows=GROUPS[name].rows,
                      columns=GROUPS[name].columns) for name in _check_groups(groups))


# ---- the capture producer's entry point (gpu_engine/proof_capture.py, Recorder._view and resolve_oracle) -------------
# The exact context the producer hands the oracle for one VIEW boundary. It never carries the simulator snapshot, the
# device state or the other side's stream; a context with any other key is refused (the visibility boundary).
CONTEXT_KEYS = frozenset({'step_id', 'observer', 'request_line', 'packet', 'owning_lines', 'declaration',
                          'table_selection', 'case_ids'})
REQUEST_PREFIX = '|request|'
# The covered groups whose answer needs nothing beyond the channel and the own request. ``substitute`` is left out
# because it needs the run's ``exact_state`` feature mask, which the producer's declaration (a v6 declaration, or None)
# does not carry; a run that declares it builds ``ExpectedView(T1_GROUPS, exact_state=...)`` instead.
DEFAULT_GROUPS = tuple(name for name in GROUPS if name != 'substitute')


def _check_v6_declaration(declaration):
    """The producer's declaration: None (v5 only) or a v6 declaration object exposing ``v6_blocks``. The oracle
    derives no v6 block, so a declaration with blocks is refused by name rather than answered without them."""
    if declaration is None:
        return
    blocks = getattr(declaration, 'v6_blocks', None)
    if isinstance(blocks, (str, bytes)) or not isinstance(blocks, Sequence):
        raise OracleRefusal('ORACLE_DECLARATION', 'the declaration must be None or a v6 declaration with v6_blocks')
    if blocks:
        keys = [str(getattr(block, 'v6_key', '?')) for block in blocks]
        raise OracleRefusal('ORACLE_V6_BLOCKS_NOT_COVERED', f'declared blocks {keys}: {NOT_COVERED["v6_blocks"]}')


def _producer_inputs(ctx):
    """(observer side, channel, literal request JSON text, case ids) from the producer's context.

    The observer is the side (0: p1, 1: p2). The own request is the literal ``|request|`` line, passed to ``derive``
    separately; the parsed packet must be that line's JSON, and the line must be the last request in the observer's
    owning lines. Every ``|request|`` line is stripped from the channel ``derive`` folds (the fold refuses them)."""
    if not isinstance(ctx, Mapping) or set(ctx) != CONTEXT_KEYS:
        got = sorted(str(key) for key in ctx) if isinstance(ctx, Mapping) else type(ctx).__name__
        raise OracleRefusal('ORACLE_CONTEXT', f'exactly the producer context keys {sorted(CONTEXT_KEYS)} are '
                                              f'required (never a snapshot), got {got}')
    observer = ctx['observer']
    if type(observer) is not int or observer not in (0, 1):
        raise OracleRefusal('ORACLE_OBSERVER', 'the context observer must be 0 (p1) or 1 (p2)')
    line = ctx['request_line']
    if type(line) is not str or not line.startswith(REQUEST_PREFIX):
        raise OracleRefusal('ORACLE_REQUEST', 'the context request_line must be the literal |request| line')
    text = line[len(REQUEST_PREFIX):]
    try:
        literal = json.loads(text)
    except ValueError as error:
        raise OracleRefusal('ORACLE_REQUEST', f'the request line is not JSON: {error}') from None
    if ctx['packet'] != literal:
        raise OracleRefusal('ORACLE_REQUEST_MISMATCH', 'the parsed packet is not the literal request line\'s JSON')
    owning = _lines(ctx['owning_lines'])
    requests = [entry for entry in owning if entry.startswith(REQUEST_PREFIX)]
    if not requests or requests[-1] != line:
        raise OracleRefusal('ORACLE_REQUEST_NOT_OWNED', 'the request line is not the last |request| line of the '
                                                        'observer\'s owning lines')
    channel = tuple(entry for entry in owning if not entry.startswith(REQUEST_PREFIX))
    case_ids = ctx['case_ids']
    if (isinstance(case_ids, (str, bytes)) or not isinstance(case_ids, Sequence)
            or any(type(case) is not str for case in case_ids)):
        raise OracleRefusal('ORACLE_CONTEXT', 'the context case_ids must be a sequence of case id strings')
    return observer, channel, text, tuple(case_ids)


class ExpectedView:
    """The capture producer's oracle callable: ``proof_capture.Recorder`` calls it with one VIEW context and records
    its return value as the step's oracle record (``{'fields': {name: (values, mask)}, 'blocks': {}}``, exactly what
    the capture checks in ``Recorder._oracle_view`` and writes into the step's tensors).

    The plan is built ONCE, here, before any context is seen: the targeted ``groups`` with the run's ``exact_state``
    (``self.plan``), and, when ``exact_state`` is declared, the whole-view plan over every covered group
    (``self.whole_view_plan``). A context whose case ids include a B07 whole-view case is answered with the whole-view
    plan, and is refused with ``ORACLE_WHOLE_VIEW_NOT_COVERED`` while any compared cell is uncovered (PV3's
    ``whole_view_refusal``). ``identity`` names the plan digest; the producer binds it as the oracle's identity.

    The context's ``declaration`` is checked on every call (v6 blocks are refused by name); ``table_selection`` and
    ``step_id`` are not read (no covered group consumes a table). Every problem raises ``OracleRefusal``."""

    def __init__(self, groups=DEFAULT_GROUPS, *, exact_state=None):
        self.plan = make_plan(groups, exact_state=exact_state)
        self.whole_view_plan = (make_plan(tuple(GROUPS), exact_state=exact_state) if type(exact_state) is bool
                                else None)
        self.identity = f'{__name__}.ExpectedView:{self.plan.plan_sha256}'

    def answer(self, ctx):
        """The full ``OracleView`` (with ``absent`` and ``consumed_sha256``) for one producer context."""
        observer, channel, request, case_ids = _producer_inputs(ctx)
        _check_v6_declaration(ctx['declaration'])
        plan = self.plan
        if set(case_ids) & set(B07_WHOLE_VIEW_CASES):
            refusal = whole_view_refusal()
            if refusal is not None:
                raise refusal
            if self.whole_view_plan is None:
                raise OracleRefusal('ORACLE_DECLARATION_REQUIRED', 'a whole-view case needs the run\'s exact_state '
                                                                   'declared when the oracle is built')
            plan = self.whole_view_plan
        return derive(observer, channel, request, plan)

    def __call__(self, ctx):
        answer = self.answer(ctx)
        return {'fields': dict(answer.view['fields']), 'blocks': {}}


# The default the capture producer resolves (``proof_capture.resolve_oracle``: ``gpu_engine.proof_oracle.expected_view``).
expected_view = ExpectedView()
