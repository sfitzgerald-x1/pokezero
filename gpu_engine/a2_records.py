"""Shared record types of the December observation-parity check (stdlib only).

Every reader view, simulator anchor, ownership row and evaluator uses these types. This module imports no fold, hook,
encoder or simulator module, so anchors and evaluators can import it without importing a reader.

Schema version 1.4 (1.1: ActiveFacts, PublicFacts.active; step = the request decided at the boundary;
1.2: PublicFacts.sleep_clause; 1.3: opponent belief and set-posterior facts on MonFacts;
1.4: typed view/carry facts: MonFacts.move_buckets (all 16 raw move buckets with exact binary validity),
MonFacts.status_token (emitted CATEGORY_SECONDARY id and label), MonFacts.token, MonFacts.token_ambiguous,
MonFacts.carry_present; ActiveFacts.token_ambiguous; PublicFacts.kind ('view' | 'carry')).

Readers:
- D: the device training path, the same callables the training collectors call;
- W: the wire owning fold, i.e. each seat's own channel folded by the owner encoder;
- P: the Python belief ledger over the same owner channel and request.
"""
import json
from typing import NamedTuple

SCHEMA_BOUNDARY = 'pokezero.a2.boundary.v1'
SCHEMA_OWNERSHIP = 'pokezero.a2.ownership.v1'
SCHEMA_ANCHOR = 'pokezero.a2.anchor.v1'
SCHEMA_DECISION = 'pokezero.a2.decision.v1'
SCHEMA_PAIR = 'pokezero.a2.pair.v1'
SCHEMA_MANIFEST = 'pokezero.a2.manifest.v1'
# One combined row per (source, pair|case, step, seat): Stage 1 ownership, the decision class and the first
# differences. It replaces separate ownership and decision files; the join key is ROW_KEY.
SCHEMA_ROW = 'pokezero.observation_parity_row.v1'
ROW_KEY = ('source', 'case', 'step', 'seat')
READERS = ('D', 'W', 'P')          # device training path, wire owning fold, Python ledger
CLASSES = ('COMPARED', 'OWNERSHIP_DIFF', 'W_REFUSED', 'P_REFUSED', 'D_ERROR',
           'POST_DIVERGENCE', 'GAME_IDENTITY_REFUSED', 'NOT_REQUESTED_BOTH', 'TERMINAL_BOUNDARY')
# D request kind, as field categorical 0 encodes it (engine_device_observation request categories).
DEV_KINDS = ('done', 'no_legal', 'forced', 'ordinary')
# Simulator request kind, derived from the seat's request alone.
SIM_KINDS = ('none', 'wait', 'force_switch', 'active')
FACT_KINDS = ('view', 'carry')


class MonFacts(NamedTuple):       # ONE reader's public view of ONE Pokemon, by the OBSERVER seat
    physical: int                 # simulator physical index 0..5 of this Pokemon on its side (mapped, not public slot)
    species: str                  # toid
    moves: tuple                  # ((move_id:str, charged_uses:int), ...) in reveal order: the reader's RAW charge ledger
    pp_cols: tuple                # model-visible OPP_MOVE_PP_OFFSET+i values aligned with `moves` (float, or None where not written)
    pp_valid_cols: tuple          # OPP_MOVE_PP_VALID_OFFSET+i, aligned (bool, or None)
    copied_slots: tuple           # move ids the reader knows to be copied (Transform/Mimic); anchor excludes ONLY these slots
    item_held_col: object         # ITEM_HELD column value, or None if the frozen manifest says this role/recipe writes none
    shown_item: str               # historically revealed item id, '' if never revealed
    item_removed: bool            # the reader's removed/consumed flag
    knocked_mark: object          # the reader's knocked-off mark (bool), None if the reader keeps none
    sleep_raw: tuple              # (sleep_turns:int, skipped:int, rest:bool, pending:int) carry-level counters
    sleep_cols: tuple             # (SLEEP_TURNS, REST_SLEEP, WAKE_KNOWN) model column values (float)
    status: str                   # retained carry status: '', 'slp', 'par', ... (never overwritten by request)
    # 1.3, filled for OPPONENT Pokemon (None elsewhere); lanes are the catalog's source-order variant lanes:
    belief_hard: object = None    # sorted tuple of lanes set in the raw hard mask
    visible_hard: object = None   # the same, from the visible cached copy
    belief_effective: object = None  # the materialised effective lanes
    belief_pin: object = None     # {'active': bool, 'lanes': tuple}
    visible_pin: object = None    # {'active': bool, 'lanes': tuple}
    belief_conflicts: object = None  # int
    law_posterior: object = None  # {'token', 'support', 'weights', 'prior', 'prior_valid_count', 'support_count',
                                  #  'conflict', 'reason'} from the set-posterior tail token of this Pokemon (D/W only)
    # 1.4, typed view/carry facts:
    move_buckets: object = None   # 16-tuple of {'category': int, 'label': str, 'raw_valid': float, 'fraction': float}, or None
    status_token: object = None   # {'id': int, 'label': str} decoded from CATEGORY_SECONDARY, or None when no view
    token: object = None          # unique matched token index in view, or None
    token_ambiguous: bool = False # True on 1-to-many or many-to-1 token<->physical mapping ambiguity (FAIL fact)
    carry_present: bool = True    # True when this MonFacts comes from the reader's retained carry; False for view-only unseen own bench


class ActiveFacts(NamedTuple):    # ONE reader's view of ONE side's ACTIVE Pokemon, by the OBSERVER seat
    species_forme: str            # the PRIMARY category on that active's token, decoded to its species toid ('' if unwritten)
    types: tuple                  # (TYPE_1, TYPE_2) categories decoded to type toids; '' where unwritten ('fire', '')
    volatiles: tuple              # sorted public volatile names on the reader's carry
    encore_elapsed: object        # the carry's Encore turns so far; None if the reader keeps none
    legal: tuple                  # OBSERVER'S OWN SIDE ONLY: sorted 'move:<id>' / 'switch:<species>' decoded from the reader's
                                  # own emitted action tokens, legal_action_mask and switch_targets; () on opponent side
    encore_col: object = None     # the ENCORE_TURNS numeric on that token (float), None if not written
    carry_types: object = None    # the carry's live types as a toid pair, None if not kept
    token_ambiguous: bool = False # True if multiple tokens on this side had ACTIVE > 0 (FAIL fact)


class PublicFacts(NamedTuple):    # one reader, one observer seat, at one boundary
    reader: str                   # 'D' | 'W' | 'P'
    observer: int                 # 0 | 1
    opponent: tuple               # 6 entries indexed by the OPPONENT's physical index: MonFacts or None (never seen)
    own: tuple                    # 6 entries for the observer's own side (same type); own PP/sleep as the reader shows them
    own_move_pp_fraction: tuple   # MOVE_PP_FRACTION on action lanes 13..16 (float or None if lane empty)
    refusal: object               # None, or {'reason': str, 'first_step': int} (sticky)
    active: object = None         # (ActiveFacts for side 0, ActiveFacts for side 1); None for a side with no active
    sleep_clause: object = None   # pair indexed by the VICTIM side s of (holder, victims), as the reader stores them:
                                  # holder = the reader's holder for inducing side 1-s, mapped to side s's STABLE
                                  # physical index, or -1; victims = six bools indexed by side s's stable physical
                                  # index, True where the reader's victim flag is set (a2_facts.sleep_clause: rules)
    kind: str = 'view'            # 'view' when this seat emitted a view (PR), 'carry' when carry-only (PW/NT/NS)


class Boundary(NamedTuple):       # one request boundary of one game (bridge pair or witness case)
    source: str                   # 'bridge' | 'witness'
    case: str                     # 'pair:<p>' or '<scenario>/<case_id>'
    step: int                     # index of the request DECIDED here (the gate driver's request index): the initial
                                  # boundary is 0, the boundary after request k is applied is k+1, and the terminal
                                  # boundary is request_steps
    battle: dict                  # simulator serialized battle at this boundary (bridge_snapshot['battle'])
    requests: tuple               # (p1_request|None, p2_request|None), the JSON the simulator sent at this boundary
    owner_lines: tuple            # (p1_new_lines, p2_new_lines): owner-channel lines since the previous boundary
    physical_species: tuple       # ((6 toids), (6 toids)): the simulator's physical order per side
    dev_rows: tuple               # (bool, bool): the D training path emits a training row for this seat
    dev_kind: tuple               # (int, int): D request kind (0 done, 1 no legal, 2 forced, 3 ordinary)
    dev_legal: tuple              # per seat, sorted identity strings: 'move:<id>' / 'switch:<species>'
    facts: dict                   # {'D': (PublicFacts p1-obs, PublicFacts p2-obs), 'W': (...), 'P': (...)}
    divergence: object            # None, or the gate comparator's first divergence (fields) at or before this step


def check_class(name):
    """The name when it is one of CLASSES; anything else refuses."""
    if name not in CLASSES:
        raise ValueError(f'unknown decision class {name!r}')
    return name


def sim_seat(request):
    """(requested, wait, force_switch, kind) of one seat from the simulator's own request JSON (None = no request).

    A seat is requested when it has a request that is not `wait: true`. `forceSwitch` is true when any entry of the
    request's forceSwitch list is true. Kind is one of SIM_KINDS."""
    if request is None:
        return False, False, False, 'none'
    if not isinstance(request, dict):
        raise ValueError('simulator request must be a JSON object or None')
    if request.get('wait'):
        return False, True, False, 'wait'
    force = request.get('forceSwitch')
    forced = bool(force) and any(bool(x) for x in (force if isinstance(force, (list, tuple)) else [force]))
    return True, False, forced, ('force_switch' if forced else 'active')


def canonical_line(row):
    """One canonical JSON line (sorted keys, no spaces, ASCII, no NaN) with its trailing newline."""
    return json.dumps(row, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False) + '\n'


def to_jsonable(value):
    """NamedTuples as dicts of their fields (recursively), tuples as lists; for writing records."""
    if isinstance(value, tuple) and hasattr(value, '_fields'):
        return {k: to_jsonable(getattr(value, k)) for k in value._fields}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    return value
