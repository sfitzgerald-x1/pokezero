"""Proof-lane batch PV2 (amended): the Gen 3 family table gpu_engine/proof_families.json.

The table is the pinned family/branch/scenario specification the design review (section 3) asks for. Its core fields
are the verifier's family-table format (gpu_engine/mechanic_proof_verify.py, schema
pokezero.mechanic_proof.families.v1); everything the review added sits under a top-level 'spec' object and a per-family
'spec' object.

Stdlib only, plus gpu_engine.ported and gpu_engine.mechanic_proof_verify (both stdlib only). Each check is a pure
function that returns a list of problems. Every test runs it on the committed table (expecting none) and on mutated
copies (negative controls expecting the named problem).

What is enforced:
- the key universe: 370 move keys (354 + the 16 typed Hidden Power keys), 76 ability keys, 62 item keys (61 battle
  items + #noeffect), each assigned exactly once (a family member, or Helping Hand / Follow Me in the doubles-only
  exception); no riders: every ability and item is a member of one owner family of its own kind (review decision 6);
- every member records one executed simulator-coupled lane with both observer views ('NUM+P1+P2') and a riding basis;
  only REPRESENTATIVE members are representatives, DEFINITION_IDENTITY / REVIEWED_EQUIVALENCE need citations, and
  every ability and item member carries its four separately checkable obligations (control, numerical, reveal,
  downstream);
- the merged equivalence review (EQ1..EQ5, amended by the split decisions EQS1..EQS5 and the Pickup basis ruling): the
  non-representative basis counts are 36 DEFINITION_IDENTITY, 164 REVIEWED_EQUIVALENCE and 0 UNRESOLVED; the UNRESOLVED
  members are exactly the literal list UNRESOLVED_MEMBERS (empty); every cited member carries an equivalence statement
  and path:line engine and sim citations, and no representative or UNRESOLVED member carries a citation;
- the Pickup basis ruling: A-singlesinert's Pickup is REVIEWED_EQUIVALENCE (never DEFINITION_IDENTITY or UNRESOLVED) under
  the sole representative Stench, with each ruled citation and the Endless Battle Clause scope qualification;
- the branch codes: base S F M P U I O H (no R), the extension codes D Y T E W X Z K L, S and O always; every
  unreachable (branch, order) pair names a required branch and a reason, and no branch is unreachable in both orders;
- the named splits: Fly, Dig, Dive, Bounce, Sky Attack, Razor Wind, Skull Bash, Splash and Teleport are each alone in
  their family; D03 families are homogeneous in contact and Gen 3 category and require per-hit survival and faint
  branches; D13a has a witness and a representative for every encoded status; every typed Hidden Power key has an IV
  spread whose Gen 3 derived type (sim/dex.ts:324-358) is its own type;
- cross-family references and conditional re-proofs name real families and real waiting wire batches; the Brick Break,
  Curse, Stick and D08 Lock-On re-proofs are recorded on their owning families, and so is D04a's Bonemerang re-proof
  at W05 (review decision 9), which is MANDATORY now that W05 has landed: the verifier's expected coverage of D04a
  requires it as reproof:W05:<obligation> instead of deferring it (mechanic_proof_verify module docstring, V2);
- status agrees with what gpu_engine.ported admits now (W04 admitted Reflect, Light Screen, Mist and Safeguard, so S24,
  SG-mist and SG-safeguard are TODAY; Gen 3 batch W05 admitted the fifteen multi-hit moves of
  gpu_engine/ported/m01.json, so D03a, D03b, D03c, D04b, SG-triplekick and SG-twineedle are TODAY); waiting families
  name a W04..W27 batch or a declared lettered sub-batch (W + two digits + one lowercase letter, e.g. W03b, W04b);
  Psywave is TODAY by its W03b admission (X23 decided), so no live family is WAIT_OWNER_DECISION: that status stays a
  schema capability, tested on a synthetic owner-decision fixture, and only an owner-decision family may carry
  spec.decision / spec.candidate_wire_batch;
- #noeffect is one key standing for the 54 no-effect names, with Mail separate;
- code review B.2 (order model): spec.order_models gives every family but the owner-decision one an order subject
  (action, holder, entry_handler, residual_event) with its event-order witness (action_lines, entry_lines,
  residual_lines), family-wide and per lane branch; every infeasible (branch, order) cell names a reviewed rule in
  spec.order_infeasibility_rules (reason and simulator citations), and the family's spec.order_unreachable mirrors those
  cells exactly with the rule's reason; every protectable family excludes (P, first) and nothing else is excluded by
  that rule; entry-handler and residual subjects exclude nothing; a branch infeasible in both orders is dropped with
  its rule (S18's P); the withdrawn blanket entry-ability exclusions stay withdrawn;
- code review B.2 (boundaries and classification): spec.member_checks classifies every member's numerical obligation
  (move_row for moves; table with .table.leaf paths that gpu_engine/<table>.py declares, a named non_table witness,
  or await_wire at the family's own wire batch for abilities and items) and lists formula boundary cases with
  simulator citations; the families whose boundaries were read carry them on every member, S17 with the review's
  minimum-power, floor and changed-HP cases;
- the FULL loaded document (no projection: top-level and per-family 'spec' included, and a WAIT_OWNER_DECISION family
  when the synthetic fixture adds one) is accepted by the verifier's own parse_family_table, which assigns exactly
  the table's family members plus the two doubles-only exception members, and reads each family's branches as the
  table lists them.

Gen 3 batch W05 (wave-2 refit on K): the waiting-family fixtures that used D03a (WAIT at W05 before W05 landed) now use
SG-assist, a family that is still WAIT (at W25) with the same shape for these checks: one status / wire_batch pair
that check_wire_batches and the verifier read, no owner-decision metadata, and no admitted member. Each such test also
keeps D03a's history: the same mutation on D03a, TODAY now, is flagged as a TODAY family naming a wire batch. The
unadmitted-member fixture on D04a uses Assist (SG-assist, WAIT at W25; Beat Up until W17 admitted it) instead of
Double Kick, which W05 admits; the
Double Kick case is kept against the pre-W05 admission set.

Run: python -B -m unittest tests.test_gpu_engine_proof_families
"""
from collections import Counter
import copy
import json
from pathlib import Path
import re
import unittest

from gpu_engine import mechanic_proof_verify as mpv
from gpu_engine import ported

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / 'gpu_engine' / 'proof_families.json'

SCHEMA = 'pokezero.mechanic_proof.families.v1'
TOP_KEYS = frozenset(('schema', 'note', 'families', 'spec'))
CORE_KEYS = frozenset(('status', 'wire_batch', 'members', 'representatives', 'branches', 'riders'))
CORE_OPTIONAL = frozenset(('notes',))   # the verifier's only optional family key (mechanic_proof_verify._FAMILY_OPTIONAL)
SPEC_KEYS = frozenset(('census', 'members', 'branches_ext', 'order_unreachable', 'witnesses', 'cross_family',
                       'conditional_reproofs', 'candidate_equivalence', 'varying', 'decision', 'candidate_wire_batch'))
KINDS = ('move', 'ability', 'item')
STATUSES = frozenset(('TODAY', 'WAIT', 'WAIT_OWNER_DECISION'))
# The wire batches a waiting family may name: W04..W27 of the moves plan (W01, W02 and W03 have landed).
WAITING_WIRE_BATCHES = frozenset(f'W{n:02d}' for n in range(4, 28))
# A wire batch id is W + two digits, optionally followed by ONE lowercase letter for a sub-batch (W03b, W04b): the
# mirror of the verifier's _SHORT_WIRE_BATCH. A lettered sub-batch is accepted only when spec.wire_batches declares it.
WIRE_BATCH_ID_RE = re.compile(r'W[0-9]{2}[a-z]?')
SUB_WIRE_BATCH_RE = re.compile(r'W[0-9]{2}[a-z]')
BASE_CODES = frozenset('SFMPUIOH')          # R is unused: review decision 6 leaves no riders
EXT_CODES = frozenset('DYTEWXZKL')
ORDERS = ('first', 'second')
BASIS_VALUES = frozenset(('REPRESENTATIVE', 'DEFINITION_IDENTITY', 'REVIEWED_EQUIVALENCE', 'UNRESOLVED'))
CITED_BASES = frozenset(('DEFINITION_IDENTITY', 'REVIEWED_EQUIVALENCE'))
LANE = 'NUM+P1+P2'
OBLIGATION_KEYS = ('control', 'numerical', 'reveal', 'downstream')
NOEFFECT = '#noeffect'
DOUBLES_ONLY = frozenset(('helpinghand', 'followme'))

# Gen 3 Hidden Power (sim/dex.ts:324-358): the type index is trunc(x * 15 / 63), x summing bit * (iv mod 2) over the
# stats in this order and with these bits.
HP_TYPES = ('Fighting', 'Flying', 'Poison', 'Ground', 'Rock', 'Bug', 'Ghost', 'Steel',
            'Fire', 'Water', 'Grass', 'Electric', 'Psychic', 'Ice', 'Dragon', 'Dark')
HP_STAT_BITS = (('hp', 1), ('atk', 2), ('def', 4), ('spe', 8), ('spa', 16), ('spd', 32))
TYPED_HIDDEN_POWER = frozenset('hiddenpower' + t.lower() for t in HP_TYPES)

D13A_STATUSES = frozenset(('par', 'brn', 'frz', 'psn', 'tox'))
# Review section 3 named splits: each of these moves is alone in its family.
NAMED_SINGLETONS = frozenset(('fly', 'dig', 'dive', 'bounce', 'skyattack', 'razorwind', 'skullbash', 'splash',
                              'teleport'))
# D03 multi-hit moves: contact flag (data/moves.ts flags lines 550, 2677, 3985, 6305, 6352) and Gen 3 special
# category (Grass and Ice are special types: data/mods/gen3/scripts.ts:5-14).
D03_MOVES = frozenset(('armthrust', 'barrage', 'bonerush', 'bulletseed', 'cometpunch', 'doubleslap', 'furyattack',
                       'furyswipes', 'iciclespear', 'pinmissile', 'rockblast', 'spikecannon'))
D03_CONTACT = frozenset(('armthrust', 'cometpunch', 'doubleslap', 'furyattack', 'furyswipes'))
D03_SPECIAL = frozenset(('bulletseed', 'iciclespear'))
# Conditional re-proofs the review requires on their owning families. Gen 3 batch W05 (wave-2 refit, ruling section 5):
# D04a's Bonemerang re-proof at W05 (review decision 9) is required too, and mandatory now that W05 has landed.
REQUIRED_REPROOFS = frozenset((('SG-brickbreak', 'W04'), ('SG-curse', 'W13'), ('I-stick', 'W18'), ('D08', 'W11'),
                               ('D04a', 'W05')))
# The reviewed obligation text of that re-proof (gpu_engine/proof_families.json, D04a spec.conditional_reproofs).
D04A_REPROOF_OBLIGATION = 'Bonemerang re-proof alongside Double Kick (review decision 9)'
FAMILY_COUNT = 245                           # no reviewed split changed the family count (code review B.2)
MEMBER_KEY_COUNT = 506                       # 368 family move keys + 76 abilities + 62 item keys

# The merged equivalence review (five equivalence files, EQ1..EQ5): the basis of every non-representative member
# after the merge. Per file (DEFINITION_IDENTITY / REVIEWED_EQUIVALENCE / UNRESOLVED): EQ1 1/34/10, EQ2 20/15/10,
# EQ3 10/24/11, EQ4 5/19/20, EQ5 0/35/9; 223 members in all.
# Amended by the 60 split decisions (EQS1..EQS5) on the 60 UNRESOLVED members: 36 ATTACH (REVIEWED_EQUIVALENCE) and
# 23 NEW_REPRESENTATIVE (the member leaves the non-representative count), 1 STILL_UNRESOLVED. Per file
# (REVIEWED_EQUIVALENCE +, new representatives, UNRESOLVED -): EQS1 +4/6/-10, EQS2 +6/4/-10, EQS3 +8/3/-11,
# EQS4 +15/5/-20, EQS5 +3/5/-8. DEFINITION_IDENTITY 36, REVIEWED_EQUIVALENCE 127 + 36 = 163, UNRESOLVED 60 - 59 = 1;
# 200 non-representative members (223 - 23) and 306 representatives (283 + 23), 506 in all.
# Amended by the Pickup basis ruling (GEN3-PICKUP-BASIS-RULING, 2026-12-23) on the one STILL_UNRESOLVED member of EQS5:
# Pickup is REVIEWED_EQUIVALENCE with Stench for ordinary Gen 3 singles mechanics, terminal Endless Battle Clause
# adjudication excepted. REVIEWED_EQUIVALENCE 163 + 1 = 164, UNRESOLVED 1 - 1 = 0; DEFINITION_IDENTITY 36, the 200
# non-representative members, the 306 representatives and the 506 total are unchanged.
MERGED_BASIS_COUNTS = {'DEFINITION_IDENTITY': 36, 'REVIEWED_EQUIVALENCE': 164, 'UNRESOLVED': 0}
REPRESENTATIVE_COUNT = 306
# Every member the review did not show equivalent to its family's representatives, with its family. Each keeps
# the full case set until a reviewed amendment adds a representative or a split; none carries a citation.
# Empty since the Pickup basis ruling: Pickup was the last one (split decision EQS5: STILL_UNRESOLVED until then).
UNRESOLVED_MEMBERS = ()
# What the Pickup basis ruling requires of the record: the removed residual, its removal, and the Endless Battle Clause
# code that still reads the ability; the engine's no-op admission; and the scope the equivalence statement must state.
PICKUP_FAMILY, PICKUP_REPRESENTATIVE = 'A-singlesinert', 'stench'
PICKUP_SIM = ('data/abilities.ts:3262-3271', 'data/mods/gen4/abilities.ts:347-352', 'sim/battle.ts:1888-1936')
PICKUP_ENGINE = ('gpu_engine/ported/b00_baseline.json:289',)
PICKUP_SCOPE = ('Representative stench', 'ordinary Gen 3 singles mechanics equivalence only',
                'not equivalence across terminal Endless Battle Clause adjudication', 'sim/battle.ts:1888-1936',
                'real pickup identifier is therefore preserved')
CITATION_FIELDS = ('equivalence', 'engine', 'sim')
# The verifier's path:line citation form for 'engine' and 'sim' (mechanic_proof_verify._CITATION, searched).
CITATION_RE = re.compile(r'[A-Za-z0-9_][A-Za-z0-9_./\-]*\.[A-Za-z0-9]+:[0-9]+')
# W04 (gpu_engine/ported/m05.json) admits Reflect, Light Screen, Mist and Safeguard: their families are TODAY.
W04_ADMITTED_FAMILIES = ('S24', 'SG-mist', 'SG-safeguard')
# Gen 3 batch W05 (gpu_engine/ported/m01.json) admits these fifteen multi-hit moves; their six families are TODAY.
W05_MOVES = frozenset(('armthrust', 'barrage', 'bonerush', 'bulletseed', 'cometpunch', 'doublekick', 'doubleslap',
                       'furyattack', 'furyswipes', 'iciclespear', 'pinmissile', 'rockblast', 'spikecannon', 'triplekick',
                       'twineedle'))
W05_ADMITTED_FAMILIES = ('D03a', 'D03b', 'D03c', 'D04b', 'SG-triplekick', 'SG-twineedle')
# Gen 3 wave 4: the families W09 (gpu_engine/ported/i1.json), W14 (m09c.json) and W16 (m09d.json) turn TODAY. Rage is wired
# by W14 but not admitted, so SG-rage still waits at W14.
WAVE4_ADMITTED_FAMILIES = {
    'W09': ('I-cureberry', 'I-leppaberry', 'I-persimberry'),
    'W14': ('S25', 'SG-charge'),
    'W16': ('SG-spitup', 'SG-stockpile', 'SG-swallow'),
}
WAVE4_MEMBERS = {
    'W09': frozenset(('cheriberry', 'chestoberry', 'pechaberry', 'rawstberry', 'aspearberry', 'persimberry', 'leppaberry')),
    'W14': frozenset(('charge', 'mudsport', 'watersport')),
    'W16': frozenset(('stockpile', 'spitup', 'swallow')),
}
WAVE4_STILL_WAITING = {'W09': (), 'W14': (), 'W16': ()}
# Gen 3 batch W06 (gpu_engine/ported/m03.json) admits Thrash, Outrage, Petal Dance (D10), Rollout, Ice Ball (S21), Defense
# Curl, Uproar and Bide: their families are TODAY.
W06_ADMITTED_FAMILIES = ('D10', 'S21', 'SG-bide', 'SG-defensecurl', 'SG-uproar')
# Gen 3 batch W24 (gpu_engine/ported/m10.json): the families its admissions complete.
W24_ADMITTED_FAMILIES = ('S19', 'SG-recycle', 'I-mail')
# Gen 3 batch W10 (gpu_engine/ported/m08.json) and batch W11 (gpu_engine/ported/m09a.json): their families are TODAY.
W10_ADMITTED_FAMILIES = ('SG-disable', 'SG-grudge', 'SG-imprison', 'SG-spite', 'SG-taunt', 'SG-torment')
W11_ADMITTED_FAMILIES = ('S22', 'S23', 'SG-minimize')
# Gen 3 batch W21 (gpu_engine/ported/i4.json): each admitted item and the gpu_engine/held_extra.py leaf that carries it.
W21_ITEM_LEAVES = {'brightpowder': 'evasion_item', 'laxincense': 'evasion_item', 'machobrace': 'macho_brace',
                   'quickclaw': 'quick_claw', 'focusband': 'focus_band', 'kingsrock': 'kings_rock',
                   'shellbell': 'shell_bell'}
# The waiting-family fixture of the wire-batch tests (D03a's role until W05, SG-magiccoat's until W27): still WAIT, at
# W25, no admitted member, no owner-decision metadata.
WAITING_FIXTURE, WAITING_FIXTURE_BATCH = 'SG-assist', 'W25'
# Gen 3 batch W17 (gpu_engine/ported/m11d.json) admits the five special-damage moves; their four families are TODAY.
W17_MOVES = frozenset(('lowkick', 'furycutter', 'highjumpkick', 'jumpkick', 'beatup'))
W17_ADMITTED_FAMILIES = ('S20', 'SG-lowkick', 'SG-furycutter', 'SG-beatup')
# The unadmitted-member fixture of the status test (Double Kick's role until W05, Beat Up's until W17): Assist, WAIT at
# W25.
UNADMITTED_MOVE, UNADMITTED_MOVE_FAMILY = 'assist', 'SG-assist'
# The spec keys only a WAIT_OWNER_DECISION family may carry (mechanic_proof_verify._FAMILY_SPEC_OWNER_DECISION).
OWNER_DECISION_SPEC_KEYS = frozenset(('decision', 'candidate_wire_batch'))
# X23 is decided and W03b admits Psywave (gpu_engine/ported/m11a_psywave.json:3, :5): SG-psywave is TODAY, and no live
# family is WAIT_OWNER_DECISION. The status stays a schema capability, exercised on a synthetic fixture that turns this
# waiting, non-protectable single-move family (WAIT at W25) into an owner-decision family (SG-psychup's role until W26
# admitted Psych Up).
SYNTHETIC_OWNER_DECISION, SYNTHETIC_OWNER_DECISION_MOVE = 'SG-metronome', 'metronome'
# Gen 3 batch W26 (gpu_engine/ported/m13.json) admits these eight moves; each is its own TODAY family.
W26_MOVES = frozenset(('camouflage', 'conversion', 'conversion2', 'mimic', 'psychup', 'roleplay', 'sketch', 'skillswap'))
W26_ADMITTED_FAMILIES = tuple('SG-' + move for move in sorted(W26_MOVES))
PSYWAVE_DIFFERENCE = 'G3-PSYWAVE-INTEGER-SUBSTITUTE'
PROTECTABLE_MODELLED_COUNT = 100             # 99 before the Psywave decision, plus SG-psywave

# Code review B.2: the order model, the reviewed infeasibility rules, and the per-member numerical classification.
ORDER_SPEC_KEYS = frozenset(('order_subjects', 'order_witnesses', 'order_infeasibility_rules', 'numerical_classes',
                             'boundary_rule', 'order_models', 'member_checks'))
SUBJECT_WITNESS = {'action': 'action_lines', 'holder': 'action_lines', 'entry_handler': 'entry_lines',
                   'residual_event': 'residual_lines'}
SUBJECTS_BY_KIND = {'move': frozenset(('action', 'residual_event')),
                    'ability': frozenset(('holder', 'entry_handler', 'residual_event')),
                    'item': frozenset(('holder', 'residual_event'))}
BOTH_ORDERS_SUBJECTS = frozenset(('entry_handler', 'residual_event'))   # no infeasible cell by their definition
MODEL_KEYS = frozenset(('subject', 'witness'))
MODEL_OPTIONAL = frozenset(('branches', 'infeasible', 'dropped', 'note'))
PROTECT_RULE = 'protect_precedes'
NUMERICAL_CLASSES = frozenset(('move_row', 'table', 'non_table', 'await_wire'))
LEAF_RE = re.compile(r'^\.([a-z_]+)\.([a-z0-9_]+)$')
SIM_CITE_RE = re.compile(r'^(data|sim)/[A-Za-z0-9_./-]+\.ts:\d+(-\d+)?$')
# Entry abilities: their former blanket (S, second) exclusions are withdrawn (review B.2 on :111 and :115).
ENTRY_HANDLER_FAMILIES = frozenset(('A-drizzle', 'A-drought', 'A-intimidate', 'A-sandstream', 'A-trace'))
# The reviewed non-protect infeasibility cells, family by family (branch, order, rule).
REVIEWED_CELLS = {
    'S10': {('S', 'second', 'protect_last_fails'), ('Y', 'second', 'protect_last_fails'),
            ('T', 'second', 'protect_last_fails')},
    'SG-endure': {('S', 'second', 'endure_last_fails'), ('Y', 'second', 'endure_last_fails'),
                  ('T', 'second', 'endure_last_fails')},
    'S18': {('S', 'first', 'counter_needs_prior_hit'), ('M', 'first', 'counter_needs_prior_hit'),
            ('U', 'first', 'counter_needs_prior_hit')},
    'SG-focuspunch': {('F', 'first', 'focus_needs_prior_hit')},
    'SG-pursuit': {('W', 'second', 'pursuit_precedes_switch')},
}
# Families whose formula boundaries were read from the simulator: every member must carry boundary cases.
BOUNDARY_FAMILIES = frozenset(('A-pinch', 'A-roughskin', 'D05', 'D06', 'D08', 'I-leftovers', 'I-pinch', 'S05', 'S06',
                               'S15', 'S16', 'S17', 'SG-bellydrum', 'SG-endeavor', 'SG-facade', 'SG-falseswipe',
                               'SG-painsplit', 'SG-struggle', 'SG-substitute', 'SG-superfang'))
# The review's S17 examples, each required as a boundary case of both members.
S17_CASES = ('minimum base power', 'floor boundary', 'HP changed before execution')


def load_table():
    return json.loads(TABLE.read_text(encoding='ascii'))


def admitted_now():
    """What the ported list admits on this tree, by kind (the 54 no-op items are #noeffect's names, not keys)."""
    plist = ported.PORTED
    return {'move': set(plist.moves), 'ability': set(plist.abilities),
            'item': set(plist.items) - set(ported.GEN3_NOEFFECT_ITEMS)}


def refs(fam, field='members'):
    return [(r['kind'], r['key']) for r in fam[field]]


def placements(doc):
    """[(kind, key, where)] for every key the table places: family members and exception members."""
    out = []
    for fid, fam in doc['families'].items():
        out += [(kind, key, f'family {fid}') for kind, key in refs(fam)]
    for exc in doc['spec']['exceptions']:
        out += [(exc['kind'], key, f"exception {exc['id']}") for key in exc['members']]
    return out


def keys_by_kind(doc):
    return {kind: {k for kd, k, _ in placements(doc) if kd == kind} for kind in KINDS}


def family_of(doc, kind, key):
    return next(fid for fid, fam in doc['families'].items() if (kind, key) in refs(fam))


def required_codes(fam):
    return set(fam['branches']) | set(fam['spec'].get('branches_ext', []))


# ---- Checks -------------------------------------------------------------------------------------------------------


def check_shape(doc):
    problems = []
    if set(doc) != TOP_KEYS:
        problems.append(f'top-level keys {sorted(doc)}, expected {sorted(TOP_KEYS)}')
    if doc.get('schema') != SCHEMA:
        problems.append(f"schema {doc.get('schema')!r}, expected {SCHEMA!r}")
    for fid, fam in doc.get('families', {}).items():
        keys = set(fam)
        if not (CORE_KEYS | {'spec'} <= keys <= CORE_KEYS | CORE_OPTIONAL | {'spec'}):
            problems.append(f'{fid}: family keys {sorted(keys)}')
            continue
        extra = set(fam['spec']) - SPEC_KEYS
        if extra:
            problems.append(f'{fid}: unknown spec keys {sorted(extra)}')
        if 'members' not in fam['spec']:
            problems.append(f'{fid}: spec has no members block')
    return problems


def check_unique(doc):
    problems = []
    where = {}
    for kind, key, place in placements(doc):
        where.setdefault((kind, key), []).append(place)
    for (kind, key), places in sorted(where.items()):
        if len(places) != 1:
            problems.append(f'{kind} {key!r} placed {len(places)} times: {places}')
    for fid, fam in doc['families'].items():
        if fam['riders']:
            problems.append(f'{fid}: has riders {fam["riders"]}; every ability and item needs its own owner family')
    return problems


def check_totals(doc):
    keys = keys_by_kind(doc)
    moves = keys['move'] - TYPED_HIDDEN_POWER
    typed = keys['move'] & TYPED_HIDDEN_POWER
    items = keys['item'] - {NOEFFECT}
    problems = []
    if len(moves) != 354:
        problems.append(f'moves: {len(moves)} distinct keys, expected 354')
    if typed != TYPED_HIDDEN_POWER:
        problems.append(f'typed Hidden Power: missing {sorted(TYPED_HIDDEN_POWER - typed)}')
    if len(keys['move']) != 370 and not problems:
        problems.append(f"move keys: {len(keys['move'])}, expected 370")
    if len(keys['ability']) != 76:
        problems.append(f"abilities: {len(keys['ability'])} distinct keys, expected 76")
    if len(items) != 61:
        problems.append(f'items: {len(items)} distinct keys, expected 61')
    if NOEFFECT not in keys['item']:
        problems.append('the shared no-effect key is not placed')
    universe = doc['spec'].get('universe')
    expected = {'moves': 354, 'hiddenpower_typed': 16, 'move_keys': 370, 'abilities': 76, 'items': 61,
                'item_keys': 62, 'shared_noeffect_key': NOEFFECT}
    if universe != expected:
        problems.append(f'universe block {universe!r} does not state the required totals')
    return problems


def check_item_universe(doc):
    items = keys_by_kind(doc)['item']
    expected = set(ported.GEN3_EFFECT_ITEMS) | {ported.MAIL, ported.SHARED_NOEFFECT_ITEM}
    problems = []
    if items - expected:
        problems.append(f'items outside the Gen 3 battle items: {sorted(items - expected)}')
    if expected - items:
        problems.append(f'Gen 3 battle items not placed: {sorted(expected - items)}')
    if items != set(mpv.ITEM_KEYS):
        problems.append("items differ from the verifier's ITEM_KEYS")
    return problems


def check_covers_ported(doc, admitted):
    """Everything the ported list admits now is placed somewhere (it cannot be admitted and outside the table)."""
    keys = keys_by_kind(doc)
    return [f'admitted {kind}s not in the table: {sorted(admitted[kind] - keys[kind])}'
            for kind in KINDS if admitted[kind] - keys[kind]]


def check_representatives(doc):
    problems = []
    fids = list(doc['families'])
    if fids != sorted(fids):
        problems.append('family ids are not sorted')
    for fid, fam in doc['families'].items():
        members, reps = refs(fam), refs(fam, 'representatives')
        if not reps:
            problems.append(f'{fid}: no representative')
        if len(set(reps)) != len(reps) or len(set(members)) != len(members):
            problems.append(f'{fid}: repeated representative or member')
        outside = sorted(set(reps) - set(members))
        if outside:
            problems.append(f'{fid}: representatives {outside} are not members')
        codes = fam['branches']
        if len(set(codes)) != len(codes) or set(codes) - BASE_CODES:
            problems.append(f'{fid}: branches {codes} are not distinct base codes {sorted(BASE_CODES)}')
        if not {'S', 'O'} <= set(codes):
            problems.append(f'{fid}: branches must include S and O')
        ext = fam['spec'].get('branches_ext', [])
        if len(set(ext)) != len(ext) or set(ext) - EXT_CODES:
            problems.append(f'{fid}: branches_ext {ext} are not distinct extension codes {sorted(EXT_CODES)}')
    return problems


def check_member_specs(doc):
    problems = []
    for fid, fam in doc['families'].items():
        specs = fam['spec'].get('members', {})
        keys = [k for _, k in refs(fam)]
        reps = {k for _, k in refs(fam, 'representatives')}
        if set(specs) != set(keys):
            problems.append(f'{fid}: spec members {sorted(specs)} differ from members {sorted(keys)}')
        non_reps = set(keys) - reps
        if non_reps and not (fam['spec'].get('candidate_equivalence') and fam['spec'].get('varying')):
            problems.append(f'{fid}: has non-representatives but no candidate_equivalence and varying parameters')
        for kind, key in refs(fam):
            spec = specs.get(key)
            if spec is None:
                continue
            if spec.get('lane') != LANE:
                problems.append(f'{fid}: {key!r} lane {spec.get("lane")!r}, expected {LANE!r}')
            basis = spec.get('basis')
            if basis not in BASIS_VALUES:
                problems.append(f'{fid}: {key!r} basis {basis!r}')
            elif (basis == 'REPRESENTATIVE') != (key in reps):
                problems.append(f'{fid}: {key!r} basis {basis} disagrees with the representatives')
            if basis in CITED_BASES and not all(isinstance(spec.get(f), str) and spec[f].strip()
                                                for f in ('equivalence', 'engine', 'sim')):
                problems.append(f'{fid}: {key!r} basis {basis} lacks its equivalence, engine and sim citations')
            obligations = spec.get('obligations')
            if kind == 'move':
                if obligations is not None:
                    problems.append(f'{fid}: move {key!r} carries ability/item obligations')
            elif (not isinstance(obligations, dict) or tuple(sorted(obligations)) != tuple(sorted(OBLIGATION_KEYS))
                  or not all(isinstance(v, str) and v.strip() for v in obligations.values())):
                problems.append(f'{fid}: {kind} {key!r} lacks its four obligations {OBLIGATION_KEYS}')
    return problems


def check_merged_records(doc):
    """The merged equivalence records: the basis counts and the UNRESOLVED list above, verifier-form citations on
    every cited member, and no citation on a representative or an UNRESOLVED member."""
    problems = []
    counts = Counter()
    unresolved = []
    for fid, fam in doc['families'].items():
        reps = {k for _, k in refs(fam, 'representatives')}
        for key, spec in fam['spec'].get('members', {}).items():
            basis = spec.get('basis')
            if key not in reps:
                counts[basis] += 1
            if basis == 'UNRESOLVED':
                unresolved.append((fid, key))
            present = [f for f in CITATION_FIELDS if f in spec]
            if basis in CITED_BASES:
                if not (isinstance(spec.get('equivalence'), str) and spec['equivalence'].strip()):
                    problems.append(f'{fid}: {key!r} basis {basis} has no equivalence statement')
                for f in ('engine', 'sim'):
                    value = spec.get(f)
                    if not isinstance(value, str) or CITATION_RE.search(value) is None:
                        problems.append(f'{fid}: {key!r} {f} {value!r} is not a path:line citation')
            elif present:
                problems.append(f'{fid}: {key!r} basis {basis} carries citations {present}')
    got = {b: counts[b] for b in MERGED_BASIS_COUNTS}
    if got != MERGED_BASIS_COUNTS:
        problems.append(f'non-representative basis counts {got}, expected {MERGED_BASIS_COUNTS}')
    if sum(counts.values()) != sum(MERGED_BASIS_COUNTS.values()):
        problems.append(f'{sum(counts.values())} non-representative members, expected '
                        f'{sum(MERGED_BASIS_COUNTS.values())}')
    if sorted(unresolved) != sorted(UNRESOLVED_MEMBERS):
        problems.append(f'UNRESOLVED members differ: extra {sorted(set(unresolved) - set(UNRESOLVED_MEMBERS))}, '
                        f'missing {sorted(set(UNRESOLVED_MEMBERS) - set(unresolved))}')
    return problems


def check_pickup_ruling(doc):
    """The Pickup basis ruling: Pickup keeps its own key as a cited REVIEWED_EQUIVALENCE member under the sole
    representative Stench, with every ruled citation and the Endless Battle Clause scope qualification."""
    family = doc['families'][PICKUP_FAMILY]
    spec = family['spec']['members'].get('pickup')
    if ('ability', 'pickup') not in refs(family) or spec is None:
        return [f'{PICKUP_FAMILY}: pickup is not a member under its own identifier']
    problems = []
    reps = refs(family, 'representatives')
    if reps != [('ability', PICKUP_REPRESENTATIVE)]:
        problems.append(f'{PICKUP_FAMILY}: representatives {reps}, expected only {PICKUP_REPRESENTATIVE!r}')
    if spec.get('basis') != 'REVIEWED_EQUIVALENCE':
        problems.append(f"pickup: basis {spec.get('basis')!r}, the ruling is REVIEWED_EQUIVALENCE")
    for field, required in (('sim', PICKUP_SIM), ('engine', PICKUP_ENGINE)):
        cited = (spec.get(field) or '').split('; ')
        problems += [f'pickup: {field} lacks the ruled citation {c}' for c in required if c not in cited]
    statement = spec.get('equivalence') or ''
    problems += [f'pickup: equivalence statement lacks {text!r}' for text in PICKUP_SCOPE if text not in statement]
    return problems


def check_order_unreachable(doc):
    problems = []
    for fid, fam in doc['families'].items():
        seen = Counter()
        for entry in fam['spec'].get('order_unreachable', []):
            branch, order, reason = entry.get('branch'), entry.get('order'), entry.get('reason')
            if branch == 'H' or branch not in required_codes(fam) - {'O'}:
                problems.append(f'{fid}: unreachable branch {branch!r} is not a required lane branch')
            if order not in ORDERS:
                problems.append(f'{fid}: unreachable order {order!r}')
            if not (isinstance(reason, str) and reason.strip()):
                problems.append(f'{fid}: unreachable ({branch}, {order}) has no reason')
            seen[branch] += 1
        both = sorted(b for b, n in seen.items() if n >= 2)
        if both:
            problems.append(f'{fid}: branches {both} unreachable in both orders: drop the branch instead')
    return problems


def check_cross_family(doc):
    problems = []
    for fid, fam in doc['families'].items():
        for entry in fam['spec'].get('cross_family', []):
            target = entry.get('family')
            if target not in doc['families']:
                problems.append(f'{fid}: cross-family reference to unknown family {target!r}')
            elif target == fid:
                problems.append(f'{fid}: cross-family reference to itself')
            if not (isinstance(entry.get('obligation'), str) and entry['obligation'].strip()):
                problems.append(f'{fid}: cross-family reference to {target!r} has no obligation')
    return problems


def declared_sub_batches(doc):
    """The lettered sub-batch ids (W + two digits + one lowercase letter) that spec.wire_batches declares."""
    return frozenset(n for n in doc['spec'].get('wire_batches', {})
                     if isinstance(n, str) and SUB_WIRE_BATCH_RE.fullmatch(n))


def check_reproofs(doc, required=REQUIRED_REPROOFS):
    problems = []
    found = set()
    allowed = WAITING_WIRE_BATCHES | declared_sub_batches(doc)
    for fid, fam in doc['families'].items():
        for entry in fam['spec'].get('conditional_reproofs', []):
            batch = entry.get('wire_batch')
            if batch not in allowed:
                problems.append(f'{fid}: re-proof names wire batch {batch!r}, not a W04..W27 batch')
            if not (isinstance(entry.get('obligation'), str) and entry['obligation'].strip()):
                problems.append(f'{fid}: re-proof at {batch!r} has no obligation')
            found.add((fid, batch))
    problems += [f'required re-proof missing: {fid} at {batch}' for fid, batch in sorted(required - found)]
    return problems


def check_wire_batches(doc):
    problems = []
    names = doc['spec'].get('wire_batches', {})
    subs = declared_sub_batches(doc)
    if set(names) - subs != WAITING_WIRE_BATCHES:
        problems.append('spec.wire_batches does not name exactly W04..W27 (plus lettered sub-batches such as W03b, '
                        f'W04b): extra {sorted(set(names) - subs - WAITING_WIRE_BATCHES)}, '
                        f'missing {sorted(WAITING_WIRE_BATCHES - set(names))}')
    allowed = WAITING_WIRE_BATCHES | subs
    for fid, fam in doc['families'].items():
        status, batch = fam['status'], fam['wire_batch']
        if status not in STATUSES:
            problems.append(f'{fid}: unknown status {status!r}')
        elif status == 'TODAY' and batch is not None:
            problems.append(f'{fid}: TODAY family names wire batch {batch!r}')
        elif status == 'WAIT' and batch not in allowed:
            problems.append(f'{fid}: waiting family names wire batch {batch!r}, not a W04..W27 batch')
        elif status == 'WAIT_OWNER_DECISION':
            if batch is not None:
                problems.append(f'{fid}: owner-decision family names a fixed wire batch {batch!r}')
            decision = fam['spec'].get('decision')
            if not (isinstance(decision, str) and decision.strip()):
                problems.append(f'{fid}: owner-decision family does not name its decision')
            candidate = fam['spec'].get('candidate_wire_batch')
            if candidate is not None and candidate not in allowed:
                problems.append(f'{fid}: candidate wire batch {candidate!r} is not a W04..W27 batch')
        if status != 'WAIT_OWNER_DECISION':
            stale = sorted(OWNER_DECISION_SPEC_KEYS & set(fam.get('spec', {})))
            if stale:
                problems.append(f'{fid}: {status} family carries owner-decision metadata {stale}')
    return problems


def check_status_vs_ported(doc, admitted):
    problems = []
    for fid, fam in doc['families'].items():
        yes = sorted(k for kind, k in refs(fam) if k in admitted[kind])
        no = sorted(k for kind, k in refs(fam) if k not in admitted[kind])
        if fam['status'] == 'TODAY' and no:
            problems.append(f'{fid}: TODAY family has unadmitted members {no}')
        if fam['status'] != 'TODAY' and yes:
            problems.append(f'{fid}: waiting family has admitted members {yes}')
    return problems


def check_exceptions(doc, noop_moves):
    problems = []
    found = {}
    for exc in doc['spec']['exceptions']:
        for key, record in exc['members'].items():
            found[key] = (exc, record)
    if set(found) != DOUBLES_ONLY:
        problems.append(f'exceptions hold {sorted(found)}, expected exactly {sorted(DOUBLES_ONLY)}')
    for key, (exc, record) in sorted(found.items()):
        if exc.get('status') != 'EXCEPTION_DOUBLES_ONLY' or exc.get('proven') is not False or exc.get('kind') != 'move':
            problems.append(f'{key}: not recorded as an unproven doubles-only move exception')
        if not (isinstance(record.get('singles_behaviour'), str) and record['singles_behaviour'].strip()):
            problems.append(f'{key}: singles behaviour not recorded')
        if key not in noop_moves:
            problems.append(f'{key}: not admitted as a no-op move by the ported list')
    in_families = sorted(k for fam in doc['families'].values() for _, k in refs(fam) if k in DOUBLES_ONLY)
    if in_families:
        problems.append(f'doubles-only ids inside proof families: {in_families}')
    return problems


def check_named_splits(doc):
    problems = []
    for key in sorted(NAMED_SINGLETONS):
        fid = family_of(doc, 'move', key)
        if len(doc['families'][fid]['members']) != 1:
            problems.append(f'{key!r} shares family {fid} with other members')
    classes = {}
    for key in D03_MOVES:
        fid = family_of(doc, 'move', key)
        classes.setdefault(fid, set()).add((key in D03_CONTACT, key in D03_SPECIAL))
    for fid, kinds in sorted(classes.items()):
        if len(kinds) != 1:
            problems.append(f'{fid}: mixes D03 contact/category classes {sorted(kinds)}')
        if not {'K', 'X'} <= set(doc['families'][fid]['spec'].get('branches_ext', [])):
            problems.append(f'{fid}: D03 family lacks the per-hit survival (K) and faint (X) branches')
    seen = set().union(*classes.values())
    if seen != {(True, False), (False, False), (False, True)}:
        problems.append(f'D03 classes covered: {sorted(seen)}')
    return problems


def check_d13a(doc):
    problems = []
    fam = doc['families']['D13a']
    specs = fam['spec']['members']
    reps = {k for _, k in refs(fam, 'representatives')}
    witnessed = {}
    for _, key in refs(fam):
        status = specs.get(key, {}).get('witness')
        if status not in D13A_STATUSES:
            problems.append(f'D13a: {key!r} has witness {status!r}')
            continue
        witnessed.setdefault(status, set()).add(key)
    if set(witnessed) != D13A_STATUSES:
        problems.append(f'D13a: statuses witnessed {sorted(witnessed)}, expected {sorted(D13A_STATUSES)}')
    for status, keys in sorted(witnessed.items()):
        if not keys & reps:
            problems.append(f'D13a: no representative for status {status}')
    lanes = fam['spec'].get('witnesses', [])
    for status in sorted(D13A_STATUSES):
        if not any(w.startswith(status + ':') for w in lanes):
            problems.append(f'D13a: no witness lane for status {status}')
    return problems


def hidden_power_type(iv):
    """The Gen 3 Hidden Power type of an IV spread (sim/dex.ts:344-354)."""
    return HP_TYPES[sum(bit * (iv[stat] % 2) for stat, bit in HP_STAT_BITS) * 15 // 63]


def check_hidden_power(doc):
    problems = []
    fid = family_of(doc, 'move', 'hiddenpower')
    specs = doc['families'][fid]['spec']['members']
    for key in sorted(TYPED_HIDDEN_POWER | {'hiddenpower'}):
        spec = specs.get(key, {})
        iv = spec.get('iv')
        if (not isinstance(iv, dict) or set(iv) != {s for s, _ in HP_STAT_BITS}
                or not all(type(v) is int and 0 <= v <= 31 for v in iv.values())):
            problems.append(f'{key}: no valid IV spread')
            continue
        derived = hidden_power_type(iv)
        if spec.get('type') != derived:
            problems.append(f'{key}: stated type {spec.get("type")!r}, IVs derive {derived!r}')
        if key != 'hiddenpower' and key != 'hiddenpower' + derived.lower():
            problems.append(f'{key}: IVs derive {derived!r}, not its own type')
    return problems


def check_owners(doc):
    problems = []
    for fid, fam in doc['families'].items():
        kinds = {kind for kind, _ in refs(fam)}
        if len(kinds) != 1:
            problems.append(f'{fid}: mixes kinds {sorted(kinds)}')
    return problems


def check_noeffect(doc, names):
    problems = []
    fid = family_of(doc, 'item', NOEFFECT)
    fam = doc['families'][fid]
    if refs(fam) != [('item', NOEFFECT)]:
        problems.append(f'{fid}: {NOEFFECT} must be the only member')
    block = doc['spec'].get('noeffect', {})
    if block.get('key') != NOEFFECT or block.get('names_count') != len(names) or len(names) != 54:
        problems.append(f'noeffect block {block!r} does not state one key for the {len(names)} names')
    if set(names) != set(mpv.NOEFFECT_NAMES):
        problems.append("ported no-effect names differ from the verifier's NOEFFECT_NAMES")
    obligations = fam['spec']['members'].get(NOEFFECT, {}).get('obligations', {})
    if 'transfer' not in obligations.get('numerical', '') or 'holder' not in obligations.get('control', ''):
        problems.append(f'{fid}: obligations do not cover holder and transfer semantics')
    mail = family_of(doc, 'item', ported.MAIL)
    if mail == fid or len(doc['families'][mail]['members']) != 1:
        problems.append('Mail is not a separate single-member family')
    return problems


def proof_lane_families(doc):
    """Family ids the order model and member checks cover: every family but the owner-decision one (left untouched)."""
    return [fid for fid, f in doc['families'].items() if f['status'] != 'WAIT_OWNER_DECISION']


def family_kind(family):
    return refs(family)[0][0]


def lane_branches(family):
    """The branches that need both orders (the verifier's derivation: branches and branches_ext minus O and H)."""
    return required_codes(family) - {'O', 'H'}


def sim_citation_ok(text):
    return isinstance(text, str) and all(SIM_CITE_RE.match(part) for part in text.split('; '))


def nonempty(value):
    return isinstance(value, str) and bool(value.strip())


def subject_problems(fid, where, subject, witness, kind):
    if subject not in SUBJECT_WITNESS:
        return [f'{fid}{where}: unknown order subject {subject!r}']
    problems = []
    if witness != SUBJECT_WITNESS[subject]:
        problems.append(f'{fid}{where}: subject {subject} needs witness {SUBJECT_WITNESS[subject]}, not {witness!r}')
    if subject not in SUBJECTS_BY_KIND[kind]:
        problems.append(f'{fid}{where}: subject {subject} does not apply to {kind} families')
    return problems


def check_order_models(doc):
    """Review B.2 (1): each family's order subject and event-order witness, and every infeasible (branch, order) cell
    by a reviewed rule that spec.order_unreachable mirrors exactly."""
    spec = doc['spec']
    missing = sorted(ORDER_SPEC_KEYS - set(spec))
    if missing:
        return [f'spec lacks {missing}']
    problems = []
    if set(spec['order_subjects']) != set(SUBJECT_WITNESS) or not all(map(nonempty, spec['order_subjects'].values())):
        problems.append(f'order_subjects must define exactly {sorted(SUBJECT_WITNESS)}')
    if (set(spec['order_witnesses']) != set(SUBJECT_WITNESS.values())
            or not all(map(nonempty, spec['order_witnesses'].values()))):
        problems.append(f'order_witnesses must define exactly {sorted(set(SUBJECT_WITNESS.values()))}')
    rules = spec['order_infeasibility_rules']
    for name, rule in sorted(rules.items()):
        if not isinstance(rule, dict) or set(rule) != {'reason', 'sim'}:
            problems.append(f'rule {name}: keys must be reason and sim')
        elif not nonempty(rule['reason']) or not sim_citation_ok(rule['sim']):
            problems.append(f'rule {name}: needs a reason and simulator path:line citations')
    models = spec['order_models']
    expected = set(proof_lane_families(doc))
    if set(models) != expected:
        problems.append(f'order_models families differ: missing {sorted(expected - set(models))}, '
                        f'extra {sorted(set(models) - expected)}')
    used = set()
    for fid in sorted(expected & set(models)):
        family, model = doc['families'][fid], models[fid]
        kind, lanes = family_kind(family), lane_branches(family)
        if not isinstance(model, dict) or not MODEL_KEYS <= set(model) <= MODEL_KEYS | MODEL_OPTIONAL:
            problems.append(f'{fid}: order model keys {sorted(model) if isinstance(model, dict) else model!r}')
            continue
        problems += subject_problems(fid, '', model['subject'], model['witness'], kind)
        overrides = model.get('branches', {})
        for code, override in sorted(overrides.items()):
            if code not in lanes:
                problems.append(f'{fid}: subject override for {code!r}, not a lane branch')
            if not isinstance(override, dict) or set(override) != {'subject', 'witness'}:
                problems.append(f'{fid}: subject override for {code!r} must name subject and witness')
            else:
                problems += subject_problems(fid, f' branch {code}', override['subject'], override['witness'], kind)
        cells = []
        for entry in model.get('infeasible', []):
            if not isinstance(entry, dict) or set(entry) != {'branch', 'order', 'rule'}:
                problems.append(f'{fid}: infeasible entry {entry!r} must name branch, order and rule')
                continue
            branch, order, rule = entry['branch'], entry['order'], entry['rule']
            if branch not in lanes:
                problems.append(f'{fid}: infeasible branch {branch!r} is not a lane branch')
            if order not in ORDERS:
                problems.append(f'{fid}: infeasible order {order!r}')
            if rule not in rules:
                problems.append(f'{fid}: infeasible ({branch}, {order}) names unknown rule {rule!r}')
                continue
            if rule == PROTECT_RULE and (branch, order) != ('P', 'first'):
                problems.append(f'{fid}: rule {PROTECT_RULE} covers only (P, first), not ({branch}, {order})')
            effective = overrides.get(branch, {}).get('subject', model['subject'])
            if effective in BOTH_ORDERS_SUBJECTS:
                problems.append(f'{fid}: ({branch}, {order}) is excluded for subject {effective}, '
                                'whose orders are both reachable')
            used.add(rule)
            cells.append((branch, order, rules[rule].get('reason')))
        if len(set(cells)) != len(cells):
            problems.append(f'{fid}: repeated infeasible cell')
        listed = [(e.get('branch'), e.get('order'), e.get('reason')) for e in family['spec'].get('order_unreachable', [])]
        if set(cells) != set(listed) or len(set(listed)) != len(listed):
            problems.append(f"{fid}: spec.order_unreachable does not mirror the order model's infeasible cells")
        protect_cell = ('P', 'first', rules.get(PROTECT_RULE, {}).get('reason'))
        if 'P' in family['branches'] and protect_cell not in cells:
            problems.append(f'{fid}: protectable family lacks the reviewed (P, first) infeasibility')
        for entry in model.get('dropped', []):
            if not isinstance(entry, dict) or set(entry) != {'branch', 'rule'}:
                problems.append(f'{fid}: dropped entry {entry!r} must name branch and rule')
                continue
            if entry['branch'] in required_codes(family):
                problems.append(f"{fid}: dropped branch {entry['branch']!r} is still required")
            if entry['branch'] not in BASE_CODES | EXT_CODES:
                problems.append(f"{fid}: dropped branch {entry['branch']!r} is not a branch code")
            if entry['rule'] not in rules:
                problems.append(f"{fid}: dropped branch names unknown rule {entry['rule']!r}")
            used.add(entry['rule'])
        if 'note' in model and not nonempty(model['note']):
            problems.append(f'{fid}: empty order-model note')
    unused = sorted(set(rules) - used)
    if unused:
        problems.append(f'unused infeasibility rules {unused}')
    return problems


def numerical_problems(fid, key, kind, family, numerical):
    if not isinstance(numerical, dict) or numerical.get('class') not in NUMERICAL_CLASSES:
        return [f'{fid}: {key!r} numerical class {numerical!r}']
    cls = numerical['class']
    if kind == 'move':
        return [] if numerical == {'class': 'move_row'} else [f'{fid}: move {key!r} must be classified move_row, exactly']
    if cls == 'move_row':
        return [f'{fid}: {kind} {key!r} cannot be classified move_row']
    if cls == 'table':
        leaves = numerical.get('leaves')
        if (set(numerical) != {'class', 'leaves'} or not isinstance(leaves, list) or not leaves
                or len(set(leaves)) != len(leaves) or not all(isinstance(x, str) and LEAF_RE.match(x) for x in leaves)):
            return [f'{fid}: {key!r} table leaves {leaves!r} are not distinct .table.leaf paths']
        return []
    if cls == 'non_table':
        if set(numerical) != {'class', 'witness'} or not nonempty(numerical.get('witness')):
            return [f'{fid}: {key!r} names no non-table witness']
        return []
    batch = numerical.get('wire_batch')
    if set(numerical) != {'class', 'wire_batch'} or family['status'] != 'WAIT' or batch != family['wire_batch']:
        return [f"{fid}: {key!r} awaits {batch!r}, but the family is {family['status']} at {family['wire_batch']!r}"]
    return []


def check_member_checks(doc):
    """Review B.2 (2, 3): per member, the reviewed numerical classification (table leaf, named non-table witness, the
    member's own move row, or its family's wire batch) and any formula boundary cases with simulator citations."""
    spec = doc['spec']
    if set(spec.get('numerical_classes', {})) != NUMERICAL_CLASSES:
        return [f'numerical_classes must define exactly {sorted(NUMERICAL_CLASSES)}']
    problems = []
    if not nonempty(spec.get('boundary_rule')):
        problems.append('spec.boundary_rule is missing')
    checks = spec.get('member_checks', {})
    expected = set(proof_lane_families(doc))
    if set(checks) != expected:
        problems.append(f'member_checks families differ: missing {sorted(expected - set(checks))}, '
                        f'extra {sorted(set(checks) - expected)}')
    for fid in sorted(expected & set(checks)):
        family = doc['families'][fid]
        members = {key: kind for kind, key in refs(family)}
        per = checks[fid]
        if set(per) != set(members):
            problems.append(f'{fid}: member checks {sorted(per)} differ from members {sorted(members)}')
        for key in sorted(set(per) & set(members)):
            entry = per[key]
            if not isinstance(entry, dict) or 'numerical' not in entry or set(entry) - {'numerical', 'boundaries'}:
                problems.append(f'{fid}: {key!r} member check keys {entry!r}')
                continue
            problems += numerical_problems(fid, key, members[key], family, entry['numerical'])
            if 'boundaries' not in entry:
                continue
            boundaries = entry['boundaries']
            if not isinstance(boundaries, list) or not boundaries:
                problems.append(f'{fid}: {key!r} boundary list is empty')
                continue
            for case in boundaries:
                if (not isinstance(case, dict) or set(case) != {'case', 'sim'} or not nonempty(case['case'])
                        or not sim_citation_ok(case['sim'])):
                    problems.append(f'{fid}: {key!r} boundary {case!r} needs a case and simulator path:line citations')
    return problems


def move_table_fields(root=ROOT):
    """MoveTable's field names, read from its source (gpu_engine/transition.py) without importing it."""
    text = (root / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')
    body = text.split('class MoveTable(NamedTuple):', 1)[1].split('\n\n', 1)[0]
    return set(re.findall(r'^    (\w+)\s*:', body, re.M))


def check_table_leaves(doc, root=ROOT):
    """Every table leaf names a MoveTable field whose module (gpu_engine/<field>.py) declares the leaf field."""
    problems = []
    fields = move_table_fields(root)
    sources = {}
    for fid, per in sorted(doc['spec'].get('member_checks', {}).items()):
        for key, entry in sorted(per.items()):
            numerical = entry.get('numerical', {}) if isinstance(entry, dict) else {}
            if numerical.get('class') != 'table':
                continue
            for leaf in numerical.get('leaves', []):
                match = LEAF_RE.match(leaf) if isinstance(leaf, str) else None
                if match is None:
                    problems.append(f'{fid}: {key!r} leaf {leaf!r} is not a .table.leaf path')
                    continue
                table, name = match.groups()
                path = root / 'gpu_engine' / f'{table}.py'
                if table not in fields or not path.is_file():
                    problems.append(f'{fid}: {key!r} leaf {leaf} names no MoveTable field module')
                    continue
                text = sources.setdefault(table, path.read_text(encoding='utf-8'))
                if not re.search(rf'^\s+{re.escape(name)}\s*:', text, re.M):
                    problems.append(f'{fid}: {key!r} leaf {leaf} is not declared in gpu_engine/{table}.py')
    return problems


def check_required_boundaries(doc):
    problems = []
    checks = doc['spec'].get('member_checks', {})
    for fid in sorted(BOUNDARY_FAMILIES):
        for _, key in refs(doc['families'][fid]):
            entry = checks.get(fid, {}).get(key, {})
            if not (isinstance(entry, dict) and entry.get('boundaries')):
                problems.append(f'{fid}: {key!r} has no boundary cases')
    for key in ('eruption', 'waterspout'):
        cases = [c.get('case', '') for c in checks.get('S17', {}).get(key, {}).get('boundaries', [])]
        for wanted in S17_CASES:
            if not any(c.startswith(wanted) for c in cases):
                problems.append(f'S17: {key!r} lacks the {wanted!r} boundary case')
    return problems


def expected_assignments(doc):
    """(kind, key) -> owner for every key the table places: each family member to its family (the WAIT_OWNER_DECISION
    family included) and each exception member to its exception id."""
    out = {(kind, key): fid for fid, fam in doc['families'].items() for kind, key in refs(fam)}
    for exc in doc['spec']['exceptions']:
        out.update({(exc['kind'], key): exc['id'] for key in exc['members']})
    return out


def check_core_parses(doc):
    """The verifier's own loader on the FULL document: no projection, nothing removed."""
    try:
        table = mpv.parse_family_table(doc)
    except mpv.FamilyTableRefused as exc:
        return [f'the verifier refuses the core table: {exc}']
    problems = []
    if dict(table.assignments) != expected_assignments(doc):
        problems.append("the verifier's assignments differ from the table's members and exception members")
    if set(table.families) != set(doc['families']):
        problems.append("the verifier's families differ from the table's families")
    for fid, fam in doc['families'].items():
        if fid in table.families and tuple(fam['branches']) != mpv.branch_requirements(table, fid):
            problems.append(f'{fid}: the verifier reads different branch requirements')
    return problems


def fam(doc, fid):
    return doc['families'][fid]


def add_member(doc, fid, kind, key, basis='UNRESOLVED'):
    fam(doc, fid)['members'].append({'kind': kind, 'key': key})
    fam(doc, fid)['spec']['members'][key] = {'basis': basis, 'lane': LANE}


def with_synthetic_owner_decision(doc, fid=SYNTHETIC_OWNER_DECISION):
    """A copy of ``doc`` in which the waiting family ``fid`` is a WAIT_OWNER_DECISION family: no fixed wire batch, a
    named decision and a candidate batch, and (as the order model and member checks require of such a family) no
    order model and no member checks. A test fixture only: no live family has this status."""
    doc = copy.deepcopy(doc)
    fam(doc, fid).update(status='WAIT_OWNER_DECISION', wire_batch=None)
    fam(doc, fid)['spec'].update(decision='synthetic owner decision (test fixture)', candidate_wire_batch='W25')
    del doc['spec']['order_models'][fid]
    del doc['spec']['member_checks'][fid]
    return doc


# ---- Tests --------------------------------------------------------------------------------------------------------


class FamilyTableTests(unittest.TestCase):
    def setUp(self):
        self.doc = load_table()
        self.admitted = admitted_now()

    def assertClean(self, problems):
        self.assertEqual(problems, [])

    def assertFlags(self, problems, fragment):
        self.assertTrue(any(fragment in p for p in problems), f'{fragment!r} not in {problems}')

    def mutated(self):
        return copy.deepcopy(self.doc)

    def test_table_is_ascii_json_without_duplicate_keys(self):
        raw = TABLE.read_bytes()
        raw.decode('ascii')
        mpv._loads(raw, 'family table', mpv.FamilyTableRefused)  # the verifier's strict loader: no duplicate key

    def test_shape(self):
        self.assertClean(check_shape(self.doc))
        self.assertEqual(SCHEMA, mpv.FAMILY_TABLE_SCHEMA)

    def test_shape_negative(self):
        doc = self.mutated()
        doc['riders'] = []
        self.assertFlags(check_shape(doc), 'top-level keys')
        doc = self.mutated()
        fam(doc, 'D05')['kind'] = 'move'
        self.assertFlags(check_shape(doc), 'D05: family keys')
        doc = self.mutated()
        fam(doc, 'D05')['forced'] = []                # no longer allowed: the verifier refuses it too
        self.assertFlags(check_shape(doc), 'D05: family keys')
        self.assertFlags(check_core_parses(doc), 'the verifier refuses the core table')
        doc = self.mutated()
        fam(doc, 'D05')['spec']['riding'] = {}
        self.assertFlags(check_shape(doc), "D05: unknown spec keys ['riding']")
        doc = self.mutated()
        doc['schema'] = 'pokezero.proof_families.v1'
        self.assertFlags(check_shape(doc), 'schema')

    def test_every_key_exactly_once(self):
        self.assertClean(check_unique(self.doc))

    def test_every_key_exactly_once_negative(self):
        doc = self.mutated()
        add_member(doc, 'D05', 'move', 'tackle')  # tackle is a D01a member
        self.assertFlags(check_unique(doc), "move 'tackle' placed 2 times")
        doc = self.mutated()
        doc['spec']['exceptions'][0]['members']['splash'] = {'singles_behaviour': 'x'}
        self.assertFlags(check_unique(doc), "move 'splash' placed 2 times")
        doc = self.mutated()
        fam(doc, 'D05')['riders'] = [{'kind': 'ability', 'key': 'rockhead'}]
        self.assertFlags(check_unique(doc), 'D05: has riders')

    def test_totals(self):
        self.assertClean(check_totals(self.doc))
        self.assertEqual(len(self.doc['families']), FAMILY_COUNT)
        self.assertEqual(sum(len(f['members']) for f in self.doc['families'].values()), MEMBER_KEY_COUNT)

    def test_totals_negative(self):
        doc = self.mutated()
        fam(doc, 'D01a')['members'].remove({'kind': 'move', 'key': 'cut'})
        self.assertFlags(check_totals(doc), 'moves: 353 distinct keys')
        doc = self.mutated()
        fam(doc, 'S14')['members'].remove({'kind': 'move', 'key': 'hiddenpowerice'})
        self.assertFlags(check_totals(doc), "missing ['hiddenpowerice']")
        doc = self.mutated()
        del doc['families']['A-damp']
        self.assertFlags(check_totals(doc), 'abilities: 75 distinct keys')
        doc = self.mutated()
        del doc['families']['I-mail']
        self.assertFlags(check_totals(doc), 'items: 60 distinct keys')
        doc = self.mutated()
        del doc['families']['I-noeffect']
        self.assertFlags(check_totals(doc), 'shared no-effect key is not placed')
        doc = self.mutated()
        doc['spec']['universe']['move_keys'] = 354
        self.assertFlags(check_totals(doc), 'universe block')

    def test_item_universe(self):
        self.assertEqual(len(set(ported.GEN3_EFFECT_ITEMS) | {ported.MAIL}), 61)
        self.assertEqual(ported.SHARED_NOEFFECT_ITEM, NOEFFECT)
        self.assertEqual(len(mpv.ITEM_KEYS), 62)
        self.assertClean(check_item_universe(self.doc))

    def test_item_universe_negative(self):
        doc = self.mutated()
        add_member(doc, 'I-leftovers', 'item', 'pokeball')  # a no-effect name is never a key
        self.assertFlags(check_item_universe(doc), "outside the Gen 3 battle items: ['pokeball']")
        doc = self.mutated()
        del doc['families']['I-shellbell']
        self.assertFlags(check_item_universe(doc), "not placed: ['shellbell']")

    def test_table_covers_everything_admitted(self):
        self.assertClean(check_covers_ported(self.doc, self.admitted))

    def test_table_covers_everything_admitted_negative(self):
        admitted = {k: set(v) for k, v in self.admitted.items()}
        admitted['move'].add('notamove')
        self.assertFlags(check_covers_ported(self.doc, admitted), "admitted moves not in the table: ['notamove']")

    def test_representatives_and_branch_codes(self):
        self.assertClean(check_representatives(self.doc))
        self.assertEqual(set(self.doc['spec']['branch_codes_ext']), set(EXT_CODES))
        self.assertFalse(BASE_CODES & EXT_CODES)
        self.assertTrue(BASE_CODES <= set(mpv.BRANCH_CODES))

    def test_representatives_and_branch_codes_negative(self):
        doc = self.mutated()
        fam(doc, 'D05')['representatives'] = []
        self.assertFlags(check_representatives(doc), 'D05: no representative')
        doc = self.mutated()
        fam(doc, 'D05')['representatives'] = [{'kind': 'move', 'key': 'tackle'}]
        self.assertFlags(check_representatives(doc), "D05: representatives [('move', 'tackle')] are not members")
        doc = self.mutated()
        fam(doc, 'D02')['branches'].append('R')
        self.assertFlags(check_representatives(doc), 'D02: branches')
        doc = self.mutated()
        fam(doc, 'D09')['branches'].remove('O')
        self.assertFlags(check_representatives(doc), 'D09: branches must include S and O')
        doc = self.mutated()
        fam(doc, 'D11')['spec']['branches_ext'].append('Q')
        self.assertFlags(check_representatives(doc), 'D11: branches_ext')
        doc = self.mutated()
        fam(doc, 'D11')['spec']['branches_ext'].append('S')
        self.assertFlags(check_representatives(doc), 'D11: branches_ext')
        doc = self.mutated()
        doc['families'] = dict(reversed(list(doc['families'].items())))
        self.assertFlags(check_representatives(doc), 'family ids are not sorted')

    def test_member_specs(self):
        self.assertClean(check_member_specs(self.doc))

    def test_member_specs_negative(self):
        doc = self.mutated()
        del fam(doc, 'D14')['spec']['members']['bite']
        self.assertFlags(check_member_specs(doc), 'D14: spec members')
        doc = self.mutated()
        fam(doc, 'D14')['spec']['members']['bite']['lane'] = 'NUM'
        self.assertFlags(check_member_specs(doc), "D14: 'bite' lane 'NUM'")
        doc = self.mutated()
        fam(doc, 'D14')['spec']['members']['headbutt']['basis'] = 'UNRESOLVED'
        self.assertFlags(check_member_specs(doc), "D14: 'headbutt' basis UNRESOLVED disagrees")
        doc = self.mutated()
        fam(doc, 'A-singlesinert')['spec']['members']['pickup']['basis'] = 'REPRESENTATIVE'
        self.assertFlags(check_member_specs(doc), "A-singlesinert: 'pickup' basis REPRESENTATIVE disagrees")
        doc = self.mutated()
        pickup = fam(doc, 'A-singlesinert')['spec']['members']['pickup']
        for field in CITATION_FIELDS:
            del pickup[field]
        self.assertFlags(check_member_specs(doc), "A-singlesinert: 'pickup' basis REVIEWED_EQUIVALENCE lacks")
        pickup.update(equivalence='no singles effect', engine='a.py:1', sim='b.ts:2')
        self.assertClean(check_member_specs(doc))  # positive control: a cited basis is accepted by this generic check
        self.assertFlags(check_pickup_ruling(doc), 'pickup: sim lacks the ruled citation')   # but not by the ruling's
        doc = self.mutated()
        fam(doc, 'D14')['spec']['members']['bite']['basis'] = 'REVIEWED_EQUIVALENCE'  # bite is a representative (EQS4)
        self.assertFlags(check_member_specs(doc), "D14: 'bite' basis REVIEWED_EQUIVALENCE disagrees")
        doc = self.mutated()
        del fam(doc, 'A-static')['spec']['members']['static']['obligations']['reveal']
        self.assertFlags(check_member_specs(doc), "A-static: ability 'static' lacks its four obligations")
        doc = self.mutated()
        fam(doc, 'I-leftovers')['spec']['members']['leftovers']['obligations']['downstream'] = ' '
        self.assertFlags(check_member_specs(doc), "I-leftovers: item 'leftovers' lacks its four obligations")
        doc = self.mutated()
        fam(doc, 'D05')['spec']['members']['takedown']['obligations'] = {}
        self.assertFlags(check_member_specs(doc), "D05: move 'takedown' carries ability/item obligations")
        doc = self.mutated()
        del fam(doc, 'D05')['spec']['varying']
        self.assertFlags(check_member_specs(doc), 'D05: has non-representatives but no candidate_equivalence')

    def test_merged_equivalence_records(self):
        self.assertClean(check_merged_records(self.doc))
        self.assertEqual(len(UNRESOLVED_MEMBERS), MERGED_BASIS_COUNTS['UNRESOLVED'])
        self.assertEqual(len(set(UNRESOLVED_MEMBERS)), len(UNRESOLVED_MEMBERS))
        self.assertEqual(sum(len(f['representatives']) for f in self.doc['families'].values()), REPRESENTATIVE_COUNT)
        self.assertEqual(sum(MERGED_BASIS_COUNTS.values()) + REPRESENTATIVE_COUNT, MEMBER_KEY_COUNT)
        self.assertIn(f'{MEMBER_KEY_COUNT} member keys, of which {REPRESENTATIVE_COUNT} are representatives and '
                      f'{sum(MERGED_BASIS_COUNTS.values())} are not ('
                      + ', '.join(f'{basis} {count}' for basis, count in MERGED_BASIS_COUNTS.items()) + ')',
                      self.doc['spec']['authoring'])            # the census the table states about itself
        d01a = fam(self.doc, 'D01a')['spec']['members']
        self.assertEqual(d01a['cut']['basis'], 'REVIEWED_EQUIVALENCE')
        self.assertTrue(d01a['cut']['equivalence'].startswith('Representative'))
        s14 = fam(self.doc, 'S14')['spec']['members']['hiddenpowerfire']
        self.assertEqual(s14['basis'], 'DEFINITION_IDENTITY')
        self.assertEqual(s14['type'], 'Fire')                   # the merge kept the Hidden Power type and IVs
        self.assertEqual(fam(self.doc, 'A-singlesinert')['spec']['members']['pickup']['basis'], 'REVIEWED_EQUIVALENCE')
        self.assertNotIn('equivalence', fam(self.doc, 'D14')['spec']['members']['bite'])   # a representative (EQS4)

    def test_no_member_is_unresolved(self):
        """After the EQS1..EQS5 merge and the Pickup basis ruling no member has basis UNRESOLVED."""
        unresolved = sorted((fid, key) for fid, f in self.doc['families'].items()
                            for key, spec in f['spec'].get('members', {}).items() if spec.get('basis') == 'UNRESOLVED')
        self.assertEqual(unresolved, [])
        self.assertEqual(UNRESOLVED_MEMBERS, ())
        # Negative control: a member set back to UNRESOLVED is caught by the merged-record check.
        doc = self.mutated()
        doc['families']['S02']['spec']['members']['flash'] = {'basis': 'UNRESOLVED', 'lane': LANE}
        problems = check_merged_records(doc)
        self.assertFlags(problems, "UNRESOLVED members differ: extra [('S02', 'flash')], missing []")
        self.assertFlags(problems, "non-representative basis counts {'DEFINITION_IDENTITY': 36, "
                                   "'REVIEWED_EQUIVALENCE': 163, 'UNRESOLVED': 1}")

    def test_pickup_ruling(self):
        self.assertClean(check_pickup_ruling(self.doc))
        table = mpv.parse_family_table(self.doc)
        coverage = mpv.expected_coverage(table, PICKUP_FAMILY)
        self.assertEqual(set(coverage.full_set), {('ability', PICKUP_REPRESENTATIVE)})
        self.assertIn(('ability', 'pickup'), coverage.cited)       # the verifier reads it as a cited member

    def test_pickup_ruling_negative(self):
        """Before the ruling a cited REVIEWED_EQUIVALENCE Pickup was itself an unauthorized census change. The ruling
        reverses that: now regression to UNRESOLVED, a missing citation or scope note, and a wrong classification or
        representative are refused."""
        def changed():
            doc = self.mutated()
            return doc, fam(doc, PICKUP_FAMILY), fam(doc, PICKUP_FAMILY)['spec']['members']['pickup']
        # Regression to UNRESOLVED: first with its citations left in place, then the whole earlier record.
        doc, _, pickup = changed()
        pickup['basis'] = 'UNRESOLVED'
        self.assertFlags(check_merged_records(doc), "A-singlesinert: 'pickup' basis UNRESOLVED carries citations "
                                                    "['equivalence', 'engine', 'sim']")
        for field in CITATION_FIELDS:
            del pickup[field]
        problems = check_merged_records(doc)
        self.assertFlags(problems, "non-representative basis counts {'DEFINITION_IDENTITY': 36, "
                                   "'REVIEWED_EQUIVALENCE': 163, 'UNRESOLVED': 1}")
        self.assertFlags(problems, "UNRESOLVED members differ: extra [('A-singlesinert', 'pickup')], missing []")
        self.assertFlags(check_pickup_ruling(doc), "pickup: basis 'UNRESOLVED', the ruling is REVIEWED_EQUIVALENCE")
        # Each citation field missing, then each ruled citation missing on its own.
        for field, flagged in (('equivalence', 'equivalence statement'), ('engine', 'engine'), ('sim', 'sim')):
            doc, _, pickup = changed()
            del pickup[field]
            self.assertFlags(check_member_specs(doc), "A-singlesinert: 'pickup' basis REVIEWED_EQUIVALENCE lacks")
            self.assertFlags(check_pickup_ruling(doc), f'pickup: {flagged} lacks')
        for field, required in (('sim', PICKUP_SIM), ('engine', PICKUP_ENGINE)):
            for citation in required:
                doc, _, pickup = changed()
                pickup[field] = '; '.join(c for c in pickup[field].split('; ') if c != citation)
                self.assertClean(check_merged_records(doc))        # the generic check cannot see this loss
                self.assertEqual(check_pickup_ruling(doc), [f'pickup: {field} lacks the ruled citation {citation}'])
        # The Endless Battle Clause scope qualification dropped or weakened in the statement.
        for text in PICKUP_SCOPE:
            doc, _, pickup = changed()
            pickup['equivalence'] = pickup['equivalence'].replace(text, '')
            self.assertFlags(check_pickup_ruling(doc), f'pickup: equivalence statement lacks {text!r}')
        # Wrong classification: a definition identity, or a representative in name only.
        doc, _, pickup = changed()
        pickup['basis'] = 'DEFINITION_IDENTITY'
        self.assertFlags(check_merged_records(doc), "non-representative basis counts {'DEFINITION_IDENTITY': 37, "
                                                    "'REVIEWED_EQUIVALENCE': 163, 'UNRESOLVED': 0}")
        self.assertFlags(check_pickup_ruling(doc), "pickup: basis 'DEFINITION_IDENTITY', the ruling is")
        doc, _, pickup = changed()
        pickup['basis'] = 'REPRESENTATIVE'
        self.assertFlags(check_member_specs(doc), "A-singlesinert: 'pickup' basis REPRESENTATIVE disagrees")
        self.assertFlags(check_pickup_ruling(doc), "pickup: basis 'REPRESENTATIVE', the ruling is")
        # Wrong representatives: Pickup promoted beside Stench (a consistent record otherwise), or in its place.
        doc, family, pickup = changed()
        family['representatives'].append({'kind': 'ability', 'key': 'pickup'})
        pickup['basis'] = 'REPRESENTATIVE'
        for field in CITATION_FIELDS:
            del pickup[field]
        self.assertClean(check_member_specs(doc))
        self.assertFlags(check_merged_records(doc), '199 non-representative members, expected 200')
        self.assertFlags(check_pickup_ruling(doc), "expected only 'stench'")
        doc, family, _ = changed()
        family['representatives'] = [{'kind': 'ability', 'key': 'pickup'}]
        self.assertFlags(check_member_specs(doc), "A-singlesinert: 'pickup' basis REVIEWED_EQUIVALENCE disagrees")
        self.assertFlags(check_pickup_ruling(doc), "expected only 'stench'")
        # The real identifier is preserved: folding Pickup into Stench is refused.
        doc, family, _ = changed()
        family['members'].remove({'kind': 'ability', 'key': 'pickup'})
        del family['spec']['members']['pickup']
        self.assertFlags(check_pickup_ruling(doc), 'pickup is not a member under its own identifier')

    def test_merged_equivalence_records_negative(self):
        doc = self.mutated()
        fam(doc, 'D14')['spec']['members']['headbutt']['sim'] = 'data/moves.ts:8182'
        self.assertFlags(check_merged_records(doc), "D14: 'headbutt' basis REPRESENTATIVE carries citations ['sim']")
        doc = self.mutated()
        fam(doc, 'D14')['spec']['members']['stomp']['engine'] = 'secondary row'
        self.assertFlags(check_merged_records(doc), "D14: 'stomp' engine 'secondary row' is not a path:line citation")
        doc = self.mutated()
        del fam(doc, 'D14')['spec']['members']['stomp']['sim']
        self.assertFlags(check_merged_records(doc), "D14: 'stomp' sim None is not a path:line citation")
        doc = self.mutated()
        fam(doc, 'D14')['spec']['members']['astonish']['equivalence'] = ' '
        self.assertFlags(check_merged_records(doc), "D14: 'astonish' basis REVIEWED_EQUIVALENCE has no equivalence")

    def test_order_unreachable(self):
        self.assertClean(check_order_unreachable(self.doc))

    def test_order_unreachable_negative(self):
        doc = self.mutated()
        fam(doc, 'S18')['spec']['order_unreachable'][0]['branch'] = 'I'  # S18 does not require I
        self.assertFlags(check_order_unreachable(doc), "S18: unreachable branch 'I'")
        doc = self.mutated()
        fam(doc, 'S18')['spec']['order_unreachable'][0]['order'] = 'third'
        self.assertFlags(check_order_unreachable(doc), "S18: unreachable order 'third'")
        doc = self.mutated()
        fam(doc, 'S18')['spec']['order_unreachable'][0]['reason'] = ''
        self.assertFlags(check_order_unreachable(doc), 'S18: unreachable (S, first) has no reason')
        doc = self.mutated()
        fam(doc, 'S18')['spec']['order_unreachable'].append({'branch': 'S', 'order': 'second', 'reason': 'x'})
        self.assertFlags(check_order_unreachable(doc), "S18: branches ['S'] unreachable in both orders")
        doc = self.mutated()
        fam(doc, 'D09')['spec']['order_unreachable'] = [{'branch': 'H', 'order': 'first', 'reason': 'x'}]
        self.assertFlags(check_order_unreachable(doc), "D09: unreachable branch 'H'")

    def test_cross_family(self):
        self.assertClean(check_cross_family(self.doc))

    def test_cross_family_negative(self):
        doc = self.mutated()
        fam(doc, 'A-static')['spec']['cross_family'].append({'family': 'D99', 'obligation': 'x'})
        self.assertFlags(check_cross_family(doc), "A-static: cross-family reference to unknown family 'D99'")
        doc = self.mutated()
        fam(doc, 'A-static')['spec']['cross_family'].append({'family': 'A-static', 'obligation': 'x'})
        self.assertFlags(check_cross_family(doc), 'A-static: cross-family reference to itself')
        doc = self.mutated()
        fam(doc, 'A-static')['spec']['cross_family'][0]['obligation'] = ''
        self.assertFlags(check_cross_family(doc), "A-static: cross-family reference to 'D01a' has no obligation")

    def test_conditional_reproofs(self):
        self.assertClean(check_reproofs(self.doc))
        # Gen 3 batch W05 (wave-2 refit; ruling section 5; review decision 9): D04a records the Bonemerang re-proof at
        # W05, and W05 having landed (no WAIT family names it), the verifier's expected coverage of D04a REQUIRES it as
        # an interaction requirement reproof:W05:<obligation> (mechanic_proof_verify module docstring, V2) instead of
        # deferring it: a record of D04a without that re-proof cannot be final.
        self.assertEqual(fam(self.doc, 'D04a')['spec']['conditional_reproofs'],
                         [{'wire_batch': 'W05', 'obligation': D04A_REPROOF_OBLIGATION}])
        required = f'reproof:W05:{D04A_REPROOF_OBLIGATION}'
        deferred = f'conditional_reproof:W05:{D04A_REPROOF_OBLIGATION}'
        table = mpv.parse_family_table(self.doc)
        self.assertNotIn('W05', mpv.pending_wire_batches(table))
        expected = mpv.expected_coverage(table, 'D04a')
        self.assertIn((required, 'interaction'), expected.requirements)
        self.assertIn(required, expected.reproofs)
        self.assertNotIn(deferred, expected.deferred)
        # Historical control (the table before W05 landed, when D04b still waited at W05): the same re-proof is
        # deferred, not required.
        doc = self.mutated()
        fam(doc, 'D04b').update(status='WAIT', wire_batch='W05')
        table = mpv.parse_family_table(doc)
        self.assertIn('W05', mpv.pending_wire_batches(table))
        expected = mpv.expected_coverage(table, 'D04a')
        self.assertIn(deferred, expected.deferred)
        self.assertNotIn(required, expected.reproofs)
        self.assertNotIn((required, 'interaction'), expected.requirements)

    def test_conditional_reproofs_negative(self):
        doc = self.mutated()
        del fam(doc, 'SG-brickbreak')['spec']['conditional_reproofs']
        self.assertFlags(check_reproofs(doc), 'required re-proof missing: SG-brickbreak at W04')
        doc = self.mutated()
        fam(doc, 'D08')['spec']['conditional_reproofs'] = [r for r in fam(doc, 'D08')['spec']['conditional_reproofs']
                                                           if r['wire_batch'] != 'W11']
        self.assertFlags(check_reproofs(doc), 'required re-proof missing: D08 at W11')
        doc = self.mutated()
        fam(doc, 'SG-curse')['spec']['conditional_reproofs'][0]['wire_batch'] = 'W03'  # landed
        problems = check_reproofs(doc)
        self.assertFlags(problems, "SG-curse: re-proof names wire batch 'W03'")
        self.assertFlags(problems, 'required re-proof missing: SG-curse at W13')
        doc = self.mutated()
        fam(doc, 'I-stick')['spec']['conditional_reproofs'][0]['obligation'] = ''
        self.assertFlags(check_reproofs(doc), "I-stick: re-proof at 'W18' has no obligation")
        # Gen 3 batch W05: the mandatory Bonemerang re-proof cannot be dropped.
        doc = self.mutated()
        del fam(doc, 'D04a')['spec']['conditional_reproofs']
        self.assertFlags(check_reproofs(doc), 'required re-proof missing: D04a at W05')

    def test_wire_batches(self):
        self.assertClean(check_wire_batches(self.doc))
        self.assertEqual(len(WAITING_WIRE_BATCHES), 24)

    def test_wire_batches_negative(self):
        # Gen 3 batch W05: the waiting-family fixture is WAITING_FIXTURE (D03a's role until W05 admitted D03a).
        self.assertEqual((fam(self.doc, WAITING_FIXTURE)['status'], fam(self.doc, WAITING_FIXTURE)['wire_batch']),
                         ('WAIT', WAITING_FIXTURE_BATCH))
        doc = self.mutated()
        fam(doc, WAITING_FIXTURE)['wire_batch'] = 'W05-M01-wire'  # the verifier's format is W + two digits
        self.assertFlags(check_wire_batches(doc), f"{WAITING_FIXTURE}: waiting family names wire batch 'W05-M01-wire'")
        doc = self.mutated()
        fam(doc, WAITING_FIXTURE)['wire_batch'] = 'W03'  # landed
        self.assertFlags(check_wire_batches(doc), f"{WAITING_FIXTURE}: waiting family names wire batch 'W03'")
        # Historical evidence: D03a, the fixture while it waited for W05, is TODAY now; the same mutation on it is a TODAY
        # family naming a wire batch.
        self.assertEqual((fam(self.doc, 'D03a')['status'], fam(self.doc, 'D03a')['wire_batch']), ('TODAY', None))
        doc = self.mutated()
        fam(doc, 'D03a')['wire_batch'] = 'W05-M01-wire'
        self.assertFlags(check_wire_batches(doc), "D03a: TODAY family names wire batch 'W05-M01-wire'")
        doc = self.mutated()
        fam(doc, 'D05')['wire_batch'] = 'W04'
        self.assertFlags(check_wire_batches(doc), 'D05: TODAY family names wire batch')
        # The owner-decision capability, on the synthetic fixture (no live family is owner-decision).
        fid = SYNTHETIC_OWNER_DECISION
        self.assertClean(check_wire_batches(with_synthetic_owner_decision(self.doc)))   # positive control
        doc = with_synthetic_owner_decision(self.doc)
        fam(doc, fid)['spec']['decision'] = ''
        self.assertFlags(check_wire_batches(doc), f'{fid}: owner-decision family does not name its decision')
        doc = with_synthetic_owner_decision(self.doc)
        fam(doc, fid)['wire_batch'] = 'W15'
        self.assertFlags(check_wire_batches(doc), f'{fid}: owner-decision family names a fixed wire batch')
        doc = with_synthetic_owner_decision(self.doc)
        fam(doc, fid)['spec']['candidate_wire_batch'] = 'W03'
        self.assertFlags(check_wire_batches(doc), f"{fid}: candidate wire batch 'W03'")
        # Obsolete decision metadata restored to the TODAY Psywave entry is refused.
        for key, value in (('decision', 'X23: OWNER DECISION PENDING'), ('candidate_wire_batch', 'W15')):
            doc = self.mutated()
            fam(doc, 'SG-psywave')['spec'][key] = value
            self.assertFlags(check_wire_batches(doc),
                             f"SG-psywave: TODAY family carries owner-decision metadata ['{key}']")
            self.assertFlags(check_core_parses(doc), 'the verifier refuses the core table')
        doc = self.mutated()
        del doc['spec']['wire_batches']['W27']
        self.assertFlags(check_wire_batches(doc), 'spec.wire_batches does not name exactly W04..W27')

    def test_lettered_wire_batch_ids(self):
        """A wire batch id is W + two digits + at most one lowercase letter (W03b, W04b), as in the verifier."""
        for good in ('W03b', 'W04b', 'W04', 'W27'):
            self.assertIsNotNone(WIRE_BATCH_ID_RE.fullmatch(good), good)
            self.assertIsNotNone(mpv._SHORT_WIRE_BATCH.fullmatch(good), good)
        for bad in ('W3', 'W003', 'W03B', 'W03bb', 'w03b', 'W03-'):
            self.assertIsNone(WIRE_BATCH_ID_RE.fullmatch(bad), bad)
            self.assertIsNone(mpv._SHORT_WIRE_BATCH.fullmatch(bad), bad)
        # Positive: declared lettered sub-batches may be named by a waiting family and by a re-proof.
        doc = self.mutated()
        doc['spec']['wire_batches'].update({'W03b': 'W03b-M02-wire', 'W04b': 'W04b-M05-wire'})
        fam(doc, WAITING_FIXTURE)['wire_batch'] = 'W03b'      # Gen 3 batch W05: D03a's role before W05 admitted it
        fam(doc, 'SG-curse')['spec']['conditional_reproofs'].append({'wire_batch': 'W04b', 'obligation': 'x'})
        self.assertClean(check_wire_batches(doc))
        self.assertClean(check_reproofs(doc))
        # Historical evidence: the same declared sub-batch on D03a, TODAY now, is a TODAY family naming a wire batch.
        fam(doc, 'D03a')['wire_batch'] = 'W03b'
        self.assertFlags(check_wire_batches(doc), "D03a: TODAY family names wire batch 'W03b'")
        # Negative: malformed ids in spec.wire_batches are refused.
        for bad in ('W3', 'W003', 'W03B', 'W03bb'):
            doc = self.mutated()
            doc['spec']['wire_batches'][bad] = f'{bad}-wire'
            self.assertFlags(check_wire_batches(doc), f"spec.wire_batches does not name exactly W04..W27 (plus lettered "
                                                      f"sub-batches such as W03b, W04b): extra ['{bad}']")
        # Negative: a family or re-proof naming a malformed or undeclared lettered id is refused.
        for bad in ('W3', 'W003', 'W03B', 'W03bb', 'W04b'):
            doc = self.mutated()
            fam(doc, WAITING_FIXTURE)['wire_batch'] = bad
            self.assertFlags(check_wire_batches(doc), f"{WAITING_FIXTURE}: waiting family names wire batch {bad!r}")
            doc = self.mutated()
            fam(doc, 'SG-curse')['spec']['conditional_reproofs'][0]['wire_batch'] = bad
            self.assertFlags(check_reproofs(doc), f"SG-curse: re-proof names wire batch {bad!r}")

    def test_psywave_is_today_by_its_admission(self):
        """X23 is decided and W03b admits Psywave: SG-psywave is TODAY (admitted, not proven), carries no owner-decision
        metadata and names X23's difference; no live family is WAIT_OWNER_DECISION."""
        psywave = fam(self.doc, 'SG-psywave')
        self.assertEqual((psywave['status'], psywave['wire_batch']), ('TODAY', None))
        self.assertFalse(OWNER_DECISION_SPEC_KEYS & set(psywave['spec']))
        self.assertIn(PSYWAVE_DIFFERENCE, psywave['notes'])
        self.assertIn('W03b', psywave['notes'])
        self.assertIn('psywave', self.admitted['move'])
        self.assertEqual([fid for fid, f in self.doc['families'].items() if f['status'] == 'WAIT_OWNER_DECISION'], [])
        # The synthetic fixture is the only owner-decision family, and every check accepts it.
        doc = with_synthetic_owner_decision(self.doc)
        self.assertEqual([fid for fid, f in doc['families'].items() if f['status'] == 'WAIT_OWNER_DECISION'],
                         [SYNTHETIC_OWNER_DECISION])
        for check in (check_shape, check_wire_batches, check_order_models, check_member_checks, check_core_parses):
            self.assertClean(check(doc))
        self.assertClean(check_status_vs_ported(doc, self.admitted))
        # Negative: the obsolete owner-decision entry restored as a whole is refused, Psywave being admitted.
        doc = self.mutated()
        fam(doc, 'SG-psywave').update(status='WAIT_OWNER_DECISION', wire_batch=None)
        fam(doc, 'SG-psywave')['spec'].update(decision='X23: OWNER DECISION PENDING', candidate_wire_batch='W15')
        self.assertFlags(check_status_vs_ported(doc, self.admitted),
                         "SG-psywave: waiting family has admitted members ['psywave']")
        self.assertFlags(check_order_models(doc), "extra ['SG-psywave']")
        self.assertFlags(check_member_checks(doc), "extra ['SG-psywave']")

    def test_live_table_counts(self):
        """The live table after the Psywave decision (the ruling's table of expected counts)."""
        families = self.doc['families']
        models = self.doc['spec']['order_models']
        checks = self.doc['spec']['member_checks']
        self.assertEqual(len(families), FAMILY_COUNT)
        self.assertEqual(sum(len(per) for per in checks.values()), MEMBER_KEY_COUNT)
        self.assertEqual(len([fid for fid, f in families.items() if 'P' in f['branches'] and fid in models]),
                         PROTECTABLE_MODELLED_COUNT)
        self.assertEqual(sum(f['status'] == 'WAIT_OWNER_DECISION' for f in families.values()), 0)
        self.assertEqual(sum(len(exc['members']) for exc in self.doc['spec']['exceptions']), len(DOUBLES_ONLY))
        self.assertEqual(len(DOUBLES_ONLY), 2)

    def test_status_matches_ported(self):
        self.assertClean(check_status_vs_ported(self.doc, self.admitted))

    def test_w26_families_are_today(self):
        """Gen 3 batch W26: its eight single-move families are TODAY with their move admitted, and no family waits at W26
        any more. Negative control: SG-psychup put back to WAIT at W26 is a waiting family with an admitted member."""
        self.assertLessEqual(W26_MOVES, self.admitted['move'])
        for fid in W26_ADMITTED_FAMILIES:
            family = fam(self.doc, fid)
            self.assertEqual((family['status'], family['wire_batch']), ('TODAY', None), fid)
            self.assertEqual(list(refs(family)), [('move', fid[len('SG-'):])])
        self.assertNotIn('W26', {f['wire_batch'] for f in self.doc['families'].values()})
        doc = self.mutated()
        fam(doc, 'SG-psychup').update(status='WAIT', wire_batch='W26')
        self.assertNotEqual(check_status_vs_ported(doc, self.admitted), [])

    def test_w04_families_are_today(self):
        for fid in W04_ADMITTED_FAMILIES:
            family = fam(self.doc, fid)
            self.assertEqual((family['status'], family['wire_batch']), ('TODAY', None), fid)
            self.assertTrue(all(k in self.admitted[kind] for kind, k in refs(family)), fid)
        self.assertNotIn('W04', {f['wire_batch'] for f in self.doc['families'].values()})

    def test_w24_families_are_today(self):
        for fid in W24_ADMITTED_FAMILIES:
            family = fam(self.doc, fid)
            self.assertEqual((family['status'], family['wire_batch']), ('TODAY', None), fid)
            self.assertTrue(all(k in self.admitted[kind] for kind, k in refs(family)), fid)
        self.assertEqual(self.doc['spec']['member_checks']['I-mail']['mail']['numerical'],
                         {'class': 'table', 'leaves': ['.items.mail']})

    def test_w05_families_are_today(self):
        """Gen 3 batch W05 (gpu_engine/ported/m01.json) admits the fifteen multi-hit moves W05_MOVES: their six families
        are TODAY with every member admitted, they hold exactly those moves, and no family waits at W05 any more (W05
        survives only as D04a's re-proof batch, test_conditional_reproofs). Negative control: D03a put back to WAIT at
        W05 is a waiting family with admitted members."""
        self.assertLessEqual(W05_MOVES, self.admitted['move'])
        for fid in W05_ADMITTED_FAMILIES:
            family = fam(self.doc, fid)
            self.assertEqual((family['status'], family['wire_batch']), ('TODAY', None), fid)
            self.assertTrue(all(k in self.admitted[kind] for kind, k in refs(family)), fid)
        self.assertEqual({k for fid in W05_ADMITTED_FAMILIES for _, k in refs(fam(self.doc, fid))}, W05_MOVES)
        self.assertNotIn('W05', {f['wire_batch'] for f in self.doc['families'].values()})
        doc = self.mutated()
        fam(doc, 'D03a').update(status='WAIT', wire_batch='W05')
        self.assertFlags(check_status_vs_ported(doc, self.admitted),
                         "D03a: waiting family has admitted members ['armthrust', 'cometpunch', 'doubleslap', "
                         "'furyattack', 'furyswipes']")

    def test_wave4_families_are_today(self):
        """Wave 4 (W09, W14, W16): each batch's families are TODAY, hold exactly its members, and every member is admitted;
        only Rage's family still waits at a wave-4 batch. Negative control: each family put back to WAIT is flagged."""
        for batch, fids in WAVE4_ADMITTED_FAMILIES.items():
            with self.subTest(batch=batch):
                for fid in fids:
                    family = fam(self.doc, fid)
                    self.assertEqual((family['status'], family['wire_batch']), ('TODAY', None), fid)
                    self.assertTrue(all(k in self.admitted[kind] for kind, k in refs(family)), fid)
                self.assertEqual({k for fid in fids for _, k in refs(fam(self.doc, fid))}, WAVE4_MEMBERS[batch])
                self.assertEqual(tuple(fid for fid, f in self.doc['families'].items() if f['wire_batch'] == batch),
                                 WAVE4_STILL_WAITING[batch])
                for fid in fids:
                    doc = self.mutated()
                    fam(doc, fid).update(status='WAIT', wire_batch=batch)
                    self.assertFlags(check_status_vs_ported(doc, self.admitted),
                                     f'{fid}: waiting family has admitted members')
        self.assertIn('rage', self.admitted['move'])

    def test_w06_families_are_today(self):
        """Gen 3 batch W06: M03 (gpu_engine/ported/m03.json) admits exactly these five families' members; each is TODAY
        with no wire batch, every member is admitted, and every member is a move classified move_row."""
        fragment = json.loads((ROOT / 'gpu_engine' / 'ported' / 'm03.json').read_text(encoding='ascii'))
        self.assertEqual(fragment['batch'], 'W06')
        self.assertEqual({row['family'] for row in fragment['moves']}, set(W06_ADMITTED_FAMILIES))
        for fid in W06_ADMITTED_FAMILIES:
            family = fam(self.doc, fid)
            self.assertEqual((family['status'], family['wire_batch']), ('TODAY', None), fid)
            self.assertTrue(all(k in self.admitted[kind] for kind, k in refs(family)), fid)
            checks = self.doc['spec']['member_checks'][fid]
            self.assertEqual(set(checks), {k for _, k in refs(family)}, fid)
            for kind, key in refs(family):
                self.assertEqual((kind, checks[key]['numerical']), ('move', {'class': 'move_row'}), (fid, key))
        self.assertEqual({row['id'] for row in fragment['moves']},
                         {k for fid in W06_ADMITTED_FAMILIES for _, k in refs(fam(self.doc, fid))})
        self.assertNotIn('W06', {f['wire_batch'] for f in self.doc['families'].values()})

    def test_w06_families_are_today_negative(self):
        """A W06 family left WAIT (or naming W06) while M03 admits its members is refused by the status guard."""
        for fid in W06_ADMITTED_FAMILIES:
            with self.subTest(family=fid):
                doc = self.mutated()
                fam(doc, fid).update(status='WAIT', wire_batch='W06')
                self.assertFlags(check_status_vs_ported(doc, self.admitted), f'{fid}: waiting family has admitted members')

    def test_w10_and_w11_families_are_today(self):
        """Wave 7: m08.json admits the six M08 moves and m09a.json the five M09a moves. W11 survives as D08's re-proof
        batch only (REQUIRED_REPROOFS)."""
        moves = {'W10': {'disable', 'grudge', 'imprison', 'spite', 'taunt', 'torment'},
                 'W11': {'lockon', 'mindreader', 'foresight', 'odorsleuth', 'minimize'}}
        for batch, families in (('W10', W10_ADMITTED_FAMILIES), ('W11', W11_ADMITTED_FAMILIES)):
            for fid in families:
                family = fam(self.doc, fid)
                self.assertEqual((family['status'], family['wire_batch']), ('TODAY', None), fid)
                self.assertTrue(all(k in self.admitted[kind] for kind, k in refs(family)), fid)
            self.assertEqual({k for fid in families for _, k in refs(fam(self.doc, fid))}, moves[batch])
            self.assertNotIn(batch, {f['wire_batch'] for f in self.doc['families'].values()})
        doc = self.mutated()
        fam(doc, 'SG-taunt').update(status='WAIT', wire_batch='W10')
        self.assertFlags(check_status_vs_ported(doc, self.admitted),
                         "SG-taunt: waiting family has admitted members ['taunt']")

    def test_w17_families_are_today(self):
        """Gen 3 batch W17 admits exactly the members of its four families, and no family waits at W17 any more."""
        self.assertLessEqual(W17_MOVES, self.admitted['move'])
        for fid in W17_ADMITTED_FAMILIES:
            family = fam(self.doc, fid)
            self.assertEqual((family['status'], family['wire_batch']), ('TODAY', None), fid)
        self.assertEqual({k for fid in W17_ADMITTED_FAMILIES for _, k in refs(fam(self.doc, fid))}, W17_MOVES)
        self.assertNotIn('W17', {f['wire_batch'] for f in self.doc['families'].values()})

    def test_w21_families_are_today(self):
        """Gen 3 batch W21 (gpu_engine/ported/i4.json) admits the seven I4 items: each single-member family is TODAY,
        classified by its own gpu_engine/held_extra.py leaf, and no family waits at W21 (its re-proof obligations stay).
        Negative controls: a family put back to WAIT, and one left on await_wire, are both refused."""
        checks = self.doc['spec']['member_checks']
        for item, leaf in W21_ITEM_LEAVES.items():
            fid = f'I-{item}'
            family = fam(self.doc, fid)
            self.assertEqual((family['status'], family['wire_batch'], refs(family)), ('TODAY', None, [('item', item)]), fid)
            self.assertIn(item, self.admitted['item'])
            self.assertEqual(checks[fid], {item: {'numerical': {'class': 'table', 'leaves': [f'.held_extra.{leaf}']}}})
        self.assertNotIn('W21', {f['wire_batch'] for f in self.doc['families'].values()})
        self.assertIn(('I-focusband', 'W21'), {(fid, r['wire_batch']) for fid, f in self.doc['families'].items()
                                               for r in f['spec'].get('conditional_reproofs', [])})
        doc = self.mutated()
        fam(doc, 'I-shellbell').update(status='WAIT', wire_batch='W21')
        self.assertFlags(check_status_vs_ported(doc, self.admitted),
                         "I-shellbell: waiting family has admitted members ['shellbell']")
        doc = self.mutated()
        doc['spec']['member_checks']['I-shellbell']['shellbell']['numerical'] = {'class': 'await_wire', 'wire_batch': 'W21'}
        self.assertFlags(check_member_checks(doc), "I-shellbell: 'shellbell' awaits 'W21', but the family is TODAY")

    def test_status_matches_ported_negative(self):
        # The unadmitted-member fixture is Assist (Double Kick's role until W05, Beat Up's until W17).
        self.assertNotIn(UNADMITTED_MOVE, self.admitted['move'])
        self.assertEqual(fam(self.doc, UNADMITTED_MOVE_FAMILY)['status'], 'WAIT')
        doc = self.mutated()
        add_member(doc, 'D04a', 'move', UNADMITTED_MOVE)
        self.assertFlags(check_status_vs_ported(doc, self.admitted),
                         f"D04a: TODAY family has unadmitted members ['{UNADMITTED_MOVE}']")
        # Historical evidence: against the admission set before W05 (today's minus the fifteen W05 moves), Double Kick
        # added to D04a is still flagged exactly as before ("R3 did not admit Double Kick"); today it is admitted.
        before_w05 = {k: set(v) for k, v in self.admitted.items()}
        before_w05['move'] -= W05_MOVES
        doc = self.mutated()
        add_member(doc, 'D04a', 'move', 'doublekick')
        self.assertFlags(check_status_vs_ported(doc, before_w05),
                         "D04a: TODAY family has unadmitted members ['doublekick']")
        self.assertIn('doublekick', self.admitted['move'])
        doc = self.mutated()
        # A waiting family (S25's role until W14 admitted Mud Sport and Water Sport).
        self.assertEqual(fam(self.doc, WAITING_FIXTURE)['status'], 'WAIT')
        add_member(doc, WAITING_FIXTURE, 'move', 'brickbreak')  # admitted: B00 lists it; M05 retired only its conditional
        self.assertFlags(check_status_vs_ported(doc, self.admitted),
                         f"{WAITING_FIXTURE}: waiting family has admitted members ['brickbreak']")
        doc = self.mutated()
        fam(doc, 'S24').update(status='WAIT', wire_batch='W04')  # M05 (W04) admits Reflect and Light Screen
        self.assertFlags(check_status_vs_ported(doc, self.admitted),
                         "S24: waiting family has admitted members ['lightscreen', 'reflect']")
        doc = self.mutated()
        fam(doc, 'SG-safeguard').update(status='WAIT', wire_batch='W04')
        self.assertFlags(check_status_vs_ported(doc, self.admitted),
                         "SG-safeguard: waiting family has admitted members ['safeguard']")
        doc = self.mutated()
        # W24 admitted Mail, so moving it back to WAIT must fail.
        fam(doc, 'I-mail').update(status='WAIT', wire_batch='W24')
        self.assertFlags(check_status_vs_ported(doc, self.admitted),
                         "I-mail: waiting family has admitted members ['mail']")
        # The admitted family cannot be sent back to waiting (W23's own negative).
        doc = self.mutated()
        fam(doc, 'A-raindish').update(status='WAIT', wire_batch='W23')
        self.assertFlags(check_status_vs_ported(doc, self.admitted),
                         "A-raindish: waiting family has admitted members ['raindish']")

    def test_doubles_only_exception(self):
        self.assertClean(check_exceptions(self.doc, ported.PORTED.noop_moves))

    def test_doubles_only_exception_negative(self):
        doc = self.mutated()
        doc['spec']['exceptions'][0]['proven'] = True
        self.assertFlags(check_exceptions(doc, ported.PORTED.noop_moves), 'not recorded as an unproven doubles-only')
        doc = self.mutated()
        doc['spec']['exceptions'][0]['members']['followme']['singles_behaviour'] = ''
        self.assertFlags(check_exceptions(doc, ported.PORTED.noop_moves), 'followme: singles behaviour not recorded')
        doc = self.mutated()
        record = doc['spec']['exceptions'][0]['members'].pop('followme')
        add_member(doc, 'SG-splash', 'move', 'followme')
        self.assertTrue(record)
        problems = check_exceptions(doc, ported.PORTED.noop_moves)
        self.assertFlags(problems, "expected exactly ['followme', 'helpinghand']")
        self.assertFlags(problems, "doubles-only ids inside proof families: ['followme']")
        self.assertFlags(check_exceptions(self.doc, frozenset()), 'helpinghand: not admitted as a no-op move')

    def test_named_splits(self):
        self.assertClean(check_named_splits(self.doc))

    def test_named_splits_negative(self):
        doc = self.mutated()
        del doc['families']['S12-dig']
        add_member(doc, 'S12-fly', 'move', 'dig')
        self.assertFlags(check_named_splits(doc), "'dig' shares family S12-fly")
        doc = self.mutated()
        del doc['families']['SG-teleport']
        add_member(doc, 'SG-splash', 'move', 'teleport')  # a common NOOP family
        self.assertFlags(check_named_splits(doc), "'splash' shares family SG-splash")
        doc = self.mutated()
        fam(doc, 'D03c')['members'].remove({'kind': 'move', 'key': 'bulletseed'})
        add_member(doc, 'D03a', 'move', 'bulletseed')
        self.assertFlags(check_named_splits(doc), 'D03a: mixes D03 contact/category classes')
        doc = self.mutated()
        fam(doc, 'D03b')['spec']['branches_ext'] = ['X']
        self.assertFlags(check_named_splits(doc), 'D03b: D03 family lacks the per-hit survival')

    def test_d13a_witnesses(self):
        self.assertClean(check_d13a(self.doc))

    def test_d13a_witnesses_negative(self):
        doc = self.mutated()
        fam(doc, 'D13a')['spec']['members']['lick']['witness'] = 'slp'
        self.assertFlags(check_d13a(doc), "D13a: 'lick' has witness 'slp'")
        doc = self.mutated()
        fam(doc, 'D13a')['representatives'].remove({'kind': 'move', 'key': 'poisonfang'})
        self.assertFlags(check_d13a(doc), 'D13a: no representative for status tox')
        doc = self.mutated()
        fam(doc, 'D13a')['spec']['witnesses'] = [w for w in fam(doc, 'D13a')['spec']['witnesses']
                                                 if not w.startswith('frz:')]
        self.assertFlags(check_d13a(doc), 'D13a: no witness lane for status frz')
        doc = self.mutated()
        for key in ('icebeam', 'icepunch'):   # Blizzard moved to D13d (EQS3)
            fam(doc, 'D13a')['spec']['members'][key]['witness'] = 'brn'
        self.assertFlags(check_d13a(doc), 'D13a: statuses witnessed')

    def test_hidden_power_type_formula(self):
        # Hand checks of the formula itself: all 31 is Dark, all 30 is Fighting (sim/dex.ts:344-354).
        self.assertEqual(hidden_power_type(dict.fromkeys(('hp', 'atk', 'def', 'spa', 'spd', 'spe'), 31)), 'Dark')
        self.assertEqual(hidden_power_type(dict.fromkeys(('hp', 'atk', 'def', 'spa', 'spd', 'spe'), 30)), 'Fighting')
        # x = 2 + 32 = 34 -> trunc(510 / 63) = 8 -> Fire
        self.assertEqual(hidden_power_type({'hp': 30, 'atk': 31, 'def': 30, 'spe': 30, 'spa': 30, 'spd': 31}), 'Fire')
        self.assertEqual({t.lower() for t in HP_TYPES}, {t.lower() for t in mpv.HIDDEN_POWER_TYPES})

    def test_hidden_power_ivs(self):
        self.assertClean(check_hidden_power(self.doc))

    def test_hidden_power_ivs_negative(self):
        doc = self.mutated()
        iv = fam(doc, 'S14')['spec']['members']['hiddenpowerfire']['iv']
        iv['spd'] = 30  # x = 2 -> Fighting
        problems = check_hidden_power(doc)
        self.assertFlags(problems, "hiddenpowerfire: stated type 'Fire', IVs derive 'Fighting'")
        self.assertFlags(problems, "hiddenpowerfire: IVs derive 'Fighting', not its own type")
        doc = self.mutated()
        fam(doc, 'S14')['spec']['members']['hiddenpowerice']['iv']['hp'] = 32
        self.assertFlags(check_hidden_power(doc), 'hiddenpowerice: no valid IV spread')
        doc = self.mutated()
        del fam(doc, 'S14')['spec']['members']['hiddenpowerbug']['iv']
        self.assertFlags(check_hidden_power(doc), 'hiddenpowerbug: no valid IV spread')

    def test_owner_families_are_single_kind(self):
        self.assertClean(check_owners(self.doc))

    def test_owner_families_are_single_kind_negative(self):
        doc = self.mutated()
        del doc['families']['A-rockhead']
        add_member(doc, 'D05', 'ability', 'rockhead')  # proof by incidental encounter on a host
        self.assertFlags(check_owners(doc), "D05: mixes kinds ['ability', 'move']")

    def test_noeffect_key(self):
        self.assertClean(check_noeffect(self.doc, ported.GEN3_NOEFFECT_ITEMS))

    def test_noeffect_key_negative(self):
        names = set(ported.GEN3_NOEFFECT_ITEMS)
        self.assertFlags(check_noeffect(self.doc, names - {'pokeball'}), 'does not state one key for the 53 names')
        doc = self.mutated()
        del doc['families']['I-mail']
        add_member(doc, 'I-noeffect', 'item', 'mail')
        problems = check_noeffect(doc, names)
        self.assertFlags(problems, 'I-noeffect: #noeffect must be the only member')
        self.assertFlags(problems, 'Mail is not a separate single-member family')
        doc = self.mutated()
        fam(doc, 'I-noeffect')['spec']['members']['#noeffect']['obligations']['numerical'] = 'no battle effect'
        self.assertFlags(check_noeffect(doc, names), 'I-noeffect: obligations do not cover holder and transfer')

    def test_core_fields_parse_through_the_verifier(self):
        self.assertClean(check_core_parses(self.doc))

    def test_full_document_assignments_include_owner_decision_and_exceptions(self):
        table = mpv.parse_family_table(self.doc)          # the whole loaded document, nothing projected away
        expected = expected_assignments(self.doc)
        self.assertEqual(dict(table.assignments), expected)
        self.assertEqual(table.assignments[('move', 'psywave')], 'SG-psywave')
        self.assertEqual(table.families['SG-psywave'].status, 'TODAY')
        exception_id = self.doc['spec']['exceptions'][0]['id']
        self.assertEqual({k for (kind, k), owner in table.assignments.items() if owner == exception_id}, DOUBLES_ONLY)
        self.assertEqual(set(table.exceptions), {exception_id})
        # control: the members-only map (what the old projection test expected) is NOT the verifier's map: it still
        # omits the exception members
        members_only = {(kind, key): fid for fid, f in self.doc['families'].items() for kind, key in refs(f)
                        if f['status'] != 'WAIT_OWNER_DECISION'}
        self.assertNotEqual(dict(table.assignments), members_only)
        self.assertEqual({k for (kind, k) in set(table.assignments) - set(members_only)}, DOUBLES_ONLY)
        # The owner-decision family, on the synthetic fixture: assigned in the full document, absent from members-only.
        doc = with_synthetic_owner_decision(self.doc)
        table = mpv.parse_family_table(doc)
        self.assertEqual(dict(table.assignments), expected_assignments(doc))
        self.assertEqual(table.assignments[('move', SYNTHETIC_OWNER_DECISION_MOVE)], SYNTHETIC_OWNER_DECISION)
        self.assertEqual(table.families[SYNTHETIC_OWNER_DECISION].status, 'WAIT_OWNER_DECISION')
        members_only = {(kind, key): fid for fid, f in doc['families'].items() for kind, key in refs(f)
                        if f['status'] != 'WAIT_OWNER_DECISION'}
        self.assertEqual({k for (kind, k) in set(table.assignments) - set(members_only)},
                         DOUBLES_ONLY | {SYNTHETIC_OWNER_DECISION_MOVE})

    def test_a_projection_is_refused_by_the_verifier(self):
        """Negative control for D1: the old projection (no spec, no owner-decision family) no longer loads."""
        projection = {'schema': self.doc['schema'], 'note': self.doc['note'],
                      'families': {fid: {k: v for k, v in f.items() if k != 'spec'}
                                   for fid, f in self.doc['families'].items() if f['status'] != 'WAIT_OWNER_DECISION'}}
        self.assertFlags(check_core_parses(projection), 'the verifier refuses the core table')

    def test_core_fields_parse_through_the_verifier_negative(self):
        doc = self.mutated()
        add_member(doc, 'D05', 'move', 'tackle')
        self.assertFlags(check_core_parses(doc), "move 'tackle' is already assigned")
        doc = self.mutated()
        fam(doc, 'D05')['branches'] = ['M', 'O']
        self.assertFlags(check_core_parses(doc), 'the verifier refuses the core table')
        doc = self.mutated()
        fam(doc, WAITING_FIXTURE)['wire_batch'] = None        # Gen 3 batch W05: D03a's role before W05 admitted it
        self.assertFlags(check_core_parses(doc), 'a WAIT family names its wire batch')
        self.assertEqual(fam(self.doc, 'D03a')['wire_batch'], None)   # history: D03a, TODAY now, names none
        doc = self.mutated()
        add_member(doc, 'D05', 'move', 'followme')         # an exception member placed in a family too
        self.assertFlags(check_core_parses(doc), "move 'followme' is already assigned")
        for key in sorted(OWNER_DECISION_SPEC_KEYS):        # the owner-decision family is checked, not skipped
            doc = with_synthetic_owner_decision(self.doc)
            del fam(doc, SYNTHETIC_OWNER_DECISION)['spec'][key]
            self.assertFlags(check_core_parses(doc), 'the verifier refuses the core table')
        doc = self.mutated()
        fam(doc, 'SG-psywave')['spec']['decision'] = 'X23: OWNER DECISION PENDING'   # obsolete on a TODAY family
        self.assertFlags(check_core_parses(doc), 'the verifier refuses the core table')
        doc = self.mutated()
        fam(doc, 'SG-psywave')['spec']['order_unreachable'] = []    # the model's (P, first) cell is no longer mirrored
        self.assertFlags(check_core_parses(doc), 'the verifier refuses the core table')
        doc = self.mutated()
        del doc['spec']
        self.assertFlags(check_core_parses(doc), 'the verifier refuses the core table')

    # ---- Code review B.2: order model, infeasibility, boundaries, numerical classification ------------------------

    def set_cells(self, doc, fid, cells):
        """Set a family's infeasible cells in both places (order model and order_unreachable), keeping the mirror."""
        rules = doc['spec']['order_infeasibility_rules']
        doc['spec']['order_models'][fid]['infeasible'] = [{'branch': b, 'order': o, 'rule': r} for b, o, r in cells]
        fam(doc, fid)['spec']['order_unreachable'] = [{'branch': b, 'order': o, 'reason': rules[r]['reason']}
                                                      for b, o, r in cells]

    def test_order_models(self):
        self.assertClean(check_order_models(self.doc))
        self.assertClean(check_order_unreachable(self.doc))   # the mirrored cells still satisfy the old rules

    def test_reviewed_infeasibility_cells(self):
        models = self.doc['spec']['order_models']
        cells = {fid: {(e['branch'], e['order'], e['rule']) for e in m.get('infeasible', [])}
                 for fid, m in models.items()}
        protectable = [fid for fid, f in self.doc['families'].items() if 'P' in f['branches'] and fid in models]
        self.assertEqual(len(protectable), PROTECTABLE_MODELLED_COUNT)
        for fid in protectable:
            self.assertIn(('P', 'first', PROTECT_RULE), cells[fid], fid)
        for fid, expected in REVIEWED_CELLS.items():
            protect = {('P', 'first', PROTECT_RULE)} if 'P' in fam(self.doc, fid)['branches'] else set()
            self.assertEqual(cells[fid], expected | protect, fid)
        others = {fid for fid in models if fid not in REVIEWED_CELLS}
        for fid in others:
            self.assertTrue(cells[fid] <= {('P', 'first', PROTECT_RULE)}, fid)
        # S18: P is dropped (a Protecting target deals no hit, so Counter fails at Try in either order).
        self.assertNotIn('P', fam(self.doc, 'S18')['branches'])
        self.assertEqual(models['S18']['dropped'], [{'branch': 'P', 'rule': 'counter_vs_protect'}])
        # Entry abilities: their handler order is the subject; the blanket second-order exclusions are gone.
        for fid in ENTRY_HANDLER_FAMILIES:
            self.assertEqual(models[fid]['subject'], 'entry_handler', fid)
            self.assertNotIn('order_unreachable', fam(self.doc, fid)['spec'], fid)
        self.assertNotIn('order_unreachable', fam(self.doc, 'A-naturalcure')['spec'])
        # SG-psywave (TODAY by W03b): a protectable single move modelled like SG-present, its (P, first) cell mirrored
        # exactly in order_unreachable, and a move_row member check.
        protect_reason = self.doc['spec']['order_infeasibility_rules'][PROTECT_RULE]['reason']
        self.assertIn('SG-psywave', protectable)
        protect_cell = {'branch': 'P', 'order': 'first', 'rule': PROTECT_RULE}
        self.assertEqual(models['SG-psywave'],
                         {'subject': 'action', 'witness': 'action_lines', 'infeasible': [protect_cell]})
        self.assertEqual(models['SG-psywave'], models['SG-present'])   # the neighbouring protectable single move
        self.assertEqual(fam(self.doc, 'SG-psywave')['spec']['order_unreachable'],
                         [{'branch': 'P', 'order': 'first', 'reason': protect_reason}])
        self.assertEqual(self.doc['spec']['member_checks']['SG-psywave'],
                         {'psywave': {'numerical': {'class': 'move_row'}}})
        self.assertEqual(fam(self.doc, 'SG-psywave')['branches'], ['S', 'M', 'P', 'U', 'I', 'O', 'H'])
        # The owner-decision capability (synthetic fixture): no order model, no member checks.
        doc = with_synthetic_owner_decision(self.doc)
        self.assertNotIn(SYNTHETIC_OWNER_DECISION, doc['spec']['order_models'])
        self.assertNotIn(SYNTHETIC_OWNER_DECISION, doc['spec']['member_checks'])
        self.assertNotIn('order_unreachable', fam(doc, SYNTHETIC_OWNER_DECISION)['spec'])

    def test_order_models_negative(self):
        doc = self.mutated()
        del doc['spec']['order_models']
        self.assertFlags(check_order_models(doc), "spec lacks ['order_models']")
        doc = self.mutated()
        fam(doc, 'D01a')['spec']['order_unreachable'] = []      # the model still lists (P, first)
        self.assertFlags(check_order_models(doc), "D01a: spec.order_unreachable does not mirror")
        doc = self.mutated()
        self.set_cells(doc, 'D01a', [])                         # no forced impossible history: P first must be excluded
        self.assertFlags(check_order_models(doc), 'D01a: protectable family lacks the reviewed (P, first)')
        doc = self.mutated()
        fam(doc, 'D01a')['spec']['order_unreachable'][0]['reason'] = 'some other reason'
        self.assertFlags(check_order_models(doc), "D01a: spec.order_unreachable does not mirror")
        doc = self.mutated()
        doc['spec']['order_infeasibility_rules']['entry_precedes'] = {'reason': 'entry precedes moves',
                                                                      'sim': 'sim/battle.ts:2759-2770'}
        self.set_cells(doc, 'A-drizzle', [('S', 'second', 'entry_precedes')])   # the withdrawn blanket exclusion
        self.assertFlags(check_order_models(doc), 'A-drizzle: (S, second) is excluded for subject entry_handler')
        doc = self.mutated()
        self.set_cells(doc, 'I-leftovers', [('S', 'second', 'protect_last_fails')])
        self.assertFlags(check_order_models(doc), 'I-leftovers: (S, second) is excluded for subject residual_event')
        doc = self.mutated()
        doc['spec']['order_models']['D05']['witness'] = 'entry_lines'
        self.assertFlags(check_order_models(doc), 'D05: subject action needs witness action_lines')
        doc = self.mutated()
        doc['spec']['order_models']['D05'].update(subject='holder', witness='action_lines')
        self.assertFlags(check_order_models(doc), 'D05: subject holder does not apply to move families')
        doc = self.mutated()
        doc['spec']['order_models']['A-static']['subject'] = 'turn'
        self.assertFlags(check_order_models(doc), "A-static: unknown order subject 'turn'")
        doc = self.mutated()
        doc['spec']['order_models']['A-speedboost']['branches']['Q'] = {'subject': 'holder', 'witness': 'action_lines'}
        self.assertFlags(check_order_models(doc), "A-speedboost: subject override for 'Q', not a lane branch")
        doc = self.mutated()
        doc['spec']['order_models']['S10']['infeasible'][0]['rule'] = 'script_label'
        self.assertFlags(check_order_models(doc), "S10: infeasible (S, second) names unknown rule 'script_label'")
        doc = self.mutated()
        doc['spec']['order_models']['SG-focuspunch']['infeasible'][0]['rule'] = PROTECT_RULE
        self.assertFlags(check_order_models(doc), 'SG-focuspunch: rule protect_precedes covers only (P, first)')
        doc = self.mutated()
        doc['spec']['order_models']['S10']['infeasible'][0]['branch'] = 'H'
        self.assertFlags(check_order_models(doc), "S10: infeasible branch 'H' is not a lane branch")
        doc = self.mutated()
        doc['spec']['order_models']['S10']['infeasible'][0]['reason'] = 'x'
        self.assertFlags(check_order_models(doc), 'S10: infeasible entry')
        doc = self.mutated()
        fam(doc, 'S18')['branches'].insert(3, 'P')               # the dropped branch back as required
        self.assertFlags(check_order_models(doc), "S18: dropped branch 'P' is still required")
        doc = self.mutated()
        del doc['spec']['order_models']['D05']
        self.assertFlags(check_order_models(doc), "order_models families differ: missing ['D05']")
        doc = with_synthetic_owner_decision(self.doc)                  # the owner-decision family has no model
        doc['spec']['order_models'][SYNTHETIC_OWNER_DECISION] = {'subject': 'action', 'witness': 'action_lines'}
        self.assertFlags(check_order_models(doc), f"extra ['{SYNTHETIC_OWNER_DECISION}']")
        # Psywave's model and its mirrored (P, first) cell cannot be dropped.
        doc = self.mutated()
        del doc['spec']['order_models']['SG-psywave']
        self.assertFlags(check_order_models(doc), "order_models families differ: missing ['SG-psywave']")
        doc = self.mutated()
        fam(doc, 'SG-psywave')['spec']['order_unreachable'] = []
        self.assertFlags(check_order_models(doc), 'SG-psywave: spec.order_unreachable does not mirror')
        doc = self.mutated()
        del fam(doc, 'SG-psywave')['spec']['order_unreachable']
        self.assertFlags(check_order_models(doc), 'SG-psywave: spec.order_unreachable does not mirror')
        doc = self.mutated()
        self.set_cells(doc, 'SG-psywave', [])
        self.assertFlags(check_order_models(doc), 'SG-psywave: protectable family lacks the reviewed (P, first)')
        doc = self.mutated()
        doc['spec']['order_infeasibility_rules']['blanket'] = {'reason': 'x', 'sim': 'sim/battle.ts:1'}
        self.assertFlags(check_order_models(doc), "unused infeasibility rules ['blanket']")
        doc = self.mutated()
        doc['spec']['order_infeasibility_rules'][PROTECT_RULE]['sim'] = 'moves.ts'
        self.assertFlags(check_order_models(doc), f'rule {PROTECT_RULE}: needs a reason and simulator')
        doc = self.mutated()
        doc['spec']['order_models']['D05']['note'] = ' '
        self.assertFlags(check_order_models(doc), 'D05: empty order-model note')

    def test_member_checks(self):
        self.assertClean(check_member_checks(self.doc))
        self.assertClean(check_table_leaves(self.doc))
        self.assertClean(check_required_boundaries(self.doc))
        checks = self.doc['spec']['member_checks']
        self.assertEqual(sum(len(per) for per in checks.values()), MEMBER_KEY_COUNT)   # Psywave included (TODAY)
        classes = Counter((family_kind(fam(self.doc, fid)), e['numerical']['class'])
                          for fid, per in checks.items() for e in per.values())
        # Gen 3 batch W23: Rain Dish was the only ability classified await_wire; it is now table (.entry.rain_dish).
        self.assertEqual(set(classes), {('move', 'move_row'), ('ability', 'table'), ('ability', 'non_table'),
                                        ('item', 'table'), ('item', 'await_wire')})
        self.assertEqual(checks['A-raindish'], {'raindish': {'numerical': {'class': 'table', 'leaves': ['.entry.rain_dish']}}})

    def test_member_checks_negative(self):
        doc = self.mutated()
        del doc['spec']['member_checks']['D05']['takedown']
        self.assertFlags(check_member_checks(doc), 'D05: member checks')
        doc = self.mutated()
        doc['spec']['member_checks']['D05']['takedown']['numerical'] = {'class': 'table', 'leaves': ['.combat.guts']}
        self.assertFlags(check_member_checks(doc), "D05: move 'takedown' must be classified move_row")
        doc = self.mutated()
        doc['spec']['member_checks']['A-static']['static']['numerical'] = {'class': 'move_row'}
        self.assertFlags(check_member_checks(doc), "A-static: ability 'static' cannot be classified move_row")
        doc = self.mutated()
        doc['spec']['member_checks']['A-guts']['guts']['numerical']['leaves'] = ['combat.guts']
        self.assertFlags(check_member_checks(doc), "A-guts: 'guts' table leaves")
        doc = self.mutated()
        doc['spec']['member_checks']['A-guts']['guts']['numerical']['leaves'] = []
        self.assertFlags(check_member_checks(doc), "A-guts: 'guts' table leaves")
        doc = self.mutated()
        doc['spec']['member_checks']['A-guts']['guts']['numerical']['witness'] = 'damage'   # a leaf and a witness
        self.assertFlags(check_member_checks(doc), "A-guts: 'guts' table leaves")
        doc = self.mutated()
        doc['spec']['member_checks']['A-singlesinert']['illuminate']['numerical']['witness'] = ''
        self.assertFlags(check_member_checks(doc), "A-singlesinert: 'illuminate' names no non-table witness")
        doc = self.mutated()   # A-plusminus is table-classified since EQS2 (.combat.plus / .combat.minus)
        doc['spec']['member_checks']['A-plusminus']['plus']['numerical']['leaves'] = []
        self.assertFlags(check_member_checks(doc), "A-plusminus: 'plus' table leaves")
        doc = self.mutated()
        doc['spec']['member_checks']['A-static']['static']['numerical'] = {'class': 'await_wire', 'wire_batch': 'W23'}
        self.assertFlags(check_member_checks(doc), "A-static: 'static' awaits 'W23', but the family is TODAY")
        doc = self.mutated()
        doc['spec']['member_checks']['I-mail']['mail']['numerical'] = {'class': 'await_wire', 'wire_batch': 'W25'}
        self.assertFlags(check_member_checks(doc), "I-mail: 'mail' awaits 'W25'")
        doc = self.mutated()   # W23: the admitted TODAY family cannot keep an await_wire classification
        doc['spec']['member_checks']['A-raindish']['raindish']['numerical'] = {'class': 'await_wire', 'wire_batch': 'W23'}
        self.assertFlags(check_member_checks(doc), "A-raindish: 'raindish' awaits 'W23', but the family is TODAY")
        doc = self.mutated()
        doc['spec']['member_checks']['A-guts']['guts']['numerical'] = {'class': 'witness_only'}
        self.assertFlags(check_member_checks(doc), "A-guts: 'guts' numerical class")
        doc = self.mutated()
        doc['spec']['member_checks']['S17']['eruption']['boundaries'][0]['sim'] = 'moves.ts:4898'
        self.assertFlags(check_member_checks(doc), "S17: 'eruption' boundary")
        doc = self.mutated()
        doc['spec']['member_checks']['S17']['eruption']['boundaries'] = []
        self.assertFlags(check_member_checks(doc), "S17: 'eruption' boundary list is empty")
        doc = self.mutated()
        doc['spec']['member_checks']['S17']['eruption']['mutation_leaf'] = 'row power[0]'
        self.assertFlags(check_member_checks(doc), "S17: 'eruption' member check keys")
        doc = with_synthetic_owner_decision(self.doc)                  # the owner-decision family has no checks
        doc['spec']['member_checks'][SYNTHETIC_OWNER_DECISION] = {
            SYNTHETIC_OWNER_DECISION_MOVE: {'numerical': {'class': 'move_row'}}}
        self.assertFlags(check_member_checks(doc),
                         f"member_checks families differ: missing [], extra ['{SYNTHETIC_OWNER_DECISION}']")
        # Psywave's numerical check cannot be dropped or reclassified.
        doc = self.mutated()
        del doc['spec']['member_checks']['SG-psywave']
        self.assertFlags(check_member_checks(doc), "member_checks families differ: missing ['SG-psywave'], extra []")
        doc = self.mutated()
        doc['spec']['member_checks']['SG-psywave']['psywave']['numerical'] = {'class': 'non_table', 'witness': 'damage'}
        self.assertFlags(check_member_checks(doc), "SG-psywave: move 'psywave' must be classified move_row")
        doc = self.mutated()
        del doc['spec']['numerical_classes']['non_table']
        self.assertFlags(check_member_checks(doc), 'numerical_classes must define exactly')

    def test_table_leaves_negative(self):
        doc = self.mutated()
        doc['spec']['member_checks']['A-guts']['guts']['numerical']['leaves'] = ['.combat.not_a_leaf']
        self.assertFlags(check_table_leaves(doc), "A-guts: 'guts' leaf .combat.not_a_leaf is not declared")
        doc = self.mutated()
        doc['spec']['member_checks']['A-guts']['guts']['numerical']['leaves'] = ['.nosuchtable.guts']
        self.assertFlags(check_table_leaves(doc), "A-guts: 'guts' leaf .nosuchtable.guts names no MoveTable field")
        self.assertIn('combat', move_table_fields())             # positive control on the source reader
        self.assertNotIn('nosuchtable', move_table_fields())

    def test_required_boundaries_negative(self):
        doc = self.mutated()
        del doc['spec']['member_checks']['S17']['waterspout']['boundaries']
        problems = check_required_boundaries(doc)
        self.assertFlags(problems, "S17: 'waterspout' has no boundary cases")
        self.assertFlags(problems, "S17: 'waterspout' lacks the 'minimum base power' boundary case")
        doc = self.mutated()
        cases = doc['spec']['member_checks']['S17']['eruption']['boundaries']
        cases[:] = [c for c in cases if not c['case'].startswith('floor boundary')]
        self.assertFlags(check_required_boundaries(doc), "S17: 'eruption' lacks the 'floor boundary' boundary case")
        doc = self.mutated()
        del doc['spec']['member_checks']['I-pinch']['salacberry']['boundaries']
        self.assertFlags(check_required_boundaries(doc), "I-pinch: 'salacberry' has no boundary cases")


if __name__ == '__main__':
    unittest.main()
