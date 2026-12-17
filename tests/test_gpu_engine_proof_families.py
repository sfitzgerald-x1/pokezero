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
- the branch codes: base S F M P U I O H (no R), the extension codes D Y T E W X Z K L, S and O always; every
  unreachable (branch, order) pair names a required branch and a reason, and no branch is unreachable in both orders;
- the named splits: Fly, Dig, Dive, Bounce, Sky Attack, Razor Wind, Skull Bash, Splash and Teleport are each alone in
  their family; D03 families are homogeneous in contact and Gen 3 category and require per-hit survival and faint
  branches; D13a has a witness and a representative for every encoded status; every typed Hidden Power key has an IV
  spread whose Gen 3 derived type (sim/dex.ts:324-358) is its own type;
- cross-family references and conditional re-proofs name real families and real waiting wire batches; the Brick Break,
  Curse, Stick and D08 Lock-On re-proofs are recorded on their owning families;
- status agrees with what gpu_engine.ported admits now; waiting families name a W04..W27 batch; Psywave waits on the
  owner's decision;
- #noeffect is one key standing for the 54 no-effect names, with Mail separate;
- the FULL loaded document (no projection: top-level and per-family 'spec' and the WAIT_OWNER_DECISION family
  included) is accepted by the verifier's own parse_family_table, which assigns exactly the table's family members
  plus the two doubles-only exception members, and reads each family's branches as the table lists them.

Run: python -B -m unittest tests.test_gpu_engine_proof_families
"""
from collections import Counter
import copy
import json
from pathlib import Path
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
# Conditional re-proofs the review requires on their owning families.
REQUIRED_REPROOFS = frozenset((('SG-brickbreak', 'W04'), ('SG-curse', 'W13'), ('I-stick', 'W18'), ('D08', 'W11')))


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


def check_reproofs(doc, required=REQUIRED_REPROOFS):
    problems = []
    found = set()
    for fid, fam in doc['families'].items():
        for entry in fam['spec'].get('conditional_reproofs', []):
            batch = entry.get('wire_batch')
            if batch not in WAITING_WIRE_BATCHES:
                problems.append(f'{fid}: re-proof names wire batch {batch!r}, not a W04..W27 batch')
            if not (isinstance(entry.get('obligation'), str) and entry['obligation'].strip()):
                problems.append(f'{fid}: re-proof at {batch!r} has no obligation')
            found.add((fid, batch))
    problems += [f'required re-proof missing: {fid} at {batch}' for fid, batch in sorted(required - found)]
    return problems


def check_wire_batches(doc):
    problems = []
    names = doc['spec'].get('wire_batches', {})
    if set(names) != WAITING_WIRE_BATCHES:
        problems.append('spec.wire_batches does not name exactly W04..W27')
    for fid, fam in doc['families'].items():
        status, batch = fam['status'], fam['wire_batch']
        if status not in STATUSES:
            problems.append(f'{fid}: unknown status {status!r}')
        elif status == 'TODAY' and batch is not None:
            problems.append(f'{fid}: TODAY family names wire batch {batch!r}')
        elif status == 'WAIT' and batch not in WAITING_WIRE_BATCHES:
            problems.append(f'{fid}: waiting family names wire batch {batch!r}, not a W04..W27 batch')
        elif status == 'WAIT_OWNER_DECISION':
            if batch is not None:
                problems.append(f'{fid}: owner-decision family names a fixed wire batch {batch!r}')
            decision = fam['spec'].get('decision')
            if not (isinstance(decision, str) and decision.strip()):
                problems.append(f'{fid}: owner-decision family does not name its decision')
            candidate = fam['spec'].get('candidate_wire_batch')
            if candidate is not None and candidate not in WAITING_WIRE_BATCHES:
                problems.append(f'{fid}: candidate wire batch {candidate!r} is not a W04..W27 batch')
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
        fam(doc, 'D14')['spec']['members']['bite']['basis'] = 'REPRESENTATIVE'
        self.assertFlags(check_member_specs(doc), "D14: 'bite' basis REPRESENTATIVE disagrees")
        doc = self.mutated()
        fam(doc, 'D14')['spec']['members']['bite']['basis'] = 'DEFINITION_IDENTITY'
        self.assertFlags(check_member_specs(doc), "D14: 'bite' basis DEFINITION_IDENTITY lacks")
        fam(doc, 'D14')['spec']['members']['bite'].update(equivalence='same flinch row', engine='a.py:1', sim='b.ts:2')
        self.assertClean(check_member_specs(doc))  # positive control: a cited basis is accepted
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

    def test_wire_batches(self):
        self.assertClean(check_wire_batches(self.doc))
        self.assertEqual(len(WAITING_WIRE_BATCHES), 24)

    def test_wire_batches_negative(self):
        doc = self.mutated()
        fam(doc, 'D03a')['wire_batch'] = 'W05-M01-wire'  # the verifier's format is W + two digits
        self.assertFlags(check_wire_batches(doc), "D03a: waiting family names wire batch 'W05-M01-wire'")
        doc = self.mutated()
        fam(doc, 'D03a')['wire_batch'] = 'W03'  # landed
        self.assertFlags(check_wire_batches(doc), "D03a: waiting family names wire batch 'W03'")
        doc = self.mutated()
        fam(doc, 'D05')['wire_batch'] = 'W04'
        self.assertFlags(check_wire_batches(doc), 'D05: TODAY family names wire batch')
        doc = self.mutated()
        fam(doc, 'SG-psywave')['spec']['decision'] = ''
        self.assertFlags(check_wire_batches(doc), 'SG-psywave: owner-decision family does not name its decision')
        doc = self.mutated()
        fam(doc, 'SG-psywave')['wire_batch'] = 'W15'
        self.assertFlags(check_wire_batches(doc), 'SG-psywave: owner-decision family names a fixed wire batch')
        doc = self.mutated()
        fam(doc, 'SG-psywave')['spec']['candidate_wire_batch'] = 'W03'
        self.assertFlags(check_wire_batches(doc), "SG-psywave: candidate wire batch 'W03'")
        doc = self.mutated()
        del doc['spec']['wire_batches']['W27']
        self.assertFlags(check_wire_batches(doc), 'spec.wire_batches does not name exactly W04..W27')

    def test_psywave_waits_on_the_owner_decision(self):
        psywave = fam(self.doc, 'SG-psywave')
        self.assertEqual(psywave['status'], 'WAIT_OWNER_DECISION')
        self.assertIn('Substitute-storage', psywave['spec']['decision'])
        self.assertIsNone(psywave['wire_batch'])
        self.assertEqual([fid for fid, f in self.doc['families'].items() if f['status'] == 'WAIT_OWNER_DECISION'],
                         ['SG-psywave'])

    def test_status_matches_ported(self):
        self.assertClean(check_status_vs_ported(self.doc, self.admitted))

    def test_status_matches_ported_negative(self):
        doc = self.mutated()
        add_member(doc, 'D04a', 'move', 'doublekick')  # R3 did not admit Double Kick
        self.assertFlags(check_status_vs_ported(doc, self.admitted),
                         "D04a: TODAY family has unadmitted members ['doublekick']")
        doc = self.mutated()
        add_member(doc, 'S24', 'move', 'brickbreak')  # admitted today under B00's conditional
        self.assertFlags(check_status_vs_ported(doc, self.admitted),
                         "S24: waiting family has admitted members ['brickbreak']")
        doc = self.mutated()
        fam(doc, 'A-raindish').update(status='TODAY', wire_batch=None)
        self.assertFlags(check_status_vs_ported(doc, self.admitted),
                         "A-raindish: TODAY family has unadmitted members ['raindish']")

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
        for key in ('icebeam', 'icepunch', 'blizzard'):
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
        self.assertEqual(table.families['SG-psywave'].status, 'WAIT_OWNER_DECISION')
        exception_id = self.doc['spec']['exceptions'][0]['id']
        self.assertEqual({k for (kind, k), owner in table.assignments.items() if owner == exception_id}, DOUBLES_ONLY)
        self.assertEqual(set(table.exceptions), {exception_id})
        # control: the members-only map (what the old projection test expected) is NOT the verifier's map
        members_only = {(kind, key): fid for fid, f in self.doc['families'].items() for kind, key in refs(f)
                        if f['status'] != 'WAIT_OWNER_DECISION'}
        self.assertNotEqual(dict(table.assignments), members_only)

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
        fam(doc, 'D03a')['wire_batch'] = None
        self.assertFlags(check_core_parses(doc), 'a WAIT family names its wire batch')
        doc = self.mutated()
        add_member(doc, 'D05', 'move', 'followme')         # an exception member placed in a family too
        self.assertFlags(check_core_parses(doc), "move 'followme' is already assigned")
        doc = self.mutated()
        del fam(doc, 'SG-psywave')['spec']['decision']    # the owner-decision family is checked, not skipped
        self.assertFlags(check_core_parses(doc), 'the verifier refuses the core table')
        doc = self.mutated()
        del doc['spec']
        self.assertFlags(check_core_parses(doc), 'the verifier refuses the core table')


if __name__ == '__main__':
    unittest.main()
