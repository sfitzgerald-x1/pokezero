"""The random-play acceptance gate's only qualifying verdict: derived from the per-pair rows and the directed case
records, never from stored totals.

``verify_witnessed_run`` reads the rows file the gate's workers wrote (one JSON object per registered pair, exactly
the keys of ``pin_gate.RANDOM_ROW_KEYS``) and the directed run's per-case records, and refuses unless:

1. the rows are complete and unique for the registered roster: one row per pair of [first_game, first_game + games),
   in pair order, each with exact keys and exact primitive types (a bool is not an int), and internally consistent
   (per-cause firing counts sum to the row's triggers; equal-Speed triggers equal the two orders; drag ties are part
   of their order; a matched row records no divergence; the caps the run registered bound every row);
2. every total is recomputed from the rows (status counts, matched and mismatching pairs, per-cause triggers and
   observed firings, both equal-Speed orders and the drag ties by order, mismatches by attributed cause,
   unattributed mismatches, first divergences) and every stored aggregate handed in beside them (the random-play
   summary, a closed receipt, the directed run's own totals) equals its recomputation;
3. every directed hit is backed by a case record: a pin cause's case counts only when its record is present and the
   simulator-side detector observed the case's own cause; equal-Speed directed ties are the ties recorded per case;
   each diverging case has its divergence records and each divergence record its case.

Commits, revisions and digests are never taken from the caller: the source commit is read from the checkout (or from
a ``git archive`` whose files are checked against the tree), the source digest and the team pool, rows and
declared-mismatch digests are recomputed from the files, the simulator revision is read from its checkout and the
constructor range from the pool's own seeds.

The verdict is then derived by one function (``derive_witnessed_verdict``) from that recomputed evidence: >= 20
qualifying hits per reachable cause (random firings the comparator observed plus directed cases that observed their
cause; for a cause in ``DIRECTED_ONLY_CAUSES``, directed cases alone), the pinned unreachable table applied by cause
name, every equal-Speed order observed (``REQUIRED_TIE_ORDERS``: p1_first and p2_first over all ties, over ordinary
ties and over drag ties), the registered comparison mode and caps, and every divergence named. An order counts as
observed from a random pair whose equal-Speed firings the comparator all observed, and from a directed case record
without a harness error: a directed drag-tie case supplies its drag order the same way a directed case supplies a
hit. ``witness_outputs`` renders the JSON document, the Markdown and
the exit status from that one verdict; no other code path renders or returns a pass.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import tarfile

import numpy as np

from gpu_engine import pin_gate as PG
from gpu_engine import pin_gate_receipt as pgr

SCHEMA = 'pokezero.pin_gate_witnessed_verdict.v1'
REFUSAL_SCHEMA = 'pokezero.pin_gate_witnessed_refusal.v1'
DIAGNOSTIC_SCHEMA = 'pokezero.pin_gate_mechanics_diagnostic.v1'
DIAGNOSTIC_REASON = (
    'mechanics diagnostic only (non-qualifying): not the registered 40,000-pair acceptance roster'
)
CASE_RECORD_KEYS = frozenset(('scenario', 'case', 'seed', 'cause', 'check', 'status', 'detected', 'orders'))
DRAG_ORDER_KEYS = ('drag_p1_first', 'drag_p2_first')
# The comparison mode and caps a qualifying run is registered at.
REGISTERED_SETTINGS = dict(format_id=PG.SLEEP_CLAUSE_FORMAT, full_state=True, turn_cap=200, request_cap=1000)
SETTINGS_KEYS = frozenset(REGISTERED_SETTINGS)
# The independently registered 40,000-pair acceptance roster (pinned constants; never learned from a run or verdict).
REGISTERED_FIRST_GAME = pgr.REGISTERED_FIRST_GAME
REGISTERED_GAMES = pgr.REGISTERED_GAMES
REGISTERED_CONSTRUCTOR_RANGE = pgr.REGISTERED_CONSTRUCTOR_RANGE
REGISTERED_ROSTER_SCHEMA = pgr.REGISTERED_ROSTER_SCHEMA
REGISTERED_ROSTER_SHA256 = pgr.REGISTERED_ROSTER_SHA256
REGISTERED_ADDRESSES_SHA256 = pgr.REGISTERED_ADDRESSES_SHA256
REGISTERED_LAYOUT = pgr.REGISTERED_LAYOUT
REGISTERED_ADDRESS_LAW = pgr.REGISTERED_ADDRESS_LAW
REGISTERED_BRIDGE = pgr.REGISTERED_BRIDGE
SIMULATOR_SEED_BASE = 670_000_000
ACTION_RNG_TEMPLATE = 'gpu-fidelity-actions-v1:{}'
ENGINE_KEY_SEED = 719
# The independently registered waiver file (committed path and sha256; never caller-selected on the qualifying path).
REGISTERED_DECLARED_MISMATCHES_PATH = PG.DEFAULT_DECLARED_MISMATCHES_FILE
REGISTERED_DECLARED_MISMATCHES_SHA256 = '5e27f1f13a3396975ad64a62c67a14767c4f067f9fa887c5cb11ea2a624cbbc6'
STORED_LABELS = frozenset(('random_play', 'receipt'))
# Closed status sets (no regex + denylist admission of unknown statuses such as SKIPPED).
RANDOM_DIVERGENCE_STATUSES = pgr.ALLOWED_RANDOM_NONMATCHED_STATUSES
RANDOM_ALLOWED_STATIC_STATUSES = frozenset({'MATCHED_TERMINAL'}) | RANDOM_DIVERGENCE_STATUSES | PG.HARNESS_ERROR_STATUSES
DIRECTED_EXACT_STATUSES = frozenset({'EXACT'})
DIRECTED_ALLOWED_STATUSES = (
    DIRECTED_EXACT_STATUSES | PG.DIRECTED_MISMATCH_STATUSES | PG.DIRECTED_HARNESS_ERROR_STATUSES
)
# Every equal-Speed order a qualifying run must observe: both seats first, over all ties, over ordinary (non-drag)
# ties and over drag (phazing) entry ties.
REQUIRED_TIE_ORDERS = ('p1_first', 'p2_first', 'ordinary_p1_first', 'ordinary_p2_first', 'drag_p1_first',
                       'drag_p2_first')
# Causes whose consequence the comparator never compares: their random firings are never observed, so their floor
# is met by observed directed cases alone (the directed case is the bound witness of the consequence). Named by
# cause; a registered cause with no consequential field and no entry here refuses.
DIRECTED_ONLY_CAUSES = {
    'truant_two_state': ("Truant's two-state volatile is not a compared field; at least 20 observed directed cases "
                         'are its witness'),
}
VERDICT_KEYS = frozenset(('schema', 'passed', 'failures', 'bindings', 'roster', 'settings', 'evidence'))
DIAGNOSTIC_KEYS = frozenset(('schema', 'qualifying', 'reason', 'mechanics_ok', 'failures', 'bindings',
                             'roster', 'settings', 'evidence'))
BINDING_KEYS = frozenset((
    'rows_file', 'rows_sha256', 'directed_records_sha256', 'source_commit', 'source_basis', 'source_sha256',
    'source_archive_sha256', 'showdown_commit', 'pool_sha256', 'declared_mismatches_sha256', 'unreachable_causes',
    'roster_sha256', 'addresses_sha256',
))
# The tree whose bound source files are hashed and whose checkout HEAD is read.
SOURCE_ROOT = PG.ROOT
_HEX40 = re.compile(r'^[0-9a-f]{40}$')
_HEX64 = re.compile(r'^[0-9a-f]{64}$')
_TURN_STATUS = re.compile(r'^MATCHED_THROUGH_TURN([1-9][0-9]*)$')


class WitnessRefused(pgr.Refused):
    """The evidence cannot support any verdict."""


class UnregisteredRoster(WitnessRefused):
    """The roster is not the independently registered 40,000-pair acceptance roster."""


class UnregisteredWaiverFile(WitnessRefused):
    """The waiver file is not the pinned committed declared-mismatches file."""


class InvalidPoolSeeds(WitnessRefused):
    """The team pool seed vector is not the exact contiguous integer vector for its range."""


class InvalidObservation(WitnessRefused):
    """A row or directed case record carries an unknown status, an uncompared firing step, or broken completion."""


def _refuse(message):
    raise WitnessRefused(message)


def _int(v, lo=0):
    return type(v) is int and v >= lo


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(',', ':'), ensure_ascii=True, allow_nan=False).encode()


def pair_address(pair: int, *, band_lo: int = REGISTERED_CONSTRUCTOR_RANGE[0]) -> dict:
    """The registered global address law for one pair: team ids, constructor seeds, simulator seed, action RNG and
    engine key."""
    if not _int(pair):
        raise UnregisteredRoster(f'pair address requires a non-negative int, got {pair!r}')
    return dict(
        team_ids=[2 * pair, 2 * pair + 1],
        constructor_seeds=[band_lo + 2 * pair, band_lo + 2 * pair + 1],
        simulator_seed=SIMULATOR_SEED_BASE + pair,
        action_rng=ACTION_RNG_TEMPLATE.format(pair),
        engine_key=[ENGINE_KEY_SEED, pair],
    )


def addresses_sha256(pairs, *, band_lo: int = REGISTERED_CONSTRUCTOR_RANGE[0]) -> str:
    """SHA-256 of the canonical JSON list of pair addresses for ``pairs``."""
    return hashlib.sha256(canonical([dict(pair=p, **pair_address(p, band_lo=band_lo)) for p in pairs])).hexdigest()


def registered_roster_document() -> dict:
    """The canonical registered acceptance roster document reconstructed from the pinned constants."""
    return dict(
        schema=REGISTERED_ROSTER_SCHEMA,
        first_game=REGISTERED_FIRST_GAME,
        games=REGISTERED_GAMES,
        constructor_range=list(REGISTERED_CONSTRUCTOR_RANGE),
        settings=dict(REGISTERED_SETTINGS),
        layout=dict(REGISTERED_LAYOUT),
        address_law=dict(REGISTERED_ADDRESS_LAW),
        addresses_sha256=REGISTERED_ADDRESSES_SHA256,
        bridge=dict(REGISTERED_BRIDGE),
    )


def _registered_roster_summary() -> dict:
    return dict(first_game=REGISTERED_FIRST_GAME, games=REGISTERED_GAMES,
                constructor_range=list(REGISTERED_CONSTRUCTOR_RANGE))


if hashlib.sha256((json.dumps(registered_roster_document(), indent=1, sort_keys=True) + '\n').encode()).hexdigest() \
        != REGISTERED_ROSTER_SHA256:
    raise RuntimeError('pinned acceptance roster constants do not match REGISTERED_ROSTER_SHA256')


def row_order_keys() -> tuple:
    """The per-pair order-count keys: the gate's equal-Speed orders and the drag ties split by order."""
    return tuple(PG.empty_order_counts()) + DRAG_ORDER_KEYS


# ---------------------------------------------------------------------------------------------------------------------
# Provenance, read by code.

def _git_dir(root: Path):
    dot = Path(root) / '.git'
    if dot.is_dir():
        return dot
    if dot.is_file():
        text = dot.read_text(encoding='utf-8').strip()
        if text.startswith('gitdir:'):
            target = Path(text[len('gitdir:'):].strip())
            return target if target.is_absolute() else (Path(root) / target).resolve()
    return None


def read_checkout_head(root) -> str | None:
    """The commit a checkout has out, read from its git metadata (a detached HEAD, a loose ref or packed-refs; linked
    worktrees through their common directory). None when ``root`` is not a checkout."""
    git = _git_dir(Path(root))
    if git is None or not (git / 'HEAD').is_file():
        return None
    head = (git / 'HEAD').read_text(encoding='utf-8').strip()
    if _HEX40.fullmatch(head) or _HEX64.fullmatch(head):
        return head
    if not head.startswith('ref:'):
        return None
    ref = head[len('ref:'):].strip()
    dirs = [git]
    if (git / 'commondir').is_file():
        common = Path((git / 'commondir').read_text(encoding='utf-8').strip())
        dirs.append(common if common.is_absolute() else (git / common).resolve())
    for d in dirs:
        loose = d / ref
        if loose.is_file():
            value = loose.read_text(encoding='utf-8').strip()
            return value if (_HEX40.fullmatch(value) or _HEX64.fullmatch(value)) else None
    for d in dirs:
        packed = d / 'packed-refs'
        if packed.is_file():
            for line in packed.read_text(encoding='utf-8').splitlines():
                parts = line.split()
                if len(parts) == 2 and parts[1] == ref and (_HEX40.fullmatch(parts[0]) or _HEX64.fullmatch(parts[0])):
                    return parts[0]
    return None


def archive_commit(archive: Path, file_hashes: dict) -> str:
    """The commit a ``git archive`` tarball records (its global pax comment), after checking that every bound source
    file of this tree is in the archive with the same bytes."""
    try:
        with tarfile.open(archive, 'r:*') as tf:
            members = {(m.name[2:] if m.name.startswith('./') else m.name): m for m in tf.getmembers()}
            commit = tf.pax_headers.get('comment', '')
            for rel, digest in sorted(file_hashes.items()):
                m = members.get(rel)
                if m is None or not m.isfile():
                    _refuse(f'source archive lacks bound file {rel}')
                if hashlib.sha256(tf.extractfile(m).read()).hexdigest() != digest:
                    _refuse(f'source archive differs from the tree at {rel}')
    except (OSError, tarfile.TarError) as error:
        _refuse(f'source archive cannot be read: {error}')
    if not (_HEX40.fullmatch(commit) or _HEX64.fullmatch(commit)):
        _refuse('source archive records no commit')
    return commit


def source_identity(source_archive=None) -> dict:
    files = PG.source_file_hashes()
    commit = read_checkout_head(SOURCE_ROOT)
    basis, archive_sha = ('checkout' if commit else None), None
    if commit is None and source_archive is not None:
        commit, basis, archive_sha = archive_commit(Path(source_archive), files), 'archive', PG.sha256_file(source_archive)
    return dict(source_commit=commit, source_basis=basis, source_sha256=PG.combine_source_hashes(files),
                source_archive_sha256=archive_sha)


def pool_identity(pool_path) -> tuple[str, list]:
    """The team pool's sha256 and the exact contiguous constructor range its complete seed vector covers."""
    try:
        sha = PG.sha256_file(pool_path)
        with np.load(pool_path, allow_pickle=False) as archive:
            seeds = np.asarray(archive['seeds'])
    except (OSError, KeyError, ValueError) as error:
        _refuse(f'team pool cannot be read: {error!r}')
    if seeds.ndim != 1 or seeds.size == 0 or seeds.dtype.kind not in ('i', 'u'):
        raise InvalidPoolSeeds(
            f'team pool seeds must be a non-empty 1-D integer vector, got shape={seeds.shape} dtype={seeds.dtype}'
        )
    lo = int(seeds[0])
    hi = lo + int(seeds.size)
    if not (0 <= lo < hi <= 2**32):
        raise InvalidPoolSeeds(f'team pool seed range [{lo}, {hi}) is outside [0, 2^32)')
    if not np.array_equal(seeds.astype(np.int64, copy=False), np.arange(lo, hi, dtype=np.int64)):
        raise InvalidPoolSeeds(f'team pool seeds are not the exact contiguous vector [{lo}, {hi})')
    return sha, [lo, hi]


def _require_registered_waiver_file(path) -> tuple[Path, str]:
    """The qualifying verdict and its reader accept only the pinned committed waiver file (path and sha256)."""
    try:
        resolved = Path(path).resolve()
        committed = REGISTERED_DECLARED_MISMATCHES_PATH.resolve()
    except OSError as error:
        raise UnregisteredWaiverFile(f'declared-mismatches path cannot be resolved: {error}') from error
    if resolved != committed:
        raise UnregisteredWaiverFile(
            f'declared_mismatches_file must be the committed {committed}, got {resolved}'
        )
    if not resolved.is_file():
        raise UnregisteredWaiverFile(f'committed declared_mismatches_file is missing: {resolved}')
    digest = PG.sha256_file(resolved)
    if digest != REGISTERED_DECLARED_MISMATCHES_SHA256:
        raise UnregisteredWaiverFile(
            f'committed declared_mismatches_file sha256 {digest} != pinned {REGISTERED_DECLARED_MISMATCHES_SHA256}'
        )
    return resolved, digest


# ---------------------------------------------------------------------------------------------------------------------
# Rows.

def _strict_object(pairs):
    out = {}
    for k, v in pairs:
        if k in out:
            raise ValueError(f'duplicate key {k!r}')
        out[k] = v
    return out


def _no_constant(name):
    raise ValueError(f'non-finite constant {name}')


def _diff_fields(first_divergence, status):
    """The first-divergence fields of a row, normalised exactly as the gate's workers record them."""
    seen = []
    for d in first_divergence or ():
        fld = d['field'].strip().replace('*', '').replace('?', '')
        if fld and fld not in seen:
            seen.append(fld)
    return seen or [str(status)]


def _check_row(n, r, game, causes, order_keys, settings):
    loc = f'row {n} (pair {game})'
    if type(r) is not dict or set(r) != set(PG.RANDOM_ROW_KEYS):
        _refuse(f'{loc}: keys {sorted(r) if type(r) is dict else type(r).__name__} are not the registered row keys')
    st = r['status']
    if type(st) is not str:
        raise InvalidObservation(f'{loc}: status {st!r} is not a status string')
    m = _TURN_STATUS.fullmatch(st)
    if m:
        if settings['turn_cap'] is None or int(m.group(1)) != settings['turn_cap']:
            _refuse(f'{loc}: {st} contradicts the turn cap {settings["turn_cap"]}')
    elif st not in RANDOM_ALLOWED_STATIC_STATUSES:
        raise InvalidObservation(f'{loc}: status {st!r} is not in the closed random-play status set')
    for key in ('ordinary_turns', 'request_steps', 'digest_steps'):
        if not _int(r[key]):
            _refuse(f'{loc}: {key} must be a non-negative int, got {type(r[key]).__name__}')
    if r['mismatch_step'] is not None and not _int(r['mismatch_step']):
        _refuse(f'{loc}: mismatch_step must be null or a non-negative int')
    ac = r['attributed_cause']
    if ac is not None and not (type(ac) is str and ac in causes):
        _refuse(f'{loc}: attributed_cause {ac!r} is not null or a registered cause')
    fd = r['first_divergence']
    if fd is not None and (type(fd) is not list or not all(
            type(d) is dict and type(d.get('field')) is str and d['field'].strip() for d in fd)):
        _refuse(f'{loc}: first_divergence must be null or a list of diffs naming their field')
    tr = r['triggers']
    if type(tr) is not dict or set(tr) != set(causes) or not all(_int(v) for v in tr.values()):
        _refuse(f'{loc}: triggers must map exactly the registered causes to non-negative ints')
    oc = r['order_counts']
    if type(oc) is not dict or set(oc) != set(order_keys) or not all(_int(v) for v in oc.values()):
        _refuse(f'{loc}: order_counts must map exactly {list(order_keys)} to non-negative ints')
    ur = r['unresolved_roles']
    if type(ur) is not list or not all(type(x) is str for x in ur):
        _refuse(f'{loc}: unresolved_roles must be a list of strings')
    cd = r['comparison_digest']
    if type(cd) is not str or not _HEX64.fullmatch(cd):
        _refuse(f'{loc}: comparison_digest must be 64 lowercase hex')
    fi = r['firings']
    if type(fi) is not list:
        _refuse(f'{loc}: firings must be a list')
    if settings['turn_cap'] is not None and r['ordinary_turns'] > settings['turn_cap']:
        _refuse(f'{loc}: {r["ordinary_turns"]} ordinary turns exceed the turn cap')
    if r['request_steps'] > settings['request_cap']:
        _refuse(f'{loc}: {r["request_steps"]} request steps exceed the request cap')
    dsteps = r['digest_steps']
    rsteps = r['request_steps']
    if dsteps > rsteps + 1:
        raise InvalidObservation(f'{loc}: digest_steps ({dsteps}) exceeds request_steps + 1 ({rsteps + 1})')
    max_compared = dsteps - 2
    per_cause = Counter()
    seen = set()
    for f in fi:
        if type(f) is not dict or set(f) != set(PG.FIRING_KEYS):
            _refuse(f'{loc}: a firing has keys other than {list(PG.FIRING_KEYS)}')
        c = f['cause']
        if type(c) is not str or c not in causes or not _int(f['step'], -1) or not _int(f['count'], 1) \
                or type(f['observed']) is not bool or type(f['fields']) is not list \
                or not all(type(x) is str for x in f['fields']):
            _refuse(f'{loc}: firing {f!r} has an inexact type')
        allowed = set(PG.CONSEQUENTIAL_FIELDS.get(c, ()))
        if f['fields'] != sorted(set(f['fields'])) or not set(f['fields']) <= allowed \
                or f['observed'] is not bool(f['fields']):
            _refuse(f'{loc}: firing of {c} at step {f["step"]}: observed must mean a consequential field was compared')
        fstep = f['step']
        if f['observed']:
            if dsteps < 1 or fstep > max_compared:
                raise InvalidObservation(
                    f'{loc}: observed firing of {c} at step {fstep} is outside compared steps '
                    f'(digest_steps={dsteps})'
                )
        elif st not in PG.HARNESS_ERROR_STATUSES:
            if dsteps < 1 or fstep > max_compared:
                raise InvalidObservation(
                    f'{loc}: firing of {c} at step {fstep} is outside compared steps (digest_steps={dsteps})'
                )
        else:
            if (fstep >= 0 and fstep >= rsteps) or fstep > dsteps - 1:
                raise InvalidObservation(
                    f'{loc}: firing of {c} at step {fstep} exceeds row steps '
                    f'(request_steps={rsteps}, digest_steps={dsteps})'
                )
        if (c, fstep) in seen:
            _refuse(f'{loc}: two firings of {c} at step {fstep}')
        seen.add((c, fstep))
        per_cause[c] += f['count']
    if {c: v for c, v in tr.items() if v} != dict(per_cause):
        _refuse(f'{loc}: firings {dict(per_cause)} do not account for the triggers')
    if tr['equal_speed_switch_in'] != oc['p1_first'] + oc['p2_first']:
        _refuse(f'{loc}: equal-Speed triggers {tr["equal_speed_switch_in"]} != p1_first + p2_first')
    if oc['drag_p1_first'] > oc['p1_first'] or oc['drag_p2_first'] > oc['p2_first']:
        _refuse(f'{loc}: drag ties exceed the equal-Speed ties of their order')
    if oc['phazing_drag_ties'] != oc['drag_p1_first'] + oc['drag_p2_first']:
        _refuse(f'{loc}: phazing_drag_ties != drag_p1_first + drag_p2_first')
    if pgr.is_matched_status(st):
        if ac is not None or fd is not None or r['mismatch_step'] is not None:
            _refuse(f'{loc}: a matched row records a divergence')
        if rsteps < 1 or dsteps != rsteps + 1:
            raise InvalidObservation(
                f'{loc}: matched row must compare initial and every request step '
                f'(request_steps={rsteps}, digest_steps={dsteps})'
            )
        if ur:
            raise InvalidObservation(f'{loc}: a matched row cannot carry unresolved_roles {ur!r}')
        if m and r['ordinary_turns'] != settings['turn_cap']:
            raise InvalidObservation(
                f'{loc}: {st} requires ordinary_turns == {settings["turn_cap"]}, got {r["ordinary_turns"]}'
            )
    elif st == 'REQUEST_CAP':
        if rsteps != settings['request_cap'] or dsteps != rsteps + 1:
            raise InvalidObservation(
                f'{loc}: REQUEST_CAP requires request_steps == {settings["request_cap"]} and '
                f'digest_steps == {settings["request_cap"] + 1} (got {rsteps}, {dsteps})'
            )
        if ac is not None or fd is not None or r['mismatch_step'] is not None or ur:
            raise InvalidObservation(f'{loc}: REQUEST_CAP row carries divergence or unresolved roles')
    elif st in ('STATE_MISMATCH', 'TERMINAL_MISMATCH'):
        if rsteps < 1 or dsteps != rsteps + 1 or r['mismatch_step'] != rsteps - 1:
            raise InvalidObservation(
                f'{loc}: {st} requires request_steps >= 1, digest_steps == request_steps + 1, '
                f'and mismatch_step == request_steps - 1'
            )
        if not fd:
            raise InvalidObservation(f'{loc}: {st} requires non-empty first_divergence')
    elif st == 'LEGAL_ACTION_MISMATCH':
        if rsteps < 1 or dsteps not in (rsteps, rsteps + 1) or r['mismatch_step'] != rsteps - 1:
            raise InvalidObservation(
                f'{loc}: LEGAL_ACTION_MISMATCH requires request_steps >= 1, '
                f'digest_steps in (request_steps, request_steps + 1), and mismatch_step == request_steps - 1'
            )
        if not fd:
            raise InvalidObservation(f'{loc}: LEGAL_ACTION_MISMATCH requires non-empty first_divergence')
    elif st == 'UNRESOLVED_CHANCE_ROLE':
        if rsteps < 1 or dsteps != rsteps or r['mismatch_step'] != rsteps - 1 or not ur:
            raise InvalidObservation(
                f'{loc}: UNRESOLVED_CHANCE_ROLE requires request_steps >= 1, digest_steps == request_steps, '
                f'mismatch_step == request_steps - 1, and non-empty unresolved_roles'
            )
    elif st == 'INITIAL_CONTRACT_MISMATCH':
        if rsteps != 0 or dsteps != 1 or r['mismatch_step'] is not None or not fd:
            raise InvalidObservation(
                f'{loc}: INITIAL_CONTRACT_MISMATCH requires request_steps == 0, digest_steps == 1, '
                f'mismatch_step is null, and non-empty first_divergence'
            )
    elif st == 'UNRESOLVED_INITIAL_CHANCE':
        if rsteps != 0 or dsteps != 1 or r['mismatch_step'] is not None or not ur:
            raise InvalidObservation(
                f'{loc}: UNRESOLVED_INITIAL_CHANCE requires request_steps == 0, digest_steps == 1, '
                f'mismatch_step is null, and non-empty unresolved_roles'
            )


def read_rows(rows_path, *, first_game, games, settings) -> tuple[bytes, list]:
    """Parse and check the rows file (the bytes hashed are the bytes parsed): exactly one row per registered pair,
    in pair order, every row exact."""
    try:
        data = Path(rows_path).read_bytes()
    except OSError as error:
        _refuse(f'no per-pair rows: {error}')
    lines = data.split(b'\n')
    if lines and lines[-1] == b'':
        lines.pop()
    if not lines:
        _refuse('no per-pair rows: the rows file is empty')
    causes = frozenset(PG.CAUSE_IDS)
    order_keys = row_order_keys()
    rows, at = [], {}
    for n, line in enumerate(lines, 1):
        try:
            r = json.loads(line, object_pairs_hook=_strict_object, parse_constant=_no_constant)
        except ValueError as error:
            _refuse(f'row {n}: not one exact JSON object ({error})')
        g = r.get('game_id') if type(r) is dict else None
        if not _int(g) or not (first_game <= g < first_game + games):
            _refuse(f'row {n}: game_id {g!r} is not an int inside the registered roster')
        if g in at:
            _refuse(f'row {n}: pair {g} duplicated (first at row {at[g]})')
        at[g] = n
        _check_row(n, r, g, causes, order_keys, settings)
        rows.append(r)
    if [r['game_id'] for r in rows] != list(range(first_game, first_game + games)):
        absent = [p for p in range(first_game, first_game + games) if p not in at]
        if absent:
            _refuse(f'coverage: {len(absent)} registered pairs have no row (first {absent[:10]})')
        _refuse('rows are not in pair order')
    return data, rows


def aggregate_rows(rows) -> dict:
    """Every random-play total, recomputed from the rows alone (the gate's worker rules)."""
    status = Counter()
    triggers = Counter({c: 0 for c in PG.CAUSE_IDS})
    observed = Counter({c: 0 for c in PG.CAUSE_IDS})
    orders = Counter({k: 0 for k in row_order_keys()})
    observed_orders = Counter({k: 0 for k in row_order_keys()})
    mm = Counter({c: 0 for c in PG.CAUSE_IDS})
    unattributed = harness = unresolved = 0
    first_divergences = []
    for r in rows:
        st = r['status']
        status[st] += 1
        triggers.update(r['triggers'])
        orders.update(r['order_counts'])
        eq = [f for f in r['firings'] if f['cause'] == 'equal_speed_switch_in']
        if all(f['observed'] for f in eq):
            observed_orders.update(r['order_counts'])
        for f in r['firings']:
            if f['observed']:
                observed[f['cause']] += f['count']
        unresolved += bool(r['unresolved_roles'])
        if st in PG.HARNESS_ERROR_STATUSES:
            harness += 1
        elif not pgr.is_matched_status(st):
            cause = r['attributed_cause']
            step = r['mismatch_step'] or 0
            for fld in _diff_fields(r['first_divergence'], st):
                first_divergences.append(dict(pair=r['game_id'], step=step, field=fld, cause=cause))
            if cause is not None:
                mm[cause] += 1
            else:
                unattributed += 1
    matched = sum(v for k, v in status.items() if pgr.is_matched_status(k))
    return dict(
        games=len(rows), status_counts=dict(status), matched=matched, nonmatched=len(rows) - matched,
        harness_errors=harness, unattributed_mismatches=unattributed, rows_with_unresolved_roles=unresolved,
        triggers=dict(triggers), observed_firings=dict(observed),
        order_counts=dict(orders), observed_order_counts=dict(observed_orders),
        mismatches_by_cause=dict(mm), first_divergences=first_divergences,
    )


# ---------------------------------------------------------------------------------------------------------------------
# Directed case records.

def _check_case_record(i, rec, causes, order_keys):
    loc = f'directed case record {i}'
    if type(rec) is not dict or set(rec) != CASE_RECORD_KEYS:
        _refuse(f'{loc}: keys are not {sorted(CASE_RECORD_KEYS)}')
    if not (type(rec['scenario']) is str and rec['scenario'].strip() and type(rec['case']) is str and rec['case']):
        _refuse(f'{loc}: scenario and case must be non-empty strings')
    if not pgr.exact_seed(rec['seed'], list):
        _refuse(f'{loc}: seed must be a list of {pgr.SEED_LENGTH} non-negative ints')
    cause, check = rec['cause'], rec['check']
    if cause is not None and not (type(cause) is str and cause in causes):
        _refuse(f'{loc}: cause {cause!r} is not null or a registered cause')
    if check is not None and not (pgr.nonempty_str(check, stripped=True, no_wildcards=True) and check not in causes):
        _refuse(f'{loc}: check {check!r} is not null or a check group')
    if cause is not None and check is not None:
        _refuse(f'{loc}: a case is counted under a cause or a check group, not both')
    if cause is None and check is None:
        raise InvalidObservation(f'{loc}: a directed case must name a registered cause or a check group')
    if type(rec['status']) is not str or rec['status'] not in DIRECTED_ALLOWED_STATUSES:
        raise InvalidObservation(f'{loc}: status {rec["status"]!r} is not in the closed directed status set')
    det = rec['detected']
    if type(det) is not dict or set(det) != set(causes) or not all(_int(v) for v in det.values()):
        _refuse(f'{loc}: detected must map exactly the registered causes to non-negative ints')
    od = rec['orders']
    if type(od) is not dict or set(od) != set(order_keys) or not all(_int(v) for v in od.values()):
        _refuse(f'{loc}: orders must map exactly {list(order_keys)} to non-negative ints')
    if od['drag_p1_first'] > od['p1_first'] or od['drag_p2_first'] > od['p2_first']:
        _refuse(f'{loc}: drag ties exceed the equal-Speed ties of their order')
    if od['phazing_drag_ties'] != od['drag_p1_first'] + od['drag_p2_first']:
        _refuse(f'{loc}: phazing_drag_ties != drag_p1_first + drag_p2_first')


def aggregate_directed(directed) -> dict:
    """Every directed total, recomputed from the per-case records; divergence records reconciled case by case."""
    causes = frozenset(PG.CAUSE_IDS)
    order_keys = row_order_keys()
    if directed is None:
        records, divs = [], []
    else:
        if type(directed) is not dict:
            _refuse('directed evidence must be an object')
        records, divs = directed.get('case_records'), directed.get('directed_first_divergences')
        if type(records) is not list:
            _refuse('directed evidence carries no per-case records')
        if type(divs) is not list:
            _refuse('directed evidence carries no divergence records')
    triggers = Counter({c: 0 for c in PG.CAUSE_IDS})
    mm = Counter({c: 0 for c in PG.CAUSE_IDS})
    orders = Counter({k: 0 for k in order_keys})
    observed_orders = Counter({k: 0 for k in order_keys})
    status = Counter()
    groups: dict = {}
    harness = 0
    units = {}
    diverging = {}
    for i, rec in enumerate(records):
        _check_case_record(i, rec, causes, order_keys)
        unit = (rec['scenario'], rec['case'], tuple(rec['seed']))
        if unit in units:
            _refuse(f'directed case record {i}: case {unit!r} recorded twice')
        units[unit] = rec
        st, cause, check = rec['status'], rec['cause'], rec['check']
        status[st] += 1
        orders.update(rec['orders'])
        triggers['equal_speed_switch_in'] += rec['orders']['p1_first'] + rec['orders']['p2_first']
        if check is not None:
            g = groups.setdefault(check, dict(scenarios=set(), cases=0, triggers=0, mismatches=0))
            g['scenarios'].add(rec['scenario'])
            g['cases'] += 1
        if st in PG.DIRECTED_HARNESS_ERROR_STATUSES:
            harness += 1
            continue
        if st not in DIRECTED_EXACT_STATUSES and st not in PG.DIRECTED_MISMATCH_STATUSES:
            raise InvalidObservation(f'directed case {unit!r}: status {st!r} is not in the closed directed status set')
        observed_orders.update(rec['orders'])
        if cause is not None and cause != 'equal_speed_switch_in':
            if not rec['detected'][cause]:
                _refuse(f'directed case {unit!r}: counted for {cause} but the detector never observed {cause}')
            triggers[cause] += 1
        elif check is not None:
            groups[check]['triggers'] += 1
        if st in PG.DIRECTED_MISMATCH_STATUSES:
            if cause is not None:
                mm[cause] += 1
            if check is not None:
                groups[check]['mismatches'] += 1
            diverging[unit] = cause if cause is not None else check
    seen_div = {}
    pairs = set()
    for j, d in enumerate(divs):
        loc = f'directed divergence record {j}'
        pgr.check_exact_keys(d, pgr.DIRECTED_DIVERGENCE_KEYS, loc)
        if not pgr.exact_seed(d['seed'], list) or not _int(d['step']) \
                or not pgr.nonempty_str(d['field'], stripped=True, no_wildcards=True) \
                or type(d['scenario']) is not str or type(d['case']) is not str or type(d['check']) is not str:
            _refuse(f'{loc}: inexact types')
        unit = (d['scenario'], d['case'], tuple(d['seed']))
        if unit not in diverging or diverging[unit] != d['check']:
            _refuse(f'{loc}: no diverging case record {unit!r} counted under {d["check"]!r}')
        if seen_div.setdefault(unit, d['step']) != d['step']:
            _refuse(f'{loc}: conflicting first-divergence steps for {unit!r}')
        if (unit, d['field']) in pairs:
            _refuse(f'{loc}: duplicate field {d["field"]!r} for {unit!r}')
        pairs.add((unit, d['field']))
    missing = sorted(u for u in diverging if u not in seen_div)
    if missing:
        _refuse(f'diverging directed cases without divergence records: {missing[:5]}')
    digest = hashlib.sha256(canonical(dict(
        case_records=sorted(records, key=lambda r: (r['scenario'], r['case'], r['seed'])),
        directed_first_divergences=sorted(divs, key=canonical)))).hexdigest()
    return dict(
        total_cases=len(records), status_counts=dict(status), harness_errors=harness,
        triggers=dict(triggers), mismatches_by_cause=dict(mm), order_counts=dict(orders),
        observed_order_counts=dict(observed_orders),
        additional_directed_checks={g: dict(v, scenarios=len(v['scenarios'])) for g, v in sorted(groups.items())},
        first_divergences=[dict(d) for d in divs], records_sha256=digest,
    )


# ---------------------------------------------------------------------------------------------------------------------
# Stored aggregates: each must equal its recomputation (exact types first).

def _counts(value, loc):
    if type(value) is not dict or not all(type(k) is str and _int(v) for k, v in value.items()):
        _refuse(f'{loc}: must map strings to non-negative ints')
    return {k: v for k, v in value.items() if v}


def _agree(loc, stored, mine, kind='exact'):
    if kind == 'counts':
        ok = _counts(stored, loc) == {k: v for k, v in mine.items() if v}
    elif kind == 'records':
        ok = type(stored) is list and sorted(map(canonical, stored)) == sorted(map(canonical, mine))
    else:
        ok = type(stored) is type(mine) and canonical(stored) == canonical(mine)
    if not ok:
        _refuse(f'stored aggregate {loc} disagrees with the rows and records')


def check_stored(stored, *, rand, dirx, roster, settings, bindings):
    if stored is None:
        return []
    if type(stored) is not dict or not set(stored) <= STORED_LABELS:
        _refuse(f'stored aggregates must be labelled {sorted(STORED_LABELS)}')
    order_keys = tuple(PG.empty_order_counts())
    rp = stored.get('random_play')
    if rp is not None:
        if type(rp) is not dict:
            _refuse('stored random_play must be an object')
        exact = dict(games=roster['games'], first_game=roster['first_game'], matched=rand['matched'],
                     nonmatched=rand['nonmatched'], harness_errors=rand['harness_errors'],
                     unattributed_mismatches=rand['unattributed_mismatches'], skips=0,
                     constructor_range=roster['constructor_range'], pool_sha256=bindings['pool_sha256'],
                     turn_cap=settings['turn_cap'], request_cap=settings['request_cap'],
                     full_state=settings['full_state'])
        for k, mine in exact.items():
            if k in rp:
                _agree(f'random_play.{k}', rp[k], mine)
        for k, mine in (('status_counts', rand['status_counts']), ('triggers', rand['triggers']),
                        ('mismatches_by_cause', rand['mismatches_by_cause']),
                        ('order_counts', {k2: rand['order_counts'][k2] for k2 in order_keys})):
            if k in rp:
                _agree(f'random_play.{k}', rp[k], mine, 'counts')
        if 'first_divergences' in rp:
            _agree('random_play.first_divergences', rp['first_divergences'], rand['first_divergences'])
    rc = stored.get('receipt')
    if rc is not None:
        if type(rc) is not dict or rc.get('schema') != pgr.SCHEMA:
            _refuse(f'stored receipt must be a {pgr.SCHEMA} object')
        mism = rand['nonmatched']
        exact = dict(source_commit=bindings['source_commit'], source_sha256=bindings['source_sha256'],
                     showdown_commit=bindings['showdown_commit'], pool_sha256=bindings['pool_sha256'],
                     format_id=settings['format_id'], roster=roster, pairs_expected=roster['games'],
                     pairs_completed=roster['games'], matched=rand['matched'], mismatches=mism,
                     additional_directed_checks=dirx['additional_directed_checks'])
        for k, mine in exact.items():
            if k in rc:
                _agree(f'receipt.{k}', rc[k], mine)
        if 'status_counts' in rc:
            _agree('receipt.status_counts', rc['status_counts'], rand['status_counts'], 'counts')
        if 'equal_speed_order_counts' in rc:
            _agree('receipt.equal_speed_order_counts', rc['equal_speed_order_counts'],
                   {k: rand['order_counts'][k] + dirx['order_counts'][k]
                    for k in ('p1_first', 'p2_first', 'phazing_drag_ties')})
        if 'causes' in rc:
            if type(rc['causes']) is not dict or set(rc['causes']) != set(PG.CAUSE_IDS):
                _refuse('stored aggregate receipt.causes disagrees with the registered causes')
            for c in PG.CAUSE_IDS:
                entry = rc['causes'][c]
                if type(entry) is not dict:
                    _refuse(f'stored aggregate receipt.causes.{c} must be an object')
                for k, mine in (('random_triggers', rand['triggers'][c]), ('directed_triggers', dirx['triggers'][c]),
                                ('mismatches', rand['mismatches_by_cause'][c] + dirx['mismatches_by_cause'][c])):
                    if k in entry:
                        _agree(f'receipt.causes.{c}.{k}', entry[k], mine)
        if 'first_divergences' in rc:
            _agree('receipt.first_divergences', rc['first_divergences'], rand['first_divergences'], 'records')
        if 'directed_first_divergences' in rc:
            _agree('receipt.directed_first_divergences', rc['directed_first_divergences'],
                   dirx['first_divergences'], 'records')
    return sorted(k for k in stored if stored[k] is not None)


def directed_hits_have_records(stored_triggers, dirx):
    """Every directed hit the run reports, cause by cause, is a case record that observed that cause."""
    stored = _counts(stored_triggers, 'directed.triggers')
    for c in sorted(set(stored) | {c for c, v in dirx['triggers'].items() if v}):
        if stored.get(c, 0) != dirx['triggers'].get(c, 0):
            _refuse(f'directed hits of {c} ({stored.get(c, 0)}) are not the case records that observed it '
                    f'({dirx["triggers"].get(c, 0)} case records)')


def check_stored_directed(directed, dirx, bindings):
    """The directed run's own totals must equal the totals its case records give."""
    if directed is None:
        return
    order_keys = tuple(PG.empty_order_counts())
    if 'triggers' in directed:
        directed_hits_have_records(directed['triggers'], dirx)
    for k, mine in (('mismatches_by_cause', dirx['mismatches_by_cause']), ('status_counts', dirx['status_counts']),
                    ('order_counts', {k2: dirx['order_counts'][k2] for k2 in order_keys})):
        if k in directed:
            _agree(f'directed.{k}', directed[k], mine, 'counts')
    for k, mine in (('total_cases', dirx['total_cases']), ('harness_errors', dirx['harness_errors']),
                    ('skips', 0), ('pool_sha256', bindings['pool_sha256']),
                    ('additional_directed_checks', dirx['additional_directed_checks'])):
        if k in directed:
            _agree(f'directed.{k}', directed[k], mine)


# ---------------------------------------------------------------------------------------------------------------------
# The verdict.

def _unreachable(showdown_commit):
    """The pinned unreachable table, applied by cause name: a cause is exempt only through its pinned row, its census
    bytes and predicate, at the pinned simulator revision read from the checkout."""
    exempt, failures = [], []
    for cause, pinned in sorted(pgr.PINNED_UNREACHABLE.items()):
        if cause not in PG.CAUSE_IDS:
            continue
        decl = pgr.UnreachableCause(pinned.cause, pinned.reason, pinned.census_path, pinned.census_sha256)
        try:
            pgr.check_unreachable_declaration(decl, f'pinned {cause}', showdown_commit=showdown_commit or '')
        except pgr.Refused as error:
            failures.append(f'unreachable exemption for {cause!r} not admitted: {error}')
            continue
        exempt.append(cause)
    return exempt, failures


def floor_rule(cause) -> str:
    """How a cause meets the trigger floor, stated by name: 'observed' (random firings the comparator observed plus
    observed directed cases) or 'directed_only' (observed directed cases alone)."""
    if cause in DIRECTED_ONLY_CAUSES:
        return 'directed_only'
    if not PG.CONSEQUENTIAL_FIELDS.get(cause):
        _refuse(f'cause {cause!r} has no consequential field the comparator checks and no named floor rule')
    return 'observed'


def derive_witnessed_verdict(*, rand, dirx, settings, bindings, declared) -> dict:
    """The one function a qualifying verdict comes from. Inputs are recomputed evidence only."""
    failures = []
    for key, value in REGISTERED_SETTINGS.items():
        if settings[key] != value:
            failures.append(f'{key}={settings[key]!r} is not the registered {value!r}')
    if bindings['source_commit'] is None:
        failures.append('source commit could not be read from a checkout or a matching source archive')
    if bindings['showdown_commit'] is None:
        failures.append('simulator revision could not be read from its checkout')
    elif bindings['showdown_commit'] != pgr.SHOWDOWN_REVISION:
        failures.append(f'simulator revision {bindings["showdown_commit"]} is not the registered '
                        f'{pgr.SHOWDOWN_REVISION}')
    exempt, unreachable_failures = _unreachable(bindings['showdown_commit'])
    failures += unreachable_failures
    if rand['harness_errors']:
        failures.append(f'{rand["harness_errors"]} random-play pairs ended in a harness error')
    if dirx['harness_errors']:
        failures.append(f'{dirx["harness_errors"]} directed cases ended in a harness error')

    causes = {}
    for c in PG.CAUSE_IDS:
        rule = floor_rule(c)
        q = dirx['triggers'][c] + (rand['observed_firings'][c] if rule == 'observed' else 0)
        causes[c] = dict(random_triggers=rand['triggers'][c], random_observed_firings=rand['observed_firings'][c],
                         directed_triggers=dirx['triggers'][c], floor_rule=rule, qualifying_hits=q,
                         exempt=c in exempt,
                         random_mismatches=rand['mismatches_by_cause'][c],
                         directed_mismatches=dirx['mismatches_by_cause'][c])
        if c in exempt:
            if rand['triggers'][c]:
                failures.append(f'unreachable cause {c!r} fired {rand["triggers"][c]} times in random play: '
                                'declaration refuted')
        elif q < pgr.MIN_TRIGGERS and rule == 'directed_only':
            failures.append(f'cause {c!r} has only {q} observed directed cases (minimum {pgr.MIN_TRIGGERS}; '
                            f'{DIRECTED_ONLY_CAUSES[c]})')
        elif q < pgr.MIN_TRIGGERS:
            failures.append(f'cause {c!r} has only {q} qualifying hits (minimum {pgr.MIN_TRIGGERS})')

    ro, do = rand['observed_order_counts'], dirx['observed_order_counts']
    ties = {}
    for side in ('p1_first', 'p2_first'):
        drag = 'drag_' + side
        ties[side] = ro[side] + do[side]
        ties['ordinary_' + side] = ro[side] - ro[drag] + do[side] - do[drag]
        ties[drag] = ro[drag] + do[drag]
    for k in REQUIRED_TIE_ORDERS:
        if ties[k] == 0:
            failures.append(f'equal-Speed order {k} never observed')

    rand_declared = {(e.pair, e.step, e.field): e for e in declared.random_mismatches}
    dir_declared = {pgr.directed_key(e.scenario, e.case, e.seed, e.step, e.field): e
                    for e in declared.directed_mismatches}
    waived_r = waived_d = 0
    seen_r, seen_d = set(), set()
    for d in rand['first_divergences']:
        key = (d['pair'], d['step'], d['field'])
        seen_r.add(key)
        if key in rand_declared:
            waived_r += 1
        else:
            failures.append(f'unnamed random-play mismatch: pair={key[0]} step={key[1]} field={key[2]}')
    for key, e in sorted(rand_declared.items()):
        if key not in seen_r and not e.optional:
            failures.append(f'unobserved named random-play mismatch: pair={key[0]} step={key[1]} field={key[2]}')
    for d in dirx['first_divergences']:
        key = pgr.directed_key(d['scenario'], d['case'], d['seed'], d['step'], d['field'])
        seen_d.add(key)
        if key in dir_declared:
            waived_d += 1
        else:
            failures.append(f'unnamed directed mismatch: scenario={d["scenario"]} case={d["case"]} '
                            f'seed={list(d["seed"])} step={d["step"]} field={d["field"]}')
    for key, e in sorted(dir_declared.items()):
        if key not in seen_d and not e.optional:
            failures.append(f'unobserved named directed mismatch: scenario={e.scenario} case={e.case} '
                            f'seed={list(e.seed)} step={e.step} field={e.field}')

    evidence = dict(
        status_counts=rand['status_counts'], matched=rand['matched'], mismatches=rand['nonmatched'],
        harness_errors=rand['harness_errors'], unattributed_mismatches=rand['unattributed_mismatches'],
        rows_with_unresolved_roles=rand['rows_with_unresolved_roles'], causes=causes,
        random_order_counts=rand['order_counts'], random_observed_order_counts=ro,
        directed_order_counts=dirx['order_counts'], directed_observed_order_counts=do,
        equal_speed_ties=ties, directed_cases=dirx['total_cases'], directed_status_counts=dirx['status_counts'],
        directed_harness_errors=dirx['harness_errors'], additional_directed_checks=dirx['additional_directed_checks'],
        waived_random_observations=waived_r, random_waiver_keys=len(rand_declared),
        waived_directed_observations=waived_d, directed_waiver_keys=len(dir_declared),
    )
    return dict(passed=not failures, failures=failures, evidence=evidence, exempt=exempt)


def _verify_run_core(*, rows_path, pool_path, showdown_root, first_game, games, registered_range, directed,
                     settings, stored=None, declared_mismatches_file=REGISTERED_DECLARED_MISMATCHES_PATH,
                     source_archive=None, qualifying: bool) -> dict:
    if not _int(first_game) or not _int(games, 1):
        _refuse('first_game must be a non-negative int and games a positive int')
    reg = list(pgr.validate_registered_range(registered_range, 'registered_range'))
    if qualifying:
        expected_reg = list(REGISTERED_CONSTRUCTOR_RANGE)
        if first_game != REGISTERED_FIRST_GAME or games != REGISTERED_GAMES or reg != expected_reg:
            raise UnregisteredRoster(
                f'unregistered acceptance roster: got first_game={first_game}, games={games}, '
                f'constructor_range={reg}; registered roster is first_game={REGISTERED_FIRST_GAME}, '
                f'games={REGISTERED_GAMES}, constructor_range={expected_reg} '
                f'(roster sha256 {REGISTERED_ROSTER_SHA256})'
            )
    if type(settings) is not dict or set(settings) != SETTINGS_KEYS:
        _refuse(f'settings must carry exactly {sorted(SETTINGS_KEYS)}')
    if type(settings['full_state']) is not bool or not _int(settings['request_cap'], 1) \
            or not (settings['turn_cap'] is None or _int(settings['turn_cap'], 1)) \
            or not pgr.nonempty_str(settings['format_id'], stripped=True):
        _refuse('settings have inexact types')
    pool_sha, pool_range = pool_identity(pool_path)
    if pool_range != reg:
        _refuse(f'the team pool covers constructor range {pool_range}, not the registered {reg}')
    if 2 * (first_game + games) > reg[1] - reg[0]:
        _refuse('the roster needs more teams than the registered range holds')
    roster = dict(first_game=first_game, games=games, constructor_range=reg)

    if qualifying:
        declared_path, declared_sha = _require_registered_waiver_file(declared_mismatches_file)
    else:
        declared_path = Path(declared_mismatches_file)
        declared_sha = PG.sha256_file(declared_path)

    data, rows = read_rows(rows_path, first_game=first_game, games=games, settings=settings)
    addr_sha = addresses_sha256([r['game_id'] for r in rows], band_lo=reg[0])
    if qualifying and addr_sha != REGISTERED_ADDRESSES_SHA256:
        raise UnregisteredRoster(
            f'row addresses sha256 {addr_sha} != registered {REGISTERED_ADDRESSES_SHA256}'
        )
    rand = aggregate_rows(rows)
    dirx = aggregate_directed(directed)
    declared = pgr.load_declared_mismatches(declared_path)
    bindings = dict(
        rows_file=Path(rows_path).name, rows_sha256=hashlib.sha256(data).hexdigest(),
        directed_records_sha256=dirx['records_sha256'], **source_identity(source_archive),
        showdown_commit=read_checkout_head(showdown_root), pool_sha256=pool_sha,
        declared_mismatches_sha256=declared_sha, unreachable_causes=[],
        roster_sha256=(REGISTERED_ROSTER_SHA256 if qualifying else None),
        addresses_sha256=addr_sha,
    )
    check_stored_directed(directed, dirx, bindings)
    check_stored(stored, rand=rand, dirx=dirx, roster=roster, settings=settings, bindings=bindings)
    result = derive_witnessed_verdict(rand=rand, dirx=dirx, settings=settings, bindings=bindings, declared=declared)
    bindings['unreachable_causes'] = result['exempt']
    if qualifying:
        return dict(schema=SCHEMA, passed=result['passed'], failures=result['failures'], bindings=bindings,
                    roster=roster, settings=dict(settings), evidence=result['evidence'])
    return dict(schema=DIAGNOSTIC_SCHEMA, qualifying=False, reason=DIAGNOSTIC_REASON,
                mechanics_ok=result['passed'], failures=result['failures'], bindings=bindings,
                roster=roster, settings=dict(settings), evidence=result['evidence'])


def verify_witnessed_run(*, rows_path, pool_path, showdown_root, first_game=REGISTERED_FIRST_GAME,
                         games=REGISTERED_GAMES, registered_range=REGISTERED_CONSTRUCTOR_RANGE, directed,
                         settings=None, stored=None,
                         declared_mismatches_file=REGISTERED_DECLARED_MISMATCHES_PATH,
                         source_archive=None) -> dict:
    """Verify a qualifying acceptance run over the independently registered 40,000-pair roster and derive its verdict.

    Refuses with UnregisteredRoster unless first_game == 0, games == 40,000, constructor_range ==
    [3508020000, 3508220000), and the rows' pair addresses match REGISTERED_ADDRESSES_SHA256. Refuses with
    UnregisteredWaiverFile unless declared_mismatches_file is the committed repository file with the pinned sha256.
    For smaller mechanics runs, call verify_mechanics_diagnostic (always non-qualifying)."""
    return _verify_run_core(
        rows_path=rows_path, pool_path=pool_path, showdown_root=showdown_root, first_game=first_game, games=games,
        registered_range=registered_range, directed=directed,
        settings=dict(REGISTERED_SETTINGS) if settings is None else settings,
        stored=stored, declared_mismatches_file=declared_mismatches_file, source_archive=source_archive,
        qualifying=True,
    )


def verify_mechanics_diagnostic(*, rows_path, pool_path, showdown_root, first_game, games, registered_range, directed,
                                settings, stored=None,
                                declared_mismatches_file=REGISTERED_DECLARED_MISMATCHES_PATH,
                                source_archive=None) -> dict:
    """Verify a smaller mechanics run over its own roster and return a NON-QUALIFYING diagnostic document.

    Enforces every row, pool-seed, directed-record, stored-aggregate, provenance, floor, tie-order and waiver check,
    but uses DIAGNOSTIC_SCHEMA with qualifying=False and no `passed` field; exit_status is always 1."""
    return _verify_run_core(
        rows_path=rows_path, pool_path=pool_path, showdown_root=showdown_root, first_game=first_game, games=games,
        registered_range=registered_range, directed=directed, settings=settings, stored=stored,
        declared_mismatches_file=declared_mismatches_file, source_archive=source_archive, qualifying=False,
    )


def check_witnessed_verdict(document, *, rows_path, pool_path, showdown_root, directed, stored=None,
                            declared_mismatches_file=REGISTERED_DECLARED_MISMATCHES_PATH, source_archive=None):
    """Qualifying reader: re-derive the verdict against the independently registered 40,000-pair roster, registered
    settings and pinned waiver file (never learned from ``document``) and refuse a document that differs in any field."""
    if type(document) is not dict or set(document) != VERDICT_KEYS or document.get('schema') != SCHEMA:
        _refuse('not a witnessed verdict document')
    roster = document['roster']
    if type(roster) is not dict or set(roster) != {'first_game', 'games', 'constructor_range'}:
        _refuse('witnessed verdict roster has inexact keys')
    expected_roster = _registered_roster_summary()
    if roster != expected_roster:
        raise UnregisteredRoster(
            f'witnessed verdict roster {roster!r} is not the registered acceptance roster {expected_roster!r} '
            f'(roster sha256 {REGISTERED_ROSTER_SHA256})'
        )
    if document['settings'] != REGISTERED_SETTINGS:
        _refuse(f'witnessed verdict settings {document["settings"]!r} are not the registered {REGISTERED_SETTINGS!r}')
    again = verify_witnessed_run(
        rows_path=rows_path, pool_path=pool_path, showdown_root=showdown_root,
        first_game=REGISTERED_FIRST_GAME, games=REGISTERED_GAMES, registered_range=REGISTERED_CONSTRUCTOR_RANGE,
        directed=directed, settings=dict(REGISTERED_SETTINGS), stored=stored,
        declared_mismatches_file=declared_mismatches_file, source_archive=source_archive)
    if canonical(again) != canonical(document):
        _refuse('witnessed verdict differs from the verdict its evidence gives')
    return again


def check_mechanics_diagnostic(document, *, rows_path, pool_path, showdown_root, first_game, games, registered_range,
                               directed, settings, stored=None,
                               declared_mismatches_file=REGISTERED_DECLARED_MISMATCHES_PATH, source_archive=None):
    """Non-qualifying diagnostic reader: re-derive from caller-supplied roster and settings (never learned from
    ``document``) and refuse any difference."""
    if type(document) is not dict or set(document) != DIAGNOSTIC_KEYS or document.get('schema') != DIAGNOSTIC_SCHEMA:
        _refuse('not a mechanics diagnostic document')
    if document.get('qualifying') is not False or document.get('reason') != DIAGNOSTIC_REASON:
        _refuse('mechanics diagnostic must carry qualifying=false and the fixed non-qualifying reason')
    again = verify_mechanics_diagnostic(
        rows_path=rows_path, pool_path=pool_path, showdown_root=showdown_root, first_game=first_game, games=games,
        registered_range=registered_range, directed=directed, settings=settings, stored=stored,
        declared_mismatches_file=declared_mismatches_file, source_archive=source_archive)
    if canonical(again) != canonical(document):
        _refuse('mechanics diagnostic differs from the result its evidence gives')
    return again


# ---------------------------------------------------------------------------------------------------------------------
# One verdict -> JSON, Markdown, exit status.

def refusal_document(error) -> dict:
    return dict(schema=REFUSAL_SCHEMA, passed=False, refused=str(error))


def render_markdown(document) -> str:
    if document.get('schema') == REFUSAL_SCHEMA:
        return f"# Pin gate witnessed verdict\n\n- Verdict: **REFUSED**\n- Reason: {document['refused']}\n"
    is_diag = document.get('schema') == DIAGNOSTIC_SCHEMA
    b, ev = document['bindings'], document['evidence']
    if is_diag:
        header = [
            '# Pin gate mechanics diagnostic (NON-QUALIFYING)',
            '',
            f"- Result: **NON-QUALIFYING DIAGNOSTIC** (mechanics_ok={document['mechanics_ok']}; {document['reason']})",
        ]
    else:
        header = [
            '# Pin gate witnessed verdict',
            '',
            f"- Verdict: **{'PASS' if document['passed'] is True else 'FAIL'}**",
        ]
    lines = header + [
        f"- Roster: pairs [{document['roster']['first_game']}, "
        f"{document['roster']['first_game'] + document['roster']['games']}), "
        f"constructor range {document['roster']['constructor_range']}, "
        f"roster sha256 {b.get('roster_sha256')}, addresses sha256 {b.get('addresses_sha256')}",
        f"- Settings: {json.dumps(document['settings'], sort_keys=True)}",
        f"- Source {b['source_commit']} ({b['source_basis']}), tree {b['source_sha256']}; simulator {b['showdown_commit']}",
        f"- Rows sha256 {b['rows_sha256']}; directed records sha256 {b['directed_records_sha256']}",
        f"- Matched {ev['matched']}, mismatches {ev['mismatches']}, harness errors {ev['harness_errors']}",
        f"- Equal-Speed ties: {json.dumps(ev['equal_speed_ties'], sort_keys=True)}",
        '',
        '| Cause | Random triggers | Random observed | Directed | Qualifying | Exempt |',
        '|---|---:|---:|---:|---:|---|',
    ]
    for c, e in sorted(ev['causes'].items()):
        lines.append(f"| `{c}` | {e['random_triggers']} | {e['random_observed_firings']} | {e['directed_triggers']} | "
                     f"{e['qualifying_hits']} | {e['exempt']} |")
    if document['failures']:
        lines += ['', f"## Failures ({len(document['failures'])})"] + [f'- {f}' for f in document['failures'][:200]]
    return '\n'.join(lines) + '\n'


def exit_status(document) -> int:
    return 0 if document.get('schema') == SCHEMA and document.get('passed') is True else 1


def witness_outputs(document) -> tuple[str, str, int]:
    """The JSON text, Markdown and exit status of one verdict (or refusal) document."""
    return (json.dumps(document, indent=1, sort_keys=True) + '\n', render_markdown(document), exit_status(document))


def write_witness_outputs(out_dir, document) -> int:
    text, markdown, status = witness_outputs(document)
    out_dir = Path(out_dir)
    (out_dir / 'pin_gate_witnessed_verdict.json').write_text(text, encoding='utf-8')
    (out_dir / 'pin_gate_witnessed_verdict.md').write_text(markdown, encoding='utf-8')
    return status


def write_diagnostic_outputs(out_dir, document) -> int:
    """Write a non-qualifying mechanics diagnostic under its own filenames; always returns exit status 1."""
    if document.get('schema') != DIAGNOSTIC_SCHEMA:
        _refuse('write_diagnostic_outputs requires a mechanics diagnostic document')
    text, markdown, status = witness_outputs(document)
    out_dir = Path(out_dir)
    (out_dir / 'pin_gate_mechanics_diagnostic.json').write_text(text, encoding='utf-8')
    (out_dir / 'pin_gate_mechanics_diagnostic.md').write_text(markdown, encoding='utf-8')
    return status
