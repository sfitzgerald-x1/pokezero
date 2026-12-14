"""The unadapted December real-wire leg: registered games, the seed mapping and the pass predicate (stdlib only).

Registered before any game (A2 extension 5, preregistration note). Twenty complete gen3randombattle games are played
on one local Showdown server at SHOWDOWN_REVISION. Teams come from the server's own random-team generator with no
start override, and both owning streams of every game (getPlayerStreams) are folded with no adaptation by the wire
owning fold (W) and the Python owner encoder (P). This module holds what may not change between the development run
and the run at the freeze: the games, the seed mapping, and the predicate. It imports nothing outside the standard
library, so the verdict can be re-derived from the rows anywhere.

SEEDS. Base S = 81,000. Game i (i = 0..19) has team seed S + i and choice seed S + 1,000 + i.

THE INTEGER-TO-PRNG-SEED MAPPING (`server_seed`, `player_team_seed`, `choice_rng`).
- The team seed n enters the existing bridge unchanged, as `LocalShowdownEnv.reset(seed=n)`. The environment maps it
  to the battle seed `server_seed(n)`: the first 8 bytes of sha256(decimal n), read as four big-endian unsigned 16-bit
  integers, joined with ',' (pokezero.local_showdown.showdown_seed_from_int). At 24c80eef, sim/prng.ts PRNG.setSeed
  reads a seed string whose first character is a digit as a Gen 5 seed, `new Gen5RNG(seed.split(',').map(Number))`:
  four 16-bit words, high to low. This string is the battle's `prngSeed`.
- The bridge (scripts/battle_bridge.mjs startBattle) gives each player the team-generator seed
  `player_team_seed(server_seed(n), 'p1' | 'p2')`: the first 8 bytes of sha256('<battle seed>:<player>'), in the same
  four-word Gen 5 form. sim/battle.ts getTeam passes it to Teams.getGenerator(format, seed) / setSeed(seed), so each
  side's random team is a function of n alone. No team is supplied (no start override).
- The run VERIFIES the mapping against the server itself at every game: the serialized battle's `prngSeed` must equal
  server_seed(n), and its inputLog must hold `>player p1/p2 {...}` with exactly these seeds and no `team`.
- The choice seed c seeds the gate's legal random choice (gpu_engine.fidelity.reference_actions): a Python
  `random.Random('gpu-fidelity-actions-v1:<c>')`; at each boundary, for p1 then p2, a requested seat takes
  `rng.choice(sorted(legal environment actions))`.

THE PASS PREDICATE (`verdict`), every term over the rows the run writes:
  B   both readers (W's catalog and P's belief ledger) are bound to the recipe's set source, SET_SOURCE_HASH;
  G   all 20 registered games, each exactly once, reach win or tie (the server's own terminal line);
  R   ZERO refusals of any kind, W or P, on either owner, at any boundary; no harness error in any game;
  PW  every decision (each requested seat at each boundary of both owners) is COMPARED, and P equals W on tokens 0-22
      with zero differing cells (gpu_engine.a2_python_view.compare_PW: float32-exact, except at most one float32 ULP on
      the four cumulative writers of encoder_parity_policy, the only tolerance A2 registers for P/W); row accounting is
      complete and unique (one row per step 0..request_steps per seat);
  TAIL the W view of every decision carries the complete tail, tokens 23-28 (`tail_check`);
  S   zero anchor failures (S-PP, S-ITEM, S-SLEEP, gpu_engine.a2_anchors) and zero anchor identity failures; cells the
      registered applicability predicates leave unanchored are listed by reason, never counted as passes or failures;
  L   the terminal lifecycle validates on both owners of every game (`lifecycle_check`): the server's win/tie line is
      consumed as a control outside the feature fold, as live_protocol_actor.py:481-511 does, with no lost final
      carry and no pending transaction.
D (the device training path) is NOT in this leg: the server generates the teams, so there is no engine replay of them.
"""
import hashlib
import json
import math
import random

SCHEMA_RUN = 'pokezero.a2.realwire_run.v1'
SCHEMA_GAME = 'pokezero.a2.realwire_game.v1'
SCHEMA_ROW = 'pokezero.observation_parity_row.v1'
SCHEMA_VERDICT = 'pokezero.a2.realwire_verdict.v1'
SOURCE = 'realwire'
DIAGNOSTIC = 'diagnostic'      # a non-qualifying run outside the registered recipe or construction
SHOWDOWN_REVISION = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
FORMAT_ID = 'gen3randombattle'
BASE_SEED = 81000
GAMES = 20
CHOICE_OFFSET = 1000
CHOICE_RULE = 'gpu-fidelity-actions-v1:{seed}'
PW_TOKENS = 23
W_TOKENS = 29
TAIL = tuple(range(23, 29))
TAIL_TOKEN_TYPE = 7
# The only P/W tolerance A2 registers (encoder_parity_policy, approved 2026-11-16): at most one float32 ULP on these.
PW_TOLERANCE = dict(exact=True, ulp1_columns=('LAST_DAMAGE_DEALT', 'LAST_DAMAGE_TAKEN', 'SELF_HAZARD_CREDIT',
                                              'OPP_HAZARD_CREDIT'))
REFUSAL_CLASSES = ('W_REFUSED', 'P_REFUSED')
# The recipe's set source: the search-table pin sets-24c80eef (lineage randbat-24c80eef-1). Both readers must be bound
# to it; any other source (the April champion source, or the default-rules source read from the December root) fails B.
SET_SOURCE_PIN = 'sets-24c80eef'
NODE_VERSION = 'v22.22.2'      # the one Node for the server and the simulator, selected by absolute path (ruled)
# Registered 51-cell Python-reader law-dependent exclusion list (law 3 ONLY; WAKE_KNOWN 26 and ITEM_HELD 120 stay gated).
REGISTERED_P_LAWDEP_CELLS_SHA256 = '7a830c8f5c9e2433ca5a5d3c681829f49baccbe381041774554cc655feb4afd2'
_P_LAWDEP_RANGES = (
    ('opponent', 'numeric', 43, 43),
    ('opponent', 'numeric', 44, 44),
    ('opponent', 'numeric', 45, 47),
    ('opponent', 'numeric', 54, 55),
    ('opponent', 'numeric', 57, 62),
    ('opponent', 'numeric', 63, 71),
    ('opponent', 'numeric', 79, 87),
    ('opponent', 'categorical', 9, 10),
    ('opponent', 'categorical', 11, 15),
    ('opponent', 'categorical', 17, 29),
)
REGISTERED_P_LAWDEP_CELLS = tuple(sorted(
    f'{role}:{kind}:{col}'
    for role, kind, lo, hi in _P_LAWDEP_RANGES
    for col in range(lo, hi + 1)
))
SET_SOURCE_HASH = 'c77b19b6990ed2e5'
# A ruled observation convention awaiting registration: a fainted member's sleep columns and status token hold their
# pre-faint value in every reader. Anchor failures on a fainted member's sleep cells are reported under this name, as
# pending: never counted as passes, never as plain failures (S stays not ok while any is pending).
CONVENTION_FAINTED_HELD = 'fainted_member_holds_pre_faint_sleep (convention pending registration)'


# ---------------------------------------------------------------------------------------------------------- the games
def team_seed(i):
    _index(i)
    return BASE_SEED + i


def choice_seed(i):
    _index(i)
    return BASE_SEED + CHOICE_OFFSET + i


def _index(i):
    if type(i) is not int or not 0 <= i < GAMES:
        raise ValueError(f'registered game index 0..{GAMES - 1} required, not {i!r}')


def registered_games():
    """((i, team seed, choice seed), ...) for the 20 registered games."""
    return tuple((i, team_seed(i), choice_seed(i)) for i in range(GAMES))


def case_id(i):
    return f'{SOURCE}:{team_seed(i)}'


# ------------------------------------------------------------------------------------------------------ seed mapping
def _gen5_words(text):
    digest = hashlib.sha256(text.encode('utf-8')).digest()
    return ','.join(str(int.from_bytes(digest[k:k + 2], 'big')) for k in range(0, 8, 2))


def server_seed(n):
    """The battle PRNG seed string 24c80eef's PRNG receives for integer n (local_showdown.showdown_seed_from_int)."""
    if type(n) is not int or n < 0:
        raise ValueError('a nonnegative integer seed is required')
    return _gen5_words(str(n))


def player_team_seed(battle_seed, player):
    """The team-generator seed the bridge gives `player` for battle seed string `battle_seed` (battle_bridge deriveSeed)."""
    if player not in ('p1', 'p2') or type(battle_seed) is not str:
        raise ValueError('a battle seed string and p1 or p2 are required')
    return _gen5_words(f'{battle_seed}:{player}')


def gen5_seed_words(seed):
    """The four 16-bit words sim/prng.ts reads from a digit-led seed string; refuses any other form."""
    words = seed.split(',')
    if len(words) != 4 or not all(w.isdigit() and 0 <= int(w) < 1 << 16 for w in words):
        raise ValueError(f'not a four-word Gen 5 seed: {seed!r}')
    return tuple(int(w) for w in words)


def seed_mapping(i):
    """Everything the mapping fixes for game i (written into each game record and checked against the server)."""
    n, c = team_seed(i), choice_seed(i)
    battle = server_seed(n)
    gen5_seed_words(battle)
    return dict(game=i, team_seed=n, choice_seed=c, server_seed=battle,
                player_team_seeds={p: player_team_seed(battle, p) for p in ('p1', 'p2')},
                choice_rule=CHOICE_RULE.format(seed=c))


def choice_rng(i):
    return random.Random(CHOICE_RULE.format(seed=choice_seed(i)))


def choose(rng, requested, legal):
    """The gate's legal random choice: for p1 then p2, a requested seat takes rng.choice(sorted(legal actions))."""
    chosen = {}
    for player in ('p1', 'p2'):
        if player in requested:
            options = sorted(int(a) for a in legal[player])
            if not options:
                raise ValueError(f'{player} is requested with no legal action')
            chosen[player] = rng.choice(options)
    return chosen


def verify_server_seeds(i, battle):
    """Mismatches between the registered mapping and the server's serialized battle at the first boundary."""
    expected = seed_mapping(i)
    problems = []
    if battle.get('prngSeed') != expected['server_seed']:
        problems.append(dict(field='prngSeed', expected=expected['server_seed'], server=battle.get('prngSeed')))
    seen = {}
    for line in battle.get('inputLog') or ():
        if line.startswith('>player '):
            _, player, body = line.split(' ', 2)
            seen[player] = json.loads(body)
        elif line.startswith('>start '):
            start = json.loads(line.split(' ', 1)[1])
            if start.get('formatid') != FORMAT_ID:
                problems.append(dict(field='formatid', expected=FORMAT_ID, server=start.get('formatid')))
    for player in ('p1', 'p2'):
        options = seen.get(player)
        if options is None:
            problems.append(dict(field=f'{player}.inputLog', expected='present', server=None))
            continue
        if options.get('seed') != expected['player_team_seeds'][player]:
            problems.append(dict(field=f'{player}.seed', expected=expected['player_team_seeds'][player],
                                 server=options.get('seed')))
        if options.get('team'):
            problems.append(dict(field=f'{player}.team', expected='none (server-generated)', server='supplied'))
    return problems


# --------------------------------------------------------------------------------------------- per-decision checks
def tail_check(view):
    """The complete W tail on one W view (host arrays as lists or arrays): 29 tokens, tokens 23-28 typed as tail tokens
    and attended, every numeric cell of all 29 tokens finite, tail categories equal to the opponent tokens' (7-12),
    the view admitted, and for each present opponent token with a written species a nonempty posterior support and a
    positive prior valid count on its tail token. Returns a list of failures (empty = complete)."""
    fails = []
    if view is None:
        return ['no W view']
    numeric, categorical = _rows(view.get('numeric_features')), _rows(view.get('categorical_ids'))
    types, attention = _flat(view.get('token_type_ids')), _flat(view.get('attention_mask'))
    if not view.get('admitted'):
        fails.append('not admitted')
    if len(numeric) != W_TOKENS or len(categorical) != W_TOKENS or len(types) != W_TOKENS or len(attention) != W_TOKENS:
        return fails + [f'shape: {len(numeric)} numeric, {len(categorical)} categorical, {len(types)} types tokens']
    for t in range(W_TOKENS):
        if not all(isinstance(x, (int, float)) and math.isfinite(x) for x in numeric[t]):
            fails.append(f'non-finite numeric on token {t}')
    for k, t in enumerate(TAIL):
        if int(types[t]) != TAIL_TOKEN_TYPE:
            fails.append(f'token {t} type {types[t]}')
        if not bool(attention[t]):
            fails.append(f'token {t} not attended')
        if [int(x) for x in categorical[t]] != [int(x) for x in categorical[7 + k]]:
            fails.append(f'token {t} categories differ from token {7 + k}')
        if len(numeric[t]) < 132:
            fails.append(f'token {t} has {len(numeric[t])} numeric columns')
            continue
        present = bool(attention[7 + k]) and int(categorical[7 + k][0]) != 0
        if present:
            if not any(x > 0 for x in numeric[t][:64]):
                fails.append(f'token {t}: empty posterior support for a present opponent')
            if not numeric[t][128] > 0:
                fails.append(f'token {t}: no prior valid variant for a present opponent')
            if not numeric[t][129] > 0:
                fails.append(f'token {t}: zero support count for a present opponent')
    return fails


def _flat(value):
    if value is None:
        return []
    if hasattr(value, 'tolist'):
        value = value.tolist()
    return list(value)


def _rows(value):
    if value is None:
        return []
    if hasattr(value, 'tolist'):
        value = value.tolist()
    return [list(r) for r in value]


def lifecycle_check(owner_lines, server_log, *, w_prefix_sha256, w_terminal_line, w_held_line, w_refusal,
                    p_history, p_refusal):
    """The terminal lifecycle of one owner, validated from its raw journal and the server's own log, not from a
    reader's account of itself. Returns (ok, record).

    - the owner's stream ends with exactly one canonical terminal line (`|win|<name>` or `|tie`), followed by nothing
      but '|' lines, and it equals the server log's terminal line;
    - W's owning backend (live_protocol_actor.JaxBackend.ingest, which feeds the segment before a terminal line to the
      fold and then consumes the line as a control) received every owner line in order: its journal prefix equals
      sha256 over the whole owner stream (nothing withheld, so no lost final carry), and it consumed exactly that line
      as its lifecycle control (w_terminal_line), never as a fold input;
    - no held public line was pending at the control (w_held_line False: no pending transaction), no W refusal;
    - P read the whole owner stream, the terminal line included, with no refusal (requests enter P only through its
      request port, so P's history is every non-request owner line plus the requests it viewed)."""
    terminal = [k for k, line in enumerate(owner_lines) if _is_terminal(line)]
    server_terminal = [line for line in server_log if _is_terminal(line)]
    record = dict(terminal_lines=[owner_lines[k] for k in terminal], server_terminal=server_terminal)
    problems = []
    if len(terminal) != 1:
        problems.append(f'{len(terminal)} terminal lines on the owner stream')
    else:
        k = terminal[0]
        line = owner_lines[k]
        if not _canonical_terminal(line):
            problems.append(f'non-canonical terminal line {line!r}')
        tail = owner_lines[k + 1:]
        if any(x != '|' for x in tail):
            problems.append(f'post-terminal owner input: {[x for x in tail if x != "|"][:3]}')
        if server_terminal != [line]:
            problems.append(f'server terminal {server_terminal} differs from the owner line {line!r}')
        if w_terminal_line != line:
            problems.append(f'W consumed {w_terminal_line!r} as its terminal control, not {line!r}')
        prefix = hashlib.sha256()
        for x in owner_lines:
            prefix.update((x + '\n').encode())
        record['expected_w_prefix_sha256'] = prefix.hexdigest()
        record['w_prefix_sha256'] = w_prefix_sha256
        if w_prefix_sha256 != prefix.hexdigest():
            problems.append('W did not receive exactly the owner stream (a lost or added line, so a lost carry)')
        nonrequest = [x for x in owner_lines if not x.startswith('|request|')]
        p_public = [x for x in p_history if not x.startswith('|request|')]
        if p_public != nonrequest:
            problems.append('P did not read exactly the owner lines (the terminal line included)')
    if w_held_line:
        problems.append('a held public line was pending at the terminal control (pending transaction)')
    if w_refusal is not None:
        problems.append(f'W refusal: {w_refusal}')
    if p_refusal is not None:
        problems.append(f'P refusal: {p_refusal}')
    record['problems'] = problems
    return not problems, record


def _is_terminal(line):
    parts = line.split('|')
    return len(parts) > 1 and parts[0] == '' and parts[1] in ('win', 'tie')


def _canonical_terminal(line):
    parts = line.split('|')
    if parts[1] == 'win':
        return len(parts) == 3 and bool(parts[2]) and parts[2] == parts[2].strip()
    return line == '|tie'


# ------------------------------------------------------------------------------------------------------- predicate
def verdict(run, games, rows, anchors, *, diagnostic=False):
    """The leg's verdict, re-derived from the run header, game records, decision rows and anchor rows.

    Returns dict(schema, pass, terms={B,G,R,PW,TAIL,S,L: dict(ok, ...)}, counts). Malformed input raises ValueError.
    A diagnostic run (kind 'diagnostic': not the registered recipe or construction) is evaluated only when asked, by
    the same terms, and its result is marked non-qualifying; it never passes as the leg."""
    kinds = (SOURCE, DIAGNOSTIC) if diagnostic else (SOURCE,)
    if run.get('schema') != SCHEMA_RUN or run.get('kind') not in kinds:
        raise ValueError('a realwire run header is required')
    terms = {}
    binding = run.get('source_binding') or {}
    terms['B'] = dict(ok=binding.get('ok') is True and binding.get('expected') == SET_SOURCE_HASH, binding=binding)
    expected = {case_id(i): (team_seed(i), choice_seed(i)) for i in range(GAMES)}
    by_case = {}
    for g in games:
        if g.get('schema') != SCHEMA_GAME:
            raise ValueError('game record schema')
        by_case.setdefault(g['case'], []).append(g)
    g_problems = []
    if set(by_case) != set(expected):
        g_problems.append(dict(missing=sorted(set(expected) - set(by_case)), extra=sorted(set(by_case) - set(expected))))
    for case, recs in sorted(by_case.items()):
        if len(recs) != 1:
            g_problems.append(dict(case=case, records=len(recs)))
            continue
        g = recs[0]
        if (g['team_seed'], g['choice_seed']) != expected.get(case, (None, None)):
            g_problems.append(dict(case=case, seeds=[g['team_seed'], g['choice_seed']]))
        if g.get('seed_problems'):
            g_problems.append(dict(case=case, seed_problems=g['seed_problems']))
        if g.get('status') not in ('win', 'tie'):
            g_problems.append(dict(case=case, status=g.get('status'), error=g.get('error')))
    terms['G'] = dict(ok=not g_problems, games=len(by_case), problems=g_problems)

    refusals = [dict(case=r['case'], step=r['step'], seat=r['seat'], w=r.get('w_refusal'), p=r.get('p_refusal'))
                for r in rows if r.get('w_refusal') is not None or r.get('p_refusal') is not None
                or r.get('class') in REFUSAL_CLASSES]
    harness = [dict(case=g['case'], error=g.get('error')) for g in games if g.get('error')]
    # No adaptation (registered): no owner line is removed, so every game records removed_line_kinds == {}.
    removals = [dict(case=g['case'], removed=g.get('removed_line_kinds')) for g in games
                if g.get('removed_line_kinds') != {}]
    terms['R'] = dict(ok=not refusals and not harness and not removals, refusals=refusals, harness_errors=harness,
                      removals=removals)

    pw_problems, compared, diff_cells, keys = [], 0, 0, {}
    for r in rows:
        if r.get('schema') != SCHEMA_ROW or r.get('source') != SOURCE:
            raise ValueError('decision row schema or source')
        key = (r['case'], r['step'], r['seat'])
        keys[key] = keys.get(key, 0) + 1
    for case, recs in by_case.items():
        steps = recs[0].get('request_steps')
        if type(steps) is not int:
            pw_problems.append(dict(case=case, accounting='no request_steps'))
            continue
        want = {(case, s, seat) for s in range(steps + 1) for seat in (0, 1)}
        have = {k for k in keys if k[0] == case}
        if have != want or any(keys[k] != 1 for k in have):
            pw_problems.append(dict(case=case, accounting=dict(missing=len(want - have), extra=len(have - want),
                                                                duplicated=sum(1 for k in have if keys[k] != 1))))
        per_game = 0
        for r in rows:
            if r['case'] != case:
                continue
            terminal = r['step'] == steps
            if terminal:
                if r['class'] != 'TERMINAL_BOUNDARY':
                    pw_problems.append(dict(case=case, step=r['step'], seat=r['seat'], cls=r['class']))
                continue
            if r['sim_requested']:
                if r['class'] != 'COMPARED':
                    pw_problems.append(dict(case=case, step=r['step'], seat=r['seat'], cls=r['class']))
                    continue
                per_game += 1
                n = r['pw']['n_diffs']
                if type(n) is not int or n != 0:
                    diff_cells += n if type(n) is int else 0
                    pw_problems.append(dict(case=case, step=r['step'], seat=r['seat'], n_diffs=n))
            elif r['class'] != 'NOT_REQUESTED_BOTH':
                pw_problems.append(dict(case=case, step=r['step'], seat=r['seat'], cls=r['class']))
        if per_game == 0:
            pw_problems.append(dict(case=case, compared=0))
        compared += per_game
    if run.get('pw_tolerance') != {k: (list(v) if isinstance(v, tuple) else v) for k, v in PW_TOLERANCE.items()}:
        pw_problems.append(dict(tolerance=run.get('pw_tolerance')))
    terms['PW'] = dict(ok=not pw_problems, compared=compared, differing_cells=diff_cells, problems=pw_problems[:200],
                       problem_count=len(pw_problems))

    tail = [dict(case=r['case'], step=r['step'], seat=r['seat'], failures=r['tail']['failures'])
            for r in rows if r.get('class') == 'COMPARED' and not (r.get('tail') or {}).get('ok')]
    terms['TAIL'] = dict(ok=not tail and compared > 0, incomplete=tail[:200], incomplete_count=len(tail))

    status = {}
    failed, pending = [], []
    cases_with_cells = set()
    for a in anchors:
        s = a.get('status')
        status[s] = status.get(s, 0) + 1
        cases_with_cells.add(a.get('case'))
        if s == 'fail' and a.get('convention') == CONVENTION_FAINTED_HELD:
            pending.append(a)
        elif s == 'fail':
            failed.append(a)
    identity = {g['case']: g.get('anchor_identity_failures') for g in games}
    s_problems = []
    if any(v != 0 for v in identity.values()):
        s_problems.append(dict(identity_failures={k: v for k, v in identity.items() if v != 0}))
    if set(by_case) - cases_with_cells:
        s_problems.append(dict(cases_without_anchor_cells=sorted(set(by_case) - cases_with_cells)))
    unanchored = {}
    for a in anchors:
        if a.get('status') not in ('ok', 'fail'):
            k = (a.get('anchor'), a.get('status'), a.get('reason'))
            unanchored[k] = unanchored.get(k, 0) + 1
    breakdown, first = {}, {}
    for a in failed:
        k = (a.get('anchor'), a.get('role'), a.get('reason'), tuple(a.get('failed') or ()))
        breakdown[k] = breakdown.get(k, 0) + 1
        first.setdefault(k, a)
    pend = {}
    for a in pending:
        k = (a.get('case'), a.get('observer'), a.get('side'), a.get('physical'), a.get('anchor'))
        pend[k] = pend.get(k, 0) + 1
    terms['S'] = dict(ok=not failed and not pending and not s_problems, status_counts=status, failures=failed[:200],
                      convention_pending=dict(convention=CONVENTION_FAINTED_HELD, cells=len(pending),
                                              by_member=[dict(case=k[0], observer=k[1], side=k[2], physical=k[3],
                                                              anchor=k[4], cells=v) for k, v in sorted(pend.items(),
                                                                                                       key=repr)]),
                      failure_breakdown=[dict(anchor=k[0], role=k[1], reason=k[2], failed=list(k[3]), cells=v,
                                              cases=len({a.get('case') for a in failed if
                                                         (a.get('anchor'), a.get('role'), a.get('reason'),
                                                          tuple(a.get('failed') or ())) == k}),
                                              first=first[k])
                                         for k, v in sorted(breakdown.items(), key=lambda kv: -kv[1])],
                      failure_count=len(failed), problems=s_problems,
                      unanchored_by_reason=[dict(anchor=k[0], status=k[1], reason=k[2], cells=v)
                                            for k, v in sorted(unanchored.items(), key=repr)])

    life = []
    for g in games:
        for owner in ('p1', 'p2'):
            rec = (g.get('lifecycle') or {}).get(owner)
            if not rec or not rec.get('ok'):
                life.append(dict(case=g['case'], owner=owner, problems=None if not rec else rec.get('problems')))
    terms['L'] = dict(ok=not life and len(games) == GAMES, problems=life)

    passed = all(t['ok'] for t in terms.values())
    if run.get('kind') != SOURCE:
        terms['QUALIFYING'] = dict(ok=False, kind=run.get('kind'), law=run.get('law'))
        passed = False
    return dict(schema=SCHEMA_VERDICT, **{'pass': passed}, terms=terms,
                counts=dict(games=len(games), rows=len(rows), compared=compared, anchor_rows=len(anchors)))


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def main(argv=None):
    import argparse
    import glob
    import os
    import sys
    p = argparse.ArgumentParser(description='Re-derive the real-wire leg verdict from its rows (one or more shards).')
    p.add_argument('runs', nargs='+', help='shard output directories (run.json, games.jsonl, rows.jsonl, anchors.jsonl)')
    p.add_argument('--out', default=None, help='write verdict.json here')
    p.add_argument('--diagnostic', action='store_true', help='evaluate a non-qualifying diagnostic run (never passes)')
    a = p.parse_args(argv)
    run, games, rows, anchors = None, [], [], []
    for d in a.runs:
        header = json.load(open(os.path.join(d, 'run.json')))
        shard = {k: v for k, v in header.items() if k not in ('games', 'started', 'finished', 'wall_seconds',
                                                                'peak_rss_gib', 'outputs', 'prepare_seconds',
                                                                'stopped')}
        if run is None:
            run = shard
        elif shard != run:
            print('refused: shards differ in their run identity', file=sys.stderr)
            return 2
        games += read_jsonl(os.path.join(d, 'games.jsonl'))
        rows += read_jsonl(os.path.join(d, 'rows.jsonl'))
        anchors += read_jsonl(os.path.join(d, 'anchors.jsonl'))
    try:
        result = verdict(run, games, rows, anchors, diagnostic=a.diagnostic)
    except (ValueError, KeyError, TypeError) as error:
        print(f'refused: {error}', file=sys.stderr)
        return 2
    text = json.dumps(result, indent=1, sort_keys=True)
    if a.out:
        with open(a.out, 'x') as f:
            f.write(text + '\n')
    print(json.dumps(dict(result['counts'], **{'pass': result['pass']},
                          terms={k: v['ok'] for k, v in result['terms'].items()})))
    return 0 if result['pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
