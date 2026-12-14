"""A2 source guard: can a declared Gen 3 set source reach an own-PP column that the readers state wrongly?

A launch declares one Gen 3 random-battle set source. The own PP the wire and Python readers write for a benched or
fainted Pokemon is their public estimate (``pokezero.own_moves``): its last exact request snapshot minus the charges the
owner's channel shows since. The device reader writes the engine's truth. The two agree at every decision boundary
unless the source generates a combination in which the simulator charges or restores PP in a way the owner's channel
does not show, AND the Pokemon leaves the field (faints or is dragged out) before the next request corrects the
estimate.

This guard enumerates the combinations the declared source can generate, from a REGISTERED TABLE, and checks each one
BEHAVIOURALLY: it builds a minimal synthetic owner protocol suffix for the combination, runs the ACTUAL readers of the
launched head on it, and compares their PP for the Pokemon that left the field with the simulator rule, stated by hand
and cited at the mechanics revision (24c80eef). A combination is supported only if every reader equals the rule on
every instance; otherwise the guard refuses the source with the combination's name. There is no capability flag.

The table's axes: ability uncertainty (a species whose sets disagree on Pressure), acquisition (Transform, Trace,
Role Play, Skill Swap, gaining or losing Pressure), move and item availability (Spite, Grudge, Leppa Berry, their tokens
in the owner's own request, request shapes without PP, a self-switching move), and interruption before the next
correcting request (a faint, which every source can reach, or a forced exit).

CLOSED WORLD: the guard classifies every ability, move and item the source generates from the mechanics checkout's
own effect code (PP access, ability transfer, forced or self exit, a locked request). A generated effect the table
does not enrol refuses the source (REFUSE_UNTABLED_EFFECT), as the replay-rule enrolment refuses an unenrolled reader.

    python -m gpu_engine.a2_source_guard --set-source sets-24c80eef --root PATH [--mechanics-root PATH] --out guard.json

Exit 0 = PASS, 2 = REFUSE, 3 = input refused (an unverifiable source, an unreadable root, a citation that does not
hold at the mechanics root, a reader that cannot run). guard.json is written in every case.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterable, Mapping, NamedTuple, Sequence

SCHEMA = 'pokezero.a2.source_guard.v1'
PASS, REFUSE, INPUT_REFUSED = 0, 2, 3
MECHANICS_REVISION = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'
ABSENT, SUPPORTED, REFUSED = 'absent', 'supported', 'refused'


class GuardInputError(ValueError):
    """The guard cannot judge the input: exit 3."""


def _id(value: Any) -> str:
    return re.sub(r'[^a-z0-9]', '', str(value or '').lower())


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


# ------------------------------------------------------------------------------------------------ rule citations
# Each rule the guard states by hand, as (path, line, text) at MECHANICS_REVISION. ``verify_citations`` checks that the
# whitespace-normalised text occurs on that line of the mechanics checkout; a citation that does not hold refuses the
# input (exit 3), so the stated rules cannot drift from the simulator they describe.
CITES = {
    'pp_deduct': ('sim/battle-actions.ts', 339, "if (!pokemon.deductPP(baseMove, null, target) && (move.id !== 'struggle')) {"),
    'pp_locked_no_deduct': ('sim/battle-actions.ts', 338, 'if (!lockedMove) {'),
    'pp_clamp': ('sim/pokemon.ts', 920, 'ppData.pp = 0;'),
    'pressure_extra_charge': ('data/mods/gen3/scripts.ts', 208, 'pokemon.deductPP(callerMoveForPressure || move, extraPP);'),
    'pressure_on_deduct': ('data/abilities.ts', 3441, 'onDeductPP(target, source) {'),
    'pressure_silent_gen3': ('data/mods/gen3/abilities.ts', 186,
                             "this.addSplit(pokemon.side.id, ['-ability', pokemon, 'Pressure', '[silent]']);"),
    'transform_copies_ability': ('sim/pokemon.ts', 1373, 'if (this.battle.gen > 2) this.setAbility(pokemon.ability, this, null, true, true);'),
    'transform_line': ('sim/pokemon.ts', 1367, "this.battle.add('-transform', this, pokemon);"),
    'set_ability_silent_on_transform': ('sim/pokemon.ts', 1949, 'if (sourceEffect && !isFromFormeChange && !isTransform) {'),
    'set_ability_announced': ('sim/pokemon.ts', 1957,
                              "this.battle.add('-ability', this, ability.name, oldAbility.name, `[from] ${sourceEffect.fullname}`, `[of] ${source}`);"),
    'trace_gen3': ('data/mods/gen3/abilities.ts', 240, 'pokemon.setAbility(ability, target);'),
    'role_play': ('data/moves.ts', 15342, 'const oldAbility = source.setAbility(target.ability, target);'),
    'skill_swap_silent_gen4': ('sim/battle.ts', 1350, "this.add('-activate', source, 'Skill Swap', '', '', `[of] ${target}`);"),
    'skill_swap_exchange': ('sim/battle.ts', 1359, 'source.ability = targetAbility.id;'),
    'spite_gen3': ('data/mods/gen3/moves.ts', 584, 'if (target.lastMove && target.deductPP(target.lastMove.id, roll)) {'),
    'spite_line': ('data/mods/gen3/moves.ts', 585, "this.add(\"-activate\", target, 'move: Spite', target.lastMove.id, roll);"),
    'grudge': ('data/moves.ts', 7912, 'moveSlot.pp = 0;'),
    'leppa': ('data/items.ts', 3391, 'moveSlot.pp = Math.min(moveSlot.pp + addedPP, moveSlot.maxpp);'),
    'leppa_line': ('data/items.ts', 3392, "this.add('-activate', pokemon, 'item: Leppa Berry', moveSlot.move, '[consumed]');"),
    'locked_request_no_pp': ('sim/pokemon.ts', 996, 'return [{'),
    'caller_line_gen3': ('data/mods/gen3/scripts.ts', 186,
                         "attrs += `|[from] ${sourceEffect.id === 'pursuit' ? 'Pursuit' : sourceEffect.fullname}`;"),
    'caller_pays_pressure_gen3': ('data/mods/gen3/scripts.ts', 198,
                                  'const callerMoveForPressure = sourceEffect && (sourceEffect as ActiveMove).pp ? sourceEffect as ActiveMove : null;'),
    'sleep_talk_gen3': ('data/mods/gen3/moves.ts', 577, 'this.actions.useMove(randomMove.move, pokemon);'),
    'pursuit_switch_deduct_gen3': ('data/mods/gen3/moves.ts', 514, 'source.deductPP(move.id);'),
    'pursuit_activate_gen3': ('data/mods/gen3/moves.ts', 499, "this.add('-activate', pokemon, 'move: Pursuit');"),
    'recharge_request_no_pp': ('sim/pokemon.ts', 988, "if (lockedMove === 'recharge') {"),
}


def _normalised(text: str) -> str:
    return ' '.join(text.split())


def verify_citations(mechanics_root: Path) -> None:
    for name, (path, line, text) in CITES.items():
        try:
            lines = (mechanics_root / path).read_text().splitlines()
        except OSError as error:
            raise GuardInputError(f'citation {name}: {path} unreadable ({type(error).__name__})') from None
        if not 0 < line <= len(lines) or _normalised(text) not in _normalised(lines[line - 1]):
            raise GuardInputError(f'citation {name} does not hold at {path}:{line}')


def cite(*names: str) -> list[str]:
    return [f'{MECHANICS_REVISION[:8]}:{CITES[n][0]}:{CITES[n][1]}' for n in names]


# ------------------------------------------------------------------------------------------------ effect classification
# The markers, applied to the text of every handler of an ability, move or item (Dex.mod('gen3'), inheritance resolved).
MARKERS = {
    'pp': re.compile(r'\bdeductPP\b|\bonDeductPP\b|\.pp\b|\bmaxpp\b'),
    'transfer': re.compile(r'\bsetAbility\b|\bskillSwap\b|\btransformInto\b'),
    'exit': re.compile(r'\bdragIn\b|\bswitchFlag\b'),
}

_EFFECT_SCRIPT = r"""
const root = process.argv[1];
const wanted = JSON.parse(process.argv[2]);
const {Dex} = require(root + '/dist/sim/index.js');
const dex = Dex.mod('gen3');
function text(obj, seen) {
  if (!obj || typeof obj !== 'object' || seen.has(obj)) return '';
  seen.add(obj);
  let out = '';
  for (const key of Object.keys(obj)) {
    const value = obj[key];
    if (typeof value === 'function') out += key + ': ' + value.toString() + '\n';
    else if (value && typeof value === 'object' && !Array.isArray(value)) out += text(value, seen);
  }
  return out;
}
function locks(move, body) {
  const names = new Set();
  if (move.volatileStatus) names.add(move.volatileStatus);
  if (move.self && move.self.volatileStatus) names.add(move.self.volatileStatus);
  for (const m of body.matchAll(/addVolatile\(\s*['"]([a-z0-9]+)['"]/g)) names.add(m[1]);
  for (const name of names) {
    const condition = name === move.id && move.condition ? move.condition : dex.conditions.get(name);
    if (condition && condition.onLockMove) return true;
  }
  return Boolean(move.condition && move.condition.onLockMove);
}
const out = {moves: {}, abilities: {}, items: {}};
for (const id of wanted.moves) {
  const move = dex.moves.get(id);
  if (!move.exists) { out.moves[id] = null; continue; }
  const body = text(move, new Set());
  out.moves[id] = {name: move.name, pp: move.pp, target: move.target, category: move.category,
    forceSwitch: Boolean(move.forceSwitch), selfSwitch: Boolean(move.selfSwitch), charge: Boolean(move.flags.charge),
    recharge: Boolean(move.self && move.self.volatileStatus === 'mustrecharge'), locked: locks(move, body),
    recoil: Boolean(move.recoil || move.hasCrashDamage), text: body};
}
for (const id of wanted.abilities) {
  const ability = dex.abilities.get(id);
  out.abilities[id] = ability.exists ? {name: ability.name, text: text(ability, new Set())} : null;
}
for (const id of wanted.items) {
  const item = dex.items.get(id);
  out.items[id] = item.exists ? {name: item.name, text: text(item, new Set())} : null;
}
console.log(JSON.stringify(out));
"""


def scan_effects(mechanics_root: Path, wanted: Mapping[str, Iterable[str]]) -> dict:
    from pokezero.node_json import run_node_json
    if not (mechanics_root / 'dist' / 'sim' / 'index.js').is_file():
        raise GuardInputError('the mechanics root has no built simulator (dist/sim/index.js)')
    payload = {k: sorted(set(v)) for k, v in wanted.items()}
    try:
        return run_node_json(_EFFECT_SCRIPT, str(mechanics_root), json.dumps(payload), what='gen3 effect scan')
    except Exception as error:   # noqa: BLE001 - any failure is an unverifiable input
        raise GuardInputError(f'effect scan failed ({type(error).__name__})') from None


def markers(kind: str, raw: Mapping) -> frozenset:
    """The effect classes of one scanned ability, move or item."""
    body = raw.get('text') or ''
    found = {name for name, pattern in MARKERS.items() if pattern.search(body)}
    if kind == 'move':
        if raw.get('forceSwitch') or raw.get('selfSwitch'):
            found.add('exit')
        if raw.get('charge') or raw.get('recharge') or raw.get('locked'):
            found.add('lock')
    return frozenset(found)


def lock_kind(raw: Mapping) -> str | None:
    if raw.get('recharge'):
        return 'recharge'
    if raw.get('charge'):
        return 'charge'
    if raw.get('locked'):
        return 'lock'
    return None


# ------------------------------------------------------------------------------------------------ the registered table
class Combination(NamedTuple):
    name: str
    refusal: str
    axis: str           # ability uncertainty | acquisition | availability | interruption
    summary: str
    rules: tuple        # CITES names


COMBINATIONS = (
    Combination('PRESSURE_UNCERTAIN', 'REFUSE_PRESSURE_UNCERTAIN', 'ability uncertainty',
                'a foe species whose generated sets disagree on Pressure; Gen 3 never shows Pressure to the foe, '
                'so the owner charges one PP where the simulator charges two, or the reverse',
                ('pressure_silent_gen3', 'pressure_on_deduct', 'pressure_extra_charge', 'pp_deduct', 'pp_clamp')),
    Combination('ACQUIRED_PRESSURE_INTERRUPT', 'REFUSE_ACQUIRED_PRESSURE_INTERRUPT', 'acquisition',
                'a foe Transform user copies (or a Pressure holder with Transform sheds) Pressure silently, our '
                'Pokemon attacks it and faints before the next request',
                ('transform_copies_ability', 'set_ability_silent_on_transform', 'transform_line', 'pressure_on_deduct',
                 'pressure_extra_charge', 'pp_deduct')),
    Combination('TRACE_PRESSURE', 'REFUSE_TRACE_PRESSURE', 'acquisition',
                'a foe Trace holder copies our Pressure (announced), our Pokemon attacks it and faints',
                ('trace_gen3', 'set_ability_announced', 'pressure_on_deduct', 'pressure_extra_charge', 'pp_deduct')),
    Combination('ROLE_PLAY_PRESSURE', 'REFUSE_ROLE_PLAY_PRESSURE', 'acquisition',
                'a foe Role Play user copies our Pressure, or a Pressure holder Role Plays ours away (announced), '
                'and our Pokemon attacks it and faints',
                ('role_play', 'set_ability_announced', 'pressure_on_deduct', 'pressure_extra_charge', 'pp_deduct')),
    Combination('SKILL_SWAP_PRESSURE', 'REFUSE_SKILL_SWAP_PRESSURE', 'acquisition',
                'a foe Skill Swap user takes our Pressure, or a Pressure holder swaps its own away; Gen 3 shows no '
                'abilities in the swap line; our Pokemon attacks it and faints',
                ('skill_swap_silent_gen4', 'skill_swap_exchange', 'pressure_on_deduct', 'pressure_extra_charge', 'pp_deduct')),
    Combination('ACQUIRED_PRESSURE_FORCED_EXIT', 'REFUSE_ACQUIRED_PRESSURE_FORCED_EXIT', 'interruption',
                'a foe that acquired Pressure drags our attacker out with a phazing move (its own, or one copied by '
                'Transform) before the next request',
                ('transform_copies_ability', 'pressure_on_deduct', 'pressure_extra_charge', 'pp_deduct')),
    Combination('NONMOVE_PP_EVENT', 'REFUSE_NONMOVE_PP_EVENT', 'availability',
                'Spite, Grudge or a Leppa Berry changes our PP outside a move, and our Pokemon faints before the next '
                'request',
                ('spite_gen3', 'spite_line', 'grudge', 'leppa', 'leppa_line', 'pp_clamp')),
    Combination('NONMOVE_PP_TOKEN', 'REFUSE_NONMOVE_PP_TOKEN', 'availability',
                'our own Pokemon knows Spite or Grudge or holds a Leppa Berry, so its own request lines carry the '
                'token; it attacks and faints before the next request',
                ('pp_deduct',)),
    Combination('LOCKED_REQUEST_PP', 'REFUSE_LOCKED_REQUEST_PP', 'availability',
                'a locked, charging or recharging move, whose follow-up request lists no PP, and a faint before the '
                'next full request',
                ('locked_request_no_pp', 'recharge_request_no_pp', 'pp_locked_no_deduct', 'pp_deduct')),
    Combination('SELF_EXIT_PP', 'REFUSE_SELF_EXIT_PP', 'interruption',
                'our Pokemon leaves the field with a self-switching move (Baton Pass) against a Pressure foe',
                ('pp_deduct', 'pressure_on_deduct')),
    Combination('CALLER_PP', 'REFUSE_CALLER_PP', 'availability',
                'our sleeping Pokemon uses Sleep Talk; the caller pays one PP and, for a foe-targeted call into '
                'Pressure, the Pressure PP; the called move pays none; it faints before the next request',
                ('sleep_talk_gen3', 'caller_line_gen3', 'caller_pays_pressure_gen3', 'pressure_extra_charge', 'pp_deduct')),
    Combination('PURSUIT_SWITCH_PP', 'REFUSE_PURSUIT_SWITCH_PP', 'availability',
                'our Pursuit hits a switching foe (one PP by an explicit deduction, plus Pressure through the caller '
                'rule; the line carries [from] Pursuit), and our Pokemon faints before the next request',
                ('pursuit_activate_gen3', 'pursuit_switch_deduct_gen3', 'caller_line_gen3', 'caller_pays_pressure_gen3',
                 'pressure_extra_charge')),
    Combination('UNTABLED_EFFECT', 'REFUSE_UNTABLED_EFFECT', 'closed world',
                'the source generates an ability, move or item with a PP, ability-transfer, exit or lock effect that '
                'this table does not enrol', ()),
)
BY_NAME = {c.name: c for c in COMBINATIONS}

# Every effect-bearing token the table enrols, with the combination that covers it. Tokens with a 'pp' marker that only
# READ PP (no change) are enrolled as INERT with the reason; the closed world refuses any other marked token.
ENROLLED = {
    ('ability', 'pressure'): 'PRESSURE_UNCERTAIN',
    ('ability', 'trace'): 'TRACE_PRESSURE',
    ('move', 'transform'): 'ACQUIRED_PRESSURE_INTERRUPT',
    ('move', 'roleplay'): 'ROLE_PLAY_PRESSURE',
    ('move', 'skillswap'): 'SKILL_SWAP_PRESSURE',
    ('move', 'roar'): 'ACQUIRED_PRESSURE_FORCED_EXIT',
    ('move', 'whirlwind'): 'ACQUIRED_PRESSURE_FORCED_EXIT',
    ('move', 'spite'): 'NONMOVE_PP_EVENT',
    ('move', 'grudge'): 'NONMOVE_PP_EVENT',
    ('item', 'leppaberry'): 'NONMOVE_PP_EVENT',
    ('move', 'batonpass'): 'SELF_EXIT_PP',
    ('move', 'sleeptalk'): 'CALLER_PP',
    ('move', 'pursuit'): 'PURSUIT_SWITCH_PP',
}
LOCK_FAMILY = 'LOCKED_REQUEST_PP'   # every move with a lock marker is covered there, by its lock kind
INERT = {
    # Reads PP only: Encore ends when the encored move has none (data/mods/gen4/moves.ts encore, data/moves.ts encore);
    # it changes no PP, and the request under Encore still lists every move with its PP.
    ('move', 'encore'): 'reads PP to end the encore; changes none',
}

# Interruption is always reachable (a foe KO); these families are recorded as evidence only.
INTERRUPTION_EVIDENCE = ('explosion', 'selfdestruct', 'destinybond', 'perishsong', 'memento', 'roar', 'whirlwind')
FOE_TARGETS = frozenset({'normal', 'any', 'adjacentFoe', 'allAdjacentFoes', 'allAdjacent', 'randomNormal'})


# ------------------------------------------------------------------------------------------------ the source census
class Variant(NamedTuple):
    species: str     # display name
    level: int
    moves: tuple     # move ids
    ability: str     # ability id
    item: str        # item id


def census(source) -> list[Variant]:
    names = {}
    for key, meta in (getattr(source, 'species_metadata', None) or {}).items():
        if isinstance(meta, Mapping) and meta.get('name'):
            names[_id(key)] = meta['name']
    out = []
    for key, universe in source.universes.items():
        for v in universe.variants:
            display = names.get(_id(v.species), v.species)
            out.append(Variant(display, int(getattr(v, 'level', None) or universe.level),
                               tuple(_id(m) for m in v.moves if m), _id(v.ability), _id(v.item)))
    return out


def tokens(variants: Sequence[Variant]) -> dict:
    return {'moves': {m for v in variants for m in v.moves}, 'abilities': {v.ability for v in variants if v.ability},
            'items': {v.item for v in variants if v.item}}


# ------------------------------------------------------------------------------------------------ synthetic suffixes
FILLERS = (('Filler Alpha', ('tackle', 'growl', 'leer', 'scratch')), ('Filler Beta', ('tackle', 'growl', 'leer', 'scratch')),
           ('Filler Gamma', ('tackle', 'growl', 'leer', 'scratch')), ('Filler Delta', ('tackle', 'growl', 'leer', 'scratch')),
           ('Filler Epsilon', ('tackle', 'growl', 'leer', 'scratch')))
DEFAULT_ATTACKER = Variant('Probe Attacker', 80, ('bodyslam', 'tackle', 'growl', 'leer'), 'thickfat', 'leftovers')
DEFAULT_FOE = Variant('Probe Foe', 80, ('tackle', 'growl', 'leer', 'scratch'), 'keeneye', 'leftovers')
_TOKEN_WORDS = ('spite', 'grudge', 'leppa')


def _key(move: str) -> str:
    return 'hiddenpower' if move.startswith('hiddenpower') else move


class Effects:
    """The scanned move facts the suffixes need (name, max PP, target)."""

    def __init__(self, scanned: Mapping):
        self.moves = dict(scanned.get('moves') or {})
        self.abilities = dict(scanned.get('abilities') or {})
        self.items = dict(scanned.get('items') or {})

    def name(self, move: str) -> str:
        raw = self.moves.get(move) or {}
        return raw.get('name') or move

    def max_pp(self, move: str) -> int:
        raw = self.moves.get(move) or self.moves.get(_key(move)) or {}
        return int(raw.get('pp') or 0) * 8 // 5

    def ability_name(self, ability: str) -> str:
        raw = self.abilities.get(ability) or {}
        return raw.get('name') or ability

    def item_name(self, item: str) -> str:
        raw = self.items.get(item) or {}
        return raw.get('name') or item

    def plain_attack(self, variant: Variant) -> str | None:
        """A move of the set that simply damages the foe: physical or special, a foe target, no effect marker, not
        Hidden Power (whose request id differs from its label)."""
        for move in variant.moves:
            raw = self.moves.get(move)
            if (raw and raw.get('category') in ('Physical', 'Special') and raw.get('target') in FOE_TARGETS
                    and not markers('move', raw) and not move.startswith('hiddenpower')
                    and move not in ('explosion', 'selfdestruct')):
                return move
        return None


class Suffix:
    """One owner (p1) protocol history: a six-member team, an opposing active, lines and requests."""

    def __init__(self, effects: Effects, attacker: Variant, foe: Variant):
        self.effects = effects
        self.team = [attacker] + [Variant(n, 80, m, 'keeneye', 'leftovers') for n, m in FILLERS]
        self.foe = foe
        self.pp = {i: {_key(m): effects.max_pp(m) for m in mon.moves} for i, mon in enumerate(self.team)}
        self.fainted = set()
        self.rqid = 0
        self.lines = ['|player|p1|Us||', '|player|p2|Them||', '|gen|3', '|tier|[Gen 3] Random Battle', '|start',
                      f'|switch|p1a: {attacker.species}|{attacker.species}, L{attacker.level}|100/100',
                      f'|switch|p2a: {foe.species}|{foe.species}, L{foe.level}|100/100', '|turn|1']
        self.active = 0

    def ident(self, i: int) -> str:
        return f'p1a: {self.team[i].species}'

    def foe_ident(self) -> str:
        return f'p2a: {self.foe.species}'

    def request(self, *, force=False, locked: str | None = None) -> dict:
        self.rqid += 1
        rows = []
        for i, mon in enumerate(self.team):
            rows.append({'ident': f'p1: {mon.species}', 'details': f'{mon.species}, L{mon.level}',
                         'condition': '0 fnt' if i in self.fainted else '100/100', 'active': i == self.active,
                         'moves': list(mon.moves), 'baseAbility': mon.ability, 'item': mon.item,
                         'stats': {'atk': 150, 'def': 150, 'spa': 150, 'spd': 150, 'spe': 150}})
        out = {'rqid': self.rqid, 'side': {'id': 'p1', 'name': 'Us', 'pokemon': rows}}
        if force:
            out['forceSwitch'] = [True]
        elif locked == 'recharge':
            out['active'] = [{'moves': [{'move': 'Recharge', 'id': 'recharge'}]}]
        elif locked:
            out['active'] = [{'moves': [{'move': self.effects.name(locked), 'id': locked}]}]
        else:
            mon = self.team[self.active]
            out['active'] = [{'moves': [{'move': self.effects.name(m), 'id': _key(m), 'pp': self.pp[self.active][_key(m)],
                                         'maxpp': self.effects.max_pp(m), 'target': 'normal', 'disabled': False}
                                        for m in mon.moves]}]
        self.lines.append('|request|' + json.dumps(out, sort_keys=True))
        return out

    def charge(self, i: int, move: str, amount: int) -> None:
        """The simulator's deduction: pp -= amount, clamped at zero (CITES pp_clamp)."""
        key = _key(move)
        self.pp[i][key] = max(0, self.pp[i][key] - amount)

    def use(self, i: int, move: str, *, charge: int, target: str | None = None, tail: str = '') -> None:
        target = self.foe_ident() if target is None else target
        self.lines.append(f'|move|{self.ident(i)}|{self.effects.name(move)}|{target}{tail}')
        if charge:
            self.charge(i, move, charge)

    def faint(self, i: int) -> None:
        self.lines += [f'|-damage|{self.ident(i)}|0 fnt', f'|faint|{self.ident(i)}']
        self.fainted.add(i)

    def finish(self, member: int, label: str, combination: str, rules: Sequence[str]) -> 'Instance':
        final = self.request(force=True) if member in self.fainted else self.request()
        return Instance(combination, label, tuple(self.lines), final, f'{self.team[member].species}'.casefold(),
                        dict(self.pp[member]), tuple(rules))


class Instance(NamedTuple):
    combination: str
    label: str
    lines: tuple
    request: dict
    member: str           # the request identity (casefolded name) whose PP is compared
    expected: dict        # move key -> remaining PP by the cited rule
    rules: tuple


def _pressure(ability: str) -> int:
    """Pressure's extra charge on a foe-targeted move (CITES pressure_on_deduct, pressure_extra_charge)."""
    return int(ability == 'pressure')


# ------------------------------------------------------------------------------------------------ instance builders
def build_instances(variants: Sequence[Variant], effects: Effects) -> tuple[dict, dict]:
    """(instances by combination name, evidence by combination name) for every combination the source generates."""
    instances = {c.name: [] for c in COMBINATIONS}
    evidence = {c.name: {'species': [], 'sets': 0} for c in COMBINATIONS}

    def note(name, group):
        evidence[name]['species'] = sorted({v.species for v in group} | set(evidence[name]['species']))
        evidence[name]['sets'] = evidence[name]['sets'] + len(group)

    by_species = {}
    for v in variants:
        by_species.setdefault(v.species, []).append(v)
    holders = [v for v in variants if v.ability == 'pressure']
    plain_attack = DEFAULT_ATTACKER.moves[0]

    # Ability uncertainty: every generated species as the foe, one instance per distinct ability; the owner's channel
    # shows the switch-in line only (Pressure is never shown to the foe in Gen 3).
    for species, group in sorted(by_species.items()):
        abilities = sorted({v.ability for v in group})
        if 'pressure' in abilities:
            note('PRESSURE_UNCERTAIN', group)
        for ability in abilities:
            foe = next(v for v in group if v.ability == ability)
            s = Suffix(effects, DEFAULT_ATTACKER, foe)
            s.request()
            s.use(0, plain_attack, charge=1 + _pressure(ability))
            s.lines.append(f'|-damage|{s.foe_ident()}|50/100')
            s.faint(0)
            instances['PRESSURE_UNCERTAIN'].append(
                s.finish(0, f'{species} with {ability or "no ability"}', 'PRESSURE_UNCERTAIN', BY_NAME['PRESSURE_UNCERTAIN'].rules))

    def route_users(move=None, ability=None):
        return [v for v in variants if (move and move in v.moves) or (ability and v.ability == ability)]

    def attacker_for(group):
        """One variant per species of ``group`` that has a plain attack."""
        out = {}
        for v in group:
            if v.species not in out and effects.plain_attack(v):
                out[v.species] = v
        return list(out.values())

    def acquisition(name, users, gain_lines, lose_lines):
        """Gain: a non-Pressure foe user takes our Pressure. Lose: a Pressure-holding user sheds its own to ours."""
        if not users:
            return
        note(name, users)
        gainers = [u for u in users if u.ability != 'pressure']
        losers = [u for u in users if u.ability == 'pressure']
        if gainers and holders:
            note(name, holders)
            for foe in {u.species: u for u in gainers}.values():
                for ours in attacker_for(holders):
                    move = effects.plain_attack(ours)
                    s = Suffix(effects, ours, foe)
                    s.request()
                    s.use(0, move, charge=1 + _pressure(foe.ability))
                    s.lines.append(f'|-damage|{s.foe_ident()}|80/100')
                    s.lines += gain_lines(s, foe, ours)
                    s.lines.append('|turn|2')
                    s.request()
                    s.use(0, move, charge=1 + 1)            # the foe now holds Pressure
                    s.lines.append(f'|-damage|{s.foe_ident()}|50/100')
                    s.faint(0)
                    instances[name].append(s.finish(0, f'{foe.species} takes Pressure from {ours.species}', name,
                                                    BY_NAME[name].rules))
        if losers:
            ours = DEFAULT_ATTACKER
            for foe in {u.species: u for u in losers}.values():
                s = Suffix(effects, ours, foe)
                s.request()
                s.use(0, plain_attack, charge=1 + 1)
                s.lines.append(f'|-damage|{s.foe_ident()}|80/100')
                s.lines += lose_lines(s, foe, ours)
                s.lines.append('|turn|2')
                s.request()
                s.use(0, plain_attack, charge=1 + _pressure(ours.ability))
                s.lines.append(f'|-damage|{s.foe_ident()}|50/100')
                s.faint(0)
                instances[name].append(s.finish(0, f'{foe.species} sheds Pressure to {ours.species}', name, BY_NAME[name].rules))

    def transform_lines(s, foe, ours):
        return [f'|move|{s.foe_ident()}|Transform|{s.ident(0)}', f'|-transform|{s.foe_ident()}|{s.ident(0)}']

    def role_play_lines(s, foe, ours):
        new, old = effects.ability_name(ours.ability), effects.ability_name(foe.ability)
        return [f'|move|{s.foe_ident()}|Role Play|{s.ident(0)}',
                f'|-ability|{s.foe_ident()}|{new}|{old}|[from] move: Role Play|[of] {s.ident(0)}']

    def skill_swap_lines(s, foe, ours):
        return [f'|move|{s.foe_ident()}|Skill Swap|{s.ident(0)}', f'|-activate|{s.foe_ident()}|Skill Swap|||[of] {s.ident(0)}']

    acquisition('ACQUIRED_PRESSURE_INTERRUPT', route_users(move='transform'), transform_lines, transform_lines)
    acquisition('ROLE_PLAY_PRESSURE', route_users(move='roleplay'), role_play_lines, role_play_lines)
    acquisition('SKILL_SWAP_PRESSURE', route_users(move='skillswap'), skill_swap_lines, skill_swap_lines)

    # Trace copies at switch-in, announced (gain only: a Trace holder has no Pressure of its own).
    tracers = route_users(ability='trace')
    if tracers:
        note('TRACE_PRESSURE', tracers)
        for foe in {u.species: u for u in tracers}.values():
            for ours in attacker_for(holders):
                move = effects.plain_attack(ours)
                s = Suffix(effects, ours, foe)
                s.lines.append(f'|-ability|{s.foe_ident()}|Pressure|Trace|[from] ability: Trace|[of] {s.ident(0)}')
                s.request()
                s.use(0, move, charge=2)
                s.lines.append(f'|-damage|{s.foe_ident()}|50/100')
                s.faint(0)
                instances['TRACE_PRESSURE'].append(s.finish(0, f'{foe.species} traces {ours.species}', 'TRACE_PRESSURE',
                                                            BY_NAME['TRACE_PRESSURE'].rules))

    # Forced exit after an acquisition: the acquirer drags our attacker out before the next request.
    phazing = {m for m, raw in effects.moves.items() if raw and raw.get('forceSwitch')}
    exits = []
    for route, lines_of, users in (('Transform', transform_lines, route_users(move='transform')),
                                   ('Role Play', role_play_lines, route_users(move='roleplay')),
                                   ('Skill Swap', skill_swap_lines, route_users(move='skillswap'))):
        gainers = [u for u in users if u.ability != 'pressure']
        for foe in {u.species: u for u in gainers}.values():
            for ours in attacker_for(holders):
                # Transform copies OUR phazing move; the other routes need the user's own.
                carrier = ours if route == 'Transform' else foe
                for exit_move in sorted(phazing & set(carrier.moves)):
                    exits.append((route, lines_of, foe, ours, exit_move))
    if exits:
        note('ACQUIRED_PRESSURE_FORCED_EXIT', [e[2] for e in exits] + [e[3] for e in exits])
        for route, lines_of, foe, ours, exit_move in exits:
            move = effects.plain_attack(ours)
            s = Suffix(effects, ours, foe)
            s.request()
            s.use(0, move, charge=1 + _pressure(foe.ability))
            s.lines += lines_of(s, foe, ours)
            s.lines.append('|turn|2')
            s.request()
            s.use(0, move, charge=2)
            s.lines.append(f'|move|{s.foe_ident()}|{effects.name(exit_move)}|{s.ident(0)}')
            replacement = 1
            s.lines.append(f'|drag|p1a: {s.team[replacement].species}|{s.team[replacement].species}, L80|100/100')
            s.active = replacement
            s.lines.append('|turn|3')
            instances['ACQUIRED_PRESSURE_FORCED_EXIT'].append(
                s.finish(0, f'{route}: {foe.species} drags {ours.species} with {exit_move}', 'ACQUIRED_PRESSURE_FORCED_EXIT',
                         BY_NAME['ACQUIRED_PRESSURE_FORCED_EXIT'].rules))

    # Non-move PP changes and their tokens.
    spiters = route_users(move='spite')
    grudgers = route_users(move='grudge')
    leppas = [v for v in variants if v.item == 'leppaberry']
    if spiters:
        note('NONMOVE_PP_EVENT', spiters)
        foe = spiters[0]
        s = Suffix(effects, DEFAULT_ATTACKER, foe)
        s.request()
        s.use(0, plain_attack, charge=1 + _pressure(foe.ability))
        s.lines.append(f'|move|{s.foe_ident()}|Spite|{s.ident(0)}')
        s.lines.append(f'|-activate|{s.ident(0)}|move: Spite|{plain_attack}|4')
        s.charge(0, plain_attack, 4)
        s.faint(0)
        instances['NONMOVE_PP_EVENT'].append(s.finish(0, f'{foe.species} uses Spite', 'NONMOVE_PP_EVENT',
                                                      BY_NAME['NONMOVE_PP_EVENT'].rules))
    if grudgers:
        note('NONMOVE_PP_EVENT', grudgers)
        foe = grudgers[0]
        s = Suffix(effects, DEFAULT_ATTACKER, foe)
        s.request()
        s.lines += [f'|move|{s.foe_ident()}|Grudge|{s.foe_ident()}', f'|-singlemove|{s.foe_ident()}|Grudge']
        s.use(0, plain_attack, charge=1 + _pressure(foe.ability))
        s.lines += [f'|-damage|{s.foe_ident()}|0 fnt', f'|faint|{s.foe_ident()}',
                    f'|-activate|{s.ident(0)}|move: Grudge|{effects.name(plain_attack)}']
        s.pp[0][_key(plain_attack)] = 0
        s.faint(0)
        instances['NONMOVE_PP_EVENT'].append(s.finish(0, f'{foe.species} uses Grudge', 'NONMOVE_PP_EVENT',
                                                      BY_NAME['NONMOVE_PP_EVENT'].rules))
    if leppas:
        note('NONMOVE_PP_EVENT', leppas)
        ours = DEFAULT_ATTACKER._replace(item='leppaberry')
        s = Suffix(effects, ours, DEFAULT_FOE)
        s.pp[0][_key(plain_attack)] = 1
        s.request()
        s.use(0, plain_attack, charge=1)
        s.lines += [f'|-enditem|{s.ident(0)}|Leppa Berry|[eat]',
                    f'|-activate|{s.ident(0)}|item: Leppa Berry|{effects.name(plain_attack)}|[consumed]']
        s.pp[0][_key(plain_attack)] = min(s.pp[0][_key(plain_attack)] + 10, effects.max_pp(plain_attack))
        s.faint(0)
        instances['NONMOVE_PP_EVENT'].append(s.finish(0, 'our Leppa Berry restores PP', 'NONMOVE_PP_EVENT',
                                                      BY_NAME['NONMOVE_PP_EVENT'].rules))
    token_carriers = [v for v in variants if any(w in ' '.join(v.moves + (v.item, v.ability, _id(v.species))) for w in _TOKEN_WORDS)]
    if token_carriers:
        note('NONMOVE_PP_TOKEN', token_carriers)
        for ours in attacker_for(token_carriers):
            move = effects.plain_attack(ours)
            s = Suffix(effects, ours, DEFAULT_FOE)
            s.request()
            s.use(0, move, charge=1)
            s.lines.append(f'|-damage|{s.foe_ident()}|50/100')
            s.faint(0)
            instances['NONMOVE_PP_TOKEN'].append(s.finish(0, f'{ours.species} carries a token', 'NONMOVE_PP_TOKEN',
                                                          BY_NAME['NONMOVE_PP_TOKEN'].rules))

    # Request shapes without PP: every locked, charging or recharging move the source generates.
    for move in sorted(tokens(variants)['moves']):
        raw = effects.moves.get(move)
        kind = lock_kind(raw) if raw else None
        if kind is None:
            continue
        carriers = [v for v in variants if move in v.moves]
        note('LOCKED_REQUEST_PP', carriers)
        ours = carriers[0]
        s = Suffix(effects, ours, DEFAULT_FOE)
        s.request()
        if kind == 'charge':
            s.use(0, move, charge=1, target='', tail='|[still]')
            s.lines.append(f'|-prepare|{s.ident(0)}|{effects.name(move)}')
            s.lines.append('|turn|2')
            s.request(locked=move)
            s.use(0, move, charge=0, tail='|[from]lockedmove')
        elif kind == 'recharge':
            s.use(0, move, charge=1)
            s.lines += ['|-mustrecharge|' + s.ident(0), '|turn|2']
            s.request(locked='recharge')
            s.lines.append(f'|cant|{s.ident(0)}|recharge')
        else:
            s.use(0, move, charge=1)
            s.lines.append('|turn|2')
            s.request(locked=move)
            s.use(0, move, charge=0, tail='|[from]lockedmove')
        s.faint(0)
        instances['LOCKED_REQUEST_PP'].append(s.finish(0, f'{ours.species} {move} ({kind})', 'LOCKED_REQUEST_PP',
                                                       BY_NAME['LOCKED_REQUEST_PP'].rules))

    # Self-switching moves against a Pressure foe (Baton Pass targets itself: no Pressure charge).
    for move in sorted(tokens(variants)['moves']):
        raw = effects.moves.get(move)
        if not raw or not raw.get('selfSwitch'):
            continue
        carriers = [v for v in variants if move in v.moves]
        note('SELF_EXIT_PP', carriers)
        foe = holders[0] if holders else DEFAULT_FOE
        ours = carriers[0]
        s = Suffix(effects, ours, foe)
        s.request()
        foe_pays = raw.get('target') in FOE_TARGETS
        s.use(0, move, charge=1 + (_pressure(foe.ability) if foe_pays else 0),
              target=s.foe_ident() if foe_pays else s.ident(0))
        s.request(force=True)
        s.lines.append(f'|switch|p1a: {s.team[1].species}|{s.team[1].species}, L80|100/100')
        s.active = 1
        s.lines.append('|turn|2')
        instances['SELF_EXIT_PP'].append(s.finish(0, f'{ours.species} {move} against {foe.species}', 'SELF_EXIT_PP',
                                                  BY_NAME['SELF_EXIT_PP'].rules))

    # Sleep Talk: the caller pays (one, plus Pressure for a foe-targeted call at this revision); the call pays none.
    talkers = [v for v in route_users(move='sleeptalk') if effects.plain_attack(v)]
    if talkers:
        note('CALLER_PP', talkers)
        foes = ([holders[0]] if holders else []) + [DEFAULT_FOE]
        for ours in {v.species: v for v in talkers}.values():
            called = effects.plain_attack(ours)
            for foe in foes:
                s = Suffix(effects, ours, foe)
                s.lines.append(f'|-status|{s.ident(0)}|slp')
                s.request()
                s.use(0, 'sleeptalk', charge=1 + _pressure(foe.ability), target=s.ident(0))
                s.use(0, called, charge=0, tail='|[from] move: Sleep Talk')
                s.lines.append(f'|-damage|{s.foe_ident()}|60/100')
                s.faint(0)
                instances['CALLER_PP'].append(s.finish(0, f'{ours.species} Sleep Talk calls {called} into {foe.species}',
                                                       'CALLER_PP', BY_NAME['CALLER_PP'].rules))

    # Pursuit on a switching foe.
    pursuers = route_users(move='pursuit')
    if pursuers:
        note('PURSUIT_SWITCH_PP', pursuers)
        foes = ([holders[0]] if holders else []) + [DEFAULT_FOE]
        for ours in {v.species: v for v in pursuers}.values():
            for foe in foes:
                s = Suffix(effects, ours, foe)
                s.request()
                s.lines.append(f'|-activate|{s.foe_ident()}|move: Pursuit')
                s.use(0, 'pursuit', charge=1 + _pressure(foe.ability), tail='|[from] Pursuit')
                s.lines += [f'|-damage|{s.foe_ident()}|40/100', '|switch|p2a: Probe Replacement|Probe Replacement, L80|100/100']
                s.faint(0)
                instances['PURSUIT_SWITCH_PP'].append(s.finish(0, f'{ours.species} Pursuit on a switching {foe.species}',
                                                               'PURSUIT_SWITCH_PP', BY_NAME['PURSUIT_SWITCH_PP'].rules))

    present = set(tokens(variants)['moves'])
    evidence['interruption'] = sorted(m for m in INTERRUPTION_EVIDENCE if m in present) + sorted(
        m for m in present if (effects.moves.get(m) or {}).get('recoil'))
    return instances, evidence


def untabled(variants: Sequence[Variant], effects: Effects) -> list[dict]:
    """Every generated token with an effect marker the table does not enrol (the closed world)."""
    out = []
    found = tokens(variants)
    for kind, group, table in (('move', 'moves', effects.moves), ('ability', 'abilities', effects.abilities),
                               ('item', 'items', effects.items)):
        for token in sorted(found[group]):
            raw = table.get(token)
            if raw is None:
                out.append({'kind': kind, 'id': token, 'markers': ['unknown to the mechanics checkout']})
                continue
            marks = markers(kind, raw)
            if not marks:
                continue
            if (kind, token) in ENROLLED or (kind, token) in INERT:
                continue
            if kind == 'move' and marks == {'lock'}:
                continue   # a pure lock is covered by LOCKED_REQUEST_PP
            out.append({'kind': kind, 'id': token, 'markers': sorted(marks)})
    return out


# ------------------------------------------------------------------------------------------------ the readers
Reader = Callable[[tuple, dict, Callable[[str], int]], Mapping[str, Mapping[str, int] | None]]


# The declared source run() is checking: the readers' Pressure species are that source's (own_moves.pressure_species).
_CHECKED_SOURCE = []


def _history():
    from pokezero.own_moves import OwnMoveHistory, pressure_species
    if not _CHECKED_SOURCE:
        raise GuardInputError('a reader ran with no declared source bound')
    return OwnMoveHistory(simulator_revision=MECHANICS_REVISION, pressure_species=pressure_species(_CHECKED_SOURCE[-1]))


def own_moves_reader(lines, request, maximum_pp):
    """pokezero.own_moves at the launched head: identity -> {move key: PP} or None where it states no PP."""
    from pokezero.own_moves import move_key
    states = _history().states(lines, request, maximum_pp=maximum_pp)
    return {s.ident: (None if s.pp is None else {move_key(m): int(p) for m, p in zip(s.moves, s.pp)}) for s in states}


def wire_reader(lines, request, maximum_pp):
    """gpu_engine.private_self_moves.parse_own_moves at the launched head, over a move catalog holding the suffix's
    moves: identity -> {move key: PP} or None where pp_known is false."""
    import numpy as np
    from gpu_engine.private_self_moves import parse_own_moves
    from pokezero.own_moves import move_key
    labels = sorted({m for row in request['side']['pokemon'] for m in row['moves']})
    names = ('',) + tuple(labels)
    ids = {name: i for i, name in enumerate(names) if i}
    moves = SimpleNamespace(names=names, ids=ids, move_id=lambda label: ids[_id(label)])
    catalog = SimpleNamespace(moves=moves, device=SimpleNamespace(
        max_pp=np.asarray([0] + [maximum_pp(_key(n)) for n in labels], np.int32), move_binding=np.zeros(8, np.uint32)))
    history = _history()
    parsed = parse_own_moves(request, owner_side=0, catalog=catalog, lines=list(lines), history=history)
    out = {}
    for i, row in enumerate(request['side']['pokemon']):
        identity = row['ident'].split(':', 1)[-1].strip().casefold()
        if not bool(np.asarray(parsed.pp_known)[i]):
            out[identity] = None
            continue
        out[identity] = {move_key(names[int(m)]): int(p) for m, p in zip(np.asarray(parsed.moves)[i], np.asarray(parsed.pp)[i])
                         if int(m)}
    return out


DEFAULT_READERS = {'own_moves': own_moves_reader, 'wire': wire_reader}


# ------------------------------------------------------------------------------------------------ evaluation
def evaluate(variants: Sequence[Variant], effects: Effects, readers: Mapping[str, Reader] = None) -> list[dict]:
    readers = DEFAULT_READERS if readers is None else readers
    instances, evidence = build_instances(variants, effects)
    out = []
    for combination in COMBINATIONS:
        name = combination.name
        if name == 'UNTABLED_EFFECT':
            found = untabled(variants, effects)
            out.append({'name': name, 'status': REFUSED if found else SUPPORTED, 'refusal': combination.refusal if found else None,
                        'evidence': {'species': [], 'sets': 0, 'tokens': found},
                        'check': {'suffix_sha256': None, 'rule_cite': [], 'expected': 'no untabled effect',
                                  'observed': found, 'instances': len(found), 'failed': len(found)}})
            continue
        group = instances[name]
        if not group:
            out.append({'name': name, 'status': ABSENT, 'refusal': None, 'evidence': evidence[name], 'check': None})
            continue
        failed, first = [], None
        for instance in group:
            maximum = lambda key: effects.max_pp(key)
            observed = {}
            for reader_name, reader in readers.items():
                try:
                    states = reader(instance.lines, instance.request, maximum)
                    observed[reader_name] = states.get(instance.member)
                except Exception as error:   # noqa: BLE001 - a reader that raises on a generated suffix fails it
                    observed[reader_name] = f'raised {type(error).__name__}: {error}'
            record = {'label': instance.label, 'suffix_sha256': _sha('\n'.join(instance.lines)),
                      'rule_cite': cite(*instance.rules), 'expected': instance.expected, 'observed': observed}
            if any(value != instance.expected for value in observed.values()):
                failed.append(record)
            first = first or record
        check = dict(failed[0] if failed else first, instances=len(group), failed=len(failed),
                     failed_labels=[r['label'] for r in failed][:50])
        out.append({'name': name, 'status': REFUSED if failed else SUPPORTED,
                    'refusal': combination.refusal if failed else None, 'evidence': evidence[name], 'check': check})
    return out


def reader_files() -> dict:
    root = Path(__file__).resolve().parent.parent
    out = {}
    for rel in ('src/pokezero/own_moves.py', 'gpu_engine/private_self_moves.py', 'gpu_engine/a2_source_guard.py'):
        try:
            out[rel] = hashlib.sha256((root / rel).read_bytes()).hexdigest()
        except OSError:
            out[rel] = None
    return out


def head() -> str | None:
    try:
        result = subprocess.run(['git', '-C', str(Path(__file__).resolve().parent), 'rev-parse', 'HEAD'],
                                capture_output=True, text=True, timeout=20)
        value = result.stdout.strip()
        return value if result.returncode == 0 and re.fullmatch(r'[0-9a-f]{40}', value) else None
    except (OSError, subprocess.SubprocessError):
        return None


def run(set_source: str, root: str, mechanics_root: str | None, *, readers=None, load=None, scan=None) -> tuple[int, dict]:
    document = {'schema': SCHEMA, 'set_source': set_source, 'source_hash': None, 'head': head(),
                'reader_files': reader_files(), 'mechanics_revision': MECHANICS_REVISION, 'combinations': [],
                'refusals': [], 'error': None}
    try:
        root_path = Path(root)
        mechanics = Path(mechanics_root) if mechanics_root else root_path
        if not root_path.is_dir() or not mechanics.is_dir():
            raise GuardInputError('the set-source or mechanics root is not a readable directory')
        try:
            if load is None:
                from pokezero.set_source import load_source
                source = load_source(set_source, root_path)
            else:
                source = load(set_source, root_path)
        except GuardInputError:
            raise
        except Exception as error:   # noqa: BLE001 - load_source refuses every unverifiable checkout
            raise GuardInputError(f'the declared source does not verify ({type(error).__name__}: {error})') from None
        document['source_hash'] = source.metadata.source_hash
        if readers is None:
            try:   # the actual readers of the launched head must load, or the guard cannot judge (no fallback)
                import gpu_engine.private_self_moves  # noqa: F401
                import pokezero.own_moves  # noqa: F401
            except Exception as error:   # noqa: BLE001
                raise GuardInputError(f'a reader of the launched head does not load ({type(error).__name__})') from None
        if scan is None:
            verify_citations(mechanics)
        variants = census(source)
        if not variants:
            raise GuardInputError('the declared source generates no sets')
        wanted = tokens(variants)
        wanted['moves'] = set(wanted['moves']) | set(DEFAULT_ATTACKER.moves) | {m for _, ms in FILLERS for m in ms} | {
            'transform', 'roleplay', 'skillswap', 'spite', 'grudge', 'roar', 'whirlwind'}
        scanned = (scan or scan_effects)(mechanics, wanted)
        effects = Effects(scanned)
        _CHECKED_SOURCE.append(source)
        try:
            combinations = evaluate(variants, effects, readers)
        finally:
            _CHECKED_SOURCE.pop()
    except GuardInputError as error:
        document['error'] = str(error)
        return INPUT_REFUSED, document
    document['combinations'] = combinations
    document['refusals'] = [c['refusal'] for c in combinations if c['status'] == REFUSED]
    return (REFUSE if document['refusals'] else PASS), document


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    parser.add_argument('--set-source', required=True)
    parser.add_argument('--root', required=True)
    parser.add_argument('--mechanics-root')
    parser.add_argument('--out', required=True)
    args = parser.parse_args(argv)
    code, document = run(args.set_source, args.root, args.mechanics_root)
    Path(args.out).write_text(json.dumps(document, indent=1, sort_keys=True) + '\n')
    print(json.dumps({'exit': code, 'refusals': document['refusals'], 'error': document['error']}))
    return code


if __name__ == '__main__':
    sys.exit(main())
