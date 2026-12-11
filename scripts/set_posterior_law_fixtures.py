"""Generate the shared set-posterior law's gate R battles on the pinned Showdown simulator (PREREG v2 section 2 [R1]).

usage: python scripts/set_posterior_law_fixtures.py --showdown-root ROOT --node NODE --out DIR [--only NAME ...]

Each recipe chooses its opponent set from the bound Gen 3 random-battle source (a real source variant, generated
unless the recipe is about a never-generated one; no Hidden Power, so the randbats EVs and IVs are exact), scripts both
sides' choices, and searches seeds [1, 2, 3, k] until the battle shows the event the fixture is about. The battle is
played by scripts/set_posterior_law_battle.cjs, which prints the owner's protocol channel (p1). A fixture records the
recipe, the seed, the owner's lines and their sha256, the opponent's true variant and the source hash; the tests in
tests/test_set_posterior_law_gate_r.py assert the law-3 state on them. Pure Python plus the node simulator; no engine.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from pokezero import set_posterior as SP
from pokezero import set_posterior_tables as T
from pokezero.dex import load_showdown_dex_cached, normalize_id
from pokezero.randbat import load_gen3_randbat_source_cached

FORMAT = 'gen3customgame@@@sleepclausemod'
HERE = Path(__file__).resolve().parent
UNSAFE = frozenset({'batonpass', 'roar', 'whirlwind', 'rest', 'explosion', 'selfdestruct', 'solarbeam', 'skyattack',
                    'razorwind', 'skullbash', 'dig', 'fly', 'dive', 'bounce', 'focuspunch', 'sleeptalk', 'destinybond',
                    'perishsong', 'memento', 'healingwish', 'teleport', 'encore', 'trick', 'knockoff', 'thief', 'covet',
                    'rapidspin', 'substitute', 'protect', 'detect', 'endure', 'counter', 'mirrorcoat', 'bide', 'metronome',
                    'mirrormove', 'assist', 'transform', 'mimic', 'disable', 'taunt', 'haze', 'spikes', 'reflect',
                    'lightscreen', 'safeguard', 'mist', 'hail', 'sandstorm', 'raindance', 'sunnyday', 'outrage', 'thrash',
                    'petaldance', 'uproar', 'rollout', 'icetball', 'furycutter', 'superfang', 'pursuit', 'magiccoat',
                    'snatch', 'followme', 'helpinghand', 'grudge', 'imprison', 'refresh', 'recycle', 'yawn', 'whirlpool',
                    'wrap', 'bind', 'firespin', 'clamp', 'sandtomb', 'meanlook', 'spiderweb', 'block', 'leechseed',
                    'painsplit', 'bellydrum', 'curse', 'swagger', 'flatter', 'attract', 'lockon', 'mindreader'})
NO_HOLD = frozenset({'stickyhold'})


def plain(variant):
    return not any(normalize_id(m).startswith('hiddenpower') for m in variant.moves)


def as_set(variant):
    return dict(species=variant.species, level=variant.level, moves=[normalize_id(m) for m in variant.moves],
                item=variant.item or '', ability=variant.ability)


def own(species, moves, *, level=100, item='', ability=''):
    return dict(species=species, level=level, moves=list(moves), item=item, ability=ability)


class Pool:
    def __init__(self, source, dex, prior):
        self.source, self.dex, self.prior = source, dex, prior

    def species(self):
        return sorted(self.source.universes)

    def variants(self, key):
        return self.source.universes[key].variants

    def generated(self, key):
        return [(i, v) for i, v in enumerate(self.variants(key)) if self.prior[key][i] > 0 and plain(v)]

    def clean_damaging(self, move):
        info = self.dex.move_info(normalize_id(move))
        move = normalize_id(move)
        return (info is not None and info.gen3_category in ('Physical', 'Special') and info.base_power > 0
                and move not in UNSAFE and move not in SP.FIXED_DAMAGE_MOVES and move not in SP.OHKO_MOVES
                and move not in SP.CONDITIONAL_POWER_MOVES and move not in SP.MULTI_HIT_MOVES and not info.selfdestruct
                and move not in ('eruption', 'waterspout', 'revenge', 'hiddenpower') and info.priority == 0)

    def calm(self, move):
        return normalize_id(move) not in UNSAFE and not normalize_id(move).startswith('hiddenpower')


def lines_text(lines):
    return ''.join(line + '\n' for line in lines)


def foe_lines(lines, kind):
    return [line for line in lines if line.startswith(f'|{kind}|p2a')]


# ------------------------------------------------------------------ recipes
# Each recipe yields candidates (teams, turns, truth, note, extra) in a fixed order and a predicate on the owner lines.


def h5_candidates(pool):
    """H5: two different freely selected moves in one stay rule Choice Band out; law 2 keeps a Choice Band variant."""
    for key in pool.species():
        variants = pool.variants(key)
        band = [v for v in variants if normalize_id(v.item) == 'choiceband']
        for _, truth in pool.generated(key):
            if normalize_id(truth.item) in ('choiceband', 'leftovers') or normalize_id(truth.ability) in NO_HOLD:
                continue
            moves = [normalize_id(m) for m in truth.moves if pool.calm(m)]
            for b in band:
                shared = [m for m in moves if m in {normalize_id(x) for x in b.moves}]
                if len(shared) >= 2:
                    m1, m2 = shared[:2]
                    yield dict(teams=[[own('Blissey', ['splash'], ability='Natural Cure')], [as_set(truth)]],
                               turns=[['move splash', f'move {m1}'], ['move splash', f'move {m2}']],
                               truth=dict(key=key, variant=truth.variant_id), extra=dict(moves=[m1, m2]))
                    break


def h5_ok(lines, extra):
    used = [line.split('|')[3] for line in foe_lines(lines, 'move')]
    items = any(('|-item|p2a' in line or '|-enditem|p2a' in line or '[from] item:' in line) for line in lines)
    return (len({normalize_id(m) for m in used} & set(extra['moves'])) == 2 and not items
            and not foe_lines(lines, 'faint') and len(foe_lines(lines, 'switch')) == 1)


def knockoff_candidates(pool):
    """H3b by Knock Off, then H5 suppressed: the knocked item names the original; two moves after it do not fire H5."""
    for key in pool.species():
        for _, truth in pool.generated(key):
            if normalize_id(truth.ability) in NO_HOLD or not truth.item:
                continue
            moves = [normalize_id(m) for m in truth.moves if pool.calm(m)]
            others = [v for v in pool.variants(key) if normalize_id(v.item) != normalize_id(truth.item)
                      and set(moves[:2]) <= {normalize_id(m) for m in v.moves}]
            if len(moves) >= 2 and others:
                yield dict(teams=[[own('Sableye', ['knockoff', 'splash'], ability='Keen Eye')], [as_set(truth)]],
                           turns=[['move knockoff', f'move {moves[0]}'], ['move splash', f'move {moves[1]}']],
                           truth=dict(key=key, variant=truth.variant_id), extra=dict(moves=moves[:2], item=truth.item))


def knockoff_ok(lines, extra):
    knocked = any('|-enditem|p2a' in line and '[from] move: Knock Off' in line for line in lines)
    used = {normalize_id(line.split('|')[3]) for line in foe_lines(lines, 'move')}
    return knocked and set(extra['moves']) <= used and not foe_lines(lines, 'faint')


def trick_candidates(pool):
    """H3b by Trick (cross-attributed), then a strike by the Tricked mon (refused: item changed)."""
    for key in pool.species():
        for _, truth in pool.generated(key):
            if normalize_id(truth.ability) in NO_HOLD or not truth.item or normalize_id(truth.item) == 'lumberry':
                continue
            hits = [normalize_id(m) for m in truth.moves if pool.clean_damaging(m)]
            others = [v for v in pool.variants(key) if normalize_id(v.item) != normalize_id(truth.item)
                      and hits and hits[0] in {normalize_id(m) for m in v.moves}]
            if hits and others:
                yield dict(teams=[[own('Alakazam', ['trick', 'splash'], item='Lum Berry', ability='Synchronize')],
                                  [as_set(truth)]],
                           turns=[['move trick', f'move {hits[0]}'], ['move splash', f'move {hits[0]}']],
                           truth=dict(key=key, variant=truth.variant_id), extra=dict(move=hits[0], item=truth.item))


def trick_ok(lines, extra):
    at = next((i for i, line in enumerate(lines) if line.startswith('|-item|p1a') and '[from] move: Trick' in line), None)
    if at is None:
        return False
    after = lines[at + 1:]
    hit = any(line.startswith('|move|p2a') and normalize_id(line.split('|')[3]) == extra['move'] for line in after)
    damage = any(line.startswith('|-damage|p1a') and '[from]' not in line for line in after)
    return hit and damage and not foe_lines(lines, 'faint')


def d8_candidates(pool, *, ko):
    """D8: our hit on their active from a shown 100%, with a KO (fits r >= max HP) or a 99% display."""
    attacker = (own('Slaking', ['earthquake'], item='Choice Band', ability='Truant') if ko
                else own('Rattata', ['tackle'], level=5, ability='Run Away'))
    for key in pool.species():
        generated = pool.generated(key)
        if len(pool.variants(key)) < 2:
            continue
        info = pool.dex.species_info(key)
        types = {normalize_id(t) for t in (info.types if info else ())}
        if ko and ('flying' in types or any(normalize_id(v.ability) == 'levitate' for v in pool.variants(key))):
            continue
        if not ko and 'ghost' in types:
            continue
        for _, truth in generated:
            moves = [normalize_id(m) for m in truth.moves if pool.calm(m)]
            if moves:
                yield dict(teams=[[attacker], [as_set(truth)]], turns=[[f"move {attacker['moves'][0]}", f'move {moves[0]}']],
                           truth=dict(key=key, variant=truth.variant_id), extra=dict(ko=ko))
                break


def d8_ok(lines, extra):
    # Our move first, on the foe at 100/100, one damage line: 0 fnt (KO) or 99/100.
    for i, line in enumerate(lines):
        if line.startswith('|move|p1a') and '[from]' not in line:
            window = []
            for nxt in lines[i + 1:]:
                if nxt.split('|')[1] in ('move', 'switch', 'turn', 'upkeep', ''):
                    break
                window.append(nxt)
            damage = [w for w in window if w.startswith('|-damage|p2a') and '[from]' not in w]
            before = [x.split('|') for x in lines[:i] if x.startswith(('|switch|p2a', '|-damage|p2a', '|-heal|p2a'))]
            full = bool(before) and before[-1][4 if before[-1][1] == 'switch' else 3].startswith('100/100')
            if len(damage) == 1 and full and not any('-crit' in w for w in window):
                after = damage[0].split('|')[3]
                return after.startswith('0') if extra['ko'] else after.startswith('99/100')
            return False
    return False


def sub_candidates(pool):
    """D7 fresh Substitute: their hit on our own unbroken fresh Substitute (0 < r < its HP)."""
    for key in pool.species():
        for _, truth in pool.generated(key):
            special = [normalize_id(m) for m in truth.moves if pool.clean_damaging(m)
                       and pool.dex.move_info(normalize_id(m)).gen3_category == 'Special'
                       and pool.dex.move_info(normalize_id(m)).base_power <= 80]
            if special and len(pool.variants(key)) >= 2:
                yield dict(teams=[[own('Blissey', ['substitute', 'splash'], ability='Natural Cure')], [as_set(truth)]],
                           turns=[['move substitute', f'move {special[0]}'], ['move splash', f'move {special[0]}'],
                                  ['move splash', f'move {special[0]}']],
                           truth=dict(key=key, variant=truth.variant_id), extra=dict(move=special[0]))
                break


def sub_ok(lines, extra):
    started = False
    for i, line in enumerate(lines):
        if line.startswith('|-start|p1a') and 'Substitute' in line:
            started = True
        if started and line.startswith('|move|p2a') and normalize_id(line.split('|')[3]) == extra['move']:
            window = []
            for nxt in lines[i + 1:]:
                if nxt.split('|')[1] in ('move', 'switch', 'turn', 'upkeep', ''):
                    break
                window.append(nxt)
            hit = [w for w in window if w.startswith('|-activate|p1a') and 'Substitute' in w and '[damage]' in w]
            broken = any(w.startswith('|-end|p1a') and 'Substitute' in w for w in window)
            return len(hit) == 1 and not broken and not any('-crit' in w for w in window)
    return False


def sleep_talk_candidates(pool):
    """A Sleep Talk callee hitting our active: admitted (set_posterior's sleep_talk case), not refused as called."""
    for key in pool.species():
        for _, truth in pool.generated(key):
            moves = [normalize_id(m) for m in truth.moves]
            hits = [m for m in moves if pool.clean_damaging(m)]
            if 'sleeptalk' in moves and hits:
                yield dict(teams=[[own('Breloom', ['spore', 'splash'], ability='Effect Spore')], [as_set(truth)]],
                           turns=[['move spore', f'move {hits[0]}']] + [['move splash', 'move sleeptalk']] * 3,
                           truth=dict(key=key, variant=truth.variant_id), extra=dict(hits=hits))


def sleep_talk_ok(lines, extra):
    for i, line in enumerate(lines):
        p = line.split('|')
        if line.startswith('|move|p2a') and len(p) > 5 and 'Sleep Talk' in '|'.join(p[5:]) and normalize_id(p[3]) in extra['hits']:
            window = []
            for nxt in lines[i + 1:]:
                if nxt.split('|')[1] in ('move', 'switch', 'turn', 'upkeep', ''):
                    break
                window.append(nxt)
            damage = [w for w in window if w.startswith('|-damage|p1a') and '[from]' not in w]
            return len(damage) == 1 and not any(w.startswith('|faint|') for w in window)
    return False


def trace_ours_candidates(pool):
    """Our Trace copying their ability: a reveal of the mon traced from (it narrows their ability)."""
    for key in pool.species():
        abilities = {normalize_id(v.ability) for v in pool.variants(key)}
        if len(abilities) < 2 or abilities & {'trace', 'wonderguard', 'forecast'}:
            continue
        for _, truth in pool.generated(key):
            moves = [normalize_id(m) for m in truth.moves if pool.calm(m)]
            if moves:
                yield dict(teams=[[own('Gardevoir', ['splash'], ability='Trace')], [as_set(truth)]],
                           turns=[['move splash', f'move {moves[0]}']],
                           truth=dict(key=key, variant=truth.variant_id), extra=dict(ability=truth.ability))
                break


def trace_ours_ok(lines, extra):
    return any(line.startswith('|-ability|p1a') and '[from] ability: Trace' in line and '[of] p2a' in line
               and normalize_id(line.split('|')[3]) == normalize_id(extra['ability']) for line in lines)


def trace_theirs_candidates(pool):
    """Their Trace copying our ability: no narrowing of the copier to the copied ability."""
    key = 'gardevoir'
    if key not in pool.source.universes:
        return
    for _, truth in pool.generated(key):
        if normalize_id(truth.ability) != 'trace':
            continue
        moves = [normalize_id(m) for m in truth.moves if pool.calm(m)]
        if moves:
            yield dict(teams=[[own('Snorlax', ['splash'], ability='Thick Fat')], [as_set(truth)]],
                       turns=[['move splash', f'move {moves[0]}']], truth=dict(key=key, variant=truth.variant_id),
                       extra=dict(copied='thickfat'))


def trace_theirs_ok(lines, extra):
    return any(line.startswith('|-ability|p2a') and '[from] ability: Trace' in line for line in lines)


def never_candidates(pool):
    """Fallback 3: the opponent plays a never-generated source variant whose moves exclude every generated one."""
    for key in pool.species():
        variants = pool.variants(key)
        for i, v in enumerate(variants):
            if pool.prior[key][i] > 0 or not plain(v):
                continue
            moves = [normalize_id(m) for m in v.moves if pool.calm(m)]
            generated = [w for j, w in enumerate(variants) if pool.prior[key][j] > 0]
            for k in range(1, len(moves) + 1):
                reveal = moves[:k]
                if not any(set(reveal) <= {normalize_id(m) for m in w.moves} for w in generated):
                    yield dict(teams=[[own('Blissey', ['splash'], ability='Natural Cure')], [as_set(v)]],
                               turns=[['move splash', f'move {m}'] for m in reveal],
                               truth=dict(key=key, variant=v.variant_id), extra=dict(moves=reveal))
                    break


def never_ok(lines, extra):
    used = {normalize_id(line.split('|')[3]) for line in foe_lines(lines, 'move')}
    return set(extra['moves']) <= used and not foe_lines(lines, 'faint')


RECIPES = {
    'h5_choice_lock': (h5_candidates, h5_ok),
    'knockoff_h3b_h5': (knockoff_candidates, knockoff_ok),
    'trick_h3b_then_strike': (trick_candidates, trick_ok),
    'd8_ko': (lambda pool: d8_candidates(pool, ko=True), d8_ok),
    'd8_99': (lambda pool: d8_candidates(pool, ko=False), d8_ok),
    'd7_fresh_substitute': (sub_candidates, sub_ok),
    'sleep_talk_callee': (sleep_talk_candidates, sleep_talk_ok),
    'trace_ours': (trace_ours_candidates, trace_ours_ok),
    'trace_theirs': (trace_theirs_candidates, trace_theirs_ok),
    'never_generated': (never_candidates, never_ok),
}


def play(node, root, recipe):
    result = subprocess.run([node, str(HERE / 'set_posterior_law_battle.cjs'), str(root)], input=json.dumps(recipe),
                            capture_output=True, text=True, timeout=120)
    if result.returncode:
        raise RuntimeError(result.stderr[-1500:])
    return json.loads(result.stdout)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--showdown-root', required=True)
    parser.add_argument('--node', default='node')
    parser.add_argument('--out', required=True)
    parser.add_argument('--only', nargs='*')
    parser.add_argument('--candidates', type=int, default=12)
    parser.add_argument('--seeds', type=int, default=40)
    args = parser.parse_args(argv)
    source = load_gen3_randbat_source_cached(args.showdown_root)
    dex = load_showdown_dex_cached(args.showdown_root)
    pool = Pool(source, dex, T.k1_prior(source))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, (candidates, ok) in RECIPES.items():
        if args.only and name not in args.only:
            continue
        found = None
        tried = 0
        for index, candidate in enumerate(candidates(pool)):
            if index >= args.candidates or found:
                break
            for k in range(1, args.seeds + 1):
                recipe = dict(format=FORMAT, seed=[1, 2, 3, k], owner='p1', teams=candidate['teams'], turns=candidate['turns'])
                tried += 1
                try:
                    result = play(args.node, args.showdown_root, recipe)
                except Exception as error:   # noqa: BLE001 - a candidate that the simulator refuses is skipped
                    report.setdefault(name + ':errors', []).append(str(error)[-300:])
                    break
                if result['errors'] or not ok(result['lines'], candidate['extra']):
                    continue
                found = dict(name=name, schema='pokezero.set_posterior_law.gate_r_battle.v1', owner='p1', format_id='gen3randombattle',
                             note=(getattr(candidates, '__doc__', None) or '').strip(),
                             recipe=recipe, truth=candidate['truth'], extra=candidate['extra'], lines=result['lines'],
                             lines_sha256=hashlib.sha256(lines_text(result['lines']).encode()).hexdigest(),
                             source_hash=source.metadata.source_hash, generator='scripts/set_posterior_law_battle.cjs')
                break
        report[name] = dict(found=bool(found), tried=tried)
        if found:
            (out / f'{name}.json').write_text(json.dumps(found, indent=1, sort_keys=True) + '\n')
        print(json.dumps({name: report[name]}), flush=True)
    (out / 'report.json').write_text(json.dumps(report, indent=1, sort_keys=True) + '\n')
    return 0 if all(v['found'] for k, v in report.items() if not k.endswith(':errors')) else 1


if __name__ == '__main__':
    sys.exit(main())
