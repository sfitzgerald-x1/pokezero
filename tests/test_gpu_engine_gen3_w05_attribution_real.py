"""Batch W05 per-hit attribution against the built pinned December simulator (24c80eef).

The per-hit readers of gpu_engine/chance_hooks.cjs decide a draw's hit, its Substitute flag and the loop's stop from
the simulator's own JavaScript frame names (behindSubstitute looks for 'onTryPrimaryHit', countSample for
'tryMoveHit', and every reader checks its caller frame). Authored audit rows cannot exercise those names, so every
class here reads the rows the built simulator's own calls produce.

Light classes (node and a built December checkout, no JAX):
- DirectHookAttributionTests installs chance_hooks.cjs on dist/sim/battle.js exactly as
  tests/test_gpu_engine_chance_hooks_v6.py does and plays authored battles turn by turn;
- BridgeAttributionTests drives the effect-probe bridge (effect_probe.Showdown: effect_probe.cjs and chance_hooks.cjs),
  the adapter effect_probe.run_scenario and move_proof._run_scenario both use.
Heavy classes (node, JAX, a built December checkout, a pool generated from it as
tests/test_gpu_engine_chance_hooks_quick_claw_bench.py generates one):
- ProbeRunScenarioAttributionTests runs effect_probe.run_scenario (the probe path, which attributes without protocol
  lines);
- ProofDriverAttributionTests runs move_proof._run_scenario (the real proof-driver path, which attributes with the
  step's fresh protocol lines).

Expected values are literals derived from the tape layout (chance_hooks.cjs:1040-1046, multihit.py:77-87) and the
Gen 3 hit-loop facts recorded in gpu_engine/multihit.py:9-75. None is read back from
effect_probe.multihit_attribution, which is the function under test. A zero-length attribution never passes.

    POKEZERO_ENGINE_SHOWDOWN_ROOT=<built December checkout> JAX_PLATFORMS=cpu \
        python -B -m unittest tests.test_gpu_engine_gen3_w05_attribution_real
"""
from __future__ import annotations

import copy
from collections import Counter
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

from _showdown_root import engine_showdown_root
from gpu_engine import effect_probe as ep
from gpu_engine import move_proof as mp
from gpu_engine import move_proof_contract as mc

ROOT = Path(__file__).resolve().parents[1]
NODE = os.environ.get('NODE') or shutil.which('node')
HAS_JAX = bool(importlib.util.find_spec('jax'))

# ---------------------------------------------------------------------------------------------------- rule literals

# data/mods/gen3/scripts.ts:420 sample([2, 2, 2, 3, 3, 3, 4, 5]), as recorded at gpu_engine/multihit.py:12-13.
HIT_SAMPLE = (2, 2, 2, 3, 3, 3, 4, 5)
# The bank columns (chance_hooks.cjs:1040-1046; multihit.py:77-87).
COUNT_COLUMN = 0
ACCURACY_COLUMNS = {2: 9, 3: 10}
TWINEEDLE_COLUMN = 11


def critical_column(hit):
    return 2 * hit - 5


def damage_column(hit):
    return 2 * hit - 4


def contact_column(hit):
    return 10 + hit


def sleep_column(hit):
    return 14 + hit


# Gen 3 accuracies and chances of the moves used (data/moves.ts and its Gen 3 view, as recorded in multihit.py:61-75).
ACCURACY = dict(bulletseed=100, triplekick=90, twineedle=100, cometpunch=85, bonemerang=90, doublekick=100)
TWINEEDLE_CHANCE = 20
CRITICAL_THRESHOLD = 1          # randomChance(1, 16) on the tape's [0, 16) roll: raw < 16 * 1 / 16
NEUTRAL_BANK_ROW = [0] + [15, 0] * 4 + [0, 0, 99] + [59] * 4 + [0] * 4
# A row for the seat that does NOT act: every value differs from what the acting seat's row holds in these cases, so a
# read of the wrong seat's row shows as a wrong raw.
OTHER_SEAT_ROW = [5, 3, 1, 3, 2, 3, 4, 3, 1, 50, 50, 0, 0, 0, 0, 0, 1, 1, 1, 1]

# A per-hit role of the acting seat must carry its hit tag on a bank-carrying tape.
PER_HIT_ROLE = re.compile(r'(accuracy|critical|damage|secondary|multihit_count|effect_spore_status|'
                          r'effect_spore_sleep_duration|static|contact_[a-z]+)(_hit[0-9]+)?')

ZERO_EVS = {'hp': 0, 'atk': 0, 'def': 0, 'spa': 0, 'spd': 0, 'spe': 0}
FULL_IVS = {'hp': 31, 'atk': 31, 'def': 31, 'spa': 31, 'spd': 31, 'spe': 31}


def mon(species, ability, moves, level, gender, item=''):
    return {'species': species, 'ability': ability, 'item': item, 'moves': list(moves), 'level': level,
            'gender': gender, 'nature': 'Serious', 'evs': dict(ZERO_EVS), 'ivs': dict(FULL_IVS)}


BENCH = (mon('Chansey', 'Natural Cure', ['splash'], 50, 'F'), mon('Blissey', 'Natural Cure', ['splash'], 50, 'F'),
         mon('Jynx', 'Oblivious', ['splash'], 50, 'F'), mon('Hitmontop', 'Intimidate', ['splash'], 50, 'M'),
         mon('Tauros', 'Intimidate', ['splash'], 50, 'M'))


def six(lead):
    return [copy.deepcopy(lead)] + [copy.deepcopy(m) for m in BENCH]


SHIFTRY = mon('Shiftry', 'Chlorophyll', ['bulletseed', 'splash'], 50, 'M')
SNORLAX = mon('Snorlax', 'Thick Fat', ['splash', 'substitute'], 100, 'M')
MAGIKARP = mon('Magikarp', 'Swift Swim', ['splash'], 1, 'M')
HITMONLEE = mon('Hitmonlee', 'Limber', ['triplekick', 'splash'], 50, 'M')
BEEDRILL = mon('Beedrill', 'Swarm', ['twineedle', 'splash'], 50, 'M')
HITMONCHAN = mon('Hitmonchan', 'Keen Eye', ['cometpunch', 'splash'], 50, 'M')
BRELOOM = mon('Breloom', 'Effect Spore', ['splash', 'substitute'], 100, 'M')
MAROWAK = mon('Marowak', 'Rock Head', ['bonemerang', 'splash'], 50, 'M')
# The specific Substitute case (natural numbers, no state set-up): Electabuzz is faster and puts up its Substitute
# (41 HP at level 60) the same turn; hit 1 at the maximum damage roll breaks it, hit 2 reaches Electabuzz.
MACHAMP = mon('Machamp', 'Guts', ['doublekick'], 70, 'M')
ELECTABUZZ = mon('Electabuzz', 'Static', ['substitute', 'splash'], 60, 'M')
TOGETIC = mon('Togetic', 'Serene Grace', ['metronome'], 50, 'M')


# ---------------------------------------------------------------------------------------------------- expected rows

def R(hit, role, raw, column=None, substitute=None, threshold=None, count=None):
    """One expected hit-tagged COUPLED row (nonce, side and move are checked separately for every row)."""
    return dict(hit=hit, role=role, raw=raw, column=column, substitute=substitute, threshold=threshold, count=count)


def view(event):
    return dict(hit=event['hit'], role=event['role'], raw=event['raw'], column=event.get('column'),
                substitute=event.get('substitute'), threshold=event.get('threshold'), count=event.get('count'))


def first_hit(move, accuracy_raw=0, damage_raw=0, substitute=False):
    return [R(1, 'accuracy', accuracy_raw, threshold=ACCURACY[move]),
            R(1, 'critical', 15, substitute=substitute, threshold=CRITICAL_THRESHOLD),
            R(1, 'damage', damage_raw, substitute=substitute)]


def second_hit(substitute=False):
    """Hit 2's critical / damage rolls read effect[s][0] / effect[s][1] (no bank column)."""
    return [R(2, 'critical_hit2', 15, substitute=substitute, threshold=CRITICAL_THRESHOLD),
            R(2, 'damage_hit2', 0, substitute=substitute)]


def later_hit(hit, damage_raw, substitute=False):
    return [R(hit, f'critical_hit{hit}', 15, column=critical_column(hit), substitute=substitute,
              threshold=CRITICAL_THRESHOLD),
            R(hit, f'damage_hit{hit}', damage_raw, column=damage_column(hit), substitute=substitute)]


BULLET_SEED_DAMAGE = {3: 7, 4: 8, 5: 9}       # the raws written into the damage columns of hits 3-5


def bullet_seed_rows(index, executed=None):
    count = HIT_SAMPLE[index]
    executed = count if executed is None else executed
    rows = first_hit('bulletseed')
    rows.insert(1, R(1, 'multihit_count', index, column=COUNT_COLUMN, count=count))
    if executed >= 2:rows += second_hit()
    for hit in range(3, executed + 1):rows += later_hit(hit, BULLET_SEED_DAMAGE[hit])
    return rows


def bullet_seed_columns(executed):
    return sorted([COUNT_COLUMN] + [c for h in range(3, executed + 1) for c in (critical_column(h), damage_column(h))])


def triple_kick_rows(accuracy2, accuracy3, stop):
    rows = first_hit('triplekick') + [R(2, 'accuracy_hit2', accuracy2, column=ACCURACY_COLUMNS[2],
                                        threshold=ACCURACY['triplekick'])]
    if stop == 2:return rows
    rows += second_hit() + [R(3, 'accuracy_hit3', accuracy3, column=ACCURACY_COLUMNS[3],
                              threshold=ACCURACY['triplekick'])]
    if stop == 3:return rows
    return rows + later_hit(3, 6)


def twineedle_rows(second_raw, absorbed):
    return (first_hit('twineedle', substitute=True)
            + [R(1, 'secondary', 0, substitute=True, threshold=TWINEEDLE_CHANCE)]
            + second_hit(substitute=absorbed)
            + [R(2, 'secondary_hit2', second_raw, column=TWINEEDLE_COLUMN, substitute=absorbed,
                 threshold=TWINEEDLE_CHANCE)])


def comet_punch_head(index, substitute=False):
    rows = first_hit('cometpunch', substitute=substitute)
    rows.insert(1, R(1, 'multihit_count', index, column=COUNT_COLUMN, count=HIT_SAMPLE[index]))
    return rows


def double_kick_rows(contact_raw):
    return (first_hit('doublekick', damage_raw=15, substitute=True) + second_hit()
            + [R(2, 'static_hit2', contact_raw, column=contact_column(2), substitute=False)])


# ---------------------------------------------------------------------------------------------------- shared checks

def hitcounts(lines):
    """The public -hitcount values of a step, parsed from its protocol lines (|-hitcount|<target>|<n>)."""
    return [int(x.split('|')[3]) for x in lines if x.startswith('|-hitcount|')]


def misses(lines):
    return [x for x in lines if x.startswith('|-miss|')]


def attributed_use(test, step, seat, move, *, lines_required=True):
    """The one attributed use of `move` by `seat` in one real step. Fails on: a simulator error or UNRESOLVED row, a
    per-hit row of the acting seat without its hit tag, absent protocol lines (when required), any attribution
    problem, zero uses (a zero-length attribution is not evidence), more than one use, and an absent or ambiguous
    public hitcount (when lines are required)."""
    test.assertIsNone(step['error'], step['error'])
    test.assertEqual([e for e in step['events'] if e.get('kind') == 'UNRESOLVED'], [])
    untagged = [e for e in step['events'] if e.get('kind') == 'COUPLED' and e.get('side') == seat
                and PER_HIT_ROLE.fullmatch(str(e.get('role'))) and 'hit' not in e]
    test.assertEqual(untagged, [], 'MISSING_TAG: a per-hit row of the acting seat carries no hit')
    lines = step.get('lines')
    if lines_required:test.assertIsNotNone(lines, 'NO_PROTOCOL_LINES: the public hitcount cannot be witnessed')
    uses, problems = ep.multihit_attribution(step['events'], lines)
    test.assertEqual(problems, [])
    test.assertEqual(len(uses), 1, f'ZERO_OR_AMBIGUOUS_ATTRIBUTION: {len(uses)} uses')
    use = uses[0]
    test.assertEqual((use['nonce'], use['side'], use['move']), (step['nonce'], seat, move))
    if lines_required:
        test.assertIs(type(use['public_hitcount']), int, 'AMBIGUOUS_PUBLIC_HITCOUNT: no single matching move block')
    return use


def check_step(test, step, seat, move, rows, *, columns, sampled, executed, later_stop=None, substitute_hits=(),
               secondary=(), hitcount=None, lines_required=True):
    """Every requirement of one attributed step, the literal rows first, then the attribution."""
    tagged = [e for e in step['events'] if e.get('kind') == 'COUPLED' and 'hit' in e]
    test.assertEqual({(e['nonce'], e['side'], e['move']) for e in tagged}, {(step['nonce'], seat, move)})
    test.assertEqual([view(e) for e in tagged], rows)
    keys = Counter((e['hit'], e['role']) for e in tagged)
    test.assertEqual([k for k, n in keys.items() if n > 1], [], 'a duplicate draw')
    read = [e['column'] for e in tagged if 'column' in e]
    test.assertEqual(sorted(read), sorted(columns))
    test.assertEqual(len(read), len(set(read)), 'a bank column read twice')
    test.assertEqual(max([e['hit'] for e in tagged if e['role'].startswith('damage')], default=0), executed)
    count_rows = [e for e in tagged if e['role'] == 'multihit_count']
    test.assertEqual([e['count'] for e in count_rows], [] if sampled is None else [sampled])
    if step.get('lines') is not None:
        test.assertEqual(hitcounts(step['lines']), [] if hitcount is None else [hitcount])
        if later_stop is not None:test.assertEqual(misses(step['lines']), [], 'a later Triple Kick stop is not a miss')
    use = attributed_use(test, step, seat, move, lines_required=lines_required)
    test.assertEqual(use['sampled'], sampled)
    test.assertEqual(use['executed'], executed)
    test.assertEqual(use['later_stop'], later_stop)
    test.assertEqual(use['substitute_hits'], list(substitute_hits))
    test.assertEqual(use['secondary'], list(secondary))
    test.assertEqual(use['rows'], [[r['hit'], r['role'], r['raw']] for r in rows])
    if lines_required:test.assertEqual(use['public_hitcount'], hitcount)
    else:test.assertNotIn('public_hitcount', use)
    return use


# ---------------------------------------------------------------------------------------------------- form A: direct

DIRECT_SCRIPT = r'''
const fs=require('node:fs'),path=require('node:path');
const root=process.argv[1],hooks=process.argv[2];
const {Battle}=require(path.join(root,'dist/sim/battle.js'));
const {PRNG}=require(path.join(root,'dist/sim/prng.js'));
let tape=null,events=[];
require(hooks).install(Battle,PRNG,()=>tape,e=>events.push(e),()=>null,path.join(root,'dist/sim/pokemon.js'));
const cases=JSON.parse(fs.readFileSync(0,'utf8'));
const row=()=>[0,99,99,99,15,0,0,0,0,0,0,0];
const bankRow=()=>JSON.parse(process.argv[3]);
function makeTape(nonce,turn){
  const t={schema:'pokezero.gpu_chance_tape.v6',nonce,draws:[row(),row()],secondary:[99,99],sleep_talk:[0,0],
    phazing:[59,59],effect:[[15,0,0,0,1],[15,0,0,0,1]],entry_ties:[0,0],resuming:false};
  if(turn.bank)t.multihit=[bankRow(),bankRow()];
  for(const [field,side,column,value] of turn.set){
    if(column===null)t[field][side]=value;else t[field][side][column]=value;
  }
  return t;
}
function sideState(b,s){
  const p=b.sides[s].active[0];
  return {species:p.species.name,hp:p.hp,maxhp:p.maxhp,status:p.status||'',
    sleep_time:p.status==='slp'?(p.statusState.time??null):null,
    substitute:p.volatiles.substitute?p.volatiles.substitute.hp:null};
}
const out=[];
for(const c of cases){
  tape=null;
  const b=new Battle({formatid:'gen3customgame@@@sleepclausemod',seed:[1,2,3,4]});
  b.setPlayer('p1',{name:'p1',team:c.teams[0].map(x=>({...x}))});
  b.setPlayer('p2',{name:'p2',team:c.teams[1].map(x=>({...x}))});
  const turns=[];
  c.turns.forEach((turn,k)=>{
    if(turn.substitute_hp){
      const [s,hp]=turn.substitute_hp,v=b.sides[s].active[0].volatiles.substitute;
      if(!v)throw Error('no Substitute to set on side '+s+' in '+c.name);
      v.hp=hp;
    }
    const nonce=c.name+':'+k;events=[];const first=b.log.length;let error=null;
    tape=makeTape(nonce,turn);
    try{b.makeChoices(turn.choices[0],turn.choices[1]);}catch(e){error=String(e&&e.message||e);}
    finally{tape=null;}
    turns.push({nonce,error,events:events.slice(),lines:b.log.slice(first),state:[sideState(b,0),sideState(b,1)]});
  });
  out.push({name:c.name,turns});
}
process.stdout.write(JSON.stringify(out));
'''


def turn(choices, bank, sets=(), substitute_hp=None):
    """One turn of a direct case: the two choices, whether the tape carries the bank, the tape overrides as
    (field, side, column or None, value), and an optional Substitute HP set-up [side, hp] made before the turn."""
    return dict(choices=list(choices), bank=bank, set=[list(x) for x in sets], substitute_hp=substitute_hp)


def bank_sets(side, values):
    return [('multihit', side, column, value) for column, value in values.items()]


def other_seat(side):
    return bank_sets(side, dict(enumerate(OTHER_SEAT_ROW)))


def bullet_seed_case(name, index, seat=0, defender=SNORLAX):
    damage = {damage_column(h): v for h, v in BULLET_SEED_DAMAGE.items()}
    sets = bank_sets(seat, {COUNT_COLUMN: index, **damage}) + other_seat(1 - seat)
    teams = [six(SHIFTRY), six(defender)] if seat == 0 else [six(defender), six(SHIFTRY)]
    choices = ['move bulletseed', 'move splash'] if seat == 0 else ['move splash', 'move bulletseed']
    return dict(name=name, teams=teams, turns=[turn(choices, True, sets)])


def triple_kick_case(name, accuracy2, accuracy3, first_accuracy=0):
    sets = bank_sets(0, {ACCURACY_COLUMNS[2]: accuracy2, ACCURACY_COLUMNS[3]: accuracy3, damage_column(3): 6})
    sets += [('draws', 0, 6, first_accuracy)] + other_seat(1)
    return dict(name=name, teams=[six(HITMONLEE), six(SNORLAX)],
                turns=[turn(['move triplekick', 'move splash'], True, sets)])


def substitute_setup(defender_move='move substitute'):
    return turn(['move splash', defender_move], True)


def twineedle_case(name, second_raw, substitute_hp):
    sets = [('secondary', 0, None, 0)] + bank_sets(0, {TWINEEDLE_COLUMN: second_raw}) + other_seat(1)
    return dict(name=name, teams=[six(BEEDRILL), six(SNORLAX)],
                turns=[substitute_setup(), turn(['move twineedle', 'move splash'], True, sets, [1, substitute_hp])])


def comet_punch_case(name, index, bank, phazing, substitute_hp=None):
    sets = [('phazing', 0, None, phazing)] + bank_sets(0, {COUNT_COLUMN: index, **bank}) + other_seat(1)
    attack = turn(['move cometpunch', 'move splash'], True, sets, None if substitute_hp is None else [1, substitute_hp])
    turns = [attack] if substitute_hp is None else [substitute_setup(), attack]
    return dict(name=name, teams=[six(HITMONCHAN), six(BRELOOM)], turns=turns)


def double_kick_turn(bank, phazing, contact=None):
    sets = [('phazing', 0, None, phazing), ('draws', 0, 5, 15)]
    if bank:sets += bank_sets(0, {contact_column(2): contact}) + other_seat(1)
    return turn(['move doublekick', 'move substitute'], bank, sets)


BONEMERANG_BANK = [3, 7, 8, 9, 10, 11, 12, 13, 14, 42, 43, 44, 21, 22, 23, 24, 1, 2, 3, 1]


def direct_cases():
    cases = [bullet_seed_case(f'count_s0_v{v}', v) for v in range(8)]
    cases += [bullet_seed_case(f'count_s1_v{v}', v, seat=1) for v in (3, 7)]
    cases.append(bullet_seed_case('count_early_stop', 7, defender=MAGIKARP))
    cases += [triple_kick_case('tk_full', 0, 0), triple_kick_case('tk_stop2', 90, 0),
              triple_kick_case('tk_stop3', 89, 99), triple_kick_case('tk_first_miss', 0, 0, first_accuracy=95)]
    cases += [twineedle_case('tn_break_psn', 0, 1), twineedle_case('tn_break_clean', 99, 1),
              twineedle_case('tn_absorbed', 0, 1000)]
    cases += [comet_punch_case('es_par_hit3', 3, {contact_column(2): 59, contact_column(3): 2}, 59),
              comet_punch_case('es_sleep_stop', 3, {contact_column(2): 0, sleep_column(2): 3}, 59),
              comet_punch_case('es_absorbed', 0, {contact_column(2): 0}, 0, substitute_hp=1000),
              comet_punch_case('es_break_contact', 0, {contact_column(2): 2}, 0, substitute_hp=1)]
    cases += [dict(name='bm_bankless', teams=[six(MAROWAK), six(SNORLAX)],
                   turns=[turn(['move bonemerang', 'move splash'], False)]),
              dict(name='bm_bank', teams=[six(MAROWAK), six(SNORLAX)],
                   turns=[turn(['move bonemerang', 'move splash'], True,
                               bank_sets(0, dict(enumerate(BONEMERANG_BANK))) + other_seat(1))])]
    k_teams = [six(MACHAMP), six(ELECTABUZZ)]
    cases += [dict(name='k_bankless', teams=k_teams, turns=[double_kick_turn(False, 0)]),
              dict(name='k_bank_par', teams=copy.deepcopy(k_teams), turns=[double_kick_turn(True, 59, 0)]),
              dict(name='k_bank_clean', teams=copy.deepcopy(k_teams), turns=[double_kick_turn(True, 0, 59)])]
    cases.append(dict(name='sample_metronome', teams=[six(TOGETIC), six(SNORLAX)],
                      turns=[turn(['move metronome', 'move splash'], True)]))
    return cases


def run_direct(cases):
    out = subprocess.run([NODE, '-e', DIRECT_SCRIPT, str(engine_showdown_root()),
                          str(ROOT / 'gpu_engine/chance_hooks.cjs'), json.dumps(NEUTRAL_BANK_ROW)],
                         input=json.dumps(cases), capture_output=True, text=True, check=True, timeout=900)
    return {c['name']: c['turns'] for c in json.loads(out.stdout)}


@unittest.skipUnless(NODE, 'requires node')
class DirectHookAttributionTests(unittest.TestCase):
    """chance_hooks.cjs on the built December Battle (form of tests/test_gpu_engine_chance_hooks_v6.py)."""

    @classmethod
    def setUpClass(cls):
        cls.out = run_direct(direct_cases())

    def attack(self, name):
        """The last turn of a case: its attacking turn."""
        return self.out[name][-1]

    # G1 — a [2,5] count draw

    def test_every_count_index_draws_exactly_its_hits(self):
        self.assertEqual(sorted(k for k in self.out if k.startswith('count_s0_v')), [f'count_s0_v{v}' for v in range(8)])
        for v in range(8):
            with self.subTest(index=v):
                step, count = self.attack(f'count_s0_v{v}'), HIT_SAMPLE[v]
                check_step(self, step, 0, 'bulletseed', bullet_seed_rows(v), columns=bullet_seed_columns(count),
                           sampled=count, executed=count, hitcount=count)
                self.assertGreater(step['state'][1]['hp'], 0)

    def test_the_acting_seat_reads_its_own_bank_row(self):
        for v in (3, 7):
            with self.subTest(index=v):
                count = HIT_SAMPLE[v]
                check_step(self, self.attack(f'count_s1_v{v}'), 1, 'bulletseed', bullet_seed_rows(v),
                           columns=bullet_seed_columns(count), sampled=count, executed=count, hitcount=count)

    def test_a_knocked_out_target_stops_the_sampled_count(self):
        step = self.attack('count_early_stop')
        check_step(self, step, 0, 'bulletseed', bullet_seed_rows(7, executed=1), columns=[COUNT_COLUMN],
                   sampled=5, executed=1, hitcount=1)
        self.assertEqual(step['state'][1]['hp'], 0)
        self.assertFalse([e for e in step['events'] if e.get('role') in ('critical_hit2', 'damage_hit2')])

    # G2 — later Triple Kick accuracy

    def test_triple_kick_full_and_both_later_stops(self):
        for name, a2, a3, stop, executed, columns in (
                ('tk_full', 0, 0, None, 3, [9, 10, 1, 2]), ('tk_stop2', 90, 0, 2, 1, [9]),
                ('tk_stop3', 89, 99, 3, 2, [9, 10])):
            with self.subTest(case=name):
                step = self.attack(name)
                check_step(self, step, 0, 'triplekick', triple_kick_rows(a2, a3, stop), columns=columns, sampled=None,
                           executed=executed, later_stop=stop, hitcount=executed)
                self.assertEqual(misses(step['lines']), [])

    def test_a_first_hit_miss_is_public_and_draws_nothing_else(self):
        """The control the later stops are distinguished from: a hit-1 miss prints -miss and no hitcount."""
        step = self.attack('tk_first_miss')
        self.assertIsNone(step['error'])
        tagged = [view(e) for e in step['events'] if e.get('kind') == 'COUPLED' and 'hit' in e]
        self.assertEqual(tagged, [R(1, 'accuracy', 95, threshold=ACCURACY['triplekick'])])
        self.assertEqual(len(misses(step['lines'])), 1)
        self.assertEqual(hitcounts(step['lines']), [])
        uses, problems = ep.multihit_attribution(step['events'], step['lines'])
        self.assertEqual(problems, [])
        self.assertEqual([(u['executed'], u['later_stop'], u['public_hitcount']) for u in uses], [(0, None, None)])

    # G3 — Twineedle behind a Substitute

    def test_twineedle_breaking_hit_then_real_target_hit(self):
        for name, raw, status in (('tn_break_psn', 0, 'psn'), ('tn_break_clean', 99, '')):
            with self.subTest(case=name):
                step = self.attack(name)
                check_step(self, step, 0, 'twineedle', twineedle_rows(raw, absorbed=False), columns=[TWINEEDLE_COLUMN],
                           sampled=None, executed=2, substitute_hits=[1], hitcount=2,
                           secondary=[dict(hit=1, raw=0, threshold=TWINEEDLE_CHANCE, reaches_target=False),
                                      dict(hit=2, raw=raw, threshold=TWINEEDLE_CHANCE, reaches_target=True)])
                self.assertIn('|-end|p2a: Snorlax|Substitute', step['lines'])
                self.assertEqual(step['state'][1]['status'], status)
                self.assertIsNone(step['state'][1]['substitute'])

    def test_twineedle_both_hits_absorbed_draw_but_never_poison(self):
        step = self.attack('tn_absorbed')
        check_step(self, step, 0, 'twineedle', twineedle_rows(0, absorbed=True), columns=[TWINEEDLE_COLUMN],
                   sampled=None, executed=2, substitute_hits=[1, 2], hitcount=2,
                   secondary=[dict(hit=1, raw=0, threshold=TWINEEDLE_CHANCE, reaches_target=False),
                              dict(hit=2, raw=0, threshold=TWINEEDLE_CHANCE, reaches_target=False)])
        self.assertEqual(step['state'][1]['status'], '')
        self.assertIsNotNone(step['state'][1]['substitute'])

    # G4 — per-hit contact and Effect Spore

    def test_effect_spore_paralysis_on_the_third_hit(self):
        step = self.attack('es_par_hit3')
        rows = (comet_punch_head(3) + [R(1, 'contact_effectspore', 59, substitute=False)] + second_hit()
                + [R(2, 'contact_effectspore_hit2', 59, column=contact_column(2), substitute=False)]
                + later_hit(3, 0) + [R(3, 'contact_effectspore_hit3', 2, column=contact_column(3), substitute=False),
                                     R(3, 'effect_spore_status', 2, substitute=False)])
        check_step(self, step, 0, 'cometpunch', rows, columns=[0, 12, 1, 2, 13], sampled=3, executed=3, hitcount=3)
        self.assertEqual(step['state'][0]['status'], 'par')

    def test_effect_spore_sleep_on_hit_two_stops_the_loop_with_its_duration(self):
        step = self.attack('es_sleep_stop')
        rows = (comet_punch_head(3) + [R(1, 'contact_effectspore', 59, substitute=False)] + second_hit()
                + [R(2, 'contact_effectspore_hit2', 0, column=contact_column(2), substitute=False),
                   R(2, 'effect_spore_status', 0, substitute=False),
                   R(2, 'effect_spore_sleep_duration_hit2', 3, column=sleep_column(2), substitute=False)])
        check_step(self, step, 0, 'cometpunch', rows, columns=[0, 12, 16], sampled=3, executed=2, hitcount=2)
        self.assertEqual((step['state'][0]['status'], step['state'][0]['sleep_time']), ('slp', 2 + 3))

    def test_no_contact_roll_on_an_absorbed_hit(self):
        step = self.attack('es_absorbed')
        rows = comet_punch_head(0, substitute=True) + second_hit(substitute=True)
        check_step(self, step, 0, 'cometpunch', rows, columns=[0], sampled=2, executed=2, substitute_hits=[1, 2],
                   hitcount=2)
        self.assertFalse([e for e in step['events'] if 'effectspore' in str(e.get('role')) or
                          'effect_spore' in str(e.get('role'))])
        self.assertEqual(step['state'][0]['status'], '')

    def test_contact_only_on_the_hit_that_reaches_the_holder(self):
        step = self.attack('es_break_contact')
        rows = (comet_punch_head(0, substitute=True) + second_hit()
                + [R(2, 'contact_effectspore_hit2', 2, column=contact_column(2), substitute=False),
                   R(2, 'effect_spore_status', 2, substitute=False)])
        check_step(self, step, 0, 'cometpunch', rows, columns=[0, 12], sampled=2, executed=2, substitute_hits=[1],
                   hitcount=2)
        self.assertEqual(step['state'][0]['status'], 'par')

    # G5 — the unchanged Bonemerang control

    def test_bonemerang_is_unchanged_by_the_bank(self):
        plain, banked = self.attack('bm_bankless'), self.attack('bm_bank')
        coupled = lambda s: [(e['role'], e['side'], e['raw']) for e in s['events'] if e.get('kind') == 'COUPLED']
        expected = [('accuracy', 0, 0), ('critical', 0, 15), ('damage', 0, 0), ('critical_hit2', 0, 15),
                    ('damage_hit2', 0, 0)]
        self.assertEqual(coupled(plain), expected)
        self.assertEqual(coupled(banked), expected)
        self.assertFalse([e for e in plain['events'] if 'hit' in e])
        # the step's protocol lines, without the wall-clock '|t:|' lines a battle log may carry
        public = lambda s: [x for x in s['lines'] if not x.startswith('|t:|')]
        self.assertEqual(public(plain), public(banked))
        self.assertEqual(plain['state'], banked['state'])
        self.assertEqual(hitcounts(plain['lines']), [2])
        rows = first_hit('bonemerang') + second_hit()
        check_step(self, banked, 0, 'bonemerang', rows, columns=[], sampled=None, executed=2, hitcount=2)

    # G6 — the K-resolved bank-less Substitute case

    def test_bankless_substitute_case_refuses_by_name(self):
        step = self.attack('k_bankless')
        self.assertEqual(step['error'], 'SPIKE_UNRESOLVED:MULTIHIT_STREAM_ABSENT')
        self.assertEqual([(e['role'], e['detail']) for e in step['events'] if e.get('kind') == 'UNRESOLVED'],
                         [('MULTIHIT_STREAM_ABSENT', {'role': 'static_hit2', 'side': 0, 'hit': 2})])
        self.assertEqual([(e['role'], e['side'], e['raw']) for e in step['events'] if e.get('kind') == 'COUPLED'],
                         [('accuracy', 0, 0), ('critical', 0, 15), ('damage', 0, 15), ('critical_hit2', 0, 15),
                          ('damage_hit2', 0, 0)])
        self.assertIn('|-end|p2a: Electabuzz|Substitute', step['lines'])   # the intended branch was reached

    def test_bank_carrying_substitute_case_resolves_on_column_twelve(self):
        for name, raw, status in (('k_bank_par', 0, 'par'), ('k_bank_clean', 59, '')):
            with self.subTest(case=name):
                step = self.attack(name)
                check_step(self, step, 0, 'doublekick', double_kick_rows(raw), columns=[contact_column(2)],
                           sampled=None, executed=2, substitute_hits=[1], hitcount=2)
                self.assertIn('|-end|p2a: Electabuzz|Substitute', step['lines'])
                self.assertGreater(step['state'][1]['hp'], 0)
                self.assertEqual(step['state'][0]['status'], status)

    # unrelated refusals stay

    def test_an_unrelated_sample_still_refuses_on_a_bank_tape(self):
        step = self.attack('sample_metronome')
        # Gen 3 batch W25 couples Metronome's sample to the tape's own `metronome` stream; this tape has none, so the same
        # sample still refuses, under that stream's name (it was the generic SAMPLE before W25).
        self.assertEqual(step['error'], 'SPIKE_UNRESOLVED:METRONOME_STREAM_ABSENT')
        unresolved = [e for e in step['events'] if e.get('kind') == 'UNRESOLVED']
        self.assertEqual([(e['role'], e['detail']) for e in unresolved], [('METRONOME_STREAM_ABSENT', {'side': 0})])

    # the witness itself refuses weak evidence (real rows, mutated)

    def test_zero_length_attribution_fails_the_witness(self):
        plain = self.attack('bm_bankless')
        self.assertEqual(ep.multihit_attribution(plain['events'], plain['lines']), ([], []))
        with self.assertRaises(self.failureException):
            attributed_use(self, plain, 0, 'bonemerang')

    def test_a_missing_tag_fails_the_witness(self):
        step = copy.deepcopy(self.attack('tk_full'))
        row = next(e for e in step['events'] if e.get('role') == 'damage_hit2')
        del row['hit']
        with self.assertRaises(self.failureException):
            attributed_use(self, step, 0, 'triplekick')

    def test_absent_or_ambiguous_public_evidence_fails_the_witness(self):
        step = copy.deepcopy(self.attack('tk_stop3'))
        with self.assertRaises(self.failureException):
            attributed_use(self, dict(step, lines=None), 0, 'triplekick')
        block = [x for x in step['lines'] if x.startswith('|move|') or x.startswith('|-hitcount|')]
        with self.assertRaises(self.failureException):
            attributed_use(self, dict(step, lines=step['lines'] + block), 0, 'triplekick')


# ---------------------------------------------------------------------------------------------------- form B: bridge

def bridge_tape(nonce, bank, overrides):
    body = copy.deepcopy(ep.DEFAULT_TAPE)
    if bank:body.update(copy.deepcopy(ep.OPTIONAL_TAPE))
    for field, value in overrides.items():ep._set(body, field, value)
    return dict(schema=ep.TAPE_SCHEMA, nonce=nonce, **body, entry_ties=[0, 0], resuming=False)


@unittest.skipUnless(NODE, 'requires node')
class BridgeAttributionTests(unittest.TestCase):
    """The effect-probe bridge on the built December checkout (form of
    tests/test_gpu_engine_chance_hooks_quick_claw_bench.py): one step per battle, protocol lines from the bridge's own
    log tail through move_proof.new_lines, as the proof driver takes them (move_proof.py:1538)."""

    @classmethod
    def setUpClass(cls):
        cls.sd = ep.Showdown(NODE, str(engine_showdown_root()))

    @classmethod
    def tearDownClass(cls):
        cls.sd.close()

    def play(self, name, teams, choices, cases):
        prep = self.sd.ask(cmd='prepare', teams=teams)
        started = self.sd.ask(cmd='start', format=ep.SLEEP_CLAUSE_FORMAT, seed=[1, 2, 3, 4], cases=len(cases),
                              sets=prep['sets'], initial_ties=[0] * len(cases))
        tapes = [bridge_tape(f'{name}:{i}:0', bank, overrides) for i, (bank, overrides) in enumerate(cases)]
        reply = self.sd.ask(cmd='step', tapes=tapes, choices=[list(choices)] * len(cases), live=[True] * len(cases))
        steps = []
        for i, result in enumerate(reply['results']):
            fresh, truncated = mp.new_lines(started['snapshots'][i]['log_tail'], result['snapshot']['log_tail'])
            self.assertFalse(truncated)
            steps.append(dict(nonce=tapes[i]['nonce'], error=result['error'], events=result['audit'], lines=fresh,
                              snapshot=result['snapshot']))
        return steps

    def test_substitute_case_bankless_refuses_and_bank_carrying_resolves(self):
        base = {'draws.0.5': 15}
        steps = self.play('k_bridge', [six(MACHAMP), six(ELECTABUZZ)], ['move 1', 'move 1'], [
            (False, dict(base, **{'phazing.0': 0})),
            (True, dict(base, **{'phazing.0': 59, 'multihit.0.12': 0})),
            (True, dict(base, **{'phazing.0': 0, 'multihit.0.12': 59}))])
        plain = steps[0]
        self.assertEqual(plain['error'], 'SPIKE_UNRESOLVED:MULTIHIT_STREAM_ABSENT')
        self.assertEqual([(e['role'], e['detail']) for e in plain['events'] if e.get('kind') == 'UNRESOLVED'],
                         [('MULTIHIT_STREAM_ABSENT', {'role': 'static_hit2', 'side': 0, 'hit': 2})])
        self.assertFalse([e for e in plain['events'] if e.get('role') == 'static'])
        for step, raw, status in ((steps[1], 0, 'par'), (steps[2], 59, '')):
            with self.subTest(raw=raw):
                check_step(self, step, 0, 'doublekick', double_kick_rows(raw), columns=[contact_column(2)],
                           sampled=None, executed=2, substitute_hits=[1], hitcount=2)
                self.assertEqual(step['snapshot']['sides'][0]['mons'][0]['status'], status)

    def test_triple_kick_stops_through_the_bridge_and_the_probe_path_has_no_lines(self):
        cases = [(True, {'multihit.0.9': 0, 'multihit.0.10': 0, 'multihit.0.2': 6}),
                 (True, {'multihit.0.9': 90, 'multihit.0.10': 0, 'multihit.0.2': 6}),
                 (True, {'multihit.0.9': 89, 'multihit.0.10': 99, 'multihit.0.2': 6})]
        steps = self.play('tk_bridge', [six(HITMONLEE), six(SNORLAX)], ['move 1', 'move 1'], cases)
        for step, (a2, a3, stop, executed, columns) in zip(steps, ((0, 0, None, 3, [9, 10, 1, 2]),
                                                                   (90, 0, 2, 1, [9]), (89, 99, 3, 2, [9, 10]))):
            with self.subTest(stop=stop):
                check_step(self, step, 0, 'triplekick', triple_kick_rows(a2, a3, stop), columns=columns,
                           sampled=None, executed=executed, later_stop=stop, hitcount=executed)
                # effect_probe.py:833 attributes without protocol lines: that path carries no public hitcount, so it
                # alone cannot witness the hitcount or the absence of a later-stop miss.
                uses, problems = ep.multihit_attribution(step['events'])
                self.assertEqual(problems, [])
                self.assertEqual(len(uses), 1)
                self.assertNotIn('public_hitcount', uses[0])
                with self.assertRaises(self.failureException):
                    attributed_use(self, dict(step, lines=None), 0, 'triplekick')


# ---------------------------------------------------------------------------------------------------- heavy forms C, D

def december_pool(directory):
    """A pool generated from the December checkout, as tests/test_gpu_engine_chance_hooks_quick_claw_bench.py does."""
    from gpu_engine import team_pool
    from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
    path = Path(directory) / 'pool.npz'
    team_pool.generate(path, teams=2, seed_start=650000000, node=NODE, showdown_root=engine_showdown_root(),
                       source_commit_label=ENGINE_MECHANICS_REVISION)
    metadata, _ = ep.load_pool(path, None)
    return metadata


@unittest.skipUnless(NODE and HAS_JAX, 'requires node and JAX')
class ProbeRunScenarioAttributionTests(unittest.TestCase):
    """effect_probe.run_scenario with effect_probe.Engine: the probe path (effect_probe.py:831-836). Heavy."""
    LANES = 4

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='w05-attribution-probe-')
        cls.metadata = december_pool(cls.tmp.name)
        cls.engine = ep.Engine(cls.metadata, lanes=cls.LANES)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def run_probe(self, scenario):
        sd = ep.Showdown(NODE, str(engine_showdown_root()))
        try:
            return ep.run_scenario(scenario, self.engine, sd, self.metadata)
        finally:
            sd.close()

    def scenario(self, name, teams, tape, axes, bank):
        sc = dict(schema=ep.SCENARIO_SCHEMA, move=name, format=ep.SLEEP_CLAUSE_FORMAT, seed=[1, 2, 3, 4], teams=teams,
                  script=[['move 1', 'move 1']], tape=tape, axes=axes, expect=dict(exact=True))
        if bank:sc['require_fields'] = ['multihit']
        return sc

    def test_substitute_case_through_the_probe(self):
        teams = [six(MACHAMP), six(ELECTABUZZ)]
        plain = self.run_probe(self.scenario('w05_k_case_bankless', teams, {'phazing.0': 0, 'draws.0.5': 15}, [], False))
        self.assertEqual([r['status'] for r in plain['results']], ['UNRESOLVED'])
        unresolved = plain['results'][0]['steps'][0]['unresolved']
        self.assertEqual([(e['role'], e['detail']) for e in unresolved],
                         [('MULTIHIT_STREAM_ABSENT', {'role': 'static_hit2', 'side': 0, 'hit': 2})])
        banked = self.run_probe(self.scenario(
            'w05_k_case_bank', copy.deepcopy(teams), {'phazing.0': 59, 'draws.0.5': 15},
            [dict(name='contact', field='multihit.0.12', values=[0, 59])], True))
        self.assertEqual([r['status'] for r in banked['results']], ['EXACT', 'EXACT'])
        for record, raw in zip(banked['results'], (0, 59)):
            with self.subTest(raw=raw):
                uses = record['steps'][0].get('multihit') or []
                self.assertEqual(len(uses), 1, 'a zero-length attribution is not evidence')
                use = uses[0]
                self.assertEqual((use['side'], use['move'], use['executed'], use['substitute_hits']),
                                 (0, 'doublekick', 2, [1]))
                self.assertEqual(use['rows'], [[r['hit'], r['role'], r['raw']] for r in double_kick_rows(raw)])
                self.assertNotIn('public_hitcount', use)        # the probe path supplies no protocol lines

    def test_triple_kick_stops_through_the_probe(self):
        sc = self.scenario('w05_triple_kick', [six(HITMONLEE), six(SNORLAX)], {'multihit.0.2': 6},
                           [dict(name='a2', field='multihit.0.9', values=[0, 90]),
                            dict(name='a3', field='multihit.0.10', values=[0, 99])], True)
        result = self.run_probe(sc)
        self.assertEqual([r['status'] for r in result['results']], ['EXACT'] * 4)
        expected = {(0, 0): (None, 3), (0, 99): (3, 2), (90, 0): (2, 1), (90, 99): (2, 1)}
        for record in result['results']:
            a2, a3 = record['assignment']['a2'], record['assignment']['a3']
            stop, executed = expected[(a2, a3)]
            with self.subTest(a2=a2, a3=a3):
                uses = record['steps'][0].get('multihit') or []
                self.assertEqual(len(uses), 1, 'a zero-length attribution is not evidence')
                self.assertEqual((uses[0]['executed'], uses[0]['later_stop']), (executed, stop))
                self.assertEqual(uses[0]['rows'], [[r['hit'], r['role'], r['raw']]
                                                   for r in triple_kick_rows(a2, a3, stop)])


@unittest.skipUnless(NODE and HAS_JAX, 'requires node and JAX')
class ProofDriverAttributionTests(unittest.TestCase):
    """move_proof._run_scenario with move_proof._Engine and move_proof._Bridge on the December checkout: the real
    proof-driver path (move_proof.py:1538-1548), whose attribution has the step's fresh protocol lines. The form of
    tests/test_gpu_engine_move_proof.py DriverRealAdapterSmokeTests.play, on the pinned December build. Heavy."""
    LANES = 8
    MOVES = ('triplekick', 'doublekick', 'bulletseed', 'splash', 'substitute')

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='w05-attribution-proof-')
        cls.metadata = december_pool(cls.tmp.name)
        cls.vocab = cls.metadata['vocabulary']
        root = str(engine_showdown_root())
        cls.facts = mp.load_facts(NODE, root, cls.MOVES)
        cls.engine = mp._Engine(ep, cls.metadata, cls.LANES)
        cls.bridge = mp._Bridge(NODE, root)

    @classmethod
    def tearDownClass(cls):
        cls.bridge.close()
        cls.tmp.cleanup()

    def play(self, move_id, scenario):
        f, move = self.facts, self.facts['moves'][move_id]
        contract = mc.interaction_contract(move, f, abilities=set(self.vocab['abilities']) & set(f['formatAbilities']),
                                           items=set(self.vocab['items']) & set(f['formatItems']),
                                           holders=lambda aid: mp.holders_of(f, aid, move_id))
        for e in contract:
            if e['kind'] == 'type':e['move_type'] = move['type']
        record = mp._Replay()
        result = mp._run_scenario(ep, self.engine, self.bridge, self.metadata, scenario, move, contract,
                                  mc.blockers_from_contract(contract, f), record=record)
        steps = [command for command, _ in record.calls[scenario['name']] if command['cmd'] == 'step']
        self.assertEqual(len(steps), 1)
        self.assertEqual(result['status_counts'], {'EXACT': scenario['lanes']},
                         json.dumps(result['not_exact'][:2], default=str)[:3000])
        uses = result.get('multihit_attribution', [])
        self.assertEqual(sorted(u['lane'] for u in uses), list(range(scenario['lanes'])),
                         'every lane needs exactly one attributed use; a zero-length attribution is not evidence')
        return {u['lane']: u for u in uses}, steps[0]['tapes']

    def scenario(self, name, move_id, teams, choices, forces):
        cases = [dict(label=f'{name}:{k}', entries=[], teams=copy.deepcopy(teams), script={0: choices}, force=force)
                 for k, force in enumerate(forces)]
        return dict(name=name, move=move_id, lane_cases=cases, steps=1, lanes=len(cases), script_fallback=None,
                    policy=dict(prefer=[move_id, None], p_move=[1.0, 0.0], p_switch=[0.0, 0.0]))

    def test_triple_kick_stops_on_the_proof_driver(self):
        base = {'draws.0.6': 0, 'draws.0.4': 15, 'effect.0.0': 15, 'multihit.0.1': 15}
        plan = ((0, 0, None, 3), (90, 0, 2, 1), (89, 99, 3, 2))
        sc = self.scenario('w05_real_triplekick', 'triplekick', [six(HITMONLEE), six(SNORLAX)],
                           ('move:triplekick', 'move:splash'),
                           [dict(base, **{'multihit.0.9': a2, 'multihit.0.10': a3}) for a2, a3, _, _ in plan])
        uses, tapes = self.play('triplekick', sc)
        for lane, (a2, a3, stop, executed) in enumerate(plan):
            with self.subTest(lane=lane):
                t, use = tapes[lane], uses[lane]
                rows = [[1, 'accuracy', t['draws'][0][6]], [1, 'critical', t['draws'][0][4]],
                        [1, 'damage', t['draws'][0][5]], [2, 'accuracy_hit2', t['multihit'][0][9]]]
                if stop != 2:
                    rows += [[2, 'critical_hit2', t['effect'][0][0]], [2, 'damage_hit2', t['effect'][0][1]],
                             [3, 'accuracy_hit3', t['multihit'][0][10]]]
                if stop is None:
                    rows += [[3, 'critical_hit3', t['multihit'][0][1]], [3, 'damage_hit3', t['multihit'][0][2]]]
                self.assertEqual((use['side'], use['move'], use['nonce']), (0, 'triplekick', t['nonce']))
                self.assertEqual((use['sampled'], use['executed'], use['later_stop']), (None, executed, stop))
                self.assertEqual(use['public_hitcount'], executed)
                self.assertEqual(use['rows'], rows)

    def test_bullet_seed_every_count_index_on_the_proof_driver(self):
        base = {'draws.0.6': 0, 'draws.0.4': 15, 'effect.0.0': 15, 'multihit.0.1': 15, 'multihit.0.3': 15,
                'multihit.0.5': 15}
        sc = self.scenario('w05_real_bulletseed', 'bulletseed', [six(SHIFTRY), six(SNORLAX)],
                           ('move:bulletseed', 'move:splash'), [dict(base, **{'multihit.0.0': v}) for v in range(8)])
        uses, tapes = self.play('bulletseed', sc)
        for v in range(8):
            with self.subTest(index=v):
                t, use, count = tapes[v], uses[v], HIT_SAMPLE[v]
                rows = [[1, 'accuracy', t['draws'][0][6]], [1, 'multihit_count', v], [1, 'critical', t['draws'][0][4]],
                        [1, 'damage', t['draws'][0][5]], [2, 'critical_hit2', t['effect'][0][0]],
                        [2, 'damage_hit2', t['effect'][0][1]]]
                for h in range(3, count + 1):
                    rows += [[h, f'critical_hit{h}', t['multihit'][0][critical_column(h)]],
                             [h, f'damage_hit{h}', t['multihit'][0][damage_column(h)]]]
                self.assertEqual((use['sampled'], use['executed'], use['public_hitcount']), (count, count, count))
                self.assertEqual(use['rows'], rows)

    def test_substitute_case_on_the_proof_driver(self):
        base = {'draws.0.6': 0, 'draws.0.4': 15, 'draws.0.5': 15, 'effect.0.0': 15}
        sc = self.scenario('w05_real_doublekick', 'doublekick', [six(MACHAMP), six(ELECTABUZZ)],
                           ('move:doublekick', 'move:substitute'),
                           [dict(base, **{'phazing.0': 59, 'multihit.0.12': 0}),
                            dict(base, **{'phazing.0': 0, 'multihit.0.12': 59})])
        uses, tapes = self.play('doublekick', sc)
        for lane, raw in enumerate((0, 59)):
            with self.subTest(lane=lane):
                t, use = tapes[lane], uses[lane]
                rows = [[1, 'accuracy', t['draws'][0][6]], [1, 'critical', 15], [1, 'damage', 15],
                        [2, 'critical_hit2', 15], [2, 'damage_hit2', t['effect'][0][1]], [2, 'static_hit2', raw]]
                self.assertEqual((use['executed'], use['substitute_hits'], use['public_hitcount']), (2, [1], 2))
                self.assertEqual(use['rows'], rows)


if __name__ == '__main__':
    unittest.main()
