"""Two-engine proof of Reflect, Light Screen and Brick Break's removal of them (gpu_engine/side_screens.py).

Authored scenarios outside random battles, one per interaction with the holder placed where it must act, and seeded
random-legal play on the same teams, run through the training engine and the pinned simulator with the same semantic
chance tape (the effect probe's machinery, gpu_engine/effect_probe.py). After every request:

- STATE: the whole compared engine state equals the simulator's (effect_probe.compare_lane, which includes both sides'
  Reflect and Light Screen durations);
- B2 (``--b2``): the play-time public fold (v4_encoder over public_wire, with public_field's screen extension switched
  on) holds, in each owner's fold, the simulator's durations for both sides;
- DEVICE (``--device``): the device public path (transition.step_with_public) keeps the plain step's state bitwise and
  its carry (Trackers.side_screens) equals the simulator's durations.

What is compared is screen-specific, not complete battle-state equality: effect_probe.compare_lane without
transform=True (current stats, abilities, move identities and types are not compared generally), and weather, Wish,
Spikes, some counters and bench volatile state are not fully compared.

The interaction list (SCENARIOS, their rules, and DAMAGE_SITES) is authored by hand and audited in review, not derived
from the source. A rule is credited only when the simulator did it, read from the simulator's own protocol lines and
side-condition durations on a step whose comparison was exact (never from the configured tape), counting distinct hits
(one line of each |split| pair). A halved hit is credited from the simulator's own `|debug|Reflect weaken` / `Light
Screen weaken` line for that hit, and the reader's expectation must agree with it (a disagreement fails the run).
Each damage call that takes the screen factor has its own scenario and mutation (DAMAGE_SITES). The same-turn expiry
control passes only when both residual orders compare exactly and a reversal of the -sideend lines was observed.

Verdicts: PROVEN only for a full run (every scenario, every requested random lane) with every scenario PROVEN and every
random lane EXACT; FAILED on any mismatch or reader disagreement; HARNESS_GAP when a lane is not EXACT (UNRESOLVED,
SHOWDOWN_ERROR, ENGINE_INVALID_ACTION, ...); THIN when every lane is exact but a named rule was not exercised (its
precondition did not occur), as in the fail-closed mechanics harness; a selection or a scripted-only run is at best
DIAGNOSTIC_PASS. An empty or unknown selection is an error, and --device needs --b2 (the observation block is compared
between the two) and, to be PROVEN, at least one compared step with lanes in different actor order and one with lanes
doing different screen things.

``mutations`` runs each deliberate break of one rule (MUTATIONS) on a copy of the tree; each must make its named
scenario fail by comparison. Classes: DETECTED (the scenario ran and a comparison failed), ERRORED (the run raised),
BROKEN (the mutated tree did not import or the scenario did not run), SURVIVED.

    python -m gpu_engine.screens_proof run --team-pool POOL --showdown-root ROOT --node NODE --out OUT [--b2] [--device]
    python -m gpu_engine.screens_proof mutations --team-pool POOL --showdown-root ROOT --node NODE --out OUT
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np

from gpu_engine import effect_probe as ep

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = 'pokezero.screens_proof.v1'
SCREENS = ('reflect', 'lightscreen')
PROTOCOL_NAMES = {'reflect': 'reflect', 'lightscreen': 'lightscreen'}
SPECIAL_TYPES = {'fire', 'water', 'grass', 'ice', 'electric', 'dark', 'psychic', 'dragon'}
# Damage-callback moves never run the damage modifier chain.
FIXED_DAMAGE = {'seismictoss', 'nightshade', 'sonicboom', 'dragonrage', 'counter', 'mirrorcoat', 'superfang', 'endeavor',
                'psywave', 'bide'}


def mon(species, moves, level, ability, item='', **extra):
    return dict(species=species, moves=moves, level=level, ability=ability, item=item, **extra)


def bench(level=60):
    """Five filler members: present for the engine's six-slot state; the scripts never bring them in."""
    return [mon('Snorlax', ['splash', 'return'], level, 'Thick Fat'),
            mon('Skarmory', ['splash', 'drillpeck'], level, 'Keen Eye'),
            mon('Swampert', ['splash', 'surf'], level, 'Torrent'),
            mon('Jolteon', ['splash', 'thunderbolt'], level, 'Volt Absorb'),
            mon('Metagross', ['splash', 'earthquake'], level, 'Clear Body')]


BLISSEY = lambda moves: mon('Blissey', moves, 100, 'Natural Cure')
TAUROS = mon('Tauros', ['earthquake', 'surf', 'splash', 'return'], 45, 'Intimidate')
HITMONLEE = mon('Hitmonlee', ['brickbreak', 'earthquake', 'surf', 'splash'], 30, 'Limber')
# Hidden Power Fire (Gen 3 IVs: Atk, SpA and Spe even), a Special hit by its resolved type.
HP_TAUROS = mon('Tauros', ['hiddenpower', 'earthquake', 'splash', 'return'], 45, 'Intimidate',
                ivs=dict(atk=30, spa=30, spe=30))
CRIT_AXIS = dict(name='crit', field='draws.1.4', values=[0, 15])        # side 1's critical coordinate: 0 crits
ROLL_AXIS = dict(name='roll', field='draws.1.5', values=[0, 15])
CRIT2_AXIS = dict(name='crit2', field='effect.1.0', values=[0, 15])    # side 1's second-hit critical coordinate
MAROWAK = mon('Marowak', ['bonemerang', 'splash'], 34, 'Rock Head')

SCENARIOS = [
    dict(name='screens_core', rules=['set_reflect_0', 'set_lightscreen_0', 'countdown_reflect_4', 'countdown_reflect_3',
         'countdown_reflect_2', 'countdown_lightscreen_4', 'countdown_lightscreen_3', 'countdown_lightscreen_2',
         'expire_reflect', 'expire_lightscreen', 'fail_reflect', 'fail_lightscreen', 'halved_physical', 'halved_special',
         'crit_physical', 'crit_special', 'unhalved_physical_after_expiry', 'unhalved_special_after_expiry'],
         teams=[[BLISSEY(['reflect', 'lightscreen', 'splash', 'softboiled'])] + bench(),
                [TAUROS] + bench()],
         # Blissey moves first. Reflect starts on step 0 and ends at step 4's residual, Light Screen on 1 and 5; steps 2
         # and 3 repeat each while active (fails); steps 5 and 6 hit after each expiry.
         script=[['move 1', 'move 1'], ['move 2', 'move 1'], ['move 1', 'move 2'], ['move 2', 'move 1'],
                 ['move 3', 'move 2'], ['move 3', 'move 1'], ['move 3', 'move 2']],
         axes=[CRIT_AXIS, ROLL_AXIS]),
    dict(name='screens_cross_category', rules=['cross_special', 'cross_physical', 'cross_hiddenpower', 'halved_hiddenpower'],
         teams=[[BLISSEY(['reflect', 'lightscreen', 'splash', 'softboiled'])] + bench(), [HP_TAUROS] + bench()],
         # Reflect alone (steps 0-4): Hidden Power Fire, Special by its resolved type, passes it. Light Screen alone
         # (steps 5-7): Hidden Power halved, Return and Earthquake pass it.
         script=[['move 1', 'move 1'], ['move 3', 'move 1'], ['move 3', 'move 4'], ['move 3', 'move 3'],
                 ['move 3', 'move 3'], ['move 2', 'move 1'], ['move 3', 'move 4'], ['move 3', 'move 2']],
         axes=[ROLL_AXIS]),
    dict(name='screens_both_sides', rules=['set_reflect_0', 'set_reflect_1', 'set_lightscreen_0', 'set_lightscreen_1',
         'tie_reflect', 'tie_lightscreen'], tie_orders=(0, 1),
         teams=[[BLISSEY(['reflect', 'lightscreen', 'splash', 'softboiled'])] + bench(),
                [mon('Starmie', ['reflect', 'lightscreen', 'splash', 'surf'], 60, 'Natural Cure')] + bench()],
         script=[['move 1', 'move 1'], ['move 2', 'move 2']] + [['move 3', 'move 3']] * 5),
    dict(name='brickbreak_removal', rules=['bb_before_damage', 'unhalved_physical_after_removal'],
         teams=[[BLISSEY(['reflect', 'lightscreen', 'splash', 'softboiled'])] + bench(), [HITMONLEE] + bench()],
         script=[['move 1', 'move 4'], ['move 2', 'move 4'], ['move 3', 'move 1'], ['move 3', 'move 2'],
                 ['move 3', 'move 3']],
         axes=[CRIT_AXIS]),
    dict(name='brickbreak_substitute', rules=['bb_before_damage', 'bb_through_substitute'],
         teams=[[BLISSEY(['reflect', 'lightscreen', 'substitute', 'splash'])] + bench(), [HITMONLEE] + bench()],
         script=[['move 1', 'move 4'], ['move 2', 'move 4'], ['move 3', 'move 4'], ['move 4', 'move 1'],
                 ['move 4', 'move 2']]),
    dict(name='brickbreak_immune', rules=['bb_immune_kept', 'halved_special'],
         teams=[[mon('Gengar', ['reflect', 'lightscreen', 'splash', 'substitute'], 60, 'Levitate')] + bench(),
                [HITMONLEE] + bench()],
         script=[['move 1', 'move 4'], ['move 2', 'move 4'], ['move 3', 'move 1'], ['move 3', 'move 3']]),
    dict(name='brickbreak_protect', rules=['bb_protect_kept', 'halved_physical'],
         teams=[[BLISSEY(['reflect', 'lightscreen', 'protect', 'splash'])] + bench(), [HITMONLEE] + bench()],
         script=[['move 1', 'move 4'], ['move 2', 'move 4'], ['move 3', 'move 1'], ['move 4', 'move 2']]),
    dict(name='pursuit_light_screen', rules=['pursuit_halved'],
         teams=[[BLISSEY(['lightscreen', 'splash', 'reflect', 'softboiled'])] + bench(),
                [mon('Houndoom', ['pursuit', 'splash', 'flamethrower', 'return'], 30, 'Early Bird')] + bench()],
         script=[['move 1', 'move 2'], ['switch 2', 'move 1']]),
    # The ordinary second hit of a two-hit move (Bonemerang: its own critical and damage roll per hit, the second from
    # the appended effect stream). Four lanes: each hit critical or not, independently.
    dict(name='bonemerang_second_hit', rules=['halved_physical_hit1', 'crit_physical_hit1', 'halved_physical_hit2',
         'crit_physical_hit2'],
         teams=[[BLISSEY(['reflect', 'lightscreen', 'splash', 'substitute'])] + bench(),
                [MAROWAK] + bench()],
         script=[['move 1', 'move 2'], ['move 3', 'move 1']],
         axes=[CRIT_AXIS, CRIT2_AXIS]),
    # The second hit after Color Change retyped the target on hit 1 (transition.py's damage2_cc).
    dict(name='bonemerang_color_change', rules=['halved_physical_hit1', 'crit_physical_hit1',
         'halved_physical_hit2_colorchange', 'crit_physical_hit2_colorchange'],
         teams=[[mon('Kecleon', ['reflect', 'lightscreen', 'splash', 'substitute'], 100, 'Color Change')] + bench(),
                [MAROWAK] + bench()],
         script=[['move 1', 'move 2'], ['move 3', 'move 1']],
         axes=[CRIT_AXIS, CRIT2_AXIS]),
    # Brick Break misses (Hustle; the accuracy roll forced high on step 2): the screens stay; the next one lands.
    dict(name='brickbreak_miss', rules=['bb_miss_kept', 'bb_before_damage'],
         teams=[[BLISSEY(['reflect', 'lightscreen', 'splash', 'substitute'])] + bench(),
                [mon('Togetic', ['brickbreak', 'splash'], 35, 'Hustle')] + bench()],
         script=[['move 1', 'move 2'], ['move 2', 'move 2'], ['move 3', 'move 1'], ['move 3', 'move 1']],
         tape_steps={'2': {'draws.1.6': 99}}),
    # Both sides hold both screens; Brick Break removes only the target side's.
    dict(name='brickbreak_target_only', rules=['bb_target_only', 'bb_before_damage'],
         teams=[[BLISSEY(['reflect', 'lightscreen', 'splash', 'substitute'])] + bench(),
                [mon('Hitmonlee', ['reflect', 'lightscreen', 'brickbreak'], 35, 'Limber')] + bench()],
         script=[['move 1', 'move 1'], ['move 2', 'move 2'], ['move 3', 'move 3']]),
]
SCENARIO_NAMES = tuple(sc['name'] for sc in SCENARIOS)

# Every damage call that takes the screen factor (the diff's `screen=` arguments), one to one with the scenario that
# exercises it and the mutation that drops the factor there. tests/test_gpu_engine_screens_proof.py checks this list
# against the call sites in the source. The confusion self-hit (no opposing screen applies) takes no factor.
DAMAGE_SITES = (
    ('transition.py step_with_chance: the hit (damage = m.gen3_damage, 1st screen=screen)', 'screens_core',
     'main_hit_screen_dropped'),
    ('transition.py step_with_chance: the ordinary second hit (damage2, 2nd screen=screen)', 'bonemerang_second_hit',
     'second_hit_screen_dropped'),
    ('transition.py step_with_chance: the second hit after Color Change (damage2_cc, 3rd screen=screen)',
     'bonemerang_color_change', 'color_change_second_hit_screen_dropped'),
    ('pursuit.py: the pre-switch Pursuit hit (screen=screen)', 'pursuit_light_screen', 'pursuit_ignores_light_screen'),
)


def scenario_spec(sc):
    spec = dict(sc, move=sc['name'], schema=ep.SCENARIO_SCHEMA)
    spec.setdefault('format', ep.SLEEP_CLAUSE_FORMAT)
    spec.setdefault('seed', [1, 2, 3, 4])
    spec.setdefault('axes', [])
    return spec


# ------------------------------------------------------------------------------------------------ coverage (pure)

class Coverage:
    """Rules the simulator actually exercised, read from its protocol lines and side-condition durations."""

    def __init__(self, metadata):
        moves = metadata['moves']
        self.category = {row['id']: row['category'] for row in moves[1:] if row}
        self.power = {row['id']: row.get('base_power', 0) for row in moves[1:] if row}
        self.counts = Counter()

    @staticmethod
    def _side(ident):
        return int(ident.strip()[1]) - 1

    @staticmethod
    def new_fold():
        return dict(turns=[[0, 0], [0, 0]], expired=[[False, False], [False, False]], removed=[[False, False], [False, False]])

    def step(self, lines, before, after, lane):
        """One exact step: lines, the simulator snapshots before and after, and the lane's running public fold (new_fold;
        updated in place). Returns the counters this step added.

        Hits are distinct: a |split| line is followed by the secret and the public copy of one line, and only the first
        is read. A halved hit is credited from the simulator's own `|debug|Reflect weaken` / `Light Screen weaken` line
        for that hit (its ModifyDamagePhase1 handler), and the reader's expectation (matching screen up, no critical hit)
        must agree with it: a disagreement is counted as `weaken_disagreement`, which fails the scenario."""
        fold = lane['turns']
        added = Counter()
        block = None            # the current move: dict(user, target, move, crit, ...)
        expired = Counter()

        def close():
            nonlocal block
            if block and block['move'] == 'brickbreak' and any(block['screens_before']):
                if block['removed'] and block['hit_after_removal']:
                    added['bb_before_damage'] += 1
                    if block['substitute']:added['bb_through_substitute'] += 1
                    if any(block['own_before']) and fold[block['user']] == block['own_before']:added['bb_target_only'] += 1
                elif not block['removed'] and block['immune']:added['bb_immune_kept'] += 1
                elif not block['removed'] and block['protected']:added['bb_protect_kept'] += 1
                elif not block['removed'] and block['missed']:added['bb_miss_kept'] += 1
            block = None

        skip = set()
        for k, line in enumerate(lines):
            if k in skip:continue
            parts = line.split('|')
            kind = parts[1] if len(parts) > 1 else ''
            if kind == 'split':
                skip.add(k + 2);continue          # read the secret copy (k + 1), not the public one (k + 2)
            if line == '|' or kind in ('turn', 'upkeep'):
                close();continue
            if kind == 'move' and len(parts) >= 4:
                close()
                move = ep_id(parts[3])
                user = self._side(parts[2])
                block = dict(user=user, target=1 - user, move=move, crit=False, removed=False, hit_after_removal=False,
                             substitute=False, immune=False, protected=False, missed=False, weaken=None, hits=0,
                             color_changed=False, screens_before=list(fold[1 - user]), own_before=list(fold[user]))
                continue
            if kind in ('-sidestart', '-sideend') and len(parts) >= 4:
                name = ep_id(parts[3].split(':', 1)[-1])
                if name not in SCREENS:continue
                side, column = self._side(parts[2]), SCREENS.index(name)
                if kind == '-sidestart':
                    fold[side][column] = 5;added[f'set_{name}_{side}'] += 1
                else:
                    fold[side][column] = 0
                    if block is None:
                        added[f'expire_{name}'] += 1;expired[name] += 1;lane['expired'][side][column] = True
                    elif block['move'] == 'brickbreak' and side == block['target']:
                        block['removed'] = True;lane['removed'][side][column] = True
                continue
            if block is None:continue
            if kind == 'debug' and len(parts) >= 3 and parts[2] in ('Reflect weaken', 'Light Screen weaken'):
                block['weaken'] = 'reflect' if parts[2].startswith('Reflect') else 'lightscreen'
            elif kind == '-fail' and block['move'] in SCREENS:
                if block['own_before'][SCREENS.index(block['move'])] > 0:added[f'fail_{block["move"]}'] += 1
            elif kind == '-crit':
                block['crit'] = True
            elif kind == '-immune':
                block['immune'] = True
            elif kind == '-miss':
                block['missed'] = True
            elif kind == '-start' and 'typechange' in line and 'Color Change' in line and len(parts) >= 3 \
                    and self._side(parts[2]) == block['target']:
                block['color_changed'] = True
            elif kind == '-activate' and len(parts) >= 4 and 'Protect' in parts[3]:
                block['protected'] = True
            elif kind == '-activate' and len(parts) >= 4 and 'Substitute' in parts[3] and '[damage]' in line:
                block['substitute'] = True
                self._hit(block, after, lane, added)
            elif kind == '-damage' and '[from]' not in line and len(parts) >= 3 and self._side(parts[2]) == block['target']:
                self._hit(block, after, lane, added)
        close()
        for name in SCREENS:
            if expired[name] == 2:added[f'tie_{name}'] += 1
        # Countdowns from the simulator's own durations (after a start the first residual already ran: 0 -> 4).
        for side in range(2):
            for name in SCREENS:
                old = before['sides'][side]['side_conditions'][name]
                new = after['sides'][side]['side_conditions'][name]
                if old > 1 and new == old - 1:added[f'countdown_{name}_{old}'] += 1
        self.counts.update(added)
        return added

    def _hit(self, block, after, lane, added):
        """One distinct hit of the current move on its target."""
        move, fold = block['move'], lane['turns']
        block['hits'] += 1
        crit, weaken = block['crit'], block['weaken']
        block['crit'] = False;block['weaken'] = None        # each hit rolls its own critical and runs its own damage
        if block['move'] == 'brickbreak':
            if weaken:added['weaken_disagreement'] += 1      # its own hit is never halved by the screens it removes
            if block['removed']:block['hit_after_removal'] = True
            return
        category = self.category.get(move)
        if move == 'hiddenpower':
            mons = after['sides'][block['user']]['mons'];active = after['sides'][block['user']]['active']
            hp_type = mons[active]['transform']['hp_type'] if active is not None else ''
            category = 'Special' if hp_type in SPECIAL_TYPES else 'Physical'
        # Fixed and level damage skip the damage formula (no screen); a variable-power move (Return, Frustration, ...)
        # has no static base power but is an ordinary hit of its category.
        if move in FIXED_DAMAGE or category not in ('Physical', 'Special'):
            if weaken:added['weaken_disagreement'] += 1
            return
        lower = category.lower()
        column = 0 if category == 'Physical' else 1
        mine = fold[block['target']][column]
        other = fold[block['target']][1 - column]
        expected = SCREENS[column] if mine and not crit else None
        if weaken != expected:
            added['weaken_disagreement'] += 1
            return
        n = block['hits']
        suffix = f'_hit{n}' + ('_colorchange' if n > 1 and block['color_changed'] else '')
        if mine:
            if crit:
                added[f'crit_{lower}'] += 1;added[f'crit_{lower}{suffix}'] += 1
            else:
                added[f'halved_{lower}'] += 1;added[f'halved_{lower}{suffix}'] += 1
                if move == 'hiddenpower':added['halved_hiddenpower'] += 1
                if move == 'pursuit':added['pursuit_halved'] += 1
        else:
            if other:
                added[f'cross_{lower}'] += 1
                if move == 'hiddenpower':added['cross_hiddenpower'] += 1
            if lane['removed'][block['target']][column]:added[f'unhalved_{lower}_after_removal'] += 1
            if lane['expired'][block['target']][column]:added[f'unhalved_{lower}_after_expiry'] += 1


def ep_id(text):
    return ''.join(c for c in text.lower() if c.isalnum())


# ------------------------------------------------------------------------------------------------ the runs

def random_tape(rng):
    tape = dict(draws=[[rng.randrange(b) for b in ep.DRAW_BOUNDS] for _ in range(2)],
                secondary=[rng.randrange(100) for _ in range(2)], sleep_talk=[rng.randrange(60) for _ in range(2)],
                effect=[[rng.randrange(b) for b in ep.EFFECT_BOUNDS] for _ in range(2)],
                phazing=[rng.randrange(60) for _ in range(2)], shed_skin=[rng.randrange(100) for _ in range(2)])
    aux = dict(entry_ties=[rng.randrange(2) for _ in range(2)], initial_tie=rng.randrange(2))
    return tape, aux


def choice_text(action, active):
    if action < 4:return f'move {action + 1}'
    target = action - 4
    target += 1 if target >= active else 0
    return f'switch {target + 1}'


def policy(rng, mask_row, moves_row):
    legal = [a for a in range(9) if mask_row[a]]
    if not legal:return None
    preferred = [a for a in legal if a < 4 and moves_row[a] in ('reflect', 'lightscreen', 'brickbreak')]
    if preferred and rng.random() < 0.5:return rng.choice(preferred)
    moves = [a for a in legal if a < 4]
    if moves and rng.random() < 0.85:return rng.choice(moves)
    return rng.choice(legal)


class Run:
    def __init__(self, args, metadata, catalog=None):
        self.args, self.metadata = args, metadata
        self.engine = ep.Engine(metadata, args.lanes)
        self.showdown = ep.Showdown(args.node, args.showdown_root)
        self.public = bool(args.b2 or args.device)
        self.b2 = None
        if args.b2:
            from gpu_engine import effect_probe_device as dev
            self.b2 = dev.B2Batch(catalog, 2 * args.lanes)
        if args.device:
            from gpu_engine import engine_device_observation
            belief = engine_device_observation.compile_tables(metadata, catalog=catalog).belief
            self.engine.enable_device(belief, eager=bool(getattr(args, 'device_eager', False)))
        self.coverage = Coverage(metadata)
        # Device steps on which the compared lanes did not all move in the same side order (the first |move| line's
        # side differs between lanes). A device proof needs at least one: the public carry is written per lane while
        # the step orders its actors per lane, and lanes that all move alike cannot show a lane mix-up.
        self.mixed_order_steps = 0
        # Device steps on which the compared lanes' screen events (-sidestart/-sideend lines) differ. The carry bug the
        # device leg found mixed lanes exactly when lanes did different screen things in one step.
        self.mixed_screen_steps = 0

    def close(self):
        self.showdown.close()

    def play(self, spec, cases, *, scripted, tie_order=0, steps=None, seed=0):
        """Play `cases` lanes; scripted takes the spec's script, else seeded random-legal choices. Returns lane records."""
        eng, sd, vocab = self.engine, self.showdown, self.metadata['vocabulary']
        prepared = sd.ask(cmd='prepare', teams=spec['teams'])
        eng.explicit_genders = prepared.get('genders')
        if prepared['vocabulary'] != vocab:raise ValueError('probe vocabulary differs from the pool metadata')
        lanes = eng.lanes
        rngs = [random.Random(f'{spec["name"]}:{seed}:{i}') for i in range(len(cases))]
        if scripted:
            initial_ties = [ep.step_inputs(spec, case, 0)[1]['initial_tie'] for case in cases]
        else:
            initial_ties = [random_tape(random.Random(f'{spec["name"]}:{seed}:{i}:init'))[1]['initial_tie'] for i in range(len(cases))]
        started = sd.ask(cmd='start', format=spec['format'], seed=spec['seed'], cases=len(cases), sets=prepared['sets'],
                         initial_ties=initial_ties, device=self.public)
        lane_ties = initial_ties + [initial_ties[0]] * (lanes - len(cases))
        state = eng.start(prepared['rows'], initial_ties=lane_ties)
        arrays, mask = eng.views(state)
        pstate = trackers = None
        if self.args.device:
            pstate, trackers = eng.start_public(prepared['rows'], initial_ties=lane_ties)
        if self.b2 is not None:
            self.b2.reset([0, 1] * lanes)
            self.b2.feed([lines for i in range(len(cases)) for lines in started['channels'][i]] + [None] * (2 * (lanes - len(cases))))
        records = []
        initial_random = [e for e in started['audit'] if e['kind'] in ('INITIAL_RANDOM', 'UNRESOLVED')]
        for i, case in enumerate(cases):
            diffs = ep.compare_lane(ep.lane_view(arrays, i), started['snapshots'][i], vocab, mask=mask[i],
                                    destiny_bond=eng.destiny_bond)
            rec = dict(case_id=case['case_id'], status=None, live=True, ended=False, steps=0, diffs=None, coverage=Counter(),
                       snapshot=started['snapshots'][i], fold=Coverage.new_fold(), last=None, b2_steps=0, device_steps=0,
                       public_diffs=None, log=[], inert=Counter())
            if initial_random:rec.update(status='UNRESOLVED_INITIAL_CHANCE', live=False, unresolved=initial_random[:3])
            elif diffs:rec.update(status='INITIAL_MISMATCH', live=False, diffs=dict(step='initial', diffs=diffs))
            records.append(rec)
        total = len(spec['script']) if scripted else steps
        for step in range(total):
            if not any(r['live'] for r in records):break
            pending = np.asarray(state.pending_residual);active = np.asarray(state.active)
            tapes, auxes, actions, choices = [], [], [], []
            for i, rec in enumerate(records):
                if scripted:
                    body, aux = ep.step_inputs(spec, cases[i], step)
                else:
                    body, aux = random_tape(rngs[i])
                if pending[i] and rec['last'] is not None:
                    body, aux = rec['last'][0], dict(rec['last'][1], entry_ties=aux['entry_ties'])
                else:
                    rec['last'] = (body, aux)
                tapes.append(dict(schema=ep.TAPE_SCHEMA, nonce=f"{spec['name']}:{seed}:{i}:{step}", **body,
                                  entry_ties=list(aux['entry_ties']), resuming=bool(pending[i]), screen_tie_order=tie_order))
                auxes.append(aux)
                if scripted:
                    script = spec['script'][step]
                    actions.append([ep.engine_action(script[s], int(active[i, s])) for s in range(2)])
                    choices.append(list(script))
                else:
                    row, text = [], []
                    for s in range(2):
                        names = [ep._name(vocab, 'moves', x) for x in arrays['moves'][i, s, int(active[i, s])]]
                        a = policy(rngs[i], mask[i][s], names) if rec['live'] else None
                        row.append(0 if a is None else a);text.append('' if a is None else choice_text(a, int(active[i, s])))
                    actions.append(row);choices.append(text)
            for _ in range(len(cases), lanes):
                tapes.append(tapes[0]);auxes.append(auxes[0]);actions.append(actions[0])
            bad = [i for i, row in enumerate(actions[:len(cases)]) if min(row) < 0]
            for i in bad:
                if records[i]['live']:records[i].update(status='SCRIPT_INVALID_FOR_ENGINE', live=False)
            actions = [[max(0, a) for a in row] for row in actions]
            live = [r['live'] for r in records]
            reply = sd.ask(cmd='step', tapes=tapes[:len(cases)], choices=choices[:len(cases)], live=live)
            result = eng.advance(state, actions, tapes, auxes);state = result.state
            arrays, mask = eng.views(state);invalid = np.asarray(result.invalid_actions)
            if self.args.device:
                public = eng.advance_public(pstate, trackers, actions, tapes, auxes)
                pstate, trackers = public.step.state, public.trackers
                from gpu_engine import effect_probe_device as dev
                device_equal = dev.trees_equal(result.state, pstate)
                carry = np.asarray(trackers.side_screens)
            if self.b2 is not None:
                self.b2.feed([lines for i in range(len(cases)) for lines in (reply['results'][i]['channels'] if live[i] else [None, None])]
                             + [None] * (2 * (lanes - len(cases))))
                b2_turns = np.asarray(self.b2.host().context.field.screen_turns)
            first_movers, screen_events = set(), set()
            for i, rec in enumerate(records):
                if not live[i]:continue
                r = reply['results'][i];rec['steps'] += 1
                unresolved = [e for e in r['audit'] if e['kind'] == 'UNRESOLVED']
                for e in r['audit']:
                    if e['kind'].startswith('INERT'):rec['inert'][e['kind']] += 1
                if unresolved:
                    rec.update(status='UNRESOLVED', live=False, unresolved=unresolved[:3]);continue
                if r['error']:
                    rec.update(status='SHOWDOWN_ERROR', live=False, error=r['error'][:500]);continue
                if invalid[i]:
                    rec.update(status='ENGINE_INVALID_ACTION', live=False);continue
                diffs = ep.compare_lane(ep.lane_view(arrays, i), r['snapshot'], vocab, mask=mask[i], destiny_bond=eng.destiny_bond)
                want = [[r['snapshot']['sides'][s]['side_conditions'][n] for n in SCREENS] for s in range(2)]
                public = []
                if self.b2 is not None:
                    for owner in range(2):
                        q = 2 * i + owner
                        if self.b2.refused[q] is not None:
                            public.append(dict(field=f'b2:{owner}:refused', b2=self.b2.refused[q], showdown=want))
                        elif b2_turns[q].tolist() != want:
                            public.append(dict(field=f'b2:{owner}:screen_turns', b2=b2_turns[q].tolist(), showdown=want))
                    rec['b2_steps'] += 1
                if self.args.device and self.b2 is not None:
                    # The switched-off observation block (observation_ext_screens) read from either source is one value.
                    from gpu_engine import observation_ext_screens as block
                    for owner in range(2):
                        if self.b2.refused[2 * i + owner] is None:
                            a = block.checked(block._block(np.asarray(b2_turns[2 * i + owner])[None], np.asarray([owner]))).values
                            b = block.checked(block._block(np.asarray(carry[i])[None], np.asarray([owner]))).values
                            if not np.array_equal(np.asarray(a), np.asarray(b)):
                                public.append(dict(field=f'block:{owner}', b2=np.asarray(a).tolist(), device=np.asarray(b).tolist()))
                if self.args.device:
                    if not device_equal:public.append(dict(field='device:state_equal', device=False))
                    if carry[i].tolist() != want:public.append(dict(field='device:side_screens', device=carry[i].tolist(), showdown=want))
                    rec['device_steps'] += 1
                rec['log'].append(dict(step=step, choices=choices[i], lines=r['lines']))
                if diffs or public:
                    rec.update(status='MISMATCH', live=False, diffs=dict(step=step, diffs=diffs, public=public,
                                                                          lines=r['lines'][-60:]))
                    continue
                rec['coverage'].update(self.coverage.step(r['lines'], rec['snapshot'], r['snapshot'], rec['fold']))
                mover = next((line.split('|')[2].strip()[:2] for line in r['lines'] if line.startswith('|move|')), None)
                if mover:first_movers.add(mover)
                screen_events.add(tuple(l for l in r['lines'] if l.startswith(('|-sidestart|', '|-sideend|'))))
                rec['snapshot'] = r['snapshot']
                if r['snapshot']['ended'] or bool(arrays['done'][i]):rec.update(live=False, ended=True)
            if self.args.device and len(first_movers) > 1:self.mixed_order_steps += 1
            if self.args.device and len(screen_events) > 1:self.mixed_screen_steps += 1
        for rec in records:
            if rec['status'] is None:rec['status'] = 'EXACT'
            rec['final'] = {k: v for k, v in rec['snapshot'].items() if k != 'log_tail'}
            for key in ('live', 'last', 'snapshot', 'fold'):rec.pop(key)
        return records


def scenario_verdict(spec, records):
    exact = [r for r in records if r['status'] == 'EXACT']
    counts = Counter()
    for r in exact:counts.update(r['coverage'])
    statuses = Counter(r['status'] for r in records)
    missing = [rule for rule in spec['rules'] if counts[rule] < 1]
    mismatched = statuses.get('MISMATCH', 0) + statuses.get('INITIAL_MISMATCH', 0)
    if mismatched or counts['weaken_disagreement']:verdict = 'FAILED'
    elif statuses.get('EXACT', 0) != len(records):verdict = 'HARNESS_GAP'
    elif missing:verdict = 'THIN'
    else:verdict = 'PROVEN'
    return dict(verdict=verdict, statuses=dict(statuses), counts=dict(counts), missing=missing)


def tie_ok(rows):
    """The expiry-order control passes only when both orders compared exactly with equal final snapshots and equal lines
    as multisets, AND a reversal was actually observed: in some lane the two orders' lines differ, and only in the order
    of -sideend lines (a disabled tie-order switch would give identical lines and fail here)."""
    if not rows:return False
    same = all(x['lines_equal_as_multiset'] and x['final_snapshot_equal'] and x['statuses'] == ['EXACT', 'EXACT']
               for x in rows)
    reversed_ = any(not x['lines_equal_in_order'] and x['differing']
                    and all(a.startswith('|-sideend|') and b.startswith('|-sideend|') for a, b in x['differing'])
                    for x in rows)
    return same and reversed_


def _random_leg_complete(v):
    """One scenario's random leg compared what it claims (pure): every requested lane ran and is EXACT, the step budget is
    positive, every lane compared at least one transition, and a lane that stopped short of the budget is accounted as a
    finished battle (ended_early). A summary without these counts is incomplete."""
    lane_steps, budget = v.get('lane_steps'), v.get('budget')
    if type(budget) is not int or budget < 1 or type(lane_steps) is not list or len(lane_steps) != v['requested']:return False
    if v['lanes'] != v['requested'] or v['statuses'] != {'EXACT': v['requested']}:return False
    if any(type(n) is not int or n < 1 or n > budget for n in lane_steps):return False
    return sum(1 for n in lane_steps if n < budget) == v.get('ended_early')


def overall(summary, *, full, device):
    """The run's verdict from its scenario and random results (pure; tests/test_gpu_engine_screens_proof.py).

    PROVEN only for a full run (every scenario, every requested random lane) in which every scenario is PROVEN, every
    requested random lane is EXACT with no reader disagreement, and, for a device run, at least one compared step had
    lanes in different actor order and one had lanes with different screen events. A mismatch or a reader disagreement
    anywhere is FAILED; any other non-EXACT lane (scripted or random, including a random lane not run, a non-positive step
    budget, a random lane with no compared transition, or one that stopped early without a finished battle), or a device run
    without the varied-lane steps, is HARNESS_GAP; every lane exact but a named rule not exercised is THIN. A partial
    run (a selection, or scripted only) is at best DIAGNOSTIC_PASS, never PROVEN."""
    scenarios, random_ = summary['scenarios'], summary['random']
    if not scenarios:return 'ERROR_EMPTY_SELECTION'
    random_failed = any(v['statuses'].get('MISMATCH', 0) or v['statuses'].get('INITIAL_MISMATCH', 0)
                        or v['counts'].get('weaken_disagreement', 0) for v in random_.values())
    if random_failed or any(s['verdict'] == 'FAILED' for s in scenarios.values()):return 'FAILED'
    random_complete = all(_random_leg_complete(v) for v in random_.values())
    order_ok = not device or (summary.get('device_mixed_order_steps', 0) >= 1 and summary.get('device_mixed_screen_steps', 0) >= 1)
    if any(s['verdict'] == 'HARNESS_GAP' for s in scenarios.values()) or not random_complete or not order_ok:
        return 'HARNESS_GAP'
    if any(s['verdict'] != 'PROVEN' for s in scenarios.values()):return 'THIN'
    return 'PROVEN' if full else 'DIAGNOSTIC_PASS'


def tie_check(by_order):
    """Both residual orders of the same-turn expiry: equal final snapshots, equal lines as multisets, and the order."""
    a, b = by_order[0], by_order[1]
    out = []
    # |t:| lines carry the wall clock; every other line is compared.
    lines = lambda r:[l for e in r['log'] for l in e['lines'] if not l.startswith('|t:|')]
    for ra, rb in zip(a, b):
        la, lb = lines(ra), lines(rb)
        out.append(dict(case_id=ra['case_id'], statuses=[ra['status'], rb['status']],
                        final_snapshot_equal=ra.get('final') == rb.get('final'),
                        lines_equal_as_multiset=Counter(la) == Counter(lb), lines_equal_in_order=la == lb,
                        differing=[(x, y) for x, y in zip(la, lb) if x != y][:8],
                        tie_audits=[dict(ra['inert']), dict(rb['inert'])]))
    return out


def check_args(args):
    """Refuse a run whose verdict could not mean what it says."""
    if args.only is not None:
        unknown = sorted(set(args.only) - set(SCENARIO_NAMES))
        if not args.only or unknown:
            raise SystemExit(f'screens_proof: empty or unknown --only selection {unknown or args.only}; known: {", ".join(SCENARIO_NAMES)}')
    if args.device and not args.b2:
        raise SystemExit('screens_proof: --device needs --b2 (the observation block is compared between B2 and the device)')
    if not args.scripted_only and args.random_lanes > args.lanes:
        raise SystemExit('screens_proof: --random-lanes may not exceed --lanes (every requested random lane must run)')
    if not args.scripted_only and args.random_lanes > 0 and args.random_steps < 1:
        raise SystemExit('screens_proof: --random-steps must be positive when random lanes are requested (a zero-step random '
                         'leg compares no transition)')
    return args.only is None and not args.scripted_only and args.random_lanes > 0


def run(args):
    full = check_args(args)
    metadata, pool_sha = ep.load_pool(args.team_pool, None)
    specs = [scenario_spec(sc) for sc in SCENARIOS if args.only is None or sc['name'] in args.only]
    catalog = None
    if args.b2 or args.device:
        from gpu_engine import effect_probe_device as dev
        sd = ep.Showdown(args.node, args.showdown_root)
        try:sets = [sd.ask(cmd='prepare', teams=spec['teams'])['sets'] for spec in specs]
        finally:sd.close()
        catalog = dev.compile_b2(sets, args.showdown_root, field_screens=True)
    out = Path(args.out);out.mkdir(parents=True, exist_ok=False)
    r = Run(args, metadata, catalog)
    summary = dict(schema=SCHEMA, pool_sha256=pool_sha, b2=bool(args.b2), device=bool(args.device), scenarios={},
                   random={}, source_commit=_git_head())
    t0 = time.time()
    try:
        for spec in specs:
            t = time.time()
            cases = ep.enumerate_cases(spec)
            by_order = {}
            for order in spec.get('tie_orders', (0,)):
                by_order[order] = r.play(spec, cases, scripted=True, tie_order=order)
            records = [rec for order in sorted(by_order) for rec in by_order[order]]
            result = scenario_verdict(spec, records)
            if 1 in by_order:
                result['tie_orders'] = tie_check(by_order)
                result['tie_reversal_observed'] = tie_ok(result['tie_orders'])
                if not result['tie_reversal_observed']:
                    result['verdict'] = 'FAILED'
            result.update(seconds=round(time.time() - t, 1), lanes=len(records), rules=spec['rules'])
            summary['scenarios'][spec['name']] = result
            (out / f"{spec['name']}.json").write_text(json.dumps(dict(result, records=records), indent=1, default=str))
            print(json.dumps(dict(scenario=spec['name'], verdict=result['verdict'], statuses=result['statuses'],
                                  missing=result['missing'], seconds=result['seconds'],
                                  first_problem=next(({k: r.get(k) for k in ('case_id', 'status', 'unresolved', 'diffs', 'error')}
                                                      for r in records if r['status'] != 'EXACT'), None)), default=str)[:4000], flush=True)
            if args.random_lanes and not args.scripted_only:
                t = time.time()
                cases = [dict(case_id=f'random{i}', assignment={}) for i in range(args.random_lanes)]
                recs = r.play(spec, cases, scripted=False, steps=args.random_steps, seed=args.seed)
                statuses = Counter(x['status'] for x in recs);counts = Counter()
                for x in recs:counts.update(x['coverage'])
                summary['random'][spec['name']] = dict(statuses=dict(statuses), counts=dict(counts),
                    requested=args.random_lanes, lanes=len(recs), budget=args.random_steps,
                    lane_steps=[x['steps'] for x in recs],
                    ended_early=sum(1 for x in recs if x['ended'] and x['steps'] < args.random_steps),
                    steps=sum(x['steps'] for x in recs), seconds=round(time.time() - t, 1),
                    first_mismatch=next((x['diffs'] for x in recs if x['status'] == 'MISMATCH'), None))
                (out / f"random_{spec['name']}.json").write_text(json.dumps(dict(summary['random'][spec['name']],
                    records=[{k: v for k, v in x.items() if k != 'log'} for x in recs]), indent=1, default=str))
                print(json.dumps(dict(random=spec['name'], statuses=dict(statuses), seconds=summary['random'][spec['name']]['seconds'])), flush=True)
    finally:
        r.close()
    totals = Counter()
    for s in summary['scenarios'].values():totals.update(s['counts'])
    summary['coverage_totals'] = dict(totals)
    random_mismatch = sum(v['statuses'].get('MISMATCH', 0) + v['statuses'].get('INITIAL_MISMATCH', 0) for v in summary['random'].values())
    summary['random_mismatches'] = random_mismatch
    summary['device_mixed_order_steps'] = r.mixed_order_steps
    summary['device_mixed_screen_steps'] = r.mixed_screen_steps
    summary['full_run'] = full
    summary['verdict'] = overall(summary, full=full, device=bool(args.device))
    summary['seconds'] = round(time.time() - t0, 1)
    (out / 'summary.json').write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps(dict(verdict=summary['verdict'], seconds=summary['seconds'])), flush=True)
    return 0 if summary['verdict'] in ('PROVEN', 'DIAGNOSTIC_PASS') else 1


# ------------------------------------------------------------------------------------------------ mutations

# name: (file, exact original text, replacement, the scenario that must fail[, (occurrence, total occurrences)])
_SITE = 'phase1_num=phase1_num,phase1_den=phase1_den,screen=screen,'
_SITE_OFF = 'phase1_num=phase1_num,phase1_den=phase1_den,screen=False,'
MUTATIONS = {
    # one per damage call site (DAMAGE_SITES): the screen factor dropped at that call only
    'main_hit_screen_dropped': ('gpu_engine/transition.py', _SITE, _SITE_OFF, 'screens_core', (0, 3)),
    'second_hit_screen_dropped': ('gpu_engine/transition.py', _SITE, _SITE_OFF, 'bonemerang_second_hit', (1, 3)),
    'color_change_second_hit_screen_dropped': ('gpu_engine/transition.py', _SITE, _SITE_OFF, 'bonemerang_color_change',
                                               (2, 3)),
    'brick_break_removes_on_miss': ('gpu_engine/transition.py', 'move,acts & hit & ~immune,rows)', 'move,acts & ~immune,rows)',
                                    'brickbreak_miss'),
    'brick_break_removes_both_sides': ('gpu_engine/side_screens.py',
        'reflect_turns=state.reflect_turns.at[rows, foe].set(jnp.where(shatter, 0, reflect)),',
        'reflect_turns=jnp.where(shatter[:, None], 0, state.reflect_turns),', 'brickbreak_target_only'),
    'crit_bypass_removed': ('gpu_engine/mechanics.py', 'screen_active = screen & ~jnp.asarray(critical)',
                            'screen_active = jnp.asarray(screen)', 'screens_core'),
    'wrong_category': ('gpu_engine/side_screens.py', 'return jnp.where(physical, reflect, light)',
                       'return jnp.where(physical, light, reflect)', 'screens_core'),
    'countdown_skipped': ('gpu_engine/side_screens.py', 'out.append((jnp.where(tick, counter - 1, counter), tick & (counter == 1)))',
                          'out.append((counter, tick & (counter == 1)))', 'screens_core'),
    'duration_four': ('gpu_engine/side_screens.py', 'DURATION = 5', 'DURATION = 4', 'screens_core'),
    'reuse_restarts': ('gpu_engine/side_screens.py',
                       'start_reflect, start_light = wants_reflect & (reflect == 0), wants_light & (light == 0)',
                       'start_reflect, start_light = wants_reflect, wants_light', 'screens_core'),
    'brick_break_removal_removed': ('gpu_engine/side_screens.py', 'shatter = landed & table.brick_break[move]',
                                    'shatter = landed & False', 'brickbreak_removal'),
    'immunity_after_removal': ('gpu_engine/transition.py', 'move,acts & hit & ~immune,rows)', 'move,acts & hit,rows)',
                               'brickbreak_immune'),
    'brick_break_own_hit_halved': ('gpu_engine/transition.py',
                                   'screen = screens_rules.halves(work,foe,physical,rows) & ~table.screens.brick_break[move]',
                                   'screen = screens_rules.halves(work,foe,physical,rows)', 'brickbreak_removal'),
    'pursuit_ignores_light_screen': ('gpu_engine/pursuit.py', 'screen = state.light_screen_turns[rows,foe] > 0',
                                     'screen = jnp.zeros_like(used)', 'pursuit_light_screen'),
    'b2_upkeep_ignored': ('gpu_engine/public_field.py', 'tick=(use&(operation==SCREEN_UPKEEP))[:,None,None]&(turns>0)',
                          'tick=jnp.zeros_like(turns,bool)', 'screens_core'),
}


def mutations(args):
    names = list(MUTATIONS) if args.only is None else args.only
    unknown = sorted(set(names) - set(MUTATIONS))
    if not names or unknown:
        raise SystemExit(f'screens_proof: empty or unknown mutation selection {unknown or names}')
    out = Path(args.out);out.mkdir(parents=True, exist_ok=False)
    rows = []
    for name in names:
        path, old, new, scenario, *where = MUTATIONS[name]
        occurrence, total = where[0] if where else (0, 1)
        t = time.time()
        with tempfile.TemporaryDirectory(prefix='mut-') as tmp:
            tree = Path(tmp) / 'tree'
            shutil.copytree(ROOT / 'gpu_engine', tree / 'gpu_engine', ignore=shutil.ignore_patterns('__pycache__'))
            os.symlink(ROOT / 'src', tree / 'src')
            text = (tree / path).read_text()
            if text.count(old) != total:
                rows.append(dict(mutation=name, cls='BROKEN', reason=f'original text found {text.count(old)} times, expected {total}'))
                continue
            at = -1
            for _ in range(occurrence + 1):at = text.index(old, at + 1)
            (tree / path).write_text(text[:at] + new + text[at + len(old):])
            result_dir = out / name
            cmd = [sys.executable, '-m', 'gpu_engine.screens_proof', 'run', '--team-pool', args.team_pool,
                   '--showdown-root', args.showdown_root, '--node', args.node, '--out', str(result_dir),
                   '--lanes', str(args.lanes), '--scripted-only', '--only', scenario] + (['--b2'] if args.b2 else [])
            env = dict(os.environ, PYTHONPATH=f'{tree}:{tree / "src"}')
            proc = subprocess.run(cmd, cwd=tree, env=env, capture_output=True, text=True, timeout=args.timeout)
            (out / f'{name}.log').write_text(proc.stdout[-20000:] + '\n--- stderr ---\n' + proc.stderr[-20000:])
            record = result_dir / f'{scenario}.json'
            if not record.exists():
                cls = 'ERRORED' if (result_dir / 'summary.json').exists() or 'Traceback' in proc.stderr and result_dir.exists() else 'BROKEN'
                if 'SyntaxError' in proc.stderr or 'ImportError' in proc.stderr or 'ModuleNotFoundError' in proc.stderr:cls = 'BROKEN'
                rows.append(dict(mutation=name, cls=cls, scenario=scenario, exit=proc.returncode, stderr=proc.stderr[-800:]))
            else:
                res = json.loads(record.read_text())
                mismatch = res['statuses'].get('MISMATCH', 0) + res['statuses'].get('INITIAL_MISMATCH', 0)
                errored = any(r.get('status') == 'SHOWDOWN_ERROR' for r in res['records'])
                cls = 'DETECTED' if mismatch else 'ERRORED' if errored else 'SURVIVED'
                first = next((r['diffs'] for r in res['records'] if r['status'] in ('MISMATCH', 'INITIAL_MISMATCH')), None)
                fields = sorted({d['field'].rsplit(':', 1)[-1] for d in (first or {}).get('diffs', [])}
                                | {d['field'] for d in (first or {}).get('public', [])})
                rows.append(dict(mutation=name, cls=cls, scenario=scenario, verdict=res['verdict'], statuses=res['statuses'],
                                 first_step=(first or {}).get('step'), fields=fields))
        rows[-1]['seconds'] = round(time.time() - t, 1)
        print(json.dumps(rows[-1]), flush=True)
    table = dict(rows=rows, classes=dict(Counter(r['cls'] for r in rows)))
    (out / 'mutations.json').write_text(json.dumps(table, indent=1))
    print(json.dumps(table['classes']), flush=True)
    return 0 if all(r['cls'] == 'DETECTED' for r in rows) else 1


def _git_head():
    try:return subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    except OSError:return None


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('mode', choices=('run', 'mutations'))
    p.add_argument('--team-pool', required=True);p.add_argument('--showdown-root', required=True)
    p.add_argument('--node', default='node');p.add_argument('--out', required=True)
    p.add_argument('--lanes', type=int, default=16)
    p.add_argument('--b2', action='store_true', help='compare the play-time public fold (B2, screens switched on)')
    p.add_argument('--device', action='store_true', help='compare the device public path (step_with_public)')
    p.add_argument('--device-eager', action='store_true', help='run step_with_public op by op (no step compile; slow)')
    p.add_argument('--scripted-only', action='store_true')
    p.add_argument('--random-lanes', type=int, default=16);p.add_argument('--random-steps', type=int, default=24)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--only', nargs='*', default=None)
    p.add_argument('--timeout', type=int, default=1800)
    args = p.parse_args(argv)
    return run(args) if args.mode == 'run' else mutations(args)


if __name__ == '__main__':
    sys.exit(main())
