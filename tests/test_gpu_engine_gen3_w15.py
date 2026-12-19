"""Gen 3 batch W15 (M11c: Magnitude, Present, Tri Attack) through the real step.

Binding rulings: docs/gen3/WIRE-RULINGS.md "M11c" (R1-R4), X10 (the one random_power stream, bound 30300 =
lcm(100, 10, 101, 3)), X20 (a landed status's follow-on coordinates), W03b (the stream, its saved copy and the queued
refusal, all frozen); the captain's addendum to the W15 task: a consumer adding its own reading of random_power REFINES the
partition by all reachable observations (v % 100, v % 10, v % 101, v % 3), never reusing the Psywave-only partition.

Engine changes under test (non-structural: no BattleState field, no ChanceInputs field, no salt, no sampler):
- gpu_engine/transition.py: MoveTable.random_power (random_power.RandomPowerTable, appended, default None);
  random_power.resolve_power at ModifyMove, before the accuracy roll, on the EXECUTING side's column of the W03b stream
  (already the saved copy on a resumed turn); Present's heal branch never crits and deals no damage
  (random_power.critical / damage), heals floor(max_hp / 4) capped at the missing HP on a landed non-Substitute hit
  (random_power.present_heal), fails at full HP, and is a Hit but no DamagingHit (Focus Punch loses focus, Counter
  records nothing); both secondaries.apply calls pass the table and the acting side's column;
- gpu_engine/secondary.py: apply() takes random_power_table / random_power_draw; Tri Attack's chance is 20 on the
  existing secondary roll (Serene Grace doubles it), its status is v % 3 -> brn, par, frz, and whether it lands is the
  existing law unchanged;
- gpu_engine/chance_consumers.py, gpu_engine/phase_d_chance.py: per seat, random_power.{s} is refined by every reader in
  the closed selected set (Psywave v % 101, Magnitude v % 100, Present v % 10, Tri Attack v % 3); Magnitude and Present
  declare crit and damage roll; Tri Attack declares secondary.{s} < 20 / < 40 and its three statuses' follow-on axes;
- gpu_engine/conditional_law.py: the queued-reader refusal covers all four readers; the W15 amendment renames it from
  W03b's SAVED_RANDOM_POWER_QUEUED_PSYWAVE to SAVED_RANDOM_POWER_QUEUED_MOVE (no alias).

W15 amendment (reviewer's first amendments): controls for Tri Attack's follow-on coordinates in both planners
(TriAttackClosurePlannerTests) and in the step (TriAttackFollowOnTests: thaw / paralysis gates, the burn residual, Lum
Berry and Synchronize), Pressure with the three members called by Sleep Talk (PressureCalledMoveTests), and the
simulator adapter's mappings in gpu_engine/chance_hooks.cjs (ChanceHookMappingTests).
Simulator for the amendment (Showdown 24c80eef): useMoveInner's Pressure charge data/mods/gen3/scripts.ts:196-210 (the
extra PP goes to callerMoveForPressure, the calling move with PP, :198, :208; sourceEffect from battle.effect :141),
Pressure's onDeductPP data/mods/gen4/abilities.ts:377-380, pressureTargets sim/pokemon.ts:867-876 (allAdjacent and
normal targets keep the foe); Gen 3 Sleep Talk data/mods/gen3/moves.ts:557-578 (useMove of the sampled slot).

Simulator (Showdown 24c80eef, Gen 3 view):
- Magnitude data/moves.ts:10897-10940: accuracy 100, basePower 0, Physical (Gen 3: Ground), pp 30, Ground, allAdjacent,
  flags protect / mirror / nonsky / metronome; onModifyMove i = this.random(100) :10907-10931: < 5 -> 10, < 15 -> 30,
  < 35 -> 50, < 65 -> 70, < 85 -> 90, < 95 -> 110, else 150; -activate|USER|move: Magnitude|N :10932-10934;
- Present data/moves.ts:13924-13949: accuracy 90, basePower 0, Normal, pp 15; rand = this.random(10) :13933-13945:
  < 2 -> heal [1, 4] + infiltrates, < 6 -> 40, < 9 -> 80, else 120;
- Tri Attack data/moves.ts:19852-19871: accuracy 100, basePower 80, Normal, pp 10; secondary chance 20 with onHit
  sample(['brn', 'par', 'frz']) then trySetStatus :19861-19867;
- ModifyMove runs in useMoveInner (data/mods/gen3/scripts.ts:163) before the move line (:188), TryMove (:212) and the
  accuracy roll; Substitute's Gen 3 view data/mods/gen4/moves.ts:1305-1341 ignores infiltrates and fails a basePower-0
  hit (getDamage undefined, sim/battle-actions.ts:1678, before the crit roll :1682-1701); runMoveEffects' heal
  sim/battle-actions.ts:1260-1281 (full HP -fail|TARGET|heal :1261-1266, floor :1268-1269); the Hit event :1342.

Nothing in this file has been run by its author.
"""
import ast
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import test_gpu_engine_gen3_w03 as w03  # noqa: E402
import test_gpu_engine_gen3_w03b as w03b  # noqa: E402
from test_gpu_engine_gen3_w03 import (  # noqa: E402
    HAS_JAX, NORMAL, FIGHTING, GHOST, SPLASH, TACKLE, PROTECT, COUNTER)
from test_gpu_engine_gen3_w03b import BATONPASS, SUB, WONDER, PROTECTS, merge  # noqa: E402

FIRE, ICE, GROUND, FLYING = (w03.TYPES.index(t) for t in ('fire', 'ice', 'ground', 'flying'))
MOVES = [*w03b.MOVES, 'magnitude', 'present', 'triattack', 'focuspunch']
MAGNITUDE, PRESENT, TRIATTACK, FOCUSPUNCH = (MOVES.index(m) for m in ('magnitude', 'present', 'triattack', 'focuspunch'))
ABILITIES = [*w03.T_ABILITIES, 'serenegrace', 'shielddust', 'limber', 'waterveil', 'magmaarmor', 'synchronize']
SERENEGRACE, SHIELDDUST, LIMBER, WATERVEIL, MAGMAARMOR, SYNCHRONIZE = (ABILITIES.index(a) for a in ABILITIES[3:])
N = 8
# gpu_engine/mechanics.py:16 status codes.
NONE_, PAR, BRN, FRZ = 0, 1, 2, 6

# The simulator literals (READ, Showdown 24c80eef; see the module docstring for file:line).
SIMULATOR = {
    'magnitude': dict(accuracy=100, basePower=0, type='Ground', pp=30),    # data/moves.ts:10897-10940
    'present': dict(accuracy=90, basePower=0, type='Normal', pp=15),       # data/moves.ts:13924-13949
    'triattack': dict(accuracy=100, basePower=80, type='Normal', pp=10),   # data/moves.ts:19852-19871
}
MAGNITUDE_BANDS = ((5, 10), (15, 30), (35, 50), (65, 70), (85, 90), (95, 110), (100, 150))   # :10908-10930
PRESENT_BANDS = ((2, 0), (6, 40), (9, 80), (10, 120))                                        # :13934-13944
TRI_ATTACK = (BRN, PAR, FRZ)                                                                 # :19864

# gpu_engine/chance_hooks.cjs, Battle.prototype.sample's last statement (fixed literals, not read from the source).
# SAMPLE_REFUSAL is the generic refusal call both layouts share. K_SAMPLE_TAIL is the historical pre-W05 tail, a bare
# refusal. W05_SAMPLE_TAIL is the current tail: the W05 batch puts the same refusal behind the [2,5] hit-count sample
# (tape v6 appended multihit bank, column 0), so the refusal call is no longer preceded by `return `.
SAMPLE_REFUSAL = "unknown('SAMPLE',{move:this.activeMove?.id,length:items.length})"
K_SAMPLE_TAIL = "return unknown('SAMPLE',{move:this.activeMove?.id,length:items.length});"
W05_COUNT_GUARD = "countSample(this,items)?items[multihitCount(this,c,s)]:"
W05_SAMPLE_TAIL = ("return countSample(this,items)?items[multihitCount(this,c,s)]:"
                   "unknown('SAMPLE',{move:this.activeMove?.id,length:items.length});")


def magnitude_power(v):
    i = v % 100
    return next(power for limit, power in MAGNITUDE_BANDS if i < limit)


def present_power(v):
    i = v % 10
    return next(power for limit, power in PRESENT_BANDS if i < limit)


def transition_metadata():
    """W03b's metadata (W03's thirteen moves and Baton Pass) plus the three members and Focus Punch, six status
    abilities, and Ground's immunity on Flying (the Gen 3 chart)."""
    meta = w03b.transition_metadata()
    meta['vocabulary'] = dict(meta['vocabulary'], moves=MOVES, abilities=ABILITIES)

    def row(name, power, typ, accuracy, flags, pp, priority=0):
        return dict(id=name, base_power=power, type=typ, source_type=w03.TYPES[typ].title(), category='Physical', pp=pp,
                    accuracy=accuracy, priority=priority, flags=flags)
    meta['moves'] = [*meta['moves'],
                     row('magnitude', 0, GROUND, 100, {'protect': 1, 'mirror': 1, 'nonsky': 1, 'metronome': 1}, 30),
                     row('present', 0, NORMAL, 90, {'protect': 1, 'mirror': 1, 'metronome': 1}, 15),
                     row('triattack', 80, NORMAL, 100, {'protect': 1, 'mirror': 1, 'metronome': 1}, 10),
                     row('focuspunch', 150, FIGHTING, 100, {'protect': 1, 'contact': 1, 'punch': 1, 'nosleeptalk': 1}, 20,
                         priority=-3)]
    chart = np.asarray(meta['type_chart'])
    chart[GROUND - 1, FLYING - 1] = 0
    meta['type_chart'] = chart.tolist()
    return meta


def foe(**fields):
    """Edits on side 1's active (mon 0): foe(hp=200, ability=LIMBER, status=PAR, ...)."""
    return {name: [((1, 0), value)] for name, value in fields.items()}


def foe_type(t):
    return {'types': [((1, 0, 0), t)]}


def foe_move(move):
    return {'moves': [((1, 0, 0), move)]}


EVADES = {'boosts': [((1, 0, 6), 1)]}       # evasion +1: an accuracy-100 move hits rolls < 75, so roll 99 misses


class W15Harness(w03b.W03bHarness):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.meta = transition_metadata()
        cls.table = cls.t.tables_from_metadata(cls.meta)

    def chance(self, n, accuracy=0, crit=15, roll=15, power=0, secondary=99):
        """W03b's chance plus side 0's secondary roll (int or per-lane list; side 1 keeps 99)."""
        import jax.numpy as j
        base = super().chance(n, accuracy=accuracy, crit=crit, roll=roll, power=power)
        sec = np.full((n, 2), 99, np.int32)
        sec[:, 0] = np.broadcast_to(np.asarray(secondary, np.int32), (n,))
        return base._replace(secondary=j.asarray(sec))

    def reference(self, move, power):
        """The same table with `move`'s base power set and no random_power rows: an ordinary move of that power."""
        return self.table._replace(power=self.table.power.at[move].set(power), random_power=None)


class FragmentTests(unittest.TestCase):
    """gpu_engine/ported/m11c.json (batch W15), no JAX."""
    def test_members_refusals_and_no_retires(self):
        doc = w03.fragment_doc('m11c.json')
        self.assertEqual(doc['schema'], 'pokezero.ported.fragment.v1')
        self.assertEqual(doc['batch'], 'W15')
        self.assertEqual({e['id']: (e['family'], e['source'], e['test']) for e in doc['moves']},
                         {'magnitude': ('single', 'data/moves.ts:10897', 'tests/test_gpu_engine_gen3_w15.py'),
                          'present': ('single', 'data/moves.ts:13924', 'tests/test_gpu_engine_gen3_w15.py'),
                          'triattack': ('single', 'data/moves.ts:19852', 'tests/test_gpu_engine_gen3_w15.py')})
        self.assertEqual({c['id']: (c['kind'], c['invalid_with']['items']) for c in doc['conditional']},
                         {m: ('move', ['focusband', 'kingsrock']) for m in ('magnitude', 'present', 'triattack')})
        self.assertEqual((doc['abilities'], doc['items'], doc['retires']), ([], [], []))
        for caller in ('metronome', 'mirrormove', 'assist', 'sleeptalk'):
            self.assertNotIn(caller, {e['id'] for e in doc['moves']})


# The frozen layouts W15 must respect (wave-1 integration: W15's addition is not required to be LAST, and W15 adds nothing
# to ChanceInputs; other batches may append after it). These are what W15 guarantees in ANY later tree.
# gpu_engine/transition.py:483-493: ChanceInputs through Gen 3 batch W03b's random_power (:491-493), in declaration order.
# W15 reuses that stream and declares no field of its own; W13's residual_ties is a later append (:494-497).
PRE_W15_CHANCE_INPUTS = ('draws', 'phazing', 'secondary', 'sleep_talk', 'entry_ties', 'initial_tie', 'effect', 'shed_skin',
                         'random_power')
W15_CHANCE_FIELDS = ()
OTHER_BATCH_CHANCE_FIELDS = ('residual_ties',)       # W13 (transition.py:494-497); positive control only
# gpu_engine/transition.py:58-96: MoveTable through Gen 3 batch W04's side_conditions (:94) and W13's residual_volatiles
# (:95-96), in declaration order; W15's random_power follows them (:97-98).
PRE_W15_MOVE_TABLE = (
    'power', 'type', 'physical', 'accuracy', 'always_hit', 'priority', 'type_num', 'type_den', 'struggle',
    'effects', 'items', 'weather', 'entry', 'absorption', 'combat', 'pressure', 'sustain', 'damage_moves',
    'variable_moves', 'pursuit', 'baton', 'phazing', 'linked_traps', 'critical', 'secondary', 'sleep_talk',
    'self_destruct', 'encore', 'focus_punch', 'solar_beam', 'public_port', 'infatuation', 'transform', 'forecast', 'ohko',
    'formula_moves', 'side_conditions', 'residual_volatiles')
W15_TABLE_FIELDS = ('random_power',)                 # transition.py:97-98
# A later field whose name carries one of these is a second W15 / random_power field (mutation negative 'new field').
W15_WORDS = ('random_power', 'magnitude', 'present', 'tri_attack', 'triattack')


def w15_layout_problems(names, prefix, own):
    """What W15 guarantees in any later tree, as a list of violations (empty when it holds): the layout before W15 is
    unchanged and first; W15's own names (possibly none) sit exactly at the positions the frozen layout gives them
    (directly after that prefix, in order, each once); nothing after them repeats an earlier name or is another W15 /
    random_power field. The total length is not fixed: other batches may append."""
    names, prefix, own = list(names), list(prefix), list(own)
    problems = []
    if names[:len(prefix)] != prefix:
        problems.append('pre-W15 layout changed: %r' % (names[:len(prefix)],))
    at = len(prefix)
    if names[at:at + len(own)] != own:
        problems.append('W15 names not at %d..%d: %r' % (at, at + len(own) - 1, names[at:at + len(own)]))
    for name in prefix + own:
        if names.count(name) != 1:
            problems.append('%s present %d times' % (name, names.count(name)))
    tail = names[at + len(own):]
    repeated = [n for n in tail if n in prefix or n in own]
    if repeated:
        problems.append('earlier names after the W15 position: %r' % (repeated,))
    extra = [n for n in tail if n not in repeated and any(w in n for w in W15_WORDS)]
    if extra:
        problems.append('a further W15 / random_power field: %r' % (extra,))
    return problems


class StepSourceTests(unittest.TestCase):
    """transition.py's code, no JAX: no new stream, field or sampler; the reads and their order."""
    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / 'gpu_engine' / 'transition.py').read_text(encoding='utf-8')
        cls.tree = ast.parse(cls.source)

    def assigns(self, name):
        return sorted((n for n in ast.walk(self.tree) if isinstance(n, ast.Assign)
                       and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)), key=lambda n:n.lineno)

    def segment(self, node):
        return ''.join(ast.get_source_segment(self.source, node).split())

    def test_no_new_chance_field_and_no_second_sampler(self):
        """Mutation negative 'second sampler / new ChanceInputs field': ChanceInputs keeps W03b's layout through
        random_power unchanged at its frozen positions (PRE_W15_CHANCE_INPUTS) and W15 adds no field; later batches may
        append (W13's residual_ties does, transition.py:494-497), so this never asserts "last" or a total length. The
        only random_power sampler named in transition.py is W03b's formula_rules.random_power_chance; random_power.py
        keeps exactly one sampler function and its W03b salt and bound."""
        chance = next(n for n in ast.walk(self.tree) if isinstance(n, ast.ClassDef) and n.name == 'ChanceInputs')
        fields = [s.target.id for s in chance.body if isinstance(s, ast.AnnAssign)]
        self.assertEqual(w15_layout_problems(fields, PRE_W15_CHANCE_INPUTS, W15_CHANCE_FIELDS), [])
        at = len(PRE_W15_CHANCE_INPUTS)
        self.assertEqual(fields[at - 2:at], ['shed_skin', 'random_power'])
        self.assertEqual(fields.index('random_power'), at - 1)
        self.assertEqual(fields.count('random_power'), 1)
        samplers = {n.attr for n in ast.walk(self.tree) if isinstance(n, ast.Attribute) and n.attr.endswith('_chance')
                    and isinstance(n.value, ast.Name) and n.value.id in ('random_power', 'formula_rules')}
        self.assertEqual(samplers, {'random_power_chance'})
        owners = {n.value.id for n in ast.walk(self.tree) if isinstance(n, ast.Attribute)
                  and n.attr == 'random_power_chance' and isinstance(n.value, ast.Name)}
        self.assertEqual(owners, {'formula_rules'})
        module = ast.parse((ROOT / 'gpu_engine' / 'random_power.py').read_text(encoding='utf-8'))
        self.assertEqual([n.name for n in module.body if isinstance(n, ast.FunctionDef) and n.name.endswith('_chance')
                          and n.name != 'secondary_chance'], ['random_power_chance'])
        from_state = (ROOT / 'gpu_engine' / 'state.py').read_text(encoding='utf-8')
        self.assertEqual(from_state.count('random_power_draws: jax.Array'), 1)

    def test_the_move_table_appends_random_power_last(self):
        """Wave-1 integration: the name is historical. random_power need not be last; it must sit at the frozen position
        directly after the unchanged pre-W15 layout (PRE_W15_MOVE_TABLE: through W04's side_conditions and W13's
        residual_volatiles, transition.py:58-96), once, default None, with only non-W15 fields after it."""
        table = next(n for n in ast.walk(self.tree) if isinstance(n, ast.ClassDef) and n.name == 'MoveTable')
        fields = [s for s in table.body if isinstance(s, ast.AnnAssign)]
        names = [f.target.id for f in fields]
        self.assertEqual(w15_layout_problems(names, PRE_W15_MOVE_TABLE, W15_TABLE_FIELDS), [])
        at = len(PRE_W15_MOVE_TABLE)
        self.assertEqual(names.index('random_power'), at)
        self.assertEqual(names[at - 1:at + 1], ['residual_volatiles', 'random_power'])
        own = fields[at]
        self.assertIsInstance(own.value, ast.Constant);self.assertIsNone(own.value.value)

    def test_a_moved_missing_or_new_w15_field_is_caught(self):
        """The negative half of the two layout tests above: the same check refuses every mutated layout, and admits a
        later batch's append."""
        chance = list(PRE_W15_CHANCE_INPUTS) + list(OTHER_BATCH_CHANCE_FIELDS)
        table = list(PRE_W15_MOVE_TABLE) + list(W15_TABLE_FIELDS)
        self.assertEqual(w15_layout_problems(PRE_W15_CHANCE_INPUTS, PRE_W15_CHANCE_INPUTS, W15_CHANCE_FIELDS), [])
        self.assertEqual(w15_layout_problems(chance, PRE_W15_CHANCE_INPUTS, W15_CHANCE_FIELDS), [])
        self.assertEqual(w15_layout_problems(chance + ['a_later_stream'], PRE_W15_CHANCE_INPUTS, W15_CHANCE_FIELDS), [])
        self.assertEqual(w15_layout_problems(table, PRE_W15_MOVE_TABLE, W15_TABLE_FIELDS), [])
        self.assertEqual(w15_layout_problems(table + ['a_later_table'], PRE_W15_MOVE_TABLE, W15_TABLE_FIELDS), [])
        mutants = {
            'new W15 chance field': (chance + ['magnitude'], PRE_W15_CHANCE_INPUTS, W15_CHANCE_FIELDS),
            'second random_power stream': (chance + ['random_power_2'], PRE_W15_CHANCE_INPUTS, W15_CHANCE_FIELDS),
            'random_power duplicated': (chance + ['random_power'], PRE_W15_CHANCE_INPUTS, W15_CHANCE_FIELDS),
            'random_power after a later stream': (list(PRE_W15_CHANCE_INPUTS[:-1]) + ['residual_ties', 'random_power'],
                                                  PRE_W15_CHANCE_INPUTS, W15_CHANCE_FIELDS),
            'chance field inserted before random_power': (list(PRE_W15_CHANCE_INPUTS[:-1]) + ['x', 'random_power'],
                                                          PRE_W15_CHANCE_INPUTS, W15_CHANCE_FIELDS),
            'random_power missing from ChanceInputs': (list(PRE_W15_CHANCE_INPUTS[:-1]), PRE_W15_CHANCE_INPUTS,
                                                       W15_CHANCE_FIELDS),
            'table field missing': (list(PRE_W15_MOVE_TABLE), PRE_W15_MOVE_TABLE, W15_TABLE_FIELDS),
            'table field before residual_volatiles': (list(PRE_W15_MOVE_TABLE[:-1]) + ['random_power', 'residual_volatiles'],
                                                      PRE_W15_MOVE_TABLE, W15_TABLE_FIELDS),
            'table field moved to the front': (['random_power'] + list(PRE_W15_MOVE_TABLE), PRE_W15_MOVE_TABLE,
                                               W15_TABLE_FIELDS),
            'a field inserted before the table field': (list(PRE_W15_MOVE_TABLE) + ['x', 'random_power'],
                                                        PRE_W15_MOVE_TABLE, W15_TABLE_FIELDS),
            'table field duplicated': (table + ['random_power'], PRE_W15_MOVE_TABLE, W15_TABLE_FIELDS),
            'a second W15 table': (table + ['tri_attack'], PRE_W15_MOVE_TABLE, W15_TABLE_FIELDS),
            'pre-W15 field dropped': ([n for n in table if n != 'side_conditions'], PRE_W15_MOVE_TABLE, W15_TABLE_FIELDS),
        }
        for label, (names, prefix, own) in mutants.items():
            with self.subTest(mutant=label):
                self.assertNotEqual(w15_layout_problems(names, prefix, own), [])

    def test_resolve_power_is_read_before_the_accuracy_roll_after_the_sleep_talk_dispatch(self):
        """Mutation negative 'draw only after accuracy': ModifyMove (data/mods/gen3/scripts.ts:163) precedes the accuracy
        roll, so the draw is taken on a miss, Protect or an immunity. The resolve call is unconditional on `hit` and reads
        the executing seat's own column after Sleep Talk's dispatch."""
        resolved, = self.assigns('_w15')[1:]                      # [0] is `_w15=None`
        self.assertEqual(self.segment(resolved),
                         '_w15=random_power.resolve_power(table.random_power,move,power,random_power_draws[rows,side])')
        accuracy = [n for n in self.assigns('hit') if 'accuracy_hit' in self.segment(n)]
        self.assertTrue(accuracy)
        self.assertLess(resolved.lineno, min(n.lineno for n in accuracy))
        self.assertNotIn('hit', {n.id for n in ast.walk(resolved.value) if isinstance(n, ast.Name)})
        dispatch = self.assigns('move')[-1]
        self.assertEqual(self.segment(dispatch), 'move=jnp.where(sleep_usable,called,move)')
        self.assertLess(dispatch.lineno, resolved.lineno)
        # Before the BasePower chain (traits.base_power(table.combat, ...)) and the damage formula read `power`.
        resolve = self.source.index('_w15=random_power.resolve_power(')
        self.assertLess(resolve, self.source.index('power = traits.base_power(table.combat,'))
        self.assertLess(resolve, self.source.index('damage = m.gen3_damage(level=_active(work.level, work, side), power=power,'))

    def test_heal_branch_masks_the_crit_and_the_damage(self):
        """Mutation negative 'heal branch reading crit': the crit is masked by the heal branch after it is rolled and the
        damage after it is computed (getDamage returns at sim/battle-actions.ts:1678, before :1682-1701)."""
        text = self.source.replace(' ', '')
        crit = text.index('critical=random_power.critical(_w15.heal,critical)')
        dmg = text.index('damage=random_power.damage(_w15.heal,damage)')
        self.assertLess(text.index('_w15=random_power.resolve_power('), crit)
        self.assertLess(crit, dmg)
        self.assertLess(dmg, text.index('_w15_heal=random_power.present_heal('))

    def test_every_read_of_the_stream_is_the_acting_seats_column_and_none_is_in_a_hit_loop(self):
        """'At most one random_power read per action': every read is random_power_draws[rows,side] inside the one per-seat
        action loop and inside no other loop (no multi-hit loop); the two secondaries.apply reads sit in exclusive
        branches of one `if _lifecycle_trace:`; the four readers are disjoint move rows (RowTests)."""
        reads = [n for n in ast.walk(self.tree) if isinstance(n, ast.Subscript) and isinstance(n.value, ast.Name)
                 and n.value.id == 'random_power_draws']
        self.assertEqual(len(reads), 4)     # Psywave, resolve_power, and the two exclusive secondaries.apply calls
        for read in reads:
            # The index is the tuple (rows, side): compare its elements, not the unparsed text (ast.unparse prints a
            # bare tuple slice with parentheses, '(rows, side)', so a string comparison with 'rows,side' never matches).
            self.assertIsInstance(read.slice, ast.Tuple, ast.dump(read.slice))
            self.assertEqual([(type(e).__name__, getattr(e, 'id', None)) for e in read.slice.elts],
                             [('Name', 'rows'), ('Name', 'side')])
            loops = [n for n in ast.walk(self.tree) if isinstance(n, (ast.For, ast.While))
                     and n.lineno < read.lineno <= n.end_lineno]
            self.assertEqual([ast.unparse(n.target) for n in loops if isinstance(n, ast.For)], ['order'])
        branch = [n for n in ast.walk(self.tree) if isinstance(n, ast.If) and ast.unparse(n.test) == '_lifecycle_trace'
                  and any(isinstance(c, ast.Call) and ast.unparse(c.func) == 'secondaries.apply' for c in ast.walk(n))]
        self.assertEqual(len(branch), 1)
        calls = [c for c in ast.walk(branch[0]) if isinstance(c, ast.Call) and ast.unparse(c.func) == 'secondaries.apply']
        self.assertEqual(len(calls), 2)
        for call in calls:
            kw = {k.arg: ast.unparse(k.value).replace(' ', '') for k in call.keywords}
            self.assertEqual(kw['random_power_table'], 'table.random_power')
            self.assertEqual(kw['random_power_draw'], 'Noneiftable.random_powerisNoneelserandom_power_draws[rows,side]')

    def test_the_resumed_turn_reads_the_saved_copy(self):
        self.assertIn('random_power_draws=jnp.where(resuming[:,None],state.random_power_draws,random_power_draws)',
                      self.source.replace(' ', ''))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class RowTests(W15Harness, unittest.TestCase):
    def test_rows_carry_the_simulator_literals(self):
        acc, power = np.asarray(self.table.accuracy), np.asarray(self.table.power)
        types = np.asarray(self.table.type)
        for name, want in SIMULATOR.items():
            i = MOVES.index(name)
            with self.subTest(move=name):
                self.assertEqual(int(acc[i]), want['accuracy'])
                self.assertEqual(int(power[i]), want['basePower'])
                self.assertEqual(w03.TYPES[int(types[i])].title(), want['type'])
                self.assertTrue(bool(np.asarray(self.table.physical)[i]))
                self.assertTrue(bool(np.asarray(self.table.effects.protectable)[i]))

    def test_the_random_power_rows_are_disjoint_from_each_other_and_from_psywave(self):
        r = self.table.random_power
        rows = {'magnitude': np.asarray(r.magnitude), 'present': np.asarray(r.present),
                'tri_attack': np.asarray(r.tri_attack), 'psywave': np.asarray(self.table.formula_moves.psywave)}
        self.assertEqual(rows['magnitude'].tolist(), [n == 'magnitude' for n in MOVES])
        self.assertEqual(rows['present'].tolist(), [n == 'present' for n in MOVES])
        self.assertEqual(rows['tri_attack'].tolist(), [n == 'triattack' for n in MOVES])
        self.assertEqual(sum(v.astype(int) for v in rows.values()).max(), 1)
        # Tri Attack has no static SecondaryTable chance; its 20 comes from random_power.secondary_chance only.
        self.assertEqual(int(np.asarray(self.table.secondary.chance)[TRIATTACK]), 0)
        self.assertEqual(int(np.asarray(self.table.secondary.chance)[PRESENT]), 0)

    def test_the_members_are_sleep_talk_callable(self):
        for name in ('magnitude', 'present', 'triattack'):
            row = next(r for r in self.meta['moves'] if r and r['id'] == name)
            self.assertFalse(row['flags'].get('nosleeptalk') or row['flags'].get('charge'), name)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class MagnitudeTests(W15Harness, unittest.TestCase):
    DRAWS = [0, 4, 5, 14, 15, 34, 35, 64, 65, 84, 85, 94, 95, 99, 100, 5050, 30299, 30200]

    def test_every_band_boundary(self):
        """Each draw v hits exactly like an ordinary Ground move of base power band(v % 100). Mutation negative
        'v % 101': v = 100 (band 0 here, band 6 under % 101) and v = 5050 (band 3 here, band 0 under % 101) fail."""
        powers = [magnitude_power(v) for v in self.DRAWS]
        self.assertEqual(powers, [10, 10, 30, 30, 50, 50, 70, 70, 90, 90, 110, 110, 150, 150, 10, 70, 150, 10])
        n = len(self.DRAWS)
        state = self.build([(MAGNITUDE, {})] * n)
        got = self.at(self.play(state, self.chance(n, power=self.DRAWS)), 'hp', 1)
        for band_power in sorted(set(powers)):
            ref = self.at(self.play(state, self.chance(n, power=self.DRAWS), table=self.reference(MAGNITUDE, band_power)),
                          'hp', 1)
            lanes = [i for i, p in enumerate(powers) if p == band_power]
            with self.subTest(power=band_power):
                self.assertEqual(got[lanes].tolist(), ref[lanes].tolist())
                self.assertTrue((ref[lanes] < 320).all())
        self.assertNotEqual(got[self.DRAWS.index(100)], got[self.DRAWS.index(99)])

    def test_immunity_protect_and_miss_take_nothing(self):
        """0 a Flying target (Ground immunity); 1 Protect; 2 a miss (evasion +1, roll 99); 3-7 hits (controls)."""
        lanes = [(MAGNITUDE, foe_type(FLYING)), (MAGNITUDE, PROTECTS), (MAGNITUDE, EVADES)] + [(MAGNITUDE, {})] * 5
        s = self.play(self.build(lanes), self.chance(N, accuracy=[0, 0, 99, 0, 0, 0, 0, 0], power=99))
        h = self.at(s, 'hp', 1)
        self.assertEqual(h[:3].tolist(), [320] * 3)
        self.assertTrue((h[3:] < 320).all())

    def test_side_ones_magnitude_reads_its_own_column(self):
        """Both seat orders: side 1's Magnitude (side 0 Splash) reads column 1; side 0's column does not move it."""
        lanes = [(SPLASH, foe_move(MAGNITUDE))] * N
        a = np.zeros((N, 2), np.int32);a[:, 1] = [0, 99, 50, 5, 0, 99, 50, 5]
        b = a.copy();b[:, 0] = 99
        state = self.build(lanes)
        sa, sb = self.play(state, self.chance(N, power=a)), self.play(state, self.chance(N, power=b))
        np.testing.assert_array_equal(np.asarray(sa.hp), np.asarray(sb.hp))
        h = self.at(sa, 'hp', 0)
        self.assertEqual(h[0], h[4]);self.assertLess(h[1], h[2]);self.assertLess(h[2], h[3]);self.assertLess(h[3], h[0])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PresentTests(W15Harness, unittest.TestCase):
    def test_heal_branches(self):
        """Heal band v % 10 < 2 (floor(max_hp / 4) = 80 at max 320):
        0 v0 at 200 -> 280; 1 v1 -> 280; 2 v10 (v % 10 = 0) -> 280; 3 v0 at 300 -> 320 (capped); 4 at full HP: fails, 320;
        5 behind an 80-HP Substitute: blocked, 200 and the Substitute keeps 80 (mutation negative 'heal through Sub');
        6 a Ghost target: immune, 200; 7 Wonder Guard: 200; 8 Protect: 200; 9 a miss (roll 99 at accuracy 90): 200;
        10 at 1 -> 81; 11 at 100 of max 300 -> 175 (floor(300 / 4) = 75)."""
        lanes = [(PRESENT, foe(hp=200)), (PRESENT, foe(hp=200)), (PRESENT, foe(hp=200)), (PRESENT, foe(hp=300)),
                 (PRESENT, {}), (PRESENT, merge(foe(hp=200), SUB(80))), (PRESENT, merge(foe(hp=200), foe_type(GHOST))),
                 (PRESENT, merge(foe(hp=200), WONDER)), (PRESENT, merge(foe(hp=200), PROTECTS)), (PRESENT, foe(hp=200)),
                 (PRESENT, foe(hp=1)), (PRESENT, foe(hp=100, max_hp=300))]
        n = len(lanes)
        draws = [0, 1, 10, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        self.assertEqual({present_power(v) for v in draws}, {0})
        acc = [0] * n;acc[9] = 99
        s = self.play(self.build(lanes), self.chance(n, accuracy=acc, power=draws))
        self.assertEqual(self.at(s, 'hp', 1).tolist(), [280, 280, 280, 320, 320, 200, 200, 200, 200, 200, 81, 175])
        self.assertEqual(self.at(s, 'substitute_hp', 1).tolist(), [0] * 5 + [80] + [0] * 6)
        self.assertEqual(self.at(s, 'hp', 0).tolist(), [320] * n)

    def test_damage_bands(self):
        """Bands 1-3 (v % 10 in 2..5, 6..8, 9) hit exactly like an ordinary Normal move of base power 40 / 80 / 120,
        also into a 200-HP Substitute (lanes 6, 7)."""
        draws = [2, 5, 6, 8, 9, 30299, 2, 9]
        powers = [present_power(v) for v in draws]
        self.assertEqual(powers, [40, 40, 80, 80, 120, 120, 40, 120])
        lanes = [(PRESENT, {})] * 6 + [(PRESENT, SUB(200))] * 2
        state = self.build(lanes)
        got = self.play(state, self.chance(N, power=draws))
        for band_power in (40, 80, 120):
            ref = self.play(state, self.chance(N, power=draws), table=self.reference(PRESENT, band_power))
            idx = [i for i, p in enumerate(powers) if p == band_power]
            for name in ('hp', 'substitute_hp'):
                with self.subTest(power=band_power, field=name):
                    self.assertEqual(self.at(got, name, 1)[idx].tolist(), self.at(ref, name, 1)[idx].tolist())
        self.assertTrue((self.at(got, 'hp', 1)[:6] < 320).all())
        self.assertTrue((self.at(got, 'substitute_hp', 1)[6:] < 200).all())

    def test_counter_after_heal_records_nothing(self):
        """Mutation negative 'heal branch writing Counter': side 1 (at 200) Counters (priority -5) after side 0's Present.
        Heal lanes (v0, v1): Counter fails, side 0 keeps 320. Damage lanes (v2, v6, v9): Counter returns twice the damage."""
        draws = [0, 1, 0, 2, 6, 9, 5, 8]
        lanes = [(PRESENT, merge(foe(hp=200), foe_move(COUNTER)))] * N
        s = self.play(self.build(lanes), self.chance(N, power=draws))
        h0, h1 = self.at(s, 'hp', 0), self.at(s, 'hp', 1)
        for i, v in enumerate(draws):
            with self.subTest(lane=i, draw=v):
                if present_power(v) == 0:
                    self.assertEqual((h1[i], h0[i]), (280, 320))
                else:
                    self.assertLess(h1[i], 200)
                    self.assertEqual(h0[i], 320 - 2 * (200 - h1[i]))

    def test_a_landed_heal_breaks_focus_and_a_failed_one_does_not(self):
        """Side 1 (Focus Punch, priority -3) is hit by side 0's Present first. 0 heal at 200 (a Hit): focus lost, side 0
        keeps 320; 1 heal at full HP (-fail before the Hit event, :1266): Focus Punch lands; 2 a damage band: lost;
        3 a missed heal: lands; 4 a heal into a Substitute: lands; 5 Ghost: lands; 6 Wonder Guard: lands; 7 side 0
        Splash (control): lands."""
        fp = foe_move(FOCUSPUNCH)
        lanes = [(PRESENT, merge(fp, foe(hp=200))), (PRESENT, fp), (PRESENT, merge(fp, foe(hp=200))),
                 (PRESENT, merge(fp, foe(hp=200))), (PRESENT, merge(fp, foe(hp=200), SUB(80))),
                 (PRESENT, merge(fp, foe(hp=200), foe_type(GHOST))), (PRESENT, merge(fp, foe(hp=200), WONDER)),
                 (SPLASH, merge(fp, foe(hp=200)))]
        s = self.play(self.build(lanes), self.chance(N, accuracy=[0, 0, 0, 99, 0, 0, 0, 0], power=[0, 0, 2, 0, 0, 0, 0, 0]))
        lost = (self.at(s, 'hp', 0) == 320).tolist()
        self.assertEqual(lost, [True, False, True, False, False, False, False, False])


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TriAttackTests(W15Harness, unittest.TestCase):
    def test_the_status_is_v_mod_3(self):
        draws = [0, 1, 2, 3, 30298, 30299, 4, 5]
        self.assertEqual([TRI_ATTACK[v % 3] for v in draws], [BRN, PAR, FRZ, BRN, PAR, FRZ, PAR, FRZ])
        s = self.play(self.build([(TRIATTACK, {})] * N), self.chance(N, power=draws, secondary=0))
        self.assertEqual(self.at(s, 'status', 1).tolist(), [TRI_ATTACK[v % 3] for v in draws])

    def test_the_status_is_the_random_power_choice_not_the_secondary_roll(self):
        """Mutation negative 'status from the secondary roll': every passing roll 0..19 with v = 0 gives brn."""
        rolls = list(range(0, 20))
        n = len(rolls)
        s = self.play(self.build([(TRIATTACK, {})] * n), self.chance(n, power=0, secondary=rolls))
        self.assertEqual(self.at(s, 'status', 1).tolist(), [BRN] * n)

    def test_the_chance_is_20_and_serene_grace_doubles_it(self):
        """0 roll 19 passes, 1 roll 20 fails, 2 roll 99 fails; Serene Grace (user): 3 roll 39 passes, 4 roll 40 fails;
        5 roll 0 passes; 6, 7 Serene Grace roll 20 / 0 pass. v = 1 (par) on every lane."""
        grace = {'ability': [((0, 0), SERENEGRACE)]}
        lanes = [(TRIATTACK, {})] * 3 + [(TRIATTACK, grace)] * 2 + [(TRIATTACK, {})] + [(TRIATTACK, grace)] * 2
        s = self.play(self.build(lanes), self.chance(N, power=1, secondary=[19, 20, 99, 39, 40, 0, 20, 0]))
        self.assertEqual(self.at(s, 'status', 1).tolist(), [PAR, NONE_, NONE_, PAR, NONE_, PAR, PAR, PAR])

    def test_admission_is_the_existing_law(self):
        """Roll 0 (passes) on every lane; (draw, condition) -> side 1 status."""
        from gpu_engine.weather import SUN
        sun = {'weather': [((), SUN)], 'weather_counter': [((), 5)]}
        cases = [(0, foe_type(FIRE), NONE_), (1, foe_type(FIRE), PAR), (2, foe_type(ICE), NONE_), (0, foe_type(ICE), BRN),
                 (2, sun, NONE_), (0, sun, BRN), (0, foe(status=PAR), PAR), (2, foe(status=BRN), BRN),
                 (0, foe(ability=SHIELDDUST), NONE_), (1, foe(ability=LIMBER), NONE_), (0, foe(ability=WATERVEIL), NONE_),
                 (2, foe(ability=MAGMAARMOR), NONE_), (0, foe(ability=LIMBER), BRN), (0, SUB(200), NONE_),
                 (0, {'safeguard_counter': [((1,), 5)]}, NONE_), (0, PROTECTS, NONE_), (0, EVADES, NONE_),
                 (0, foe_type(GHOST), NONE_)]
        n = len(cases)
        acc = [99 if edits is EVADES else 0 for _, edits, _ in cases]
        s = self.play(self.build([(TRIATTACK, e) for _, e, _ in cases]),
                      self.chance(n, accuracy=acc, power=[v for v, _, _ in cases], secondary=0))
        self.assertEqual(self.at(s, 'status', 1).tolist(), [want for _, _, want in cases])

    def test_synchronize_reflects_brn_and_par_only(self):
        sync = foe(ability=SYNCHRONIZE)
        s = self.play(self.build([(TRIATTACK, sync)] * 3 + [(TRIATTACK, {})] * 5),
                      self.chance(N, power=[0, 1, 2, 0, 1, 2, 0, 0], secondary=0))
        self.assertEqual(self.at(s, 'status', 1)[:3].tolist(), [BRN, PAR, FRZ])
        self.assertEqual(self.at(s, 'status', 0)[:6].tolist(), [BRN, PAR, NONE_, NONE_, NONE_, NONE_])

    def test_a_failed_secondary_reads_no_draw(self):
        """Roll 99 (fails): the whole state is the same under any random_power column."""
        import jax.numpy as j
        state = self.build([(TRIATTACK, {}), (TRIATTACK, SUB(200)), (TRIATTACK, foe(ability=SYNCHRONIZE)),
                            (TRIATTACK, PROTECTS)] * 2)
        x = self.play(state, self.chance(N, power=0, secondary=99))
        y = self.play(state, self.chance(N, secondary=99)._replace(random_power=j.asarray(
            (np.arange(2 * N, dtype=np.int32).reshape(N, 2) * 1777 + 1) % 30300)))
        for field in x._fields:
            with self.subTest(field=field):
                np.testing.assert_array_equal(np.asarray(getattr(x, field)), np.asarray(getattr(y, field)))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ChanceReadTests(W15Harness, unittest.TestCase):
    def test_the_heal_branch_reads_neither_the_crit_nor_the_damage_roll(self):
        """Present heal lanes are the same state under every crit / damage-roll column (no lane pauses)."""
        lanes = [(PRESENT, foe(hp=200)), (PRESENT, {}), (PRESENT, merge(foe(hp=200), SUB(80))), (PRESENT, foe(hp=1)),
                 (PRESENT, merge(foe(hp=200), foe_move(COUNTER))), (PRESENT, foe(hp=319)),
                 (PRESENT, merge(foe(hp=200), foe_type(GHOST))), (PRESENT, foe(hp=100, max_hp=300))]
        state = self.build(lanes)
        base = self.play(state, self.chance(N, crit=15, roll=15, power=[0, 1, 0, 1, 0, 1, 0, 10]))
        self.assertFalse(np.asarray(base.pending_residual).any())
        for crit, roll in ((0, 0), (0, 15), (15, 0), (7, 9)):
            other = self.play(state, self.chance(N, crit=crit, roll=roll, power=[0, 1, 0, 1, 0, 1, 0, 10]))
            for field in base._fields:
                with self.subTest(crit=crit, roll=roll, field=field):
                    np.testing.assert_array_equal(np.asarray(getattr(base, field)), np.asarray(getattr(other, field)))

    def test_the_damage_bands_read_the_crit(self):
        """Control: Magnitude and Present damage bands DO read the crit column (crit 0 differs from 15)."""
        lanes = [(MAGNITUDE, {})] * 4 + [(PRESENT, {})] * 4
        state = self.build(lanes)
        power = [0, 50, 99, 30, 2, 6, 9, 5]
        a = self.at(self.play(state, self.chance(N, crit=15, power=power)), 'hp', 1)
        b = self.at(self.play(state, self.chance(N, crit=0, power=power)), 'hp', 1)
        self.assertTrue((b < a).all(), (a, b))

    def test_other_moves_ignore_the_stream(self):
        import jax.numpy as j
        state = self.build([(TACKLE, {}), (SPLASH, {}), (TACKLE, SUB(30)), (PROTECT, {})] * 2)
        x = self.play(state, self.chance(N, power=0))
        y = self.play(state, self.chance(N)._replace(random_power=j.asarray(
            np.arange(2 * N, dtype=np.int32).reshape(N, 2) * 1777 % 30300)))
        for field in x._fields:
            with self.subTest(field=field):
                np.testing.assert_array_equal(np.asarray(getattr(x, field)), np.asarray(getattr(y, field)))

    def test_a_table_without_the_rows_keeps_the_static_moves(self):
        """MoveTable.random_power None (an older table): Tackle lanes are unchanged and no secondary call raises."""
        state = self.build([(TACKLE, {}), (TRIATTACK, {})] * 4)
        a = self.play(state, self.chance(N, power=0, secondary=0))
        b = self.play(state, self.chance(N, power=0, secondary=0), table=self.table._replace(random_power=None))
        np.testing.assert_array_equal(self.at(a, 'hp', 1)[0::2], self.at(b, 'hp', 1)[0::2])
        # Without the rows Tri Attack has its static chance 0: no status.
        self.assertEqual(self.at(b, 'status', 1)[1::2].tolist(), [NONE_] * 4)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SecondaryRowsUnchangedTests(unittest.TestCase):
    """secondary.apply with and without the random_power table on other rows (Thunderbolt 10% par, Ice Beam 10% frz):
    bitwise the same state for every roll and draw."""
    def test_static_rows_are_unchanged(self):
        import jax.numpy as j
        from gpu_engine import random_power, secondary
        from gpu_engine.state import empty_state
        meta = transition_metadata()
        names = [*meta['vocabulary']['moves'], 'thunderbolt', 'icebeam']
        meta['vocabulary'] = dict(meta['vocabulary'], moves=names)
        meta['moves'] = [*meta['moves'], dict(id='thunderbolt', base_power=95, type=4, source_type='Electric',
                         category='Special', pp=15, accuracy=100, priority=0, flags={'protect': 1}),
                         dict(id='icebeam', base_power=95, type=ICE, source_type='Ice', category='Special', pp=10,
                              accuracy=100, priority=0, flags={'protect': 1})]
        table, rp = secondary.from_metadata(meta), random_power.from_metadata(meta)
        n = 16
        s = empty_state(n, seed=15)
        s = s._replace(hp=j.full_like(s.hp, 100), max_hp=j.full_like(s.max_hp, 100))
        side = j.zeros(n, j.int32)
        move = j.asarray([names.index('thunderbolt'), names.index('icebeam')] * 8, j.int32)
        roll = j.asarray(np.arange(n) * 7 % 100, j.int32)
        draw = j.asarray(np.arange(n) * 1777 % 30300, j.int32)
        a = secondary.apply(s, side, move, roll, table, eligible=j.ones(n, bool))
        b = secondary.apply(s, side, move, roll, table, eligible=j.ones(n, bool), random_power_table=rp,
                            random_power_draw=draw)
        for field in a._fields:
            np.testing.assert_array_equal(np.asarray(getattr(a, field)), np.asarray(getattr(b, field)))
        with self.assertRaises(ValueError):
            secondary.apply(s, side, move, roll, table, eligible=j.ones(n, bool), random_power_table=rp)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class SuspendedReplayTests(W15Harness, unittest.TestCase):
    """Mutation negative 'resumed turn using a fresh draw': side 0 Baton Passes, side 1's Magnitude stays queued, the turn
    pauses; the resuming step (side 0 passes to bench slot 1) runs the queued Magnitude on the saved copy. Lanes 0-3
    pause; lane 4 (Splash) does not."""
    LANES = [(BATONPASS, foe_move(MAGNITUDE))] * 4 + [(SPLASH, foe_move(MAGNITUDE))]
    A = np.asarray([[0, 0], [0, 99], [0, 50], [0, 5], [0, 7]], np.int32)
    B = np.asarray([[0, 99], [0, 0], [0, 5], [0, 50], [0, 9]], np.int32)

    def test_the_resumed_magnitude_reads_the_saved_copy(self):
        import jax.numpy as j
        paused = self.play(self.build(self.LANES), self.chance(5, power=self.A))
        self.assertEqual(np.asarray(paused.pending_residual).tolist(), [True] * 4 + [False])
        mask = np.asarray([True] * 4 + [False])[:, None]
        np.testing.assert_array_equal(np.asarray(paused.random_power_draws), np.where(mask, self.A, 0))
        actions = [[4, 0]] * 4 + [[0, 0]]
        resumed = self.play(paused, self.chance(5, power=self.B), actions=actions)
        swapped = self.play(paused._replace(random_power_draws=j.asarray(np.where(mask, self.B, 0))),
                            self.chance(5, power=self.A), actions=actions)
        # Reference: the same Magnitude on a fresh turn (side 0 Splash, mon 0 identical to the entrant).
        ref = lambda draws:self.at(self.play(self.build([(SPLASH, foe_move(MAGNITUDE))] * 4),
                                             self.chance(4, power=draws[:4])), 'hp', 0)
        self.assertEqual(np.asarray(resumed.hp)[:4, 0, 1].tolist(), ref(self.A).tolist())
        self.assertEqual(np.asarray(swapped.hp)[:4, 0, 1].tolist(), ref(self.B).tolist())
        self.assertNotEqual(np.asarray(resumed.hp)[:4, 0, 1].tolist(), np.asarray(swapped.hp)[:4, 0, 1].tolist())


class PlannerPredicateTests(unittest.TestCase):
    """Per-seat refinement on host tables (no pins, no JAX)."""
    T = {'formula_moves': {'psywave': [False, True, False, False, False, False]},
         'random_power': {'magnitude': [False, False, True, False, False, False],
                          'present': [False, False, False, True, False, False],
                          'tri_attack': [False, False, False, False, True, False]}}

    def test_refined_observations_per_seat(self):
        """Psywave 1, Magnitude 2, Present 3, Tri Attack 4, Tackle 5. Mutation negative 'planner omitting triattack':
        {4} must declare modulo 3."""
        from gpu_engine import chance_consumers, phase_d_chance
        from gpu_engine.finite_law import Observation
        mod = lambda k:Observation('modulo', k)
        for planner in (chance_consumers, phase_d_chance):
            with self.subTest(planner=planner.__name__):
                f = planner._random_power_observations
                self.assertEqual(f(self.T, [{2}, {5}]), ((mod(100),), ()))
                self.assertEqual(f(self.T, [{5}, {3}]), ((), (mod(10),)))
                self.assertEqual(f(self.T, [{4}, set()]), ((mod(3),), ()))
                self.assertEqual(f(self.T, [{1}, {1}]), ((mod(101),), (mod(101),)))
                self.assertEqual(f(self.T, [{1, 2, 3, 4}, {5}]), ((mod(101), mod(100), mod(10), mod(3)), ()))
                self.assertEqual(f(self.T, [{3, 4}, {2, 1}]), ((mod(10), mod(3)), (mod(101), mod(100))))
                self.assertEqual(planner._random_power_seats(self.T, [{4}, {5}]), (True, False))
                self.assertEqual(planner._random_power_seats(self.T, [{5}, {2}]), (False, True))
                self.assertEqual(f({}, [{2}, {3}]), ((), ()))
                self.assertTrue(planner._random_power_damage(self.T, 2))
                self.assertTrue(planner._random_power_damage(self.T, 3))
                self.assertFalse(planner._random_power_damage(self.T, 4))
                self.assertTrue(planner._tri_attack(self.T, 4))
                self.assertFalse(planner._tri_attack(self.T, 2))
                self.assertEqual((planner.TRI_ATTACK_CHANCE, planner.TRI_ATTACK_STATUSES), (20, (BRN, PAR, FRZ)))
                # W03b's constant is kept (its tests name it); the Psywave-only partition is not reused for the others.
                self.assertEqual(planner.RANDOM_POWER_OBSERVATION, mod(101))

    def test_the_planners_constants_equal_the_module(self):
        from gpu_engine import chance_consumers, phase_d_chance, random_power
        for planner in (chance_consumers, phase_d_chance):
            self.assertEqual(planner.MAGNITUDE_OBSERVATION.argument, random_power.MAGNITUDE_MODULUS)
            self.assertEqual(planner.PRESENT_OBSERVATION.argument, random_power.PRESENT_MODULUS)
            self.assertEqual(planner.TRI_ATTACK_OBSERVATION.argument, len(random_power.TRI_ATTACK_STATUSES))
            self.assertEqual({planner.MAGNITUDE_OBSERVATION.kind, planner.PRESENT_OBSERVATION.kind,
                              planner.TRI_ATTACK_OBSERVATION.kind}, {'modulo'})
            self.assertEqual(planner.TRI_ATTACK_CHANCE, random_power.TRI_ATTACK_CHANCE)
            self.assertEqual(planner.TRI_ATTACK_STATUSES, tuple(random_power.TRI_ATTACK_STATUSES))

    def test_refined_partitions_are_exact(self):
        """Every combination of the four moduli partitions the bound into equal cells, each cell constant on every
        reader's decoded value (the bound 30300 = lcm(100, 10, 101, 3))."""
        from fractions import Fraction
        from itertools import combinations
        from gpu_engine.finite_law import Observation, partition
        moduli = (101, 100, 10, 3)
        for k in range(1, 5):
            for combo in combinations(moduli, k):
                with self.subTest(combo=combo):
                    lcm = int(np.lcm.reduce(combo))
                    cells = partition(30300, tuple(Observation('modulo', m) for m in combo))
                    self.assertEqual(len(cells), lcm)
                    self.assertEqual({c.mass for c in cells}, {Fraction(1, lcm)})
                    for cell in list(cells)[:50]:
                        for m in combo:
                            self.assertEqual(len({v % m for v in cell.members}), 1)

    def test_the_psywave_only_partition_is_not_exact_for_the_others(self):
        """Negative control for the addendum: the 101-cell Psywave partition merges draws with different Magnitude bands,
        Present bands and Tri Attack statuses."""
        from gpu_engine.finite_law import Observation, partition
        cells = partition(30300, (Observation('modulo', 101),))
        self.assertTrue(any(len({magnitude_power(v) for v in c.members}) > 1 for c in cells))
        self.assertTrue(any(len({present_power(v) for v in c.members}) > 1 for c in cells))
        self.assertTrue(any(len({v % 3 for v in c.members}) > 1 for c in cells))

    def test_suspended_root_predicates_cover_the_four_readers(self):
        from gpu_engine import conditional_law
        party = lambda move:[[move, 0, 0, 0]] + [[5, 0, 0, 0]] * 5
        queued = lambda actor, active, moves:{'queued_actor': actor, 'active': active, 'moves': moves}
        for move in (1, 2, 3, 4):
            with self.subTest(move=move):
                self.assertTrue(conditional_law._saved_random_power_reachable(self.T, {'moves': [party(5), party(move)]}))
                self.assertTrue(conditional_law._queued_random_power_reachable(self.T, queued(1, [0, 0], [party(5), party(move)])))
                # Wrong seat / replacement chain / table without the families.
                self.assertFalse(conditional_law._queued_random_power_reachable(self.T, queued(0, [0, 0], [party(5), party(move)])))
                self.assertFalse(conditional_law._queued_random_power_reachable(self.T, queued(-1, [0, 0], [party(5), party(move)])))
                self.assertFalse(conditional_law._queued_random_power_reachable({}, queued(1, [0, 0], [party(5), party(move)])))
        self.assertFalse(conditional_law._saved_random_power_reachable(self.T, {'moves': [party(5), party(5)]}))
        # Only Psywave in the table (W03b's shape): the other rows are not readers.
        psy = {'formula_moves': self.T['formula_moves']}
        self.assertFalse(conditional_law._queued_random_power_reachable(psy, queued(1, [0, 0], [party(5), party(2)])))
        source = (ROOT / 'gpu_engine' / 'conditional_law.py').read_text(encoding='utf-8')
        # W15 amendment: renamed with no compatibility alias (VERDICT-W03b section 3).
        self.assertIn('refuse("SAVED_RANDOM_POWER_QUEUED_MOVE"', source)
        self.assertNotIn('refuse("SAVED_RANDOM_POWER_QUEUED_PSYWAVE"', source)
        self.assertEqual(source.count('refuse("SAVED_RANDOM_POWER_QUEUED_'), 1)
        # W15 clearance: the private predicate is renamed too, with no compatibility alias left behind.
        self.assertFalse(hasattr(conditional_law, '_queued_psywave_reachable'))
        self.assertNotIn('_queued_psywave_reachable', source)
        self.assertEqual(source.count('def _queued_random_power_reachable('), 1)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PlannerDeclarationTests(unittest.TestCase):
    """Through the real planners (W03b's PlannerDeclarationTests construction). Like W03b's, these return
    CONSUMER_SOURCE_DRIFT / CONSUMER_DOMAIN_DRIFT until the runner refreshes the planners' pins for this batch's edits."""
    @classmethod
    def setUpClass(cls):
        from functools import partial
        from gpu_engine import chance_consumers, formula_moves, future_state, phase_d_chance, random_power
        from gpu_engine.finite_law import COORDINATES, Observation, partition
        from test_gpu_engine_chance_consumers import fixture, table
        from test_gpu_engine_future_state import FAKE
        cls.planners = (chance_consumers, phase_d_chance)
        cls.formula, cls.rp, cls.mapping = formula_moves, random_power, future_state
        # finite_law.partition is a plain module function: stored bare on the class it would bind as a method and
        # receive the test instance as an extra first argument (W03b's fixture correction, applied here too).
        cls.COORDINATES, cls.Observation, cls.partition = COORDINATES, Observation, staticmethod(partition)
        cls.fixture, cls.table = staticmethod(fixture), staticmethod(table)
        cls.construct = staticmethod(partial(future_state.native_input_from_jax, module=FAKE))

    def plan(self, planner, side0, side1='splash', *, slot1_0=None, slot1_1=None, callable_=True):
        """side0 / side1: the move each seat's active uses. If the seat's active already holds that move (the fixture
        moveset is tackle / splash / growl / recover, so seat 0's Tackle is slot 0 and seat 1's Splash is slot 1), that
        existing slot is selected; otherwise the move is written into slot 0 and slot 0 is selected. slot1_0 / slot1_1 put
        a second move in seat 0's / seat 1's slot 1 (the Sleep Talk callable) first. Each selected move must occupy
        exactly one slot of its moveset (future_state refuses DUPLICATE_MOVE_ID otherwise; W03b's fixture correction)."""
        from unittest.mock import patch
        data, meta = self.fixture()
        names = meta['vocabulary']['moves']
        for extra in ('psywave', 'magnitude', 'present', 'triattack'):
            if extra not in names:
                names += [extra]
        actions = []
        for seat, move, slot1 in ((0, side0, slot1_0), (1, side1, slot1_1)):
            held = data['moves'][seat][0]
            if slot1 is not None:
                held[1] = names.index(slot1)
            index = names.index(move)
            if index in held:
                slot = held.index(index)
            else:
                held[0] = index
                slot = 0
            self.assertEqual(held.count(index), 1, (seat, held))
            actions.append(slot)
        t = self.table(meta)
        for name, power, accuracy in (('psywave', 0, 80), ('magnitude', 0, 100), ('present', 0, 90), ('triattack', 80, 100)):
            i = names.index(name)
            t['power'][i], t['accuracy'][i] = power, accuracy
            t['sleep_talk']['callable'][i] = callable_
        vocabulary = {'vocabulary': dict(moves=names)}
        real = self.formula.from_metadata(vocabulary)
        t['formula_moves'] = {field: np.asarray(getattr(real, field)).tolist() for field in real._fields}
        rows = self.rp.from_metadata(vocabulary)
        t['random_power'] = {field: np.asarray(getattr(rows, field)).tolist() for field in rows._fields}
        with patch.object(self.mapping, 'native_input_from_jax', side_effect=self.construct):
            return planner.plan_for_state(data, None, tuple(actions), t, meta, cap=100_000_000)

    def axis(self, plan, name):
        return next(a for a in plan.axes if a.coordinate == name)

    def assert_declared(self, plan, seat, *moduli):
        from fractions import Fraction
        axis = self.axis(plan, f'random_power.{seat}')
        self.assertEqual(axis.observations, tuple(self.Observation('modulo', m) for m in moduli))
        cells = self.partition(dict(self.COORDINATES)[f'random_power.{seat}'], axis.observations)
        lcm = int(np.lcm.reduce(moduli))
        self.assertEqual((len(cells), {c.mass for c in cells}), (lcm, {Fraction(1, lcm)}))

    def assert_inactive(self, plan, seat):
        axis = self.axis(plan, f'random_power.{seat}')
        self.assertEqual(axis.observations, ())
        self.assertIn('No Psywave, Magnitude, Present or Tri Attack', axis.inactive_reason)

    def test_each_member_declares_its_own_seat_both_orders(self):
        for planner in self.planners:
            for move, modulus in (('magnitude', 100), ('present', 10), ('triattack', 3)):
                with self.subTest(planner=planner.__name__, move=move):
                    plan = self.plan(planner, move)
                    self.assertIsInstance(plan, planner.ConsumerPlan, plan)
                    self.assert_declared(plan, 0, modulus)
                    self.assert_inactive(plan, 1)
                    other = self.plan(planner, 'tackle', move)
                    self.assertIsInstance(other, planner.ConsumerPlan, other)
                    self.assert_declared(other, 1, modulus)
                    self.assert_inactive(other, 0)

    def test_tri_attack_declares_its_secondary_thresholds(self):
        for planner in self.planners:
            with self.subTest(planner=planner.__name__):
                plan = self.plan(planner, 'triattack')
                self.assertIsInstance(plan, planner.ConsumerPlan, plan)
                obs = self.axis(plan, 'secondary.0').observations
                self.assertIn(self.Observation('less_than', 20), obs)
                self.assertIn(self.Observation('less_than', 40), obs)

    def test_sleep_talk_closure_refines_and_its_negative_control(self):
        for planner in self.planners:
            with self.subTest(planner=planner.__name__):
                called = self.plan(planner, 'sleeptalk', slot1_0='present')
                self.assertIsInstance(called, planner.ConsumerPlan, called)
                self.assert_declared(called, 0, 10)
                uncalled = self.plan(planner, 'sleeptalk', slot1_0='present', callable_=False)
                self.assertIsInstance(uncalled, planner.ConsumerPlan, uncalled)
                self.assert_inactive(uncalled, 0)
                both = self.plan(planner, 'psywave', 'sleeptalk', slot1_1='triattack')
                self.assertIsInstance(both, planner.ConsumerPlan, both)
                self.assert_declared(both, 0, 101)
                self.assert_declared(both, 1, 3)

    def test_only_the_closed_selected_set_refines(self):
        for planner in self.planners:
            with self.subTest(planner=planner.__name__):
                plan = self.plan(planner, 'psywave', slot1_0='magnitude', side1='splash')
                self.assertIsInstance(plan, planner.ConsumerPlan, plan)
                # Only the chosen slot is in the closed set without Sleep Talk / Encore: Psywave alone.
                self.assert_declared(plan, 0, 101)
                both = self.plan(planner, 'sleeptalk', slot1_0='magnitude')
                self.assertIsInstance(both, planner.ConsumerPlan, both)
                self.assert_declared(both, 0, 100)


# ---------------------------------------------------------------------------------------------------------------------
# W15 amendment controls (reviewer's first amendments). Nothing below has been run by its author.
# ---------------------------------------------------------------------------------------------------------------------
SLP = 5                                                    # gpu_engine/mechanics.py:16
SLEEPTALK = len(MOVES)                                     # appended by amend_metadata
PRESSURE = len(ABILITIES)                                  # appended by amend_metadata
ITEMS = ['_none', 'leftovers', 'lumberry']                 # W03's two items (test_gpu_engine_gen3_w03.py:252) + Lum Berry
LUM = ITEMS.index('lumberry')
FAST_FOE = {'stats': [((1, 0, 5), 400)]}                   # side 1 (Speed 400) acts before side 0 (Speed 301)


def amend_metadata():
    """W15's metadata plus Sleep Talk (a Status move with no flags; sleep_talk.from_metadata excludes it from its own
    callable slots by name), the Pressure ability and the Lum Berry item, appended so every earlier id is unchanged."""
    meta = transition_metadata()
    vocab = meta['vocabulary']
    assert vocab['items'] == ITEMS[:2], vocab['items']
    meta['vocabulary'] = dict(vocab, moves=[*vocab['moves'], 'sleeptalk'], abilities=[*vocab['abilities'], 'pressure'],
                              items=ITEMS)
    meta['moves'] = [*meta['moves'], dict(id='sleeptalk', base_power=0, type=NORMAL, source_type='Normal',
                                          category='Status', pp=10, accuracy=True, priority=0, flags={})]
    return meta


class AmendHarness(W15Harness):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.meta = amend_metadata()
        cls.table = cls.t.tables_from_metadata(cls.meta)

    def gated(self, n, *, power, secondary, thaw=99, paralysis=99):
        """chance() with side 1's thaw roll (draws[1][1]) and paralysis roll (draws[1][2]) per lane."""
        import jax.numpy as j
        base = self.chance(n, power=power, secondary=secondary)
        d = np.asarray(base.draws).copy()
        d[:, 1, 1] = np.broadcast_to(np.asarray(thaw, np.int32), (n,))
        d[:, 1, 2] = np.broadcast_to(np.asarray(paralysis, np.int32), (n,))
        return base._replace(draws=j.asarray(d))


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TriAttackClosurePlannerTests(unittest.TestCase):
    """Reviewer amendment 1a, both planners: after a Tri Attack that may burn, paralyse or freeze, the declared axes cover
    what follows in the same turn: the afflicted seat's thaw gate draws.{t}.1 < 20 and full-paralysis gate draws.{t}.2 < 25
    (it may still have to act), and the residual major-status order draws.1.9 (a burn enters the order-10 table at
    subOrder 6 beside the other seat's psn / brn / tox). Mirrors tests/test_gpu_engine_gen3_r1.py
    SecondaryChancePlannerTests.test_other_secondary_families_declare_the_later_draws_they_enable (Spark -> draws.1.2,
    Powder Snow -> draws.1.1) and tests/test_gpu_engine_chance_consumers.py
    test_synchronize_toxic_activates_both_sides_residual_status_coin: the Tri Attack user on seat 0 AND on seat 1, the user
    slower and faster (plan() assigns explicit speeds, the user's party 100 when slow and 400 when not, the target's 250,
    and asserts the order: the inherited fixture's 301 / 199 alone would leave seat 1 slower in both cases; the planners
    are order-free, so both orders must declare the same axes). The negative view blanks the tri_attack row (the pre-W15
    table): the follow-on axes go away. Like PlannerDeclarationTests these return CONSUMER_SOURCE_DRIFT /
    CONSUMER_DOMAIN_DRIFT until the planners' pins are refreshed."""
    @classmethod
    def setUpClass(cls):
        from functools import partial
        from gpu_engine import chance_consumers, future_state, phase_d_chance, random_power
        from gpu_engine.finite_law import Observation
        from test_gpu_engine_chance_consumers import fixture, table
        from test_gpu_engine_future_state import FAKE
        cls.planners = (chance_consumers, phase_d_chance)
        cls.rp, cls.mapping, cls.O = random_power, future_state, Observation
        cls.fixture, cls.table = staticmethod(fixture), staticmethod(table)
        cls.construct = staticmethod(partial(future_state.native_input_from_jax, module=FAKE))

    def plan(self, planner, user, *, slow, user_status=0, synchronize=False, rows=True):
        """Seat `user`'s active uses Tri Attack, the other seat's active Tackle (both slot 0, each the only slot holding
        its move; actions (0, 0)). slow: the user is the slower seat (asserted), otherwise the faster."""
        from unittest.mock import patch
        data, meta = self.fixture()
        names = meta['vocabulary']['moves']
        if 'triattack' not in names:
            names += ['triattack']
        abilities = meta['vocabulary']['abilities']
        if 'synchronize' not in abilities:
            abilities.append('synchronize')
        sync = abilities.index('synchronize')
        target = 1 - user
        active = data['active']
        data['moves'][user][active[user]][0] = names.index('triattack')
        data['moves'][target][active[target]][0] = names.index('tackle')
        for seat, move in ((user, 'triattack'), (target, 'tackle')):
            held = data['moves'][seat][active[seat]]
            self.assertEqual((held.index(names.index(move)), held.count(names.index(move))), (0, 1), (seat, held))
        # Explicit speeds for each chosen user (the inherited fixture's 301 / 199, test_gpu_engine_future_state.py:27,
        # would make seat 1 the slower seat in both cases): the user's whole party at SLOWER or FASTER, the target's at
        # the speed between them.
        SLOWER, BETWEEN, FASTER = 100, 250, 400
        for p in range(6):
            data['stats'][user][p][5] = SLOWER if slow else FASTER
            data['stats'][target][p][5] = BETWEEN
        user_speed = data['stats'][user][active[user]][5]
        target_speed = data['stats'][target][active[target]][5]
        if slow:
            self.assertLess(user_speed, target_speed)
        else:
            self.assertGreater(user_speed, target_speed)
        if user_status:
            data['status'][user][active[user]] = user_status
        if synchronize:
            data['ability'][target][active[target]] = sync
            data['base_ability'][target][active[target]] = sync
        t = self.table(meta)
        i = names.index('triattack')
        t['power'][i], t['accuracy'][i] = 80, 100
        t['secondary']['synchronize'][sync] = True
        real = self.rp.from_metadata({'vocabulary': dict(moves=names)})
        t['random_power'] = {field: np.asarray(getattr(real, field)).tolist() for field in real._fields}
        if not rows:
            t['random_power']['tri_attack'] = [False] * len(names)
        with patch.object(self.mapping, 'native_input_from_jax', side_effect=self.construct):
            plan = planner.plan_for_state(data, None, (0, 0), t, meta, cap=100_000_000)
        self.assertIsInstance(plan, planner.ConsumerPlan, getattr(plan, 'gaps', plan))
        return plan

    @staticmethod
    def obs(plan, coordinate):
        return next(a.observations for a in plan.axes if a.coordinate == coordinate)

    def cases(self):
        for planner in self.planners:
            for user in (0, 1):
                for slow in (False, True):
                    yield planner, user, slow

    def test_thaw_and_paralysis_gates_of_the_afflicted_seat_both_seats_both_orders(self):
        O = self.O
        for planner, user, slow in self.cases():
            target = 1 - user
            with self.subTest(planner=planner.__name__, user=user, slow=slow):
                plan = self.plan(planner, user, slow=slow)
                self.assertEqual(self.obs(plan, f'draws.{target}.1'), (O('less_than', 20),))
                self.assertEqual(self.obs(plan, f'draws.{target}.2'), (O('less_than', 25),))
                # The user's own gates stay closed (no status reaches it without Synchronize), and the residual coin needs
                # both seats statused.
                self.assertEqual(self.obs(plan, f'draws.{user}.1'), ())
                self.assertEqual(self.obs(plan, f'draws.{user}.2'), ())
                self.assertEqual(self.obs(plan, 'draws.1.9'), ())
                self.assertEqual(self.obs(plan, f'secondary.{user}'), (O('less_than', 20), O('less_than', 40)))
                before = self.plan(planner, user, slow=slow, rows=False)
                self.assertEqual(self.obs(before, f'draws.{target}.1'), ())
                self.assertEqual(self.obs(before, f'draws.{target}.2'), ())

    def test_a_tri_attack_burn_reaches_the_residual_status_order(self):
        """The user already poisoned (psn 3): a Tri Attack burn on the target makes both seats' order-10 status events
        reachable, so draws.1.9 is declared; without the tri_attack row it is not."""
        O = self.O
        for planner, user, slow in self.cases():
            with self.subTest(planner=planner.__name__, user=user, slow=slow):
                plan = self.plan(planner, user, slow=slow, user_status=3)
                self.assertEqual(self.obs(plan, 'draws.1.9'), (O('identity'),))
                before = self.plan(planner, user, slow=slow, user_status=3, rows=False)
                self.assertEqual(self.obs(before, 'draws.1.9'), ())

    def test_synchronize_reflects_the_burn_and_paralysis_onto_the_user(self):
        """The target holds Synchronize: brn / par reflect onto the user (frz does not, secondary.after_status_event), so the
        user's paralysis gate opens (it may act after the reflection), its thaw gate stays closed, and both seats can burn
        (draws.1.9). Negative: without the tri_attack row nothing is reflected."""
        O = self.O
        for planner, user, slow in self.cases():
            with self.subTest(planner=planner.__name__, user=user, slow=slow):
                plan = self.plan(planner, user, slow=slow, synchronize=True)
                self.assertEqual(self.obs(plan, f'draws.{user}.2'), (O('less_than', 25),))
                self.assertEqual(self.obs(plan, f'draws.{user}.1'), ())
                self.assertEqual(self.obs(plan, 'draws.1.9'), (O('identity'),))
                before = self.plan(planner, user, slow=slow, synchronize=True, rows=False)
                self.assertEqual(self.obs(before, f'draws.{user}.2'), ())
                self.assertEqual(self.obs(before, 'draws.1.9'), ())


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TriAttackFollowOnTests(AmendHarness, unittest.TestCase):
    """Reviewer amendments 1a / 1b in the step: what follows a Tri Attack status in the same turn."""

    def test_the_afflicted_seats_thaw_and_paralysis_gates_both_orders(self):
        """Side 1 Tackles. Side 0 faster (lanes 0-5): 0 frz, thaw roll 99 -> frozen, no Tackle; 1 frz, thaw roll 0 -> thaws
        and Tackles; 2 par, paralysis roll 0 -> fully paralysed; 3 par, roll 99 -> Tackles; 4 brn -> Tackles; 5 the
        secondary fails (roll 99) -> Tackles. Side 1 faster (lanes 6-7): it Tackles before the status lands, so the same
        rolls stop nothing (frz with thaw 99, par with paralysis 0)."""
        lanes = [(TRIATTACK, foe_move(TACKLE))] * 6 + [(TRIATTACK, merge(foe_move(TACKLE), FAST_FOE))] * 2
        s = self.play(self.build(lanes), self.gated(N, power=[2, 2, 1, 1, 0, 0, 2, 1], secondary=[0, 0, 0, 0, 0, 99, 0, 0],
                                                    thaw=[99, 0, 99, 99, 99, 99, 99, 99],
                                                    paralysis=[99, 99, 0, 99, 99, 99, 99, 0]))
        self.assertEqual(self.at(s, 'status', 1).tolist(), [FRZ, NONE_, PAR, PAR, BRN, NONE_, FRZ, PAR])
        tackled = (self.at(s, 'hp', 0) < 320).tolist()
        self.assertEqual(tackled, [False, True, False, True, True, True, True, True])

    def test_lum_berry_and_synchronize_after_the_status_and_the_burn_residual(self):
        """Side 1 Splashes; side 0's secondary passes (roll 0) unless stated. Side 1:
        0 Lum, v0 brn -> cured, Lum consumed; 1 Lum, v1 par -> cured; 2 Lum, v2 frz -> cured; 3 no item, v0 -> brn and the
        residual burn floor(320 / 8) = 40; 4 Lum, the secondary fails -> no status, Lum kept;
        5 Synchronize + Lum, v0 -> brn reflected onto side 0 first, then side 1's Lum cures side 1 (after_status_event:
        reflect, then each event's Lum); side 0 takes the 40 burn residual; 6 Synchronize, side 0 holds Lum, v1 -> par
        reflected and side 0's Lum cures it; side 1 stays par; 7 Synchronize, v2 -> frz is not reflected."""
        sync = foe(ability=SYNCHRONIZE)
        lanes = [(TRIATTACK, foe(item=LUM))] * 3 + [(TRIATTACK, {}), (TRIATTACK, foe(item=LUM)),
                 (TRIATTACK, foe(ability=SYNCHRONIZE, item=LUM)), (TRIATTACK, merge(sync, {'item': [((0, 0), LUM)]})),
                 (TRIATTACK, sync)]
        s = self.play(self.build(lanes), self.chance(N, power=[0, 1, 2, 0, 0, 0, 1, 2], secondary=[0, 0, 0, 0, 99, 0, 0, 0]))
        self.assertEqual(self.at(s, 'status', 1).tolist(), [NONE_, NONE_, NONE_, BRN, NONE_, NONE_, PAR, FRZ])
        self.assertEqual(self.at(s, 'item', 1).tolist(), [0, 0, 0, 0, LUM, 0, 0, 0])
        self.assertEqual(self.at(s, 'status', 0).tolist(), [NONE_] * 5 + [BRN, NONE_, NONE_])
        self.assertEqual(self.at(s, 'item', 0).tolist(), [0] * N)
        h1, h0 = self.at(s, 'hp', 1), self.at(s, 'hp', 0)
        # Lane 4 is Tri Attack's damage alone; a held Lum, Synchronize and the secondary roll do not change it.
        self.assertTrue(h1[4] < 320)
        self.assertEqual(h1[3], h1[4] - 40)                       # the burn residual after the move (order-10 table)
        for lane in (0, 1, 2, 5, 6, 7):
            with self.subTest(lane=lane):
                self.assertEqual(h1[lane], h1[4])                  # cured before the residual, or par / frz (no residual)
        self.assertEqual(h0.tolist(), [320] * 5 + [280, 320, 320])


class PressureCalledMoveSourceTests(unittest.TestCase):
    """Reviewer amendment 1c, source level (no JAX): the three members target the foe for Pressure (pressure.NON_FOE_MOVES
    excludes them; Sleep Talk itself is in it), and the step charges a called move's Pressure extra to the CALLER's slot
    (W03b's SleepTalkControlTests already pins those lines for Psywave; this pins the members' table side).
    Simulator: Magnitude target allAdjacent (data/moves.ts:10935), Present and Tri Attack target normal (:13946, :19868);
    sim/pokemon.ts:830-838 / :842-858 put the foe in targets, :867-876 keep pressureTargets = targets; useMoveInner deducts
    the extra from callerMoveForPressure || move (data/mods/gen3/scripts.ts:198-209), i.e. from Sleep Talk."""
    def test_the_members_are_foe_targeting_and_sleep_talk_is_not(self):
        pressure = ast.parse((ROOT / 'gpu_engine' / 'pressure.py').read_text(encoding='utf-8'))
        node = next(n for n in pressure.body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'NON_FOE_MOVES' for t in n.targets))
        non_foe = set(node.value.args[0].func.value.value.split())
        for name in ('magnitude', 'present', 'triattack'):
            self.assertNotIn(name, non_foe)
        self.assertIn('sleeptalk', non_foe)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class PressureCalledMoveTests(AmendHarness, unittest.TestCase):
    """Reviewer amendment 1c through the step: side 0 asleep (status_counter 4, so it stays asleep this turn) uses Sleep
    Talk from slot 0; slot 1 holds the member (slots 2-3 Splash), and the Sleep Talk roll 0 picks the first callable slot,
    slot 1. Pressure on side 1 charges ONE extra PP to Sleep Talk's slot (10 - 1 - 1 = 8) and none to the called move's
    slot (10); without Pressure Sleep Talk pays 1 (9). Lane 6: Sleep Talk calls Splash (not foe-targeting) into Pressure:
    9. Lane 7 (control): an awake Magnitude used directly into Pressure pays 2 from its own slot (8)."""
    def test_the_extra_pp_is_charged_to_sleep_talk_not_to_the_called_move(self):
        sleeping = {'status': [((0, 0), SLP)], 'status_counter': [((0, 0), 4)]}
        pressured = foe(ability=PRESSURE)
        called = lambda move:{'moves': [((0, 0, 1), move)]}
        lanes = []
        for move in (MAGNITUDE, PRESENT, TRIATTACK):
            lanes += [(SLEEPTALK, merge(sleeping, called(move), pressured)), (SLEEPTALK, merge(sleeping, called(move)))]
        lanes += [(SLEEPTALK, merge(sleeping, pressured)), (MAGNITUDE, pressured)]
        s = self.play(self.build(lanes), self.chance(N, power=[50, 50, 2, 2, 1, 1, 0, 50]))
        pp = np.asarray(s.pp)[:, 0, 0]
        self.assertEqual(pp[:, 0].tolist(), [8, 9, 8, 9, 8, 9, 9, 8])
        self.assertEqual(pp[:, 1].tolist(), [10] * N)
        # The called member executed (Magnitude band 70, Present band 40, Tri Attack 80; the secondary roll is 99).
        hit = (self.at(s, 'hp', 1) < 320).tolist()
        self.assertEqual(hit, [True] * 6 + [False, True])
        self.assertEqual(self.at(s, 'status', 0).tolist()[:7], [SLP] * 7)


class ChanceHookMappingTests(unittest.TestCase):
    """Reviewer amendment 3 (source level; no Node run): gpu_engine/chance_hooks.cjs maps Magnitude's random(100), Present's
    random(10) and Tri Attack's sample(['brn','par','frz']) to the acting side's random_power column, as W03b mapped
    Psywave (tests/test_gpu_engine_gen3_w03b.py AdapterTests / test_adapter_reads_the_users_seat_whoever_called_psywave):
    actor seat(this), the stream-absent refusal, one 'random_power' role per side per nonce, and the engine's decode."""
    @classmethod
    def setUpClass(cls):
        cls.source = (ROOT / 'gpu_engine' / 'chance_hooks.cjs').read_text(encoding='utf-8')

    def branch(self, head, until):
        start = self.source.index(head)
        return self.source[start:self.source.index(until, start)]

    def test_constants_and_the_unchanged_psywave_branch(self):
        self.assertIn("const RANDOM_POWER_BOUND=30300,PSYWAVE_MIN=50,PSYWAVE_SPAN=101;", self.source)
        self.assertIn("const MAGNITUDE_SPAN=100,PRESENT_SPAN=10,TRI_ATTACK_STATUSES=['brn','par','frz'];", self.source)
        self.assertIn("return PSYWAVE_MIN+take(c,'random_power',s,c.random_power[s])%PSYWAVE_SPAN;", self.source)
        # The engine's decode (random_power.py; read as text, no JAX): the same moduli and the same status order.
        engine = (ROOT / 'gpu_engine' / 'random_power.py').read_text(encoding='utf-8')
        for line in ('MAGNITUDE_MODULUS = 100', 'PRESENT_MODULUS = 10', 'TRI_ATTACK_STATUSES = (m.BRN, m.PAR, m.FRZ)',
                     'RANDOM_POWER_BOUND = 30300'):
            self.assertIn(line, engine)

    def test_each_member_reads_only_the_acting_sides_column(self):
        heads = ("if(m===MAGNITUDE_SPAN&&n===undefined&&this.activeMove?.id==='magnitude'&&from.includes('onModifyMove')){",
                 "if(m===PRESENT_SPAN&&n===undefined&&this.activeMove?.id==='present'&&from.includes('onModifyMove')){",
                 "if(this.activeMove?.id==='triattack'&&items.length===TRI_ATTACK_STATUSES.length")
        returns = ("return take(c,'random_power',s,c.random_power[s])%MAGNITUDE_SPAN;",
                   "return take(c,'random_power',s,c.random_power[s])%PRESENT_SPAN;",
                   "return items[take(c,'random_power',s,c.random_power[s])%TRI_ATTACK_STATUSES.length];")
        for head, ret in zip(heads, returns):
            with self.subTest(head=head[:60]):
                body = self.branch(head, ret) + ret
                self.assertIn("if(!Array.isArray(c.random_power))return unknown('RANDOM_POWER_STREAM_ABSENT',{side:s});", body)
                for absent in ('sleep_talk', 'secondary[', '1-s', 'foe', 'level'):
                    self.assertNotIn(absent, body)
        self.assertIn("&&items.join()===TRI_ATTACK_STATUSES.join()&&caller().includes('onHit')){", self.source)

    def test_branch_placement(self):
        """Magnitude / Present sit in Battle.prototype.random after Psywave and before the generic unknown('RANDOM');
        Tri Attack sits in Battle.prototype.sample after Sleep Talk's pick and before unknown('SAMPLE')."""
        rand = self.source.index('Battle.prototype.random=function(m,n){')
        sample = self.source.index('Battle.prototype.sample=function(items){')
        psy = self.source.index("this.activeMove?.id==='psywave'&&from.includes('damageCallback')")
        mag = self.source.index("this.activeMove?.id==='magnitude'")
        pre = self.source.index("this.activeMove?.id==='present'")
        tri = self.source.index("this.activeMove?.id==='triattack'")
        self.assertTrue(rand < psy < mag < pre < self.source.index("return unknown('RANDOM',{from,m,n", rand) < sample)
        # The generic refusal anchor is the call itself, which both layouts share; the W05 layout reaches it through the
        # [2,5] count guard instead of a bare return (see test_sample_tail_layouts).
        self.assertTrue(sample < self.source.index("this.activeMove?.id==='sleeptalk'", sample) < tri
                        < self.source.index(SAMPLE_REFUSAL, sample))

    def test_sample_tail_layouts(self):
        """Battle.prototype.sample's last statement. Historical (pre-W05) layout: a bare generic refusal. Current (W05)
        layout: the same refusal behind the [2,5] hit-count sample only (tape v6 appended multihit bank, column 0)."""
        # The two reviewed literals differ only by the count guard in front of the unchanged refusal call.
        self.assertEqual(K_SAMPLE_TAIL, 'return ' + SAMPLE_REFUSAL + ';')
        self.assertEqual(W05_SAMPLE_TAIL, 'return ' + W05_COUNT_GUARD + SAMPLE_REFUSAL + ';')
        sample = self.source.index('Battle.prototype.sample=function(items){')
        tail = self.source.index(W05_SAMPLE_TAIL, sample)
        tri = self.source.index("this.activeMove?.id==='triattack'", sample)
        self.assertTrue(sample < tri < tail)
        # The tail closes sample: the next statement is the end of the function.
        self.assertTrue(self.source[tail + len(W05_SAMPLE_TAIL):].lstrip().startswith('};'))
        # The bare historical tail is gone, so every sample that reaches the end is either the count draw or refused.
        self.assertNotIn(K_SAMPLE_TAIL, self.source)
        self.assertEqual(self.source.count("unknown('SAMPLE'"), 1)
        # The guard admits only the range-count sample [2,2,2,3,3,3,4,5] taken from tryMoveHit on a range multihit move.
        self.assertIn("const MULTIHIT_HIT_SAMPLE=Object.freeze([2,2,2,3,3,3,4,5]);", self.source)
        guard = self.branch('function countSample(b,items){', 'function multihitCount(b,c,s){')
        for part in ('Array.isArray(b.activeMove?.multihit)', 'items.length===MULTIHIT_HIT_SAMPLE.length',
                     'items.every((v,i)=>v===MULTIHIT_HIT_SAMPLE[i])', "new Error().stack.includes('tryMoveHit')"):
            self.assertIn(part, guard)
        # The Tri Attack branch above it is unchanged: still the acting side's random_power column.
        body = self.branch("if(this.activeMove?.id==='triattack'", W05_SAMPLE_TAIL)
        self.assertIn("return items[take(c,'random_power',s,c.random_power[s])%TRI_ATTACK_STATUSES.length];", body)
        self.assertNotIn('multihit', self.branch("if(this.activeMove?.id==='triattack'", '// Tier D'))

    def test_inverse_classes(self):
        """The inverse from a simulator value to the engine class: least member = the value, class size = bound/modulus."""
        for modulus, values in ((100, range(100)), (10, range(10)), (3, range(3))):
            for value in values:
                members = range(value, 30300, modulus)
                self.assertEqual(min(members), value)
                self.assertEqual(len(members), 30300 // modulus)
                self.assertEqual({v % modulus for v in members}, {value})


if __name__ == '__main__':
    unittest.main()
