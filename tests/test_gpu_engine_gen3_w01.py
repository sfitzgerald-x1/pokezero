"""Gen 3 batch W01: Soundproof by the move's sound flag (with Sing, which it now blocks) and Glare's Ghost immunity.

Engine changes under test:
- gpu_engine/effects.py: appended MoveEffects columns `sound` (metadata flags.sound), `sound_tryhit` (the sound moves
  whose Soundproof block is the step's generic TryHit gate: all but Heal Bell, Perish Song and Roar, which keep their own
  Soundproof code) and `immune_type` (Thunder Wave: Ground, as before; Glare: Ghost); Glare's status row (par);
- gpu_engine/phazing.py: appended PhazingTable column `sound` (metadata flags.sound) read by the Soundproof drag block;
- gpu_engine/transition.py: the Soundproof gate on `hit` after accuracy and Protect, and the per-move status immunity.

Checks:
- the ported fragment gpu_engine/ported/w01.json and its retires (B00 and R2 sound conditionals);
- literal rows against the pinned simulator's numbers, written here with the Showdown file:line;
- identity: naming Glare changes only Glare's row;
- simulator data: the columns against gpu_engine/move_proof.load_facts (Dex.forGen(3) through node), when a built
  Showdown checkout is available;
- behaviour: one jitted step_with_chance at B=8 on authored states, one lane per case (the R2 harness).

Review amendments (W01 + R2 AMEND):
1. chance inventory: which draws the real step reads for Confuse Ray before a status move and Sand Attack before a
   damaging move, in both speed orders (TransitionTests), and the coordinates the real planners declare for the same
   pairs, in plan order, against the pre-amendment inventory (ChanceInventoryPlannerTests);
2. public reveals on the device leg (step_with_public): a Soundproof holder's blocked Roar reveals the ability; a Limber
   Ghost that Glare cannot affect reveals nothing; each with a miss and a Protect control.
"""
import importlib.util
import json
import os
from pathlib import Path
import shutil
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
HAS_JAX = bool(importlib.util.find_spec('jax'))
TEST = 'tests/test_gpu_engine_gen3_w01.py'
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
NONE, PAR, BRN, PSN, TOX, SLP, FRZ = range(7)   # gpu_engine/mechanics.py:16

# flags.sound in the Gen 3 view of each entry (the nearest mod entry wins: gen3 -> gen4 -> gen5 -> ... -> data/moves.ts).
SOUND_FLAG = {
    'grasswhistle': 'data/mods/gen5/moves.ts:315',
    'growl': 'data/mods/gen5/moves.ts:330',
    'healbell': 'data/mods/gen5/moves.ts:351',
    'hypervoice': 'data/mods/gen5/moves.ts:469',
    'metalsound': 'data/mods/gen5/moves.ts:556',
    'perishsong': 'data/mods/gen5/moves.ts:611',
    'roar': 'data/mods/gen4/moves.ts:1168',
    'screech': 'data/mods/gen5/moves.ts:747',
    'sing': 'data/mods/gen5/moves.ts:764',
    'snore': 'data/mods/gen5/moves.ts:814',
    'supersonic': 'data/mods/gen5/moves.ts:893',
    'uproar': 'data/mods/gen5/moves.ts:945',
}
# Sound moves that keep their own Soundproof code (effects.SOUND_OWN_PATH): Heal Bell target allyTeam
# (data/moves.ts:8274; onHit skips Soundproof members, data/mods/gen4/moves.ts:622-635), Perish Song onHitField
# (data/moves.ts:13247-13265), Roar (forceSwitch; phazing.drag).
SOUND_OWN_PATH = ('healbell', 'perishsong', 'roar')
# ignoreImmunity false status moves and the type the move's type cannot affect: Thunder Wave Electric
# (data/moves.ts:19607-19610) -> Ground; Glare Normal (data/moves.ts:6694-6696, ignoreImmunity false at
# data/mods/gen3/moves.ts:335-338) -> Ghost.
IMMUNE_TYPE = {'thunderwave': 'ground', 'glare': 'ghost'}
# Glare's Gen 3 view: status par (data/moves.ts:6694), target normal (:6695), type Normal (:6696), accuracy 75
# (data/mods/gen4/moves.ts:593-596 over gen5's 90 at data/mods/gen5/moves.ts:309-312), category Status (:6689).
GLARE = dict(status='par', target='normal', type='Normal', accuracy=75, category='Status', ignoreImmunity=False)
# Sing's Gen 3 view: status slp (data/moves.ts:16518), accuracy 55 (:16511), flags without bypasssub
# (data/mods/gen5/moves.ts:762-765).
SING = dict(status='slp', target='normal', type='Normal', accuracy=55, category='Status')

OTHER_MOVES = ('splash', 'tackle', 'thunderwave', 'whirlwind', 'toxic', 'charm', 'swagger')
MOVES = ['_none', *OTHER_MOVES, *sorted(SOUND_FLAG), 'glare']
ABILITIES = ['_none', 'soundproof', 'limber', 'owntempo', 'insomnia']
RETIRES = ['B00:soundproof', 'B00:sing', 'B00:hypervoice',
           'R2:growl', 'R2:metalsound', 'R2:screech', 'R2:grasswhistle', 'R2:supersonic']


def metadata(moves):
    rows = [None] + [dict(id=name, base_power=0, type=1, source_type='Normal', category='Status', pp=10, accuracy=100,
                          priority=0, flags=dict({'protect': 1}, **({'sound': 1} if name in SOUND_FLAG else {})))
                     for name in moves[1:]]
    return {'vocabulary': dict(moves=list(moves), abilities=ABILITIES, items=['_none', 'leftovers'],
                               species=['_none', 'a'], types=TYPES), 'moves': rows,
            'type_chart': np.ones((17, 17)).tolist()}


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


def fragment_doc(name):
    return json.loads((ROOT / 'gpu_engine' / 'ported' / name).read_text(encoding='utf-8'))


class FragmentTests(unittest.TestCase):
    """gpu_engine/ported/w01.json in the plan's pokezero.ported.fragment.v1 format (no JAX needed)."""
    @classmethod
    def setUpClass(cls):
        cls.doc = fragment_doc('w01.json')

    def test_schema_members_and_retires(self):
        d = self.doc
        self.assertEqual(d['schema'], 'pokezero.ported.fragment.v1')
        self.assertEqual(d['batch'], 'W01')
        self.assertEqual({e['id']: e['family'] for e in d['moves']}, {'glare': 'S03', 'sing': 'S03'})
        self.assertEqual({e['id']: e['source'] for e in d['moves']},
                         {'glare': 'data/mods/gen3/moves.ts:335', 'sing': 'data/mods/gen5/moves.ts:762'})
        self.assertEqual([(e['id'], e['source']) for e in d['abilities']],
                         [('soundproof', 'data/mods/gen5/abilities.ts:90')])
        for e in d['moves'] + d['abilities']:
            self.assertEqual(e['test'], TEST)
        self.assertEqual((d['items'], d['noop']), ([], {'moves': [], 'abilities': [], 'items': []}))
        self.assertEqual(sorted(d['retires']), sorted(RETIRES))
        self.assertEqual([(c['id'], c['kind'], c['invalid_with']) for c in d['conditional']],
                         [('glare', 'move', {'moves': ['foresight', 'odorsleuth']})])

    def test_with_b00_and_r2_the_sound_conditionals_retire(self):
        from gpu_engine import ported
        docs = [(n, fragment_doc(n)) for n in ('b00_baseline.json', 'r2.json', 'w01.json')]
        plist = ported.build(docs)
        before = ported.build(docs[:2])
        retired = {tuple(r.split(':')) for r in RETIRES}
        self.assertEqual(set(plist.retired), retired)
        self.assertFalse({(r.batch, r.id) for r in plist.rules} & retired)
        self.assertLessEqual(retired, {(r.batch, r.id) for r in before.rules})
        self.assertLessEqual({'glare', 'sing', 'hypervoice', 'growl', 'screech'}, plist.moves)
        self.assertIn('soundproof', plist.abilities)

        vocabulary = dict(moves=['_none', 'growl', 'sing', 'hypervoice', 'metalsound', 'screech', 'grasswhistle',
                                 'supersonic', 'glare', 'snore', 'foresight'],
                          abilities=['_none', 'soundproof'], items=['_none'], species=['_none', 'a'], types=TYPES)
        mv = vocabulary['moves'].index

        def member(team, slot, moves=(), ability=0):
            ids = tuple(mv(x) for x in moves) + (0,) * (4 - len(moves))
            return ported.Member(team, slot, 1, (1, 0), ids, 0, ability)
        pool = [member(0, 0, ('growl', 'sing', 'hypervoice', 'glare')),
                member(0, 1, ('metalsound', 'screech', 'grasswhistle', 'supersonic')), member(1, 0, ability=1)]
        self.assertEqual(ported.unported(pool, vocabulary, ported=plist), ())
        self.assertIn(ported.Finding(1, 0, 'ability', 'soundproof', 'B00:soundproof:invalid_with:move:growl'),
                      ported.unported(pool, vocabulary, ported=before))
        # Snore stays unported (M11b); the retired Soundproof rule no longer adds a finding.
        self.assertEqual(ported.unported([member(0, 0, ('snore',)), member(1, 0, ability=1)], vocabulary, ported=plist),
                         (ported.Finding(0, 0, 'move', 'snore', 'unported'),))
        # Glare with Foresight in the pool is refused (the immunity it negates is not modelled).
        found = ported.unported([member(0, 0, ('glare',)), member(1, 0, ('foresight',))], vocabulary, ported=plist)
        self.assertIn(ported.Finding(0, 0, 'move', 'glare', 'W01:glare:invalid_with:move:foresight'), found)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LiteralRowTests(unittest.TestCase):
    """The W01 columns against the simulator numbers written above."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import effects, phazing
        cls.effects, cls.phazing = effects, phazing
        cls.t = effects.from_metadata(metadata(MOVES))
        cls.p = phazing.from_metadata(metadata(MOVES))

    def a(self, name):
        return np.asarray(getattr(self.t, name))

    def test_sound_columns(self):
        self.assertEqual(self.effects.SOUND_OWN_PATH, SOUND_OWN_PATH)
        for i, move in enumerate(MOVES):
            with self.subTest(move=move):
                self.assertEqual(bool(self.a('sound')[i]), move in SOUND_FLAG)
                self.assertEqual(bool(self.a('sound_tryhit')[i]), move in SOUND_FLAG and move not in SOUND_OWN_PATH)
                self.assertEqual(bool(np.asarray(self.p.sound)[i]), move in SOUND_FLAG)

    def test_glare_and_thunder_wave_rows(self):
        self.assertEqual(self.effects.STATUS_TYPE_IMMUNITY, IMMUNE_TYPE)
        self.assertEqual(int(self.a('status')[MOVES.index('glare')]), PAR)
        self.assertEqual(int(self.a('status')[MOVES.index('thunderwave')]), PAR)
        self.assertEqual(int(self.a('status')[MOVES.index('sing')]), SLP)
        for i, move in enumerate(MOVES):
            with self.subTest(move=move):
                want = TYPES.index(IMMUNE_TYPE[move]) if move in IMMUNE_TYPE else -1
                self.assertEqual(int(self.a('immune_type')[i]), want)
        # The Thunder Wave flag (absorption, public callbacks) is unchanged: Thunder Wave only, not Glare.
        self.assertEqual(np.flatnonzero(self.a('thunderwave')).tolist(), [MOVES.index('thunderwave')])
        self.assertEqual(int(self.a('ground_type')), TYPES.index('ground'))
        self.assertEqual(np.flatnonzero(self.a('soundproof')).tolist(), [ABILITIES.index('soundproof')])
        i = MOVES.index('glare')
        for flag in ('heal_half', 'rest', 'haze', 'substitute', 'protect', 'endure', 'heal_bell', 'bypass_sub',
                     'perishsong', 'yawn', 'wrap', 'confuse', 'sound', 'sound_tryhit'):
            self.assertFalse(bool(self.a(flag)[i]), flag)
        self.assertFalse(self.a('target_boosts')[i].any());self.assertFalse(self.a('self_boosts')[i].any())

    def test_without_move_rows_the_flag_columns_are_empty(self):
        meta = metadata(MOVES);meta.pop('moves')
        t, p = self.effects.from_metadata(meta), self.phazing.from_metadata(meta)
        self.assertFalse(np.asarray(t.sound).any());self.assertFalse(np.asarray(t.sound_tryhit).any())
        self.assertIsNone(p.sound)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def test_naming_glare_changes_only_its_row(self):
        from gpu_engine import effects
        named = effects.from_metadata(metadata(MOVES))
        renamed = [m if m != 'glare' else 'unknown0' for m in MOVES]
        other = effects.from_metadata(metadata(renamed))
        glare = {MOVES.index('glare')}
        for field in named._fields:
            a, b = getattr(named, field), getattr(other, field)
            if a is None or b is None:
                self.assertIs(a, b, field);continue
            a, b = np.asarray(a), np.asarray(b)
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            rows = {int(i) for i in np.argwhere(a != b)[:, 0]} if a.ndim else ({0} if a != b else set())
            self.assertTrue(rows <= glare, (field, sorted(rows - glare)))
            if field in ('status', 'immune_type'):
                self.assertEqual(rows, glare, field)


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """The columns against the pinned simulator's Gen 3 data (the oracle), over every Gen 3 move."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import effects, move_proof, phazing
        facts = move_proof.load_facts(shutil.which('node'), showdown_root())
        cls.facts, cls.chart = facts['moves'], facts['typeChart']
        cls.names = ['_none', *sorted(cls.facts)]
        rows = [None] + [dict(id=n, base_power=0, type=1, source_type='Normal', category='Status', pp=10, accuracy=100,
                              priority=0, flags=cls.facts[n]['flags']) for n in cls.names[1:]]
        meta = {'vocabulary': dict(moves=cls.names, abilities=ABILITIES, items=['_none'], species=['_none'], types=TYPES),
                'moves': rows}
        cls.t, cls.p, cls.effects = effects.from_metadata(meta), phazing.from_metadata(meta), effects

    def test_sound_column_is_the_flag_and_the_own_path_targets(self):
        sound = np.asarray(self.t.sound);tryhit = np.asarray(self.t.sound_tryhit)
        flagged = {n for n in self.names[1:] if self.facts[n]['flags'].get('sound')}
        self.assertEqual(flagged, set(SOUND_FLAG))
        for i, n in enumerate(self.names[1:], 1):
            with self.subTest(move=n):
                self.assertEqual(bool(sound[i]), n in flagged)
                self.assertEqual(bool(np.asarray(self.p.sound)[i]), n in flagged)
                self.assertEqual(bool(tryhit[i]), n in flagged and n not in SOUND_OWN_PATH)
                if tryhit[i]:   # reaches tryMoveHit's TryHit (data/mods/gen3/scripts.ts:306-320 excludes these targets)
                    self.assertNotIn(self.facts[n]['target'], ('all', 'foeSide', 'allySide', 'allyTeam', 'self'))
        self.assertEqual(self.facts['healbell']['target'], 'allyTeam')
        self.assertEqual(self.facts['perishsong']['target'], 'all')
        self.assertTrue(self.facts['roar']['forceSwitch'])

    def test_immune_type_is_the_ignore_immunity_false_status_moves(self):
        got = np.asarray(self.t.immune_type)
        want = {}
        for n in self.names[1:]:
            f = self.facts[n]
            if f['category'] == 'Status' and f['status'] and f['ignoreImmunity'] is False:
                zero = [t for t in TYPES[1:] if self.chart[t].get(f['type'], 0) == 3]
                self.assertEqual(len(zero), 1, n)
                want[n] = zero[0]
        self.assertEqual(want, IMMUNE_TYPE)
        for i, n in enumerate(self.names[1:], 1):
            with self.subTest(move=n):
                self.assertEqual(int(got[i]), TYPES.index(want[n]) if n in want else -1)

    def test_glare_and_sing_literals(self):
        for name, literal in (('glare', GLARE), ('sing', SING)):
            for key, value in literal.items():
                with self.subTest(move=name, key=key):
                    self.assertEqual(self.facts[name][key], value)
        self.assertEqual(self.facts['glare']['fns']['move'], [])
        self.assertEqual(self.facts['sing']['fns']['move'], [])
        self.assertFalse(self.facts['glare']['flags'].get('bypasssub'))
        self.assertFalse(self.facts['sing']['flags'].get('bypasssub'))
        self.assertEqual(int(np.asarray(self.t.status)[self.names.index('glare')]), PAR)


TRANSITION_MOVES = ['_none', 'struggle', 'splash', 'tackle', 'sing', 'growl', 'supersonic', 'screech', 'metalsound',
                    'grasswhistle', 'hypervoice', 'glare', 'thunderwave', 'roar', 'whirlwind',
                    # W01 amendment tests (appended: every index above is unchanged).
                    'protect', 'confuseray', 'sandattack']
(STRUGGLE, SPLASH, TACKLE, SINGM, GROWL, SUPERSONIC, SCREECH, METALSOUND, GRASSWHISTLE, HYPERVOICE, GLAREM, TWAVE,
 ROAR, WHIRLWIND, PROTECT, CONFUSERAY, SANDATTACK) = range(1, 18)
T_ABILITIES = ['_none', 'soundproof', 'limber']
SOUNDPROOF, LIMBER = 1, 2
NORMAL, ELECTRIC, GRASS, GROUND, FLYING, GHOST, STEEL = 1, 4, 5, 9, 10, 14, 17
N = 8


def transition_metadata():
    def row(name, power, typ, category, accuracy, flags, priority=0):
        return dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].title(), category=category, pp=10,
                    accuracy=accuracy, priority=priority, flags=flags)
    pr = {'protect': 1, 'reflectable': 1, 'mirror': 1}
    pm = {'protect': 1, 'mirror': 1}
    rows = [None, row('struggle', 50, NORMAL, 'Physical', True, {'contact': 1}), row('splash', 0, NORMAL, 'Status', True, {}),
            row('tackle', 35, NORMAL, 'Physical', 95, dict(pm, contact=1)),
            row('sing', 0, NORMAL, 'Status', 55, dict(pr, sound=1)),              # data/mods/gen5/moves.ts:762-765
            row('growl', 0, NORMAL, 'Status', 100, dict(pr, sound=1)),            # data/mods/gen5/moves.ts:328-331
            row('supersonic', 0, NORMAL, 'Status', 55, dict(pr, sound=1)),        # data/mods/gen5/moves.ts:891-894
            row('screech', 0, NORMAL, 'Status', 85, dict(pr, sound=1)),           # data/mods/gen5/moves.ts:745-748
            row('metalsound', 0, STEEL, 'Status', 85, dict(pr, sound=1)),         # data/mods/gen5/moves.ts:554-557
            row('grasswhistle', 0, GRASS, 'Status', 55, dict(pr, sound=1)),       # data/mods/gen5/moves.ts:313-316
            # Hyper Voice 90 BP Normal; Gen 3 splits by type, so Normal is Physical (generate_teams.cjs:79).
            row('hypervoice', 90, NORMAL, 'Physical', 100, dict(pm, sound=1)),    # data/mods/gen5/moves.ts:467-470
            row('glare', 0, NORMAL, 'Status', 75, pr),                             # data/mods/gen4/moves.ts:593-596
            row('thunderwave', 0, ELECTRIC, 'Status', 100, pr),                    # data/mods/gen6/moves.ts:160-163
            row('roar', 0, NORMAL, 'Status', 100, dict(pm, sound=1, bypasssub=1), priority=-6),   # data/mods/gen4/moves.ts:1166-1169
            row('whirlwind', 0, NORMAL, 'Status', 100, {'reflectable': 1, 'mirror': 1, 'bypasssub': 1}, priority=-6),
            row('protect', 0, NORMAL, 'Status', True, {}, priority=3),            # data/moves.ts:13966-13976; gen4/moves.ts:1040-1042
            row('confuseray', 0, GHOST, 'Status', 100, pr),                        # data/moves.ts:2731-2745
            row('sandattack', 0, GROUND, 'Status', 100, pr)]                       # data/moves.ts:15665-15681
    chart = np.ones((17, 17))
    chart[NORMAL - 1, GHOST - 1] = 0;chart[GHOST - 1, NORMAL - 1] = 0;chart[ELECTRIC - 1, GROUND - 1] = 0
    chart[GROUND - 1, FLYING - 1] = 0
    return {'vocabulary': dict(moves=TRANSITION_MOVES, abilities=T_ABILITIES, items=['_none', 'leftovers', 'lumberry'],
                               species=['_none', 'a', 'b', 'c', 'd', 'e', 'f'], types=TYPES), 'moves': rows,
            'type_chart': chart.tolist()}


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TransitionTests(unittest.TestCase):
    """step_with_chance on authored 8-lane states (the harness of tests/test_gpu_engine_gen3_r2.py): side 0 (faster)
    uses its slot-0 move, side 1 Splash. One jit, the table and every array as arguments."""
    @classmethod
    def setUpClass(cls):
        import jax
        from gpu_engine import transition
        from gpu_engine.state import BattleState, empty_state
        cls.t, cls.State, cls.empty = transition, BattleState, staticmethod(empty_state)
        cls.table = transition.tables_from_metadata(transition_metadata())
        cls.jitted = dict(step=jax.jit(transition.step_with_chance))

    def build(self, lanes):
        import jax.numpy as j
        s = self.empty(N, seed=4247)
        s = s._replace(hp=j.full_like(s.hp, 320), max_hp=j.full_like(s.max_hp, 320),
            stats=j.full_like(s.stats, 200).at[..., 0].set(320).at[:, 0, :, 5].set(301),
            level=j.full_like(s.level, 100), types=s.types.at[..., 0].set(NORMAL), base_types=s.base_types.at[..., 0].set(NORMAL),
            species=j.broadcast_to(j.arange(1, 7, dtype=j.int32), (N, 2, 6)),
            moves=j.full_like(s.moves, SPLASH), pp=j.full_like(s.pp, 10), done=j.zeros(N, bool))
        arrays = {k: np.array(v) for k, v in s._asdict().items()}
        assert len(lanes) == N
        for lane, (move, edits) in enumerate(lanes):
            arrays['moves'][lane, 0, :, 0] = move
            for field, writes in edits.items():
                for index, value in writes:arrays[field][(lane,) + tuple(index)] = value
        arrays['base_types'] = arrays['types'].copy()
        return self.State(**{k: j.asarray(v, dtype=getattr(s, k).dtype) for k, v in arrays.items()})

    def chance(self, draws=()):
        """Hit, no crit, max damage roll, no thaw/paralysis/self-hit, duration roll as given, effect 0."""
        import jax.numpy as j
        d = np.zeros((N, 2, 12), np.int32);d[:, :, 1:3] = 99;d[:, :, 4] = 15;d[:, :, 5] = 15
        e = np.zeros((N, 2, 4), np.int32);e[:, :, 0] = 15
        for lane, edits in enumerate(draws):
            for (side, column), value in edits.items():d[lane, side, column] = value
        z = j.zeros((N, 2), j.int32)
        return self.t.ChanceInputs(draws=j.asarray(d), phazing=z, secondary=j.full((N, 2), 99, j.int32), sleep_talk=z,
                                   entry_ties=z, initial_tie=j.zeros(N, j.int32), effect=j.asarray(e))

    def play(self, s, chance):
        import jax.numpy as j
        actions = j.zeros((N, 2), j.int32)
        out = self.jitted['step'](s, actions, self.table, chance)
        self.assertFalse(bool(np.asarray(out.invalid_actions).any()), np.asarray(out.invalid_actions))
        return out.state

    def at(self, s, name, side, mon=0):
        return np.asarray(getattr(s, name))[:, side, mon]

    def test_soundproof_blocks_sound_moves(self):
        """A Soundproof target blocks 0 Sing (no sleep), 2 Growl (no Atk drop), 3 Supersonic (no confusion), 4 Hyper Voice
        (no damage) and 6 Screech (no Def drop); controls: 1 Sing without Soundproof sleeps, 5 Hyper Voice without it
        damages, 7 Tackle (no sound flag) damages a Soundproof target."""
        sp = {'ability': [((1, 0), SOUNDPROOF)]}
        lanes = [(SINGM, sp), (SINGM, {}), (GROWL, sp), (SUPERSONIC, sp), (HYPERVOICE, sp), (HYPERVOICE, {}),
                 (SCREECH, sp), (TACKLE, sp)]
        s = self.play(self.build(lanes), self.chance(draws=[{(0, 7): 3}] * N))
        self.assertEqual(self.at(s, 'status', 1).tolist(), [NONE, SLP] + [NONE] * 6)
        self.assertFalse(np.asarray(s.boosts)[:, 1, 0].any())
        self.assertFalse((self.at(s, 'confusion_counter', 1) > 0).any())
        hp = self.at(s, 'hp', 1)
        self.assertEqual(hp[[0, 1, 2, 3, 4, 6]].tolist(), [320] * 6)
        self.assertTrue(hp[5] < 320);self.assertTrue(hp[7] < 320)
        # The blocked move was still used: its PP is paid (pp [B,2,6,4], side 0, mon 0, slot 0).
        self.assertEqual(np.asarray(s.pp)[:, 0, 0, 0].tolist(), [9] * N)

    def test_sound_controls_and_attacker_soundproof(self):
        """Without Soundproof: 0 Growl atk -1, 1 Supersonic confuses, 2 Screech def -2, 6 Metal Sound spd -2, 7 Grass
        Whistle sleeps. 3 a Soundproof attacker's Sing still sleeps (only the target's ability blocks). With Soundproof:
        4 Metal Sound and 5 Grass Whistle do nothing."""
        sp = {'ability': [((1, 0), SOUNDPROOF)]}
        lanes = [(GROWL, {}), (SUPERSONIC, {}), (SCREECH, {}), (SINGM, {'ability': [((0, 0), SOUNDPROOF)]}),
                 (METALSOUND, sp), (GRASSWHISTLE, sp), (METALSOUND, {}), (GRASSWHISTLE, {})]
        s = self.play(self.build(lanes), self.chance(draws=[{(0, 7): 3}] * N))
        foe = np.asarray(s.boosts)[:, 1, 0].tolist();z = [0] * 7
        self.assertEqual(foe, [[-1, 0, 0, 0, 0, 0, 0], z, [0, -2, 0, 0, 0, 0, 0], z, z, z, [0, 0, 0, -2, 0, 0, 0], z])
        self.assertEqual((self.at(s, 'confusion_counter', 1) > 0).tolist(), [False, True] + [False] * 6)
        self.assertEqual(self.at(s, 'status', 1).tolist(), [NONE] * 3 + [SLP] + [NONE] * 3 + [SLP])

    def test_glare_ghost_immunity_and_thunder_wave(self):
        """Glare paralyzes 0 a Normal and 3 an Electric foe (Gen 3 Electric types can be paralyzed); fails on 1 a Ghost,
        2 a Normal/Ghost, 4 Limber and 5 a Substitute (no bypasssub). Thunder Wave keeps its Ground immunity: 6 fails on
        a Ground foe, 7 paralyzes a Normal foe."""
        lanes = [(GLAREM, {}), (GLAREM, {'types': [((1, 0, 0), GHOST)]}), (GLAREM, {'types': [((1, 0, 1), GHOST)]}),
                 (GLAREM, {'types': [((1, 0, 0), ELECTRIC)]}), (GLAREM, {'ability': [((1, 0), LIMBER)]}),
                 (GLAREM, {'substitute_hp': [((1, 0), 80)]}), (TWAVE, {'types': [((1, 0, 0), GROUND)]}), (TWAVE, {})]
        s = self.play(self.build(lanes), self.chance())
        self.assertEqual(self.at(s, 'status', 1).tolist(), [PAR, NONE, NONE, PAR, NONE, NONE, NONE, PAR])

    def test_roar_keeps_its_soundproof_block_by_flag(self):
        """Roar (flags.sound) does not drag 0 a Soundproof target, drags 1 a plain one; 2 Whirlwind (no sound flag) drags
        a Soundproof target. 3-7 Splash controls (no switch)."""
        sp = {'ability': [((1, 0), SOUNDPROOF)]}
        lanes = [(ROAR, sp), (ROAR, {}), (WHIRLWIND, sp)] + [(SPLASH, {})] * 5
        s = self.play(self.build(lanes), self.chance())
        active = np.asarray(s.active)[:, 1].tolist()
        self.assertEqual(active[0], 0);self.assertNotEqual(active[1], 0);self.assertNotEqual(active[2], 0)
        self.assertEqual(active[3:], [0] * 5)

    # -- W01 amendment 1: the draws the step reads, both speed orders (no draw is supplied only where it is read) ---------
    @staticmethod
    def merge(*edits):
        out = {}
        for edit in edits:
            for field, writes in edit.items():out.setdefault(field, []).extend(writes)
        return out

    SLOW = {'stats': [((0, 0, 5), 100)]}   # side 0 at Speed 100, side 1 at 200: side 0 moves second

    def test_confuse_ray_before_a_status_move_reads_draws_7_then_3_and_5_in_both_orders(self):
        """Side 0 Confuse Ray, side 1 Growl. Confuse Ray first (lanes 0-3): the duration is 2+draws[0][7] and side 1's
        before-move decrements it, then reads draws[1][3] (>=50 hits itself, skipping Growl) and, on a self-hit, the damage
        roll draws[1][5]. Confuse Ray second (lanes 4-6): side 1 moved unconfused, so draws[1][3] and draws[1][5] change
        nothing; draws[0][7] still sets the duration. Lane 7: Splash control, no confusion (draws[1][3] unread)."""
        g = {'moves': [((1, 0, 0), GROWL)]}
        slow = self.merge(g, self.SLOW)
        lanes = [(CONFUSERAY, g)] * 4 + [(CONFUSERAY, slow)] * 3 + [(SPLASH, g)]
        draws = [{(0, 7): 3, (1, 3): 0}, {(0, 7): 3, (1, 3): 99}, {(0, 7): 3, (1, 3): 99, (1, 5): 0}, {(0, 7): 0, (1, 3): 0},
                 {(0, 7): 3, (1, 3): 0}, {(0, 7): 3, (1, 3): 99}, {(0, 7): 0, (1, 3): 99, (1, 5): 0}, {(1, 3): 99}]
        s = self.play(self.build(lanes), self.chance(draws=draws))
        # draws[0][7]: duration 2+draw, then -1 at side 1's own before-move when Confuse Ray came first.
        self.assertEqual(self.at(s, 'confusion_counter', 1).tolist(), [4, 4, 4, 1, 5, 5, 2, 0])
        hp = self.at(s, 'hp', 1)
        self.assertEqual(hp[[0, 3, 4, 5, 6, 7]].tolist(), [320] * 6)
        self.assertTrue(hp[1] < 320 and hp[2] < 320)
        self.assertGreater(int(hp[2]), int(hp[1]))           # draws[1][5] is the self-hit's damage roll (85+draw)
        # Growl lands unless the self-hit stopped side 1 (draws[1][3] read only in the Confuse-Ray-first order).
        self.assertEqual(np.asarray(s.boosts)[:, 0, 0, 0].tolist(), [-1, 0, 0, -1, -1, -1, -1, -1])

    def test_sand_attack_before_a_damaging_move_reads_the_lowered_accuracy_in_both_orders(self):
        """Side 0 Sand Attack (accuracy -1 on side 1), side 1 Tackle (accuracy 95). Sand Attack first: Tackle's draws[1][6]
        is cut at accuracy_count(95, -1, 0); second: at 95. Lanes 2 and 6 are Splash controls at stage 0."""
        from gpu_engine import mechanics
        cut, plain = mechanics.accuracy_count(95, -1, 0), mechanics.accuracy_count(95, 0, 0)
        self.assertEqual(plain, 95);self.assertTrue(0 < cut < 94, cut)
        t = {'moves': [((1, 0, 0), TACKLE)]}
        slow = self.merge(t, self.SLOW)
        lanes = [(SANDATTACK, t), (SANDATTACK, t), (SPLASH, t), (SANDATTACK, slow), (SANDATTACK, slow), (SANDATTACK, t),
                 (SPLASH, slow), (SPLASH, t)]
        rolls = [cut, cut - 1, cut, cut, 94, 94, 95, 0]
        s = self.play(self.build(lanes), self.chance(draws=[{(1, 6): roll} for roll in rolls]))
        self.assertEqual((self.at(s, 'hp', 0) < 320).tolist(), [False, True, True, True, True, False, False, True])
        self.assertEqual(np.asarray(s.boosts)[:, 1, 0, 5].tolist(), [-1, -1, 0, -1, -1, -1, 0, 0])

    # -- W01 amendment 2: public reveals on the device leg (transition.step_with_public) ---------------------------------
    def device(self, lanes, draws=()):
        """Eager (jax.disable_jit), as tests/test_gpu_engine_knocked_item_strip.py's DevicePossessionStripTests.play and
        the effect probe's light-tier device mode run step_with_public: its CPU compile peaks above 16 GiB even on an
        authored table; op by op it is the same engine code, nothing compiled."""
        import jax
        import jax.numpy as j
        table = self.table
        with jax.disable_jit():
            init = self.t.initialize_with_public(self.build(lanes), table)
            self.assertFalse(np.asarray(init.trackers.shown_ability)[:, 1].any())
            out = self.t.step_with_public(init.state, j.zeros((N, 2), j.int32), table, init.trackers,
                                          chance_inputs=self.chance(draws=draws))
        self.assertFalse(bool(np.asarray(out.step.invalid_actions).any()))
        return out

    def test_a_blocked_roar_reveals_soundproof_with_miss_and_protect_controls(self):
        """Gen 3: Roar's accuracy roll and Protect come first (data/mods/gen3/scripts.ts:386-397), then Soundproof's
        onTryHit prints -immune|p2a: X|[from] ability: Soundproof (data/mods/gen7/abilities.ts:98-106). 0 Roar into
        Soundproof: revealed, no drag. 1 Roar into a plain target: drag, nothing revealed. 2 Roar misses (evasion +6, roll
        99): -miss, nothing revealed. 3 the target Protects: -activate Protect, nothing revealed. 4 Whirlwind (no sound flag)
        drags a Soundproof target, nothing revealed. 5 Growl into Soundproof (W01's generic gate): revealed. 6-7 Splash."""
        sp = {'ability': [((1, 0), SOUNDPROOF)]}
        protect = {'moves': [((1, 0, 0), PROTECT)]}
        lanes = [(ROAR, sp), (ROAR, {}), (ROAR, self.merge(sp, {'boosts': [((1, 0, 6), 6)]})), (ROAR, self.merge(sp, protect)),
                 (WHIRLWIND, sp), (GROWL, sp), (SPLASH, sp), (SPLASH, {})]
        out = self.device(lanes, draws=[{}, {}, {(0, 6): 99}])
        self.assertEqual(np.asarray(out.trackers.shown_ability)[:, 1, 0].tolist(),
                         [SOUNDPROOF, 0, 0, 0, 0, SOUNDPROOF, 0, 0])
        active = np.asarray(out.step.state.active)[:, 1].tolist()
        self.assertEqual([active[i] for i in (0, 2, 3, 5, 6, 7)], [0] * 6)
        self.assertNotEqual(active[1], 0);self.assertNotEqual(active[4], 0)

    def test_glare_into_a_ghost_reveals_no_limber_with_miss_and_protect_controls(self):
        """Gen 3: Glare (ignoreImmunity false, data/mods/gen3/moves.ts:335-338) into a Ghost prints -immune|p2a: X after a
        passed roll (data/mods/gen3/scripts.ts:329-340,398-404) and never reaches setStatus, so Limber says nothing.
        0 Limber Ghost: nothing revealed. 1 Limber Normal: -immune [from] ability: Limber, revealed (control). 2/4 the roll
        misses (99 >= 75) on the Ghost / the Normal holder: nothing. 3/5 the target Protects: nothing. 6 Limber
        Normal/Ghost: nothing. 7 Foresight removes Ghost immunity and reveals Limber."""
        from gpu_engine.markers import FORESIGHT
        limber = {'ability': [((1, 0), LIMBER)]}
        ghost = self.merge(limber, {'types': [((1, 0, 0), GHOST)]})
        protect = {'moves': [((1, 0, 0), PROTECT)]}
        lanes = [(GLAREM, ghost), (GLAREM, limber), (GLAREM, ghost), (GLAREM, self.merge(ghost, protect)), (GLAREM, limber),
                 (GLAREM, self.merge(limber, protect)), (GLAREM, self.merge(limber, {'types': [((1, 0, 1), GHOST)]})),
                 (GLAREM, self.merge(ghost, {"volatile": [((1, 0), FORESIGHT)]}))]
        miss = {(0, 6): 99}
        out = self.device(lanes, draws=[{}, {}, miss, {}, miss])
        self.assertEqual(np.asarray(out.trackers.shown_ability)[:, 1, 0].tolist(), [0, LIMBER, 0, 0, 0, 0, 0, LIMBER])
        self.assertEqual(self.at(out.step.state, 'status', 1).tolist(), [NONE] * N)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class ChanceInventoryPlannerTests(unittest.TestCase):
    """W01 amendment 1 through the real planners (chance_consumers and phase_d_chance plan_for_state, the native input
    built by the authored FAKE module as in tests/test_gpu_engine_chance_consumers.py), with the effects columns from the
    real effects.from_metadata: the coordinates a plan declares, in plan (finite_law.COORDINATES) order, for Confuse Ray
    before a status move and Sand Attack before a damaging move, in both speed orders. inventory=False blanks the two
    columns, which is what the planners saw before the amendment: those plans miss the draws the step tests above read.
    The planners refuse (CONSUMER_SOURCE_DRIFT) until the runner refreshes the source pins."""
    @classmethod
    def setUpClass(cls):
        from functools import partial
        from gpu_engine import chance_consumers, effects, future_state, mechanics, phase_d_chance
        from gpu_engine.finite_law import COORDINATES, Observation, partition
        from test_gpu_engine_chance_consumers import fixture, table
        from test_gpu_engine_future_state import FAKE
        cls.planners = (chance_consumers, phase_d_chance)
        cls.effects, cls.mapping, cls.mechanics = effects, future_state, mechanics
        cls.COORDINATES, cls.Observation, cls.partition = COORDINATES, Observation, staticmethod(partition)
        cls.fixture, cls.table = staticmethod(fixture), staticmethod(table)
        cls.construct = staticmethod(partial(future_state.native_input_from_jax, module=FAKE))

    def plan(self, planner, first, second, *, slow, inventory=True):
        """Side 0 uses `first` from slot 0; side 1 uses its fixture slot holding `second` (slots tackle, splash, growl,
        recover: writing `second` into slot 0 would duplicate it, which the action binding refuses)."""
        from unittest.mock import patch
        data, meta = self.fixture()
        names = meta['vocabulary']['moves'];names += ['confuseray', 'sandattack']
        data['moves'][0][0][0] = names.index(first)
        slots = [names[move] for move in data['moves'][1][0]]
        self.assertEqual(slots.count(second), 1, slots)
        actions = (0, slots.index(second))
        if slow:
            for p in range(6):data['stats'][0][p][5] = 100     # side 1 is at 199
        t = self.table(meta)
        real = self.effects.from_metadata({'vocabulary': dict(meta['vocabulary'], types=TYPES)})
        t['effects']['confuse'] = np.asarray(real.confuse).tolist() if inventory else [False] * len(names)
        t['effects']['target_boosts'] = np.asarray(real.target_boosts).tolist() if inventory else [[0] * 7] * len(names)
        self.assertEqual(bool(np.asarray(real.confuse)[names.index('confuseray')]), True)
        self.assertEqual(np.asarray(real.target_boosts)[names.index('sandattack')].tolist(), [0, 0, 0, 0, 0, -1, 0])
        with patch.object(self.mapping, 'native_input_from_jax', side_effect=self.construct):
            plan = planner.plan_for_state(data, None, actions, t, meta, cap=100_000_000)
        self.assertIsInstance(plan, planner.ConsumerPlan, getattr(plan, 'gaps', plan))
        return plan

    def declared(self, plan):
        return [axis.coordinate for axis in plan.axes if axis.observations]

    def ordered(self, names):
        return [name for name, _ in self.COORDINATES if name in names]

    def observations(self, plan, coordinate):
        return next(axis.observations for axis in plan.axes if axis.coordinate == coordinate)

    def test_confuse_ray_before_a_status_move_declares_duration_confusion_and_self_hit_draws(self):
        O = self.Observation
        for planner in self.planners:
            for slow in (False, True):
                with self.subTest(planner=planner.__name__, slow=slow):
                    plan = self.plan(planner, 'confuseray', 'growl', slow=slow)
                    # draws.0.7: the duration; draws.1.3: the later actor's confusion roll; draws.1.4/1.5: its self-hit
                    # (critical and damage roll, the random-damage closure); 0.6/1.6 accuracy; 0.0 the move order.
                    self.assertEqual(self.declared(plan), self.ordered(
                        {'draws.0.0', 'draws.0.6', 'draws.0.7', 'draws.1.3', 'draws.1.4', 'draws.1.5', 'draws.1.6'}))
                    self.assertEqual(self.observations(plan, 'draws.0.7'), (O('identity'),))
                    self.assertEqual(self.observations(plan, 'draws.1.3'), (O('less_than', 50),))
                    self.assertEqual(self.observations(plan, 'draws.1.4'), (O('less_than', 1), O('less_than', 2)))
                    self.assertEqual(self.observations(plan, 'draws.1.5'), (O('identity'),))
                    before = self.plan(planner, 'confuseray', 'growl', slow=slow, inventory=False)
                    self.assertEqual(self.declared(before), self.ordered({'draws.0.0', 'draws.0.6', 'draws.1.6'}))

    def test_sand_attack_before_a_damaging_move_declares_the_lowered_accuracy_cut(self):
        from fractions import Fraction
        count = self.mechanics.accuracy_count
        for planner in self.planners:
            for slow in (False, True):
                with self.subTest(planner=planner.__name__, slow=slow):
                    plan = self.plan(planner, 'sandattack', 'tackle', slow=slow)
                    self.assertEqual(self.declared(plan), self.ordered(
                        {'draws.0.0', 'draws.0.6', 'draws.1.4', 'draws.1.5', 'draws.1.6'}))
                    accuracy = self.observations(plan, 'draws.1.6')
                    self.assertEqual({o.argument for o in accuracy}, {Fraction(count(100, -1, 0)), Fraction(count(100, 0, 0))})
                    cells = self.partition(dict(self.COORDINATES)['draws.1.6'], accuracy)
                    self.assertEqual([len(cell.members) for cell in cells], [count(100, -1, 0), 100 - count(100, -1, 0)])
                    before = self.plan(planner, 'sandattack', 'tackle', slow=slow, inventory=False)
                    self.assertEqual({o.argument for o in self.observations(before, 'draws.1.6')}, {Fraction(100)})


if __name__ == '__main__':
    unittest.main()
