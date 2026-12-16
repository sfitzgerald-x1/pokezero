"""Gen 3 batch R2: 32 effects.py rows (S01 self boosts, S02 target stage changes, S03 primary status, S04 primary confusion,
D11 partial traps), all through mechanisms the step already has (the self-boost, Charm, primary-status, Swagger and Wrap
paths in gpu_engine/transition.py).

Checks:
- literal rows: each member's cells equal the pinned simulator's Gen 3 numbers, written here with the Showdown file:line;
- identity: with the batch named, every effects table equals the table where their slots hold unknown moves, except the
  batch's own rows (no other move's or ability's row changes);
- the ported fragment gpu_engine/ported/r2.json lists exactly the batch, the five sound moves only as Soundproof
  conditionals (until W01);
- simulator data: the rows against gpu_engine/move_proof.load_facts (Dex.forGen(3) through node), when a built Showdown
  checkout is available;
- behaviour: one jitted step_with_chance at B=8 on authored states, one lane per case, for each family.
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
STAGES = ('atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion')
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
NONE, PAR, BRN, PSN, TOX, SLP, FRZ = range(7)   # gpu_engine/mechanics.py:16

# S01 self boosts, [atk, def, spa, spd, spe, accuracy, evasion].
SELF = {
    'acidarmor': [0, 2, 0, 0, 0, 0, 0],     # data/moves.ts:75-77 def +2, target self (data/mods/gen5/moves.ts:6-9 pp only)
    'cosmicpower': [0, 1, 0, 1, 0, 0, 0],   # data/moves.ts:2947-2951 def +1, spd +1, target self
    'growth': [0, 0, 1, 0, 0, 0, 0],        # data/mods/gen4/moves.ts:605-611 spa +1, onModifyMove undefined
    'harden': [0, 1, 0, 0, 0, 0, 0],        # data/moves.ts:8135-8138 def +1, target self
    'sharpen': [1, 0, 0, 0, 0, 0, 0],       # data/moves.ts:16142-16145 atk +1, target self (data/mods/gen7/moves.ts:831-834)
    'withdraw': [0, 1, 0, 0, 0, 0, 0],      # data/moves.ts:20974-20977 def +1, target self
}
# S02 primary target stage changes (and Flatter's spa +1, S04).
TARGET = {
    'cottonspore': [0, 0, 0, 0, -2, 0, 0],  # data/moves.ts:2982-2984 spe -2 (data/mods/gen5/moves.ts:153-157 target normal)
    'faketears': [0, 0, 0, -2, 0, 0, 0],    # data/moves.ts:5125-5127 spd -2
    'featherdance': [-2, 0, 0, 0, 0, 0, 0], # data/moves.ts:5171-5173 atk -2
    'growl': [-1, 0, 0, 0, 0, 0, 0],        # data/moves.ts:7858-7860 atk -1
    'kinesis': [0, 0, 0, 0, 0, -1, 0],      # data/moves.ts:9904-9906 accuracy -1
    'metalsound': [0, 0, 0, -2, 0, 0, 0],   # data/moves.ts:11725-11727 spd -2
    'sandattack': [0, 0, 0, 0, 0, -1, 0],   # data/moves.ts:15674-15676 accuracy -1
    'scaryface': [0, 0, 0, 0, -2, 0, 0],    # data/moves.ts:15813-15815 spe -2
    'screech': [0, -2, 0, 0, 0, 0, 0],      # data/moves.ts:15860-15862 def -2
    'smokescreen': [0, 0, 0, 0, 0, -1, 0],  # data/moves.ts:17067-17069 accuracy -1
    'stringshot': [0, 0, 0, 0, -1, 0, 0],   # data/mods/gen5/moves.ts:836-841 spe -1
    'sweetscent': [0, 0, 0, 0, 0, 0, -1],   # data/mods/gen5/moves.ts:903-908 evasion -1
    'tailwhip': [0, -1, 0, 0, 0, 0, 0],     # data/moves.ts:18874-18876 def -1
    'tickle': [-1, -1, 0, 0, 0, 0, 0],      # data/moves.ts:19623-19626 atk -1, def -1
    'flatter': [0, 0, 1, 0, 0, 0, 0],       # data/moves.ts:5713-5715 spa +1 (with volatileStatus confusion, :5712)
}
# S03 primary status.
STATUS = {
    'grasswhistle': SLP,                    # data/moves.ts:7655 status 'slp'
    'poisongas': PSN,                       # data/moves.ts:13494 status 'psn'
}
# S04 primary volatileStatus 'confusion'.
CONFUSE = (
    'confuseray',                           # data/moves.ts:2740
    'flatter',                              # data/moves.ts:5712
    'supersonic',                           # data/moves.ts:18512
    'sweetkiss',                            # data/moves.ts:18615
    'teeterdance',                          # data/moves.ts:19115
)
# D11 volatileStatus 'partiallytrapped' on a damaging move.
TRAP = (
    'bind',                                 # data/moves.ts:1346
    'clamp',                                # data/moves.ts:2478
    'firespin',                             # data/moves.ts:5474
    'sandtomb',                             # data/moves.ts:15727
    'whirlpool',                            # data/moves.ts:20762
)
# flags.sound in the Gen 3 view: data/mods/gen5/moves.ts:315 (grasswhistle), :330 (growl), :556 (metalsound),
# :747 (screech), :893 (supersonic).
SOUND = ('growl', 'metalsound', 'screech', 'grasswhistle', 'supersonic')
BATCH = tuple(dict.fromkeys([*SELF, *TARGET, *STATUS, *CONFUSE, *TRAP]))
FAMILY = {**{k: 'S01' for k in SELF}, **{k: 'S02' for k in TARGET}, **{k: 'S03' for k in STATUS},
          **{k: 'S04' for k in CONFUSE}, **{k: 'D11' for k in TRAP}}
OTHER_MOVES = ('splash', 'tackle', 'wrap', 'swagger', 'charm', 'leer', 'flash', 'swordsdance', 'sing', 'toxic',
               'glare', 'defensecurl', 'minimize')
ABILITIES = ['_none', 'clearbody', 'hypercutter', 'keeneye', 'owntempo', 'insomnia', 'soundproof', 'whitesmoke']
MOVES = ['_none', *OTHER_MOVES, *BATCH]


def metadata(moves):
    rows = [None] + [dict(id=name, base_power=0, type=1, source_type='Normal', category='Status', pp=10, accuracy=100,
                          priority=0, flags={'protect': 1}) for name in moves[1:]]
    return {'vocabulary': dict(moves=list(moves), abilities=ABILITIES, items=['_none', 'leftovers'],
                               species=['_none', 'a'], types=TYPES), 'moves': rows,
            'type_chart': np.ones((17, 17)).tolist()}


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


class FragmentTests(unittest.TestCase):
    """gpu_engine/ported/r2.json in the plan's pokezero.ported.fragment.v1 format (no JAX needed)."""
    @classmethod
    def setUpClass(cls):
        cls.doc = json.loads((ROOT / 'gpu_engine/ported/r2.json').read_text())

    def test_schema_and_shape(self):
        d = self.doc
        self.assertEqual(d['schema'], 'pokezero.ported.fragment.v1')
        self.assertEqual(d['batch'], 'R2')
        self.assertEqual((d['abilities'], d['items'], d['retires']), ([], [], []))
        self.assertEqual(d['noop'], {'moves': [], 'abilities': [], 'items': []})

    def test_members_once_sound_moves_conditional(self):
        moves = [e['id'] for e in self.doc['moves']]
        conditional = [e['id'] for e in self.doc['conditional']]
        self.assertEqual(len(moves), len(set(moves)))
        self.assertEqual(len(conditional), len(set(conditional)))
        self.assertFalse(set(moves) & set(conditional))
        self.assertEqual(set(moves) | set(conditional), set(BATCH))
        self.assertEqual(len(BATCH), 32)
        self.assertEqual(set(conditional), set(SOUND))
        for e in self.doc['conditional']:
            with self.subTest(move=e['id']):
                self.assertEqual(e['kind'], 'move')
                self.assertEqual(e['invalid_with'], {'abilities': ['soundproof']})
                self.assertTrue(e['reason'])

    def test_move_entries(self):
        for e in self.doc['moves']:
            with self.subTest(move=e['id']):
                self.assertEqual(set(e), {'id', 'family', 'source', 'test'})
                self.assertEqual(e['family'], FAMILY[e['id']])
                self.assertEqual(e['test'], 'tests/test_gpu_engine_gen3_r2.py')
                self.assertRegex(e['source'], r'^data/(mods/gen[3-8]/)?moves\.ts:\d+$')


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class LiteralRowTests(unittest.TestCase):
    """Each member's full effects row against the simulator numbers written above."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import effects
        cls.t = effects.from_metadata(metadata(MOVES))

    def test_every_member_row(self):
        a = lambda name: np.asarray(getattr(self.t, name))
        for move in BATCH:
            with self.subTest(move=move):
                i = MOVES.index(move)
                self.assertEqual(a('self_boosts')[i].tolist(), SELF.get(move, [0] * 7))
                self.assertEqual(a('target_boosts')[i].tolist(), TARGET.get(move, [0] * 7))
                self.assertEqual(int(a('status')[i]), STATUS.get(move, NONE))
                self.assertEqual(bool(a('confuse')[i]), move in CONFUSE)
                self.assertEqual(bool(a('wrap')[i]), move in TRAP)
                self.assertEqual(a('hit_self_boosts')[i].tolist(), [0] * 7)
                for flag in ('heal_half', 'rest', 'haze', 'thunderwave', 'substitute', 'protect', 'endure', 'heal_bell',
                             'weather_heal', 'pain_split', 'belly_drum', 'hit_spa_drop', 'curse', 'aromatherapy',
                             'refresh', 'destinybond', 'perishsong', 'yawn'):
                    self.assertFalse(bool(a(flag)[i]), flag)

    def test_existing_rows_kept(self):
        a = lambda name: np.asarray(getattr(self.t, name))
        self.assertEqual(np.flatnonzero(a('wrap')).tolist(), sorted(MOVES.index(m) for m in ('wrap',) + TRAP))
        self.assertEqual(np.flatnonzero(a('confuse')).tolist(), sorted(MOVES.index(m) for m in ('swagger',) + CONFUSE))
        self.assertEqual(a('target_boosts')[MOVES.index('swagger')].tolist(), [2, 0, 0, 0, 0, 0, 0])
        self.assertEqual(a('target_boosts')[MOVES.index('charm')].tolist(), [-2, 0, 0, 0, 0, 0, 0])
        self.assertEqual(int(a('status')[MOVES.index('sing')]), SLP)
        self.assertEqual(int(a('status')[MOVES.index('toxic')]), TOX)
        # Glare (batch W01): status 'par' (data/moves.ts:6694), target normal (:6695), no boosts (data/moves.ts:6685-6699;
        # the Gen 3 view adds only ignoreImmunity false, data/mods/gen3/moves.ts:335-338, and accuracy 75,
        # data/mods/gen4/moves.ts:593-596).
        self.assertEqual(int(a('status')[MOVES.index('glare')]), PAR)
        self.assertFalse(a('self_boosts')[MOVES.index('glare')].any())
        # Not in this batch (plan: Defense Curl M03; Minimize M09a): their rows stay empty.
        for move in ('defensecurl', 'minimize'):
            i = MOVES.index(move)
            self.assertEqual(int(a('status')[i]), NONE, move)
            self.assertFalse(a('self_boosts')[i].any(), move)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def test_only_the_batch_rows_change(self):
        from gpu_engine import effects
        named = effects.from_metadata(metadata(MOVES))
        renamed = [m if m not in BATCH else f'unknown{i}' for i, m in enumerate(MOVES)]
        other = effects.from_metadata(metadata(renamed))
        batch_rows = {MOVES.index(m) for m in BATCH}
        for field in named._fields:
            a, b = getattr(named, field), getattr(other, field)
            if a is None or b is None:
                self.assertIs(a, b, field);continue
            a, b = np.asarray(a), np.asarray(b)
            self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
            rows = {int(i) for i in np.argwhere(a != b)[:, 0]} if a.ndim else ({0} if a != b else set())
            if field in ('status_immunity', 'drop_block', 'soundproof'):
                self.assertEqual(rows, set(), field)       # type and ability tables: untouched
            else:
                self.assertTrue(rows <= batch_rows, (field, sorted(rows - batch_rows)))


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """Each batch row against the pinned simulator's Gen 3 data (the oracle), not against constants in the code."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import effects, move_proof
        cls.facts = move_proof.load_facts(shutil.which('node'), showdown_root())['moves']
        cls.t = effects.from_metadata(metadata(MOVES))
        cls.status = {'par': PAR, 'brn': BRN, 'psn': PSN, 'tox': TOX, 'slp': SLP, 'frz': FRZ}

    def stages(self, boosts):
        return [int((boosts or {}).get(k, 0)) for k in STAGES]

    def test_rows(self):
        a = lambda name: np.asarray(getattr(self.t, name))
        for move in BATCH:
            with self.subTest(move=move):
                f, i = self.facts[move], MOVES.index(move)
                self.assertEqual(f['secondaries'], [])
                if f['category'] == 'Status':
                    self_target = f['target'] == 'self'
                    self.assertEqual(a('self_boosts')[i].tolist(), self.stages(f['boosts']) if self_target else [0] * 7)
                    self.assertEqual(a('target_boosts')[i].tolist(), [0] * 7 if self_target else self.stages(f['boosts']))
                    self.assertEqual(f['fns']['move'], [])          # no handler beyond the data (Growth's is removed)
                else:
                    self.assertIsNone(f['boosts'])
                    self.assertEqual(f['fns']['move'], [])
                self.assertEqual(int(a('status')[i]), self.status.get(f['status'], NONE))
                self.assertEqual(bool(a('confuse')[i]), f['volatileStatus'] == 'confusion')
                self.assertEqual(bool(a('wrap')[i]), f['volatileStatus'] == 'partiallytrapped')
                self.assertEqual(bool(f['flags'].get('sound')), move in SOUND)

    def test_substitute_flags(self):
        """Gen 3 bypasssub: only Tickle among the batch (data/mods/gen3/moves.ts:639-642); the gen5 entries drop it from
        the sound moves (data/mods/gen5/moves.ts:315, :330, :556, :747, :893)."""
        for move in BATCH:
            with self.subTest(move=move):
                self.assertEqual(bool(self.facts[move]['flags'].get('bypasssub')), move == 'tickle')

    def test_literals_match_the_simulator(self):
        for move, row in {**SELF, **TARGET}.items():
            with self.subTest(move=move):
                self.assertEqual(self.stages(self.facts[move]['boosts']), row)


TRANSITION_MOVES = ['_none', 'struggle', 'splash', 'bind', 'clamp', 'firespin', 'sandtomb', 'whirlpool', 'harden',
                    'cosmicpower', 'growth', 'growl', 'tickle', 'sandattack', 'confuseray', 'flatter', 'teeterdance',
                    'grasswhistle', 'poisongas']
(STRUGGLE, SPLASH, BIND, CLAMP, FIRESPIN, SANDTOMB, WHIRLPOOL, HARDEN, COSMIC, GROWTH, GROWL, TICKLE, SANDATTACK,
 CONFUSERAY, FLATTER, TEETER, GRASSWHISTLE, POISONGAS) = range(1, 19)
T_ABILITIES = ['_none', 'clearbody', 'owntempo', 'keeneye', 'insomnia', 'hypercutter']
CLEARBODY, OWNTEMPO, KEENEYE, INSOMNIA, HYPERCUTTER = range(1, 6)
NORMAL, FIRE, WATER, GRASS, POISON, GROUND, FLYING, PSYCHIC, GHOST, DARK = 1, 2, 3, 5, 8, 9, 10, 11, 14, 16
N = 8


def transition_metadata():
    def row(name, power, typ, category, accuracy, flags):
        return dict(id=name, base_power=power, type=typ, source_type=TYPES[typ].title(), category=category, pp=10,
                    accuracy=accuracy, priority=0, flags=flags)
    pm = {'protect': 1, 'mirror': 1}
    pr = {'protect': 1, 'reflectable': 1, 'mirror': 1}
    rows = [None, row('struggle', 50, NORMAL, 'Physical', True, {'contact': 1}), row('splash', 0, NORMAL, 'Status', True, {}),
            # Gen 3 power/accuracy: data/mods/gen4/moves.ts:152-155, 182-186, 460-464, 1182-1186, 1509-1513.
            row('bind', 15, NORMAL, 'Physical', 75, dict(pm, contact=1)),
            row('clamp', 35, WATER, 'Special', 75, dict(pm, contact=1)),
            row('firespin', 15, FIRE, 'Special', 70, pm), row('sandtomb', 15, GROUND, 'Physical', 70, pm),
            row('whirlpool', 15, WATER, 'Special', 70, pm),
            row('harden', 0, NORMAL, 'Status', True, {'snatch': 1}), row('cosmicpower', 0, PSYCHIC, 'Status', True, {'snatch': 1}),
            row('growth', 0, NORMAL, 'Status', True, {'snatch': 1}),
            row('growl', 0, NORMAL, 'Status', 100, dict(pr, sound=1)),          # data/mods/gen5/moves.ts:328-331
            row('tickle', 0, NORMAL, 'Status', 100, dict(pr, bypasssub=1)),     # data/mods/gen3/moves.ts:639-642
            row('sandattack', 0, GROUND, 'Status', 100, pr),
            row('confuseray', 0, GHOST, 'Status', 100, pr), row('flatter', 0, DARK, 'Status', 100, pr),
            row('teeterdance', 0, NORMAL, 'Status', 100, {'protect': 1}),       # data/mods/gen3/moves.ts:635-638
            row('grasswhistle', 0, GRASS, 'Status', 55, dict(pr, sound=1)),     # data/mods/gen5/moves.ts:313-316
            row('poisongas', 0, POISON, 'Status', 55, pr)]                     # data/mods/gen4/moves.ts:1031-1035
    chart = np.ones((17, 17))
    chart[NORMAL - 1, GHOST - 1] = 0;chart[GHOST - 1, NORMAL - 1] = 0;chart[GROUND - 1, FLYING - 1] = 0
    return {'vocabulary': dict(moves=TRANSITION_MOVES, abilities=T_ABILITIES, items=['_none', 'leftovers', 'lumberry'],
                               species=['_none', 'a', 'b', 'c', 'd', 'e', 'f'], types=TYPES), 'moves': rows,
            'type_chart': chart.tolist()}


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TransitionTests(unittest.TestCase):
    """step_with_chance on authored 8-lane states (the harness of tests/test_gpu_engine_fidelity_m2.py): side 0 (faster)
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
        s = self.empty(N, seed=4246)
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

    def test_d11_partial_traps(self):
        """Lanes 0-4: Bind, Clamp, Fire Spin, Sand Tomb, Whirlpool trap for 3+draws[0][7] = 3, one tick this turn (2
        left), source side 0's active. 5 Sand Tomb on a Flying foe and 6 Bind on a Ghost are immune (no trap). 7 Fire Spin
        with draws[0][7] = 3: 6, then 5 (the condition is the same for every partial-trap move)."""
        lanes = [(BIND, {}), (CLAMP, {}), (FIRESPIN, {}), (SANDTOMB, {}), (WHIRLPOOL, {}),
                 (SANDTOMB, {'types': [((1, 0, 0), FLYING)]}), (BIND, {'types': [((1, 0, 0), GHOST)]}), (FIRESPIN, {})]
        s = self.play(self.build(lanes), self.chance(draws=[{}] * 7 + [{(0, 7): 3}]))
        self.assertEqual(self.at(s, 'partial_trap_counter', 1).tolist(), [2, 2, 2, 2, 2, 0, 0, 5])
        self.assertEqual(self.at(s, 'partial_trap_source', 1).tolist(), [0, 0, 0, 0, 0, -1, -1, 0])
        hp = self.at(s, 'hp', 1)
        self.assertTrue((hp[:5] < 320).all());self.assertEqual(hp[5:7].tolist(), [320, 320])

    def test_s01_s02_stages(self):
        """0 Harden def +1; 1 Cosmic Power def +1 spd +1; 2 Growth spa +1 (user). 3 Growl atk -1; 4 Growl into a
        Substitute fails (no Gen 3 bypasssub); 5 Tickle through a Substitute (Gen 3 bypasssub): atk -1 def -1; 6 Tickle
        on Hyper Cutter: def only; 7 Sand Attack on a Flying foe (a Status move ignores type immunity): accuracy -1."""
        lanes = [(HARDEN, {}), (COSMIC, {}), (GROWTH, {}), (GROWL, {}), (GROWL, {'substitute_hp': [((1, 0), 80)]}),
                 (TICKLE, {'substitute_hp': [((1, 0), 80)]}), (TICKLE, {'ability': [((1, 0), HYPERCUTTER)]}),
                 (SANDATTACK, {'types': [((1, 0, 0), FLYING)]})]
        s = self.play(self.build(lanes), self.chance())
        own, foe = np.asarray(s.boosts)[:, 0, 0].tolist(), np.asarray(s.boosts)[:, 1, 0].tolist()
        z = [0] * 7
        self.assertEqual(own, [[0, 1, 0, 0, 0, 0, 0], [0, 1, 0, 1, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0]] + [z] * 5)
        self.assertEqual(foe, [z] * 3 + [[-1, 0, 0, 0, 0, 0, 0], z, [-1, -1, 0, 0, 0, 0, 0], [0, -1, 0, 0, 0, 0, 0],
                                         [0, 0, 0, 0, 0, -1, 0]])

    def test_s03_s04_status_and_confusion(self):
        """0 Confuse Ray (Ghost into a Normal foe: a Status move ignores type immunity) confuses; 1 Own Tempo blocks it;
        2 Flatter: spa +1 and confusion; 3 Flatter on Own Tempo: spa +1 only; 4 Teeter Dance into a Substitute fails (no
        Gen 3 bypasssub); 5 Grass Whistle sleeps; 6 Insomnia blocks it; 7 Poison Gas poisons. Duration roll 3 for all:
        confusion starts at 5, so it is still running after the foe's own move."""
        lanes = [(CONFUSERAY, {}), (CONFUSERAY, {'ability': [((1, 0), OWNTEMPO)]}), (FLATTER, {}),
                 (FLATTER, {'ability': [((1, 0), OWNTEMPO)]}), (TEETER, {'substitute_hp': [((1, 0), 80)]}),
                 (GRASSWHISTLE, {}), (GRASSWHISTLE, {'ability': [((1, 0), INSOMNIA)]}), (POISONGAS, {})]
        s = self.play(self.build(lanes), self.chance(draws=[{(0, 7): 3}] * N))
        confused = (self.at(s, 'confusion_counter', 1) > 0).tolist()
        self.assertEqual(confused, [True, False, True, False, False, False, False, False])
        self.assertEqual(np.asarray(s.boosts)[:, 1, 0, 2].tolist(), [0, 0, 1, 1, 0, 0, 0, 0])
        self.assertEqual(self.at(s, 'status', 1).tolist(), [NONE] * 5 + [SLP, NONE, PSN])

    def test_immunities_and_ability_blocks(self):
        """0 Poison Gas on a Poison foe and 1 on a Steel foe fail; 2 Sand Attack on Keen Eye and 3 Growl on Clear Body
        are blocked; 4 Teeter Dance confuses (target allAdjacent is the one foe in singles); 5 Clamp on a Ghost (Water is
        not resisted) traps; 6-7 Splash controls."""
        lanes = [(POISONGAS, {'types': [((1, 0, 0), POISON)]}), (POISONGAS, {'types': [((1, 0, 0), 17)]}),
                 (SANDATTACK, {'ability': [((1, 0), KEENEYE)]}), (GROWL, {'ability': [((1, 0), CLEARBODY)]}),
                 (TEETER, {}), (CLAMP, {'types': [((1, 0, 0), GHOST)]}), (SPLASH, {}), (SPLASH, {})]
        s = self.play(self.build(lanes), self.chance(draws=[{(0, 7): 3}] * N))
        self.assertEqual(self.at(s, 'status', 1).tolist()[:2], [NONE, NONE])
        self.assertFalse(np.asarray(s.boosts)[[2, 3, 6, 7], 1, 0].any())
        self.assertEqual((self.at(s, 'confusion_counter', 1) > 0).tolist(), [False] * 4 + [True] + [False] * 3)
        self.assertEqual(self.at(s, 'partial_trap_counter', 1).tolist(), [0, 0, 0, 0, 0, 5, 0, 0])


if __name__ == '__main__':
    unittest.main()
