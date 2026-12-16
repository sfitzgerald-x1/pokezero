"""Gen 3 batch R1: the 37 secondary-effect rows added to gpu_engine/secondary.py.

Families (gpu_engine/ported/r1.json):
- D13 status secondary (EFFECTS: chance, major status);
- D14 flinch (EFFECTS: chance, flinch);
- D15 confusion (EXTRA_CHANCES + CONFUSION_MOVES);
- D16 target drop (EXTRA_CHANCES + TARGET_DROPS, or SPEED_DROP_MOVES for a Speed-only drop);
- D17 self boost (EXTRA_CHANCES + SELF_BOOSTS).

Four kinds of check, in the style of tests/test_gpu_engine_mechanics_batch1.py:
- identity: with the 37 moves named, every secondary and effects table equals the tables where their slots hold
  unknown moves, except the 37 moves' own rows;
- table rows against literals read from the pinned Showdown export (file:line in a comment on each row);
- table rows against the simulator's own Gen 3 data (gpu_engine/move_proof.load_facts), when node and a built
  Showdown checkout are available;
- behaviour of the existing secondary paths (secondary.apply, secondary.apply_chance_effects) on these rows.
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

D13 = ('blazekick', 'dragonbreath', 'ember', 'flamewheel', 'heatwave', 'lick', 'poisonfang', 'poisonsting',
       'poisontail', 'powdersnow', 'secretpower', 'sludge', 'smog', 'spark', 'thundershock', 'zapcannon')
D14 = ('astonish', 'bite', 'boneclub', 'extrasensory', 'hyperfang', 'rollingkick', 'stomp', 'twister')
D15 = ('confusion', 'dizzypunch')
D16 = ('acid', 'aurorabeam', 'bubble', 'bubblebeam', 'constrict', 'crushclaw', 'lusterpurge', 'mistball',
       'muddywater', 'octazooka')
D17 = ('metalclaw',)
BATCH = D13 + D14 + D15 + D16 + D17
FAMILIES = {**{n: 'D13' for n in D13}, **{n: 'D14' for n in D14}, **{n: 'D15' for n in D15},
            **{n: 'D16' for n in D16}, **{n: 'D17' for n in D17}}

STAGES = ('atk', 'def', 'spa', 'spd', 'spe', 'accuracy', 'evasion')
TYPES = ['_none', 'normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 'poison', 'ground', 'flying',
         'psychic', 'bug', 'rock', 'ghost', 'dragon', 'dark', 'steel']
# Existing rows kept beside the batch so the identity test sees that they do not move.
OTHER_MOVES = ('splash', 'tackle', 'irontail', 'mudshot', 'signalbeam', 'steelwing', 'thunderbolt', 'rockslide',
               'shadowball', 'silverwind')
ABILITIES = ['_none', 'clearbody', 'hypercutter', 'keeneye', 'owntempo', 'shielddust', 'serenegrace', 'whitesmoke',
             'innerfocus', 'immunity']
MOVES = ['_none', *OTHER_MOVES, *BATCH]

Z = [0, 0, 0, 0, 0, 0, 0]
# name: (chance, status, flinch, confusion, target stages, user stages), each read from the pinned Showdown export's
# Gen 3 view (the gen3 mod entry where one exists, else the inherited one).
EXPECTED = {
    # D13 status secondary
    'blazekick': (10, 'brn', False, False, Z, Z),       # data/moves.ts:1440-1443
    'dragonbreath': (30, 'par', False, False, Z, Z),    # data/moves.ts:4054-4057
    'ember': (10, 'brn', False, False, Z, Z),           # data/moves.ts:4722-4725
    'flamewheel': (10, 'brn', False, False, Z, Z),      # data/moves.ts:5640-5643
    'heatwave': (10, 'brn', False, False, Z, Z),        # data/moves.ts:8531-8534 (gen5 mod :374 changes only basePower)
    'lick': (30, 'par', False, False, Z, Z),            # data/moves.ts:10285-10288 (gen5 mod :498 basePower only)
    'poisonfang': (30, 'tox', False, False, Z, Z),      # data/mods/gen5/moves.ts:618-624
    'poisonsting': (30, 'psn', False, False, Z, Z),     # data/moves.ts:13541-13544
    'poisontail': (10, 'psn', False, False, Z, Z),      # data/moves.ts:13559-13562
    'powdersnow': (10, 'frz', False, False, Z, Z),      # data/moves.ts:13704-13707
    'secretpower': (30, 'par', False, False, Z, Z),     # data/mods/gen4/moves.ts:1191-1197
    'sludge': (30, 'psn', False, False, Z, Z),          # data/moves.ts:16916-16919
    'smog': (40, 'psn', False, False, Z, Z),            # data/moves.ts:17050-17053 (gen5 mod :803 basePower only)
    'spark': (30, 'par', False, False, Z, Z),           # data/moves.ts:17353-17356
    'thundershock': (10, 'par', False, False, Z, Z),    # data/moves.ts:19590-19593
    'zapcannon': (100, 'par', False, False, Z, Z),      # data/moves.ts:21185-21188 (gen3 mod :687 basePower only)
    # D14 flinch
    'astonish': (30, None, True, False, Z, Z),          # data/moves.ts:672-675 (gen3 mod :27 flags only)
    'bite': (30, None, True, False, Z, Z),              # data/moves.ts:1360-1363
    'boneclub': (10, None, True, False, Z, Z),          # data/moves.ts:1653-1656
    'extrasensory': (10, None, True, False, Z, Z),      # data/moves.ts:4995-4998 (gen3 mod :261 flags only)
    'hyperfang': (10, None, True, False, Z, Z),         # data/moves.ts:9158-9161
    'rollingkick': (30, None, True, False, Z, Z),       # data/moves.ts:15360-15363
    'stomp': (30, None, True, False, Z, Z),             # data/moves.ts:18048-18051
    'twister': (20, None, True, False, Z, Z),           # data/moves.ts:20186-20189
    # D15 confusion
    'confusion': (10, None, False, True, Z, Z),         # data/moves.ts:2755-2758
    'dizzypunch': (20, None, False, True, Z, Z),        # data/moves.ts:3811-3814
    # D16 target drop
    'acid': (10, None, False, False, [0, -1, 0, 0, 0, 0, 0], Z),         # data/mods/gen3/moves.ts:10-18
    'aurorabeam': (10, None, False, False, [-1, 0, 0, 0, 0, 0, 0], Z),   # data/moves.ts:820-825
    'bubble': (10, None, False, False, [0, 0, 0, 0, -1, 0, 0], Z),       # data/moves.ts:1885-1890
    'bubblebeam': (10, None, False, False, [0, 0, 0, 0, -1, 0, 0], Z),   # data/moves.ts:1904-1909
    'constrict': (10, None, False, False, [0, 0, 0, 0, -1, 0, 0], Z),    # data/moves.ts:2773-2778
    'crushclaw': (50, None, False, False, [0, -1, 0, 0, 0, 0, 0], Z),    # data/moves.ts:3237-3242
    'lusterpurge': (50, None, False, False, [0, 0, 0, -1, 0, 0, 0], Z),  # data/moves.ts:10642-10647
    'mistball': (50, None, False, False, [0, 0, -1, 0, 0, 0, 0], Z),     # data/moves.ts:12132-12137
    'muddywater': (30, None, False, False, [0, 0, 0, 0, 0, -1, 0], Z),   # data/moves.ts:12417-12422
    'octazooka': (50, None, False, False, [0, 0, 0, 0, 0, -1, 0], Z),    # data/moves.ts:12955-12960
    # D17 self boost
    'metalclaw': (10, None, False, False, Z, [1, 0, 0, 0, 0, 0, 0]),     # data/moves.ts:11704-11711
}
SPEED_ONLY = [0, 0, 0, 0, -1, 0, 0]


def metadata(moves):
    rows = [None] + [dict(id=name, base_power=50, type=1, source_type='Normal', category='Physical', pp=10,
                          accuracy=100, priority=0, flags={'protect': 1}) for name in moves[1:]]
    return {'vocabulary': dict(moves=list(moves), abilities=ABILITIES, items=['_none', 'leftovers'],
                               species=['_none', 'a'], types=TYPES), 'moves': rows,
            'type_chart': np.ones((17, 17)).tolist()}


def showdown_root():
    root = os.environ.get('POKEZERO_SHOWDOWN_ROOT')
    return Path(root) if root and (Path(root) / 'dist/sim/index.js').exists() else None


class FragmentTests(unittest.TestCase):
    """gpu_engine/ported/r1.json lists exactly this batch, in the plan's fragment schema."""
    def test_fragment_lists_the_batch(self):
        data = json.loads((ROOT / 'gpu_engine/ported/r1.json').read_text())
        self.assertEqual(data['schema'], 'pokezero.ported.fragment.v1')
        self.assertEqual(data['batch'], 'R1')
        ids = [row['id'] for row in data['moves']]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(sorted(ids), sorted(BATCH))
        for row in data['moves']:
            self.assertEqual(row['family'], FAMILIES[row['id']], row['id'])
            self.assertEqual(row['test'], 'tests/test_gpu_engine_gen3_r1.py')
            self.assertTrue(row['source'].startswith('data/'), row)
        self.assertEqual((data['abilities'], data['items'], data['conditional'], data['retires']), ([], [], [], []))
        self.assertEqual(data['noop'], {'moves': [], 'abilities': [], 'items': []})

    def test_public_status_callback_knows_toxic(self):
        """engine_secondary_status_callbacks.compile_data maps 'tox' so Poison Fang's plain {chance, status} row can be
        selected (compile_data itself needs node and a built Showdown; this checks the source mapping only)."""
        text = (ROOT / 'gpu_engine/engine_secondary_status_callbacks.py').read_text()
        self.assertIn("codes={'par':m.PAR,'psn':m.PSN,'brn':m.BRN,'frz':m.FRZ,'tox':m.TOX}", text)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class IdentityTests(unittest.TestCase):
    def tables(self, moves):
        from gpu_engine import effects, secondary
        meta = metadata(moves)
        return dict(effects=effects.from_metadata(meta), secondary=secondary.from_metadata(meta))

    def test_only_the_batch_rows_change(self):
        named = self.tables(MOVES)
        renamed = [m if m not in BATCH else f'unknown{i}' for i, m in enumerate(MOVES)]
        other = self.tables(renamed)
        batch_rows = {MOVES.index(m) for m in BATCH}
        changed = set()
        for family in ('effects', 'secondary'):
            for field in named[family]._fields:
                a, b = getattr(named[family], field), getattr(other[family], field)
                if a is None or b is None:
                    self.assertIs(a, b, field);continue
                a, b = np.asarray(a), np.asarray(b)
                self.assertEqual((a.shape, a.dtype), (b.shape, b.dtype), field)
                rows = {int(i) for i in np.argwhere(a != b)[:, 0]} if a.ndim else ({0} if a != b else set())
                # Ability-indexed tables ([A] or [A,7]) must not change at all (0-d fields have no leading axis).
                if a.ndim and a.shape[0] == len(ABILITIES) and a.shape[0] != len(MOVES):
                    self.assertEqual(rows, set(), (family, field))
                self.assertTrue(rows <= batch_rows, (family, field, sorted(rows - batch_rows)))
                changed |= rows
        # Every batch row changed somewhere (each now carries a nonzero chance).
        self.assertEqual(changed, batch_rows)

    def test_existing_rows_unchanged(self):
        from gpu_engine import mechanics as m
        t = self.tables(MOVES)['secondary']
        a = lambda x, name: np.asarray(x)[MOVES.index(name)]
        self.assertEqual((int(a(t.chance, 'thunderbolt')), int(a(t.status, 'thunderbolt'))), (10, m.PAR))
        self.assertEqual((int(a(t.chance, 'rockslide')), bool(a(t.flinch, 'rockslide'))), (30, True))
        self.assertTrue(bool(a(t.spd_drop, 'shadowball')))
        self.assertEqual(a(t.target_drops, 'irontail').tolist(), [0, -1, 0, 0, 0, 0, 0])
        self.assertTrue(bool(a(t.speed_drop, 'mudshot')))
        self.assertTrue(bool(a(t.confusion, 'signalbeam')))
        self.assertEqual(a(t.self_boosts, 'steelwing').tolist(), [0, 1, 0, 0, 0, 0, 0])
        self.assertTrue(bool(a(t.self_omni, 'silverwind')))
        for name in ('splash', 'tackle'):
            self.assertEqual(int(a(t.chance, name)), 0)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class TableRowTests(unittest.TestCase):
    """Each batch row against the literals read from the export (EXPECTED, with file:line per row)."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import mechanics as m, secondary
        cls.t = secondary.from_metadata(metadata(MOVES))
        cls.code = {None: m.NONE, 'par': m.PAR, 'brn': m.BRN, 'psn': m.PSN, 'tox': m.TOX, 'frz': m.FRZ}

    def check(self, names):
        a = lambda x: np.asarray(x)
        for name in names:
            chance, status, flinch, confusion, target, user = EXPECTED[name]
            i = MOVES.index(name)
            with self.subTest(move=name):
                self.assertEqual(int(a(self.t.chance)[i]), chance)
                self.assertEqual(int(a(self.t.status)[i]), self.code[status])
                self.assertEqual(bool(a(self.t.flinch)[i]), flinch)
                self.assertEqual(bool(a(self.t.confusion)[i]), confusion)
                speed_only = target == SPEED_ONLY
                self.assertEqual(bool(a(self.t.speed_drop)[i]), speed_only)
                self.assertEqual(a(self.t.target_drops)[i].tolist(), Z if speed_only else target)
                self.assertEqual(a(self.t.self_boosts)[i].tolist(), user)
                # spd_drop stays with its three existing moves; self_omni with Silver Wind / Ancient Power.
                self.assertFalse(bool(a(self.t.spd_drop)[i]))
                self.assertFalse(bool(a(self.t.self_omni)[i]))

    def test_d13_status_rows(self):self.check(D13)
    def test_d14_flinch_rows(self):self.check(D14)
    def test_d15_confusion_rows(self):self.check(D15)
    def test_d16_drop_rows(self):self.check(D16)
    def test_d17_self_boost_rows(self):self.check(D17)

    def test_every_member_has_an_expected_row(self):
        self.assertEqual(sorted(EXPECTED), sorted(BATCH))
        self.assertEqual(len(BATCH), 37)


@unittest.skipUnless(HAS_JAX and shutil.which('node') and showdown_root(), 'requires JAX, node and a built Showdown')
class SimulatorDataTests(unittest.TestCase):
    """Each batch row against the pinned simulator's Gen 3 data (the oracle), not against constants in the code."""
    @classmethod
    def setUpClass(cls):
        from gpu_engine import mechanics as m, move_proof, secondary
        cls.facts = move_proof.load_facts(shutil.which('node'), showdown_root())['moves']
        cls.s, cls.m = secondary.from_metadata(metadata(MOVES)), m
        cls.status = {'par': m.PAR, 'brn': m.BRN, 'psn': m.PSN, 'tox': m.TOX, 'slp': m.SLP, 'frz': m.FRZ}

    def stages(self, boosts):
        return [int((boosts or {}).get(k, 0)) for k in STAGES]

    def test_rows_match_the_simulator(self):
        a = lambda t: np.asarray(t)
        for move in BATCH:
            with self.subTest(move=move):
                i = MOVES.index(move)
                entries = self.facts[move]['secondaries']
                self.assertEqual(len(entries), 1, entries)
                entry = entries[0]
                self.assertEqual(int(a(self.s.chance)[i]), entry['chance'])
                self.assertEqual(int(a(self.s.status)[i]), self.status.get(entry['status'], self.m.NONE))
                self.assertEqual(bool(a(self.s.flinch)[i]), entry['volatileStatus'] == 'flinch')
                self.assertEqual(bool(a(self.s.confusion)[i]), entry['volatileStatus'] == 'confusion')
                want = self.stages(entry['boosts'])
                speed_only = want == SPEED_ONLY
                self.assertEqual(bool(a(self.s.speed_drop)[i]), speed_only)
                self.assertEqual(a(self.s.target_drops)[i].tolist(), Z if speed_only else want)
                self.assertEqual(a(self.s.self_boosts)[i].tolist(), self.stages((entry['self'] or {}).get('boosts')))

    def test_literals_match_the_simulator(self):
        """EXPECTED (the literals above) equals the oracle too, so a moved export line cannot hide a stale literal."""
        for move in BATCH:
            with self.subTest(move=move):
                chance, status, flinch, confusion, target, user = EXPECTED[move]
                entry = self.facts[move]['secondaries'][0]
                self.assertEqual((entry['chance'], entry['status']), (chance, status))
                self.assertEqual(entry['volatileStatus'] == 'flinch', flinch)
                self.assertEqual(entry['volatileStatus'] == 'confusion', confusion)
                self.assertEqual(self.stages(entry['boosts']), target)
                self.assertEqual(self.stages((entry['self'] or {}).get('boosts')), user)


@unittest.skipUnless(HAS_JAX, 'requires JAX')
class BehaviourTests(unittest.TestCase):
    """The existing secondary paths on the new rows (no new mechanism: these pin that the rows reach them)."""
    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        from gpu_engine import mechanics as m, secondary
        from gpu_engine.state import FLINCH, empty_state
        from gpu_engine.weather import SUN
        cls.j, cls.m, cls.sec, cls.FLINCH, cls.SUN = j, m, secondary, FLINCH, SUN
        # staticmethod: a plain function stored on the class would be bound and receive `self` first.
        cls.empty = staticmethod(empty_state)
        cls.t = secondary.from_metadata(metadata(MOVES))

    def live(self, batch=1, *, target_type='normal', target_ability='_none', user_ability='_none'):
        """Both actives at 100/100 HP, Normal type unless `target_type`, unstatused, zero stages (the fixture of
        tests/test_gpu_engine_secondary.py's live(), trimmed to the fields secondary.apply/apply_chance_effects read)."""
        j = self.j;s = self.empty(batch, seed=31)
        return s._replace(hp=j.full_like(s.hp, 100), max_hp=j.full_like(s.hp, 100),
            types=s.types.at[:, :, :, 0].set(TYPES.index('normal')).at[:, 1, 0, 0].set(TYPES.index(target_type)),
            ability=s.ability.at[:, 1, 0].set(ABILITIES.index(target_ability))
                .at[:, 0, 0].set(ABILITIES.index(user_ability)),
            done=j.zeros_like(s.done))

    def move(self, state, name):
        return self.j.full(state.active.shape[0], MOVES.index(name), self.j.int32)

    def apply(self, state, name, roll, **kw):
        return self.sec.apply(state, 0, self.move(state, name), roll, self.t, eligible=True, **kw)

    def chance(self, state, name, roll, duration=0, **kw):
        return self.sec.apply_chance_effects(state, 0, self.move(state, name), roll, duration, self.t,
                                             eligible=True, **kw)

    def test_d13_thresholds_on_a_hundred_rolls(self):
        """Exactly `chance` of the 100 rolls inflict the status (Serene Grace doubles, capped by the 100 rolls).

        sim/battle-actions.ts:1403 draws random(100) (0..99) for every entry and :1406-1407 applies it when
        roll < chance; Serene Grace's Gen 3 view (data/mods/gen4/abilities.ts:406-415, gen3 inherits gen4 per
        data/mods/gen3/scripts.ts:2) doubles the chance with no cap, so a doubled 100 (Zap Cannon) procs on all 100
        rolls. `chance` is the EXPECTED literal (file:line on its row); every D13 target here is Normal, which no
        status type immunity names (data/conditions.ts, sim/pokemon.ts:1736)."""
        j = self.j
        for name in D13:
            chance, status, *_ = EXPECTED[name]
            for grace in (False, True):
                with self.subTest(move=name, grace=grace):
                    s = self.live(100, user_ability='serenegrace' if grace else '_none')
                    r = self.apply(s, name, j.arange(100))
                    want = min(100, chance * (2 if grace else 1))
                    self.assertGreater(want, 0)
                    self.assertEqual(int((r.status[:, 1, 0] != 0).sum()), want)

    def test_poison_fang_writes_toxic_with_stage_zero(self):
        """30% tox (data/mods/gen5/moves.ts:618-624): roll 29 procs, 30 does not, 59 under Serene Grace procs.
        tox onStart sets stage 0 (data/conditions.ts:142); Poison/Steel are immune through runStatusImmunity('psn')
        (sim/pokemon.ts:1736); Immunity's onSetStatus refuses tox (data/abilities.ts:2103-2108); Shield Dust keeps only
        self entries (data/abilities.ts:4230-4233); a Substitute hit nulls the target before secondaries
        (sim/battle-actions.ts:1123-1125, :1160); trySetStatus passes an existing status, which fails
        (sim/pokemon.ts:1692-1693, 1722-1730). First residual: stage 1, floor(100/16)*1 = 6 (data/conditions.ts:155-159)."""
        m = self.m
        r = self.apply(self.live(), 'poisonfang', 29)
        self.assertEqual((int(r.status[0, 1, 0]), int(r.status_counter[0, 1, 0])), (m.TOX, 0))
        self.assertEqual(int(self.apply(self.live(), 'poisonfang', 30).status[0, 1, 0]), m.NONE)
        self.assertEqual(int(self.apply(self.live(user_ability='serenegrace'), 'poisonfang', 59).status[0, 1, 0]), m.TOX)
        for kw in (dict(target_type='poison'), dict(target_type='steel'), dict(target_ability='immunity'),
                   dict(target_ability='shielddust')):
            with self.subTest(**kw):
                self.assertEqual(int(self.apply(self.live(**kw), 'poisonfang', 0).status[0, 1, 0]), m.NONE)
        # A substitute hit and an already statused target receive nothing.
        self.assertEqual(int(self.apply(self.live(), 'poisonfang', 0, substitute_hit=True).status[0, 1, 0]), m.NONE)
        s = self.live();s = s._replace(status=s.status.at[0, 1, 0].set(m.PAR))
        self.assertEqual(int(self.apply(s, 'poisonfang', 0).status[0, 1, 0]), m.PAR)
        # Toxic's residual then deals 1/16 at stage 1 (existing mechanics.major_status_residual).
        res = m.major_status_residual(r.hp[0, 1, 0], r.max_hp[0, 1, 0], r.status[0, 1, 0], r.status_counter[0, 1, 0])
        self.assertEqual((int(res.damage), int(res.counter)), (6, 1))

    def test_status_type_guards(self):
        """Fire/brn, Ice/frz, Poison and Steel/psn type immunity via runStatusImmunity (sim/pokemon.ts:1736, 2300-2310);
        Sunny Day's onImmunity refuses frz (data/conditions.ts:583-586); Zap Cannon's 100 passes roll 99
        (sim/battle-actions.ts:1403-1407)."""
        m = self.m
        for name, typ in (('ember', 'fire'), ('powdersnow', 'ice'), ('sludge', 'poison'), ('smog', 'steel')):
            with self.subTest(move=name):
                self.assertEqual(int(self.apply(self.live(target_type=typ), name, 0).status[0, 1, 0]), m.NONE)
                self.assertNotEqual(int(self.apply(self.live(), name, 0).status[0, 1, 0]), m.NONE)
        # Sun blocks the freeze (existing status_allowed).
        self.assertEqual(int(self.apply(self.live(), 'powdersnow', 0, effective_weather=self.SUN).status[0, 1, 0]), m.NONE)
        # Zap Cannon's 100% entry procs on the top roll.
        self.assertEqual(int(self.apply(self.live(), 'zapcannon', 99).status[0, 1, 0]), m.PAR)

    def test_d14_flinch(self):
        """roll chance-1 flinches, roll chance does not (sim/battle-actions.ts:1406-1407); Inner Focus's
        onTryAddVolatile refuses flinch (data/abilities.ts:2154-2155; gen7 mod :34-38 only drops onTryBoost); Shield
        Dust keeps only self entries (data/abilities.ts:4230-4233). A flinch entry carries no status."""
        for name in D14:
            chance = EXPECTED[name][0]
            with self.subTest(move=name):
                hit = self.apply(self.live(), name, chance - 1)
                self.assertTrue(bool(hit.volatile[0, 1, 0] & self.FLINCH))
                self.assertFalse(bool(self.apply(self.live(), name, chance).volatile[0, 1, 0] & self.FLINCH))
                for ability in ('innerfocus', 'shielddust'):
                    r = self.apply(self.live(target_ability=ability), name, 0)
                    self.assertFalse(bool(r.volatile[0, 1, 0] & self.FLINCH), ability)
                self.assertEqual(int(hit.status[0, 1, 0]), self.m.NONE)

    def test_d15_confusion_duration_and_own_tempo(self):
        """confusion onStart time = random(2, 6) (data/conditions.ts:173-174; gen4 mod :65-86 replaces only
        onBeforeMove): draw 3 gives 5. Own Tempo's onTryAddVolatile returns null (data/abilities.ts:3151-3153; gen7 mod
        :70-73 only drops onTryBoost); an already confused target fails, confusion has no onRestart
        (sim/pokemon.ts:2006-2007)."""
        for name in D15:
            chance = EXPECTED[name][0]
            with self.subTest(move=name):
                r, attempted = self.chance(self.live(), name, chance - 1, 3)
                self.assertEqual(int(r.confusion_counter[0, 1, 0]), 5)
                self.assertTrue(bool(attempted[0]))
                r, _ = self.chance(self.live(), name, chance, 3)
                self.assertEqual(int(r.confusion_counter[0, 1, 0]), 0)
                r, _ = self.chance(self.live(target_ability='owntempo'), name, 0, 3)
                self.assertEqual(int(r.confusion_counter[0, 1, 0]), 0)
                s = self.live();s = s._replace(confusion_counter=s.confusion_counter.at[0, 1, 0].set(2))
                r, _ = self.chance(s, name, 0, 3)
                self.assertEqual(int(r.confusion_counter[0, 1, 0]), 2)

    def test_d16_speed_drops_through_apply(self):
        """10% spe -1 (EXPECTED rows): Clear Body / White Smoke delete foe-caused drops (data/abilities.ts:523-537,
        5484-5498); Shield Dust (data/abilities.ts:4230-4233); -6 is a no-op through getCappedBoost
        (sim/pokemon.ts:1231-1239)."""
        for name in ('bubble', 'bubblebeam', 'constrict'):
            with self.subTest(move=name):
                r = self.apply(self.live(), name, 9)
                self.assertEqual(r.boosts[0, 1, 0].tolist(), SPEED_ONLY)
                self.assertEqual(self.apply(self.live(), name, 10).boosts[0, 1, 0].tolist(), Z)
                for ability in ('clearbody', 'whitesmoke', 'shielddust'):
                    self.assertEqual(self.apply(self.live(target_ability=ability), name, 0).boosts[0, 1, 0].tolist(), Z)
                s = self.live();s = s._replace(boosts=s.boosts.at[0, 1, 0, 4].set(-6))
                self.assertEqual(int(self.apply(s, name, 0).boosts[0, 1, 0, 4]), -6)
                # The chance-effects pass adds nothing more for a Speed-only row.
                r2, attempted = self.chance(r, name, 9)
                self.assertEqual(r2.boosts[0, 1, 0].tolist(), SPEED_ONLY)
                self.assertFalse(bool(attempted[0]))

    def test_d16_other_drops_through_chance_effects(self):
        """Clear Body / White Smoke (data/abilities.ts:523-537, 5484-5498), Shield Dust (:4230-4233), a Substitute hit
        (sim/battle-actions.ts:1123-1125); Hyper Cutter guards only atk (data/abilities.ts:1941-1950), Keen Eye only
        accuracy (data/abilities.ts:2260-2269; gen5 mod :32-35 drops only onModifyMove)."""
        for name in ('acid', 'aurorabeam', 'crushclaw', 'lusterpurge', 'mistball', 'muddywater', 'octazooka'):
            chance, _, _, _, target, _ = EXPECTED[name]
            with self.subTest(move=name):
                # apply() leaves the stages alone (no spd_drop, no speed_drop) ...
                self.assertEqual(self.apply(self.live(), name, 0).boosts[0, 1, 0].tolist(), Z)
                # ... and apply_chance_effects lowers exactly the listed stage below the chance.
                r, attempted = self.chance(self.live(), name, chance - 1)
                self.assertEqual(r.boosts[0, 1, 0].tolist(), target)
                self.assertTrue(bool(attempted[0]))
                r, _ = self.chance(self.live(), name, chance)
                self.assertEqual(r.boosts[0, 1, 0].tolist(), Z)
                for ability in ('clearbody', 'whitesmoke', 'shielddust'):
                    r, _ = self.chance(self.live(target_ability=ability), name, 0)
                    self.assertEqual(r.boosts[0, 1, 0].tolist(), Z, ability)
                r, _ = self.chance(self.live(), name, 0, substitute_hit=True)
                self.assertEqual(r.boosts[0, 1, 0].tolist(), Z)
        # Hyper Cutter keeps Attack (Aurora Beam); Keen Eye keeps accuracy (Muddy Water, Octazooka); neither guards Def.
        r, _ = self.chance(self.live(target_ability='hypercutter'), 'aurorabeam', 0)
        self.assertEqual(r.boosts[0, 1, 0].tolist(), Z)
        for name in ('muddywater', 'octazooka'):
            r, _ = self.chance(self.live(target_ability='keeneye'), name, 0)
            self.assertEqual(r.boosts[0, 1, 0].tolist(), Z)
        r, _ = self.chance(self.live(target_ability='hypercutter'), 'crushclaw', 0)
        self.assertEqual(r.boosts[0, 1, 0].tolist(), [0, -1, 0, 0, 0, 0, 0])

    def test_d17_metal_claw_raises_the_user(self):
        """10% self atk +1 (data/moves.ts:11704-11711). Shield Dust keeps self entries (data/abilities.ts:4232); +6 is a
        no-op (sim/pokemon.ts:1231-1239)."""
        r, attempted = self.chance(self.live(), 'metalclaw', 9)
        self.assertEqual(r.boosts[0, 0, 0].tolist(), [1, 0, 0, 0, 0, 0, 0])
        self.assertEqual(r.boosts[0, 1, 0].tolist(), Z)
        self.assertTrue(bool(attempted[0]))
        r, _ = self.chance(self.live(), 'metalclaw', 10)
        self.assertEqual(r.boosts[0, 0, 0].tolist(), Z)
        # A self entry survives the target's Shield Dust and Substitute, and +6 is a no-op.
        r, _ = self.chance(self.live(target_ability='shielddust'), 'metalclaw', 0, substitute_hit=True)
        self.assertEqual(r.boosts[0, 0, 0].tolist(), [1, 0, 0, 0, 0, 0, 0])
        s = self.live();s = s._replace(boosts=s.boosts.at[0, 0, 0, 0].set(6))
        r, _ = self.chance(s, 'metalclaw', 0)
        self.assertEqual(int(r.boosts[0, 0, 0, 0]), 6)
        # apply() does not touch the user for this row (it is not a self_omni move).
        self.assertEqual(self.apply(self.live(), 'metalclaw', 0).boosts[0, 0, 0].tolist(), Z)


if __name__ == '__main__':
    unittest.main()
