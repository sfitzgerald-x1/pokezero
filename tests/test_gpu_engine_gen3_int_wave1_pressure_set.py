"""Wave-1 integration, part C: the self/ally-targeted move set of the public Pressure consumers, and the Ghost status at
the declaration that the public PP ledger's two wired callers now pass.

1. THE SET. pokezero.belief._NEVER_PRESSURED_POOL_MOVES is now the full Gen 3 rule: every Gen 3 move (num <= 354) whose
   target, resolved through the gen3 mod chain, is self, allySide, allyTeam, adjacentAlly or allies (gpu_engine/pressure
   NON_FOE_MOVES), plus Curse's non-Ghost form. Pressure's onDeductPP returns nothing for a target that is the user
   (data/mods/gen4/abilities.ts:377-380), and getMoveTargets gives a self/ally move only the user (sim/pokemon.ts:830-876),
   so each of these costs 1 PP into a living Pressure holder; a foe-targeted control (Body Slam, target normal) costs 2.
   The three public readers of the set:
   - the host belief ledger (pokezero.belief.PublicBattleBeliefEngine, _pressure_targets_foe);
   - the device public PP ledger (gpu_engine.public_moves.record_move, MoveTables.foe_targeted);
   - the device public hook (gpu_engine.engine_device_public_hooks.move, belief_tables.public_foe_targeted).
   Reflect, Light Screen, Safeguard and Mist (allySide; already wired on this branch) and four more of the 39 moves that
   were missing: Splash, Detect, Cosmic Power (self) and Howl (base "allies", gen7 mod "self", data/mods/gen7/moves.ts:450).
   A self-targeted move called by Sleep Talk: Sleep Talk pays 1 (no Pressure extra) under the December rule, where a
   foe-targeted call pays 2 (data/mods/gen3/scripts.ts callerMoveForPressure).
2. THE LEDGER'S INPUT. gpu_engine.public_context.consume passes user_is_ghost (declared_user_ghost: the live-type overlay
   standing BEFORE the move row, else the public species' dex typing) to both callers of public_moves.record_move: its
   direct call (no ordered summary) and public_belief_refresh.record_move (ordered summary refresh), and refuses the row
   (curse_target_refusal: public_moves.CURSE_TARGET_UNDECIDED) only where that status is undecided. Curse cases through
   both: a non-Ghost user 1, a Ghost user 2, a type change before the use to Ghost (2) and from Ghost (1), a final type
   different from the declaration's (1), Transform (a transformed user never charges the real-set ledger) and an
   unresolved forme change (undecided: refused into Pressure, decided without it).

Nothing in this file has been run by its author.
"""
import dataclasses
import importlib.util
import os
import shutil
import sys
import unittest
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

HAS_JAX = importlib.util.find_spec('jax') is not None
NODE = os.environ.get('A_NODE') or os.environ.get('NODE') or shutil.which('node')

APRIL = 'f76228a1354b5d0f307ca2d16101294ad3a2308b'
DECEMBER = '24c80eefdadc02bbcac1d3a3e69c9f89dad244f7'

# The Gen 3 self/ally moves, re-derived from the pinned simulator (data/moves.ts target lines joined to the move blocks
# with num <= 354, then the gen3..gen8 mod target overrides; wave-1 integration part C's RESULT.md has the table).
GEN3_NON_FOE = frozenset("""
acidarmor agility amnesia aromatherapy assist barrier batonpass bellydrum bide bulkup calmmind camouflage charge
conversion cosmicpower defensecurl destinybond detect doubleteam dragondance endure focusenergy followme growth grudge
harden healbell helpinghand howl imprison ingrain irondefense lightscreen magiccoat meditate metronome milkdrink
minimize mirrormove mist moonlight morningsun naturepower protect recover recycle reflect refresh rest safeguard sharpen
slackoff sleeptalk snatch softboiled splash stockpile substitute swallow swordsdance synthesis tailglow teleport wish
withdraw
""".split())
# The eight self/ally moves this file drives through every reader: (wire name, id).
SELF_MOVES = (('Reflect', 'reflect'), ('Light Screen', 'lightscreen'), ('Safeguard', 'safeguard'), ('Mist', 'mist'),
              ('Splash', 'splash'), ('Detect', 'detect'), ('Cosmic Power', 'cosmicpower'), ('Howl', 'howl'))
CONTROL = ('Body Slam', 'bodyslam')


class TheSetTests(unittest.TestCase):
    """The consumers' set against the re-derived Gen 3 list and the engine's (pure Python)."""

    def test_the_set_is_the_full_gen3_rule_plus_curse(self):
        from pokezero.belief import _NEVER_PRESSURED_POOL_MOVES
        self.assertEqual(len(GEN3_NON_FOE), 65)
        self.assertEqual(set(_NEVER_PRESSURED_POOL_MOVES), set(GEN3_NON_FOE) | {'curse'})
        for _, move in SELF_MOVES:
            self.assertIn(move, _NEVER_PRESSURED_POOL_MOVES)
        self.assertNotIn('bodyslam', _NEVER_PRESSURED_POOL_MOVES)
        self.assertNotIn('spikes', _NEVER_PRESSURED_POOL_MOVES)   # foeSide with mustpressure: pressured

    def test_the_engine_set_agrees(self):
        import ast
        source = (HERE.parent / 'gpu_engine' / 'pressure.py').read_text(encoding='utf-8')
        node = next(n for n in ast.parse(source).body if isinstance(n, ast.Assign)
                    and any(isinstance(t, ast.Name) and t.id == 'NON_FOE_MOVES' for t in n.targets))
        self.assertEqual(set(node.value.args[0].func.value.value.split()), set(GEN3_NON_FOE))

    def test_the_target_rule(self):
        from pokezero.belief import _pressure_targets_foe
        for _, move in SELF_MOVES:
            self.assertFalse(_pressure_targets_foe(move, user_is_ghost=False))
            self.assertFalse(_pressure_targets_foe(move, user_is_ghost=True))
        self.assertTrue(_pressure_targets_foe('bodyslam', user_is_ghost=False))
        self.assertEqual([_pressure_targets_foe('curse', user_is_ghost=g) for g in (False, True)], [False, True])


# ---------------------------------------------------------------------------------------------------------------------
# Reader 1: the host belief ledger.
OPENING = ['|start', '|switch|p1a: Zapdos|Zapdos, L77|100/100', '|switch|p2a: Snorlax|Snorlax, L79, M|100/100',
           '|-ability|p1a: Zapdos|Pressure|[silent]']
NO_PRESSURE = ['|start', '|switch|p1a: Blissey|Blissey, L75, F|100/100', '|switch|p2a: Snorlax|Snorlax, L79, M|100/100']


class HostLedgerTests(unittest.TestCase):
    """pokezero.belief.PublicBattleBeliefEngine: Snorlax (p2) against a public Pressure Zapdos (p1)."""

    def uses(self, lines, move, revision=DECEMBER):
        from pokezero.belief import PublicBattleBeliefEngine
        from pokezero.showdown import parse_showdown_replay
        engine = PublicBattleBeliefEngine.from_events(
            parse_showdown_replay(lines, battle_id='battle-gen3randombattle-pressure-set').public_events,
            simulator_revision=revision)
        snorlax = next(m for m in engine.snapshot().side('p2') if m.species.lower().startswith('snorlax'))
        return dict(snorlax.move_uses).get(move, 0)

    def test_each_self_move_into_pressure_charges_one_and_the_control_two(self):
        for name, move in SELF_MOVES:
            with self.subTest(move=move):
                self.assertEqual(self.uses([*OPENING, f'|move|p2a: Snorlax|{name}|p2a: Snorlax', '|turn|1'], move), 1)
                self.assertEqual(self.uses([*NO_PRESSURE, f'|move|p2a: Snorlax|{name}|p2a: Snorlax', '|turn|1'], move), 1)
        self.assertEqual(self.uses([*OPENING, '|move|p2a: Snorlax|Body Slam|p1a: Zapdos', '|turn|1'], 'bodyslam'), 2)
        self.assertEqual(self.uses([*NO_PRESSURE, '|move|p2a: Snorlax|Body Slam|p1a: Blissey', '|turn|1'], 'bodyslam'), 1)

    def test_a_called_self_move_through_sleep_talk(self):
        for called, target, sleep_talk in (('Splash', 'p2a: Snorlax', 1), ('Reflect', 'p2a: Snorlax', 1),
                                           ('Body Slam', 'p1a: Zapdos', 2)):
            with self.subTest(called=called):
                lines = [*OPENING, '|cant|p2a: Snorlax|slp', '|move|p2a: Snorlax|Sleep Talk|p2a: Snorlax',
                         f'|move|p2a: Snorlax|{called}|{target}|[from] move: Sleep Talk', '|turn|1']
                self.assertEqual(self.uses(lines, 'sleeptalk'), sleep_talk)
                self.assertEqual(self.uses(lines, 'sleeptalk', APRIL), 1)   # April: Sleep Talk never pays the extra
                self.assertEqual(self.uses(lines, called.lower().replace(' ', '')), 0)


# ---------------------------------------------------------------------------------------------------------------------
# Reader 2: the device public PP ledger, record_move.
@unittest.skipUnless(HAS_JAX, 'requires isolated JAX')
class DeviceLedgerTests(unittest.TestCase):
    """gpu_engine.public_moves.record_move over a catalog whose dex names the eight moves (the fixture of
    tests/test_gpu_engine_public_moves.py, its dex extended)."""

    @classmethod
    def setUpClass(cls):
        import jax.numpy as j
        import test_gpu_engine_public_moves as fixture
        from gpu_engine import public_moves as p, public_belief as b, public_mon_state as m
        from pokezero.dex import ShowdownDex
        fixture.PublicMovesTests.setUpClass()
        f = fixture.PublicMovesTests
        moves = dict(f.dex.moves)
        for name, key in SELF_MOVES:
            moves[key] = dataclasses.replace(moves['rest'], id=key, name=name, pp=20)
        dex = ShowdownDex(moves, {}, {})
        cls.j, cls.p, cls.b, cls.m, cls.host = j, p, b, m, f.host
        cls.catalogs = {r: p.compile_moves(f.host, dex, f.vocab, simulator_revision=r) for r in (APRIL, DECEMBER)}

    def initial(self, tables):
        j, p, b, m = self.j, self.p, self.b, self.m
        mons = m.initialize(1)
        for side, species in [(0, 'Snorlax'), (1, 'Absol')]:
            mons, admitted = m.arrive(mons, side=side, slot=0, encounter=1, species=10 + side,
                source_species=self.host.species_id(species), level=80, gender=0,
                hp_numerator=100, hp_denominator=100, status=m.NONE)
            self.assertTrue(bool(admitted.all()))
        species = j.zeros((1, 2, 6), j.int32).at[:, 0, 0].set(self.host.species_id('Absol')).at[:, 1, 0].set(
            self.host.species_id('Snorlax'))
        beliefs, state = b.initialize(species, self.host.device), p.initialize(1, tables)
        for side in [0, 1]:
            state, _ = p.arrive(state, tables, side=side)
        return state, beliefs, mons

    def use(self, revision, steps, pressure=True):
        """Fold `steps` ((move id, caller), ...) for side 0 against opposing Pressure; returns ({move: uses}, charges)."""
        catalog = self.catalogs[revision]; tables = catalog.device; j = self.j
        state, beliefs, mons = self.initial(tables)
        charges = []
        for move, caller in steps:
            result = self.p.record_move(state, beliefs, mons, tables, self.host.device, side=0, slot=0, encounter=1,
                move_id=catalog.move_id(move), caller=caller, has_from=caller != self.p.NONE,
                transformed=j.asarray([False]), opposing_pressure=j.asarray([pressure]), wire_target_side=-1)
            self.assertTrue(bool(result.admitted[0]), move)
            charges.append(int(result.charge[0]))
            state, beliefs = result.state, result.beliefs
        ids = state.move_ids[0, 0, 0].tolist(); uses = state.uses[0, 0, 0].tolist()
        return {catalog.names[i]: u for i, u in zip(ids, uses) if i}, charges

    def test_catalog_rows(self):
        for revision, catalog in self.catalogs.items():
            t = catalog.device
            for _, move in SELF_MOVES:
                self.assertFalse(bool(t.foe_targeted[catalog.move_id(move)]), move)
            self.assertTrue(bool(t.foe_targeted[catalog.move_id('bodyslam')]))

    def test_each_self_move_into_pressure_charges_one_and_the_control_two(self):
        N = self.p.NONE
        for revision in (APRIL, DECEMBER):
            for _, move in SELF_MOVES:
                with self.subTest(revision=revision[:8], move=move):
                    self.assertEqual(self.use(revision, [(move, N)])[1], [1])
            self.assertEqual(self.use(revision, [('bodyslam', N)])[1], [2])
            self.assertEqual(self.use(revision, [('bodyslam', N)], pressure=False)[1], [1])

    def test_a_called_self_move_through_sleep_talk(self):
        N, S = self.p.NONE, self.p.SLEEP_TALK
        for revision, extra in ((APRIL, 0), (DECEMBER, 1)):
            for called, pays in (('splash', 0), ('reflect', 0), ('bodyslam', extra)):
                with self.subTest(revision=revision[:8], called=called):
                    uses, _ = self.use(revision, [('sleeptalk', N), (called, S)])
                    self.assertEqual(uses['sleeptalk'], 1 + pays)
                    self.assertEqual(uses.get(called, 0), 0)


# ---------------------------------------------------------------------------------------------------------------------
# Reader 3: the device public hook, with real belief tables (the harness of tests/test_gpu_engine_gen3_w15_pressure_hook.py).
HOOK_MOVES = ['_none', *(move for _, move in SELF_MOVES), 'bodyslam', 'sleeptalk', 'struggle']
IMMUNITY, PRESSURE = 1, 2


@unittest.skipUnless(HAS_JAX and NODE, 'requires JAX and Node (the real source and dex)')
class DeviceHookTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from _showdown_root import engine_showdown_root
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        from gpu_engine import engine_device_observation as obs, public_belief, v4_encoder
        from pokezero.dex import load_showdown_dex_cached
        from pokezero.randbat import Gen3RandbatSource, RandbatSourceMetadata, load_gen3_randbat_source_cached
        from pokezero.randbat_vocab import gen3_category_vocabulary
        from pokezero.recorded_mirror_roots import CHAMPION_CONTRACT
        root = engine_showdown_root()
        real = load_gen3_randbat_source_cached(root)
        kept = ('snorlax', 'suicune')
        source = Gen3RandbatSource(
            RandbatSourceMetadata('gen3randombattle', 3, None, None, None, 'int1c-pp-' + real.metadata.source_hash),
            {k: real.universes[k] for k in kept}, move_metadata=real.move_metadata,
            species_metadata=real.species_metadata)
        catalog = v4_encoder.compile_encoder(
            public_belief.compile_source(source), load_showdown_dex_cached(root),
            gen3_category_vocabulary(root, include_feature_pack_v4=True), checkpoint_sha256='a' * 64,
            feature_masks=CHAMPION_CONTRACT['feature_masks'], simulator_revision=ENGINE_MECHANICS_REVISION)
        meta = dict(vocabulary=dict(species=['_none', *kept], types=['_none', 'normal', 'water', 'ghost'],
                                    abilities=['_none', 'immunity', 'pressure'], items=['_none', 'leftovers'],
                                    moves=list(HOOK_MOVES)))
        cls.belief = obs.compile_tables(meta, catalog=catalog).belief

    def charges(self, moves, pressure, *, called=False):
        """move_pp_used [B, 4] of side 1's active as observer 0 reads it: each lane uses `moves[i]` directly, or (called)
        Sleep Talk then calls it; pressure[i]: observer 0's own active holds Pressure (else Immunity)."""
        import jax
        import jax.numpy as j
        from gpu_engine import engine_device_public_hooks as h, engine_device_trackers as tr
        from gpu_engine.state import empty_state
        b = len(moves)
        state = empty_state(b)._replace(
            done=j.zeros(b, bool), species=j.full((b, 2, 6), 1, j.int32), hp=j.full((b, 2, 6), 100, j.int32),
            max_hp=j.full((b, 2, 6), 100, j.int32), level=j.full((b, 2, 6), 80, j.int32),
            ability=j.zeros((b, 2, 6), j.int32).at[:, 0, 0].set(
                j.asarray([PRESSURE if p else IMMUNITY for p in pressure], j.int32)))
        move = j.asarray([HOOK_MOVES.index(m) for m in moves], j.int32)
        caller = j.full(b, HOOK_MOVES.index('sleeptalk'), j.int32)
        yes = j.ones(b, bool)

        def write(state):
            c = h.initialize(state, self.belief)
            if called:
                c = h.move(c, state, 1, caller, yes, pp_use=True)
                c = h.move(c, state, 1, move, yes, pp_use=False, count_turn=False, caller_move=caller)
            else:
                c = h.move(c, state, 1, move, yes, pp_use=True)
            return tr.readout(c.trackers, j.zeros(b, j.int32))
        return np.asarray(jax.jit(write)(state).move_pp_used)[:, 0]

    def test_the_tables_mark_the_moves(self):
        foe_targeted = np.asarray(self.belief.public_foe_targeted)
        self.assertFalse(foe_targeted[[HOOK_MOVES.index(m) for _, m in SELF_MOVES]].any())
        self.assertTrue(bool(foe_targeted[HOOK_MOVES.index('bodyslam')]))

    def test_each_self_move_into_pressure_charges_one_and_the_control_two(self):
        moves = [m for _, m in SELF_MOVES] * 2 + ['bodyslam', 'bodyslam']
        pressure = [True] * len(SELF_MOVES) + [False] * len(SELF_MOVES) + [True, False]
        used = self.charges(moves, pressure)
        self.assertEqual(used[:, 0].tolist(), [1] * (2 * len(SELF_MOVES)) + [2, 1])

    def test_a_called_self_move_through_sleep_talk(self):
        used = self.charges(['splash', 'reflect', 'bodyslam'], [True, True, True], called=True)
        self.assertEqual(used[:, 0].tolist(), [1, 1, 2])   # Sleep Talk's slot (the engine revision charges the caller)
        self.assertEqual(used[:, 1].tolist(), [0, 0, 0])   # the called slot pays nothing


# ---------------------------------------------------------------------------------------------------------------------
# Item 2: Curse through the two wired callers of record_move in gpu_engine.public_context.consume.
GHOST_TYPES = ('type:normal', 'type:ghost', 'type:poison', 'type:dark', 'type:psychic')
# (species, types, moves, ability) added to the fixture's dex and set source.
ADDED = (('Snorlax', ('Normal',), ('Curse', 'Rest', 'Sleep Talk', 'Body Slam'), 'Immunity'),
         ('Absol', ('Dark',), None, None),
         ('Gardevoir', ('Psychic',), None, None),
         ('Gengar', ('Ghost', 'Poison'), ('Curse', 'Sleep Talk', 'Shadow Ball', 'Rest'), 'Levitate'),
         ('Kecleon', ('Normal',), ('Curse', 'Shadow Ball', 'Return', 'Rest'), 'Color Change'),
         ('Ditto', ('Normal',), ('Transform',), 'Limber'),
         ('Dusclops', ('Ghost',), ('Curse', 'Shadow Ball', 'Rest', 'Sleep Talk'), 'Pressure'))


def _extend(cls):
    """Extend a context fixture's dex, vocabulary and set source with the Curse users of ADDED (cls keeps the fixture's
    modules: b, p, a, items, f)."""
    from pokezero.category_vocab import CategoryVocabulary
    from pokezero.dex import ShowdownDex, SpeciesInfo, normalize_id
    from pokezero.randbat import Gen3RandbatSpeciesUniverse, Gen3RandbatVariant
    moves = dict(cls.dex.moves)
    for name in ('Curse', 'Transform', 'Return', 'Shadow Ball', 'Body Slam', 'Rest', 'Sleep Talk'):
        key = normalize_id(name)
        if key not in moves:
            moves[key] = dataclasses.replace(moves['bodyslam'], id=key, name=name, pp=10)
    species = dict(cls.dex.species)
    universes = dict(cls.source.universes)
    for number, (name, types, set_moves, ability) in enumerate(ADDED, start=50):
        key = normalize_id(name)
        old = species.get(key)
        species[key] = SpeciesInfo(key, name, types, dict(getattr(old, 'base_stats', None) or {}) if old else {})
        if set_moves is None:
            continue
        variant = Gen3RandbatVariant(str(number), 'fixture', name, 'fixture', 80, set_moves, ability, 'Leftovers')
        if key in universes:
            universes[key] = dataclasses.replace(universes[key], variants=tuple(universes[key].variants) + (variant,))
        else:
            universes[key] = Gen3RandbatSpeciesUniverse(name, 80, (variant,))
    cls.dex = ShowdownDex(moves, species, cls.dex.type_chart)
    cls.vocab = CategoryVocabulary(tuple(dict.fromkeys((*cls.vocab.tokens, *GHOST_TYPES))),
                                   oov_buckets=cls.vocab.oov_buckets, aliases=cls.vocab.aliases)
    cls.source = dataclasses.replace(cls.source, universes=universes)
    cls.host = cls.b.compile_source(cls.source)


def _prefix(actor, foe='Absol', pressure=True):
    head = [f'|switch|p1a: {actor}|{actor}, L80|100/100', f'|switch|p2a: {foe}|{foe}, L80|100/100', '|turn|1']
    return head + ([f'|-ability|p2a: {foe}|Pressure'] if pressure else [])


# (name, actor, foe, Pressure public, body, expected Curse uses of the actor's real set or 'refused')
CURSE_CASES = (
    ('non-Ghost user: 1', 'Snorlax', 'Absol', True, ['|move|p1a: Snorlax|Curse|p1a: Snorlax'], 1),
    ('Ghost user: 2', 'Gengar', 'Absol', True, ['|move|p1a: Gengar|Curse|p2a: Absol'], 2),
    ('Ghost user without Pressure: 1', 'Gengar', 'Absol', False, ['|move|p1a: Gengar|Curse|p2a: Absol'], 1),
    ('type changed to Ghost before the use: 2', 'Kecleon', 'Absol', True,
     ['|-start|p1a: Kecleon|typechange|Ghost|[from] ability: Color Change', '|move|p1a: Kecleon|Curse|p2a: Absol'], 2),
    ('type changed from Ghost before the use: 1', 'Gengar', 'Absol', True,
     ['|-start|p1a: Gengar|typechange|Normal', '|move|p1a: Gengar|Curse|p1a: Gengar'], 1),
    ('final type differs (Normal at the declaration, Ghost after): 1', 'Kecleon', 'Absol', True,
     ['|move|p1a: Kecleon|Curse|p1a: Kecleon', '|-start|p1a: Kecleon|typechange|Ghost|[from] ability: Color Change'], 1),
    ('unresolved forme change: undecided into Pressure, refused', 'Kecleon', 'Absol', True,
     ['|-formechange|p1a: Kecleon|Zzzzunknown', '|move|p1a: Kecleon|Curse|p2a: Absol'], 'refused'),
    ('unresolved forme change without Pressure: decided, 1', 'Kecleon', 'Absol', False,
     ['|-formechange|p1a: Kecleon|Zzzzunknown', '|move|p1a: Kecleon|Curse|p2a: Absol'], 1),
)


class _WiredCallerCases:
    """The Curse cases, folded through public_inputs.fold_chunk -> public_context.consume. Subclasses provide the
    fixture (setUpClass), initial and chunks."""

    def fold_lines(self, lines):
        # Not named `run`: that would shadow unittest.TestCase.run(result) in the subclasses.
        from test_gpu_engine_public_item_context import PublicItemContextTests as items
        state, projections = items.project(self, lines)
        current = self.initial()
        result = None
        for chunk in self.chunks(projections):
            result = items.fold(self, current, chunk)
            if int(result.error[0]) != 0:
                return result
            current = items.carry(result)
        return result

    def uses(self, result, move):
        slot = int(result.mon_state.active[0, 0])
        ids = result.context.moves.move_ids[0, 0, slot].tolist(); uses = result.context.moves.uses[0, 0, slot].tolist()
        return dict(zip(ids, uses)).get(self.catalog.move_id(move), 0)

    def test_curse_cases(self):
        for name, actor, foe, pressure, body, want in CURSE_CASES:
            with self.subTest(case=name):
                result = self.fold_lines(_prefix(actor, foe, pressure) + body + ['|turn|2'])
                if want == 'refused':
                    self.assertNotEqual(int(result.error[0]), 0)
                else:
                    self.assertEqual(int(result.error[0]), 0)
                    self.assertEqual(self.uses(result, 'curse'), want)

    def test_transformed_user_never_charges_its_real_set(self):
        lines = _prefix('Ditto', 'Dusclops') + ['|move|p1a: Ditto|Transform|p2a: Dusclops',
            '|-transform|p1a: Ditto|p2a: Dusclops', '|turn|2', '|move|p1a: Ditto|Curse|p2a: Dusclops', '|turn|3']
        result = self.fold_lines(lines)
        self.assertEqual(int(result.error[0]), 0)                 # no refusal: the charge does not depend on the status
        self.assertEqual(self.uses(result, 'transform'), 2)      # Transform (target normal) into Pressure
        self.assertEqual(self.uses(result, 'curse'), 0)          # the copied slot is the device hook's ledger

    def test_the_status_helpers(self):
        """declared_user_ghost reads the overlay standing BEFORE the row: after Kecleon's typechange to Ghost the
        status is Ghost and decided; for a plain Snorlax it is the species' Normal, decided."""
        import jax.numpy as j
        tables = self.contexts[False]
        self.assertIsNotNone(tables.ghost_type_category)
        for actor, body, ghost in (('Snorlax', [], False), ('Gengar', [], True),
                                   ('Kecleon', ['|-start|p1a: Kecleon|typechange|Ghost|[from] ability: Color Change'], True)):
            with self.subTest(actor=actor):
                result = self.fold_lines(_prefix(actor) + body)
                self.assertEqual(int(result.error[0]), 0)
                slot = result.mon_state.active[0, 0]
                encounter = result.mon_state.encounter[0, 0, slot]
                status, decided = self.c.declared_user_ghost(result.context.types, tables.types, tables.ghost_type_category,
                    result.mon_state, side=j.asarray([0], j.int32), slot=j.asarray([slot], j.int32),
                    encounter=j.asarray([encounter], j.int32))
                self.assertEqual((bool(status[0]), bool(decided[0])), (ghost, True))


@unittest.skipUnless(HAS_JAX, 'requires isolated JAX')
class DirectCallerTests(_WiredCallerCases, unittest.TestCase):
    """public_context.consume's direct record_move call (no ordered summary), with the live-type consumer: the fixture
    of tests/test_gpu_engine_public_types_context.py, extended."""

    @classmethod
    def setUpClass(cls):
        import test_gpu_engine_public_types_context as fixtures
        from gpu_engine import public_team
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        fixtures.PublicTypeContextTests.setUpClass.__func__(cls)
        _extend(cls)
        cls.catalog = cls.p.compile_moves(cls.host, cls.dex, cls.vocab, simulator_revision=ENGINE_MECHANICS_REVISION)
        cls.abilities = cls.a.compile_abilities(cls.host, cls.vocab,
            ability_names=('Pressure', 'Trace', 'Immunity', 'Levitate', 'Color Change', 'Limber'))
        cls.item_catalog = cls.items.compile_items(cls.host, cls.vocab, item_names=('Mystery Orb',))
        cls.species_catalog = public_team.compile_species(cls.host, cls.dex, cls.vocab, cls.abilities)
        cls.field_catalog = cls.f.compile_field(cls.vocab)
        cls.type_catalog = cls.t.compile_types(cls.species_catalog, cls.dex, cls.vocab)
        cls.contexts = {False: cls.c.compile_context(cls.host, cls.abilities, cls.catalog, items=cls.item_catalog,
            field_catalog=cls.field_catalog, type_catalog=cls.type_catalog)}
        cls.kwargs = dict(source=cls.host, species_catalog=cls.species_catalog, moves=cls.catalog, abilities=cls.abilities,
            items=cls.item_catalog, field_catalog=cls.field_catalog, type_catalog=cls.type_catalog)

    def initial(self, narrow=False, batch=1):
        from test_gpu_engine_public_item_context import PublicItemContextTests
        return PublicItemContextTests.initial(self, narrow, batch)

    def chunks(self, projections):
        p = projections[0]
        return list(self.i.pack_chunks(np.array([1], np.int32), [[e for p in projections for e in p.events]],
            source_binding=self.host.device.binding, **{n: np.asarray(getattr(p, n), np.uint32) for n in (
                'species_binding', 'ability_binding', 'move_binding', 'item_binding', 'context_binding', 'field_binding',
                'type_binding')}))

    def test_without_the_live_type_consumer_the_ledger_keeps_its_species_fallback(self):
        """A context compiled without type_catalog has no Ghost category, so consume passes user_is_ghost None and the
        ledger keeps its species fallback: Gengar (no set gives it a type-changing move or ability) is decidable by its
        species row, Kecleon (Color Change) is not (static checks only; the fold is tests/test_gpu_engine_gen3_int_wave1_pressure.py
        PublicMovesLedgerTests.test_species_fallback_and_the_named_refusal)."""
        legacy = self.c.compile_context(self.host, self.abilities, self.catalog, items=self.item_catalog,
                                        field_catalog=self.field_catalog)
        self.assertIsNone(legacy.ghost_type_category)
        self.assertTrue(bool(self.catalog.device.ghost_species[self.host.species_id('Gengar')]))
        self.assertFalse(bool(self.catalog.device.type_mutable_species[self.host.species_id('Gengar')]))
        self.assertTrue(bool(self.catalog.device.type_mutable_species[self.host.species_id('Kecleon')]))


@unittest.skipUnless(HAS_JAX, 'requires isolated JAX')
class RefreshCallerTests(_WiredCallerCases, unittest.TestCase):
    """public_context.consume's ordered-summary call (public_belief_refresh.record_move, which passes user_is_ghost to
    both of its ledger calls), with the live-type consumer: the fixture of tests/test_gpu_engine_public_refresh_context.py
    plus type_catalog, extended."""

    @classmethod
    def setUpClass(cls):
        import test_gpu_engine_public_refresh_context as fixtures
        from gpu_engine import public_team, public_active, public_sleep, public_belief_refresh, public_tendency, public_types
        from gpu_engine.mechanics_pin import ENGINE_MECHANICS_REVISION
        fixtures.PublicRefreshContextTests.setUpClass.__func__(cls)
        _extend(cls)
        cls.abilities = cls.a.compile_abilities(cls.host, cls.vocab,
            ability_names=('Pressure', 'Trace', 'Immunity', 'Levitate', 'Sand Stream', 'Color Change', 'Limber'))
        cls.species_catalog = public_team.compile_species(cls.host, cls.dex, cls.vocab, cls.abilities)
        cls.active_catalog = public_active.compile_active(cls.vocab, species_catalog=cls.species_catalog)
        cls.catalog = cls.p.compile_moves(cls.host, cls.dex, cls.vocab, simulator_revision=ENGINE_MECHANICS_REVISION)
        cls.item_catalog = cls.items.compile_items(cls.host, cls.vocab, item_names=('Mystery Orb',))
        cls.field_catalog = cls.f.compile_field(cls.vocab)
        cls.type_catalog = public_types.compile_types(cls.species_catalog, cls.dex, cls.vocab)
        cls.sleep_tables = public_sleep.compile_sleep(cls.species_catalog, cls.vocab, simulator_revision=ENGINE_MECHANICS_REVISION)
        cls.tendency_catalog = public_tendency.compile_tendency(cls.species_catalog, cls.catalog, cls.vocab)
        cls.tables = cls.tendency_catalog.device
        cls.refresh_tables = public_belief_refresh.compile_refresh(cls.host, cls.catalog)
        cls.contexts = {False: cls.c.compile_context(cls.host, cls.abilities, cls.catalog, items=cls.item_catalog,
            field_catalog=cls.field_catalog, active_catalog=cls.active_catalog, type_catalog=cls.type_catalog,
            sleep_tables=cls.sleep_tables, tendency_tables=cls.tables, refresh_tables=cls.refresh_tables)}
        cls.kwargs = dict(source=cls.host, species_catalog=cls.species_catalog, moves=cls.catalog, abilities=cls.abilities,
            items=cls.item_catalog, field_catalog=cls.field_catalog, active_catalog=cls.active_catalog,
            type_catalog=cls.type_catalog, sleep_tables=cls.sleep_tables, tendency_catalog=cls.tendency_catalog)

    def initial(self, narrow=False, batch=1):
        beliefs = self.b.initialize(self.j.zeros((batch, 2, 6), self.j.int32), self.host.device)
        binding = self.species_catalog.device.binding
        return (self.i.initialize(self.j.arange(1, batch + 1, dtype=self.j.int32), source_binding=self.host.device.binding),
                beliefs, self.m.initialize(batch, species_binding=binding),
                self.c.initialize(beliefs, self.contexts[narrow], species_binding=binding, tendency_complete_prefix=True,
                                  source_tables=self.host.device))

    def chunks(self, projections):
        p = projections[0]
        return list(self.i.pack_chunks(np.array([1], np.int32), [[e for p in projections for e in p.events]],
            source_binding=self.host.device.binding, **{n: np.asarray(getattr(p, n), np.uint32) for n in (
                'species_binding', 'ability_binding', 'move_binding', 'item_binding', 'context_binding', 'field_binding',
                'active_binding', 'type_binding', 'sleep_binding', 'tendency_binding')}))


@unittest.skipUnless(HAS_JAX, 'requires isolated JAX')
class RefusalRuleTests(unittest.TestCase):
    """public_context.curse_target_refusal on hand-built rows: only an undecided Curse into Pressure whose charge may
    depend on the status (paid or Sleep-Talk-called, not transformed) refuses. A Sleep Talk call refuses at both
    revisions: the wire fold does not read pressure_extra_pp (tests/test_gpu_engine_part1_reader_guard.py)."""

    def test_rule(self):
        import jax.numpy as j
        from types import SimpleNamespace as NS
        from gpu_engine import public_context as c, public_moves as p
        for revision, sleep_talk_pays in ((APRIL, True), (DECEMBER, True)):
            tables = NS(curse=j.asarray([False, True, False]), rules=p.ledger_rules(revision),
                        predicate=j.zeros(3, j.int32))
            rows = [  # (decided, move, caller, transformed, pressure) -> refused
                ((False, 1, p.NONE, False, True), True),
                ((True, 1, p.NONE, False, True), False),
                ((False, 1, p.NONE, False, False), False),
                ((False, 1, p.NONE, True, True), False),
                ((False, 2, p.NONE, False, True), False),
                ((False, 1, p.OTHER_FROM, False, True), True),
                ((False, 1, p.SLEEP_TALK, False, True), sleep_talk_pays),
                ((False, 1, p.RANDOM_CALLER, False, True), False),
                ((False, 1, p.LOCKED_MOVE, False, True), False),
            ]
            for (decided, move, caller, transformed, pressure), want in rows:
                with self.subTest(revision=revision[:8], row=(decided, move, caller, transformed, pressure)):
                    got = c.curse_target_refusal(tables, j.asarray([decided]), move_id=j.asarray([move], j.int32),
                        caller=j.asarray([caller], j.int32), transformed=j.asarray([transformed]),
                        opposing_pressure=j.asarray([pressure]))
                    self.assertEqual(bool(got[0]), want)
        self.assertFalse(bool(c.curse_target_refusal(NS(curse=None), j.asarray([False]), move_id=j.asarray([1], j.int32),
            caller=j.asarray([0], j.int32), transformed=j.asarray([False]), opposing_pressure=j.asarray([True]))[0]))


if __name__ == '__main__':
    unittest.main()
